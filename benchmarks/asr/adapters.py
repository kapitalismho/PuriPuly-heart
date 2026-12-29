from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import threading
import unicodedata
from collections import deque
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil

if __package__:
    from .core import Core, CoreError, CoreTimeout, kill_tree
    from .resources import native_modules, sha256
    from .runtime_contract import WORKER_ADAPTERS, WORKER_PROTOCOL, runtime_evidence
    from .speech_server import SpeechServer, WorkerResult, samples
else:
    from core import Core, CoreError, CoreTimeout, kill_tree
    from resources import native_modules, sha256
    from runtime_contract import WORKER_ADAPTERS, WORKER_PROTOCOL, runtime_evidence
    from speech_server import SpeechServer, WorkerResult, samples

BENCHMARK = Path(__file__).resolve().parent
ROOT = BENCHMARK.parents[1]
THREAD_ENVIRONMENT_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


class WorkerError(RuntimeError):
    pass


class WorkerRecognitionError(WorkerError):
    pass


def isolated_environment(extra=None):
    dropped = {
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "ORT_DYLIB_PATH",
        *THREAD_ENVIRONMENT_NAMES,
    }
    environment = {key: value for key, value in os.environ.items() if key.upper() not in dropped}
    environment["PATH"] = os.pathsep.join(
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and "onnxruntime" not in entry.lower() and "sherpa" not in entry.lower()
    )
    environment.update(extra or {})
    return environment


def worker_command(config, model_root: Path, app_root: Path, runtimes, hints=()):
    """Build one out-of-process worker command from the profile's declared runtime."""
    worker = config["worker"]
    files = config["files"]
    root = app_root if files[0]["root"] == "app" else model_root
    model_dir = root / worker["model_dir"]
    threads = str(worker["threads"])
    if worker["kind"] == "python":
        environment = BENCHMARK / worker["environment"]
        python = (
            Path(runtimes["worker_python"])
            if runtimes.get("worker_python")
            else (environment / ".venv/Scripts/python.exe")
        )
        script = environment / worker.get("script", "worker.py")
        command = [
            str(python),
            "-I",
            str(script),
            "--model-dir",
            str(model_dir),
            "--threads",
            threads,
        ]
        executables = (python, script)
    elif worker["kind"] == "native":
        executable = (
            Path(runtimes["transducer_worker"])
            if runtimes.get("transducer_worker")
            else ROOT / worker["executable"]
        )
        ort_dylib = executable.with_name(worker.get("ort_dylib", "onnxruntime.dll"))
        command = [str(executable), "--model-dir", str(model_dir), "--threads", threads]
        executables = (executable, ort_dylib)
    else:
        raise ValueError(f"Unknown worker kind: {worker.get('kind')!r}")
    values = {"model_dir": str(model_dir), "threads": threads, "ort_dylib": str(executables[-1])}
    command += [str(value).format(**values) for value in worker.get("args", [])]
    if hints:
        command.append("--await-hotwords")
    return command, executables


class WorkerClient:
    """One owned subprocess with cancellable blocking pipe operations."""

    def __init__(self, command, environment, hints=()):
        self.process = subprocess.Popen(
            [str(part) for part in command],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.hints = tuple(hints)
        self.stderr = deque(maxlen=40)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self.next_id = 0

    async def call(self, operation, *args):
        task = asyncio.create_task(asyncio.to_thread(operation, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self.terminate()
            with suppress(Exception):
                await task
            raise

    def _write(self, data):
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(data)
            self.process.stdin.flush()
        except OSError as error:
            raise self._failure(f"Worker input closed: {error}") from error

    def read_ready(self):
        if self.hints:
            self._write(
                (
                    json.dumps(
                        {"type": "hotwords", "entries": list(self.hints)}, ensure_ascii=False
                    )
                    + "\n"
                ).encode("utf-8")
            )
        ready = self._read()
        if ready.get("event") != "ready" or ready.get("protocol") != WORKER_PROTOCOL:
            raise WorkerError(f"Unexpected worker greeting: {ready}")
        return ready

    @property
    def pid(self):
        return self.process.pid

    def _drain_stderr(self):
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.stderr.append(line.decode("utf-8", "replace").rstrip())

    def _failure(self, message):
        code = self.process.poll()
        tail = " | ".join(self.stderr.copy())
        return WorkerError(f"{message} (exit={code}){': ' + tail if tail else ''}")

    def _read(self):
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            self._stderr_thread.join(timeout=0.1)
            raise self._failure("Worker closed its output")
        message = json.loads(line)
        if message.get("event") == "fatal":
            raise self._failure(f"Worker failed: {message.get('error')}")
        return message

    def _request(self, kind, samples, **fields):
        samples = np.ascontiguousarray(samples, dtype="<f4").reshape(-1)
        self.next_id += 1
        header = (
            json.dumps(
                {"type": kind, "id": self.next_id, "samples": int(samples.size), **fields}
            ).encode()
            + b"\n"
        )
        self._write(header)
        self._write(memoryview(samples).cast("B"))
        message = self._read()
        if message.get("id") != self.next_id:
            raise WorkerError(f"Worker response {message.get('id')} for request {self.next_id}")
        if message.get("status") != "ok":
            raise WorkerRecognitionError(message.get("error") or "worker recognition failed")
        return message

    def recognize(self, samples):
        message = self._request("recognize", samples)
        return WorkerResult(
            text=message["text"],
            decode_seconds=message["recognize_ms"] / 1000,
            token_count=message.get("token_count"),
            stream=message.get("stream"),
        )

    def stream_push(self, key, samples):
        return self._request("stream_push", samples, stream=key)

    def stream_finish(self, key, samples):
        return self._request("stream_finish", samples, stream=key)

    def terminate(self):
        kill_tree(self.process)

    def close(self, *, abort=False):
        if abort:
            self.terminate()
        with suppress(OSError):
            if self.process.stdin is not None:
                self.process.stdin.close()
        try:
            self.process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            self.terminate()
        if self.process.stdout is not None:
            self.process.stdout.close()
        self._stderr_thread.join(timeout=1)
        if self.process.stderr is not None:
            self.process.stderr.close()
        return self.process.returncode


class ResidentWorker:
    """A benchmark recognizer in its own process, started again after it failed."""

    def __init__(self, config, command, required_files, timeout, hints=()):
        self.config = config
        self.command = tuple(command)
        self.required_files = tuple(required_files)
        self.timeout = timeout
        self.hints = tuple(hints)
        self.activation = None
        self.activation_generation = 0
        self.validated_runtime = None
        self.worker_pid = None
        self._client = None
        self._lock = threading.RLock()

    @property
    def loaded(self):
        return self._client is not None

    def _within(self, client, operation, *args):
        """Run a blocking pipe operation; a worker that takes too long is ended."""
        late = threading.Event()

        def end():
            late.set()
            client.terminate()

        timer = threading.Timer(self.timeout, end)
        timer.start()
        try:
            return operation(*args)
        except WorkerError:
            if late.is_set():
                raise TimeoutError("the worker did not answer in time") from None
            raise
        finally:
            timer.cancel()

    def _runtime_evidence(self, client, ready):
        pid = ready.get("pid")
        launcher = psutil.Process(client.pid)
        if type(pid) is not int or (
            pid != client.pid and pid not in {p.pid for p in launcher.children(recursive=True)}
        ):
            raise WorkerError("Recognizer PID does not belong to the worker launch")
        executable = Path(psutil.Process(pid).exe())
        if self.config["worker"]["kind"] == "native":
            if executable.resolve() != Path(self.command[0]).resolve():
                raise WorkerError("Loaded worker executable differs from the requested worker")
            paths = {"worker": executable}
        else:
            paths = {"interpreter": executable, "script": Path(self.command[2])}
        build = {
            role: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for role, path in paths.items()
        }
        modules = native_modules(pid, patterns=("onnxruntime", "sherpa", "python3", "numpy"))
        return runtime_evidence(self.config, ready, build, modules)

    def load(self):
        with self._lock:
            if self._client is not None:
                return
            for path in self.required_files:
                if not path.is_file():
                    raise FileNotFoundError(path)
            environment = isolated_environment(self.config["worker"].get("env"))
            client = WorkerClient(self.command, environment, self.hints)
            try:
                ready = self._within(client, client.read_ready)
                verified = self._runtime_evidence(client, ready)
                previous = self.validated_runtime
                if previous and previous["fingerprint"] != verified["fingerprint"]:
                    raise WorkerError(
                        f"Recognizer runtime fingerprint changed on reload: "
                        f"{previous['fingerprint']} -> {verified['fingerprint']}"
                    )
            except BaseException:
                client.close(abort=True)
                raise
            self._client = client
            self.activation = {**ready, "launcher_pid": client.pid}
            self.validated_runtime = verified
            self.activation_generation += 1
            self.worker_pid = ready["pid"]

    def _ask(self, kind, *args):
        with self._lock:
            self.load()
            client = self._client
            try:
                return self._within(client, getattr(client, kind), *args)
            except Exception:
                self._client = self.worker_pid = None
                client.close(abort=True)
                raise

    def recognize(self, samples):
        return self._ask("recognize", samples)

    def stream_push(self, key, samples):
        return self._ask("stream_push", key, samples)

    def stream_finish(self, key, samples):
        return self._ask("stream_finish", key, samples)

    def close(self):
        with self._lock:
            client, self._client, self.worker_pid = self._client, None, None
        if client is not None:
            client.close()


class ModelAdapter:
    """One recognizer of the registry, resident while the benchmark runs.

    The app's own recognizers, explicit GGUF files and cloud services run inside the app's core.
    A benchmark-only worker decodes whole clips directly; when speech has to be cut out of a
    longer recording it answers the core as a custom recognition server.
    """

    def __init__(
        self,
        config,
        language,
        app_root: Path,
        model_root: Path,
        worker=None,
        device="auto",
        runtimes=None,
        timeout=60,
        hints=(),
        channels=("self",),
        core=None,
    ):
        self.gpu = config["adapter"] == "gpu"
        self.cloud = config["adapter"] == "cloud"
        self.language = language
        self.timeout = timeout
        self.channels = channels
        self.suppress_marker = config.get("suppress_nospeech_marker", False)
        self.worker = self.server = self._core = self._settings = None
        self._executable = core
        self._activation = None
        self._generation = 0
        self.language_hint = language
        self._spoken = language
        if config["adapter"] in WORKER_ADAPTERS:
            command, executables = worker_command(
                config, model_root, app_root, runtimes or {}, hints
            )
            files = [
                (app_root if artifact["root"] == "app" else model_root) / artifact["path"]
                for artifact in config["files"]
            ]
            self.worker = ResidentWorker(
                config, command, (*map(Path, executables), *files), timeout, hints
            )
            self.streaming = bool(config["worker"].get("streaming"))
            self.language_hint = None
            self.provider = f"benchmark_{config['adapter']}"
            return
        self.provider = config["provider"]
        self._arguments = ["--provider", self.provider]
        if self.cloud:
            for entry in hints:
                self._arguments += ["--word", entry["surface"]]
        else:
            if self.provider == "local_gigaam":
                self.language_hint = None
                if language not in ("en", "ru"):
                    self._spoken = "en"
            artifact = config["files"][0]
            root = app_root if artifact["root"] == "app" else model_root
            flag = "--transducer-worker" if self.provider == "local_tinyasr" else "--worker"
            self._arguments += ["--model-file", root / artifact["path"], flag, worker]
            if self.gpu and device != "auto":
                self._arguments += ["--device", f"vulkan:{device}"]
        self._arguments += ["--language", self._spoken]

    @property
    def activation(self):
        return self.worker.activation if self.worker else self._activation

    @property
    def activation_generation(self):
        return self.worker.activation_generation if self.worker else self._generation

    @property
    def validated_runtime(self):
        return self.worker.validated_runtime if self.worker else None

    @property
    def worker_pid(self):
        if self.worker:
            return self.worker.worker_pid
        return self._core.worker_pid() if self._core else None

    def rules(self):
        """How the app cuts each channel, as its core reported it."""
        return self._open_core().rules

    @property
    def resident(self):
        if self.worker:
            return self.worker.loaded
        return self._core is not None and self._core.alive

    def _open_core(self):
        if self._core is not None and self._core.alive:
            return self._core
        self._close_core()
        self._core = Core(self._arguments, channels=self.channels, executable=self._executable)
        try:
            found = self._core.ready(max(self.timeout, 60))
        except BaseException:
            self._close_core()
            raise
        if self.worker is None:
            self._activation = {
                key: value
                for key, value in found[self.channels[0]].items()
                if key not in ("event", "at", "received")
            }
            self._generation += 1
        return self._core

    def _close_core(self):
        core, self._core = self._core, None
        if core is not None:
            core.close()

    def _serve_worker(self):
        self.server = SpeechServer(self.worker, streaming=self.streaming)
        self._settings = tempfile.TemporaryDirectory(prefix="puripuly-asr-benchmark-")
        path = Path(self._settings.name) / "settings.json"
        provider = "custom_realtime" if self.streaming else "custom_offline"
        custom = {
            "mode": "realtime" if self.streaming else "offline",
            "endpoint": self.server.url,
            "model": "benchmark",
        }
        stt = {"provider": provider, "custom": custom}
        intent = {"stt": stt, "peer_stt": {"provider": provider}}
        path.write_text(
            json.dumps({"settings_version": 62, "intent": intent, "state": {}}), encoding="utf-8"
        )
        self._arguments = ["--settings", path, "--language", self.language]

    async def initialize(self):
        await asyncio.to_thread(self.worker.load if self.worker else self._open_core)

    async def listen(self, pcm):
        """Play audio at 1x through the app's cutting and this recognizer."""
        return await asyncio.to_thread(self._listen, pcm)

    def _listen(self, pcm):
        if self._spoken != self.language:
            raise ValueError(f"The app cuts no {self.language} speech for {self.provider}")
        if self.worker is None:
            return self._open_core().play(pcm, real_time=True, timeout=self.timeout)
        self.worker.load()
        if self.server is None:
            self._serve_worker()
        self.server.records.clear()
        run = self._open_core().play(pcm, real_time=True, timeout=self.timeout)
        ended = [segment for segment in run.segments if segment["end_s"] is not None]
        for segment, record in zip(ended, self.server.records):
            segment["record"] = record
        return run

    async def decode(self, pcm, row):
        if self.cloud:
            return await self._decode_cloud(pcm, row)
        if self.worker:
            result = await asyncio.to_thread(self.worker.recognize, samples(pcm))
            text = result.text.strip()
            record_worker(row, result)
            row["app_outcome"] = "final" if text else "empty"
            return text
        try:
            run = await asyncio.to_thread(
                lambda: self._open_core().play(pcm, whole=True, timeout=self.timeout)
            )
        except CoreTimeout:
            self._close_core()
            raise
        if run.failure:
            raise CoreError(run.failure)
        segment = run.find(self.channels[0], 1)
        if self.gpu:
            row["gpu_queue_events"] = gpu_events(run)
        row["app_outcome"] = segment["outcome"]
        record_core(row, segment)
        if segment["outcome"] not in ("final", "empty", "suppressed"):
            failure = segment["failure"] or {}
            row["status"] = "timeout" if failure.get("category") == "timeout" else "failed"
            row["error"] = failure.get("code") or segment["outcome"]
        return self.shown_text(segment["text"])

    def shown_text(self, text):
        remainder = text.replace("<|nospeech|>", "")
        if self.suppress_marker and remainder != text:
            if all(char.isspace() or unicodedata.category(char)[0] == "P" for char in remainder):
                return ""
        return text

    async def _decode_cloud(self, pcm, row):
        from app_pipeline import run_pipeline

        observed = await run_pipeline(self, samples(pcm))
        row["pipeline"] = observed
        row["raw_text"] = observed["raw_text"]
        row["app_outcome"] = "final" if observed["text"] else "empty"
        ends = [unit["received_s"] for unit in observed["recognizer_units"]]
        row["input_end_to_last_unit_ms"] = (
            (max(ends) - observed["input_end_s"]) * 1000 if ends else None
        )
        if observed["failures"]:
            raise RuntimeError(f"Cloud recognition failures: {observed['failures']}")
        return observed["text"]

    async def close(self):
        await asyncio.to_thread(self._close)

    def _close(self):
        self._close_core()
        if self.server is not None:
            self.server.close()
        if self._settings is not None:
            self._settings.cleanup()
        if self.worker is not None:
            self.worker.close()


def record_worker(row, result):
    row.update(
        native=asdict(result), raw_text=result.text, detected_language=result.detected_language
    )


def record_core(row, segment):
    """The native worker's own numbers; text the app withheld is not observable."""
    failure = segment.get("failure")
    if failure and "native_classification" in failure["fields"]:
        row["native_error"] = {"code": failure["code"], **failure["fields"]}
    decodes = [decode for decode in segment["decodes"] if decode["worker_ms"] is not None]
    if not decodes or segment["outcome"] not in ("final", "empty"):
        return
    seconds = decodes[-1]["worker_ms"] / 1000
    audio = segment["end_s"] - segment["start_s"]
    row.update(
        native={
            "text": segment["text"],
            "detected_language": segment["language"],
            "audio_seconds": audio,
            "decode_seconds": seconds,
            "rtf": seconds / audio if audio else None,
        },
        raw_text=segment["text"],
        detected_language=segment["language"],
    )


def gpu_events(run):
    events = []
    for decode in run.decodes:
        events.append(
            {
                "kind": "decode_timing",
                "channel": decode["channel"],
                "gpu_queue_wait_seconds": decode["queue_ms"] / 1000,
            }
        )
        attempt = {
            "kind": "decode_attempt",
            "channel": decode["channel"],
            "result": decode["result"],
        }
        if decode["worker_ms"] is not None:
            attempt["decode_seconds"] = decode["worker_ms"] / 1000
        events.append(attempt)
    return events
