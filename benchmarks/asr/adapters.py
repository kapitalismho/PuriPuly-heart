from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
import unicodedata
from collections import deque
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import psutil

from puripuly_heart.app.adapters.asr_worker_process import DefaultASRWorkerProcessFactory
from puripuly_heart.core.asr_worker import ASRWorkerRequestError
from puripuly_heart.core.audio.ownership import AudioSegmentIdentity, AudioSegmentSettingsSnapshot
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.runtime.gpu_asr import GpuASRDecodeDropped, SharedGpuASRRuntime
from puripuly_heart.core.stt.backend import (
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTSessionProjection,
)
from puripuly_heart.core.windows_process_ownership import WindowsKillOnCloseProcessJob
from puripuly_heart.providers.stt.local_cpp import LocalCppSTTBackend
from puripuly_heart.providers.stt.local_cpu import create_local_cpu_backend
from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend
from puripuly_heart.providers.stt.local_session import (
    LocalOfflineSTTBackend,
    LocalOfflineSTTSession,
)

if __package__:
    from .resources import native_modules, sha256
    from .runtime_contract import WORKER_ADAPTERS, WORKER_PROTOCOL, runtime_evidence
else:
    from resources import native_modules, sha256
    from runtime_contract import WORKER_ADAPTERS, WORKER_PROTOCOL, runtime_evidence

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


def record_native(row, result):
    row.update(
        native=asdict(result), raw_text=result.text, detected_language=result.detected_language
    )


def record_native_error(row, error):
    row["native_error"] = {"code": error.code, **error.fields}


_gpu_row = ContextVar("benchmark_gpu_turn")


class ObservedGpuRuntime(SharedGpuASRRuntime):
    async def submit_pcm16(self, *args, **kwargs):
        row = _gpu_row.get()
        try:
            result = await super().submit_pcm16(*args, **kwargs)
        except ASRWorkerRequestError as error:
            record_native_error(row, error)
            raise
        except GpuASRDecodeDropped as error:
            if isinstance(error.__cause__, ASRWorkerRequestError):
                record_native_error(row, error.__cause__)
            raise
        record_native(row, result)
        return result


def turn_request(channel, provider, language, epoch, order, utterance):
    identity = STTProviderTurnIdentity(
        AudioSegmentIdentity(1, order, utterance, 1), epoch, f"{channel}-{utterance}"
    )
    settings = AudioSegmentSettingsSnapshot(
        provider,
        (provider,),
        (provider,),
        "microphone" if channel == "self" else "loopback",
        language,
        (language,),
        16000,
        0.3,
        500,
        500,
        0.2,
    )
    return STTProviderTurnRequest(identity, settings, channel=channel)


async def seal(session, identity, row, reason, trailing_ms):
    token = _gpu_row.set(row)
    try:
        await session.seal_turn(
            identity,
            sealed_content_ranges=(),
            seal_reason=reason,
            observed_trailing_silence_ms=trailing_ms,
        )
    finally:
        _gpu_row.reset(token)


class ObservedClient:
    def __init__(self, client, owner):
        self.client = client
        self.owner = owner

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def activate(self, **kwargs):
        result = await self.client.activate(**kwargs)
        self.owner.activation = asdict(result)
        self.owner.activation_generation += 1
        return result

    async def transcribe(self, **kwargs):
        if self.owner.on_dispatch is not None:
            self.owner.on_dispatch(kwargs["channel"])
        self.owner.last_native = None
        result = await self.client.transcribe(**kwargs)
        self.owner.last_native = result
        if self.owner.suppress_marker and "<|nospeech|>" in result.text:
            remainder = result.text.replace("<|nospeech|>", "")
            if all(
                char.isspace() or unicodedata.category(char).startswith("P") for char in remainder
            ):
                return replace(result, text="")
        return result


class ObservedFactory:
    def __init__(self, worker: Path | None, *, suppress_marker: bool = False):
        self.suppress_marker = suppress_marker
        self.factory = (
            DefaultASRWorkerProcessFactory(executable_path=worker) if worker is not None else None
        )
        self.activation = None
        self.activation_generation = 0
        self.validated_runtime = None
        self.on_dispatch = None
        self.last_native = None
        self.worker_pid = None

    def __getattr__(self, name):
        if name == "factory":
            raise AttributeError(name)
        factory = object.__getattribute__(self, "factory")
        if factory is None:
            raise AttributeError(name)
        return getattr(factory, name)

    async def start(self, **kwargs):
        if self.factory is None:
            raise RuntimeError("ASR worker executable is not configured")
        return ObservedClient(await self.factory.start(**kwargs), self)


@dataclass(slots=True, kw_only=True)
class ExplicitGGUFBackend(LocalCppSTTBackend):
    gguf_path: Path

    def _validate_runtime_assets(self) -> None:
        if not self.gguf_path.is_file():
            raise FileNotFoundError(self.gguf_path)

    def _resolve_model_path(self) -> Path:
        return self.gguf_path


class WorkerError(RuntimeError):
    pass


class WorkerRecognitionError(WorkerError):
    pass


@dataclass(frozen=True, slots=True)
class WorkerResult:
    text: str
    decode_seconds: float
    token_count: int | None = None
    detected_language: str | None = None
    stream: dict | None = None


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
            Path(runtimes["kanaria_worker"])
            if runtimes.get("kanaria_worker")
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
        self.job = None
        if os.name == "nt":
            try:
                self.job = WindowsKillOnCloseProcessJob()
                self._contain(self.pid)
                with suppress(psutil.NoSuchProcess):
                    for child in psutil.Process(self.pid).children(recursive=True):
                        self._contain(child.pid)
            except BaseException:
                self.terminate()
                self.process.stdin.close()
                self.process.stdout.close()
                self.process.stderr.close()
                raise
        self.stderr = deque(maxlen=40)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self.next_id = 0

    def _contain(self, pid):
        if self.job is not None and not self.job.assign(pid) and psutil.pid_exists(pid):
            raise WorkerError(f"Worker process containment failed: {self.job.failure_reason}")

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
        if self.job is not None:
            self.job.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=2)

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
        if self.job is not None:
            self.job.close()
        if self.process.stdout is not None:
            self.process.stdout.close()
        self._stderr_thread.join(timeout=1)
        if self.process.stderr is not None:
            self.process.stderr.close()
        return self.process.returncode


@dataclass(slots=True, kw_only=True)
class WorkerBackend(LocalOfflineSTTBackend):
    command: tuple[object, ...]
    environment: dict[str, str]
    required_files: tuple[Path, ...]
    config: dict
    request_timeout_s: float
    observer: ObservedFactory
    hints: tuple[dict, ...] = ()

    def _validate_runtime_assets(self) -> None:
        for path in self.required_files:
            if not path.is_file():
                raise FileNotFoundError(path)

    def _runtime_evidence(self, client, ready):
        pid = ready.get("pid")
        launcher = psutil.Process(client.pid)
        if type(pid) is not int or (
            pid != client.pid and pid not in {p.pid for p in launcher.children(recursive=True)}
        ):
            raise WorkerError("Recognizer PID does not belong to the worker launch")
        executable = Path(psutil.Process(pid).exe())
        worker = self.config["worker"]
        if worker["kind"] == "native":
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

    async def _load_resource(self) -> object:
        client = WorkerClient(self.command, self.environment, self.hints)
        try:
            async with asyncio.timeout(self.request_timeout_s):
                ready = await client.call(client.read_ready)
                verified = await client.call(self._runtime_evidence, client, ready)
            previous = self.observer.validated_runtime
            if previous and previous["fingerprint"] != verified["fingerprint"]:
                raise WorkerError(
                    f"Recognizer runtime fingerprint changed on reload: "
                    f"{previous['fingerprint']} -> {verified['fingerprint']}"
                )
        except BaseException:
            await run_owned_thread_call(lambda: client.close(abort=True))
            raise
        self.observer.activation = {**ready, "launcher_pid": client.pid}
        self.observer.validated_runtime = verified
        self.observer.activation_generation += 1
        self.observer.worker_pid = ready["pid"]
        return client

    async def _close_resource(self, resource: object) -> None:
        self.observer.worker_pid = None
        await run_owned_thread_call(resource.close)

    async def _decode_owned(self, samples_f32: np.ndarray) -> str:
        self.observer.last_native = None
        recognizer = await self._ensure_recognizer()
        if self._closed:
            raise RuntimeError("Local STT backend is closed")
        try:
            async with asyncio.timeout(self.request_timeout_s):
                result = await recognizer.call(recognizer.recognize, samples_f32)
        except asyncio.CancelledError, Exception:
            self._failed_recognizer = True
            await run_owned_thread_call(lambda: recognizer.close(abort=True))
            self._recognizer = None
            self.observer.worker_pid = None
            raise
        self.observer.last_native = result
        return result.text.strip()


@dataclass(slots=True)
class StreamingWorkerSession(LocalOfflineSTTSession):
    """App local session whose turn audio also feeds a worker stream as it arrives.

    Turn buffering, sealing, the FIFO decode queue, TTL and terminals stay the app's;
    the decode run at seal only finishes the turn's stream in the worker.
    """

    _stream_key: int | None = field(init=False, default=None, repr=False)

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        await LocalOfflineSTTSession.begin_turn(self, request)
        self._stream_key = self.backend.open_stream()

    async def send_turn_audio(
        self, identity, pcm16le, *, payload_sequence, source_ranges, context_only
    ) -> None:
        await LocalOfflineSTTSession.send_turn_audio(
            self,
            identity,
            pcm16le,
            payload_sequence=payload_sequence,
            source_ranges=source_ranges,
            context_only=context_only,
        )
        self.backend.push_stream(self._stream_key, pcm16le)

    async def seal_turn(self, identity, **kwargs) -> None:
        self.backend.seal_stream(self._stream_key)
        self._stream_key = None
        await LocalOfflineSTTSession.seal_turn(self, identity, **kwargs)


@dataclass(slots=True, kw_only=True)
class StreamingWorkerBackend(WorkerBackend):
    """Worker backend that streams turn audio during speech (``stream_push``) and
    finishes the stream when the app decodes the sealed turn (``stream_finish``)."""

    stream_records: dict = field(default_factory=dict)
    _next_key: int = field(init=False, default=0)
    _sealed: deque = field(init=False, default_factory=deque)
    _operations: asyncio.Queue | None = field(init=False, default=None)
    _pump: asyncio.Task | None = field(init=False, default=None)

    async def open_session(self, *, projection):
        await self._ensure_recognizer()
        if self._closed:
            raise RuntimeError("Local STT backend is closed")
        session = StreamingWorkerSession(
            backend=self, decode_start_after=self._session_handoff_tail, projection=projection
        )
        self._session_handoff_tail = session.handoff_complete_event
        return session

    def _submit(self, operation):
        if self._operations is None:
            self._operations = asyncio.Queue()
            self._pump = asyncio.create_task(self._run_operations())
        self._operations.put_nowait(operation)

    async def _run_operations(self):
        while True:
            kind, key, samples, future = await self._operations.get()
            record = self.stream_records[key]
            try:
                recognizer = await self._ensure_recognizer()
                if kind == "push":
                    message = await recognizer.call(recognizer.stream_push, key, samples)
                    record["push_steps"] += message["steps"]
                    record["push_step_ms"] += message["step_ms"]
                    record["last_push_done_s"] = time.perf_counter()
                else:
                    record["finish_started_s"] = time.perf_counter()
                    message = await recognizer.call(recognizer.stream_finish, key, samples)
                    record.update(
                        finish_steps=message["steps"],
                        finish_step_ms=message["step_ms"],
                        flush_ms=message["flush_ms"],
                        finish_recognize_ms=message["recognize_ms"],
                        text=message["text"],
                    )
                    future.set_result(message)
            except BaseException as error:
                if future is not None and not future.done():
                    future.set_exception(error)
                if isinstance(error, asyncio.CancelledError):
                    raise

    def open_stream(self):
        self._next_key += 1
        self.stream_records[self._next_key] = {
            "push_steps": 0,
            "push_step_ms": 0.0,
            "pushed_samples": 0,
        }
        return self._next_key

    def push_stream(self, key, pcm16le):
        samples = np.frombuffer(pcm16le, dtype="<i2").astype(np.float32) / 32768.0
        self.stream_records[key]["pushed_samples"] += samples.size
        self._submit(("push", key, samples, None))

    def seal_stream(self, key):
        self.stream_records[key]["sealed_s"] = time.perf_counter()
        self._sealed.append(key)

    async def _decode_owned(self, samples_f32: np.ndarray) -> str:
        if not self._sealed:
            return await WorkerBackend._decode_owned(self, samples_f32)
        key = self._sealed.popleft()
        future = asyncio.get_running_loop().create_future()
        self._submit(("finish", key, np.empty((0,), dtype=np.float32), future))
        try:
            async with asyncio.timeout(self.request_timeout_s):
                message = await future
        except asyncio.CancelledError, Exception:
            self._failed_recognizer = True
            raise
        self.observer.last_native = WorkerResult(
            text=message["text"],
            decode_seconds=message["recognize_ms"] / 1000,
            stream=self.stream_records[key],
        )
        return message["text"].strip()

    async def close(self) -> None:
        if self._pump is not None:
            self._pump.cancel()
            with suppress(asyncio.CancelledError):
                await self._pump
            self._pump = None
            self._operations = None
        await WorkerBackend.close(self)


class ModelAdapter:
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
    ):
        self.observed = ObservedFactory(
            Path(worker) if worker is not None else None,
            suppress_marker=config.get("suppress_nospeech_marker", False),
        )
        self.gpu = config["adapter"] == "gpu"
        self.cloud = config["adapter"] == "cloud"
        self.language = language
        self.gpu_events = []
        if self.cloud:
            from app_pipeline import gemini_api_key, gemini_backend

            if config.get("provider") != "gemini_transcribe":
                raise ValueError(f"Unsupported cloud provider: {config.get('provider')!r}")
            self.backend = gemini_backend(
                gemini_api_key(), language, [entry["surface"] for entry in hints]
            )
        elif config["adapter"] in WORKER_ADAPTERS:
            command, executables = worker_command(
                config, model_root, app_root, runtimes or {}, hints
            )
            files = []
            for artifact in config["files"]:
                root = app_root if artifact["root"] == "app" else model_root
                files.append(root / artifact["path"])
            backend_type = (
                StreamingWorkerBackend if config["worker"].get("streaming") else WorkerBackend
            )
            self.backend = backend_type(
                model_dir=(
                    (app_root if config["files"][0]["root"] == "app" else model_root)
                    / config["worker"]["model_dir"]
                ),
                model_id=config.get("model_id", config["adapter"]),
                provider_id=f"benchmark_{config['adapter']}",
                stream_label="self",
                command=tuple(command),
                environment=isolated_environment(config["worker"].get("env")),
                required_files=(
                    *(Path(item) for item in executables),
                    *files,
                ),
                config=config,
                request_timeout_s=timeout,
                active_decode_timeout_s=min(timeout, 30),
                observer=self.observed,
                hints=tuple(hints),
            )
        elif config["adapter"] == "app":
            self.backend = create_local_cpu_backend(
                config["model_id"],
                model_root=app_root,
                source_language=language,
                sample_rate_hz=16000,
                stream_label="self",
                process_factory=self.observed,
            )
        elif config["adapter"] == "gguf":
            self.backend = ExplicitGGUFBackend(
                model_dir=model_root,
                model_id=config.get("model_id", "experiment-explicit-gguf"),
                provider_id="experiment_gguf",
                stream_label="self",
                process_factory=self.observed,
                gguf_path=model_root / config["files"][0]["path"],
                language_hint=language if config.get("language_hint") == "explicit" else None,
            )
        elif self.gpu:
            self.runtime = ObservedGpuRuntime(
                process_factory=self.observed, diagnostic_sink=self._observe_gpu
            )
            artifact = config["files"][0]
            root = app_root if artifact["root"] == "app" else model_root
            self.gpu_backends = {
                channel: LocalGpuSTTBackend(
                    runtime=self.runtime,
                    channel=channel,
                    model_path=root / artifact["path"],
                    model_id=config["model_id"],
                    device_id=f"vulkan:{device}",
                    language_hint=language,
                )
                for channel in ("self", "peer")
            }
            self.backend = self.gpu_backends["self"]
        else:
            raise ValueError(f"Unknown adapter: {config['adapter']}")
        self.provider = (
            "gemini_transcribe"
            if self.cloud
            else self.backend.model_id if self.gpu else self.backend.provider_id
        )

    def _observe_gpu(self, event):
        if event.kind in {
            "decode_timing",
            "work_expired",
            "decode_attempt",
            "work_prestart_failed",
        }:
            self.gpu_events.append({"kind": event.kind, **event.fields})

    async def initialize(self):
        if self.cloud:
            if not await self.backend.verify_api_key(self.backend.api_key):
                raise RuntimeError("Gemini API key verification failed")
        elif self.gpu:
            await self.backend.prepare()
        else:
            await self.backend._ensure_recognizer()

    @property
    def resident(self):
        if self.cloud:
            return True
        if self.gpu:
            return self.runtime.activation is not None
        return self.backend.is_loaded and not self.backend._failed_recognizer

    async def session(self, channel, epoch):
        backend = self.gpu_backends[channel] if self.gpu else self.backend
        return await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
        )

    async def decode(self, pcm, row):
        if self.cloud:
            from app_pipeline import run_pipeline

            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            observed = await run_pipeline(self, samples, language=self.language)
            row["pipeline"] = observed
            row["raw_text"] = observed["raw_text"]
            row["app_outcome"] = "final" if observed["text"] else "empty"
            ends = [u["received_s"] for u in observed["recognizer_units"]]
            row["input_end_to_last_unit_ms"] = (
                (max(ends) - observed["input_end_s"]) * 1000 if ends else None
            )
            if observed["failures"]:
                raise RuntimeError(f"Gemini pipeline failures: {observed['failures']}")
            return observed["text"]
        if not self.gpu:
            self.observed.last_native = None
            try:
                text = await self.backend.decode_pcm16le(pcm)
            except ASRWorkerRequestError as error:
                record_native_error(row, error)
                raise
            if self.observed.last_native is not None:
                record_native(row, self.observed.last_native)
            row["app_outcome"] = "final" if text else "empty"
            return text
        self.gpu_events.clear()
        utterance = uuid4()
        epoch = utterance.hex
        request = turn_request("self", self.provider, self.language, epoch, 1, utterance)
        session = await self.session("self", epoch)
        try:
            await session.begin_turn(request)
            await session.send_turn_audio(
                request.identity, pcm, payload_sequence=1, source_ranges=(), context_only=False
            )
            await seal(session, request.identity, row, "source_eof", None)
            async for event in session.turn_events():
                if isinstance(event, STTProviderTurnTerminal):
                    row["app_outcome"] = event.outcome
                    if event.outcome not in ("final", "empty", "suppressed"):
                        row["status"] = (
                            "timeout"
                            if event.failure_reason == "local_decode_timeout"
                            else event.outcome
                        )
                        row["error"] = event.failure_reason
                    return event.text
            raise RuntimeError("GPU session ended without a terminal event")
        finally:
            await session.close()
            row["gpu_queue_events"] = list(self.gpu_events)

    async def close(self):
        if self.cloud:
            await self.backend.close()
        elif self.gpu:
            try:
                for backend in self.gpu_backends.values():
                    await backend.close()
            finally:
                await self.runtime.close()
        else:
            await self.backend.close()
