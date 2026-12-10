from __future__ import annotations

import json
import os
import subprocess
import threading
import unicodedata
from collections import deque
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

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
from puripuly_heart.providers.stt.local_cpp import LocalCppSTTBackend
from puripuly_heart.providers.stt.local_cpu import create_local_cpu_backend
from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend
from puripuly_heart.providers.stt.local_session import LocalOfflineSTTBackend

WORKER_PROTOCOL = 1
WORKER_ADAPTERS = ("kanaria", "sherpa-worker")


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
    def __init__(self, worker: Path, *, suppress_marker: bool = False):
        self.suppress_marker = suppress_marker
        self.factory = DefaultASRWorkerProcessFactory(executable_path=worker)
        self.activation = None
        self.activation_generation = 0
        self.on_dispatch = None
        self.last_native = None
        self.worker_pid = None

    def __getattr__(self, name):
        return getattr(self.factory, name)

    async def start(self, **kwargs):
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


def isolated_environment(extra=None):
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.upper() not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "ORT_DYLIB_PATH")
    }
    environment["PATH"] = os.pathsep.join(
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and "onnxruntime" not in entry.lower() and "sherpa" not in entry.lower()
    )
    environment.update(extra or {})
    return environment


class WorkerClient:
    """Blocking client for the benchmark worker protocol (JSON lines plus f32le audio)."""

    def __init__(self, command, environment):
        self.process = subprocess.Popen(
            [str(part) for part in command],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.stderr = deque(maxlen=40)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self.next_id = 0
        try:
            ready = self._read()
            if ready.get("event") != "ready" or ready.get("protocol") != WORKER_PROTOCOL:
                raise WorkerError(f"Unexpected worker greeting: {ready}")
        except BaseException:
            self.close()
            raise
        self.ready = ready

    @property
    def pid(self):
        return self.process.pid

    def _drain_stderr(self):
        for line in self.process.stderr:
            self.stderr.append(line.decode("utf-8", "replace").rstrip())

    def _failure(self, message):
        code = self.process.poll()
        tail = " | ".join(self.stderr)
        return WorkerError(f"{message} (exit={code}){': ' + tail if tail else ''}")

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            self._stderr_thread.join(timeout=1)
            raise self._failure("Worker closed its output")
        message = json.loads(line)
        if message.get("event") == "fatal":
            raise self._failure(f"Worker failed: {message.get('error')}")
        return message

    def recognize(self, samples):
        samples = np.ascontiguousarray(samples, dtype="<f4").reshape(-1)
        self.next_id += 1
        header = json.dumps({"id": self.next_id, "samples": int(samples.size)}).encode() + b"\n"
        try:
            self.process.stdin.write(header)
            self.process.stdin.write(samples.tobytes())
            self.process.stdin.flush()
        except OSError as error:
            raise self._failure(f"Worker input closed: {error}") from error
        message = self._read()
        if message.get("id") != self.next_id:
            raise WorkerError(f"Worker response {message.get('id')} for request {self.next_id}")
        if message.get("status") != "ok":
            raise WorkerRecognitionError(message.get("error") or "worker recognition failed")
        return WorkerResult(
            text=message["text"],
            decode_seconds=message["recognize_ms"] / 1000,
            token_count=message.get("token_count"),
        )

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self._stderr_thread.join(timeout=5)
        return self.process.returncode


@dataclass(slots=True, kw_only=True)
class WorkerBackend(LocalOfflineSTTBackend):
    command: tuple[object, ...]
    environment: dict[str, str]
    required_files: tuple[Path, ...]
    observer: ObservedFactory

    def _validate_runtime_assets(self) -> None:
        for path in self.required_files:
            if not path.is_file():
                raise FileNotFoundError(path)

    def _create_recognizer(self) -> object:
        client = WorkerClient(self.command, self.environment)
        self.observer.activation = {**client.ready, "launcher_pid": client.pid}
        self.observer.activation_generation += 1
        self.observer.worker_pid = client.ready["pid"]
        return client

    async def _close_resource(self, resource: object) -> None:
        self.observer.worker_pid = None
        await run_owned_thread_call(resource.close)

    def _decode_f32_sync(self, recognizer: object, samples_f32: np.ndarray) -> str:
        result = recognizer.recognize(samples_f32)
        self.observer.last_native = result
        return result.text.strip()

    def _inference_error(self, exc: Exception) -> RuntimeError:
        return WorkerRecognitionError(str(exc))


def worker_command(config, model_root: Path, runtimes):
    worker = config["worker"]
    model_dir = model_root / worker["model_dir"]
    threads = str(worker["threads"])
    if config["adapter"] == "kanaria":
        ort = model_root / config["runtime_archive"]["files"][0]["path"]
        command = [
            runtimes["kanaria_worker"],
            "--model-dir",
            model_dir,
            "--ort-dylib",
            ort,
            "--threads",
            threads,
            "--decoding",
            worker["decoding"],
        ]
        if "beam_size" in worker:
            command += ["--beam-size", str(worker["beam_size"])]
        return command, (runtimes["kanaria_worker"], ort)
    script = Path(__file__).resolve().parent / "sherpa204" / "worker.py"
    command = [
        runtimes["sherpa_python"],
        "-I",
        script,
        "--profile",
        worker["profile"],
        "--model-dir",
        model_dir,
        "--threads",
        threads,
        "--feature-dim",
        str(worker["feature_dim"]),
    ]
    return command, (runtimes["sherpa_python"], script)


class ModelAdapter:
    def __init__(
        self,
        config,
        language,
        app_root: Path,
        model_root: Path,
        worker,
        device="auto",
        runtimes=None,
    ):
        self.observed = ObservedFactory(
            worker, suppress_marker=config.get("suppress_nospeech_marker", False)
        )
        self.gpu = config["adapter"] == "gpu"
        self.language = language
        self.gpu_events = []
        self.in_process_sherpa = (
            config["adapter"] == "app" and config.get("engine") == "sherpa-onnx"
        )
        if config["adapter"] in WORKER_ADAPTERS:
            command, executables = worker_command(config, model_root, runtimes or {})
            self.backend = WorkerBackend(
                model_dir=model_root / config["worker"]["model_dir"],
                model_id=config["model_id"],
                provider_id=f"benchmark_{config['adapter']}",
                stream_label="self",
                command=tuple(command),
                environment=isolated_environment(),
                required_files=(
                    *executables,
                    *(model_root / artifact["path"] for artifact in config["files"]),
                ),
                observer=self.observed,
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
                    device_id=device,
                    language_hint=language,
                )
                for channel in ("self", "peer")
            }
            self.backend = self.gpu_backends["self"]
        else:
            raise ValueError(f"Unknown adapter: {config['adapter']}")
        self.provider = self.backend.model_id if self.gpu else self.backend.provider_id

    def _observe_gpu(self, event):
        if event.kind in {
            "decode_timing",
            "work_expired",
            "decode_attempt",
            "work_prestart_failed",
        }:
            self.gpu_events.append({"kind": event.kind, **event.fields})

    async def initialize(self):
        if self.gpu:
            await self.backend.prepare()
        else:
            await self.backend._ensure_recognizer()

    @property
    def resident(self):
        if self.gpu:
            return self.runtime.activation is not None
        return self.backend.is_loaded and not self.backend._failed_recognizer

    async def session(self, channel, epoch):
        backend = self.gpu_backends[channel] if self.gpu else self.backend
        return await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
        )

    async def decode(self, pcm, row):
        if not self.gpu:
            self.observed.last_native = None
            try:
                text = await self.backend.decode_pcm16le(pcm)
            except ASRWorkerRequestError as error:
                record_native_error(row, error)
                raise
            if self.observed.last_native is not None:
                record_native(row, self.observed.last_native)
            elif self.in_process_sherpa:
                row["raw_text"] = text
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
        if self.gpu:
            try:
                for backend in self.gpu_backends.values():
                    await backend.close()
            finally:
                await self.runtime.close()
        else:
            await self.backend.close()
