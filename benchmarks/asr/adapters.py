from __future__ import annotations

import unicodedata
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from puripuly_heart.app.adapters.asr_worker_process import DefaultASRWorkerProcessFactory
from puripuly_heart.core.asr_worker import ASRWorkerRequestError
from puripuly_heart.core.audio.ownership import AudioSegmentIdentity, AudioSegmentSettingsSnapshot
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
from puripuly_heart.providers.stt.local_kanaria import LocalKanariaJapaneseSTTBackend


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


class ModelAdapter:
    def __init__(self, config, language, app_root: Path, model_root: Path, worker, device="auto"):
        self.observed = ObservedFactory(
            worker, suppress_marker=config.get("suppress_nospeech_marker", False)
        )
        self.gpu = config["adapter"] == "gpu"
        self.language = language
        self.gpu_events = []
        if config["adapter"] == "app":
            self.backend = create_local_cpu_backend(
                config["model_id"],
                model_root=app_root,
                source_language=language,
                sample_rate_hz=16000,
                stream_label="self",
                process_factory=self.observed,
            )
            if isinstance(self.backend, LocalKanariaJapaneseSTTBackend):
                self.backend.worker_executable = worker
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
