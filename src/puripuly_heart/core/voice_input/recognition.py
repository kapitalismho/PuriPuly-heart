from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import uuid4

import numpy as np

from puripuly_heart.core.audio.format import (
    AudioCaptureSpan,
    AudioFrameF32,
    float32_to_pcm16le_bytes,
)
from puripuly_heart.core.audio.ownership import AudioSegmentIdentity
from puripuly_heart.core.audio.streaming_resampler import MonoFirstStreamingResampler
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    LocalASRProviderRuntimePort,
    ProviderRuntimeBuildRequest,
)
from puripuly_heart.core.stt.backend import (
    STTProviderEpochEnded,
    STTProviderInputTerminal,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    scoped_event_for_delivery,
)
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine


def _decibels(amplitude: float) -> float:
    return round(20 * math.log10(max(amplitude, 1e-5)), 1)


@dataclass(frozen=True, slots=True)
class CommandAudio:
    provider: str
    duration_ms: int
    level_db: float
    peak_db: float


@dataclass(slots=True)
class CommandRecording:
    rate: int
    pending: deque[np.ndarray] = field(default_factory=deque)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    samples: int = 0
    energy: float = 0.0
    peak: float = 0.0
    sealed: bool = False
    retired: bool = False
    resampler: MonoFirstStreamingResampler | None = None

    def _append(self, samples: np.ndarray) -> None:
        if samples.size:
            if self.samples + samples.size > self.rate * 6:
                raise OverflowError("command hold limit")
            self.samples += samples.size
            self.energy += float(np.dot(samples, samples))
            self.peak = max(self.peak, float(samples.max()), -float(samples.min()))
            self.pending.append(samples)
            self.changed.set()

    def measured(self, provider: str) -> CommandAudio:
        return CommandAudio(
            provider,
            self.samples * 1000 // self.rate,
            _decibels(math.sqrt(self.energy / max(self.samples, 1))),
            _decibels(self.peak),
        )

    def capture(self, frame: AudioFrameF32) -> None:
        if frame.discontinuity_before or (frame.capture and frame.capture.discontinuity_before):
            raise ValueError("command microphone discontinuity")
        if self.resampler is None:
            self.resampler = MonoFirstStreamingResampler(
                frame.sample_rate_hz, self.rate, frame.channels
            )
        elif (frame.sample_rate_hz, frame.channels) != (
            self.resampler.input_sample_rate_hz,
            self.resampler.input_channels,
        ):
            raise ValueError("command microphone format changed")
        self._append(self.resampler.resample_chunk(frame.samples))

    def seal(self) -> None:
        if self.resampler is not None:
            self._append(self.resampler.flush())
            self.resampler = None
        self.sealed = True
        self.changed.set()

    def retire(self) -> None:
        self.retired = True
        self.pending.clear()
        self.resampler = None
        self.changed.set()

    def require_current(self) -> None:
        if self.retired:
            raise asyncio.CancelledError

    async def chunks(self, *, streaming: bool):
        while True:
            self.require_current()
            if streaming or self.sealed:
                while self.pending:
                    yield self.pending[0]
                    self.require_current()
                    self.pending.popleft()
                if self.sealed:
                    return
            self.changed.clear()
            await self.changed.wait()


async def recognize_command(
    runtime: LocalASRProviderRuntimePort,
    request: ProviderRuntimeBuildRequest,
    recording: CommandRecording,
    deadline: Callable[[str, float | None], None],
    revoke: Callable[[], None],
) -> str:
    scope = (request.provider_id, request.provider_signature, request.runtime_signature)
    async with runtime.isolated_recognition_provider("self", request, revoke_command=revoke) as (
        engine,
        _,
    ):
        if (
            not isinstance(engine, ScopedRecognitionEngine)
            or engine.scoped_settings_scope != scope
            or engine.probe_settings is None
            or engine.command_session_factory is None
            or engine.probe_sessions
        ):
            raise RuntimeError("configured recognition provider unavailable")
        settings = engine.probe_settings
        watchdogs = engine.watchdog_resolver(settings)
        deadline("startup", watchdogs.readiness_timeout_s)
        epoch = uuid4().hex
        identity = STTProviderTurnIdentity(
            AudioSegmentIdentity(0, 1, uuid4(), 0), epoch, epoch, scope
        )
        recording.require_current()
        session = await engine.command_session_factory(settings, epoch)
        sealing = False

        async def final() -> str:
            async for raw in session.turn_events():
                event = scoped_event_for_delivery(raw)
                if isinstance(event, STTProviderTurnTerminal) and event.identity == identity:
                    if (
                        sealing
                        and event.outcome == "final"
                        and event.text_authority == "authoritative"
                        and event.text.strip()
                    ):
                        return event.text.strip()
                    raise ValueError("command did not receive an authoritative final")
                if (
                    isinstance(event, STTProviderInputTerminal)
                    and event.identity == identity
                    and event.outcome != "submitted"
                ):
                    break
                if isinstance(event, STTProviderEpochEnded) and event.provider_epoch_id == epoch:
                    break
            raise ValueError("command recognition interrupted")

        def span(start: int, end: int) -> AudioCaptureSpan:
            rate = recording.rate
            return AudioCaptureSpan(
                0, 0, rate, start, end, start / rate, end / rate, None, rate, start, end
            )

        try:
            recording.require_current()
            use_terms = getattr(session, "use_command_terms", None)
            if request.command_terms and use_terms is not None:
                use_terms(request.command_terms)
            await session.begin_turn(STTProviderTurnRequest(identity, settings, "self"))
            prepare = getattr(session, "prepare_turn_audio", None)
            if prepare is not None:
                await prepare(identity)
            recording.require_current()
            deadline("startup", None)
            retention = engine.retention_profile_resolver(settings)
            async with asyncio.TaskGroup() as group:
                result = group.create_task(final(), name="command-final")
                written = sequence = 0
                write_f32 = getattr(session, "send_turn_audio_f32", None)
                async for audio in recording.chunks(streaming=retention.release_after_write):
                    sequence += 1
                    end = written + audio.size
                    deadline("write", watchdogs.write_timeout_s)
                    if write_f32 is not None:
                        await write_f32(identity, audio, payload_sequence=sequence)
                    else:
                        await session.send_turn_audio(
                            identity,
                            float32_to_pcm16le_bytes(audio),
                            payload_sequence=sequence,
                            source_ranges=(span(written, end),),
                            context_only=False,
                        )
                    del audio
                    written = end
                    deadline("write", None)
                if not written:
                    raise ValueError("empty command recording")
                sealing = True
                deadline("finalize", watchdogs.write_timeout_s + watchdogs.drain_timeout_s)
                await session.seal_turn(
                    identity,
                    sealed_content_ranges=(span(0, written),),
                    seal_reason="command_release",
                    observed_trailing_silence_ms=0,
                )
                recording.require_current()
                deadline("result", watchdogs.final_timeout_s)
            return result.result()
        finally:
            deadline("cleanup", watchdogs.write_timeout_s + watchdogs.drain_timeout_s)
            try:
                await session.close()
            except BaseException:
                engine.probe_sessions.append(session)
                raise
