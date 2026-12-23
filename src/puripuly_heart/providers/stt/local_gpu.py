from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import numpy as np

from puripuly_heart.core.audio.format import AudioCaptureSpan, pcm16le_bytes_to_float32
from puripuly_heart.core.audio.ownership import SegmentContinuation, SegmentTerminalOutcome
from puripuly_heart.core.local_asr.local_stt_assets import LOCAL_QWEN_GPU_MODEL_ID
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_PROVIDER_BY_MODEL
from puripuly_heart.core.runtime.gpu_asr import (
    GpuASRChannel,
    GpuASRDecodeDropped,
    GpuASRPendingTurn,
    GpuASRWorkDiscarded,
    GpuASRWorkExpired,
    SharedGpuASRRuntime,
)
from puripuly_heart.core.runtime.local_asr_transition import LocalASRSessionOptions
from puripuly_heart.core.speech_boundary import SpeechBoundaryReason
from puripuly_heart.core.stt.backend import (
    LEGACY_STT_SESSION_PROJECTION,
    STTBackend,
    STTBackendSession,
    STTBackendTranscriptEvent,
    STTChannelAvailability,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTSessionProjection,
)
from puripuly_heart.core.stt.diagnostics import recognition_cause, recognition_failure_diagnostics
from puripuly_heart.core.stt.local_qwen_hallucination import (
    is_known_local_qwen_hallucination,
)
from puripuly_heart.core.stt.session_projection import STTSessionEventProjection
from puripuly_heart.domain.models import FinalLanguageRun
from puripuly_heart.providers.stt.local_continuation import (
    LocalContinuationAudio,
    LocalJoinedAudio,
)
from puripuly_heart.providers.stt.local_preview import LocalPreviewResult, LocalPreviewText

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LocalGpuSTTBackend(STTBackend):
    runtime: SharedGpuASRRuntime
    channel: GpuASRChannel
    model_path: Path
    model_id: str
    device_id: str
    sample_rate_hz: int = 16_000
    source_mode: str = "manual"
    language_hint: str | None = None
    speech_end_clock: Callable[[], float] = field(default_factory=lambda: time.monotonic)
    active_decode_timeout_s: float = 30.0
    operation_id: str | None = None
    request_id: str | None = None
    _closed: bool = field(init=False, default=False, repr=False)
    _active: bool = field(init=False, default=False, repr=False)
    _suppress_qwen_hallucinations: bool = field(init=False, default=False, repr=False)
    _lock: asyncio.Lock = field(init=False, repr=False)
    _closing: bool = field(init=False, default=False, repr=False)
    _quarantined_session: _LocalGpuSTTSession | None = field(init=False, default=None, repr=False)
    _resource_owner: object = field(init=False, default_factory=object, repr=False)

    def __post_init__(self) -> None:
        if self.sample_rate_hz != 16_000:
            raise ValueError("sample_rate_hz must be 16000")
        if self.active_decode_timeout_s <= 0:
            raise ValueError("active_decode_timeout_s must be > 0")
        self._lock = asyncio.Lock()

    async def prepare(
        self,
        *,
        operation_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        async with self._lock:
            if self._closed or self._closing:
                raise RuntimeError("Local GPU STT backend is closed")
            if self._quarantined_session is not None:
                raise RuntimeError("Local GPU STT resource is awaiting decode cleanup")
            if self._active:
                return
            operation_id = operation_id if operation_id is not None else self.operation_id
            request_id = request_id if request_id is not None else self.request_id
            self.operation_id = self.request_id = None
        activation = await self.runtime.activate_channel(
            self.channel,
            owner=self._resource_owner,
            model_path=self.model_path,
            model_id=self.model_id,
            device_id=self.device_id,
            operation_id=operation_id,
            request_id=request_id,
        )
        async with self._lock:
            if self._closed or self._closing:
                raise asyncio.CancelledError
            self._suppress_qwen_hallucinations = (
                activation.model_arch == "qwen3_asr"
                if activation.model_arch is not None
                else self.model_id == LOCAL_QWEN_GPU_MODEL_ID
            )
            self._active = True

    @property
    def joins_continuations(self) -> bool:
        return (
            self.channel == "self"
            and self.source_mode == "manual"
            and self.language_hint not in (None, "ja")
        )

    def _should_suppress(self, text: str) -> bool:
        return self._suppress_qwen_hallucinations and is_known_local_qwen_hallucination(text)

    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession:
        await self.prepare()
        return _LocalGpuSTTSession(backend=self, projection=projection)

    async def reconfigure_session_options(self, options: LocalASRSessionOptions) -> None:
        self.source_mode = options.source_mode
        self.language_hint = options.language_hint

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closing = True
            quarantined = self._quarantined_session
        if quarantined is not None:
            await quarantined.close()
        async with self._lock:
            try:
                await self.runtime.deactivate_channel(
                    self.channel,
                    owner=self._resource_owner,
                )
            except BaseException:
                self._closing = False
                raise
            self._active = False
            self._closed = True
            self._closing = False

    async def _quarantine(self, session: _LocalGpuSTTSession) -> None:
        async with self._lock:
            self._quarantined_session = session

    async def _release_quarantine(self, session: _LocalGpuSTTSession) -> None:
        async with self._lock:
            if self._quarantined_session is session:
                self._quarantined_session = None


@dataclass(slots=True)
class _LocalGpuSTTSession(STTBackendSession):
    backend: LocalGpuSTTBackend
    projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION
    _buffer: list[np.ndarray] = field(init=False, default_factory=list, repr=False)
    _pcm_buffer: list[bytes] = field(init=False, default_factory=list, repr=False)
    _preview_turn: GpuASRPendingTurn | None = field(init=False, default=None, repr=False)
    _preview_result: LocalPreviewResult = field(
        init=False, default_factory=LocalPreviewResult, repr=False
    )
    _continuation: SegmentContinuation | None = field(init=False, default=None, repr=False)
    _continuation_audio: LocalContinuationAudio = field(init=False, repr=False)
    _event_projection: STTSessionEventProjection = field(init=False, repr=False)
    _tasks: set[asyncio.Task[None]] = field(init=False, default_factory=set, repr=False)
    _pending_turns: dict[STTProviderTurnIdentity, GpuASRPendingTurn] = field(
        init=False, default_factory=dict, repr=False
    )
    _closed: bool = field(init=False, default=False, repr=False)
    _stopping: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        self._continuation_audio = LocalContinuationAudio(self.backend.sample_rate_hz)
        self._event_projection = STTSessionEventProjection(
            self.projection,
            allows_sealed_turn_overlap=True,
        )

    @property
    def allows_sealed_turn_overlap(self) -> bool:
        return True

    async def send_audio(self, pcm16le: bytes) -> None:
        await self.send_audio_f32(pcm16le_bytes_to_float32(pcm16le))

    async def send_audio_f32(self, samples_f32: np.ndarray) -> None:
        if self._closed or self._stopping:
            return
        samples = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
        if samples.size:
            self._buffer.append(samples.copy())

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        if self._closed or self._stopping:
            raise RuntimeError("local GPU STT session is unavailable")
        self._pcm_buffer.clear()
        self._continuation = None
        self._preview_result.clear()
        self._event_projection.begin(request)
        self._buffer.clear()

    async def send_turn_audio(
        self,
        identity: STTProviderTurnIdentity,
        pcm16le: bytes,
        *,
        payload_sequence: int,
        source_ranges: tuple[AudioCaptureSpan, ...],
        context_only: bool,
    ) -> None:
        _ = source_ranges, context_only
        self._event_projection.validate_payload(identity, payload_sequence)
        if self._closed or self._stopping:
            return
        if len(pcm16le) % 2:
            raise ValueError("local GPU PCM16 payload must contain complete samples")
        if pcm16le:
            self._pcm_buffer.append(pcm16le if type(pcm16le) is bytes else bytes(pcm16le))
        self._event_projection.payload_written(identity, payload_sequence)

    def request_preview(
        self, identity: STTProviderTurnIdentity, *, budget_ms: int, attempt: int = 1
    ) -> None:
        _ = budget_ms
        if (
            self._preview_turn is not None
            or self._pending_turns
            or not self._pcm_buffer
            or not self.backend.runtime.preview_available
        ):
            return
        turn = self._preview_turn = GpuASRPendingTurn(preview=True)
        task = asyncio.create_task(
            self._decode_preview(identity, turn, attempt), name="gpu-asr-preview"
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _decode_preview(
        self,
        identity: STTProviderTurnIdentity,
        turn: GpuASRPendingTurn,
        attempt: int,
    ) -> None:
        try:
            if (
                turn.withdrawn
                or self._stopping
                or self._closed
                or not self._event_projection.is_current(identity)
                or not self.backend.runtime.preview_available
            ):
                return
            pcm = b"".join(self._pcm_buffer)
            self._pcm_buffer[:] = [pcm]
            result = await self.backend.runtime.submit_pcm16(
                self.backend.channel,
                pcm,
                speech_end_at=self.backend.speech_end_clock(),
                language_hint=self.backend.language_hint,
                turn=turn,
            )
        except (RuntimeError, OSError) as exc:
            logger.warning("Local GPU preview skipped (%s)", type(exc).__name__)
            return
        finally:
            if self._preview_turn is turn:
                self._preview_turn = None
        if self._stopping or turn.withdrawn or self.backend._should_suppress(result.text):
            return
        text = result.text.strip()
        detected_language = (result.detected_language or "").strip()
        self._preview_result.finish(
            LocalPreviewText(identity, attempt, text, detected_language=detected_language)
        )
        self._event_projection.put_local_preview(
            identity,
            text,
            attempt=attempt,
            language=detected_language if self.backend.source_mode == "auto" else "",
        )

    def confirm_preview(self, identity: STTProviderTurnIdentity, *, attempt: int) -> None:
        self._preview_result.confirm(identity, attempt)

    def _retire_preview(self) -> None:
        if self._preview_turn is not None:
            self._preview_turn.withdrawn = True
            self._preview_turn = None

    def continue_from(
        self, identity: STTProviderTurnIdentity, continuation: SegmentContinuation
    ) -> None:
        if self.backend.joins_continuations and self._event_projection.active_identity == identity:
            self._continuation = continuation

    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None:
        _ = sealed_content_ranges, seal_reason, observed_trailing_silence_ms
        self._event_projection.seal(identity)
        self._retire_preview()
        pcm = b"".join(self._pcm_buffer)
        self._pcm_buffer.clear()
        if not pcm:
            self._terminalize_scoped(identity, outcome="empty")
            return
        joined = self._continuation_audio.seal(identity.segment.segment_id, pcm, self._continuation)
        self._continuation = None
        preview = self._preview_result.confirmed
        if preview is not None and joined is None:
            self._terminalize_text(
                identity, preview.text, preview.detected_language, from_preview=True
            )
            return
        self._pending_turns[identity] = GpuASRPendingTurn()
        task = asyncio.create_task(
            self._transcribe(
                pcm if joined is None else joined.audio,
                self.backend.speech_end_clock(),
                identity,
                joined,
            ),
            name=f"gpu-asr-{self.backend.channel}-scoped",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None:
        self._event_projection.require_open(identity)
        if self._event_projection.active_identity == identity:
            self._retire_preview()
            self._buffer.clear()
            self._pcm_buffer.clear()
        await self._cancel_scoped_turn(identity, reason=reason, retire=True)

    async def _cancel_scoped_turn(
        self, identity: STTProviderTurnIdentity, *, reason: str, retire: bool
    ) -> None:
        turn = self._pending_turns.get(identity)
        self._terminalize_scoped(
            identity,
            outcome="cancelled",
            failure_reason=reason,
            retire=retire,
        )
        if turn is not None:
            await self.backend.runtime.withdraw_pending_turn(turn)

    async def turn_events(self):
        async for event in self._event_projection.turn_events():
            yield event

    def _terminalize_scoped(
        self,
        identity: STTProviderTurnIdentity,
        *,
        outcome: SegmentTerminalOutcome,
        text: str = "",
        final_language_runs: tuple[FinalLanguageRun, ...] = (),
        reading_detected_language: str = "",
        failure_reason: str | None = None,
        retire: bool = False,
        exception: BaseException | None = None,
        continued_segment_ids: tuple[UUID, ...] = (),
        from_preview: bool = False,
    ) -> None:
        self._pending_turns.pop(identity, None)
        if not self._event_projection.can_terminal(identity):
            return
        self._event_projection.terminal(
            STTProviderTurnTerminal(
                identity=identity,
                outcome=outcome,
                text=text,
                final_language_runs=final_language_runs,
                reading_detected_language=reading_detected_language,
                text_authority="authoritative" if outcome in ("final", "empty") else "none",
                failure_reason=failure_reason,
                epoch_disposition="retire" if retire else "reuse",
                channel_availability=(
                    STTChannelAvailability.RECOVERING
                    if isinstance(exception, GpuASRDecodeDropped)
                    else (
                        STTChannelAvailability.CONTINUE
                        if isinstance(exception, GpuASRWorkExpired)
                        or (
                            isinstance(exception, GpuASRWorkDiscarded)
                            and exception.reason == "pending_capacity"
                        )
                        else STTChannelAvailability.UNAVAILABLE
                    )
                ),
                failure_resource_id=getattr(exception, "failure_resource_id", None),
                continued_segment_ids=continued_segment_ids,
                from_preview=from_preview,
                failure_diagnostics=(
                    recognition_failure_diagnostics(
                        exception,
                        provider=LOCAL_GPU_PROVIDER_BY_MODEL.get(
                            self.backend.model_id, "local_gpu"
                        ),
                        channel=self.backend.channel,
                        operation="decode",
                        reason=failure_reason or "local_decode_failed",
                        identity=identity,
                    )
                    if outcome in {"failed", "expired", "degraded"}
                    else None
                ),
            )
        )

    async def on_speech_end(
        self,
        *,
        trailing_silence_ms: int | None = None,
        reason: SpeechBoundaryReason | None = None,
    ) -> None:
        _ = (trailing_silence_ms, reason)
        if self._closed or self._stopping:
            return
        samples = np.concatenate(self._buffer) if self._buffer else np.empty((0,), dtype=np.float32)
        self._buffer.clear()
        if not samples.size:
            self._event_projection.put_legacy(STTBackendTranscriptEvent(text="", is_final=True))
            return
        task = asyncio.create_task(
            self._transcribe(samples, self.backend.speech_end_clock()),
            name=f"gpu-asr-{self.backend.channel}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _transcribe(
        self,
        samples: np.ndarray | bytes,
        speech_end_at: float,
        scoped_identity: STTProviderTurnIdentity | None = None,
        joined: LocalJoinedAudio | None = None,
    ) -> None:
        try:
            if scoped_identity is None:
                result = await self.backend.runtime.submit(
                    self.backend.channel,
                    samples,
                    speech_end_at=speech_end_at,
                    language_hint=self.backend.language_hint,
                )
            else:
                turn = self._pending_turns.get(scoped_identity)
                if turn is None:
                    return
                submit_task = asyncio.create_task(
                    self.backend.runtime.submit_pcm16(
                        self.backend.channel,
                        samples,
                        speech_end_at=speech_end_at,
                        language_hint=self.backend.language_hint,
                        turn=turn,
                    ),
                    name=f"gpu-asr-submit-{self.backend.channel}",
                )
                self._tasks.add(submit_task)
                submit_task.add_done_callback(self._tasks.discard)
                done, _ = await asyncio.wait(
                    {submit_task},
                    timeout=self.backend.active_decode_timeout_s,
                )
                if not done:
                    if self.projection.command:
                        await self.backend.runtime.withdraw_pending_turn(turn)
                    await self.backend._quarantine(self)
                    self._terminalize_scoped(
                        scoped_identity,
                        outcome="failed",
                        failure_reason="local_decode_timeout",
                        retire=True,
                    )
                    return
                result = submit_task.result()
        except asyncio.CancelledError:
            raise
        except (GpuASRDecodeDropped, GpuASRWorkExpired) as exc:
            if scoped_identity is None:
                self._event_projection.put_legacy(STTBackendTranscriptEvent(text="", is_final=True))
            if scoped_identity is not None:
                outcome = "expired" if isinstance(exc, GpuASRWorkExpired) else "failed"
                self._terminalize_scoped(
                    scoped_identity,
                    outcome=outcome,
                    failure_reason=type(exc).__name__,
                    exception=exc,
                )
            return
        except GpuASRWorkDiscarded as exc:
            if scoped_identity is None:
                self._event_projection.put_legacy(STTBackendTranscriptEvent(text="", is_final=True))
                self._event_projection.put_legacy(exc)
            else:
                self._terminalize_scoped(
                    scoped_identity,
                    outcome="failed",
                    failure_reason=recognition_cause(exc.reason),
                    exception=exc,
                )
            return
        except BaseException as exc:
            if scoped_identity is None:
                self._event_projection.put_legacy(STTBackendTranscriptEvent(text="", is_final=True))
                self._event_projection.put_legacy(exc)
            if scoped_identity is not None:
                self._terminalize_scoped(
                    scoped_identity,
                    outcome="failed",
                    failure_reason="local_decode_failed",
                    exception=exc,
                    retire=True,
                )
            return
        text = result.text.strip()
        detected_language = (result.detected_language or "").strip()
        if scoped_identity is None:
            self._event_projection.put_legacy(
                STTBackendTranscriptEvent(
                    text=text,
                    is_final=True,
                    final_language_runs=self._final_language_runs(text, detected_language),
                )
            )
        if joined is not None and (self.backend._should_suppress(text) or not joined.accepts(text)):
            await self._transcribe(joined.own_audio, speech_end_at, scoped_identity)
            return
        if scoped_identity is not None:
            if self.backend._should_suppress(text):
                self._terminalize_scoped(scoped_identity, outcome="suppressed")
            else:
                self._terminalize_text(
                    scoped_identity,
                    text,
                    detected_language,
                    continued_segment_ids=joined.segment_ids if joined is not None else (),
                )

    def _final_language_runs(
        self, text: str, detected_language: str
    ) -> tuple[FinalLanguageRun, ...]:
        if (
            self.backend.channel == "peer"
            and self.backend.source_mode == "auto"
            and text
            and detected_language
        ):
            return (FinalLanguageRun(text=text, language=detected_language),)
        return ()

    def _terminalize_text(
        self,
        identity: STTProviderTurnIdentity,
        text: str,
        detected_language: str,
        *,
        continued_segment_ids: tuple[UUID, ...] = (),
        from_preview: bool = False,
    ) -> None:
        hint = self.backend.language_hint or ""
        self._terminalize_scoped(
            identity,
            outcome="final" if text else "empty",
            text=text,
            final_language_runs=self._final_language_runs(text, detected_language),
            reading_detected_language=(
                detected_language
                if detected_language.casefold().replace("_", "-").split("-")[0]
                != hint.casefold().replace("_", "-").split("-")[0]
                else ""
            ),
            continued_segment_ids=continued_segment_ids,
            from_preview=from_preview,
        )

    async def stop(self) -> None:
        self._stopping = True
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
        await self.close()

    async def abort_for_toggle_off(self) -> None:
        self._stopping = True
        identities = self._event_projection.identities
        for index, identity in enumerate(identities):
            await self._cancel_scoped_turn(
                identity,
                reason="toggle_off",
                retire=index == 0,
            )
        await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        if self.projection.command:
            self._stopping = True
            for identity in tuple(self._pending_turns):
                await self.abort_turn(identity, reason="command_retired")
            if self._tasks:
                await asyncio.wait(tuple(self._tasks))
        self._closed = True
        self._retire_preview()
        self._pcm_buffer.clear()
        self._continuation_audio.clear()
        self._buffer.clear()
        identities = self._event_projection.identities
        for index, identity in enumerate(identities):
            self._terminalize_scoped(
                identity,
                outcome="failed",
                failure_reason="session_closed",
                retire=index == 0,
            )
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._event_projection.close()
        await self.backend._release_quarantine(self)

    async def events(self) -> AsyncIterator[STTBackendTranscriptEvent]:
        async for event in self._event_projection.events():
            yield event


__all__ = ["LocalGpuSTTBackend"]
