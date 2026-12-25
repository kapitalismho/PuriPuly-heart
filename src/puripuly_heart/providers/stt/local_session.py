from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Callable
from uuid import UUID

import numpy as np

from puripuly_heart.core.audio.format import (
    AudioCaptureSpan,
    pcm16le_bytes_to_float32,
)
from puripuly_heart.core.audio.listen_delivery import ListenDeliveryController
from puripuly_heart.core.audio.ownership import SegmentContinuation, SegmentTerminalOutcome
from puripuly_heart.core.local_asr.local_stt_assets import (
    load_local_stt_asset_manifest,
    validate_local_stt_runtime_ready,
)
from puripuly_heart.core.owned_thread import run_owned_thread_call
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
from puripuly_heart.core.stt.diagnostics import recognition_failure_diagnostics
from puripuly_heart.core.stt.session_projection import STTSessionEventProjection
from puripuly_heart.domain.models import FinalLanguageRun
from puripuly_heart.providers.stt.local_continuation import LocalContinuationAudio
from puripuly_heart.providers.stt.local_decode import (
    LocalDecodeBacklog,
    LocalDecodeCompletion,
    LocalDecodeCoordinator,
    LocalDecodeExpired,
    LocalDecodeFailure,
    LocalDecodeJob,
)
from puripuly_heart.providers.stt.local_preview import LocalPreviewResult, LocalPreviewText

DEFAULT_LOCAL_ASR_NUM_THREADS = 2
LOCAL_ASR_SAMPLE_RATE_HZ = 16000
LOCAL_ASR_PENDING_TTL_S = 12.0
logger = logging.getLogger(__name__)
LocalASRAttemptLogSink = Callable[[str, int], None]


def _log_prefix(provider_id: str, stream_label: str | None) -> str:
    prefix = f"[STT][{provider_id}]"
    if stream_label:
        return f"{prefix}[{stream_label}]"
    return prefix


def _sample_count_duration_ms(sample_count: int, sample_rate_hz: int) -> float:
    if sample_count <= 0 or sample_rate_hz <= 0:
        return 0.0
    return sample_count * 1000.0 / float(sample_rate_hz)


@dataclass(slots=True)
class LocalOfflineSTTBackend(STTBackend):
    supports_decode_cancellation = False
    joins_continuations = False

    model_dir: Path
    model_id: str
    provider_id: str
    sample_rate_hz: int = 16000
    num_threads: int = DEFAULT_LOCAL_ASR_NUM_THREADS
    stream_label: str | None = None
    language_hint: str | None = None
    active_decode_timeout_s: float = 30.0
    pending_ttl_s: float = LOCAL_ASR_PENDING_TTL_S
    decode_clock: Callable[[], float] = field(default_factory=lambda: time.perf_counter)
    queue_clock: Callable[[], float] = field(default_factory=lambda: time.monotonic)
    attempt_log_sink: LocalASRAttemptLogSink | None = field(default=None, repr=False)
    _recognizer: object | None = field(init=False, default=None, repr=False)
    _failed_recognizer: bool = field(init=False, default=False, repr=False)
    _load_lock: asyncio.Lock = field(init=False, repr=False)
    _decode_lock: asyncio.Lock = field(init=False, repr=False)
    _session_handoff_tail: asyncio.Event | None = field(init=False, default=None, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)
    _close_started: bool = field(init=False, default=False, repr=False)
    _close_complete: asyncio.Event = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sample_rate_hz != LOCAL_ASR_SAMPLE_RATE_HZ:
            raise ValueError(f"sample_rate_hz must be {LOCAL_ASR_SAMPLE_RATE_HZ}")
        if self.num_threads != 2:
            raise ValueError("num_threads must be 2")
        if self.active_decode_timeout_s <= 0:
            raise ValueError("active_decode_timeout_s must be > 0")
        if self.pending_ttl_s <= 0:
            raise ValueError("pending_ttl_s must be > 0")
        self._load_lock = asyncio.Lock()
        self._decode_lock = asyncio.Lock()
        self._close_complete = asyncio.Event()

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession:
        await self._ensure_recognizer()
        if self._closed:
            raise RuntimeError("Local STT backend is closed")
        session = LocalOfflineSTTSession(
            backend=self,
            decode_start_after=self._session_handoff_tail,
            projection=projection,
        )
        self._session_handoff_tail = session.handoff_complete_event
        return session

    async def open_isolated_session(self, *, projection: STTSessionProjection) -> STTBackendSession:
        await self._ensure_recognizer()
        if self._closed:
            raise RuntimeError("Local STT backend is closed")
        return LocalOfflineSTTSession(backend=self, projection=projection)

    async def reconfigure_session_options(self, options: LocalASRSessionOptions) -> None:
        self.language_hint = options.language_hint

    async def close(self) -> None:
        if self._close_started:
            await asyncio.shield(self._close_complete.wait())
            return
        self._close_started = True
        self._close_complete.clear()
        self._closed = True
        cleanup_cancelled = False
        try:
            while True:
                try:
                    async with self._decode_lock:
                        async with self._load_lock:
                            if self._recognizer is not None:
                                await self._close_resource(self._recognizer)
                            self._recognizer = None
                            self._session_handoff_tail = None
                    break
                except asyncio.CancelledError:
                    current_task = asyncio.current_task()
                    if current_task is None or not current_task.cancelling():
                        raise
                    cleanup_cancelled = True
        finally:
            if self._recognizer is not None:
                self._close_started = False
            self._close_complete.set()
        if cleanup_cancelled:
            raise asyncio.CancelledError

    async def _ensure_recognizer(self) -> object:
        if self._closed:
            raise RuntimeError("Local STT backend is closed")
        if self._recognizer is not None and not self._failed_recognizer:
            return self._recognizer

        async with self._load_lock:
            if self._closed:
                raise RuntimeError("Local STT backend is closed")
            if self._recognizer is not None and not self._failed_recognizer:
                return self._recognizer
            if self._failed_recognizer:
                if self._recognizer is not None:
                    await self._close_resource(self._recognizer)
                self._recognizer = None
                self._failed_recognizer = False
            await run_owned_thread_call(self._validate_runtime_assets)
            if self._closed:
                raise RuntimeError("Local STT backend is closed")
            recognizer = await self._load_resource()
            if self._closed:
                await self._close_resource(recognizer)
                raise RuntimeError("Local STT backend is closed")
            self._recognizer = recognizer
            return recognizer

    def _validate_runtime_assets(self) -> None:
        validate_local_stt_runtime_ready(
            self.model_dir,
            manifest=load_local_stt_asset_manifest(self.model_id),
        )

    async def _load_resource(self) -> object:
        raise NotImplementedError

    async def _close_resource(self, resource: object) -> None:
        _ = resource

    async def decode_pcm16le(self, pcm16le: bytes) -> str:
        return await self.decode_f32(pcm16le_bytes_to_float32(pcm16le))

    async def decode_f32(self, samples_f32: np.ndarray) -> str:
        async with self._decode_lock:
            return await self._decode_owned(samples_f32)

    async def decode_command_f32(self, samples_f32: np.ndarray, terms: tuple[str, ...]) -> str:
        return await self.decode_f32(samples_f32)

    async def _decode_owned(self, samples_f32: np.ndarray) -> str:
        raise NotImplementedError

    def decode_failure_retryable(self, error: BaseException | None) -> bool:
        return False


@dataclass(slots=True)
class LocalOfflineSTTSession(STTBackendSession):
    backend: LocalOfflineSTTBackend
    decode_start_after: asyncio.Event | None = field(default=None, repr=False)
    projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION
    command_terms: tuple[str, ...] = field(init=False, default=(), repr=False)
    _buffer_f32: list[np.ndarray] = field(init=False, repr=False)
    _continuation: SegmentContinuation | None = field(init=False, default=None, repr=False)
    _continuation_audio: LocalContinuationAudio = field(init=False, repr=False)
    _event_projection: STTSessionEventProjection = field(init=False, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)
    _stopping: bool = field(init=False, default=False, repr=False)
    _closed_event_enqueued: bool = field(init=False, default=False, repr=False)
    _utterances: int = field(init=False, default=0, repr=False)
    _total_audio_ms: float = field(init=False, default=0.0, repr=False)
    _total_inference_ms: float = field(init=False, default=0.0, repr=False)
    _total_rtf: float = field(init=False, default=0.0, repr=False)
    _recent_rtf: float | None = field(init=False, default=None, repr=False)
    _summary_logged: bool = field(init=False, default=False, repr=False)
    _decode_coordinator: LocalDecodeCoordinator = field(init=False, repr=False)
    _preview_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _preview_result: LocalPreviewResult = field(
        init=False, default_factory=LocalPreviewResult, repr=False
    )
    _events_started: bool = field(init=False, default=False, repr=False)
    _failure_handoff_safe: bool = field(init=False, default=False, repr=False)
    _handoff_complete: asyncio.Event = field(init=False, repr=False)
    _close_complete: asyncio.Event = field(init=False, repr=False)
    _scoped_job_identities: dict[int, STTProviderTurnIdentity] = field(
        init=False, default_factory=dict, repr=False
    )
    _retired_scoped_job_sequences: set[int] = field(init=False, default_factory=set, repr=False)
    _scoped_watchdogs: dict[int, asyncio.Task[None]] = field(
        init=False, default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        self._buffer_f32 = []
        self._continuation_audio = LocalContinuationAudio(self.backend.sample_rate_hz)
        self._event_projection = STTSessionEventProjection(
            self.projection,
            allows_sealed_turn_overlap=True,
        )
        self._handoff_complete = asyncio.Event()
        self._close_complete = asyncio.Event()
        self._decode_coordinator = LocalDecodeCoordinator(
            owner_name=f"{self.backend.provider_id}-session",
            sample_rate_hz=self.backend.sample_rate_hz,
            decode=self._decode_samples,
            on_completion=self._handle_decode_completion,
            on_failure=self._handle_decode_failure,
            on_expired=self._handle_decode_expired,
            preserve_queued_after_failure=self._preserve_queued_after_failure,
            on_backlog_warning=self._log_decode_backlog_warning,
            start_after=self.decode_start_after,
            pending_ttl_s=self.backend.pending_ttl_s,
            clock=self.backend.decode_clock,
            queue_clock=self.backend.queue_clock,
        )

    @property
    def handoff_complete_event(self) -> asyncio.Event:
        return self._handoff_complete

    @property
    def allows_sealed_turn_overlap(self) -> bool:
        return True

    async def send_audio(self, pcm16le: bytes) -> None:
        if self._closed or self._stopping or not self._decode_coordinator.accepting:
            return
        samples = pcm16le_bytes_to_float32(pcm16le)
        if samples.size:
            self._buffer_f32.append(samples)

    async def send_audio_f32(self, samples_f32: np.ndarray) -> None:
        if self._closed or self._stopping or not self._decode_coordinator.accepting:
            return
        samples = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        self._buffer_f32.append(samples.copy())

    def use_command_terms(self, terms: tuple[str, ...]) -> None:
        self.command_terms = terms

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        if self._closed or self._stopping or not self._decode_coordinator.accepting:
            raise RuntimeError("local STT session is unavailable")
        self._event_projection.begin(request)
        self._buffer_f32.clear()
        self._continuation = None
        self._preview_result.clear()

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
        await self.send_audio(pcm16le)
        self._event_projection.payload_written(identity, payload_sequence)

    async def send_turn_audio_f32(
        self, identity: STTProviderTurnIdentity, samples: np.ndarray, *, payload_sequence: int
    ) -> None:
        self._event_projection.validate_payload(identity, payload_sequence)
        self._buffer_f32.append(samples)
        self._event_projection.payload_written(identity, payload_sequence)

    def request_preview(
        self, identity: STTProviderTurnIdentity, *, budget_ms: int, attempt: int = 1
    ) -> None:
        if self._preview_task is not None and not self._preview_task.done():
            return
        self._preview_task = asyncio.create_task(
            self._decode_preview(identity, budget_ms, attempt),
            name=f"{self.backend.provider_id}-preview",
        )

    def _buffered_samples(self) -> np.ndarray:
        if not self._buffer_f32:
            return np.empty((0,), dtype=np.float32)
        if len(self._buffer_f32) == 1:
            return self._buffer_f32[0]
        return np.concatenate(self._buffer_f32)

    async def _decode_preview(
        self, identity: STTProviderTurnIdentity, budget_ms: int, attempt: int
    ) -> None:
        projection = self._event_projection
        if (
            self._closed
            or self._stopping
            or projection.active_identity != identity
            or projection.sealed
            or not projection.is_current(identity)
            or not self._decode_coordinator.accepting
            or self._decode_coordinator.pending_jobs
            or (self.decode_start_after is not None and not self.decode_start_after.is_set())
            or self.backend._decode_lock.locked()
            or self.backend._failed_recognizer
            or not self._buffer_f32
        ):
            return
        rtf = self._recent_rtf if self._recent_rtf is not None else 0.08
        if not self.backend.supports_decode_cancellation:
            if projection.channel == "peer" and self._recent_rtf is not None:
                budget_ms = min(budget_ms, ListenDeliveryController.FIVE_SECOND_PAUSE_MS)
            budget_ms -= 24
        samples_count = sum(block.size for block in self._buffer_f32)
        if rtf * samples_count * 1000 > self.backend.sample_rate_hz * budget_ms:
            return
        samples = self._buffered_samples()
        self._buffer_f32[:] = [samples]
        started_at = self.backend.decode_clock()
        try:
            text = await self.backend.decode_f32(samples)
        except (RuntimeError, OSError) as exc:
            logger.warning(
                "Local preview skipped: %s (%s)", self.backend.provider_id, type(exc).__name__
            )
            return
        if projection.channel == "self":
            audio_ms = _sample_count_duration_ms(samples.size, self.backend.sample_rate_hz)
            inference_ms = (self.backend.decode_clock() - started_at) * 1000.0
            self._observe_decode_speed(inference_ms / audio_ms)
            if projection.active_identity == identity:
                self._preview_result.finish(
                    LocalPreviewText(
                        identity,
                        attempt,
                        text.strip(),
                        audio_ms=audio_ms,
                        inference_ms=inference_ms,
                    )
                )
        if not self._stopping:
            projection.put_local_preview(identity, text, attempt=attempt)

    def confirm_preview(self, identity: STTProviderTurnIdentity, *, attempt: int) -> None:
        self._preview_result.confirm(identity, attempt)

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
        if self._preview_task is not None and self.backend.supports_decode_cancellation:
            self._preview_task.cancel()
        samples_f32 = self._buffered_samples()
        self._buffer_f32.clear()
        joined = self._continuation_audio.seal(
            identity.segment.segment_id, samples_f32, self._continuation
        )
        self._continuation = None
        preview = self._preview_result.confirmed
        if preview is not None and joined is None:
            self._record_decode(preview.audio_ms, preview.inference_ms, result="early")
            self._terminalize_scoped(
                identity, outcome="final", text=preview.text, from_preview=True
            )
            return
        job = self._decode_coordinator.enqueue_job(
            samples_f32 if joined is None else joined.audio, copy_samples=False, joined=joined
        )
        if job is None:
            self._terminalize_scoped(
                identity,
                outcome="failed",
                failure_reason="local_decode_unavailable",
                retire=True,
            )
            return
        self._scoped_job_identities[job.sequence] = identity
        watchdog = asyncio.create_task(
            self._watch_scoped_decode(job.sequence, identity),
            name=f"{self.backend.provider_id}-scoped-decode-timeout",
        )
        self._scoped_watchdogs[job.sequence] = watchdog

    async def _watch_scoped_decode(
        self,
        sequence: int,
        identity: STTProviderTurnIdentity,
    ) -> None:
        try:
            await asyncio.sleep(self.backend.active_decode_timeout_s)
        except asyncio.CancelledError:
            return
        self._scoped_watchdogs.pop(sequence, None)
        owner = self._scoped_job_identities.pop(sequence, None)
        if owner == identity:
            self._retired_scoped_job_sequences.add(sequence)
        if owner == identity:
            self._terminalize_scoped(
                identity,
                outcome="failed",
                failure_reason="local_decode_timeout",
                retire=True,
            )

    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None:
        self._event_projection.require_open(identity)
        if self._preview_task is not None and self.backend.supports_decode_cancellation:
            self._preview_task.cancel()
        self._buffer_f32.clear()
        retired_sequences = {
            sequence for sequence, owner in self._scoped_job_identities.items() if owner == identity
        }
        self._retired_scoped_job_sequences.update(retired_sequences)
        for sequence in retired_sequences:
            self._scoped_job_identities.pop(sequence, None)
            if self._decode_coordinator.discard_pending(sequence):
                self._retired_scoped_job_sequences.discard(sequence)
            watchdog = self._scoped_watchdogs.pop(sequence, None)
            if watchdog is not None:
                watchdog.cancel()
        self._terminalize_scoped(
            identity,
            outcome="cancelled",
            failure_reason=reason,
        )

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
        failure_reason: str | None = None,
        retire: bool = False,
        exception: BaseException | None = None,
        continued_segment_ids: tuple[UUID, ...] = (),
        from_preview: bool = False,
    ) -> None:
        if not self._event_projection.can_terminal(identity):
            return
        authority = "authoritative" if outcome in ("final", "empty") else "none"
        if outcome == "degraded":
            authority = "degraded"
        should_retire = retire or outcome in ("failed", "cancelled")
        self._event_projection.terminal(
            STTProviderTurnTerminal(
                identity=identity,
                outcome=outcome,
                text=text,
                final_language_runs=final_language_runs,
                text_authority=authority,
                failure_reason=failure_reason,
                epoch_disposition="retire" if should_retire else "reuse",
                channel_availability=(
                    STTChannelAvailability.CONTINUE
                    if outcome == "expired"
                    else STTChannelAvailability.UNAVAILABLE
                ),
                failure_retryable=self.backend.decode_failure_retryable(exception),
                failure_resource_id=getattr(exception, "failure_resource_id", None),
                continued_segment_ids=continued_segment_ids,
                from_preview=from_preview,
                failure_diagnostics=(
                    recognition_failure_diagnostics(
                        exception,
                        provider=self.backend.provider_id,
                        channel=self._event_projection.channel
                        or self.backend.stream_label
                        or "unknown",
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
        if self._closed or self._stopping or not self._decode_coordinator.accepting:
            return

        samples_f32 = (
            np.concatenate(self._buffer_f32)
            if self._buffer_f32
            else np.empty((0,), dtype=np.float32)
        )
        self._buffer_f32.clear()
        self._decode_coordinator.enqueue(samples_f32)

    async def _decode_samples(self, samples_f32: np.ndarray) -> str:
        if self.command_terms:
            return await self.backend.decode_command_f32(samples_f32, self.command_terms)
        return await self.backend.decode_f32(samples_f32)

    def _observe_decode_speed(self, rtf: float) -> None:
        self._recent_rtf = rtf if self._recent_rtf is None else (self._recent_rtf + rtf) / 2

    def _record_decode(
        self, audio_ms: float, inference_ms: float, *, result: str, queue_wait_ms: float = 0.0
    ) -> None:
        self._utterances += 1
        self._total_audio_ms += audio_ms
        self._total_inference_ms += inference_ms
        self._total_rtf += inference_ms / audio_ms
        self._log_attempt(
            audio_ms=audio_ms,
            inference_ms=inference_ms,
            queue_wait_ms=queue_wait_ms,
            result=result,
        )

    async def _handle_decode_completion(self, completion: LocalDecodeCompletion) -> None:
        text = completion.text
        audio_ms = completion.job.audio_ms
        inference_ms = completion.inference_ms
        if audio_ms > 0:
            self._observe_decode_speed(inference_ms / audio_ms)
            self._record_decode(
                audio_ms, inference_ms, result="success", queue_wait_ms=completion.queue_wait_ms
            )
        sequence = completion.job.sequence
        joined = completion.job.joined
        if (
            joined is not None
            and sequence in self._scoped_job_identities
            and not joined.accepts(text)
        ):
            text = await self._decode_samples(joined.own_audio)
            joined = None
        retired_scoped = sequence in self._retired_scoped_job_sequences
        self._retired_scoped_job_sequences.discard(sequence)
        identity = self._scoped_job_identities.pop(sequence, None)
        if identity is None and not retired_scoped:
            self._event_projection.put_legacy(STTBackendTranscriptEvent(text=text, is_final=True))
        watchdog = self._scoped_watchdogs.pop(completion.job.sequence, None)
        if watchdog is not None:
            watchdog.cancel()
        if identity is not None:
            if text:
                self._terminalize_scoped(
                    identity,
                    outcome="final",
                    text=text,
                    continued_segment_ids=joined.segment_ids if joined is not None else (),
                )
            else:
                self._terminalize_scoped(identity, outcome="empty")

    def _preserve_queued_after_failure(self, job: LocalDecodeJob) -> bool:
        return (
            job.sequence in self._scoped_job_identities
            or job.sequence in self._retired_scoped_job_sequences
        )

    async def _handle_decode_failure(self, failure: LocalDecodeFailure) -> None:
        if failure.job.audio_ms > 0:
            self._log_attempt(
                audio_ms=failure.job.audio_ms,
                inference_ms=failure.inference_ms,
                queue_wait_ms=failure.queue_wait_ms,
                result="failure",
            )
        retired_jobs = (failure.job, *failure.discarded_jobs)
        legacy_failure = False
        for job in retired_jobs:
            retired_scoped = job.sequence in self._retired_scoped_job_sequences
            self._retired_scoped_job_sequences.discard(job.sequence)
            identity = self._scoped_job_identities.pop(job.sequence, None)
            watchdog = self._scoped_watchdogs.pop(job.sequence, None)
            if watchdog is not None:
                watchdog.cancel()
            if identity is None and not retired_scoped:
                legacy_failure = True
                self._event_projection.put_legacy(STTBackendTranscriptEvent(text="", is_final=True))
            else:
                self._terminalize_scoped(
                    identity,
                    outcome="failed",
                    failure_reason="local_decode_failed",
                    exception=failure.error,
                    retire=True,
                )
        if legacy_failure:
            self._failure_handoff_safe = True
            self._event_projection.put_legacy(failure.error)

    async def _handle_decode_expired(self, expired: LocalDecodeExpired) -> None:
        sequence = expired.job.sequence
        retired_scoped = sequence in self._retired_scoped_job_sequences
        self._retired_scoped_job_sequences.discard(sequence)
        identity = self._scoped_job_identities.pop(sequence, None)
        if identity is None and not retired_scoped:
            self._event_projection.put_legacy(STTBackendTranscriptEvent(text="", is_final=True))
        watchdog = self._scoped_watchdogs.pop(expired.job.sequence, None)
        if watchdog is not None:
            watchdog.cancel()
        if identity is not None:
            self._terminalize_scoped(
                identity,
                outcome="expired",
                failure_reason=expired.reason,
            )

    def _log_decode_backlog_warning(self, backlog: LocalDecodeBacklog) -> None:
        logger.warning(
            "%s Decode backlog is unexpectedly high: pending_jobs=%s buffered_audio_ms=%.1f threshold=%s",
            _log_prefix(self.backend.provider_id, self.backend.stream_label),
            backlog.pending_jobs,
            backlog.buffered_audio_ms,
            backlog.warning_threshold,
        )

    async def stop(self) -> None:
        self._stopping = True
        await self._decode_coordinator.stop()
        self._log_summary_once()
        await self.close()

    async def abort_for_toggle_off(self) -> None:
        self._stopping = True
        self._buffer_f32.clear()
        await self.close()

    async def close(self) -> None:
        if self._closed:
            await asyncio.shield(self._close_complete.wait())
            return
        self._closed = True
        self._buffer_f32.clear()
        self._continuation_audio.clear()
        identities = self._event_projection.identities
        for index, identity in enumerate(identities):
            self._terminalize_scoped(
                identity,
                outcome="failed",
                failure_reason="session_closed",
                retire=index == 0,
            )
        try:
            if self._decode_coordinator.pending_jobs:
                logger.info(
                    "%s Decode cancellation requested: pending_jobs=%s buffered_audio_ms=%.1f",
                    _log_prefix(self.backend.provider_id, self.backend.stream_label),
                    self._decode_coordinator.pending_jobs,
                    self._decode_coordinator.buffered_audio_ms,
                )
            if self._preview_task is not None:
                self._preview_task.cancel()
                await asyncio.gather(self._preview_task, return_exceptions=True)
            await self._decode_coordinator.close()
        finally:
            self._log_summary_once()
            if not self._closed_event_enqueued:
                self._closed_event_enqueued = True
                self._event_projection.close()
            if not self._events_started:
                self._handoff_complete.set()
            self._close_complete.set()

            for watchdog in self._scoped_watchdogs.values():
                watchdog.cancel()
            self._scoped_watchdogs.clear()
            self._retired_scoped_job_sequences.clear()

    async def events(self) -> AsyncIterator[STTBackendTranscriptEvent]:
        self._events_started = True
        try:
            async for event in self._event_projection.events():
                yield event
        except BaseException:
            if self._failure_handoff_safe:
                self._handoff_complete.set()
            raise
        else:
            self._handoff_complete.set()

    def _log_summary_once(self) -> None:
        if self._summary_logged or self._utterances == 0:
            return
        self._summary_logged = True
        weighted_total_rtf = (
            self._total_inference_ms / self._total_audio_ms if self._total_audio_ms > 0 else 0.0
        )
        mean_rtf = self._total_rtf / self._utterances if self._utterances > 0 else 0.0
        logger.info(
            "%s Session summary: utterances=%s total_audio_ms=%.1f total_inference_ms=%.1f weighted_total_rtf=%.3f mean_rtf=%.3f",
            _log_prefix(self.backend.provider_id, self.backend.stream_label),
            self._utterances,
            self._total_audio_ms,
            self._total_inference_ms,
            weighted_total_rtf,
            mean_rtf,
        )

    def _log_attempt(
        self,
        *,
        audio_ms: float,
        inference_ms: float,
        queue_wait_ms: float,
        result: str,
    ) -> None:
        rtf = inference_ms / audio_ms
        message = (
            f"[{'Self' if self.backend.stream_label == 'self' else 'Peer'} · Recognition] · "
            f"Audio {audio_ms / 1000.0:.2f} s · "
            f"Decode {inference_ms / 1000.0:.2f} s · "
            f"RTF {rtf:.3f} · Result {result}"
        )
        if queue_wait_ms >= 0:
            message = f"{message} · Queue {queue_wait_ms / 1000.0:.2f} s"
        sink = self.backend.attempt_log_sink
        if sink is not None:
            sink(message, logging.INFO)
            return
        logger.info(message)
