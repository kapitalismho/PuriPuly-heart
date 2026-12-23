from __future__ import annotations

import asyncio
import inspect
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Literal, Protocol, cast
from uuid import UUID

from puripuly_heart.config.resolved import vad_exit_threshold
from puripuly_heart.core.audio.gate import DirectCaptureGate, VrcMicAudioGate
from puripuly_heart.core.audio.ownership import (
    SELF_RETAINED_AUDIO_CAPACITY_BYTES,
    SELF_RETAINED_AUDIO_CAPACITY_SAMPLE_EQUIVALENTS,
    AudioRetentionBinding,
    AudioRetentionBudget,
    AudioSegmentSettingsSnapshot,
    AudioSegmentTerminalReceipt,
    CaptureStreamInput,
    OwnedStreamInput,
    OwnedVadEvent,
    PeerAudioSegmentLedger,
)
from puripuly_heart.core.audio.source import AudioSourceOpenFailure
from puripuly_heart.core.diagnostics import (
    current_diagnostic_operation,
    emit_failure,
    exception_diagnostics,
)
from puripuly_heart.core.error_messages import stt_failure_report
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    ProviderRuntimeAttachment,
    ProviderRuntimeBuildRequest,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import wait_for_owned_future
from puripuly_heart.core.peer_sharing.sender import SelfSourceCapture, SelfSourceSender
from puripuly_heart.core.runtime.direct_voice_capture import (
    DIRECT_VOICE_PROVIDER_ID,
    DirectVoiceCapture,
    DirectVoiceCaptureFactory,
)
from puripuly_heart.core.self_capture import (
    SelfCaptureAdmissionPort,
    SelfCaptureAdmissionStatus,
    SelfCaptureDiagnostic,
    SelfCaptureDiagnosticEvent,
    SelfCaptureFailureReason,
    SelfCaptureIngressError,
    SelfCaptureProviderMutation,
    SelfCaptureProviderMutationStatus,
    SelfCaptureProviderPort,
    SelfCaptureProviderStatus,
    SelfCaptureSessionConfig,
    SelfCaptureSessionSnapshot,
    SelfCaptureSessionState,
    SelfCaptureTerminalFailureHandler,
)
from puripuly_heart.core.stt.backend import (
    STTChannelAvailability,
    STTProviderInputTerminal,
    STTProviderTurnTerminal,
)
from puripuly_heart.core.stt.diagnostics import recognition_cause
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart, VadGating
from puripuly_heart.domain.recognition import RecognitionStreamIdentity

logger = logging.getLogger(__name__)

SelfCaptureProviderRequestFactory = Callable[[SelfCaptureSessionConfig, bool], object]
SelfCaptureSourceFactory = Callable[[SelfCaptureSessionConfig], Awaitable[object] | object]
SelfCaptureVadFactory = Callable[[SelfCaptureSessionConfig], object]
SelfCaptureAudioLoop = Callable[..., Awaitable[None]]
SelfCaptureStateChanged = Callable[[SelfCaptureSessionSnapshot], object]
SelfCaptureDiagnosticSink = Callable[[SelfCaptureDiagnostic], object]


class _VadSink(Protocol):
    async def handle_vad_event(self, event: object) -> None: ...
    async def handle_stream_input(self, event: OwnedStreamInput) -> None: ...
    async def handle_source_segment_retired(self, receipt: AudioSegmentTerminalReceipt) -> None: ...
    async def observe_source_activity(
        self,
        *,
        speech_observed: bool,
        observed_at_monotonic_s: float,
    ) -> None: ...

    async def observe_pending_source_work(self, *, pending: bool) -> None: ...
    async def reject_owned_segment(
        self,
        event: OwnedVadEvent,
        *,
        reason: str,
        outcome: str,
    ) -> None: ...

    async def fail_owned_segment(
        self,
        event: OwnedVadEvent,
        *,
        reason: str,
    ) -> None: ...


@dataclass(slots=True)
class _CaptureGeneration:
    value: int


@dataclass(slots=True)
class _UnsentRecognitionSegment:
    start: OwnedVadEvent
    sealed_at_monotonic_s: float | None = None
    expiry_task: asyncio.Task[None] | None = None


class _GenerationGuardedVadSink:
    max_retained_samples = 2_880_000
    max_control_events = 32
    max_wholly_unsent_segments = 8
    wholly_unsent_ttl_s = 12.0

    def __init__(
        self,
        *,
        sink: object,
        owner: "SelfCaptureSessionOwner",
        capture_generation: _CaptureGeneration,
        ledger: PeerAudioSegmentLedger,
        retention_budget: AudioRetentionBudget,
    ) -> None:
        self.sink = sink
        self.owner = owner
        self.capture_generation = capture_generation
        self.ledger = ledger
        self.retention_budget = retention_budget
        self._queue: deque[OwnedVadEvent | OwnedStreamInput] = deque()
        self._retained_samples = 0
        self._control_events = 0
        self._stream_drop_pending = False
        self._wake = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._closing = False
        self._rejected_segment_ids: set[UUID] = set()
        self._unsent_segments: dict[UUID, _UnsentRecognitionSegment] = {}

    def __getattr__(self, name: str) -> object:
        return getattr(self.sink, name)

    @property
    def retained_samples(self) -> int:
        return self._retained_samples

    async def observe_source_activity(
        self,
        *,
        speech_observed: bool,
        observed_at_monotonic_s: float,
    ) -> None:
        if not self.owner.is_current_generation(self.capture_generation.value):
            return
        observe = getattr(self.sink, "observe_source_activity", None)
        if callable(observe):
            await observe(
                speech_observed=speech_observed,
                observed_at_monotonic_s=observed_at_monotonic_s,
            )

    async def _observe_pending_source_work(self, pending: bool) -> None:
        if not self.owner.is_current_generation(self.capture_generation.value):
            return
        observe = getattr(self.sink, "observe_pending_source_work", None)
        if callable(observe):
            await observe(pending=pending)

    async def handle_stream_input(self, event: CaptureStreamInput) -> None:
        if not self.owner.is_current_generation(self.capture_generation.value):
            return
        source_capture = self.owner.source_capture
        if event.boundary_reason == "command_pause":
            if (
                source_capture is not None
                and source_capture.can_resume_stream
                and self.ledger.current_open_segment_id is None
            ):
                return
            event = replace(event, boundary_reason="source_discontinuity")
        if source_capture is not None:
            source_capture.observe_input(event)
        qwen_discontinuity = (
            self.ledger.settings.provider_id == "qwen_audio"
            and event.boundary_reason == "source_discontinuity"
        )
        if self.ledger.settings.provider_id not in {"gemini_transcribe", "rolling_free"}:
            if not qwen_discontinuity:
                return
            event = replace(event, chunk=event.chunk[:0], capture=())
            self._closing = True
            if self._worker is not None and not self._worker.done():
                self._worker.cancel()
        if not qwen_discontinuity:
            if self._worker is None:
                self._worker = asyncio.create_task(self._run(), name="self-vad-dispatch")
            elif self._worker.done():
                await self._worker
                raise RuntimeError("self VAD dispatch worker stopped")
        if event.capture:
            self.owner._current_stream_capture_epoch = event.capture[-1].capture_epoch
        elif event.boundary_reason == "source_discontinuity":
            self.owner._current_stream_capture_epoch = None
        capture_epoch = self.owner._current_stream_capture_epoch
        owned = OwnedStreamInput(
            event=event,
            ledger=self.ledger,
            settings=self.ledger.settings,
            activation_generation=self.capture_generation.value,
            self_source=source_capture,
            at_self_turn_boundary=self.ledger.current_open_segment_id is None,
            retention=AudioRetentionBinding(
                budget=self.retention_budget,
                dispatcher_owner=object(),
            ),
            is_current=lambda: (
                self.owner.is_current_generation(self.capture_generation.value)
                and (
                    event.boundary_reason is not None
                    or self.owner._current_stream_capture_epoch == capture_epoch
                )
            ),
        )
        if qwen_discontinuity:
            try:
                await cast(_VadSink, self.sink).handle_stream_input(owned)
            finally:
                retired = await self.abort()
                self._worker = None
                self._closing = False
                if self.owner.is_current_generation(self.capture_generation.value):
                    for receipt in retired:
                        await cast(_VadSink, self.sink).handle_source_segment_retired(receipt)
            return
        samples = self._event_retained_sample_equivalents(event)
        if samples and self._stream_drop_pending:
            return
        if samples:
            if (
                self._retained_samples + samples > self.max_retained_samples
                or not self.retention_budget.try_reserve(
                    owned.retention.dispatcher_owner,
                    self._event_retained_bytes(event),
                    sample_equivalents=samples,
                )
            ):
                self._stream_drop_pending = True
                await self.handle_stream_input(
                    CaptureStreamInput(
                        chunk=event.chunk[:0],
                        capture=(),
                        boundary_reason="source_discontinuity",
                    )
                )
                return
            self._retained_samples += samples
        else:
            self._control_events += 1
            if self._control_events > self.max_control_events:
                self._control_events -= 1
                return
        self._queue.append(owned)
        await self._observe_pending_source_work(
            any(isinstance(item, OwnedVadEvent) for item in self._queue)
        )
        self._wake.set()
        await asyncio.sleep(0)

    async def handle_vad_event(self, event: object) -> None:
        if not self.owner.is_current_generation(self.capture_generation.value):
            return
        if not hasattr(event, "utterance_id"):
            await cast(_VadSink, self.sink).handle_vad_event(event)
            return
        event_segment_id = cast(UUID, getattr(event, "utterance_id"))
        if event_segment_id in self._rejected_segment_ids:
            if isinstance(event, SpeechEnd):
                self._rejected_segment_ids.discard(event_segment_id)
            return
        if self.ledger.is_segment_terminal(event_segment_id):
            return
        observed = self.ledger.observe_vad_event(
            event,
            now_monotonic_s=asyncio.get_running_loop().time(),
        )
        source_capture = self.owner.source_capture
        if source_capture is not None:
            source_capture.observe_vad(event)
        owned = replace(
            observed,
            self_source=source_capture,
            retention=AudioRetentionBinding(
                budget=self.retention_budget,
                dispatcher_owner=object(),
            ),
        )
        retained_bytes = self._event_retained_bytes(event)
        retained_sample_equivalents = self._event_retained_sample_equivalents(event)
        if isinstance(event, SpeechStart):
            self._stream_drop_pending = False
            await self._admit_unsent_segment(owned)
        if retained_sample_equivalents:
            await self._reclaim_unsent_for_samples(retained_sample_equivalents)
            if event_segment_id in self._rejected_segment_ids:
                return
            if self._retained_samples + retained_sample_equivalents > self.max_retained_samples:
                await self._fail_current_recognition(owned, "buffer_exhausted")
                return
            if not await self._reserve_dispatch_retention(
                owned,
                retained_bytes,
                retained_sample_equivalents,
            ):
                await self._fail_current_recognition(owned, "buffer_exhausted")
                return
            self._retained_samples += retained_sample_equivalents
        else:
            self._control_events += 1
            if self._control_events > self.max_control_events:
                self._control_events -= 1
                await self._fail_current_recognition(
                    owned,
                    "self_recognition_control_capacity_exhausted",
                )
                return
        self._queue.append(owned)
        if isinstance(event, SpeechEnd):
            self._arm_unsent_expiry(owned)
        await self._observe_pending_source_work(True)
        worker = self._worker
        if worker is None:
            self._worker = asyncio.create_task(self._run(), name="self-vad-dispatch")
        elif worker.done():
            await worker
            raise RuntimeError("self VAD dispatch worker stopped")
        self._wake.set()
        await asyncio.sleep(0)

    async def finish(self) -> None:
        self._closing = True
        self._wake.set()
        worker = self._worker
        if worker is not None:
            await worker

    async def abort(self) -> tuple[AudioSegmentTerminalReceipt, ...]:
        worker = self._worker
        if worker is not None and not worker.done():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        for pending in tuple(self._unsent_segments.values()):
            task = pending.expiry_task
            if task is not None and not task.done():
                task.cancel()
        self._unsent_segments.clear()
        while self._queue:
            self._release_queue_charge(self._queue.popleft())
        self._retained_samples = 0
        self._rejected_segment_ids.clear()
        self._control_events = 0
        return self.ledger.cancel_unfinished(now_monotonic_s=asyncio.get_running_loop().time())

    async def _admit_unsent_segment(self, owned: OwnedVadEvent) -> None:
        while len(self._unsent_segments) >= self.max_wholly_unsent_segments:
            oldest_id = next(iter(self._unsent_segments))
            await self._reject_unsent_segment(
                oldest_id,
                reason="recognition_admission_overload",
            )
        segment_id = owned.segment.identity.segment_id
        self._unsent_segments[segment_id] = _UnsentRecognitionSegment(start=owned)

    def _arm_unsent_expiry(self, owned: OwnedVadEvent) -> None:
        segment_id = owned.segment.identity.segment_id
        pending = self._unsent_segments.get(segment_id)
        if pending is None or pending.expiry_task is not None:
            return
        sealed_at = owned.segment.sealed_at_monotonic_s
        if sealed_at is None:
            sealed_at = asyncio.get_running_loop().time()
        pending.sealed_at_monotonic_s = sealed_at
        pending.expiry_task = asyncio.create_task(
            self._expire_unsent_segment(segment_id, sealed_at),
            name=f"self-recognition-expiry:{segment_id}",
        )

    async def _expire_unsent_segment(
        self,
        segment_id: UUID,
        sealed_at_monotonic_s: float,
    ) -> None:
        deadline = sealed_at_monotonic_s + self.wholly_unsent_ttl_s
        await asyncio.sleep(max(0.0, deadline - asyncio.get_running_loop().time()))
        pending = self._unsent_segments.get(segment_id)
        if pending is None or pending.sealed_at_monotonic_s != sealed_at_monotonic_s:
            return
        await self._reject_unsent_segment(
            segment_id,
            reason="recognition_admission_timeout",
        )

    async def _reclaim_unsent_for_samples(self, sample_count: int) -> None:
        while (
            self._unsent_segments
            and self._retained_samples + sample_count > self.max_retained_samples
        ):
            await self._reject_unsent_segment(
                next(iter(self._unsent_segments)),
                reason="recognition_admission_overload",
            )

    async def _reserve_dispatch_retention(
        self,
        owned: OwnedVadEvent,
        byte_count: int,
        sample_equivalents: int,
    ) -> bool:
        binding = owned.retention
        if binding is None or byte_count == 0:
            return True
        segment_id = owned.segment.identity.segment_id
        while not binding.budget.try_reserve(
            binding.dispatcher_owner,
            byte_count,
            sample_equivalents=sample_equivalents,
        ):
            reclaimable = next(
                (pending_id for pending_id in self._unsent_segments if pending_id != segment_id),
                None,
            )
            if reclaimable is None:
                return False
            await self._reject_unsent_segment(
                reclaimable,
                reason="recognition_admission_overload",
            )
        return True

    @staticmethod
    def _event_retained_bytes(event: object) -> int:
        return sum(
            int(getattr(samples, "nbytes", 0))
            for samples in (
                getattr(event, "pre_roll", None),
                getattr(event, "chunk", None),
            )
            if samples is not None
        )

    @staticmethod
    def _event_retained_sample_equivalents(event: object) -> int:
        return sum(
            int(getattr(samples, "size", 0))
            for samples in (
                getattr(event, "pre_roll", None),
                getattr(event, "chunk", None),
            )
            if samples is not None
        )

    async def _reject_unsent_segment(self, segment_id: UUID, *, reason: str) -> None:
        pending = self._unsent_segments.pop(segment_id, None)
        self._rejected_segment_ids.add(segment_id)
        if pending is None:
            return
        expiry_task = pending.expiry_task
        if (
            expiry_task is not None
            and expiry_task is not asyncio.current_task()
            and not expiry_task.done()
        ):
            expiry_task.cancel()
        retained: deque[OwnedVadEvent | OwnedStreamInput] = deque()
        while self._queue:
            queued = self._queue.popleft()
            if (
                isinstance(queued, OwnedVadEvent)
                and queued.segment.identity.segment_id == segment_id
            ):
                self._release_queue_charge(queued)
            else:
                retained.append(queued)
        self._queue = retained
        self.ledger.terminalize_for_failure(
            segment_id,
            now_monotonic_s=asyncio.get_running_loop().time(),
            failure_reason=reason,
            outcome="expired",
        )
        await cast(_VadSink, self.sink).reject_owned_segment(
            pending.start,
            reason=reason,
            outcome="expired",
        )

    async def _fail_current_recognition(
        self,
        owned: OwnedVadEvent,
        reason: str,
    ) -> None:
        pending = self._unsent_segments.pop(owned.segment.identity.segment_id, None)
        if pending is not None:
            expiry_task = pending.expiry_task
            if expiry_task is not None and not expiry_task.done():
                expiry_task.cancel()
        await cast(_VadSink, self.sink).fail_owned_segment(owned, reason=reason)
        self.ledger.terminalize_for_failure(
            owned.segment.identity.segment_id,
            now_monotonic_s=asyncio.get_running_loop().time(),
            failure_reason=reason,
        )
        self.owner.note_recognition_failure(reason)

    def _release_queue_charge(self, owned: OwnedVadEvent | OwnedStreamInput) -> None:
        event = owned.event
        retained_sample_equivalents = self._event_retained_sample_equivalents(event)
        if retained_sample_equivalents:
            self._retained_samples -= retained_sample_equivalents
        else:
            self._control_events -= 1
        binding = owned.retention
        if binding is not None:
            binding.budget.release(binding.dispatcher_owner)

    async def _run(self) -> None:
        while True:
            if not self._queue:
                if self._closing:
                    return
                self._wake.clear()
                await self._wake.wait()
                continue
            owned = self._queue.popleft()
            event = owned.event
            if isinstance(event, SpeechStart):
                segment_id = owned.segment.identity.segment_id
                pending = self._unsent_segments.pop(segment_id, None)
                if pending is not None:
                    expiry_task = pending.expiry_task
                    if expiry_task is not None and not expiry_task.done():
                        expiry_task.cancel()
            try:
                if self.owner.is_current_generation(self.capture_generation.value):
                    if isinstance(owned, OwnedStreamInput):
                        await cast(_VadSink, self.sink).handle_stream_input(owned)
                    else:
                        await cast(_VadSink, self.sink).handle_vad_event(owned)
            finally:
                self._release_queue_charge(owned)
                await self._observe_pending_source_work(
                    any(isinstance(item, OwnedVadEvent) for item in self._queue)
                )


class SelfCaptureSessionOwner:
    resource_fields = (
        "_source",
        "_vad",
        "_direct_voice",
        "_direct_gate",
        "_loop_task",
        "_transition_task",
        "_vad_dispatch",
        "_fault_tasks",
        "_readiness_scope",
        "_retired_sources",
        "_retention_budget",
        "_generation",
    )
    stop_ingress = "invalidate the generation, cancel the Self loop, and close the source"
    toggle_off_policy = "stop capture ingress before the channel-specific provider release request"
    shutdown_policy = (
        "cancel admission and capture, abort the provider channel, and retry cleanup debt"
    )
    late_callback_rule = "only the current running generation may publish Self VAD events"

    def __init__(
        self,
        *,
        admission: SelfCaptureAdmissionPort,
        provider: SelfCaptureProviderPort,
        provider_request_factory: SelfCaptureProviderRequestFactory,
        source_factory: SelfCaptureSourceFactory,
        vad_factory: SelfCaptureVadFactory,
        run_audio_loop: SelfCaptureAudioLoop,
        vad_sink: object,
        state_changed: SelfCaptureStateChanged | None = None,
        diagnostic_sink: SelfCaptureDiagnosticSink | None = None,
        audio_gate_reset: Callable[[], object] | None = None,
        audio_gate: VrcMicAudioGate | None = None,
        get_direct_voice: DirectVoiceCaptureFactory[SelfCaptureSessionConfig] | None = None,
    ) -> None:
        self._admission = admission
        self._provider = provider
        self._provider_request_factory = provider_request_factory
        self._source_factory = source_factory
        self._vad_factory = vad_factory
        self._run_audio_loop = run_audio_loop
        self._vad_sink = vad_sink
        self._state_changed = state_changed
        self._source_sender: SelfSourceSender | None = None
        self._diagnostic_sink = diagnostic_sink
        self._audio_gate_reset = audio_gate_reset
        self._audio_gate = audio_gate
        self._direct_gate: DirectCaptureGate | None = None
        self._get_direct_voice = get_direct_voice
        self._direct_voice: DirectVoiceCapture | None = None
        self._state = SelfCaptureSessionState.STOPPED
        self._provider_status = SelfCaptureProviderStatus.DETACHED
        self._desired_active = False
        self._generation = 0
        self._generation_operation: tuple[int, dict[str, str | None]] | None = None
        self._intent_generations: dict[asyncio.Task | None, int] = {}
        self._config: SelfCaptureSessionConfig | None = None
        self._attached_scope: tuple[object, ...] | None = None
        self._provider_attachment_token: object | None = None
        self._provider_activation: object | None = None
        self._pending_provider_recoveries: dict[
            SelfCaptureTerminalFailureHandler,
            tuple[tuple[object, ...], object, Exception | None],
        ] = {}
        self._source: object | None = None
        self._vad: object | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._retention_budget = AudioRetentionBudget(
            capacity_bytes=SELF_RETAINED_AUDIO_CAPACITY_BYTES,
            capacity_sample_equivalents=SELF_RETAINED_AUDIO_CAPACITY_SAMPLE_EQUIVALENTS,
        )
        self._capture_generation: _CaptureGeneration | None = None
        self._vad_dispatch: _GenerationGuardedVadSink | None = None
        self._segment_ledgers: deque[PeerAudioSegmentLedger] = deque(maxlen=16)
        self._current_stream_capture_epoch: int | None = None
        self._transition_task: asyncio.Task[None] | None = None
        self._fault_tasks: set[asyncio.Task[None]] = set()
        self._readiness_scope = LifecycleScope("self-capture-readiness")
        self._retired_sources: list[object] = []
        self._failure_reason: SelfCaptureFailureReason | None = None
        self._primary_failure: tuple[int, ErrorDiagnostics] | None = None
        self._diagnostic_delivery_failure: ErrorDiagnostics | None = None
        self._admission_reason: str | None = None
        self._last_cleanup_exception: Exception | None = None
        self._closed = False
        self._state_lock = asyncio.Lock()
        self._activation_lock = asyncio.Lock()

    @property
    def source_capture(self) -> SelfSourceCapture | None:
        return self._source_sender.capture if self._source_sender else None

    def bind_source_sender(self, sender: SelfSourceSender | None) -> None:
        if self._source_sender is sender:
            return
        if self._source_sender is not None:
            self._source_sender.set_capture(None)
        self._source_sender = sender
        self._sync_source_capture()
        if sender is None and isinstance(self._vad, VadGating):
            self._vad.sharing_segments = None

    def _sync_source_capture(self) -> None:
        sender = self._source_sender
        if sender is None:
            return
        if isinstance(self._vad, VadGating):
            self._vad.sharing_segments = sender.sharing_segments
        if (
            self._config is not None
            and self._config.provider_id != DIRECT_VOICE_PROVIDER_ID
            and self.is_current_generation(self._generation)
            and self._provider_status is SelfCaptureProviderStatus.READY
            and self._loop_task is not None
            and not self._loop_task.done()
        ):
            sender.set_capture(self._generation, self._config.provider_id)
        else:
            sender.set_capture(None)

    @property
    def snapshot(self) -> SelfCaptureSessionSnapshot:
        return SelfCaptureSessionSnapshot(
            state=self._state,
            provider_status=self._provider_status,
            desired_active=self._desired_active,
            effective_active=(
                self._state is SelfCaptureSessionState.RUNNING
                and self._loop_task is not None
                and not self._loop_task.done()
            ),
            generation=self._generation,
            provider_id=self._config.provider_id if self._config is not None else None,
            runtime_signature=(
                self._config.runtime_signature if self._config is not None else None
            ),
            failure_reason=self._failure_reason,
            admission_reason=self._admission_reason,
            has_source=self._source is not None,
            has_vad=self._vad is not None,
            has_loop_task=self._loop_task is not None,
            cleanup_debt=len(self._retired_sources),
            closed=self._closed,
            failure_diagnostics=(
                self._primary_failure[1]
                if self._failure_reason is not None and self._primary_failure is not None
                else None
            ),
            source_open_diagnostics=getattr(self._source_factory, "last_open_diagnostics", None),
            source_open_recovered=getattr(self._source_factory, "last_open_recovered", False),
        )

    @property
    def source(self) -> object | None:
        return self._source

    @property
    def cleanup_source(self) -> object | None:
        return self._retired_sources[0] if self._retired_sources else None

    @property
    def vad(self) -> object | None:
        return self._vad

    @property
    def loop_task(self) -> asyncio.Task[None] | None:
        return self._loop_task

    @property
    def current_config(self) -> SelfCaptureSessionConfig | None:
        return self._config

    @property
    def last_cleanup_exception(self) -> Exception | None:
        return self._last_cleanup_exception

    @property
    def diagnostic_delivery_failure(self) -> ErrorDiagnostics | None:
        return self._diagnostic_delivery_failure

    def lifecycle_owner_snapshot(self) -> dict[str, object]:
        return {
            "owner": "SelfCaptureSessionOwner",
            "resource_fields": self.resource_fields,
            "stop_ingress": self.stop_ingress,
            "toggle_off_policy": self.toggle_off_policy,
            "shutdown_policy": self.shutdown_policy,
            "late_callback_rule": self.late_callback_rule,
        }

    def is_current_generation(self, generation: int) -> bool:
        return (
            generation == self._generation
            and self._desired_active
            and self._state is SelfCaptureSessionState.RUNNING
            and self._loop_task is not None
        )

    def is_current_recognition_stream(self, stream: RecognitionStreamIdentity) -> bool:
        config = self._config
        if config is None or stream.channel != "self":
            return False
        settings = self._segment_settings(config)
        return (
            self.is_current_generation(stream.activation_generation)
            and self._current_stream_capture_epoch == stream.capture_epoch
            and stream.settings_scope == settings.recognition_scope
        )

    def _stop_direct_gate(self) -> None:
        if self._direct_gate is not None:
            self._direct_gate.close()
            self._direct_gate = None

    def _advance_generation(self) -> int:
        self._stop_direct_gate()
        if self._direct_voice is not None:
            self._direct_voice.retire()
        self._generation += 1
        return self._generation

    def invalidate_intent(self) -> SelfCaptureSessionSnapshot:
        self._desired_active = False
        self._advance_generation()
        self._notify_state_changed()
        return self.snapshot

    def guard_vad_sink(self, generation: int | None = None) -> object:
        capture_generation = _CaptureGeneration(
            self._generation if generation is None else generation
        )
        config = self._config
        if config is None:
            raise RuntimeError("Self capture configuration is unavailable")
        ledger = PeerAudioSegmentLedger(
            activation_generation=capture_generation.value,
            settings=self._segment_settings(config),
        )
        self._segment_ledgers.append(ledger)
        return _GenerationGuardedVadSink(
            sink=self._vad_sink,
            owner=self,
            capture_generation=capture_generation,
            ledger=ledger,
            retention_budget=self._retention_budget,
        )

    def note_input_terminal(self, terminal: STTProviderInputTerminal) -> None:
        segment = terminal.identity.segment
        if self.source_capture is not None:
            self.source_capture.discard_piece(segment.segment_id)
        for ledger in reversed(self._segment_ledgers):
            snapshot = ledger.segment_snapshot(segment.segment_id)
            if snapshot is None or snapshot.identity != segment:
                continue
            if terminal.outcome == "submitted":
                ledger.terminalize(
                    segment.segment_id,
                    outcome=terminal.outcome,
                    now_monotonic_s=asyncio.get_running_loop().time(),
                    provider_epoch_id=terminal.identity.provider_epoch_id,
                    provider_turn_id=terminal.identity.provider_turn_id,
                    failure_reason=terminal.failure_reason,
                )
            else:
                ledger.terminalize_for_failure(
                    segment.segment_id,
                    outcome=terminal.outcome,
                    now_monotonic_s=asyncio.get_running_loop().time(),
                    provider_epoch_id=terminal.identity.provider_epoch_id,
                    provider_turn_id=terminal.identity.provider_turn_id,
                    failure_reason=terminal.failure_reason or terminal.outcome,
                )
            return

    def note_recognition_terminal(self, terminal: STTProviderTurnTerminal) -> None:
        segment_id = terminal.identity.segment.segment_id
        if self.source_capture is not None:
            self.source_capture.segment_terminal(terminal)
        for ledger in reversed(self._segment_ledgers):
            if not ledger.contains_segment(segment_id):
                continue
            if ledger.current_open_segment_id == segment_id:
                ledger.terminalize_for_failure(
                    segment_id,
                    now_monotonic_s=asyncio.get_running_loop().time(),
                    failure_reason=terminal.failure_reason or terminal.outcome,
                    provider_epoch_id=terminal.identity.provider_epoch_id,
                    provider_turn_id=terminal.identity.provider_turn_id,
                    text_authority=terminal.text_authority,
                    outcome=terminal.outcome,
                )
            else:
                ledger.terminalize(
                    segment_id,
                    outcome=terminal.outcome,
                    now_monotonic_s=asyncio.get_running_loop().time(),
                    provider_epoch_id=terminal.identity.provider_epoch_id,
                    provider_turn_id=terminal.identity.provider_turn_id,
                    text_authority=terminal.text_authority,
                    failure_reason=terminal.failure_reason,
                )
            break
        reason = terminal.failure_reason
        if (
            reason
            and not reason.startswith("recognition_admission_")
            and terminal.outcome not in ("final", "empty", "suppressed", "cancelled")
            and terminal.identity.segment.activation_generation == self._generation
            and terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
        ):
            self.note_recognition_failure(reason, terminal=terminal)

    def note_recognition_failure(
        self,
        reason: str,
        *,
        terminal: STTProviderTurnTerminal | None = None,
    ) -> None:
        if (
            self._closed
            or not self._desired_active
            or self._state is not SelfCaptureSessionState.RUNNING
        ):
            return
        if self._source_sender is not None:
            self._source_sender.set_capture(None)
        generation = self._generation
        failure_reason = (
            SelfCaptureFailureReason.PROVIDER_FAILED
            if reason.startswith("provider_")
            else SelfCaptureFailureReason.SESSION_FAILED
        )
        task = asyncio.create_task(
            self._fault_generation(
                generation,
                failure_reason,
                terminal.failure_diagnostics if terminal is not None else None,
                terminal=terminal,
                recognition_reason=recognition_cause(reason),
            ),
            name=f"SelfCaptureSessionOwner:recognition-fault:{generation}",
        )
        self._fault_tasks.add(task)
        task.add_done_callback(self._on_fault_task_done)

    def mutation_authority(self, task: asyncio.Task | None) -> bool | None:
        generation = self._intent_generations.get(task)
        return generation == self._generation if generation is not None else None

    def pending_mutations(self) -> tuple[bool, ...]:
        return tuple(
            self._desired_active
            for generation in self._intent_generations.values()
            if generation == self._generation
        )

    async def apply_intent(
        self,
        config: SelfCaptureSessionConfig,
        *,
        enabled: bool,
        restart: bool = False,
        force_immediate: bool = False,
        explicit_toggle_off: bool = True,
    ) -> SelfCaptureSessionSnapshot:
        try:
            return await self._apply_intent(
                config,
                enabled=enabled,
                restart=restart,
                force_immediate=force_immediate,
                explicit_toggle_off=explicit_toggle_off,
            )
        finally:
            self._intent_generations.pop(asyncio.current_task(), None)
            self._notify_state_changed()

    async def _apply_intent(
        self,
        config: SelfCaptureSessionConfig,
        *,
        enabled: bool,
        restart: bool = False,
        force_immediate: bool = False,
        explicit_toggle_off: bool = True,
    ) -> SelfCaptureSessionSnapshot:
        async with self._state_lock:
            if self._closed:
                raise RuntimeError("SelfCaptureSessionOwner is closed")
            direct_selected = config.provider_id == DIRECT_VOICE_PROVIDER_ID
            was_direct = (
                self._config is not None and self._config.provider_id == DIRECT_VOICE_PROVIDER_ID
            )
            restart = restart or direct_selected != was_direct
            force_immediate = force_immediate or direct_selected != was_direct
            if (
                self._config is not None
                and self._config.provider_id == "qwen_audio"
                and self._config.runtime_signature != config.runtime_signature
            ):
                restart = True
                force_immediate = True
            if (
                enabled
                and not restart
                and self._desired_active
                and (self._transition_task is None or self._transition_task.done())
                and self._state is SelfCaptureSessionState.RUNNING
                and self._config is not None
                and self._config.capture_signature == config.capture_signature
                and self._config.runtime_signature == config.runtime_signature
                and self._segment_settings(self._config) == self._segment_settings(config)
                and self._capture_generation is not None
                and self._capture_generation.value == self._generation
            ):
                self._config = config
                return self.snapshot
            generation = self._advance_generation()
            restart = restart or direct_selected
            self._intent_generations[asyncio.current_task()] = generation
            self._generation_operation = (generation, current_diagnostic_operation())
            self._primary_failure = None
            self._desired_active = enabled
            if (
                enabled
                and not restart
                and self._state is SelfCaptureSessionState.RUNNING
                and self._config is not None
                and self._config.capture_signature == config.capture_signature
            ):
                self._rebind_capture_generation(generation)
            previous_task = self._transition_task
            transition_task = asyncio.create_task(
                self._apply_generation(
                    generation,
                    config,
                    enabled=enabled,
                    restart=restart,
                    force_immediate=force_immediate,
                    explicit_toggle_off=explicit_toggle_off,
                ),
                name="SelfCaptureSessionOwner:transition",
            )
            self._transition_task = transition_task
            self._emit(
                SelfCaptureDiagnosticEvent.INTENT_CHANGED,
                generation=generation,
            )
            self._notify_state_changed()
        if previous_task is not None and previous_task is not asyncio.current_task():
            if not previous_task.done():
                previous_task.cancel()
            await asyncio.gather(previous_task, return_exceptions=True)
        try:
            await transition_task
        except asyncio.CancelledError:
            if generation == self._generation and not self._closed:
                raise
        finally:
            async with self._state_lock:
                if self._transition_task is transition_task:
                    self._transition_task = None
        return self.snapshot

    def _provider_build_request(
        self,
        config: SelfCaptureSessionConfig,
        warmup: bool,
        generation: int,
    ) -> object:
        request = self._provider_request_factory(config, warmup)
        operation = self._generation_operation
        if isinstance(request, ProviderRuntimeBuildRequest):
            return replace(
                request,
                **(operation[1] if operation is not None and operation[0] == generation else {}),
            )
        return request

    async def _warmup_provider(self, generation: int) -> None:
        operation = self._generation_operation
        await self._provider.warmup(
            **(operation[1] if operation is not None and operation[0] == generation else {})
        )

    async def prepare_provider(
        self,
        config: SelfCaptureSessionConfig,
    ) -> SelfCaptureSessionSnapshot:
        if self._desired_active or self._source is not None or self._loop_task is not None:
            return await self.apply_intent(config, enabled=True)
        async with self._state_lock:
            if self._closed:
                raise RuntimeError("SelfCaptureSessionOwner is closed")
            direct_selected = config.provider_id == DIRECT_VOICE_PROVIDER_ID
            invalidate_qwen = (
                self._config is not None
                and self._config.provider_id == "qwen_audio"
                and self._config.runtime_signature != config.runtime_signature
            )
            generation = self._advance_generation()
            self._generation_operation = (generation, current_diagnostic_operation())
            self._primary_failure = None
            self._failure_reason = None
            if not direct_selected:
                self._config = config
                self._state = SelfCaptureSessionState.STARTING
                self._provider_status = SelfCaptureProviderStatus.PENDING
            self._notify_state_changed()
        async with self._activation_lock:
            if self._is_superseded(generation):
                return self.snapshot
            if direct_selected:
                await self._teardown(
                    generation=generation,
                    target_state=SelfCaptureSessionState.STOPPED,
                    release_mode="abort",
                    preserve_intent=True,
                )
                if not self._is_superseded(generation):
                    self._config = config
                    self._admission_reason = None
                    self._emit(SelfCaptureDiagnosticEvent.PROVIDER_CHANGED, generation=generation)
                    self._notify_state_changed()
                return self.snapshot
            if invalidate_qwen:
                await self._release_provider(mode="abort")
            attachment_token = self._provider_attachment_token
            result: SelfCaptureProviderMutation | None = None
            failure_exception: Exception | None = None
            if self._attached_provider_matches(config):
                result_status = SelfCaptureProviderMutationStatus.APPLIED
                failure_reason = None
            else:
                self._attached_scope = None
                attachment_token = object()
                try:
                    result = await self._provider.replace(
                        self._provider_build_request(config, False, generation),
                        start=False,
                        on_terminal_failure=self._provider_failure_handler(attachment_token),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    result_status = SelfCaptureProviderMutationStatus.FAILED
                    failure_reason = type(exc).__name__
                    failure_exception = exc
                else:
                    result_status = result.status
                    failure_reason = result.reason
            if self._is_superseded(generation):
                return self.snapshot
            if result_status is SelfCaptureProviderMutationStatus.APPLIED:
                self._attached_scope = config.provider_configuration_scope
                self._commit_provider_attachment(attachment_token)
                self._provider_status = SelfCaptureProviderStatus.READY
                self._state = SelfCaptureSessionState.STOPPED
                self._emit(SelfCaptureDiagnosticEvent.PROVIDER_CHANGED, generation=generation)
            elif result_status is SelfCaptureProviderMutationStatus.PENDING:
                self._provider_status = SelfCaptureProviderStatus.PENDING
                self._state = SelfCaptureSessionState.ADMISSION_PENDING
                self._admission_reason = failure_reason
            elif result_status is SelfCaptureProviderMutationStatus.SUPERSEDED:
                self._provider_status = SelfCaptureProviderStatus.DETACHED
                self._state = SelfCaptureSessionState.STOPPED
            else:
                self._provider_status = SelfCaptureProviderStatus.FAILED
                self._state = SelfCaptureSessionState.FAULTED
                self._failure_reason = SelfCaptureFailureReason.PROVIDER_FAILED
                self._emit(
                    SelfCaptureDiagnosticEvent.FAILURE,
                    generation=generation,
                    reason=SelfCaptureFailureReason.PROVIDER_FAILED,
                    detail=failure_reason,
                    failure_code=result.failure_code if result is not None else None,
                    failure_type=result.failure_type if result is not None else failure_reason,
                    failure_stage=result.failure_stage if result is not None else "provider_build",
                    exception=failure_exception,
                    failure_diagnostics=result.failure_diagnostics if result is not None else None,
                )
            self._notify_state_changed()
            return self.snapshot

    async def cancel(self) -> SelfCaptureSessionSnapshot:
        config = self._config
        if config is None:
            async with self._state_lock:
                self._advance_generation()
                self._desired_active = False
                self._state = SelfCaptureSessionState.STOPPED
                self._notify_state_changed()
            return self.snapshot
        return await self.apply_intent(
            config,
            enabled=False,
            force_immediate=True,
            explicit_toggle_off=True,
        )

    async def release_for_microphone_test(self) -> SelfCaptureSessionSnapshot:
        return await self.cancel()

    async def suspend_provider_consumer(self) -> SelfCaptureSessionSnapshot:
        async with self._state_lock:
            if self._closed:
                raise RuntimeError("SelfCaptureSessionOwner is closed")
            generation = self._advance_generation()
            transition_task = self._transition_task
            self._transition_task = None
            self._state = SelfCaptureSessionState.STOPPING
            self._notify_state_changed()
        if transition_task is not None and transition_task is not asyncio.current_task():
            if not transition_task.done():
                transition_task.cancel()
            await asyncio.gather(transition_task, return_exceptions=True)
        async with self._activation_lock:
            await self._teardown(
                generation=generation,
                target_state=SelfCaptureSessionState.STOPPED,
                release_mode="drain",
                preserve_intent=True,
                release_provider=False,
            )
        return self.snapshot

    def prepare_provider_recovery(
        self,
        config: SelfCaptureSessionConfig,
    ) -> SelfCaptureTerminalFailureHandler:
        if self._closed:
            raise RuntimeError("SelfCaptureSessionOwner is closed")
        attachment_token = object()

        on_terminal_failure = self._provider_failure_handler(attachment_token)
        self._pending_provider_recoveries[on_terminal_failure] = (
            config.provider_configuration_scope,
            attachment_token,
            None,
        )
        return on_terminal_failure

    def abort_provider_recovery(
        self,
        on_terminal_failure: SelfCaptureTerminalFailureHandler,
    ) -> bool:
        return self._pending_provider_recoveries.pop(on_terminal_failure, None) is not None

    async def adopt_recovered_provider(
        self,
        config: SelfCaptureSessionConfig,
        *,
        on_terminal_failure: SelfCaptureTerminalFailureHandler,
    ) -> SelfCaptureSessionSnapshot:
        async with self._activation_lock:
            pending = self._pending_provider_recoveries.get(on_terminal_failure)
            if pending is None or pending[0] != config.provider_configuration_scope:
                if self._provider.is_ready(config):
                    await self._release_provider(mode="abort")
                raise RuntimeError("recovered Self provider has no matching owner callback")
            if not self._provider.is_ready(config):
                self.abort_provider_recovery(on_terminal_failure)
                raise RuntimeError("recovered Self provider is not attached")
            attachment_token = pending[1]
            pending_failure = pending[2]
            async with self._state_lock:
                if self._closed:
                    raise RuntimeError("SelfCaptureSessionOwner is closed")
                if self._source is not None or self._loop_task is not None:
                    raise RuntimeError("Self provider recovery requires suspended capture")
                self._config = config
                self._attached_scope = config.provider_configuration_scope
                self._commit_provider_attachment(
                    attachment_token,
                    recovery_handler=on_terminal_failure,
                )
                self._provider_status = SelfCaptureProviderStatus.READY
                self._state = SelfCaptureSessionState.STOPPED
                self._notify_state_changed()
            if pending_failure is not None:
                if self._desired_active:
                    await self._fault_generation_locked(
                        self._generation,
                        SelfCaptureFailureReason.PROVIDER_FAILED,
                        pending_failure,
                    )
                else:
                    self._provider_status = SelfCaptureProviderStatus.FAILED
                    self._state = SelfCaptureSessionState.FAULTED
                    self._failure_reason = SelfCaptureFailureReason.PROVIDER_FAILED
                    self._emit(
                        SelfCaptureDiagnosticEvent.FAILURE,
                        generation=self._generation,
                        reason=SelfCaptureFailureReason.PROVIDER_FAILED,
                        detail=type(pending_failure).__name__,
                        exception=pending_failure,
                    )
                    self._notify_state_changed()
        return self.snapshot

    async def close(self) -> None:
        async with self._state_lock:
            self._closed = True
            self._desired_active = False
            generation = self._advance_generation()
            transition_task = self._transition_task
            self._transition_task = None
            self._state = SelfCaptureSessionState.STOPPING
            self._notify_state_changed()
        if transition_task is not None and transition_task is not asyncio.current_task():
            if not transition_task.done():
                transition_task.cancel()
            await asyncio.gather(transition_task, return_exceptions=True)
        try:
            async with self._activation_lock:
                await self._teardown(
                    generation=generation,
                    target_state=SelfCaptureSessionState.STOPPED,
                    release_mode="abort",
                )
        finally:
            await self._readiness_scope.close()
        fault_tasks = tuple(self._fault_tasks)
        for task in fault_tasks:
            if not task.done():
                task.cancel()
        if fault_tasks:
            await asyncio.gather(*fault_tasks, return_exceptions=True)

    async def _apply_generation(
        self,
        generation: int,
        config: SelfCaptureSessionConfig,
        *,
        enabled: bool,
        restart: bool,
        force_immediate: bool,
        explicit_toggle_off: bool,
    ) -> None:
        async with self._activation_lock:
            if self._is_superseded(generation):
                return
            if not enabled:
                self._state = SelfCaptureSessionState.STOPPING
                if (
                    config.provider_id != DIRECT_VOICE_PROVIDER_ID
                    and self._provider_status is SelfCaptureProviderStatus.DETACHED
                ):
                    self._provider_status = SelfCaptureProviderStatus.READY
                self._notify_state_changed()
                mode, release_backend_after = self._release_plan(
                    config,
                    force_immediate=force_immediate,
                    explicit_toggle_off=explicit_toggle_off,
                )
                await self._teardown(
                    generation=generation,
                    target_state=SelfCaptureSessionState.STOPPED,
                    release_mode=mode,
                    release_backend_after=release_backend_after,
                )
                return
            if (
                not restart
                and self._state is SelfCaptureSessionState.RUNNING
                and not self._retired_sources
                and self._config is not None
            ):
                self._rebind_capture_generation(generation)
                if self._config.capture_signature == config.capture_signature:
                    await self._transition_provider(generation, config)
                    return
            if (
                self._source is not None
                or self._loop_task is not None
                or self._vad is not None
                or self._direct_voice is not None
                or self._retired_sources
                or (
                    self._config is not None
                    and self._config.provider_id == "qwen_audio"
                    and self._config.runtime_signature != config.runtime_signature
                )
            ):
                mode, release_backend_after = self._release_plan(
                    self._config or config,
                    force_immediate=force_immediate,
                    explicit_toggle_off=False,
                )
                await self._teardown(
                    generation=generation,
                    target_state=SelfCaptureSessionState.STOPPED,
                    release_mode=mode,
                    release_backend_after=release_backend_after,
                    preserve_intent=True,
                )
                if self._is_stale(generation):
                    return
            await self._start_generation(generation, config)

    async def _configuration_error(self) -> Exception | None:
        try:
            await self._provider.validate_configuration()
        except Exception as exc:
            return exc
        return None

    async def _start_generation(
        self,
        generation: int,
        config: SelfCaptureSessionConfig,
    ) -> None:
        direct_selected = config.provider_id == DIRECT_VOICE_PROVIDER_ID
        self._state = SelfCaptureSessionState.STARTING
        self._provider_status = SelfCaptureProviderStatus.PENDING
        self._failure_reason = None
        self._admission_reason = None
        self._config = config
        self._notify_state_changed()
        try:
            admission = await self._admission.admit(config)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._fail_start(
                generation,
                config,
                SelfCaptureFailureReason.ADMISSION_REJECTED,
                exc,
            )
            return
        if self._is_stale(generation):
            return
        self._admission_reason = admission.reason
        self._emit(SelfCaptureDiagnosticEvent.ADMISSION_CHANGED, generation=generation)
        if admission.status is SelfCaptureAdmissionStatus.PENDING:
            self._state = SelfCaptureSessionState.ADMISSION_PENDING
            self._provider_status = SelfCaptureProviderStatus.PENDING
            self._notify_state_changed()
            return
        if admission.status is SelfCaptureAdmissionStatus.REJECTED:
            self._desired_active = admission.retain_intent
            await self._fail_start(
                generation,
                config,
                SelfCaptureFailureReason.ADMISSION_REJECTED,
            )
            return

        if direct_selected:
            if self._attached_scope is not None:
                await self._release_provider(mode="abort")
            if self._is_stale(generation):
                return
        elif not await self._prepare_capture_provider(generation, config):
            return

        try:
            vad = self._vad_factory(config)
        except Exception as exc:
            await self._fail_start(
                generation,
                config,
                SelfCaptureFailureReason.VAD_FAILED,
                exc,
                release_provider=not direct_selected,
            )
            return
        if direct_selected and self._audio_gate is not None:
            self._direct_gate = self._audio_gate.watch_direct_capture()
        try:
            source = self._source_factory(config)
            if inspect.isawaitable(source):
                source = await source
        except asyncio.CancelledError:
            self._stop_direct_gate()
            raise
        except AudioSourceOpenFailure as exc:
            self._stop_direct_gate()
            self._retain_source(exc.source)
            self._last_cleanup_exception = exc
            await self._fail_start(
                generation,
                config,
                SelfCaptureFailureReason.SOURCE_OPEN_FAILED,
                exc,
                release_provider=not direct_selected,
            )
            return
        except Exception as exc:
            self._stop_direct_gate()
            await self._fail_start(
                generation,
                config,
                SelfCaptureFailureReason.SOURCE_OPEN_FAILED,
                exc,
                release_provider=not direct_selected,
            )
            return
        if self._is_stale(generation):
            self._retain_source(source)
            await self._close_retired_source(source)
            if not direct_selected:
                await self._release_provider(mode="abort")
            return

        self._source = source
        self._vad = vad
        if direct_selected:
            try:
                acquire = self._get_direct_voice
                self._direct_voice = acquire(config) if acquire is not None else None
                if self._direct_voice is None:
                    self._stop_direct_gate()
            except Exception as exc:
                await self._fault_generation_locked(
                    generation,
                    SelfCaptureFailureReason.PROVIDER_FAILED,
                    exc,
                    failure_stage="ingress",
                )
                return
            self._provider_status = SelfCaptureProviderStatus.READY
            self._emit(SelfCaptureDiagnosticEvent.PROVIDER_CHANGED, generation=generation)
        capture_generation = _CaptureGeneration(generation)
        self._capture_generation = capture_generation
        loop_task = asyncio.create_task(
            self._run_loop_guarded(
                source=source,
                vad=vad,
                config=config,
                capture_generation=capture_generation,
                direct_voice=self._direct_voice,
                direct_gate=self._direct_gate,
            ),
            name="SelfCaptureSessionOwner:session-loop",
        )
        self._loop_task = loop_task
        loop_task.add_done_callback(
            lambda task: self._on_loop_task_done(
                task,
                generation=capture_generation.value,
            )
        )
        if not direct_selected:
            try:
                await self._provider.start_ingress()
            except Exception as exc:
                await self._fault_generation_locked(
                    generation,
                    SelfCaptureFailureReason.PROVIDER_FAILED,
                    exc,
                    failure_stage="ingress",
                    failure_code=exc.code if isinstance(exc, SelfCaptureIngressError) else None,
                )
                return
        self._state = SelfCaptureSessionState.RUNNING
        self._notify_state_changed()
        if not direct_selected and config.warmup and not config.local_gpu:
            try:
                await self._warmup_provider(generation)
            except Exception as exc:
                self._emit(
                    SelfCaptureDiagnosticEvent.FAILURE,
                    generation=generation,
                    reason=SelfCaptureFailureReason.PROVIDER_FAILED,
                    detail=type(exc).__name__,
                    failure_stage="provider_warmup",
                    failure_type=type(exc).__name__,
                    exception=exc,
                    disposition="degraded",
                )

    async def _prepare_capture_provider(
        self,
        generation: int,
        config: SelfCaptureSessionConfig,
    ) -> bool:
        attachment_token = self._provider_attachment_token
        provider_was_ready = self._attached_provider_matches(config)
        if not provider_was_ready:
            self._attached_scope = None
            attachment_token = object()
            try:
                result = await self._provider.replace(
                    self._provider_build_request(
                        config, config.local_cpu or config.local_gpu, generation
                    ),
                    start=False,
                    on_terminal_failure=self._provider_failure_handler(attachment_token),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._fail_start(
                    generation,
                    config,
                    SelfCaptureFailureReason.PROVIDER_FAILED,
                    exc,
                    failure_stage="provider_build",
                )
                return False
            if self._is_stale(generation):
                await self._release_provider(mode="abort")
                return False
            if result.status is SelfCaptureProviderMutationStatus.PENDING:
                self._state = SelfCaptureSessionState.ADMISSION_PENDING
                self._provider_status = SelfCaptureProviderStatus.PENDING
                self._admission_reason = result.reason
                self._notify_state_changed()
                return False
            if result.status is SelfCaptureProviderMutationStatus.SUPERSEDED:
                self._state = SelfCaptureSessionState.STOPPED
                self._provider_status = SelfCaptureProviderStatus.DETACHED
                self._notify_state_changed()
                return False
            if result.status is not SelfCaptureProviderMutationStatus.APPLIED:
                await self._fail_start(
                    generation,
                    config,
                    SelfCaptureFailureReason.PROVIDER_FAILED,
                    mutation=result,
                )
                return False
            self._attached_scope = config.provider_configuration_scope
            self._commit_provider_attachment(attachment_token)
        elif config.local_gpu:
            try:
                await self._warmup_provider(generation)
            except asyncio.CancelledError:
                await self._teardown(
                    generation=generation,
                    target_state=SelfCaptureSessionState.STOPPED,
                    release_mode="abort",
                )
                raise
            except Exception as exc:
                await self._fail_start(
                    generation,
                    config,
                    SelfCaptureFailureReason.PROVIDER_FAILED,
                    exc,
                    failure_stage="provider_warmup",
                    release_provider=True,
                )
                return False
            if self._is_stale(generation):
                return False
        check = start_lifecycle_task(
            self._readiness_scope, self._configuration_error(), name=str(generation)
        )
        exc = await asyncio.shield(check)
        if exc is not None:
            await self._fail_start(
                generation,
                config,
                SelfCaptureFailureReason.PROVIDER_FAILED,
                exc,
                failure_stage="readiness",
            )
            return False
        if self._is_stale(generation):
            return False
        self._provider_status = SelfCaptureProviderStatus.READY
        self._emit(SelfCaptureDiagnosticEvent.PROVIDER_CHANGED, generation=generation)
        return True

    async def _transition_provider(
        self,
        generation: int,
        config: SelfCaptureSessionConfig,
    ) -> None:
        previous_config = self._config
        attachment_token = object()
        self._provider_status = SelfCaptureProviderStatus.PENDING
        self._notify_state_changed()
        try:
            result = await self._provider.handoff(
                self._provider_build_request(config, True, generation),
                start=True,
                on_terminal_failure=self._provider_failure_handler(attachment_token),
            )
            result_status = result.status
        except asyncio.CancelledError:
            await self._provider.cancel_handoff()
            raise
        except Exception as exc:
            await self._provider.cancel_handoff()
            self._provider_status = SelfCaptureProviderStatus.READY
            self._failure_reason = SelfCaptureFailureReason.PROVIDER_FAILED
            self._config = previous_config
            self._emit(
                SelfCaptureDiagnosticEvent.FAILURE,
                generation=generation,
                reason=SelfCaptureFailureReason.PROVIDER_FAILED,
                detail=type(exc).__name__,
                failure_stage="provider_handoff",
                failure_type=type(exc).__name__,
                exception=exc,
                disposition="degraded",
            )
            self._notify_state_changed()
            return
        if self._is_stale(generation):
            await self._provider.cancel_handoff()
            return
        if result_status is SelfCaptureProviderMutationStatus.APPLIED:
            self._config = config
            self._commit_provider_attachment(attachment_token)
            dispatch = self._vad_dispatch
            if dispatch is not None:
                dispatch.ledger.rebind(
                    activation_generation=generation,
                    settings=self._segment_settings(config),
                )
            self._reconfigure_vad(config)
            self._attached_scope = config.provider_configuration_scope
            self._provider_status = SelfCaptureProviderStatus.READY
            self._failure_reason = None
            self._emit(SelfCaptureDiagnosticEvent.PROVIDER_CHANGED, generation=generation)
            self._notify_state_changed()
            return
        if result_status is SelfCaptureProviderMutationStatus.PENDING:
            self._provider_status = SelfCaptureProviderStatus.PENDING
            self._config = previous_config
            self._notify_state_changed()
            return
        await self._provider.cancel_handoff()
        self._provider_status = SelfCaptureProviderStatus.READY
        self._config = previous_config
        if result_status is SelfCaptureProviderMutationStatus.FAILED:
            self._failure_reason = SelfCaptureFailureReason.PROVIDER_FAILED
            self._emit(
                SelfCaptureDiagnosticEvent.FAILURE,
                generation=generation,
                reason=SelfCaptureFailureReason.PROVIDER_FAILED,
                detail=result.reason,
                failure_code=result.failure_code,
                failure_type=result.failure_type,
                failure_stage=result.failure_stage,
                failure_diagnostics=result.failure_diagnostics,
                disposition="degraded",
            )
        self._notify_state_changed()

    async def _run_loop_guarded(
        self,
        *,
        source: object,
        vad: object,
        config: SelfCaptureSessionConfig,
        capture_generation: _CaptureGeneration,
        direct_voice: DirectVoiceCapture | None,
        direct_gate: DirectCaptureGate | None,
    ) -> None:
        if config.provider_id == DIRECT_VOICE_PROVIDER_ID:
            await self._run_audio_loop(
                source=source,
                vad=vad,
                sink=None,
                target_sample_rate_hz=config.target_sample_rate_hz,
                direct_voice=direct_voice,
                direct_capture_gate=direct_gate,
            )
            return
        ledger = PeerAudioSegmentLedger(
            activation_generation=capture_generation.value,
            settings=self._segment_settings(config),
        )
        self._segment_ledgers.append(ledger)
        dispatch = _GenerationGuardedVadSink(
            sink=self._vad_sink,
            owner=self,
            capture_generation=capture_generation,
            ledger=ledger,
            retention_budget=self._retention_budget,
        )
        self._vad_dispatch = dispatch
        try:
            await self._run_audio_loop(
                source=source,
                vad=vad,
                sink=dispatch,
                target_sample_rate_hz=config.target_sample_rate_hz,
            )
            await dispatch.finish()
        finally:
            if (
                self._vad_dispatch is dispatch
                and self._state is not SelfCaptureSessionState.STOPPING
            ):
                self._vad_dispatch = None

    def _reconfigure_vad(self, config: SelfCaptureSessionConfig) -> None:
        reconfigure_vad = getattr(self._vad, "reconfigure_next_segment", None)
        if callable(reconfigure_vad):
            reconfigure_vad(
                speech_threshold=config.vad_speech_threshold,
                continuation_threshold=vad_exit_threshold(config.vad_speech_threshold),
                hangover_ms=config.vad_hangover_ms,
                ring_buffer_ms=config.ring_buffer_ms,
            )

    def _rebind_capture_generation(self, generation: int) -> None:
        capture_generation = self._capture_generation
        if capture_generation is not None:
            capture_generation.value = generation
        dispatch = self._vad_dispatch
        config = self._config
        if dispatch is not None and config is not None:
            dispatch.ledger.rebind(
                activation_generation=generation,
                settings=self._segment_settings(config),
            )

    def _on_loop_task_done(
        self,
        task: asyncio.Task[None],
        *,
        generation: int,
    ) -> None:
        if task.cancelled() or generation != self._generation or self._closed:
            return
        exception: BaseException | None
        try:
            exception = task.exception()
        except asyncio.CancelledError:
            return
        fault_task = asyncio.create_task(
            self._fault_generation(
                generation,
                SelfCaptureFailureReason.SESSION_FAILED,
                exception if isinstance(exception, Exception) else None,
                completed_task=task,
            ),
            name="SelfCaptureSessionOwner:session-fault",
        )
        self._fault_tasks.add(fault_task)
        fault_task.add_done_callback(self._on_fault_task_done)

    def _on_fault_task_done(self, task: asyncio.Task[None]) -> None:
        self._fault_tasks.discard(task)
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            diagnostics = exception_diagnostics(
                exception,
                component="capture.self",
                operation="cleanup",
                code="capture.self.background_failed",
                fields={"cleanup_confirmed": False},
            )
            self._retain_secondary_failure(diagnostics)
            emit_failure(logger, diagnostics, disposition="degraded", stage="capture_background")

    def _retain_secondary_failure(self, diagnostics: ErrorDiagnostics) -> None:
        primary = self._primary_failure
        if primary is not None:
            self._primary_failure = (
                primary[0],
                replace(
                    primary[1],
                    causes=(*primary[1].causes[-15:], diagnostics),
                    causes_truncated=primary[1].causes_truncated or len(primary[1].causes) >= 16,
                ),
            )
        else:
            self._primary_failure = (self._generation, diagnostics)

    def _provider_failure_handler(self, attachment_token: object) -> ProviderRuntimeAttachment:
        return ProviderRuntimeAttachment(
            attachment_token,
            lambda exc: self._on_terminal_provider_failure(exc, attachment_token=attachment_token),
        )

    async def _on_terminal_provider_failure(
        self,
        exc: Exception | ErrorDiagnostics,
        *,
        attachment_token: object,
    ) -> None:
        async with self._activation_lock:
            for handler, pending in tuple(self._pending_provider_recoveries.items()):
                if attachment_token is pending[1]:
                    self._pending_provider_recoveries[handler] = (
                        pending[0],
                        pending[1],
                        exc,
                    )
                    return
            if (
                self._closed
                or attachment_token is not self._provider_attachment_token
                or self._provider_status
                in {
                    SelfCaptureProviderStatus.DETACHED,
                    SelfCaptureProviderStatus.RELEASING,
                }
            ):
                return
            generation = self._generation
            if self._desired_active:
                await self._fault_generation_locked(
                    generation,
                    SelfCaptureFailureReason.PROVIDER_FAILED,
                    exc,
                )
                return
            self._provider_status = SelfCaptureProviderStatus.FAILED
            self._state = SelfCaptureSessionState.FAULTED
            self._failure_reason = SelfCaptureFailureReason.PROVIDER_FAILED
            self._emit(
                SelfCaptureDiagnosticEvent.FAILURE,
                generation=generation,
                reason=SelfCaptureFailureReason.PROVIDER_FAILED,
                detail=type(exc).__name__,
                exception=exc,
            )
            self._notify_state_changed()

    async def _fault_generation(
        self,
        generation: int,
        reason: SelfCaptureFailureReason,
        exc: Exception | ErrorDiagnostics | None = None,
        *,
        completed_task: asyncio.Task[None] | None = None,
        terminal: STTProviderTurnTerminal | None = None,
        recognition_reason: str | None = None,
    ) -> None:
        async with self._activation_lock:
            await self._fault_generation_locked(
                generation,
                reason,
                exc,
                completed_task=completed_task,
                terminal=terminal,
                recognition_reason=recognition_reason,
            )

    async def _fault_generation_locked(
        self,
        generation: int,
        reason: SelfCaptureFailureReason,
        exc: Exception | ErrorDiagnostics | None = None,
        *,
        completed_task: asyncio.Task[None] | None = None,
        terminal: STTProviderTurnTerminal | None = None,
        recognition_reason: str | None = None,
        failure_stage: str | None = None,
        failure_code: str | None = None,
    ) -> None:
        if self._is_stale(generation):
            return
        desired_active_before = self._desired_active
        self._desired_active = False
        desired_active_after = self._desired_active
        teardown_generation = self._advance_generation()
        self._failure_reason = reason
        self._emit(
            SelfCaptureDiagnosticEvent.FAILURE,
            generation=generation,
            reason=reason,
            detail=type(exc).__name__ if exc is not None else None,
            failure_code=failure_code,
            failure_type=(
                type(exc).__name__ if exc is not None and failure_stage is not None else None
            ),
            failure_stage=failure_stage,
            exception=exc,
            terminal=terminal,
            recognition_reason=recognition_reason,
            desired_active_before=desired_active_before,
            desired_active_after=desired_active_after,
            action="deactivate",
            target_state=SelfCaptureSessionState.FAULTED,
        )
        await self._teardown(
            generation=teardown_generation,
            target_state=SelfCaptureSessionState.FAULTED,
            release_mode="abort",
            completed_task=completed_task,
        )

    async def _fail_start(
        self,
        generation: int,
        config: SelfCaptureSessionConfig,
        reason: SelfCaptureFailureReason,
        exc: Exception | None = None,
        *,
        release_provider: bool = False,
        mutation: SelfCaptureProviderMutation | None = None,
        failure_stage: str | None = None,
    ) -> None:
        if self._is_superseded(generation):
            return
        desired_active_before = self._desired_active
        self._failure_reason = reason
        self._state = SelfCaptureSessionState.FAULTED
        if reason is not SelfCaptureFailureReason.ADMISSION_REJECTED:
            self._desired_active = False
        self._provider_status = (
            SelfCaptureProviderStatus.FAILED
            if reason is SelfCaptureFailureReason.PROVIDER_FAILED
            else SelfCaptureProviderStatus.DETACHED
        )
        self._emit(
            SelfCaptureDiagnosticEvent.FAILURE,
            generation=generation,
            reason=reason,
            detail=(
                mutation.reason
                if mutation is not None
                else (type(exc).__name__ if exc is not None else None)
            ),
            failure_code=mutation.failure_code if mutation is not None else None,
            failure_type=(
                mutation.failure_type
                if mutation is not None
                else (type(exc).__name__ if exc is not None else None)
            ),
            failure_stage=mutation.failure_stage if mutation is not None else failure_stage,
            exception=exc,
            failure_diagnostics=mutation.failure_diagnostics if mutation is not None else None,
            desired_active_before=desired_active_before,
            desired_active_after=self._desired_active,
            action=("deactivate" if desired_active_before and not self._desired_active else None),
            target_state=SelfCaptureSessionState.FAULTED,
        )
        if release_provider:
            try:
                await self._release_provider(mode="abort")
            except Exception as cleanup_exc:
                self._emit(
                    SelfCaptureDiagnosticEvent.FAILURE,
                    generation=generation,
                    reason=SelfCaptureFailureReason.CLEANUP_FAILED,
                    exception=cleanup_exc,
                    disposition="degraded",
                )
                raise
        self._notify_state_changed()

    async def _teardown(
        self,
        *,
        generation: int,
        target_state: SelfCaptureSessionState,
        release_mode: Literal["drain", "abort"],
        release_backend_after: float | None = None,
        preserve_intent: bool = False,
        completed_task: asyncio.Task[None] | None = None,
        release_provider: bool = True,
    ) -> None:
        if generation != self._generation:
            return
        primary_reason = (
            self._failure_reason if target_state is SelfCaptureSessionState.FAULTED else None
        )
        loop_task = self._loop_task
        source = self._source
        prior_cleanup_debt = tuple(self._retired_sources)
        if source is not None:
            self._retain_source(source)
        self._source = None
        self._vad = None
        self._capture_generation = None
        vad_dispatch = self._vad_dispatch
        self._state = SelfCaptureSessionState.STOPPING
        self._notify_state_changed()
        failures: list[Exception] = []
        if loop_task is not None and loop_task is not completed_task:
            if not loop_task.done():
                loop_task.cancel()
            results = await wait_for_owned_future(asyncio.gather(loop_task, return_exceptions=True))
            for result in results:
                if isinstance(result, Exception):
                    self._retain_secondary_failure(
                        exception_diagnostics(
                            result,
                            component="capture.self",
                            operation="source_read",
                            code="capture.self.background_failed",
                        )
                    )
        self._loop_task = None
        if vad_dispatch is not None:
            try:
                await vad_dispatch.abort()
            except Exception as exc:
                failures.append(exc)
            self._vad_dispatch = None
        if source is not None:
            try:
                await self._close_retired_source(source)
            except Exception as exc:
                failures.append(exc)
        await self._retry_cleanup_debt(failures, prior_cleanup_debt)
        if self._direct_voice is not None:
            try:
                await self._direct_voice.close()
            except Exception as exc:
                failures.append(exc)
            else:
                self._direct_voice = None
        if self._audio_gate_reset is not None:
            try:
                self._audio_gate_reset()
            except Exception as exc:
                failures.append(exc)
        if (
            self._config is not None
            and self._config.provider_id == DIRECT_VOICE_PROVIDER_ID
            and self._attached_scope is None
        ):
            self._provider_status = SelfCaptureProviderStatus.DETACHED
        elif release_provider and (
            self._provider_status is not SelfCaptureProviderStatus.DETACHED
            or (release_mode == "abort" and self._attached_scope is not None)
        ):
            self._provider_status = SelfCaptureProviderStatus.RELEASING
            self._notify_state_changed()
            try:
                await self._provider.release(
                    mode=release_mode,
                    release_backend_after=release_backend_after,
                )
            except Exception as exc:
                failures.append(exc)
            else:
                self._provider_status = SelfCaptureProviderStatus.DETACHED
                self._retire_provider_attachment()
                if release_mode == "abort":
                    self._provider_activation = None
                    self._attached_scope = None
        if generation != self._generation:
            return
        if not preserve_intent:
            self._desired_active = False
        if failures:
            self._last_cleanup_exception = failures[0]
            self._failure_reason = primary_reason or SelfCaptureFailureReason.CLEANUP_FAILED
            self._state = SelfCaptureSessionState.FAULTED
            for failure in failures:
                self._emit(
                    SelfCaptureDiagnosticEvent.FAILURE,
                    generation=generation,
                    reason=SelfCaptureFailureReason.CLEANUP_FAILED,
                    exception=failure,
                    disposition="degraded" if primary_reason is not None else "failed",
                )
            self._notify_state_changed()
            raise failures[0]
        self._last_cleanup_exception = None
        self._state = target_state
        if target_state is not SelfCaptureSessionState.FAULTED:
            self._failure_reason = None
        self._emit(SelfCaptureDiagnosticEvent.SESSION_CHANGED, generation=generation)
        self._notify_state_changed()

    def _segment_settings(self, config: SelfCaptureSessionConfig) -> AudioSegmentSettingsSnapshot:
        return AudioSegmentSettingsSnapshot(
            provider_id=config.provider_id,
            provider_signature=config.provider_signature,
            runtime_signature=config.runtime_signature,
            source_mode=config.source_mode,
            source_language=config.source_language,
            expected_languages=config.expected_languages,
            target_sample_rate_hz=config.target_sample_rate_hz,
            vad_speech_threshold=config.vad_speech_threshold,
            vad_exit_threshold=vad_exit_threshold(config.vad_speech_threshold),
            vad_hangover_ms=config.vad_hangover_ms,
            vad_pre_roll_ms=config.ring_buffer_ms,
            provider_activation=self._provider_activation,
        )

    async def _release_provider(
        self,
        *,
        mode: Literal["drain", "abort"],
        release_backend_after: float | None = None,
    ) -> None:
        self._provider_status = SelfCaptureProviderStatus.RELEASING
        try:
            await self._provider.release(
                mode=mode,
                release_backend_after=release_backend_after,
            )
        finally:
            self._provider_status = SelfCaptureProviderStatus.DETACHED
            self._retire_provider_attachment()
            if mode == "abort":
                self._provider_activation = None
                self._attached_scope = None

    def _commit_provider_attachment(
        self,
        attachment_token: object | None,
        *,
        recovery_handler: SelfCaptureTerminalFailureHandler | None = None,
    ) -> None:
        self._provider_attachment_token = attachment_token
        if attachment_token is not None:
            self._provider_activation = attachment_token
        if recovery_handler is None:
            self._pending_provider_recoveries.clear()
        else:
            self._pending_provider_recoveries.pop(recovery_handler, None)

    def _retire_provider_attachment(self) -> None:
        self._commit_provider_attachment(None)

    async def _close_source(self, source: object) -> None:
        close = getattr(source, "close", None)
        if not callable(close):
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    async def _retry_cleanup_debt(
        self,
        failures: list[Exception],
        sources: tuple[object, ...],
    ) -> None:
        for source in sources:
            try:
                await self._close_retired_source(source)
            except Exception as exc:
                failures.append(exc)

    async def _close_retired_source(self, source: object) -> None:
        await self._close_source(source)
        self._retired_sources = [item for item in self._retired_sources if item is not source]

    def _retain_source(self, source: object) -> None:
        if not any(item is source for item in self._retired_sources):
            self._retired_sources.append(source)

    def _attached_provider_matches(self, config: SelfCaptureSessionConfig) -> bool:
        return (
            self._provider.is_ready(config)
            and self._attached_scope == config.provider_configuration_scope
        )

    def _release_plan(
        self,
        config: SelfCaptureSessionConfig,
        *,
        force_immediate: bool,
        explicit_toggle_off: bool,
    ) -> tuple[Literal["drain", "abort"], float | None]:
        if force_immediate or config.local_gpu or explicit_toggle_off:
            return "abort", None
        return "drain", config.release_backend_after if config.local_cpu else None

    def _is_stale(self, generation: int) -> bool:
        return self._is_superseded(generation) or not self._desired_active

    def _is_superseded(self, generation: int) -> bool:
        return generation != self._generation or self._closed

    def _notify_state_changed(self) -> None:
        self._sync_source_capture()
        if self._state_changed is not None:
            try:
                self._state_changed(self.snapshot)
            except Exception as exc:
                self._record_delivery_failure(exc)

    def _record_delivery_failure(self, exception: BaseException) -> None:
        diagnostics = exception_diagnostics(
            exception,
            component="capture.self",
            operation="observe",
            code="capture.self.diagnostic_sink_failed",
        )
        self._diagnostic_delivery_failure = diagnostics
        self._retain_secondary_failure(diagnostics)
        emit_failure(logger, diagnostics, disposition="degraded", stage="capture_observer")

    def _emit(
        self,
        event: SelfCaptureDiagnosticEvent,
        *,
        generation: int,
        reason: SelfCaptureFailureReason | None = None,
        detail: str | None = None,
        failure_code: str | None = None,
        failure_type: str | None = None,
        failure_stage: str | None = None,
        terminal: STTProviderTurnTerminal | None = None,
        recognition_reason: str | None = None,
        desired_active_before: bool | None = None,
        desired_active_after: bool | None = None,
        action: str | None = None,
        target_state: SelfCaptureSessionState | None = None,
        exception: BaseException | ErrorDiagnostics | None = None,
        failure_diagnostics: ErrorDiagnostics | None = None,
        disposition: str = "failed",
    ) -> None:
        if event is SelfCaptureDiagnosticEvent.FAILURE:
            stage = failure_stage or {
                SelfCaptureFailureReason.SOURCE_OPEN_FAILED: "source_open",
                SelfCaptureFailureReason.VAD_FAILED: "vad",
                SelfCaptureFailureReason.PROVIDER_FAILED: "turn_terminal",
                SelfCaptureFailureReason.CLEANUP_FAILED: "cleanup",
                SelfCaptureFailureReason.SESSION_FAILED: "source_read",
            }.get(reason, "readiness")
            native = failure_diagnostics or (
                terminal.failure_diagnostics if terminal is not None else None
            )
            if native is None and isinstance(exception, ErrorDiagnostics):
                native = exception
            if native is None:
                code = f"capture.self.{reason.value if reason is not None else 'unknown'}"
                native = (
                    exception_diagnostics(
                        exception, component="capture.self", operation=stage, code=code
                    )
                    if isinstance(exception, BaseException)
                    else stt_failure_report(
                        None,
                        provider=self._config.provider_id if self._config else "stt",
                        operation=stage,
                        channel="self",
                    ).diagnostics
                )
                native = replace(
                    native,
                    component="capture.self",
                    operation=stage,
                    code=code,
                    channel="self",
                    generation=generation,
                    fields={
                        **native.fields,
                        "observed_state": self._state.value,
                        **(
                            {"warmup_usable": self.snapshot.effective_active}
                            if stage == "provider_warmup"
                            else {}
                        ),
                    },
                )
            if (
                self._generation_operation is not None
                and self._generation_operation[0] == generation
                and native.turn_id is None
            ):
                native = replace(native, **self._generation_operation[1])
            primary = self._primary_failure
            if reason is SelfCaptureFailureReason.CLEANUP_FAILED and primary is not None:
                native = replace(
                    native,
                    cause_id=primary[1].diagnostic_id,
                    fields={**native.fields, "cleanup_confirmed": False},
                )
                self._retain_secondary_failure(native)
            elif disposition in {"failed", "degraded"}:
                self._primary_failure = (generation, native)
            failure_diagnostics = native
            emit_failure(
                logger,
                native,
                stage=stage,
                severity="warning" if disposition == "degraded" else "error",
                disposition=disposition,
            )
        if self._diagnostic_sink is None:
            return
        diagnostic = SelfCaptureDiagnostic(
            event=event,
            generation=generation,
            state=self._state,
            provider_id=self._config.provider_id if self._config is not None else None,
            reason=reason,
            detail=detail,
            failure_code=failure_code,
            failure_type=failure_type,
            failure_stage=failure_stage,
            failure_diagnostics=failure_diagnostics,
            recognition_reason=recognition_reason,
            utterance_id=(terminal.identity.segment.segment_id if terminal is not None else None),
            epoch=terminal.identity.provider_epoch_id if terminal is not None else None,
            turn=terminal.identity.provider_turn_id if terminal is not None else None,
            activation_generation=(
                terminal.identity.segment.activation_generation if terminal is not None else None
            ),
            desired_active_before=(
                self._desired_active
                if desired_active_before is None and event is SelfCaptureDiagnosticEvent.FAILURE
                else desired_active_before
            ),
            desired_active_after=(
                self._desired_active
                if desired_active_after is None and event is SelfCaptureDiagnosticEvent.FAILURE
                else desired_active_after
            ),
            action=action,
            target_state=(
                self._state
                if target_state is None and event is SelfCaptureDiagnosticEvent.FAILURE
                else target_state
            ),
        )
        try:
            self._diagnostic_sink(diagnostic)
        except Exception as exc:
            self._record_delivery_failure(exc)


__all__ = ["SelfCaptureSessionOwner"]
