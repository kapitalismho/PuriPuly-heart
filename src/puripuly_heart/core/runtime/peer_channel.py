from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from bisect import insort
from collections import deque
from dataclasses import dataclass, replace
from typing import Awaitable, Callable, Literal, Protocol, cast
from uuid import UUID

from puripuly_heart.config.resolved import (
    ResolvedDesktopAudioCaptureTarget,
    ResolvedSTTConfig,
    vad_exit_threshold,
)
from puripuly_heart.core.audio.listen_delivery import LISTEN_MAX_WHOLE_UNSENT_SEGMENTS
from puripuly_heart.core.audio.ownership import (
    AudioRetentionBinding,
    AudioRetentionBudget,
    AudioSegmentSettingsSnapshot,
    AudioSegmentTerminalReceipt,
    CaptureStreamInput,
    OwnedStreamInput,
    OwnedVadEvent,
    PeerAudioSegmentLedger,
    SegmentTerminalOutcome,
)
from puripuly_heart.core.audio.process_source import (
    ProcessAudioCaptureSetupError,
    ProcessAudioCaptureUnavailableError,
)
from puripuly_heart.core.audio.smart_turn import (
    SMART_TURN_INPUT_REVISION,
    SmartTurnInferenceOwner,
    smart_turn_language_profile,
)
from puripuly_heart.core.audio.source import AudioSourceOpenFailure
from puripuly_heart.core.clock import Clock
from puripuly_heart.core.diagnostics import (
    current_diagnostic_operation,
    emit_failure,
    exception_diagnostics,
)
from puripuly_heart.core.error_messages import stt_failure_report
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    ProviderRuntimeAttachment,
    ProviderRuntimeBuildRequest,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import wait_for_owned_future
from puripuly_heart.core.peer_capture import (
    PeerCaptureAdmissionPort,
    PeerCaptureAdmissionStatus,
    PeerCaptureDiagnostic,
    PeerCaptureDiagnosticEvent,
    PeerCaptureFailureReason,
    PeerCaptureLanguageFacts,
    PeerCaptureProviderMutationStatus,
    PeerCaptureProviderPort,
    PeerCaptureProviderStatus,
    PeerCaptureResolvedTarget,
    PeerCaptureSessionConfig,
    PeerCaptureSessionSnapshot,
    PeerCaptureSessionState,
    PeerCaptureTargetResolverPort,
    PeerCaptureTargetStatus,
    PeerCaptureTerminalFailureHandler,
)
from puripuly_heart.core.peer_sharing.recovery import PeerRecoveryAudio
from puripuly_heart.core.runtime.direct_voice_capture import (
    DIRECT_VOICE_PROVIDER_ID,
    DirectVoiceCapture,
    DirectVoiceCaptureFactory,
)
from puripuly_heart.core.runtime.local_asr_transition import (
    LocalASRSessionOptions,
    LocalASRTransitionCoordinator,
    LocalASRTransitionDiagnosticSink,
    LocalASRTransitionRequest,
    PreparedLocalASRTransition,
)
from puripuly_heart.core.stt.backend import STTProviderInputTerminal, STTProviderTurnTerminal
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from puripuly_heart.domain.recognition import RecognitionStreamIdentity

_LOCAL_ASR_PROVIDERS = frozenset(
    {
        "local_cpu_auto",
        "local_cohere_nano",
        "local_gigaam",
        "local_fun_asr_nano",
        "local_kanaria_ja",
        "local_qwen_gpu",
        "local_cohere_gpu",
    }
)


logger = logging.getLogger(__name__)


PeerChannelRuntimeState = PeerCaptureSessionState
PeerRuntimeFailureReason = PeerCaptureFailureReason


class PeerLocalASRTransitionSuperseded(RuntimeError):
    pass


class _PeerCaptureTargetUnavailable(RuntimeError):
    pass


class _PeerCaptureAdmissionRejected(RuntimeError):
    pass


class _PeerCaptureVadFailed(RuntimeError):
    pass


class _PeerCaptureSourceOpenFailed(RuntimeError):
    pass


class _PeerCaptureProviderHandoffFailed(RuntimeError):
    def __init__(self, diagnostics: ErrorDiagnostics | None) -> None:
        super().__init__("owned Peer STT handoff failed")
        self.failure_diagnostics = diagnostics


@dataclass(frozen=True, slots=True)
class PeerRuntimeConfig:
    backend: ResolvedSTTConfig
    output_device: str
    vad_threshold: float
    vad_hangover_ms: int
    vad_pre_roll_ms: int
    provider_signature: tuple[object, ...]
    runtime_signature: tuple[object, ...]
    capture_target: ResolvedDesktopAudioCaptureTarget = ResolvedDesktopAudioCaptureTarget(
        kind="default_output_device"
    )
    model_id: str | None = None
    session_options: LocalASRSessionOptions | None = None
    capture_vad_signature: tuple[object, ...] = ()


class SpeechChannelRuntime(Protocol):
    @property
    def state(self) -> PeerChannelRuntimeState: ...

    @property
    def current_signature(self) -> object | None: ...

    async def apply_policy(
        self,
        *,
        config: PeerRuntimeConfig,
        desired_active: bool,
        stop_mode: Literal["retain", "release"] = "retain",
    ) -> None: ...

    async def warmup(self) -> None: ...

    async def suspend_provider_consumer(self) -> None: ...

    async def adopt_recovered_provider(
        self,
        config: PeerRuntimeConfig,
        *,
        on_terminal_failure: PeerCaptureTerminalFailureHandler | None = None,
    ) -> None: ...

    async def close(self) -> None: ...


class _VadSink(Protocol):
    async def handle_owned_vad_event(self, event: object) -> None: ...
    async def handle_stream_input(self, event: OwnedStreamInput) -> None: ...
    async def observe_source_activity(
        self,
        *,
        speech_observed: bool,
        observed_at_monotonic_s: float,
    ) -> None: ...

    async def observe_pending_source_work(self, *, pending: bool) -> None: ...


@dataclass(slots=True)
class _CaptureGeneration:
    value: int


@dataclass(frozen=True, slots=True)
class _MutationObservation:
    generation: int
    enabled: bool
    requires_setup_authority: bool


@dataclass(frozen=True, slots=True)
class _QueuedVadEvent:
    event: object
    pcm_samples: int
    segment_id: UUID | None
    segment_order: int | None
    content_pcm_samples: int
    context_pcm_samples: int
    opens_segment: bool
    closes_segment: bool


class _GenerationGuardedVadSink:
    _MAX_WHOLE_UNSENT_SEGMENTS = LISTEN_MAX_WHOLE_UNSENT_SEGMENTS
    _MAX_RESERVED_CONTROL_EVENTS = 32
    _SEALED_SEGMENT_TTL_S = 12.0

    def __init__(
        self,
        *,
        sink: object,
        runtime: "PeerCaptureSessionOwner",
        capture_generation: _CaptureGeneration,
        provider_ingress_ready: asyncio.Event,
    ) -> None:
        self.sink = sink
        self.runtime = runtime
        self.capture_generation = capture_generation
        self.retention_budget = AudioRetentionBudget(
            capacity_bytes=11_520_000,
            capacity_sample_equivalents=2_880_000,
        )
        self.provider_ingress_ready = provider_ingress_ready
        self._queue: deque[_QueuedVadEvent] = deque()
        self._queued_segment_starts: set[UUID] = set()
        self._sealed_segments: list[tuple[float, int, UUID]] = []
        self._queued_vad_events = 0
        self._wake = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._expiry_task: asyncio.Task[None] | None = None
        self._expiry_deadline_s: float | None = None
        self._closing = False
        self._queued_pcm_samples = 0
        self._queued_content_samples = 0
        self._queued_context_samples = 0
        self._queued_control_events = 0
        self._stream_drop_pending = False
        self.failure_diagnostics: ErrorDiagnostics | None = None
        self._started_segment_ids: set[UUID] = set()

    @property
    def sharing_audio(self) -> PeerRecoveryAudio:
        return self.runtime.sharing_audio

    async def handle_owned_vad_event(self, event: object) -> None:
        await self._submit(event)

    async def handle_stream_input(self, event: CaptureStreamInput) -> None:
        if not self.runtime.is_current_generation(self.capture_generation.value):
            return
        ledger = self.runtime.segment_ledger
        if ledger is None:
            return
        if ledger.settings.provider_id == "elevenlabs_scribe":
            if event.capture:
                self.runtime._current_stream_capture_epoch = event.capture[-1].capture_epoch
            elif event.boundary_reason == "source_discontinuity":
                self.runtime._current_stream_capture_epoch = None
        qwen_discontinuity = (
            ledger.settings.provider_id == "qwen_audio"
            and event.boundary_reason == "source_discontinuity"
        )
        if ledger.settings.provider_id not in {"gemini_transcribe", "rolling_free"}:
            if not qwen_discontinuity:
                return
            event = replace(event, chunk=event.chunk[:0], capture=())
            self._closing = True
            if self._worker is not None and not self._worker.done():
                self._worker.cancel()
        if event.capture:
            self.runtime._current_stream_capture_epoch = event.capture[-1].capture_epoch
        elif event.boundary_reason == "source_discontinuity":
            self.runtime._current_stream_capture_epoch = None
        capture_epoch = self.runtime._current_stream_capture_epoch
        owned = OwnedStreamInput(
            event=event,
            ledger=ledger,
            settings=ledger.settings,
            activation_generation=self.capture_generation.value,
            retention=AudioRetentionBinding(
                budget=self.retention_budget,
                dispatcher_owner=object(),
            ),
            is_current=lambda: (
                self.runtime.is_current_generation(self.capture_generation.value)
                and self.runtime.segment_ledger is ledger
                and (
                    event.boundary_reason is not None
                    or self.runtime._current_stream_capture_epoch == capture_epoch
                )
            ),
        )
        if qwen_discontinuity:
            try:
                await cast(_VadSink, self.sink).handle_stream_input(owned)
            finally:
                await self.abort()
                self._worker = None
                self._closing = False
                self.runtime._cancel_segment_ledger(ledger)
            return
        await self._submit(owned)

    async def observe_source_activity(
        self,
        *,
        speech_observed: bool,
        observed_at_monotonic_s: float,
    ) -> None:
        if not self.runtime.is_current_generation(self.capture_generation.value):
            return
        observe = getattr(self.sink, "observe_source_activity", None)
        if callable(observe):
            await observe(
                speech_observed=speech_observed,
                observed_at_monotonic_s=observed_at_monotonic_s,
            )

    async def _observe_pending_source_work(self, pending: bool) -> None:
        if not self.runtime.is_current_generation(self.capture_generation.value):
            return
        observe = getattr(self.sink, "observe_pending_source_work", None)
        if callable(observe):
            await observe(pending=pending)

    async def finish(self) -> None:
        worker = self._worker
        if worker is None:
            return
        self._closing = True
        self._wake.set()
        await worker
        await self._cancel_expiry()

    async def abort(self) -> None:
        self._closing = True
        failures: list[Exception] = []
        worker = self._worker
        if worker is not None:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                failures.append(exc)
        try:
            await self._cancel_expiry()
        except Exception as exc:
            failures.append(exc)
        finally:
            while self._queue:
                try:
                    self._release_event_accounting(self._queue.popleft())
                except Exception as exc:
                    failures.append(exc)
            self._queued_segment_starts.clear()
            self._sealed_segments.clear()
            self._queued_vad_events = 0
            self._started_segment_ids.clear()
        PeerCaptureSessionOwner._raise_cleanup_failures("peer VAD dispatch abort failed", failures)

    async def _submit(self, event: object) -> None:
        if not self.runtime.is_current_generation(self.capture_generation.value):
            return
        ledger = self.runtime.segment_ledger
        if (
            isinstance(event, OwnedVadEvent)
            and ledger is not None
            and ledger.is_segment_terminal(event.segment.identity.segment_id)
            and not (
                isinstance(event.event, SpeechEnd)
                and event.segment.identity.segment_id in self._started_segment_ids
            )
        ):
            return
        worker = self._worker
        if worker is None:
            worker = asyncio.create_task(self._run(), name="peer-vad-dispatch")
            self._worker = worker
        elif worker.done():
            await worker
            raise RuntimeError("peer VAD dispatch worker stopped")
        if isinstance(event, OwnedVadEvent) and isinstance(event.event, SpeechStart):
            self._stream_drop_pending = False
            if ledger is not None and ledger.settings.provider_id == "elevenlabs_scribe":
                self.runtime._current_stream_capture_epoch = event.segment.identity.capture_epoch
        if (
            isinstance(event, OwnedStreamInput)
            and event.event.chunk.size
            and self._stream_drop_pending
        ):
            return
        if isinstance(event, OwnedStreamInput) and event.event.chunk.size:
            binding = event.retention
            if binding is None:
                raise RuntimeError("peer stream audio requires owned retention")
            if not binding.budget.try_reserve(
                binding.dispatcher_owner,
                int(event.event.chunk.nbytes) + int(getattr(event.event.pre_roll, "nbytes", 0)),
                sample_equivalents=(
                    int(event.event.chunk.size) + int(getattr(event.event.pre_roll, "size", 0))
                ),
            ):
                self._stream_drop_pending = True
                await self._submit(
                    OwnedStreamInput(
                        event=CaptureStreamInput(
                            chunk=event.event.chunk[:0],
                            capture=(),
                            boundary_reason="source_discontinuity",
                        ),
                        ledger=event.ledger,
                        settings=event.settings,
                        activation_generation=event.activation_generation,
                        retention=event.retention,
                    )
                )
                return

        queued = self._describe_event(event)
        self._queue.append(queued)
        self._queued_pcm_samples += queued.pcm_samples
        self._queued_content_samples += queued.content_pcm_samples
        self._queued_context_samples += queued.context_pcm_samples
        if queued.pcm_samples == 0:
            self._queued_control_events += 1

        if not isinstance(event, OwnedStreamInput):
            self._queued_vad_events += 1
        segment_id = queued.segment_id
        if segment_id is not None and queued.segment_order is not None:
            if queued.opens_segment:
                self._queued_segment_starts.add(segment_id)
            elif queued.closes_segment and segment_id in self._queued_segment_starts:
                insort(
                    self._sealed_segments,
                    (asyncio.get_running_loop().time(), queued.segment_order, segment_id),
                )
        if self._sealed_segments:
            now = asyncio.get_running_loop().time()
            self._retire_expired_whole_segments(now)
            if len(self._sealed_segments) > self._MAX_WHOLE_UNSENT_SEGMENTS:
                self._retire_oldest_segment(failure_reason="overload")
        self._validate_pcm_accounting()
        if self._queued_control_events > self._MAX_RESERVED_CONTROL_EVENTS:
            raise RuntimeError("peer VAD dispatch exceeded the control event budget")
        if self._sealed_segments or self._expiry_task is not None:
            self._arm_expiry_timer()
        await self._observe_pending_source_work(self._queued_vad_events > 0)
        self._wake.set()
        await asyncio.sleep(0)

    async def _run(self) -> None:
        while True:
            if not self.provider_ingress_ready.is_set():
                await self.provider_ingress_ready.wait()
                continue
            if not self._queue:
                if self._closing:
                    return
                self._wake.clear()
                await self._wake.wait()
                continue
            queued = self._queue.popleft()
            is_stream_input = isinstance(queued.event, OwnedStreamInput)
            if not is_stream_input:
                self._queued_vad_events -= 1
            ledger = None
            try:
                if queued.opens_segment and queued.segment_id is not None:
                    self._queued_segment_starts.discard(queued.segment_id)
                    for index, (_, _, segment_id) in enumerate(self._sealed_segments):
                        if segment_id == queued.segment_id:
                            del self._sealed_segments[index]
                            if not self._sealed_segments:
                                self._arm_expiry_timer()
                            break
                if not self.runtime.is_current_generation(self.capture_generation.value):
                    continue
                ledger = self.runtime.segment_ledger
                if (
                    not is_stream_input
                    and ledger is not None
                    and queued.segment_id is not None
                    and ledger.is_segment_terminal(queued.segment_id)
                    and not (
                        queued.closes_segment and queued.segment_id in self._started_segment_ids
                    )
                ):
                    continue
                if queued.opens_segment and queued.segment_id is not None:
                    self._started_segment_ids.add(queued.segment_id)
                if is_stream_input:
                    await cast(_VadSink, self.sink).handle_stream_input(
                        cast(OwnedStreamInput, queued.event)
                    )
                else:
                    await cast(_VadSink, self.sink).handle_owned_vad_event(queued.event)
            except Exception as exc:
                if self.failure_diagnostics is None:
                    self.failure_diagnostics = replace(
                        stt_failure_report(
                            exc,
                            provider=ledger.settings.provider_id if ledger else "stt",
                            channel="peer",
                            operation="vad",
                        ).diagnostics,
                        generation=self.capture_generation.value,
                        turn_id=str(queued.segment_id) if queued.segment_id is not None else None,
                    )
                raise
            finally:
                self._release_event_accounting(queued)
                if queued.closes_segment and queued.segment_id is not None:
                    self._started_segment_ids.discard(queued.segment_id)
                await self._observe_pending_source_work(self._queued_vad_events > 0)

    def _validate_pcm_accounting(self) -> None:
        if self._queued_pcm_samples > self._queued_content_samples + self._queued_context_samples:
            raise RuntimeError("peer VAD dispatch received PCM without owned range accounting")

    def _retire_expired_whole_segments(self, now: float) -> None:
        ttl_s = self._SEALED_SEGMENT_TTL_S
        while self._sealed_segments and now - self._sealed_segments[0][0] >= ttl_s:
            self._retire_oldest_segment(failure_reason="expired_before_recognition", now=now)

    def _retire_oldest_segment(self, *, failure_reason: str, now: float | None = None) -> None:
        sealed_at, _, segment_id = self._sealed_segments.pop(0)
        self._queued_segment_starts.remove(segment_id)
        retained: deque[_QueuedVadEvent] = deque()
        for queued in self._queue:
            if queued.segment_id == segment_id:
                self._queued_vad_events -= 1
                self._release_event_accounting(queued)
            else:
                retained.append(queued)
        self._queue = retained
        receipt = self.runtime.record_segment_terminal(
            segment_id,
            outcome="expired",
            text_authority="none",
            failure_reason=failure_reason,
        )
        sealed_wait_ms = max(0, int((now - sealed_at) * 1000)) if now is not None else None
        with contextlib.suppress(Exception):
            logger.info(
                "[Recognition] terminal channel=peer utterance_id=%s generation=%s provider=%s "
                "epoch=none turn=none outcome=%s cause=%s text_authority=none "
                "successful_payloads=0 successful_samples=0 successful_bytes=0 "
                "content_bytes=0 context_bytes=0%s",
                segment_id,
                receipt.identity.activation_generation,
                receipt.segment.settings.provider_id,
                receipt.outcome,
                failure_reason,
                (
                    f" sealed_wait_ms={sealed_wait_ms} ttl_ms={int(self._SEALED_SEGMENT_TTL_S * 1000)}"
                    if sealed_wait_ms is not None
                    else ""
                ),
            )

    def _arm_expiry_timer(self) -> None:
        deadline = (
            self._sealed_segments[0][0] + self._SEALED_SEGMENT_TTL_S
            if self._sealed_segments
            else None
        )
        expiry_task = self._expiry_task
        if (
            deadline is not None
            and expiry_task is not None
            and not expiry_task.done()
            and self._expiry_deadline_s == deadline
        ):
            return
        if expiry_task is not None:
            expiry_task.cancel()
            self._expiry_task = None
        self._expiry_deadline_s = deadline
        if deadline is None:
            return
        self._expiry_task = asyncio.create_task(
            self._expire_at(deadline),
            name="peer-vad-expiry",
        )

    async def _expire_at(self, deadline: float) -> None:
        try:
            loop = asyncio.get_running_loop()
            await asyncio.sleep(max(0.0, deadline - loop.time()))
            self._expiry_task = None
            self._expiry_deadline_s = None
            self._retire_expired_whole_segments(loop.time())
            self._arm_expiry_timer()
            self._wake.set()
        except asyncio.CancelledError:
            raise

    async def _cancel_expiry(self) -> None:
        expiry_task = self._expiry_task
        self._expiry_task = None
        self._expiry_deadline_s = None
        if expiry_task is None:
            return
        expiry_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await expiry_task

    def _release_event_accounting(self, queued: _QueuedVadEvent) -> None:
        self._queued_pcm_samples -= queued.pcm_samples
        self._queued_content_samples -= queued.content_pcm_samples
        self._queued_context_samples -= queued.context_pcm_samples
        if queued.pcm_samples == 0:
            self._queued_control_events -= 1
        if isinstance(queued.event, OwnedStreamInput) and queued.event.retention is not None:
            binding = queued.event.retention
            binding.budget.release(binding.dispatcher_owner)

    @staticmethod
    def _describe_event(event: object) -> _QueuedVadEvent:
        if isinstance(event, OwnedStreamInput):
            samples = int(event.event.chunk.size)
            context_samples = int(getattr(event.event.pre_roll, "size", 0))
            return _QueuedVadEvent(
                event=event,
                pcm_samples=samples + context_samples,
                segment_id=None,
                segment_order=None,
                content_pcm_samples=samples,
                context_pcm_samples=context_samples,
                opens_segment=False,
                closes_segment=False,
            )
        raw_event = getattr(event, "event")
        segment = getattr(event, "segment")
        identity = getattr(segment, "identity", None)
        segment_id = getattr(raw_event, "utterance_id", None)
        if not isinstance(segment_id, UUID):
            segment_id = None
        if isinstance(raw_event, SpeechStart):
            pcm_samples = int(raw_event.pre_roll.size + raw_event.chunk.size)
            content_ranges = raw_event.chunk_capture
            opens_segment = True
        elif isinstance(raw_event, SpeechChunk):
            pcm_samples = int(raw_event.chunk.size)
            content_ranges = raw_event.chunk_capture
            opens_segment = False
        else:
            pcm_samples = 0
            content_ranges = ()
            opens_segment = False
        content_pcm_samples = min(
            pcm_samples,
            sum(item.normalized_sample_count for item in content_ranges),
        )
        context_pcm_samples = pcm_samples - content_pcm_samples
        closes_segment = isinstance(raw_event, SpeechEnd)
        return _QueuedVadEvent(
            event=event,
            pcm_samples=pcm_samples,
            segment_id=segment_id,
            segment_order=getattr(identity, "segment_order", None),
            content_pcm_samples=content_pcm_samples,
            context_pcm_samples=context_pcm_samples,
            opens_segment=opens_segment,
            closes_segment=closes_segment,
        )


PeerCaptureSourceFactory = Callable[
    [PeerCaptureSessionConfig, PeerCaptureResolvedTarget],
    Awaitable[object] | object,
]
PeerCaptureVadFactory = Callable[[PeerCaptureSessionConfig], object]
PeerCaptureAudioLoop = Callable[..., Awaitable[None]]


class PeerCaptureSessionOwner:
    resource_fields = (
        "_audio_source",
        "_vad",
        "_direct_voice",
        "_loop_task",
        "_generation",
        "_provider_ingress_ready",
        "_provider_setup_task",
        "_segment_ledger",
        "_smart_turn_owner",
        "_close_task",
        "_desired_active",
        "_lock",
        "_activation_lock",
    )
    stop_ingress = "invalidate generation and desired-active state"
    shutdown_policy = "cancel capture loop, close source, release owner channel"
    late_callback_rule = "late peer callbacks cannot mutate current runtime or output to chatbox"

    def __init__(
        self,
        *,
        admission: PeerCaptureAdmissionPort,
        target_resolver: PeerCaptureTargetResolverPort,
        provider: PeerCaptureProviderPort,
        clock: Clock,
        provider_request_factory: Callable[
            [PeerCaptureSessionConfig, bool],
            object,
        ],
        source_factory: PeerCaptureSourceFactory,
        vad_factory: PeerCaptureVadFactory,
        run_audio_loop: PeerCaptureAudioLoop,
        vad_sink: object,
        state_changed: Callable[[PeerCaptureSessionSnapshot], object] | None = None,
        diagnostic_sink: Callable[[PeerCaptureDiagnostic], object] | None = None,
        local_asr_diagnostic_sink: LocalASRTransitionDiagnosticSink | None = None,
        smart_turn_owner: SmartTurnInferenceOwner | None = None,
        get_direct_voice: DirectVoiceCaptureFactory[PeerCaptureSessionConfig] | None = None,
    ) -> None:
        if not callable(getattr(vad_sink, "handle_owned_vad_event", None)):
            raise TypeError("Peer capture VAD sink requires owned VAD ingress")
        self._admission = admission
        self._target_resolver = target_resolver
        self._provider = provider
        self.clock = clock
        self._provider_request_factory = provider_request_factory
        self._source_factory = source_factory
        self._vad_factory = vad_factory
        self._run_audio_loop = run_audio_loop
        self._vad_sink = vad_sink
        self._get_direct_voice = get_direct_voice
        self._direct_voice: DirectVoiceCapture | None = None
        self._state_changed = state_changed
        self._diagnostic_sink = diagnostic_sink
        self._local_asr_diagnostic_sink = local_asr_diagnostic_sink
        self._smart_turn_owner = smart_turn_owner or SmartTurnInferenceOwner(clock=clock.now)
        self._requested_config: PeerCaptureSessionConfig | None = None
        self._config: PeerCaptureSessionConfig | None = None
        self._resolved_target: PeerCaptureResolvedTarget | None = None
        self._audio_source: object | None = None
        self._vad: object | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._current_stream_capture_epoch: int | None = None
        self._signature: tuple[object, ...] | None = None
        self._provider_signature: tuple[object, ...] | None = None
        self._provider_runtime_signature: tuple[object, ...] | None = None
        self._provider_attachment_token: object | None = None
        self._provider_ingress_ready: asyncio.Event | None = None
        self._provider_setup_task: asyncio.Task[object] | None = None
        self._pending_provider_failures: dict[object, Exception | ErrorDiagnostics | None] = {}
        self._pending_provider_recoveries: dict[
            PeerCaptureTerminalFailureHandler,
            tuple[tuple[object, ...], object],
        ] = {}
        self._provider_status = PeerCaptureProviderStatus.DETACHED
        self._target_status: PeerCaptureTargetStatus | None = None
        self._state = PeerCaptureSessionState.STOPPED
        self._generation = 0
        self._generation_operation: tuple[int, dict[str, str | None]] | None = None
        self._mutation_observations: dict[asyncio.Task | None, _MutationObservation] = {}
        self._desired_active = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._activation_lock = asyncio.Lock()
        self._retired_sources: list[object] = []
        self._last_failure: PeerCaptureDiagnostic | None = None
        self._last_failure_unavailable_reason: str | None = None
        self._admission_reason: str | None = None
        self._retry_required_capture_target = None
        self._capture_generation: _CaptureGeneration | None = None
        self._deferred_loop_diagnostics: dict[asyncio.Task[None], PeerCaptureDiagnostic] = {}
        self._segment_ledgers: deque[PeerAudioSegmentLedger] = deque(maxlen=4096)
        self._segment_ledger: PeerAudioSegmentLedger | None = None
        self._transition_coordinator = LocalASRTransitionCoordinator(
            channel="peer",
            clock=clock.now,
            diagnostic_sink=local_asr_diagnostic_sink,
        )
        self._last_local_asr_transition_status = "idle"
        self._last_smart_turn_state_log: tuple[str, str | None] | None = None

        self._provider_terminal_events: dict[UUID, STTProviderTurnTerminal] = {}
        self._publication_generations: set[int] = set()
        self._publication_generation_activated: Callable[[int], None] | None = None
        self._publication_generation_retired: Callable[[int], None] | None = None
        self.sharing_audio = PeerRecoveryAudio()
        self.sharing_state_changed: Callable[[], None] | None = None
        self._sharing_requested = False
        self._room_cut_generation: int | None = None

    @property
    def sharing_generation(self) -> int | None:
        if (
            not self._closed
            and self._desired_active
            and self._state is PeerCaptureSessionState.RUNNING
            and self._generation in self._publication_generations
            and self._loop_task is not None
            and not self._loop_task.done()
        ):
            return self._generation
        return None

    def set_sharing_route(self, direct: bool) -> None:
        self._sharing_requested = direct
        self.sharing_audio.route(direct and self.sharing_generation is not None)

    def cutoff_sharing_room(self) -> int | None:
        self.sharing_audio.room_cutoff(self.clock.now())
        previous = self._generation
        published = tuple(self._publication_generations)
        for generation in published:
            self._retire_publication_generation(generation)
        if previous not in published:
            return max(published, default=previous - 1)
        self._room_cut_generation = previous
        self._rotate_room_generation_if_ready()
        return previous

    def _rotate_room_generation_if_ready(self) -> None:
        if (
            self._room_cut_generation != self._generation
            or self._state is not PeerCaptureSessionState.RUNNING
        ):
            return
        self._room_cut_generation = None
        self._current_stream_capture_epoch = None
        self._generation += 1
        self._rebind_capture_generation(self._generation)
        self._activate_publication_generation(self._generation)

    @property
    def state(self) -> PeerChannelRuntimeState:
        return self._state

    @property
    def running_config(self) -> PeerCaptureSessionConfig | None:
        if self._desired_active and self._state is PeerCaptureSessionState.RUNNING:
            return self._config
        return None

    async def target_problem(self, config: PeerCaptureSessionConfig) -> str | None:
        resolution = await self._target_resolver.resolve(config.capture_target)
        if resolution.status is PeerCaptureTargetStatus.RESOLVED and resolution.target is not None:
            return None
        return resolution.reason or "capture_target_unavailable"

    def _provider_build_request(
        self,
        config: PeerCaptureSessionConfig,
        warmup: bool,
        *,
        operation: dict[str, str | None],
    ) -> object:
        request = self._provider_request_factory(config, warmup)
        if isinstance(request, ProviderRuntimeBuildRequest):
            return replace(request, **operation)
        return request

    @property
    def snapshot(self) -> PeerCaptureSessionSnapshot:
        return PeerCaptureSessionSnapshot(
            state=self._state,
            provider_status=self._provider_status,
            target_status=self._target_status,
            desired_active=self._desired_active,
            effective_active=(
                self._desired_active and self._loop_task is not None and not self._loop_task.done()
            ),
            generation=self._generation,
            provider_id=self._config.provider_id if self._config is not None else None,
            runtime_signature=self._signature,
            capture_target=(self._config.capture_target if self._config is not None else None),
            resolved_target=self._resolved_target,
            language=self._effective_delivery_language(),
            failure_reason=(self._last_failure.reason if self._last_failure is not None else None),
            admission_reason=self._admission_reason,
            target_reason=self._last_failure_unavailable_reason,
            retry_available=self._can_retry_process_capture(self._config),
            has_source=self._audio_source is not None,
            has_vad=self._vad is not None,
            has_loop_task=self._loop_task is not None,
            requested_delivery_profile=(
                self._delivery_policy_for_config(self._requested_config)[0]
                if self._requested_config is not None
                else "off"
            ),
            effective_delivery_profile=self._effective_delivery_profile(),
            requested_vad_hangover_ms=(
                self._requested_config.vad_hangover_ms
                if self._requested_config is not None
                else None
            ),
            effective_vad_hangover_ms=self._effective_vad_hangover_ms(),
            smart_turn_availability=self._effective_smart_turn_availability(),
            cleanup_debt=len(self._retired_sources),
            closed=self._closed,
            requested_language=(
                self._requested_config.delivery_language
                if self._requested_config is not None
                else None
            ),
            effective_language=self._effective_delivery_language(),
            failure_diagnostics=(
                self._last_failure.failure_diagnostics if self._last_failure else None
            ),
        )

    @property
    def current_signature(self) -> object | None:
        return self._signature

    @property
    def loop_task(self) -> asyncio.Task[None] | None:
        return self._loop_task

    @property
    def source(self) -> object | None:
        return self._audio_source

    @property
    def cleanup_source(self) -> object | None:
        return self._retired_sources[0] if self._retired_sources else None

    @property
    def vad(self) -> object | None:
        return self._vad

    @property
    def current_config(self) -> PeerCaptureSessionConfig | None:
        return self._config

    @property
    def last_failure(self) -> PeerCaptureDiagnostic | None:
        return self._last_failure

    @property
    def last_local_asr_transition_status(self) -> str:
        return self._last_local_asr_transition_status

    @property
    def segment_ledger(self) -> PeerAudioSegmentLedger | None:
        return self._segment_ledger

    @property
    def segment_ledgers(self) -> tuple[PeerAudioSegmentLedger, ...]:
        return tuple(self._segment_ledgers)

    def is_current_recognition_stream(self, stream: RecognitionStreamIdentity) -> bool:
        ledger = self._segment_ledger
        return (
            stream.channel == "peer"
            and self.is_current_generation(stream.activation_generation)
            and ledger is not None
            and ledger.activation_generation == stream.activation_generation
            and self._current_stream_capture_epoch == stream.capture_epoch
            and stream.settings_scope == ledger.settings.recognition_scope
        )

    def bind_publication_generation_observer(
        self,
        *,
        activated: Callable[[int], None],
        retired: Callable[[int], None],
    ) -> None:
        if self._publication_generation_activated is not None:
            raise RuntimeError("peer publication generation observer is already bound")
        self._publication_generation_activated = activated
        self._publication_generation_retired = retired

    def admit_provider_terminal(
        self,
        terminal: STTProviderTurnTerminal,
    ) -> tuple[tuple[AudioSegmentTerminalReceipt, STTProviderTurnTerminal], ...]:
        identity = terminal.identity.segment
        if identity.activation_generation not in self._publication_generations:
            return ()
        ledger = next(
            (
                item
                for item in reversed(self._segment_ledgers)
                if item.contains_segment(identity.segment_id)
            ),
            None,
        )
        if ledger is None:
            return ()
        if ledger.is_segment_terminal(identity.segment_id):
            return ()
        snapshot = ledger.segment_snapshot(identity.segment_id)
        if snapshot is None or snapshot.identity != identity:
            return ()
        self._provider_terminal_events[identity.segment_id] = terminal
        ledger.terminalize(
            identity.segment_id,
            outcome=terminal.outcome,
            now_monotonic_s=self.clock.now(),
            provider_epoch_id=terminal.identity.provider_epoch_id,
            provider_turn_id=terminal.identity.provider_turn_id,
            native_request_id=next(
                (
                    provenance.native_request_id
                    for provenance in terminal.provenance
                    if provenance.native_request_id is not None
                ),
                None,
            ),
            text_authority=terminal.text_authority,
            failure_reason=terminal.failure_reason,
        )
        admitted: list[tuple[AudioSegmentTerminalReceipt, STTProviderTurnTerminal]] = []
        for receipt in ledger.take_ready_terminal_receipts():
            event = self._provider_terminal_events.pop(receipt.identity.segment_id, None)
            if event is not None:
                admitted.append((receipt, event))
        return tuple(admitted)

    def note_input_terminal(
        self, terminal: STTProviderInputTerminal
    ) -> tuple[tuple[AudioSegmentTerminalReceipt, STTProviderTurnTerminal], ...]:
        segment = terminal.identity.segment
        for ledger in reversed(self._segment_ledgers):
            snapshot = ledger.segment_snapshot(segment.segment_id)
            if snapshot is None or snapshot.identity != segment:
                continue
            if terminal.outcome == "submitted":
                ledger.terminalize(
                    segment.segment_id,
                    outcome=terminal.outcome,
                    now_monotonic_s=self.clock.now(),
                    provider_epoch_id=terminal.identity.provider_epoch_id,
                    provider_turn_id=terminal.identity.provider_turn_id,
                    failure_reason=terminal.failure_reason,
                )
            else:
                ledger.terminalize_for_failure(
                    segment.segment_id,
                    outcome=terminal.outcome,
                    now_monotonic_s=self.clock.now(),
                    provider_epoch_id=terminal.identity.provider_epoch_id,
                    provider_turn_id=terminal.identity.provider_turn_id,
                    failure_reason=terminal.failure_reason or terminal.outcome,
                )
            admitted: list[tuple[AudioSegmentTerminalReceipt, STTProviderTurnTerminal]] = []
            for receipt in ledger.take_ready_terminal_receipts():
                legacy = self._provider_terminal_events.pop(receipt.identity.segment_id, None)
                if legacy is not None:
                    admitted.append((receipt, legacy))
            return tuple(admitted)
        return ()

    def record_segment_terminal(
        self,
        segment_id: UUID,
        *,
        outcome: SegmentTerminalOutcome,
        provider_epoch_id: str | None = None,
        provider_turn_id: str | None = None,
        native_request_id: str | None = None,
        text_authority: Literal["authoritative", "degraded", "none"] = "none",
        failure_reason: str | None = None,
    ) -> AudioSegmentTerminalReceipt:
        for ledger in reversed(self._segment_ledgers):
            if ledger.contains_segment(segment_id):
                return ledger.terminalize(
                    segment_id,
                    outcome=outcome,
                    now_monotonic_s=self.clock.now(),
                    provider_epoch_id=provider_epoch_id,
                    provider_turn_id=provider_turn_id,
                    native_request_id=native_request_id,
                    text_authority=text_authority,
                    failure_reason=failure_reason,
                )
        raise KeyError(f"unknown peer audio segment: {segment_id}")

    def _cancel_segment_ledger(self, ledger: PeerAudioSegmentLedger) -> None:
        for receipt in ledger.cancel_unfinished(now_monotonic_s=self.clock.now()):
            with contextlib.suppress(Exception):
                logger.info(
                    "[Recognition] source_cancelled channel=peer utterance_id=%s "
                    "provider=%s generation=%s outcome=%s",
                    receipt.identity.segment_id,
                    receipt.segment.settings.provider_id,
                    receipt.identity.activation_generation,
                    receipt.outcome,
                )

    def lifecycle_owner_snapshot(self) -> dict[str, object]:
        return {
            "owner": "PeerCaptureSessionOwner",
            "resource_fields": self.resource_fields,
            "stop_ingress": self.stop_ingress,
            "shutdown_policy": self.shutdown_policy,
            "late_callback_rule": self.late_callback_rule,
            "local_asr_transition": self._transition_coordinator.lifecycle_snapshot(),
        }

    def mutation_authority(self, task: asyncio.Task | None) -> bool | None:
        observation = self._mutation_observations.get(task)
        if observation is None:
            return None
        return observation.generation == self._generation and (
            not observation.requires_setup_authority or self._provider_setup_task is task
        )

    def pending_mutations(self) -> tuple[bool, ...]:
        return tuple(
            observation.enabled
            for task, observation in self._mutation_observations.items()
            if self.mutation_authority(task)
        )

    def _advance_generation(self) -> int:
        if self._direct_voice is not None:
            self._direct_voice.retire()
        self._generation += 1
        return self._generation

    async def apply_intent(
        self,
        config: PeerCaptureSessionConfig,
        *,
        enabled: bool,
        restart: bool = False,
        stop_mode: Literal["retain", "release"] = "retain",
    ) -> PeerCaptureSessionSnapshot:
        try:
            return await self._apply_intent(
                config, enabled=enabled, restart=restart, stop_mode=stop_mode
            )
        finally:
            self._mutation_observations.pop(asyncio.current_task(), None)
            self._notify_state_changed()

    async def _apply_intent(
        self,
        config: PeerCaptureSessionConfig,
        *,
        enabled: bool,
        restart: bool = False,
        stop_mode: Literal["retain", "release"] = "retain",
    ) -> PeerCaptureSessionSnapshot:
        if stop_mode not in {"retain", "release"}:
            raise ValueError("stop_mode must be 'retain' or 'release'")
        transition_only = False
        setup_to_cancel: asyncio.Task[object] | None = None
        current_task = asyncio.current_task()
        provider_operation = current_diagnostic_operation()
        async with self._lock:
            if self._closed:
                raise RuntimeError("PeerCaptureSessionOwner is closed")
            invalidate_qwen = config.invalidates_provider(self._config)
            restart = restart or invalidate_qwen
            direct_selected = config.provider_id == DIRECT_VOICE_PROVIDER_ID
            was_direct = (
                self._config is not None and self._config.provider_id == DIRECT_VOICE_PROVIDER_ID
            )
            restart = restart or direct_selected != was_direct
            self._requested_config = config
            if enabled and not direct_selected:
                requested_profile, _threshold = self._delivery_policy_for_config(config)
                if requested_profile == "on":
                    self._smart_turn_owner.request_prepare()
            if (
                enabled
                and self.running_config is not None
                and not restart
                and self._signature == config.runtime_signature
            ):
                self._config = config
                self._rebind_capture_generation(self._generation)
                self._notify_state_changed()
                return self.snapshot
            if enabled and not restart and config.retains_source(self.running_config):
                transition_only = True
                generation = self._generation
                setup_to_cancel = self._provider_setup_task
                self._provider_setup_task = current_task
            else:
                previous_generation = self._generation
                generation = self._advance_generation()
                self._generation_operation = (generation, provider_operation)
                self._retire_publication_generation(previous_generation)
                self._config = config
                self._desired_active = enabled
                self._state = (
                    PeerCaptureSessionState.STARTING
                    if enabled
                    else PeerCaptureSessionState.STOPPING
                )
                if enabled:
                    if (
                        self._last_failure is not None
                        and self._last_failure.reason is PeerCaptureFailureReason.ADMISSION_REJECTED
                    ):
                        self._last_failure = None
                        self._admission_reason = None
                    setup_to_cancel = self._provider_setup_task
                    self._provider_setup_task = current_task
                else:
                    setup_to_cancel = self._provider_setup_task
            self._mutation_observations[current_task] = _MutationObservation(
                generation, enabled, requires_setup_authority=enabled
            )
            self._notify_state_changed()
        if setup_to_cancel is not None and setup_to_cancel is not current_task:
            setup_to_cancel.cancel()
        if setup_to_cancel is not None:
            await self._transition_coordinator.cancel_current()
        try:
            async with self._activation_lock:
                if transition_only:
                    await self._transition_running_provider(
                        config, generation=generation, provider_operation=provider_operation
                    )
                    return self.snapshot
                if not enabled:
                    release_mode: Literal["dormant", "abort"] = (
                        "dormant"
                        if stop_mode == "retain"
                        and config.provider_id
                        in {
                            "local_cpu_auto",
                            "local_cohere_nano",
                            "local_gigaam",
                            "local_fun_asr_nano",
                        }
                        and self._provider_signature == config.provider_signature
                        else "abort"
                    )
                    await self._teardown_resources(
                        target_state=PeerCaptureSessionState.STOPPED,
                        generation=generation,
                        release_mode=release_mode,
                    )
                    return self.snapshot
                if invalidate_qwen:
                    await self._teardown_resources(
                        target_state=PeerCaptureSessionState.STOPPED,
                        generation=generation,
                        release_mode="abort",
                    )
                await self._start_generation(
                    generation, config, provider_operation=provider_operation
                )
                return self.snapshot
        except asyncio.CancelledError:
            if generation != self._generation or self._closed:
                return self.snapshot
            raise
        finally:
            if current_task is not None:
                async with self._lock:
                    if self._provider_setup_task is current_task:
                        self._provider_setup_task = None

    async def apply_policy(
        self,
        *,
        config: PeerCaptureSessionConfig,
        desired_active: bool,
        stop_mode: Literal["retain", "release"] = "retain",
    ) -> None:
        await self.apply_intent(
            config,
            enabled=desired_active,
            stop_mode=stop_mode,
        )

    async def prepare_provider(
        self,
        config: PeerCaptureSessionConfig,
    ) -> PeerCaptureSessionSnapshot:
        async with self._lock:
            if self._closed:
                raise RuntimeError("PeerCaptureSessionOwner is closed")
            if (
                self._desired_active
                or self._audio_source is not None
                or self._loop_task is not None
            ):
                return self.snapshot
            direct_selected = config.provider_id == DIRECT_VOICE_PROVIDER_ID
            invalidate_qwen = config.invalidates_provider(self._config)
            generation = self._advance_generation()
            provider_operation = current_diagnostic_operation()
            self._generation_operation = (generation, provider_operation)
            if not direct_selected:
                self._config = config
                self._state = PeerCaptureSessionState.PROVIDER_PENDING
                self._provider_status = PeerCaptureProviderStatus.PENDING
            self._last_failure = None
            self._admission_reason = None
            self._notify_state_changed()
        async with self._activation_lock:
            if generation != self._generation or self._closed:
                return self.snapshot
            if direct_selected:
                await self._teardown_resources(
                    target_state=PeerCaptureSessionState.STOPPED,
                    generation=generation,
                    release_mode="abort",
                    release_provider=(
                        self._provider_status is not PeerCaptureProviderStatus.DETACHED
                        or self._provider_signature is not None
                    ),
                )
                if generation == self._generation and not self._closed:
                    self._config = self._requested_config = config
                    self._emit_event(PeerCaptureDiagnosticEvent.PROVIDER_CHANGED)
                    self._notify_state_changed()
                return self.snapshot
            if invalidate_qwen:
                await self._provider.release(mode="abort")
                self._retire_provider_attachment()
                self._provider_signature = None
            reusable = (
                self._provider.is_ready(config)
                and self._provider_signature == config.provider_signature
                and self._provider_runtime_signature == config.runtime_signature
            )
            attachment_token = self._provider_attachment_token
            failure_diagnostics: Exception | ErrorDiagnostics | None = None
            if reusable:
                result_status = PeerCaptureProviderMutationStatus.APPLIED
                failure_reason = None
                pending_failure = None
            else:
                attachment_token = object()
                self._pending_provider_failures[attachment_token] = None
                try:
                    result = await self._provider.replace(
                        self._provider_build_request(
                            config, config.local_provider, operation=provider_operation
                        ),
                        start=False,
                        on_terminal_failure=self._provider_failure_handler(attachment_token),
                    )
                except asyncio.CancelledError:
                    self._pending_provider_failures.pop(attachment_token, None)
                    raise
                except Exception as exc:
                    self._pending_provider_failures.pop(attachment_token, None)
                    result_status = PeerCaptureProviderMutationStatus.FAILED
                    failure_reason = type(exc).__name__
                    failure_diagnostics = exc
                    pending_failure = None
                else:
                    result_status = result.status
                    failure_reason = result.reason
                    failure_diagnostics = result.failure_diagnostics
                    pending_failure = self._pending_provider_failures.pop(
                        attachment_token,
                        None,
                    )
            if generation != self._generation or self._closed:
                if not reusable and result_status is PeerCaptureProviderMutationStatus.APPLIED:
                    await self._provider.release(mode="abort")
                return self.snapshot
            if pending_failure is not None:
                await self._fault_current_generation_locked(
                    generation,
                    config=config,
                    reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                    exception=pending_failure,
                )
                return self.snapshot
            if result_status is PeerCaptureProviderMutationStatus.APPLIED:
                self._provider_signature = config.provider_signature
                self._signature = config.runtime_signature
                if not reusable:
                    self._commit_provider_attachment(
                        attachment_token, runtime_signature=config.runtime_signature
                    )
                self._provider_status = PeerCaptureProviderStatus.READY
                self._state = PeerCaptureSessionState.STOPPED
                self._emit_event(PeerCaptureDiagnosticEvent.PROVIDER_CHANGED)
            elif result_status is PeerCaptureProviderMutationStatus.PENDING:
                self._provider_status = PeerCaptureProviderStatus.PENDING
                self._state = PeerCaptureSessionState.PROVIDER_PENDING
                self._admission_reason = failure_reason
            elif result_status is PeerCaptureProviderMutationStatus.SUPERSEDED:
                self._provider_status = PeerCaptureProviderStatus.DETACHED
                self._state = PeerCaptureSessionState.STOPPED
            else:
                await self._fault_current_generation_locked(
                    generation,
                    config=config,
                    reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                    exception=failure_diagnostics,
                )
                return self.snapshot
            self._notify_state_changed()
            return self.snapshot

    def _can_retry_process_capture(self, config: PeerCaptureSessionConfig | None) -> bool:
        return (
            self._state is PeerCaptureSessionState.FAULTED
            and config is not None
            and config.capture_target == self._retry_required_capture_target
        )

    async def retry_process_capture(
        self,
        *,
        config: PeerCaptureSessionConfig | None = None,
    ) -> bool:
        try:
            return await self._retry_process_capture(config=config)
        finally:
            self._mutation_observations.pop(asyncio.current_task(), None)
            self._notify_state_changed()

    async def _retry_process_capture(
        self,
        *,
        config: PeerCaptureSessionConfig | None = None,
    ) -> bool:
        target_config = config or self._config
        if target_config is None:
            return False
        async with self._lock:
            if not self._can_retry_process_capture(target_config):
                return False
            generation = self._advance_generation()
            provider_operation = current_diagnostic_operation()
            self._generation_operation = (generation, provider_operation)
            self._config = target_config
            self._desired_active = True
            self._mutation_observations[asyncio.current_task()] = _MutationObservation(
                generation, True, requires_setup_authority=False
            )
            self._state = PeerCaptureSessionState.STARTING
            self._notify_state_changed()
        async with self._activation_lock:
            await self._start_generation(
                generation, target_config, provider_operation=provider_operation
            )
        return self._state is PeerCaptureSessionState.RUNNING

    async def warmup(self) -> None:
        if (
            self._desired_active
            and self._state is PeerCaptureSessionState.RUNNING
            and self._direct_voice is None
        ):
            await self._provider.warmup()

    async def suspend_provider_consumer(self) -> None:
        async with self._lock:
            if self._closed:
                return
            generation = self._advance_generation()
            self._desired_active = False
            self._state = PeerCaptureSessionState.STOPPING
            self._notify_state_changed()
        setup_task = self._provider_setup_task
        if setup_task is not None and setup_task is not asyncio.current_task():
            setup_task.cancel()
        await self._transition_coordinator.cancel_current()
        async with self._activation_lock:
            await self._teardown_resources(
                target_state=PeerCaptureSessionState.STOPPED,
                generation=generation,
                release_mode="drain",
                release_provider=False,
            )

    def prepare_provider_recovery(
        self,
        config: PeerCaptureSessionConfig,
    ) -> PeerCaptureTerminalFailureHandler:
        if self._closed:
            raise RuntimeError("PeerCaptureSessionOwner is closed")
        attachment_token = object()
        self._pending_provider_failures[attachment_token] = None

        on_terminal_failure = self._provider_failure_handler(attachment_token)
        self._pending_provider_recoveries[on_terminal_failure] = (
            config.provider_signature,
            attachment_token,
        )
        return on_terminal_failure

    def abort_provider_recovery(
        self,
        on_terminal_failure: PeerCaptureTerminalFailureHandler,
    ) -> bool:
        pending = self._pending_provider_recoveries.pop(on_terminal_failure, None)
        if pending is None:
            return False
        self._pending_provider_failures.pop(pending[1], None)
        return True

    async def adopt_recovered_provider(
        self,
        config: PeerCaptureSessionConfig,
        *,
        on_terminal_failure: PeerCaptureTerminalFailureHandler | None = None,
    ) -> None:
        async with self._activation_lock:
            pending = (
                self._pending_provider_recoveries.get(on_terminal_failure)
                if on_terminal_failure is not None
                else None
            )
            if on_terminal_failure is not None and (
                pending is None or pending[0] != config.provider_signature
            ):
                if self._provider.is_ready(config):
                    await self._provider.release(mode="abort")
                raise RuntimeError("recovered Peer provider has no matching owner callback")
            if not self._provider.is_ready(config):
                if on_terminal_failure is not None:
                    self.abort_provider_recovery(on_terminal_failure)
                raise RuntimeError("recovered Peer provider is not attached")
            attachment_token = pending[1] if pending is not None else None
            pending_failure = (
                self._pending_provider_failures.pop(attachment_token, None)
                if attachment_token is not None
                else None
            )
            async with self._lock:
                if self._closed:
                    raise RuntimeError("PeerCaptureSessionOwner is closed")
                if self._state is not PeerCaptureSessionState.STOPPED:
                    raise RuntimeError("Peer provider recovery requires suspended capture")
                self._config = config
                self._provider_signature = config.provider_signature
                self._commit_provider_attachment(
                    attachment_token,
                    runtime_signature=config.runtime_signature,
                    recovery_handler=on_terminal_failure,
                )
                self._provider_status = PeerCaptureProviderStatus.READY
                self._notify_state_changed()
            if pending_failure is not None:
                await self._fault_current_generation_locked(
                    self._generation,
                    config=config,
                    reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                )

    async def handle_terminal_provider_failure(self, exc: Exception) -> None:
        await self._on_terminal_stt_failure(
            exc,
            attachment_token=self._provider_attachment_token,
        )

    async def close(self) -> None:
        if self._close_task is None or (
            self._close_task.done() and (self._direct_voice is not None or self._retired_sources)
        ):
            self._close_task = asyncio.create_task(
                self._close_owned_resources(),
                name="PeerCaptureSessionOwner:close",
            )
        await asyncio.shield(self._close_task)

    async def _close_owned_resources(self) -> None:
        async with self._lock:
            self._closed = True
            generation = self._advance_generation()
            self._desired_active = False
            self._state = PeerCaptureSessionState.STOPPING
            self._notify_state_changed()
        try:
            await self._transition_coordinator.close()
            setup_task = self._provider_setup_task
            if setup_task is not None and setup_task is not asyncio.current_task():
                setup_task.cancel()
            async with self._activation_lock:
                await self._teardown_resources(
                    target_state=PeerCaptureSessionState.STOPPED,
                    generation=generation,
                    release_mode="abort",
                )
            self._pending_provider_failures.clear()
            self._pending_provider_recoveries.clear()
        finally:
            await self._smart_turn_owner.close()

    async def _transition_running_provider(
        self,
        config: PeerCaptureSessionConfig,
        *,
        generation: int,
        provider_operation: dict[str, str | None],
    ) -> None:
        options = config.session_options or LocalASRSessionOptions(
            source_language=config.language.source_language,
            source_mode=config.language.source_mode,
        )
        transition_request = LocalASRTransitionRequest(
            channel="peer",
            requested_provider=config.provider_id,
            actual_provider=(
                self._config.provider_id if self._config is not None else config.provider_id
            ),
            model_id=config.model_id,
            session_options=options,
            trigger="settings",
        )

        async def prepare(
            prepared_request: LocalASRTransitionRequest,
            transition_generation: int,
        ) -> PreparedLocalASRTransition:
            return PreparedLocalASRTransition(
                request=prepared_request,
                provider=self._provider_build_request(config, True, operation=provider_operation),
                generation=transition_generation,
            )

        async def commit(prepared: PreparedLocalASRTransition) -> None:
            async with self._lock:
                if self._generation != generation or not self._desired_active:
                    raise RuntimeError("peer provider transition superseded")
            attachment_token = object()
            self._pending_provider_failures[attachment_token] = None
            try:
                result = await self._provider.handoff(
                    prepared.provider,
                    start=True,
                    on_terminal_failure=self._provider_failure_handler(attachment_token),
                )
            except asyncio.CancelledError:
                self._pending_provider_failures.pop(attachment_token, None)
                await self._provider.cancel_handoff()
                raise
            except Exception:
                self._pending_provider_failures.pop(attachment_token, None)
                raise
            if result.status is not PeerCaptureProviderMutationStatus.APPLIED:
                self._pending_provider_failures.pop(attachment_token, None)
                if result.status is PeerCaptureProviderMutationStatus.FAILED:
                    native = result.failure_diagnostics
                    if native is None:
                        native = replace(
                            stt_failure_report(
                                None,
                                provider=config.provider_id,
                                channel="peer",
                                operation="provider_handoff",
                            ).diagnostics,
                            generation=generation,
                            **provider_operation,
                        )
                        emit_failure(logger, native, stage=native.operation)
                    async with self._lock:
                        if self._generation == generation and self._desired_active:
                            diagnostic = PeerCaptureDiagnostic(
                                event=PeerCaptureDiagnosticEvent.FAILURE,
                                generation=generation,
                                state=self._state,
                                provider_id=config.provider_id,
                                reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                                capture_kind=config.capture_target.kind,
                                failure_diagnostics=native,
                            )
                            self._last_failure = diagnostic
                            self._emit_failure(diagnostic)
                    raise _PeerCaptureProviderHandoffFailed(native)
                raise _PeerCaptureProviderHandoffFailed(result.failure_diagnostics)
            pending_failure = self._pending_provider_failures.pop(attachment_token, None)
            async with self._lock:
                if self._generation == generation and self._desired_active:
                    self._config = config
                    self._provider_signature = config.provider_signature
                    self._signature = config.runtime_signature
                    self._commit_provider_attachment(
                        attachment_token, runtime_signature=config.runtime_signature
                    )
                    self._last_failure = None
                    self._rebind_segment_ledger(generation, config)
            if pending_failure is not None:
                await self._fault_current_generation_locked(
                    generation,
                    config=config,
                    reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                    exception=pending_failure,
                )

        outcome = await self._transition_coordinator.request_transition(
            transition_request,
            prepare=prepare,
            commit=commit,
        )
        self._last_local_asr_transition_status = outcome.status

    async def _start_generation(
        self,
        generation: int,
        config: PeerCaptureSessionConfig,
        *,
        provider_operation: dict[str, str | None],
    ) -> None:
        if self._is_superseded(generation):
            return
        if self._direct_voice is not None:
            await self._teardown_resources(
                target_state=PeerCaptureSessionState.STARTING,
                generation=generation,
                release_mode="abort",
            )
            if self._is_superseded(generation):
                return
        if self._retired_sources:
            cleanup_failures: list[Exception] = []
            await self._retry_retired_cleanup_debt(cleanup_failures, tuple(self._retired_sources))
            if cleanup_failures:
                diagnostics = exception_diagnostics(
                    ExceptionGroup("peer source cleanup incomplete", cleanup_failures),
                    component="capture.peer",
                    operation="cleanup",
                    code="capture.peer.cleanup_failed",
                    fields={"cleanup_confirmed": False},
                )
                if not self._is_superseded(generation):
                    self._state = PeerCaptureSessionState.FAULTED
                    previous = self._last_failure
                    if previous is not None and previous.failure_diagnostics is not None:
                        self._last_failure = replace(
                            previous,
                            failure_diagnostics=replace(
                                previous.failure_diagnostics,
                                causes=(*previous.failure_diagnostics.causes[-15:], diagnostics),
                                causes_truncated=(
                                    previous.failure_diagnostics.causes_truncated
                                    or len(previous.failure_diagnostics.causes) >= 16
                                ),
                            ),
                        )
                    self._notify_state_changed()
                emit_failure(logger, diagnostics, disposition="degraded", stage="cleanup")
                self._raise_cleanup_failures("peer source cleanup incomplete", cleanup_failures)
            if self._is_superseded(generation):
                return
        source = None
        provider_ready = False
        startup_failure_reason = PeerCaptureFailureReason.PROVIDER_FAILED
        load_started_at = self.clock.now()
        try:
            admission = await self._admission.admit(config)
            if self._is_superseded(generation):
                return
            self._emit_event(PeerCaptureDiagnosticEvent.ADMISSION_CHANGED)
            self._admission_reason = admission.reason
            if admission.status is PeerCaptureAdmissionStatus.PENDING:
                self._state = PeerCaptureSessionState.ADMISSION_PENDING
                self._provider_status = PeerCaptureProviderStatus.PENDING
                self._notify_state_changed()
                return
            if admission.status is PeerCaptureAdmissionStatus.REJECTED:
                self._desired_active = admission.retain_intent
                raise _PeerCaptureAdmissionRejected(
                    admission.reason or "peer capture admission rejected"
                )
            self._state = PeerCaptureSessionState.TARGET_RESOLVING
            self._target_status = PeerCaptureTargetStatus.PENDING
            self._notify_state_changed()
            resolution = await self._target_resolver.resolve(config.capture_target)
            if self._is_superseded(generation):
                return
            if (
                resolution.status is not PeerCaptureTargetStatus.RESOLVED
                or resolution.target is None
            ):
                self._last_failure_unavailable_reason = resolution.reason
                raise _PeerCaptureTargetUnavailable(resolution.reason or "target_unavailable")
            self._resolved_target = resolution.target
            self._target_status = PeerCaptureTargetStatus.RESOLVED
            self._emit_event(PeerCaptureDiagnosticEvent.TARGET_CHANGED)
            try:
                opening = self._source_factory(config, resolution.target)
                source = await opening if inspect.isawaitable(opening) else opening
            except asyncio.CancelledError:
                raise
            except AudioSourceOpenFailure as exc:
                self._retain_retired_source(exc.source)
                raise _PeerCaptureSourceOpenFailed from exc
            except Exception as exc:
                raise _PeerCaptureSourceOpenFailed from exc
            try:
                vad = self._vad_factory(config)
            except Exception as exc:
                raise _PeerCaptureVadFailed from exc
            if self._is_superseded(generation):
                await self._close_if_possible(source)
                return
            async with self._lock:
                superseded = self._is_superseded(generation)
                if not superseded:
                    old_loop = self._loop_task
                    old_source = self._audio_source
                    old_segment_ledger = self._segment_ledger
                    self._loop_task = None
                    self._audio_source = None
                    self._vad = None
                    self._segment_ledger = None
                    self._capture_generation = None
                    self._provider_ingress_ready = None
                    self._signature = None
            if superseded:
                await self._close_if_possible(source)
                return
            startup_failure_reason = PeerCaptureFailureReason.CLEANUP_FAILED
            try:
                await self._cancel_loop(old_loop)
                if old_segment_ledger is not None:
                    self._cancel_segment_ledger(old_segment_ledger)
                await self._close_if_possible(old_source)
            except BaseException:
                self._retain_retired_source(old_source)
                raise
            startup_failure_reason = PeerCaptureFailureReason.PROVIDER_FAILED
            if config.provider_id == DIRECT_VOICE_PROVIDER_ID:
                if self._provider_signature is not None or old_segment_ledger is not None:
                    self._retire_provider_attachment()
                    await self._provider.release(mode="abort")
                    self._provider_signature = None
                async with self._lock:
                    superseded = self._is_superseded(generation)
                    if not superseded:
                        acquire = self._get_direct_voice
                        direct_voice = acquire(config) if acquire is not None else None
                        if direct_voice is None:
                            raise RuntimeError("direct voice translation is unavailable")
                        self._direct_voice = direct_voice
                        self._audio_source = source
                        self._vad = vad
                        self._signature = config.runtime_signature
                        self._capture_generation = _CaptureGeneration(generation)
                        self._loop_task = self._create_task(
                            self._run_direct_loop(
                                source=source,
                                vad=vad,
                                target_sample_rate_hz=config.target_sample_rate_hz,
                                generation=generation,
                                direct_voice=direct_voice,
                            ),
                            task_name="session-loop",
                        )
                        self._loop_task.add_done_callback(
                            lambda task: self._on_loop_task_done(task, generation=generation)
                        )
                        self._provider_status = PeerCaptureProviderStatus.READY
                        self._retry_required_capture_target = None
                        self._state = PeerCaptureSessionState.RUNNING
                        self._last_failure = None
                if superseded:
                    await self._close_if_possible(source)
                    return
                self._emit_event(PeerCaptureDiagnosticEvent.PROVIDER_CHANGED)
                self._notify_state_changed()
                return
            provider_ingress_ready = asyncio.Event()
            async with self._lock:
                superseded = self._is_superseded(generation)
                if not superseded:
                    reusable = (
                        self._provider.is_ready(config)
                        and self._provider_signature == config.provider_signature
                        and self._provider_runtime_signature == config.runtime_signature
                    )
                    attachment_token = self._provider_attachment_token if reusable else object()
                    segment_ledger = PeerAudioSegmentLedger(
                        activation_generation=generation,
                        settings=self._segment_settings_snapshot(
                            config, provider_activation=attachment_token
                        ),
                    )
                    self._audio_source = source
                    self._vad = vad
                    self._signature = config.runtime_signature
                    self._segment_ledger = segment_ledger
                    self._segment_ledgers.append(segment_ledger)
                    self._activate_publication_generation(generation)
                    capture_generation = _CaptureGeneration(generation)
                    self._capture_generation = capture_generation
                    self._provider_ingress_ready = provider_ingress_ready
                    self._state = PeerCaptureSessionState.STARTING
                    loop_task = self._create_task(
                        self._run_peer_loop_guarded(
                            source=source,
                            vad=vad,
                            target_sample_rate_hz=config.target_sample_rate_hz,
                            capture_generation=capture_generation,
                            segment_ledger=segment_ledger,
                            provider_ingress_ready=provider_ingress_ready,
                        ),
                        task_name="session-loop",
                    )
                    loop_task.add_done_callback(
                        lambda task: self._on_loop_task_done(
                            task, generation=capture_generation.value
                        )
                    )
                    self._loop_task = loop_task
            if superseded:
                await self._close_if_possible(source)
                return
            self._notify_state_changed()
            if not reusable:
                self._pending_provider_failures[attachment_token] = None
                self._provider_status = PeerCaptureProviderStatus.PENDING
                self._notify_state_changed()
                request = self._provider_build_request(
                    config,
                    config.local_provider,
                    operation=provider_operation,
                )
                try:
                    result = await self._provider.replace(
                        request,
                        start=False,
                        on_terminal_failure=self._provider_failure_handler(attachment_token),
                    )
                except BaseException:
                    self._pending_provider_failures.pop(attachment_token, None)
                    raise
                if result.status is PeerCaptureProviderMutationStatus.PENDING:
                    self._pending_provider_failures.pop(attachment_token, None)
                    self._state = PeerCaptureSessionState.PROVIDER_PENDING
                    self._provider_status = PeerCaptureProviderStatus.PENDING
                    self._admission_reason = result.reason
                    self._notify_state_changed()
                    return
                if result.status is PeerCaptureProviderMutationStatus.SUPERSEDED:
                    self._pending_provider_failures.pop(attachment_token, None)
                    raise RuntimeError("owned Peer STT replacement was superseded")
                if result.status is not PeerCaptureProviderMutationStatus.APPLIED:
                    self._pending_provider_failures.pop(attachment_token, None)
                    await self._fault_current_generation_locked(
                        generation,
                        config=config,
                        reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                        exception=result.failure_diagnostics,
                    )
                    self._emit_local_asr_diagnostic(
                        config,
                        outcome="failed",
                        load_started_at=load_started_at,
                        failure_type=result.reason,
                    )
                    return
            provider_ready = True
            pending_failure = (
                self._pending_provider_failures.pop(attachment_token, None)
                if not reusable
                else None
            )
            if not reusable:
                self._commit_provider_attachment(
                    attachment_token, runtime_signature=config.runtime_signature
                )
            if pending_failure is not None:
                await self._fault_current_generation_locked(
                    generation,
                    config=config,
                    reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                    exception=pending_failure,
                )
                self._emit_local_asr_diagnostic(
                    config,
                    outcome="failed",
                    load_started_at=load_started_at,
                    failure_type=type(pending_failure).__name__,
                )
                return
            if self._is_superseded(generation):
                await self._provider.release(mode="abort")
                return
            await self._provider.start_ingress()
            if self._is_superseded(generation):
                await self._provider.release(mode="abort")
                return
            should_release = False
            async with self._lock:
                should_release = generation != self._generation or not self._desired_active
                if not should_release:
                    self._provider_signature = config.provider_signature
                    self._provider_status = PeerCaptureProviderStatus.READY
                    self._retry_required_capture_target = None
                    self._state = PeerCaptureSessionState.RUNNING
                    self._last_failure = None
                    provider_ingress_ready.set()
            if should_release:
                await self._provider.release(mode="abort")
                return
            self._emit_event(PeerCaptureDiagnosticEvent.PROVIDER_CHANGED)
            self._notify_state_changed()
        except asyncio.CancelledError:
            if source is not None and self._audio_source is not source:
                try:
                    await self._close_if_possible(source)
                except asyncio.CancelledError:
                    self._retain_retired_source(source)
                    raise
                except Exception as exc:
                    self._retain_retired_source(source)
                    self._log_loop_exception("cleanup_failed", exc, generation=generation)
            raise
        except Exception as exc:
            if isinstance(
                exc,
                (
                    _PeerCaptureAdmissionRejected,
                    _PeerCaptureTargetUnavailable,
                    _PeerCaptureSourceOpenFailed,
                    _PeerCaptureVadFailed,
                ),
            ):
                reason = self._failure_reason_from_startup_exception(config, exc)
            elif provider_ready:
                reason = self._failure_reason_from_startup_exception(config, exc)
            else:
                reason = startup_failure_reason
            await self._fault_current_generation_locked(
                generation,
                config=config,
                reason=reason,
                exception=exc,
                detached_source=source if self._audio_source is not source else None,
            )
            self._emit_local_asr_diagnostic(
                config,
                outcome="failed",
                load_started_at=load_started_at,
                failure_type=type(exc).__name__,
            )

    async def _run_direct_loop(
        self,
        *,
        source: object,
        vad: object,
        target_sample_rate_hz: int,
        generation: int,
        direct_voice: DirectVoiceCapture,
    ) -> None:
        try:
            await self._run_audio_loop(
                source=source,
                vad=vad,
                sink=None,
                target_sample_rate_hz=target_sample_rate_hz,
                monotonic_clock=self.clock.now,
                direct_voice=direct_voice,
            )
        except Exception as exc:
            await self._on_runtime_failure(exc, generation=generation, config=self._config)
            return
        await self._on_source_exit(source, generation)

    async def _run_peer_loop_guarded(
        self,
        *,
        source: object,
        vad: object,
        target_sample_rate_hz: int,
        capture_generation: _CaptureGeneration,
        segment_ledger: PeerAudioSegmentLedger,
        provider_ingress_ready: asyncio.Event,
    ) -> None:
        guarded_sink = _GenerationGuardedVadSink(
            sink=self._vad_sink,
            runtime=self,
            capture_generation=capture_generation,
            provider_ingress_ready=provider_ingress_ready,
        )
        try:
            await self._run_audio_loop(
                source=source,
                vad=vad,
                sink=guarded_sink,
                target_sample_rate_hz=target_sample_rate_hz,
                segment_ledger=segment_ledger,
                monotonic_clock=self.clock.now,
                smart_turn_owner=self._smart_turn_owner,
            )
            drain = self._terminal_reason_from_source(source) in {None, "closed"}
            if drain and not provider_ingress_ready.is_set():
                async with self._activation_lock:
                    drain = provider_ingress_ready.is_set()
            if drain:
                await guarded_sink.finish()
            else:
                await guarded_sink.abort()
        except asyncio.CancelledError:
            try:
                await guarded_sink.abort()
            except Exception as cleanup_exc:
                self._log_loop_exception(
                    "cleanup_failed", cleanup_exc, generation=capture_generation.value
                )
            raise
        except Exception as exc:
            primary = guarded_sink.failure_diagnostics or replace(
                stt_failure_report(
                    exc, provider="stt", channel="peer", operation="source_read"
                ).diagnostics,
                component="capture.peer",
                generation=capture_generation.value,
                code="capture.peer.peer_runtime_failed",
            )
            if (
                self._generation_operation is not None
                and self._generation_operation[0] == capture_generation.value
            ):
                primary = replace(primary, **self._generation_operation[1])
            current = capture_generation.value == self._generation and not self._closed
            emit_failure(
                logger,
                primary,
                stage=primary.operation,
                severity="error" if current else "info",
                disposition="failed" if current else "superseded",
            )
            cleanup_failures: list[Exception] = []
            try:
                await guarded_sink.abort()
            except Exception as cleanup_exc:
                if cleanup_exc is not exc:
                    cleanup_failures.append(cleanup_exc)
                    self._log_loop_exception(
                        "cleanup_failed",
                        cleanup_exc,
                        generation=capture_generation.value,
                        cause_diagnostics=primary,
                    )
            try:
                await self._on_runtime_failure(
                    primary,
                    generation=capture_generation.value,
                    config=self._config,
                    failure_observed=True,
                )
            except Exception as cleanup_exc:
                cleanup_failures.append(cleanup_exc)
                self._log_loop_exception(
                    "cleanup_failed",
                    cleanup_exc,
                    generation=capture_generation.value,
                    cause_diagnostics=primary,
                )
            if cleanup_failures:
                raise ExceptionGroup(
                    "peer runtime failure cleanup failed", [exc, *cleanup_failures]
                ) from None
            return
        await self._on_source_exit(source, capture_generation.value)

    async def _on_source_exit(self, source: object, generation: int) -> None:
        terminal_reason = self._terminal_reason_from_source(source)
        if terminal_reason not in {None, "closed"}:
            await self._fault_current_generation(
                generation,
                config=self._config,
                reason=self._failure_reason_from_terminal_source(terminal_reason),
                exception=self._terminal_diagnostics_from_source(source),
            )
        else:
            await self._complete_current_generation(generation)

    async def _complete_current_generation(self, generation: int) -> None:
        async with self._activation_lock:
            async with self._lock:
                if (
                    generation != self._generation
                    or self._closed
                    or self._loop_task is not asyncio.current_task()
                ):
                    return
                teardown_generation = self._advance_generation()
                self._desired_active = False
                self._state = PeerCaptureSessionState.STOPPING
                self._notify_state_changed()
            await self._teardown_resources(
                target_state=PeerCaptureSessionState.STOPPED,
                generation=teardown_generation,
                release_mode="drain",
                cancel_segments=False,
            )

    async def _on_runtime_failure(
        self,
        exc: Exception | ErrorDiagnostics,
        *,
        generation: int,
        config: PeerCaptureSessionConfig | None,
        failure_observed: bool = False,
    ) -> None:
        await self._fault_current_generation(
            generation,
            config=config,
            reason=(
                PeerRuntimeFailureReason.PROCESS_SOURCE_FAILED
                if config is not None and config.capture_target.kind == "process"
                else PeerRuntimeFailureReason.PEER_RUNTIME_FAILED
            ),
            exception=exc,
            failure_observed=failure_observed,
        )

    def _provider_failure_handler(self, attachment_token: object) -> ProviderRuntimeAttachment:
        return ProviderRuntimeAttachment(
            attachment_token,
            lambda exc: self._on_terminal_stt_failure(exc, attachment_token=attachment_token),
        )

    async def _on_terminal_stt_failure(
        self,
        exc: Exception | ErrorDiagnostics,
        *,
        attachment_token: object | None,
    ) -> None:
        if attachment_token is None:
            return
        if attachment_token in self._pending_provider_failures:
            self._pending_provider_failures[attachment_token] = exc
            return
        async with self._activation_lock:
            async with self._lock:
                if (
                    self._closed
                    or attachment_token is not self._provider_attachment_token
                    or self._provider_status
                    in {
                        PeerCaptureProviderStatus.DETACHED,
                        PeerCaptureProviderStatus.RELEASING,
                    }
                ):
                    return
                target_generation = self._generation
                config = self._config
            if config is None:
                return
            await self._fault_current_generation_locked(
                target_generation,
                config=config,
                reason=PeerCaptureFailureReason.PROVIDER_FAILED,
                exception=exc,
            )

    async def _fault_current_generation(
        self,
        generation: int,
        *,
        config: PeerCaptureSessionConfig | None,
        reason: PeerRuntimeFailureReason,
        exception: Exception | ErrorDiagnostics | None = None,
        detached_source: object | None = None,
        failure_observed: bool = False,
    ) -> None:
        async with self._activation_lock:
            await self._fault_current_generation_locked(
                generation,
                config=config,
                reason=reason,
                exception=exception,
                detached_source=detached_source,
                failure_observed=failure_observed,
            )

    async def _fault_current_generation_locked(
        self,
        generation: int,
        *,
        config: PeerCaptureSessionConfig | None,
        reason: PeerRuntimeFailureReason,
        exception: Exception | ErrorDiagnostics | None = None,
        detached_source: object | None = None,
        failure_observed: bool = False,
    ) -> None:
        self._retain_retired_source(detached_source)
        current_task = asyncio.current_task()
        defer_diagnostic = current_task is not None and self._loop_task is current_task
        diagnostic = None
        failures: list[Exception] = []
        if config is not None:
            unavailable_reason = None
            if reason is PeerRuntimeFailureReason.PROCESS_TARGET_UNAVAILABLE:
                unavailable_reason = self._last_failure_unavailable_reason
            stage = {
                PeerCaptureFailureReason.SOURCE_OPEN_FAILED: "source_open",
                PeerCaptureFailureReason.VAD_FAILED: "vad",
                PeerCaptureFailureReason.SOURCE_LOST: "source_read",
                PeerCaptureFailureReason.PROVIDER_FAILED: "turn_terminal",
                PeerCaptureFailureReason.CLEANUP_FAILED: "cleanup",
            }.get(reason, "readiness")
            native = (
                exception
                if isinstance(exception, ErrorDiagnostics)
                else stt_failure_report(
                    exception, provider=config.provider_id, channel="peer", operation=stage
                ).diagnostics
            )
            if (
                isinstance(exception, Exception)
                and reason is PeerCaptureFailureReason.SOURCE_OPEN_FAILED
            ):
                native = replace(
                    native,
                    causes=(
                        exception_diagnostics(
                            exception,
                            component="capture.peer",
                            operation=stage,
                            code="capture.peer.source_open_failed",
                        ),
                    ),
                )
            if not isinstance(exception, ErrorDiagnostics):
                native = replace(
                    native,
                    component="capture.peer",
                    generation=generation,
                    code=f"capture.peer.{reason.value}",
                )
            if (
                not isinstance(exception, ErrorDiagnostics)
                and self._generation_operation is not None
                and self._generation_operation[0] == generation
                and native.turn_id is None
            ):
                native = replace(native, generation=generation, **self._generation_operation[1])
            diagnostic = PeerCaptureDiagnostic(
                event=PeerCaptureDiagnosticEvent.FAILURE,
                generation=generation,
                state=PeerCaptureSessionState.FAULTED,
                provider_id=config.provider_id,
                reason=reason,
                capture_kind=config.capture_target.kind,
                detail=unavailable_reason,
                failure_diagnostics=native,
            )
        async with self._lock:
            if generation != self._generation or self._closed:
                return
            if reason is PeerCaptureFailureReason.ADMISSION_REJECTED:
                self._retry_required_capture_target = None
                self._last_failure_unavailable_reason = None
            elif config is not None and config.capture_target.kind == "process":
                self._retry_required_capture_target = config.capture_target
            self._last_failure = diagnostic
            if (
                not failure_observed
                and diagnostic is not None
                and diagnostic.failure_diagnostics is not None
            ):
                emit_failure(
                    logger,
                    diagnostic.failure_diagnostics,
                    stage=diagnostic.failure_diagnostics.operation,
                )
            teardown_generation = self._advance_generation()
            self._desired_active = False
            self._state = PeerCaptureSessionState.STOPPING
            try:
                self._notify_state_changed()
            except Exception as exc:
                failures.append(exc)
        if detached_source is not None:
            await self._retry_retired_cleanup_debt(failures, (detached_source,))
        try:
            await self._attempt_cleanup(
                failures,
                lambda: self._teardown_resources(
                    target_state=PeerCaptureSessionState.FAULTED,
                    generation=teardown_generation,
                    release_mode="abort",
                    primary_failure=(
                        diagnostic.failure_diagnostics if diagnostic is not None else None
                    ),
                ),
            )
        finally:
            if diagnostic is not None:
                if defer_diagnostic and current_task is not None:
                    self._deferred_loop_diagnostics[current_task] = diagnostic
                else:
                    self._emit_failure(diagnostic)
        if diagnostic is not None:
            for failure in failures:
                self._log_loop_exception(
                    "cleanup_failed",
                    failure,
                    generation=generation,
                    cause_diagnostics=diagnostic.failure_diagnostics,
                )
        self._raise_cleanup_failures("peer runtime fault cleanup failed", failures)

    async def _teardown_resources(
        self,
        *,
        target_state: PeerCaptureSessionState,
        generation: int,
        release_mode: Literal["drain", "dormant", "abort"],
        release_provider: bool = True,
        cancel_segments: bool = True,
        primary_failure: ErrorDiagnostics | None = None,
    ) -> None:
        async with self._lock:
            if self._generation != generation:
                return
            loop_task = self._loop_task
            source = self._audio_source
            self._loop_task = None
            self._audio_source = None
            self._vad = None
            self._capture_generation = None
            self._provider_ingress_ready = None
            segment_ledger = self._segment_ledger
            self._segment_ledger = None
            self._resolved_target = None
            self._signature = None
            direct_config = (
                self._config is not None and self._config.provider_id == DIRECT_VOICE_PROVIDER_ID
            )
            had_direct_voice = self._direct_voice is not None
            if (
                (had_direct_voice or direct_config)
                and self._provider_signature is None
                and segment_ledger is None
            ):
                release_provider = False
                self._provider_status = PeerCaptureProviderStatus.DETACHED
            if release_mode == "abort" and release_provider:
                self._provider_signature = None
        failures: list[Exception] = []
        if release_mode != "drain" and segment_ledger is not None:
            self._retire_publication_generation(segment_ledger.activation_generation)
        prior_cleanup_debt = tuple(self._retired_sources)
        self._retain_retired_source(source)
        await self._attempt_cleanup(failures, lambda: self._cancel_loop(loop_task))
        if source is not None:
            await self._retry_retired_cleanup_debt(failures, (source,))
        if cancel_segments and segment_ledger is not None:
            self._cancel_segment_ledger(segment_ledger)
        await self._retry_retired_cleanup_debt(failures, prior_cleanup_debt)
        await self._attempt_cleanup(failures, self._close_direct_voice)
        if release_provider:
            self._provider_status = PeerCaptureProviderStatus.RELEASING
            if release_mode == "abort":
                self._retire_provider_attachment()
            provider_failure_count = len(failures)
            await self._attempt_cleanup(
                failures,
                lambda: self._provider.release(
                    mode=release_mode,
                    release_backend_after=(
                        self._config.release_backend_after
                        if release_mode == "drain" and self._config is not None
                        else None
                    ),
                ),
            )
            if (
                release_mode == "drain"
                and not cancel_segments
                and segment_ledger is not None
                and len(failures) == provider_failure_count
            ):
                try:
                    segment_ledger.fail_unresolved_after_drain(now_monotonic_s=self.clock.now())
                except Exception as exc:
                    failures.append(exc)
            if release_mode == "drain" and segment_ledger is not None:
                self._retire_publication_generation(segment_ledger.activation_generation)
            if not failures:
                self._provider_status = PeerCaptureProviderStatus.DETACHED
        async with self._lock:
            if self._generation == generation:
                self._state = (
                    PeerCaptureSessionState.FAULTED
                    if failures and had_direct_voice
                    else target_state
                )
                self._target_status = None
                self._notify_state_changed()
        for failure in failures:
            self._log_loop_exception(
                "cleanup_failed",
                failure,
                generation=generation,
                cause_diagnostics=primary_failure,
            )
        self._raise_cleanup_failures("peer owned runtime teardown failed", failures)

    async def _close_direct_voice(self) -> None:
        if self._direct_voice is not None:
            await self._direct_voice.close()
            self._direct_voice = None

    def _commit_provider_attachment(
        self,
        attachment_token: object | None,
        *,
        runtime_signature: tuple[object, ...] | None = None,
        recovery_handler: PeerCaptureTerminalFailureHandler | None = None,
    ) -> None:
        self._provider_attachment_token = attachment_token
        self._provider_runtime_signature = runtime_signature
        if recovery_handler is None:
            for pending in self._pending_provider_recoveries.values():
                self._pending_provider_failures.pop(pending[1], None)
            self._pending_provider_recoveries.clear()
        else:
            self._pending_provider_recoveries.pop(recovery_handler, None)

    def _retire_provider_attachment(self) -> None:
        self._commit_provider_attachment(None)

    def _create_task(self, coroutine: Awaitable[None], *, task_name: str) -> asyncio.Task[None]:
        return asyncio.create_task(coroutine, name=f"PeerCaptureSessionOwner:{task_name}")

    async def _attempt_cleanup(
        self,
        cleanup_failures: list[Exception],
        operation: Callable[[], Awaitable[None]],
        *,
        retain_on_failure: Callable[[], None] | None = None,
    ) -> None:
        try:
            await operation()
        except Exception as exc:
            if retain_on_failure is not None:
                retain_on_failure()
            cleanup_failures.append(exc)

    async def _retry_retired_cleanup_debt(
        self,
        cleanup_failures: list[Exception],
        sources: tuple[object, ...],
    ) -> None:
        for source in sources:
            try:
                await self._close_if_possible(source)
            except Exception as exc:
                cleanup_failures.append(exc)
            else:
                self._forget_retired_source(source)

    def _retain_retired_source(self, source: object | None) -> None:
        if source is None:
            return
        if any(retired_source is source for retired_source in self._retired_sources):
            return
        self._retired_sources.append(source)

    def _forget_retired_source(self, source: object) -> None:
        self._retired_sources = [
            retired_source
            for retired_source in self._retired_sources
            if retired_source is not source
        ]

    @staticmethod
    def _raise_cleanup_failures(
        message: str,
        cleanup_failures: list[Exception],
    ) -> None:
        if len(cleanup_failures) == 1:
            raise cleanup_failures[0]
        if cleanup_failures:
            raise ExceptionGroup(message, cleanup_failures)

    async def _cancel_loop(self, loop_task: asyncio.Task[None] | None) -> None:
        if loop_task is None or loop_task is asyncio.current_task():
            return
        loop_task.cancel()
        await wait_for_owned_future(asyncio.gather(loop_task, return_exceptions=True))

    def _log_loop_exception(
        self,
        event: Literal["runtime_failed", "cleanup_failed", "loop_failed"],
        exc: BaseException,
        *,
        generation: int,
        cause_diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        if isinstance(exc, ExceptionGroup):
            for member in exc.exceptions:
                self._log_loop_exception(
                    event, member, generation=generation, cause_diagnostics=cause_diagnostics
                )
            return
        diagnostics = stt_failure_report(
            exc,
            provider="stt",
            channel="peer",
            operation="cleanup" if event == "cleanup_failed" else "source_read",
        ).diagnostics
        diagnostics = replace(
            diagnostics,
            component="capture.peer",
            generation=generation,
            code=(
                "capture.peer.cleanup_failed"
                if event == "cleanup_failed"
                else "capture.peer.peer_runtime_failed"
            ),
            cause_id=cause_diagnostics.diagnostic_id if cause_diagnostics is not None else None,
        )
        emit_failure(
            logger,
            diagnostics,
            severity="warning" if event == "cleanup_failed" else "error",
            disposition="degraded" if event == "cleanup_failed" else "failed",
            stage=diagnostics.operation,
        )

    def _on_loop_task_done(self, task: asyncio.Task[None], *, generation: int) -> None:
        if not task.cancelled():
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                exc = None
            if exc is not None and task not in self._deferred_loop_diagnostics:
                self._log_loop_exception("loop_failed", exc, generation=generation)
        diagnostic = self._deferred_loop_diagnostics.pop(task, None)
        if diagnostic is not None:
            self._emit_failure(diagnostic)

    async def _close_if_possible(self, resource: object | None) -> None:
        if resource is None or not hasattr(resource, "close"):
            return
        result = resource.close()
        if inspect.isawaitable(result):
            await result

    def _is_superseded(self, generation: int) -> bool:
        return generation != self._generation or not self._desired_active

    def is_current_generation(self, generation: int) -> bool:
        return (
            not self._is_superseded(generation)
            and self._state
            in {
                PeerCaptureSessionState.STARTING,
                PeerCaptureSessionState.PROVIDER_PENDING,
                PeerCaptureSessionState.RUNNING,
            }
            and self._loop_task is not None
        )

    def guard_vad_sink(self, generation: int | None = None) -> object:
        provider_ingress_ready = asyncio.Event()
        provider_ingress_ready.set()
        return _GenerationGuardedVadSink(
            sink=self._vad_sink,
            runtime=self,
            capture_generation=_CaptureGeneration(
                self._generation if generation is None else generation
            ),
            provider_ingress_ready=provider_ingress_ready,
        )

    def _activate_publication_generation(self, generation: int) -> None:
        if generation in self._publication_generations:
            return
        self._publication_generations.add(generation)
        observer = self._publication_generation_activated
        if observer is not None:
            observer(generation)

    def _retire_publication_generation(self, generation: int) -> None:
        if generation not in self._publication_generations:
            return
        self._publication_generations.discard(generation)
        observer = self._publication_generation_retired
        if observer is not None:
            observer(generation)

    def _rebind_capture_generation(self, generation: int) -> None:
        if self._capture_generation is not None:
            self._capture_generation.value = generation
        if self._config is not None:
            self._rebind_segment_ledger(generation, self._config)

    def _rebind_segment_ledger(
        self,
        generation: int,
        config: PeerCaptureSessionConfig,
    ) -> None:
        reconfigure_vad = getattr(self._vad, "reconfigure_next_segment", None)
        if callable(reconfigure_vad):
            reconfigure_vad(
                speech_threshold=config.vad_speech_threshold,
                continuation_threshold=vad_exit_threshold(config.vad_speech_threshold),
                hangover_ms=config.vad_hangover_ms,
                ring_buffer_ms=config.vad_pre_roll_ms,
            )
        if self._segment_ledger is not None:
            self._segment_ledger.rebind(
                activation_generation=generation,
                settings=self._segment_settings_snapshot(
                    config, provider_activation=self._provider_attachment_token
                ),
            )

    def _effective_segment_settings(self) -> AudioSegmentSettingsSnapshot | None:
        ledger = self._segment_ledger
        if ledger is None or ledger.current_open_segment_id is None:
            return None
        open_segment = ledger.segment_snapshot(ledger.current_open_segment_id)
        return open_segment.settings if open_segment is not None else None

    def _effective_delivery_profile(self) -> str | None:
        settings = self._effective_segment_settings()
        if settings is not None:
            return settings.delivery_profile_effective
        if self._config is None:
            return None
        profile, _threshold = self._delivery_policy_for_config(self._config)
        return profile

    def _effective_delivery_language(self) -> PeerCaptureLanguageFacts | None:
        settings = self._effective_segment_settings()
        if settings is not None:
            return PeerCaptureLanguageFacts(
                source_mode=settings.source_mode,
                source_language=settings.source_language,
                expected_languages=settings.expected_languages,
            )
        return self._config.delivery_language if self._config is not None else None

    def _effective_vad_hangover_ms(self) -> int | None:
        settings = self._effective_segment_settings()
        if settings is not None:
            return settings.vad_hangover_ms
        config = self._config
        if config is None or config.provider_id == DIRECT_VOICE_PROVIDER_ID:
            return None
        return config.vad_hangover_ms

    def _effective_smart_turn_availability(self) -> str:
        if self._effective_delivery_profile() == "on":
            return self._smart_turn_owner.snapshot.availability
        return "disabled"

    @staticmethod
    def _delivery_policy_for_config(
        config: PeerCaptureSessionConfig,
    ) -> tuple[str, float | None]:
        if config.provider_id == DIRECT_VOICE_PROVIDER_ID:
            return "off", None
        language = config.delivery_language
        return smart_turn_language_profile(
            language.source_mode,
            language.source_language,
        )

    def _segment_settings_snapshot(
        self,
        config: PeerCaptureSessionConfig,
        *,
        provider_activation: object | None,
    ) -> AudioSegmentSettingsSnapshot:
        delivery_profile, delivery_threshold = self._delivery_policy_for_config(config)
        return AudioSegmentSettingsSnapshot(
            provider_id=config.provider_id,
            provider_signature=config.provider_signature,
            runtime_signature=config.runtime_signature,
            source_mode=config.delivery_language.source_mode,
            source_language=config.delivery_language.source_language,
            expected_languages=config.delivery_language.expected_languages,
            target_sample_rate_hz=config.target_sample_rate_hz,
            vad_speech_threshold=config.vad_speech_threshold,
            vad_exit_threshold=vad_exit_threshold(config.vad_speech_threshold),
            vad_hangover_ms=config.vad_hangover_ms,
            vad_pre_roll_ms=config.vad_pre_roll_ms,
            delivery_profile_effective=delivery_profile,
            delivery_availability=(
                self._smart_turn_owner.snapshot.availability
                if delivery_profile == "on"
                else "disabled"
            ),
            delivery_threshold=delivery_threshold,
            delivery_input_revision=(
                SMART_TURN_INPUT_REVISION if delivery_profile == "on" else None
            ),
            provider_activation=provider_activation,
        )

    def _failure_reason_from_startup_exception(
        self,
        config: PeerCaptureSessionConfig,
        exc: Exception,
    ) -> PeerRuntimeFailureReason:
        if isinstance(exc, _PeerCaptureAdmissionRejected):
            return PeerCaptureFailureReason.ADMISSION_REJECTED
        if isinstance(exc, _PeerCaptureVadFailed):
            return PeerCaptureFailureReason.VAD_FAILED
        if isinstance(exc, _PeerCaptureSourceOpenFailed):
            return PeerCaptureFailureReason.SOURCE_OPEN_FAILED
        if config.capture_target.kind != "process":
            return PeerRuntimeFailureReason.PEER_RUNTIME_FAILED
        if isinstance(exc, _PeerCaptureTargetUnavailable):
            return PeerRuntimeFailureReason.PROCESS_TARGET_UNAVAILABLE
        if isinstance(exc, (ProcessAudioCaptureSetupError, ProcessAudioCaptureUnavailableError)):
            return PeerRuntimeFailureReason.PROCESS_SETUP_FAILED
        return PeerRuntimeFailureReason.PROCESS_SETUP_FAILED

    @staticmethod
    def _terminal_diagnostics_from_source(source: object) -> ErrorDiagnostics | None:
        current = source
        for _ in range(4):
            diagnostics = getattr(current, "terminal_diagnostics", None)
            if isinstance(diagnostics, ErrorDiagnostics):
                return diagnostics
            current = getattr(current, "source", None)
            if current is None:
                return None
        return None

    @staticmethod
    def _terminal_reason_from_source(source: object) -> str | None:
        current = source
        for _ in range(4):
            terminal_reason = getattr(current, "terminal_reason", None)
            if isinstance(terminal_reason, str):
                return terminal_reason
            current = getattr(current, "source", None)
            if current is None:
                return None
        return None

    @staticmethod
    def _failure_reason_from_terminal_source(reason: str) -> PeerRuntimeFailureReason:
        if reason == "target_exited":
            return PeerRuntimeFailureReason.PROCESS_TARGET_EXITED
        return PeerRuntimeFailureReason.PROCESS_SOURCE_FAILED

    def _emit_failure(self, diagnostic: PeerCaptureDiagnostic) -> None:
        try:
            self._notify_state_changed()
        except Exception as exc:
            self._log_loop_exception("cleanup_failed", exc, generation=diagnostic.generation)
        if self._diagnostic_sink is not None:
            try:
                self._diagnostic_sink(diagnostic)
            except Exception:
                pass

    def _emit_local_asr_diagnostic(
        self,
        config: PeerCaptureSessionConfig,
        *,
        outcome: str,
        load_started_at: float,
        failure_type: str | None = None,
    ) -> None:
        sink = self._local_asr_diagnostic_sink
        if sink is None:
            return
        fields: dict[str, object] = {
            "channel": "peer",
            "requested_provider": config.provider_id,
            "actual_provider": config.provider_id,
            "model_id": config.model_id,
            "trigger": "activation",
            "load_ms": max(0, int(round((self.clock.now() - load_started_at) * 1000))),
            "outcome": outcome,
        }
        if failure_type is not None:
            fields["failure_type"] = failure_type
        try:
            sink(fields)
        except Exception:
            pass

    def _emit_event(self, event: PeerCaptureDiagnosticEvent) -> None:
        if self._diagnostic_sink is None:
            return
        config = self._config
        try:
            self._diagnostic_sink(
                PeerCaptureDiagnostic(
                    event=event,
                    generation=self._generation,
                    state=self._state,
                    provider_id=config.provider_id if config is not None else None,
                    capture_kind=(config.capture_target.kind if config is not None else None),
                )
            )
        except Exception:
            pass

    def _notify_state_changed(self) -> None:
        if self._room_cut_generation is not None:
            self._rotate_room_generation_if_ready()
        if self._sharing_requested or self.sharing_audio.recovering:
            running = self.sharing_generation is not None
            if not running:
                self.sharing_audio.discard()
            self.sharing_audio.route(self._sharing_requested and running)
        if self.sharing_state_changed is not None:
            self.sharing_state_changed()
        if self._state_changed is not None:
            self._state_changed(self.snapshot)
        self._maybe_log_smart_turn_state()

    def _maybe_log_smart_turn_state(self) -> None:
        try:
            requested_config = self._requested_config
            requested = (
                self._delivery_policy_for_config(requested_config)[0]
                if requested_config is not None
                else "off"
            )
            effective = self._effective_delivery_profile()
            key = (requested, effective)
            previous = self._last_smart_turn_state_log
            if previous is None:
                self._last_smart_turn_state_log = key
                if requested != "on" and effective in (None, "off"):
                    return
            elif key == previous:
                return
            else:
                self._last_smart_turn_state_log = key
            availability = self._effective_smart_turn_availability()
            pending = "" if effective == requested else " (applies next segment)"
            logger.info(
                "[STT][Runtime] peer smart-turn requested=%s effective=%s availability=%s%s",
                requested,
                effective if effective is not None else "none",
                availability,
                pending,
            )
        except Exception:
            pass


PeerChannelRuntime = PeerCaptureSessionOwner
