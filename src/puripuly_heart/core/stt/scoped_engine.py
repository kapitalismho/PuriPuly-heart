from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4
from weakref import ReferenceType, ref

import numpy as np

from puripuly_heart.core.audio.format import AudioCaptureSpan, float32_to_pcm16le_bytes
from puripuly_heart.core.audio.ownership import (
    AudioRetentionBudget,
    AudioSegmentSettingsSnapshot,
    OwnedStreamInput,
    OwnedVadEvent,
)
from puripuly_heart.core.diagnostics import DIAGNOSTIC_CAUSE_MAX_COUNT, emit_failure
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.network_diagnostics import (
    classify_transport_error,
    transport_exception_chain,
)
from puripuly_heart.core.stt.backend import (
    PermanentSTTScopedSessionError,
    STTChannelAvailability,
    STTContinuationSession,
    STTFinalSpeakerEvidence,
    STTIndependentRecognitionSession,
    STTLocalPreviewSession,
    STTNativeSegmentRef,
    STTProviderEpochEnded,
    STTProviderInputTerminal,
    STTProviderTurnEvent,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTRecognitionPreviewDeadline,
    STTRecognitionUnit,
    STTRecognitionUnitTerminal,
    STTScopedTurnSession,
    STTScopedWriteFailure,
    STTWriteInterruptibleSession,
    scoped_event_for_delivery,
)
from puripuly_heart.core.stt.diagnostics import (
    recognition_cause,
    recognition_failure_diagnostics,
    retryable_transport_failure,
)
from puripuly_heart.core.stt.rolling import RollingAmbiguousPaymentError
from puripuly_heart.core.stt.scoped_event_buffer import STTProviderEventBuffer
from puripuly_heart.core.stt.scoped_normalizer import (
    STTNormalizationDiagnostic,
    STTNormalizationError,
    STTScopedTurnNormalizer,
)
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from puripuly_heart.domain.readings import ReadingContext
from puripuly_heart.domain.recognition import RecognitionStreamIdentity

if TYPE_CHECKING:
    from puripuly_heart.core.peer_sharing.sender import SelfSourceCapture

logger = logging.getLogger(__name__)

_GEMINI_PEER_PREVIEW_GRACE_S = 0.6
_GEMINI_PEER_END_PAUSE_MS = 500

_CLOUD_TURN_PROVIDERS = frozenset(
    {
        "soniox",
        "deepgram",
        "elevenlabs_scribe",
        "qwen_audio",
        "custom",
        "custom_offline",
        "custom_realtime",
        "rolling_free",
    }
)
_FINAL_TIMEOUT_CAUSES = frozenset(
    {
        "provider_final_timeout",
        "final_timeout",
        "qwen_final_timeout",
        "deepgram_finalize_ack_missing",
    }
)


def _log_recognition_terminal(
    identity: STTProviderTurnIdentity,
    channel: Literal["self", "peer"],
    provider_id: str,
    terminal: STTProviderTurnTerminal | STTProviderInputTerminal,
    payloads: int,
    samples: int,
    byte_count: int,
    content_bytes: int,
    context_bytes: int,
    final_wait_ms: int | None,
    final_timeout_ms: int | None,
    unit_suffix: str = "",
) -> None:
    with contextlib.suppress(Exception):
        logger.info(
            "[Recognition] terminal channel=%s utterance_id=%s provider=%s epoch=%s turn=%s "
            "outcome=%s cause=%s text_authority=%s successful_payloads=%d "
            "successful_samples=%d successful_bytes=%d content_bytes=%d context_bytes=%d "
            "activation_generation=%d final_wait_ms=%s final_timeout_ms=%s "
            "failure_retryable=%d recovery_pending=%d%s",
            channel,
            identity.segment.segment_id,
            provider_id,
            identity.provider_epoch_id,
            identity.provider_turn_id,
            terminal.outcome,
            recognition_cause(terminal.failure_reason),
            getattr(terminal, "text_authority", "none"),
            payloads,
            samples,
            byte_count,
            content_bytes,
            context_bytes,
            identity.segment.activation_generation,
            final_wait_ms if final_wait_ms is not None else "none",
            final_timeout_ms if final_timeout_ms is not None else "none",
            int(getattr(terminal, "failure_retryable", False)),
            int(terminal.channel_availability is STTChannelAvailability.RECOVERING),
            unit_suffix,
        )


STTScopedSessionFactory = Callable[
    [AudioSegmentSettingsSnapshot, str],
    Awaitable[STTScopedTurnSession],
]
STTProbeSessionFactory = Callable[
    [AudioSegmentSettingsSnapshot, str],
    Awaitable[tuple[STTScopedTurnSession, str]],
]
STTScopedTurnEventSink = Callable[[STTProviderTurnEvent], Awaitable[None] | None]
STTScopedDiagnosticSink = Callable[[object], Awaitable[None] | None]
STTWatchdogResolver = Callable[[AudioSegmentSettingsSnapshot], "STTRecognitionWatchdogs"]


@dataclass(frozen=True, slots=True)
class STTRecognitionWatchdogs:
    readiness_timeout_s: float = 30.0
    write_timeout_s: float = 5.0
    final_timeout_s: float = 12.0
    drain_timeout_s: float = 1.5
    idle_timeout_s: float = 60.0
    max_session_age_s: float | None = None
    connect_attempts: int = 3
    connect_retry_base_s: float = 0.8
    connect_retry_max_s: float = 1.6
    connect_recovery_cooldown_s: float | None = None
    stream_turn_limit_s: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.readiness_timeout_s,
            self.write_timeout_s,
            self.final_timeout_s,
            self.drain_timeout_s,
            self.idle_timeout_s,
            self.connect_retry_base_s,
            self.connect_retry_max_s,
        )
        if self.connect_recovery_cooldown_s is not None and self.connect_recovery_cooldown_s <= 0:
            raise ValueError("connection recovery cooldown must be positive")
        if self.max_session_age_s is not None and self.max_session_age_s <= 0:
            raise ValueError("recognition session age limit must be positive")
        if any(value <= 0 for value in values):
            raise ValueError("recognition watchdog values must be positive")
        if self.connect_attempts != 3:
            raise ValueError("scoped recognition recovery requires exactly three attempts")


@dataclass(frozen=True, slots=True)
class STTRetentionProfile:
    max_retained_samples: int
    max_retained_bytes: int
    release_after_write: bool
    retained_bytes_per_sample: int = 2

    def __post_init__(self) -> None:
        if self.max_retained_samples < 1 or self.max_retained_bytes < 1:
            raise ValueError("recognition retention limits must be positive")
        if self.retained_bytes_per_sample < 1:
            raise ValueError("retained_bytes_per_sample must be positive")


@dataclass(frozen=True, slots=True)
class STTRetentionSnapshot:
    retained_samples: int
    retained_bytes: int
    high_water_samples: int
    high_water_bytes: int


@dataclass(slots=True)
class _ActiveTurn:
    identity: STTProviderTurnIdentity
    settings: AudioSegmentSettingsSnapshot
    normalizer: STTScopedTurnNormalizer
    watchdogs: STTRecognitionWatchdogs
    authority_generation: int
    failure_version: int
    terminal_ready: asyncio.Future[STTProviderTurnTerminal | STTProviderInputTerminal]
    retention_profile: STTRetentionProfile | None
    payload_sequence: int = 0
    successful_payloads: int = 0
    successful_samples: int = 0
    successful_bytes: int = 0
    successful_content_bytes: int = 0
    successful_context_bytes: int = 0
    local_sealed: bool = False
    local_preview_attempt: int = 0
    terminal_emitted: bool = False
    write_failed: bool = False
    readiness_failure_counted: bool = False
    retained_samples: int = 0
    retained_bytes: int = 0
    retention_budget: AudioRetentionBudget | None = None
    retention_allocations: list[object] = field(default_factory=list)
    final_wait_started_at_s: float | None = None
    independent_recognition: bool = False
    pending_update: STTProviderTurnUpdate | None = None
    seal_reason: str | None = None
    source_frontier: int | None = None
    admitted_rolling_frontier: int = 0


@dataclass(slots=True)
class _RecognitionUnitState:
    partials: int = 0
    finals: int = 0
    open_unit_id: UUID | None = None
    open_unit_at_s: float | None = None
    open_unit_receipts: int = 0
    sealed_at_s: float | None = None
    seal_reason: str | None = None
    preview_expires_at_s: float | None = None


@dataclass(slots=True)
class _SelfRecognitionReader:
    stream: RecognitionStreamIdentity
    session: STTScopedTurnSession
    consumer: asyncio.Task[None]
    watchdogs: STTRecognitionWatchdogs
    last_receipt_sequence: int
    last_speech_at: float | None
    timeout: asyncio.TimerHandle | None = None


@dataclass(slots=True)
class _StreamRecovery:
    stream: RecognitionStreamIdentity
    settings: AudioSegmentSettingsSnapshot
    authority_generation: int
    source_frontier: int
    pending: bool = True
    require_speech: bool = False
    resume_pre_roll: bool = False
    allow_rolling_turn_fallback: bool = False
    handoff_floor: int | None = None
    speech_in_progress: bool = False
    drain_until_s: float = 0.0
    unfenced_audio: bool = False


@dataclass(slots=True)
class _RollingFailedAudio:
    scope: tuple[int, int, tuple[object, ...]]
    frontiers: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def scope_for(
        identity: STTProviderTurnIdentity | RecognitionStreamIdentity,
    ) -> tuple[int, int, tuple[object, ...]]:
        source = identity.segment if isinstance(identity, STTProviderTurnIdentity) else identity
        return (source.activation_generation, source.capture_epoch, identity.settings_scope)


@dataclass(slots=True)
class _SharedBackendClose:
    physical_close: Callable[[], Awaitable[None] | None] | None
    owners: int = 1

    async def __call__(self) -> None:
        if self.owners == 1 and self.physical_close is not None:
            result = self.physical_close()
            if inspect.isawaitable(result):
                await result
        self.owners -= 1


@dataclass(slots=True)
class ScopedRecognitionEngine:
    session_factory: STTScopedSessionFactory
    channel: Literal["self", "peer"] = "peer"
    event_sink: STTScopedTurnEventSink | None = None
    watchdog_resolver: STTWatchdogResolver = lambda _settings: STTRecognitionWatchdogs()
    diagnostic_sink: STTScopedDiagnosticSink | None = None
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    monotonic_clock: Callable[[], float] = time.monotonic
    accepted_settings_scope: tuple[object, ...] | None = None
    backend_close: Callable[[], Awaitable[None] | None] | None = None
    backend_prepare: Callable[..., Awaitable[None] | None] | None = None
    validate_configuration: Callable[[], Awaitable[None]] | None = None
    retention_profile_resolver: (
        Callable[[AudioSegmentSettingsSnapshot], STTRetentionProfile] | None
    ) = None
    event_drain_timeout_s: float = 1.5
    terminal_failure_sink: (
        Callable[[Exception | ErrorDiagnostics], Awaitable[None] | None] | None
    ) = None
    session_lifetime_enabled: bool = True
    probe_session_factory: STTProbeSessionFactory | None = None
    command_session_factory: STTScopedSessionFactory | None = None
    probe_settings: AudioSegmentSettingsSnapshot | None = None
    provider_activation: object | None = field(init=False, default=None, repr=False)
    probe_sessions: list[STTScopedTurnSession] = field(init=False, default_factory=list, repr=False)
    exclusive_provider_ids: frozenset[str] = frozenset(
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
    _session: STTScopedTurnSession | None = field(init=False, default=None, repr=False)
    _source_ref: ReferenceType[SelfSourceCapture] | None = field(
        init=False, default=None, repr=False
    )
    _session_consumer: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _self_reader: _SelfRecognitionReader | None = field(init=False, default=None, repr=False)
    _pending_self_onset: bool = field(init=False, default=False, repr=False)
    _session_opened_at_s: float | None = field(init=False, default=None, repr=False)
    _session_scope: tuple[object, ...] | None = field(init=False, default=None, repr=False)
    _provider_epoch_id: str | None = field(init=False, default=None, repr=False)
    _recognition_reading_context: ReadingContext = field(init=False, default=ReadingContext())
    _recognition_stream: RecognitionStreamIdentity | None = field(
        init=False, default=None, repr=False
    )
    _last_receipt_sequence: int = field(init=False, default=0, repr=False)
    _unit_state: _RecognitionUnitState = field(
        init=False, default_factory=_RecognitionUnitState, repr=False
    )
    _estimated_speech_scope: tuple[object, ...] | None = field(init=False, default=None, repr=False)
    _estimated_last_speech_at: float | None = field(init=False, default=None, repr=False)
    _recognition_authorities: OrderedDict[RecognitionStreamIdentity, int] = field(
        init=False, default_factory=OrderedDict, repr=False
    )
    _session_watchdogs: STTRecognitionWatchdogs | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _ended_provider_epoch_id: str | None = field(init=False, default=None, repr=False)
    _retiring_provider_epoch_ids: set[str] = field(init=False, default_factory=set, repr=False)
    _turn: _ActiveTurn | None = field(init=False, default=None, repr=False)
    _turns: dict[STTProviderTurnIdentity, _ActiveTurn] = field(
        init=False, default_factory=dict, repr=False
    )
    _turn_order: deque[STTProviderTurnIdentity] = field(
        init=False, default_factory=deque, repr=False
    )
    _terminal_wait_tasks: set[asyncio.Task[None]] = field(
        init=False, default_factory=set, repr=False
    )
    _terminal_drain_lock: asyncio.Lock = field(init=False, repr=False)
    _session_retirement_requested: bool = field(init=False, default=False, repr=False)
    _source_speech_active: bool = field(init=False, default=False, repr=False)
    _last_source_speech_at_s: float | None = field(init=False, default=None, repr=False)
    _idle_anchor_s: float = field(init=False, default=0.0, repr=False)
    _source_work_pending: bool = field(init=False, default=False, repr=False)
    _lifetime_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _lifetime_deadline_s: float | None = field(init=False, default=None, repr=False)
    _session_max_age_s: float | None = field(init=False, default=None, repr=False)
    _session_initial_readiness_pending: bool = field(init=False, default=False, repr=False)
    _quarantined_session: STTScopedTurnSession | None = field(init=False, default=None, repr=False)
    _rolling_failed_audio: _RollingFailedAudio | None = field(init=False, default=None, repr=False)
    _delivery_generation: int = field(init=False, default=0, repr=False)
    _input_lock: asyncio.Lock = field(init=False, repr=False)
    _turn_resolved: asyncio.Event = field(init=False, repr=False)
    _abort_lock: asyncio.Lock = field(init=False, repr=False)
    _cleanup_tasks: set[asyncio.Task[None]] = field(init=False, default_factory=set, repr=False)
    _factory_tasks: set[asyncio.Task[STTScopedTurnSession]] = field(
        init=False,
        default_factory=set,
        repr=False,
    )
    _operation_tasks: dict[int, set[asyncio.Task[object]]] = field(
        init=False,
        default_factory=dict,
        repr=False,
    )
    _notification_tasks: set[asyncio.Task[None]] = field(
        init=False,
        default_factory=set,
        repr=False,
    )
    _terminal_turn_ids: set[tuple[str, str]] = field(init=False, default_factory=set, repr=False)
    _failed_terminal_turn_ids: set[tuple[str, str]] = field(
        init=False, default_factory=set, repr=False
    )
    _terminal_turn_order: deque[tuple[str, str]] = field(
        init=False,
        default_factory=deque,
        repr=False,
    )
    _speaker_commits: OrderedDict[STTProviderTurnIdentity, tuple[STTNativeSegmentRef, str]] = field(
        init=False, default_factory=OrderedDict, repr=False
    )
    _terminal_failure_notified: bool = field(init=False, default=False, repr=False)
    _episode_failures: int = field(init=False, default=0, repr=False)
    _episode_cause: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = field(init=False, default=(), repr=False)
    _recovery_backoff_pending: bool = field(init=False, default=False, repr=False)
    _connection_retry_at_s: float | None = field(init=False, default=None, repr=False)
    _failure_version: int = field(init=False, default=0, repr=False)
    _counted_resource_failures: OrderedDict[str, int] = field(
        init=False, default_factory=OrderedDict, repr=False
    )
    _closed: bool = field(init=False, default=False, repr=False)
    _closing: bool = field(init=False, default=False, repr=False)
    _deferred_event_sink: STTScopedTurnEventSink | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _event_buffer: STTProviderEventBuffer = field(init=False, repr=False)
    _event_dispatch_task: asyncio.Task[None] | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _event_dispatching: bool = field(init=False, default=False, repr=False)
    _event_delivery_failed: bool = field(init=False, default=False, repr=False)
    _epoch_providers: OrderedDict[str, object] = field(
        init=False, default_factory=OrderedDict, repr=False
    )
    _event_drained: asyncio.Event = field(init=False, repr=False)
    _backend_closed: bool = field(init=False, default=False, repr=False)
    _backend_close_task: asyncio.Task[None] | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _retained_high_water_samples: int = field(init=False, default=0, repr=False)
    _retained_high_water_bytes: int = field(init=False, default=0, repr=False)
    _authority_generation: int = field(init=False, default=0, repr=False)
    _stream_recovery: _StreamRecovery | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._input_lock = asyncio.Lock()
        self._terminal_drain_lock = asyncio.Lock()
        self._abort_lock = asyncio.Lock()
        self._turn_resolved = asyncio.Event()
        self._turn_resolved.set()
        self._event_buffer = STTProviderEventBuffer()
        self._event_drained = asyncio.Event()
        self._event_drained.set()

    @property
    def is_at_turn_boundary(self) -> bool:
        return not self._turns

    def fork_backend(
        self,
        terminal_failure_sink: (
            Callable[[Exception | ErrorDiagnostics], Awaitable[None] | None] | None
        ),
    ) -> ScopedRecognitionEngine:
        if (
            self._backend_closed
            or self._backend_close_task is not None
            or self._retired_session_debt
        ):
            raise RuntimeError("provider_resource_quarantined")
        lease = self.backend_close
        if not isinstance(lease, _SharedBackendClose):
            lease = self.backend_close = _SharedBackendClose(lease)
        child = replace(self, event_sink=None, terminal_failure_sink=terminal_failure_sink)
        lease.owners += 1
        return child

    @property
    def _retired_session_debt(self) -> int:
        return (
            sum(not task.done() for task in self._cleanup_tasks)
            + int(self._quarantined_session is not None)
            + len(self.probe_sessions)
        )

    @property
    def cleanup_debt(self) -> int:
        session_debt = self._retired_session_debt + sum(
            not task.done() for task in self._factory_tasks
        )
        return session_debt or int(self._backend_close_task is not None)

    @property
    def is_at_utterance_boundary(self) -> bool:
        return self.is_at_turn_boundary

    @property
    def scoped_settings_scope(self) -> tuple[object, ...] | None:
        return self.accepted_settings_scope

    @property
    def retain_for_scoped_dispatch(self) -> bool:
        return not self._closed

    @property
    def is_live(self) -> bool:
        return not self._closed

    def is_current_recognition_stream(self, stream: RecognitionStreamIdentity) -> bool:
        return (
            not self._closed
            and self._recognition_authorities.get(stream) == self._authority_generation
        )

    @property
    def retention_snapshot(self) -> STTRetentionSnapshot:
        return STTRetentionSnapshot(
            retained_samples=sum(turn.retained_samples for turn in self._turns.values()),
            retained_bytes=sum(turn.retained_bytes for turn in self._turns.values()),
            high_water_samples=self._retained_high_water_samples,
            high_water_bytes=self._retained_high_water_bytes,
        )

    def bind_event_sink(self, sink: STTScopedTurnEventSink) -> None:
        self.event_sink = None
        self._deferred_event_sink = sink
        task = self._event_dispatch_task
        if task is None or task.done():
            self._event_delivery_failed = False
            self._event_dispatch_task = asyncio.create_task(
                self._dispatch_events(),
                name="scoped-stt-output",
            )
            self._event_dispatch_task.add_done_callback(self._consume_task_result)

    async def wait_for_event_ingress_drain(self) -> None:
        await self._event_drained.wait()

    async def handle_stream_input(self, owned: OwnedStreamInput) -> None:
        if await self._handle_stream_input(owned):
            await self._handle_stream_input(owned)

    async def _handle_stream_input(self, owned: OwnedStreamInput) -> bool | None:
        if (
            owned.settings.provider_id == "qwen_audio"
            and owned.event.boundary_reason == "source_discontinuity"
        ):
            if not self._closed and (owned.is_current is None or owned.is_current()):
                await self.abort(reason="source_discontinuity")
                if self.channel == "peer":
                    self._episode_failures = 0
                    self._recovery_backoff_pending = False
            return
        authority_generation = self._authority_generation
        async with self._input_lock:
            if (
                self._closed
                or authority_generation != self._authority_generation
                or (owned.is_current is not None and not owned.is_current())
            ):
                return
            if self.channel == "self" and self._session is not None:
                self._observe_existing_session(owned.self_source, owned.settings)
                if (
                    owned.at_self_turn_boundary
                    and owned.event.boundary_reason is None
                    and owned.event.speech_observed
                    and not self._pending_self_onset
                ):
                    self._handoff_self_writer(
                        owned.self_source, owned.event.capture, owned.event.chunk.size
                    )
            if owned.event.boundary_reason not in (None, "source_eof"):
                await self.abort(reason=owned.event.boundary_reason)
                return
            if self._session_near_ceiling(include_guard=False):
                await self._end_current_session()
            recovery = self._stream_recovery
            rotation_idle_anchor = None
            if (
                recovery is not None
                and not recovery.pending
                and not self._turns
                and not recovery.speech_in_progress
                and owned.event.boundary_reason is None
                and self._session_near_ceiling()
                and self._recovery_matches(recovery, owned)
            ):
                if recovery.unfenced_audio:
                    session = self._session
                    assert isinstance(session, STTIndependentRecognitionSession)
                    assert self._session_watchdogs is not None
                    if not await self._run_stream_write(
                        session,
                        session.end_stream(reason="provider_session_lifetime_exceeded"),
                        self._session_watchdogs.write_timeout_s,
                        recovery=recovery,
                    ):
                        return self._stream_recovery is not None and self._stream_recovery.pending
                    self._note_stream_fence(recovery, self._session_watchdogs.drain_timeout_s)
                remaining = recovery.drain_until_s - self.monotonic_clock()
                if remaining > 0:
                    await self.sleep(remaining)
                if self._closed or authority_generation != self._authority_generation:
                    return
                if not self._recovery_matches(recovery, owned):
                    await self.abort(reason="stream_input_ownership_changed")
                    return
                if recovery is self._stream_recovery and not recovery.pending:
                    assert self._session_watchdogs is not None
                    idle = not owned.event.speech_observed and self._idle_expired(
                        self._session_watchdogs
                    )
                    rotation_idle_anchor = self._idle_anchor_s
                    self._retire_current_session(
                        reason=(
                            "provider_idle_timeout"
                            if idle
                            else "provider_session_lifetime_exceeded"
                        ),
                        resume_stream=True,
                        require_speech=idle,
                    )
                recovery = self._stream_recovery
            resume_pre_roll = False
            if recovery is not None:
                if recovery.pending and not self._recovery_matches(recovery, owned):
                    await self.abort(reason="stream_input_ownership_changed")
                    return
                if recovery.pending:
                    if not owned.event.chunk.size or not owned.event.capture:
                        self._stream_recovery = None
                        return
                    if recovery.require_speech and not owned.event.speech_observed:
                        return
                    if all(
                        span.normalized_end_sample is not None
                        and span.normalized_end_sample <= recovery.source_frontier
                        for span in owned.event.capture
                    ):
                        return
                    resume_pre_roll = recovery.resume_pre_roll
                    recovery.pending = False
                    watchdogs = self.watchdog_resolver(owned.settings)
                    try:
                        await self._ensure_session(
                            owned.settings,
                            watchdogs,
                            authority_generation,
                            source=owned.self_source,
                            at_boundary=owned.at_self_turn_boundary,
                        )
                    except asyncio.CancelledError:
                        await self.abort(reason="cancelled")
                        raise
                    except Exception as exc:
                        if authority_generation == self._authority_generation:
                            self._stream_recovery = None
                            self._notify_terminal_failure(exc)
                        return
                    if rotation_idle_anchor is not None and not owned.event.speech_observed:
                        self._idle_anchor_s = rotation_idle_anchor
                        self._schedule_lifetime_check()
                    session = self._session
                    if (
                        recovery.allow_rolling_turn_fallback
                        and owned.settings.provider_id == "rolling_free"
                        and authority_generation == self._authority_generation
                        and self._recovery_matches(recovery, owned)
                        and self._provider_epoch_id is not None
                        and session is not None
                        and (
                            not isinstance(session, STTIndependentRecognitionSession)
                            or not session.independent_recognition_units
                        )
                    ):
                        self._remember_rolling_failed_audio(
                            recovery.stream, recovery.source_frontier
                        )
                        return
                    if (
                        authority_generation != self._authority_generation
                        or not self._recovery_matches(recovery, owned)
                        or not isinstance(session, STTIndependentRecognitionSession)
                        or not session.independent_recognition_units
                        or not session.accepts_stream_input
                        or self._provider_epoch_id is None
                    ):
                        self._retire_current_session(watchdogs)
                        self._stream_recovery = None
                        return
                    stream = replace(
                        recovery.stream,
                        provider_epoch_id=self._provider_epoch_id,
                        recognizer_id=self._recognizer_id(session),
                    )
                    if not await self._run_stream_write(
                        session,
                        session.begin_stream(stream),
                        watchdogs.write_timeout_s,
                        recovery=recovery,
                    ):
                        return
                    if (
                        authority_generation != self._authority_generation
                        or not self._recovery_matches(recovery, owned)
                    ):
                        self._retire_current_session(watchdogs)
                        return
                    self._register_recognition_stream(stream, owned.settings)
                    with contextlib.suppress(Exception):
                        logger.info(
                            "[Recognition] stream_resumed channel=%s provider=%s epoch=%s",
                            self.channel,
                            owned.settings.provider_id,
                            stream.provider_epoch_id,
                        )
            if (
                owned.ledger.activation_generation != owned.activation_generation
                or owned.ledger.settings != owned.settings
                or (owned.is_current is not None and not owned.is_current())
            ):
                return
            capture = owned.event.capture
            if owned.event.chunk.size and capture:
                capture_epoch = capture[0].capture_epoch
                if any(span.capture_epoch != capture_epoch for span in capture):
                    return
                scope = (
                    owned.activation_generation,
                    capture_epoch,
                    self._settings_scope(owned.settings),
                )
                if self._estimated_speech_scope != scope or any(
                    span.discontinuity_before is not None for span in capture
                ):
                    self._estimated_last_speech_at = None
                self._estimated_speech_scope = scope
                if owned.event.speech_observed:
                    self._estimated_last_speech_at = max(
                        span.source_end_monotonic_s for span in capture
                    )
            session = self._session
            stream = self._recognition_stream
            watchdogs = self._session_watchdogs
            if (
                not isinstance(session, STTIndependentRecognitionSession)
                or not session.independent_recognition_units
                or not session.accepts_stream_input
                or stream is None
                or watchdogs is None
                or owned.activation_generation != stream.activation_generation
                or self._settings_scope(owned.settings) != stream.settings_scope
                or owned.ledger.activation_generation != owned.activation_generation
                or (owned.is_current is not None and not owned.is_current())
                or owned.ledger.settings != owned.settings
                or any(span.capture_epoch != stream.capture_epoch for span in owned.event.capture)
            ):
                return
            if self.channel == "self" and owned.at_self_turn_boundary:
                # The first recovery frame can open the writer above. Keep it through
                # VAD debounce even when the scope changes before the local SpeechStart.
                self._pending_self_onset = owned.event.speech_observed
            if (
                resume_pre_roll
                and owned.event.pre_roll is not None
                and owned.event.pre_roll_capture
                and all(
                    span.capture_epoch == stream.capture_epoch
                    for span in owned.event.pre_roll_capture
                )
            ):
                context, ranges = owned.event.pre_roll, owned.event.pre_roll_capture
                if owned.self_source is not None:
                    context, ranges = owned.self_source.onset_context(
                        context, ranges, capture, owned.event.chunk.size
                    )
                if not await self._send_stream_payload(
                    owned,
                    session,
                    stream,
                    watchdogs,
                    context,
                    ranges,
                ):
                    recovery = self._stream_recovery
                    return recovery is not None and recovery.pending
                if (
                    self._closed
                    or authority_generation != self._authority_generation
                    or session is not self._session
                    or stream != self._recognition_stream
                    or owned.ledger.activation_generation != owned.activation_generation
                    or owned.ledger.settings != owned.settings
                    or (owned.is_current is not None and not owned.is_current())
                ):
                    return
            if not await self._send_stream_payload(
                owned, session, stream, watchdogs, owned.event.chunk, owned.event.capture
            ):
                return
            if self._stream_recovery is not None:
                self._stream_recovery.speech_in_progress = owned.event.speech_observed
                self._stream_recovery.unfenced_audio = True
            if owned.event.boundary_reason is not None and session is self._session:
                self._stream_recovery = None
                await self._run_stream_write(
                    session,
                    session.end_stream(reason=owned.event.boundary_reason),
                    watchdogs.write_timeout_s + watchdogs.drain_timeout_s,
                )
                await self._await_event_drain(self.event_drain_timeout_s)

    def _note_stream_fence(self, recovery: _StreamRecovery, drain_timeout_s: float) -> None:
        assert self._session_opened_at_s is not None and self._session_max_age_s is not None
        recovery.speech_in_progress = False
        recovery.unfenced_audio = False
        recovery.drain_until_s = min(
            self.monotonic_clock() + drain_timeout_s,
            self._session_opened_at_s + self._session_max_age_s,
        )

    async def _send_stream_payload(
        self,
        owned: OwnedStreamInput,
        session: STTIndependentRecognitionSession,
        stream: RecognitionStreamIdentity,
        watchdogs: STTRecognitionWatchdogs,
        samples: np.ndarray,
        ranges: tuple[AudioCaptureSpan, ...],
    ) -> bool:
        samples, ranges = self._after_stream_failure(samples, ranges)
        if not samples.size or session.recognition_source_covers(ranges):
            return True
        budget = owned.retention.budget if owned.retention is not None else None
        allocation = object()
        count = int(samples.size)
        if budget is not None and not budget.try_reserve(
            allocation, count * 2, sample_equivalents=count
        ):
            await self.abort(reason="stream_input_capacity_exhausted")
            return False
        candidate = _StreamRecovery(
            stream,
            owned.settings,
            self._authority_generation,
            max(span.normalized_end_sample or 0 for span in ranges),
        )
        try:
            if (source := self._self_source()) is not None:
                source.provider_audio(ranges, count)
            written = await self._run_stream_write(
                session,
                session.send_stream_audio(float32_to_pcm16le_bytes(samples), source_ranges=ranges),
                watchdogs.write_timeout_s,
                recovery=candidate,
            )
            return written
        finally:
            if budget is not None:
                budget.release(allocation)

    def _recovery_matches(self, recovery: _StreamRecovery, owned: OwnedStreamInput) -> bool:
        return (
            (owned.is_current is None or owned.is_current())
            and recovery.authority_generation == self._authority_generation
            and recovery.stream.activation_generation == owned.activation_generation
            and recovery.settings == owned.settings == owned.ledger.settings
            and owned.ledger.activation_generation == owned.activation_generation
            and all(
                span.capture_epoch == recovery.stream.capture_epoch
                and span.discontinuity_before is None
                for span in owned.event.capture
            )
        )

    def _after_stream_failure(
        self, samples: np.ndarray, ranges: tuple[AudioCaptureSpan, ...]
    ) -> tuple[np.ndarray, tuple[AudioCaptureSpan, ...]]:
        recovery = self._stream_recovery
        if recovery is None or not ranges:
            return samples, ranges
        skipped, remaining = self._source_after_frontier(ranges, recovery.source_frontier)
        return samples[skipped:], remaining

    @staticmethod
    def _source_after_frontier(
        ranges: tuple[AudioCaptureSpan, ...], frontier: int
    ) -> tuple[int, tuple[AudioCaptureSpan, ...]]:
        skipped = 0
        remaining: list[AudioCaptureSpan] = []
        for span in ranges:
            start, end = span.normalized_start_sample, span.normalized_end_sample
            if start is None or end is None:
                return 0, ranges
            left = min(end, max(start, frontier))
            skipped += left - start
            if left < end:
                remaining.append(span if left == start else span.slice_normalized(left, end))
        return skipped, tuple(remaining)

    def _remember_rolling_failed_audio(
        self,
        identity: STTProviderTurnIdentity | RecognitionStreamIdentity,
        frontier: int,
    ) -> None:
        member = identity.recognizer_id
        if member is None or not frontier:
            return
        scope = _RollingFailedAudio.scope_for(identity)
        failed_audio = self._rolling_failed_audio
        if failed_audio is None or failed_audio.scope != scope:
            failed_audio = self._rolling_failed_audio = _RollingFailedAudio(scope)
        failed_audio.frontiers[member] = max(failed_audio.frontiers.get(member, 0), frontier)

    def _register_recognition_stream(
        self, stream: RecognitionStreamIdentity, settings: AudioSegmentSettingsSnapshot
    ) -> None:
        self._recognition_reading_context = settings.reading_context
        if self._recognition_stream != stream:
            self._estimated_speech_scope = None
            self._estimated_last_speech_at = None
            self._recognition_stream = stream
            self._last_receipt_sequence = 0
            self._unit_state = _RecognitionUnitState()
        recovery = self._stream_recovery
        frontier = (
            recovery.source_frontier
            if recovery is not None
            and recovery.authority_generation == self._authority_generation
            and recovery.stream.activation_generation == stream.activation_generation
            and recovery.stream.capture_epoch == stream.capture_epoch
            and recovery.settings == settings
            else 0
        )
        if (
            isinstance(self._session, STTIndependentRecognitionSession)
            and self._session.accepts_stream_input
        ):
            self._stream_recovery = _StreamRecovery(
                stream,
                settings,
                self._authority_generation,
                frontier,
                pending=False,
                handoff_floor=recovery.handoff_floor if recovery is not None and frontier else None,
            )
        self._recognition_authorities[stream] = self._authority_generation
        self._recognition_authorities.move_to_end(stream)
        while len(self._recognition_authorities) > 4096:
            self._recognition_authorities.popitem(last=False)

    async def _run_stream_write(
        self,
        session: STTIndependentRecognitionSession,
        awaitable: Awaitable[None],
        timeout: float,
        *,
        recovery: _StreamRecovery | None = None,
    ) -> bool:
        deadline = (
            self._session_opened_at_s + self._session_max_age_s
            if self._session_opened_at_s is not None and self._session_max_age_s is not None
            else None
        )
        if deadline is not None:
            timeout = min(timeout, max(0.0, deadline - self.monotonic_clock()))
        current = self._stream_recovery
        if recovery is not None and current is not None and session is self._session:
            current.source_frontier = max(current.source_frontier, recovery.source_frontier)
        task = asyncio.create_task(awaitable)
        operations = self._operation_tasks.setdefault(id(session), set())
        operations.add(task)
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
        except asyncio.CancelledError:
            task.cancel()
            if session is self._session:
                await self.abort(reason="cancelled")
            raise
        if deadline is not None and self.monotonic_clock() >= deadline:
            task.cancel()
            await self._end_current_session()
            return False
        failure = None
        exception: BaseException | None = None
        if task not in done:
            task.cancel()
            failure = "provider_stream_write_timeout"
        else:
            operations.discard(task)
            if not operations:
                self._operation_tasks.pop(id(session), None)
            try:
                task.result()
            except Exception as exc:
                exception = exc
                failure = "provider_stream_write_failed"
        if failure is None:
            return session is self._session and not self._closed
        diagnostics = self._failure_diagnostics(exception, failure, "send")
        self._retain_episode_cause(diagnostics)
        emit_failure(logger, diagnostics, severity="warning", disposition="degraded", stage="send")
        generation = self._authority_generation
        failures = self._episode_failures
        await self.abort(reason=failure, failure_diagnostics=diagnostics)
        if (
            recovery is not None
            and not self._closed
            and recovery.authority_generation == generation
            and self._authority_generation == generation + 1
        ):
            self._episode_failures = max(self._episode_failures, failures + 1)
            if self._episode_failures < (
                self.watchdog_resolver(recovery.settings).connect_attempts
            ):
                recovery.authority_generation = self._authority_generation
                recovery.pending = True
                recovery.allow_rolling_turn_fallback = (
                    recovery.settings.provider_id == "rolling_free"
                )
                recovery.require_speech = recovery.allow_rolling_turn_fallback
                recovery.resume_pre_roll = False
                self._stream_recovery = recovery
                self._recovery_backoff_pending = True
            else:
                self._notify_terminal_failure(
                    self._episode_cause
                    or self._failure_diagnostics(None, "provider_recovery_exhausted", "receive")
                )
        return False

    async def handle_owned_vad_event(self, owned: object) -> None:
        if not isinstance(owned, OwnedVadEvent):
            raise TypeError("scoped recognition requires OwnedVadEvent")
        event = owned.event
        if isinstance(event, SpeechEnd):
            if not self._closed:
                await self._handle_end(owned, event)
            return
        authority_generation = self._authority_generation
        if isinstance(event, SpeechStart):
            await asyncio.sleep(0)
            while True:
                async with self._input_lock:
                    if self._closed or authority_generation != self._authority_generation:
                        return
                    if self._can_start_turn(owned.segment.settings):
                        await self._handle_start(owned, event, authority_generation)
                        if owned.preview_attempt:
                            self._request_preview(owned)
                        return
                    resolved = self._turn_resolved
                await resolved.wait()
        async with self._input_lock:
            if self._closed:
                return
            if isinstance(event, SpeechChunk):
                await self._handle_chunk(owned, event)
                if owned.preview_attempt:
                    self._request_preview(owned)
            else:
                raise TypeError(f"unknown owned VAD event: {type(event)!r}")

    def _request_preview(self, owned: OwnedVadEvent) -> None:
        session = self._session
        turn = self._matching_turn(owned)
        if (
            turn is not None
            and not turn.local_sealed
            and owned.preview_attempt > turn.local_preview_attempt
            and not turn.write_failed
            and isinstance(session, STTLocalPreviewSession)
            and self._has_write_authority(session, turn)
        ):
            turn.local_preview_attempt = owned.preview_attempt
            session.request_preview(
                turn.identity, budget_ms=owned.preview_budget_ms, attempt=owned.preview_attempt
            )

    async def reject_owned_segment(
        self,
        owned: OwnedVadEvent,
        *,
        reason: str,
        outcome: Literal["expired", "failed"] = "expired",
    ) -> None:
        identity = STTProviderTurnIdentity(
            segment=owned.segment.identity,
            provider_epoch_id="admission",
            provider_turn_id=uuid4().hex,
            settings_scope=self._settings_scope(owned.segment.settings),
        )
        terminal = STTProviderTurnTerminal(
            identity=identity,
            outcome=outcome,
            text_authority="none",
            failure_reason=reason,
            epoch_disposition="retire",
        )
        terminal = replace(
            terminal,
            failure_diagnostics=recognition_failure_diagnostics(
                None,
                provider=owned.segment.settings.provider_id,
                channel=self.channel,
                operation="turn_terminal",
                reason=reason,
                identity=identity,
            ),
        )
        emit_failure(
            logger,
            terminal.failure_diagnostics,
            severity="warning",
            disposition="degraded",
            stage="turn_terminal",
        )
        _log_recognition_terminal(
            identity,
            self.channel,
            owned.segment.settings.provider_id,
            terminal,
            0,
            0,
            0,
            0,
            0,
            None,
            None,
        )
        await self._emit(terminal)

    async def fail_owned_segment(
        self,
        owned: OwnedVadEvent,
        *,
        reason: str,
    ) -> None:
        turn = self._matching_turn(owned)
        if turn is None:
            await self.reject_owned_segment(owned, reason=reason, outcome="failed")
            return
        self._set_turn_failure(turn, reason, allow_provisional=True)
        turn.write_failed = True
        await self._finish_failed_turn_immediately(turn)

    async def observe_source_activity(
        self,
        *,
        speech_observed: bool,
        observed_at_monotonic_s: float | None = None,
    ) -> None:
        if self._closed or not self.session_lifetime_enabled:
            return
        now = self.monotonic_clock() if observed_at_monotonic_s is None else observed_at_monotonic_s
        if speech_observed or self._source_speech_active:
            self._last_source_speech_at_s = now
        self._source_speech_active = speech_observed
        self._schedule_lifetime_check()

    async def observe_pending_source_work(self, *, pending: bool) -> None:
        if self._closed or not self.session_lifetime_enabled:
            return
        self._source_work_pending = pending
        self._schedule_lifetime_check()

    async def abort(
        self, *, reason: str = "cancelled", failure_diagnostics: ErrorDiagnostics | None = None
    ) -> None:
        if not (
            reason == "closed"
            and self._closing
            and all(turn.local_sealed for turn in self._turns.values())
        ):
            self._delivery_generation += 1
        self._authority_generation += 1
        self._revoke_soniox_admission()
        if reason in {
            "cancelled",
            "closed",
            "stopped",
            "toggle_off",
            "stream_input_ownership_changed",
            "source_discontinuity",
        }:
            self._episode_cause = None
            self._episode_failures = 0
            self._connection_retry_at_s = None
            self._recovery_backoff_pending = False
            self._terminal_failure_notified = False
            self._counted_resource_failures.clear()
        self._stream_recovery = None
        self._rolling_failed_audio = None
        self._recognition_authorities.clear()
        self._release_self_reader()
        self._pending_self_onset = False
        self._estimated_speech_scope = None
        self._estimated_last_speech_at = None
        async with self._abort_lock:
            turns = tuple(self._turns.values())
            session = self._session
            for turn in turns:
                self._cancel_turn(
                    turn, session, reason=reason, failure_diagnostics=failure_diagnostics
                )
            await self._drain_completed_turns()
            if not turns:
                self._retire_current_session()

    def _cancel_turn(
        self,
        turn: _ActiveTurn,
        session: STTScopedTurnSession | None,
        *,
        reason: str,
        failure_diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        turn.local_sealed = True
        turn.write_failed = True
        turn.pending_update = None
        terminal = STTProviderTurnTerminal(
            identity=turn.identity,
            outcome="cancelled",
            text_authority="none",
            failure_reason=reason,
            epoch_disposition="retire",
            failure_diagnostics=failure_diagnostics,
        )
        if turn.terminal_ready.done():
            turn.terminal_ready = asyncio.get_running_loop().create_future()
        turn.terminal_ready.set_result(terminal)
        if session is not None:
            task = asyncio.create_task(
                session.abort_turn(turn.identity, reason=reason),
                name=f"scoped-stt-abort:{turn.identity.provider_turn_id}",
            )
            self._operation_tasks.setdefault(id(session), set()).add(task)

    async def warmup(
        self,
        *,
        operation_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        if self._closed or self._closing:
            raise RuntimeError("scoped recognition engine is closed")
        prepare = self.backend_prepare
        if prepare is not None:
            result = (
                prepare(operation_id=operation_id, request_id=request_id)
                if operation_id is not None or request_id is not None
                else prepare()
            )
            if inspect.isawaitable(result):
                await result
        if self._closed or self._closing:
            raise RuntimeError("scoped recognition engine is closed")

    async def stop(self) -> None:
        await self.abort(reason="stopped")

    async def abort_for_toggle_off(self) -> None:
        await self.abort(reason="toggle_off")

    async def close(self) -> None:
        if self._closed:
            if not await self._reclaim_quarantined_session(self.event_drain_timeout_s):
                raise RuntimeError("provider_resource_quarantined")
            return
        self._closing = True
        if self._session_scope is not None and self._session_scope[0] == "qwen_audio":
            pending = tuple(self._terminal_wait_tasks)
            if pending and all(turn.local_sealed for turn in self._turns.values()):
                await asyncio.gather(*pending)
                await self._drain_completed_turns()
        await self.abort(reason="closed")
        self._closed = True
        self._cancel_lifetime_check()
        await self._await_event_drain(self.event_drain_timeout_s)
        self._delivery_generation += 1
        self._event_buffer.close()
        event_task = self._event_dispatch_task
        if event_task is not None:
            done, _pending = await asyncio.wait(
                {event_task},
                timeout=self.event_drain_timeout_s,
            )
            if event_task not in done:
                event_task.cancel()
        pending = (
            tuple(self._cleanup_tasks)
            + tuple(self._factory_tasks)
            + tuple(self._terminal_wait_tasks)
        )
        if pending:
            done, _pending = await asyncio.wait(
                pending,
                timeout=self.event_drain_timeout_s,
            )
            for task in done:
                self._consume_task_result(task)
        if not await self._reclaim_quarantined_session(self.event_drain_timeout_s):
            raise RuntimeError("provider_resource_quarantined")

    async def close_backend(self) -> None:
        await self.close()
        for session in tuple(self.probe_sessions):
            await session.close()
            self.probe_sessions.remove(session)
        if self._backend_closed:
            return
        task = self._backend_close_task
        if task is None or task.done():
            if self.backend_close is None:
                self._backend_closed = True
                return
            task = asyncio.create_task(
                self._close_backend_after_cleanup(),
                name="scoped-stt-backend-close",
            )
            self._backend_close_task = task
            task.add_done_callback(self._backend_close_done)
        done, _pending = await asyncio.wait({task}, timeout=self.event_drain_timeout_s)
        if task in done:
            self._consume_task_result(task)

    async def close_backend_and_wait(self) -> None:
        await self.close_backend()
        task = self._backend_close_task
        if task is not None:
            await asyncio.shield(task)
            if self._backend_close_task is task:
                self._backend_closed = True
                self._backend_close_task = None

    async def _handle_start(
        self,
        owned: OwnedVadEvent,
        event: SpeechStart,
        authority_generation: int,
    ) -> None:
        if authority_generation != self._authority_generation:
            return
        if self._turn is not None:
            raise RuntimeError("one capturing provider turn is allowed per provider epoch")
        settings = owned.segment.settings
        watchdogs = self.watchdog_resolver(settings)
        if self.channel == "self" and self._session is not None:
            self._observe_existing_session(owned.self_source, settings)
            if not self._pending_self_onset:
                self._handoff_self_writer(owned.self_source, event.chunk_capture, event.chunk.size)
        self._pending_self_onset = False
        stream = self._recognition_stream
        speech_scope = (
            owned.segment.identity.activation_generation,
            owned.segment.identity.capture_epoch,
            self._settings_scope(settings),
        )
        startup_last_speech_at = (
            self._estimated_last_speech_at
            if self._estimated_speech_scope == speech_scope
            and (
                stream is None
                or (stream.activation_generation, stream.capture_epoch, stream.settings_scope)
                != speech_scope
            )
            else None
        )
        if stream is not None and (
            stream.activation_generation != owned.segment.identity.activation_generation
            or stream.capture_epoch != owned.segment.identity.capture_epoch
        ):
            self._retire_current_session(watchdogs)
        open_failure: BaseException | None = None
        try:
            await self._ensure_session(
                settings, watchdogs, authority_generation, source=owned.self_source
            )
        except Exception as exc:
            if authority_generation != self._authority_generation:
                return
            open_failure = exc
            if self._connection_retry_at_s is None:
                self._notify_terminal_failure(exc)
        if authority_generation != self._authority_generation:
            self._retire_current_session(watchdogs)
            return
        session = self._session
        epoch_id = self._provider_epoch_id or uuid4().hex
        identity = STTProviderTurnIdentity(
            segment=owned.segment.identity,
            provider_epoch_id=epoch_id,
            provider_turn_id=uuid4().hex,
            settings_scope=self._settings_scope(settings),
            recognizer_id=self._recognizer_id(session),
            reading_context=settings.reading_context,
        )
        loop = asyncio.get_running_loop()
        independent = isinstance(session, STTIndependentRecognitionSession) and (
            session.independent_recognition_units
        )
        recovery = self._stream_recovery
        source_frontier = None
        if (
            recovery is not None
            and recovery.authority_generation == authority_generation
            and recovery.stream.activation_generation == identity.segment.activation_generation
            and recovery.stream.capture_epoch == identity.segment.capture_epoch
            and recovery.settings == settings
        ):
            if independent:
                source_frontier, recovery.handoff_floor = recovery.handoff_floor, None
            elif recovery.allow_rolling_turn_fallback and settings.provider_id == "rolling_free":
                recovery.pending = False
                source_frontier = recovery.source_frontier
                if session is not None:
                    self._remember_rolling_failed_audio(recovery.stream, recovery.source_frontier)
        if (failed_audio := self._rolling_failed_audio) is not None:
            if failed_audio.scope == failed_audio.scope_for(identity):
                for member, frontier in failed_audio.frontiers.items():
                    if member != identity.recognizer_id:
                        source_frontier = max(source_frontier or 0, frontier)
            else:
                self._rolling_failed_audio = None
        turn = _ActiveTurn(
            identity=identity,
            settings=settings,
            normalizer=STTScopedTurnNormalizer(
                identity,
                diagnostic_sink=self._normalization_diagnostic,
                preserve_text=settings.provider_id == "qwen_audio",
            ),
            retention_profile=(
                self.retention_profile_resolver(settings)
                if self.retention_profile_resolver is not None
                else None
            ),
            watchdogs=watchdogs,
            terminal_ready=loop.create_future(),
            authority_generation=authority_generation,
            failure_version=self._failure_version,
            retention_budget=(owned.retention.budget if owned.retention is not None else None),
            independent_recognition=independent,
            source_frontier=source_frontier,
        )
        self._turn = turn
        self._turns[identity] = turn
        self._turn_order.append(identity)
        self._turn_resolved.clear()
        if open_failure is not None or session is None or self._provider_epoch_id is None:
            turn.readiness_failure_counted = True
            self._set_turn_failure(
                turn,
                "provider_not_ready",
                exception=open_failure,
                operation="readiness",
                recovery_pending=self._connection_retry_at_s is not None,
                failure_diagnostics=(
                    self._episode_cause if self._connection_retry_at_s is not None else None
                ),
            )
            turn.write_failed = True
            await self._finish_failed_turn_immediately(turn)
            return
        if not await self._run_write(
            session,
            turn,
            "begin",
            session.begin_turn(
                STTProviderTurnRequest(
                    identity=identity,
                    settings=settings,
                    channel=self.channel,
                    recognition_fence_clock=(
                        self.monotonic_clock if self._is_gemini_peer_turn(identity) else None
                    ),
                )
            ),
        ):
            await self._finish_failed_turn_immediately(turn)
            return
        turn.independent_recognition = isinstance(session, STTIndependentRecognitionSession) and (
            session.independent_recognition_units
        )
        if turn.independent_recognition:
            stream = RecognitionStreamIdentity(
                self.channel,
                identity.segment.activation_generation,
                identity.segment.capture_epoch,
                identity.provider_epoch_id,
                identity.settings_scope,
                identity.recognizer_id,
            )
            self._register_recognition_stream(stream, settings)
            if source_frontier is not None and self._stream_recovery is not None:
                self._stream_recovery.source_frontier = max(
                    self._stream_recovery.source_frontier, source_frontier
                )
            if startup_last_speech_at is not None:
                self._estimated_speech_scope = speech_scope
                self._estimated_last_speech_at = startup_last_speech_at
        if event.pre_roll.size:
            context, ranges = event.pre_roll, event.pre_roll_capture
            if owned.self_source is not None:
                context, ranges = owned.self_source.onset_context(
                    context, ranges, event.chunk_capture, event.chunk.size
                )
            await self._send_payload(
                turn,
                session,
                context,
                ranges,
                context_only=True,
            )
        if self._has_write_authority(session, turn) and event.chunk.size:
            await self._send_payload(
                turn,
                session,
                event.chunk,
                event.chunk_capture,
                context_only=False,
            )

    async def _handle_chunk(self, owned: OwnedVadEvent, event: SpeechChunk) -> None:
        turn = self._matching_turn(owned)
        if turn is None or turn.write_failed:
            return
        session = self._session
        if session is None or not self._has_write_authority(session, turn):
            return
        await self._send_payload(
            turn,
            session,
            event.chunk,
            event.chunk_capture,
            context_only=False,
        )

    async def _handle_end(self, owned: OwnedVadEvent, event: SpeechEnd) -> None:
        turn = self._matching_turn(owned)
        if turn is None:
            return
        if owned.segment.state != "sealed" or owned.segment.sealed_at_monotonic_s is None:
            raise RuntimeError("recognition terminality requires a locally sealed segment")
        if event.reason == "source_discontinuity":
            self._cancel_turn(turn, self._session, reason=event.reason)
            await self._drain_completed_turns()
            return
        turn.local_sealed = True
        turn.seal_reason = event.reason
        session = self._session
        if (
            not turn.write_failed
            and session is not None
            and self._has_write_authority(session, turn)
        ):
            gemini_peer = turn.independent_recognition and self._is_gemini_peer_turn(turn.identity)
            observed_pause_ms = event.trailing_silence_ms
            if gemini_peer and owned.segment.delivery_pause_s is not None:
                observed_pause_ms = int(owned.segment.delivery_pause_s * 1000)
            content_ranges = owned.segment.content_ranges
            if turn.source_frontier is not None:
                _, content_ranges = self._source_after_frontier(
                    content_ranges, turn.source_frontier
                )
            if owned.continuation is not None and isinstance(session, STTContinuationSession):
                session.continue_from(turn.identity, owned.continuation)
            if owned.confirmed_preview_attempt and isinstance(session, STTLocalPreviewSession):
                session.confirm_preview(turn.identity, attempt=owned.confirmed_preview_attempt)
            sent = await self._run_write(
                session,
                turn,
                "seal",
                session.seal_turn(
                    turn.identity,
                    sealed_content_ranges=content_ranges,
                    seal_reason=str(event.reason),
                    observed_trailing_silence_ms=observed_pause_ms,
                ),
            )
            if turn.independent_recognition:
                if sent and not turn.terminal_ready.done():
                    turn.terminal_ready.set_result(
                        STTProviderInputTerminal(
                            turn.identity, "submitted", self.channel, independent_recognition=True
                        )
                    )
                if not turn.terminal_ready.done():
                    self._set_turn_failure(turn, "provider_input_submission_failed")
                await self._drain_completed_turns()
                return
            if sent and self._has_write_authority(session, turn):
                if self._session_allows_sealed_turn_overlap(session):
                    self._turn = None
                    self._turn_resolved.set()
                    task = asyncio.create_task(
                        self._await_and_finish_turn(turn),
                        name=f"scoped-stt-terminal:{turn.identity.provider_turn_id}",
                    )
                    self._terminal_wait_tasks.add(task)
                    task.add_done_callback(self._terminal_wait_done)
                    return
                await self._await_terminal(turn)
        if not turn.terminal_ready.done():
            self._set_turn_failure(turn, "provider_turn_failed_before_terminal")
        await self._drain_completed_turns()

    def _is_gemini_peer_turn(self, identity: STTProviderTurnIdentity) -> bool:
        return (
            self.channel == "peer"
            and (identity.recognizer_id or identity.settings_scope[0]) == "gemini_transcribe"
        )

    @staticmethod
    def _qualifying_preview_end(reason: str, pause_ms: int | None) -> bool:
        return (
            reason in {"silence", "delivery_pause"}
            and pause_ms is not None
            and pause_ms >= _GEMINI_PEER_END_PAUSE_MS
        )

    async def _apply_peer_preview_end(self, written_at_s: float) -> None:
        stream = self._recognition_stream
        state = self._unit_state
        open_unit_id = state.open_unit_id
        if stream is None or open_unit_id is None:
            return
        if state.preview_expires_at_s is None:
            state.preview_expires_at_s = written_at_s + _GEMINI_PEER_PREVIEW_GRACE_S
            await self._emit(
                STTRecognitionPreviewDeadline(stream, open_unit_id, state.preview_expires_at_s)
            )
        elif written_at_s >= state.preview_expires_at_s and not self._session_near_ceiling():
            async with self._input_lock:
                if self._recognition_stream == stream:
                    await self._end_current_session(
                        reason="gemini_preview_stalled", require_speech=True
                    )

    async def _send_payload(
        self,
        turn: _ActiveTurn,
        session: STTScopedTurnSession,
        samples: np.ndarray,
        source_ranges: tuple[AudioCaptureSpan, ...],
        *,
        context_only: bool,
    ) -> None:
        if turn.write_failed or not self._has_write_authority(session, turn):
            return
        if turn.source_frontier is not None:
            skipped, source_ranges = self._source_after_frontier(
                source_ranges, turn.source_frontier
            )
            samples = samples[skipped:]
        if turn.independent_recognition and self._stream_recovery is not None:
            recovery = self._stream_recovery
            if (
                turn.identity.segment.activation_generation != recovery.stream.activation_generation
                or turn.identity.segment.capture_epoch != recovery.stream.capture_epoch
                or turn.settings != recovery.settings
            ):
                await self.abort(reason="stream_input_ownership_changed")
                return
            samples, source_ranges = self._after_stream_failure(samples, source_ranges)
        if (
            turn.independent_recognition
            and source_ranges
            and isinstance(session, STTIndependentRecognitionSession)
            and session.recognition_source_covers(source_ranges)
        ):
            return
        sample_count = int(getattr(samples, "size", 0))
        if sample_count <= 0:
            return
        pcm_bytes = sample_count * 2
        profile = turn.retention_profile
        retained_bytes = (
            sample_count * profile.retained_bytes_per_sample if profile is not None else pcm_bytes
        )
        if profile is not None and (
            turn.retained_samples + sample_count > profile.max_retained_samples
            or turn.retained_bytes + retained_bytes > profile.max_retained_bytes
        ):
            await self._fail_for_retention(turn)
            return
        if (
            turn.settings.provider_id == "qwen_audio"
            and (self.channel == "peer" or self._session_initial_readiness_pending)
            and not turn.successful_payloads
            and callable(getattr(session, "prepare_turn_audio", None))
            and not await self._prepare_qwen_turn_audio(session, turn)
        ):
            await self._finish_failed_turn_immediately(turn)
            return
        transient_owner = object()
        native_owner = object()
        budget = turn.retention_budget
        if budget is not None:
            if not budget.try_reserve(
                transient_owner,
                pcm_bytes,
                sample_equivalents=sample_count,
            ):
                await self._fail_for_retention(turn)
                return
            if not budget.try_reserve(
                native_owner,
                retained_bytes,
                sample_equivalents=sample_count,
            ):
                budget.release(transient_owner)
                await self._fail_for_retention(turn)
                return
            turn.retention_allocations.append(native_owner)
        pcm = float32_to_pcm16le_bytes(samples)
        if not pcm:
            if budget is not None:
                budget.release(transient_owner)
                budget.release(native_owner)
                turn.retention_allocations.remove(native_owner)
            return
        turn.retained_samples += sample_count
        turn.retained_bytes += retained_bytes
        self._retained_high_water_samples = max(
            self._retained_high_water_samples,
            turn.retained_samples,
        )
        self._retained_high_water_bytes = max(
            self._retained_high_water_bytes,
            turn.retained_bytes,
        )
        turn.payload_sequence += 1
        if not turn.independent_recognition and turn.settings.provider_id == "rolling_free":
            for span in source_ranges:
                if span.normalized_end_sample is not None:
                    turn.admitted_rolling_frontier = max(
                        turn.admitted_rolling_frontier, span.normalized_end_sample
                    )
        try:
            if (source := self._self_source()) is not None:
                source.provider_audio(source_ranges, sample_count)
            operation = session.send_turn_audio(
                turn.identity,
                pcm,
                payload_sequence=turn.payload_sequence,
                source_ranges=source_ranges,
                context_only=context_only,
            )
            if (
                turn.independent_recognition
                and isinstance(session, STTIndependentRecognitionSession)
                and session.accepts_stream_input
                and self._recognition_stream is not None
                and source_ranges
            ):
                written = await self._run_stream_write(
                    session,
                    operation,
                    turn.watchdogs.write_timeout_s,
                    recovery=_StreamRecovery(
                        self._recognition_stream,
                        turn.settings,
                        turn.authority_generation,
                        max(span.normalized_end_sample or 0 for span in source_ranges),
                    ),
                )
            else:
                written = await self._run_write(session, turn, "send", operation)
        finally:
            if budget is not None:
                budget.release(transient_owner)
        if written:
            turn.successful_payloads += 1
            turn.successful_samples += sample_count
            turn.successful_bytes += len(pcm)
            if context_only:
                turn.successful_context_bytes += len(pcm)
            else:
                turn.successful_content_bytes += len(pcm)
            if self.channel == "peer" and turn.successful_payloads == 1:
                with contextlib.suppress(Exception):
                    logger.info(
                        "[Recognition] payload_received channel=peer utterance_id=%s "
                        "provider=%s epoch=%s turn=%s successful_payloads=1 "
                        "successful_samples=%d successful_bytes=%d context_only=%d",
                        turn.identity.segment.segment_id,
                        turn.settings.provider_id,
                        turn.identity.provider_epoch_id,
                        turn.identity.provider_turn_id,
                        turn.successful_samples,
                        turn.successful_bytes,
                        int(context_only),
                    )
        if written and (profile is None or profile.release_after_write):
            turn.retained_samples -= sample_count
            turn.retained_bytes -= retained_bytes
            if budget is not None:
                budget.release(native_owner)
                turn.retention_allocations.remove(native_owner)
        if not written:
            await self._finish_failed_turn_immediately(turn)

    async def _fail_for_retention(self, turn: _ActiveTurn) -> None:
        self._set_turn_failure(
            turn,
            "buffer_exhausted",
            allow_provisional=True,
        )
        turn.write_failed = True
        await self._finish_failed_turn_immediately(turn)

    async def _finish_failed_turn_immediately(self, turn: _ActiveTurn) -> None:
        if turn.terminal_emitted or not turn.terminal_ready.done():
            return
        if self.channel != "self" and not turn.independent_recognition and not turn.local_sealed:
            return
        turn.local_sealed = True
        if turn is self._turn:
            self._turn = None
            self._turn_resolved.set()
        await self._drain_completed_turns()

    def _self_source(self) -> SelfSourceCapture | None:
        return self._source_ref() if self._source_ref is not None else None

    def _observe_existing_session(
        self, source: SelfSourceCapture | None, settings: AudioSegmentSettingsSnapshot
    ) -> None:
        if source is None or source is self._self_source() or self._provider_epoch_id is None:
            return
        self._source_ref = ref(source)
        source.session_opened(
            self._provider_epoch_id,
            self._recognizer_id(self._session) or settings.provider_id,
            None,
        )

    def _handoff_self_writer(
        self, source: SelfSourceCapture | None, ranges: tuple[AudioCaptureSpan, ...], samples: int
    ) -> None:
        stream, recovery = self._recognition_stream, self._stream_recovery
        if (
            source is None
            or stream is None
            or recovery is None
            or self._turns
            or not source.needs_fresh_writer(ranges, samples)
        ):
            return
        assert self._session is not None and self._session_consumer is not None
        assert self._session_watchdogs is not None and ranges[0].normalized_start_sample is not None
        # No bytes before this clean onset belong on the new connection, including VAD pre-roll.
        recovery.source_frontier = max(recovery.source_frontier, ranges[0].normalized_start_sample)
        recovery.handoff_floor = recovery.source_frontier
        self._release_self_reader()
        reader = self._self_reader = _SelfRecognitionReader(
            stream,
            self._session,
            self._session_consumer,
            self._session_watchdogs,
            self._last_receipt_sequence,
            self._estimated_last_speech_at,
        )
        reader.timeout = asyncio.get_running_loop().call_later(
            reader.watchdogs.idle_timeout_s, self._release_self_reader, reader
        )
        reader.consumer.add_done_callback(lambda _: self._release_self_reader(reader))
        self._retire_current_session(reason="sharing_scope_changed", resume_stream=True)

    def _release_self_reader(self, expected: _SelfRecognitionReader | None = None) -> None:
        reader = self._self_reader
        if reader is None or (expected is not None and expected is not reader):
            return
        self._self_reader = None
        if reader.timeout is not None:
            reader.timeout.cancel()
        self._schedule_session_cleanup(
            reader.session, reader.consumer, reader.watchdogs, reader.stream.provider_epoch_id
        )

    async def _ensure_session(
        self,
        settings: AudioSegmentSettingsSnapshot,
        watchdogs: STTRecognitionWatchdogs,
        authority_generation: int,
        *,
        source: SelfSourceCapture | None = None,
        at_boundary: bool = True,
    ) -> None:
        scope = self._settings_scope(settings)
        if (
            self.accepted_settings_scope is not None
            and settings.provider_configuration_scope != self.accepted_settings_scope
        ):
            raise PermanentSTTScopedSessionError("provider_configuration_scope_mismatch")
        if self._terminal_failure_notified:
            raise PermanentSTTScopedSessionError("provider_recovery_exhausted")
        if self._connection_retry_at_s is not None:
            if self.monotonic_clock() < self._connection_retry_at_s:
                return
            self._connection_retry_at_s = None
            self._episode_failures = 0
            self._recovery_backoff_pending = False
        if self._session is not None:
            if self._ended_provider_epoch_id == self._provider_epoch_id:
                self._retire_current_session(watchdogs)
            elif self._session_scope == scope:
                if not self._session_near_ceiling(include_guard=self._recognition_stream is None):
                    if self.channel == "self":
                        self._observe_existing_session(source, settings)
                    return
                self._retire_current_session(
                    reason="provider_session_lifetime_exceeded", resume_stream=True
                )
            else:
                self._retire_current_session(watchdogs)
        if self.cleanup_debt:
            await self._await_cleanup_debt(watchdogs.readiness_timeout_s)
            await self._reclaim_quarantined_session(watchdogs.drain_timeout_s)
            if self.cleanup_debt:
                raise RuntimeError("provider_resource_quarantined")
        if self._closed or authority_generation != self._authority_generation:
            return
        if self._recovery_backoff_pending:
            self._recovery_backoff_pending = False
            if self._episode_failures < watchdogs.connect_attempts:
                await self.sleep(
                    min(
                        watchdogs.connect_retry_base_s * (2 ** (self._episode_failures - 1)),
                        watchdogs.connect_retry_max_s,
                    )
                )
        last_error: BaseException | None = None
        if self._closed or authority_generation != self._authority_generation:
            return
        while self._episode_failures < watchdogs.connect_attempts:
            if self._closed or authority_generation != self._authority_generation:
                return
            epoch_id = uuid4().hex
            source_scope = source.scope if source is not None and at_boundary else None
            task = asyncio.create_task(
                self.session_factory(settings, epoch_id),
                name=f"scoped-stt-open:{epoch_id}",
            )
            self._factory_tasks.add(task)
            try:
                done, _pending = await asyncio.wait({task}, timeout=watchdogs.readiness_timeout_s)
            except asyncio.CancelledError:
                self._schedule_late_factory_reclaim(task, watchdogs)
                raise
            if self._closed or authority_generation != self._authority_generation:
                self._schedule_late_factory_reclaim(task, watchdogs)
                return
            if task not in done:
                self._episode_failures += 1
                self._schedule_late_factory_reclaim(task, watchdogs)
                last_error = TimeoutError("provider_readiness_timeout")
                if settings.provider_id in self.exclusive_provider_ids:
                    self._retain_episode_cause(
                        recognition_failure_diagnostics(
                            last_error,
                            provider=settings.provider_id,
                            channel=self.channel,
                            operation="readiness",
                            reason="provider_readiness_timeout",
                        )
                    )
                    break
            else:
                self._factory_tasks.discard(task)
                try:
                    session = task.result()
                except PermanentSTTScopedSessionError as exc:
                    diagnostics = recognition_failure_diagnostics(
                        exc,
                        provider=settings.provider_id,
                        channel=self.channel,
                        operation="readiness",
                        reason="provider_not_ready",
                    )
                    self._retain_episode_cause(
                        replace(
                            diagnostics,
                            fields={**diagnostics.fields, "provider_epoch_id": epoch_id},
                        )
                    )
                    self._episode_failures = (
                        self._episode_failures + 1
                        if settings.provider_id == "qwen_audio"
                        else watchdogs.connect_attempts
                    )
                    raise
                except Exception as exc:
                    self._episode_failures += 1
                    last_error = exc
                    if self._generic_turn_recovery(
                        settings
                    ) and not self._retryable_connection_error(exc, settings.provider_id):
                        self._episode_failures = watchdogs.connect_attempts
                        raise
                else:
                    self._session = session
                    self._session_initial_readiness_pending = settings.provider_id == "qwen_audio"
                    self._provider_epoch_id = epoch_id
                    self._session_scope = scope
                    self._epoch_providers[epoch_id] = scope[0]
                    while len(self._epoch_providers) > 64:
                        self._epoch_providers.popitem(last=False)
                    self._session_opened_at_s = self.monotonic_clock()
                    self._idle_anchor_s = self._session_opened_at_s
                    self._session_watchdogs = watchdogs
                    provider_max_age = getattr(session, "max_session_age_s", None)
                    if provider_max_age is not None and provider_max_age <= 0:
                        self._retire_current_session(watchdogs)
                        raise ValueError("provider session age limit must be positive")
                    limits = tuple(
                        limit
                        for limit in (watchdogs.max_session_age_s, provider_max_age)
                        if limit is not None
                    )
                    self._session_max_age_s = min(limits) if limits else None
                    self._ended_provider_epoch_id = None
                    self._session_retirement_requested = False
                    self._session_consumer = asyncio.create_task(
                        self._consume_session_events(session, epoch_id),
                        name=f"scoped-stt-events:{epoch_id}",
                    )
                    if self.channel == "self" and source is not None:
                        self._source_ref = ref(source)
                        source.session_opened(
                            epoch_id,
                            self._recognizer_id(session) or settings.provider_id,
                            source_scope,
                        )
                    self._schedule_lifetime_check()
                    return
            if last_error is not None:
                diagnostics = recognition_failure_diagnostics(
                    last_error,
                    provider=settings.provider_id,
                    channel=self.channel,
                    operation="readiness",
                    reason="provider_not_ready",
                )
                self._retain_episode_cause(
                    replace(
                        diagnostics,
                        fields={**diagnostics.fields, "provider_epoch_id": epoch_id},
                    )
                )
                emit_failure(
                    logger,
                    diagnostics,
                    severity="warning",
                    disposition="degraded",
                    stage="readiness",
                )
            if self._episode_failures < watchdogs.connect_attempts:
                delay = min(
                    watchdogs.connect_retry_base_s * (2 ** (self._episode_failures - 1)),
                    watchdogs.connect_retry_max_s,
                )
                await self.sleep(delay)
                if self._closed or authority_generation != self._authority_generation:
                    return
        if last_error is not None and self._start_connection_cooldown(
            settings, watchdogs, last_error
        ):
            return
        failure = RuntimeError("provider_recovery_exhausted")
        failure.failure_diagnostics = self._episode_cause
        raise failure from last_error

    def _retryable_connection_error(self, error: BaseException, provider_id: str) -> bool:
        if provider_id == "rolling_free" and isinstance(error, RollingAmbiguousPaymentError):
            return True
        diagnostics = recognition_failure_diagnostics(
            error,
            provider=provider_id,
            channel=self.channel,
            operation="readiness",
            reason="provider_not_ready",
        )
        configuration_failure = any(
            isinstance(
                cause,
                (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError),
            )
            for cause in transport_exception_chain(error)
        )
        explicit_retryable = getattr(error, "readiness_retryable", None)
        if provider_id in {"qwen_audio", "soniox"} and type(explicit_retryable) is bool:
            return (
                not configuration_failure
                and classify_transport_error(error) not in {"tls", "proxy"}
                and explicit_retryable
            )
        if self._generic_turn_recovery(provider_id):
            return not configuration_failure and retryable_transport_failure(error)
        return not configuration_failure and (
            diagnostics.category in {"timeout", "service_unavailable", "rate_limit"}
            or (diagnostics.category == "network" and classify_transport_error(error) == "network")
        )

    def _start_connection_cooldown(
        self,
        settings: AudioSegmentSettingsSnapshot,
        watchdogs: STTRecognitionWatchdogs,
        error: BaseException,
    ) -> bool:
        cooldown_s = watchdogs.connect_recovery_cooldown_s
        if cooldown_s is None and isinstance(error, RollingAmbiguousPaymentError):
            cooldown_s = watchdogs.connect_retry_max_s
        if cooldown_s is None or not self._retryable_connection_error(error, settings.provider_id):
            return False
        diagnostics = recognition_failure_diagnostics(
            error,
            provider=settings.provider_id,
            channel=self.channel,
            operation="readiness",
            reason="provider_not_ready",
        )
        self._connection_retry_at_s = self.monotonic_clock() + cooldown_s
        emit_failure(
            logger,
            replace(
                diagnostics,
                cause_id=self._episode_cause.diagnostic_id if self._episode_cause else None,
                retry_after_ms=int(cooldown_s * 1000),
                fields={
                    **diagnostics.fields,
                    "attempts": self._episode_failures,
                    "recovery_pending": True,
                },
            ),
            severity="warning",
            disposition="degraded",
            stage="recovery",
        )
        return True

    async def _prepare_qwen_turn_audio(
        self, session: STTScopedTurnSession, turn: _ActiveTurn
    ) -> bool:
        watchdogs = turn.watchdogs
        prepare = getattr(session, "prepare_turn_audio")
        deadline = self.monotonic_clock() + watchdogs.readiness_timeout_s
        if self._session_opened_at_s is not None and self._session_max_age_s is not None:
            deadline = min(deadline, self._session_opened_at_s + self._session_max_age_s)
        first_cause = self._episode_cause
        last_error: BaseException = TimeoutError("provider_readiness_timeout")
        base_failures = self._episode_failures
        for attempt in range(base_failures, watchdogs.connect_attempts):
            if not self._has_write_authority(session, turn):
                return False
            remaining = deadline - self.monotonic_clock()
            if remaining <= 0:
                break
            task = asyncio.create_task(
                prepare(turn.identity),
                name=f"scoped-stt-readiness:{turn.identity.provider_turn_id}",
            )
            operations = self._operation_tasks.setdefault(id(session), set())
            operations.add(task)
            try:
                done, _pending = await asyncio.wait(
                    {task}, timeout=min(watchdogs.write_timeout_s, remaining)
                )
            except asyncio.CancelledError:
                task.cancel()
                raise
            retry_safe = True
            if task not in done:
                task.cancel()
                done, _pending = await asyncio.wait({task}, timeout=watchdogs.drain_timeout_s)
                retry_safe = task in done
                last_error = TimeoutError("provider_readiness_timeout")
            else:
                try:
                    task.result()
                except BaseException as exc:
                    last_error = exc
                else:
                    operations.discard(task)
                    if not operations:
                        self._operation_tasks.pop(id(session), None)
                    self._session_initial_readiness_pending = False
                    return self._has_write_authority(session, turn)
            if task.done():
                operations.discard(task)
                self._consume_task_result(task)
                if not operations:
                    self._operation_tasks.pop(id(session), None)
            if not self._has_write_authority(session, turn):
                return False
            retry_safe = retry_safe and getattr(session, "readiness_retry_safe", True)
            if not retry_safe:
                self._quarantined_session = session
            self._episode_failures = attempt + 1
            diagnostics = recognition_failure_diagnostics(
                last_error,
                provider=turn.settings.provider_id,
                channel=self.channel,
                operation="readiness",
                reason="provider_not_ready",
                identity=turn.identity,
            )
            self._retain_episode_cause(diagnostics)
            first_cause = self._episode_cause
            emit_failure(
                logger,
                diagnostics,
                severity="warning",
                disposition="degraded",
                stage="readiness",
            )
            if not self._retryable_connection_error(last_error, turn.settings.provider_id):
                break
            if not retry_safe:
                break
            if attempt + 1 < watchdogs.connect_attempts:
                delay = min(
                    watchdogs.connect_retry_base_s * (2**attempt),
                    watchdogs.connect_retry_max_s,
                )
                await self.sleep(min(delay, max(0.0, deadline - self.monotonic_clock())))
        if not self._has_write_authority(session, turn):
            return False
        self._episode_cause = first_cause
        recovery_pending = self._start_connection_cooldown(turn.settings, watchdogs, last_error)
        turn.readiness_failure_counted = True
        self._set_turn_failure(
            turn,
            "provider_not_ready",
            exception=last_error,
            operation="readiness",
            recovery_pending=recovery_pending,
            failure_diagnostics=first_cause,
        )
        turn.write_failed = True
        if not recovery_pending:
            self._notify_terminal_failure(last_error)
        return False

    def _admit_recognition_unit(self, unit: STTRecognitionUnit, epoch_id: str) -> bool:
        stats = self._unit_state
        now = self.monotonic_clock()
        if stats.open_unit_id != unit.identity.unit_id:
            stats.open_unit_id = unit.identity.unit_id
            stats.open_unit_at_s = now
            stats.open_unit_receipts = 0
            stats.sealed_at_s = None
            stats.seal_reason = None
            stats.preview_expires_at_s = None
        stats.open_unit_receipts += 1
        if not unit.is_final:
            stats.partials += 1
            return stats.preview_expires_at_s is None or now < stats.preview_expires_at_s
        stats.finals += 1
        if stats.sealed_at_s is not None and stats.open_unit_at_s is not None:
            with contextlib.suppress(Exception):
                logger.info(
                    "[Recognition] unit_final channel=%s provider=%s epoch=%s "
                    "seal_reason=%s after_seal_ms=%d unit_ms=%d unit_receipts=%d",
                    self.channel,
                    self._session_scope[0] if self._session_scope is not None else "none",
                    epoch_id,
                    stats.seal_reason,
                    max(0, int((now - stats.sealed_at_s) * 1000)),
                    max(0, int((now - stats.open_unit_at_s) * 1000)),
                    stats.open_unit_receipts,
                )
        stats.open_unit_id = None
        stats.open_unit_at_s = None
        stats.open_unit_receipts = 0
        stats.sealed_at_s = None
        stats.seal_reason = None
        stats.preview_expires_at_s = None
        return True

    @staticmethod
    def _local_decode_suffix(terminal: STTProviderTurnTerminal | STTProviderInputTerminal) -> str:
        if isinstance(terminal, STTProviderTurnTerminal):
            if terminal.continued_segment_ids:
                return f" continued_segments={len(terminal.continued_segment_ids)}"
            if terminal.from_preview:
                return " from_preview=1"
        return ""

    def _seal_recognition_units(self, seal_reason: str) -> str:
        stats = self._unit_state
        now = self.monotonic_clock()
        opened_at_s = stats.open_unit_at_s
        suffix = f" unit_partials={stats.partials} unit_finals={stats.finals} " + (
            f"open_unit_ms={max(0, int((now - opened_at_s) * 1000))} "
            f"open_unit_receipts={stats.open_unit_receipts}"
            if opened_at_s is not None
            else "open_unit_ms=none open_unit_receipts=0"
        )
        stats.partials = 0
        stats.finals = 0
        if opened_at_s is not None:
            stats.sealed_at_s = now
            stats.seal_reason = seal_reason
        return suffix

    def _unit_terminal(self, event: STTRecognitionUnit) -> STTRecognitionUnitTerminal:
        source = self._self_source()
        return STTRecognitionUnitTerminal(
            event,
            "final" if event.text else "empty",
            on_self_admission=source.event_terminal if source is not None else None,
        )

    async def _consume_session_events(
        self,
        session: STTScopedTurnSession,
        epoch_id: str,
    ) -> None:
        authority_generation = self._authority_generation
        try:
            async for event in session.turn_events():
                if authority_generation != self._authority_generation or self._closed:
                    continue
                if (
                    epoch_id != self._provider_epoch_id
                    and epoch_id not in self._retiring_provider_epoch_ids
                ):
                    continue
                reader = self._self_reader
                if reader is not None and reader.session is session:
                    if isinstance(event, STTProviderEpochEnded):
                        return
                    if (
                        isinstance(event, STTRecognitionUnit)
                        and event.identity.stream == reader.stream
                        and event.identity.receipt_sequence > reader.last_receipt_sequence
                    ):
                        reader.last_receipt_sequence = event.identity.receipt_sequence
                        if event.is_final:
                            native = event.provenance.transcription
                            if native is None or native.timestamp_basis is None:
                                event = replace(
                                    event, estimated_last_speech_at=reader.last_speech_at
                                )
                            await self._emit(
                                STTRecognitionUnitTerminal(
                                    event, "final" if event.text else "empty", self_read_only=True
                                )
                            )
                    continue
                if isinstance(event, STTRecognitionUnit):
                    if (
                        epoch_id != self._provider_epoch_id
                        or event.identity.stream != self._recognition_stream
                        or event.identity.receipt_sequence <= self._last_receipt_sequence
                    ):
                        continue
                    self._last_receipt_sequence = event.identity.receipt_sequence
                    if not self._admit_recognition_unit(event, epoch_id):
                        continue
                    stream = event.identity.stream
                    if event.text.strip():
                        self._idle_anchor_s = self.monotonic_clock()
                        self._schedule_lifetime_check()
                    native = event.provenance.transcription
                    if native is None or native.timestamp_basis is None:
                        event = replace(
                            event,
                            estimated_last_speech_at=(
                                self._estimated_last_speech_at
                                if self._estimated_speech_scope
                                == (
                                    stream.activation_generation,
                                    stream.capture_epoch,
                                    stream.settings_scope,
                                )
                                else None
                            ),
                        )
                    if not event.is_final:
                        await self._emit(event)
                        continue
                    event = replace(event, reading_context=self._recognition_reading_context)
                    self._episode_failures = 0
                    self._recovery_backoff_pending = False
                    self._episode_cause = None
                    await self._emit(self._unit_terminal(event))
                    continue
                if isinstance(event, STTProviderEpochEnded):
                    if event.provider_epoch_id != epoch_id:
                        continue
                    if (
                        isinstance(session, STTIndependentRecognitionSession)
                        and session.independent_recognition_units
                        and session.accepts_stream_input
                    ):
                        if epoch_id != self._provider_epoch_id:
                            await self._emit(event)
                            return
                        async with self._input_lock:
                            if epoch_id == self._provider_epoch_id:
                                await self._end_current_session(
                                    reason=event.reason or "provider_epoch_ended",
                                    resume_stream=event.reason
                                    not in {"cancelled", "closed", "stopped", "toggle_off"},
                                    failed=not event.orderly and event.reason != "gemini_go_away",
                                    failure_diagnostics=event.failure_diagnostics,
                                )
                        await self._emit(event)
                        return
                    idle_failure = (
                        epoch_id == self._provider_epoch_id
                        and not event.orderly
                        and event.reason not in ("cancelled", "closed", "stopped", "toggle_off")
                        and not any(
                            turn.identity.provider_epoch_id == epoch_id
                            for turn in self._turns.values()
                        )
                        and (
                            event.provider_turn_id is None
                            or (epoch_id, event.provider_turn_id)
                            not in self._failed_terminal_turn_ids
                        )
                    )
                    if idle_failure:
                        native = self._failure_diagnostics(
                            event.failure_diagnostics,
                            event.reason or "provider_epoch_ended",
                            "receive",
                        )
                        self._retain_episode_cause(native)
                        emit_failure(
                            logger,
                            native,
                            severity="warning",
                            disposition="degraded",
                            stage="receive",
                        )
                    if (
                        idle_failure
                        and self._session_watchdogs is not None
                        and self._session_scope is not None
                        and self._generic_turn_recovery(str(self._session_scope[0]))
                    ):
                        if event.failure_retryable:
                            self._episode_failures += 1
                            if self._episode_failures < self._session_watchdogs.connect_attempts:
                                self._recovery_backoff_pending = True
                            else:
                                self._notify_terminal_failure(
                                    self._episode_cause
                                    or self._failure_diagnostics(None, event.reason, "receive")
                                )
                        else:
                            self._episode_failures = self._session_watchdogs.connect_attempts
                            self._notify_terminal_failure(
                                self._episode_cause
                                or self._failure_diagnostics(None, event.reason, "receive")
                            )
                    self._ended_provider_epoch_id = epoch_id
                    self._session_retirement_requested = True
                    for turn in tuple(self._turns.values()):
                        if (
                            turn.identity.provider_epoch_id == epoch_id
                            and not turn.terminal_ready.done()
                        ):
                            self._set_turn_failure(
                                turn,
                                event.reason or "provider_epoch_ended",
                                failure_retryable=event.failure_retryable,
                                failure_diagnostics=event.failure_diagnostics,
                            )
                    await self._drain_completed_turns()
                    await self._emit(event)
                    if not self._turns:
                        async with self._input_lock:
                            if epoch_id == self._provider_epoch_id and not self._turns:
                                self._retire_current_session()
                    return
                if isinstance(event, STTFinalSpeakerEvidence):
                    await self._accept_speaker_evidence(event, epoch_id)
                    continue
                turn = self._turns.get(event.identity)
                if isinstance(event, STTProviderInputTerminal):
                    if (
                        turn is not None
                        and turn.independent_recognition
                        and not turn.terminal_ready.done()
                    ):
                        turn.terminal_ready.set_result(event)
                        await self._drain_completed_turns()
                    fence = event.audio_fence
                    if (
                        fence is not None
                        and epoch_id == self._provider_epoch_id == event.identity.provider_epoch_id
                        and event.outcome == "submitted"
                        and self._is_gemini_peer_turn(event.identity)
                        and self._qualifying_preview_end(
                            fence.reason, fence.observed_trailing_silence_ms
                        )
                    ):
                        await self._apply_peer_preview_end(fence.written_at_s)
                    continue
                if turn is None:
                    continue
                if isinstance(event, STTProviderTurnUpdate):
                    if turn.write_failed:
                        continue
                    if turn.local_preview_attempt:
                        if not turn.local_sealed and self._has_write_authority(session, turn):
                            await self._emit(event)
                        continue
                    if (
                        turn.settings.provider_id == "qwen_audio"
                        and self._turn_order
                        and self._turn_order[0] != turn.identity
                    ):
                        pending = turn.pending_update
                        if (
                            not event.non_retracting_empty
                            or pending is None
                            or pending.non_retracting_empty
                        ):
                            turn.pending_update = event
                        continue
                    try:
                        normalized = turn.normalizer.apply_update(event)
                    except STTNormalizationError as exc:
                        self._set_turn_failure(turn, exc.reason)
                    else:
                        if normalized is not None:
                            await self._emit(normalized)
                    continue
                if isinstance(event, STTProviderTurnTerminal):
                    if turn.terminal_ready.done():
                        continue
                    if turn.settings.provider_id == "qwen_audio":
                        turn.terminal_ready.set_result(event)
                        await self._drain_completed_turns()
                        continue
                    try:
                        terminal = turn.normalizer.apply_terminal(event)
                    except STTNormalizationError as exc:
                        terminal = STTProviderTurnTerminal(
                            identity=turn.identity,
                            outcome="failed",
                            text_authority="none",
                            failure_reason=exc.reason,
                            epoch_disposition="retire",
                        )
                    if terminal.epoch_disposition == "retire":
                        self._session_retirement_requested = True
                    self._account_resource_failure(turn, terminal)
                    turn.terminal_ready.set_result(terminal)
                    await self._drain_completed_turns()
            if (
                isinstance(session, STTIndependentRecognitionSession)
                and session.independent_recognition_units
                and session.accepts_stream_input
            ):
                async with self._input_lock:
                    if epoch_id == self._provider_epoch_id:
                        await self._end_current_session(
                            reason="provider_event_stream_ended", failed=True
                        )
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if (
                isinstance(session, STTIndependentRecognitionSession)
                and session.independent_recognition_units
                and session.accepts_stream_input
            ):
                async with self._input_lock:
                    if epoch_id == self._provider_epoch_id:
                        with contextlib.suppress(Exception):
                            logger.error(
                                "[Recognition] receive_failed channel=%s epoch=%s",
                                self.channel,
                                epoch_id,
                            )
                        await self._end_current_session(
                            reason="provider_event_stream_failed",
                            failed=True,
                            failure_diagnostics=self._failure_diagnostics(
                                exc, "provider_event_stream_failed", "receive"
                            ),
                        )
                return
            if epoch_id == self._provider_epoch_id or epoch_id in self._retiring_provider_epoch_ids:
                self._session_retirement_requested = True
                active = tuple(
                    turn
                    for turn in self._turns.values()
                    if turn.identity.provider_epoch_id == epoch_id
                )
                if (
                    not active
                    and epoch_id == self._provider_epoch_id
                    and authority_generation == self._authority_generation
                    and self._session_scope is not None
                    and self._generic_turn_recovery(str(self._session_scope[0]))
                    and self._session_watchdogs is not None
                ):
                    if retryable_transport_failure(exc):
                        self._episode_failures += 1
                        if self._episode_failures < self._session_watchdogs.connect_attempts:
                            self._recovery_backoff_pending = True
                        else:
                            self._notify_terminal_failure(
                                self._failure_diagnostics(
                                    exc, "provider_event_stream_failed", "receive"
                                )
                            )
                    else:
                        self._episode_failures = self._session_watchdogs.connect_attempts
                        self._notify_terminal_failure(
                            self._failure_diagnostics(
                                exc, "provider_event_stream_failed", "receive"
                            )
                        )
                for turn in active:
                    self._set_turn_failure(
                        turn,
                        "provider_event_stream_failed",
                        exception=exc,
                        operation="receive",
                        failure_retryable=retryable_transport_failure(exc),
                    )
                await self._drain_completed_turns()
                if (
                    not self._turns
                    and self._session_scope is not None
                    and self._generic_turn_recovery(str(self._session_scope[0]))
                ):
                    async with self._input_lock:
                        if epoch_id == self._provider_epoch_id and not self._turns:
                            self._retire_current_session()

    async def _await_terminal(self, turn: _ActiveTurn) -> None:
        turn.final_wait_started_at_s = self.monotonic_clock()
        done, _pending = await asyncio.wait(
            {turn.terminal_ready},
            timeout=turn.watchdogs.final_timeout_s,
        )
        if turn.terminal_ready in done:
            return
        self._set_turn_failure(
            turn,
            "provider_final_timeout",
            allow_provisional=True,
            failure_retryable=True,
        )

    async def _await_and_finish_turn(self, turn: _ActiveTurn) -> None:
        await self._await_terminal(turn)
        await self._drain_completed_turns()

    def _terminal_wait_done(self, task: asyncio.Task[None]) -> None:
        self._terminal_wait_tasks.discard(task)
        self._consume_task_result(task)

    async def _run_write(
        self,
        session: STTScopedTurnSession,
        turn: _ActiveTurn,
        operation: Literal["begin", "send", "seal", "abort"],
        awaitable: Awaitable[None],
    ) -> bool:
        deadline_s = (
            self._session_opened_at_s + self._session_max_age_s
            if session is self._session
            and self._session_opened_at_s is not None
            and self._session_max_age_s is not None
            else None
        )
        timeout_s = turn.watchdogs.write_timeout_s
        if deadline_s is not None:
            timeout_s = min(timeout_s, max(0.0, deadline_s - self.monotonic_clock()))
        task = asyncio.create_task(
            awaitable,
            name=f"scoped-stt-{operation}:{turn.identity.provider_turn_id}",
        )
        operations = self._operation_tasks.setdefault(id(session), set())
        operations.add(task)
        done, _pending = await asyncio.wait({task}, timeout=timeout_s)
        if (
            deadline_s is not None
            and self.monotonic_clock() >= deadline_s
            and self._has_write_authority(session, turn)
        ):
            await self._end_current_session()
            return False
        if task not in done:
            if self._has_write_authority(session, turn):
                self._set_turn_failure(
                    turn,
                    f"provider_{operation}_timeout",
                    failure_retryable=True,
                    operation=operation,
                )
                if turn.settings.provider_id == "soniox" or turn.independent_recognition:
                    task.cancel()
                turn.write_failed = True
                if not turn.independent_recognition:
                    self._retire_current_session(turn.watchdogs)
            return False
        operations.discard(task)
        if not operations:
            self._operation_tasks.pop(id(session), None)
        try:
            task.result()
        except BaseException as exc:
            if self._has_write_authority(session, turn):
                recovered = False
                if (
                    self._generic_turn_recovery(turn.settings)
                    and not turn.independent_recognition
                    and isinstance(exc, STTScopedWriteFailure)
                    and exc.terminal.identity == turn.identity
                ):
                    try:
                        terminal = turn.normalizer.apply_terminal(exc.terminal)
                    except STTNormalizationError:
                        pass
                    else:
                        if not turn.terminal_ready.done():
                            turn.terminal_ready.set_result(terminal)
                        recovered = True
                if not recovered:
                    self._set_turn_failure(
                        turn,
                        f"provider_{operation}_failed",
                        exception=exc,
                        operation=operation,
                        failure_retryable=retryable_transport_failure(exc),
                    )
                turn.write_failed = True
                if not turn.independent_recognition:
                    self._retire_current_session(turn.watchdogs)
            return False
        return self._has_write_authority(session, turn)

    def _has_write_authority(
        self,
        session: STTScopedTurnSession,
        turn: _ActiveTurn,
    ) -> bool:
        return (
            not self._closed
            and not turn.terminal_emitted
            and turn.authority_generation == self._authority_generation
            and turn is self._turn
            and session is self._session
            and turn.identity.provider_epoch_id == self._provider_epoch_id
        )

    def _set_turn_failure(
        self,
        turn: _ActiveTurn,
        reason: str,
        *,
        allow_provisional: bool = False,
        failure_retryable: bool = False,
        recovery_pending: bool = False,
        exception: BaseException | None = None,
        operation: str = "turn_terminal",
        failure_diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        if turn.terminal_ready.done():
            return
        if (
            turn.pending_update is not None
            and turn.authority_generation == self._authority_generation
        ):
            update, turn.pending_update = turn.pending_update, None
            try:
                turn.normalizer.apply_update(update)
            except STTNormalizationError as exc:
                reason = exc.reason
        diagnostics = recognition_failure_diagnostics(
            exception if recovery_pending else failure_diagnostics or exception,
            provider=turn.settings.provider_id,
            channel=self.channel,
            operation=operation,
            reason=reason,
            identity=turn.identity,
        )
        if recovery_pending and failure_diagnostics is not None:
            diagnostics = replace(
                diagnostics,
                category=failure_diagnostics.category,
                status_code=failure_diagnostics.status_code,
                cause_id=failure_diagnostics.diagnostic_id,
                retry_after_ms=max(
                    0,
                    int(((self._connection_retry_at_s or 0.0) - self.monotonic_clock()) * 1000),
                ),
            )
        if turn.independent_recognition:
            turn.terminal_ready.set_result(
                STTProviderInputTerminal(
                    turn.identity,
                    "failed",
                    self.channel,
                    reason,
                    "retire",
                    failure_diagnostics=diagnostics,
                    independent_recognition=True,
                )
            )
            return
        try:
            terminal = turn.normalizer.failure_terminal(
                reason=reason,
                allow_provisional=allow_provisional,
                failure_retryable=failure_retryable and self._generic_turn_recovery(turn.settings),
            )
        except STTNormalizationError:
            terminal = STTProviderTurnTerminal(
                identity=turn.identity,
                outcome="failed",
                text_authority="none",
                failure_reason=reason,
                epoch_disposition="retire",
                failure_retryable=failure_retryable and self._generic_turn_recovery(turn.settings),
            )
        terminal = replace(
            terminal,
            failure_resource_id=getattr(exception, "failure_resource_id", None),
        )
        if reason in {"provider_session_lifetime_exceeded", "provider_idle_timeout"}:
            terminal = replace(terminal, channel_availability=STTChannelAvailability.CONTINUE)
        self._account_resource_failure(turn, terminal)
        turn.terminal_ready.set_result(
            replace(
                terminal,
                channel_availability=(
                    STTChannelAvailability.RECOVERING
                    if recovery_pending
                    else terminal.channel_availability
                ),
                failure_diagnostics=diagnostics,
            )
        )

    async def _accept_speaker_evidence(self, event: STTFinalSpeakerEvidence, epoch_id: str) -> None:
        if (
            self.channel != "peer"
            or epoch_id != self._provider_epoch_id
            or event.provider_epoch_id != epoch_id
            or self._session_retirement_requested
            or (event.is_current is not None and not event.is_current())
        ):
            return
        revisions = tuple(
            item
            for item in event.revisions
            if item.identity.provider_epoch_id == epoch_id
            and self._speaker_commits.get(item.identity)
            == (item.native_segment, "".join(run.text for run in item.final_speaker_runs))
            and all(
                run.session_scope == item.native_segment.provider_session_id
                and run.source == "elevenlabs_scribe"
                for run in item.final_speaker_runs
            )
        )
        merge = event.speaker_merge
        if merge is not None and not any(
            identity.provider_epoch_id == epoch_id
            and segment.provider_session_id == merge.provider_session_id
            for identity, (segment, _text) in self._speaker_commits.items()
        ):
            merge = None
        if not revisions and merge is None:
            return
        generation = self._delivery_generation
        upstream = event.is_current
        await self._emit(
            replace(
                event,
                revisions=revisions,
                speaker_merge=merge,
                is_current=lambda: (
                    generation == self._delivery_generation
                    and epoch_id == self._provider_epoch_id
                    and not self._session_retirement_requested
                    and not self._closed
                    and (upstream is None or upstream())
                ),
            )
        )

    async def _drain_completed_turns(self) -> None:
        async with self._terminal_drain_lock:
            while self._turn_order:
                identity = self._turn_order[0]
                turn = self._turns.get(identity)
                if turn is None:
                    self._turn_order.popleft()
                    continue
                update, turn.pending_update = turn.pending_update, None
                if update is not None and turn.authority_generation == self._authority_generation:
                    try:
                        normalized = turn.normalizer.apply_update(update)
                    except STTNormalizationError as exc:
                        self._set_turn_failure(turn, exc.reason)
                    else:
                        if normalized is not None:
                            await self._emit(normalized)
                if not turn.local_sealed or not turn.terminal_ready.done():
                    break
                self._turn_order.popleft()
                terminal = turn.terminal_ready.result()
                if (
                    turn.settings.provider_id == "qwen_audio"
                    and isinstance(terminal, STTProviderTurnTerminal)
                    and turn.normalizer.terminal is None
                ):
                    try:
                        terminal = turn.normalizer.apply_terminal(terminal)
                    except STTNormalizationError as exc:
                        terminal = STTProviderTurnTerminal(
                            identity=turn.identity,
                            outcome="failed",
                            failure_reason=exc.reason,
                            epoch_disposition="retire",
                        )
                await self._finish_turn(turn, terminal)

    async def _finish_turn(
        self,
        turn: _ActiveTurn,
        terminal: STTProviderTurnTerminal | STTProviderInputTerminal,
    ) -> None:
        if self._turns.get(turn.identity) is not turn or turn.terminal_emitted:
            return
        if not turn.local_sealed:
            return
        if turn.independent_recognition and isinstance(terminal, STTProviderInputTerminal):
            terminal = replace(terminal, independent_recognition=True)
        if turn.independent_recognition and isinstance(terminal, STTProviderTurnTerminal):
            terminal = STTProviderInputTerminal(
                terminal.identity,
                (
                    terminal.outcome
                    if terminal.outcome in {"failed", "expired", "cancelled"}
                    else "failed"
                ),
                self.channel,
                terminal.failure_reason,
                terminal.epoch_disposition,
                terminal.channel_availability,
                terminal.failure_diagnostics,
                independent_recognition=True,
            )
        turn.terminal_emitted = True
        key = (turn.identity.provider_epoch_id, turn.identity.provider_turn_id)
        if turn.retention_budget is not None:
            for allocation in turn.retention_allocations:
                turn.retention_budget.release(allocation)
            turn.retention_allocations.clear()
        should_emit = key not in self._terminal_turn_ids
        if should_emit:
            self._terminal_turn_ids.add(key)
            self._terminal_turn_order.append(key)
            while len(self._terminal_turn_order) > 4096:
                expired_key = self._terminal_turn_order.popleft()
                self._terminal_turn_ids.discard(expired_key)
                self._failed_terminal_turn_ids.discard(expired_key)
        turn.retained_samples = 0
        turn.retained_bytes = 0
        self._turns.pop(turn.identity, None)
        if turn is self._turn:
            self._turn = None
        self._turn_resolved.set()
        if (
            turn.authority_generation != self._authority_generation
            and terminal.outcome != "cancelled"
        ):
            terminal = (
                STTProviderInputTerminal(
                    turn.identity,
                    "cancelled",
                    self.channel,
                    "cancelled",
                    "retire",
                    independent_recognition=True,
                )
                if turn.independent_recognition
                else STTProviderTurnTerminal(
                    identity=turn.identity,
                    outcome="cancelled",
                    failure_reason="cancelled",
                    epoch_disposition="retire",
                )
            )
        older_than_pending_recovery = turn.failure_version != self._failure_version or any(
            pending.terminal_ready.done()
            and pending.terminal_ready.result().channel_availability
            is STTChannelAvailability.RECOVERING
            for pending in self._turns.values()
        )
        if (
            terminal.outcome in ("final", "empty")
            and not older_than_pending_recovery
            and turn.authority_generation == self._authority_generation
            and not self._terminal_failure_notified
        ):
            if self._episode_cause is not None:
                recovered = recognition_failure_diagnostics(
                    None,
                    provider=turn.settings.provider_id,
                    channel=self.channel,
                    operation="recovery",
                    reason="recovered",
                    identity=turn.identity,
                )
                emit_failure(
                    logger,
                    replace(
                        recovered, code="stt.recovered", cause_id=self._episode_cause.diagnostic_id
                    ),
                    severity="info",
                    disposition="recovered",
                    stage="recovery",
                )
                self._episode_cause = None
            self._episode_failures = 0
            self._recovery_backoff_pending = False
            self._terminal_failure_notified = False
            self._connection_retry_at_s = None
        elif (
            terminal.outcome not in ("final", "empty", "submitted", "cancelled")
            and not turn.independent_recognition
            and not (
                terminal.channel_availability is STTChannelAvailability.RECOVERING
                and self._connection_retry_at_s is not None
            )
        ):
            if (
                self._utterance_final_timeout(turn.settings, terminal)
                and terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
                and turn.authority_generation == self._authority_generation
                and not self._closed
                and not self._terminal_failure_notified
            ):
                terminal = replace(
                    terminal,
                    epoch_disposition="retire",
                    channel_availability=STTChannelAvailability.RECOVERING,
                )
            elif (
                self._generic_turn_recovery(turn.settings)
                and terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
                and terminal.outcome in ("failed", "degraded", "expired")
            ):
                self._account_resource_failure(turn, terminal)
                if not getattr(terminal, "failure_retryable", False):
                    self._episode_failures = turn.watchdogs.connect_attempts
                recovering = (
                    self._episode_failures < turn.watchdogs.connect_attempts
                    and turn.authority_generation == self._authority_generation
                    and not self._closed
                    and not self._terminal_failure_notified
                )
                terminal = replace(
                    terminal,
                    channel_availability=(
                        STTChannelAvailability.RECOVERING
                        if recovering
                        else STTChannelAvailability.UNAVAILABLE
                    ),
                )
                self._recovery_backoff_pending = recovering
            elif not turn.readiness_failure_counted and not self._generic_turn_recovery(
                turn.settings
            ):
                self._episode_failures += 1
        if (
            isinstance(terminal, STTProviderTurnTerminal)
            and terminal.outcome in {"failed", "degraded", "expired"}
            and terminal.channel_availability is STTChannelAvailability.RECOVERING
            and turn.admitted_rolling_frontier
        ):
            self._remember_rolling_failed_audio(turn.identity, turn.admitted_rolling_frontier)
        if should_emit and terminal.outcome in ("failed", "degraded"):
            self._failed_terminal_turn_ids.add(key)
        if (
            terminal.epoch_disposition == "retire"
            or terminal.outcome in ("failed", "expired", "cancelled")
            or self._ended_provider_epoch_id == turn.identity.provider_epoch_id
        ):
            self._session_retirement_requested = True
        if (
            turn.independent_recognition
            and terminal.outcome == "submitted"
            and self._stream_recovery is not None
            and turn.identity.provider_epoch_id == self._provider_epoch_id
            and self._session_opened_at_s is not None
            and self._session_max_age_s is not None
        ):
            self._note_stream_fence(self._stream_recovery, turn.watchdogs.drain_timeout_s)
        elif self._session_near_ceiling():
            self._session_retirement_requested = True
        if (
            turn.independent_recognition
            and self._session_retirement_requested
            and turn.authority_generation == self._authority_generation
            and terminal.outcome != "cancelled"
            and turn.identity.provider_epoch_id == self._provider_epoch_id
        ):
            self._retire_current_session(
                turn.watchdogs,
                reason=terminal.failure_reason or "provider_session_lifetime_exceeded",
                resume_stream=True,
                failed=(
                    terminal.outcome in {"failed", "expired"}
                    and terminal.failure_reason
                    not in {
                        "gemini_go_away",
                        "provider_session_lifetime_exceeded",
                        "provider_idle_timeout",
                    }
                ),
            )
        if (
            turn.independent_recognition
            and terminal.outcome == "failed"
            and self._stream_recovery is not None
            and self._stream_recovery.pending
        ):
            terminal = replace(terminal, channel_availability=STTChannelAvailability.RECOVERING)
        if should_emit:
            if terminal.outcome in {"failed", "degraded", "expired"} or (
                terminal.outcome == "cancelled"
                and terminal.failure_reason not in {"cancelled", "closed", "stopped", "toggle_off"}
            ):
                diagnostics = recognition_failure_diagnostics(
                    terminal.failure_diagnostics,
                    provider=turn.settings.provider_id,
                    channel=self.channel,
                    operation=(
                        terminal.failure_diagnostics.operation
                        if terminal.failure_diagnostics is not None
                        else "turn_terminal"
                    ),
                    reason=terminal.failure_reason or terminal.outcome,
                    identity=turn.identity,
                )
                first_cause = self._episode_cause
                self._retain_episode_cause(diagnostics)
                diagnostics = replace(
                    diagnostics,
                    cause_id=(
                        first_cause.diagnostic_id
                        if first_cause is not None
                        and first_cause.diagnostic_id != diagnostics.diagnostic_id
                        else diagnostics.cause_id
                    ),
                    fields={
                        **diagnostics.fields,
                        "outcome": terminal.outcome,
                        "recovery_pending": (
                            terminal.channel_availability is STTChannelAvailability.RECOVERING
                        ),
                        "channel_availability": terminal.channel_availability.value,
                        "attempts": self._episode_failures,
                    },
                )
                terminal = replace(terminal, failure_diagnostics=diagnostics)
                emit_failure(
                    logger,
                    diagnostics,
                    severity=(
                        "info"
                        if terminal.failure_reason == "stream_input_ownership_changed"
                        else (
                            "warning"
                            if terminal.channel_availability is STTChannelAvailability.RECOVERING
                            or terminal.outcome == "cancelled"
                            else "error"
                        )
                    ),
                    disposition=(
                        "superseded"
                        if terminal.failure_reason == "stream_input_ownership_changed"
                        else (
                            "cancelled"
                            if terminal.outcome == "cancelled"
                            else "degraded" if terminal.outcome == "degraded" else "failed"
                        )
                    ),
                    stage=diagnostics.operation,
                )
            started_at = turn.final_wait_started_at_s
            _log_recognition_terminal(
                turn.identity,
                self.channel,
                turn.settings.provider_id,
                terminal,
                turn.successful_payloads,
                turn.successful_samples,
                turn.successful_bytes,
                turn.successful_content_bytes,
                turn.successful_context_bytes,
                (
                    max(0, int((self.monotonic_clock() - started_at) * 1000))
                    if started_at is not None
                    else None
                ),
                int(turn.watchdogs.final_timeout_s * 1000),
                (
                    self._seal_recognition_units(turn.seal_reason)
                    if terminal.outcome == "submitted"
                    and turn.seal_reason is not None
                    and turn.identity.provider_epoch_id == self._provider_epoch_id
                    else self._local_decode_suffix(terminal)
                ),
            )
            if (
                self.channel == "peer"
                and isinstance(terminal, STTProviderTurnTerminal)
                and terminal.outcome == "final"
                and terminal.text_authority == "authoritative"
                and terminal.native_segment is not None
                and terminal.identity.provider_epoch_id == self._provider_epoch_id
                and (terminal.is_current is None or terminal.is_current())
            ):
                self._speaker_commits[terminal.identity] = (terminal.native_segment, terminal.text)
                if len(self._speaker_commits) > 32:
                    self._speaker_commits.popitem(last=False)
            await self._emit(terminal)
            if (
                terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
                and terminal.outcome in ("failed", "degraded", "expired")
                and turn.authority_generation == self._authority_generation
            ):
                self._notify_terminal_failure(terminal.failure_diagnostics)
        if self._session_retirement_requested and not self._turns:
            self._retire_current_session(turn.watchdogs)
        self._schedule_lifetime_check()

    @staticmethod
    def _generic_turn_recovery(settings: AudioSegmentSettingsSnapshot | str) -> bool:
        provider_id = settings if isinstance(settings, str) else settings.provider_id
        return provider_id in {
            "soniox",
            "deepgram",
            "elevenlabs_scribe",
            "custom",
            "custom_offline",
            "custom_realtime",
            "rolling_free",
            "local_cpu_auto",
            "local_cohere_nano",
            "local_gigaam",
            "local_fun_asr_nano",
            "local_kanaria_ja",
            "local_qwen_gpu",
            "local_cohere_gpu",
        }

    @staticmethod
    def _utterance_final_timeout(
        settings: AudioSegmentSettingsSnapshot | str,
        terminal: STTProviderTurnTerminal | STTProviderInputTerminal,
    ) -> bool:
        provider_id = settings if isinstance(settings, str) else settings.provider_id
        return (
            provider_id in _CLOUD_TURN_PROVIDERS
            and isinstance(terminal, STTProviderTurnTerminal)
            and terminal.outcome in ("failed", "degraded")
            and (terminal.failure_reason or "").partition(":")[0] in _FINAL_TIMEOUT_CAUSES
        )

    def _account_resource_failure(
        self, turn: _ActiveTurn, terminal: STTProviderTurnTerminal
    ) -> None:
        if (
            terminal.outcome not in {"failed", "degraded", "expired"}
            or terminal.channel_availability is not STTChannelAvailability.UNAVAILABLE
            or turn.independent_recognition
            or not self._generic_turn_recovery(turn.settings)
            or self._utterance_final_timeout(turn.settings, terminal)
            or turn.authority_generation != self._authority_generation
        ):
            return
        resource_id = terminal.failure_resource_id or turn.identity.provider_epoch_id
        if resource_id in self._counted_resource_failures:
            return
        self._failure_version += 1
        self._counted_resource_failures[resource_id] = self._failure_version
        while len(self._counted_resource_failures) > 4096:
            self._counted_resource_failures.popitem(last=False)
        if not turn.readiness_failure_counted:
            self._episode_failures += 1

    def _can_start_turn(self, settings: AudioSegmentSettingsSnapshot) -> bool:
        if self._turn is not None:
            self._turn_resolved.clear()
            return False
        if not self._turns:
            return True
        if self._session_near_ceiling(include_guard=self._recognition_stream is None):
            self._session_retirement_requested = True
        session = self._session
        allowed = (
            session is not None
            and self._session_allows_sealed_turn_overlap(session)
            and len(self._turns) < getattr(session, "max_inflight_turns", float("inf"))
            and not self._session_retirement_requested
            and self._ended_provider_epoch_id != self._provider_epoch_id
            and self._session_scope == self._settings_scope(settings)
        )
        if not allowed:
            self._turn_resolved.clear()
        return allowed

    def _session_near_ceiling(self, *, include_guard: bool = True) -> bool:
        opened_at = self._session_opened_at_s
        ceiling = self._session_max_age_s
        watchdogs = self._session_watchdogs
        if opened_at is None or ceiling is None or watchdogs is None:
            return False
        if not include_guard:
            return self.monotonic_clock() >= opened_at + ceiling
        turn_budget = watchdogs.final_timeout_s
        if self._recognition_stream is not None:
            turn_budget = max(turn_budget, watchdogs.stream_turn_limit_s)
        guard = min(
            ceiling / 2,
            watchdogs.write_timeout_s + turn_budget + watchdogs.drain_timeout_s,
        )
        return self.monotonic_clock() >= opened_at + ceiling - guard

    @staticmethod
    def _session_allows_sealed_turn_overlap(session: STTScopedTurnSession) -> bool:
        return bool(getattr(session, "allows_sealed_turn_overlap", False))

    def _matching_turn(self, owned: OwnedVadEvent) -> _ActiveTurn | None:
        turn = self._turn
        if turn is None or turn.identity.segment != owned.segment.identity:
            return None
        if turn.settings != owned.segment.settings:
            raise RuntimeError("owned segment settings changed during provider turn")
        return turn

    def _retire_current_session(
        self,
        watchdogs: STTRecognitionWatchdogs | None = None,
        *,
        reason: str = "retired",
        resume_stream: bool = False,
        require_speech: bool = False,
        failed: bool = False,
    ) -> None:
        self._cancel_lifetime_check()
        self._pending_self_onset = False
        self._estimated_speech_scope = None
        self._estimated_last_speech_at = None
        session = self._session
        if session is None:
            return
        consumer = self._session_consumer
        if watchdogs is None:
            watchdogs = self._session_watchdogs
        if watchdogs is None:
            pending_turn = next(iter(self._turns.values()), None)
            watchdogs = (
                pending_turn.watchdogs if pending_turn is not None else STTRecognitionWatchdogs()
            )
        epoch_id = self._provider_epoch_id
        if (source := self._self_source()) is not None:
            source.session_retired(epoch_id)
        self._source_ref = None
        recovery = self._stream_recovery
        if (
            resume_stream
            and recovery is not None
            and recovery.stream.provider_epoch_id == epoch_id
            and recovery.authority_generation == self._authority_generation
        ):
            recovery.pending = True
            recovery.require_speech = require_speech
            recovery.allow_rolling_turn_fallback = (
                recovery.settings.provider_id == "rolling_free"
                and (
                    failed
                    or reason
                    in {
                        "gemini_preview_stalled",
                        "provider_session_lifetime_exceeded",
                        "sharing_scope_changed",
                    }
                )
            )
            if failed and recovery.allow_rolling_turn_fallback:
                recovery.require_speech = True
            recovery.resume_pre_roll = (
                reason in {"provider_idle_timeout", "gemini_preview_stalled"}
                and require_speech
                and not failed
            )
            if failed:
                self._episode_failures += 1
                self._recovery_backoff_pending = True
            if self._episode_failures >= watchdogs.connect_attempts:
                recovery = None
        else:
            recovery = None
        self._stream_recovery = recovery
        with contextlib.suppress(Exception):
            logger.info(
                "[Recognition] session_retired channel=%s provider=%s epoch=%s cause=%s recovery=%s",
                self.channel,
                self._session_scope[0] if self._session_scope is not None else "none",
                epoch_id or "none",
                recognition_cause(reason),
                (
                    "speech"
                    if recovery is not None and recovery.require_speech
                    else ("next_frame" if recovery is not None else "none")
                ),
            )
        if epoch_id is not None:
            self._retiring_provider_epoch_ids.add(epoch_id)
        self._session = None
        self._session_initial_readiness_pending = False
        self._recognition_stream = None
        self._last_receipt_sequence = 0
        self._unit_state = _RecognitionUnitState()
        self._session_consumer = None
        self._session_opened_at_s = None
        self._session_scope = None
        self._session_watchdogs = None
        self._session_max_age_s = None
        self._provider_epoch_id = None
        if self._self_reader is None or self._self_reader.session is not session:
            self._schedule_session_cleanup(session, consumer, watchdogs, epoch_id)
        if (
            resume_stream
            and recovery is None
            and self._episode_failures >= watchdogs.connect_attempts
        ):
            self._notify_terminal_failure(
                self._episode_cause
                or self._failure_diagnostics(None, "provider_recovery_exhausted", "receive")
            )

    def _schedule_session_cleanup(
        self,
        session: STTScopedTurnSession,
        consumer: asyncio.Task[None] | None,
        watchdogs: STTRecognitionWatchdogs,
        epoch_id: str | None,
    ) -> None:
        task = asyncio.create_task(
            self._cleanup_session(
                session,
                None if consumer is asyncio.current_task() else consumer,
                watchdogs,
                retiring_epoch_id=epoch_id,
            ),
            name="scoped-stt-cleanup",
        )
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_done)

    def _idle_deadline(self, watchdogs: STTRecognitionWatchdogs) -> float:
        anchor = max(self._idle_anchor_s, self._last_source_speech_at_s or 0.0)
        return anchor + watchdogs.idle_timeout_s

    def _idle_expired(self, watchdogs: STTRecognitionWatchdogs) -> bool:
        return (
            self.session_lifetime_enabled
            and not self._source_speech_active
            and not self._source_work_pending
            and not self._turns
            and self.monotonic_clock() >= self._idle_deadline(watchdogs)
        )

    def _schedule_lifetime_check(self) -> None:
        opened_at = self._session_opened_at_s
        watchdogs = self._session_watchdogs
        if self._closed or self._session is None or opened_at is None or watchdogs is None:
            return
        now = self.monotonic_clock()
        cap_due_at = (
            opened_at + self._session_max_age_s if self._session_max_age_s is not None else None
        )
        idle_due_at = (
            self._idle_deadline(watchdogs)
            if self.session_lifetime_enabled and not self._source_speech_active
            else None
        )
        if idle_due_at is not None and now >= idle_due_at:
            if self._source_work_pending or self._turns:
                idle_due_at = None
        deadline = cap_due_at
        if idle_due_at is not None and (deadline is None or idle_due_at < deadline):
            deadline = idle_due_at
        task = self._lifetime_task
        if (
            task is not None
            and self._lifetime_deadline_s == deadline
            and not task.done()
            and task is not asyncio.current_task()
        ):
            return
        self._cancel_lifetime_check()
        if deadline is None:
            return
        self._lifetime_deadline_s = deadline
        self._lifetime_task = asyncio.create_task(
            self._run_lifetime_check(deadline),
            name="scoped-stt-session-lifetime",
        )

    async def _end_current_session(
        self,
        *,
        reason: str = "provider_session_lifetime_exceeded",
        resume_stream: bool = True,
        require_speech: bool = False,
        failed: bool = False,
        failure_diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        session = self._session
        if session is None:
            return
        if failed:
            failure_diagnostics = self._failure_diagnostics(failure_diagnostics, reason, "receive")
            self._retain_episode_cause(failure_diagnostics)
            emit_failure(
                logger,
                failure_diagnostics,
                severity="warning",
                disposition="degraded",
                stage="receive",
            )
        turns = tuple(
            turn
            for turn in self._turns.values()
            if turn.identity.provider_epoch_id == self._provider_epoch_id
        )
        self._session_retirement_requested = True
        for turn in turns:
            if not turn.local_sealed and turn.terminal_ready.done():
                turn.terminal_ready = asyncio.get_running_loop().create_future()
                turn.terminal_ready.set_result(
                    STTProviderTurnTerminal(
                        identity=turn.identity,
                        outcome="failed",
                        text_authority="none",
                        failure_reason=reason,
                        epoch_disposition="retire",
                        failure_retryable=self._generic_turn_recovery(turn.settings),
                        failure_diagnostics=failure_diagnostics,
                    )
                )
            else:
                self._set_turn_failure(
                    turn, reason, failure_retryable=True, failure_diagnostics=failure_diagnostics
                )
            turn.write_failed = True
        for task in self._operation_tasks.get(id(session), ()):
            task.cancel()
        self._retire_current_session(
            reason=reason,
            resume_stream=resume_stream,
            require_speech=require_speech,
            failed=failed,
        )
        for turn in turns:
            await self._finish_failed_turn_immediately(turn)

    async def _run_lifetime_check(self, deadline_s: float) -> None:
        try:
            await self.sleep(max(0.0, deadline_s - self.monotonic_clock()))
            async with self._input_lock:
                if self._closed or self._session is None:
                    return
                watchdogs = self._session_watchdogs
                opened_at = self._session_opened_at_s
                if watchdogs is None or opened_at is None:
                    return
                now = self.monotonic_clock()
                if (
                    self._session_max_age_s is not None
                    and now >= opened_at + self._session_max_age_s
                ):
                    await self._end_current_session()
                    return
                if self._idle_expired(watchdogs):
                    self._retire_current_session(
                        watchdogs,
                        reason="provider_idle_timeout",
                        resume_stream=True,
                        require_speech=True,
                    )
                    return
                self._schedule_lifetime_check()
        except asyncio.CancelledError:
            return
        finally:
            if self._lifetime_task is asyncio.current_task():
                self._lifetime_task = None
                self._lifetime_deadline_s = None

    def _revoke_soniox_admission(self) -> None:
        self._event_buffer.wake_admission()
        if self._session_scope is None or self._session_scope[0] != "soniox":
            return
        self._event_buffer.discard_updates()
        revoke = getattr(self._session, "revoke_event_admission", None)
        if revoke is not None:
            revoke()

    def _cancel_lifetime_check(self) -> None:
        task = self._lifetime_task
        self._lifetime_task = None
        self._lifetime_deadline_s = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def _emit(self, event: STTProviderTurnEvent) -> None:
        if isinstance(event, STTProviderEpochEnded):
            recovering = not self._terminal_failure_notified and (
                self._recovery_backoff_pending
                or (self._stream_recovery is not None and self._stream_recovery.pending)
                or self._connection_retry_at_s is not None
            )
            event = replace(
                event,
                channel_availability=(
                    STTChannelAvailability.RECOVERING
                    if recovering
                    else (
                        STTChannelAvailability.CONTINUE
                        if event.orderly
                        else STTChannelAvailability.UNAVAILABLE
                    )
                ),
            )
        if isinstance(event, STTProviderTurnUpdate | STTProviderTurnTerminal) and not (
            isinstance(event, STTProviderTurnTerminal) and event.outcome == "cancelled"
        ):
            generation = self._delivery_generation
            event = replace(event, is_current=lambda: generation == self._delivery_generation)
        sink = self.event_sink
        if sink is None and isinstance(event, STTProviderInputTerminal):
            sink = self._deferred_event_sink
        if sink is not None:
            try:
                result = sink(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                self._record_delivery_failure(exc, getattr(event, "identity", None))
                raise
            return
        soniox = (
            isinstance(event, STTProviderTurnUpdate | STTProviderTurnTerminal)
            and bool(event.identity.settings_scope)
            and event.identity.settings_scope[0] == "soniox"
        )
        if soniox and not (
            isinstance(event, STTProviderTurnTerminal) and event.outcome == "cancelled"
        ):
            if self._event_delivery_failed:
                raise RuntimeError("provider_event_delivery_failed")
            admitted = await self._event_buffer.wait_for_capacity(
                event,
                is_current=lambda: (
                    not self._event_delivery_failed
                    and (event.is_current is None or event.is_current())
                ),
            )
            if not admitted:
                event = scoped_event_for_delivery(event)
                if event is None:
                    return
        self._event_drained.clear()
        accepted = self._event_buffer.put(event, preserve_observations=soniox)
        if not accepted and isinstance(
            event,
            STTRecognitionUnitTerminal | STTProviderInputTerminal | STTRecognitionPreviewDeadline,
        ):
            if isinstance(event, STTRecognitionUnitTerminal):
                epoch_id = event.unit.identity.stream.provider_epoch_id
            elif isinstance(event, STTRecognitionPreviewDeadline):
                epoch_id = event.stream.provider_epoch_id
            else:
                epoch_id = event.identity.provider_epoch_id
            if epoch_id == self._provider_epoch_id:
                for turn in self._turns.values():
                    if turn.identity.provider_epoch_id == epoch_id:
                        self._set_turn_failure(turn, "provider_event_buffer_overflow")
                        turn.write_failed = True
                self._retire_current_session()

    async def _dispatch_events(self) -> None:
        async for event in self._event_buffer.events():
            sink = self._deferred_event_sink
            if sink is None:
                raise RuntimeError("scoped STT event sink is not bound")
            self._event_dispatching = True
            try:
                event = scoped_event_for_delivery(event)
                if event is None:
                    continue
                result = sink(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                diagnostics = recognition_failure_diagnostics(
                    exc,
                    provider=str(self._session_scope[0]) if self._session_scope else "stt",
                    channel=self.channel,
                    operation="event_loop",
                    reason="provider_event_delivery_failed",
                    identity=(
                        event.identity
                        if isinstance(
                            event,
                            STTProviderTurnTerminal
                            | STTProviderTurnUpdate
                            | STTProviderInputTerminal,
                        )
                        else None
                    ),
                )
                emit_failure(logger, diagnostics, stage="event_loop")
                failed_soniox = (
                    isinstance(event, STTProviderTurnUpdate | STTProviderTurnTerminal)
                    and bool(event.identity.settings_scope)
                    and event.identity.settings_scope[0] == "soniox"
                )
                soniox_session = (
                    self._session_scope is not None and self._session_scope[0] == "soniox"
                )
                if not (failed_soniox or soniox_session or self._event_provider(event) == "soniox"):
                    continue
                self._event_delivery_failed = True
                self._event_buffer.wake_admission()
                if failed_soniox:
                    self._event_buffer.discard_updates(epoch_id=event.identity.provider_epoch_id)
                if soniox_session or (failed_soniox and self._session_scope is None):
                    self._revoke_soniox_admission()
                    await self.abort(
                        reason="provider_event_delivery_failed", failure_diagnostics=diagnostics
                    )
                raise
            finally:
                self._event_dispatching = False
                if self._event_buffer.depth == 0:
                    self._event_drained.set()

    async def _await_event_drain(self, timeout: float) -> None:
        if self.event_sink is not None:
            return
        try:
            await asyncio.wait_for(self._event_drained.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._record_cleanup_failure(exc, "provider_event_drain_timeout")
            return

    async def _cleanup_session(
        self,
        session: STTScopedTurnSession,
        consumer: asyncio.Task[None] | None,
        watchdogs: STTRecognitionWatchdogs,
        *,
        retiring_epoch_id: str | None = None,
    ) -> None:
        operations = tuple(self._operation_tasks.pop(id(session), ()))
        if operations:
            if isinstance(session, STTWriteInterruptibleSession) and any(
                not operation.done() for operation in operations
            ):
                session.interrupt_pending_writes()
            await asyncio.gather(*operations, return_exceptions=True)
        await self._bounded_cleanup_call(session.stop(), watchdogs.drain_timeout_s)
        if retiring_epoch_id is not None:
            drained = await self._await_retiring_epoch_terminals(
                retiring_epoch_id,
                watchdogs.drain_timeout_s,
            )
            if not drained:
                for turn in tuple(self._turns.values()):
                    if turn.identity.provider_epoch_id == retiring_epoch_id:
                        self._set_turn_failure(turn, "provider_retirement_drain_timeout")
                await self._drain_completed_turns()
        closed = await self._bounded_cleanup_call(session.close(), watchdogs.drain_timeout_s)
        if closed and self._quarantined_session is session:
            self._quarantined_session = None
        elif not closed:
            self._quarantined_session = session
        if consumer is not None and not consumer.done():
            consumer.cancel()
        if consumer is not None:
            await asyncio.gather(consumer, return_exceptions=True)
        if retiring_epoch_id is not None:
            self._retiring_provider_epoch_ids.discard(retiring_epoch_id)

    async def _await_retiring_epoch_terminals(
        self,
        epoch_id: str,
        timeout: float,
    ) -> bool:
        pending = {
            turn.terminal_ready
            for turn in self._turns.values()
            if turn.identity.provider_epoch_id == epoch_id and not turn.terminal_ready.done()
        }
        if not pending:
            return True
        _done, unresolved = await asyncio.wait(pending, timeout=timeout)
        return not unresolved

    async def _reclaim_quarantined_session(self, timeout: float) -> bool:
        session = self._quarantined_session
        if session is None:
            return True
        if any(not task.done() for task in self._cleanup_tasks):
            return False
        if not await self._bounded_cleanup_call(session.close(), timeout):
            return False
        if self._quarantined_session is session:
            self._quarantined_session = None
        return True

    async def _bounded_cleanup_call(self, awaitable: Awaitable[None], timeout: float) -> bool:
        task = asyncio.create_task(awaitable)
        done, _pending = await asyncio.wait({task}, timeout=timeout)
        if task in done:
            try:
                task.result()
            except asyncio.CancelledError:
                return False
            except Exception as exc:
                self._record_cleanup_failure(exc, "provider_cleanup_failed")
                return False
            return True
        self._record_cleanup_failure(TimeoutError(), "provider_cleanup_timeout")
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return not task.cancelled() and task.exception() is None

    def _schedule_late_factory_reclaim(
        self,
        task: asyncio.Task[STTScopedTurnSession],
        watchdogs: STTRecognitionWatchdogs,
    ) -> None:
        async def reclaim() -> None:
            try:
                session = await task
            except asyncio.CancelledError:
                return
            except Exception as exc:
                secondary = self._failure_diagnostics(exc, "provider_begin_failed", "readiness")
                secondary = replace(
                    secondary,
                    cause_id=self._episode_cause.diagnostic_id if self._episode_cause else None,
                    causes=(
                        *secondary.causes,
                        *((self._episode_cause,) if self._episode_cause else ()),
                    ),
                )
                self.secondary_diagnostics = (*self.secondary_diagnostics, secondary)[
                    -DIAGNOSTIC_CAUSE_MAX_COUNT:
                ]
                emit_failure(
                    logger, secondary, severity="warning", disposition="degraded", stage="readiness"
                )
                return
            finally:
                self._factory_tasks.discard(task)
            await self._cleanup_session(session, None, watchdogs)

        reclaim_task = asyncio.create_task(reclaim(), name="scoped-stt-late-open-reclaim")
        self._cleanup_tasks.add(reclaim_task)
        self._factory_tasks.discard(task)
        reclaim_task.add_done_callback(self._cleanup_done)

    async def _close_backend_after_cleanup(self) -> None:
        pending = tuple(self._cleanup_tasks) + tuple(self._factory_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        close_backend = self.backend_close
        if close_backend is None:
            return
        close_result = close_backend()
        if inspect.isawaitable(close_result):
            await close_result

    def _backend_close_done(self, task: asyncio.Task[None]) -> None:
        if self._backend_close_task is task and not task.cancelled() and task.exception() is None:
            self._backend_closed = True
            self._backend_close_task = None
        self._observe_cleanup_task(task)

    async def _await_cleanup_debt(self, timeout: float) -> None:
        pending = {
            *self._cleanup_tasks,
            *self._factory_tasks,
        }
        pending = {task for task in pending if not task.done()}
        if not pending:
            return
        done, _pending = await asyncio.wait(pending, timeout=timeout)
        for task in done:
            self._consume_task_result(task)

    def _cleanup_done(self, task: asyncio.Task[None]) -> None:
        self._cleanup_tasks.discard(task)
        self._observe_cleanup_task(task)

    def _record_cleanup_failure(self, exception: BaseException, reason: str) -> None:
        diagnostics = self._failure_diagnostics(exception, reason, "cleanup")
        emit_failure(
            logger,
            replace(
                diagnostics,
                cause_id=self._episode_cause.diagnostic_id if self._episode_cause else None,
                fields={**diagnostics.fields, "cleanup_confirmed": False},
                causes=(
                    *diagnostics.causes,
                    *((self._episode_cause,) if self._episode_cause else ()),
                ),
            ),
            severity="warning",
            disposition="degraded",
            stage="cleanup",
        )

    def _observe_cleanup_task(self, task: asyncio.Future[object]) -> None:
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            self._record_cleanup_failure(exception, "provider_cleanup_failed")

    def _failure_diagnostics(
        self,
        exception: BaseException | ErrorDiagnostics | None,
        reason: str,
        operation: str,
    ) -> ErrorDiagnostics:
        provider = str(self._session_scope[0]) if self._session_scope else "stt"
        diagnostics = recognition_failure_diagnostics(
            exception, provider=provider, channel=self.channel, operation=operation, reason=reason
        )
        stream = self._recognition_stream or (
            self._stream_recovery.stream if self._stream_recovery is not None else None
        )
        return replace(
            diagnostics,
            generation=(
                stream.activation_generation if stream is not None else diagnostics.generation
            ),
            fields={
                **diagnostics.fields,
                **(
                    {"provider_epoch_id": self._provider_epoch_id}
                    if self._provider_epoch_id
                    else {}
                ),
                **({"capture_epoch": stream.capture_epoch} if stream is not None else {}),
            },
        )

    def _retain_episode_cause(self, diagnostics: ErrorDiagnostics) -> None:
        first = self._episode_cause
        if first is None:
            self._episode_cause = diagnostics
            return
        if diagnostics.diagnostic_id == first.diagnostic_id or any(
            cause.diagnostic_id == diagnostics.diagnostic_id for cause in first.causes
        ):
            return
        self._episode_cause = replace(
            first,
            causes=(*first.causes, diagnostics)[:DIAGNOSTIC_CAUSE_MAX_COUNT],
            causes_truncated=first.causes_truncated
            or len(first.causes) >= DIAGNOSTIC_CAUSE_MAX_COUNT,
        )

    def _notify_terminal_failure(self, failure: Exception | ErrorDiagnostics | None) -> None:
        if self._terminal_failure_notified:
            return
        diagnostics = (
            failure
            if isinstance(failure, ErrorDiagnostics)
            else self._failure_diagnostics(failure, "provider_recovery_exhausted", "readiness")
        )
        first_cause = self._episode_cause or diagnostics
        self._episode_cause = first_cause
        first_cause = replace(
            first_cause,
            fields={
                **first_cause.fields,
                "channel_availability": STTChannelAvailability.UNAVAILABLE.value,
                "recovery_pending": False,
            },
        )
        emit_failure(logger, diagnostics, stage=diagnostics.operation)
        exhausted = self._failure_diagnostics(None, "provider_recovery_exhausted", "recovery")
        emit_failure(
            logger,
            replace(
                exhausted,
                cause_id=first_cause.diagnostic_id,
                category=first_cause.category,
                status_code=first_cause.status_code,
                channel=diagnostics.channel or first_cause.channel,
                turn_id=diagnostics.turn_id,
                generation=(
                    diagnostics.generation
                    if diagnostics.generation is not None
                    else first_cause.generation
                ),
                operation_id=diagnostics.operation_id,
                request_id=diagnostics.request_id,
                fields={
                    **first_cause.fields,
                    **diagnostics.fields,
                    **exhausted.fields,
                    "attempts": self._episode_failures,
                    "outcome": "failed",
                    "channel_availability": STTChannelAvailability.UNAVAILABLE.value,
                    "recovery_pending": False,
                },
                causes=(
                    first_cause,
                    *(
                        (diagnostics,)
                        if diagnostics.diagnostic_id != first_cause.diagnostic_id
                        else ()
                    ),
                ),
            ),
            stage="recovery",
        )
        self._terminal_failure_notified = True
        sink = self.terminal_failure_sink
        if sink is None:
            return
        try:
            result = sink(first_cause)
        except Exception as exc:
            self._record_delivery_failure(exc)
            return
        if inspect.isawaitable(result):
            task = asyncio.create_task(result, name="scoped-stt-terminal-failure")
            self._notification_tasks.add(task)
            task.add_done_callback(self._notification_done)

    def _notification_done(self, task: asyncio.Task[None]) -> None:
        self._notification_tasks.discard(task)
        if not task.cancelled() and (exception := task.exception()) is not None:
            self._record_delivery_failure(exception)

    def _record_delivery_failure(
        self,
        exception: BaseException,
        identity: STTProviderTurnIdentity | None = None,
    ) -> None:
        diagnostics = self._failure_diagnostics(
            exception, "provider_event_delivery_failed", "event_loop"
        )
        if identity is not None:
            diagnostics = recognition_failure_diagnostics(
                diagnostics,
                provider=str(self._session_scope[0]) if self._session_scope else "stt",
                channel=self.channel,
                operation="event_loop",
                reason="provider_event_delivery_failed",
                identity=identity,
            )
        diagnostics = replace(
            diagnostics,
            cause_id=self._episode_cause.diagnostic_id if self._episode_cause else None,
            causes=(*diagnostics.causes, *((self._episode_cause,) if self._episode_cause else ())),
        )
        self.secondary_diagnostics = (*self.secondary_diagnostics, diagnostics)[
            -DIAGNOSTIC_CAUSE_MAX_COUNT:
        ]
        emit_failure(
            logger,
            replace(
                diagnostics,
                cause_id=self._episode_cause.diagnostic_id if self._episode_cause else None,
            ),
            severity="warning",
            disposition="degraded",
            stage="event_loop",
        )

    def _normalization_diagnostic(self, diagnostic: STTNormalizationDiagnostic) -> None:
        if self.diagnostic_sink is None:
            return
        try:
            result = self.diagnostic_sink(diagnostic)
        except Exception as exc:
            self._record_delivery_failure(exc)
            return
        if inspect.isawaitable(result):
            task = asyncio.create_task(result)
            self._notification_tasks.add(task)
            task.add_done_callback(self._notification_done)

    def _event_provider(self, event: object) -> object | None:
        if isinstance(event, STTRecognitionUnitTerminal):
            event = event.unit
        if isinstance(event, STTRecognitionUnit):
            scope = event.identity.stream.settings_scope
            return scope[0] if scope else None
        if isinstance(event, STTProviderEpochEnded):
            return self._epoch_providers.get(event.provider_epoch_id)
        identity = getattr(event, "identity", None)
        scope = getattr(identity, "settings_scope", ())
        if scope:
            return scope[0]
        return self._epoch_providers.get(getattr(identity, "provider_epoch_id", None))

    @staticmethod
    def _recognizer_id(session: object | None) -> str | None:
        recognizer_id = getattr(session, "recognizer_id", None)
        return recognizer_id if isinstance(recognizer_id, str) else None

    @staticmethod
    def _settings_scope(settings: AudioSegmentSettingsSnapshot) -> tuple[object, ...]:
        return settings.recognition_scope

    @staticmethod
    def _consume_task_result(task: asyncio.Future[object]) -> None:
        if task.cancelled():
            return
        try:
            task.exception()
        except asyncio.CancelledError, Exception:
            return


__all__ = [
    "STTRecognitionWatchdogs",
    "STTScopedDiagnosticSink",
    "STTScopedSessionFactory",
    "STTScopedTurnEventSink",
    "STTWatchdogResolver",
    "STTRetentionProfile",
    "STTRetentionSnapshot",
    "ScopedRecognitionEngine",
]
