from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import AsyncIterator, Literal, Protocol, TypeVar, runtime_checkable
from uuid import UUID

from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.audio.ownership import (
    AudioSegmentIdentity,
    AudioSegmentSettingsSnapshot,
    SegmentContinuation,
    SegmentTerminalOutcome,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.speech_boundary import SpeechBoundaryReason
from puripuly_heart.domain.models import FinalLanguageRun, FinalSpeakerRun
from puripuly_heart.domain.readings import ReadingContext
from puripuly_heart.domain.recognition import (
    NativeTranscriptionEvidence,
    RecognitionStreamIdentity,
    RecognitionTextOrigin,
    RecognitionUnitIdentity,
    slice_recognition_origins,
)


class PermanentSTTScopedSessionError(RuntimeError):
    __slots__ = ()


class STTChannelAvailability(str, Enum):
    CONTINUE = "continue"
    RECOVERING = "recovering"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class STTSessionProjection:
    mode: Literal["legacy", "scoped"] = "legacy"
    provider_epoch_id: str | None = None
    command: bool = False

    def __post_init__(self) -> None:
        if self.mode == "scoped":
            if not self.provider_epoch_id:
                raise ValueError("scoped STT session projection requires a provider epoch")
            return
        if self.mode != "legacy":
            raise ValueError(f"unknown STT session projection mode: {self.mode!r}")
        if self.command:
            raise ValueError("command STT requires a scoped projection")
        if self.provider_epoch_id is not None:
            raise ValueError("legacy STT session projection cannot have a provider epoch")


LEGACY_STT_SESSION_PROJECTION = STTSessionProjection()


@dataclass(frozen=True, slots=True)
class STTProviderTurnIdentity:
    segment: AudioSegmentIdentity
    provider_epoch_id: str
    provider_turn_id: str
    settings_scope: tuple[object, ...] = ()
    recognizer_id: str | None = field(default=None, compare=False)
    reading_context: ReadingContext = field(default=ReadingContext(), compare=False)


@dataclass(frozen=True, slots=True)
class STTProviderTurnRequest:
    identity: STTProviderTurnIdentity
    settings: AudioSegmentSettingsSnapshot
    channel: Literal["self", "peer"] = "peer"
    recognition_fence_clock: Callable[[], float] | None = field(
        default=None, compare=False, repr=False
    )


@dataclass(frozen=True, slots=True)
class STTNativeProvenance:
    native_event_id: str | None = None
    native_request_id: str | None = None
    native_item_id: str | None = None
    native_task_id: str | None = None
    barrier: str | None = None
    from_finalize: bool | None = None
    transcription: NativeTranscriptionEvidence | None = None


@dataclass(frozen=True, slots=True)
class STTTextContribution:
    contribution_id: str
    text_start: int
    text_end: int

    def __post_init__(self) -> None:
        if not self.contribution_id:
            raise ValueError("contribution_id must be non-empty")
        if self.text_start < 0 or self.text_end < self.text_start:
            raise ValueError("invalid contribution text range")


@dataclass(frozen=True, slots=True)
class STTProviderTurnUpdate:
    identity: STTProviderTurnIdentity
    sequence: int
    stability: Literal["provisional", "stable"]
    assembly: Literal["append", "replace"]
    text: str
    final_language_runs: tuple[FinalLanguageRun, ...] = ()
    final_speaker_runs: tuple[FinalSpeakerRun, ...] = ()
    provenance: STTNativeProvenance = STTNativeProvenance()
    contribution: STTTextContribution | None = None
    recognition_origins: tuple[RecognitionTextOrigin, ...] = ()
    is_current: Callable[[], bool] | None = field(default=None, compare=False, repr=False)
    observed_at: float | None = None
    first_nonempty_at: float | None = None
    non_retracting_empty: bool = False


@dataclass(frozen=True, slots=True)
class STTNativeSegmentRef:
    provider_session_id: str
    segment_index: int


@dataclass(frozen=True, slots=True)
class STTFinalSpeakerRevision:
    identity: STTProviderTurnIdentity
    native_segment: STTNativeSegmentRef
    final_speaker_runs: tuple[FinalSpeakerRun, ...]


@dataclass(frozen=True, slots=True)
class STTNativeSpeakerMerge:
    provider_session_id: str
    from_speaker_id: str
    to_speaker_id: str


@dataclass(frozen=True, slots=True)
class STTFinalSpeakerEvidence:
    provider_epoch_id: str
    revisions: tuple[STTFinalSpeakerRevision, ...]
    observed_at: float
    is_current: Callable[[], bool] | None = field(default=None, compare=False, repr=False)
    speaker_merge: STTNativeSpeakerMerge | None = None


@dataclass(frozen=True, slots=True)
class STTProviderTurnTerminal:
    identity: STTProviderTurnIdentity
    outcome: SegmentTerminalOutcome
    text: str = ""
    final_language_runs: tuple[FinalLanguageRun, ...] = ()
    final_speaker_runs: tuple[FinalSpeakerRun, ...] = ()
    text_authority: Literal["authoritative", "degraded", "none"] = "none"
    failure_reason: str | None = None
    epoch_disposition: Literal["reuse", "retire"] = "reuse"
    failure_retryable: bool = False
    channel_availability: STTChannelAvailability = STTChannelAvailability.UNAVAILABLE
    provenance: tuple[STTNativeProvenance, ...] = ()
    included_contributions: tuple[STTTextContribution, ...] = ()
    failure_diagnostics: ErrorDiagnostics | None = None
    recognition_origins: tuple[RecognitionTextOrigin, ...] = ()
    is_current: Callable[[], bool] | None = field(default=None, compare=False, repr=False)
    failure_resource_id: str | None = None
    native_segment: STTNativeSegmentRef | None = None
    observed_at: float | None = None
    reading_detected_language: str = ""
    continued_segment_ids: tuple[UUID, ...] = ()
    from_preview: bool = False

    def __post_init__(self) -> None:
        if self.outcome in {"final", "empty", "suppressed", "cancelled"}:
            object.__setattr__(self, "channel_availability", STTChannelAvailability.CONTINUE)


class STTScopedWriteFailure(RuntimeError):
    def __init__(self, terminal: STTProviderTurnTerminal, cause: BaseException | None) -> None:
        super().__init__(terminal.failure_reason or "provider_write_failed")
        self.terminal = terminal
        self.__cause__ = cause


_ProviderEvent = TypeVar("_ProviderEvent")


def scoped_event_for_delivery(
    event: _ProviderEvent,
) -> _ProviderEvent | STTProviderTurnTerminal | None:
    if not isinstance(
        event, STTProviderTurnUpdate | STTProviderTurnTerminal | STTFinalSpeakerEvidence
    ):
        return event
    if event.is_current is None or event.is_current():
        return event
    if isinstance(event, STTProviderTurnUpdate | STTFinalSpeakerEvidence):
        return None
    return replace(
        event,
        outcome="cancelled",
        text="",
        final_language_runs=(),
        final_speaker_runs=(),
        text_authority="none",
        failure_reason="cancelled",
        epoch_disposition="retire",
        included_contributions=(),
        recognition_origins=(),
        is_current=None,
        native_segment=None,
    )


class STTContributionConsumptionLedger:
    def __init__(self, *, identity_capacity: int = 4096) -> None:
        if identity_capacity < 1:
            raise ValueError("identity_capacity must be positive")
        self._identity_capacity = identity_capacity
        self._consumed: set[tuple[STTProviderTurnIdentity, str]] = set()
        self._consumed_terminal_tails: set[STTProviderTurnIdentity] = set()
        self._known_identities: set[STTProviderTurnIdentity] = set()
        self._identity_order: deque[STTProviderTurnIdentity] = deque()

    @property
    def consumed_contribution_ids(self) -> frozenset[str]:
        return frozenset(contribution_id for _identity, contribution_id in self._consumed)

    def consume(
        self,
        event: STTProviderTurnUpdate | STTProviderTurnTerminal,
    ) -> str:
        text, _origins, _context = self.consume_with_evidence(event)
        return text

    def consume_with_evidence(
        self,
        event: STTProviderTurnUpdate | STTProviderTurnTerminal,
    ) -> tuple[str, tuple[RecognitionTextOrigin, ...], ReadingContext]:
        context = event.identity.reading_context
        if isinstance(event, STTProviderTurnTerminal) and event.reading_detected_language:
            context = replace(context, detected_language=event.reading_detected_language)
        if event.final_language_runs:
            context = replace(context, language_runs=event.final_language_runs)
        self._remember_identity(event.identity)
        ranges: list[tuple[int, int]] = []
        if isinstance(event, STTProviderTurnUpdate):
            contributions = (event.contribution,) if event.contribution is not None else ()
            if event.stability != "stable":
                return "", (), context
            include_terminal_only = False
        else:
            contributions = event.included_contributions
            include_terminal_only = event.identity not in self._consumed_terminal_tails
            if not contributions and any(
                identity == event.identity for identity, _item in self._consumed
            ):
                return "", (), context
        cursor = 0
        for contribution in contributions:
            if contribution.text_start < cursor or contribution.text_end > len(event.text):
                raise ValueError("invalid assembled contribution range")
            if include_terminal_only and cursor < contribution.text_start:
                ranges.append((cursor, contribution.text_start))
            key = (event.identity, contribution.contribution_id)
            if key not in self._consumed:
                self._consumed.add(key)
                ranges.append((contribution.text_start, contribution.text_end))
            cursor = contribution.text_end
        if include_terminal_only:
            ranges.append((cursor, len(event.text)))
            self._consumed_terminal_tails.add(event.identity)
        text = ""
        origins: tuple[RecognitionTextOrigin, ...] = ()
        language_runs = []
        for start, end in ranges:
            offset = len(text)
            text += event.text[start:end]
            if context.language_runs:
                language_runs.extend(context.sliced(event.text, start, end).language_runs)
            origins += tuple(
                replace(
                    origin, text_start=origin.text_start + offset, text_end=origin.text_end + offset
                )
                for origin in slice_recognition_origins(event.recognition_origins, start, end)
            )
        if context.language_runs:
            context = replace(context, language_runs=tuple(language_runs))
        return text, origins, context

    def retire(self, identity: STTProviderTurnIdentity) -> None:
        self._remember_identity(identity)
        self._consumed_terminal_tails.add(identity)

    def _remember_identity(self, identity: STTProviderTurnIdentity) -> None:
        if identity in self._known_identities:
            return
        self._known_identities.add(identity)
        self._identity_order.append(identity)
        while len(self._identity_order) > self._identity_capacity:
            expired = self._identity_order.popleft()
            self._known_identities.discard(expired)
            self._consumed_terminal_tails.discard(expired)
            self._consumed = {item for item in self._consumed if item[0] != expired}


@dataclass(frozen=True, slots=True)
class STTProviderEpochEnded:
    provider_epoch_id: str
    orderly: bool
    reason: str
    provider_turn_id: str | None = None
    failure_retryable: bool = False
    failure_diagnostics: ErrorDiagnostics | None = None
    channel_availability: STTChannelAvailability = STTChannelAvailability.UNAVAILABLE

    def __post_init__(self) -> None:
        if self.orderly and self.channel_availability is STTChannelAvailability.UNAVAILABLE:
            object.__setattr__(self, "channel_availability", STTChannelAvailability.CONTINUE)


@dataclass(frozen=True, slots=True)
class STTProviderAudioFence:
    written_at_s: float
    reason: str
    observed_trailing_silence_ms: int | None


@dataclass(frozen=True, slots=True)
class STTProviderInputTerminal:
    identity: STTProviderTurnIdentity
    outcome: Literal["submitted", "failed", "expired", "cancelled"]
    channel: Literal["self", "peer"]
    failure_reason: str | None = None
    epoch_disposition: Literal["reuse", "retire"] = "reuse"
    channel_availability: STTChannelAvailability = STTChannelAvailability.UNAVAILABLE
    failure_diagnostics: ErrorDiagnostics | None = None
    independent_recognition: bool = False
    audio_fence: STTProviderAudioFence | None = None

    def __post_init__(self) -> None:
        if self.outcome in {"submitted", "cancelled"}:
            object.__setattr__(self, "channel_availability", STTChannelAvailability.CONTINUE)


@dataclass(frozen=True, slots=True)
class STTRecognitionUnit:
    identity: RecognitionUnitIdentity
    text: str
    provenance: STTNativeProvenance = STTNativeProvenance()
    final_language_runs: tuple[FinalLanguageRun, ...] = ()
    final_speaker_runs: tuple[FinalSpeakerRun, ...] = ()
    estimated_last_speech_at: float | None = None
    is_final: bool = True
    observed_at: float | None = None
    reading_context: ReadingContext = ReadingContext()

    @property
    def retained_bytes(self) -> int:
        size = len(self.text.encode("utf-8"))
        native = self.provenance.transcription
        if native is not None:
            size += native.retained_bytes
        return size


@dataclass(frozen=True, slots=True)
class STTRecognitionPreviewDeadline:
    stream: RecognitionStreamIdentity
    unit_id: UUID
    expires_at_s: float


@dataclass(frozen=True, slots=True)
class STTRecognitionUnitTerminal:
    unit: STTRecognitionUnit
    outcome: Literal["final", "empty", "failed", "cancelled"]
    failure_reason: str | None = None
    on_self_admission: Callable[[STTRecognitionUnit], None] | None = field(
        default=None, compare=False, repr=False
    )
    self_read_only: bool = False


STTProviderTurnEvent = (
    STTProviderTurnUpdate
    | STTProviderTurnTerminal
    | STTFinalSpeakerEvidence
    | STTProviderEpochEnded
    | STTProviderInputTerminal
    | STTRecognitionUnit
    | STTRecognitionPreviewDeadline
    | STTRecognitionUnitTerminal
)


@runtime_checkable
class STTScopedTurnSession(Protocol):
    async def begin_turn(self, request: STTProviderTurnRequest) -> None: ...
    async def send_turn_audio(
        self,
        identity: STTProviderTurnIdentity,
        pcm16le: bytes,
        *,
        payload_sequence: int,
        source_ranges: tuple[AudioCaptureSpan, ...],
        context_only: bool,
    ) -> None: ...
    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None: ...
    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None: ...
    def turn_events(self) -> AsyncIterator[STTProviderTurnEvent]: ...
    async def stop(self) -> None: ...
    async def close(self) -> None: ...


@runtime_checkable
class STTLocalPreviewSession(Protocol):
    def request_preview(
        self, identity: STTProviderTurnIdentity, *, budget_ms: int, attempt: int = 1
    ) -> None: ...
    def confirm_preview(self, identity: STTProviderTurnIdentity, *, attempt: int) -> None: ...


@runtime_checkable
class STTContinuationSession(Protocol):
    def continue_from(
        self, identity: STTProviderTurnIdentity, continuation: SegmentContinuation
    ) -> None: ...


@runtime_checkable
class STTWriteInterruptibleSession(Protocol):
    def interrupt_pending_writes(self) -> None:
        """Initiate physical interruption without joining writes; close still confirms release."""
        ...


@runtime_checkable
class STTIndependentRecognitionSession(Protocol):
    @property
    def accepts_stream_input(self) -> bool: ...
    @property
    def independent_recognition_units(self) -> bool: ...
    async def begin_stream(self, stream: RecognitionStreamIdentity) -> None: ...
    async def send_stream_audio(
        self, pcm16le: bytes, *, source_ranges: tuple[AudioCaptureSpan, ...]
    ) -> None: ...
    async def end_stream(self, *, reason: str) -> None: ...
    def recognition_source_covers(self, ranges: tuple[AudioCaptureSpan, ...]) -> bool: ...


@dataclass(frozen=True, slots=True)
class STTBackendTranscriptEvent:
    text: str
    is_final: bool
    final_language_runs: tuple[FinalLanguageRun, ...] = ()
    final_speaker_runs: tuple[FinalSpeakerRun, ...] = ()


class RecoverableSTTSessionError(RuntimeError):
    pass


class STTBackendSession(Protocol):
    async def send_audio(self, pcm16le: bytes) -> None: ...
    async def on_speech_end(
        self,
        *,
        trailing_silence_ms: int | None = None,
        reason: SpeechBoundaryReason | None = None,
    ) -> None: ...  # Backend-specific end-of-speech handling
    async def stop(self) -> None: ...
    async def close(self) -> None: ...
    async def events(self) -> AsyncIterator[STTBackendTranscriptEvent]: ...


class STTBackend(Protocol):
    async def open_session(
        self,
        *,
        projection: STTSessionProjection = LEGACY_STT_SESSION_PROJECTION,
    ) -> STTBackendSession: ...
