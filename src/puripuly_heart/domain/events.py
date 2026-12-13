from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Protocol, TypeAlias
from uuid import UUID

from puripuly_heart.core.messages import ErrorDiagnostics, UserErrorReport, UserMessageRef

from .models import ChannelId, Transcript, Translation
from .readings import ReadingContext


def bound_direct_caption_text(text: str) -> str:
    limit = 180
    return text if len(text) <= limit else "…" + text[-limit + 1 :]


def _validate_channel(channel: str) -> None:
    if channel not in ("self", "peer"):
        raise ValueError(f"invalid channel: {channel!r}")


class STTSessionState(str, Enum):
    CONNECTING = "CONNECTING"
    DISCONNECTED = "DISCONNECTED"
    STREAMING = "STREAMING"
    DRAINING = "DRAINING"


class STTEventType(str, Enum):
    PARTIAL = "STT_PARTIAL"
    FINAL = "STT_FINAL"
    ERROR = "STT_ERROR"
    SESSION_STATE = "STT_SESSION_STATE"


@dataclass(frozen=True, slots=True)
class STTPartialEvent:
    utterance_id: UUID
    transcript: Transcript
    type: STTEventType = STTEventType.PARTIAL

    def __post_init__(self) -> None:
        if self.transcript.is_final:
            raise ValueError("STTPartialEvent requires transcript.is_final == False")

    @property
    def channel(self) -> ChannelId:
        return self.transcript.channel


@dataclass(frozen=True, slots=True)
class STTFinalEvent:
    utterance_id: UUID
    transcript: Transcript
    type: STTEventType = STTEventType.FINAL

    def __post_init__(self) -> None:
        if not self.transcript.is_final:
            raise ValueError("STTFinalEvent requires transcript.is_final == True")

    @property
    def channel(self) -> ChannelId:
        return self.transcript.channel


@dataclass(frozen=True, slots=True)
class STTErrorEvent:
    message: str | UserMessageRef | None = None
    utterance_id: UUID | None = None
    channel: ChannelId = "self"
    runtime_log_handled: bool = False
    diagnostics: ErrorDiagnostics | None = None
    type: STTEventType = STTEventType.ERROR

    def __post_init__(self) -> None:
        _validate_channel(self.channel)


@dataclass(frozen=True, slots=True)
class STTSessionStateEvent:
    state: STTSessionState
    utterance_id: None = None
    channel: ChannelId = "self"
    type: STTEventType = STTEventType.SESSION_STATE

    def __post_init__(self) -> None:
        _validate_channel(self.channel)


STTEvent = STTPartialEvent | STTFinalEvent | STTErrorEvent | STTSessionStateEvent
UIErrorPayload: TypeAlias = UserMessageRef | UserErrorReport | str


class UIEventType(str, Enum):
    SESSION_STATE_CHANGED = "SESSION_STATE_CHANGED"
    TRANSCRIPT_PARTIAL = "TRANSCRIPT_PARTIAL"
    TRANSCRIPT_FINAL = "TRANSCRIPT_FINAL"
    TRANSLATION_DONE = "TRANSLATION_DONE"
    SELF_TURN_UPDATED = "SELF_TURN_UPDATED"
    DIRECT_VOICE_UPDATED = "DIRECT_VOICE_UPDATED"
    OSC_SENT = "OSC_SENT"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class SelfTurnTargetPresentation:
    target_language: str
    source_revision: int
    status: Literal["pending", "ready", "failed", "cancelled", "expired", "source_only"]
    translation: Translation | None = None


@dataclass(frozen=True, slots=True)
class SelfTurnPresentation:
    utterance_id: UUID
    turn_generation: int
    turn_order: int
    revision: int
    source_revision: int
    source_text: str
    source_language: str
    source_closed: bool
    status: Literal["active", "complete", "failed", "cancelled", "expired"]
    targets: tuple[SelfTurnTargetPresentation, ...]
    created_at: float
    reading_context: ReadingContext = ReadingContext()
    direct_voice_channel: ChannelId | None = None


class UIEventDeliveryAuthority(Protocol):
    def is_current(self) -> bool: ...
    def claim_delivery(self) -> bool: ...

    def claim_presentation(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class UIEvent:
    type: UIEventType
    utterance_id: UUID | None = None
    payload: object | None = None
    source: str | None = None
    channel: ChannelId | None = None
    runtime_log_handled: bool = False
    delivery_authority: UIEventDeliveryAuthority | None = None
    operation_id: str | None = None
    request_id: str | None = None
    peer_caption_revision: int = 0
    transcript_language: str | None = None
    parent_utterance_id: UUID | None = None
    publication_is_current: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False
    )
    presentation_order: int | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        resolved_channel = self.channel
        if resolved_channel is None:
            payload_channel = getattr(self.payload, "channel", None)
            if payload_channel is not None:
                _validate_channel(payload_channel)
                resolved_channel = payload_channel
            else:
                resolved_channel = "self"
        else:
            _validate_channel(resolved_channel)

        object.__setattr__(self, "channel", resolved_channel)
