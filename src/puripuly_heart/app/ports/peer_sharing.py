from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

PEER_SHARING_NOTICE_VERSION = 1

PeerSharingMode = Literal["off", "auto", "manual"]
PeerSharingReceiveRoute = Literal["off", "waiting", "connecting", "direct", "game_audio"]
PeerSharingParticipantState = Literal["absent", "preparing", "connected"]


@dataclass(frozen=True, slots=True)
class PeerSharingParticipant:
    number: int
    name: str | None
    state: PeerSharingParticipantState
    palette_index: int | None = None


@dataclass(frozen=True, slots=True)
class PeerSharingPresentation:
    available: bool
    unavailable_reason: str | None
    active: bool
    mode: PeerSharingMode
    receive_route: PeerSharingReceiveRoute
    outgoing_ready: bool
    participants: tuple[PeerSharingParticipant, ...]
    fallback_reason: str | None


@dataclass(frozen=True, slots=True, repr=False)
class PeerSharingSpeech:
    number: int
    turn: str
    kind: Literal["original", "translation", "withdrawn"]
    text: str = ""
    final: bool = False


def unavailable_presentation(reason: str = "pipeline_stopped") -> PeerSharingPresentation:
    return PeerSharingPresentation(
        available=False,
        unavailable_reason=reason,
        active=False,
        mode="off",
        receive_route="off",
        outgoing_ready=False,
        participants=(),
        fallback_reason=None,
    )


class PeerSharingActions(Protocol):
    @property
    def notice_accepted(self) -> bool: ...

    async def accept_notice(self) -> None: ...

    def presentation(self) -> PeerSharingPresentation: ...

    def observe(
        self, callback: Callable[[PeerSharingPresentation], None]
    ) -> Callable[[], None]: ...

    def observe_speech(
        self, callback: Callable[[PeerSharingSpeech], None]
    ) -> Callable[[], None]: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def leave(self) -> None: ...

    async def invite(self) -> str: ...

    async def join(self, invitation: str) -> bool: ...
