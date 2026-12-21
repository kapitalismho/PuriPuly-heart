from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from puripuly_heart.core.peer_sharing.session import ManualGroup, ManualSnapshot

PeerSharingMode = Literal["off", "auto", "manual"]
PeerSharingReceiveRoute = Literal[
    "off",
    "waiting",
    "connecting",
    "direct",
    "game_audio",
    "confirmation_needed",
]


@dataclass(frozen=True, slots=True)
class PeerSharingParticipant:
    label: str
    verified: bool


@dataclass(frozen=True, slots=True)
class PeerSharingPresentation:
    available: bool
    unavailable_reason: str | None
    active: bool
    mode: PeerSharingMode
    receive_route: PeerSharingReceiveRoute
    outgoing_ready: bool
    participants: tuple[PeerSharingParticipant, ...]
    direct_count: int
    fallback_reason: str | None
    confirmation_pending: bool


def unavailable_presentation(reason: str = "pipeline_stopped") -> PeerSharingPresentation:
    return PeerSharingPresentation(
        available=False,
        unavailable_reason=reason,
        active=False,
        mode="off",
        receive_route="off",
        outgoing_ready=False,
        participants=(),
        direct_count=0,
        fallback_reason=None,
        confirmation_pending=False,
    )


class PeerSharingActions(Protocol):
    @property
    def direct(self) -> bool: ...

    @property
    def ready(self) -> bool: ...

    @property
    def manual_snapshot(self) -> ManualSnapshot | None: ...

    def presentation(self) -> PeerSharingPresentation: ...

    def observe(
        self, callback: Callable[[PeerSharingPresentation], None]
    ) -> Callable[[], None]: ...

    async def start_auto(self) -> None: ...

    async def create_manual(self, *, ttl_s: float = 1800) -> ManualGroup: ...

    def reinvite_manual(self, *, ttl_s: float = 1800) -> ManualGroup | None: ...

    async def join_manual(self, group: ManualGroup) -> None: ...

    def confirm_manual(self, reviewed: ManualSnapshot) -> None: ...

    async def stop(self) -> None: ...
