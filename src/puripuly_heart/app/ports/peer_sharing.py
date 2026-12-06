from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from puripuly_heart.core.peer_sharing.session import ManualGroup, ManualSnapshot


class PeerSharingActions(Protocol):
    @property
    def direct(self) -> bool: ...

    @property
    def ready(self) -> bool: ...

    @property
    def manual_snapshot(self) -> ManualSnapshot | None: ...

    async def start_auto(self) -> None: ...

    async def create_manual(self, *, ttl_s: float = 3600) -> ManualGroup: ...

    async def join_manual(self, group: ManualGroup) -> None: ...

    def confirm_manual(self, reviewed: ManualSnapshot) -> None: ...

    async def stop(self) -> None: ...
