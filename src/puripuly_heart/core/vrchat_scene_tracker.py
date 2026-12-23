from __future__ import annotations

from dataclasses import dataclass, field

from puripuly_heart.core.peer_sharing.contracts import RoomObservation
from puripuly_heart.core.vrchat_scene import SceneStatus, VrchatSceneSnapshot
from puripuly_heart.core.vrchat_scene_events import (
    DEGRADED_SNAPSHOT,
    SYNCING_SNAPSHOT,
    UNAVAILABLE_SNAPSHOT,
    IdlessPresence,
    InstanceTransition,
    LeftRoom,
    LocalPlayerInitialized,
    LoginChecked,
    PlayerJoined,
    PlayerLeft,
    UntrustedRoom,
    VrchatSceneEvent,
    ready_snapshot,
)


@dataclass(slots=True)
class VrchatScenePresenceTracker:
    _members: set[str] = field(default_factory=set, init=False, repr=False)
    _status: SceneStatus = field(default="syncing", init=False)
    _local_initialized: bool = field(default=False, init=False)
    _leaves_suppressed: bool = field(default=False, init=False)

    @property
    def status(self) -> SceneStatus:
        return self._status

    @property
    def member_count(self) -> int:
        return len(self._members)

    @property
    def local_initialized(self) -> bool:
        return self._local_initialized

    def reset(self) -> None:
        self._members.clear()
        self._status = "syncing"
        self._local_initialized = False
        self._leaves_suppressed = False

    def on_event(self, event: VrchatSceneEvent) -> None:
        if isinstance(event, InstanceTransition):
            self.on_transition()
        elif isinstance(event, LeftRoom):
            self.on_left_room()
        elif isinstance(event, PlayerJoined):
            self.on_join(event.user_id)
        elif isinstance(event, PlayerLeft):
            self.on_leave(event.user_id)
        elif isinstance(event, LocalPlayerInitialized):
            self.on_local_initialized()
        elif isinstance(event, IdlessPresence):
            self.on_idless_presence()

    def on_transition(self) -> None:
        self._members.clear()
        self._status = "syncing"
        self._local_initialized = False
        self._leaves_suppressed = False

    def on_left_room(self) -> None:
        self._members.clear()
        self._status = "unavailable"
        self._local_initialized = False
        self._leaves_suppressed = True

    def on_join(self, user_id: str) -> None:
        if not isinstance(user_id, str) or not user_id:
            self.on_idless_presence()
            return
        if self._status == "unavailable" or self._leaves_suppressed:
            self._members.clear()
            self._local_initialized = False
            self._leaves_suppressed = False
            self._status = "syncing"
        if self._status == "degraded":
            return
        self._members.add(user_id)

    def on_leave(self, user_id: str) -> None:
        if not isinstance(user_id, str) or not user_id:
            self.on_idless_presence()
            return
        if self._leaves_suppressed or self._status == "unavailable":
            return
        if self._status == "degraded":
            return
        if user_id not in self._members:
            self._status = "degraded"
            return
        self._members.discard(user_id)
        if not self._members:
            self._status = "degraded"

    def on_local_initialized(self) -> None:
        if self._leaves_suppressed or self._status == "unavailable":
            self._leaves_suppressed = False
            self._status = "syncing"
        if self._status == "degraded":
            return
        self._local_initialized = True

    def on_idless_presence(self) -> None:
        if self._leaves_suppressed or self._status == "unavailable":
            return
        if self._status == "degraded":
            return
        self._status = "degraded"

    def on_file_failure(self) -> None:
        if self._status == "unavailable":
            return
        self._status = "degraded"

    def settle_if_quiet(self) -> None:
        if self._status != "syncing":
            return
        if not self._members or not self._local_initialized:
            return
        self._status = "ready"

    def snapshot(self) -> VrchatSceneSnapshot:
        if self._status == "ready":
            if not self._members:
                return DEGRADED_SNAPSHOT
            return ready_snapshot(len(self._members))
        if self._status == "syncing":
            return SYNCING_SNAPSHOT
        if self._status == "degraded":
            return DEGRADED_SNAPSHOT
        return UNAVAILABLE_SNAPSHOT


@dataclass(slots=True, repr=False)
class VrchatRoomTracker:
    _location: InstanceTransition | None = None
    _awaiting_enter: bool = False
    _members: set[str] = field(default_factory=set)
    _names: dict[str, str] = field(default_factory=dict)
    _first_id_by_name: dict[bytes, str | None] = field(default_factory=dict)
    _local_name: bytes | None = None
    _login_id: str | None = None
    _login_conflict: bool = False

    def on_event(self, event: VrchatSceneEvent) -> None:
        if isinstance(event, LoginChecked):
            if event.user_id is None or (
                self._login_id is not None and event.user_id != self._login_id
            ):
                self._login_conflict = True
            self._login_id = event.user_id
            return
        if isinstance(event, InstanceTransition):
            if event.entering and self._awaiting_enter:
                self._awaiting_enter = False
                return
            self._clear()
            if event.instance is not None:
                self._location = event
                self._awaiting_enter = True
            return
        if self._location is None:
            return
        self._awaiting_enter = False
        if isinstance(event, (IdlessPresence, UntrustedRoom, LeftRoom)):
            self._clear()
        elif isinstance(event, PlayerJoined):
            if event.name_key is None:
                self._clear()
                return
            self._members.add(event.user_id)
            if event.name is not None:
                self._names[event.user_id] = event.name
            if self._local_name is not None and event.name_key != self._local_name:
                return
            previous = self._first_id_by_name.setdefault(event.name_key, event.user_id)
            if previous != event.user_id:
                self._first_id_by_name[event.name_key] = None
        elif isinstance(event, PlayerLeft):
            if (
                event.user_id not in self._members
                or event.user_id == self._login_id
                or (
                    self._local_name is not None
                    and event.user_id == self._first_id_by_name.get(self._local_name)
                )
            ):
                self._clear()
                return
            self._members.remove(event.user_id)
            self._names.pop(event.user_id, None)
        elif isinstance(event, LocalPlayerInitialized):
            if event.name_key is None or (
                self._local_name is not None and self._local_name != event.name_key
            ):
                self._clear()
                return
            if self._local_name is None:
                self._local_name = event.name_key
                names = self._first_id_by_name
                self._first_id_by_name = (
                    {event.name_key: names[event.name_key]} if event.name_key in names else {}
                )

    def observation(self) -> RoomObservation | None:
        location = self._location
        if location is None or location.instance is None or self._login_conflict:
            return None
        own = self._first_id_by_name.get(self._local_name) if self._local_name is not None else None
        if own not in self._members or (self._login_id is not None and own != self._login_id):
            own = None
        return RoomObservation(
            location.instance,
            frozenset(self._members),
            own,
            location.eligible,
            self._names.copy(),
        )

    def _clear(self) -> None:
        self._awaiting_enter = False
        self._location = None
        self._members.clear()
        self._names.clear()
        self._first_id_by_name.clear()
        self._local_name = None


__all__ = ["VrchatRoomTracker", "VrchatScenePresenceTracker"]
