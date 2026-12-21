from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from puripuly_heart.app.p2p_transport import P2PTransport
from puripuly_heart.app.ports.peer_sharing import (
    PeerSharingMode,
    PeerSharingParticipant,
    PeerSharingParticipantState,
    PeerSharingPresentation,
    PeerSharingReceiveRoute,
    PeerSharingSpeech,
    unavailable_presentation,
)
from puripuly_heart.config.settings_vnext.schema import CaptureTargetIntent
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.orchestrator.peer_translation_channel import PeerTranslationChannelOwner
from puripuly_heart.core.overlay.protocol import SPEAKER_IDENTITY_STYLES
from puripuly_heart.core.peer_sharing.contracts import RoomObservation, SourceUnit
from puripuly_heart.core.peer_sharing.receiver import PeerOriginalReceiver
from puripuly_heart.core.peer_sharing.sender import SelfSourceSender
from puripuly_heart.core.peer_sharing.session import (
    Cutoff,
    ManualGroup,
    Original,
    Outbound,
    Route,
    SessionEvent,
    SharingSession,
    Topic,
    VerifiedPeer,
    WireRevoked,
)
from puripuly_heart.core.runtime.peer_channel import PeerCaptureSessionOwner
from puripuly_heart.core.runtime.self_capture import SelfCaptureSessionOwner
from puripuly_heart.core.vrchat_scene_service import VrchatSceneService

_PERSON_PALETTE = tuple(SPEAKER_IDENTITY_STYLES.index(style) for style in ("cyan", "coral", "blue"))
_MAX_OTHERS = 3
_ROOM_REASONS = frozenset({"fifth_participant", "room_ineligible", "roster_unknown"})


@dataclass(slots=True)
class _Person:
    number: int
    palette_index: int | None = None


class _SharingRun:
    def __init__(
        self,
        session: SharingSession,
        receiver: PeerOriginalReceiver,
        *,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.session = session
        self.receiver = receiver
        self.ready = False
        self.watching = False
        self.bound = False
        self.network_failed = False
        self._on_change = on_change
        self.lifecycle = LifecycleScope("PeerSharing")
        self._keys: dict[int, str] = {}
        self._links: dict[str, int] = {}
        self._events: deque[SessionEvent] = deque()
        self._dispatching = False
        self.sender = SelfSourceSender(on_source=self._publish, on_ready=self._set_ready)
        self.transport = P2PTransport(
            on_local_key=lambda key: self.apply(self.session.set_local_key(key.hex())),
            on_connect=self._connect,
            on_frame=self._frame,
            on_disconnect=self._disconnect,
            on_failed=self._network_failed,
        )

    def _network_failed(self) -> None:
        self.network_failed = True
        self.apply([])

    def _connect(self, link: int, key: bytes, handshake: bytes) -> None:
        peer = key.hex()
        self._keys[link] = peer
        self._links[peer] = link
        self.apply(self.session.connected(peer, handshake.hex()))

    def _disconnect(self, link: int) -> None:
        peer = self._keys.pop(link, None)
        if peer is not None and self._links.get(peer) == link:
            del self._links[peer]
            self.apply(self.session.disconnected(peer))

    def _frame(self, link: int, data: bytes) -> None:
        peer = self._keys.get(link)
        if peer is None or self._links.get(peer) != link:
            return
        try:
            message = json.loads(data.decode("utf-8"))
        except ValueError, RecursionError:
            return
        if isinstance(message, dict):
            self.sync_receive_availability()
            self.apply(self.session.receive(peer, message))

    def room(self, room: RoomObservation | None, vrchat_required: bool) -> None:
        if self.watching:
            self.apply(self.session.observe_room(room, vrchat_required=vrchat_required))

    def _set_ready(self, ready: bool) -> None:
        if self.ready != ready:
            self.ready = ready
            self.apply(self.session.set_ready(ready))

    def _publish(self, scope: str, unit: SourceUnit) -> None:
        self.apply(self.session.publish(scope, unit))

    def sync_receive_availability(self) -> None:
        if events := self.session.set_receive_available(self.receiver.can_receive):
            self.apply(events)

    def apply(self, events: list[SessionEvent]) -> None:
        self._events.extend(events)
        if self._dispatching:
            return
        self._dispatching = True
        try:
            while self._events:
                event = self._events.popleft()
                match event:
                    case Cutoff(scope=scope):
                        self.transport.cutoff()
                        self.ready = False
                        self.sender.set_scope(scope)
                        self._set_ready(self.sender.ready)
                    case WireRevoked(peer=peer):
                        if (link := self._links.get(peer)) is not None:
                            self.transport.cutoff(link)
                    case Topic(topic=topic):
                        self.transport.set_topic(
                            bytes.fromhex(topic) if topic is not None else None
                        )
                    case Route(session=session, generation=generation, direct=direct):
                        self.receiver.set_scope(session, generation, direct)
                    case Original(value=original):
                        if self.receiver.admit(original):
                            self.session.original_admitted(original)
                        self.sync_receive_availability()
                    case Outbound(peer=peer, frame=frame):
                        link = self._links.get(peer)
                        if link is not None:
                            data = json.dumps(
                                frame, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                            )
                            self.transport.send(
                                link, data.encode("utf-8"), sensitive=event.sensitive
                            )
            for key, link in tuple(self._links.items()):
                self.transport.set_retained(link, self.session.retains_link(key))
            self.sender.set_dispatch_active(self.session.can_publish)
        finally:
            self._dispatching = False
        if self._on_change is not None:
            self._on_change()

    async def tick(self) -> None:
        while True:
            self.sync_receive_availability()
            self.apply(self.session.tick())
            await asyncio.sleep(0.1)


class PeerSharingRuntime:
    def __init__(
        self,
        scene: VrchatSceneService,
        self_capture: SelfCaptureSessionOwner,
        peer_capture: PeerCaptureSessionOwner,
        channel: PeerTranslationChannelOwner,
        capture_target: CaptureTargetIntent,
    ) -> None:
        self._scene = scene
        self._self_capture = self_capture
        self._peer_capture = peer_capture
        self._channel = channel
        self._target = capture_target
        self._receiver: PeerOriginalReceiver | None = None
        self._run: _SharingRun | None = None
        self._session: SharingSession | None = None
        self._lock = asyncio.Lock()
        self._frozen = False
        self._observers: set[Callable[[PeerSharingPresentation], None]] = set()
        self._speech_observers: set[Callable[[PeerSharingSpeech], None]] = set()
        self._people: dict[str, _Person] = {}
        self._senders: dict[str, int] = {}
        self._published: PeerSharingPresentation | None = None

    @property
    def direct(self) -> bool:
        return self._receiver is not None and self._receiver.direct

    @property
    def ready(self) -> bool:
        return self._run is not None and self._run.session.ready

    def presentation(self) -> PeerSharingPresentation:
        return self._build_presentation()

    def observe(self, callback: Callable[[PeerSharingPresentation], None]) -> Callable[[], None]:
        self._observers.add(callback)
        return lambda: self._observers.discard(callback)

    def observe_speech(self, callback: Callable[[PeerSharingSpeech], None]) -> Callable[[], None]:
        self._speech_observers.add(callback)
        return lambda: self._speech_observers.discard(callback)

    def _on_speech(self, sender: str, turn: str, kind: str, text: str, final: bool) -> None:
        number = self._senders.get(sender)
        if number is None:
            return
        speech = PeerSharingSpeech(number, turn, kind, text, final)
        for callback in tuple(self._speech_observers):
            callback(speech)

    def _presentation_changed(self) -> None:
        snapshot = self._build_presentation()
        if snapshot == self._published:
            return
        self._published = snapshot
        for callback in tuple(self._observers):
            try:
                callback(snapshot)
            except Exception, asyncio.CancelledError:
                self._observers.discard(callback)

    def _build_presentation(self) -> PeerSharingPresentation:
        if self._frozen:
            return unavailable_presentation("pipeline_stopped")
        run = self._run
        session = self._session
        if run is None or session is None or not session.enabled:
            self._identify({}, {})
            return PeerSharingPresentation(
                available=True,
                unavailable_reason=None,
                active=False,
                mode="off",
                receive_route="off",
                outgoing_ready=False,
                participants=(),
                fallback_reason=None,
            )
        participants = self._participants(session)
        mode: PeerSharingMode = "manual" if session.manual else "auto"
        peer = self._peer_capture.snapshot
        listen_state = getattr(peer, "state", None)
        listen_faulted = getattr(listen_state, "value", listen_state) == "faulted"
        listen_desired = peer.desired_active
        listen_running = peer.effective_active and self._channel.accepting_events
        route: PeerSharingReceiveRoute
        if self.direct:
            route = "direct"
            fallback_reason = None
        elif run.network_failed:
            route, fallback_reason = "off", "network_unavailable"
        elif not listen_running:
            if listen_desired:
                route = "connecting"
                fallback_reason = None
            else:
                route = "off"
                _, fallback_reason = self._route_with_listener(session)
                if fallback_reason not in _ROOM_REASONS:
                    fallback_reason = "listen_unavailable" if listen_faulted else "listen_off"
        else:
            route, fallback_reason = self._route_with_listener(session)
        return PeerSharingPresentation(
            available=True,
            unavailable_reason=None,
            active=True,
            mode=mode,
            receive_route=route,
            outgoing_ready=session.ready,
            participants=participants,
            fallback_reason=fallback_reason,
        )

    def _participants(self, session: SharingSession) -> tuple[PeerSharingParticipant, ...]:
        room = session.observed_room
        claims = {
            claim.peer if session.manual else claim.member: claim
            for claim in session.verified_peers
        }
        if session.manual:
            present = tuple(session.manual_members)
        elif room is not None and room.own_id in room.members:
            present = tuple(sorted(room.members - {room.own_id}))
        else:
            present = ()
        if len(present) > _MAX_OTHERS:
            self._people = {key: self._people[key] for key in present if key in self._people}
            self._senders = {}
            return ()
        people = self._identify(dict.fromkeys(present), claims)
        names = room.names if room is not None else {}
        return tuple(
            PeerSharingParticipant(
                person.number,
                names.get(claims[identity].member if identity in claims else identity),
                self._participant_state(claims.get(identity)),
                person.palette_index,
            )
            for identity, person in sorted(people.items(), key=lambda item: item[1].number)
        )

    def _identify(
        self, present: dict[str, None], claims: dict[str, VerifiedPeer]
    ) -> dict[str, _Person]:
        people = {key: person for key, person in self._people.items() if key in present}
        for identity in present:
            if identity not in people:
                taken = {person.number for person in people.values()}
                free = set(range(1, len(present) + 1)) - taken
                people[identity] = _Person(min(free))
        for identity, person in people.items():
            if person.palette_index is None and identity in claims:
                taken = {other.palette_index for other in people.values()}
                person.palette_index = next(
                    index for index in _PERSON_PALETTE if index not in taken
                )
        self._people = people
        self._senders = {
            claims[identity].member: person.number
            for identity, person in people.items()
            if identity in claims
        }
        if self._receiver is not None:
            self._receiver.set_palette(
                {
                    claims[identity].member: person.palette_index
                    for identity, person in people.items()
                    if identity in claims and person.palette_index is not None
                },
                reserved=frozenset(
                    person.palette_index
                    for person in people.values()
                    if person.palette_index is not None
                ),
            )
        return people

    @staticmethod
    def _participant_state(claim: VerifiedPeer | None) -> PeerSharingParticipantState:
        if claim is None or (claim.heartbeated and not claim.live):
            return "absent"
        return "preparing" if claim.heartbeated and not claim.ready else "connected"

    def _route_with_listener(
        self, session: SharingSession
    ) -> tuple[PeerSharingReceiveRoute, str | None]:
        if session.manual:
            return self._manual_route(session)
        return self._auto_route(session)

    def _auto_route(self, session: SharingSession) -> tuple[PeerSharingReceiveRoute, str | None]:
        room = session.observed_room
        if room is None or not room.members:
            return "waiting", None
        members = room.members
        if len(members) > 4:
            return "game_audio", "fifth_participant"
        if not room.eligible:
            return "game_audio", "room_ineligible"
        if (
            not room.instance
            or room.own_id is None
            or room.own_id not in members
            or any(not member.startswith("usr_") for member in members)
        ):
            return "game_audio", "roster_unknown"
        if len(members) < 2:
            return "waiting", None
        if session.scope is None:
            return "waiting", None
        return self._evaluate_claims(session, frozenset(members - {room.own_id}))

    def _manual_route(self, session: SharingSession) -> tuple[PeerSharingReceiveRoute, str | None]:
        peers = frozenset(session.manual_members)
        if len(peers) > 3:
            return "game_audio", "fifth_participant"
        room = session.observed_room
        if not peers and not session.vrchat_required:
            return "waiting", None
        if session.scope is not None:
            if session.vrchat_required:
                if room is None or room.own_id is None:
                    return "waiting", None
                return self._evaluate_claims(session, frozenset(room.members - {room.own_id}))
            return self._evaluate_claims(session, peers)
        if session.vrchat_required:
            if room is None or len(room.members) < 2:
                return "waiting", "not_together"
            if len(room.members) > 4:
                return "game_audio", "fifth_participant"
            if not room.eligible:
                return "game_audio", "room_ineligible"
            if (
                not room.instance
                or room.own_id is None
                or room.own_id not in room.members
                or any(not member.startswith("usr_") for member in room.members)
            ):
                return "game_audio", "roster_unknown"
            if len(room.members) != len(peers) + 1:
                return "game_audio", "roster_mismatch"
        return "waiting", None

    def _evaluate_claims(
        self, session: SharingSession, expected: frozenset[str]
    ) -> tuple[PeerSharingReceiveRoute, str | None]:
        claims = session.verified_peers
        if len(claims) < len(expected):
            return ("waiting", None) if not claims else ("connecting", None)
        if len(claims) != len(expected) or {claim.member for claim in claims} != set(expected):
            return "game_audio", "roster_mismatch"
        if not session.settled:
            return "connecting", None
        if not all(claim.ready for claim in claims):
            return "game_audio", "peer_not_ready"
        if not all(claim.live for claim in claims):
            if any(claim.heartbeated for claim in claims):
                return "game_audio", "heartbeat_timeout"
            return "connecting", None
        if self._receiver is not None and not self._receiver.has_capacity:
            return "game_audio", "receiver_saturated"
        if session.wants_direct:
            if session.direct:
                if self._peer_capture.sharing_generation is None:
                    return "connecting", None
                return "game_audio", "receiver_unavailable"
            return "connecting", None
        return "connecting", None

    def set_capture_target(self, target: CaptureTargetIntent) -> None:
        if target != self._target:
            self._target = target
            if self._run is not None and self._run.watching:
                self._scene.set_capture_target(target)

    async def _activate(self) -> _SharingRun:
        if self._frozen:
            raise RuntimeError("Peer sharing is closed")
        if self._run is not None:
            return self._run
        if self._receiver is None:
            self._receiver = PeerOriginalReceiver(self._peer_capture, self._channel)
            self._receiver.on_speech = self._on_speech
        if self._session is None:
            self._session = SharingSession()
        run = self._run = _SharingRun(
            self._session, self._receiver, on_change=self._presentation_changed
        )
        try:
            await run.transport.start()
            if self._frozen:
                raise RuntimeError("Peer sharing is closed")
            self._scene.set_capture_target(self._target)
            run.watching = True
            self._scene.set_room_observer(run.room)
            run.bound = True
            self._peer_capture.sharing_state_changed = run.sync_receive_availability
            run.sync_receive_availability()
            self._self_capture.bind_source_sender(run.sender)
            start_lifecycle_task(run.lifecycle, run.tick(), name="health")
            return run
        except BaseException:
            await self._dispose(run)
            raise

    async def start_auto(self) -> None:
        async with self._lock:
            run = await self._activate()
            run.apply(run.session.enable_auto())

    async def create_manual(self, *, ttl_s: float = 1800) -> ManualGroup:
        async with self._lock:
            run = await self._activate()
            invitation, events = run.session.create_manual(ttl_s=ttl_s)
            run.apply(events)
            return invitation

    async def join_manual(self, group: ManualGroup) -> None:
        async with self._lock:
            run = await self._activate()
            run.apply(run.session.join_manual(group))

    def reinvite_manual(self, *, ttl_s: float = 1800) -> ManualGroup | None:
        if self._frozen or self._run is None:
            return None
        return self._run.session.reinvite(ttl_s=ttl_s)

    def freeze(self) -> None:
        self._frozen = True
        if self._run is not None:
            self._run.apply(self._run.session.stop())
        if self._receiver is not None:
            self._receiver.cancel_direct()
        self._presentation_changed()

    async def _dispose(self, run: _SharingRun) -> None:
        run.apply(run.session.stop())
        if run.bound:
            run.bound = False
            self._peer_capture.sharing_state_changed = None
            self._self_capture.bind_source_sender(None)
        try:
            await run.lifecycle.close()
        finally:
            try:
                await run.transport.stop()
                if not self._frozen:
                    # Keep observing the room while admitted work drains. A queued start
                    # is not a room change; the observer can still report a real one.
                    await run.receiver.drain_direct()
            finally:
                if run.watching:
                    run.watching = False
                    self._scene.set_room_observer(None)
                run.session.observe_room(None)
                self._run = None
                self._presentation_changed()

    async def stop(self) -> None:
        async with self._lock:
            if self._run is not None:
                await self._dispose(self._run)
        self._presentation_changed()

    async def close(self) -> None:
        self.freeze()
        try:
            await self.stop()
        finally:
            if self._receiver is not None:
                await self._receiver.close()
                self._receiver = None
