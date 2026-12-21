"""Admission on ordered, Noise-authenticated streams, not VRChat account authentication.

Before sending any player or instance ID, both sides challenge the other to prove
current group knowledge on this stream. The hello MAC binds the member and both
challenges to the authenticated handshake, including after a return to the same room.
Someone who knows the full roster can impersonate a member with a modified client.
A manual invitation additionally proves possession of its secret, not the identity
of a human. Unobservable call movement and unregistered participants remain the
user's responsibility. A disconnect does not remove a registered member.

The receiver proposes its generation on each verified link. A matching heartbeat
commits that proposal on that stream; it does not propose another generation.
Publication scope changes cut capture. Only a conversation move cuts admitted work.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from . import _wire
from .contracts import ReceivedOriginal, RoomObservation, SourceUnit

_HEARTBEAT_S = 0.5
_LOSS_S = 1.5
_SETTLE_S = 1.0
_MAX_INVITE_S = 24 * 60 * 60
_INVITE_S = 30 * 60
_ALONE_S = 10 * 60


@dataclass(frozen=True, slots=True, repr=False)
class ManualGroup:
    secret: bytes
    session: str
    expires_at: float
    version: int = _wire.VERSION


@dataclass(frozen=True, slots=True, repr=False)
class ManualSnapshot:
    session: str
    revision: int
    members: frozenset[str]


@dataclass(frozen=True, slots=True, repr=False)
class Topic:
    topic: str | None


@dataclass(frozen=True, slots=True, repr=False)
class Cutoff:
    scope: str | None


@dataclass(frozen=True, slots=True, repr=False)
class Route:
    session: str
    generation: int
    direct: bool


@dataclass(frozen=True, slots=True, repr=False)
class Outbound:
    peer: str
    frame: dict

    @property
    def sensitive(self) -> bool:
        return self.frame["type"] in ("hello", "original")


@dataclass(frozen=True, slots=True, repr=False)
class Original:
    value: ReceivedOriginal


@dataclass(frozen=True, slots=True, repr=False)
class WireRevoked:
    peer: str


SessionEvent = Topic | Cutoff | Route | Outbound | Original | WireRevoked


@dataclass(frozen=True, slots=True, repr=False)
class VerifiedPeer:
    peer: str
    member: str
    ready: bool
    live: bool
    heartbeated: bool


@dataclass(frozen=True, slots=True, repr=False)
class _Authority:
    proof_key: bytes
    instance: str
    own_id: str
    members: frozenset[str]


@dataclass(slots=True, repr=False)
class _Claim:
    member: str
    run: str
    scope: str
    ready: bool = False
    wants: bool = False
    generation: int = 0
    sent_heartbeat: int = 0
    got_heartbeat: int = 0
    last_heartbeat: float = float("-inf")
    sent_state: int = 0


@dataclass(slots=True, repr=False)
class _Link:
    binding: bytes
    claim: _Claim | None = None
    enrolled: bool = False
    nonce: str | None = None
    remote_nonce: str | None = None
    proven: bool = False

    def forget_proof(self) -> None:
        self.claim = None
        self.proven = False
        self.nonce = self.remote_nonce = None

    def reject(self, events: list[SessionEvent], peer: str) -> None:
        if self.proven:
            events.append(Outbound(peer, {"type": "withdraw"}))
            self.forget_proof()


class SharingSession:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._clock = clock
        self._wall_clock = wall_clock
        self._run = secrets.token_hex(16)
        self._revision = 0
        self._room_revision = 0
        self.session = self._room_epoch()
        self.generation = 1
        self.direct = False
        self.scope: str | None = None
        self.topic: str | None = None
        self._room: RoomObservation | None = None
        self._vrchat = True
        self._enabled = False
        self._local_key: str | None = None
        self._manual: ManualGroup | None = None
        self._open_until = float("inf")
        self._company_at = 0.0
        self._retired: set[str] = set()
        self._members: dict[str, str] = {}
        self._confirmed = False
        self._auth: _Authority | None = None
        self._ready = False
        self._receive_available = True
        self._publication_failed = False
        self._settled_at = 0.0
        self._links: dict[str, _Link] = {}
        self._next_beat = 0.0
        self._view: tuple = (self.session, self._revision, False, False, False, ())
        self._seen: set[tuple[str, str, str]] = set()
        self._sent: set[str] = set()
        self._targets: dict[str, _Claim] = {}
        self._authorized: set[str] = set()

    def _room_epoch(self) -> str:
        return f"{self._run}:r{self._room_revision}"

    def _move_room(self) -> None:
        self._room_revision += 1
        self.session = self._room_epoch()
        self._seen.clear()

    @property
    def ready(self) -> bool:
        return self._ready and not self._expired(self._clock())

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def manual(self) -> bool:
        return self._manual is not None

    @property
    def confirmed(self) -> bool:
        return self._confirmed

    @property
    def confirmation_pending(self) -> bool:
        return (
            self._manual is not None
            and self._local_key is not None
            and bool(self._members)
            and not self._confirmed
        )

    @property
    def observed_room(self) -> RoomObservation | None:
        return self._room

    @property
    def vrchat_required(self) -> bool:
        return self._vrchat

    @property
    def settled(self) -> bool:
        auth = self._auth
        if auth is None or self._clock() < self._settled_at:
            return False
        return all(claim.member != auth.own_id for _, claim in self._verified())

    @property
    def wants_direct(self) -> bool:
        return bool(self._view[4])

    @property
    def verified_peers(self) -> tuple[VerifiedPeer, ...]:
        now = self._clock()
        return tuple(
            VerifiedPeer(
                peer=peer,
                member=claim.member,
                ready=claim.ready,
                live=now - claim.last_heartbeat < _LOSS_S,
                heartbeated=claim.got_heartbeat > 0,
            )
            for peer, claim in self._verified()
        )

    @property
    def manual_members(self) -> dict[str, str]:
        return self._members.copy()

    @property
    def manual_snapshot(self) -> ManualSnapshot | None:
        if self._manual is None or self._local_key is None:
            return None
        return ManualSnapshot(
            self._manual.session, self._revision, frozenset((*self._members, self._local_key))
        )

    @property
    def can_publish(self) -> bool:
        now = self._clock()
        return not self._expired(now) and any(self._destinations(now))

    def _company(self) -> bool:
        return any(peer in self._members for peer in self._links)

    def _expired(self, now: float) -> bool:
        return (
            self._manual is not None
            and not self._company()
            and now >= max(self._open_until, self._company_at + _ALONE_S)
        )

    def _retire_manual(self) -> None:
        if self._manual is not None:
            self._retired.add(self._manual.session)
            self._manual = None
        self._open_until = float("inf")
        self._confirmed = False
        self._members.clear()

    def _expire(self, events: list[SessionEvent], now: float) -> None:
        if self._company():
            self._company_at = now
        elif self._expired(now):
            self._enabled = False
            self._retire_manual()
            self._reset(events, now)

    def _room_valid(self) -> bool:
        room = self._room
        return bool(
            room is not None
            and room.eligible
            and room.instance
            and 2 <= len(room.members) <= 4
            and room.own_id in room.members
            and all(member.startswith("usr_") for member in room.members)
        )

    def _configuration(self) -> tuple[str | None, _Authority | None]:
        if not self._enabled:
            return None, None
        room = self._room
        if self._vrchat or self._manual is None:
            if not self._room_valid() or room is None or room.own_id is None:
                return None, None
            instance, own_id, members = room.instance, room.own_id, room.members
        else:
            instance, own_id = "", self._local_key
            members = frozenset((*self._members, own_id)) if own_id is not None else frozenset()
        manual = self._manual
        if manual is None:
            roster = sorted(members)
            return _wire.digest("topic", instance, roster).hex(), _Authority(
                _wire.digest("roster proof", roster), instance, own_id, members
            )
        topic = _wire.derive(manual.secret, "manual topic", manual.session).hex()
        if (
            not self._confirmed
            or own_id is None
            or self._local_key is None
            or not 1 <= len(self._members) <= 3
            or len(self._members) + 1 != len(members)
        ):
            return topic, None
        keys = sorted((*self._members, self._local_key))
        proof_key = _wire.derive(
            manual.secret, "group proof", manual.session, keys, sorted(members)
        )
        return topic, _Authority(proof_key, instance, own_id, members)

    def _reset(self, events: list[SessionEvent], now: float) -> None:
        old_topic, old_auth = self.topic, self._auth
        self.topic, self._auth = self._configuration()
        self._revision += 1
        self.scope = f"{self._run}:s{self._revision}" if self._auth else None
        self._ready = False
        self._publication_failed = False
        self._sent.clear()
        self._authorized.clear()
        self._settled_at = now + _SETTLE_S
        events.append(Cutoff(self.scope))
        left = old_topic is not None and old_topic != self.topic
        if old_auth or left:
            events.extend(
                Outbound(peer, {"type": "withdraw", "left": left}) for peer in self._links
            )
        if old_topic != self.topic:
            events.append(Topic(self.topic))
        for peer, link in self._links.items():
            if old_topic != self.topic:
                link.enrolled = False
                self._register(events, peer, link)
            self._begin_proof(events, peer, link)
        self._refresh(events, now)

    def enable_auto(self) -> list[SessionEvent]:
        if self._enabled and self._manual is None:
            return []
        events: list[SessionEvent] = []
        if self._manual is not None and not self._vrchat:
            self._move_room()
        self._retire_manual()
        self._enabled = True
        self._reset(events, self._clock())
        return events

    def stop(self) -> list[SessionEvent]:
        if not self._enabled:
            return []
        events: list[SessionEvent] = []
        self._retire_manual()
        self._enabled = False
        self._reset(events, self._clock())
        return events

    def observe_room(
        self, room: RoomObservation | None, *, vrchat_required: bool = True
    ) -> list[SessionEvent]:
        vrchat = vrchat_required or room is not None
        if (room, vrchat) == (self._room, self._vrchat):
            return []
        events: list[SessionEvent] = []
        old_instance = self._room.instance if self._room is not None else None
        if vrchat != self._vrchat or old_instance != (room.instance if room else None):
            self._move_room()
        self._room, self._vrchat = room, vrchat
        self._confirmed = False
        now = self._clock()
        if self._expired(now):
            self._expire(events, now)
        elif self._enabled:
            self._reset(events, now)
        else:
            self._refresh(events, now)
        return events

    def set_local_key(self, peer: str) -> list[SessionEvent]:
        if not _wire.key(peer):
            raise ValueError("invalid local peer key")
        if self._local_key == peer:
            return []
        self._local_key = peer
        events: list[SessionEvent] = []
        now = self._clock()
        if self._expired(now):
            self._expire(events, now)
        elif self._manual is not None:
            self._confirmed = False
            self._members.pop(peer, None)
            self._reset(events, now)
            for key, link in self._links.items():
                self._register(events, key, link)
        return events

    def create_manual(self, *, ttl_s: float = _INVITE_S) -> tuple[ManualGroup, list[SessionEvent]]:
        if not _wire.seconds(ttl_s) or not 0 < ttl_s <= _MAX_INVITE_S:
            raise ValueError("invalid invitation lifetime")
        group = ManualGroup(
            secrets.token_bytes(32), secrets.token_hex(16), self._wall_clock() + ttl_s
        )
        return group, self.join_manual(group)

    def reinvite(self, *, ttl_s: float = _INVITE_S) -> ManualGroup | None:
        if not _wire.seconds(ttl_s) or not 0 < ttl_s <= _MAX_INVITE_S:
            raise ValueError("invalid invitation lifetime")
        now = self._clock()
        if self._manual is None or self._expired(now):
            return None
        self._manual = ManualGroup(
            self._manual.secret, self._manual.session, self._wall_clock() + ttl_s
        )
        self._open_until = max(self._open_until, now + ttl_s)
        return self._manual

    def join_manual(self, group: ManualGroup) -> list[SessionEvent]:
        now, wall = self._clock(), self._wall_clock()
        current = self._manual
        if (
            current is not None
            and isinstance(group, ManualGroup)
            and (group.session, group.secret, group.version)
            == (current.session, current.secret, current.version)
            and not self._expired(now)
        ):
            if (
                _wire.seconds(group.expires_at)
                and group.expires_at > current.expires_at
                and 0 < group.expires_at - wall <= _MAX_INVITE_S
            ):
                self._manual = group
                self._open_until = max(self._open_until, now + (group.expires_at - wall))
            return []
        if (
            not isinstance(group, ManualGroup)
            or type(group.version) is not int
            or group.version != _wire.VERSION
            or not isinstance(group.secret, bytes)
            or len(group.secret) != 32
            or not _wire.run(group.session)
            or not _wire.seconds(group.expires_at)
            or not 0 < group.expires_at - wall <= _MAX_INVITE_S
            or group.session in self._retired
            or (current is not None and current.session == group.session)
        ):
            return self.stop()
        events: list[SessionEvent] = []
        self._move_room()
        self._retire_manual()
        self._manual = group
        self._open_until = now + (group.expires_at - wall)
        self._company_at = now
        self._enabled = True
        self._reset(events, now)
        return events

    def confirm_manual(self, reviewed: ManualSnapshot) -> list[SessionEvent]:
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        if (
            self._manual is not None
            and self._local_key is not None
            and self.topic is not None
            and 1 <= len(self._members) <= 3
            and (not self._vrchat or len(self._room.members) == len(self._members) + 1)
            and reviewed == self.manual_snapshot
            and not self._confirmed
        ):
            self._confirmed = True
            self._reset(events, now)
        return events

    def _register(self, events: list[SessionEvent], peer: str, link: _Link) -> None:
        group = self._manual
        key = self._local_key
        if group is None or self.topic is None or key is None:
            return
        mac = _wire.proof(group.secret, link.binding, "register", group.session, key, self._run)
        events.append(
            Outbound(peer, {"type": "register", "v": _wire.VERSION, "run": self._run, "mac": mac})
        )

    def _enroll(
        self, events: list[SessionEvent], peer: str, link: _Link, frame: Mapping, now: float
    ) -> None:
        group = self._manual
        run = frame.get("run")
        if (
            group is None
            or self.topic is None
            or peer == self._local_key
            or not _wire.run(run)
            or not _wire.matches(
                frame.get("mac"),
                _wire.proof(group.secret, link.binding, "register", group.session, peer, run),
            )
        ):
            link.enrolled = False
            link.reject(events, peer)
            return
        if not link.enrolled:
            link.enrolled = True
            self._register(events, peer, link)
        if peer not in self._members:
            if len(self._members) >= 4:
                return
            self._members[peer] = run
            self._confirmed = False
            self._reset(events, now)
        elif self._members[peer] != run:
            self._members[peer] = run
            self._begin_proof(events, peer, link)

    def _begin_proof(self, events: list[SessionEvent], peer: str, link: _Link) -> None:
        link.forget_proof()
        if self._auth is not None and (self._manual is None or peer in self._members):
            link.nonce = secrets.token_hex(16)
            events.append(
                Outbound(peer, {"type": "challenge", "v": _wire.VERSION, "nonce": link.nonce})
            )

    def _challenge(self, events: list[SessionEvent], peer: str, link: _Link, nonce: object) -> None:
        auth = self._auth
        if (
            auth is None
            or not _wire.run(nonce)
            or nonce == link.nonce
            or (self._manual is not None and peer not in self._members)
            or nonce == link.remote_nonce
        ):
            return
        link.claim = None
        link.proven = False
        link.remote_nonce = nonce
        if link.nonce is None:
            link.nonce = secrets.token_hex(16)
        events.append(
            Outbound(peer, {"type": "challenge", "v": _wire.VERSION, "nonce": link.nonce})
        )
        mac = _wire.proof(
            auth.proof_key, link.binding, "membership", auth.instance, link.nonce, nonce
        )
        events.append(Outbound(peer, {"type": "proof", "v": _wire.VERSION, "mac": mac}))

    def _membership_proof(
        self, events: list[SessionEvent], peer: str, link: _Link, mac: object
    ) -> None:
        auth = self._auth
        if auth is None or link.remote_nonce is None or link.nonce is None:
            return
        expected = _wire.proof(
            auth.proof_key, link.binding, "membership", auth.instance, link.remote_nonce, link.nonce
        )
        if not _wire.matches(mac, expected):
            link.reject(events, peer)
        elif not link.proven:
            link.proven = True
            self._hello(events, peer, link)

    def _hello(self, events: list[SessionEvent], peer: str, link: _Link) -> None:
        auth = self._auth
        if auth is None or not link.proven:
            return
        fields = (auth.own_id, auth.instance, self._run, self.scope, link.nonce, link.remote_nonce)
        frame = {
            "type": "hello",
            "v": _wire.VERSION,
            "member": auth.own_id,
            "instance": auth.instance,
            "run": self._run,
            "scope": self.scope,
            "mac": _wire.proof(auth.proof_key, link.binding, "hello", *fields),
        }
        events.append(Outbound(peer, frame))

    def _claim(self, events: list[SessionEvent], peer: str, link: _Link, frame: Mapping) -> None:
        auth = self._auth
        member, instance, run = frame.get("member"), frame.get("instance"), frame.get("run")
        scope = frame.get("scope")
        if (
            auth is None
            or not link.proven
            or instance != auth.instance
            or not isinstance(member, str)
            or member not in auth.members
            or not _wire.run(run)
            or run == self._run
            or not _wire.field(scope, 80)
            or (self._manual is not None and self._members.get(peer) != run)
            or (not self._vrchat and member != peer)
            or not _wire.matches(
                frame.get("mac"),
                _wire.proof(
                    auth.proof_key,
                    link.binding,
                    "hello",
                    member,
                    instance,
                    run,
                    scope,
                    link.remote_nonce,
                    link.nonce,
                ),
            )
        ):
            link.reject(events, peer)
            return
        if link.claim is None or (link.claim.member, link.claim.run, link.claim.scope) != (
            member,
            run,
            scope,
        ):
            link.claim = _Claim(member, run, scope)

    def connected(self, peer: str, handshake: str) -> list[SessionEvent]:
        if not _wire.key(peer) or not _wire.handshake(handshake):
            raise ValueError("invalid authenticated connection identity")
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        self._authorized.discard(peer)
        self._links[peer] = link = _Link(bytes.fromhex(handshake))
        self._register(events, peer, link)
        self._begin_proof(events, peer, link)
        self._refresh(events, now)
        return events

    def disconnected(self, peer: str) -> list[SessionEvent]:
        if self._company():
            self._company_at = self._clock()
        self._links.pop(peer, None)
        self._authorized.discard(peer)
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        self._refresh(events, now)
        return events

    def retains_link(self, peer: str) -> bool:
        link = self._links.get(peer)
        return (
            link is not None
            and self.topic is not None
            and not self._expired(self._clock())
            and (
                link.claim is not None
                or (self._manual is not None and link.enrolled and peer in self._members)
            )
        )

    def set_ready(self, ready: bool) -> list[SessionEvent]:
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        self._ready = self.scope is not None and ready and not self._publication_failed
        self._refresh(events, now)
        return events

    def set_receive_available(self, available: bool) -> list[SessionEvent]:
        if self._receive_available == available:
            return []
        self._receive_available = available
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        self._refresh(events, now)
        return events

    def _verified(self):
        for peer, link in self._links.items():
            claim = link.claim
            if claim is not None:
                yield peer, claim

    def _refresh(self, events: list[SessionEvent], now: float) -> None:
        auth = self._auth
        states = tuple(
            (
                peer,
                claim.member,
                claim.scope,
                claim.run,
                claim.ready,
                now - claim.last_heartbeat < _LOSS_S,
            )
            for peer, claim in self._verified()
        )
        ids = tuple(row[1] for row in states)
        settled = bool(auth and now >= self._settled_at and auth.own_id not in ids)
        wants = bool(
            settled
            and self._receive_available
            and auth
            and len(states) == len(auth.members) - 1
            and set(ids) == auth.members - {auth.own_id}
            and all(ready and live for _, _, _, _, ready, live in states)
        )
        view = (self.session, self._revision, self._ready, settled, wants, states)
        changed = self._view != view
        if changed:
            self._view = view
            self.generation += 1
        direct = wants and all(c.got_heartbeat == self.generation for _, c in self._verified())
        self._targets.clear()
        for peer, claim in self._verified():
            if (
                settled
                and self._ready
                and claim.wants
                and ids.count(claim.member) == 1
                and now - claim.last_heartbeat < _LOSS_S
            ):
                self._targets[peer] = claim
                if claim.sent_heartbeat == claim.generation:
                    self._authorized.add(peer)
        for revoked in self._authorized.difference(self._targets):
            events.append(WireRevoked(revoked))
            self._authorized.remove(revoked)
        if changed or direct != self.direct:
            self.direct = direct
            events.append(Route(self.session, self.generation, direct))
        for peer, claim in self._verified():
            if claim.sent_state != self.generation:
                claim.sent_state = self.generation
                ready = (
                    self._ready
                    and settled
                    and ids.count(claim.member) == 1
                    and now - claim.last_heartbeat < _LOSS_S
                )
                frame = {
                    "type": "state",
                    "generation": self.generation,
                    "ready": ready,
                    "want": wants,
                }
                events.append(Outbound(peer, frame))

    def _destinations(self, now: float):
        for peer, claim in self._targets.items():
            if claim.sent_heartbeat == claim.generation and now - claim.last_heartbeat < _LOSS_S:
                yield peer, claim

    def receive(self, peer: str, frame: Mapping) -> list[SessionEvent]:
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        self._refresh(events, now)
        link = self._links.get(peer)
        if link is None or not isinstance(frame, Mapping):
            return events
        kind = frame.get("type")
        claim = link.claim
        gen = frame.get("generation")
        if kind == "withdraw":
            link.forget_proof()
            if frame.get("left") is True:
                link.enrolled = False
        elif kind in ("hello", "register", "challenge", "proof"):
            if type(frame.get("v")) is not int or frame["v"] != _wire.VERSION:
                link.reject(events, peer)
            elif kind == "register":
                self._enroll(events, peer, link, frame, now)
            elif kind == "challenge":
                self._challenge(events, peer, link, frame.get("nonce"))
            elif kind == "proof":
                self._membership_proof(events, peer, link, frame.get("mac"))
            else:
                self._claim(events, peer, link, frame)
        elif not claim or not _wire.generation(gen):
            return events
        elif kind == "state" and gen > claim.generation:
            ready, wants = frame.get("ready"), frame.get("want")
            if type(ready) is bool and type(wants) is bool:
                claim.ready, claim.wants, claim.generation = ready, wants, gen
            else:
                link.reject(events, peer)
        elif kind == "heartbeat" and claim.got_heartbeat <= gen <= self.generation:
            claim.last_heartbeat = now
            claim.got_heartbeat = gen
        elif kind == "original" and self.direct and gen == self.generation:
            if (frame.get("session"), frame.get("sender"), frame.get("run")) == (
                claim.scope,
                claim.member,
                claim.run,
            ):
                unit = _wire.parse_unit(frame)
                if unit is None:
                    link.reject(events, peer)
                else:
                    identity = (claim.member, claim.run, unit.unit_id)
                    if unit.stage != "final" or identity not in self._seen:
                        value = ReceivedOriginal(self.session, claim.member, claim.run, gen, unit)
                        events.append(Original(value))
        self._refresh(events, now)
        return events

    def original_admitted(self, original: ReceivedOriginal) -> None:
        if original.session == self.session and original.unit.stage == "final":
            self._seen.add((original.sender, original.run, original.unit.unit_id))

    def tick(self) -> list[SessionEvent]:
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        self._refresh(events, now)
        if now >= self._next_beat:
            self._next_beat = now + _HEARTBEAT_S
            for peer, claim in self._verified():
                if claim.generation:
                    events.append(
                        Outbound(peer, {"type": "heartbeat", "generation": claim.generation})
                    )
                    claim.sent_heartbeat = claim.generation
            self._authorized.update(peer for peer, _ in self._destinations(now))
        return events

    def publish(self, scope: str, unit: SourceUnit) -> list[SessionEvent]:
        events: list[SessionEvent] = []
        now = self._clock()
        self._expire(events, now)
        self._refresh(events, now)
        auth = self._auth
        if (
            not self._ready
            or auth is None
            or scope != self.scope
            or (unit.stage == "final" and unit.unit_id in self._sent)
        ):
            return events
        targets = tuple(self._destinations(now))
        largest_generation = max((claim.generation for _, claim in targets), default=1)
        frame = {
            "type": "original",
            "session": scope,
            "sender": auth.own_id,
            "run": self._run,
            "generation": largest_generation,
            **_wire.unit_fields(unit),
        }
        if _wire.parse_unit(frame) is None or not _wire.fits(frame):
            if unit.stage == "final":
                self._publication_failed = True
                self._ready = False
                self._refresh(events, now)
            return events
        if unit.stage == "final":
            self._sent.add(unit.unit_id)
        for peer, claim in targets:
            row = (
                frame
                if claim.generation == largest_generation
                else {**frame, "generation": claim.generation}
            )
            events.append(Outbound(peer, row))
        return events
