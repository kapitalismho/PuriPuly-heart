from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Literal

Route = Literal["direct", "legacy"]
Transition = tuple[int, str, int, Route]
ALLOWED_INSTANCE_TYPES = frozenset({"friends+", "friends", "invite+", "invite"})
STABILIZE_MS = 500
ROSTER_TTL_MS = 3500
READINESS_TTL_MS = 2500
LOCAL = "A"


@dataclass(frozen=True, slots=True)
class Session:
    name: str
    platform: Literal["vrchat", "discord"]
    instance: str | None = None


@dataclass(frozen=True, slots=True)
class Roster:
    instance: str
    access: str
    members: frozenset[str]
    complete: bool = True
    trustworthy: bool = True


@dataclass(frozen=True, slots=True)
class Link:
    key: str
    member: str | None = None
    connected: bool = True
    authenticated: bool = True
    binding_verified: bool = True


@dataclass(frozen=True, slots=True)
class Ready:
    key: str
    sharing: bool = True
    self_health: Literal["ready", "idle", "failed"] = "idle"


@dataclass(frozen=True, slots=True)
class Registered:
    keys: frozenset[str]


@dataclass(frozen=True, slots=True)
class Confirm:
    keys: frozenset[str]


@dataclass(frozen=True, slots=True)
class Publish:
    generation: int
    to_key: str = "B"


Observation = Session | Roster | Link | Ready | Registered | Confirm | Publish


@dataclass(frozen=True, slots=True)
class Event:
    at_ms: int
    observed_ms: int | None
    session: str
    label: str
    observation: Observation | None
    unsafe_until_ms: int | None = None


@dataclass(slots=True)
class Receiver:
    session: Session
    session_sample_ms: int = field(default=0, init=False)
    transitions: list[Transition] = field(init=False)
    gates: list[dict] = field(default_factory=list, init=False)
    roster: tuple[int, Roster] | None = field(default=None, init=False)
    links: dict[str, tuple[int, Link]] = field(default_factory=dict, init=False)
    readiness: dict[str, tuple[int, Ready]] = field(default_factory=dict, init=False)
    local: Ready = field(default_factory=lambda: Ready(LOCAL, sharing=False), init=False)
    registered: frozenset[str] = field(default_factory=frozenset, init=False)
    registration_ms: int = field(default=-1, init=False)
    membership_changed_ms: int = field(default=-1, init=False)
    confirmed: bool = field(default=False, init=False)
    eligible: frozenset[str] | None = field(default=None, init=False)
    eligible_since_ms: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.transitions = [(0, self.session.name, 0, "legacy")]

    def _route(self, now: int, route: Route) -> None:
        _, session, generation, previous = self.transitions[-1]
        if (self.session.name, route) != (session, previous):
            self.transitions.append((now, self.session.name, generation + 1, route))

    def observe(self, event: Event) -> str:
        value = event.observation
        sample = event.at_ms
        now = event.observed_ms
        assert now is not None
        if isinstance(value, Session):
            if sample < self.session_sample_ms:
                return "older_session"
            self.session_sample_ms = sample
            if value == self.session:
                return "session_unchanged"
            self.session = value
            self.roster = None
            self.links.clear()
            self.readiness.clear()
            self.registered = frozenset()
            self.registration_ms = -1
            self.membership_changed_ms = -1
            self.confirmed = False
            self.eligible = None
            self.eligible_since_ms = None
            self._route(now, "legacy")
        elif event.session != self.session.name:
            return "stale_session"
        elif isinstance(value, Roster):
            if self.roster is not None and sample < self.roster[0]:
                return "older_roster"
            self.roster = (sample, value)
        elif isinstance(value, Link):
            current = self.links.get(value.key)
            if current is not None and sample < current[0]:
                return "older_connection"
            self.links[value.key] = (sample, value)
            if not value.connected or not value.authenticated:
                self.readiness.pop(value.key, None)
        elif isinstance(value, Ready):
            if value.key == LOCAL:
                self.local = value
            else:
                previous = self.readiness.get(value.key)
                if previous is not None and sample < previous[0]:
                    return "older_readiness"
                if sample + READINESS_TTL_MS <= now:
                    return "expired_readiness"
                link = self.links.get(value.key)
                if link is None or sample < link[0] or not link[1].connected:
                    return "wrong_connection"
                if not link[1].authenticated:
                    return "unauthenticated_connection"
                self.readiness[value.key] = (sample, value)
        elif isinstance(value, Registered):
            if sample < self.registration_ms:
                return "older_registration"
            self.registration_ms = sample
            if value.keys != self.registered:
                self.confirmed = False
                self.eligible_since_ms = None
                self.registered = value.keys
                self.membership_changed_ms = sample
        elif isinstance(value, Confirm):
            if sample < self.membership_changed_ms or value.keys != self.registered:
                return "wrong_registered_membership"
            self.confirmed = True
        else:
            raise ValueError(f"not a receiver observation: {value}")
        return "applied"

    def _gate(self, now: int) -> tuple[str, frozenset[str] | None]:
        if self.session.platform == "vrchat":
            if self.roster is None:
                return "roster_missing", None
            sample, roster = self.roster
            if sample + ROSTER_TTL_MS <= now:
                return "roster_expired", None
            if roster.instance != self.session.instance:
                return "wrong_exact_instance", None
            if roster.access not in ALLOWED_INSTANCE_TYPES:
                return "instance_type_not_allowed", None
            if not roster.complete:
                return "roster_incomplete", None
            if not roster.trustworthy:
                return "roster_unreliable", None
            if not 2 <= len(roster.members) <= 4:
                return "group_size", None
            bindings = {"usr_A": LOCAL}
            for key, (_, link) in self.links.items():
                if not (link.connected and link.authenticated and link.binding_verified):
                    continue
                member = link.member
                if member is None:
                    continue
                if member in bindings or key == LOCAL:
                    return "competing_member_identity", None
                bindings[member] = key
            if bindings.keys() != roster.members:
                return "member_identity_coverage", None
            keys = frozenset(bindings.values())
        else:
            keys = self.registered
            if LOCAL not in keys or not 2 <= len(keys) <= 4:
                return "group_size", None
            if not self.confirmed:
                return "confirmation_required", None

        for key in sorted(keys - {LOCAL}):
            link = self.links.get(key)
            if link is None or not link[1].connected or not link[1].authenticated:
                return f"connection:{key}", None
        if not self.local.sharing:
            return "sharing_disabled:A", None
        if self.local.self_health == "failed":
            return "self_failed:A", None
        for key in sorted(keys - {LOCAL}):
            report = self.readiness.get(key)
            if report is None or report[0] < self.links[key][0]:
                return f"readiness_missing:{key}", None
            if report[0] + READINESS_TTL_MS <= now:
                return f"readiness_expired:{key}", None
            if not report[1].sharing:
                return f"sharing_disabled:{key}", None
            if report[1].self_health == "failed":
                return f"self_failed:{key}", None
        return "eligible", keys

    def advance(self, now: int) -> None:
        reason, keys = self._gate(now)
        if keys is None:
            self.eligible_since_ms = None
        elif keys != self.eligible or self.eligible_since_ms is None:
            self.eligible_since_ms = now
        self.eligible = keys
        since = self.eligible_since_ms
        direct = since is not None and now >= since + STABILIZE_MS
        self._route(now, "direct" if direct else "legacy")
        gate = {
            "session": self.session.name,
            "gate": "stabilizing" if since is not None and not direct else reason,
            "open_links": sorted(key for key, (_, link) in self.links.items() if link.connected),
            "confirmed": self.confirmed,
        }
        if not self.gates or {k: v for k, v in self.gates[-1].items() if k != "time_ms"} != gate:
            self.gates.append({"time_ms": now, **gate})

    def next_deadline(self, now: int, end: int) -> int:
        deadlines = [end]
        if self.eligible_since_ms is not None:
            deadlines.append(self.eligible_since_ms + STABILIZE_MS)
        if self.roster is not None:
            deadlines.append(self.roster[0] + ROSTER_TTL_MS)
        deadlines.extend(seen + READINESS_TTL_MS for seen, _ in self.readiness.values())
        return min(deadline for deadline in deadlines if deadline > now)

    def publish(self, session: str, value: Publish) -> str:
        _, current, generation, route = self.transitions[-1]
        if session != current:
            return "outbound_stale_session"
        if route != "direct":
            return "outbound_inactive"
        if value.generation != generation:
            return "outbound_stale_generation"
        if self.eligible is None or value.to_key not in self.eligible - {LOCAL}:
            return "outbound_not_a_member"
        return "outbound_allowed"


def _event(
    at: int,
    session: Session,
    label: str,
    value: Observation | None,
    *,
    delay: int | None = 0,
    until: int | None = None,
) -> Event:
    return Event(at, None if delay is None else at + delay, session.name, label, value, until)


def _replay(initial: Session, events: list[Event], end: int) -> tuple[Receiver, list, list]:
    receiver = Receiver(initial)
    pending: dict[int, list[int]] = {}
    results = []
    for index, event in enumerate(events):
        arrival = event.observed_ms
        if arrival is not None and arrival <= end:
            pending.setdefault(arrival, []).append(index)
        results.append({
            "event": event.label,
            "session": event.session,
            "occurred_ms": event.at_ms,
            "observed_ms": arrival if arrival is not None and arrival <= end else None,
            "observation_delay_ms": arrival - event.at_ms
            if arrival is not None and arrival <= end else None,
            "result": "unobserved",
        })
    now = 0
    while True:
        batch = pending.pop(now, [])
        for index in batch:
            event = events[index]
            if not isinstance(event.observation, Publish):
                results[index]["result"] = receiver.observe(event)
        receiver.advance(now)
        for index in batch:
            event = events[index]
            if isinstance(event.observation, Publish):
                results[index]["result"] = receiver.publish(event.session, event.observation)
        if now == end:
            break
        now = min(min(pending, default=end), receiver.next_deadline(now, end))

    hazards = []
    for event in events:
        if event.unsafe_until_ms is None:
            continue
        stop = min(end, event.unsafe_until_ms)
        observed = event.observed_ms
        direct = []
        for i, (begin, session, generation, route) in enumerate(receiver.transitions):
            transition_end = (receiver.transitions[i + 1][0]
                              if i + 1 < len(receiver.transitions) else end)
            start_ms = max(begin, event.at_ms)
            end_ms = min(transition_end, stop)
            if route == "direct" and session == event.session and start_ms < end_ms:
                direct.append({
                    "start_ms": start_ms, "end_ms": end_ms,
                    "session": session, "generation": generation,
                })
        hazards.append({
            "event": event.label,
            "actual_interval_ms": [event.at_ms, stop],
            "unobserved_unsafe_interval_ms": [event.at_ms, min(stop, observed)]
            if observed is not None and observed > event.at_ms
            else [event.at_ms, stop] if observed is None else None,
            "active_while_unsafe": direct,
        })
    return receiver, results, hazards


ROOM = Session("room1", "vrchat", "wrld_demo:instance-1")
ROOM2 = Session("room2", "vrchat", "wrld_demo:instance-2")
CALL = Session("discord1", "discord")
CALL2 = Session("discord2", "discord")


def _roster(keys: str = "ABCD", *, access: str = "friends+") -> Roster:
    assert ROOM.instance is not None
    return Roster(ROOM.instance, access, frozenset(f"usr_{key}" for key in keys))


def _ready_group(session: Session, keys: str, at: int = 0) -> list[Event]:
    events = [_event(at, session, "local Self idle", Ready(LOCAL))]
    for key in keys:
        if key != LOCAL:
            events.extend([
                _event(at, session, f"authenticate {key}", Link(key, f"usr_{key}")),
                _event(at, session, f"Self idle {key}", Ready(key)),
            ])
    return events


def _heartbeats(session: Session, keys: str, at: int) -> list[Event]:
    return [_event(at, session, f"heartbeat {key}", Ready(key)) for key in keys]


def _shared() -> tuple[Receiver, list, list]:
    events = [
        _event(0, ROOM, "startup current-instance observation", _roster()),
        *_ready_group(ROOM, "ABC"),
        _event(250, ROOM, "authenticate D", Link("D", "usr_D")),
        _event(350, ROOM, "D idle readiness", Ready("D"), delay=150),
        _event(1200, ROOM, "publish in room1", Publish(1)),
        *_heartbeats(ROOM, "BCD", 2300),
        _event(2950, ROOM, "refresh roster", _roster()),
        _event(3500, ROOM, "B connection loss", Link("B", "usr_B", connected=False),
               delay=500, until=4750),
        *_heartbeats(ROOM, "CD", 4300),
        _event(4750, ROOM, "B reconnect", Link("B", "usr_B"), delay=100),
        _event(4800, ROOM, "fresh B readiness after reconnect", Ready("B"), delay=200),
        _event(5100, ROOM, "no publication before stabilization", Publish(2)),
        _event(5600, ROOM, "publish after recovery", Publish(3)),
        _event(6100, ROOM, "refresh roster", _roster()),
        *_heartbeats(ROOM, "BCD", 6500),
        _event(6600, ROOM, "move to another instance of same world", ROOM2,
               delay=400, until=7500),
        _event(6700, ROOM, "publish before move is observed", Publish(3)),
        _event(7000, ROOM, "reject room1 publication after move observation", Publish(3)),
        _event(6900, ROOM, "late room1 roster", _roster(), delay=250),
        _event(6950, ROOM, "late room1 readiness", Ready("B"), delay=300),
    ]
    return _replay(ROOM, events, 7500)


def trace() -> list[Transition]:
    return _shared()[0].transitions


def _room_change() -> tuple[Receiver, list, list]:
    assert ROOM2.instance is not None
    events = [
        *_ready_group(ROOM, "AB"),
        _event(0, ROOM, "observe original exact instance", _roster("AB")),
        _event(750, ROOM, "move to another instance of same world", ROOM2,
               delay=250, until=2000),
        _event(1050, ROOM2, "observe new exact instance", replace(_roster("AB"),
                                                                 instance=ROOM2.instance)),
        _event(1080, ROOM2, "ready report without new-session connection proof", Ready("B")),
        *_ready_group(ROOM2, "AB", at=1100),
        _event(700, ROOM, "late sample cannot restore old session", ROOM, delay=1000),
        _event(1750, ROOM, "old-room source after new room activation", Publish(1)),
        _event(1750, ROOM2, "new-room source", Publish(3)),
    ]
    return _replay(ROOM, events, 2000)


def _rekey() -> tuple[Receiver, list, list]:
    events = [
        *_ready_group(ROOM, "AC"),
        _event(0, ROOM, "observe ABC", _roster("ABC")),
        _event(0, ROOM, "authenticate B1 for usr_B", Link("B1", "usr_B")),
        _event(0, ROOM, "B1 readiness", Ready("B1")),
        _event(700, ROOM, "B1 disconnects", Link("B1", "usr_B", connected=False),
               delay=50, until=1100),
        _event(680, ROOM, "late B1 link cannot undo disconnect", Link("B1", "usr_B"), delay=110),
        _event(675, ROOM, "late B1 readiness", Ready("B1"), delay=315),
        _event(800, ROOM, "unverified B2 binding", Link("B2", "usr_B", binding_verified=False)),
        _event(805, ROOM, "B2 readiness without verified binding", Ready("B2")),
        _event(950, ROOM, "prove B2 binding for usr_B", Link("B2", "usr_B")),
        _event(900, ROOM, "late readiness from before fresh proof", Ready("B2"), delay=60),
        _event(1000, ROOM, "fresh B2 Self failure", Ready("B2", self_health="failed")),
        _event(980, ROOM, "late healthy B2 report", Ready("B2"), delay=70),
        _event(1100, ROOM, "fresh healthy B2 report", Ready("B2")),
        _event(1500, ROOM, "B2 still stabilizing", Publish(3, "B2")),
        _event(1610, ROOM, "fresh source targets B2", Publish(3, "B2")),
        _event(1610, ROOM, "fresh source still targets C", Publish(3, "C")),
        _event(1610, ROOM, "retired B1 cannot receive fresh source", Publish(3, "B1")),
        _event(1700, ROOM, "another live verified key claims usr_B", Link("D", "usr_B")),
        _event(1710, ROOM, "no publication with competing bindings", Publish(3, "B2")),
        _event(1850, ROOM, "competing link disconnects", Link("D", "usr_B", connected=False)),
        _event(2360, ROOM, "fresh source after conflict clears", Publish(5, "B2")),
    ]
    return _replay(ROOM, events, 2450)


def _roster_shrink() -> tuple[Receiver, list, list]:
    events = [
        *_ready_group(ROOM, "ABCD"),
        _event(0, ROOM, "observe ABCD", _roster()),
        _event(800, ROOM, "D disconnects", Link("D", "usr_D", connected=False)),
        _event(950, ROOM, "observe smaller same-instance roster", _roster("ABC")),
        _event(780, ROOM, "departed D has late readiness", Ready("D"), delay=400),
        _event(1300, ROOM, "smaller roster still stabilizing", Publish(3, "C")),
        _event(1500, ROOM, "publish to remaining C", Publish(3, "C")),
        _event(1500, ROOM, "departed D cannot receive fresh source", Publish(3, "D")),
    ]
    return _replay(ROOM, events, 1700)


def _session_watermark() -> tuple[Receiver, list, list]:
    events = [
        *_ready_group(ROOM, "AB"),
        _event(0, ROOM, "observe AB in current exact instance", _roster("AB")),
        _event(600, ROOM, "delayed different-room sample", ROOM2, delay=450),
        _event(900, ROOM, "newer unchanged room observation", ROOM, delay=50),
        _event(1080, ROOM, "fresh B readiness after rejected switch", Ready("B")),
        _event(1100, ROOM, "fresh work stays in current room", Publish(1)),
    ]
    return _replay(ROOM, events, 1200)


def _roster_cases() -> tuple[Receiver, list, list]:
    assert ROOM2.instance is not None
    events = [
        *_ready_group(ROOM, "ABCD"),
        _event(50, ROOM, "incomplete roster", replace(_roster(), complete=False)),
        _event(100, ROOM, "unreliable roster", replace(_roster(), trustworthy=False)),
        _event(200, ROOM, "wrong instance, same world", replace(_roster(),
                                                               instance=ROOM2.instance)),
        _event(300, ROOM, "same headcount, wrong identities", _roster("ABCX")),
        _event(400, ROOM, "same identities but D self-asserts binding",
               Link("D", "usr_D", binding_verified=False)),
        _event(400, ROOM, "otherwise valid roster", _roster()),
        _event(450, ROOM, "D claims binding without session authentication",
               Link("D", "usr_D", authenticated=False)),
        _event(450, ROOM, "unauthenticated readiness", Ready("D")),
        _event(500, ROOM, "D now verified", Link("D", "usr_D")),
        _event(500, ROOM, "fresh D readiness", Ready("D")),
        _event(1200, ROOM, "nonparticipant replaces D", _roster("ABCX"), delay=200, until=1550),
        _event(1550, ROOM, "restore exact roster", _roster()),
        _event(2300, ROOM, "fifth person joins", _roster("ABCDX"), delay=150, until=2600),
        *_heartbeats(ROOM, "BCD", 2350),
        _event(2600, ROOM, "fifth person leaves", _roster()),
        *_heartbeats(ROOM, "BCD", 4650),
        _event(6300, ROOM, "fresh roster after observer silent", _roster()),
    ]
    return _replay(ROOM, events, 7000)


def _outbound() -> tuple[Receiver, list, list]:
    events = [
        *_ready_group(ROOM, "AB"),
        _event(0, ROOM, "two people observed", _roster("AB", access="invite+")),
        _event(700, ROOM, "Self publishes while other Self is idle", Publish(1)),
        _event(800, ROOM, "stop local sharing", Ready(LOCAL, sharing=False)),
        _event(800, ROOM, "old finalized source cannot publish on stop", Publish(1)),
        _event(950, ROOM, "enable sharing", Ready(LOCAL)),
        _event(1500, ROOM, "reject a queued old generation", Publish(1)),
        _event(1510, ROOM, "fresh source publishes", Publish(3)),
        _event(1520, ROOM, "reject a target outside the active group", Publish(3, "C")),
        _event(1600, ROOM, "local Self pipeline fails", Ready(LOCAL, self_health="failed")),
        _event(1600, ROOM, "failed local Self cannot publish", Publish(3)),
        _event(1750, ROOM, "local health recovers to idle", Ready(LOCAL)),
        _event(2300, ROOM, "fresh publication after local Self recovery", Publish(5)),
    ]
    return _replay(ROOM, events, 2400)


def _readiness_loss() -> tuple[Receiver, list, list]:
    events = [
        *_ready_group(ROOM, "AB"),
        _event(0, ROOM, "two people observed", _roster("AB", access="invite")),
        _event(100, ROOM, "delayed positive readiness", Ready("B"), delay=2600),
        _event(700, ROOM, "lost B failure update", Ready("B", self_health="failed"),
               delay=None, until=2800),
        _event(800, ROOM, "very late B failure update", Ready("B", self_health="failed"),
               delay=2400),
        _event(2800, ROOM, "B recovers without reconnect", Ready("B"), delay=200),
        _event(3100, ROOM, "refresh roster", _roster("AB", access="invite")),
        _event(3550, ROOM, "publish after fresh readiness", Publish(3)),
    ]
    return _replay(ROOM, events, 3600)


def _discord() -> tuple[Receiver, list, list]:
    pair = frozenset("AB")
    trio = frozenset("ABC")
    events = [
        *_ready_group(CALL, "AB"),
        _event(0, CALL, "register AB", Registered(pair)),
        _event(100, CALL, "confirm AB", Confirm(pair)),
        _event(800, CALL, "native call moves away and back", None, delay=None, until=1100),
        _event(900, CALL, "cannot infer native call movement", Publish(1)),
        _event(1150, CALL, "B stops sharing", Ready("B", sharing=False), delay=150, until=1500),
        _event(1500, CALL, "B resumes sharing", Ready("B"), delay=50),
        _event(2100, CALL, "publish with same confirmation after recovery", Publish(3)),
        *_ready_group(CALL, "ABC", at=2250),
        _event(2250, CALL, "registered membership changes to ABC", Registered(trio)),
        _event(2350, CALL, "reject prior AB confirmation", Confirm(pair)),
        _event(2450, CALL, "confirm ABC", Confirm(trio)),
        _event(3250, CALL, "new manual Puri session", CALL2),
        *_ready_group(CALL2, "ABC", at=3250),
        _event(3250, CALL2, "register same keys in new session", Registered(trio)),
        _event(3200, CALL, "reject confirmation from old Puri session", Confirm(trio), delay=150),
        _event(3500, CALL2, "confirm new session", Confirm(trio)),
    ]
    return _replay(CALL, events, 4100)


def _result(end: int, replay: tuple[Receiver, list, list]) -> dict:
    receiver, events, hazards = replay
    return {"end_ms": end, "transitions": receiver.transitions, "gates": receiver.gates,
            "events": events, "hazards": hazards}


def run() -> dict:
    return {
        "timing_ms": {"stabilize": STABILIZE_MS, "roster_ttl": ROSTER_TTL_MS,
                      "readiness_ttl": READINESS_TTL_MS},
        "limits": [
            "Receiver A is simulated; outcomes for independent receivers may differ.",
            "A trustworthy, complete exact-instance observation and authenticated, unique "
            "bindings from VRChat account IDs to session Puri keys are inputs, not implemented "
            "or established by display names, key registration or a self-asserted account ID.",
            "The current app scene snapshot exposes only status and participant count.",
            "Source event times are controlled fixture inputs, not synchronized peer clocks; "
            "a real readiness protocol still needs receiver-verifiable freshness and link proof.",
            "Hazards are fixture truth, not receiver inputs. Intervals are half-open. A timeout "
            "can stop direct output without observing the lost update or its underlying cause.",
            "Discord's completeness and native call movements are not observable. The user "
            "must stop or reconfigure sharing if actual call coverage changes.",
            "No game, Discord, transport, service, media, captions, or real deadlines were tested.",
        ],
        "scenarios": {
            "delivery": _result(7500, _shared()),
            "vrchat_roster": _result(7000, _roster_cases()),
            "vrchat_room_change": _result(2000, _room_change()),
            "vrchat_rekey": _result(2450, _rekey()),
            "vrchat_roster_shrink": _result(1700, _roster_shrink()),
            "vrchat_session_watermark": _result(1200, _session_watermark()),
            "manual_invitation_public": _result(600, _replay(ROOM, [
                *_ready_group(ROOM, "AB"),
                _event(0, ROOM, "public instance despite connected invitation",
                       _roster("AB", access="public")),
            ], 600)),
            "too_few": _result(600, _replay(ROOM, [
                *_ready_group(ROOM, "A"),
                _event(0, ROOM, "isolated local user", _roster("A")),
            ], 600)),
            "outbound": _result(2400, _outbound()),
            "readiness_loss": _result(3600, _readiness_loss()),
            "discord": _result(4100, _discord()),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
