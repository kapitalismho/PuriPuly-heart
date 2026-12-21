from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import replace
from itertools import combinations

import pytest

from puripuly_heart.core.peer_sharing.contracts import RoomObservation, SourceUnit
from puripuly_heart.core.peer_sharing.invitation import (
    contains_invitation,
    decode_invitation,
    encode_invitation,
)
from puripuly_heart.core.peer_sharing.session import (
    Original,
    Outbound,
    Route,
    SharingSession,
    Topic,
    WireRevoked,
)


def key(name):
    return hashlib.sha256(name.encode()).hexdigest()


def member(name):
    return f"usr_{name}"


def observation(own, names, instance="wrld_x:1~friends(usr_z)", eligible=True):
    return RoomObservation(instance, frozenset(map(member, names)), member(own), eligible)


def unit(uid="u1", text="  同じ。", *, gemini=False):
    return SourceUnit(
        uid, text, None if gemini else 0.43, None if gemini else "silence", 0.4, gemini
    )


def preview(uid="u1", text="partial", attempt=1):
    return SourceUnit(uid, text, None, None, 0.0, False, "preview", attempt)


def cancel(uid="u1", attempt=1):
    return SourceUnit(uid, "", None, None, 0.0, False, "cancel", attempt)


class Network:
    def __init__(self, names):
        self.now = 0.0
        self.wall = 10_000.0
        self.clients = {
            name: SharingSession(clock=lambda: self.now, wall_clock=lambda: self.wall)
            for name in names
        }
        self.names = {key(name): name for name in names}
        self.inbox = deque()
        self.wire = []
        self.originals = []
        self.revoked = []
        self.links = 0
        for name, client in self.clients.items():
            client.set_local_key(key(name))

    def enqueue(self, name, events):
        for event in events:
            if isinstance(event, Outbound):
                dest = self.names[event.peer]
                self.inbox.append((name, dest, event.frame))
                self.wire.append((name, dest, event))
            if isinstance(event, Original):
                self.clients[name].original_admitted(event.value)
                self.originals.append((name, event.value))
            if isinstance(event, WireRevoked):
                self.revoked.append((name, event.peer))

    def flush(self):
        for _ in range(2048):
            if not self.inbox:
                return
            source, dest, frame = self.inbox.popleft()
            self.deliver(source, dest, frame)
        pytest.fail("control exchange did not converge")

    def deliver(self, source, dest, frame):
        self.enqueue(dest, self.clients[dest].receive(key(source), frame))

    def apply(self, name, events):
        self.enqueue(name, events)
        self.flush()

    def connect(self, a, b):
        self.links += 1
        binding = hashlib.sha512(str(self.links).encode()).hexdigest()
        self.enqueue(a, self.clients[a].connected(key(b), binding))
        self.enqueue(b, self.clients[b].connected(key(a), binding))
        self.flush()

    def disconnect(self, a, b):
        self.enqueue(a, self.clients[a].disconnected(key(b)))
        self.enqueue(b, self.clients[b].disconnected(key(a)))
        self.flush()

    def auto(self, names, *, instance="wrld_x:1~friends(usr_z)", missing=()):
        for name, client in self.clients.items():
            self.enqueue(name, client.observe_room(observation(name, names, instance)))
            self.enqueue(name, client.enable_auto())
            self.enqueue(name, client.set_ready(True))
        for a, b in combinations(self.clients, 2):
            if (a, b) not in missing:
                self.connect(a, b)
        self.step(4)

    def step(self, n=1, *, paused=()):
        for _ in range(n):
            self.now += 0.5
            self.wall += 0.5
            for name, client in self.clients.items():
                if name not in paused:
                    self.enqueue(name, client.tick())
            self.flush()

    def say(self, name, source):
        client = self.clients[name]
        self.apply(name, client.publish(client.scope, source))


@pytest.mark.parametrize(
    ("names", "kind"),
    [
        ("ab", "hidden(usr_z)"),
        ("abc", "friends(usr_z)"),
        ("abcd", "private(usr_z)~canRequestInvite"),
        ("ab", "private(usr_z)"),
    ],
)
def test_eligible_groups_deliver_exact_units_without_generation_churn(names, kind):
    lab = Network(names)
    lab.auto(names, instance=f"wrld_w:9~{kind}")
    assert len({c.topic for c in lab.clients.values()}) == 1
    assert all(c.direct and c.can_publish for c in lab.clients.values())
    generations = {n: c.generation for n, c in lab.clients.items()}
    lab.wire.clear()
    lab.step(4)
    assert {n: c.generation for n, c in lab.clients.items()} == generations
    assert all(e.frame.keys() == {"type", "generation"} and not e.sensitive for _, _, e in lab.wire)
    source = unit(gemini=True)
    for name in names:
        lab.say(name, source)
        lab.say(name, source)
    for name, client in lab.clients.items():
        arrivals = [o for dest, o in lab.originals if dest == name]
        assert sorted(o.sender for o in arrivals) == sorted(member(n) for n in names if n != name)
        assert all(
            (o.session, o.generation, o.unit) == (client.session, client.generation, source)
            for o in arrivals
        )
    lab.say("a", unit("u2", source.text, gemini=True))
    assert [o.unit.unit_id for n, o in lab.originals if n == "b" and o.sender == member("a")] == [
        "u1",
        "u2",
    ]
    assert all(e.sensitive for _, _, e in lab.wire if e.frame["type"] == "original")


def test_receive_routes_are_independent_of_sender_route_and_preserve_healthy_links():
    lab = Network("abcd")
    lab.auto("abcd", missing=(("a", "b"),))
    assert [c.direct for c in lab.clients.values()] == [False, False, True, True]
    assert all(c.can_publish for c in lab.clients.values())
    lab.say("a", unit())
    assert [n for n, _ in lab.originals] == ["c", "d"]
    lab.connect("a", "b")
    lab.step(4)
    assert all(c.direct for c in lab.clients.values())
    lab.disconnect("c", "d")
    assert [c.direct for c in lab.clients.values()] == [True, True, False, False]
    lab.say("d", unit("u2"))
    assert [n for n, o in lab.originals if o.unit.unit_id == "u2"] == ["a", "b"]


def test_heartbeat_expiration_checks_on_admission_and_outbound_then_recovers():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    last_beat = lab.now
    old_generation = b.generation
    lab.now = last_beat + 1.49
    lab.say("a", unit("old"))
    assert b.direct and b.generation == old_generation
    original = next(e.frame for _, _, e in lab.wire if e.frame["type"] == "original")
    lab.now = last_beat + 1.5
    assert not a.can_publish
    assert not any(
        isinstance(e, Outbound) and e.frame["type"] == "original"
        for e in a.publish(a.scope, unit("lost"))
    )
    events = b.receive(key("a"), {**original, "id": "late"})
    assert any(isinstance(e, Route) and not e.direct for e in events)
    assert not any(isinstance(e, Original) for e in events)
    lab.apply("b", events)
    lab.step(6)
    assert b.direct and b.generation > old_generation
    assert not any(isinstance(e, Original) for e in b.receive(key("a"), original))
    lab.say("a", unit("new"))
    assert [o.unit.unit_id for _, o in lab.originals] == ["old", "new"]


@pytest.mark.parametrize(
    "change", ["fifth", "unresolved", "mismatch", "public", "group", "unknown"]
)
def test_unusable_room_observation_revokes_without_waiting_for_tick(change):
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    scope = a.scope
    current = observation("a", "ab")
    rooms = {
        "fifth": observation("a", "abcde"),
        "unresolved": RoomObservation(current.instance, current.members, None, True),
        "mismatch": observation("x", "ab"),
        "public": observation("a", "ab", "wrld_x:2", False),
        "group": observation("a", "ab", "wrld_x:2~group(grp_x)", False),
        "unknown": None,
    }
    lab.apply("a", a.observe_room(rooms[change]))
    assert not (a.can_publish or a.direct or b.can_publish or b.direct)
    assert a.scope is None and a.topic is None
    assert not a.publish(scope, unit())
    lab.apply("a", a.observe_room(current))
    lab.apply("a", a.set_ready(True))
    lab.step(4)
    assert a.direct and b.direct and a.scope != scope
    assert not a.publish(scope, unit())


def test_roster_lag_changes_topic_and_scope_without_activating_on_a_subset():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    old_session, old_scope, old_topic = a.session, a.scope, a.topic
    lab.apply("a", a.observe_room(observation("a", "abc")))
    lab.apply("a", a.set_ready(True))
    assert a.topic != old_topic and a.session == old_session and a.scope != old_scope
    assert not a.direct and not b.direct and not a.can_publish and not b.can_publish
    lab.apply("b", b.observe_room(observation("b", "abc")))
    lab.apply("b", b.set_ready(True))
    lab.step(4)
    assert a.topic == b.topic and not a.direct and not b.direct
    for n, c in lab.clients.items():
        lab.apply(n, c.observe_room(observation(n, "ab")))
        lab.apply(n, c.set_ready(True))
    assert a.topic == old_topic and a.scope != old_scope and a.session == old_session
    lab.step()
    assert not a.direct
    lab.step(4)
    assert a.direct and b.direct


def test_proof_is_bound_to_actual_stream_sender_identity_and_consecutive_scope():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    hello = next(
        e.frame for n, _, e in reversed(lab.wire) if n == "a" and e.frame["type"] == "hello"
    )
    original_scope, receive_room = a.scope, a.session
    lab.disconnect("a", "b")
    lab.connect("a", "b")
    lab.step(3)
    assert b.direct
    for altered in (hello, {**hello, "member": "usr_c"}, {**hello, "v": 1}):
        lab.apply("b", b.receive(key("a"), altered))
        assert not b.direct and not b.can_publish
    for instance in ("wrld_y:1~friends(usr_z)", "wrld_x:1~friends(usr_z)"):
        lab.apply("a", a.observe_room(observation("a", "ab", instance)))
    assert a.scope != original_scope and a.session != receive_room
    lab.apply("a", a.set_ready(True))
    lab.step(4)
    assert a.direct and b.direct
    assert not a.publish(original_scope, unit())


def test_two_authenticated_keys_claiming_one_vr_id_cannot_receive_originals():
    lab = Network("abx")
    a, b, x = lab.clients.values()
    for n, c in lab.clients.items():
        c.observe_room(observation("b" if n == "x" else n, "ab"))
        c.enable_auto()
        c.set_ready(True)
    lab.connect("a", "b")
    lab.step(4)
    assert a.direct and a.can_publish
    lab.connect("a", "x")
    lab.step(4)
    assert not a.direct and not a.can_publish and not b.direct and not x.direct
    lab.say("a", unit())
    assert not lab.originals
    lab.disconnect("a", "x")
    lab.step(4)
    assert a.direct and a.can_publish and b.direct


def test_remote_readiness_and_retries_do_not_publish_past_fallback_or_stop():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    old_scope, old_room = a.scope, a.session
    lab.say("a", unit())
    original = next(e.frame for _, _, e in lab.wire if e.frame["type"] == "original")
    lab.apply("b", b.receive(key("a"), original))
    assert len(lab.originals) == 1
    lab.apply("a", a.set_ready(False))
    assert not a.can_publish and not b.direct
    lab.step(4)
    assert a.direct and not b.direct and b.can_publish and not a.can_publish
    assert [peer for n, peer in lab.revoked if n == "a"] == [key("b")]
    lab.say("b", unit("ready"))
    assert [(n, o.unit.unit_id) for n, o in lab.originals] == [("b", "u1"), ("a", "ready")]
    lab.apply("a", a.set_ready(True))
    lab.step(4)
    assert a.can_publish and b.direct
    lab.apply("b", b.receive(key("a"), {**original, "generation": b.generation}))
    assert len(lab.originals) == 2
    lab.apply("a", a.stop())
    assert a.session == old_room and not b.direct and not b.can_publish
    assert not a.publish(old_scope, unit("late"))
    lab.apply("a", a.enable_auto())
    lab.apply("a", a.set_ready(True))
    lab.step(4)
    assert a.direct and b.direct and a.scope != old_scope
    lab.say("a", unit("next"))
    assert lab.originals[0][1].run == lab.originals[-1][1].run


def register_manual(lab, names="ab"):
    for client in lab.clients.values():
        client.observe_room(None, vrchat_required=False)
    group, events = lab.clients["a"].create_manual(ttl_s=60)
    lab.enqueue("a", events)
    for n in names[1:]:
        lab.enqueue(n, lab.clients[n].join_manual(group))
    for a, b in combinations(names, 2):
        lab.connect(a, b)
    return group


def settle(lab, names):
    for n in names:
        lab.apply(n, lab.clients[n].set_ready(True))
    lab.step(4)


def test_invitation_admits_members_directly_and_a_brief_loss_keeps_them():
    lab = Network("abc")
    group = register_manual(lab)
    a, b, c = lab.clients.values()
    assert a.topic == b.topic and set(a.manual_members) == {key("b")}
    assert not a.direct and not b.direct
    settle(lab, "ab")
    assert a.direct and b.direct
    lab.say("a", unit())
    assert lab.originals[0][1].sender == key("a")
    lab.disconnect("a", "b")
    assert set(a.manual_members) == {key("b")} and not a.direct
    lab.connect("a", "b")
    lab.step(4)
    assert a.direct and b.direct
    lab.apply("c", c.join_manual(group))
    lab.connect("a", "c")
    lab.connect("b", "c")
    assert not a.direct and not b.direct
    assert set(a.manual_members) == {key("b"), key("c")}
    settle(lab, "abc")
    assert all(client.direct for client in lab.clients.values())
    lab.say("c", unit("manual"))
    assert {n for n, o in lab.originals if o.unit.unit_id == "manual"} == {"a", "b"}
    old_session = a.session
    lab.apply("a", a.stop())
    assert not a.direct and not b.direct and a.scope is None and a.session == old_session
    _, events = a.create_manual()
    lab.apply("a", events)
    assert not b.direct and not a.direct and not a.manual_members and a.session != old_session
    lab.apply("a", a.join_manual(group))
    assert a.topic is None


def test_manual_fifth_member_stops_direct_delivery():
    lab = Network("abcde")
    group = register_manual(lab, "abcd")
    settle(lab, "abcd")
    a = lab.clients["a"]
    assert a.direct
    lab.apply("e", lab.clients["e"].join_manual(group))
    lab.connect("a", "e")
    assert not a.can_publish and not a.direct and a.scope is None
    lab.apply("a", a.set_ready(True))
    assert a.scope is None


def test_remaining_members_continue_after_one_leaves():
    lab = Network("abc")
    register_manual(lab, "abc")
    settle(lab, "abc")
    a, b, c = lab.clients.values()
    assert a.direct and b.direct and c.direct
    lab.apply("c", c.stop())
    assert set(a.manual_members) == {key("b")} and set(b.manual_members) == {key("a")}
    settle(lab, "ab")
    assert a.direct and b.direct
    lab.say("a", unit("after"))
    assert [n for n, o in lab.originals if o.unit.unit_id == "after"] == ["b"]


def test_member_gone_for_a_minute_no_longer_holds_the_group_on_game_audio():
    lab = Network("abc")
    group = register_manual(lab, "abc")
    settle(lab, "abc")
    a, b, c = lab.clients.values()
    lab.disconnect("a", "c")
    lab.disconnect("b", "c")
    lab.step(118)
    assert set(a.manual_members) == {key("b"), key("c")} and not a.direct
    lab.step(4)
    assert set(a.manual_members) == {key("b")}
    settle(lab, "ab")
    assert a.direct and b.direct
    lab.apply("c", c.join_manual(group))
    lab.connect("a", "c")
    lab.connect("b", "c")
    settle(lab, "abc")
    assert all(client.direct for client in lab.clients.values())


def pass_time(lab, seconds):
    lab.now += seconds
    lab.wall += seconds


def test_manual_group_outlives_its_invitation_until_left_alone_for_ten_minutes():
    lab = Network("abc")
    group = register_manual(lab)
    settle(lab, "ab")
    a, b, c = lab.clients.values()
    lab.step(240)
    assert a.direct and b.direct and a.can_publish
    lab.apply("c", c.join_manual(group))
    assert c.topic is None and not c.enabled
    lab.apply("a", a.join_manual(group))
    assert a.direct and a.topic is not None
    lab.disconnect("a", "b")
    pass_time(lab, 599)
    lab.step()
    assert a.topic is not None
    lab.connect("a", "b")
    settle(lab, "ab")
    assert a.direct and b.direct
    lab.disconnect("a", "b")
    old_scope = a.scope
    pass_time(lab, 600)
    assert not a.can_publish
    expires = a.publish(old_scope, unit())
    assert a.topic is None and not a.enabled
    assert any(isinstance(e, Topic) and e.topic is None for e in expires)
    lab.apply("a", a.join_manual(group))
    assert a.topic is None


def test_reinvitation_keeps_the_group_and_admits_a_late_member():
    lab = Network("abc")
    group = register_manual(lab)
    settle(lab, "ab")
    a, b, c = lab.clients.values()
    lab.step(240)
    fresh = b.reinvite()
    assert (fresh.secret, fresh.session) == (group.secret, group.session)
    assert fresh.expires_at == lab.wall + 30 * 60
    lab.apply("a", a.join_manual(fresh))
    assert a.direct and b.direct
    lab.apply("c", c.join_manual(fresh))
    lab.connect("a", "c")
    lab.connect("b", "c")
    assert set(a.manual_members) == {key("b"), key("c")}
    settle(lab, "abc")
    assert all(client.direct for client in lab.clients.values())
    assert lab.clients["c"].reinvite() is not None
    lab.apply("a", a.stop())
    assert a.reinvite() is None


def test_manual_in_vrchat_requires_observed_instance_and_verified_vr_id_not_only_keys():
    lab = Network("ab")
    a, b = lab.clients.values()
    group, _ = a.create_manual()
    b.join_manual(group)
    assert a.topic is None and b.topic is None
    lab.connect("a", "b")
    for n, client in lab.clients.items():
        lab.apply(n, client.observe_room(observation(n, "ab"), vrchat_required=False))
    settle(lab, "ab")
    assert a.direct and b.direct
    lab.say("a", unit())
    assert lab.originals[0][1].sender == member("a")
    lab.apply("a", a.observe_room(observation("a", "abc"), vrchat_required=False))
    assert a.scope is None and not a.direct and not b.direct
    lab.apply("a", a.observe_room(observation("a", "ab", "wrld_x:9", False), vrchat_required=False))
    assert a.topic is None
    lab.apply("a", a.observe_room(None))
    assert a.topic is None and a.scope is None


def test_established_former_neighbor_cannot_read_next_room_identity_or_reflect_proof():
    lab = Network("abc")
    lab.auto("ab", missing=(("a", "c"), ("b", "c")))
    a, b, c = lab.clients.values()
    assert a.direct and b.direct
    lab.wire.clear()
    instance = "wrld_next:3~private(usr_owner)"
    members = ("new_a", "new_c")
    lab.apply("a", a.observe_room(observation("new_a", members, instance)))
    lab.apply("a", a.set_ready(True))
    reflected = next(
        e.frame for n, d, e in lab.wire if (n, d, e.frame["type"]) == ("a", "b", "proof")
    )
    lab.apply("a", a.receive(key("b"), reflected))
    assert not a.can_publish and not b.direct
    lab.apply("c", c.observe_room(observation("new_c", members, instance)))
    lab.apply("c", c.set_ready(True))
    lab.connect("a", "c")
    lab.step(4)
    assert a.direct and c.direct
    lab.say("a", unit("private", "new-room speech"))
    assert [(n, o.sender) for n, o in lab.originals] == [("c", "usr_new_a")]
    former = [e.frame for n, d, e in lab.wire if (n, d) == ("a", "b")]
    assert {f["type"] for f in former} <= {"withdraw", "challenge", "proof"}
    assert not any(
        s in json.dumps(former) for s in (instance, "usr_new_a", "usr_new_c", "new-room speech")
    )


@pytest.mark.parametrize("bad", [{"v": 1}, {"member": "usr_outsider"}, {"mac": "0" * 64}])
def test_invalid_current_hello_revokes_proven_authority(bad):
    lab = Network("ab")
    lab.auto("ab")
    a = lab.clients["a"]
    hello = next(e.frame for n, _, e in lab.wire if n == "b" and e.frame["type"] == "hello")
    lab.apply("a", a.receive(key("b"), {**hello, **bad}))
    assert not a.direct and not a.can_publish
    assert ("a", key("b")) in lab.revoked
    lab.say("a", unit())
    assert lab.originals == []


def test_returning_to_same_topic_rejects_previous_stream_proof_and_current_gen_forgery():
    lab = Network("ab")
    lab.auto("ab")
    b = lab.clients["b"]
    lab.say("a", unit())
    replay = [e.frame for n, d, e in lab.wire if (n, d) == ("a", "b")]
    old_session, old_topic = b.session, b.topic
    b.observe_room(observation("b", "ab", "wrld_elsewhere:8~friends(usr_z)"))
    b.observe_room(observation("b", "ab"))
    assert b.topic == old_topic and b.session != old_session
    b.set_ready(True)
    lab.now += 1.2
    for packet in replay:
        if packet["type"] not in ("challenge", "proof", "hello", "state", "heartbeat", "original"):
            continue
        forged = {**packet, "generation": b.generation} if "generation" in packet else packet
        assert not any(isinstance(e, Original) for e in b.receive(key("a"), forged))
    assert not b.direct and not b.can_publish


def test_unrelated_manual_secret_never_registers_even_on_existing_authenticated_link():
    lab = Network("ab")
    a, b = lab.clients.values()
    for c in (a, b):
        c.observe_room(None, vrchat_required=False)
    group, _ = a.create_manual()
    b.create_manual()
    lab.connect("a", "b")
    assert a.topic != b.topic
    assert a.manual_members == b.manual_members == {}
    lab.apply("b", b.join_manual(group))
    assert set(a.manual_members) == {key("b")}
    assert set(b.manual_members) == {key("a")}
    settle(lab, "ab")
    assert a.direct and b.direct


@pytest.mark.parametrize("oversize", ["encoded", "characters"])
def test_size_boundary_is_wire_bytes_and_oversize_final_falls_back_until_cutoff(oversize):
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    lab.say("a", unit("u1", "x"))
    base = next(e.frame for _, _, e in lab.wire if e.frame["type"] == "original")
    size = len(json.dumps(base, ensure_ascii=False, separators=(",", ":")).encode())
    available = 32 * 1024 - size + 1
    exact = "한" * (available // 3) + "x" * (available % 3)
    lab.say("a", unit("u2", exact))
    assert lab.originals[-1][1].unit.text == exact and a.ready
    lab.say("a", unit("u3", exact + "x" if oversize == "encoded" else "x" * (32 * 1024 + 1)))
    lab.apply("a", a.set_ready(True))
    lab.step(3)
    assert [o.unit.unit_id for _, o in lab.originals] == ["u1", "u2"]
    assert not a.ready and not a.can_publish and not b.direct
    lab.say("b", unit("reverse"))
    assert lab.originals[-1][1].unit.unit_id == "reverse" and a.direct
    lab.apply("a", a.stop())
    lab.apply("a", a.enable_auto())
    lab.apply("a", a.set_ready(True))
    lab.step(4)
    lab.say("a", unit("fresh"))
    assert lab.originals[-1][1].unit.unit_id == "fresh" and b.direct


def test_malformed_current_unit_drops_direct_without_disrupting_route_for_stale_unit():
    lab = Network("ab")
    lab.auto("ab")
    b = lab.clients["b"]
    lab.say("a", unit())
    frame = next(e.frame for _, _, e in lab.wire if e.frame["type"] == "original")
    bad = {**frame, "id": "bad", "delay": -1}
    lab.apply("b", b.receive(key("a"), {**bad, "generation": b.generation - 1}))
    assert b.direct
    lab.apply("b", b.receive(key("a"), bad))
    assert not b.direct and not lab.clients["a"].can_publish
    assert [o.unit.unit_id for _, o in lab.originals] == ["u1"]


def test_current_manual_enrollment_retains_link_until_the_member_leaves():
    lab = Network("abc")
    group = register_manual(lab)
    a, b, c = lab.clients.values()
    lab.connect("a", "c")
    assert a.retains_link(key("b")) and not a.retains_link(key("c")) and not a.direct
    lab.apply("b", b.stop())
    assert not a.retains_link(key("b")) and key("b") not in a.manual_members
    lab.apply("c", c.join_manual(group))
    assert a.retains_link(key("c")) and not a.direct


def test_current_verified_room_claim_retains_link_through_idle_but_not_room_move():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    lab.apply("b", b.set_ready(False))
    assert a.retains_link(key("b")) and not a.direct
    lab.apply("b", b.observe_room(observation("b", "bc")))
    assert not a.retains_link(key("b"))


def test_preview_cancel_retry_and_final_share_identity_in_order():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    lab.wire.clear()
    lab.originals.clear()
    sources = [
        preview("u1", " partial ", 1),
        cancel("u1", 1),
        preview("u1", "more", 2),
        cancel("u1", 2),
        unit("u1", " authoritative "),
    ]
    for source in sources:
        assert a.ready and b.direct
        lab.say("a", source)
    arrivals = [original for name, original in lab.originals if name == "b"]
    assert [
        (arrival.unit.unit_id, arrival.unit.stage, arrival.unit.attempt, arrival.unit.text)
        for arrival in arrivals
    ] == [
        ("u1", "preview", 1, " partial "),
        ("u1", "cancel", 1, ""),
        ("u1", "preview", 2, "more"),
        ("u1", "cancel", 2, ""),
        ("u1", "final", 0, " authoritative "),
    ]
    frames = [
        event.frame
        for source, _, event in lab.wire
        if source == "a" and event.frame["type"] == "original"
    ]
    assert [(frame["stage"], frame["attempt"]) for frame in frames] == [
        ("preview", 1),
        ("cancel", 1),
        ("preview", 2),
        ("cancel", 2),
        ("final", 0),
    ]
    assert all(event.sensitive for _, _, event in lab.wire if event.frame["type"] == "original")
    lab.say("a", unit("u1", " duplicate final "))
    assert len([name for name, _ in lab.originals if name == "b"]) == 5


def test_final_confirms_after_lost_preview_and_cancel():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    lab.originals.clear()
    assert a.publish(a.scope, preview("u1", "lost", 1))
    assert a.publish(a.scope, cancel("u1", 1))
    lab.say("a", unit("u1", "authoritative"))
    arrivals = [original for name, original in lab.originals if name == "b"]
    assert [(o.unit.unit_id, o.unit.stage, o.unit.text) for o in arrivals] == [
        ("u1", "final", "authoritative")
    ]


def test_oversized_or_malformed_optional_preview_does_not_fall_back_or_consume_id():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    lab.originals.clear()
    malformed = SourceUnit("u1", "partial", 0.2, "silence", 0.0, False, "preview", 1)
    for source in (preview("u1", "x" * (32 * 1024 + 1), 1), malformed):
        events = a.publish(a.scope, source)
        assert not any(
            isinstance(event, Outbound) and event.frame["type"] == "original" for event in events
        )
        lab.apply("a", events)
        assert a.ready and a.can_publish and b.direct
    lab.say("a", unit("u1", "authoritative"))
    assert [(o.unit.unit_id, o.unit.stage) for name, o in lab.originals if name == "b"] == [
        ("u1", "final")
    ]


def test_preview_requires_listen_current_generation_and_authenticated_scope():
    lab = Network("ab")
    lab.auto("ab")
    a, b = lab.clients.values()
    lab.originals.clear()
    lab.say("a", preview("u1", "partial", 1))
    frame = next(
        event.frame
        for source, _, event in reversed(lab.wire)
        if source == "a" and event.frame["type"] == "original"
    )
    assert len(lab.originals) == 1
    for altered in (
        {**frame, "session": "other"},
        {**frame, "sender": "usr_c"},
        {**frame, "run": "0" * 32},
    ):
        events = b.receive(key("a"), altered)
        assert not any(isinstance(event, Original) for event in events)
    stale = {**frame, "generation": b.generation - 1, "id": "stale"}
    assert not any(isinstance(event, Original) for event in b.receive(key("a"), stale))
    lab.apply("b", b.set_receive_available(False))
    lab.step(2)
    assert not b.direct
    assert not any(
        isinstance(event, Original) for event in b.receive(key("a"), {**frame, "id": "listen-off"})
    )
    lab.apply("b", b.set_receive_available(True))
    lab.step(4)
    assert b.direct
    lab.say("a", preview("u2", "partial", 1))
    fresh = next(
        event.frame
        for source, _, event in reversed(lab.wire)
        if source == "a" and event.frame["type"] == "original"
    )
    assert len(lab.originals) == 2
    events = b.receive(key("a"), {**fresh, "gap": 0.2})
    assert not any(isinstance(event, Original) for event in events)
    lab.apply("b", events)
    assert not b.direct and not a.can_publish


def test_pasted_invitation_text_joins_the_group_and_damage_is_refused():
    lab = Network("ab")
    a, b = lab.clients.values()
    for client in (a, b):
        client.observe_room(None, vrchat_required=False)
    group, _ = a.create_manual()
    text = encode_invitation(group)
    assert text.isalnum()
    assert contains_invitation(f"join me: {text} !")
    assert contains_invitation(f"{text[:9]}\n{text[9:]}") and contains_invitation(text[:80])
    assert not contains_invitation("PuriPuly is a lovely translator and we use it every day " * 4)
    pasted = decode_invitation(f"  {text[:20]}\n{text[20:]} ")
    lab.apply("b", b.join_manual(pasted))
    lab.connect("a", "b")
    settle(lab, "ab")
    assert a.direct and b.direct
    flipped = text[:20] + ("A" if text[20] != "A" else "B") + text[21:]
    old = encode_invitation(replace(group, version=1))
    for bad in ("", "PURI", "hello", text[:-3], text[5:], flipped, "PURI한글", old):
        assert decode_invitation(bad) is None


def test_manual_invitation_requires_current_wire_version():
    lab = Network("ab")
    for client in lab.clients.values():
        client.observe_room(None, vrchat_required=False)
    group, _ = lab.clients["a"].create_manual(ttl_s=60)
    assert group.version == 2
    lab.apply("b", lab.clients["b"].join_manual(replace(group, version=1)))
    assert lab.clients["b"].topic is None and not lab.clients["b"].enabled
