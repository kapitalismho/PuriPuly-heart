"""Write what Direct Link does in the Python version to protocol/values/link.

python scripts/protocol/export_link.py            write every file
python scripts/protocol/export_link.py --check    compare with the files already there

wire.json         packed fields, digests and proofs, and which original a frame carries
invitations.json  invitations, what is read from a text, and which texts contain one
sessions.json     one person among others in many orders: what is sent, told and shown
held.json         game audio kept while originals arrive, and what is heard of it afterwards
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import random
import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/link"
sys.path[:0] = [str(ROOT / "src")]

from puripuly_heart.app.services.peer_sharing import PeerSharingRuntime  # noqa: E402
from puripuly_heart.core.audio.format import AudioCaptureSpan  # noqa: E402
from puripuly_heart.core.peer_sharing import _wire, session  # noqa: E402
from puripuly_heart.core.peer_sharing.contracts import RoomObservation, SourceUnit  # noqa: E402
from puripuly_heart.core.peer_sharing.invitation import (  # noqa: E402
    contains_invitation,
    decode_invitation,
    encode_invitation,
)
from puripuly_heart.core.peer_sharing.recovery import PeerRecoveryAudio  # noqa: E402

POOL = 200
STEPS = 110
SESSION_BYTES = 300_000
HELD_BYTES = 50_000
TEXTS = (
    "Good morning.",
    "좋은 아침이에요",
    "絵文字 😀 です。",
    ' "quoted" \\ \t tab ',
    "naïve\u2028line\x7f",
)


class Dice:
    def __init__(self, seed: bytes) -> None:
        self.seed = seed
        self.rolls = 0

    def token_bytes(self, count: int) -> bytes:
        self.rolls += 1
        packed = json.dumps(["puripuly-source", 1, str(self.rolls)], separators=(",", ":"))
        return hmac.digest(self.seed, packed.encode(), "sha256")[:count]

    def token_hex(self, count: int) -> str:
        return self.token_bytes(count).hex()


def wire() -> dict[str, Any]:
    fields = [
        ["topic", "wrld_1:2~group(3)", ["usr_a", "usr_b"]],
        ["roster proof", []],
        *[[text, [text, "usr_x"]] for text in TEXTS],
        ["\b\f\n\r\x00\x1f/<>&", "\ud7ff\uffff\U0010ffff"],
    ]
    secret, binding = bytes(range(32)), bytes(range(64))
    packed = [
        {
            "fields": row,
            "packed": _wire.packed(*row).decode(),
            "digest": _wire.digest(*row).hex(),
            "derived": _wire.derive(secret, *row).hex(),
            "proof": _wire.proof(secret, binding, *row),
        }
        for row in fields
    ]
    whole = {
        "id": "a",
        "text": "Hi.",
        "gap": 0.5,
        "seal": "silence",
        "delay": 1,
        "estimated": False,
    }
    changes: list[dict[str, Any]] = [
        {},
        {"gap": None},
        {"seal": "decay", "delay": 0.0625},
        {"gap": None, "seal": None, "estimated": True},
        {"gap": 1, "seal": None, "estimated": True},
        {"seal": None},
        {"seal": "pause"},
        {"estimated": 1},
        {"estimated": None},
        {"gap": -0.5},
        {"gap": "1"},
        {"gap": True},
        {"delay": True},
        {"delay": None},
        {"delay": -1},
        {"delay": 86400},
        {"text": ""},
        {"text": " \t\u3000\x1c"},
        {"text": "\u200b"},
        {"text": 3},
        {"text": "a" * 32768},
        {"text": "a" * 32769},
        {"id": ""},
        {"id": "i" * 256},
        {"id": "😀" * 256},
        {"id": "i" * 257},
        {"id": None},
        {"more": [1]},
    ]
    units = []
    for change in changes:
        frame = {**whole, **change}
        unit = _wire.parse_unit(frame)
        units.append({"frame": frame, "unit": None if unit is None else _wire.unit_fields(unit)})
    for name in whole:
        frame = {key: value for key, value in whole.items() if key != name}
        assert _wire.parse_unit(frame) is None
        units.append({"frame": frame, "unit": None})
    return {"packed": packed, "units": units}


def invitations() -> dict[str, Any]:
    group = session.ManualGroup(bytes(range(7, 39)), bytes(range(16)).hex(), 1_700_000_123.75)
    code = encode_invitation(group)
    spaced = " ".join(code[at : at + 9] for at in range(0, len(code), 9))
    other = "B" if code[-1] == "A" else "A"
    body = session.ManualGroup(group.secret, group.session, group.expires_at, 2)
    texts = [
        code,
        code.lower(),
        f"  {spaced}\n",
        code + "=",
        code + "A",
        code[:-1],
        code[:-1] + other,
        code[4:],
        encode_invitation(body),
        f"join {code} now",
        "PURI" + "A" * 100,
        "PURI" + "a" * 100,
        "PURI" + "가" * 100,
        "PURI1" + "A" * 100,
        "PURIPURI" + "A" * 56,
        "",
        "PURI",
        "ＰＵＲＩ" + code[4:],
    ]
    read = []
    for text in texts:
        found = decode_invitation(text)
        read.append(
            {
                "text": text,
                "group": (
                    None
                    if found is None
                    else [found.secret.hex(), found.session, int(found.expires_at)]
                ),
                "contains": contains_invitation(text),
            }
        )
    return {
        "group": [group.secret.hex(), group.session, int(group.expires_at * 1000)],
        "code": code,
        "texts": read,
    }


class Person:
    def __init__(self, world: World, name: str) -> None:
        self.world = world
        self.member = f"usr_{name}"
        self.dice = Dice(hashlib.sha256(f"{world.seed}{name}".encode()).digest())
        self.key = hashlib.sha256(name.encode()).hexdigest()
        self.links: dict[str, deque[dict[str, Any]]] = {}
        self.steps: list[dict[str, Any]] | None = None
        self.shown: Any = None
        self.people: dict[str, Any] = {}
        self.wishes = {"wanted": True, "running": True, "failed": False, "full": False}
        self.network_failed = False
        self.ready = True
        self.units = 0
        session.secrets = self.dice
        self.session = session.SharingSession(
            clock=lambda: world.now, wall_clock=lambda: world.now + 1_000_000
        )

    def act(self, name: str, *values: Any) -> Any:
        session.secrets = self.dice
        own = self.session
        result = None
        match name:
            case "start":
                events = own.enable_auto()
            case "stop":
                events = own.stop()
            case "room":
                room, running = values
                observed = None
                if room is not None:
                    observed = RoomObservation(
                        room[0],
                        frozenset(room[1]),
                        room[2],
                        room[3],
                        {member: f"name of {member}" for member in room[1]},
                    )
                events = own.observe_room(observed, vrchat_required=running)
            case "identified":
                events = own.set_local_key(values[0])
            case "invite":
                result = own.reinvite()
                events = []
                if result is None:
                    result, events = own.create_manual()
            case "join":
                secret, name_, until = values
                group = session.ManualGroup(bytes.fromhex(secret), name_, until / 1000)
                events = own.join_manual(group)
            case "connected":
                events = own.connected(*values)
            case "disconnected":
                events = own.disconnected(values[0])
            case "ready":
                events = own.set_ready(values[0])
            case "receiving":
                events = own.set_receive_available(values[0])
            case "receive":
                events = own.receive(*values)
            case "tick":
                events = own.tick()
            case "publish":
                events = own.publish(own.scope or "", SourceUnit(*values))
        says = []
        cut = False
        revoked = [isinstance(event, session.WireRevoked) for event in events]
        if any(revoked):
            start = revoked.index(True)
            end = start + sum(revoked)
            events[start:end] = sorted(events[start:end], key=lambda event: event.peer)
        for event in events:
            match event:
                case session.Topic(topic=topic):
                    says.append(["topic", topic])
                case session.Cutoff(scope=scope):
                    says.append(["scope", scope])
                    cut = True
                case session.Route(session=room, direct=direct):
                    says.append(["route", int(room.rsplit(":r")[1]), direct])
                case session.Outbound(peer=peer, frame=frame):
                    if frame["type"] == "withdraw":
                        frame = {"left": False, **frame}
                    says.append(["send", peer, frame])
                    self.world.deliver(self, peer, frame)
                case session.Original(value=value):
                    own.original_admitted(value)
                    unit = _wire.unit_fields(value.unit)
                    says.append(["original", value.sender, value.run, value.generation, unit])
                case session.WireRevoked(peer=peer):
                    says.append(["revoke", peer])
        if self.steps is not None:
            step = {"at": round(self.world.now * 1000), "do": [name, *values], "says": says}
            if isinstance(result, session.ManualGroup):
                step["group"] = [
                    result.secret.hex(),
                    result.session,
                    round(result.expires_at * 1000),
                ]
            shown = self.show()
            if shown != self.shown:
                step["shows"] = {
                    name: value
                    for name, value in shown.items()
                    if self.shown is None or self.shown[name] != value
                }
                self.shown = shown
            self.steps.append(step)
        if cut:
            self.act("ready", self.ready and own.scope is not None)
        return result

    def show(self) -> dict[str, Any]:
        own, wishes = self.session, self.wishes
        available = wishes["running"] and not wishes["full"]
        colors: dict[str, Any] = {"palette": None, "reserved": None}

        def set_palette(palette: dict[str, int], *, reserved: frozenset[int]) -> None:
            colors.update(palette=dict(sorted(palette.items())), reserved=sorted(reserved))

        runtime = PeerSharingRuntime.__new__(PeerSharingRuntime)
        runtime._frozen = False
        runtime._run = SimpleNamespace(network_failed=self.network_failed)
        runtime._session = own
        runtime._people = self.people
        runtime._senders = {}
        runtime._receiver = SimpleNamespace(
            set_palette=set_palette,
            has_capacity=not wishes["full"],
            direct=own.direct and available,
        )
        runtime._peer_capture = SimpleNamespace(
            sharing_generation=1 if wishes["running"] else None,
            snapshot=SimpleNamespace(
                desired_active=wishes["wanted"],
                effective_active=wishes["running"],
                state="faulted" if wishes["failed"] else "running",
            ),
        )
        runtime._channel = SimpleNamespace(accepting_events=True)
        presentation = runtime._build_presentation()
        self.people = runtime._people
        return {
            "ready": own.ready,
            "settled": own.settled,
            "publishes": own.can_publish,
            "links": list(self.links),
            "retains": [key for key in self.links if own.retains_link(key)],
            "listening": dict(wishes),
            "network_failed": self.network_failed,
            "mode": presentation.mode,
            "route": presentation.receive_route,
            "reason": presentation.fallback_reason,
            "people": [
                [person.number, person.name, person.state, person.palette_index]
                for person in presentation.participants
            ],
            "senders": dict(sorted(runtime._senders.items())),
            **colors,
        }


class World:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.random = random.Random(seed)
        self.now = 100.0
        self.sockets = 0
        self.manual = seed % 3 == 1
        names = ["ada", "bob", "cyd", "dan", "eve"][: self.random.choice((2, 2, 3, 4, 5))]
        self.people = [Person(self, name) for name in names]
        self.first = self.people[0]
        self.first.steps = []
        self.instance = 0
        self.group: Any = None

    def of(self, key: str) -> Person:
        return next(person for person in self.people if person.key == key)

    def deliver(self, sender: Person, key: str, frame: dict[str, Any]) -> None:
        receiver = self.of(key)
        if sender.key in receiver.links:
            receiver.links[sender.key].append(json.loads(json.dumps(frame)))

    def connect(self, one: Person, two: Person) -> None:
        self.sockets += 1
        handshake = hashlib.sha512(f"{self.seed}:{self.sockets}".encode()).hexdigest()
        one.links[two.key] = deque()
        two.links[one.key] = deque()
        one.act("connected", two.key, handshake)
        two.act("connected", one.key, handshake)

    def disconnect(self, one: Person, two: Person) -> None:
        del one.links[two.key], two.links[one.key]
        one.act("disconnected", two.key)
        two.act("disconnected", one.key)

    def enter(self, person: Person, others: list[Person]) -> None:
        members = sorted(other.member for other in others)
        person.act("room", [f"wrld_{self.instance}:1", members, person.member, True], True)

    def gather(self) -> None:
        for person in self.people:
            self.enter(person, self.people)

    def begin(self) -> None:
        for person in self.people:
            person.act("identified", person.key)
        if self.manual:
            group = self.people[-1].act("invite")
            self.group = [group.secret.hex(), group.session, round(group.expires_at * 1000)]
            for person in self.people[:-1]:
                person.act("join", *self.group)
        else:
            for person in self.people:
                person.act("start")
        if not self.manual or self.random.random() < 0.5:
            self.gather()
        else:
            for person in self.people:
                person.act("room", None, False)
        for index, one in enumerate(self.people):
            for two in self.people[index + 1 :]:
                self.connect(one, two)

    def flow(self, most: int = 400) -> None:
        for _ in range(most):
            waiting = [
                (person, key) for person in self.people for key, row in person.links.items() if row
            ]
            if not waiting:
                return
            person, key = self.random.choice(waiting)
            frame = person.links[key].popleft()
            person.act("receive", key, frame)
            if frame["type"] == "original" and self.random.random() < 0.2:
                person.act("receive", key, frame)

    def pass_time(self, seconds: float) -> None:
        until = self.now + seconds
        while self.now < until:
            self.now += min(0.25, until - self.now)
            for person in self.people:
                person.act("tick")
            self.flow()

    def say(self, person: Person) -> None:
        person.units += 1
        estimated = self.random.random() < 0.3
        gap = self.random.choice((None, 0.25, 2.5))
        person.act(
            "publish",
            f"s{person.units}",
            self.random.choice(TEXTS),
            None if estimated else gap,
            None if estimated else self.random.choice(("silence", "decay")),
            self.random.choice((0, 0.125, 3.5)),
            estimated,
        )

    def mend(self) -> None:
        self.first.wishes = {"wanted": True, "running": True, "failed": False, "full": False}
        self.first.network_failed = False
        for person in self.people:
            person.ready = True
            if not person.session.enabled:
                person.act("start")
            person.act("receiving", True)
            person.act("ready", person.session.scope is not None)
        self.gather()
        for index, one in enumerate(self.people):
            for two in self.people[index + 1 :]:
                if two.key not in one.links:
                    self.connect(one, two)
        self.flow()
        self.pass_time(2.5)
        for person in self.people:
            self.say(person)

    def disturb(self) -> None:
        chance = self.random
        person = chance.choice((self.first, chance.choice(self.people)))
        other = chance.choice([one for one in self.people if one is not person])
        match chance.choice(
            (
                *("say",) * 12,
                *("time",) * 6,
                *("mend",) * 5,
                *("frame",) * 3,
                *("ready", "receiving", "link", "link", "listen", "listen", "lonely", "lonely"),
                *("gather", "gather", "move", "strange", "stop", "start", "invite", "failed"),
                *("absent", "again", "vrchat"),
            )
        ):
            case "say":
                self.say(person)
            case "mend":
                self.mend()
            case "time":
                self.pass_time(chance.choice((0.125, 0.5, 1, 1.5, 2)))
            case "frame":
                self.disturb_frame(person)
            case "ready":
                person.ready = not person.ready
                person.act("ready", person.ready and person.session.scope is not None)
            case "receiving":
                person.act("receiving", chance.random() < 0.6)
            case "listen":
                wishes = {"wanted": True, "running": True, "failed": False, "full": False}
                name = chance.choice((*wishes, "none"))
                if name in wishes:
                    wishes[name] = not wishes[name]
                if name == "wanted":
                    wishes["running"] = False
                self.first.wishes = wishes
                self.first.act("receiving", wishes["running"] and not wishes["full"])
            case "link":
                if other.key in person.links:
                    self.disconnect(person, other)
                else:
                    self.connect(person, other)
            case "lonely":
                self.enter(person, [one for one in self.people if one is not other])
            case "gather":
                self.gather()
            case "move":
                self.instance += 1
                self.gather()
            case "strange":
                room = [f"wrld_{self.instance}:1", [person.member, "Bob"], person.member, True]
                ways: list[Any] = [
                    None,
                    room,
                    [room[0], [person.member, other.member], None, True],
                    [room[0], [person.member, other.member], person.member, False],
                    [room[0], [other.member], person.member, True],
                    [room[0], [person.member], person.member, True],
                    ["", [person.member, other.member], person.member, True],
                    [
                        room[0],
                        [f"usr_{n}" for n in range(5)] + [person.member],
                        person.member,
                        True,
                    ],
                ]
                person.act("room", chance.choice(ways), True)
            case "vrchat":
                running = chance.random() < 0.5
                for one in self.people:
                    one.act("room", None, running)
            case "stop":
                person.act("stop")
            case "start":
                person.act("start")
            case "invite":
                group = person.act("invite")
                self.group = [group.secret.hex(), group.session, round(group.expires_at * 1000)]
            case "again":
                if self.group is not None:
                    until = chance.choice((self.group[2], self.group[2] + 60_000, 5_000))
                    person.act("join", self.group[0], self.group[1], until)
            case "failed":
                self.first.network_failed = not self.first.network_failed
                self.first.act("tick")
            case "absent":
                self.now += chance.choice((61, 601, 1801))
                self.pass_time(0.25)

    def disturb_frame(self, person: Person) -> None:
        chance = self.random
        if not person.links:
            return
        key = chance.choice(list(person.links))
        sender = self.of(key)
        nonce = hashlib.md5(str(chance.random()).encode()).hexdigest()
        generation = person.session.generation
        frames: list[Any] = [
            {"type": "withdraw"},
            {"type": "withdraw", "left": True},
            {"type": "withdraw", "left": 1},
            {"type": "challenge", "v": 1, "nonce": nonce},
            {"type": "challenge", "v": 1, "nonce": nonce.upper()},
            {"type": "challenge", "v": 2, "nonce": nonce},
            {"type": "challenge", "v": 1.0, "nonce": nonce},
            {"type": "proof", "v": 1, "mac": nonce * 2},
            {"type": "proof", "v": 1},
            {"type": "register", "v": 1, "run": nonce, "mac": nonce * 2},
            {"type": "hello", "v": 1, "member": sender.member},
            {"type": "state", "generation": 2**40, "ready": True},
            {"type": "state", "generation": 0, "ready": True, "want": True},
            {"type": "heartbeat", "generation": generation},
            {"type": "heartbeat", "generation": generation + 1},
            {"type": "heartbeat", "generation": True},
            {"type": "unknown", "v": 1},
            {"v": 1},
        ]
        if sender.session.scope is not None:
            original = {
                "type": "original",
                "session": sender.session.scope,
                "sender": sender.member,
                "run": sender.session._run,
                "generation": generation,
                **{"id": "x", "text": "Twice.", "gap": None, "seal": None},
                **{"delay": 0, "estimated": True},
            }
            frames += [
                original,
                original,
                {**original, "generation": generation + 1},
                {**original, "sender": person.member},
                {**original, "text": " "},
                {**original, "session": "other"},
            ]
        person.act("receive", key, chance.choice(frames))


def sequence(seed: int) -> dict[str, Any]:
    world = World(seed)
    world.begin()
    world.flow()
    if world.random.random() < 0.8:
        world.pass_time(3)
    first = world.first
    assert first.steps is not None
    while len(first.steps) < STEPS + 40 * len(world.people):
        world.disturb()
        if world.random.random() < 0.7:
            world.flow()
    return {"seed": first.dice.seed.hex(), "wall": 1_000_000_000, "steps": first.steps}


def sessions() -> list[dict[str, Any]]:
    sequences = [sequence(seed) for seed in range(POOL)]
    picked = chosen([one["steps"] for one in sequences], session_kinds, SESSION_BYTES)
    return [{**sequences[index], "steps": steps} for index, steps in picked]


def session_kinds(steps: list[dict[str, Any]]) -> list[set[Any]]:
    shown: dict[str, Any] = {}
    found = []
    for step in steps:
        name, *values = step["do"]
        match name:
            case "receive":
                does = (name, values[1].get("type"))
            case "room":
                does = (name, values[0] is None, values[1])
            case "ready" | "receiving":
                does = (name, values[0])
            case _:
                does = (name,)
        says = set()
        for say in step["says"]:
            match say:
                case ["send", _, frame]:
                    says.add(tuple(map(frame.get, ("type", "left", "ready", "want"))))
                case ["scope" | "topic" as kind, value]:
                    says.add((kind, value is None))
                case ["route", _, direct]:
                    says.add(("route", direct))
                case [kind, *_]:
                    says.add((kind,))
        before = tuple(map(shown.get, ("mode", "route", "reason")))
        shown = {**shown, **step.get("shows", {})}
        after = tuple(map(shown.get, ("mode", "route", "reason")))
        found.append({(does, frozenset(says)), (does, before, after)})
    return found


def held_kinds(steps: list[Any]) -> list[set[Any]]:
    found: list[set[Any]] = []
    before: Any = None
    for step in steps:
        match step:
            case ["sound", sample, size, _, heard]:
                kept = None if heard is None else (heard[0] == sample, heard[1] == size)
                does: Any = ("sound", size, kept)
            case ["route", direct, pieces]:
                does = ("route", direct, min(len(pieces), 3), any(piece[2] for piece in pieces))
            case ["received", _, estimated]:
                does = ("received", estimated)
            case _:
                does = step[0]
        found.append({(before, does)})
        before = does
    return found


def chosen[Step](
    sequences: list[list[Step]], kinds: Callable[[list[Step]], list[set[Any]]], most_bytes: int
) -> list[tuple[int, list[Step]]]:
    """Take the beginnings of sequences that show the most new kinds of steps for their size."""
    rest = {
        index: [
            (kind, len(dumped([step]).encode()))
            for step, kind in zip(steps, kinds(steps), strict=True)
        ]
        for index, steps in enumerate(sequences)
    }
    seen: set[Any] = set()
    picked: dict[int, int] = {}
    size = 0
    while size < most_bytes:
        best: tuple[float, int, int, int] = (0, 0, 0, 0)
        for index, steps in rest.items():
            new: set[Any] = set()
            length = 0
            for count, (kind, step_bytes) in enumerate(steps, 1):
                length += step_bytes
                if not kind <= seen | new:
                    new |= kind - seen
                    best = max(best, (len(new) / (length + 1_500), index, count, length))
        worth, index, count, length = best
        if not worth:
            break
        for kind, _ in rest.pop(index)[:count]:
            seen |= kind
        picked[index] = count
        size += length
    return [(index, sequences[index][:count]) for index, count in sorted(picked.items())]


def held(seed: int) -> list[Any]:
    chance = random.Random(seed)
    audio = PeerRecoveryAudio()
    now, sample = 10.0, 0
    steps: list[Any] = []

    def drain() -> list[Any]:
        found = []
        while (selected := audio.pop()) is not None:
            pcm, span = selected
            found.append(
                [int(span.normalized_start_sample or 0), pcm.size, audio.skip_leading_speech]
            )
            audio.skip_leading_speech = False
        return found

    for _ in range(30):
        what = chance.choice(("sound", "sound", "sound", "route", "received", "left"))
        if what == "sound":
            for _ in range(chance.choice((1, 3, 20, 60))):
                size = 2000 if chance.random() < 0.8 else 4000
                length = size / 16000
                span = AudioCaptureSpan(
                    1,
                    sample,
                    16000,
                    sample,
                    sample + size,
                    now,
                    now + length,
                    normalized_sample_rate_hz=16000,
                    normalized_start_sample=sample,
                    normalized_end_sample=sample + size,
                )
                now += length
                pcm = np.zeros(size, dtype=np.float32)
                if audio.direct:
                    audio.retain(pcm, span)
                    heard = None
                else:
                    selected = audio.after_cut(pcm, span)
                    heard = (
                        None
                        if selected is None
                        else [selected[1].normalized_start_sample, selected[0].size]
                    )
                steps.append(["sound", sample, size, round(now * 1000), heard])
                sample += size
        elif what == "route":
            direct = not audio.direct
            audio.route(direct)
            steps.append(["route", direct, [] if direct else drain()])
        elif what == "received":
            if not audio.direct:
                continue
            delay = chance.choice((0.0, 0.5, 1.25, 4.0, 9.0))
            estimated = chance.random() < 0.4
            audio.received(now, delay, estimated=estimated)
            steps.append(["received", round((now - delay) * 1000), estimated])
        elif chance.random() < 0.3:
            audio.room_cutoff(now)
            steps.append(["left", round(now * 1000)])
    if audio.direct:
        audio.route(False)
        steps.append(["route", False, drain()])
    return steps


def dumped(rows: list[Any]) -> str:
    lines = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows)
    return "[\n" + ",\n".join(lines) + "\n]\n"


def held_audio() -> list[Any]:
    sequences = [held(seed) for seed in range(POOL)]
    return [steps for _, steps in chosen(sequences, held_kinds, HELD_BYTES)]


def exported() -> dict[str, str]:
    return {
        "wire.json": json.dumps(wire(), ensure_ascii=True, indent=1) + "\n",
        "invitations.json": json.dumps(invitations(), ensure_ascii=False, indent=1) + "\n",
        "sessions.json": dumped(sessions()),
        "held.json": dumped(held_audio()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, content in exported().items():
        path = VALUES / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                different.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    if different:
        print("Different from the Python version:", ", ".join(different))
    return 1 if different else 0


if __name__ == "__main__":
    raise SystemExit(main())
