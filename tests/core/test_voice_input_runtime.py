from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from uuid import UUID

import pytest

from puripuly_heart.core.voice_input import (
    VoiceInputEvent,
    VoiceInputIdentity,
    VoiceInputRuntime,
    authority,
)
from puripuly_heart.core.voice_input import process as transport
from puripuly_heart.core.voice_input import runtime as owner

_CHILD = """
import argparse, json, sys, time
from pathlib import Path
from uuid import UUID
mode = sys.argv.pop(1)
parser = argparse.ArgumentParser()
parser.add_argument('--session', type=UUID, required=True)
parser.add_argument('--hand', choices=('left', 'right'), required=True)
parser.add_argument('--actions', type=Path, required=True)
args = parser.parse_args()
assert args.actions.is_absolute() and args.actions.is_file()
session = str(args.session)
seq = 0
origin = time.perf_counter_ns() // 1_000_000 - 1
def send(kind, epoch=0, turn=0, **extra):
    global seq
    seq += 1
    now = time.perf_counter_ns() // 1_000_000
    frame = dict(v=1, session=session, seq=seq, ms=now-origin, kind=kind, epoch=epoch, turn=turn)
    if kind == 'started':
        frame['clock_ms'] = now
    print(json.dumps(frame | extra), flush=True)
if mode != 'silent':
    send('started')
if mode == 'initial-backlog':
    send('rearmed', epoch=1)
    send('candidate', epoch=1, turn=1)
    send('admitted', epoch=1, turn=1)
    send('released', epoch=1, turn=1)
    args.actions.with_suffix('.complete').touch()
for command in sys.stdin:
    data = json.loads(command)
    if 'type' in data:
        with args.actions.with_suffix('.haptics').open('a', encoding='utf-8') as log:
            log.write(command)
        continue
    if 'raw' in data:
        sys.stdout.write(data['raw'])
        sys.stdout.flush()
        continue
    if data.get('exit'):
        sys.exit(0)
    if data.pop('full_release', False):
        ms = time.perf_counter_ns() // 1_000_000 - origin
        send('released', epoch=1, turn=1, ms=ms)
        send('rearmed', epoch=1, turn=1, ms=ms)
        continue
    send(**data)
if mode == 'stubborn':
    time.sleep(30)
if mode == 'late-release':
    send('released', epoch=1, turn=1)
    send('rearmed', epoch=1, turn=1)
"""


@dataclass
class Rig:
    mode: str = "frames"
    children: list[asyncio.subprocess.Process] = field(default_factory=list)
    hands: list[str] = field(default_factory=list)
    events: list[VoiceInputEvent] = field(default_factory=list)
    runtime: VoiceInputRuntime = field(init=False)

    def __post_init__(self) -> None:
        self.runtime = VoiceInputRuntime(capture=self.events.append)

    async def send(self, kind=None, epoch=1, turn=1, **extra) -> None:
        writer = self.children[-1].stdin
        assert writer is not None
        frame = dict(kind=kind, epoch=epoch, turn=turn, **extra)
        writer.write(json.dumps(frame).encode() + b"\n")
        await writer.drain()

    async def until(self, **facts) -> dict:
        async with asyncio.timeout(3):
            while True:
                status = self.runtime.status()
                if facts.items() <= status.items():
                    return status
                await asyncio.sleep(0.001)

    async def candidate(self, **extra) -> None:
        await self.send("rearmed", turn=0, **extra)
        await self.send("candidate", **extra)
        await self.until(state="candidate")

    def now_ms(self) -> int:
        session = self.runtime._session
        assert session is not None
        return authority._clock_ms() - session._clock_origin_ms

    async def sealed_gesture(self) -> None:
        await self.candidate(ms=self.now_ms())
        await self.send("admitted", ms=self.now_ms())
        await self.send("released", ms=self.now_ms())
        await self.until(state="released")
        assert self.events[-1].can_seal


def _accept(session, /, kind, ms, epoch, turn, **extra) -> None:
    frame = dict(
        v=1, session=session.session, seq=session.seq + 1, ms=ms, kind=kind, epoch=epoch, turn=turn
    )
    if kind == "started":
        frame["clock_ms"] = authority._clock_ms()
    session.accept(json.dumps(frame | extra).encode() + b"\n")


@pytest.fixture
async def rig(monkeypatch, tmp_path: Path):
    rig = Rig()
    actions = tmp_path / "actions.json"
    actions.write_text("{}", encoding="utf-8")
    executable = tmp_path / "worker.exe"
    monkeypatch.setattr(transport, "launch_paths", lambda layout: (executable, actions))
    real_spawn = asyncio.create_subprocess_exec

    async def spawn(path, *argv, **options):
        assert path == str(executable)
        rig.hands.append(argv[argv.index("--hand") + 1])
        child = await real_spawn(
            sys.executable, "-I", "-u", "-c", _CHILD, rig.mode, *argv, **options
        )
        rig.children.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    try:
        yield rig
    finally:
        await rig.runtime.close()
        for child in rig.children:
            if child.returncode is None:
                child.kill()
                await asyncio.wait_for(child.wait(), timeout=2)
                pytest.fail("voice input child survived runtime shutdown")


async def test_haptics_and_text_reach_the_running_worker_in_order(rig, tmp_path):
    await rig.runtime.configure(enabled=True, hand="right")
    for cue in ("ready", "applied", "check"):
        rig.runtime.pulse(cue)
    rig.runtime.show_text(("말하기", "마이크 문제"), "ko")
    rig.runtime.show_text((), "ko")
    log = tmp_path / "actions.haptics"
    async with asyncio.timeout(3):
        while not log.exists() or len(log.read_text(encoding="utf-8").splitlines()) < 5:
            await asyncio.sleep(0.005)
    assert [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] == [
        {"type": "haptic", "cue": "ready"},
        {"type": "haptic", "cue": "applied"},
        {"type": "haptic", "cue": "check"},
        {"type": "notice", "lines": ["말하기", "마이크 문제"], "locale": "ko"},
        {"type": "notice", "lines": [], "locale": "ko"},
    ]
    assert rig.children[0].returncode is None


async def test_pulse_is_noop_without_running_worker(rig, monkeypatch):
    calls = []
    monkeypatch.setattr(transport, "send_command", lambda child, sent: calls.append((child, sent)))
    runtime = rig.runtime
    runtime.pulse("ready")
    runtime.show_text(("text",), "en")
    await runtime.configure(enabled=True)
    runtime.pulse("applied")
    assert [(child is rig.children[0], sent["cue"]) for child, sent in calls] == [(True, "applied")]
    with pytest.raises(ValueError, match="invalid haptic cue"):
        runtime.pulse("other")
    await runtime.configure(enabled=False)
    runtime.pulse("check")
    assert len(calls) == 1


@pytest.mark.parametrize("warm_microphone", [False, True])
async def test_ready_requires_independent_capture_and_admission_then_release_can_seal(
    rig, warm_microphone
):
    runtime = rig.runtime
    await runtime.configure(enabled=True, hand="right")
    await rig.send("waiting", epoch=0, turn=0, reason="tracking")
    await rig.until(state="waiting", available=False, reason="tracking", worker_running=True)
    await rig.candidate()
    identity = rig.events[-1].identity
    assert runtime.acknowledge_capture(identity, microphone_available=True, buffer_available=False)
    assert runtime.status()["capture_available"] is False
    if warm_microphone:
        assert runtime.acknowledge_capture(
            identity, microphone_available=True, buffer_available=True
        )
        assert runtime.status()["ready"] is False
    await rig.send("admitted")
    await rig.until(state="admitted", ready=warm_microphone)
    if not warm_microphone:
        assert runtime.acknowledge_capture(
            identity, microphone_available=False, buffer_available=True
        )
        assert runtime.status()["ready"] is False
        assert runtime.acknowledge_capture(
            identity, microphone_available=True, buffer_available=True
        )
    assert runtime.acknowledge_capture(identity, microphone_available=True, buffer_available=True)
    assert runtime.status()["ready"] is True
    await rig.send(full_release=True)
    await rig.until(state="rearmed", ready=False)
    assert not runtime.acknowledge_capture(
        identity, microphone_available=True, buffer_available=True
    )
    assert [event.kind for event in rig.events] == [
        "rearmed",
        "candidate",
        "admitted",
        "ready",
        "released",
        "rearmed",
    ]
    release = rig.events[-2]
    assert release.identity == identity and release.can_seal
    assert release.ms == rig.events[-1].ms
    assert runtime.status()["last_terminal"] == release.status()
    assert rig.hands == ["right"]


async def test_brush_then_disconnect_while_waiting_neutral_revokes_epoch_and_stale_ack(rig):
    runtime = rig.runtime
    await runtime.configure(enabled=True)
    await rig.candidate()
    old = rig.events[-1].identity
    assert runtime.acknowledge_capture(old, microphone_available=True, buffer_available=True)
    await rig.send("cancelled", reason="brush")
    await rig.send("lost", turn=0, reason="input")
    await rig.send("waiting", epoch=0, turn=0, reason="neutral")
    await rig.until(state="waiting", reason="neutral", available=False)
    assert [event.kind for event in rig.events] == ["rearmed", "candidate", "cancelled", "lost"]
    assert rig.events[-2].reason == "brush"
    assert runtime.status()["last_loss"]["reason"] == "input"
    assert rig.events[-1].identity.epoch == old.epoch and rig.events[-1].identity.turn == 0
    await rig.send("rearmed", epoch=2, turn=0)
    await rig.send("candidate", epoch=2)
    await rig.send("admitted", epoch=2)
    await rig.until(state="admitted", epoch=2, ready=False)
    assert not runtime.acknowledge_capture(old, microphone_available=True, buffer_available=True)
    await rig.send("released", epoch=1)
    await rig.until(state="failed", worker_running=False, reason="invalid_transition")
    assert [event.kind for event in rig.events[-4:]] == ["rearmed", "candidate", "admitted", "lost"]
    assert rig.events[-1].identity.epoch == 2
    await runtime.close()
    assert rig.children[0].returncode == 0
    assert sum(event.kind == "lost" for event in rig.events) == 2


async def test_hand_swap_stops_old_child_and_rejects_ack_even_with_same_turn_number(rig):
    runtime = rig.runtime
    rig.mode = "late-release"
    await runtime.configure(enabled=True)
    await rig.candidate()
    old = rig.events[-1].identity
    await rig.send("admitted")
    await rig.until(state="admitted")
    await runtime.configure(enabled=True)
    assert rig.hands == ["left"]
    rig.mode = "frames"
    await runtime.configure(enabled=True, hand="right")
    assert rig.children[0].returncode == 0
    assert rig.events[-1].kind == "lost" and rig.events[-1].reason == "hand_changed"
    assert not any(event.kind == "released" for event in rig.events)
    assert runtime.status()["last_terminal"] is None and runtime.status()["last_loss"] is None
    await rig.candidate()
    new = rig.events[-1].identity
    assert UUID(new.session) != UUID(old.session) and (new.epoch, new.turn) == (old.epoch, old.turn)
    assert not runtime.acknowledge_capture(old, microphone_available=True, buffer_available=True)
    await rig.send("admitted")
    await rig.send("released")
    await rig.until(state="released")
    assert rig.events[-1].can_seal is False
    await runtime.configure(enabled=False, hand="right")
    assert rig.hands == ["left", "right"] and rig.children[-1].returncode == 0
    assert runtime.status()["state"] == "disabled"
    assert rig.events[-1].kind == "lost" and rig.events[-1].reason == "disabled"
    assert runtime.status()["last_loss"]["session"] == new.session
    assert runtime.status()["last_terminal"]["kind"] == "released"


@pytest.mark.parametrize(
    ("frame", "reason"),
    [
        ({"kind": "released"}, "invalid_transition"),
        ({"kind": "admitted", "seq": 8}, "sequence_gap"),
        ({"kind": "admitted", "session": "another child"}, "session_mismatch"),
        ({"kind": "admitted", "ms": 0}, "time_regressed"),
        ({"kind": "admitted", "epoch": True}, "invalid_frame"),
        ({"kind": "admitted", "clock_ms": 0}, "invalid_clock"),
    ],
)
async def test_invalid_frame_is_rejected_without_changing_partial_turn(frame, reason):
    events = []
    session = authority.InputSession("worker", "left", events.append)
    _accept(session, "started", 10, 0, 0)
    _accept(session, "rearmed", 10, 1, 0)
    _accept(session, "candidate", 10, 1, 1)
    with pytest.raises(authority.FrameError) as rejected:
        _accept(session, **(dict(ms=10, epoch=1, turn=1) | frame))
    assert str(rejected.value) == reason
    assert (session.state, session.seq, session.ready) == ("candidate", 3, False)
    assert [event.kind for event in events] == ["rearmed", "candidate"]


async def test_malformed_pipe_frame_revokes_partial_turn_and_reaps_worker(rig):
    reason = "invalid_frame"
    await rig.runtime.configure(enabled=True)
    await rig.candidate()
    old = rig.events[-1].identity
    await rig.send(raw="{malformed}\n")
    await rig.until(state="failed", reason=reason, ready=False, seq=3)
    assert not rig.runtime.acknowledge_capture(
        old, microphone_available=True, buffer_available=True
    )
    assert [event.kind for event in rig.events] == ["rearmed", "candidate", "lost"]
    assert rig.events[-1].reason == reason
    assert await asyncio.wait_for(rig.children[0].wait(), timeout=2) == 0


async def test_stdout_loss_after_admission_is_not_a_release_and_can_retry(rig):
    await rig.runtime.configure(enabled=True)
    await rig.candidate()
    identity = rig.events[-1].identity
    await rig.send("admitted")
    await rig.until(state="admitted")
    assert rig.runtime.acknowledge_capture(
        identity, microphone_available=True, buffer_available=True
    )
    await rig.send(exit=True)
    status = await rig.until(state="failed", available=False, ready=False)
    assert status["reason"] in ("child_exited", "pipe_eof")
    assert [event.kind for event in rig.events[-2:]] == ["ready", "lost"]
    await rig.runtime.configure(enabled=True)
    await rig.candidate()
    assert rig.children[0].returncode == 0
    assert not rig.runtime.acknowledge_capture(
        identity, microphone_available=True, buffer_available=True
    )
    assert rig.events[-1].identity.session != identity.session


@pytest.mark.parametrize(
    ("alter", "reason"),
    [
        (lambda frame: frame.update(session="other"), "session_mismatch"),
        (lambda frame: frame.pop("clock_ms"), "invalid_clock"),
        (lambda frame: frame.update(clock_ms=True), "invalid_clock"),
        (lambda frame: frame.update(clock_ms=frame["clock_ms"] + 60_000), "invalid_clock"),
    ],
    ids=["wrong-session", "no-clock", "bool-clock", "future-clock"],
)
async def test_startup_requires_authenticated_first_frame(alter, reason):
    events = []
    session = authority.InputSession("worker", "left", events.append)
    frame = dict(
        v=1,
        session="worker",
        seq=1,
        ms=1,
        kind="started",
        epoch=0,
        turn=0,
        clock_ms=authority._clock_ms(),
    )
    alter(frame)
    with pytest.raises(authority.FrameError) as rejected:
        session.accept(json.dumps(frame).encode() + b"\n")
    assert str(rejected.value) == reason
    assert not session.startup.is_set() and not session.worker_running
    assert (session.state, session.seq) == ("starting", 0) and not events


async def test_silent_startup_times_out_and_settles_failed_process(rig, monkeypatch):
    rig.mode = "silent"
    monkeypatch.setattr(owner, "_STARTUP_SECONDS", 0.25)
    await rig.runtime.configure(enabled=True)
    assert rig.runtime.status()["worker_running"] is False
    assert rig.runtime.status()["reason"] == "startup_timeout"
    assert rig.children[0].returncode == 0 and not rig.events


async def test_uncooperative_child_killed_only_after_authority_is_revoked(rig, monkeypatch):
    rig.mode = "stubborn"
    monkeypatch.setattr(owner, "_STOP_GRACE_SECONDS", 0.1)
    await rig.runtime.configure(enabled=True)
    await rig.candidate()
    identity = rig.events[-1].identity
    stopping = asyncio.create_task(rig.runtime.close())
    try:
        await rig.until(state="disabled", available=False)
        assert not rig.runtime.acknowledge_capture(
            identity, microphone_available=True, buffer_available=True
        )
        assert rig.events[-1].kind == "lost"
    finally:
        await asyncio.wait_for(stopping, timeout=2)
    assert rig.children[0].returncode not in (None, 0)


async def test_unwired_runtime_observes_admission_and_release_but_never_offers_audio(rig):
    rig.runtime = VoiceInputRuntime()
    await rig.runtime.configure(enabled=True)
    await rig.candidate()
    await rig.send("admitted")
    status = await rig.until(state="admitted")
    identity = VoiceInputIdentity(status["session"], status["epoch"], status["turn"])
    assert not rig.runtime.acknowledge_capture(
        identity, microphone_available=True, buffer_available=True
    )
    assert rig.runtime.status()["ready"] is False
    await rig.send("released")
    await rig.send("rearmed")
    status = await rig.until(state="rearmed")
    assert "eligible" not in status
    assert status["last_terminal"]["kind"] == "released"
    assert status["last_terminal"]["can_seal"] is False


async def test_replacement_during_spawn_reaps_unauthenticated_child_before_starting_new_hand(
    rig, monkeypatch
):
    entered, resume = asyncio.Event(), asyncio.Event()
    real_spawn = transport.spawn_worker

    async def delayed_spawn(session, hand):
        if hand == "left":
            entered.set()
            await resume.wait()
        else:
            assert rig.children[0].returncode == 0
        return await real_spawn(session, hand)

    monkeypatch.setattr(transport, "spawn_worker", delayed_spawn)
    old = asyncio.create_task(rig.runtime.configure(enabled=True))
    await asyncio.wait_for(entered.wait(), timeout=1)
    replacement = asyncio.create_task(rig.runtime.configure(enabled=True, hand="right"))
    try:
        await rig.until(hand="right", state="starting", worker_running=False)
    finally:
        resume.set()
        await asyncio.wait_for(asyncio.gather(old, replacement), timeout=3)
    assert rig.hands == ["left", "right"]
    assert rig.runtime.status()["worker_running"] is True and not rig.events
    await rig.candidate()
    assert rig.events[-1].identity.session == rig.runtime.status()["session"]


async def test_overlapping_shutdown_callers_share_cleanup_failure_and_can_drain_on_retry(
    rig, monkeypatch
):
    await rig.runtime.configure(enabled=True)
    await rig.candidate()
    entered, fail = asyncio.Event(), asyncio.Event()
    real_stop = transport.stop_worker

    async def interrupted_stop(child, grace):
        entered.set()
        await fail.wait()
        raise TimeoutError

    monkeypatch.setattr(transport, "stop_worker", interrupted_stop)
    disable = asyncio.create_task(rig.runtime.configure(enabled=False))
    await asyncio.wait_for(entered.wait(), timeout=1)
    stopping = asyncio.create_task(rig.runtime.close())
    await asyncio.sleep(0)
    fail.set()
    results = await asyncio.wait_for(
        asyncio.gather(disable, stopping, return_exceptions=True), timeout=1
    )
    assert all(isinstance(result, RuntimeError) for result in results)
    assert rig.runtime.status()["reason"] == "cleanup_failed"
    assert rig.children[0].returncode is None
    monkeypatch.setattr(transport, "stop_worker", real_stop)
    await rig.runtime.close()
    assert rig.children[0].returncode == 0
    assert [event.kind for event in rig.events].count("lost") == 1


@pytest.fixture
async def advance_clock(monkeypatch):
    loop = asyncio.get_running_loop()
    real_time = loop.time
    shared_time = authority._clock_ms
    offset = 0.0
    monkeypatch.setattr(loop, "time", lambda: real_time() + 50_000 + offset)
    monkeypatch.setattr(authority, "_clock_ms", lambda: shared_time() + round(offset * 1000))

    def advance(seconds):
        nonlocal offset
        offset += seconds

    return advance


async def test_silent_live_turn_expires_without_poll_or_ack_and_worker_is_reaped(
    rig, advance_clock
):
    runtime = rig.runtime
    await runtime.configure(enabled=True)
    await rig.candidate()
    identity = rig.events[-1].identity
    await rig.send("admitted")
    await rig.until(state="admitted")
    assert runtime.acknowledge_capture(identity, microphone_available=True, buffer_available=True)
    assert runtime.status()["ready"] is True
    assert rig.children[0].returncode is None
    advance_clock((authority._NATIVE_HOLD_MS + authority._TRANSPORT_GRACE_MS) / 1000)
    assert await asyncio.wait_for(rig.children[0].wait(), timeout=2) == 0
    assert runtime.status()["reason"] == "turn_timeout"
    assert runtime.status()["last_terminal"] is None
    assert [(e.kind, e.reason) for e in rig.events if e.kind == "lost"] == [
        ("lost", "turn_timeout")
    ]
    assert not runtime.acknowledge_capture(
        identity, microphone_available=True, buffer_available=True
    )
    await runtime.configure(enabled=True)
    await rig.candidate(ms=rig.now_ms())
    assert rig.events[-1].identity.session != identity.session


async def test_candidate_without_admission_expires_without_poll_or_ack(advance_clock):
    events = []
    session = authority.InputSession("worker", "left", events.append)
    _accept(session, "started", 0, 0, 0)
    _accept(session, "rearmed", 0, 1, 0)
    _accept(session, "candidate", 0, 1, 1)
    advance_clock((authority._NATIVE_HOLD_MS + authority._TRANSPORT_GRACE_MS) / 1000)
    await asyncio.wait_for(session.stopped, timeout=2)
    assert session.last_terminal is None
    assert [event.kind for event in events] == ["rearmed", "candidate", "lost"]
    assert events[-1].reason == "turn_timeout"


async def test_stale_complete_gesture_never_reaches_capture_then_fresh_worker_can_seal(
    rig, advance_clock
):
    def on_event(event):
        rig.events.append(event)
        if event.kind == "candidate":
            rig.runtime.acknowledge_capture(
                event.identity, microphone_available=True, buffer_available=True
            )

    runtime = rig.runtime = VoiceInputRuntime(capture=on_event)
    await runtime.configure(enabled=True)
    await rig.send("rearmed", turn=0)
    original = await rig.until(state="rearmed")
    rows = [
        dict(
            v=1,
            session=original["session"],
            epoch=1,
            turn=1,
            seq=seq,
            ms=original["ms"] + ms,
            kind=kind,
        )
        for seq, ms, kind in [(3, 0, "candidate"), (4, 160, "admitted"), (5, 200, "released")]
    ]
    advance_clock(0.6)
    await rig.send(raw="".join(json.dumps(row) + "\n" for row in rows))
    await rig.until(state="failed", reason="stale_input")
    assert [event.kind for event in rig.events] == ["rearmed", "lost"]
    assert runtime.status()["last_terminal"] is None
    await runtime.configure(enabled=True)
    await rig.sealed_gesture()
    assert rig.children[0].returncode == 0
    assert rig.events[-1].identity.session != original["session"]


@pytest.mark.parametrize("late_step", ["ack", "release"])
async def test_candidate_deadline_cannot_be_extended_by_admission_or_delayed_timer(
    advance_clock, late_step
):
    events = []
    session = authority.InputSession("worker", "left", events.append)

    send = partial(_accept, session)

    send("started", 0, 0, 0)
    send("rearmed", 0, 1, 0)
    send("candidate", 0, 1, 1)
    identity = events[-1].identity
    advance_clock(4)
    send("admitted", 4000, 1, 1)
    if late_step == "release":
        assert session.acknowledge_capture(
            identity, microphone_available=True, buffer_available=True
        )
        assert events[-1].kind == "ready"
    advance_clock(2.3)
    if late_step == "ack":
        assert not session.acknowledge_capture(
            identity, microphone_available=True, buffer_available=True
        )
        assert not any(event.kind == "ready" for event in events)
    else:
        send("released", 5990, 1, 1)
    assert session.last_terminal is None and not session.ready
    assert (events[-1].kind, events[-1].reason) == ("lost", "turn_timeout")


async def test_queued_release_before_effective_microphone_ack_cannot_seal(rig, advance_clock):
    await rig.runtime.configure(enabled=True)
    await rig.candidate()
    identity = rig.events[-1].identity
    await rig.send("admitted")
    admission = await rig.until(state="admitted")
    advance_clock(0.12)
    assert rig.runtime.acknowledge_capture(
        identity, microphone_available=True, buffer_available=True
    )
    await rig.send("released", ms=admission["ms"])
    await rig.until(state="released")
    assert rig.events[-1].kind == "released" and not rig.events[-1].can_seal


async def test_already_accepted_startup_survives_late_monitor_wakeup(rig, advance_clock):
    await rig.runtime.configure(enabled=True)
    advance_clock(6.3)
    await rig.send("rearmed", ms=6280, turn=0)
    await rig.send("candidate", ms=6290)
    await rig.until(state="candidate", worker_running=True)
    assert [event.kind for event in rig.events] == ["rearmed", "candidate"]


async def test_reader_first_drains_started_and_completed_gesture_a_second_late(
    rig, tmp_path, monkeypatch, advance_clock
):
    def on_event(event):
        rig.events.append(event)
        if event.kind == "candidate":
            rig.runtime.acknowledge_capture(
                event.identity, microphone_available=True, buffer_available=True
            )

    runtime = rig.runtime = VoiceInputRuntime(capture=on_event)
    rig.mode = "initial-backlog"
    monitor = transport.monitor

    async def delayed_first_read(child, session, deadline):
        if rig.mode == "initial-backlog":
            marker = tmp_path / "actions.complete"
            async with asyncio.timeout(2):
                while not marker.exists():
                    await asyncio.sleep(0.005)
            advance_clock(1.01)
            assert runtime.status()["seq"] == 0 and child.returncode is None
        await monitor(child, session, deadline)

    monkeypatch.setattr(transport, "monitor", delayed_first_read)
    await runtime.configure(enabled=True)
    status = await rig.until(state="failed", reason="stale_input")
    assert status["last_terminal"] is None
    assert [event.kind for event in rig.events] == ["rearmed", "lost"]
    rig.mode = "frames"
    await runtime.configure(enabled=True)
    await rig.sealed_gesture()
    assert rig.events[-1].identity.session != status["session"]
    assert rig.children[0].returncode == 0


async def test_late_first_read_within_grace_cannot_seal_before_ack_but_fresh_turn_can(
    advance_clock,
):
    events = []

    def capture(event):
        events.append(event)
        if event.kind == "candidate":
            assert session.acknowledge_capture(
                event.identity, microphone_available=True, buffer_available=True
            )

    session = authority.InputSession("worker", "left", capture)
    origin = authority._clock_ms()

    send = partial(_accept, session)

    advance_clock(0.235)
    send("started", 10, 0, 0, clock_ms=origin + 10)
    send("rearmed", 20, 1, 0)
    send("candidate", 30, 1, 1)
    send("admitted", 180, 1, 1)
    send("released", 200, 1, 1)
    assert events[-1].kind == "released" and not events[-1].can_seal
    send("rearmed", 230, 1, 1)
    send("candidate", authority._clock_ms() - origin, 1, 2)
    advance_clock(0.16)
    send("admitted", authority._clock_ms() - origin, 1, 2)
    advance_clock(0.02)
    send("released", authority._clock_ms() - origin, 1, 2)
    assert events[-1].kind == "released" and events[-1].can_seal
    assert events[-1].identity.turn == 2
