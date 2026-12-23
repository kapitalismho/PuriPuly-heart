from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import pytest

from puripuly_heart import main as main_module
from puripuly_heart.app import p2p_transport_check as check
from tests.helpers.paths import REPO_ROOT

_TOPIC_A = "a" * 64
_TOPIC_B = "b" * 64
_PRIVATE = "synthetic-private-address"

_HELPER = """\
import json
import os
import sys
import time
from pathlib import Path

mode, path = sys.argv[1:]
marker = Path(path)

def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)

assert not set(os.environ).difference({"SYSTEMROOT", "SystemRoot", "WINDIR", "windir", "LC_CTYPE"})
if mode == "deny":
    emit("error", reason="access_denied", address="synthetic-private-address")
    sys.exit(77)
emit("bootstrapped")
if mode == "no_listen":
    assert json.loads(sys.stdin.readline()) == {"op": "stop"}
    sys.exit(0)
emit("listening")
if mode == "hung":
    time.sleep(30)
    sys.exit(9)
if mode == "unread":
    assert json.loads(sys.stdin.readline()) == {"op": "topic", "topic": "b" * 64}
    emit("connected")
    emit("heartbeat", generation=1)
    time.sleep(30)
    sys.exit(9)
active = None
for line in sys.stdin:
    row = json.loads(line)
    if row["op"] == "stop":
        sys.exit(0)
    if row["op"] == "topic":
        if active is None:
            emit("discovered", topic=row["topic"])
            emit("connected", address="synthetic-private-address")
        active = row["topic"]
    elif row["op"] == "heartbeat":
        generation = row["generation"]
        assert active == ("a" if generation == 1 else "b") * 64
        if mode == "stale" and generation == 2:
            emit("heartbeat", generation=1)
        else:
            emit("heartbeat", generation=generation)
        if mode == "crash_repeatedly":
            sys.exit(79)
        if mode == "crash":
            if not marker.exists():
                marker.touch()
                sys.exit(79)
            if marker.with_suffix(".crash").exists():
                marker.with_suffix(".crash").unlink()
                sys.exit(79)
sys.exit(8)
"""

_DRIVER = """\
import asyncio
import sys
import time
from pathlib import Path
from puripuly_heart import main as launcher
from puripuly_heart.app import p2p_transport_check as check

helper, mode, path = sys.argv[1:]
marker = Path(path)
launcher.configure_main_logging = lambda **kwargs: sys.exit(94)
launcher.default_settings_path = lambda: sys.exit(95)
check._bundled_command = lambda: (sys.executable, helper, mode, path)
check._RETRY_DELAYS = (0.1, 0.2)
check._REBIND_DELAY_SECONDS = 0.1
check._STOP_SECONDS = 0.3
check._STARTUP_SECONDS = 0.8
check._PEER_SILENCE_SECONDS = 0.4
check._HEARTBEAT_SECONDS = 0.12
check._TICK = 0.015
check._NETWORK_SAMPLE_SECONDS = 0.06
blocked = False

def network_snapshot():
    global blocked
    if mode == "rebind" and marker.with_suffix(".gap").exists() and not blocked:
        blocked = True
        time.sleep(0.35)
    version = sum(1 for _ in marker.parent.glob("marker.net-*")) if mode == "rebind" else 0
    return frozenset({("synthetic-interface", str(version))})

async def run(stdio, duration):
    if mode == "cancel":
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        def cancel_on_request():
            if marker.exists():
                task.cancel()
            else:
                loop.call_later(0.02, cancel_on_request)
        loop.call_soon(cancel_on_request)
    try:
        return await check._TransportCheck(stdio, duration, check._bundled_command, network_snapshot).run()
    except asyncio.CancelledError:
        return 130

if mode == "crash":
    check._RETRY_DELAYS = (0.1,)
    check._STABLE_LISTEN_SECONDS = 0.4
if mode == "rebind":
    check._CLOCK_GAP_SECONDS = 0.25
if mode == "unread":
    check._TICK = 0.001
    check._HEARTBEAT_SECONDS = 0.001
    check._IPC_SECONDS = 0.55
    check._RETRY_DELAYS = ()
check._run_check = run
raise SystemExit(launcher.main(["p2p-transport-check", "--duration", "8"]))
"""


class Probe:
    def __init__(self, process: subprocess.Popen, marker: Path) -> None:
        self.process = process
        self.marker = marker
        self.events: list[dict[str, object]] = []
        self.lines: Queue[str | None] = Queue()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def send(self, **message: object) -> None:
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def await_event(self, event: str, **fields: object) -> dict[str, object]:
        while True:
            try:
                line = self.lines.get(timeout=5)
            except Empty:
                pytest.fail(f"Timed out waiting for {event}/{fields}: {self.events}")
            assert line is not None, (event, fields, self.events, self.process.stderr.read())
            assert all(value not in line for value in (_TOPIC_A, _TOPIC_B, _PRIVATE))
            row = json.loads(line)
            self.events.append(row)
            if row.get("event") == event and all(row.get(k) == v for k, v in fields.items()):
                return row

    def finish(self, status: int, reason: str) -> None:
        self.await_event("stopped", reason=reason)
        assert self.process.wait(timeout=3) == status
        self.reader.join(timeout=1)
        assert not self.reader.is_alive()
        assert self.process.stderr.read() == ""


@contextmanager
def _probe(tmp_path: Path, mode: str):
    helper = tmp_path / "helper.py"
    helper.write_text(_HELPER, encoding="utf-8")
    marker = tmp_path / "marker"
    with subprocess.Popen(
        [sys.executable, "-c", _DRIVER, str(helper), mode, str(marker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "NODE_OPTIONS": "--require=synthetic-preload",
            "NODE_PATH": "synthetic-loader-path",
            "UNRELATED_ACCESS_TOKEN": "synthetic-token",
        },
    ) as process:
        try:
            yield Probe(process, marker)
        finally:
            if process.poll() is None:
                if not process.stdin.closed:
                    process.stdin.close()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)


def test_crash_rejoins_and_stable_listener_recovers_failure_budget(tmp_path):
    with _probe(tmp_path, "crash") as probe:
        probe.await_event("listening", child=1)
        probe.send(op="topic", topic=_TOPIC_A, generation=1)
        probe.await_event("heartbeat", child=1, generation=1)
        probe.await_event("helper_exited", child=1, returncode=79, forced=False)
        probe.await_event("retrying", child=1, reason="unexpected_exit")
        listening = probe.await_event("listening", child=2)
        while probe.await_event("heartbeat", child=2, generation=1)["elapsed_ms"] < (
            listening["elapsed_ms"] + 500
        ):
            pass
        probe.marker.with_suffix(".crash").touch()
        probe.await_event("helper_exited", child=2, returncode=79, forced=False)
        probe.await_event("retrying", child=2, reason="unexpected_exit")
        probe.await_event("heartbeat", child=3, generation=1)
        probe.send(op="stop")
        probe.await_event("helper_exited", child=3, returncode=0, forced=False)
        probe.finish(0, "stop")


def test_rotation_and_stale_frames_do_not_count_as_current_liveness(tmp_path):
    with _probe(tmp_path, "stale") as probe:
        probe.send(op="topic", topic=_TOPIC_A, generation=1)
        first = probe.await_event("heartbeat", generation=1)
        probe.send(op="topic", topic=_TOPIC_B, generation=2)
        probe.await_event("topic_dispatched", generation=2)
        probe.await_event("stale_heartbeat", generation=2, received_generation=1)
        expiry = probe.await_event("heartbeat_timeout", generation=2, child=1)
        assert expiry["elapsed_ms"] > first["elapsed_ms"]
        probe.send(op="stop")
        probe.await_event("helper_exited", forced=False, returncode=0)
        probe.finish(0, "stop")
        assert not any(
            row["event"] == "heartbeat" and row["generation"] != 1 for row in probe.events
        )


def test_successive_interface_changes_and_clock_gap_rebind_without_losing_topic(tmp_path):
    with _probe(tmp_path, "rebind") as probe:
        probe.send(op="topic", topic=_TOPIC_B, generation=2)
        probe.await_event("heartbeat", child=1, generation=2)
        reasons = ("network_changed", "clock_gap", "network_changed", "network_changed")
        for child, reason in enumerate(reasons, start=1):
            suffix = ".gap" if reason == "clock_gap" else f".net-{child}"
            probe.marker.with_suffix(suffix).touch()
            probe.await_event(reason, child=child)
            probe.await_event("helper_exited", child=child, returncode=0, forced=False)
            retry = probe.await_event("retrying", child=child, reason=reason)
            replacement = probe.await_event("helper_started", child=child + 1)
            assert 0 < retry["delay_ms"] <= replacement["elapsed_ms"] - retry["elapsed_ms"] + 1
            probe.await_event("heartbeat", child=child + 1, generation=2)
        probe.send(op="topic", topic=_TOPIC_B, generation=3)
        probe.await_event("heartbeat", child=5, generation=3)
        probe.send(op="stop")
        probe.finish(0, "stop")


def test_consecutive_crashes_exhaust_retries_even_after_fresh_heartbeats(tmp_path):
    with _probe(tmp_path, "crash_repeatedly") as probe:
        probe.send(op="topic", topic=_TOPIC_B, generation=2)
        delays = []
        for child in (1, 2, 3):
            probe.await_event("heartbeat", child=child, generation=2)
            probe.await_event("helper_exited", child=child, returncode=79, forced=False)
            if child < 3:
                retry = probe.await_event("retrying", child=child, reason="unexpected_exit")
                delays.append(retry["delay_ms"])
        probe.finish(1, "unexpected_exit")
        assert 0 < delays[0] < delays[1]
        started = [row["child"] for row in probe.events if row["event"] == "helper_started"]
        assert started == [1, 2, 3]


def test_listen_deadline_exhausts_bounded_retries(tmp_path):
    with _probe(tmp_path, "no_listen") as probe:
        first = probe.await_event("retrying", child=1, reason="startup_timeout")
        second = probe.await_event("retrying", child=2, reason="startup_timeout")
        probe.await_event("error", child=3, reason="startup_timeout")
        probe.await_event("helper_exited", child=3, returncode=0, forced=False)
        probe.finish(1, "startup_timeout")
        assert 0 < first["delay_ms"] < second["delay_ms"]
        assert not any(row["event"] == "listening" for row in probe.events)


def test_access_denial_is_terminal(tmp_path):
    with _probe(tmp_path, "deny") as probe:
        probe.await_event("error", child=1, reason="access_denied")
        probe.await_event("helper_exited", child=1, returncode=77, forced=False)
        probe.finish(1, "access_denied")
        assert not any(row["event"] == "retrying" for row in probe.events)


def test_full_child_input_pipe_retires_without_false_heartbeat(tmp_path):
    with _probe(tmp_path, "unread") as probe:
        probe.await_event("listening")
        probe.send(op="topic", topic=_TOPIC_B, generation=2)
        probe.await_event("stale_heartbeat", received_generation=1)
        probe.await_event("heartbeat_timeout", generation=2)
        probe.await_event("error", reason="ipc_stalled")
        probe.await_event("helper_exited", forced=True)
        probe.finish(1, "ipc_stalled")
        assert not any(row["event"] == "heartbeat" for row in probe.events)


def test_eof_kills_and_reaps_helper_blocked_on_ipc(tmp_path):
    with _probe(tmp_path, "hung") as probe:
        probe.await_event("listening")
        probe.process.stdin.close()
        probe.await_event("helper_exited", forced=True)
        probe.finish(0, "eof")


def test_cancellation_cleans_up_with_input_pipe_still_open(tmp_path):
    with _probe(tmp_path, "cancel") as probe:
        probe.await_event("listening")
        probe.marker.touch()
        probe.await_event("helper_exited", forced=False, returncode=0)
        probe.finish(130, "cancelled")
        assert not probe.process.stdin.closed


def test_missing_helper_does_not_change_ordinary_headless_startup(tmp_path, monkeypatch):
    root = tmp_path / "native"
    monkeypatch.setenv("PURIPULY_HEART_NATIVE_RESOURCE_ROOT", str(root))
    monkeypatch.setenv("PURIPULY_HEART_NATIVE_RUNTIME_ROOT", str(root))
    with pytest.raises(FileNotFoundError):
        check._bundled_command()

    from puripuly_heart.cli import host

    config = tmp_path / "isolated.json"
    ready_file = tmp_path / "ready.json"

    class Logging:
        def close(self, *, force):
            assert force

    async def run_headless(path, *, ready_file, attended):
        assert path == config
        assert attended is False
        ready_file.write_text("ordinary host invoked", encoding="utf-8")
        return 21

    monkeypatch.setattr(host, "run_headless", run_headless)
    monkeypatch.setattr(main_module, "configure_main_logging", lambda **kwargs: Logging())
    monkeypatch.setattr(check, "run_transport_check", lambda _: pytest.fail("unexpected P2P"))
    assert (
        main_module.main(["run-headless", "--config", str(config), "--ready-file", str(ready_file)])
        == 21
    )
    assert ready_file.read_text(encoding="utf-8") == "ordinary host invoked"
