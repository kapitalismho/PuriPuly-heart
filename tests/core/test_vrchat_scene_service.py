from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from puripuly_heart.config.process_capture_resolution import ProcessSnapshot
from puripuly_heart.config.settings_vnext.schema import (
    CaptureTargetIntent,
    ProcessCaptureTargetIntent,
)
from puripuly_heart.core.audio import process_identity, windows_process_table
from puripuly_heart.core.diagnostics import exception_diagnostics
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.peer_sharing.contracts import RoomObservation
from puripuly_heart.core.vrchat_scene_service import VrchatSceneService

_USER_A = "usr_11111111-1111-4111-8111-111111111111"
_USER_B = "usr_22222222-2222-4222-8222-222222222222"
_USER_C = "usr_33333333-3333-4333-8333-333333333333"

_WatchTerminal = Callable[[str, ErrorDiagnostics | None], None]


def _line(payload: str) -> str:
    return f"2026.09.07 01:48:58 Debug      -  [Behaviour] {payload}"


def _join(name: str, user_id: str) -> str:
    return _line(f"OnPlayerJoined {name} ({user_id})")


def _leave(name: str, user_id: str) -> str:
    return _line(f"OnPlayerLeft {name} ({user_id})")


def _local_init(name: str) -> str:
    return _line(f'Initialized PlayerAPI "{name}" is local')


def _remote_init(name: str) -> str:
    return _line(f'Initialized PlayerAPI "{name}" is remote')


def _roster(*players: tuple[str, str]) -> str:
    lines = [
        _line("Entering Room: Testville"),
        _line("Joining wrld_12345678-1234-4234-8234-123456789012:12345"),
        *(_join(name, user_id) for name, user_id in players),
        _local_init(players[0][0]),
        *(_remote_init(name) for name, _ in players[1:]),
    ]
    return "\n".join(lines) + "\n"


_SOLO = _roster(("Self", _USER_A))
_PAIR = _roster(("Self", _USER_A), ("Peer", _USER_B))


def _log_name(create_time: float) -> str:
    return time.strftime("output_log_%Y-%m-%d_%H-%M-%S.txt", time.localtime(create_time))


def _snapshot(pid: int, create_time: float, executable: str | None = r"C:\VRChat\VRChat.exe"):
    return ProcessSnapshot(
        pid=pid,
        parent_pid=None,
        is_current_user=True,
        executable_path=executable,
        instance_id=f"{pid}:{create_time}",
    )


def test_default_windows_scene_uses_resolved_paths_before_process_enrichment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inventory = {
        10: ("VRChat.exe", r"C:\Other.exe"),
        20: ("", r"C:\Older\VRChat.exe"),
        30: ("PriorImage.exe", r"\Device\GameVolume\Replacement\vRcHaT.ExE"),
        40: ("VRChat.exe", None),
        50: ("VRChat.exe", r"C:\OtherUser\VRChat.exe"),
        60: ("VRChat.exe", r"C:\NoHandle\VRChat.exe"),
        70: ("VRChat.exe", r"C:\NoTime\VRChat.exe"),
        80: ("VRChat.exe", r"C:\NoSid\VRChat.exe"),
    }
    absent = dict.fromkeys(inventory, r"C:\Other.exe")
    paths = absent.copy()
    entries = tuple(
        windows_process_table.WindowsProcessEntry(pid, 1, name)
        for pid, (name, _) in inventory.items()
    )
    opened: list[int] = []
    resolved: list[int] = []
    enrichment: list[str] = []
    drive = "D:"
    sids = {-1: b"owner", 50: b"other", 80: None}

    def resolve(_api, pid, _buffer):
        resolved.append(pid)
        return paths[pid]

    def device_prefixes(_api):
        enrichment.append("drives")
        return (("\\device\\gamevolume\\", drive),)

    def open_process(_access, _inherit, pid):
        opened.append(pid)
        return None if pid == 60 else pid

    def token_sid(_api, handle):
        if handle == -1:
            enrichment.append("owner")
        return sids.get(handle, b"owner")

    def create_time(_api, handle):
        return None if handle == 70 else float(handle)

    api = SimpleNamespace(
        kernel32=SimpleNamespace(
            GetCurrentProcess=lambda: -1,
            OpenProcess=open_process,
            CloseHandle=lambda _handle: None,
        )
    )
    monkeypatch.setattr(process_identity.sys, "platform", "win32")
    monkeypatch.setattr(windows_process_table, "_api", lambda: api)
    monkeypatch.setattr(windows_process_table, "_dos_device_prefixes", device_prefixes)
    monkeypatch.setattr(windows_process_table, "list_windows_processes", lambda: entries)
    monkeypatch.setattr(windows_process_table, "_native_executable_path", resolve)
    monkeypatch.setattr(windows_process_table, "_token_user_sid", token_sid)
    monkeypatch.setattr(windows_process_table, "_create_time", create_time)

    service = VrchatSceneService(log_directory=tmp_path)
    assert service._inspect_processes() == (None, 0)
    assert resolved == list(inventory)
    assert not enrichment
    assert not opened

    paths.update((pid, path) for pid, (_, path) in inventory.items())
    identity, count = service._inspect_processes()
    assert count == 7
    assert identity is not None
    assert (identity.pid, identity.instance_id) == (30, "30:30.0")
    assert identity.target.executable_identity == r"d:\replacement\vrchat.exe"
    assert opened == [20, 30, 50, 60, 70, 80]
    assert sorted(enrichment) == ["drives", "owner"]

    paths[30] = r"D:\Replacement\Other.exe"
    identity, _ = service._inspect_processes()
    assert identity is not None and identity.pid == 20

    opened.clear()
    generic = tuple(process_identity.default_current_user_process_snapshots().snapshots())
    assert [item.executable_path for item in generic] == list(paths.values())
    assert opened == list(paths)

    paths.update(absent)
    enrichment.clear()
    opened.clear()
    assert service._inspect_processes() == (None, 0)
    assert not enrichment
    assert not opened

    drive = "E:"
    sids[-1] = sids[30] = b"new-owner"
    paths[30] = inventory[30][1]
    identity, _ = service._inspect_processes()
    assert identity is not None and identity.pid == 30
    assert identity.target.executable_identity == r"e:\replacement\vrchat.exe"
    assert opened == [30]

    sids[-1] = sids[30] = None
    assert service._inspect_processes() == (None, 1)


def test_scene_scan_does_not_pair_old_image_with_new_instance_during_enrichment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = 1
    images = {1: r"C:\Apps\VRChat.exe", 2: r"C:\Apps\Other.exe"}

    def replace_instance(_api):
        nonlocal instance
        instance = 2
        return ()

    kernel32 = SimpleNamespace(
        OpenProcess=lambda *_: instance,
        GetCurrentProcess=lambda: -1,
        CloseHandle=lambda _: None,
    )
    entry = windows_process_table.WindowsProcessEntry(42, 1, "VRChat.exe")
    monkeypatch.setattr(process_identity.sys, "platform", "win32")
    monkeypatch.setattr(windows_process_table, "_api", lambda: SimpleNamespace(kernel32=kernel32))
    monkeypatch.setattr(windows_process_table, "list_windows_processes", lambda: (entry,))
    monkeypatch.setattr(
        windows_process_table, "_native_executable_path", lambda *_: images[instance]
    )
    monkeypatch.setattr(windows_process_table, "_token_user_sid", lambda *_: b"owner")
    monkeypatch.setattr(windows_process_table, "_create_time", lambda _, handle: float(handle))
    monkeypatch.setattr(windows_process_table, "_dos_device_prefixes", replace_instance)

    service = VrchatSceneService(log_directory=tmp_path)
    identity, _ = service._inspect_processes()
    assert identity is not None and identity.instance_id == "42:1.0"
    assert service._inspect_processes() == (None, 0)


@pytest.mark.parametrize("fail_path_query", [False, True])
async def test_default_windows_scene_scan_failure_is_not_process_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_path_query: bool
) -> None:
    failed = True

    def inventory():
        if not failed:
            return ()
        if fail_path_query:
            return (windows_process_table.WindowsProcessEntry(10, 1, "PriorImage.exe"),)
        raise OSError(5, "synthetic process enumeration failure")

    def resolve(*_args):
        raise OSError(5, "synthetic full path query failure")

    monkeypatch.setattr(process_identity.sys, "platform", "win32")
    api = SimpleNamespace(kernel32=SimpleNamespace(GetCurrentProcess=lambda: -1))
    monkeypatch.setattr(windows_process_table, "_api", lambda: api)
    monkeypatch.setattr(windows_process_table, "_token_user_sid", lambda *_args: b"owner")
    monkeypatch.setattr(windows_process_table, "_dos_device_prefixes", lambda _api: ())
    monkeypatch.setattr(windows_process_table, "list_windows_processes", inventory)
    monkeypatch.setattr(windows_process_table, "_native_executable_path", resolve)
    service = VrchatSceneService(log_directory=tmp_path)
    service._started = True
    try:
        await service._poll_once(service.generation)
        observation = service.lifecycle_owner_snapshot()
        assert observation["process_observation_succeeded"] is False
        assert observation["process_present"] is None
        assert observation["observation_diagnostic_id"] is not None

        failed = False
        await service._poll_once(service.generation)
        observation = service.lifecycle_owner_snapshot()
        assert observation["process_observation_succeeded"] is True
        assert observation["process_present"] is False
        assert observation["observation_diagnostic_id"] is None
    finally:
        await service.close()


class CountingSnapshots:
    def __init__(self) -> None:
        self.items: tuple[ProcessSnapshot, ...] = ()
        self.calls = 0

    def snapshots(self) -> tuple[ProcessSnapshot, ...]:
        self.calls += 1
        return self.items


class PinnedWatchHandle:
    def __init__(self, *, identity_verified: bool) -> None:
        self.identity_verified = identity_verified
        self.watch_thread_alive = True
        self.closed = False

    def close(self) -> None:
        self.closed = True


class PinnedWatcherFactory:
    def __init__(self, *, identity_verified: bool = True) -> None:
        self.identity_verified = identity_verified
        self.raise_on_watch = False
        self.terminals: list[_WatchTerminal] = []
        self.handles: list[PinnedWatchHandle] = []

    def watch(self, identity: object, on_terminal: _WatchTerminal) -> PinnedWatchHandle:
        if self.raise_on_watch:
            raise RuntimeError("watch registration failed")
        handle = PinnedWatchHandle(identity_verified=self.identity_verified)
        self.handles.append(handle)
        self.terminals.append(on_terminal)
        return handle


class Scene:
    def __init__(self, directory: Path) -> None:
        self.created = time.time() - 30
        self.path = directory / _log_name(self.created)
        self.snapshots = CountingSnapshots()
        self.snapshots.items = (_snapshot(4242, self.created),)
        self.watcher = PinnedWatcherFactory()
        self.service = VrchatSceneService(
            snapshots=self.snapshots,
            watcher_factory=self.watcher,
            log_directory=directory,
            poll_interval_s=3600,
            quiescence_s=0,
        )

    def append(self, text: str) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(text)

    def check(self, status: str, count: int | None = None) -> None:
        snapshot = self.service.snapshot()
        assert (snapshot.status, snapshot.participant_count) == (status, count)

    async def poll(self, status: str, count: int | None = None) -> None:
        await self.service._poll_once(self.service.generation)
        self.check(status, count)


@pytest.fixture
async def scene(tmp_path: Path) -> AsyncIterator[Scene]:
    case = Scene(tmp_path)
    case.service._started = True
    try:
        yield case
    finally:
        await case.service.close()


@pytest.fixture
def monitor_polls(monkeypatch: pytest.MonkeyPatch):
    polls = asyncio.Queue()
    poll = VrchatSceneService._poll_once

    async def observed_poll(service, generation):
        try:
            await poll(service, generation)
        finally:
            polls.put_nowait(asyncio.current_task())

    monkeypatch.setattr(VrchatSceneService, "_poll_once", observed_poll)
    return polls


async def test_close_clears_state_and_releases_tasks(tmp_path: Path, monitor_polls) -> None:
    case = Scene(tmp_path)
    case.path.write_text(_SOLO, encoding="utf-8")
    service = case.service
    for _ in range(2):
        await service.start()
        try:
            monitor = await asyncio.wait_for(monitor_polls.get(), timeout=5)
            case.check("ready", 1)
            scope = service._scope
            assert scope.active_task_names
            assert not case.watcher.handles[-1].closed
        finally:
            await service.close()
        case.check("unavailable")
        assert monitor.cancelled()
        assert scope.active_task_names == ()
        assert all(handle.closed for handle in case.watcher.handles)


async def test_process_start_after_app_start_reconstructs_roster(scene: Scene) -> None:
    scene.snapshots.items = ()
    await scene.poll("unavailable")
    assert scene.service.lifecycle_owner_snapshot()["process_present"] is False

    scene.path.write_text(_PAIR, encoding="utf-8")
    scene.snapshots.items = (_snapshot(4242, scene.created),)
    await scene.poll("ready", 2)


def test_non_vrchat_processes_are_ignored(tmp_path: Path) -> None:
    case = Scene(tmp_path)
    case.snapshots.items = tuple(
        _snapshot(pid, case.created, executable)
        for pid, executable in enumerate((r"C:\Apps\Other.exe", "", None), start=1)
    )
    assert case.service._inspect_processes()[0] is None


async def test_instance_transition_clears_old_members(scene: Scene) -> None:
    scene.path.write_text(_PAIR, encoding="utf-8")
    await scene.poll("ready", 2)
    scene.append(_line("OnLeftRoom") + "\n")
    await scene.poll("unavailable")
    scene.append(_SOLO)
    await scene.poll("ready", 1)


async def test_unknown_leave_degrades_withheld_count(scene: Scene) -> None:
    scene.path.write_text(_PAIR, encoding="utf-8")
    await scene.poll("ready", 2)
    scene.append(_leave("Ghost", _USER_C) + "\n")
    await scene.poll("degraded")


async def test_malformed_log_withholds_count_and_hides_payload(scene: Scene) -> None:
    scene.path.write_text(
        "\n".join(
            [
                _line("Entering Room: Testville"),
                _line("Joining wrld_12345678-1234-4234-8234-123456789012:1"),
                _line("OnPlayerJoined NamelessWanderer"),
                _line("[UdonBehaviour] secret world payload https://example.invalid/x"),
                _line("Joining or Creating Room: Testville"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    await scene.service._poll_once(scene.service.generation)
    snapshot = scene.service.snapshot()
    assert snapshot.participant_count is None
    assert snapshot.status in ("syncing", "degraded")
    owner = scene.service.lifecycle_owner_snapshot()
    assert owner["owner"] == "VrchatSceneService"
    for private in ("NamelessWanderer", "example.invalid"):
        assert private not in repr(snapshot)
        assert private not in repr(owner)


@pytest.mark.parametrize("change", ["rotation", "truncate", "equal_size"])
async def test_log_change_resets_roster_before_replay(scene: Scene, change: str) -> None:
    scene.path.write_text(_PAIR, encoding="utf-8")
    await scene.poll("ready", 2)
    replacement = _join("Self", _USER_A) + "\n" + _local_init("Self") + "\n"
    if change == "rotation":
        rotated = scene.path.with_name(_log_name(scene.created + 20))
        rotated.write_text(replacement, encoding="utf-8")
    elif change == "truncate":
        scene.path.write_text(replacement, encoding="utf-8")
    else:
        size = scene.path.stat().st_size
        staging = scene.path.with_suffix(".next")
        staging.write_bytes(replacement.encode().ljust(size - 1, b"x") + b"\n")
        assert staging.stat().st_size == size
        staging.replace(scene.path)

    await scene.poll("ready", 1)
    assert scene.service._tracker._members == {_USER_A}
    assert scene.snapshots.calls == 1


async def test_first_replay_settles_despite_unrelated_traffic(scene: Scene) -> None:
    scene.service.quiescence_s = 3600
    scene.path.write_text(_PAIR, encoding="utf-8")
    await scene.poll("syncing")
    assert scene.snapshots.calls == 1
    assert scene.service._log_candidate is not None
    assert scene.service._tracker._members == {_USER_A, _USER_B}

    scene.service._last_activity -= 3601
    scene.append("2026.09.07 01:49:00 Debug      -  [UdonBehaviour] ambient tick\n")
    await scene.poll("ready", 2)


async def test_lifecycle_end_clears_buffered_raw_payload(scene: Scene) -> None:
    scene.path.write_text(_SOLO, encoding="utf-8")
    await scene.poll("ready", 1)
    scene.append(_line("OnPlayerJoined Hal"))
    await scene.poll("ready", 1)
    assert scene.service._tailer._pending_text
    assert scene.service._tailer.active_path == scene.path
    for snapshot in (scene.service.snapshot(), scene.service.lifecycle_owner_snapshot()):
        assert _USER_A not in repr(snapshot)
        assert "Hal" not in repr(snapshot)

    scene.watcher.terminals[-1]("target_exited", None)
    await asyncio.sleep(0)
    scene.check("unavailable")
    assert scene.service._tailer._pending_text == ""
    assert scene.service._tailer.active_path is None


async def test_growing_log_is_tailed_without_full_replays(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene.path.write_text(_PAIR, encoding="utf-8")
    read_bytes = 0
    original_open = Path.open

    @contextmanager
    def counting_open(path, mode="r", **kwargs):
        with original_open(path, mode, **kwargs) as stream:
            if mode != "rb":
                yield stream
                return

            def read(size=-1):
                nonlocal read_bytes
                chunk = stream.read(size)
                read_bytes += len(chunk)
                return chunk

            yield SimpleNamespace(read=read, seek=stream.seek, fileno=stream.fileno)

    monkeypatch.setattr(Path, "open", counting_open)
    await scene.poll("ready", 2)
    initial_size = scene.path.stat().st_size
    ready_at = read_bytes
    noise = "2026.09.07 01:49:00 Debug      -  [UdonBehaviour] ambient tick\n" * 30
    for _ in range(20):
        scene.append(noise)
        await scene.poll("ready", 2)

    scene.append(_join("Third", _USER_C) + "\n" + _remote_init("Third") + "\n")
    await scene.poll("ready", 3)
    scene.append(_leave("Peer", _USER_B) + "\n")
    await scene.poll("ready", 2)
    grown = scene.path.stat().st_size - initial_size
    assert grown <= read_bytes - ready_at <= grown * 2
    assert scene.snapshots.calls == 1


async def test_pinned_service_ignores_newer_second_process(scene: Scene) -> None:
    scene.path.write_text(_SOLO, encoding="utf-8")
    await scene.poll("ready", 1)
    scene.snapshots.items += (_snapshot(6100, time.time() - 1),)
    await scene.poll("ready", 1)
    assert scene.snapshots.calls == 1
    assert scene.service._instance_id == f"4242:{scene.created}"


async def test_exit_while_appended_join_is_being_read_cannot_republish_old_roster(
    scene: Scene,
) -> None:
    scene.path.write_text(_SOLO, encoding="utf-8")
    await scene.poll("ready", 1)
    service = scene.service
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    parse = service._tailer.project_line

    def held_parse(line):
        event = parse(line)
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return event

    service._tailer.project_line = held_parse
    scene.append(_join("Peer", _USER_B) + "\n")
    async with asyncio.TaskGroup() as group:
        group.create_task(service._poll_once(service.generation))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            scene.watcher.terminals[-1]("target_exited", None)
            await asyncio.sleep(0)
            scene.check("unavailable")
        finally:
            release.set()
    scene.check("unavailable")


async def test_retired_generation_cannot_clear_rediscovered_instance(scene: Scene) -> None:
    scene.path.write_text(_SOLO, encoding="utf-8")
    await scene.poll("ready", 1)
    stale_terminal = scene.watcher.terminals[0]
    stale_terminal("target_exited", None)
    await asyncio.sleep(0)
    scene.check("unavailable")

    await scene.poll("ready", 1)
    stale_terminal("target_exited", None)
    await asyncio.sleep(0)
    scene.check("ready", 1)
    assert not scene.watcher.handles[-1].closed


async def test_discovery_replaces_dead_watch_before_old_terminal_arrives(scene: Scene) -> None:
    scene.path.write_text(_PAIR, encoding="utf-8")
    await scene.poll("ready", 2)
    scene.watcher.handles[0].watch_thread_alive = False
    new_start = time.time() - 1
    scene.path.with_name(_log_name(new_start)).write_text(_SOLO, encoding="utf-8")
    scene.snapshots.items = (_snapshot(6100, new_start),)
    await scene.poll("ready", 1)
    assert scene.watcher.handles[0].closed
    scene.watcher.terminals[0]("target_exited", None)
    await asyncio.sleep(0)
    scene.check("ready", 1)


async def test_reused_pid_restart_rejects_previous_log_until_fresh_replay(scene: Scene) -> None:
    scene.path.write_text(_PAIR, encoding="utf-8")
    await scene.poll("ready", 2)
    scene.watcher.terminals[-1]("target_exited", None)
    await asyncio.sleep(0)
    scene.check("unavailable")

    new_start = time.time() - 1
    scene.snapshots.items = (_snapshot(4242, new_start),)
    scene.append(_join("LateFlush", _USER_C) + "\n")
    await scene.poll("syncing")
    assert scene.snapshots.calls == 2
    assert scene.service._instance_id == f"4242:{new_start}"
    assert scene.service._tailer.active_path is None
    scene.path.with_name(_log_name(new_start)).write_text(_SOLO, encoding="utf-8")
    await scene.poll("ready", 1)


@pytest.mark.parametrize("reason", ["target_exited", "target_identity_mismatch"])
async def test_watch_rejects_obsolete_process_before_scene_log_replay(scene: Scene, reason):
    class Rejected(PinnedWatcherFactory):
        def watch(self, identity, on_terminal):
            handle = super().watch(identity, on_terminal)
            handle.terminal_reason = reason
            return handle

    scene.path.write_text(_SOLO, encoding="utf-8")
    watcher = Rejected(identity_verified=False)
    scene.service.watcher_factory = watcher
    await scene.poll("unavailable")
    assert watcher.handles[0].closed
    scene.service.watcher_factory = scene.watcher
    await scene.poll("ready", 1)


@pytest.mark.parametrize("at_registration", [False, True])
async def test_watch_error_reports_cause_and_keeps_process_discovery(scene: Scene, at_registration):
    cause = exception_diagnostics(
        PermissionError(13, "private process path"),
        component="capture.peer",
        operation="process_watch",
        code="capture.peer.identity_unavailable",
    )

    class FailedWatch(PinnedWatcherFactory):
        def watch(self, identity, on_terminal):
            handle = super().watch(identity, on_terminal)
            if at_registration:
                handle.terminal_reason = "identity_unavailable"
                handle.failure_diagnostics = cause
            return handle

    watcher = FailedWatch(identity_verified=not at_registration)
    scene.service.watcher_factory = watcher
    scene.path.write_text(_SOLO, encoding="utf-8")
    await scene.poll("ready", 1)
    if not at_registration:
        watcher.terminals[0]("identity_unavailable", cause)
        await asyncio.sleep(0)
    assert scene.service.failure_diagnostics is cause
    scene.check("ready", 1)
    assert watcher.handles[0].closed
    scene.snapshots.items = ()
    await scene.poll("unavailable")


@pytest.mark.parametrize("failure", ["invalid", "registration_exception", "dead_thread"])
async def test_unhealthy_watch_falls_back_to_enumeration(scene: Scene, failure: str) -> None:
    scene.watcher.identity_verified = failure != "invalid"
    scene.watcher.raise_on_watch = failure == "registration_exception"
    scene.path.write_text(_SOLO, encoding="utf-8")
    await scene.poll("ready", 1)
    if failure == "dead_thread":
        await scene.poll("ready", 1)
        assert scene.snapshots.calls == 1
        scene.watcher.handles[0].watch_thread_alive = False
    elif failure == "registration_exception":
        assert scene.service._watch is None

    await scene.poll("ready", 1)
    assert scene.snapshots.calls == 2
    scene.snapshots.items = ()
    await scene.poll("unavailable")


_SCENE_LOGGER = "puripuly_heart.core.vrchat_scene_service"


async def test_deleted_log_warns_with_safe_reason_without_file_name(
    scene: Scene, caplog: pytest.LogCaptureFixture
) -> None:
    file_name = scene.path.name
    scene.path.write_text(_PAIR, encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=_SCENE_LOGGER):
        await scene.poll("ready", 2)
        caplog.clear()
        scene.path.unlink()
        await scene.poll("degraded")
        await scene.poll("degraded")

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    diagnostics = warnings[0]._puripuly_heart_failure[0]
    assert diagnostics.code == "vrchat_scene_log_read_failed"
    assert diagnostics.fields["exception_class"] == "FileNotFoundError"
    assert diagnostics.fields["errno"] == 2
    assert file_name not in repr(diagnostics)
    assert file_name not in warnings[0].getMessage()
    assert _USER_A not in caplog.text
    assert _USER_B not in caplog.text


async def test_scene_scan_failure_retains_cause_and_recovers_without_false_empty(
    tmp_path, monkeypatch, monitor_polls
):
    case = Scene(tmp_path)
    service = case.service
    original = Path.iterdir
    unavailable = True

    def scan(path):
        if unavailable:
            raise PermissionError(13, "private scene log directory")
        return original(path)

    monkeypatch.setattr(Path, "iterdir", scan)
    await service.start()
    try:
        await asyncio.wait_for(monitor_polls.get(), timeout=5)
        case.check("degraded")
        diagnostics = service.failure_diagnostics
        assert diagnostics.code == "vrchat_scene_log_read_failed"
        assert diagnostics.fields["errno"] == 13
        assert "private" not in repr(diagnostics)
        unavailable = False
        case.path.write_text(_PAIR, encoding="utf-8")
        await case.poll("ready", 2)
        assert service.lifecycle_owner_snapshot()["file_observation_diagnostic_id"] is None
    finally:
        await service.close()


_INSTANCE = "wrld_12345678-1234-4234-8234-123456789012:2468"


def _private_block(instance: str, *, local: str = "Synthetic Self") -> list[str]:
    return [
        _line(f"Joining {instance}"),
        _line("Entering Room: synthetic fixture"),
        _join(local, _USER_A),
        _join("Synthetic Peer", _USER_B),
        _local_init(local),
    ]


def _append(path: Path, *lines: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def _pinned_service(
    snapshots: CountingSnapshots,
    watcher: PinnedWatcherFactory,
    log_directory: Path,
) -> VrchatSceneService:
    return VrchatSceneService(
        snapshots=snapshots,
        watcher_factory=watcher,  # type: ignore[arg-type]
        log_directory=log_directory,
        poll_interval_s=0.02,
        quiescence_s=0.05,
    )


def _room_service(tmp_path: Path):
    created = time.time() - 10
    path = tmp_path / _log_name(created)
    snapshots = CountingSnapshots()
    snapshots.items = (_snapshot(42, created, r"C:\Synthetic\VRChat.exe"),)
    watcher = PinnedWatcherFactory()
    service = _pinned_service(snapshots, watcher, tmp_path)
    service.log_owner = lambda pid, _stream: pid == 42
    service.quiescence_s = 0
    events = []
    service.set_room_observer(lambda room, required: events.append((room, required)))
    service._started = True
    return service, snapshots, watcher, path, events


@pytest.mark.parametrize(
    ("qualifiers", "eligible"),
    [
        (f"~friends({_USER_A})~region(jp)", True),
        (f"~hidden({_USER_A})~nonce(012abcdef)", True),
        (f"~private({_USER_A})", True),
        (f"~private({_USER_A})~canRequestInvite~region(jp)", True),
        ("~region(jp)", False),
        ("~group(grp_synthetic)~groupAccessType(plus)", False),
        (f"~hidden({_USER_A})~private({_USER_A})", False),
        (f"~newType({_USER_A})", False),
        (f"~friends({_USER_A})~mystery", False),
    ],
)
async def test_room_replay_exposes_only_the_current_instance_in_private_observer(
    tmp_path, qualifiers, eligible, caplog
):
    service, _, _, path, events = _room_service(tmp_path)
    instance = _INSTANCE + qualifiers
    _append(path, *_private_block(_INSTANCE + "0"), *_private_block(instance))
    try:
        await service._poll_once(service.generation)
        expected = RoomObservation(instance, frozenset({_USER_A, _USER_B}), _USER_A, eligible)
        assert events == [(None, True), (expected, True)]
        assert events[-1][0].names == {_USER_A: "Synthetic Self", _USER_B: "Synthetic Peer"}
        assert service.room_state() == (expected, True)
        assert service.snapshot().participant_count == 2
        diagnostics = repr((service.lifecycle_owner_snapshot(), service.snapshot(), service))
        diagnostics += caplog.text
        for sensitive in (instance, _USER_A, _USER_B, "Synthetic Self", "Synthetic Peer"):
            assert sensitive not in diagnostics
    finally:
        await service.close()


async def test_live_membership_cutoffs_are_ordered_even_within_one_read(tmp_path):
    service, _, _, path, events = _room_service(tmp_path)
    room = _INSTANCE + f"~friends({_USER_A})"
    _append(path, *_private_block(room))
    try:
        await service._poll_once(service.generation)
        events.clear()
        with path.open("ab") as stream:
            split = _join("Synthetic Third", _USER_C).encode()
            stream.write(split[:-6])
        await service._poll_once(service.generation)
        assert not events
        with path.open("ab") as stream:
            stream.write(split[-6:] + b"\n")
        _append(path, _leave("Synthetic Third", _USER_C))
        await service._poll_once(service.generation)
        assert [entry.members for entry, _ in events] == [
            frozenset({_USER_A, _USER_B, _USER_C}),
            frozenset({_USER_A, _USER_B}),
        ]
        events.clear()
        _append(path, _line("OnLeftRoom"), *_private_block(room))
        await service._poll_once(service.generation)
        assert events[0] == (None, True)
        assert events[-1][0].own_id == _USER_A
        _append(path, _line("OnPlayerJoined unknown-format"))
        await service._poll_once(service.generation)
        assert service.room_state() == (None, True)
    finally:
        await service.close()


@pytest.mark.parametrize(
    "conflict",
    [
        [_join("Synthetic Self", _USER_C)],
        [_join("Synthetic Self", _USER_C), _leave("Synthetic Self", _USER_A)],
        [_line(f"post login checks for Synthetic Self ({_USER_C})")],
        [_local_init("Synthetic SELF")],
    ],
)
async def test_ambiguous_or_contradictory_local_evidence_never_rebinds(tmp_path, conflict):
    service, _, _, path, _ = _room_service(tmp_path)
    room = _INSTANCE + f"~hidden({_USER_A})"
    _append(path, *_private_block(room), *conflict)
    try:
        await service._poll_once(service.generation)
        observed, required = service.room_state()
        assert required and (observed is None or observed.own_id is None)
        _append(
            path,
            _line(f"Joining {room}"),
            _join("Synthetic self", _USER_A),
            _local_init("Synthetic Self"),
        )
        await service._poll_once(service.generation)
        assert service.room_state()[0].own_id is None
    finally:
        await service.close()


async def test_terminal_closed_file_rotation_and_detach_do_not_serve_cached_roster(tmp_path):
    service, snapshots, watcher, path, events = _room_service(tmp_path)
    owned = path
    service.log_owner = lambda pid, stream: pid == 42 and Path(stream.name) == owned
    room = _INSTANCE + f"~private({_USER_A})"
    _append(path, *_private_block(room))
    try:
        await service._poll_once(service.generation)
        assert service.room_state()[0].own_id == _USER_A
        rotated = tmp_path / _log_name(time.time() - 2)
        owned = rotated
        _append(rotated, _local_init("Synthetic Self"), _join("Synthetic Self", _USER_A))
        await service._poll_once(service.generation)
        assert service.room_state() == (None, True)
        _append(rotated, *_private_block(room + "~region(jp)"))
        await service._poll_once(service.generation)
        assert service.room_state()[0].instance == room + "~region(jp)"
        snapshots.items = ()
        watcher.terminals[-1]("target_exited", None)
        await asyncio.sleep(0)
        assert events[-1] == (None, True)
        assert service.room_state() == (None, True)
        await service._poll_once(service.generation)
        assert service.room_state() == (None, False)
        service.set_room_observer(None)
        assert events[-1] == (None, True)
        snapshots.items = (_snapshot(43, time.time() - 1, r"C:\Synthetic\VRChat.exe"),)
        service.set_room_observer(lambda room, required: events.append((room, required)))
        await service._poll_once(service.generation)
        assert service.room_state() == (None, True)
        assert service.snapshot().participant_count == 2
    finally:
        await service.close()


async def test_absence_required_for_manual_mode_and_selected_vrchat_fails_closed(tmp_path):
    service, snapshots, _, path, events = _room_service(tmp_path)
    _append(path, *_private_block(_INSTANCE))
    discord = CaptureTargetIntent.process_target(ProcessCaptureTargetIntent.discord("stable"))
    vrchat = CaptureTargetIntent.process_target(
        ProcessCaptureTargetIntent.generic_executable(r"C:\Synthetic\VRChat.exe")
    )
    try:
        service.set_capture_target(discord)
        assert events == [(None, True)]
        snapshots.items += (_snapshot(43, time.time(), r"C:\Second\VRChat.exe"),)
        await service._poll_once(service.generation)
        assert service.room_state() == (None, True)
        snapshots.items = ()
        await service._poll_once(service.generation)
        assert service.room_state() == (None, False)
        service.set_capture_target(vrchat)
        assert service.room_state() == (None, True)
        service.set_capture_target(discord)
        assert service.room_state() == (None, False)
        snapshots.items = (_snapshot(44, time.time(), ""),)
        await service._poll_once(service.generation)
        assert service.room_state() == (None, True)
    finally:
        await service.close()


async def test_off_never_checks_log_ownership_and_enable_replays_current_room(tmp_path):
    service, _, _, path, events = _room_service(tmp_path)
    service.set_room_observer(None)
    checks = []

    def check_owner(pid, _stream):
        checks.append(pid)
        return True

    service.log_owner = check_owner
    _append(path, *_private_block(_INSTANCE))
    try:
        await service._poll_once(service.generation)
        assert service.snapshot().participant_count == 2
        assert not checks
        assert service.room_state() == (None, True)
        service.set_room_observer(lambda room, required: events.append((room, required)))
        await service._poll_once(service.generation)
        assert checks and service.room_state()[0].own_id == _USER_A
        service.set_room_observer(None)
        checks.clear()
        _append(path, _leave("Synthetic Peer", _USER_B))
        await service._poll_once(service.generation)
        assert not checks and service.snapshot().participant_count == 1
        assert service.room_state() == (None, True)
    finally:
        await service.close()


async def test_running_observer_tracks_quiet_owned_log_and_recovers_from_ambiguity(tmp_path):
    created = time.time() - 7200
    active = tmp_path / _log_name(created + 1800)
    newer_closed = tmp_path / _log_name(created + 3600)
    room = _INSTANCE + f"~hidden({_USER_A})"
    _append(active, *_private_block(room))
    _append(newer_closed, *_private_block(_INSTANCE))
    quiet_since = time.time() - 3600
    os.utime(active, (quiet_since, quiet_since))
    held = {active}
    watcher = PinnedWatcherFactory()
    snapshots = CountingSnapshots()
    snapshots.items = (_snapshot(42, created, r"C:\Synthetic\VRChat.exe"),)
    service = _pinned_service(snapshots, watcher, tmp_path)
    service.log_owner = lambda pid, stream: pid == 42 and Path(stream.name) in held
    updates = asyncio.Queue()
    service.set_room_observer(lambda room, required: updates.put_nowait((room, required)))
    current = (RoomObservation(room, frozenset({_USER_A, _USER_B}), _USER_A, True), True)

    async def next_update():
        return await asyncio.wait_for(updates.get(), 2)

    try:
        assert await next_update() == (None, True)
        await service.start()
        assert await next_update() == current
        held.add(newer_closed)
        assert await next_update() == (None, True)
        held.remove(newer_closed)
        assert await next_update() == current
        held.clear()
        assert await next_update() == (None, True)
        held.add(active)
        assert await next_update() == current
        watcher.terminals[-1]("identity_unavailable", None)
        assert await next_update() == (None, True)
        assert await next_update() == current
        service.stop_ingress()
        assert await next_update() == (None, True)
        assert service.room_state() == (None, True)
    finally:
        await service.close()
