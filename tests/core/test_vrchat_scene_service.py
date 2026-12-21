from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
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


def _roster_block(names: tuple[str, ...], ids: tuple[str, ...], local: str) -> list[str]:
    lines = [
        _line("Entering Room: Testville"),
        _line("Joining wrld_12345678-1234-4234-8234-123456789012:12345"),
    ]
    for name, user_id in zip(names, ids):
        lines.append(_join(name, user_id))
    for name in names:
        if name == local:
            lines.append(_local_init(name))
        else:
            lines.append(_remote_init(name))
    return lines


def _log_name(create_time: float) -> str:
    return time.strftime("output_log_%Y-%m-%d_%H-%M-%S.txt", time.localtime(create_time))


class FakeSnapshots:
    def __init__(self) -> None:
        self.items: tuple[ProcessSnapshot, ...] = ()

    def snapshots(self) -> tuple[ProcessSnapshot, ...]:
        return self.items


class FakeWatchHandle:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeWatcherFactory:
    def __init__(self, snapshots: FakeSnapshots) -> None:
        self.snapshots = snapshots
        self.terminals: list[Callable[[], None]] = []
        self.handles: list[FakeWatchHandle] = []

    def watch(self, identity: object, on_terminal: _WatchTerminal) -> FakeWatchHandle:
        handle = FakeWatchHandle()
        self.handles.append(handle)

        def terminal() -> None:
            self.snapshots.items = ()
            on_terminal("target_exited", None)

        self.terminals.append(terminal)
        return handle

    def latest_terminal(self) -> Callable[[], None]:
        return self.terminals[-1]


def _snapshot(pid: int, executable_path: str, create_time: float) -> ProcessSnapshot:
    return ProcessSnapshot(
        pid=pid,
        parent_pid=None,
        is_current_user=True,
        executable_path=executable_path,
        instance_id=f"{pid}:{create_time}",
    )


def _service(
    snapshots: FakeSnapshots,
    watcher: FakeWatcherFactory,
    log_directory: Path,
) -> VrchatSceneService:
    return VrchatSceneService(
        snapshots=snapshots,
        watcher_factory=watcher,  # type: ignore[arg-type]
        log_directory=log_directory,
        poll_interval_s=0.02,
        quiescence_s=0.05,
    )


async def _wait_for_status(service: VrchatSceneService, status: str) -> None:
    for _ in range(200):
        if service.snapshot().status == status:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"scene never reached {status}: {service.snapshot()}")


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


async def test_no_process_means_unavailable(tmp_path: Path) -> None:
    snapshots = FakeSnapshots()
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await asyncio.sleep(0.1)
        snapshot = service.snapshot()
        assert snapshot.status == "unavailable"
        assert snapshot.participant_count is None
    finally:
        await service.close()


async def test_process_start_after_app_start_reconstructs_roster(tmp_path: Path) -> None:
    snapshots = FakeSnapshots()
    watcher = FakeWatcherFactory(snapshots)
    service = _service(snapshots, watcher, tmp_path)
    await service.start()
    try:
        await asyncio.sleep(0.08)
        assert service.snapshot().status == "unavailable"

        create_time = time.time() - 5
        (tmp_path / _log_name(create_time)).write_text(
            "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
            encoding="utf-8",
        )
        snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)

        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 2
    finally:
        await service.close()


async def test_late_startup_inside_populated_instance_replays_roster(tmp_path: Path) -> None:
    create_time = time.time() - 5
    (tmp_path / _log_name(create_time)).write_text(
        "\n".join(_roster_block(("Self", "Peer", "Third"), (_USER_A, _USER_B, _USER_C), "Self"))
        + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 3
    finally:
        await service.close()


async def test_live_join_and_leave_update_ready_count(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(_join("Third", _USER_C) + "\n")
            stream.write(_remote_init("Third") + "\n")
        for _ in range(200):
            if service.snapshot().participant_count == 3:
                break
            await asyncio.sleep(0.02)
        assert service.snapshot().participant_count == 3

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(_leave("Peer", _USER_B) + "\n")
        for _ in range(200):
            if service.snapshot().participant_count == 2:
                break
            await asyncio.sleep(0.02)
        assert service.snapshot().participant_count == 2
    finally:
        await service.close()


async def test_instance_transition_clears_old_members(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(_line("OnLeftRoom") + "\n")
        await _wait_for_status(service, "unavailable")

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write("\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n")
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_unknown_leave_degrades_withheld_count(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(_leave("Ghost", "usr_99999999-9999-4999-8999-999999999999") + "\n")
        await _wait_for_status(service, "degraded")
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_process_exit_clears_snapshot_immediately(tmp_path: Path) -> None:
    create_time = time.time() - 5
    (tmp_path / _log_name(create_time)).write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    watcher = FakeWatcherFactory(snapshots)
    service = _service(snapshots, watcher, tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        watcher.latest_terminal()()
        await _wait_for_status(service, "unavailable")
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_partial_appended_line_produces_no_phantom_event(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write("2026.09.07 01:49:00 Debug      -  [Behaviour] OnPlayerJoined Parti")
            stream.flush()
        await asyncio.sleep(0.15)
        assert service.snapshot().participant_count == 1

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(f"alPeer ({_USER_B})\n")
            stream.write(_remote_init("PartialPeer") + "\n")
        for _ in range(200):
            if service.snapshot().participant_count == 2:
                break
            await asyncio.sleep(0.02)
        assert service.snapshot().participant_count == 2
    finally:
        await service.close()


async def test_log_rotation_rebuilds_new_roster(tmp_path: Path) -> None:
    first_start = time.time() - 300
    (tmp_path / _log_name(first_start)).write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", first_start),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        second_start = time.time() - 5
        (tmp_path / _log_name(second_start)).write_text(
            "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
            encoding="utf-8",
        )
        snapshots.items = (_snapshot(6100, "C:\\VRChat\\VRChat.exe", second_start),)

        for _ in range(300):
            snapshot = service.snapshot()
            if snapshot.status == "ready" and snapshot.participant_count == 1:
                break
            await asyncio.sleep(0.02)
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_truncation_never_exposes_stale_ready_count(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        log_path.write_text(
            "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
            encoding="utf-8",
        )
        for _ in range(300):
            snapshot = service.snapshot()
            if snapshot.status != "ready" or snapshot.participant_count == 1:
                break
            await asyncio.sleep(0.02)
        snapshot = service.snapshot()
        assert snapshot.participant_count in (None, 1)
        if snapshot.status == "ready":
            assert snapshot.participant_count == 1
    finally:
        await service.close()


async def test_deleted_log_degrades_instead_of_serving_stale_ready(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")
        log_path.unlink()
        await _wait_for_status(service, "degraded")
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_malformed_log_withholds_count_and_hides_payload(tmp_path: Path) -> None:
    create_time = time.time() - 5
    (tmp_path / _log_name(create_time)).write_text(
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
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await asyncio.sleep(0.3)
        snapshot = service.snapshot()
        assert snapshot.participant_count is None
        assert snapshot.status in ("syncing", "degraded")
        assert "NamelessWanderer" not in repr(snapshot)
        assert "example.invalid" not in repr(snapshot)
        assert "NamelessWanderer" not in repr(service.lifecycle_owner_snapshot())
    finally:
        await service.close()


async def test_non_ready_statuses_never_carry_count(tmp_path: Path) -> None:
    snapshots = FakeSnapshots()
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await asyncio.sleep(0.1)
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_close_clears_state_and_releases_tasks(tmp_path: Path) -> None:
    create_time = time.time() - 5
    (tmp_path / _log_name(create_time)).write_text(
        "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    watcher = FakeWatcherFactory(snapshots)
    service = _service(snapshots, watcher, tmp_path)
    await service.start()
    await _wait_for_status(service, "ready")

    await service.close()

    assert service.snapshot().status == "unavailable"
    assert service.snapshot().participant_count is None
    assert service._scope.active_task_names == ()
    assert all(handle.closed for handle in watcher.handles)

    await service.start()
    try:
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_generation_rejects_terminal_from_retired_lifecycle(tmp_path: Path) -> None:
    create_time = time.time() - 5
    (tmp_path / _log_name(create_time)).write_text(
        "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    watcher = FakeWatcherFactory(snapshots)
    service = _service(snapshots, watcher, tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")
        stale_terminal = watcher.terminals[0]

        snapshots.items = ()
        await _wait_for_status(service, "unavailable")

        stale_terminal()
        await asyncio.sleep(0.1)
        assert service.snapshot().status == "unavailable"
    finally:
        await service.close()


def test_snapshot_hides_ids_and_names() -> None:
    snapshots = FakeSnapshots()
    service = _service(snapshots, FakeWatcherFactory(snapshots), Path("."))

    assert _USER_A not in repr(service.snapshot())
    assert _USER_A not in repr(service.lifecycle_owner_snapshot())
    assert service.lifecycle_owner_snapshot()["owner"] == "VrchatSceneService"


@pytest.mark.parametrize("executable", ["C:\\Apps\\Other.exe", "", None])
async def test_non_vrchat_processes_are_ignored(tmp_path: Path, executable: object) -> None:
    snapshots = FakeSnapshots()
    snapshots.items = (
        ProcessSnapshot(
            pid=4242,
            parent_pid=None,
            is_current_user=True,
            executable_path=executable,  # type: ignore[arg-type]
            instance_id="4242:1234567890.0",
        ),
    )
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await asyncio.sleep(0.1)
        assert service.snapshot().status == "unavailable"
    finally:
        await service.close()


async def test_restart_rejects_stale_previous_log_until_delayed_fresh_log(
    tmp_path: Path,
) -> None:
    old_start = time.time() - 900
    old_path = tmp_path / _log_name(old_start)
    old_path.write_text(
        "\n".join(_roster_block(("OldSelf", "OldPeer"), (_USER_A, _USER_B), "OldSelf")) + "\n",
        encoding="utf-8",
    )
    exited = time.time() - 60
    os.utime(old_path, (exited, exited))
    snapshots = FakeSnapshots()
    watcher = FakeWatcherFactory(snapshots)
    service = _service(snapshots, watcher, tmp_path)
    await service.start()
    try:
        create_time = time.time() - 5
        snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)

        await asyncio.sleep(0.25)
        assert service.snapshot().status in ("unavailable", "syncing")
        assert service.snapshot().participant_count is None

        (tmp_path / _log_name(create_time)).write_text(
            "\n".join(_roster_block(("NewSelf",), (_USER_C,), "NewSelf")) + "\n",
            encoding="utf-8",
        )
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_restart_rejects_prior_log_with_recent_exit_flush(tmp_path: Path) -> None:
    old_start = time.time() - 900
    old_path = tmp_path / _log_name(old_start)
    old_path.write_text(
        "\n".join(_roster_block(("OldSelf", "OldPeer"), (_USER_A, _USER_B), "OldSelf")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    watcher = FakeWatcherFactory(snapshots)
    service = _service(snapshots, watcher, tmp_path)
    await service.start()
    try:
        create_time = time.time() - 5
        snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
        await asyncio.sleep(0.15)
        with open(old_path, "a", encoding="utf-8") as stream:
            stream.write(
                _line("OnPlayerJoined LateFlush (usr_99999999-9999-4999-8999-999999999999)")
            )
            stream.write("\n")
        await asyncio.sleep(0.25)
        assert service.snapshot().status in ("unavailable", "syncing")
        assert service.snapshot().participant_count is None

        (tmp_path / _log_name(create_time)).write_text(
            "\n".join(_roster_block(("NewSelf",), (_USER_C,), "NewSelf")) + "\n",
            encoding="utf-8",
        )
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_rotation_substantially_after_process_start_rebuilds(tmp_path: Path) -> None:
    create_time = time.time() - 5
    first_path = tmp_path / _log_name(create_time)
    first_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 2

        rotated_name = time.strftime("output_log_%Y-%m-%d_%H-%M-%S.txt", time.localtime())
        (tmp_path / rotated_name).write_text(
            "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
            encoding="utf-8",
        )
        for _ in range(300):
            snapshot = service.snapshot()
            if snapshot.status == "ready" and snapshot.participant_count == 1:
                break
            await asyncio.sleep(0.02)
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_late_app_start_long_running_process_selects_active_log(
    tmp_path: Path,
) -> None:
    create_time = time.time() - 7200
    (tmp_path / _log_name(create_time)).write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 2
    finally:
        await service.close()


async def test_same_size_replacement_rebuilds_without_stale_ready(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 2

        replacement = "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n"
        padding = log_path.stat().st_size - len(replacement.encode("utf-8")) - 1
        assert padding > 0
        replacement += "x" * padding + "\n"
        staging = tmp_path / "output_log_staging.txt"
        staging.write_bytes(replacement.encode("utf-8"))
        assert staging.stat().st_size == log_path.stat().st_size
        os.replace(staging, log_path)

        stale_ready_seen = False
        for _ in range(300):
            snapshot = service.snapshot()
            if snapshot.status != "ready" or snapshot.participant_count != 2:
                break
            await asyncio.sleep(0.02)
        for _ in range(300):
            snapshot = service.snapshot()
            if snapshot.status == "ready" and snapshot.participant_count == 2:
                stale_ready_seen = True
            if snapshot.status == "ready" and snapshot.participant_count == 1:
                break
            await asyncio.sleep(0.02)
        assert stale_ready_seen is False
        assert service.snapshot().participant_count == 1
        assert set(service._tracker._members) == {_USER_A}
    finally:
        await service.close()


async def test_unrelated_log_traffic_does_not_block_ready(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    await service.start()
    try:
        noise = "\n".join(
            f"2026.09.07 01:49:{second:02d} Debug      -  [UdonBehaviour] ambient tick {index}"
            for index, second in enumerate(range(30, 60))
        )
        for _ in range(100):
            if service.snapshot().status == "ready":
                break
            with open(log_path, "a", encoding="utf-8") as stream:
                stream.write(noise + "\n")
            await asyncio.sleep(0.03)
        assert service.snapshot().status == "ready"
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_lifecycle_end_clears_buffered_raw_payload(tmp_path: Path) -> None:
    create_time = time.time() - 5
    log_path = tmp_path / _log_name(create_time)
    log_path.write_text(
        "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    watcher = FakeWatcherFactory(snapshots)
    service = _service(snapshots, watcher, tmp_path)
    await service.start()
    try:
        await _wait_for_status(service, "ready")

        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write("2026.09.07 01:49:00 Debug      -  [Behaviour] OnPlayerJoined Hal")
            stream.flush()
        await asyncio.sleep(0.15)
        assert service._tailer._pending_text != ""

        watcher.latest_terminal()()
        await _wait_for_status(service, "unavailable")
        assert service._tailer._pending_text == ""
        assert service._tailer.active_path is None
    finally:
        await service.close()
        assert service._tailer._pending_text == ""
        assert service._tailer.active_path is None


class CountingSnapshots(FakeSnapshots):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def snapshots(self) -> tuple[ProcessSnapshot, ...]:
        self.calls += 1
        return self.items


class PinnedWatchHandle:
    def __init__(self, *, identity_verified: bool = True, alive: bool = True) -> None:
        self.identity_verified = identity_verified
        self._alive = alive
        self.closed = False

    @property
    def watch_thread_alive(self) -> bool:
        return self._alive

    def kill_thread(self) -> None:
        self._alive = False

    def close(self) -> None:
        self.closed = True


class PinnedWatcherFactory:
    def __init__(
        self,
        *,
        identity_verified: bool = True,
        alive: bool = True,
        raise_on_watch: bool = False,
    ) -> None:
        self.identity_verified = identity_verified
        self.alive = alive
        self.raise_on_watch = raise_on_watch
        self.terminals: list[_WatchTerminal] = []
        self.handles: list[PinnedWatchHandle] = []

    def watch(self, identity: object, on_terminal: _WatchTerminal) -> PinnedWatchHandle:
        if self.raise_on_watch:
            raise RuntimeError("watch registration failed")
        handle = PinnedWatchHandle(identity_verified=self.identity_verified, alive=self.alive)
        self.handles.append(handle)
        self.terminals.append(on_terminal)
        return handle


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


async def _ready_pinned(
    tmp_path: Path,
    names: tuple[str, ...],
    ids: tuple[str, ...],
    watcher: PinnedWatcherFactory,
) -> tuple[CountingSnapshots, VrchatSceneService, float]:
    create_time = time.time() - 5
    (tmp_path / _log_name(create_time)).write_text(
        "\n".join(_roster_block(names, ids, names[0])) + "\n",
        encoding="utf-8",
    )
    snapshots = CountingSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _pinned_service(snapshots, watcher, tmp_path)
    await service.start()
    await _wait_for_status(service, "ready")
    return snapshots, service, create_time


async def test_pinned_healthy_watch_skips_enumeration_while_logs_update(
    tmp_path: Path,
) -> None:
    snapshots, service, _ = await _ready_pinned(
        tmp_path, ("Self",), (_USER_A,), PinnedWatcherFactory()
    )
    try:
        assert service.snapshot().participant_count == 1
        pinned_instance = service._instance_id
        snapshots.calls = 0
        log_path = next(tmp_path.iterdir())
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(_join("Peer", _USER_B) + "\n")
            stream.write(_remote_init("Peer") + "\n")
        for _ in range(10):
            await service._poll_once(service._generation)
        assert snapshots.calls == 0
        assert service._instance_id == pinned_instance
        await asyncio.sleep(0.15)
        for _ in range(200):
            if service.snapshot().participant_count == 2:
                break
            await service._poll_once(service._generation)
        assert service.snapshot().participant_count == 2
    finally:
        await service.close()


async def test_pinned_service_ignores_newer_second_process(tmp_path: Path) -> None:
    snapshots, service, create_time = await _ready_pinned(
        tmp_path, ("Self",), (_USER_A,), PinnedWatcherFactory()
    )
    try:
        newer_start = time.time() - 1
        snapshots.items = (
            _snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),
            _snapshot(6100, "C:\\VRChat\\VRChat.exe", newer_start),
        )
        snapshots.calls = 0
        for _ in range(10):
            await service._poll_once(service._generation)
        await asyncio.sleep(0.15)
        assert snapshots.calls == 0
        assert service._instance_id == f"4242:{create_time}"
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


async def test_exit_while_appended_join_is_being_read_cannot_republish_old_roster(tmp_path):
    create_time = time.time() - 5
    path = tmp_path / _log_name(create_time)
    path.write_text("\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n")
    snapshots = CountingSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    watcher = PinnedWatcherFactory()
    service = VrchatSceneService(
        snapshots=snapshots,
        watcher_factory=watcher,
        log_directory=tmp_path,
        poll_interval_s=3600,
        quiescence_s=0,
    )
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    await service.start()
    try:
        await _wait_for_status(service, "ready")
        parse = service._tailer.project_line

        def held_parse(line):
            event = parse(line)
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            return event

        service._tailer.project_line = held_parse
        with path.open("a", encoding="utf-8") as stream:
            stream.write(_join("Peer", _USER_B) + "\n")
        async with asyncio.TaskGroup() as group:
            group.create_task(service._poll_once(service.generation))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                snapshots.items = ()
                watcher.terminals[-1]("target_exited", None)
                await _wait_for_status(service, "unavailable")
            finally:
                release.set()
        assert service.snapshot().status == "unavailable"
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_terminal_resumes_discovery_and_reused_pid_restart_rebuilds(
    tmp_path: Path,
) -> None:
    watcher = PinnedWatcherFactory()
    snapshots, service, _ = await _ready_pinned(
        tmp_path, ("Self", "Peer"), (_USER_A, _USER_B), watcher
    )
    try:
        assert service.snapshot().participant_count == 2
        snapshots.calls = 0
        for _ in range(5):
            await service._poll_once(service._generation)
        snapshots.items = ()
        watcher.terminals[-1]("target_exited", None)
        await _wait_for_status(service, "unavailable")
        snapshots.calls = 0
        new_start = time.time()
        (tmp_path / _log_name(new_start)).write_text(
            "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n",
            encoding="utf-8",
        )
        snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", new_start),)
        await _wait_for_status(service, "ready")
        assert snapshots.calls > 0
        assert service._instance_id == f"4242:{new_start}"
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


@pytest.mark.parametrize("reason", ["target_exited", "target_identity_mismatch"])
async def test_watch_rejects_obsolete_process_before_scene_log_replay(tmp_path, reason):
    class Rejected(PinnedWatcherFactory):
        def watch(self, identity, on_terminal):
            handle = super().watch(identity, on_terminal)
            handle.terminal_reason = reason
            return handle

    snapshots = CountingSnapshots()
    created = time.time() - 1
    snapshots.items = (_snapshot(42, r"C:\VRChat\VRChat.exe", created),)
    (tmp_path / _log_name(created)).write_text(
        "\n".join(_roster_block(("Self",), (_USER_A,), "Self")) + "\n", encoding="utf-8"
    )
    watcher = Rejected(identity_verified=False)
    service = _pinned_service(snapshots, watcher, tmp_path)
    service.quiescence_s = 0
    service._started = True
    try:
        await service._poll_once(service.generation)
        assert service.snapshot().status == "unavailable"
        assert watcher.handles[0].closed
        service.watcher_factory = PinnedWatcherFactory()
        await service._poll_once(service.generation)
        assert service.snapshot().participant_count == 1
    finally:
        await service.close()


@pytest.mark.parametrize("at_registration", [False, True])
async def test_watch_error_reports_cause_and_keeps_process_discovery(tmp_path, at_registration):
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
    snapshots, service, _ = await _ready_pinned(tmp_path, ("Self",), (_USER_A,), watcher)
    try:
        if not at_registration:
            watcher.terminals[0]("identity_unavailable", cause)
            await asyncio.sleep(0)
        assert service.failure_diagnostics is cause
        assert service.snapshot().participant_count == 1
        assert watcher.handles[0].closed
        snapshots.items = ()
        await service._poll_once(service.generation)
        assert service.snapshot().status == "unavailable"
    finally:
        await service.close()


async def test_invalid_watch_falls_back_to_enumeration(tmp_path: Path) -> None:
    snapshots, service, _ = await _ready_pinned(
        tmp_path, ("Self",), (_USER_A,), PinnedWatcherFactory(identity_verified=False)
    )
    try:
        snapshots.calls = 0
        for _ in range(5):
            await service._poll_once(service._generation)
        assert snapshots.calls >= 5
        assert service.snapshot().status == "ready"
        snapshots.items = ()
        await _wait_for_status(service, "unavailable")
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_watch_registration_exception_falls_back_to_enumeration(
    tmp_path: Path,
) -> None:
    snapshots, service, _ = await _ready_pinned(
        tmp_path, ("Self",), (_USER_A,), PinnedWatcherFactory(raise_on_watch=True)
    )
    try:
        assert service._watch is None
        snapshots.calls = 0
        for _ in range(5):
            await service._poll_once(service._generation)
        assert snapshots.calls >= 5
        assert service.snapshot().status == "ready"
        snapshots.items = ()
        await _wait_for_status(service, "unavailable")
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_dead_watch_thread_resumes_discovery(tmp_path: Path) -> None:
    watcher = PinnedWatcherFactory()
    snapshots, service, _ = await _ready_pinned(tmp_path, ("Self",), (_USER_A,), watcher)
    try:
        snapshots.calls = 0
        for _ in range(5):
            await service._poll_once(service._generation)
        assert snapshots.calls == 0
        watcher.handles[0].kill_thread()
        for _ in range(5):
            await service._poll_once(service._generation)
        assert snapshots.calls >= 5
        snapshots.items = ()
        await _wait_for_status(service, "unavailable")
        assert service.snapshot().participant_count is None
    finally:
        await service.close()


async def test_first_replay_ingests_roster_before_next_poll(tmp_path: Path) -> None:
    create_time = time.time() - 5
    (tmp_path / _log_name(create_time)).write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = CountingSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _pinned_service(snapshots, PinnedWatcherFactory(), tmp_path)
    service._started = True
    try:
        await service._poll_once(service._generation)
        assert snapshots.calls == 1
        assert service._log_candidate is not None
        assert service.snapshot().status == "syncing"
        assert set(service._tracker._members) == {_USER_A, _USER_B}
    finally:
        await service.close()


_SCENE_LOGGER = "puripuly_heart.core.vrchat_scene_service"


async def test_deleted_log_warns_with_safe_reason_without_file_name(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    create_time = time.time() - 5
    file_name = _log_name(create_time)
    log_path = tmp_path / file_name
    log_path.write_text(
        "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
        encoding="utf-8",
    )
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", create_time),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    with caplog.at_level(logging.INFO, logger=_SCENE_LOGGER):
        await service.start()
        try:
            await _wait_for_status(service, "ready")
            caplog.clear()
            log_path.unlink()
            await _wait_for_status(service, "degraded")
        finally:
            await service.close()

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
    tmp_path, monkeypatch
):
    snapshots = FakeSnapshots()
    snapshots.items = (_snapshot(4242, "C:\\VRChat\\VRChat.exe", time.time() - 5),)
    service = _service(snapshots, FakeWatcherFactory(snapshots), tmp_path)
    original = Path.iterdir
    unavailable = True

    def scan(path):
        if unavailable:
            raise PermissionError(13, "private scene log directory")
        return original(path)

    monkeypatch.setattr(Path, "iterdir", scan)
    await service.start()
    try:
        await _wait_for_status(service, "degraded")
        diagnostics = service.failure_diagnostics
        assert diagnostics.code == "vrchat_scene_log_read_failed"
        assert diagnostics.fields["errno"] == 13
        assert "private" not in repr(diagnostics)
        unavailable = False
        create_time = time.time() - 5
        (tmp_path / _log_name(create_time)).write_text(
            "\n".join(_roster_block(("Self", "Peer"), (_USER_A, _USER_B), "Self")) + "\n",
            encoding="utf-8",
        )
        await _wait_for_status(service, "ready")
        assert service.snapshot().participant_count == 2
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


def _room_service(tmp_path: Path):
    created = time.time() - 10
    path = tmp_path / _log_name(created)
    snapshots = CountingSnapshots()
    snapshots.items = (_snapshot(42, r"C:\Synthetic\VRChat.exe", created),)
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
        snapshots.items = (_snapshot(43, r"C:\Synthetic\VRChat.exe", time.time() - 1),)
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
        snapshots.items += (_snapshot(43, r"C:\Second\VRChat.exe", time.time()),)
        await service._poll_once(service.generation)
        assert service.room_state() == (None, True)
        snapshots.items = ()
        await service._poll_once(service.generation)
        assert service.room_state() == (None, False)
        service.set_capture_target(vrchat)
        assert service.room_state() == (None, True)
        service.set_capture_target(discord)
        assert service.room_state() == (None, False)
        snapshots.items = (_snapshot(44, "", time.time()),)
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
    snapshots.items = (_snapshot(42, r"C:\Synthetic\VRChat.exe", created),)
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
