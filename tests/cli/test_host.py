from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from puripuly_heart.app.ports.canonical_settings_persistence import (
    CanonicalSettingsPersistenceError,
)
from puripuly_heart.app.services.application_shutdown import (
    ApplicationShutdownCoordinator,
    application_shutdown_callback,
)
from puripuly_heart.cli.host import HostedApplication, run_headless
from puripuly_heart.core import windows_process_ownership
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
from puripuly_heart.core.lifecycle import SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL


@pytest.fixture
def controlled_host():
    control = SimpleNamespace(bind_instance=Mock(), freeze_ingress=Mock())
    lifecycle = SimpleNamespace(
        set_primary_failure=Mock(),
        set_cleanup_settlement_required=Mock(),
        shutdown=AsyncMock(),
    )
    boundary = SimpleNamespace(
        control=lambda: control,
        application_lifecycle=lambda: lifecycle,
        register_application_shutdown_callbacks=Mock(),
        start=AsyncMock(),
        stop=AsyncMock(),
    )
    lease = SimpleNamespace(publish=Mock(), unpublish=Mock(), close=Mock())
    host = HostedApplication(boundary, lease)
    host.server = SimpleNamespace(
        start=AsyncMock(return_value=32123),
        close=AsyncMock(),
        freeze=Mock(),
    )
    return host


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ready", "cancel", "failure", "close"])
async def test_control_publication_keeps_loop_responsive_and_owns_lease_until_drained(
    controlled_host, outcome
):
    host = controlled_host
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    events = []
    threads = []

    def publish(**endpoint):
        threads.append(threading.get_ident())
        assert endpoint == {
            "port": 32123,
            "token": host.token,
            "instance_id": host.instance_id,
        }
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(3)
        host.lease.close.assert_not_called()
        events.append("publication-finished")
        if outcome == "failure":
            raise OSError("synthetic publication failure")

    host.lease.publish.side_effect = publish
    host.server.close.side_effect = lambda: events.append("server-closed")
    host.lease.close.side_effect = lambda: events.append("lease-closed")
    start = asyncio.create_task(host.start())
    close = None
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.sleep(0)
        assert not start.done()
        assert threads != [loop_thread]
        if outcome == "cancel":
            start.cancel()
            await asyncio.sleep(0)
            start.cancel()
        elif outcome == "close":
            close = asyncio.create_task(host.close())
        await asyncio.sleep(0)
        if outcome != "ready":
            assert not start.done()
        host.lease.close.assert_not_called()
        release.set()
        if outcome in {"cancel", "close"}:
            with pytest.raises(asyncio.CancelledError):
                await start
        elif outcome == "failure":
            with pytest.raises(OSError, match="publication failure"):
                await start
        else:
            await start
            host.server.close.assert_not_awaited()
            host.lease.close.assert_not_called()
        if close is not None:
            await close
        if outcome != "ready":
            assert events.index("publication-finished") < events.index("lease-closed")
            host.server.close.assert_awaited()
            host.lease.close.assert_called()
            host.lease.unpublish.assert_called_once()
    finally:
        release.set()
        await asyncio.gather(start, return_exceptions=True)
        if close is not None:
            await asyncio.gather(close, return_exceptions=True)
        await host.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["before_start", "boundary_start", "server_start"])
async def test_close_before_publication_never_advertises_or_resurrects_endpoint(
    controlled_host, phase
):
    host = controlled_host
    entered = asyncio.Event()
    release = asyncio.Event()

    async def gated_start():
        entered.set()
        await release.wait()
        return 32123

    if phase == "before_start":
        await host.close()
    elif phase == "boundary_start":
        host.boundary.start.side_effect = gated_start
    else:
        host.server.start.side_effect = gated_start
    start = asyncio.create_task(host.start())
    close = None
    try:
        if phase != "before_start":
            await asyncio.wait_for(entered.wait(), 1)
            close = asyncio.create_task(host.close())
            await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await start
        if close is not None:
            await close
        host.lease.publish.assert_not_called()
        host.lease.close.assert_called()
        if phase == "before_start":
            host.boundary.start.assert_not_awaited()
        if phase != "server_start":
            host.server.start.assert_not_awaited()
    finally:
        release.set()
        await asyncio.gather(start, return_exceptions=True)
        if close is not None:
            await asyncio.gather(close, return_exceptions=True)
        await host.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["bind_failure", "cancel", "concurrent_shutdown"])
async def test_interrupted_server_start_retires_endpoint_and_holds_lease_through_drain(
    controlled_host, outcome
):
    host = controlled_host
    entered = asyncio.Event()
    deadline_reached = asyncio.Event()
    release = asyncio.Event()
    receiver_closed = asyncio.Event()
    receiver_closed_at_unlock = []
    host.lease.close.side_effect = lambda: receiver_closed_at_unlock.append(
        receiver_closed.is_set()
    )

    async def drain():
        await release.wait()
        receiver_closed.set()

    callbacks = host.boundary.register_application_shutdown_callbacks.call_args.args[0]
    lifecycle = ApplicationShutdownCoordinator(
        (
            *callbacks,
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="Receiver",
                callback_name="close",
                callback=drain,
                timeout_seconds=0.001,
            ),
        ),
        task_settle_timeout_seconds=0.001,
    )
    host.boundary.application_lifecycle = lambda: lifecycle
    capture_stall = lifecycle.capture_stall_diagnostic

    def capture_deadline():
        deadline_reached.set()
        return capture_stall()

    lifecycle.capture_stall_diagnostic = capture_deadline
    original = OSError(98, "private server startup error")

    async def interrupted():
        entered.set()
        if outcome == "bind_failure":
            raise original
        await asyncio.Event().wait()

    host.server.start.side_effect = interrupted
    start = asyncio.create_task(host.start())
    shutdown = None
    try:
        await asyncio.wait_for(entered.wait(), 1)
        if outcome == "concurrent_shutdown":
            shutdown = asyncio.create_task(lifecycle.shutdown())
        elif outcome == "cancel":
            start.cancel()
        await asyncio.wait_for(deadline_reached.wait(), 1)
        if outcome == "concurrent_shutdown":
            assert not shutdown.done()
        start.cancel()
        await asyncio.sleep(0)
        start.cancel()
        await asyncio.sleep(0)
        assert not lifecycle.is_terminal
        assert not start.done()
        host.lease.publish.assert_not_called()
        host.server.close.assert_awaited_once()
        host.lease.unpublish.assert_called_once()
        host.lease.close.assert_not_called()
    finally:
        release.set()
        if outcome == "concurrent_shutdown" and not start.cancelling():
            start.cancel()
        (result,) = await asyncio.gather(start, return_exceptions=True)
        if shutdown is not None:
            with pytest.raises(TimeoutError):
                await shutdown
    if outcome == "bind_failure":
        assert result is original
        diagnostics = original.failure_diagnostics
        assert diagnostics.fields["errno"] == 98
        assert diagnostics.causes[-1].fields["exception_class"] == "TimeoutError"
        assert "private" not in repr(diagnostics)
    else:
        assert isinstance(result, asyncio.CancelledError)
    assert receiver_closed_at_unlock == [True]


@pytest.mark.asyncio
async def test_startup_failure_survives_endpoint_and_lease_cleanup_failures(controlled_host):
    host = controlled_host
    original = PermissionError(13, "private startup content")
    host.boundary.start.side_effect = original
    host.server.close.side_effect = OSError(5, "private endpoint cleanup")
    host.lease.close.side_effect = RuntimeError("private lease cleanup")
    with pytest.raises(PermissionError) as caught:
        await host.start()
    assert caught.value is original
    diagnostics = original.failure_diagnostics
    assert diagnostics.fields["errno"] == 13
    assert diagnostics.causes[-1].fields["errno"] == 5
    assert diagnostics.causes[-1].causes[-1].fields["exception_class"] == "RuntimeError"
    assert "private" not in repr(diagnostics)
    host.lease.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("damaged", "reason"), [(False, "settings_unreadable"), (True, "settings_damaged")]
)
async def test_window_is_told_whether_settings_are_unreadable_or_damaged(
    tmp_path, monkeypatch, capsys, caplog, damaged, reason
):
    monkeypatch.setattr(windows_process_ownership, "retain_current_process_job", lambda: None)
    settings = tmp_path / "settings.json"
    if damaged:
        settings.write_text("{", encoding="utf-8")
    else:
        settings.mkdir()

    with pytest.raises(CanonicalSettingsPersistenceError):
        await run_headless(settings, attended=True)

    announced = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (announced["state"], announced["reason"]) == ("failed", reason)
    logged = [vars(record).get(DIAGNOSTIC_RECORD_ATTRIBUTE) for record in caplog.records]
    assert announced["diagnostic_id"] in [entry[0].diagnostic_id for entry in logged if entry]
