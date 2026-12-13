from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from puripuly_heart.app.adapters.peer_capture.peer_capture_target_resolver import (
    PeerCaptureTargetResolverAdapter,
)
from puripuly_heart.core.peer_capture import (
    PeerCaptureTargetIntent,
    PeerCaptureTargetStatus,
)


async def test_ordinary_cancelled_process_resolution_owns_inventory_until_exit():
    loop = asyncio.get_running_loop()
    entered, finished, release = asyncio.Event(), threading.Event(), threading.Event()
    target = PeerCaptureTargetIntent(
        kind="process", process_kind="discord", discord_channel="stable"
    )

    class Resolver:
        def resolve_for_start(self, _):
            loop.call_soon_threadsafe(entered.set)
            release.wait()
            finished.set()
            return SimpleNamespace(identity=object(), unavailable_reason=None)

    adapter = PeerCaptureTargetResolverAdapter(Resolver)
    task = asyncio.create_task(adapter.resolve(target))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done() and not finished.is_set()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert finished.is_set()
    assert (await adapter.resolve(target)).status is PeerCaptureTargetStatus.RESOLVED
