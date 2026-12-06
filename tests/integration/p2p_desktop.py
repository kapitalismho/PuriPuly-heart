from __future__ import annotations

import asyncio
import ctypes
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from ctypes import wintypes
from pathlib import Path
from uuid import uuid4

from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.manifest import OVERLAY_CONTRACT_VERSION, OverlayLaunchManifest


@asynccontextmanager
async def desktop_caption_destination(presenter, profile):
    destination = os.environ.get("PURI_TEST_P2P_DESKTOP")
    if not destination:
        yield None
        return
    import psutil

    view = Path(os.environ["FLET_VIEW_PATH"])
    if not (view / "flet.exe").is_file() or not (view / "puripuly-flet-client.json").is_file():
        raise ValueError("desktop readback requires the prebuilt Puri Flet client")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "peer-caption.png"
    if output.exists():
        raise FileExistsError(output)
    token, instance = uuid4().hex, uuid4().hex
    bridge = OverlayBridge(
        token, overlay_instance_id=instance, desktop_runtime_controls_enabled=True
    )
    bridge.set_initial_desktop_runtime_controls(
        [{"command": "apply_window_bounds", "x": 50, "y": 50, "width": 960, "height": 240}]
    )
    await bridge.start()
    presenter.attach_bridge(bridge)
    process = None
    try:
        manifest = OverlayLaunchManifest(
            OVERLAY_CONTRACT_VERSION,
            "fixture",
            instance,
            bridge.url,
            token,
            os.getpid(),
            15000,
            str(profile),
            "info",
            "en",
        )
        config = profile / "overlay.json"
        config.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
        with (profile / "overlay-output.txt").open("wb") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "puripuly_heart.ui.desktop_overlay",
                    "--config",
                    str(config),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        async with asyncio.timeout(20):
            while True:
                event = await bridge.messages.get()
                if event.get("type") == "startup_error":
                    raise AssertionError(("desktop startup", event.get("failure_reason")))
                if event.get("type") == "overlay_ready":
                    break
        yield lambda: capture_owned_caption(process.pid, output)
    finally:
        presenter.detach_bridge()
        try:
            if process is not None:
                await bridge.broadcast_shutdown()
                try:
                    await asyncio.to_thread(process.wait, 8)
                except subprocess.TimeoutExpired:
                    children = psutil.Process(process.pid).children(recursive=True)
                    process.kill()
                    for child in children:
                        if child.is_running():
                            child.kill()
                    await asyncio.to_thread(process.wait, 3)
                    raise
                assert process.returncode == 0
        finally:
            await bridge.stop()


def capture_owned_caption(host_pid, output):
    import psutil
    from PIL import ImageGrab

    user32 = ctypes.windll.user32
    pids = {
        child.pid
        for child in psutil.Process(host_pid).children(recursive=True)
        if child.name().lower() == "flet.exe"
    }
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids and user32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(128)
            user32.GetWindowTextW(hwnd, title, len(title))
            if "Overlay" in title.value:
                found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    assert len(found) == 1, "expected one visible overlay owned by this test process"
    ImageGrab.grab(window=found[0]).save(output)
