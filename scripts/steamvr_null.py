from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from uuid import uuid4

import psutil
from PIL import Image

from puripuly_heart.core.windows_process_ownership import WindowsKillOnCloseProcessJob

ROOT = Path(__file__).resolve().parents[1]
LOADER = ROOT / "third_party/openvr/win64/openvr_api.dll"
VR_PROCESSES = {
    "vrserver.exe",
    "vrmonitor.exe",
    "vrcompositor.exe",
    "vrstartup.exe",
    "vrdashboard.exe",
    "vrprismhost.exe",
    "vrwebhelper.exe",
    "vrserverhelper.exe",
    "vrchat.exe",
}


def _digest(path: Path) -> str | None:
    if not path.exists():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _running() -> set[str]:
    return {(p.info["name"] or "").lower() for p in psutil.process_iter(["name"])} & VR_PROCESSES


def _require_idle() -> None:
    if busy := _running():
        raise RuntimeError(f"SteamVR or VRChat already in use: {sorted(busy)}")


@contextmanager
def _exclusive() -> Iterator[None]:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.CreateMutexW(None, False, r"Local\PuriPulyNullHeadset")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if ctypes.get_last_error() == 183:
            raise RuntimeError("Another Null Driver probe owns the session")
        _require_idle()
        yield
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def _profile(home: Path, quality: int, model: str) -> Iterator[dict[str, str]]:
    if quality not in range(5):
        raise ValueError("overlayRenderQuality_2 must be 0 through 4")
    registry = Path(os.environ["LOCALAPPDATA"]) / "openvr/openvrpaths.vrpath"
    paths = json.loads(registry.read_text(encoding="utf-8-sig"))
    runtime = Path(paths["runtime"][0]).resolve(strict=True)
    normal = Path(paths["config"][0])
    files = [
        registry,
        normal / "steamvr.vrsettings",
        normal / "chaperone_info.vrchap",
        normal / "appconfig.json",
    ]
    original = {path: _digest(path) for path in files}
    config, logs, override = home / "config", home / "logs", home / "openvrpaths.vrpath"
    config.mkdir()
    logs.mkdir()
    isolated = {
        "runtime": [str(runtime)],
        "config": [str(config)],
        "log": [str(logs)],
        "external_drivers": [],
        "jsonid": "vrpathreg",
        "version": 1,
    }
    override.write_text(json.dumps(isolated), encoding="utf-8")
    settings = {
        "steamvr": {
            "forcedDriver": "null",
            "requireHmd": False,
            "startMonitorFromAppLaunch": False,
            "startCompositorFromAppLaunch": True,
            "startDashboardFromAppLaunch": False,
            "startOverlayAppsFromDashboard": False,
            "enableHomeApp": False,
            "activateMultipleDrivers": False,
            "overlayRenderQuality_2": quality,
        },
        "driver_null": {
            "enable": True,
            "modelNumber": model,
            "serialNumber": model,
            "windowX": 20,
            "windowY": 20,
        },
        "power": {"pauseCompositorOnStandby": False, "powerOffOnExit": False},
        "dashboard": {"enableDashboard": False},
    }
    (config / "steamvr.vrsettings").write_text(json.dumps(settings), encoding="utf-8")
    overrides = {
        "VR_OVERRIDE": str(runtime),
        "VR_PATHREG_OVERRIDE": str(override),
        "VR_CONFIG_PATH": str(config),
        "VR_LOG_PATH": str(logs),
    }
    try:
        tool = runtime / "bin/win64/vrpathreg.exe"
        result = subprocess.run(
            [tool, "show"],
            cwd=tool.parent,
            env={**os.environ, **overrides},
            capture_output=True,
            timeout=6,
            check=True,
            encoding="utf-8",
        )
        routes = dict(line.split(" = ", 1) for line in result.stdout.splitlines() if " = " in line)
        for name, target in [("Runtime", runtime), ("Config", config), ("Log", logs)]:
            if Path(routes.get(f"{name} path", "")) != target:
                raise RuntimeError(f"OpenVR did not select the isolated {name} path")
        yield overrides
    finally:
        changed = [path.name for path, digest in original.items() if _digest(path) != digest]
        if changed:
            raise RuntimeError(f"Normal OpenVR files changed during the probe: {changed}")


class NullHeadset:
    def __init__(
        self,
        env: dict[str, str],
        output: Path,
        child: subprocess.Popen[str],
        pool: ThreadPoolExecutor,
    ):
        self.env = env
        self.output = output
        self._child = child
        self._pool = pool
        self._sample = 0

    def _receive(self) -> dict:
        for line in self._child.stdout:
            if line.startswith("mirror:"):
                return json.loads(line.removeprefix("mirror:"))
        raise RuntimeError(f"Mirror probe exited; see {self.output / 'probe.log'}")

    def _command(self, command: str, event: str, timeout: int = 15) -> None:
        self._child.stdin.write(command + "\n")
        self._child.stdin.flush()
        record = self._pool.submit(self._receive).result(timeout=timeout)
        if record["event"] != event:
            raise RuntimeError(f"Expected {event}, received {record}")
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(record), file=log)

    def capture(self) -> tuple[Path, Path]:
        self._sample += 1
        tag = f"{self._sample:04}"
        self._command(tag, tag)
        return self.output / f"{tag}-left.png", self.output / f"{tag}-right.png"


@contextmanager
def _observer(
    probe: Path, home: Path, overrides: dict[str, str], output: Path
) -> Iterator[NullHeadset]:
    if _digest(LOADER) != LOADER.with_suffix(".dll.sha256").read_text().split()[0]:
        raise RuntimeError("OpenVR loader checksum mismatch")
    shutil.copyfile(LOADER, home / LOADER.name)
    exe = home / "null_mirror.exe"
    shutil.copyfile(probe, exe)
    with (output / "probe.log").open("wb") as log, ThreadPoolExecutor(max_workers=1) as pool:
        job = WindowsKillOnCloseProcessJob()
        child = None
        try:
            child = subprocess.Popen(
                [exe],
                cwd=output,
                env={**os.environ, **overrides},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if not job.assign(child.pid):
                raise RuntimeError(f"Cannot contain mirror process: {job.failure_reason}")
            yield NullHeadset(overrides, output, child, pool)
        finally:
            try:
                if child is not None:
                    with suppress(BrokenPipeError):
                        child.stdin.close()
                    child.wait(timeout=5)
            finally:
                job.close()
                if child is not None:
                    child.wait(timeout=3)
                    child.stdout.close()
        if child.returncode:
            raise RuntimeError(f"Mirror probe failed: {child.returncode}")


@contextmanager
def null_headset(probe: Path, *, quality: int = 0) -> Iterator[NullHeadset]:
    model = "PuriNull-" + uuid4().hex
    with _exclusive(), tempfile.TemporaryDirectory(prefix="puri-vr-") as temp:
        home = Path(temp)
        with _profile(home, quality, model) as overrides:
            root = ROOT / "build/steamvr-null"
            root.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(dir=root))
            (output / "requested.json").write_bytes(
                (home / "config/steamvr.vrsettings").read_bytes()
            )
            try:
                with _observer(probe, home, overrides, output) as vr:
                    _require_idle()
                    vr._command(f"start {model}", "initialized", timeout=25)
                    deadline = time.monotonic() + 10
                    while not {"vrserver.exe", "vrcompositor.exe"} <= _running():
                        if time.monotonic() >= deadline:
                            raise TimeoutError("SteamVR compositor did not start")
                        time.sleep(0.1)
                    vr._command("calibrate", "ready", timeout=30)
                    yield vr
            finally:
                deadline = time.monotonic() + 4
                while _running() and time.monotonic() < deadline:
                    time.sleep(0.1)
                _require_idle()


def check(probe: Path, quality: int) -> None:
    with tempfile.TemporaryDirectory(prefix="puri-vr-check-") as temp:
        home = Path(temp)
        with _profile(home, quality, "PuriNull-check") as overrides:
            with _observer(probe, home, overrides, home) as vr:
                vr._command("check", "check")
            for name, color, center in [
                ("left", (255, 0, 0), (255, 255, 0)),
                ("right", (255, 255, 0), (0, 0, 0)),
            ]:
                with Image.open(home / f"check-{name}.png") as marker:
                    if (
                        marker.size != (64, 64)
                        or marker.getpixel((16, 16)) != color
                        or marker.getpixel((32, 32)) != center
                    ):
                        raise RuntimeError(f"{name} marker readback failed")
    print("Isolated paths and D3D11 marker readback passed. SteamVR was not started.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check isolated paths and D3D11 readback on Windows."
    )
    parser.add_argument("probe", type=Path, help="Built null_mirror.exe")
    parser.add_argument("--quality", type=int, choices=range(5), default=0)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Start isolated SteamVR and record both eyes during calibration",
    )
    args = parser.parse_args()
    if args.live:
        with null_headset(args.probe, quality=args.quality) as headset:
            print(headset.output)
    else:
        check(args.probe, args.quality)
