from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import psutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LOADER = ROOT / "third_party/openvr/win64/openvr_api.dll"
DRIVER = "puri_null"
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


def _install_driver(library: Path, home: Path) -> Path:
    root = home / DRIVER
    binary = root / "bin/win64" / f"driver_{DRIVER}.dll"
    binary.parent.mkdir(parents=True)
    shutil.copyfile(library, binary)
    manifest = {
        "alwaysActivate": True,
        "name": DRIVER,
        "directory": "",
        "resourceOnly": False,
        "hmd_presence": [],
    }
    (root / "driver.vrdrivermanifest").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@contextmanager
def _profile(
    home: Path, quality: int, model: str, driver: Path | None = None
) -> Iterator[dict[str, str]]:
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
        "external_drivers": [str(driver)] if driver else [],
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
    if driver:
        settings[f"driver_{DRIVER}"] = {"enable": True}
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


@dataclass(frozen=True)
class Hand:
    pose: list[list[float]] | None = None
    trigger: float = 0.0
    grip: float = 0.0


def _relative(head: list[list[float]] | None, hand: dict) -> Hand:
    if None in (head, hand["pose"], hand["trigger"], hand["grip"]):
        return Hand()
    frame = np.eye(4)
    frame[:3] = head
    device = np.eye(4)
    device[:3] = hand["pose"]
    return Hand((np.linalg.inv(frame) @ device)[:3].tolist(), hand["trigger"], hand["grip"])


class Controllers:
    def __init__(self) -> None:
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self._changed = threading.Condition()
        self._events: list[dict] = []
        self._connection: socket.socket | None = None
        self._sequence = 0
        self._closed = False
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        with suppress(OSError, ValueError):
            connection, _ = self._server.accept()
            with self._changed:
                self._connection = connection
            for line in connection.makefile(encoding="utf-8"):
                with self._changed:
                    self._events.append({"at": time.monotonic(), **json.loads(line)})
                    self._changed.notify_all()
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def close(self) -> None:
        self._server.close()
        if self._connection is not None:
            with suppress(OSError):
                self._connection.shutdown(socket.SHUT_RDWR)
            self._connection.close()

    def events(self, kind: str) -> list[dict]:
        with self._changed:
            return [event for event in self._events if event["event"] == kind]

    @property
    def haptics(self) -> list[dict]:
        return self.events("haptic")

    def _wait(self, found, timeout: float, what: str) -> None:
        with self._changed:
            if not self._changed.wait_for(lambda: self._closed or found(), timeout) or not found():
                raise TimeoutError(f"The virtual controllers did not {what}")

    def wait_ready(self, timeout: float = 20) -> None:
        self._wait(
            lambda: sum(event["event"] == "activated" for event in self._events) == 2,
            timeout,
            "activate",
        )
        if failed := [event for event in self.events("activated") if any(event["errors"])]:
            raise RuntimeError(f"SteamVR rejected a controller property: {failed}")

    def _send(self, left: Hand, right: Hand) -> int:
        self._sequence += 1
        message = {"sequence": self._sequence, "left": vars(left), "right": vars(right)}
        self._connection.sendall((json.dumps(message) + "\n").encode())
        return self._sequence

    def set(self, left: Hand, right: Hand, timeout: float = 2) -> None:
        sequence = self._send(left, right)
        self._wait(
            lambda: any(
                event["event"] == "applied" and event["sequence"] >= sequence
                for event in reversed(self._events)
            ),
            timeout,
            "apply the pose",
        )

    def play(self, samples: Iterable[dict], speed: float = 1.0) -> None:
        started = time.monotonic()
        for sample in samples:
            delay = started + sample["t"] / speed - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            head = sample["head"]
            self._send(_relative(head, sample["left"]), _relative(head, sample["right"]))


def load_recording(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


class NullHeadset:
    def __init__(
        self,
        env: dict[str, str],
        output: Path,
        child: subprocess.Popen[str],
        pool: ThreadPoolExecutor,
        controllers: Controllers | None = None,
        log_name: str = "probe.log",
    ):
        self.env = env
        self.output = output
        self.controllers = controllers
        self._child = child
        self._pool = pool
        self._sample = 0
        self._log = output / log_name

    def _receive(self) -> dict:
        for line in self._child.stdout:
            if line.startswith("mirror:"):
                return json.loads(line.removeprefix("mirror:"))
        raise RuntimeError(f"Mirror probe exited; see {self._log}")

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


def _stage(probe: Path, home: Path) -> Path:
    if _digest(LOADER) != LOADER.with_suffix(".dll.sha256").read_text().split()[0]:
        raise RuntimeError("OpenVR loader checksum mismatch")
    shutil.copyfile(LOADER, home / LOADER.name)
    exe = home / "null_mirror.exe"
    shutil.copyfile(probe, exe)
    return exe


class _JobLimits(ctypes.Structure):
    _fields_ = [
        ("times", ctypes.c_longlong * 2),
        ("flags", wintypes.DWORD),
        ("rest", ctypes.c_size_t * 15),
    ]


@contextmanager
def _ending_together() -> Iterator[Callable[[int], None]]:
    """Windows ends every process given to the yielded function when this block or program ends."""
    extended_limits, kill_on_close = 9, 0x2000
    may_be_assigned = 0x0101
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, result, *arguments in (
        ("CreateJobObjectW", wintypes.HANDLE, ctypes.c_void_p, wintypes.LPCWSTR),
        (
            "SetInformationJobObject",
            wintypes.BOOL,
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ),
        ("OpenProcess", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD),
        ("AssignProcessToJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE),
        ("CloseHandle", wintypes.BOOL, wintypes.HANDLE),
    ):
        function = getattr(kernel32, name)
        function.restype, function.argtypes = result, arguments

    def done(answer: int | None) -> int:
        if not answer:
            raise ctypes.WinError(ctypes.get_last_error())
        return answer

    job = done(kernel32.CreateJobObjectW(None, None))
    try:
        limits = _JobLimits(flags=kill_on_close)
        size = ctypes.sizeof(limits)
        done(kernel32.SetInformationJobObject(job, extended_limits, ctypes.byref(limits), size))

        def hold(pid: int) -> None:
            process = done(kernel32.OpenProcess(may_be_assigned, False, pid))
            try:
                done(kernel32.AssignProcessToJobObject(job, process))
            finally:
                kernel32.CloseHandle(process)

        yield hold
    finally:
        kernel32.CloseHandle(job)


@contextmanager
def _observer(
    exe: Path,
    overrides: dict[str, str],
    output: Path,
    controllers: Controllers | None = None,
    log_name: str = "probe.log",
) -> Iterator[NullHeadset]:
    with (output / log_name).open("wb") as log, ThreadPoolExecutor(max_workers=1) as pool:
        child = None
        try:
            with _ending_together() as hold:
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
                hold(child.pid)
                try:
                    yield NullHeadset(overrides, output, child, pool, controllers, log_name)
                finally:
                    with suppress(BrokenPipeError):
                        child.stdin.close()
                    child.wait(timeout=5)
        finally:
            if child is not None:
                child.wait(timeout=3)
                child.stdout.close()
        if child.returncode:
            raise RuntimeError(f"Mirror probe failed: {child.returncode}")


@contextmanager
def _scene(exe: Path, overrides: dict[str, str], output: Path, model: str) -> Iterator[None]:
    with _observer(exe, overrides, output, log_name="scene.log") as scene:
        scene._command(f"scene {model}", "scene", timeout=20)
        yield


@contextmanager
def _controllers(enabled: bool) -> Iterator[Controllers | None]:
    if not enabled:
        yield None
        return
    controllers = Controllers()
    try:
        yield controllers
    finally:
        controllers.close()


@contextmanager
def null_headset(
    probe: Path, *, quality: int = 0, controllers: bool = False, scene: bool = False
) -> Iterator[NullHeadset]:
    model = "PuriNull-" + uuid4().hex
    with (
        _exclusive(),
        tempfile.TemporaryDirectory(prefix="puri-vr-", ignore_cleanup_errors=True) as temp,
        _controllers(controllers) as hands,
    ):
        home = Path(temp)
        exe = _stage(probe, home)
        driver = _install_driver(probe.with_name("null_controllers.dll"), home) if hands else None
        with _profile(home, quality, model, driver) as overrides:
            if hands:
                overrides["PURI_NULL_CONTROLLERS"] = str(hands.port)
            root = ROOT / "build/steamvr-null"
            root.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(dir=root))
            (output / "requested.json").write_bytes(
                (home / "config/steamvr.vrsettings").read_bytes()
            )
            try:
                with _observer(exe, overrides, output, hands) as vr:
                    _require_idle()
                    vr._command(f"start {model}", "initialized", timeout=25)
                    deadline = time.monotonic() + 10
                    while not {"vrserver.exe", "vrcompositor.exe"} <= _running():
                        if time.monotonic() >= deadline:
                            raise TimeoutError("SteamVR compositor did not start")
                        time.sleep(0.1)
                    vr._command("calibrate", "ready", timeout=30)
                    if hands:
                        hands.wait_ready()
                    with _scene(exe, overrides, output, model) if scene else nullcontext():
                        yield vr
            finally:
                deadline = time.monotonic() + 4
                while _running() and time.monotonic() < deadline:
                    time.sleep(0.1)
                _require_idle()


def _check_driver(library: Path) -> None:
    factory = ctypes.CDLL(str(library)).HmdDriverFactory
    factory.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    factory.restype = ctypes.c_void_p
    error = ctypes.c_int(-1)
    if not factory(b"IServerTrackedDeviceProvider_004", ctypes.byref(error)) or error.value:
        raise RuntimeError("The controller driver does not expose its device provider")
    if factory(b"unknown", ctypes.byref(error)) or not error.value:
        raise RuntimeError("The controller driver accepts an unknown interface")


def check(probe: Path, quality: int) -> None:
    if (library := probe.with_name("null_controllers.dll")).exists():
        _check_driver(library)
    with tempfile.TemporaryDirectory(prefix="puri-vr-check-") as temp:
        home = Path(temp)
        with _profile(home, quality, "PuriNull-check") as overrides:
            with _observer(_stage(probe, home), overrides, home) as vr:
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
    parser.add_argument(
        "--controllers", action="store_true", help="Add two virtual Touch controllers to --live"
    )
    args = parser.parse_args()
    if args.live:
        with null_headset(
            args.probe, quality=args.quality, controllers=args.controllers
        ) as headset:
            print(headset.output)
    else:
        check(args.probe, args.quality)
