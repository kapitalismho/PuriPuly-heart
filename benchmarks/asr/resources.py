from __future__ import annotations

import ctypes
import importlib.metadata
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil


def sha256(path):
    import hashlib

    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_version(path):
    if sys.platform != "win32":
        return None
    version = ctypes.WinDLL("version")
    size = version.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return None
    buffer = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(str(path), 0, size, buffer):
        return None
    value = ctypes.c_void_p()
    length = ctypes.c_uint()
    if not version.VerQueryValueW(
        buffer, r"\VarFileInfo\Translation", ctypes.byref(value), ctypes.byref(length)
    ):
        return None
    language, codepage = ctypes.cast(value, ctypes.POINTER(ctypes.c_uint16 * 2)).contents
    if not version.VerQueryValueW(
        buffer,
        rf"\StringFileInfo\{language:04x}{codepage:04x}\FileVersion",
        ctypes.byref(value),
        ctypes.byref(length),
    ):
        return None
    return ctypes.wstring_at(value.value, length.value).rstrip("\0") or None


def display_path(path, roots=()):
    path = Path(path).resolve()
    for label, root in roots:
        if path.is_relative_to(Path(root).resolve()):
            return f"{label}/{path.relative_to(Path(root).resolve()).as_posix()}"
    parts = path.parts
    if "site-packages" in parts:
        return "site-packages/" + "/".join(parts[parts.index("site-packages") + 1 :])
    return f"external/{path.name}"


def native_modules(pid, roots=(), patterns=("onnxruntime", "sherpa")):
    """Native libraries actually mapped into a process, with identity and file version."""
    paths = sorted(
        {
            mapping.path
            for mapping in psutil.Process(pid).memory_maps()
            if any(pattern in Path(mapping.path).name.lower() for pattern in patterns)
        }
    )
    return [
        {
            "file": display_path(path, roots),
            "bytes": Path(path).stat().st_size,
            "sha256": sha256(path),
            "file_version": file_version(path),
        }
        for path in paths
    ]


def display_drivers():
    if sys.platform != "win32":
        return []
    import winreg

    key_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    drivers = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            for index in range(winreg.QueryInfoKey(key)[0]):
                name = winreg.EnumKey(key, index)
                if name.isdecimal():
                    with winreg.OpenKey(key, name) as device:
                        drivers.append(
                            {
                                "name": winreg.QueryValueEx(device, "DriverDesc")[0],
                                "driver_version": winreg.QueryValueEx(device, "DriverVersion")[0],
                            }
                        )
    except OSError as error:
        drivers.append({"unavailable": str(error)})
    return drivers


def identity(root, worker):
    import puripuly_heart

    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    memory = psutil.virtual_memory()
    versions = {}
    for name in ("numpy", "sherpa-onnx", "sherpa-onnx-core", "onnxruntime", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    native = []
    for path in sorted(worker.parent.glob("*")):
        if path.suffix.lower() in (".exe", ".dll") or path.name == "asr-worker-runtime.json":
            native.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    inventory_path = worker.parent / "asr-worker-runtime.json"
    inventory = (
        json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else None
    )
    if inventory is not None:
        inventory.pop("target_dir", None)
    return {
        "checkout": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "import_root": Path(puripuly_heart.__file__).resolve().relative_to(root).as_posix(),
        "python": platform.python_version(),
        "python_executable": (
            Path(sys.executable).resolve().relative_to(root).as_posix()
            if Path(sys.executable).resolve().is_relative_to(root)
            else "external-venv/Scripts/python.exe"
        ),
        "os": platform.platform(),
        "cpu": cpu,
        "display_drivers": display_drivers(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_total_bytes": memory.total,
        "ram_available_bytes": memory.available,
        "versions": versions,
        "selected_worker": worker.name,
        "worker_build": native,
        "worker_runtime_inventory": inventory,
    }


class _CounterValue(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("value", ctypes.c_int64)]


class _CounterItem(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("counter", _CounterValue)]


class WorkerVRAM:
    source = r"\GPU Process Memory(*)\Dedicated Usage"

    def __init__(self, worker_pid):
        self.worker_pid = worker_pid
        self.peak = self.current = self.phase_peak = None
        self.samples = 0
        self.errors = set()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        if sys.platform != "win32":
            self.errors.add("WDDM is available on Windows only")
            return
        query = ctypes.c_void_p()
        try:
            pdh = ctypes.WinDLL("pdh")
            counter = ctypes.c_void_p()

            def check(status):
                if status:
                    raise OSError(f"PDH status 0x{status & 0xFFFFFFFF:08x}")

            check(pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)))
            check(pdh.PdhAddEnglishCounterW(query, self.source, 0, ctypes.byref(counter)))
            buffer = ctypes.create_string_buffer(8192)
            while not self.stop_event.is_set():
                pid = self.worker_pid()
                current = None
                if pid is not None:
                    try:
                        check(pdh.PdhCollectQueryData(query))
                        count = ctypes.c_uint32()
                        while True:
                            size = ctypes.c_uint32(len(buffer))
                            status = pdh.PdhGetFormattedCounterArrayW(
                                counter, 0x400, ctypes.byref(size), ctypes.byref(count), buffer
                            )
                            if status & 0xFFFFFFFF != 0x800007D2:
                                check(status)
                                break
                            buffer = ctypes.create_string_buffer(size.value)
                        items = ctypes.cast(buffer, ctypes.POINTER(_CounterItem))
                        prefix = f"pid_{pid}_"
                        values = [
                            items[i].counter.value
                            for i in range(count.value)
                            if items[i].name.startswith(prefix)
                            and items[i].counter.status in (0, 1)
                        ]
                        if values:
                            current = sum(values)
                    except OSError as error:
                        with self.lock:
                            self.errors.add(str(error))
                with self.lock:
                    self.current = current
                    if current is not None:
                        self.samples += 1
                        self.peak = max(self.peak or 0, current)
                        self.phase_peak = max(self.phase_peak or 0, current)
                self.stop_event.wait(0.25)
        except OSError as error:
            with self.lock:
                self.errors.add(str(error))
        finally:
            if query.value:
                pdh.PdhCloseQuery(query)

    def snapshot(self, reset_phase):
        with self.lock:
            result = {
                "source": self.source,
                "scope": "Owned ASR worker PID only, summed across WDDM adapter instances; shared GPU memory excluded.",
                "sample_interval_ms": 250,
                "samples": self.samples,
                "current_bytes": self.current,
                "sampled_peak_bytes": self.peak,
                "phase_sampled_peak_bytes": self.phase_peak,
                "unavailable": None if self.samples else "No valid owned worker counter observed",
                "errors": sorted(self.errors),
            }
            if reset_phase:
                self.phase_peak = None
            return result

    def close(self):
        self.stop_event.set()
        self.thread.join()


class ResourceSampler:
    def __init__(self, *, worker_pid=None, recognizer_pid=None):
        self.process = psutil.Process()
        self.cpu = {}
        self.peaks = {}
        self.peak_tree_rss = 0
        self.phase_peak_rss = self.tree_rss = 0
        self.vram = WorkerVRAM(worker_pid) if worker_pid is not None else None
        self.recognizer_pid = recognizer_pid
        self.recognizer = {}
        self.started = time.perf_counter()
        self.errors = set()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.sample()
        self.baseline_cpu = sum(self.cpu.values())
        self.thread.start()

    def sample(self):
        with self.lock:
            tree_rss = 0
            try:
                processes = [self.process] + self.process.children(recursive=True)
            except psutil.Error as error:
                self.errors.add(type(error).__name__)
                processes = [self.process]
            for process in processes:
                try:
                    cpu = process.cpu_times()
                    self.cpu[process.pid] = cpu.user + cpu.system
                    memory = process.memory_info()
                    tree_rss += memory.rss
                    peak = getattr(memory, "peak_wset", memory.rss)
                    self.peaks[process.pid] = max(self.peaks.get(process.pid, 0), peak)
                    if self.recognizer_pid is not None and process.pid == self.recognizer_pid():
                        self._observe_recognizer(process.pid, memory.rss, peak)
                except psutil.Error as error:
                    self.errors.add(type(error).__name__)
            self.peak_tree_rss = max(self.peak_tree_rss, tree_rss)
            self.tree_rss = tree_rss
            self.phase_peak_rss = max(self.phase_peak_rss, tree_rss)
            return sum(self.cpu.values()) - getattr(self, "baseline_cpu", 0)

    def _observe_recognizer(self, pid, rss, peak_working_set):
        state = self.recognizer
        if state.get("pid") != pid:
            state.update(pid=pid, starts=state.get("starts", 0) + 1, phase_peak=0)
        state["current"] = rss
        state["phase_peak"] = max(state["phase_peak"], rss)
        state["peak"] = max(state.get("peak", 0), rss)
        state["peak_working_set"] = max(state.get("peak_working_set", 0), peak_working_set)

    def _recognizer_snapshot(self, reset_phase):
        state = self.recognizer
        if self.recognizer_pid is None:
            return None
        result = {
            "scope": "Recognizer worker process only (excludes the benchmark runner).",
            "worker_starts": state.get("starts", 0),
            "current_rss_bytes": state.get("current"),
            "phase_sampled_peak_rss_bytes": state.get("phase_peak"),
            "sampled_peak_rss_bytes": state.get("peak"),
            "peak_working_set_bytes": state.get("peak_working_set"),
        }
        if reset_phase and state:
            state["phase_peak"] = state.get("current", 0)
        return result

    def _run(self):
        while not self.stop_event.wait(0.05):
            self.sample()

    def snapshot(self, *, reset_phase=False):
        cpu = self.sample()
        with self.lock:
            tree_rss = self.tree_rss
            phase_peak = self.phase_peak_rss
            if reset_phase:
                self.phase_peak_rss = tree_rss
            process_count = len(self.peaks)
            sum_peaks = sum(self.peaks.values())
            errors = sorted(self.errors)
            recognizer = self._recognizer_snapshot(reset_phase)
        return {
            "wall_s_from_sampler_start": time.perf_counter() - self.started,
            "current_tree_rss_bytes": tree_rss,
            "phase_sampled_peak_tree_rss_bytes": phase_peak,
            "cpu_seconds": cpu,
            "sampled_peak_tree_rss_bytes": self.peak_tree_rss,
            "sum_process_peak_working_set_bytes": sum_peaks,
            "observed_processes": process_count,
            "sampling_interval_ms": 50,
            "resource_errors": errors,
            "worker_vram": self.vram.snapshot(reset_phase) if self.vram else None,
            "recognizer_process": recognizer,
        }

    def close(self):
        if self.vram:
            self.vram.close()
        result = self.snapshot()
        self.stop_event.set()
        self.thread.join()
        return result
