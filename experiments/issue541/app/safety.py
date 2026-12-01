from __future__ import annotations

import asyncio
import ctypes as C
import math
import os
import re
import stat
import sys
import time
from ctypes import wintypes as W
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from limits import (
    E4B_AVAILABLE_BYTES, E4B_PRIVATE_LIMIT_BYTES, MIB, SUSTAINED_SECONDS,
    admission_limits, pressure_since,
)


class SafetyRefusal(RuntimeError):
    pass


class MemoryStatus(C.Structure):
    _fields_ = [("length", W.DWORD), ("load", W.DWORD)] + [
        (name, C.c_ulonglong)
        for name in ("total", "ram", "commit_limit", "commit_headroom", "virtual", "available_virtual", "extended")
    ]


def track_for(model: str, backend: str) -> str:
    return "26b" if model == "gemma26b" else backend


def memory() -> dict:
    state = MemoryStatus()
    state.length = C.sizeof(state)
    if not C.windll.kernel32.GlobalMemoryStatusEx(C.byref(state)):
        raise C.WinError()
    return {name: getattr(state, name) for name in ("ram", "total", "commit_limit", "commit_headroom")}


def prelaunch(track, emit):
    known = {"llama-server", "llama-cli", "llama-run", "ollama", "ollama app", "ollama_llama_server",
             "lm studio", "lms", "koboldcpp", "vllm"}
    try:
        competing = sum(
            1 for process in psutil.process_iter(("name",))
            if Path(process.info.get("name") or "").stem.casefold() in known
        )
        sample = memory()
    except Exception as error:
        emit("prelaunch_observer_failed", track=track, error=type(error).__name__)
        raise SafetyRefusal("RAM/commit or process admission observation failed") from error
    ram, commit, gpu = admission_limits(track)
    emit("prelaunch", track=track, **sample, required_ram_bytes=ram, required_commit_headroom_bytes=commit,
         required_gpu_headroom_bytes=gpu, competing_named_runtimes=competing)
    if competing or sample["ram"] < ram or sample["commit_headroom"] < commit:
        raise SafetyRefusal("competing named runtime or insufficient admission headroom")


def require_writable_inputs(paths):
    for path in paths:
        info = path.stat()
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY:
            raise SafetyRefusal(f"shared input has the NTFS read-only attribute: {path.name}")


def stage_model_files(paths, manifest, destination, restart):
    require_writable_inputs((*paths, manifest))
    if not restart:
        destination.mkdir(parents=True, exist_ok=False)
        for path in paths:
            os.link(path, destination / path.name)
        (destination / "installed-manifest.json").write_bytes(manifest.read_bytes())
    for path in paths:
        if not (destination / path.name).samefile(path):
            raise RuntimeError("isolated install is no longer the staged hardlink")


async def settle_child(process, *, grace_s=3):
    if process.returncode is not None:
        return process.returncode
    try:
        process.terminate()
    except OSError:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        return await asyncio.wait_for(process.wait(), timeout=5)
    try:
        return await asyncio.wait_for(process.wait(), timeout=grace_s)
    except TimeoutError:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        return await asyncio.wait_for(process.wait(), timeout=5)


class ResourceGuard:
    def __init__(self, track, process, observer, emit, phase):
        self.track = track
        self.process, self.observer, self.emit, self.phase = process, observer, emit, phase
        self.failure = None
        self.stop = None
        self.low_since = None
        self.samples = 0
        self.minimum_ram = self.minimum_commit = None
        self.checkpoints = 0
        self.max_ws = self.max_private = 0
        self.cpu_seconds = None

    async def trip(self, reason, **facts):
        if self.stop is None:
            self.failure = reason
            self.stop = asyncio.create_task(settle_child(self.process))
            try:
                self.emit("memory_cutoff", pid=self.process.pid, step=self.phase(), reason=reason, **facts)
            finally:
                await asyncio.shield(self.stop)
            self.emit("safety_child_settled", pid=self.process.pid, returncode=self.process.returncode)
        else:
            await asyncio.shield(self.stop)

    def sample(self):
        state = memory()
        measured = self.observer.memory_info()
        return state, measured

    async def checkpoint(self):
        if self.failure:
            await asyncio.shield(self.stop)
            raise SafetyRefusal(self.failure)
        if self.track == "26b":
            return
        try:
            state, measured = self.sample()
            private_commit = measured.private
            available = state["ram"]
        except Exception as error:
            await self.trip("between-request resource observation failed", error=type(error).__name__)
            raise SafetyRefusal(self.failure) from error
        if available < E4B_AVAILABLE_BYTES or private_commit > E4B_PRIVATE_LIMIT_BYTES:
            await self.trip("E4B between-request RAM/private envelope exceeded", **state, private_commit_bytes=measured.private)
            raise SafetyRefusal(self.failure)
        self.checkpoints += 1

    async def watch(self):
        try:
            while self.process.returncode is None and not self.failure:
                now = time.perf_counter()
                try:
                    state, measured = self.sample()
                    cpu = self.observer.cpu_times()
                except psutil.NoSuchProcess:
                    try:
                        await asyncio.wait_for(self.process.wait(), timeout=0.5)
                        break
                    except TimeoutError:
                        await self.trip("resource observer lost track of the owned child")
                        break

                self.samples += 1
                self.minimum_ram = min(self.minimum_ram, state["ram"]) if self.minimum_ram is not None else state["ram"]
                self.minimum_commit = min(self.minimum_commit, state["commit_headroom"]) if self.minimum_commit is not None else state["commit_headroom"]
                self.max_ws = max(self.max_ws, measured.rss)
                self.max_private = max(self.max_private, measured.private)
                self.cpu_seconds = cpu.user + cpu.system
                self.low_since = pressure_since(self.low_since, now, state["ram"], state["commit_headroom"])
                if self.low_since is not None and now - self.low_since >= SUSTAINED_SECONDS:
                    await self.trip("8 continuous sampled seconds below RAM or commit floor", **state)
                    break
                if self.track != "26b" and measured.private > E4B_PRIVATE_LIMIT_BYTES:
                    await self.trip("E4B owned private commit above 14 GiB", **state, private_commit_bytes=measured.private)
                    break
                await asyncio.sleep(max(0, .25 - (time.perf_counter() - now)))
        except Exception as error:
            if self.failure:
                raise
            await self.trip("asynchronous resource observation failed", error=type(error).__name__)
        finally:
            self.emit("sampled_resources", samples=self.samples, e4b_between_request_checks=self.checkpoints, nominal_interval_ms=250,
                      min_available_ram_bytes=self.minimum_ram, min_commit_headroom_bytes=self.minimum_commit,
                      peak_working_set_bytes=self.max_ws, peak_private_commit_bytes=self.max_private,
                      last_cpu_user_plus_kernel_s=self.cpu_seconds,
                      gpu_memory="not included in lifecycle peaks; readiness observations separate")


def selected_device_budget(listed, selected, expected_adapter, adapters, adapter_used, track, emit):
    found = re.findall(r"^\s*(Vulkan\d+): ([^\r\n]+) \((\d+) MiB, (\d+) MiB free\)", listed, re.MULTILINE)
    selected_rows = [row for row in found if row[0] == selected]
    if len(selected_rows) != 1:
        raise SafetyRefusal("actual managed Vulkan device capacity/free budget unavailable")
    _, model, capacity_mib, free_mib = selected_rows[0]
    matching = [adapter for name, adapter in adapters if name.casefold() == model.casefold()]
    actual_adapter, = matching if len(matching) == 1 else (None,)
    capacity, budget_free = int(capacity_mib) * MIB, int(free_mib) * MIB
    needed = admission_limits(track)[2]
    emit("device_admission", track=track, device=selected, adapter=expected_adapter, actual_adapter=actual_adapter,
         capacity_bytes=capacity, device_free_bytes=budget_free, adapter_dedicated_before_bytes=adapter_used,
         required_headroom_bytes=needed)
    if actual_adapter is None or actual_adapter != expected_adapter or sum(row[1].casefold() == model.casefold() for row in found) != 1:
        raise SafetyRefusal("selected Vulkan device has no unique matching WDDM adapter")
    if (not isinstance(adapter_used, (float, int)) or not math.isfinite(adapter_used) or adapter_used < 0
            or not 0 <= budget_free <= capacity or min(budget_free, capacity - adapter_used) < needed):
        raise SafetyRefusal("matched adapter capacity/available dedicated memory gate not met")


def vulkan_adapters():
    class ApplicationInfo(C.Structure):
        _fields_ = [
            ("kind", C.c_int32), ("next", C.c_void_p), ("name", C.c_char_p),
            ("version", C.c_uint32), ("engine", C.c_char_p),
            ("engine_version", C.c_uint32), ("api", C.c_uint32),
        ]

    class InstanceInfo(C.Structure):
        _fields_ = [
            ("kind", C.c_int32), ("next", C.c_void_p), ("flags", C.c_uint32),
            ("app", C.POINTER(ApplicationInfo)), ("layer_count", C.c_uint32),
            ("layers", C.c_void_p), ("extension_count", C.c_uint32), ("extensions", C.c_void_p),
        ]

    class DeviceIdentity(C.Structure):
        _fields_ = [
            ("kind", C.c_int32), ("next", C.c_void_p), ("device_uuid", C.c_ubyte * 16),
            ("driver_uuid", C.c_ubyte * 16), ("luid", C.c_ubyte * 8),
            ("node_mask", C.c_uint32), ("valid", C.c_uint32),
        ]

    class DeviceProperties(C.Structure):
        _fields_ = [
            ("kind", C.c_int32), ("next", C.c_void_p), ("version_vendor_device_type", C.c_uint32 * 5),
            ("name", C.c_char * 256), ("pipeline_cache_uuid", C.c_ubyte * 16),
            ("limits_and_sparse_properties", C.c_uint64 * 128),
        ]

    loader = C.WinDLL("vulkan-1.dll", winmode=0x00000800)
    create = loader.vkCreateInstance
    create.argtypes = [C.POINTER(InstanceInfo), C.c_void_p, C.POINTER(C.c_void_p)]
    destroy = loader.vkDestroyInstance
    destroy.argtypes = [C.c_void_p, C.c_void_p]
    destroy.restype = None
    enumerate_devices = loader.vkEnumeratePhysicalDevices
    enumerate_devices.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p)]
    properties = loader.vkGetPhysicalDeviceProperties2
    properties.argtypes = [C.c_void_p, C.POINTER(DeviceProperties)]
    properties.restype = None

    instance = C.c_void_p()
    info = ApplicationInfo(api=(1 << 22) | (1 << 12))
    if create(C.byref(InstanceInfo(kind=1, app=C.pointer(info))), None, C.byref(instance)):
        raise RuntimeError("Vulkan 1.1 identity instance unavailable")
    try:
        count = C.c_uint32()
        if enumerate_devices(instance, C.byref(count), None) or not count.value:
            raise RuntimeError("Vulkan device identity enumeration unavailable")
        devices = (C.c_void_p * count.value)()
        if enumerate_devices(instance, C.byref(count), devices):
            raise RuntimeError("Vulkan device identity enumeration changed")
        result = []
        for device in devices[:count.value]:
            identity = DeviceIdentity(kind=1_000_071_004)
            desc = DeviceProperties(kind=1_000_059_001, next=C.addressof(identity))
            properties(device, C.byref(desc))
            mask = identity.node_mask
            adapter = None
            if identity.valid and mask and not (mask & (mask - 1)):
                lo = int.from_bytes(identity.luid[:4], "little")
                hi = int.from_bytes(identity.luid[4:], "little")
                adapter = f"luid_0x{hi:08x}_0x{lo:08x}_phys_{mask.bit_length() - 1}"
            result.append((desc.name.decode("utf-8"), adapter))
        return result
    finally:
        destroy(instance, None)
