from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
import math
from pathlib import Path
import re
import subprocess
from uuid import UUID

from limits import MIB


class Luid(C.Structure):
    _fields_ = [("low", W.DWORD), ("high", W.LONG)]


class AdapterDesc(C.Structure):
    _fields_ = [("name", W.WCHAR * 128), *[(n, W.UINT) for n in ("vendor", "device", "subsys", "revision")],
                *[(n, C.c_size_t) for n in ("dedicated", "system", "shared")],
                ("luid", Luid), ("flags", W.UINT)]


def com_method(interface, slot, result, *params):
    vtable = C.cast(interface, C.POINTER(C.POINTER(C.c_void_p)))[0]
    return C.WINFUNCTYPE(result, C.c_void_p, *params)(vtable[slot])


def dxgi_adapters():
    iid = (C.c_ubyte * 16).from_buffer_copy(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    factory = C.c_void_p()
    create = C.WinDLL("dxgi").CreateDXGIFactory1
    create.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
    create.restype = W.LONG
    if create(C.byref(iid), C.byref(factory)) < 0:
        raise RuntimeError("CreateDXGIFactory1 failed")
    adapters = []
    try:
        enum = com_method(factory, 12, W.LONG, W.UINT, C.POINTER(C.c_void_p))
        index = 0
        while True:
            adapter = C.c_void_p()
            hr = enum(factory, index, C.byref(adapter)) & 0xffffffff
            if hr == 0x887a0002:
                return adapters
            if hr:
                raise RuntimeError(f"EnumAdapters1 failed: 0x{hr:08x}")
            try:
                desc = AdapterDesc()
                if com_method(adapter, 10, W.LONG, C.POINTER(AdapterDesc))(adapter, C.byref(desc)) < 0:
                    raise RuntimeError("GetDesc1 failed")
                if not desc.flags & 2:
                    luid = f"luid_0x{desc.luid.high & 0xffffffff:08x}_0x{desc.luid.low:08x}"
                    adapters.append({"name": desc.name, "capacity_bytes": desc.dedicated, "luid": luid})
            finally:
                com_method(adapter, 2, W.ULONG)(adapter)
            index += 1
    finally:
        com_method(factory, 2, W.ULONG)(factory)


class ApplicationInfo(C.Structure):
    _fields_ = [("type", W.UINT), ("next", C.c_void_p), ("application", C.c_char_p),
                ("application_version", W.UINT), ("engine", C.c_char_p), ("engine_version", W.UINT),
                ("api_version", W.UINT)]


class InstanceInfo(C.Structure):
    _fields_ = [("type", W.UINT), ("next", C.c_void_p), ("flags", W.UINT),
                ("application", C.POINTER(ApplicationInfo)), ("layer_count", W.UINT), ("layers", C.c_void_p),
                ("extension_count", W.UINT), ("extensions", C.c_void_p)]


class IdProperties(C.Structure):
    _fields_ = [("type", W.UINT), ("next", C.c_void_p), ("device_uuid", C.c_ubyte * 16),
                ("driver_uuid", C.c_ubyte * 16), ("luid", Luid), ("nodes", W.UINT), ("valid", W.UINT)]


class Properties2(C.Structure):
    _fields_ = [("type", W.UINT), ("next", C.c_void_p), ("identity", W.UINT * 5),
                ("name", C.c_char * 256), ("opaque_tail", C.c_uint64 * 256)]


def vulkan_ids():
    loader = C.WinDLL("vulkan-1")
    create, enumerate_devices, properties, destroy = (
        loader.vkCreateInstance, loader.vkEnumeratePhysicalDevices,
        loader.vkGetPhysicalDeviceProperties2, loader.vkDestroyInstance)
    create.argtypes = [C.POINTER(InstanceInfo), C.c_void_p, C.POINTER(C.c_void_p)]
    enumerate_devices.argtypes = [C.c_void_p, C.POINTER(W.UINT), C.POINTER(C.c_void_p)]
    properties.argtypes = [C.c_void_p, C.POINTER(Properties2)]
    properties.restype = None
    destroy.argtypes = [C.c_void_p, C.c_void_p]
    destroy.restype = None
    app = ApplicationInfo(api_version=(1 << 22) | (1 << 12))
    info = InstanceInfo(type=1, application=C.pointer(app))
    instance = C.c_void_p()
    if create(C.byref(info), None, C.byref(instance)):
        raise RuntimeError("Vulkan ID inspection instance unavailable")
    try:
        count = W.UINT()
        if enumerate_devices(instance, C.byref(count), None) or not count.value:
            raise RuntimeError("Vulkan physical-device IDs unavailable")
        devices = (C.c_void_p * count.value)()
        if enumerate_devices(instance, C.byref(count), devices):
            raise RuntimeError("Vulkan physical-device ID enumeration incomplete")
        rows = []
        for physical in devices[:count.value]:
            ids = IdProperties(type=1000071004)
            prop = Properties2(type=1000059001, next=C.cast(C.pointer(ids), C.c_void_p))
            properties(physical, C.byref(prop))
            luid = f"luid_0x{ids.luid.high & 0xffffffff:08x}_0x{ids.luid.low:08x}"
            rows.append((prop.name.decode("utf-8"), luid, ids.nodes, bool(ids.valid)))
        return rows
    finally:
        destroy(instance, None)


def selected_vulkan(text, selected):
    pattern = r"^\s*(Vulkan\d+):\s+(.+?)\s+\((\d+) MiB, (\d+) MiB free\)\s*$"
    rows = [match.groups() for match in re.finditer(pattern, text, re.MULTILINE)]
    matches = [(name, int(capacity) * MIB, int(free) * MIB)
               for key, name, capacity, free in rows if key == selected]
    if len(matches) != 1:
        raise RuntimeError("selected device was not uniquely identified by package --list-devices")
    name, capacity, free = matches[0]
    if sum(normalize(row[1]) == normalize(name) for row in rows) != 1:
        raise RuntimeError("package device names are ambiguous across Vulkan devices")
    if not 0 <= free <= capacity or capacity == 0:
        raise RuntimeError("selected device reported invalid capacity/free telemetry")
    return {"id": selected, "name": name, "capacity_bytes": capacity, "free_bytes": free}


def normalize(name):
    return " ".join(name.casefold().split())


def match_adapter(vulkan, physical_ids, adapters):
    key = normalize(vulkan["name"])
    identities = [(luid, nodes, valid) for name, luid, nodes, valid in physical_ids if normalize(name) == key]
    if len(identities) != 1 or not identities[0][2] or identities[0][1] != 1:
        raise RuntimeError("selected Vulkan device lacks a unique single-node device LUID")
    luid, _, _ = identities[0]
    matches = [a for a in adapters if a["luid"] == luid and normalize(a["name"]) == key]
    if len(matches) != 1 or matches[0]["capacity_bytes"] <= 0:
        raise RuntimeError("selected Vulkan device LUID does not uniquely map to a dedicated DXGI adapter")
    return matches[0]


def probe_selected(binary: Path, selected, env):
    result = subprocess.run([str(binary), "--list-devices"], cwd=binary.parent, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            creationflags=subprocess.CREATE_NO_WINDOW, timeout=10)
    if result.returncode:
        raise RuntimeError(f"selected package --list-devices exited {result.returncode}")
    text = result.stdout + result.stderr
    return selected_vulkan(text, selected), text


def read_dedicated_counter(sampler, counter_item, luid):
    key = "device_gpu_dedicated_bytes"
    counter = sampler.counters.get(key)
    if key in sampler.errors or counter is None:
        raise RuntimeError("WDDM dedicated-use counter could not be opened")
    if sampler.pdh.PdhCollectQueryData(sampler.query):
        raise RuntimeError("WDDM dedicated-use query failed")
    size, count = W.DWORD(), W.DWORD()
    read = sampler.pdh.PdhGetFormattedCounterArrayW
    status = read(counter, 0x200, C.byref(size), C.byref(count), None)
    if (status & 0xffffffff) != 0x800007D2 or not size.value:
        raise RuntimeError("WDDM dedicated-use counter array unavailable")
    buffer = C.create_string_buffer(size.value)
    if read(counter, 0x200, C.byref(size), C.byref(count), buffer):
        raise RuntimeError("WDDM dedicated-use counter array read failed")
    if count.value * C.sizeof(counter_item) > len(buffer):
        raise RuntimeError("WDDM dedicated-use counter array length invalid")
    prefix = luid.casefold()
    items = C.cast(buffer, C.POINTER(counter_item))
    rows = []
    for index in range(count.value):
        item = items[index]
        label = item.name or ""
        normalized = label.casefold()
        if normalized == prefix or normalized.startswith(prefix + "_"):
            rows.append((label, item.value.doubleValue if item.value.status in (0, 1) else None))
    return rows


def device_gates(vulkan, dxgi, wddm_used, instances, expected_adapter, required):
    prefix = dxgi["luid"].lower()
    matching = [s.lower() for s in instances]
    result = {"package_device": vulkan, "dxgi_adapter": dxgi,
              "wddm_dedicated_used_bytes": wddm_used, "wddm_instances": instances,
              "expected_adapter": expected_adapter}
    blockers = []
    if matching != [prefix + "_phys_0"] or wddm_used is None or not math.isfinite(wddm_used) or wddm_used < 0:
        blockers.append("selected adapter WDDM dedicated-use counter unavailable or ambiguous")
    else:
        result["adapter"] = matching[0]
        if expected_adapter and expected_adapter.lower() != matching[0]:
            blockers.append("requested WDDM adapter does not match selected Vulkan device")
        wddm_headroom = min(vulkan["capacity_bytes"], dxgi["capacity_bytes"]) - int(wddm_used)
        result["wddm_dedicated_headroom_bytes"] = wddm_headroom
        if wddm_headroom < required:
            blockers.append("selected adapter WDDM dedicated headroom below requirement")
    if vulkan["free_bytes"] < required:
        blockers.append("selected package Vulkan free memory below requirement")
    return result, blockers
