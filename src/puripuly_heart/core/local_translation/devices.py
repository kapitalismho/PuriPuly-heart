from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from puripuly_heart.core.gpu_devices import (
    managed_process_environment,
    supports_cuda,
    windows_adapter,
)
from puripuly_heart.core.local_translation import cuda_package
from puripuly_heart.core.local_translation.gpu_package import GpuPackage
from puripuly_heart.core.local_translation.runtime_profile import default_gemma_runtime_paths

_SESSION = uuid4().hex
_LLAMA_DEVICE_PATTERN = re.compile(
    r"^\s*((?:Vulkan|CUDA)\d+)\s*:\s*(.+?)(?:\s*\([^)]*\))?\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class LlamaDevice:
    device_id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class GemmaAdapter:
    device_id: str
    display_name: str
    native_id: str


@dataclass(frozen=True, slots=True)
class GpuSelection:
    vulkan: LlamaDevice
    package: GpuPackage | None = None
    reason: str | None = None


def parse_llama_list_devices(output: str) -> tuple[LlamaDevice, ...]:
    devices: dict[str, LlamaDevice] = {}
    for line in output.splitlines():
        if match := _LLAMA_DEVICE_PATTERN.fullmatch(line.strip()):
            device_id = match[1]
            devices.setdefault(device_id, LlamaDevice(device_id, match[2].strip()))
    return tuple(devices.values())


def list_llama_devices(executable: Path, *, timeout_s: float = 10.0) -> tuple[LlamaDevice, ...]:
    if not executable.is_file():
        return ()
    try:
        completed = subprocess.run(
            [str(executable), "--list-devices"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=executable.parent,
            env=managed_process_environment(executable),
            timeout=max(0.1, float(timeout_s)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError, subprocess.TimeoutExpired:
        return ()
    if completed.returncode:
        return ()
    return parse_llama_list_devices("\n".join((completed.stdout, completed.stderr)))


def _selection_id(device: LlamaDevice, devices: tuple[LlamaDevice, ...]) -> str:
    name = device.display_name.casefold()
    if sum(d.display_name.casefold() == name for d in devices) != 1:
        identity = f"{_SESSION}:{device.device_id}"
    else:
        adapter = windows_adapter(device.display_name)
        identity = adapter[0] if adapter else ""
    return "gpu:" + hashlib.sha256(f"{identity}:{name}".encode()).hexdigest()[:24]


def gemma_device_choices() -> tuple[GemmaAdapter, ...]:
    devices = list_llama_devices(default_gemma_runtime_paths().vulkan_server)
    return tuple(
        GemmaAdapter(_selection_id(device, devices), device.display_name, device.device_id)
        for device in devices
    )


def select_gpu(server: Path, requested: str) -> GpuSelection:
    devices = list_llama_devices(server)
    device_id = requested.removeprefix("vulkan:")
    if device_id.startswith("gpu:"):
        match = next((d for d in devices if _selection_id(d, devices) == device_id), None)
        if match is None:
            raise RuntimeError(
                "The selected GPU is no longer identifiable; reselect it in Settings"
            )
        device_id = match.device_id
    automatic = device_id == "auto"
    for device in devices:
        if not automatic and device.device_id != device_id:
            continue
        if requested.startswith("vulkan:"):
            return GpuSelection(device)
        name = device.display_name
        if sum(other.display_name == name for other in devices) == 1 and supports_cuda(
            name, asr=False
        ):
            return GpuSelection(device, cuda_package.PACKAGE)
        if not automatic:
            return GpuSelection(device)
    if automatic and devices:
        return GpuSelection(devices[0])
    missing = "Vulkan0" if automatic else device_id
    return GpuSelection(LlamaDevice(missing, missing), reason="device_not_identified")


def match_gpu(server: Path, selection: GpuSelection) -> LlamaDevice:
    assert selection.package is not None
    matches = [
        device
        for device in list_llama_devices(server)
        if device.device_id.startswith("CUDA")
        and device.display_name == selection.vulkan.display_name
    ]
    if len(matches) != 1:
        raise RuntimeError("Cannot uniquely identify the selected GPU in the downloaded runtime")
    return matches[0]
