from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from puripuly_heart.core.local_translation.assets import GEMMA_MODEL_ID
from puripuly_heart.core.local_translation.gpu_package import GpuPackage
from puripuly_heart.core.local_translation.rocm_package import KPACK_FILE
from puripuly_heart.core.local_translation.runtime_profile import default_gemma_runtime_paths
from puripuly_heart.runtime_layout import current_runtime_layout

_LLAMA_DEVICE_PATTERN = re.compile(
    r"^\s*((?:Vulkan|CUDA|ROCm|HIP)\d+)\s*:\s*(.+?)(?:\s*\([^)]*\))?\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class LlamaDevice:
    device_id: str
    display_name: str


@dataclass(frozen=True, slots=True)
class GpuSelection:
    vulkan: LlamaDevice
    package: GpuPackage | None = None
    reason: str | None = None


def managed_process_environment(executable: Path) -> dict[str, str]:
    excluded = {"HF_TOKEN", "GGML_BACKEND_PATH"}
    if os.name == "nt":
        excluded.update(("APPDATA", "PROGRAMDATA", "PATH"))
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(
            (
                "LLAMA_ARG_",
                "CUDA_",
                "HIP_",
                "HSA_",
                "ROCM_",
                "ROCBLAS_",
                "HIPBLASLT_",
                "GGML_CUDA_",
                "GGML_VK_",
            )
        )
        and name.upper() not in excluded
    }
    if os.name == "nt":
        root = executable.resolve().parent
        system = Path(os.environ["SystemRoot"])
        layout = current_runtime_layout()
        directories = [root, system / "System32", system]
        if layout.host_kind == "native":
            directories.insert(1, layout.native_runtime_root)
        env["PATH"] = os.pathsep.join(map(str, directories))
        kpack = root / KPACK_FILE
        if kpack.is_file():
            env["ROCM_KPACK_PATH"] = str(kpack)
    return env


def resolve_llama_vulkan_device(device_id: object) -> str:
    if isinstance(device_id, str) and device_id.strip() and device_id.strip() != "auto":
        return device_id.strip().removeprefix("cuda:").removeprefix("hip:")
    return "Vulkan0"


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


def _driver_version(name: str) -> str | None:
    if os.name != "nt" or platform.machine().lower() != "amd64":
        return None
    import winreg

    matches = []
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Video"
        ) as video:
            for index in range(winreg.QueryInfoKey(video)[0]):
                key = winreg.EnumKey(video, index)
                try:
                    with winreg.OpenKey(video, key + r"\0000") as adapter:
                        if winreg.QueryValueEx(adapter, "DriverDesc")[0] == name:
                            matches.append(winreg.QueryValueEx(adapter, "DriverVersion")[0])
                except FileNotFoundError:
                    continue
    except OSError:
        return None
    return matches[0] if len(matches) == 1 else None


def _compatible_package(device: LlamaDevice, devices: tuple[LlamaDevice, ...]) -> GpuPackage | None:
    from puripuly_heart.core.local_translation import cuda_package, rocm_package

    name = device.display_name
    if sum(other.display_name == name for other in devices) != 1:
        return None
    driver = _driver_version(name)
    if driver:
        for module in (cuda_package, rocm_package):
            if module.supports_device(name, driver):
                return module.PACKAGE
    return None


def gemma_device_choices() -> tuple[LlamaDevice, ...]:
    devices = list_llama_devices(default_gemma_runtime_paths().vulkan_server)
    choices = []
    for device in devices:
        choices.append(device)
        if package := _compatible_package(device, devices):
            label = "CUDA 13.5" if package.backend == "cuda" else "ROCm"
            choices.append(
                LlamaDevice(
                    f"{package.backend}:{device.device_id}",
                    f"{label} · {device.display_name} ({package.size / 1e6:.0f} MB)",
                )
            )
    return tuple(choices)


def select_gpu(server: Path, requested: str, model_id: str) -> GpuSelection:
    device_id = resolve_llama_vulkan_device(requested)
    devices = list_llama_devices(server)
    device = next((item for item in devices if item.device_id == device_id), None)
    if device is None:
        return GpuSelection(LlamaDevice(device_id, device_id), reason="device_not_identified")
    if requested == device_id:
        return GpuSelection(device)
    package = _compatible_package(device, devices)
    if package is None:
        return GpuSelection(
            device,
            reason=(
                "unsupported_device_or_driver"
                if requested == "auto"
                else "optimized_backend_unavailable"
            ),
        )
    if requested == f"{package.backend}:{device_id}":
        return GpuSelection(device, package)
    if requested != "auto":
        return GpuSelection(device, reason="optimized_backend_unavailable")
    if package.backend == "hip":
        if model_id == GEMMA_MODEL_ID:
            return GpuSelection(device, package)
        return GpuSelection(device, reason="vulkan_preferred_for_profile")
    return GpuSelection(device, reason="optimized_backend_not_validated")


def match_gpu(server: Path, selection: GpuSelection) -> LlamaDevice:
    assert selection.package is not None
    prefix = ("CUDA",) if selection.package.backend == "cuda" else ("ROCm", "HIP")
    matches = [
        device
        for device in list_llama_devices(server)
        if device.device_id.startswith(prefix)
        and device.display_name == selection.vulkan.display_name
    ]
    if len(matches) != 1:
        raise RuntimeError("Cannot uniquely identify the selected GPU in the downloaded runtime")
    return matches[0]
