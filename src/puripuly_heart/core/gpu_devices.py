from __future__ import annotations

import os
import platform
import re
from pathlib import Path

from puripuly_heart.runtime_layout import current_runtime_layout


def managed_process_environment(executable: Path) -> dict[str, str]:
    excluded = {"HF_TOKEN", "GGML_BACKEND_PATH", "TRANSCRIBE_BACKENDS", "PURIPULY_ASR_CUDA_DIR"}
    if os.name == "nt":
        excluded.update(("APPDATA", "PROGRAMDATA", "PATH"))
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(("LLAMA_ARG_", "CUDA_", "GGML_CUDA_", "GGML_VK_"))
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
    return env


def windows_adapter(name: str) -> tuple[str, str] | None:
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
                            matches.append((key, winreg.QueryValueEx(adapter, "DriverVersion")[0]))
                except FileNotFoundError:
                    continue
    except OSError:
        return None
    return matches[0] if len(matches) == 1 else None


def _driver_version(name: str) -> str | None:
    adapter = windows_adapter(name)
    return adapter[1] if adapter else None


def supports_cuda(name: str, *, asr: bool) -> bool:
    match = re.fullmatch(
        r"NVIDIA GeForce RTX ([2345])0[5-9]0(?: Ti)?(?: SUPER)?(?: Laptop GPU)?",
        name,
        re.IGNORECASE,
    )
    if not match or (not asr and match[1] == "2"):
        return False
    version = re.fullmatch(r"[0-9]+\.[0-9]+\.1([0-9])\.([0-9]{1,4})", _driver_version(name) or "")
    if version is None:
        return False
    minimum_driver = 57_657 if asr else 62_101
    return int(version[1]) * 10_000 + int(version[2]) >= minimum_driver
