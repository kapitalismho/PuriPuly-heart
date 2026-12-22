from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from puripuly_heart.config.paths import user_config_dir

RuntimeHostKind = Literal["source", "native"]

WINDOW_EXECUTABLE_NAME = "PuriPulyHeart.exe"
_WINDOW_EXECUTABLE_ENV = "PURIPULY_HEART_WINDOW"


@dataclass(frozen=True, slots=True)
class RuntimeLayout:
    host_kind: RuntimeHostKind
    app_resource_root: Path
    native_runtime_root: Path
    host_executable: Path
    python_executable: Path
    user_data_root: Path
    model_cache_root: Path
    log_root: Path

    def resource(self, *parts: str) -> Path:
        return self.app_resource_root.joinpath(*parts)

    def package_resource(self, *parts: str) -> Path:
        if self.host_kind == "source":
            return self.resource("src", "puripuly_heart", *parts)
        return self.resource("puripuly_heart", *parts)

    def native(self, *parts: str) -> Path:
        return self.native_runtime_root.joinpath(*parts)

    @property
    def host_command(self) -> tuple[str, ...]:
        if self.host_kind == "native":
            return (str(self.host_executable),)
        return (str(self.host_executable), "-m", "puripuly_heart.main")

    @property
    def window_executable(self) -> Path:
        if self.host_kind == "native":
            return self.native(WINDOW_EXECUTABLE_NAME)
        running = os.getenv(_WINDOW_EXECUTABLE_ENV)
        if running:
            return Path(running)
        return self.package_resource(
            "client", "build", "windows", "x64", "runner", "Release", WINDOW_EXECUTABLE_NAME
        )

    def python_child_environment(
        self,
        base: dict[str, str] | None = None,
    ) -> dict[str, str]:
        environment = dict(os.environ if base is None else base)
        if self.host_kind != "native":
            return environment
        root = self.native_runtime_root
        site_packages = root / "site-packages"
        dlls = root / "DLLs"
        system_root = Path(environment.get("SystemRoot", r"C:\Windows"))
        environment.update(
            {
                "PYTHONHOME": str(root),
                "PYTHONPATH": os.pathsep.join(
                    (
                        str(self.resource("python.zip")),
                        str(root / "python314.zip"),
                        str(self.app_resource_root),
                        str(site_packages),
                    )
                ),
                "PATH": os.pathsep.join(
                    (str(root), str(dlls), str(site_packages), str(system_root / "System32"))
                ),
                "PYTHONNOUSERSITE": "1",
                "PYTHONSAFEPATH": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONOPTIMIZE": "0",
                _NATIVE_RESOURCE_ROOT_ENV: str(self.app_resource_root),
                _NATIVE_RUNTIME_ROOT_ENV: str(root),
                _NATIVE_HOST_EXECUTABLE_ENV: str(self.host_executable),
                _NATIVE_PYTHON_EXECUTABLE_ENV: str(self.python_executable),
            }
        )
        return environment


_NATIVE_RESOURCE_ROOT_ENV = "PURIPULY_HEART_NATIVE_RESOURCE_ROOT"
_NATIVE_RUNTIME_ROOT_ENV = "PURIPULY_HEART_NATIVE_RUNTIME_ROOT"
_NATIVE_HOST_EXECUTABLE_ENV = "PURIPULY_HEART_NATIVE_HOST_EXECUTABLE"
_NATIVE_PYTHON_EXECUTABLE_ENV = "PURIPULY_HEART_NATIVE_PYTHON_EXECUTABLE"


def current_runtime_layout() -> RuntimeLayout:
    user_root = user_config_dir().resolve()
    native_resource_root = os.getenv(_NATIVE_RESOURCE_ROOT_ENV)
    if native_resource_root:
        resource_root = Path(native_resource_root).resolve()
        runtime_root = Path(os.getenv(_NATIVE_RUNTIME_ROOT_ENV, native_resource_root)).resolve()
        host_executable = Path(os.getenv(_NATIVE_HOST_EXECUTABLE_ENV, sys.executable)).resolve()
        python_executable = Path(os.getenv(_NATIVE_PYTHON_EXECUTABLE_ENV, sys.executable)).resolve()
        host_kind: RuntimeHostKind = "native"
    else:
        resource_root = Path(__file__).resolve().parents[2]
        runtime_root = resource_root / "build"
        host_executable = Path(sys.executable).resolve()
        python_executable = host_executable
        host_kind = "source"

    return RuntimeLayout(
        host_kind=host_kind,
        app_resource_root=resource_root,
        native_runtime_root=runtime_root,
        host_executable=host_executable,
        python_executable=python_executable,
        user_data_root=user_root,
        model_cache_root=user_root / "models",
        log_root=user_root / "logs",
    )
