from __future__ import annotations

import shutil
from pathlib import Path
from zipfile import ZipFile

from puripuly_heart.core.local_translation.gpu_package import Download, GpuPackage, extract_llama
from puripuly_heart.core.local_translation.runtime_profile import LLAMA_CPP_BUILD

KPACK_FILE = ".kpack/blas_lib_gfx1100.kpack"
_WHEELS = "https://stable.repo.amd.com/rocm/core/whl-next"
_BIN = "_rocm_sdk_libraries/bin"
_BLAS_DLLS = ("hipblas.dll", "rocblas.dll", "rocsolver.dll", "libhipblaslt.dll", "origami.dll")
_KERNEL_DIRS = ("rocblas/library", "hipblaslt/library/gfx1100")


def supports_device(name: str, driver: str) -> bool:
    return name.casefold() == "amd radeon rx 7900 xtx" and driver == "32.0.32029.2010"


def _copy(source: ZipFile, member: str, target: Path) -> None:
    with source.open(member) as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def _extract(archives: tuple[Path, ...], destination: Path) -> None:
    engine, libraries, device = archives
    extract_llama(engine, destination, "ggml-hip.dll")
    with ZipFile(engine) as source:
        for name in ("amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll"):
            _copy(source, name, destination / name)
    with ZipFile(libraries) as source:
        for name in _BLAS_DLLS:
            _copy(source, f"{_BIN}/{name}", destination / name)
    with ZipFile(device) as source:
        kpack = destination / KPACK_FILE
        kpack.parent.mkdir()
        _copy(source, f"_rocm_sdk_libraries/{KPACK_FILE}", kpack)
        for folder in _KERNEL_DIRS:
            target = destination / folder
            target.mkdir(parents=True)
            for entry in source.infolist():
                parent, _, name = entry.filename.rpartition("/")
                if parent == f"{_BIN}/{folder}" and not entry.is_dir():
                    if name in {".", ".."} or "\\" in name or ":" in name:
                        raise RuntimeError(f"unsafe ROCm kernel member: {entry.filename}")
                    _copy(source, entry.filename, target / name)


PACKAGE = GpuPackage(
    backend="hip",
    version=f"{LLAMA_CPP_BUILD}-win-rocm-10.0.0-x64-gfx1100",
    downloads=(
        Download(
            url=(
                f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_BUILD}/"
                f"llama-{LLAMA_CPP_BUILD}-bin-win-rocm-10.0-x64.zip"
            ),
            size=284_696_439,
            sha256="3c8ed914882c0d1be62ea8174772d61e18deddfc5c316e069e6a05ecd8a9d0f0",
        ),
        Download(
            url=f"{_WHEELS}/rocm-sdk-libraries/rocm_sdk_libraries-10.0.0-py3-none-win_amd64.whl",
            size=116_831_755,
            sha256="bfc7a1bd3b6050fb4d36d8ac2eea80d3afd70c5604a29142463d6cb890fc73bf",
        ),
        Download(
            url=(
                f"{_WHEELS}/rocm-sdk-device-gfx1100/"
                "rocm_sdk_device_gfx1100-10.0.0-py3-none-win_amd64.whl"
            ),
            size=189_830_160,
            sha256="db39cbc5aae7a67c73d76692899a6a89bbc10eafc92f856f48e9c03247a91f8e",
        ),
    ),
    extract=_extract,
    tree_sha256="67f964164e78bb6817144bfbbfe7f585017de4c41bc545ff0839aa8133a5dc92",
)
