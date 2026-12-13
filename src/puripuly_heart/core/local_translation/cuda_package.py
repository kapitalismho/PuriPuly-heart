from __future__ import annotations

import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from puripuly_heart.core.local_translation.gpu_package import Download, GpuPackage, extract_llama
from puripuly_heart.core.local_translation.runtime_profile import LLAMA_CPP_BUILD

_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_BUILD}"
_MIN_GEFORCE_DRIVER = 62_101


def supports_device(name: str, driver: str) -> bool:
    if not re.fullmatch(
        r"NVIDIA GeForce RTX [345]0[5-9]0(?: Ti)?(?: SUPER)?(?: Laptop GPU)?", name, re.IGNORECASE
    ):
        return False
    version = re.fullmatch(r"[0-9]+\.[0-9]+\.1([0-9])\.([0-9]{1,4})", driver)
    if version is None:
        return False
    return int(version[1]) * 10_000 + int(version[2]) >= _MIN_GEFORCE_DRIVER


def _extract(paths: tuple[Path, ...], destination: Path) -> None:
    llama, cudart, nvrtc = paths
    extract_llama(llama, destination, "ggml-cuda.dll")
    with ZipFile(cudart) as archive:
        for name in ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"):
            archive.extract(name, destination)
    with ZipFile(nvrtc) as archive:
        members = {
            "nvrtc64_130_0.dll": "nvidia/cu13/bin/x86_64/nvrtc64_130_0.dll",
            "nvrtc-builtins64_135.dll": "nvidia/cu13/bin/x86_64/nvrtc-builtins64_135.dll",
            "LICENSE-NVIDIA-CUDA": "nvidia_cuda_nvrtc-13.5.37.dist-info/licenses/License.txt",
        }
        for name, member in members.items():
            with archive.open(member) as src, (destination / name).open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)


PACKAGE = GpuPackage(
    backend="cuda",
    version="13.5.0-win-x64",
    downloads=(
        Download(
            url=f"{_RELEASE}/llama-{LLAMA_CPP_BUILD}-bin-win-cuda-13.5-x64.zip",
            size=226_955_179,
            sha256="28ebbb62c43039b54e3e0b6da9c2cf869c5747ddb5731070684a2c5ec106638f",
        ),
        Download(
            url=f"{_RELEASE}/cudart-llama-bin-win-cuda-13.5-x64.zip",
            size=426_314_199,
            sha256="c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
        ),
        Download(
            url=(
                "https://files.pythonhosted.org/packages/9f/6c/"
                "241c5155199a6de55bad8862213ed64b487dc9526aae817e4af31afea1a4/"
                "nvidia_cuda_nvrtc-13.5.37-py3-none-win_amd64.whl"
            ),
            size=49_248_991,
            sha256="e8e6c10b251385707ae3abd7b4ee118de6736fd7678d0f0f4eab4d759f679c21",
        ),
    ),
    extract=_extract,
    tree_sha256="9b0d6fb55eaa540a23e8a8761b736b37ccc02ff9137acd050e79b6e86e5d28b2",
)
