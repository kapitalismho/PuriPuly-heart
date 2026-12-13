from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from puripuly_heart.core.local_translation.gpu_package import (
    Download,
    GpuPackage,
    ensure_gpu_package,
)
from puripuly_heart.core.local_translation.provisioning import GemmaProvisioningCallback

_TRANSCRIBE_LICENSES = "transcribe_cpp_native_cu12-0.6.0.dist-info/licenses/"
_MEMBERS = (
    {
        "transcribe_cpp_native_cu12/_native/ggml-cuda.dll": "ggml-cuda.dll",
        _TRANSCRIBE_LICENSES + "LICENSE": "LICENSE-transcribe.cpp",
        _TRANSCRIBE_LICENSES + "LICENSE-ggml": "LICENSE-ggml",
        _TRANSCRIBE_LICENSES + "LICENSE-miniz": "LICENSE-miniz",
        _TRANSCRIBE_LICENSES + "LICENSE-silero_vad": "LICENSE-silero_vad",
    },
    {
        "nvidia/cuda_runtime/bin/cudart64_12.dll": "cudart64_12.dll",
        "nvidia_cuda_runtime_cu12-12.9.79.dist-info/licenses/License.txt": "LICENSE-NVIDIA-CUDART",
    },
    {
        "nvidia/cublas/bin/cublas64_12.dll": "cublas64_12.dll",
        "nvidia/cublas/bin/cublasLt64_12.dll": "cublasLt64_12.dll",
        "nvidia_cublas_cu12-12.9.2.10.dist-info/licenses/License.txt": "LICENSE-NVIDIA-CUBLAS",
    },
)


def _extract(paths: tuple[Path, ...], destination: Path) -> None:
    for path, members in zip(paths, _MEMBERS, strict=True):
        with zipfile.ZipFile(path) as wheel:
            for name, output in members.items():
                with wheel.open(name) as source, (destination / output).open("xb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)


PACKAGE = GpuPackage(
    backend="cuda",
    version="12.9.79-cublas-12.9.2.10",
    downloads=(
        Download(
            "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/"
            "transcribe_cpp_native_cu12-0.6.0-py3-none-win_amd64.whl",
            260936395,
            "7dc835d3bc2225746e726c6b5b9e71158e86276e80ee2fee93019363e07b7bbc",
        ),
        Download(
            "https://files.pythonhosted.org/packages/59/df/"
            "e7c3a360be4f7b93cee39271b792669baeb3846c58a4df6dfcf187a7ffab/"
            "nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl",
            3591604,
            "8e018af8fa02363876860388bd10ccb89eb9ab8fb0aa749aaf58430a9f7c4891",
        ),
        Download(
            "https://files.pythonhosted.org/packages/20/e2/"
            "fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/"
            "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
            553162896,
            "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
        ),
    ),
    extract=_extract,
    tree_sha256="a483fcd08fba42b44f9043ddbf92348963e17a0b960590c04a5c26fc7bc85a63",
)


async def ensure_asr_cuda(
    *, allow_download: bool, on_status: GemmaProvisioningCallback | None = None
) -> Path:
    plugin = await ensure_gpu_package(
        PACKAGE,
        allow_download=allow_download,
        runtime_dirname="transcribe.cpp-0.6.0",
        entrypoint="ggml-cuda.dll",
        on_status=on_status,
    )
    return plugin.parent
