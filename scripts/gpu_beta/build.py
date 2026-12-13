from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import urllib.request
from collections.abc import Iterator
from contextlib import ExitStack
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
BUILD = ROOT / "build"
sys.path.insert(0, str(ROOT / "src"))

from puripuly_heart.core.local_asr.local_stt_assets import (
    LOCAL_GPU_MODEL_IDS,
    LOCAL_STT_MANIFEST_RELATIVE_PATHS,
)
from puripuly_heart.core.local_translation.runtime_profile import LLAMA_CPP_SOURCE_RELATIVE_DIR
from puripuly_heart.release_evidence.asr_worker_distribution import (
    ASR_WORKER_INVENTORY,
    validate_asr_worker_runtime,
)
from puripuly_heart.release_evidence.managed_gemma_distribution import (
    PACKAGED_RUNTIME_RELATIVE_DIR,
    validate_runtime_root,
)
from puripuly_heart.release_evidence.native_pe import read_pe_image, vc_runtime_imports

PYTHON_ARCHIVE = "python-3.14.10-embed-amd64.zip"
PYTHON_SHA256 = "90905e64a840557d8c1bc4f5b74db3d7ee85e3ffb217611cac1c7813acea4159"
DISTRIBUTIONS = (
    "anyio certifi charset-normalizer h11 httpcore httpx idna numpy psutil pysocks "
    "python-socks requests socksio truststore urllib3 websockets"
).split()
MODULES = {
    "": "runtime_layout",
    "app/adapters": "asr_worker_process",
    "app/ports": "asr_worker",
    "app/services": "recognition_probe",
    "config": "llm_profiles paths provider_values resolved",
    "core": (
        "asr_worker clock diagnostic_codes diagnostic_validation diagnostics error_messages "
        "external_network feature_diagnostics first_party_http gpu_devices http_client_logging "
        "language lifecycle messages model_asset_diagnostics model_download_sources "
        "model_install_removal network_clients network_diagnostics observability owned_thread "
        "peer_capture qq_auth_diagnostics self_capture speech_boundary translation_backend "
        "translation_policy windows_process_ownership"
    ),
    "core/audio": "format ownership ring_buffer",
    "core/llm": "fallback_racing latency provider",
    "core/local_asr": (
        "cuda_package local_asr_provider_runtime local_gpu_assets local_stt_assets "
        "local_stt_catalog local_stt_download_port local_stt_runtime_installer "
        "local_stt_transfer_scratch"
    ),
    "core/local_translation": (
        "assets cuda_package devices gpu_package prefix_cache provisioning public_download "
        "runtime runtime_profile"
    ),
    "core/openrouter": "authentication managed_operation_identity",
    "core/photo": "parsing prompt protocol",
    "core/runtime": "gpu_asr local_asr_transition logging",
    "core/stt": (
        "backend diagnostics recognition_probe rolling scoped_engine scoped_event_buffer "
        "scoped_normalizer"
    ),
    "core/vad": "gating",
    "domain": "models readings recognition",
    "providers/llm": "error_details managed_gemma messages",
}


def _application() -> Iterator[tuple[str, bytes]]:
    for name in ("Start.cmd", "Cleanup.cmd", "run.py", "probe.py"):
        yield (f"app/{name}" if name.endswith(".py") else name), (SCRIPTS / name).read_bytes()
    for name in ("LICENSE", "third_party/llama.cpp/LICENSE", "benchmarks/asr/resources.py"):
        yield (f"app/{name}" if name.endswith(".py") else name), (ROOT / name).read_bytes()
    source = ROOT / "src/puripuly_heart"
    paths = {
        "data/THIRD_PARTY_NOTICES.txt",
        "data/diagnostics/eung.wav",
        "data/licenses/PYTHON-3.14.10-LICENSE.txt",
        "data/licenses/NATIVE-RUST-RUNTIME-LICENSES.txt",
        "data/licenses/TRANSCRIBE-CPP-LICENSE.txt",
        "data/licenses/TRANSCRIBE-CPP-GGML-LICENSE.txt",
        "data/licenses/TRANSCRIBE-CPP-MINIZ-LICENSE.txt",
        "data/licenses/TRANSCRIBE-CPP-SILERO-VAD-LICENSE.txt",
        *(LOCAL_STT_MANIFEST_RELATIVE_PATHS[model] for model in LOCAL_GPU_MODEL_IDS),
    }
    for folder, names in MODULES.items():
        package = Path(folder)
        paths.update((package / f"{name}.py").as_posix() for name in names.split())
        for parent in (package, *package.parents):
            paths.add((parent / "__init__.py").as_posix())
    for name in sorted(paths):
        yield f"app/puripuly_heart/{name}", (source / name).read_bytes()


def _python_archive() -> Path:
    cache = BUILD / "download-cache" / PYTHON_ARCHIVE
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.is_file():
        with cache.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == PYTHON_SHA256:
                return cache
    spec = json.loads((ROOT / "native/windows_host/upstream-inputs.json").read_bytes())
    url = spec["inputs"][PYTHON_ARCHIVE]["url"]
    with tempfile.TemporaryDirectory(dir=cache.parent) as directory:
        download = Path(directory) / PYTHON_ARCHIVE
        with urllib.request.urlopen(url, timeout=60) as response, download.open("xb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        with download.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != PYTHON_SHA256:
                raise ValueError(f"SHA-256 mismatch for {PYTHON_ARCHIVE}")
        download.replace(cache)
    return cache


def _interpreter() -> Iterator[tuple[str, bytes]]:
    with ZipFile(_python_archive()) as archive:
        for name in archive.namelist():
            if name.lower().startswith("vcruntime"):
                continue
            if name in {"python.exe", "python314.zip"} or name.lower().endswith((".dll", ".pyd")):
                yield f"runtime/{name}", archive.read(name)
    yield "runtime/python314._pth", b"python314.zip\n.\n../app\nsite-packages\n"


def _dependencies() -> Iterator[tuple[str, bytes]]:
    with (ROOT / "uv.lock").open("rb") as stream:
        locked = {p["name"]: p["version"] for p in tomllib.load(stream)["package"]}
    site = (Path(sys.prefix) / "Lib/site-packages").resolve()
    for name in DISTRIBUTIONS:
        package = distribution(name)
        if package.version != locked[name] or package.locate_file("").resolve() != site:
            raise ValueError(f"Expected {name}=={locked[name]} in the active project environment")
        files = package.files
        if not files:
            raise ValueError(f"Missing wheel RECORD for {name}")
        module = name.replace("-", "_")
        metadata_dir = f"{module}-{locked[name]}.dist-info"
        roots = {module}
        if name == "numpy":
            roots.add("numpy.libs")
        elif name == "pysocks":
            roots = {"socks.py", "sockshandler.py"}
        for entry in files:
            if ".." in entry.parts:
                continue
            if entry.parts[0].lower() == metadata_dir:
                if entry.parts[1] not in {"METADATA", "WHEEL", "LICENSE", "licenses"}:
                    continue
            elif (
                entry.parts[0] not in roots
                or entry.suffix not in {".py", ".pyd", ".dll", ".pem"}
                or "tests" in entry.parts
            ):
                continue
            data = entry.locate().read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            if not entry.hash or entry.hash.mode != "sha256" or digest != entry.hash.value:
                raise ValueError(f"Wheel RECORD mismatch for {entry}")
            yield f"runtime/site-packages/{entry.as_posix()}", data


def _vc_runtime(worker: Path, vulkan: Path) -> Iterator[tuple[str, bytes]]:
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    installation = subprocess.check_output(
        [
            finder,
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
            "-utf8",
        ],
        encoding="utf-8-sig",
    ).strip()
    if not installation:
        raise RuntimeError("The build host needs Visual Studio's x64 C++ redistributable files")
    vc = Path(installation) / "VC"
    version = (
        (vc / "Auxiliary/Build/Microsoft.VCRedistVersion.default.txt")
        .read_text(encoding="utf-8-sig")
        .strip()
    )
    redist = vc / "Redist/MSVC" / version / "x64"
    (crt,) = redist.glob("Microsoft.VC*.CRT")
    sources = {path.name.lower(): path for path in crt.glob("*.dll")}
    local = vc_runtime_imports(vulkan)
    for name in (local | vc_runtime_imports(worker)) - sources.keys():
        (sources[name],) = redist.glob(f"Microsoft.VC*/{name}")
    for name, path in sorted(sources.items()):
        image = read_pe_image(path)
        if image.debug or image.company != "Microsoft Corporation":
            raise ValueError(f"Not an official release CRT: {name}")
        data = path.read_bytes()
        yield f"runtime/{name}", data
        if name in local:
            yield f"runtime/{PACKAGED_RUNTIME_RELATIVE_DIR.as_posix()}/vulkan/{name}", data


def _native(worker: Path) -> Iterator[tuple[str, bytes]]:
    inventory = validate_asr_worker_runtime(worker)
    engine = json.loads((worker / ASR_WORKER_INVENTORY).read_bytes())["engine"]
    if engine["version"] != "0.6.0" or "vulkan" not in engine["backends"]:
        raise ValueError("Expected the transcribe.cpp 0.6.0 Vulkan worker")
    home = Path.home()
    private = [
        path.encode(encoding)
        for path in (str(home), home.as_posix())
        for encoding in ("utf-8", "utf-16le")
    ]
    for path in sorted(worker.iterdir()):
        if path.name.lower() not in inventory["files"]:
            continue
        data = path.read_bytes()
        if any(prefix in data for prefix in private):
            raise ValueError(
                f"Developer path in {path.name}; use --worker-dir with a neutral build"
            )
        yield f"runtime/{path.name}", data
    llama = BUILD / LLAMA_CPP_SOURCE_RELATIVE_DIR
    manifest = validate_runtime_root(llama)
    vulkan = llama / "vulkan"
    for entry in manifest["archives"]["vulkan"]["files"]:
        name = entry["path"]
        yield f"runtime/{PACKAGED_RUNTIME_RELATIVE_DIR.as_posix()}/vulkan/{name}", (
            vulkan / name
        ).read_bytes()
    yield from _vc_runtime(worker, vulkan)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-dir", type=Path, default=BUILD / "asr_worker")
    args = parser.parse_args()
    if (
        sysconfig.get_platform() != "win-amd64"
        or sys.implementation.cache_tag != "cpython-314"
        or sysconfig.get_config_var("Py_GIL_DISABLED")
    ):
        raise RuntimeError("Build with the Windows x64 CPython 3.14 project environment")
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as temporary:
        with ExitStack() as stack:
            outputs = {}
            for language in ("ko", "zh-CN"):
                folder = f"PuriPuly-GPU-Beta-{language.upper()}"
                path = Path(temporary) / f"{folder}.zip"
                archive = stack.enter_context(ZipFile(path, "x", ZIP_DEFLATED, compresslevel=1))
                archive.writestr(f"{folder}/language.txt", language.encode("ascii"))
                outputs[folder] = archive
            for files in (
                _application(),
                _native(args.worker_dir),
                _interpreter(),
                _dependencies(),
            ):
                for name, data in files:
                    compression = ZIP_STORED if name.endswith(".zip") else ZIP_DEFLATED
                    for folder, archive in outputs.items():
                        archive.writestr(f"{folder}/{name}", data, compress_type=compression)
        for folder in outputs:
            destination = BUILD / f"{folder}.zip"
            (Path(temporary) / destination.name).replace(destination)
            print(destination)


if __name__ == "__main__":
    main()
