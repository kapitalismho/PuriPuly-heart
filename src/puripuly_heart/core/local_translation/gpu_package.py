from __future__ import annotations

import asyncio
import hashlib
import shutil
import sys
import threading
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Literal

from puripuly_heart.config.paths import user_config_dir
from puripuly_heart.core.local_asr.local_stt_runtime_installer import LocalSTTProvisioningLease
from puripuly_heart.core.local_translation.provisioning import (
    GemmaProvisioningCallback,
    GemmaProvisioningCancelled,
    GemmaProvisioningError,
    _emit,
    _owned_io,
    _promote,
    _raise_if_cancelled,
)
from puripuly_heart.core.local_translation.runtime_profile import LLAMA_CPP_RUNTIME_DIRNAME
from puripuly_heart.core.network_clients import external_async_client

COMMON_REQUIRED_FILES = frozenset(
    {
        "ggml-base.dll",
        "ggml-cpu-x64.dll",
        "ggml.dll",
        "libomp.dll",
        "license-llvm-openmp",
        "llama-common.dll",
        "llama-server-impl.dll",
        "llama-server.exe",
        "llama.dll",
        "mtmd.dll",
    }
)


def runtime_member(name: str, backend_dll: str | None) -> bool:
    name = name.casefold()
    return (
        name in COMMON_REQUIRED_FILES
        or (name.startswith("ggml-cpu-") and name.endswith(".dll"))
        or name == backend_dll
    )


def extract_llama(
    archive: Path | BinaryIO, destination: Path, backend_dll: str | None
) -> list[dict[str, str]]:
    selected: set[str] = set()
    records = []
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            if (
                PurePosixPath(name).name != name
                or "\\" in name
                or ":" in name
                or name in {"", ".."}
            ):
                raise RuntimeError(f"unsafe llama.cpp archive member: {name}")
            lowered = name.casefold()
            if lowered.endswith(".gguf") or "mmproj" in lowered:
                raise RuntimeError(f"llama.cpp runtime archive contains model artifact: {name}")
            if not runtime_member(lowered, backend_dll):
                continue
            if lowered in selected:
                raise RuntimeError(f"duplicate llama.cpp runtime member: {name}")
            selected.add(lowered)
            with source.open(entry) as src, (destination / name).open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            records.append({"path": name})
    required = COMMON_REQUIRED_FILES | ({backend_dll} if backend_dll else set())
    if missing := required - selected:
        raise RuntimeError(
            f"llama.cpp runtime archive is missing required files: {sorted(missing)}"
        )
    return sorted(records, key=lambda item: item["path"].casefold())


@dataclass(frozen=True, slots=True)
class Download:
    url: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class GpuPackage:
    backend: Literal["cuda"]
    version: str
    downloads: tuple[Download, ...]
    extract: Callable[[tuple[Path, ...], Path], None]
    tree_sha256: str

    @property
    def size(self) -> int:
        return sum(item.size for item in self.downloads)


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        return ""
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink() or path.is_junction():
            return ""
        if path.is_dir():
            continue
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(f"{sha}  {path.relative_to(root).as_posix()}\n".encode())
    return digest.hexdigest()


async def _fetch(
    package: GpuPackage,
    staging: Path,
    cancel_event: threading.Event,
    on_status: GemmaProvisioningCallback | None,
) -> tuple[Path, ...]:
    paths = []
    total = package.size
    completed = 0
    percent = -1
    async with external_async_client(timeout=30.0, follow_redirects=True) as client:
        for index, item in enumerate(package.downloads):
            _raise_if_cancelled(cancel_event)
            path = staging / str(index)
            digest = hashlib.sha256()
            async with client.stream("GET", item.url) as response:
                response.raise_for_status()
                with path.open("xb") as output:
                    async for chunk in response.aiter_bytes(chunk_size=1024 * 1024):
                        _raise_if_cancelled(cancel_event)
                        if output.tell() + len(chunk) > item.size:
                            raise GemmaProvisioningError("GPU runtime download exceeds pinned size")
                        output.write(chunk)
                        digest.update(chunk)
                        completed += len(chunk)
                        if completed * 100 // total != percent:
                            percent = completed * 100 // total
                            await _emit(
                                on_status,
                                state="downloading",
                                downloaded_bytes=completed,
                                total_bytes=total,
                                filename=package.backend,
                            )
                    if output.tell() != item.size or digest.hexdigest() != item.sha256:
                        raise GemmaProvisioningError("GPU runtime download failed integrity check")
            paths.append(path)
    return tuple(paths)


class GpuDownloadDeferred(GemmaProvisioningError):
    pass


async def ensure_gpu_package(
    package: GpuPackage,
    *,
    allow_download: bool,
    runtime_dirname: str = LLAMA_CPP_RUNTIME_DIRNAME,
    entrypoint: str = "llama-server.exe",
    cancel_event: threading.Event | None = None,
    on_status: GemmaProvisioningCallback | None = None,
) -> Path:
    cancel = cancel_event or threading.Event()
    _raise_if_cancelled(cancel)
    root = user_config_dir() / runtime_dirname / package.backend
    installed = root / package.version
    executable = installed / entrypoint
    lease = LocalSTTProvisioningLease.acquire(model_root=root, wait=False)
    if lease is None:
        raise GemmaProvisioningError("GPU runtime preparation already in progress")
    staging = root / ".staging"
    try:
        if staging.exists():
            await _owned_io(shutil.rmtree, staging, cancel_event=cancel)
        if await _owned_io(tree_sha256, installed, cancel_event=cancel) == package.tree_sha256:
            return executable
        if not allow_download:
            raise GpuDownloadDeferred("GPU runtime not installed or corrupt")
        staging.mkdir()
        try:
            paths = await _fetch(package, staging, cancel, on_status)
            await _emit(
                on_status,
                state="preparing",
                downloaded_bytes=package.size,
                total_bytes=package.size,
                filename=package.backend,
            )
            candidate = staging / "runtime"
            candidate.mkdir()
            _raise_if_cancelled(cancel)
            await _owned_io(package.extract, paths, candidate, cancel_event=cancel)
            if await _owned_io(tree_sha256, candidate, cancel_event=cancel) != package.tree_sha256:
                raise GemmaProvisioningError("GPU runtime contents failed integrity check")
            _raise_if_cancelled(cancel)
            await _owned_io(_promote, candidate, installed, cancel_event=cancel)
        finally:
            primary = sys.exception()
            try:
                await _owned_io(shutil.rmtree, staging, cancel_event=cancel)
            except OSError as cleanup:
                if isinstance(primary, (asyncio.CancelledError, GemmaProvisioningCancelled)):
                    raise primary from cleanup
                raise
        return executable
    finally:
        lease.close()
