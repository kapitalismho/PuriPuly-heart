from __future__ import annotations

import asyncio
import hashlib
import stat
import tarfile
import threading
from collections.abc import Awaitable, Callable
from contextlib import closing
from functools import partial
from pathlib import Path

import httpx

from puripuly_heart.core import network_clients
from puripuly_heart.core.local_asr.local_stt_runtime_installer import (
    _acquire_asr_lease,
    _plain_path,
)
from puripuly_heart.core.readings.assets import (
    DictionaryArchive,
    DictionaryAssetError,
    validate_dictionary,
)

_TRANSFER = "archive.part"
_CHUNK_SIZE = 1024 * 1024


def _check_cancelled(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise DictionaryAssetError("Dictionary download cancelled", "cancelled")


def _owned_files(directory: Path, spec: DictionaryArchive, *, staging: bool = False) -> list[Path]:
    info = _plain_path(directory)
    if info is None:
        return []
    if not stat.S_ISDIR(info.st_mode):
        raise DictionaryAssetError("Dictionary path is not a directory", "install_failed")
    allowed = {name for name, _, _ in spec.files}
    if staging:
        allowed.add(_TRANSFER)
    files = list(directory.iterdir())
    for path in files:
        info = _plain_path(path) if staging else path.lstat()
        if (
            path.name not in allowed
            or info is None
            or not stat.S_ISREG(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise DictionaryAssetError("Unmanaged file in dictionary directory", "install_failed")
    return files


def _remove(directory: Path, spec: DictionaryArchive, *, staging: bool = False) -> None:
    for path in _owned_files(directory, spec, staging=staging):
        path.unlink()
    if directory.exists():
        directory.rmdir()


def inspect_dictionary(directory: Path, spec: DictionaryArchive) -> str:
    if _plain_path(directory) is None:
        return "missing"
    _owned_files(directory, spec)
    validate_dictionary(directory, spec)
    return "installed"


def _recover(directory: Path, spec: DictionaryArchive) -> tuple[Path, Path]:
    staging = directory.with_suffix(directory.suffix + ".staging")
    backup = directory.with_suffix(directory.suffix + ".backup")
    _owned_files(directory, spec)
    if _plain_path(backup) is not None:
        _owned_files(backup, spec)
        if not directory.exists():
            backup.rename(directory)
        else:
            _remove(backup, spec)
    _remove(staging, spec, staging=True)
    return staging, backup


def _download(
    destination: Path,
    spec: DictionaryArchive,
    urls: tuple[str, ...],
    cancel: threading.Event,
    progress: Callable[[int], None],
) -> None:
    for index, url in enumerate(urls):
        try:
            _download_from(destination, spec, url, cancel, progress)
            return
        except (httpx.HTTPError, DictionaryAssetError) as error:
            cancelled = (
                isinstance(error, DictionaryAssetError) and error.failure_code == "cancelled"
            )
            if cancelled or index == len(urls) - 1:
                raise
            destination.unlink(missing_ok=True)
            progress(0)


def _download_from(
    destination: Path,
    spec: DictionaryArchive,
    url: str,
    cancel: threading.Event,
    progress: Callable[[int], None],
) -> None:
    size = 0
    last_percent = 0
    digest = hashlib.sha256()
    with network_clients.external_client(timeout=30.0, follow_redirects=True) as client:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with destination.open("xb") as output:
                for chunk in response.iter_bytes():
                    _check_cancelled(cancel)
                    size += len(chunk)
                    if size > spec.size:
                        raise DictionaryAssetError("Archive size exceeds pin", "file_size_mismatch")
                    digest.update(chunk)
                    output.write(chunk)
                    percent = size * 100 // spec.size
                    if percent != last_percent:
                        progress(percent)
                        last_percent = percent
    if size != spec.size:
        raise DictionaryAssetError("Dictionary download is incomplete", "file_size_mismatch")
    if digest.hexdigest() != spec.sha256:
        raise DictionaryAssetError("Dictionary archive checksum mismatch", "checksum_failed")


def _unpack(staging: Path, spec: DictionaryArchive, cancel: threading.Event) -> None:
    archive = staging / _TRANSFER
    remaining = {spec.prefix + name: (name, size, digest) for name, size, digest in spec.files}
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            _check_cancelled(cancel)
            item = remaining.pop(member.name, None)
            if item is None:
                continue
            name, size, expected = item
            if not member.isfile() or member.size != size:
                raise DictionaryAssetError(
                    "Invalid dictionary archive member", "file_size_mismatch"
                )
            data = source.extractfile(member)
            assert data is not None
            digest = hashlib.sha256()
            with data, (staging / name).open("xb") as output:
                while chunk := data.read(_CHUNK_SIZE):
                    _check_cancelled(cancel)
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != expected:
                raise DictionaryAssetError("Invalid dictionary member checksum", "checksum_failed")
    if remaining:
        raise DictionaryAssetError("Dictionary archive is missing required data", "missing_file")
    archive.unlink()


def _stage(
    directory: Path,
    spec: DictionaryArchive,
    urls: tuple[str, ...],
    cancel: threading.Event,
    progress: Callable[[int], None],
    reuse: bool,
) -> tuple[Path, Path] | None:
    _check_cancelled(cancel)
    staging, backup = _recover(directory, spec)
    if reuse and directory.exists():
        try:
            validate_dictionary(directory, spec)
        except DictionaryAssetError, FileNotFoundError:
            pass
        else:
            return None
    staging.mkdir()
    try:
        _download(staging / _TRANSFER, spec, urls, cancel, progress)
        _unpack(staging, spec, cancel)
        _check_cancelled(cancel)
    except BaseException:
        _remove(staging, spec, staging=True)
        raise
    return staging, backup


def _promote(directory: Path, staging: Path, backup: Path, spec: DictionaryArchive) -> None:
    if directory.exists():
        directory.rename(backup)
    try:
        staging.rename(directory)
    except OSError:
        if backup.exists():
            backup.rename(directory)
        raise
    _remove(backup, spec)


async def install_dictionary(
    directory: Path,
    spec: DictionaryArchive,
    *,
    locale: str | None,
    cancel: threading.Event,
    progress: Callable[[int], None],
    reuse: bool,
    before_promote: Callable[[], Awaitable[None]],
) -> None:
    loop = asyncio.get_running_loop()
    lease = await asyncio.to_thread(
        _acquire_asr_lease, model_root=directory.parent, wait=True, cancel_event=cancel
    )
    assert lease is not None
    with closing(lease):
        staged = await asyncio.to_thread(
            _stage,
            directory,
            spec,
            spec.download_urls(locale),
            cancel,
            partial(loop.call_soon_threadsafe, progress),
            reuse,
        )
        if staged is None:
            return
        staging, backup = staged
        try:
            await before_promote()
            _check_cancelled(cancel)
            await asyncio.to_thread(_promote, directory, staging, backup, spec)
        finally:
            await asyncio.to_thread(_remove, staging, spec, staging=True)


def delete_dictionary(directory: Path, spec: DictionaryArchive) -> None:
    lease = _acquire_asr_lease(model_root=directory.parent, wait=False)
    if lease is None:
        raise DictionaryAssetError("Another asset operation is active", "task_busy")
    with closing(lease):
        _recover(directory, spec)
        _remove(directory, spec)
