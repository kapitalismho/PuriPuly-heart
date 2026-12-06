from __future__ import annotations

import asyncio
import errno
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import stat
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Awaitable, Callable, Literal
from uuid import uuid4

import httpx

from puripuly_heart.core import network_clients
from puripuly_heart.core.diagnostics import sanitize_diagnostics
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.model_asset_diagnostics import (
    model_asset_failure_code,
    model_asset_failure_diagnostics,
)
from puripuly_heart.core.model_download_sources import (
    HF_MIRROR_ENDPOINT,
    model_download_source_candidates,
)
from puripuly_heart.core.model_install_removal import ModelInstallInUseError
from puripuly_heart.core.runtime.logging import emit_basic_log

from .local_stt_assets import (
    GRANITE_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
    InstalledLocalSTTManifest,
    LocalSTTAssetError,
    LocalSTTAssetManifest,
    LocalSTTManifestInvalidError,
    _validate_required_model_files,
    default_local_stt_model_root,
    inspect_local_stt_install_state,
    load_local_stt_asset_manifest,
    validate_local_stt_install,
)
from .local_stt_download_port import (
    HuggingFaceDownloadPort,
    HuggingFaceDownloadRequest,
    LocalSTTDownloadPortCancelled,
)

RuntimeLocalSTTStatus = Literal["downloading", "ready", "download_failed"]
_ASRResidue = Literal["python_staging", "setup_staging", "deleting"]
logger = logging.getLogger(__name__)


def _emit_source_log(message: str, *, level: int) -> None:
    try:
        emit_basic_log(logger, message, level=level)
    except Exception:
        return


@dataclass(slots=True, frozen=True)
class RuntimeLocalSTTStatusUpdate:
    status: RuntimeLocalSTTStatus
    percent: int | None = None
    downloaded_bytes: int = 0
    total_bytes: int = 0


StatusCallback = Callable[[RuntimeLocalSTTStatusUpdate], Awaitable[None] | None]


class LocalSTTProvisioningLease:
    def __init__(self, handle: IO[bytes]) -> None:
        self._handle = handle
        self._closed = False

    @classmethod
    def acquire(
        cls,
        *,
        model_root: Path,
        wait: bool,
        cancel_event: threading.Event | None = None,
    ) -> LocalSTTProvisioningLease | None:
        model_root.mkdir(parents=True, exist_ok=True)
        handle = (model_root / ".local-asr-provisioning.lock").open("a+b")
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        try:
            while True:
                if cls._try_lock(handle):
                    return cls(handle)
                if not wait:
                    handle.close()
                    return None
                _raise_if_cancelled(cancel_event)
                time.sleep(0.05)
        except BaseException:
            handle.close()
            raise

    @staticmethod
    def _try_lock(handle: IO[bytes]) -> bool:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    return False
                raise
            return True
        import fcntl

        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                return False
            raise
        return True

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._closed = True
            self._handle.close()


class LocalSTTRuntimeInstallError(LocalSTTAssetError):
    """Raised when runtime local STT provisioning fails."""

    def __init__(
        self,
        message: str,
        *,
        failure_code: str = "unknown",
        failure_diagnostics: ErrorDiagnostics | None = None,
    ):
        super().__init__(message)
        self.failure_code = failure_code
        self.failure_diagnostics = failure_diagnostics


class _ProtectedASRPath(LocalSTTRuntimeInstallError):
    def __init__(self, message: str):
        super().__init__(message, failure_code="install_failed")


def _plain_stat(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise _ProtectedASRPath("Local ASR model path is a link or reparse point")
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise _ProtectedASRPath("Local ASR model file has multiple hard links")
    return info


def _plain_path(path: Path) -> os.stat_result | None:
    for ancestor in reversed(path.parents):
        _plain_stat(ancestor)
    return _plain_stat(path)


def _acquire_asr_lease(
    *, model_root: Path, wait: bool, cancel_event: threading.Event | None = None
) -> LocalSTTProvisioningLease | None:
    info = _plain_path(model_root / ".local-asr-provisioning.lock")
    if info is not None and not stat.S_ISREG(info.st_mode):
        raise _ProtectedASRPath("Local ASR provisioning lock is not an ordinary file")
    return LocalSTTProvisioningLease.acquire(
        model_root=model_root, wait=wait, cancel_event=cancel_event
    )


def _model_install_dir(root: Path, manifest: LocalSTTAssetManifest) -> Path:
    name = manifest.install_dirname
    if not name or name.startswith(".") or not all(c.isalnum() or c in "._-" for c in name):
        raise ValueError("Local ASR install directory name must be a safe component")
    return root / name


def _owns_receipt(receipt: Path, manifest: LocalSTTAssetManifest) -> bool:
    try:
        identity = json.loads(receipt.read_text(encoding="utf-8-sig"))
    except ValueError:
        return False
    if not isinstance(identity, dict):
        return False
    expected = {
        "model_id": manifest.model_id,
        "engine": manifest.engine,
        "install_dirname": manifest.install_dirname,
    }
    for key, value in expected.items():
        recorded = identity.get(key)
        if isinstance(recorded, str) and recorded and recorded != value:
            raise _ProtectedASRPath("Local ASR model directory has another ownership receipt")
    return all(identity.get(key) == value for key, value in expected.items())


def _owned_entries(
    directory: Path,
    manifest: LocalSTTAssetManifest,
    *,
    residue: _ASRResidue | None = None,
) -> tuple[list[Path], list[Path], Path | None] | None:
    info = _plain_path(directory)
    if info is None:
        return None
    if not stat.S_ISDIR(info.st_mode):
        raise _ProtectedASRPath("Local ASR model path is not a directory")
    receipt = Path(manifest.installed_manifest_filename)
    allowed_files = {receipt, *(Path(asset.relative_path) for asset in manifest.files)}
    if residue == "python_staging":
        download_paths = {
            Path(asset.remote_path_for_source(source))
            for asset in manifest.files
            for source in manifest.sources
        }
        allowed_files.update(download_paths)
        allowed_files.update(path.with_name(path.name + ".partial") for path in download_paths)
    allowed_dirs = {parent for path in allowed_files for parent in path.parents}
    files: list[Path] = []
    dirs: list[Path] = []

    def scan(parent: Path) -> None:
        for entry in parent.iterdir():
            entry_info = _plain_stat(entry)
            if entry_info is None:
                continue
            relative_path = entry.relative_to(directory)
            if stat.S_ISDIR(entry_info.st_mode) and relative_path in allowed_dirs:
                scan(entry)
                dirs.append(entry)
            elif stat.S_ISREG(entry_info.st_mode) and (
                relative_path in allowed_files
                or (
                    residue == "python_staging"
                    and relative_path.parent == Path(".")
                    and re.fullmatch(
                        r"\.hf-xet-(?:request-[0-9a-f]{32}\.json|events-[0-9a-f]{32}\.jsonl)",
                        entry.name,
                    )
                )
            ):
                files.append(entry)
            else:
                raise _ProtectedASRPath("Local ASR model directory contains unrecognized files")

    scan(directory)
    receipt_path = directory / receipt
    if receipt_path not in files:
        receipt_path = None
    else:
        files.remove(receipt_path)
    if not (receipt_path is not None and _owns_receipt(receipt_path, manifest)) and residue is None:
        try:
            _validate_required_model_files(directory, manifest=manifest, verify_checksums=True)
        except LocalSTTManifestInvalidError as exc:
            raise _ProtectedASRPath("Local ASR model directory has no verified ownership") from exc
    return files, dirs, receipt_path


def _remove_owned_directory(
    directory: Path,
    manifest: LocalSTTAssetManifest,
    *,
    residue: _ASRResidue | None = None,
) -> bool:
    entries = _owned_entries(directory, manifest, residue=residue)
    if entries is None:
        return False
    files, dirs, receipt = entries
    for path in files:
        if _plain_path(path) is not None:
            path.unlink()
    for path in dirs:
        if _plain_path(path) is not None:
            path.rmdir()
    if receipt is not None and _plain_path(receipt) is not None:
        receipt.unlink()
    directory.rmdir()
    return True


def _detach_for_deletion(directory: Path, install_dir: Path) -> Path:
    trash = install_dir.with_name(f"{install_dir.name}.deleting-{uuid4().hex}")
    if _plain_path(trash) is not None:
        raise _ProtectedASRPath("Local ASR model removal path is occupied")
    directory.rename(trash)
    return trash


def _discard_verified_backup(
    backup: Path, install_dir: Path, manifest: LocalSTTAssetManifest
) -> None:
    if _owned_entries(backup, manifest, residue="deleting") is not None:
        trash = _detach_for_deletion(backup, install_dir)
        _remove_owned_directory(trash, manifest, residue="deleting")


def _reconcile_backup(install_dir: Path, manifest: LocalSTTAssetManifest) -> bool:
    backup = install_dir.with_name(f"{install_dir.name}.backup")
    info = _plain_path(backup)
    if info is None:
        return False
    if stat.S_ISDIR(info.st_mode) and not any(backup.iterdir()):
        backup.rmdir()
        return True
    _owned_entries(backup, manifest)
    if _owned_entries(install_dir, manifest) is None:
        backup.rename(install_dir)
    else:
        _discard_verified_backup(backup, install_dir, manifest)
    return True


def _verify_repair_target(install_dir: Path, manifest: LocalSTTAssetManifest) -> None:
    _reconcile_backup(install_dir, manifest)
    _owned_entries(install_dir, manifest)


def cleanup_local_stt_install_residue(
    *,
    model_root: Path | None = None,
    manifests: tuple[LocalSTTAssetManifest, ...],
    wait_for_lease: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, ...] | None:
    from .local_stt_transfer_scratch import cleanup_transfer_scratch

    root = (model_root or default_local_stt_model_root()).absolute()
    installs = {_model_install_dir(root, manifest): manifest for manifest in manifests}
    lease = _acquire_asr_lease(model_root=root, wait=wait_for_lease, cancel_event=cancel_event)
    if lease is None:
        return None
    try:
        reconciled, _ = cleanup_transfer_scratch(root, {path.name for path in installs})
        for install_dir, manifest in installs.items():
            try:
                if _reconcile_backup(install_dir, manifest):
                    reconciled.append(install_dir.with_name(f"{install_dir.name}.backup"))
            except _ProtectedASRPath:
                pass
            for path in root.glob(f"{install_dir.name}.*-*"):
                suffix = path.name[len(install_dir.name) :]
                kind: _ASRResidue
                if re.fullmatch(r"\.staging-[0-9a-f]{32}", suffix):
                    kind = "python_staging"
                elif re.fullmatch(r"\.staging-is-[0-9A-Z]{10}", suffix):
                    kind = "setup_staging"
                elif re.fullmatch(r"\.deleting-[0-9a-f]{32}", suffix):
                    kind = "deleting"
                else:
                    continue
                try:
                    if _remove_owned_directory(path, manifest, residue=kind):
                        reconciled.append(path)
                except _ProtectedASRPath:
                    pass
        return tuple(reconciled)
    finally:
        lease.close()


def delete_local_stt_install(*, model_root: Path, manifest: LocalSTTAssetManifest) -> None:
    root = model_root.absolute()
    install_dir = _model_install_dir(root, manifest)
    lease = _acquire_asr_lease(model_root=root, wait=False)
    if lease is None:
        raise LocalSTTRuntimeInstallError("Another model task is active", failure_code="task_busy")
    try:
        if _owned_entries(install_dir, manifest) is None:
            return
        try:
            trash = _detach_for_deletion(install_dir, install_dir)
        except OSError as error:
            raise ModelInstallInUseError("Model files are in use") from error
        _remove_owned_directory(trash, manifest, residue="deleting")
    finally:
        lease.close()


class LocalSTTRuntimeInstallCancelled(LocalSTTAssetError):
    """Raised when runtime local STT provisioning is cancelled."""

    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = ()


class _StatusCallbackError(LocalSTTRuntimeInstallError):
    pass


async def _emit_status(
    on_status: StatusCallback | None,
    status: RuntimeLocalSTTStatus,
    *,
    percent: int | None = None,
    downloaded_bytes: int = 0,
    total_bytes: int = 0,
) -> None:
    if on_status is None:
        return
    try:
        result = on_status(
            RuntimeLocalSTTStatusUpdate(
                status=status,
                percent=percent,
                downloaded_bytes=downloaded_bytes,
                total_bytes=total_bytes,
            )
        )
        if inspect.isawaitable(result):
            await result
    except BaseException as exc:
        if not isinstance(exc, (Exception, BaseExceptionGroup)):
            raise
        if isinstance(exc, BaseExceptionGroup):
            _, fatal = exc.split((Exception, asyncio.CancelledError))
            if fatal is not None:
                raise
        raise _StatusCallbackError(
            "Local STT installation status callback failed",
            failure_code="status_callback_failed",
        ) from exc


class _DownloadProgress:
    def __init__(self, total_bytes: int) -> None:
        self._total_bytes = max(total_bytes, 0)
        self._downloaded_bytes = 0
        self._lock = threading.Lock()

    def add(self, size_bytes: int) -> None:
        if size_bytes <= 0:
            return
        with self._lock:
            self._downloaded_bytes += size_bytes

    def set_downloaded(self, size_bytes: int) -> None:
        with self._lock:
            self._downloaded_bytes = max(self._downloaded_bytes, size_bytes)

    def percent(self) -> int:
        if self._total_bytes <= 0:
            return 0
        with self._lock:
            downloaded_bytes = self._downloaded_bytes
        return min(99, int(downloaded_bytes * 100 / self._total_bytes))

    def bytes(self) -> int:
        with self._lock:
            return self._downloaded_bytes


def _source_plans(
    manifest: LocalSTTAssetManifest,
    *,
    preferred_source: str | None,
    locale: str | None,
) -> tuple[tuple[str, str | None, str], ...]:
    names = model_download_source_candidates(
        tuple(manifest.sources),
        locale=locale,
        explicit=preferred_source,
    )
    if not names:
        raise LocalSTTRuntimeInstallError(
            "Selected source is unsupported", failure_code="unsupported_source"
        )
    return tuple(
        (
            (name if name in manifest.sources else "huggingface", HF_MIRROR_ENDPOINT, name)
            if name == "hf_mirror"
            else (name, None, name)
        )
        for name in names
    )


def _raise_if_cancelled(
    cancel_event: threading.Event | None,
    *,
    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = (),
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        failure = LocalSTTRuntimeInstallCancelled("runtime local STT install cancelled")
        failure.secondary_diagnostics = secondary_diagnostics
        raise failure


async def _owned_io(function, *, io_cancel_event: threading.Event, **kwargs):
    worker = asyncio.create_task(asyncio.to_thread(function, **kwargs))
    settled = asyncio.Event()
    worker.add_done_callback(lambda _worker: settled.set())
    try:
        await settled.wait()
    except asyncio.CancelledError as cancellation:
        io_cancel_event.set()
        while not worker.done():
            try:
                await settled.wait()
            except asyncio.CancelledError:
                continue
        try:
            worker.result()
        except asyncio.CancelledError, LocalSTTRuntimeInstallCancelled:
            pass
        except BaseException as cleanup_failure:
            raise BaseExceptionGroup(
                "Local STT I/O cancellation and cleanup failed",
                (cancellation, cleanup_failure),
            ) from cancellation
        raise
    return worker.result()


async def _cleanup_failed_download(
    download_task: asyncio.Task[InstalledLocalSTTManifest] | None,
    *,
    staging_dir: Path,
    manifest: LocalSTTAssetManifest,
    cancel_event: threading.Event | None,
    primary_failure: BaseException,
) -> None:
    cleanup_failures: list[BaseException] = []
    if download_task is not None:
        if not download_task.done():
            if cancel_event is not None:
                cancel_event.set()
            if isinstance(primary_failure, asyncio.CancelledError):
                download_task.cancel()
            settled = asyncio.Event()
            download_task.add_done_callback(lambda _task: settled.set())
            while not download_task.done():
                try:
                    await settled.wait()
                except asyncio.CancelledError:
                    continue
        try:
            download_task.result()
        except (asyncio.CancelledError, LocalSTTRuntimeInstallCancelled) as cancelled:
            if cancelled is not primary_failure:
                primary_failure.secondary_diagnostics = getattr(
                    primary_failure, "secondary_diagnostics", ()
                ) + getattr(cancelled, "secondary_diagnostics", ())
        except BaseException as cleanup_failure:
            if cleanup_failure is not primary_failure:
                if isinstance(cleanup_failure, BaseExceptionGroup):
                    _, cleanup_failure = cleanup_failure.split(
                        (asyncio.CancelledError, LocalSTTRuntimeInstallCancelled)
                    )
                if cleanup_failure is not None:
                    cleanup_failures.append(cleanup_failure)
    try:
        _remove_owned_directory(staging_dir, manifest, residue="python_staging")
    except BaseException as cleanup_failure:
        cleanup_failures.append(cleanup_failure)
    if cleanup_failures:
        raise BaseExceptionGroup(
            "Local STT installation and cleanup failed",
            (primary_failure, *cleanup_failures),
        ) from primary_failure


def _download_source_into_staging(
    *,
    source_name: str,
    staging_dir: Path,
    manifest: LocalSTTAssetManifest,
    cancel_event: threading.Event | None = None,
    progress: _DownloadProgress | None = None,
) -> InstalledLocalSTTManifest:
    _raise_if_cancelled(cancel_event)
    source = manifest.sources[source_name]
    with network_clients.external_client(
        timeout=httpx.Timeout(30.0, connect=15.0), follow_redirects=True
    ) as client:
        for asset in manifest.files:
            _raise_if_cancelled(cancel_event)
            asset_path = staging_dir / asset.relative_path
            asset_path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size_bytes = 0
            url = source.download_url_template.format(
                path=asset.remote_path_for_source(source_name)
            )
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with asset_path.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        _raise_if_cancelled(cancel_event)
                        if not chunk:
                            continue
                        handle.write(chunk)
                        digest.update(chunk)
                        size_bytes += len(chunk)
                        if asset.size_bytes is not None and size_bytes > asset.size_bytes:
                            raise LocalSTTRuntimeInstallError(
                                "Downloaded file too large", failure_code="file_size_mismatch"
                            )
                        if progress is not None:
                            progress.add(len(chunk))
            if digest.hexdigest() != asset.sha256:
                raise LocalSTTRuntimeInstallError(
                    f"checksum mismatch for required model file: {asset.relative_path}",
                    failure_code="checksum_failed",
                )
            if asset.size_bytes is not None and size_bytes != asset.size_bytes:
                raise LocalSTTRuntimeInstallError(
                    f"size mismatch for required model file: {asset.relative_path}",
                    failure_code="file_size_mismatch",
                )

    installed = InstalledLocalSTTManifest(
        manifest_version=manifest.installed_manifest_version,
        model_id=manifest.model_id,
        engine=manifest.engine,
        install_dirname=manifest.install_dirname,
        selected_source=source_name,
        selected_revision=source.revision,
    )
    (staging_dir / manifest.installed_manifest_filename).write_text(
        json.dumps(installed.to_dict(), indent=2),
        encoding="utf-8",
    )
    validate_local_stt_install(staging_dir, manifest=manifest)
    return installed


def _uses_huggingface_xet(
    *,
    source_name: str,
    manifest: LocalSTTAssetManifest,
) -> bool:
    source = manifest.sources[source_name]
    return (
        manifest.model_id == LOCAL_QWEN_GPU_MODEL_ID
        and source_name == "huggingface"
        and bool(source.repo_id)
    )


def _validate_downloaded_asset(
    *,
    asset_path: Path,
    relative_path: str,
    expected_sha256: str,
    expected_size_bytes: int | None,
    cancel_event: threading.Event | None = None,
) -> None:
    digest = hashlib.sha256()
    size_bytes = 0
    with asset_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            _raise_if_cancelled(cancel_event)
            digest.update(chunk)
            size_bytes += len(chunk)
    if digest.hexdigest() != expected_sha256:
        raise LocalSTTRuntimeInstallError(
            f"checksum mismatch for required model file: {relative_path}",
            failure_code="checksum_failed",
        )
    if expected_size_bytes is not None and size_bytes != expected_size_bytes:
        raise LocalSTTRuntimeInstallError(
            f"size mismatch for required model file: {relative_path}",
            failure_code="file_size_mismatch",
        )


async def _download_huggingface_xet_source_into_staging(
    *,
    source_name: str,
    staging_dir: Path,
    manifest: LocalSTTAssetManifest,
    downloader: HuggingFaceDownloadPort,
    cancel_event: threading.Event | None,
    progress: _DownloadProgress | None,
    endpoint: str | None = None,
) -> InstalledLocalSTTManifest:
    source = manifest.sources[source_name]
    completed_bytes = 0
    recoveries: list[ErrorDiagnostics] = []
    try:
        for asset in manifest.files:
            _raise_if_cancelled(cancel_event)
            remote_path = asset.remote_path_for_source(source_name)

            def on_progress(update, *, offset: int = completed_bytes) -> None:
                if progress is not None:
                    progress.set_downloaded(offset + update.downloaded_bytes)

            downloaded_path = await downloader.download(
                HuggingFaceDownloadRequest(
                    repo_id=source.repo_id,
                    revision=source.revision,
                    remote_path=remote_path,
                    local_dir=staging_dir,
                    expected_size_bytes=asset.size_bytes,
                    endpoint=endpoint,
                    on_recovery=recoveries.append,
                ),
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
            asset_path = staging_dir / asset.relative_path
            download_file = staging_dir / remote_path
            _plain_path(download_file)
            if downloaded_path.resolve() != download_file.resolve():
                raise _ProtectedASRPath("Download returned an unexpected Local ASR model path")
            if download_file != asset_path:
                asset_path.parent.mkdir(parents=True, exist_ok=True)
                download_file.replace(asset_path)
                for parent in download_file.parents:
                    if parent == staging_dir or any(parent.iterdir()):
                        break
                    parent.rmdir()
            await _owned_io(
                _validate_downloaded_asset,
                asset_path=asset_path,
                relative_path=asset.relative_path,
                expected_sha256=asset.sha256,
                expected_size_bytes=asset.size_bytes,
                cancel_event=cancel_event,
                io_cancel_event=cancel_event or threading.Event(),
            )
            completed_bytes += asset.size_bytes or asset_path.stat().st_size
            if progress is not None:
                progress.set_downloaded(completed_bytes)

        installed = InstalledLocalSTTManifest(
            manifest_version=manifest.installed_manifest_version,
            model_id=manifest.model_id,
            engine=manifest.engine,
            install_dirname=manifest.install_dirname,
            selected_source="hf_mirror" if endpoint == HF_MIRROR_ENDPOINT else source_name,
            selected_revision=source.revision,
            recovery_diagnostics=tuple(recoveries),
        )
        (staging_dir / manifest.installed_manifest_filename).write_text(
            json.dumps(installed.to_dict(), indent=2),
            encoding="utf-8",
        )
        await _owned_io(
            validate_local_stt_install,
            model_dir=staging_dir,
            manifest=manifest,
            io_cancel_event=cancel_event or threading.Event(),
        )
        return installed
    except LocalSTTDownloadPortCancelled as exc:
        failure = LocalSTTRuntimeInstallCancelled("runtime local STT install cancelled")
        failure.secondary_diagnostics = exc.secondary_diagnostics
        raise failure from exc


async def _download_source_into_staging_async(
    *,
    source_name: str,
    staging_dir: Path,
    manifest: LocalSTTAssetManifest,
    cancel_event: threading.Event | None,
    progress: _DownloadProgress | None,
    huggingface_downloader: HuggingFaceDownloadPort | None,
    endpoint: str | None = None,
) -> InstalledLocalSTTManifest:
    if endpoint is not None or _uses_huggingface_xet(source_name=source_name, manifest=manifest):
        if huggingface_downloader is None:
            from puripuly_heart.core.local_asr.local_stt_huggingface_xet_adapter import (
                HuggingFaceXetDownloadAdapter,
            )

            huggingface_downloader = HuggingFaceXetDownloadAdapter()
        return await _download_huggingface_xet_source_into_staging(
            source_name=source_name,
            staging_dir=staging_dir,
            manifest=manifest,
            downloader=huggingface_downloader,
            cancel_event=cancel_event,
            progress=progress,
            endpoint=endpoint,
        )
    worker_cancel = cancel_event or threading.Event()
    return await _owned_io(
        lambda: _download_source_into_staging(
            source_name=source_name,
            staging_dir=staging_dir,
            manifest=manifest,
            cancel_event=worker_cancel,
            progress=progress,
        ),
        io_cancel_event=worker_cancel,
    )


def _promote_staging_install(
    *,
    staging_dir: Path,
    install_dir: Path,
    manifest: LocalSTTAssetManifest,
    cancel_event: threading.Event | None = None,
) -> tuple[ErrorDiagnostics, ...]:
    _raise_if_cancelled(cancel_event)
    backup_dir = install_dir.with_name(f"{install_dir.name}.backup")
    _owned_entries(staging_dir, manifest)
    if _plain_path(backup_dir) is not None:
        raise _ProtectedASRPath("Local ASR backup path is occupied")
    had_existing_install = _owned_entries(install_dir, manifest) is not None
    if had_existing_install:
        install_dir.rename(backup_dir)
    try:
        staging_dir.rename(install_dir)
    except OSError as primary:
        if had_existing_install:
            try:
                if _plain_path(install_dir) is not None:
                    raise _ProtectedASRPath("Local ASR model restoration path is occupied")
                _owned_entries(backup_dir, manifest, residue="deleting")
                backup_dir.rename(install_dir)
            except (OSError, _ProtectedASRPath) as restore:
                raise ExceptionGroup("Model promotion and restoration failed", [primary, restore])
        raise
    if had_existing_install:
        try:
            _discard_verified_backup(backup_dir, install_dir, manifest)
        except (OSError, _ProtectedASRPath) as cleanup:
            return (
                model_asset_failure_diagnostics(
                    cleanup,
                    operation="cleanup",
                    code="local_asr.cleanup_failed",
                    fields={"cleanup_complete": False},
                ),
            )
    return ()


async def ensure_local_stt_installed(
    *,
    model_id: str | None = None,
    preferred_source: str | None = None,
    locale: str | None = None,
    model_root: Path | None = None,
    manifest: LocalSTTAssetManifest | None = None,
    on_status: StatusCallback | None = None,
    cancel_event: threading.Event | None = None,
    huggingface_downloader: HuggingFaceDownloadPort | None = None,
) -> InstalledLocalSTTManifest:
    from .retired_cpu_assets import RETIRED_CPU_ASR_MODEL_IDS

    if model_id in RETIRED_CPU_ASR_MODEL_IDS or (
        manifest is not None and manifest.model_id in RETIRED_CPU_ASR_MODEL_IDS
    ):
        raise LocalSTTRuntimeInstallError(
            "Retired local ASR models cannot be installed", failure_code="retired_model"
        )
    resolved_root = (model_root or default_local_stt_model_root()).absolute()
    cancellation = cancel_event or threading.Event()
    _raise_if_cancelled(cancellation)
    lease = None
    primary_failure: BaseException | None = None

    def acquire_lease() -> None:
        nonlocal lease
        lease = _acquire_asr_lease(model_root=resolved_root, wait=True, cancel_event=cancellation)

    try:
        await _owned_io(acquire_lease, io_cancel_event=cancellation)
        if lease is None:
            raise LocalSTTRuntimeInstallError("local STT provisioning lease is unavailable")
        return await _ensure_local_stt_installed_with_lease(
            model_id=model_id,
            preferred_source=preferred_source,
            locale=locale,
            model_root=resolved_root,
            manifest=manifest,
            on_status=on_status,
            cancel_event=cancellation,
            huggingface_downloader=huggingface_downloader,
        )
    except BaseException as exc:
        primary_failure = exc
        if not isinstance(exc, (asyncio.CancelledError, LocalSTTRuntimeInstallCancelled)):
            exc.failure_diagnostics = model_asset_failure_diagnostics(
                exc,
                component="local_asr_provisioning",
                operation="models.install",
                code="local_asr_install_failed",
                fields={"model_id": manifest.model_id if manifest is not None else model_id},
            )
        raise
    finally:
        if lease is not None:
            try:
                await _owned_io(lease.close, io_cancel_event=cancellation)
            except BaseException as cleanup_failure:
                if isinstance(cleanup_failure, (Exception, BaseExceptionGroup)):
                    cleanup_failure.failure_diagnostics = model_asset_failure_diagnostics(
                        cleanup_failure, operation="cleanup", code="local_asr.cleanup_failed"
                    )
                if primary_failure is not None:
                    combined = BaseExceptionGroup(
                        "Local STT installation and lease cleanup failed",
                        (primary_failure, cleanup_failure),
                    )
                    combined.failure_diagnostics = model_asset_failure_diagnostics(
                        combined,
                        component="local_asr_provisioning",
                        operation="models.install",
                        code="local_asr_install_failed",
                    )
                    raise combined from primary_failure
                raise


async def _ensure_local_stt_installed_with_lease(
    *,
    model_id: str | None = None,
    preferred_source: str | None = None,
    locale: str | None = None,
    model_root: Path | None = None,
    manifest: LocalSTTAssetManifest | None = None,
    on_status: StatusCallback | None = None,
    cancel_event: threading.Event | None = None,
    huggingface_downloader: HuggingFaceDownloadPort | None = None,
) -> InstalledLocalSTTManifest:
    from .local_stt_transfer_scratch import cleanup_transfer_scratch

    if manifest is not None and model_id is not None and manifest.model_id != model_id:
        raise LocalSTTRuntimeInstallError(
            "runtime local STT model_id does not match the supplied manifest"
        )
    resolved_manifest = manifest or load_local_stt_asset_manifest(model_id or GRANITE_MODEL_ID)
    resolved_root = model_root or default_local_stt_model_root()
    install_dir = _model_install_dir(resolved_root, resolved_manifest)
    total_bytes = sum(asset.size_bytes or 0 for asset in resolved_manifest.files)

    _raise_if_cancelled(cancel_event)
    await _owned_io(
        _verify_repair_target,
        install_dir=install_dir,
        manifest=resolved_manifest,
        io_cancel_event=cancel_event or threading.Event(),
    )
    state = inspect_local_stt_install_state(install_dir, manifest=resolved_manifest)
    if state.status == "ready" and state.installed_manifest is not None:
        try:
            return await _owned_io(
                validate_local_stt_install,
                model_dir=install_dir,
                manifest=resolved_manifest,
                io_cancel_event=cancel_event or threading.Event(),
            )
        except LocalSTTAssetError:
            # Cheap runtime inspection is allowed to say "ready" without checksums.
            # Repair/download should only skip when the full install contract passes.
            pass

    _raise_if_cancelled(cancel_event)
    _, busy = await _owned_io(
        cleanup_transfer_scratch,
        root=resolved_root,
        models={install_dir.name},
        io_cancel_event=cancel_event or threading.Event(),
    )
    _raise_if_cancelled(cancel_event)
    if busy:
        raise LocalSTTRuntimeInstallError(
            "An earlier worker is still transferring this model", failure_code="task_busy"
        )
    if total_bytes and shutil.disk_usage(resolved_root).free < total_bytes + 64 * 1024**2:
        raise LocalSTTRuntimeInstallError("Insufficient staging space", failure_code="disk_full")
    failures: list[ErrorDiagnostics] = []
    first_error: Exception | None = None
    last_progress_percent: int | None = None
    last_error: Exception | None = None

    for source_attempt, (source_name, endpoint, source_label) in enumerate(
        _source_plans(
            resolved_manifest,
            preferred_source=preferred_source,
            locale=locale,
        ),
        start=1,
    ):
        _raise_if_cancelled(cancel_event, secondary_diagnostics=tuple(failures))
        _emit_source_log(
            f"[ModelDownload] source_attempt model={resolved_manifest.model_id} "
            f"source={source_label}",
            level=logging.INFO,
        )
        staging_dir = resolved_root / f"{resolved_manifest.install_dirname}.staging-{uuid4().hex}"
        staging_dir.mkdir()
        progress = _DownloadProgress(total_bytes)
        download_task: asyncio.Task[InstalledLocalSTTManifest] | None = None
        try:
            current_percent = 0 if last_progress_percent is None else last_progress_percent
            if current_percent != last_progress_percent:
                last_progress_percent = current_percent
                await _emit_status(on_status, "downloading", percent=current_percent)

            download_task = asyncio.create_task(
                _download_source_into_staging_async(
                    source_name=source_name,
                    staging_dir=staging_dir,
                    manifest=resolved_manifest,
                    cancel_event=cancel_event,
                    progress=progress,
                    huggingface_downloader=huggingface_downloader,
                    endpoint=endpoint,
                )
            )
            last_report = 0.0
            while not download_task.done():
                _raise_if_cancelled(cancel_event)
                current_percent = max(last_progress_percent or 0, progress.percent())
                if (
                    current_percent != last_progress_percent
                    or time.monotonic() - last_report >= 0.25
                ):
                    last_report = time.monotonic()
                    last_progress_percent = current_percent
                    await _emit_status(
                        on_status,
                        "downloading",
                        percent=current_percent,
                        downloaded_bytes=progress.bytes(),
                        total_bytes=total_bytes,
                    )
                await asyncio.sleep(0.05)

            installed = await download_task
            current_percent = max(last_progress_percent or 0, progress.percent())
            if current_percent != last_progress_percent:
                last_progress_percent = current_percent
                await _emit_status(on_status, "downloading", percent=current_percent)
            promotion_diagnostics = await _owned_io(
                _promote_staging_install,
                staging_dir=staging_dir,
                install_dir=install_dir,
                manifest=resolved_manifest,
                cancel_event=cancel_event,
                io_cancel_event=cancel_event or threading.Event(),
            )
            _emit_source_log(
                f"[ModelDownload] source_completed model={resolved_manifest.model_id} "
                f"source={source_label}",
                level=logging.INFO,
            )
            await _emit_status(on_status, "ready", percent=None)
            if failures or promotion_diagnostics:
                installed = replace(
                    installed,
                    recovery_diagnostics=tuple(failures) + installed.recovery_diagnostics,
                    secondary_diagnostics=promotion_diagnostics or (),
                )
            return installed
        except (
            asyncio.CancelledError,
            LocalSTTRuntimeInstallCancelled,
            _StatusCallbackError,
        ) as exc:
            exc.secondary_diagnostics = tuple(failures) + getattr(exc, "secondary_diagnostics", ())
            await _cleanup_failed_download(
                download_task,
                staging_dir=staging_dir,
                manifest=resolved_manifest,
                cancel_event=cancel_event,
                primary_failure=exc,
            )
            raise
        except Exception as exc:
            diagnostics = model_asset_failure_diagnostics(
                exc,
                component="local_asr_provisioning",
                operation="download",
                code="local_asr.download_failed",
            )
            diagnostics = sanitize_diagnostics(
                replace(
                    diagnostics,
                    fields={
                        **diagnostics.fields,
                        "model_id": resolved_manifest.model_id,
                        "source_kind": (
                            "huggingface_mirror" if source_label == "hf_mirror" else source_label
                        ),
                        "source_attempt": source_attempt,
                    },
                )
            )
            exc.failure_diagnostics = diagnostics
            failures.append(diagnostics)
            await _cleanup_failed_download(
                download_task,
                staging_dir=staging_dir,
                manifest=resolved_manifest,
                cancel_event=cancel_event,
                primary_failure=exc,
            )
            if first_error is None:
                first_error = exc
            last_error = exc
            _emit_source_log(
                f"[ModelDownload] source_failed model={resolved_manifest.model_id} "
                f"source={source_label} cause={type(exc).__name__}",
                level=logging.WARNING,
            )
        except BaseException as exc:
            await _cleanup_failed_download(
                download_task,
                staging_dir=staging_dir,
                manifest=resolved_manifest,
                cancel_event=cancel_event,
                primary_failure=exc,
            )
            raise

    code = model_asset_failure_code(last_error) if last_error is not None else "unknown"
    diagnostics = sanitize_diagnostics(
        ErrorDiagnostics(
            component="local_asr_provisioning",
            operation="models.install",
            code="local_asr_install_failed",
            category="lifecycle",
            visibility="diagnostic_only",
            content_policy="metadata_only",
            status_code=None,
            retry_after_ms=None,
            fields={"model_id": resolved_manifest.model_id, "asset_failure_code": code},
            causes=tuple(failures),
        )
    )
    try:
        await _emit_status(on_status, "download_failed", percent=None)
    except BaseException as callback:
        if isinstance(callback, (Exception, BaseExceptionGroup)):
            callback.failure_diagnostics = sanitize_diagnostics(
                replace(
                    diagnostics,
                    fields={
                        **diagnostics.fields,
                        "asset_failure_code": model_asset_failure_code(callback),
                    },
                    causes=diagnostics.causes
                    + (model_asset_failure_diagnostics(callback, operation="models.install"),),
                )
            )
        else:
            callback.secondary_diagnostics = tuple(failures)
        raise
    raise LocalSTTRuntimeInstallError(
        "checksum mismatch" if code == "checksum_failed" else "Model installation failed",
        failure_code=code,
        failure_diagnostics=diagnostics,
    ) from first_error
