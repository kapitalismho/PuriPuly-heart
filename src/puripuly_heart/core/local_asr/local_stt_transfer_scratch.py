from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, AbstractSet
from uuid import uuid4

from .local_stt_runtime_installer import (
    LocalSTTProvisioningLease,
    _plain_path,
    _plain_stat,
    _ProtectedASRPath,
)

_PREFIX = ".hf-xet-transfer-"
_NAME = re.compile(r"\.hf-xet-transfer-[0-9a-f]{32}")
_STAGE = re.compile(r"([a-zA-Z0-9_-][a-zA-Z0-9_.-]*)\.staging-[0-9a-f]{32}")
_LEASE_SUFFIX = ".lease"
_CACHE_ROOTS = ("payload/.cache/huggingface", "payload/.cache/xet")
_DIRECTORY_NAMES = (".", "payload", "payload/.cache", *_CACHE_ROOTS)
_MAX_RECEIPT_BYTES = 8192


def transfer_model(stage: Path) -> str | None:
    match = _STAGE.fullmatch(stage.name)
    return match[1] if match is not None else None


def _identity(info: os.stat_result) -> tuple[int, int]:
    if not stat.S_ISDIR(info.st_mode) or info.st_ino == 0:
        raise _ProtectedASRPath("Xet scratch does not have a verifiable directory identity")
    return info.st_dev, info.st_ino


@dataclass(frozen=True, slots=True)
class TransferScratch:
    directory: Path
    stage: str
    remote: Path
    identities: dict[str, tuple[int, int]]

    @property
    def lease(self) -> Path:
        return self.directory.with_name(self.directory.name + _LEASE_SUFFIX)

    @property
    def payload(self) -> Path:
        return self.directory / "payload"

    @classmethod
    def allocate(cls, stage: Path, remote: Path) -> TransferScratch:
        directory = stage.parent / (_PREFIX + uuid4().hex)
        identities = {}
        for name in _DIRECTORY_NAMES:
            folder = directory / name
            folder.mkdir()
            identities[name] = _identity(folder.lstat())
        scratch = cls(directory, stage.name, remote, identities)
        data = {
            "version": 1,
            "transfer": directory.name,
            "stage": stage.name,
            "remote": remote.as_posix(),
            "directories": identities,
        }
        with scratch.lease.open("xb") as stream:
            stream.write(b"\0" + json.dumps(data).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        return scratch

    @classmethod
    def from_receipt(cls, lease: Path, raw: bytes) -> TransferScratch:
        name = lease.name.removesuffix(_LEASE_SUFFIX)
        if not _NAME.fullmatch(name):
            raise ValueError("Invalid Xet transfer name")
        try:
            data = json.loads(raw)
        except RecursionError as exc:
            raise ValueError("Invalid Xet transfer receipt") from exc
        if not isinstance(data, dict) or data.get("version") != 1 or data.get("transfer") != name:
            raise ValueError("Invalid Xet transfer receipt")
        stage, remote, identities = (data.get(key) for key in ("stage", "remote", "directories"))
        if not isinstance(stage, str) or Path(stage).name != stage or not isinstance(remote, str):
            raise ValueError("Invalid Xet transfer paths")
        relative = Path(remote)
        if relative.anchor or ".." in relative.parts or not relative.parts:
            raise ValueError("Invalid Xet payload path")
        if not isinstance(identities, dict) or set(identities) != set(_DIRECTORY_NAMES):
            raise ValueError("Invalid Xet transfer identities")
        for pair in identities.values():
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(value) is not int for value in pair)
                or pair[1] == 0
            ):
                raise ValueError("Invalid Xet directory identity")
        return cls(
            lease.with_name(name),
            stage,
            relative,
            {key: tuple(pair) for key, pair in identities.items()},
        )

    def _check_directory(self, relative: str, *, required: bool) -> bool:
        info = _plain_path(self.directory / relative)
        if info is None and not required:
            return False
        if info is None or _identity(info) != self.identities[relative]:
            raise _ProtectedASRPath("Xet scratch directory identity changed")
        return True

    def discard(self) -> None:
        info = _plain_path(self.lease)
        if info is None or not stat.S_ISREG(info.st_mode):
            raise _ProtectedASRPath("Xet transfer work lease is not an ordinary file")
        with self.lease.open("r+b") as stream:
            if not LocalSTTProvisioningLease._try_lock(stream):
                raise _ProtectedASRPath("Xet transfer worker is still active")
            self._remove_locked(stream)
        self.lease.unlink(missing_ok=True)

    def _remove_locked(self, stream: IO[bytes]) -> bool:
        if not self._check_directory(".", required=False):
            stream.seek(0)
            if stream.read(1) != b"\1":
                raise _ProtectedASRPath(
                    "Xet transfer directory has never been verified for cleanup"
                )
            return False
        for name in _DIRECTORY_NAMES[1:]:
            self._check_directory(name, required=False)
        asset = Path("payload") / self.remote
        allowed_dirs = {*asset.parents, *(Path(name) for name in _DIRECTORY_NAMES)}
        assets = {
            Path("request.json"),
            Path("events.jsonl"),
            asset,
            asset.with_name(asset.name + ".partial"),
        }
        files: list[Path] = []
        dirs: list[Path] = []

        managed_caches = {Path(name) for name in _CACHE_ROOTS}

        pending = [(self.directory, False)]
        while pending:
            folder, cache = pending.pop()
            for entry in folder.iterdir():
                info = _plain_stat(entry)
                if info is None:
                    continue
                relative = entry.relative_to(self.directory)
                if stat.S_ISDIR(info.st_mode) and (cache or relative in allowed_dirs):
                    pending.append((entry, cache or relative in managed_caches))
                    dirs.append(entry)
                elif stat.S_ISREG(info.st_mode) and (cache or relative in assets):
                    files.append(entry)
                else:
                    raise _ProtectedASRPath("Xet scratch contains an unrecognized entry")

        stream.seek(0)
        stream.write(b"\1")
        stream.flush()
        os.fsync(stream.fileno())
        for file in files:
            if _plain_path(file) is not None:
                file.unlink()
        for directory in reversed(dirs):
            if _plain_path(directory) is not None:
                directory.rmdir()
        self.directory.rmdir()
        return True


@contextmanager
def hold_transfer_worker(request_path: Path, event_path: Path) -> Iterator[TransferScratch | None]:
    directory = request_path.parent
    if not _NAME.fullmatch(directory.name):
        yield None
        return
    lease = directory.with_name(directory.name + _LEASE_SUFFIX)
    info = _plain_path(lease)
    if info is None or not stat.S_ISREG(info.st_mode) or request_path.name != "request.json":
        raise _ProtectedASRPath("Xet transfer has no valid work lease")
    for path in (request_path, event_path):
        path_info = _plain_path(path)
        if path_info is None or not stat.S_ISREG(path_info.st_mode):
            raise _ProtectedASRPath("Xet transfer IPC is not an ordinary file")
    if event_path != directory / "events.jsonl":
        raise _ProtectedASRPath("Xet transfer event path does not match the work lease")
    with lease.open("r+b") as stream:
        if not LocalSTTProvisioningLease._try_lock(stream):
            raise _ProtectedASRPath("Xet transfer lease is busy")
        stream.seek(0)
        if stream.read(1) != b"\0":
            raise _ProtectedASRPath("Xet transfer has already been abandoned")
        scratch = TransferScratch.from_receipt(lease, stream.read(_MAX_RECEIPT_BYTES))
        for name in _DIRECTORY_NAMES:
            scratch._check_directory(name, required=True)
        yield scratch


def cleanup_transfer_scratch(root: Path, models: AbstractSet[str]) -> tuple[list[Path], bool]:
    removed = []
    busy = False
    _plain_path(root)
    for lease in root.glob(_PREFIX + "*" + _LEASE_SUFFIX):
        try:
            info = _plain_path(lease)
            if info is None or not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_RECEIPT_BYTES:
                continue
            with lease.open("r+b") as stream:
                stream.seek(1)
                scratch = TransferScratch.from_receipt(lease, stream.read(_MAX_RECEIPT_BYTES))
                if transfer_model(Path(scratch.stage)) not in models:
                    continue
                if not LocalSTTProvisioningLease._try_lock(stream):
                    busy = True
                    continue
                if scratch._remove_locked(stream):
                    removed.append(scratch.directory)
            lease.unlink(missing_ok=True)
        except OSError, ValueError, _ProtectedASRPath:
            continue
    return removed, busy
