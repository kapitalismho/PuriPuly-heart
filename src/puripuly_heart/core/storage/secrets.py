from __future__ import annotations

import base64
import errno
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from puripuly_heart.core.diagnostics import exception_diagnostics
from puripuly_heart.core.storage._windows_credential_lock import windows_credential_lock

_GEMINI_API_KEY = "gemini_api_key"
_GEMINI_LEGACY_KEYS = ("gemini_transcribe_api_key", "google_api_key")
_OBSERVATION_LIFETIME_S = 30.0

_epoch = object()


@contextmanager
def _writing() -> Iterator[None]:
    global _epoch
    try:
        yield
    finally:
        _epoch = object()


@dataclass(slots=True)
class SecretObservation[T]:
    clock: Callable[[], float] = time.monotonic
    _seen: tuple[object, object, float, T] | None = field(init=False, default=None, repr=False)

    def read(self, source: object, observe: Callable[[], T]) -> T:
        epoch, seen = _epoch, self._seen
        if seen is not None and seen[0] is epoch and seen[1] == source and self.clock() < seen[2]:
            return seen[3]
        value = observe()
        self._seen = (epoch, source, self.clock() + _OBSERVATION_LIFETIME_S, value)
        return value


class SecretReader(Protocol):
    def get(self, key: str) -> str | None: ...


class SecretStore(SecretReader, Protocol):
    def set(self, key: str, value: str) -> None: ...
    def delete(self, key: str) -> None: ...


@dataclass(slots=True)
class InMemorySecretStore:
    _items: dict[str, str]

    def __init__(self) -> None:
        self._items = {}

    def get(self, key: str) -> str | None:
        return self._items.get(key)

    def set(self, key: str, value: str) -> None:
        with _writing():
            self._items[key] = value

    def delete(self, key: str) -> None:
        with _writing():
            self._items.pop(key, None)


@dataclass(slots=True)
class KeyringSecretStore:
    service_name: str = "puripuly-heart"

    def _keyring(self):
        import keyring  # type: ignore

        return keyring

    def _vault_access(self) -> AbstractContextManager[None]:
        if os.name == "nt":
            return windows_credential_lock(self.service_name, operation_group="vault")
        return nullcontext()

    def get(self, key: str) -> str | None:
        with self._vault_access():
            return self._keyring().get_password(self.service_name, key)

    def set(self, key: str, value: str) -> None:
        with _writing(), self._vault_access():
            self._keyring().set_password(self.service_name, key, value)

    def delete(self, key: str) -> None:
        with _writing(), self._vault_access():
            keyring = self._keyring()
            try:
                keyring.delete_password(self.service_name, key)
            except Exception as exc:
                errors = getattr(keyring, "errors", None)
                password_delete_error = getattr(errors, "PasswordDeleteError", None)
                if password_delete_error is not None and isinstance(exc, password_delete_error):
                    if keyring.get_password(self.service_name, key) is None:
                        return
                raise

    def _migrate_gemini_api_key(self) -> None:
        with self._vault_access():
            values = {key: self.get(key) for key in (_GEMINI_API_KEY, *_GEMINI_LEGACY_KEYS)}
            selected = values[_GEMINI_API_KEY] or values["gemini_transcribe_api_key"]
            if selected:
                if not values[_GEMINI_API_KEY]:
                    self.set(_GEMINI_API_KEY, selected)
                if self.get(_GEMINI_API_KEY) != selected:
                    raise ValueError("secret migration canonical write not retained")
            for key in _GEMINI_LEGACY_KEYS:
                if values[key] is not None and self.get(key) == values[key]:
                    self.delete(key)


def mask_secret(value: str, *, unmasked_prefix: int = 3) -> str:
    if not value:
        return value
    if len(value) <= unmasked_prefix:
        return "*" * len(value)
    return value[:unmasked_prefix] + "****"


@dataclass(slots=True)
class EncryptedFileSecretStore:
    path: Path
    _fernet: Fernet
    _salt_b64: str

    def __init__(self, path: Path, *, passphrase: str) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with _secret_file_lock(path):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                salt_b64 = base64.b64encode(os.urandom(16)).decode("ascii")
                raw = {"version": 1, "salt": salt_b64, "items": {}}
                _atomic_write_json(path, raw)
            self._salt_b64 = raw["salt"]
            salt = base64.b64decode(self._salt_b64)
            self._fernet = Fernet(_derive_key(passphrase=passphrase, salt=salt))

    def get(self, key: str) -> str | None:
        with _secret_file_lock(self.path):
            token = self._read()["items"].get(key)
            if token is None:
                return None
            return self._decrypt(token)

    @staticmethod
    def snapshot_reader(path: Path, *, passphrase: str) -> Callable[[str], str | None]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return lambda _key: None
        items = raw["items"]
        if not isinstance(items, dict):
            raise ValueError("invalid secrets file")
        salt = base64.b64decode(raw["salt"], validate=True)
        fernet = Fernet(_derive_key(passphrase=passphrase, salt=salt))

        def read(key: str) -> str | None:
            token = items.get(key)
            return None if token is None else _decrypt_secret(fernet, token)

        return read

    def set(self, key: str, value: str) -> None:
        token = self._fernet.encrypt(value.encode("utf-8")).decode("ascii")
        with _writing(), _secret_file_lock(self.path):
            raw = self._read()
            raw["items"][key] = token
            _atomic_write_json(self.path, raw)

    def delete(self, key: str) -> None:
        with _writing(), _secret_file_lock(self.path):
            raw = self._read()
            if key in raw["items"]:
                del raw["items"][key]
                _atomic_write_json(self.path, raw)

    def _migrate_gemini_api_key(self) -> None:
        with _secret_file_lock(self.path):
            raw = self._read()
            values = {}
            for key in (_GEMINI_API_KEY, *_GEMINI_LEGACY_KEYS):
                token = raw["items"].get(key)
                values[key] = self._decrypt(token) if token is not None else None
            selected = values[_GEMINI_API_KEY] or values["gemini_transcribe_api_key"]
            if selected and not values[_GEMINI_API_KEY]:
                raw["items"][_GEMINI_API_KEY] = self._fernet.encrypt(
                    selected.encode("utf-8")
                ).decode("ascii")
                _atomic_write_json(self.path, raw)
            obsolete = [key for key in _GEMINI_LEGACY_KEYS if key in raw["items"]]
            if obsolete:
                for key in obsolete:
                    del raw["items"][key]
                _atomic_write_json(self.path, raw)

    def _decrypt(self, token: str) -> str:
        return _decrypt_secret(self._fernet, token)

    def _read(self) -> dict[str, Any]:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if raw["salt"] != self._salt_b64:
            raise ValueError("secrets file salt changed")
        return raw


def _decrypt_secret(fernet: Fernet, token: str) -> str:
    try:
        plaintext = fernet.decrypt(token.encode("ascii"))
    except InvalidToken as exc:
        raise ValueError("invalid passphrase or corrupted secrets file") from exc
    return plaintext.decode("utf-8")


@contextmanager
def _secret_file_lock(path: Path) -> Iterator[None]:
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    time.sleep(0.05)
            try:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@lru_cache(maxsize=4)
def _derive_key(*, passphrase: str, salt: bytes) -> bytes:
    kdf = Scrypt(salt=salt, length=32, n=2**14, r=8, p=1)
    key_bytes = kdf.derive(passphrase.encode("utf-8"))
    return base64.urlsafe_b64encode(key_bytes)


def _atomic_write_json(path: Path, data: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    failure: Exception | None = None
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    except Exception as exc:
        failure = exc
        raise
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception as cleanup_exc:
            cleanup = exception_diagnostics(
                cleanup_exc,
                component="secret_store",
                operation="temporary_cleanup",
                code="secret_cleanup_failed",
                category="transaction",
                fields={"secret_write_succeeded": failure is None, "cleanup_confirmed": False},
            )
            if failure is None:
                cleanup_exc.diagnostics = cleanup
                raise
            primary = exception_diagnostics(
                failure,
                component="secret_store",
                operation="set_secret",
                code="secret_write_failed",
                category="transaction",
                fields={"secret_write_succeeded": False},
            )
            failure.diagnostics = replace(primary, causes=(*primary.causes, cleanup))
