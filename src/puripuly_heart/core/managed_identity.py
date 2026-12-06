from __future__ import annotations

import base64
import hashlib
import math
import os
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from datetime import datetime

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA44PrivateKey

from puripuly_heart.app.ports.managed_identity_state import ManagedIdentityStatePort
from puripuly_heart.config.paths import user_config_dir
from puripuly_heart.core.openrouter.openrouter_credentials import (
    OPENROUTER_MANAGED_API_KEY_SECRET,
    OPENROUTER_MANAGED_USER_ID_SECRET,
    OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
)
from puripuly_heart.core.storage._windows_credential_lock import windows_credential_lock
from puripuly_heart.core.storage.secrets import (
    EncryptedFileSecretStore,
    KeyringSecretStore,
    SecretStore,
    _secret_file_lock,
)

MANAGED_DEVICE_PRIVATE_KEY_SECRET = "managed_device_private_key"
MANAGED_DEVICE_PUBLIC_KEY_SECRET = "managed_device_public_key"
MANAGED_IDENTITY_BINDING_SECRET = "managed_identity_binding"
MANAGED_IDENTITY_ACTIVE_SEED_SECRET = "managed_identity_ml_dsa_44_active"
MANAGED_IDENTITY_STAGED_SEED_SECRET = "managed_identity_ml_dsa_44_stage"
MANAGED_IDENTITY_ROTATION_INTENT_SECRET = "managed_identity_rotation_intent"
_ROTATION_LEGACY_SECRET = "managed_identity_rotation_legacy"
_ROTATION_COMMITTED_SECRET = "managed_identity_rotation_committed"
_ROTATION_PRIMARY_SECRET = "managed_identity_rotation_primary"
DISCORD_OPENROUTER_ISSUE_METHOD = "POST"
DISCORD_OPENROUTER_ISSUE_PATH = "/v1/providers/openrouter/discord/issue"
INSTALLATION_ROTATION_PATH = "/v1/installation/rotate"

_ED25519 = "ed25519"
_ML_DSA_44 = "ml-dsa-44"
_ML_DSA_44_TAG = f"{_ML_DSA_44}:"
_SEED_RECORD_VERSION = "pph-id:2"
_LEGACY_DEVICE_SECRETS = (
    MANAGED_DEVICE_PRIVATE_KEY_SECRET,
    MANAGED_DEVICE_PUBLIC_KEY_SECRET,
    MANAGED_IDENTITY_BINDING_SECRET,
)
_EXISTING_IDENTITY_SECRETS = (
    *_LEGACY_DEVICE_SECRETS,
    OPENROUTER_MANAGED_API_KEY_SECRET,
    OPENROUTER_MANAGED_USER_ID_SECRET,
    OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
    "openrouter_managed_qq_api_key",
)

_identity_lock = threading.Lock()


def encode_base64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def decode_base64url(value: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("base64url value must be a non-empty string")
    padding = "=" * (-len(value) % 4)
    try:
        return base64.urlsafe_b64decode(value + padding)
    except Exception as exc:  # pragma: no cover - base64 errors vary by runtime
        raise ValueError("invalid base64url value") from exc


@dataclass(frozen=True, slots=True)
class ManagedIdentityBundle:
    installation_id: str
    device_public_key: str
    _private_key: Ed25519PrivateKey | MLDSA44PrivateKey = field(repr=False, compare=False)
    _rotation_only: bool = field(default=False, repr=False, compare=False)

    @property
    def signature_alg(self) -> str:
        return _ML_DSA_44 if isinstance(self._private_key, MLDSA44PrivateKey) else _ED25519

    def _sign(self, payload: bytes, *, method: str, path: str) -> str:
        if self._rotation_only:
            raise _RecoveryRequired()
        if isinstance(self._private_key, MLDSA44PrivateKey):
            payload = (
                _canonical_payload("puripuly-heart:installation-proof:v2", _ML_DSA_44, method, path)
                + b"\n"
                + payload
            )
        return _sign_payload(self._private_key, payload)

    def sign_puri_token_request(
        self, *, app_version: str, signed_at: str, nonce: str
    ) -> dict[str, str]:
        payload = _canonical_payload(
            "puripuly-heart:puri-token:v1",
            "POST",
            "/v1/puri/token",
            "puripuly-agent-relay",
            self.installation_id,
            self.device_public_key,
            app_version,
            signed_at,
            nonce,
        )
        return {
            "installation_id": self.installation_id,
            "device_public_key": self.device_public_key,
            "app_version": app_version,
            "signed_at": signed_at,
            "nonce": nonce,
            "signature_alg": self.signature_alg,
            "signature": self._sign(payload, method="POST", path="/v1/puri/token"),
        }

    def sign_verify_request(
        self,
        *,
        challenge: str,
        challenge_expires_at: str,
        hardware_hash: str,
        app_version: str,
        signed_at: str,
    ) -> dict[str, str]:
        payload = canonical_verify_payload(
            installation_id=self.installation_id,
            device_public_key=self.device_public_key,
            challenge=challenge,
            challenge_expires_at=challenge_expires_at,
            hardware_hash=hardware_hash,
            app_version=app_version,
            signed_at=signed_at,
        )
        return {
            "installation_id": self.installation_id,
            "device_public_key": self.device_public_key,
            "challenge": challenge,
            "challenge_expires_at": challenge_expires_at,
            "hardware_hash": hardware_hash,
            "app_version": app_version,
            "signed_at": signed_at,
            "signature": self._sign(payload, method="POST", path="/v1/trial/challenge/verify"),
        }

    def sign_status_request(self, *, timestamp: str) -> dict[str, str]:
        payload = canonical_status_payload(
            installation_id=self.installation_id,
            timestamp=timestamp,
        )
        return {
            "installation_id": self.installation_id,
            "timestamp": timestamp,
            "signature": self._sign(payload, method="GET", path="/v1/trial/status"),
        }

    def sign_issue_request(
        self,
        *,
        release_token: str,
        hardware_hash: str,
        reason: str,
        budget_usd: int | float,
        model: str,
        signed_at: str,
    ) -> dict[str, str | int | float]:
        payload = canonical_issue_payload(
            installation_id=self.installation_id,
            device_public_key=self.device_public_key,
            release_token=release_token,
            hardware_hash=hardware_hash,
            reason=reason,
            budget_usd=budget_usd,
            model=model,
            signed_at=signed_at,
        )
        return {
            "installation_id": self.installation_id,
            "device_public_key": self.device_public_key,
            "release_token": release_token,
            "hardware_hash": hardware_hash,
            "reason": reason,
            "budget_usd": budget_usd,
            "model": model,
            "signed_at": signed_at,
            "signature": self._sign(payload, method="POST", path="/v1/providers/openrouter/issue"),
        }

    def sign_discord_issue_request(
        self,
        *,
        code: str,
        state: str,
        redirect_uri: str,
        hardware_hash: str,
        hardware_hash_salt_version: int,
        app_version: str,
        reason: str,
        budget_usd: int | float,
        model: str,
        issue_nonce: str,
        signed_at: str,
    ) -> dict[str, str | int | float]:
        payload = canonical_discord_issue_payload(
            installation_id=self.installation_id,
            device_public_key=self.device_public_key,
            state=state,
            code=code,
            redirect_uri=redirect_uri,
            hardware_hash=hardware_hash,
            hardware_hash_salt_version=hardware_hash_salt_version,
            app_version=app_version,
            reason=reason,
            budget_usd=budget_usd,
            model=model,
            issue_nonce=issue_nonce,
            signed_at=signed_at,
        )
        return {
            "code": code,
            "state": state,
            "installation_id": self.installation_id,
            "device_public_key": self.device_public_key,
            "redirect_uri": redirect_uri,
            "hardware_hash": hardware_hash,
            "hardware_hash_salt_version": hardware_hash_salt_version,
            "app_version": app_version,
            "reason": reason,
            "budget_usd": budget_usd,
            "model": model,
            "issue_nonce": issue_nonce,
            "signed_at": signed_at,
            "signature_alg": self.signature_alg,
            "signature": self._sign(
                payload, method=DISCORD_OPENROUTER_ISSUE_METHOD, path=DISCORD_OPENROUTER_ISSUE_PATH
            ),
        }


def build_managed_identity_rotation_request(
    legacy: ManagedIdentityBundle,
    replacement: ManagedIdentityBundle,
    *,
    nonce: str,
    signed_at: str,
) -> dict[str, str]:
    _require_rotation_pair(legacy, replacement)
    _decode_canonical_32(nonce)
    if len(signed_at) != 24 or not signed_at.endswith("Z"):
        raise ValueError("rotation timestamp must be UTC milliseconds")
    parsed = datetime.fromisoformat(signed_at)
    if parsed.isoformat(timespec="milliseconds") != f"{signed_at[:-1]}+00:00":
        raise ValueError("rotation timestamp must be UTC milliseconds")

    installation_id = legacy.installation_id
    old_public_key = legacy.device_public_key
    new_public_key = replacement.device_public_key
    operation_id = _rotation_operation_id(installation_id, old_public_key, new_public_key)
    payload = _canonical_payload(
        "puripuly-heart:installation-rotate:v1",
        "POST",
        INSTALLATION_ROTATION_PATH,
        installation_id,
        _ED25519,
        old_public_key,
        _ML_DSA_44,
        new_public_key,
        operation_id,
        nonce,
        signed_at,
    )
    return {
        "installation_id": installation_id,
        "old_public_key": old_public_key,
        "new_public_key": new_public_key,
        "operation_id": operation_id,
        "nonce": nonce,
        "signed_at": signed_at,
        "old_signature": _sign_payload(legacy._private_key, payload),
        "new_signature": _sign_payload(replacement._private_key, payload),
    }


def canonical_verify_payload(
    *,
    installation_id: str,
    device_public_key: str,
    challenge: str,
    challenge_expires_at: str,
    hardware_hash: str,
    app_version: str,
    signed_at: str,
) -> bytes:
    return _canonical_payload(
        installation_id,
        device_public_key,
        challenge,
        challenge_expires_at,
        hardware_hash,
        app_version,
        signed_at,
    )


def canonical_status_payload(*, installation_id: str, timestamp: str) -> bytes:
    return _canonical_payload(installation_id, timestamp)


def canonical_issue_payload(
    *,
    installation_id: str,
    device_public_key: str,
    release_token: str,
    hardware_hash: str,
    reason: str,
    budget_usd: int | float,
    model: str,
    signed_at: str,
) -> bytes:
    return _canonical_payload(
        installation_id,
        device_public_key,
        release_token,
        hardware_hash,
        reason,
        _canonical_number_string(budget_usd),
        model,
        signed_at,
    )


def canonical_discord_issue_payload(
    *,
    installation_id: str,
    device_public_key: str,
    state: str,
    code: str,
    redirect_uri: str,
    hardware_hash: str,
    hardware_hash_salt_version: int,
    app_version: str,
    reason: str,
    budget_usd: int | float,
    model: str,
    issue_nonce: str,
    signed_at: str,
) -> bytes:
    code_hash = encode_base64url(hashlib.sha256(code.encode("utf-8")).digest())
    return _canonical_payload(
        DISCORD_OPENROUTER_ISSUE_METHOD,
        DISCORD_OPENROUTER_ISSUE_PATH,
        installation_id,
        device_public_key,
        state,
        code_hash,
        redirect_uri,
        hardware_hash,
        str(hardware_hash_salt_version),
        app_version,
        reason,
        _canonical_number_string(budget_usd),
        model,
        issue_nonce,
        signed_at,
    )


def ensure_managed_identity_bundle(
    state: ManagedIdentityStatePort,
    secret_store: SecretStore,
    *,
    broker_installation_id: str | None = None,
    broker_device_public_key: str | None = None,
    require_empty_installation_id: bool = False,
) -> ManagedIdentityBundle:
    """Load local authority, or provision only when no existing identity is evidenced.

    Resolve Broker-specific rotation before sending ordinary proofs. The historical
    strict-empty option is now enforced for every new installation.
    """
    with _identity_transaction(secret_store):
        local, _, _ = _read_identity(state, secret_store)
        if local is None:
            if broker_installation_id is not None or broker_device_public_key is not None:
                raise _RecoveryRequired()
            return _provision_identity(state, secret_store)
        bundle = local.bundle
        if not _bundle_matches_broker(
            bundle,
            broker_installation_id=broker_installation_id,
            broker_device_public_key=broker_device_public_key,
        ):
            raise _RecoveryRequired()
        _persist_installation_id(state, bundle.installation_id)
        if local.retired_public_key:
            _resume_retirement(secret_store, local)
        return bundle


def load_existing_managed_identity_bundle(
    state: ManagedIdentityStatePort,
    secret_store: SecretStore,
) -> ManagedIdentityBundle | None:
    """Load a valid persisted managed identity bundle without creating or repairing it."""

    with _identity_transaction(secret_store):
        try:
            local, _, _ = _read_identity(state, secret_store)
        except _RecoveryRequired:
            return None
        return local.bundle if local is not None else None


def regenerate_managed_identity_bundle(
    state: ManagedIdentityStatePort,
    secret_store: SecretStore,
) -> ManagedIdentityBundle:
    """Provision an empty identity; existing installation authority cannot be reset."""
    with _identity_transaction(secret_store):
        local, _, _ = _read_identity(state, secret_store)
        if local is not None:
            raise _RecoveryRequired()
        return _provision_identity(state, secret_store)


def prepare_managed_identity_rotation(
    state: ManagedIdentityStatePort,
    secret_store: SecretStore,
    legacy: ManagedIdentityBundle,
) -> ManagedIdentityBundle:
    """Return the verified replacement for this legacy identity without activating it."""
    with _identity_transaction(secret_store):
        local, staged, marker = _read_identity(state, secret_store)
        if (
            local is None
            or local.bundle != legacy
            or legacy.signature_alg != _ED25519
            or state.installation_id != legacy.installation_id
        ):
            raise _RecoveryRequired()
        return _prepare_rotation(secret_store, legacy, staged, marker)


def prepare_managed_identity_rotation_for_broker(
    state: ManagedIdentityStatePort,
    secret_store: SecretStore,
    current: ManagedIdentityBundle,
    *,
    broker_scope: str,
) -> tuple[ManagedIdentityBundle, ManagedIdentityBundle] | None:
    """Return the same rotation pair until the configured Broker confirms it."""
    with _identity_transaction(secret_store):
        local, staged, marker = _read_identity(state, secret_store)
        if (
            local is None
            or local.bundle != current
            or state.installation_id != current.installation_id
        ):
            raise _RecoveryRequired()
        if local.bundle.signature_alg == _ED25519:
            return current, _prepare_rotation(secret_store, current, staged, marker)
        if not local.retired_public_key or _rotation_is_committed(secret_store, local):
            return None
        legacy = _read_migration_only_legacy(secret_store, local)
        if secret_store.get(_ROTATION_PRIMARY_SECRET) == _primary_approval(local, broker_scope):
            if legacy is None:
                raise _RecoveryRequired()
            return None
        if legacy is None:
            legacy = _read_legacy_identity(state, secret_store)
            if legacy is None or legacy.device_public_key != local.retired_public_key:
                raise _RecoveryRequired()
            legacy = ManagedIdentityBundle(
                legacy.installation_id,
                legacy.device_public_key,
                legacy._private_key,
                _rotation_only=True,
            )
        return legacy, local.bundle


def _prepare_rotation(
    secret_store: SecretStore,
    legacy: ManagedIdentityBundle,
    staged: _LocalIdentity | None,
    marker: str | None,
) -> ManagedIdentityBundle:
    if staged is None:
        staged = _write_seed_record(
            secret_store,
            MANAGED_IDENTITY_STAGED_SEED_SECRET,
            legacy.installation_id,
            MLDSA44PrivateKey.generate(),
            retired_public_key=legacy.device_public_key,
        )
    if marker is None:
        _write_new_secret(
            secret_store, MANAGED_IDENTITY_ROTATION_INTENT_SECRET, _rotation_marker(staged)
        )
    return staged.bundle


def finish_managed_identity_rotation(
    state: ManagedIdentityStatePort,
    secret_store: SecretStore,
    legacy: ManagedIdentityBundle,
    replacement: ManagedIdentityBundle,
    *,
    provisional_broker_scope: str | None = None,
) -> ManagedIdentityBundle:
    """Promote a staged key only after the caller confirms the Broker outcome."""
    _require_rotation_pair(legacy, replacement)
    with _identity_transaction(secret_store):
        if state.installation_id != legacy.installation_id:
            raise _RecoveryRequired()
        local, staged, marker = _read_identity(state, secret_store)
        if local is None:
            raise _RecoveryRequired()
        if local.bundle == legacy:
            if (
                marker is None
                or staged is None
                or staged.bundle != replacement
                or not isinstance(staged.bundle._private_key, MLDSA44PrivateKey)
            ):
                raise _RecoveryRequired()
            local = _write_seed_record(
                secret_store,
                MANAGED_IDENTITY_ACTIVE_SEED_SECRET,
                replacement.installation_id,
                staged.bundle._private_key,
                retired_public_key=legacy.device_public_key,
            )
        if local.bundle != replacement or local.retired_public_key != legacy.device_public_key:
            raise _RecoveryRequired()
        _record_rotation_outcome(state, secret_store, local, legacy, provisional_broker_scope)
        _resume_retirement(secret_store, local)
        return local.bundle


def _bundle_matches_broker(
    bundle: ManagedIdentityBundle,
    *,
    broker_installation_id: str | None,
    broker_device_public_key: str | None,
) -> bool:
    normalized_broker_installation_id = _normalize_optional_string(broker_installation_id)
    if (
        normalized_broker_installation_id is not None
        and normalized_broker_installation_id != bundle.installation_id
    ):
        return False

    normalized_broker_device_public_key = _normalize_optional_string(broker_device_public_key)
    if (
        normalized_broker_device_public_key is not None
        and normalized_broker_device_public_key != bundle.device_public_key
    ):
        return False
    return True


class _RecoveryRequired(ValueError):
    def __init__(self) -> None:
        super().__init__("managed identity binding requires recovery")


@contextmanager
def _identity_transaction(secret_store: SecretStore) -> Iterator[None]:
    with _identity_lock:
        if isinstance(secret_store, KeyringSecretStore):
            if os.name == "nt":
                with windows_credential_lock(secret_store.service_name, operation_group="identity"):
                    yield
            else:
                directory = user_config_dir() / "identity-locks"
                directory.mkdir(parents=True, exist_ok=True)
                namespace = hashlib.sha256(secret_store.service_name.encode("utf-8")).hexdigest()
                with _secret_file_lock(directory / namespace):
                    yield
        elif isinstance(secret_store, EncryptedFileSecretStore):
            path = secret_store.path.resolve()
            with _secret_file_lock(path.with_suffix(path.suffix + ".identity")):
                yield
        else:
            yield


@dataclass(frozen=True, slots=True)
class _LocalIdentity:
    bundle: ManagedIdentityBundle
    retired_public_key: str = ""


def _read_identity(
    state: ManagedIdentityStatePort, secret_store: SecretStore
) -> tuple[_LocalIdentity | None, _LocalIdentity | None, str | None]:
    active = _read_seed_record(secret_store, MANAGED_IDENTITY_ACTIVE_SEED_SECRET)
    marker = secret_store.get(MANAGED_IDENTITY_ROTATION_INTENT_SECRET)
    staged = _read_seed_record(secret_store, MANAGED_IDENTITY_STAGED_SEED_SECRET)
    committed = secret_store.get(_ROTATION_COMMITTED_SECRET)
    migration_only = secret_store.get(_ROTATION_LEGACY_SECRET)
    approval = secret_store.get(_ROTATION_PRIMARY_SECRET)
    if active is not None:
        installation_id = active.bundle.installation_id
        saved_id = state.installation_id.strip()
        if saved_id not in ("", installation_id) or (
            not saved_id
            and any(
                value not in (None, "", installation_id)
                for value in (
                    state.pending_managed_operation_installation_id,
                    secret_store.get(OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET),
                )
            )
        ):
            raise _RecoveryRequired()
        if active.retired_public_key:
            if marker != _rotation_marker(active) or (staged is not None and staged != active):
                raise _RecoveryRequired()
            if committed is not None and committed != marker:
                raise _RecoveryRequired()
            if approval is not None:
                prefix = _primary_approval_prefix(active)
                if len(approval) != len(prefix) + 43 or not approval.startswith(prefix):
                    raise _RecoveryRequired()
                _decode_canonical_32(approval[len(prefix) :])
                if migration_only is None and committed is None:
                    raise _RecoveryRequired()
        elif (
            marker is not None
            or staged is not None
            or committed is not None
            or migration_only is not None
            or approval is not None
            or any(secret_store.get(key) is not None for key in _LEGACY_DEVICE_SECRETS)
        ):
            raise _RecoveryRequired()
        return active, staged, marker

    if committed is not None or migration_only is not None or approval is not None:
        raise _RecoveryRequired()
    legacy = _read_legacy_identity(state, secret_store)
    if staged is not None:
        if (
            legacy is None
            or staged.retired_public_key != legacy.device_public_key
            or staged.bundle.installation_id != legacy.installation_id
            or (marker is not None and marker != _rotation_marker(staged))
        ):
            raise _RecoveryRequired()
    elif marker is not None:
        raise _RecoveryRequired()
    return (_LocalIdentity(legacy) if legacy is not None else None), staged, marker


def _read_legacy_identity(
    state: ManagedIdentityStatePort, secret_store: SecretStore
) -> ManagedIdentityBundle | None:
    installation_id = state.installation_id.strip()
    private_value, public_value, binding = (secret_store.get(key) for key in _LEGACY_DEVICE_SECRETS)
    if private_value is None and public_value is None and binding is None:
        return None
    if private_value is None or public_value is None or binding is None:
        raise _RecoveryRequired()
    derived_key = Ed25519PrivateKey.from_private_bytes(_decode_canonical_32(private_value))
    derived_public_key = encode_base64url(derived_key.public_key().public_bytes_raw())
    if derived_public_key != public_value:
        raise _RecoveryRequired()
    candidates = (
        (installation_id,)
        if _is_uuid7(installation_id)
        else (
            state.pending_managed_operation_installation_id,
            secret_store.get(OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET),
        )
    )
    for candidate in candidates:
        if (
            isinstance(candidate, str)
            and _is_uuid7(candidate)
            and binding == _managed_identity_binding_value(candidate, derived_public_key)
        ):
            return ManagedIdentityBundle(candidate, derived_public_key, derived_key)
    raise _RecoveryRequired()


def _provision_identity(
    state: ManagedIdentityStatePort, secret_store: SecretStore
) -> ManagedIdentityBundle:
    snapshot = state.snapshot()
    if any(getattr(snapshot, item.name) for item in fields(snapshot)) or any(
        secret_store.get(key) is not None for key in _EXISTING_IDENTITY_SECRETS
    ):
        raise _RecoveryRequired()
    installation_id = _generate_uuid7()
    active = _write_seed_record(
        secret_store,
        MANAGED_IDENTITY_ACTIVE_SEED_SECRET,
        installation_id,
        MLDSA44PrivateKey.generate(),
    )
    _persist_installation_id(state, installation_id)
    return active.bundle


def _persist_installation_id(state: ManagedIdentityStatePort, installation_id: str) -> None:
    if state.installation_id == installation_id:
        return
    previous = state.snapshot()
    state.installation_id = installation_id
    try:
        state.persist()
    except Exception:
        state.restore(previous)
        raise


def _seed_record_prefix(slot: str) -> str:
    return f"{_SEED_RECORD_VERSION}:{slot}:{_ML_DSA_44}:"


def _seed_fingerprint(
    slot: str, installation_id: str, retired_public_key: str, public: bytes
) -> str:
    digest = hashlib.sha256(
        _canonical_payload(
            "puripuly-heart:managed-identity-storage:v2",
            slot,
            _ML_DSA_44,
            installation_id,
            retired_public_key,
        )
        + b"\n"
        + public
    )
    return encode_base64url(digest.digest())


def _read_seed_record(secret_store: SecretStore, slot: str) -> _LocalIdentity | None:
    value = secret_store.get(slot)
    return _parse_seed_record(slot, value) if value is not None else None


def _parse_seed_record(slot: str, value: str) -> _LocalIdentity:
    prefix = _seed_record_prefix(slot)
    if len(value) > 256 or not value.startswith(prefix):
        raise _RecoveryRequired()
    parts = value[len(prefix) :].split(":")
    if len(parts) != 4:
        raise _RecoveryRequired()
    installation_id, retired_public_key, seed, fingerprint = parts
    if not _is_uuid7(installation_id):
        raise _RecoveryRequired()
    if retired_public_key or slot == MANAGED_IDENTITY_STAGED_SEED_SECRET:
        _decode_canonical_32(retired_public_key)
    _decode_canonical_32(fingerprint)
    private_key = MLDSA44PrivateKey.from_seed_bytes(_decode_canonical_32(seed))
    public = private_key.public_key().public_bytes_raw()
    if fingerprint != _seed_fingerprint(slot, installation_id, retired_public_key, public):
        raise _RecoveryRequired()
    bundle = ManagedIdentityBundle(
        installation_id, _ML_DSA_44_TAG + encode_base64url(public), private_key
    )
    return _LocalIdentity(bundle, retired_public_key)


def _write_seed_record(
    secret_store: SecretStore,
    slot: str,
    installation_id: str,
    private_key: MLDSA44PrivateKey,
    *,
    retired_public_key: str = "",
) -> _LocalIdentity:
    seed = encode_base64url(private_key.private_bytes_raw())
    public = private_key.public_key().public_bytes_raw()
    fingerprint = _seed_fingerprint(slot, installation_id, retired_public_key, public)
    value = (
        _seed_record_prefix(slot) + f"{installation_id}:{retired_public_key}:{seed}:{fingerprint}"
    )
    return _parse_seed_record(slot, _write_new_secret(secret_store, slot, value))


def _write_new_secret(secret_store: SecretStore, key: str, value: str) -> str:
    if secret_store.get(key) is not None:
        raise _RecoveryRequired()
    secret_store.set(key, value)
    retained = secret_store.get(key)
    if retained != value:
        raise _RecoveryRequired()
    return retained


def _primary_approval_prefix(active: _LocalIdentity) -> str:
    return _rotation_marker(active) + ":primary:"


def _primary_approval(active: _LocalIdentity, scope: str) -> str:
    return _primary_approval_prefix(active) + encode_base64url(
        hashlib.sha256(scope.encode("utf-8")).digest()
    )


def _rotation_is_committed(secret_store: SecretStore, active: _LocalIdentity) -> bool:
    committed = secret_store.get(_ROTATION_COMMITTED_SECRET)
    if committed is None:
        return False
    if committed != _rotation_marker(active):
        raise _RecoveryRequired()
    return True


def _migration_only_prefix(active: _LocalIdentity) -> str:
    return (
        f"{_SEED_RECORD_VERSION}:{_ED25519}:{active.bundle.installation_id}:"
        f"{_rotation_marker(active)}:"
    )


def _read_migration_only_legacy(
    secret_store: SecretStore, active: _LocalIdentity
) -> ManagedIdentityBundle | None:
    record = secret_store.get(_ROTATION_LEGACY_SECRET)
    if record is None:
        return None
    prefix = _migration_only_prefix(active)
    if len(record) != len(prefix) + 43 or not record.startswith(prefix):
        raise _RecoveryRequired()
    private_key = Ed25519PrivateKey.from_private_bytes(_decode_canonical_32(record[len(prefix) :]))
    public_key = encode_base64url(private_key.public_key().public_bytes_raw())
    if public_key != active.retired_public_key:
        raise _RecoveryRequired()
    return ManagedIdentityBundle(
        active.bundle.installation_id, public_key, private_key, _rotation_only=True
    )


def _record_rotation_outcome(
    state: ManagedIdentityStatePort,
    secret_store: SecretStore,
    active: _LocalIdentity,
    legacy: ManagedIdentityBundle,
    provisional_broker_scope: str | None,
) -> None:
    if _rotation_is_committed(secret_store, active):
        return
    if provisional_broker_scope is None:
        _write_new_secret(secret_store, _ROTATION_COMMITTED_SECRET, _rotation_marker(active))
        return
    if _read_migration_only_legacy(secret_store, active) is None:
        stored_legacy = _read_legacy_identity(state, secret_store)
        if stored_legacy is None or stored_legacy != legacy:
            raise _RecoveryRequired()
        seed = encode_base64url(stored_legacy._private_key.private_bytes_raw())
        _write_new_secret(
            secret_store, _ROTATION_LEGACY_SECRET, _migration_only_prefix(active) + seed
        )
        if _read_migration_only_legacy(secret_store, active) != legacy:
            raise _RecoveryRequired()
    approval = _primary_approval(active, provisional_broker_scope)
    if secret_store.get(_ROTATION_PRIMARY_SECRET) != approval:
        secret_store.set(_ROTATION_PRIMARY_SECRET, approval)
        if secret_store.get(_ROTATION_PRIMARY_SECRET) != approval:
            raise _RecoveryRequired()


def _resume_retirement(secret_store: SecretStore, active: _LocalIdentity) -> None:
    committed = _rotation_is_committed(secret_store, active)
    legacy = _read_migration_only_legacy(secret_store, active)
    if committed or legacy is not None:
        _retire_rotation_secrets(secret_store, active)
    if committed:
        for key in (
            _ROTATION_PRIMARY_SECRET,
            _ROTATION_LEGACY_SECRET,
            MANAGED_IDENTITY_STAGED_SEED_SECRET,
        ):
            if secret_store.get(key) is not None:
                _delete_retired_secret(secret_store, key)


def _retire_rotation_secrets(secret_store: SecretStore, active: _LocalIdentity) -> None:
    retired_public_key = active.retired_public_key
    private, public, binding = (secret_store.get(key) for key in _LEGACY_DEVICE_SECRETS)
    if (
        (public is not None and public != retired_public_key)
        or (
            binding is not None
            and binding
            != _managed_identity_binding_value(active.bundle.installation_id, retired_public_key)
        )
        or (
            private is not None
            and encode_base64url(
                Ed25519PrivateKey.from_private_bytes(_decode_canonical_32(private))
                .public_key()
                .public_bytes_raw()
            )
            != retired_public_key
        )
    ):
        raise _RecoveryRequired()
    for key, value in zip(_LEGACY_DEVICE_SECRETS, (private, public, binding), strict=True):
        if value is not None:
            _delete_retired_secret(secret_store, key)


def _delete_retired_secret(secret_store: SecretStore, key: str) -> None:
    secret_store.delete(key)
    if secret_store.get(key) is not None:
        raise _RecoveryRequired()


def _rotation_marker(identity: _LocalIdentity) -> str:
    return "pph-rotate:1:" + _rotation_operation_id(
        identity.bundle.installation_id,
        identity.retired_public_key,
        identity.bundle.device_public_key,
    )


def _rotation_operation_id(installation_id: str, old_public_key: str, new_public_key: str) -> str:
    return encode_base64url(
        hashlib.sha256(
            _canonical_payload(
                "puripuly-heart:installation-rotation-id:v1",
                installation_id,
                old_public_key,
                new_public_key,
            )
        ).digest()
    )


def _require_rotation_pair(
    legacy: ManagedIdentityBundle, replacement: ManagedIdentityBundle
) -> None:
    old_key, new_key = legacy._private_key, replacement._private_key
    if (
        legacy.installation_id != replacement.installation_id
        or not _is_uuid7(legacy.installation_id)
        or not isinstance(old_key, Ed25519PrivateKey)
        or not isinstance(new_key, MLDSA44PrivateKey)
        or legacy.device_public_key != encode_base64url(old_key.public_key().public_bytes_raw())
        or replacement.device_public_key
        != _ML_DSA_44_TAG + encode_base64url(new_key.public_key().public_bytes_raw())
    ):
        raise _RecoveryRequired()


def _decode_canonical_32(value: str) -> bytes:
    if len(value) == 43:
        try:
            decoded = decode_base64url(value)
        except ValueError as exc:
            raise _RecoveryRequired() from exc
        if len(decoded) == 32 and encode_base64url(decoded) == value:
            return decoded
    raise _RecoveryRequired()


def _canonical_payload(*lines: str) -> bytes:
    return "\n".join(lines).encode("utf-8")


def _canonical_number_string(value: int | float) -> str:
    if isinstance(value, bool):
        raise TypeError("canonical numeric values must not be bool")
    try:
        number = float(value)
    except OverflowError:
        return "Infinity" if value > 0 else "-Infinity"
    except (TypeError, ValueError) as exc:
        raise TypeError("canonical numeric values must be real numbers") from exc

    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    if number == 0:
        return "0"

    rendered = repr(number).lower()
    if "e" not in rendered:
        return _trim_decimal_string(rendered)

    mantissa, exponent_text = rendered.split("e", maxsplit=1)
    exponent = int(exponent_text)
    absolute_number = abs(number)

    if absolute_number >= 1e21 or absolute_number < 1e-6:
        exponent_sign = "+" if exponent >= 0 else ""
        return f"{_trim_decimal_string(mantissa)}e{exponent_sign}{exponent}"

    return _expand_scientific_notation(
        mantissa=_trim_decimal_string(mantissa),
        exponent=exponent,
    )


def _generate_uuid7() -> str:
    timestamp_ms = time.time_ns() // 1_000_000
    rand_a = int.from_bytes(os.urandom(2), "big") & 0x0FFF
    rand_b = int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)
    value = (
        ((timestamp_ms & ((1 << 48) - 1)) << 80)
        | (0x7 << 76)
        | (rand_a << 64)
        | (0b10 << 62)
        | rand_b
    )
    return str(uuid.UUID(int=value))


def _is_uuid7(value: str) -> bool:
    try:
        parsed = uuid.UUID(value)
        return parsed.version == 7 and str(parsed) == value
    except ValueError:
        return False


def _normalize_optional_string(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _managed_identity_binding_value(installation_id: str, device_public_key: str) -> str:
    digest = hashlib.sha256(f"{installation_id}\n{device_public_key}".encode("utf-8")).digest()
    return encode_base64url(digest)


def _trim_decimal_string(value: str) -> str:
    trimmed = value
    if "." in trimmed:
        trimmed = trimmed.rstrip("0").rstrip(".")
    return trimmed


def _expand_scientific_notation(*, mantissa: str, exponent: int) -> str:
    sign = ""
    digits = mantissa
    if digits.startswith("-"):
        sign = "-"
        digits = digits[1:]

    integer_part, dot, fraction_part = digits.partition(".")
    coefficient = integer_part + fraction_part
    decimal_index = len(integer_part) + exponent

    if decimal_index <= 0:
        expanded = f"0.{('0' * (-decimal_index))}{coefficient}"
    elif decimal_index >= len(coefficient):
        expanded = coefficient + ("0" * (decimal_index - len(coefficient)))
    else:
        expanded = f"{coefficient[:decimal_index]}.{coefficient[decimal_index:]}"

    return sign + _trim_decimal_string(expanded)


def _sign_payload(private_key: Ed25519PrivateKey | MLDSA44PrivateKey, payload: bytes) -> str:
    if isinstance(private_key, MLDSA44PrivateKey):
        return encode_base64url(private_key.sign(payload, b""))
    return encode_base64url(private_key.sign(payload))
