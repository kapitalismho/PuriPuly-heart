from __future__ import annotations

import base64
import hashlib
import re
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA44PrivateKey, MLDSA44PublicKey

from puripuly_heart.app.wiring import ManagedIdentityStateAdapter
from puripuly_heart.core.managed_identity import (
    MANAGED_DEVICE_PRIVATE_KEY_SECRET,
    MANAGED_DEVICE_PUBLIC_KEY_SECRET,
    MANAGED_IDENTITY_ACTIVE_SEED_SECRET,
    MANAGED_IDENTITY_BINDING_SECRET,
    MANAGED_IDENTITY_ROTATION_INTENT_SECRET,
    MANAGED_IDENTITY_STAGED_SEED_SECRET,
    ManagedIdentityBundle,
    build_managed_identity_rotation_request,
    canonical_discord_issue_payload,
    canonical_issue_payload,
    canonical_status_payload,
    canonical_verify_payload,
    decode_base64url,
    encode_base64url,
    ensure_managed_identity_bundle,
    finish_managed_identity_rotation,
    load_existing_managed_identity_bundle,
    prepare_managed_identity_rotation,
    prepare_managed_identity_rotation_for_broker,
    regenerate_managed_identity_bundle,
)
from puripuly_heart.core.openrouter.openrouter_credentials import (
    OPENROUTER_BYOK_API_KEY_SECRET,
    OPENROUTER_MANAGED_API_KEY_SECRET,
    OPENROUTER_MANAGED_USER_ID_SECRET,
    OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
)
from puripuly_heart.core.storage.secrets import (
    EncryptedFileSecretStore,
    InMemorySecretStore,
    KeyringSecretStore,
    SecretStore,
)
from tests.helpers.release_settings import (
    ReleaseSettings,
    load_release_settings,
    managed_identity_payload,
    persist_release_settings,
)


def _persisted_settings_writer(path: Path):
    def persist(settings: ReleaseSettings) -> None:
        persist_release_settings(path, settings)

    return persist


def _raise_persist_failed(_: ReleaseSettings) -> None:
    raise RuntimeError("persist failed")


def _managed_state(
    settings: ReleaseSettings,
    persist=None,
) -> ManagedIdentityStateAdapter:
    return ManagedIdentityStateAdapter(settings, persist if persist is not None else lambda _: None)


_LEGACY_ID = "01961ad7-a7c1-7000-8000-0123456789ab"
_LEGACY_SLOTS = (
    MANAGED_DEVICE_PRIVATE_KEY_SECRET,
    MANAGED_DEVICE_PUBLIC_KEY_SECRET,
    MANAGED_IDENTITY_BINDING_SECRET,
)


def _existing_ed_identity(
    settings: ReleaseSettings, store: SecretStore, *, seed: int = 1
) -> ManagedIdentityBundle:
    private = Ed25519PrivateKey.from_private_bytes(bytes([seed]) * 32)
    public = encode_base64url(private.public_key().public_bytes_raw())
    settings.managed_identity.installation_id = _LEGACY_ID
    store.set(MANAGED_DEVICE_PRIVATE_KEY_SECRET, encode_base64url(private.private_bytes_raw()))
    store.set(MANAGED_DEVICE_PUBLIC_KEY_SECRET, public)
    store.set(
        MANAGED_IDENTITY_BINDING_SECRET,
        encode_base64url(hashlib.sha256(f"{_LEGACY_ID}\n{public}".encode()).digest()),
    )
    return ManagedIdentityBundle(_LEGACY_ID, public, private)


def _public_key(bundle: ManagedIdentityBundle, alg: str) -> Ed25519PublicKey | MLDSA44PublicKey:
    assert bundle.signature_alg == alg
    if alg == "ed25519":
        return Ed25519PublicKey.from_public_bytes(decode_base64url(bundle.device_public_key))
    algorithm, tag, encoded_key = bundle.device_public_key.partition(":")
    assert (algorithm, tag) == ("ml-dsa-44", ":")
    return MLDSA44PublicKey.from_public_bytes(decode_base64url(encoded_key))


def _assert_proof(
    key: Ed25519PublicKey | MLDSA44PublicKey,
    signature_text: str,
    method: str,
    path: str,
    payload: bytes,
) -> None:
    assert re.fullmatch(r"[A-Za-z0-9_-]+", signature_text)
    signature = decode_base64url(signature_text)
    assert encode_base64url(signature) == signature_text
    if isinstance(key, MLDSA44PublicKey):
        assert len(signature) == 2420
        message = f"puripuly-heart:installation-proof:v2\nml-dsa-44\n{method}\n{path}\n".encode()
        key.verify(signature, message + payload, b"")
        with pytest.raises(InvalidSignature):
            key.verify(signature, payload, b"")
    else:
        assert len(signature) == 64
        key.verify(signature, payload)


@pytest.fixture(params=["ed25519", "ml-dsa-44"])
def signer(request) -> tuple[ManagedIdentityBundle, str]:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    if request.param == "ed25519":
        _existing_ed_identity(settings, store)
    return ensure_managed_identity_bundle(_managed_state(settings), store), request.param


def test_ensure_managed_identity_bundle_generates_uuid7_and_keeps_secret_boundary() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    persisted_snapshots: list[dict[str, object]] = []

    def persist(updated: ReleaseSettings) -> None:
        persisted_snapshots.append(managed_identity_payload(updated))

    bundle = ensure_managed_identity_bundle(_managed_state(settings, persist), store)
    persisted = managed_identity_payload(settings)

    assert uuid.UUID(bundle.installation_id).version == 7
    assert settings.managed_identity.installation_id == bundle.installation_id
    assert settings.managed_identity.release_token is None
    assert settings.managed_identity.release_token_expires_at is None
    assert bundle.signature_alg == "ml-dsa-44"
    assert set(store._items) == {MANAGED_IDENTITY_ACTIVE_SEED_SECRET}
    assert len(store._items[MANAGED_IDENTITY_ACTIVE_SEED_SECRET].encode("utf-16-le")) < 2560
    assert len(_public_key(bundle, "ml-dsa-44").public_bytes_raw()) == 1312
    assert persisted_snapshots == [persisted]
    assert persisted == {
        "active_managed_credential_ref": None,
        "active_managed_expires_at": None,
        "founder_letter_seen_credential_ref": None,
        "installation_id": bundle.installation_id,
        "local_managed_claim_sources": (),
        "pending_delivery_ack_delivery_id": None,
        "pending_delivery_ack_expires_at": None,
        "pending_delivery_ack_managed_credential_ref": None,
        "pending_delivery_ack_source": None,
        "pending_managed_operation_id": None,
        "pending_managed_operation_installation_id": None,
        "pending_managed_operation_source": None,
        "pending_managed_operation_state": None,
        "release_token": None,
        "release_token_expires_at": None,
        "verified_hardware_hash": None,
        "verified_hardware_hash_salt_version": None,
    }


def test_ensure_managed_identity_bundle_reuses_existing_valid_bundle() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()

    first = ensure_managed_identity_bundle(_managed_state(settings), store)
    first_record = store.get(MANAGED_IDENTITY_ACTIVE_SEED_SECRET)

    second = ensure_managed_identity_bundle(_managed_state(settings), store)

    assert second.installation_id == first.installation_id
    assert second.device_public_key == first.device_public_key
    assert store.get(MANAGED_IDENTITY_ACTIVE_SEED_SECRET) == first_record


def test_unassigned_identity_requirement_reuses_a_valid_existing_bundle() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    first = ensure_managed_identity_bundle(_managed_state(settings), store)
    before = dict(store._items)

    second = ensure_managed_identity_bundle(
        _managed_state(settings), store, require_empty_installation_id=True
    )

    assert second.installation_id == first.installation_id
    assert second.device_public_key == first.device_public_key
    assert store._items == before


@pytest.mark.parametrize("require_empty_installation_id", [False, True])
@pytest.mark.parametrize(
    ("installation_id", "partial_secret"),
    [
        ("01961ad7-a7c1-7000-8000-0123456789ab", None),
        ("", MANAGED_DEVICE_PRIVATE_KEY_SECRET),
        ("", MANAGED_DEVICE_PUBLIC_KEY_SECRET),
        ("", MANAGED_IDENTITY_BINDING_SECRET),
        ("", OPENROUTER_MANAGED_API_KEY_SECRET),
        ("", "openrouter_managed_qq_api_key"),
        ("", OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET),
    ],
)
def test_unassigned_identity_requirement_preserves_partial_state(
    installation_id: str, partial_secret: str | None, require_empty_installation_id: bool
) -> None:
    settings = ReleaseSettings()
    settings.managed_identity.installation_id = installation_id
    store = InMemorySecretStore()
    store.set(OPENROUTER_BYOK_API_KEY_SECRET, "preserved-byok")
    if partial_secret is not None:
        store.set(partial_secret, "preserved-partial-value")
    before_settings = managed_identity_payload(settings)
    before_secrets = dict(store._items)

    with pytest.raises(ValueError, match="requires recovery"):
        ensure_managed_identity_bundle(
            _managed_state(settings),
            store,
            require_empty_installation_id=require_empty_installation_id,
        )

    assert managed_identity_payload(settings) == before_settings
    assert store._items == before_secrets


@pytest.mark.parametrize("regenerate", [False, True])
def test_identity_reader_waits_for_complete_initial_persistence(
    monkeypatch, regenerate: bool
) -> None:
    from puripuly_heart.core import managed_identity

    settings = ReleaseSettings()
    store = InMemorySecretStore()
    state = _managed_state(settings)
    private_written = threading.Event()
    reader_waiting = threading.Event()
    finish_write = threading.Event()

    class ObservedLock:
        def __init__(self):
            self.lock = managed_identity._identity_lock

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                reader_waiting.set()
                self.lock.acquire()

        def __exit__(self, *_args):
            self.lock.release()

    monkeypatch.setattr(managed_identity, "_identity_lock", ObservedLock())
    real_set = InMemorySecretStore.set

    def gated_set(self, key, value):
        real_set(self, key, value)
        if key == MANAGED_IDENTITY_ACTIVE_SEED_SECRET:
            private_written.set()
            assert finish_write.wait(5)

    monkeypatch.setattr(InMemorySecretStore, "set", gated_set)
    operation = regenerate_managed_identity_bundle if regenerate else ensure_managed_identity_bundle
    with ThreadPoolExecutor(max_workers=2) as executor:
        writer = executor.submit(operation, state, store)
        try:
            assert private_written.wait(5)
            reader = executor.submit(load_existing_managed_identity_bundle, state, store)
            assert reader_waiting.wait(5)
            assert not reader.done()
        finally:
            finish_write.set()
        created = writer.result(timeout=5)
        loaded = reader.result(timeout=5)
    assert loaded is not None
    assert loaded.installation_id == created.installation_id
    assert loaded.device_public_key == created.device_public_key


def test_ensure_managed_identity_bundle_generates_when_port_persistence_is_available() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    persist_calls: list[ReleaseSettings] = []

    bundle = ensure_managed_identity_bundle(_managed_state(settings, persist_calls.append), store)

    assert uuid.UUID(bundle.installation_id).version == 7
    assert settings.managed_identity.installation_id == bundle.installation_id
    assert len(persist_calls) == 1
    assert persist_calls[0] is settings


def test_missing_installation_id_without_independent_proof_preserves_existing_bundle() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()

    first = _existing_ed_identity(settings, store)
    private_before = store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET)
    settings.managed_identity.installation_id = ""
    settings.managed_identity.release_token = "release-1"
    settings.managed_identity.release_token_expires_at = "2026-04-08T06:00:45.000Z"
    settings.managed_identity.verified_hardware_hash = "hardware-hash-1"
    settings.managed_identity.verified_hardware_hash_salt_version = 7

    before = managed_identity_payload(settings)

    with pytest.raises(ValueError, match="requires recovery"):
        ensure_managed_identity_bundle(_managed_state(settings), store)

    assert store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET) == private_before
    assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == first.device_public_key
    assert managed_identity_payload(settings) == before


@pytest.mark.parametrize("migrated", [False, True])
def test_regeneration_refuses_to_reset_established_authority(migrated: bool) -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()

    first = _existing_ed_identity(settings, store)
    state = _managed_state(settings)
    if migrated:
        replacement = prepare_managed_identity_rotation(state, store, first)
        first = finish_managed_identity_rotation(state, store, first, replacement)
    settings.managed_identity.release_token = "release-1"
    settings.managed_identity.release_token_expires_at = "2026-04-08T06:00:45.000Z"
    settings.managed_identity.verified_hardware_hash = "hardware-hash-1"
    settings.managed_identity.verified_hardware_hash_salt_version = 7
    store.set(OPENROUTER_BYOK_API_KEY_SECRET, "byok-key")
    store.set(OPENROUTER_MANAGED_API_KEY_SECRET, "managed-key")
    store.set(OPENROUTER_MANAGED_USER_ID_SECRET, "user-123")
    store.set(OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET, first.installation_id)

    saved_settings = managed_identity_payload(settings)
    saved_secrets = store._items.copy()
    with pytest.raises(ValueError, match="requires recovery"):
        regenerate_managed_identity_bundle(state, store)
    assert managed_identity_payload(settings) == saved_settings
    assert store._items == saved_secrets
    assert ensure_managed_identity_bundle(state, store) == first


def test_corrupted_secret_material_preserves_existing_authority_for_recovery() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()

    first = _existing_ed_identity(settings, store)
    settings.managed_identity.release_token = "release-1"
    settings.managed_identity.release_token_expires_at = "2026-04-08T06:00:45.000Z"
    store.set(OPENROUTER_BYOK_API_KEY_SECRET, "byok-key")
    store.set(OPENROUTER_MANAGED_API_KEY_SECRET, "managed-key")
    store.set(
        MANAGED_DEVICE_PRIVATE_KEY_SECRET,
        encode_base64url(b"\x02" * 32),
    )

    before = managed_identity_payload(settings)
    private_before = store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET)

    with pytest.raises(ValueError, match="requires recovery"):
        ensure_managed_identity_bundle(_managed_state(settings), store)

    assert settings.managed_identity.installation_id == first.installation_id
    assert managed_identity_payload(settings) == before
    assert store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET) == private_before
    assert store.get(OPENROUTER_BYOK_API_KEY_SECRET) == "byok-key"
    assert store.get(OPENROUTER_MANAGED_API_KEY_SECRET) == "managed-key"


@pytest.mark.parametrize(
    ("broker_installation_id", "broker_device_public_key"),
    [
        pytest.param(None, "broker-mismatch-public-key", id="device-public-key"),
        pytest.param("01961ad7-a7c1-7000-8000-aaaaaaaaaaaa", None, id="installation-id"),
    ],
)
def test_broker_binding_mismatch_preserves_existing_authority_for_recovery(
    broker_installation_id: str | None, broker_device_public_key: str | None
) -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()

    first = ensure_managed_identity_bundle(_managed_state(settings), store)
    settings.managed_identity.release_token = "release-1"
    settings.managed_identity.release_token_expires_at = "2026-04-08T06:00:45.000Z"
    store.set(OPENROUTER_BYOK_API_KEY_SECRET, "byok-key")
    store.set(OPENROUTER_MANAGED_API_KEY_SECRET, "managed-key")

    before = managed_identity_payload(settings)
    private_before = store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET)

    with pytest.raises(ValueError, match="requires recovery"):
        ensure_managed_identity_bundle(
            _managed_state(settings),
            store,
            broker_installation_id=broker_installation_id,
            broker_device_public_key=broker_device_public_key,
        )

    assert settings.managed_identity.installation_id == first.installation_id
    assert managed_identity_payload(settings) == before
    assert store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET) == private_before
    assert store.get(OPENROUTER_BYOK_API_KEY_SECRET) == "byok-key"
    assert store.get(OPENROUTER_MANAGED_API_KEY_SECRET) == "managed-key"


def test_mixed_state_secret_overwrite_preserves_material_for_recovery() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()

    settings.managed_identity.release_token = "release-1"
    first = _existing_ed_identity(settings, store)

    overwritten_private_key = Ed25519PrivateKey.from_private_bytes(b"\x02" * 32)
    overwritten_private_value = encode_base64url(overwritten_private_key.private_bytes_raw())
    overwritten_public_value = encode_base64url(
        overwritten_private_key.public_key().public_bytes_raw()
    )
    store.set(MANAGED_DEVICE_PRIVATE_KEY_SECRET, overwritten_private_value)
    store.set(MANAGED_DEVICE_PUBLIC_KEY_SECRET, overwritten_public_value)

    before = managed_identity_payload(settings)

    with pytest.raises(ValueError, match="requires recovery"):
        ensure_managed_identity_bundle(_managed_state(settings), store)

    assert settings.managed_identity.installation_id == first.installation_id
    assert managed_identity_payload(settings) == before
    assert store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET) == overwritten_private_value
    assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == overwritten_public_value


def test_initial_settings_write_failure_recovers_the_same_seed_and_id(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    store = InMemorySecretStore()
    store.set(OPENROUTER_BYOK_API_KEY_SECRET, "byok-key")
    settings = ReleaseSettings()
    persist_release_settings(path, settings)
    previous = path.read_bytes()

    with pytest.raises(RuntimeError, match="persist failed"):
        ensure_managed_identity_bundle(_managed_state(settings, _raise_persist_failed), store)
    assert path.read_bytes() == previous
    assert settings.managed_identity.installation_id == ""
    first = load_existing_managed_identity_bundle(
        _managed_state(settings, _raise_persist_failed), store
    )
    assert first is not None
    first_secrets = store._items.copy()

    reloaded = load_release_settings(path)
    restored = ensure_managed_identity_bundle(
        _managed_state(reloaded, _persisted_settings_writer(path)), store
    )
    assert restored == first
    assert load_release_settings(path).managed_identity.installation_id == first.installation_id
    assert store._items == first_secrets


def test_legacy_load_is_read_only_even_when_binding_proves_the_missing_settings_id() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    legacy = _existing_ed_identity(settings, store)
    state = _managed_state(settings, _raise_persist_failed)
    state.installation_id = ""
    store.set(OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET, legacy.installation_id)
    saved = store._items.copy()

    assert load_existing_managed_identity_bundle(state, store) == legacy
    assert state.installation_id == ""
    assert store._items == saved
    assert ensure_managed_identity_bundle(_managed_state(settings), store) == legacy
    assert settings.managed_identity.installation_id == legacy.installation_id
    assert store._items == saved


def test_token_proof_matches_versioned_broker_contract(signer) -> None:
    bundle, alg = signer
    signed_at = "2026-12-04T08:00:00.000Z"
    nonce = encode_base64url(bytes(range(32)))
    proof = bundle.sign_puri_token_request(app_version="2.13.0", signed_at=signed_at, nonce=nonce)
    assert proof == {
        "installation_id": bundle.installation_id,
        "device_public_key": bundle.device_public_key,
        "app_version": "2.13.0",
        "signed_at": signed_at,
        "nonce": nonce,
        "signature_alg": alg,
        "signature": proof["signature"],
    }
    v1 = "\n".join(
        (
            "puripuly-heart:puri-token:v1",
            "POST",
            "/v1/puri/token",
            "puripuly-agent-relay",
            bundle.installation_id,
            bundle.device_public_key,
            "2.13.0",
            signed_at,
            nonce,
        )
    ).encode()
    _assert_proof(_public_key(bundle, alg), proof["signature"], "POST", "/v1/puri/token", v1)


def test_rotation_request_dual_signatures_bind_the_same_fresh_transcript() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    legacy = _existing_ed_identity(settings, store)
    replacement = prepare_managed_identity_rotation(_managed_state(settings), store, legacy)
    nonce = encode_base64url(bytes(range(32)))
    signed_at = "2026-12-04T08:00:00.123Z"
    rotation = build_managed_identity_rotation_request(
        legacy, replacement, nonce=nonce, signed_at=signed_at
    )
    operation_id = encode_base64url(
        hashlib.sha256(
            f"puripuly-heart:installation-rotation-id:v1\n{legacy.installation_id}\n"
            f"{legacy.device_public_key}\n{replacement.device_public_key}".encode()
        ).digest()
    )
    assert rotation == {
        "installation_id": legacy.installation_id,
        "old_public_key": legacy.device_public_key,
        "new_public_key": replacement.device_public_key,
        "operation_id": operation_id,
        "nonce": nonce,
        "signed_at": signed_at,
        "old_signature": rotation["old_signature"],
        "new_signature": rotation["new_signature"],
    }
    payload = (
        f"puripuly-heart:installation-rotate:v1\nPOST\n/v1/installation/rotate\n"
        f"{legacy.installation_id}\ned25519\n{legacy.device_public_key}\nml-dsa-44\n"
        f"{replacement.device_public_key}\n{operation_id}\n{nonce}\n{signed_at}"
    ).encode()
    old_key = _public_key(legacy, "ed25519")
    new_key = _public_key(replacement, "ml-dsa-44")
    for key, field in [(old_key, "old_signature"), (new_key, "new_signature")]:
        signature = decode_base64url(rotation[field])
        key.verify(signature, payload)
        with pytest.raises(InvalidSignature):
            key.verify(signature, payload.replace(b".123Z", b".124Z"))
    refreshed = build_managed_identity_rotation_request(
        legacy, replacement, nonce=encode_base64url(b"\x02" * 32), signed_at=signed_at
    )
    assert refreshed["operation_id"] == operation_id
    assert refreshed["old_signature"] != rotation["old_signature"]
    for wrong_nonce, wrong_timestamp in [
        (nonce + "=", signed_at),
        (nonce, signed_at.replace("T", " ")),
    ]:
        with pytest.raises(ValueError):
            build_managed_identity_rotation_request(
                legacy, replacement, nonce=wrong_nonce, signed_at=wrong_timestamp
            )


class _InterruptingStore(InMemorySecretStore):
    def __init__(self) -> None:
        super().__init__()
        self.interrupt_set: tuple[str, str] | None = None
        self.interrupt_delete: str | None = None

    def set(self, key: str, value: str) -> None:
        mode = self.interrupt_set[1] if self.interrupt_set and key == self.interrupt_set[0] else ""
        if mode == "before":
            raise RuntimeError("write interrupted")
        if mode != "drop":
            super().set(key, value)
        if mode == "after":
            raise RuntimeError("write interrupted")

    def delete(self, key: str) -> None:
        super().delete(key)
        if key == self.interrupt_delete:
            raise RuntimeError("cleanup interrupted")


@pytest.mark.parametrize(
    "slot", [MANAGED_IDENTITY_STAGED_SEED_SECRET, MANAGED_IDENTITY_ROTATION_INTENT_SECRET]
)
def test_interrupted_prepare_reuses_durable_stage_without_touching_legacy(slot: str) -> None:
    settings = ReleaseSettings()
    store = _InterruptingStore()
    state = _managed_state(settings, _raise_persist_failed)
    legacy = _existing_ed_identity(settings, store)
    store.interrupt_set = (slot, "after")
    with pytest.raises(RuntimeError, match="write interrupted"):
        prepare_managed_identity_rotation(state, store, legacy)
    staged = store.get(MANAGED_IDENTITY_STAGED_SEED_SECRET)
    assert staged is not None
    assert store.get(MANAGED_IDENTITY_ACTIVE_SEED_SECRET) is None
    assert load_existing_managed_identity_bundle(state, store) == legacy

    store.interrupt_set = None
    replacement = prepare_managed_identity_rotation(state, store, legacy)
    assert store.get(MANAGED_IDENTITY_STAGED_SEED_SECRET) == staged
    assert prepare_managed_identity_rotation(state, store, legacy) == replacement
    assert replacement.installation_id == legacy.installation_id
    assert replacement.device_public_key != legacy.device_public_key


@pytest.mark.parametrize("mode", ["before", "after", "drop"])
def test_interrupted_promotion_preserves_both_keys_until_verified_readback(mode: str) -> None:
    settings = ReleaseSettings()
    store = _InterruptingStore()
    state = _managed_state(settings, _raise_persist_failed)
    legacy = _existing_ed_identity(settings, store)
    replacement = prepare_managed_identity_rotation(state, store, legacy)
    before = store._items.copy()
    store.interrupt_set = (MANAGED_IDENTITY_ACTIVE_SEED_SECRET, mode)
    with pytest.raises((RuntimeError, ValueError), match="interrupted|requires recovery"):
        finish_managed_identity_rotation(state, store, legacy, replacement)
    assert {key: store.get(key) for key in before} == before

    restarted = _managed_state(settings, _raise_persist_failed)
    store.interrupt_set = None
    expected = replacement if mode == "after" else legacy
    assert load_existing_managed_identity_bundle(restarted, store) == expected
    if mode != "after":
        assert prepare_managed_identity_rotation(restarted, store, legacy) == replacement
    assert finish_managed_identity_rotation(restarted, store, legacy, replacement) == replacement
    assert load_existing_managed_identity_bundle(restarted, store) == replacement
    assert all(
        store.get(key) is None for key in (*_LEGACY_SLOTS, MANAGED_IDENTITY_STAGED_SEED_SECRET)
    )


@pytest.mark.parametrize(
    "corrupt",
    [
        "missing-stage",
        "unknown-version",
        "wrong-seed",
        "oversized",
        "active-slot-copy",
        "wrong-marker",
    ],
)
def test_prepared_identity_cannot_downgrade_or_restage_after_local_loss(corrupt: str) -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    state = _managed_state(settings, _raise_persist_failed)
    legacy = _existing_ed_identity(settings, store)
    replacement = prepare_managed_identity_rotation(state, store, legacy)
    record = store.get(MANAGED_IDENTITY_STAGED_SEED_SECRET)
    assert record is not None
    if corrupt == "missing-stage":
        store.delete(MANAGED_IDENTITY_STAGED_SEED_SECRET)
    elif corrupt == "unknown-version":
        store.set(MANAGED_IDENTITY_STAGED_SEED_SECRET, record.replace("pph-id:2", "pph-id:3"))
    elif corrupt == "wrong-seed":
        prefix, _, fingerprint = record.rsplit(":", 2)
        store.set(
            MANAGED_IDENTITY_STAGED_SEED_SECRET,
            f"{prefix}:{encode_base64url(bytes(32))}:{fingerprint}",
        )
    elif corrupt == "oversized":
        store.set(MANAGED_IDENTITY_STAGED_SEED_SECRET, record + "x" * 4096)
    elif corrupt == "active-slot-copy":
        store.set(MANAGED_IDENTITY_ACTIVE_SEED_SECRET, record)
    else:
        store.set(MANAGED_IDENTITY_ROTATION_INTENT_SECRET, "unknown intent")
    before = store._items.copy()
    assert load_existing_managed_identity_bundle(state, store) is None
    with pytest.raises(ValueError, match="requires recovery"):
        ensure_managed_identity_bundle(state, store)
    with pytest.raises(ValueError, match="requires recovery"):
        prepare_managed_identity_rotation(state, store, legacy)
    with pytest.raises(ValueError, match="requires recovery"):
        finish_managed_identity_rotation(state, store, legacy, replacement)
    assert store._items == before


def test_rotation_resumes_cleanup_but_never_replaces_the_active_key() -> None:
    settings = ReleaseSettings()
    store = _InterruptingStore()
    legacy = _existing_ed_identity(settings, store)
    state = _managed_state(settings, _raise_persist_failed)
    settings.managed_identity.active_managed_credential_ref = "existing-managed-credential"
    settings.managed_identity.release_token = "existing-release"
    settings.managed_identity.local_managed_claim_sources = ("discord",)
    store.set(OPENROUTER_MANAGED_API_KEY_SECRET, "managed-key")
    store.set(OPENROUTER_MANAGED_USER_ID_SECRET, "user-123")
    store.set(OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET, legacy.installation_id)
    replacement = prepare_managed_identity_rotation(state, store, legacy)
    unchanged_settings = managed_identity_payload(settings)
    store.interrupt_delete = MANAGED_DEVICE_PRIVATE_KEY_SECRET
    with pytest.raises(RuntimeError, match="cleanup interrupted"):
        finish_managed_identity_rotation(state, store, legacy, replacement)
    assert load_existing_managed_identity_bundle(state, store) == replacement
    assert store.get(MANAGED_IDENTITY_STAGED_SEED_SECRET) is not None

    store.interrupt_delete = None
    assert (
        ensure_managed_identity_bundle(_managed_state(settings, _raise_persist_failed), store)
        == replacement
    )
    assert finish_managed_identity_rotation(state, store, legacy, replacement) == replacement
    saved = store._items.copy()
    stale_pq = MLDSA44PrivateKey.from_seed_bytes(b"\x02" * 32)
    stale = replace(
        replacement,
        _private_key=stale_pq,
        device_public_key="ml-dsa-44:" + encode_base64url(stale_pq.public_key().public_bytes_raw()),
    )
    with pytest.raises(ValueError, match="requires recovery"):
        finish_managed_identity_rotation(state, store, legacy, stale)
    with pytest.raises(ValueError, match="requires recovery"):
        prepare_managed_identity_rotation(state, store, legacy)
    assert store._items == saved
    assert all(
        store.get(key) is None for key in (*_LEGACY_SLOTS, MANAGED_IDENTITY_STAGED_SEED_SECRET)
    )
    assert managed_identity_payload(settings) == unchanged_settings
    assert store.get(OPENROUTER_MANAGED_API_KEY_SECRET) == "managed-key"
    assert store.get(OPENROUTER_MANAGED_USER_ID_SECRET) == "user-123"
    assert store.get(OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET) == legacy.installation_id


def test_cross_process_prepare_and_restart_converge_on_the_same_key(tmp_path: Path) -> None:
    path = tmp_path / "identity.secrets"
    settings = ReleaseSettings()
    store = EncryptedFileSecretStore(path, passphrase="test-only")
    legacy = _existing_ed_identity(settings, store)
    code = """
import sys
from pathlib import Path

checkout = Path(sys.argv[3])
sys.path[:0] = [str(checkout / "src"), str(checkout)]
from puripuly_heart.app.wiring import ManagedIdentityStateAdapter
from puripuly_heart.core.managed_identity import (
    ensure_managed_identity_bundle, finish_managed_identity_rotation, prepare_managed_identity_rotation,
)
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore
from tests.helpers.release_settings import ReleaseSettings

settings = ReleaseSettings()
settings.managed_identity.installation_id = sys.argv[2]
state = ManagedIdentityStateAdapter(settings, lambda _: None)
store = EncryptedFileSecretStore(Path(sys.argv[1]), passphrase="test-only")
legacy = ensure_managed_identity_bundle(state, store)
replacement = prepare_managed_identity_rotation(state, store, legacy)
if sys.argv[4] == "commit":
    replacement = finish_managed_identity_rotation(state, store, legacy, replacement)
print(replacement.device_public_key)
"""
    checkout = Path(__file__).resolve().parents[2]
    command = [sys.executable, "-I", "-c", code, str(path), legacy.installation_id, str(checkout)]

    def run(phase: str) -> str:
        result = subprocess.run([*command, phase], capture_output=True, text=True, timeout=12)
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = tuple(executor.map(run, ("prepare", "prepare")))
    assert first == second
    assert first.startswith("ml-dsa-44:")
    assert run("commit") == first
    restored = ensure_managed_identity_bundle(
        _managed_state(settings, _raise_persist_failed),
        EncryptedFileSecretStore(path, passphrase="test-only"),
    )
    assert restored.installation_id == legacy.installation_id
    assert restored.device_public_key == first


@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows Credential Manager")
def test_native_keyring_rotation_removes_compound_and_primary_values(monkeypatch) -> None:
    from keyring.backends.Windows import WinVaultKeyring

    from puripuly_heart.core import managed_identity

    namespace = "pph-test-identity-" + uuid.uuid4().hex
    backend = WinVaultKeyring()
    monkeypatch.setattr(KeyringSecretStore, "_keyring", lambda _: backend)
    store = KeyringSecretStore(namespace)
    settings = ReleaseSettings()
    state = _managed_state(settings, _raise_persist_failed)
    owned_slots = (
        *_LEGACY_SLOTS,
        MANAGED_IDENTITY_ACTIVE_SEED_SECRET,
        MANAGED_IDENTITY_STAGED_SEED_SECRET,
        MANAGED_IDENTITY_ROTATION_INTENT_SECRET,
        managed_identity._ROTATION_LEGACY_SECRET,
        managed_identity._ROTATION_PRIMARY_SECRET,
        managed_identity._ROTATION_COMMITTED_SECRET,
        OPENROUTER_MANAGED_API_KEY_SECRET,
    )
    try:
        _existing_ed_identity(settings, store, seed=2)
        legacy = _existing_ed_identity(settings, store)
        store.set(OPENROUTER_MANAGED_API_KEY_SECRET, "preserved-key")
        assert (
            backend._read_credential(f"{MANAGED_DEVICE_PRIVATE_KEY_SECRET}@{namespace}") is not None
        )
        replacement = prepare_managed_identity_rotation(state, store, legacy)
        assert (
            finish_managed_identity_rotation(
                state, store, legacy, replacement, provisional_broker_scope="https://first.example"
            )
            == replacement
        )
        for slot in _LEGACY_SLOTS:
            assert backend._read_credential(f"{slot}@{namespace}") is None
        primary = backend._read_credential(namespace)
        assert primary is None or primary["UserName"] not in _LEGACY_SLOTS

        fresh = KeyringSecretStore(namespace)
        migration_old, migration_new = prepare_managed_identity_rotation_for_broker(
            state, fresh, replacement, broker_scope="https://second.example"
        )
        assert (migration_old, migration_new) == (legacy, replacement)
        assert (
            finish_managed_identity_rotation(state, fresh, migration_old, migration_new)
            == replacement
        )
        retired_slots = (
            *_LEGACY_SLOTS,
            MANAGED_IDENTITY_STAGED_SEED_SECRET,
            managed_identity._ROTATION_LEGACY_SECRET,
            managed_identity._ROTATION_PRIMARY_SECRET,
        )
        for slot in retired_slots:
            assert backend._read_credential(f"{slot}@{namespace}") is None
        primary = backend._read_credential(namespace)
        assert primary is None or primary["UserName"] not in retired_slots
        assert store.get(OPENROUTER_MANAGED_API_KEY_SECRET) == "preserved-key"
        assert load_existing_managed_identity_bundle(state, fresh) == replacement
    finally:
        for slot in owned_slots:
            if store.get(slot) is not None:
                store.delete(slot)
        assert backend._read_credential(namespace) is None
        assert all(backend._read_credential(f"{slot}@{namespace}") is None for slot in owned_slots)


@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows Credential Manager")
@pytest.mark.parametrize("operation", ["write", "delete", "abandon"])
def test_native_keyring_provider_mutation_cannot_race_rotation(monkeypatch, operation: str) -> None:
    from keyring.backends.Windows import WinVaultKeyring

    from puripuly_heart.core import managed_identity
    from puripuly_heart.core.storage._windows_credential_lock import _windows_api

    checkout = Path(__file__).resolve().parents[2]
    namespace = "pph-test-identity-" + uuid.uuid4().hex
    key = OPENROUTER_MANAGED_API_KEY_SECRET
    expected = {
        "write": "updated-managed-key",
        "delete": None,
        "abandon": "initial-managed-key",
    }[operation]
    writer_scope = namespace.upper() if operation == "delete" else namespace
    child_code = """
import sys

sys.path.insert(0, sys.argv[1])
import keyring
from keyring.backends.Windows import WinVaultKeyring

from puripuly_heart.core.storage.secrets import KeyringSecretStore

scope, key, operation = sys.argv[2:]

class GatedNativeVault(WinVaultKeyring):
    @staticmethod
    def gate():
        print("primary mutation pending", flush=True)
        if sys.stdin.readline().strip() != "continue":
            raise RuntimeError("test did not release native mutation")

    def _set_password(self, target, username, password):
        if target == scope and username == key:
            self.gate()
        super()._set_password(target, username, password)

    def _delete_password(self, target):
        if target == scope:
            self.gate()
        super()._delete_password(target)

keyring.set_keyring(GatedNativeVault())
store = KeyringSecretStore(scope)
if operation == "delete":
    store.delete(key)
else:
    store.set(key, "updated-managed-key")
"""
    backend = WinVaultKeyring()
    monkeypatch.setattr(KeyringSecretStore, "_keyring", lambda _: backend)
    store = KeyringSecretStore(namespace)
    settings = ReleaseSettings()
    state = _managed_state(settings, _raise_persist_failed)
    owned_slots = (
        *_LEGACY_SLOTS,
        MANAGED_IDENTITY_ACTIVE_SEED_SECRET,
        MANAGED_IDENTITY_STAGED_SEED_SECRET,
        MANAGED_IDENTITY_ROTATION_INTENT_SECRET,
        managed_identity._ROTATION_COMMITTED_SECRET,
        key,
    )

    kernel, _ = _windows_api()
    native_wait = kernel.WaitForSingleObject
    reading = threading.Event()
    contended = threading.Event()

    def observe_reader(handle, timeout):
        if reading.is_set():
            observed = native_wait(handle, 0)
            if observed != 0x102:
                return observed
            contended.set()
        return native_wait(handle, timeout)

    monkeypatch.setattr(kernel, "WaitForSingleObject", observe_reader)

    try:
        legacy = _existing_ed_identity(settings, store)
        store.set(key, "initial-managed-key")
        with (
            ThreadPoolExecutor(max_workers=2) as executor,
            subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    child_code,
                    str(checkout / "src"),
                    writer_scope,
                    key,
                    operation,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as writer,
        ):
            try:
                ready = executor.submit(writer.stdout.readline)
                assert ready.result(timeout=6).strip() == "primary mutation pending"

                def prepare() -> ManagedIdentityBundle:
                    reading.set()
                    try:
                        observed = KeyringSecretStore(namespace).get(key)
                    finally:
                        reading.clear()
                    assert observed == expected
                    return prepare_managed_identity_rotation(state, store, legacy)

                staged = executor.submit(prepare)
                assert contended.wait(6), "provider mutation and identity read did not contend"
                assert not staged.done()
                if operation == "abandon":
                    writer.kill()
                else:
                    writer.stdin.write("continue\n")
                    writer.stdin.flush()
                _, stderr = writer.communicate(timeout=6)
                if operation != "abandon":
                    assert writer.returncode == 0, stderr
                replacement = staged.result(timeout=6)
            finally:
                if writer.poll() is None:
                    writer.kill()

        restarted = KeyringSecretStore(namespace)
        assert prepare_managed_identity_rotation(state, restarted, legacy) == replacement
        assert (
            finish_managed_identity_rotation(state, restarted, legacy, replacement) == replacement
        )
        assert load_existing_managed_identity_bundle(state, restarted) == replacement
        assert restarted.get(key) == expected
    finally:
        for slot in owned_slots:
            if store.get(slot) is not None:
                store.delete(slot)
        assert backend._read_credential(namespace) is None
        assert all(backend._read_credential(f"{slot}@{namespace}") is None for slot in owned_slots)


@pytest.mark.skipif(sys.platform != "win32", reason="uses Windows Credential Manager")
def test_settings_persistence_does_not_block_another_vault_writer(monkeypatch) -> None:
    from keyring.backends.Windows import WinVaultKeyring

    namespace = "pph-test-identity-" + uuid.uuid4().hex
    backend = WinVaultKeyring()
    monkeypatch.setattr(KeyringSecretStore, "_keyring", lambda _: backend)
    store = KeyringSecretStore(namespace)
    settings = ReleaseSettings()
    slot = OPENROUTER_BYOK_API_KEY_SECRET
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:

            def persist(_: ReleaseSettings) -> None:
                other_store = KeyringSecretStore(namespace)
                executor.submit(other_store.set, slot, "disposable-provider-key").result(timeout=6)

            active = ensure_managed_identity_bundle(_managed_state(settings, persist), store)
        assert load_existing_managed_identity_bundle(_managed_state(settings), store) == active
        assert store.get(slot) == "disposable-provider-key"
    finally:
        for owned in (slot, MANAGED_IDENTITY_ACTIVE_SEED_SECRET):
            if store.get(owned) is not None:
                store.delete(owned)
            assert backend._read_credential(f"{owned}@{namespace}") is None
        assert backend._read_credential(namespace) is None


@pytest.mark.parametrize(
    ("budget_usd", "expected_budget_line"),
    [
        (1e21, "1e+21"),
        (1.23e21, "1.23e+21"),
        (1e20, "100000000000000000000"),
        (1e-7, "1e-7"),
        (1e-6, "0.000001"),
    ],
)
def test_issue_payload_budget_encoding_matches_js_number_stringification(
    budget_usd: float,
    expected_budget_line: str,
) -> None:
    payload = canonical_issue_payload(
        installation_id="01961ad7-a7c1-7000-8000-0123456789ab",
        device_public_key="device-public-key",
        release_token="release-1",
        reason="llm_start",
        hardware_hash="hardware-hash",
        budget_usd=budget_usd,
        model="google/gemma-4-26b-a4b-it",
        signed_at="2026-04-08T06:00:45.000Z",
    )

    assert payload.splitlines()[5] == expected_budget_line.encode("utf-8")


def test_issue_payload_matches_landed_broker_field_order() -> None:
    payload = canonical_issue_payload(
        installation_id="01961ad7-a7c1-7000-8000-0123456789ab",
        device_public_key="device-public-key",
        release_token="release-1",
        hardware_hash="hardware-hash",
        reason="llm_start",
        budget_usd=1.0,
        model="google/gemma-4-26b-a4b-it",
        signed_at="2026-04-08T06:00:45.000Z",
    )

    assert payload == (
        "\n".join(
            [
                "01961ad7-a7c1-7000-8000-0123456789ab",
                "device-public-key",
                "release-1",
                "hardware-hash",
                "llm_start",
                "1",
                "google/gemma-4-26b-a4b-it",
                "2026-04-08T06:00:45.000Z",
            ]
        )
    ).encode("utf-8")


def test_discord_issue_payload_matches_landed_broker_field_order_and_hashes_code() -> None:
    code_hash = (
        base64.urlsafe_b64encode(hashlib.sha256("discord-oauth-code".encode("utf-8")).digest())
        .decode("ascii")
        .rstrip("=")
    )

    payload = canonical_discord_issue_payload(
        installation_id="01961ad7-a7c1-7000-8000-0123456789ab",
        device_public_key="device-public-key",
        state="discord-state-1",
        code="discord-oauth-code",
        redirect_uri="http://127.0.0.1:62187/discord/callback",
        hardware_hash="hardware-hash",
        hardware_hash_salt_version=7,
        app_version="2.0.0",
        reason="llm_start",
        budget_usd=0.07,
        model="google/gemma-4-26b-a4b-it",
        issue_nonce="issue-nonce-1",
        signed_at="2026-04-30T06:00:30.000Z",
    )

    assert payload == (
        "\n".join(
            [
                "POST",
                "/v1/providers/openrouter/discord/issue",
                "01961ad7-a7c1-7000-8000-0123456789ab",
                "device-public-key",
                "discord-state-1",
                code_hash,
                "http://127.0.0.1:62187/discord/callback",
                "hardware-hash",
                "7",
                "2.0.0",
                "llm_start",
                "0.07",
                "google/gemma-4-26b-a4b-it",
                "issue-nonce-1",
                "2026-04-30T06:00:30.000Z",
            ]
        )
    ).encode("utf-8")


def test_bundle_signing_matches_canonical_payload_contracts(signer) -> None:
    bundle, alg = signer
    public_key = _public_key(bundle, alg)

    verify_payload = canonical_verify_payload(
        installation_id=bundle.installation_id,
        device_public_key=bundle.device_public_key,
        challenge="challenge-123",
        challenge_expires_at="2026-04-08T06:00:00.000Z",
        hardware_hash="hardware-hash",
        app_version="2.0.0",
        signed_at="2026-04-08T06:00:30.000Z",
    )
    assert verify_payload == (
        "\n".join(
            [
                bundle.installation_id,
                bundle.device_public_key,
                "challenge-123",
                "2026-04-08T06:00:00.000Z",
                "hardware-hash",
                "2.0.0",
                "2026-04-08T06:00:30.000Z",
            ]
        )
    ).encode("utf-8")
    signed_verify = bundle.sign_verify_request(
        challenge="challenge-123",
        challenge_expires_at="2026-04-08T06:00:00.000Z",
        hardware_hash="hardware-hash",
        app_version="2.0.0",
        signed_at="2026-04-08T06:00:30.000Z",
    )
    assert "signature_alg" not in signed_verify
    _assert_proof(
        public_key, signed_verify["signature"], "POST", "/v1/trial/challenge/verify", verify_payload
    )

    status_payload = canonical_status_payload(
        installation_id=bundle.installation_id,
        timestamp="2026-04-08T06:01:00.000Z",
    )
    assert status_payload == (f"{bundle.installation_id}\n2026-04-08T06:01:00.000Z").encode("utf-8")
    signed_status = bundle.sign_status_request(timestamp="2026-04-08T06:01:00.000Z")
    assert set(signed_status) == {"installation_id", "timestamp", "signature"}
    _assert_proof(public_key, signed_status["signature"], "GET", "/v1/trial/status", status_payload)

    issue_payload = canonical_issue_payload(
        installation_id=bundle.installation_id,
        device_public_key=bundle.device_public_key,
        release_token="release-1",
        reason="llm_start",
        hardware_hash="hardware-hash",
        budget_usd=1.0,
        model="google/gemma-4-26b-a4b-it",
        signed_at="2026-04-08T06:00:45.000Z",
    )
    assert issue_payload == (
        "\n".join(
            [
                bundle.installation_id,
                bundle.device_public_key,
                "release-1",
                "hardware-hash",
                "llm_start",
                "1",
                "google/gemma-4-26b-a4b-it",
                "2026-04-08T06:00:45.000Z",
            ]
        )
    ).encode("utf-8")
    signed_issue = bundle.sign_issue_request(
        release_token="release-1",
        reason="llm_start",
        hardware_hash="hardware-hash",
        budget_usd=1.0,
        model="google/gemma-4-26b-a4b-it",
        signed_at="2026-04-08T06:00:45.000Z",
    )
    assert signed_issue["hardware_hash"] == "hardware-hash"
    assert "signature_alg" not in signed_issue
    _assert_proof(
        public_key,
        signed_issue["signature"],
        "POST",
        "/v1/providers/openrouter/issue",
        issue_payload,
    )


def test_bundle_signs_discord_issue_request_without_sending_code_hash_field(signer) -> None:
    bundle, alg = signer
    public_key = _public_key(bundle, alg)

    payload = canonical_discord_issue_payload(
        installation_id=bundle.installation_id,
        device_public_key=bundle.device_public_key,
        state="discord-state-1",
        code="discord-oauth-code",
        redirect_uri="http://127.0.0.1:62187/discord/callback",
        hardware_hash="hardware-hash",
        hardware_hash_salt_version=7,
        app_version="2.0.0",
        reason="llm_start",
        budget_usd=0.07,
        model="google/gemma-4-26b-a4b-it",
        issue_nonce="issue-nonce-1",
        signed_at="2026-04-30T06:00:30.000Z",
    )
    signed_request = bundle.sign_discord_issue_request(
        code="discord-oauth-code",
        state="discord-state-1",
        redirect_uri="http://127.0.0.1:62187/discord/callback",
        hardware_hash="hardware-hash",
        hardware_hash_salt_version=7,
        app_version="2.0.0",
        reason="llm_start",
        budget_usd=0.07,
        model="google/gemma-4-26b-a4b-it",
        issue_nonce="issue-nonce-1",
        signed_at="2026-04-30T06:00:30.000Z",
    )

    assert signed_request == {
        "code": "discord-oauth-code",
        "state": "discord-state-1",
        "installation_id": bundle.installation_id,
        "device_public_key": bundle.device_public_key,
        "redirect_uri": "http://127.0.0.1:62187/discord/callback",
        "hardware_hash": "hardware-hash",
        "hardware_hash_salt_version": 7,
        "app_version": "2.0.0",
        "reason": "llm_start",
        "budget_usd": 0.07,
        "model": "google/gemma-4-26b-a4b-it",
        "issue_nonce": "issue-nonce-1",
        "signed_at": "2026-04-30T06:00:30.000Z",
        "signature_alg": alg,
        "signature": signed_request["signature"],
    }
    assert "code_hash" not in signed_request
    _assert_proof(
        public_key,
        signed_request["signature"],
        "POST",
        "/v1/providers/openrouter/discord/issue",
        payload,
    )


def test_provisional_rotation_reconciles_without_ordinary_ed_use() -> None:
    settings = ReleaseSettings()
    store = InMemorySecretStore()
    legacy = _existing_ed_identity(settings, store)
    state = _managed_state(settings, _raise_persist_failed)
    primary = "https://new-broker.example"
    other = "https://existing-broker.example"
    current, replacement = prepare_managed_identity_rotation_for_broker(
        state, store, legacy, broker_scope=primary
    )
    assert current == legacy
    assert (
        finish_managed_identity_rotation(
            state, store, current, replacement, provisional_broker_scope=primary
        )
        == replacement
    )
    assert all(store.get(key) is None for key in _LEGACY_SLOTS)
    assert store.get(MANAGED_IDENTITY_STAGED_SEED_SECRET) is not None

    restarted = _managed_state(settings, _raise_persist_failed)
    loaded = ensure_managed_identity_bundle(restarted, store)
    assert loaded == replacement
    assert (
        prepare_managed_identity_rotation_for_broker(restarted, store, loaded, broker_scope=primary)
        is None
    )
    migration_old, migration_new = prepare_managed_identity_rotation_for_broker(
        restarted, store, loaded, broker_scope=other
    )
    assert (migration_old, migration_new) == (legacy, replacement)
    with pytest.raises(ValueError, match="requires recovery"):
        migration_old.sign_status_request(timestamp="2026-12-04T08:00:00.123Z")
    rotation = build_managed_identity_rotation_request(
        migration_old,
        migration_new,
        nonce=encode_base64url(bytes(32)),
        signed_at="2026-12-04T08:00:00.123Z",
    )
    assert rotation["old_public_key"] == legacy.device_public_key
    active_record = store.get(MANAGED_IDENTITY_ACTIVE_SEED_SECRET)
    finish_managed_identity_rotation(
        restarted, store, migration_old, migration_new, provisional_broker_scope=other
    )
    assert store.get(MANAGED_IDENTITY_ACTIVE_SEED_SECRET) == active_record
    assert (
        prepare_managed_identity_rotation_for_broker(restarted, store, loaded, broker_scope=other)
        is None
    )
    assert prepare_managed_identity_rotation_for_broker(
        restarted, store, loaded, broker_scope=primary
    ) == (legacy, replacement)

    assert (
        finish_managed_identity_rotation(restarted, store, migration_old, migration_new)
        == replacement
    )
    committed = store._items.copy()
    assert store.get(MANAGED_IDENTITY_STAGED_SEED_SECRET) is None
    assert (
        prepare_managed_identity_rotation_for_broker(
            restarted, store, loaded, broker_scope="https://another.example"
        )
        is None
    )
    assert (
        finish_managed_identity_rotation(
            restarted, store, legacy, replacement, provisional_broker_scope=primary
        )
        == replacement
    )
    assert store._items == committed


@pytest.mark.parametrize(
    "failure_slot", ["managed_identity_rotation_legacy", "managed_identity_rotation_primary"]
)
def test_provisional_write_failure_preserves_exact_pair(failure_slot: str) -> None:
    settings = ReleaseSettings()
    store = _InterruptingStore()
    legacy = _existing_ed_identity(settings, store)
    state = _managed_state(settings, _raise_persist_failed)
    primary = "https://broker.example"
    replacement = prepare_managed_identity_rotation(state, store, legacy)
    store.interrupt_set = (failure_slot, "before")
    with pytest.raises(RuntimeError, match="write interrupted"):
        finish_managed_identity_rotation(
            state, store, legacy, replacement, provisional_broker_scope=primary
        )
    assert store.get(MANAGED_DEVICE_PRIVATE_KEY_SECRET) is not None
    assert store.get(MANAGED_IDENTITY_STAGED_SEED_SECRET) is not None

    store.interrupt_set = None
    restarted = _managed_state(settings, _raise_persist_failed)
    loaded = ensure_managed_identity_bundle(restarted, store)
    assert loaded == replacement
    migration_old, migration_new = prepare_managed_identity_rotation_for_broker(
        restarted, store, loaded, broker_scope=primary
    )
    assert (migration_old, migration_new) == (legacy, replacement)
    with pytest.raises(ValueError, match="requires recovery"):
        migration_old.sign_status_request(timestamp="2026-12-04T08:00:00.123Z")
    assert (
        finish_managed_identity_rotation(
            restarted, store, migration_old, migration_new, provisional_broker_scope=primary
        )
        == replacement
    )
    assert all(store.get(key) is None for key in _LEGACY_SLOTS)
