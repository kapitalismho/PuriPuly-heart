from __future__ import annotations

import json
import random
import struct
import sys
import tempfile
import time
import uuid
from contextlib import suppress
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA44PrivateKey, MLDSA44PublicKey

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from puripuly_heart.app.ports.managed_identity_state import ManagedIdentitySnapshot  # noqa: E402
from puripuly_heart.core import managed_identity as identity  # noqa: E402
from puripuly_heart.core.storage.secrets import (  # noqa: E402
    EncryptedFileSecretStore,
    InMemorySecretStore,
    KeyringSecretStore,
)

VALUES = ROOT / "protocol" / "values" / "identity"
ID = "01961ad7-a7c1-7000-8000-0123456789ab"
OTHER_ID = "01961ad7-a7c1-7000-8000-aaaaaaaaaaaa"
BROKER = "https://broker.example"
UNSAVED = ManagedIdentitySnapshot(
    installation_id="",
    release_token=None,
    release_token_expires_at=None,
    verified_hardware_hash=None,
    verified_hardware_hash_salt_version=None,
    active_managed_credential_ref=None,
    active_managed_expires_at=None,
    founder_letter_seen_credential_ref=None,
    local_managed_claim_sources=(),
)


class State:
    def __init__(self, saved: ManagedIdentitySnapshot) -> None:
        self.restore(saved)

    def persist(self) -> None: ...

    def snapshot(self) -> ManagedIdentitySnapshot:
        return ManagedIdentitySnapshot(**self.__dict__)

    def restore(self, saved: ManagedIdentitySnapshot) -> None:
        self.__dict__.update(asdict(saved))


def store_of(items: dict[str, str]) -> InMemorySecretStore:
    store = InMemorySecretStore()
    store._items.update(items)
    return store


def legacy_secrets(seed: int = 1, installation_id: str = ID) -> dict[str, str]:
    private = Ed25519PrivateKey.from_private_bytes(bytes([seed]) * 32)
    public = identity.encode_base64url(private.public_key().public_bytes_raw())
    return {
        identity.MANAGED_DEVICE_PRIVATE_KEY_SECRET: identity.encode_base64url(
            private.private_bytes_raw()
        ),
        identity.MANAGED_DEVICE_PUBLIC_KEY_SECRET: public,
        identity.MANAGED_IDENTITY_BINDING_SECRET: identity._managed_identity_binding_value(
            installation_id, public
        ),
    }


def seed_secrets(slot: str, seed: int = 2, retired: str = "") -> dict[str, str]:
    store = InMemorySecretStore()
    key = MLDSA44PrivateKey.from_seed_bytes(bytes([seed]) * 32)
    identity._write_seed_record(store, slot, ID, key, retired_public_key=retired)
    return dict(store._items)


def rotated(stage: str) -> dict[str, str]:
    legacy = legacy_secrets()
    public = legacy[identity.MANAGED_DEVICE_PUBLIC_KEY_SECRET]
    store = store_of(
        legacy | seed_secrets(identity.MANAGED_IDENTITY_STAGED_SEED_SECRET, retired=public)
    )
    if stage == "staged":
        return dict(store._items)
    state = State(replace(UNSAVED, installation_id=ID))
    current = identity.load_existing_managed_identity_bundle(state, store)
    replacement = identity.prepare_managed_identity_rotation(state, store, current)
    if stage != "prepared":
        identity.finish_managed_identity_rotation(
            state,
            store,
            current,
            replacement,
            provisional_broker_scope=BROKER if stage == "provisional" else None,
        )
    return dict(store._items)


def expected(saved: ManagedIdentitySnapshot, secrets: dict[str, str]) -> dict[str, str]:
    try:
        bundle = identity.ensure_managed_identity_bundle(State(saved), store_of(secrets))
    except identity._RecoveryRequired:
        return {"state": "needs_recovery"}
    if not secrets.keys() & {
        identity.MANAGED_IDENTITY_ACTIVE_SEED_SECRET,
        identity.MANAGED_DEVICE_PRIVATE_KEY_SECRET,
    }:
        return {"state": "absent"}
    return {
        "state": "ready",
        "installation_id": bundle.installation_id,
        "public_key": bundle.device_public_key,
        "algorithm": bundle.signature_alg,
    }


def states() -> list[dict]:
    known = replace(UNSAVED, installation_id=ID)
    active_slot = identity.MANAGED_IDENTITY_ACTIVE_SEED_SECRET
    staged_slot = identity.MANAGED_IDENTITY_STAGED_SEED_SECRET
    intent = identity.MANAGED_IDENTITY_ROTATION_INTENT_SECRET
    committed = identity._ROTATION_COMMITTED_SECRET
    kept = identity._ROTATION_LEGACY_SECRET
    primary = identity._ROTATION_PRIMARY_SECRET
    user_installation = identity.OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET
    legacy = legacy_secrets()
    active = seed_secrets(active_slot)
    record = active[active_slot]
    head, seed, fingerprint = record.rsplit(":", 2)
    prepared, provisional, finished = map(rotated, ("prepared", "provisional", "committed"))

    def without(secrets: dict[str, str], *names: str) -> dict[str, str]:
        return {name: value for name, value in secrets.items() if name not in names}

    cases: list[tuple[str, ManagedIdentitySnapshot, dict[str, str]]] = [
        ("nothing", UNSAVED, {}),
        ("only an own key", UNSAVED, {"openrouter_api_key": "own"}),
        ("only an installation id", known, {}),
        ("only a release token", replace(UNSAVED, release_token="release"), {}),
        ("only a claim source", replace(UNSAVED, local_managed_claim_sources=("qq",)), {}),
        (
            "only a pending installation id",
            replace(UNSAVED, pending_managed_operation_installation_id=ID),
            {},
        ),
        ("legacy", known, legacy),
        ("legacy with a padded id", replace(UNSAVED, installation_id=f" {ID} "), legacy),
        ("legacy without an id", UNSAVED, legacy),
        ("legacy with another id", replace(UNSAVED, installation_id=OTHER_ID), legacy),
        (
            "legacy with the id of a pending operation",
            replace(UNSAVED, pending_managed_operation_installation_id=ID),
            legacy,
        ),
        ("legacy with the id of the managed user", UNSAVED, legacy | {user_installation: ID}),
        ("legacy with a broken id", replace(UNSAVED, installation_id="broken"), legacy),
        (
            "legacy with a foreign private key",
            known,
            legacy
            | {
                identity.MANAGED_DEVICE_PRIVATE_KEY_SECRET: legacy_secrets(3)[
                    identity.MANAGED_DEVICE_PRIVATE_KEY_SECRET
                ]
            },
        ),
        ("legacy with a stage", known, rotated("staged")),
        ("legacy with a prepared rotation", known, prepared),
        ("prepared rotation without its stage", known, without(prepared, staged_slot)),
        ("prepared rotation with a wrong marker", known, prepared | {intent: "unknown"}),
        ("prepared rotation of another key", known, prepared | legacy_secrets(3)),
        ("stage without a legacy key", known, without(prepared, *identity._LEGACY_DEVICE_SECRETS)),
        ("stage copied to the active slot", known, prepared | {active_slot: prepared[staged_slot]}),
        ("legacy with a commit", known, legacy | {committed: finished[committed]}),
        ("active", known, active),
        ("active without a saved id", UNSAVED, active),
        ("active with another id", replace(UNSAVED, installation_id=OTHER_ID), active),
        (
            "active without a saved id beside another pending id",
            replace(UNSAVED, pending_managed_operation_installation_id=OTHER_ID),
            active,
        ),
        (
            "active without a saved id beside another user",
            UNSAVED,
            active | {user_installation: OTHER_ID},
        ),
        ("active beside another user", known, active | {user_installation: OTHER_ID}),
        ("active beside a legacy key", known, active | legacy),
        ("active beside a marker", known, active | {intent: prepared[intent]}),
        ("active of a later version", known, {active_slot: record.replace("id:2", "id:3")}),
        ("active with a wrong seed", known, {active_slot: f"{head}:{'A' * 43}:{fingerprint}"}),
        ("active with a padded seed", known, {active_slot: f"{head}:{seed}=:{fingerprint}"}),
        ("active with a wrong print", known, {active_slot: f"{head}:{seed}:{'A' * 43}"}),
        ("active with an upper-case id", known, {active_slot: record.replace(ID, ID.upper())}),
        ("active with a long tail", known, {active_slot: record + "x" * 4096}),
        ("rotated, committed", known, finished),
        ("rotated, provisional", known, provisional),
        ("rotated, provisional, without a kept key", known, without(provisional, kept)),
        ("rotated, with a wrong approval", known, provisional | {primary: "unknown"}),
        ("rotated, with a wrong commit", known, finished | {committed: "unknown"}),
        ("rotated, without a marker", known, without(finished, intent)),
        ("rotated, with a wrong marker", known, finished | {intent: "unknown"}),
    ]
    cases += [
        (f"legacy without {name}", known, without(legacy, name))
        for name in identity._LEGACY_DEVICE_SECRETS
    ]
    cases += [
        (f"only {name}", UNSAVED, {name: "kept"}) for name in identity._EXISTING_IDENTITY_SECRETS
    ]
    return [
        {
            "case": name,
            "saved": saved_values(saved),
            "secrets": secrets,
            "expected": expected(saved, secrets),
        }
        for name, saved, secrets in cases
    ]


def saved_values(saved: ManagedIdentitySnapshot) -> dict:
    values = asdict(saved)
    return {
        "installation_id": values.pop("installation_id"),
        "pending_installation_id": values.pop("pending_managed_operation_installation_id"),
        "other_traces": any(values.values()),
    }


def signatures(earlier: dict[str, str]) -> list[dict]:
    hardware = {"hardware_hash": "hardware-hash"}
    model = "google/gemma-4-26b-a4b-it"
    proofs = {
        "puri_token": {
            "app_version": "2.13.0",
            "signed_at": "2026-12-04T08:00:00.000Z",
            "nonce": identity.encode_base64url(bytes(range(32))),
        },
        "verify": {
            "challenge": "challenge-123",
            "challenge_expires_at": "2026-04-08T06:00:00.000Z",
            **hardware,
            "app_version": "2.0.0",
            "signed_at": "2026-04-08T06:00:30.000Z",
        },
        "status": {"timestamp": "2026-04-08T06:01:00.000Z"},
        "issue": {
            "release_token": "release-1",
            **hardware,
            "reason": "llm_start",
            "budget_usd": 1.0,
            "model": model,
            "signed_at": "2026-04-08T06:00:45.000Z",
        },
        "discord_issue": {
            "code": "discord-oauth-code",
            "state": "discord-state-1",
            "redirect_uri": "http://127.0.0.1:62187/discord/callback",
            **hardware,
            "hardware_hash_salt_version": 7,
            "app_version": "2.0.0",
            "reason": "llm_start",
            "budget_usd": 0.07,
            "model": model,
            "issue_nonce": "issue-nonce-1",
            "signed_at": "2026-04-30T06:00:30.000Z",
        },
    }
    signers = {
        "puri_token": "sign_puri_token_request",
        "verify": "sign_verify_request",
        "status": "sign_status_request",
        "issue": "sign_issue_request",
        "discord_issue": "sign_discord_issue_request",
    }
    result = []
    for secrets in (legacy_secrets(), seed_secrets(identity.MANAGED_IDENTITY_ACTIVE_SEED_SECRET)):
        saved = replace(UNSAVED, installation_id=ID)
        bundle = identity.ensure_managed_identity_bundle(State(saved), store_of(secrets))
        signed = []
        for kind, fields in proofs.items():
            with mock.patch.object(
                identity, "_sign_payload", wraps=identity._sign_payload
            ) as observed:
                signature = getattr(bundle, signers[kind])(**fields)["signature"]
            payload = observed.call_args.args[1]
            text = payload.decode()
            if text in earlier and still_valid(bundle, earlier[text], payload):
                signature = earlier[text]
            signed.append({"proof": {kind: fields}, "text": text, "signature": signature})
        result.append({"saved": saved_values(saved), "secrets": secrets, "signed": signed})
    return result


def still_valid(bundle: identity.ManagedIdentityBundle, signature: str, payload: bytes) -> bool:
    if bundle.signature_alg != "ml-dsa-44":
        return False
    public = identity.decode_base64url(bundle.device_public_key.partition(":")[2])
    try:
        MLDSA44PublicKey.from_public_bytes(public).verify(
            identity.decode_base64url(signature), payload, b""
        )
    except InvalidSignature:
        return False
    return True


class Interrupted(Exception): ...


class InterruptedStore(InMemorySecretStore):
    def __init__(self, items: dict[str, str], writes: int) -> None:
        super().__init__()
        self._items.update(items)
        self.writes = writes

    def _count(self) -> None:
        if self.writes == 0:
            raise Interrupted
        self.writes -= 1

    def set(self, key: str, value: str) -> None:
        self._count()
        super().set(key, value)

    def delete(self, key: str) -> None:
        self._count()
        super().delete(key)


def rotations() -> dict:
    saved = replace(UNSAVED, installation_id=ID)
    other = "https://other.example"

    def judged(secrets: dict[str, str]) -> dict:
        store = store_of(secrets)
        bundle = identity.ensure_managed_identity_bundle(State(saved), store)
        asked = {}
        for broker in (BROKER, other):
            pair = identity.prepare_managed_identity_rotation_for_broker(
                State(saved), store, bundle, broker_scope=broker
            )
            asked[broker] = pair is not None
        return {"public_key": bundle.device_public_key, "asked": asked, "secrets": store._items}

    stops = []
    for provisional in (None, BROKER, other):
        for start in ("staged", "provisional"):
            for writes in range(20):
                store = InterruptedStore(rotated(start), writes)
                state = State(saved)
                try:
                    bundle = identity.ensure_managed_identity_bundle(state, store)
                    pair = identity.prepare_managed_identity_rotation_for_broker(
                        state, store, bundle, broker_scope=other
                    )
                    identity.finish_managed_identity_rotation(
                        state, store, *pair, provisional_broker_scope=provisional
                    )
                    stopped = False
                except Interrupted:
                    stopped = True
                stops.append(
                    {
                        "start": start,
                        "provisional_for": provisional,
                        "writes": writes,
                        "stopped": stopped,
                        "secrets": dict(store._items),
                        "then": judged(store._items),
                    }
                )
                if not stopped:
                    break

    state, store = State(saved), store_of(rotated("staged"))
    pair = identity.prepare_managed_identity_rotation_for_broker(
        state,
        store,
        identity.ensure_managed_identity_bundle(state, store),
        broker_scope=BROKER,
    )
    asked = {
        "nonce": identity.encode_base64url(bytes(range(32))),
        "signed_at": "2026-12-04T08:00:00.000Z",
    }
    with mock.patch.object(identity, "_sign_payload", wraps=identity._sign_payload) as observed:
        request = identity.build_managed_identity_rotation_request(*pair, **asked)
    del request["new_signature"]
    return {
        "starts": {start: rotated(start) for start in ("staged", "provisional")},
        "request": request,
        "text": observed.call_args.args[1].decode(),
        "stops": stops,
    }


def numbers() -> list[list[str]]:
    chosen = [0.0, -0.0, 1.0, -1.5, 0.07, 0.1, 0.3, 1 / 3, 5e-324, 1.7976931348623157e308]
    chosen += [sign * 10.0**power for power in range(-9, 25) for sign in (1, -1)]
    chosen += [1.23e21, 1.23e20, 1.5e-7, 1.5e-6, 123456789012345680.0, 9007199254740993.0]
    chosen += [float("inf"), float("-inf"), float("nan")]
    source = random.Random(718)
    chosen += [struct.unpack(">d", source.randbytes(8))[0] for _ in range(200)]
    chosen += [source.uniform(0, 100) for _ in range(100)]
    return [
        [struct.pack(">d", value).hex(), identity._canonical_number_string(value)]
        for value in chosen
    ]


def encrypted_file() -> dict:
    passphrase = "exported-passphrase"
    values = {
        "openrouter_api_key": "own-key",
        "gemini_api_key": "열쇠 🔑",
        "empty": "",
        "written_ahead_of_time": "clock was wrong",
    }
    source = random.Random(718)
    with (
        tempfile.TemporaryDirectory() as directory,
        mock.patch("os.urandom", source.randbytes),
        mock.patch("time.time", return_value=1_760_000_000.0),
    ):
        path = Path(directory) / "secrets.json"
        store = EncryptedFileSecretStore(path, passphrase=passphrase)
        for name, value in values.items():
            if name == "written_ahead_of_time":
                time.time.return_value = 9_000_000_000.0
            store.set(name, value)
        file = path.read_bytes().decode()
        store.delete("openrouter_api_key")
        after_delete = path.read_bytes().decode()
    return {
        "passphrase": passphrase,
        "file": file,
        "values": values,
        "deleted": "openrouter_api_key",
        "after_delete": after_delete,
    }


def credential_manager() -> dict:
    from keyring.backends.Windows import DecodingCredential, WinVaultKeyring

    service = "puripuly-test-" + uuid.uuid4().hex
    backend = WinVaultKeyring()
    store = KeyringSecretStore(service)
    names = ("first", "second", "third")
    steps = [
        ("set", "first", "one"),
        ("set", "second", "두 번째 🔑"),
        ("set", "third", "three"),
        ("set", "first", "one again"),
        ("set", "first", "one more"),
        ("set", "second", "x" * 1280),
        ("set", "third", "x" * 1281),
        ("delete", "second", None),
        ("delete", "second", None),
        ("set", "second", ""),
        ("set", "third", "\ufeffmarked"),
        ("delete", "first", None),
        ("delete", "third", None),
        ("delete", "second", None),
    ]

    def stored(prefix: str) -> dict | None:
        found = backend._read_credential(prefix + service)
        if found is None:
            return None
        return {
            "user": found["UserName"],
            "blob": found["CredentialBlob"].hex(),
            "comment": found["Comment"],
            "persist": found["Persist"],
        }

    recorded = []
    with mock.patch.object(KeyringSecretStore, "_keyring", lambda _: KeyringModule(backend)):
        try:
            for action, name, value in steps:
                failed = False
                try:
                    store.set(name, value) if action == "set" else store.delete(name)
                except Exception:
                    failed = True
                recorded.append(
                    {
                        "action": action,
                        "name": name,
                        "value": value,
                        "failed": failed,
                        "entries": {
                            prefix: stored(prefix)
                            for prefix in ("", *(f"{name}@" for name in names))
                        },
                        "reads": {name: store.get(name) for name in names},
                    }
                )
        finally:
            for name in names:
                with suppress(Exception):
                    backend.delete_password(service, name)
    blobs = [
        b"",
        "plain".encode("utf-16-le"),
        "marked".encode("utf-16"),
        "big".encode("utf-16"),
        b"\xfe\xff" + "big".encode("utf-16-be"),
        b"odd",
        b"\x00\xd8",
        b"\x00\xd8a",
        b"\xff\xfe\x00",
    ]

    def decoded(blob: bytes) -> str | None:
        return DecodingCredential(CredentialBlob=blob).value

    texts = []
    for blob in blobs:
        try:
            text = decoded(blob)
        except UnicodeDecodeError:
            text = None
        texts.append([blob.hex(), text])
    return {"steps": recorded, "blobs": texts}


class KeyringModule:
    from keyring import errors

    def __init__(self, backend: object) -> None:
        self.get_password = backend.get_password
        self.set_password = backend.set_password
        self.delete_password = backend.delete_password


def main() -> None:
    VALUES.mkdir(parents=True, exist_ok=True)
    path = VALUES / "signatures.json"
    earlier = (
        {
            signed["text"]: signed["signature"]
            for signer in json.loads(path.read_text(encoding="utf-8"))
            for signed in signer["signed"]
        }
        if path.exists()
        else {}
    )
    for name, values in {
        "states": states(),
        "signatures": signatures(earlier),
        "rotations": rotations(),
        "numbers": numbers(),
        "encrypted-file": encrypted_file(),
        "credential-manager": credential_manager(),
    }.items():
        text = json.dumps(values, ensure_ascii=False, indent=1) + "\n"
        (VALUES / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
