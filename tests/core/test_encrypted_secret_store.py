from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from time import monotonic

import pytest

from puripuly_heart.core.storage import secrets
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore
from tests.helpers.paths import REPO_ROOT


def test_retained_stores_observe_new_keys_rotations_and_deletions(tmp_path: Path) -> None:
    path = tmp_path / "secrets.json"
    retained = EncryptedFileSecretStore(path, passphrase="synthetic")
    writer = EncryptedFileSecretStore(path, passphrase="synthetic")
    writer.set("openrouter_managed_qq_api_key", "managed-new")
    assert retained.get("openrouter_managed_qq_api_key") == "managed-new"
    writer.set("openrouter_managed_qq_api_key", "managed-rotated")
    assert retained.get("openrouter_managed_qq_api_key") == "managed-rotated"
    writer.delete("openrouter_managed_qq_api_key")
    assert retained.get("openrouter_managed_qq_api_key") is None


def test_stale_writer_and_deleter_preserve_new_managed_authority(tmp_path: Path) -> None:
    path = tmp_path / "secrets.json"
    older = EncryptedFileSecretStore(path, passphrase="synthetic")
    older.set("unrelated", "keep")
    older.set("obsolete", "remove")
    newer = EncryptedFileSecretStore(path, passphrase="synthetic")
    expected = {
        "openrouter_managed_qq_api_key": "managed-new",
        "openrouter_managed_qq_delivery_ack_token": "ack-new",
        "openrouter_managed_operation_resume_token": "resume-new",
        "unrelated": "keep",
        "chatgpt_refresh_token": "rotated",
    }
    for key, value in expected.items():
        if key.startswith("openrouter_"):
            newer.set(key, value)
    older.set("chatgpt_refresh_token", "rotated")
    older.delete("obsolete")
    reloaded = EncryptedFileSecretStore(path, passphrase="synthetic")
    assert {key: reloaded.get(key) for key in expected} == expected
    assert reloaded.get("obsolete") is None


def test_creation_serializes_salt_selection_across_instances(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "secrets.json"
    writing = threading.Event()
    release = threading.Event()
    attempted = threading.Event()
    original = secrets._atomic_write_json

    def gated_write(target: Path, data: object) -> None:
        if threading.current_thread().name.startswith("first"):
            writing.set()
            assert release.wait(10)
        original(target, data)

    def second_open() -> EncryptedFileSecretStore:
        attempted.set()
        return EncryptedFileSecretStore(path, passphrase="synthetic")

    monkeypatch.setattr(secrets, "_atomic_write_json", gated_write)
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="first") as first_pool,
        ThreadPoolExecutor(max_workers=1) as second_pool,
    ):
        opening = first_pool.submit(EncryptedFileSecretStore, path, passphrase="synthetic")
        try:
            assert writing.wait(10)
            other_opening = second_pool.submit(second_open)
            assert attempted.wait(10)
            with pytest.raises(TimeoutError):
                other_opening.result(timeout=0.1)
        finally:
            release.set()
        first = opening.result(timeout=10)
        second = other_opening.result(timeout=10)
    first.set("discord", "first-secret")
    second.set("qq", "second-secret")
    fresh = EncryptedFileSecretStore(path, passphrase="synthetic")
    assert fresh.get("discord") == "first-secret"
    assert fresh.get("qq") == "second-secret"


def test_overlapping_instances_serialize_read_modify_replace(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "secrets.json"
    first = EncryptedFileSecretStore(path, passphrase="synthetic")
    second = EncryptedFileSecretStore(path, passphrase="synthetic")
    first.set("unrelated", "keep")
    writing = threading.Event()
    release = threading.Event()
    attempted = threading.Event()
    original = secrets._atomic_write_json

    def gated_write(target: Path, data: object) -> None:
        if threading.current_thread().name.startswith("first"):
            writing.set()
            assert release.wait(10)
        original(target, data)

    def second_write() -> None:
        attempted.set()
        second.set("resume", "resume-new")

    monkeypatch.setattr(secrets, "_atomic_write_json", gated_write)
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="first") as first_pool,
        ThreadPoolExecutor(max_workers=1) as second_pool,
    ):
        pending_first = first_pool.submit(first.set, "managed", "managed-new")
        try:
            assert writing.wait(10)
            pending_second = second_pool.submit(second_write)
            assert attempted.wait(10)
            with pytest.raises(TimeoutError):
                pending_second.result(timeout=0.1)
        finally:
            release.set()
        pending_first.result(timeout=10)
        pending_second.result(timeout=10)
    reloaded = EncryptedFileSecretStore(path, passphrase="synthetic")
    assert reloaded.get("managed") == "managed-new"
    assert reloaded.get("resume") == "resume-new"
    assert reloaded.get("unrelated") == "keep"


_PROCESS_WRITER = """
import json
import sys
from pathlib import Path
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore

path, prefix = sys.argv[1:]
print("ready", flush=True)
sys.stdin.readline()
store = EncryptedFileSecretStore(Path(path), passphrase="synthetic")
print("opened", flush=True)
sys.stdin.readline()
for index in range(12):
    store.set(f"{prefix}-{index}", f"value-{prefix}-{index}")
store.set(f"{prefix}-obsolete", "remove")
store.delete(f"{prefix}-obsolete")
print(json.dumps({"salt": json.loads(Path(path).read_text())["salt"]}), flush=True)
"""


@pytest.mark.parametrize("preexisting", [False, True])
def test_concurrent_process_creation_and_mutation_survive_fresh_process_reload(
    tmp_path: Path, preexisting: bool
) -> None:
    path = tmp_path / "secrets.json"
    if preexisting:
        initial = EncryptedFileSecretStore(path, passphrase="synthetic")
        initial.set("unrelated", "keep")
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    children: dict[str, subprocess.Popen[str]] = {}
    readers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="secret-store-readiness")
    failure: BaseException | None = None
    try:
        for prefix in ("discord", "qq", "chatgpt"):
            children[prefix] = subprocess.Popen(
                [sys.executable, "-c", _PROCESS_WRITER, str(path), prefix],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            )
        for phase, command in (("ready", "open\n"), ("opened", "write\n")):
            deadline = monotonic() + 30
            for prefix, child in children.items():
                reading = readers.submit(child.stdout.readline)
                try:
                    line = reading.result(timeout=max(0, deadline - monotonic()))
                except TimeoutError as error:
                    raise AssertionError(
                        f"{prefix} child (pid {child.pid}) timed out waiting for {phase!r} "
                        "within 30s"
                    ) from error
                assert line.strip() == phase, (
                    f"{prefix} child (pid {child.pid}) expected {phase!r}, "
                    f"received {line!r}; returncode={child.poll()}"
                )
            for child in children.values():
                child.stdin.write(command)
                child.stdin.flush()
        salts = []
        for prefix, child in children.items():
            stdout, stderr = child.communicate(timeout=30)
            assert child.returncode == 0, f"{prefix} child (pid {child.pid}): {stderr}"
            salts.append(json.loads(stdout)["salt"])
        assert len(set(salts)) == 1
        expected = {
            f"{prefix}-{index}": f"value-{prefix}-{index}"
            for prefix in ("discord", "qq", "chatgpt")
            for index in range(12)
        }
        if preexisting:
            expected["unrelated"] = "keep"
        reload_code = """
import json
import sys
from pathlib import Path
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore
store = EncryptedFileSecretStore(Path(sys.argv[1]), passphrase="synthetic")
keys = json.loads(sys.argv[2])
print(json.dumps({key: store.get(key) for key in keys}))
"""
        keys = [*expected, *(f"{prefix}-obsolete" for prefix in ("discord", "qq", "chatgpt"))]
        reloaded = subprocess.run(
            [sys.executable, "-c", reload_code, str(path), json.dumps(keys)],
            capture_output=True,
            text=True,
            env=environment,
            timeout=30,
            check=True,
        )
        assert json.loads(reloaded.stdout) == {
            **expected,
            "discord-obsolete": None,
            "qq-obsolete": None,
            "chatgpt-obsolete": None,
        }
    except BaseException as error:
        failure = error
        raise
    finally:
        cleanup_errors = []
        for prefix, child in children.items():
            try:
                if child.poll() is None:
                    child.kill()
            except Exception as error:
                cleanup_errors.append(f"{prefix} kill: {error!r}")
        try:
            readers.shutdown(wait=True)
        except Exception as error:
            cleanup_errors.append(f"readers shutdown: {error!r}")
        for prefix, child in children.items():
            try:
                stdout, stderr = child.communicate(timeout=10)
                if failure is not None:
                    failure.add_note(
                        f"{prefix} child (pid {child.pid}, returncode={child.returncode}): "
                        f"stdout={stdout!r}; stderr={stderr!r}"
                    )
            except Exception as error:
                cleanup_errors.append(f"{prefix} drain: {error!r}")
            finally:
                try:
                    child.wait(timeout=10)
                except Exception as error:
                    cleanup_errors.append(f"{prefix} reap: {error!r}")
                for stream in (child.stdin, child.stdout, child.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception as error:
                            cleanup_errors.append(f"{prefix} close: {error!r}")
        if cleanup_errors:
            message = "Child cleanup failed:\n" + "\n".join(cleanup_errors)
            if failure is None:
                raise AssertionError(message)
            failure.add_note(message)


@pytest.mark.parametrize("operation", ["get", "set", "delete", "migrate"])
def test_retained_store_rejects_changed_salt_without_touching_replacement(
    tmp_path: Path, operation: str
) -> None:
    path = tmp_path / "secrets.json"
    retained = EncryptedFileSecretStore(path, passphrase="synthetic")
    replacement_path = tmp_path / "replacement.json"
    replacement = EncryptedFileSecretStore(replacement_path, passphrase="synthetic")
    replacement.set("managed", "replacement-secret")
    replacement_path.replace(path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="salt changed"):
        if operation == "set":
            retained.set("managed", "old-instance")
        elif operation == "migrate":
            retained._migrate_gemini_api_key()
        else:
            getattr(retained, operation)("managed")
    assert path.read_bytes() == before
    assert EncryptedFileSecretStore(path, passphrase="synthetic").get("managed") == (
        "replacement-secret"
    )


@pytest.mark.parametrize("operation", ["get", "set", "delete"])
@pytest.mark.parametrize("damage", ["missing", "malformed"])
def test_read_failures_are_not_missing_secrets_or_permission_to_overwrite(
    tmp_path: Path, operation: str, damage: str
) -> None:
    path = tmp_path / "secrets.json"
    store = EncryptedFileSecretStore(path, passphrase="synthetic")
    store.set("managed", "keep")
    if damage == "missing":
        path.unlink()
        expected_error = FileNotFoundError
    else:
        path.write_text("not-json", encoding="utf-8")
        expected_error = json.JSONDecodeError
    with pytest.raises(expected_error):
        if operation == "set":
            store.set("managed", "replacement")
        else:
            getattr(store, operation)("managed")
    if damage == "missing":
        assert not path.exists()
    else:
        assert path.read_text(encoding="utf-8") == "not-json"


def test_failed_atomic_replace_preserves_contents_and_allows_retry(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "secrets.json"
    store = EncryptedFileSecretStore(path, passphrase="synthetic")
    store.set("unrelated", "keep")
    before = path.read_bytes()
    original = Path.replace

    def denied(source: Path, target: Path) -> Path:
        raise PermissionError("synthetic replacement failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "replace", denied)
        with pytest.raises(PermissionError):
            store.set("managed", "new")
    assert path.read_bytes() == before
    assert not path.with_suffix(".json.tmp").exists()
    assert Path.replace is original
    store.set("managed", "new")
    assert store.get("managed") == "new"
    assert store.get("unrelated") == "keep"


@pytest.mark.parametrize("concurrent_key", ["unrelated", "gemini_api_key"])
def test_gemini_migration_serializes_persistence_cleanup_and_other_instances(
    tmp_path: Path, monkeypatch, concurrent_key: str
) -> None:
    path = tmp_path / "secrets.json"
    migrating = EncryptedFileSecretStore(path, passphrase="synthetic")
    migrating.set("gemini_transcribe_api_key", "synthetic-stt")
    migrating.set("google_api_key", "synthetic-retired")
    migrating.set("unrelated", "synthetic-unrelated")
    retained = EncryptedFileSecretStore(path, passphrase="synthetic")
    writing = threading.Event()
    release = threading.Event()
    attempted = threading.Event()
    original = secrets._atomic_write_json

    def gated_write(target: Path, data: object) -> None:
        if threading.current_thread().name.startswith("migration"):
            if "gemini_transcribe_api_key" in data["items"]:
                writing.set()
                assert release.wait(10)
        original(target, data)

    def concurrent_write() -> None:
        attempted.set()
        retained.set(concurrent_key, "synthetic-concurrent")

    monkeypatch.setattr(secrets, "_atomic_write_json", gated_write)
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="migration") as migrating_pool,
        ThreadPoolExecutor(max_workers=1) as writing_pool,
    ):
        migration = migrating_pool.submit(migrating._migrate_gemini_api_key)
        try:
            assert writing.wait(10)
            other_write = writing_pool.submit(concurrent_write)
            assert attempted.wait(10)
            with pytest.raises(TimeoutError):
                other_write.result(timeout=0.1)
        finally:
            release.set()
        migration.result(timeout=10)
        other_write.result(timeout=10)

    fresh = EncryptedFileSecretStore(path, passphrase="synthetic")
    expected = {
        "gemini_api_key": "synthetic-stt",
        "unrelated": "synthetic-unrelated",
        concurrent_key: "synthetic-concurrent",
    }
    for store in (migrating, retained, fresh):
        assert {key: store.get(key) for key in expected} == expected
        assert store.get("gemini_transcribe_api_key") is None
        assert store.get("google_api_key") is None


def test_failed_write_retains_cleanup_cause_without_replacing_primary(tmp_path, monkeypatch):
    path = tmp_path / "secrets.json"
    store = EncryptedFileSecretStore(path, passphrase="synthetic")
    store.set("unrelated", "keep")
    before = path.read_bytes()
    original_unlink = Path.unlink
    write_failure = PermissionError(13, "synthetic-private-path")

    def deny_replace(_source, _target):
        raise write_failure

    def deny_cleanup(candidate, *args, **kwargs):
        if candidate.suffix == ".tmp":
            raise OSError(5, "synthetic-private-cleanup-path")
        return original_unlink(candidate, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "replace", deny_replace)
        scoped.setattr(Path, "unlink", deny_cleanup)
        with pytest.raises(PermissionError) as raised:
            store.set("managed", "synthetic-private-key")

    assert raised.value is write_failure
    assert raised.value.diagnostics.fields["errno"] == 13
    assert raised.value.diagnostics.causes[-1].fields["errno"] == 5
    assert raised.value.diagnostics.causes[-1].code == "secret_cleanup_failed"
    assert path.read_bytes() == before
    assert "synthetic-private" not in repr(raised.value.diagnostics)
    path.with_suffix(".json.tmp").unlink(missing_ok=True)


V1_FIXTURE_PATH = (
    REPO_ROOT / "tests" / "config" / "fixtures" / "secret_store_encrypted_file_v1.json"
)
V1_FIXTURE_PASSPHRASE = "fixture-passphrase-not-secret"
V1_FIXTURE_SALT_B64 = "dm5leHQtZ2F0ZTAtc2FsdA=="
V1_FIXTURE_ITEM_KEYS = ("google_api_key", "alibaba_api_key")
V1_FIXTURE_EXPECTED_VALUES = {
    "google_api_key": "fixture-google-api-key",
    "alibaba_api_key": "fixture-legacy-alibaba-api-key",
}


def test_secret_store_encrypted_file_fixture_decrypts_and_freezes_wire_format(
    tmp_path: Path,
) -> None:
    fixture_path = tmp_path / "golden-secrets.json"
    shutil.copyfile(V1_FIXTURE_PATH, fixture_path)
    raw_fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    assert tuple(raw_fixture) == ("version", "salt", "items")
    assert raw_fixture["version"] == 1
    assert raw_fixture["salt"] == V1_FIXTURE_SALT_B64
    assert len(base64.b64decode(raw_fixture["salt"])) == 16
    assert tuple(raw_fixture["items"]) == V1_FIXTURE_ITEM_KEYS
    assert all(
        isinstance(token, str) and token.startswith("gAAAAA")
        for token in raw_fixture["items"].values()
    )

    rendered_fixture = json.dumps(raw_fixture, ensure_ascii=False)
    for raw_secret in V1_FIXTURE_EXPECTED_VALUES.values():
        assert raw_secret not in rendered_fixture

    store = EncryptedFileSecretStore(fixture_path, passphrase=V1_FIXTURE_PASSPHRASE)
    assert {key: store.get(key) for key in V1_FIXTURE_ITEM_KEYS} == V1_FIXTURE_EXPECTED_VALUES

    wrong = EncryptedFileSecretStore(fixture_path, passphrase="wrong-fixture-passphrase")
    with pytest.raises(ValueError, match="invalid passphrase"):
        wrong.get(V1_FIXTURE_ITEM_KEYS[0])

    working_path = tmp_path / "secrets.json"
    shutil.copyfile(fixture_path, working_path)
    working = EncryptedFileSecretStore(working_path, passphrase=V1_FIXTURE_PASSPHRASE)
    working.set("deepseek_api_key", "fixture-deepseek-api-key")
    updated = json.loads(working_path.read_text(encoding="utf-8"))

    assert updated["version"] == raw_fixture["version"]
    assert updated["salt"] == raw_fixture["salt"]
    assert set(updated["items"]) == {*V1_FIXTURE_ITEM_KEYS, "deepseek_api_key"}
    assert "fixture-deepseek-api-key" not in json.dumps(updated, ensure_ascii=False)
    assert working.get("deepseek_api_key") == "fixture-deepseek-api-key"
    reloaded = EncryptedFileSecretStore(working_path, passphrase=V1_FIXTURE_PASSPHRASE)
    assert {key: reloaded.get(key) for key in V1_FIXTURE_ITEM_KEYS} == V1_FIXTURE_EXPECTED_VALUES
    assert reloaded.get("deepseek_api_key") == "fixture-deepseek-api-key"
    assert V1_FIXTURE_PATH.read_bytes() == fixture_path.read_bytes()
