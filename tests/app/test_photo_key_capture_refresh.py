from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from puripuly_heart.app.services import photo_application
from puripuly_heart.composition import application_runtime
from puripuly_heart.composition.headless_application import compose_headless_application
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    PhotoIntent,
    SecretsIntent,
)
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.core.photo.capture import PhotoCapture
from puripuly_heart.core.photo.image import PreparedPhoto
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore


async def eventually(predicate) -> None:
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.001)


class ControlledWatcher:
    def __init__(self) -> None:
        self.failure: Exception | None = None
        self.active = False
        self.starts = 0
        self.closes = 0
        self.queue: asyncio.Queue = asyncio.Queue()

    async def start(self) -> None:
        self.starts += 1
        if self.failure is not None:
            self.active = False
            raise self.failure
        self.active = True

    async def wait_capture(self) -> PhotoCapture:
        value = await self.queue.get()
        if isinstance(value, BaseException):
            raise value
        return value

    async def close(self) -> None:
        self.closes += 1
        self.active = False
        while not self.queue.empty():
            self.queue.get_nowait()

    def emit(self, capture: PhotoCapture) -> None:
        self.queue.put_nowait(capture)


def isolated_settings(path: Path, *, photo: PhotoIntent) -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            secrets=SecretsIntent(backend="encrypted_file", encrypted_file_path="secrets.json"),
            osc=replace(settings.intent.osc, connection_mode="off"),
            photo=photo,
            telemetry=replace(settings.intent.telemetry, enabled=False),
        ),
    )
    path.write_text(json.dumps(to_dict(settings)), encoding="utf-8")


def install_watcher(monkeypatch, watcher: ControlledWatcher) -> None:
    monkeypatch.setattr(photo_application, "PhotoCaptureWatcher", lambda: watcher)


async def submit(control, command: str, arguments: dict, request_id: str, **extra) -> dict:
    admitted = await control.submit(command, arguments, request_id=request_id, **extra)
    result = await control.wait(admitted["operation_id"], timeout=10)
    assert result["terminal"] is True
    return result


@pytest.mark.asyncio
async def test_photo_key_set_and_delete_report_committed_storage_when_capture_refresh_fails(
    tmp_path, monkeypatch
) -> None:
    passphrase = "isolated-test-passphrase"
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", passphrase)
    secret_value = "synthetic-photo-key-must-not-leak"
    watcher = ControlledWatcher()
    watcher.failure = PermissionError(13, f"controlled watcher failure {secret_value}")
    install_watcher(monkeypatch, watcher)
    path = tmp_path / "settings.json"
    isolated_settings(path, photo=PhotoIntent(route="custom", model="my-alias"))

    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("photo-key-capture-failure")
        before = (await control.query("settings.current", {}))["revision"]

        saved = await submit(
            control,
            "secrets.set",
            {"name": "photo_api_key", "value": secret_value},
            "photo-key-set",
        )
        assert saved["status"] == "degraded"
        assert "error" not in saved
        assert saved["revision"] == before + 1
        transaction = saved["transaction"]
        assert transaction["status"] == "settings_commit_success_runtime_degraded"
        diagnostic = transaction["diagnostics"]
        assert diagnostic["code"] == "photo_capture_unavailable"
        assert diagnostic["fields"]["action"] == "set"
        assert diagnostic["fields"]["secret_write_succeeded"] is True
        assert diagnostic["fields"]["exception_class"] == "PermissionError"
        assert diagnostic["fields"]["errno"] == 13
        assert secret_value not in json.dumps(saved)
        assert (await control.query("secrets.presence", {}))["presence"]["photo_api_key"] is True
        history = await control.query(
            "diagnostics.history", {"operation_id": saved["operation_id"]}
        )
        assert [record["code"] for record in history["records"]] == ["photo_capture_unavailable"]
        assert secret_value not in json.dumps(history)
        assert watcher.active is False

        stale = await submit(
            control,
            "secrets.delete",
            {"name": "photo_api_key"},
            "photo-key-stale-delete",
            expected_revision=before,
        )
        assert stale["status"] == "rejected"
        assert stale["error"]["code"] == "revision_conflict"
        assert (await control.query("secrets.presence", {}))["presence"]["photo_api_key"] is True
    finally:
        await app.stop()

    restarted = compose_headless_application(path)
    try:
        await restarted.start()
        restored_control = restarted.control()
        restored_control.bind_instance("photo-key-restarted-present")
        assert (await restored_control.query("secrets.presence", {}))["presence"]["photo_api_key"]
        deleted = await submit(
            restored_control,
            "secrets.delete",
            {"name": "photo_api_key"},
            "photo-key-delete",
        )
        assert deleted["status"] == "degraded"
        delete_transaction = deleted["transaction"]
        assert delete_transaction["status"] == "settings_commit_success_runtime_degraded"
        assert delete_transaction["diagnostics"]["code"] == "photo_capture_unavailable"
        assert delete_transaction["diagnostics"]["fields"]["action"] == "clear"
        assert delete_transaction["diagnostics"]["fields"]["secret_write_succeeded"] is True
        assert secret_value not in json.dumps(deleted)
        assert (await restored_control.query("secrets.presence", {}))["presence"][
            "photo_api_key"
        ] is False
    finally:
        await restarted.stop()

    after_delete = compose_headless_application(path)
    try:
        await after_delete.start()
        final_control = after_delete.control()
        final_control.bind_instance("photo-key-restarted-absent")
        assert (await final_control.query("secrets.presence", {}))["presence"][
            "photo_api_key"
        ] is False
        store = EncryptedFileSecretStore(tmp_path / "secrets.json", passphrase=passphrase)
        assert store.get("photo_api_key") is None
    finally:
        await after_delete.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("photo_enabled", "watcher_failure", "expected_starts"),
    [(True, None, 1), (False, PermissionError(13, "controlled"), 0)],
    ids=["healthy-watcher", "capture-disabled"],
)
async def test_photo_key_change_applies_with_healthy_watcher_and_capture_disabled(
    tmp_path, monkeypatch, photo_enabled, watcher_failure, expected_starts
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    watcher = ControlledWatcher()
    watcher.failure = watcher_failure
    install_watcher(monkeypatch, watcher)
    path = tmp_path / "settings.json"
    isolated_settings(
        path,
        photo=PhotoIntent(enabled=photo_enabled, route="custom", model="my-alias"),
    )
    secret_value = "synthetic-healthy-photo-key"
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance(f"photo-key-{photo_enabled}-{expected_starts}")
        if expected_starts == 0:
            assert watcher.starts == 0
        else:
            assert watcher.starts >= expected_starts

        saved = await submit(
            control,
            "secrets.set",
            {"name": "photo_api_key", "value": secret_value},
            "photo-key-set",
        )
        assert saved["status"] == "applied"
        assert saved["transaction"]["status"] == "settings_commit_success_runtime_applied"
        assert saved["transaction"]["diagnostics"] is None
        assert secret_value not in json.dumps(saved)
        assert (await control.query("secrets.presence", {}))["presence"]["photo_api_key"] is True

        deleted = await submit(
            control,
            "secrets.delete",
            {"name": "photo_api_key"},
            "photo-key-delete",
        )
        assert deleted["status"] == "applied"
        assert deleted["transaction"]["status"] == "settings_commit_success_runtime_applied"
        assert deleted["transaction"]["diagnostics"] is None
        assert (await control.query("secrets.presence", {}))["presence"]["photo_api_key"] is False
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_photo_key_storage_write_failure_reports_persistence_failed(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    watcher = ControlledWatcher()
    install_watcher(monkeypatch, watcher)

    def fail_set(_self, _key, _value):
        raise PermissionError(13, "controlled storage write failure")

    monkeypatch.setattr(EncryptedFileSecretStore, "set", fail_set)
    path = tmp_path / "settings.json"
    isolated_settings(
        path,
        photo=PhotoIntent(enabled=False, route="custom", model="my-alias"),
    )
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("photo-key-storage-failure")
        failed = await submit(
            control,
            "secrets.set",
            {"name": "photo_api_key", "value": "synthetic-storage-failure-key"},
            "photo-key-storage-failure",
        )
        assert failed["status"] == "persistence_failed"
        assert failed["transaction"]["status"] == "secret_write_failed"
        diagnostic = failed["transaction"]["diagnostics"]
        assert diagnostic["code"] == "secret_write_failed"
        assert diagnostic["disposition"] == "failed"
        assert diagnostic["fields"]["action"] == "set"
        assert diagnostic["fields"]["secret_write_succeeded"] is False
        assert diagnostic["fields"]["exception_class"] == "PermissionError"
        assert diagnostic["fields"]["errno"] == 13
        assert "synthetic-storage-failure-key" not in json.dumps(failed)
        history = await control.query(
            "diagnostics.history", {"operation_id": failed["operation_id"]}
        )
        assert any(
            record["code"] == "secret_write_failed" and record["disposition"] == "failed"
            for record in history["records"]
        )
        assert (await control.query("secrets.presence", {}))["presence"]["photo_api_key"] is False
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_photo_key_rotation_retires_offer_and_fresh_pull_uses_saved_credential(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    saved_key = "synthetic-rotated-photo-key"
    initial_key = "synthetic-initial-photo-key"
    requests: list[dict] = []
    old_request_seen = asyncio.Event()
    release_old_request = asyncio.Event()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            headers = {}
            for line in lines[1:]:
                if not line:
                    continue
                name, _, value = line.partition(":")
                headers[name.strip().lower()] = value.strip()
            body = await reader.readexactly(int(headers.get("content-length", "0")))
            requests.append({"headers": headers, "body": json.loads(body)})
            if len(requests) == 1:
                old_request_seen.set()
                await release_old_request.wait()
                return
            content = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "blocks": [
                                            {
                                                "bbox_2d": [146, 62, 225, 275],
                                                "source": "NORTH",
                                                "translation": "translated",
                                            }
                                        ]
                                    }
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                + str(len(content)).encode()
                + b"\r\nConnection: close\r\n\r\n"
                + content
            )
            await writer.drain()
        except ConnectionError, OSError:
            pass
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError, OSError):
                await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    watcher = ControlledWatcher()
    install_watcher(monkeypatch, watcher)
    owners = []
    owner_type = application_runtime.PhotoApplicationOwner

    class RecordingOwner(owner_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            owners.append(self)

    monkeypatch.setattr(application_runtime, "PhotoApplicationOwner", RecordingOwner)
    path = tmp_path / "settings.json"
    isolated_settings(
        path,
        photo=PhotoIntent(
            route="custom",
            base_url=f"http://127.0.0.1:{port}/v1",
            model="my-alias",
            coordinates="normalized_xyxy",
        ),
    )
    photos = tmp_path / "photos"
    photos.mkdir()
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("photo-key-rotation")
        owner = owners[-1]
        owner.supervisor.start = AsyncMock()
        owner.supervisor.close = AsyncMock()

        async def prepare(photo_id, attempt_id, source, directory, *, expected_file_id):
            snapshot = directory / "source.png"
            snapshot.write_bytes(b"snapshot")
            return PreparedPhoto("jpeg-base64", snapshot, 600, 600, 1, 0, 0, 0)

        owner.lifecycle._prepare = prepare

        initial = await submit(
            control,
            "secrets.set",
            {"name": "photo_api_key", "value": initial_key},
            "photo-key-initial",
        )
        assert initial["status"] == "applied"

        first_path = photos / "first.png"
        first_path.write_bytes(b"first-photo")
        first_status = first_path.stat()
        watcher.emit(
            PhotoCapture(
                first_path,
                first_status.st_size,
                (first_status.st_dev, first_status.st_ino),
                1_234_000_000,
                asyncio.get_running_loop().time(),
            )
        )
        await eventually(
            lambda: owner.lifecycle.snapshot["photo"] is not None
            and owner.supervisor.start.await_count == 1
        )
        old_photo = owner.lifecycle.snapshot["photo"]
        old_identity = owner.lifecycle._current.route.identity
        assert owner.lifecycle.pull(old_photo["photo_id"], "before-rotation") is True
        await asyncio.wait_for(old_request_seen.wait(), timeout=5)
        assert len(requests) == 1
        assert requests[0]["headers"]["authorization"] == f"Bearer {initial_key}"

        rotated = await submit(
            control,
            "secrets.set",
            {"name": "photo_api_key", "value": saved_key},
            "photo-key-rotate",
        )
        assert rotated["status"] == "applied"
        assert owner.lifecycle.snapshot["photo"] is None
        assert owner.lifecycle.pull(old_photo["photo_id"], "late") is False
        assert len(requests) == 1
        release_old_request.set()

        fresh_path = photos / "fresh.png"
        fresh_path.write_bytes(b"fresh-photo")
        fresh_status = fresh_path.stat()
        watcher.emit(
            PhotoCapture(
                fresh_path,
                fresh_status.st_size,
                (fresh_status.st_dev, fresh_status.st_ino),
                1_234_000_001,
                asyncio.get_running_loop().time(),
            )
        )
        await eventually(
            lambda: owner.lifecycle.snapshot["photo"] is not None
            and owner.supervisor.start.await_count == 2
        )
        fresh_photo = owner.lifecycle.snapshot["photo"]
        assert fresh_photo["photo_id"] != old_photo["photo_id"]
        assert owner.lifecycle._current.route.identity != old_identity
        assert owner.lifecycle.pull(fresh_photo["photo_id"], "authorized") is True
        await eventually(lambda: owner.lifecycle.snapshot["photo"]["phase"] == "completed")
        assert owner.lifecycle.snapshot["photo"]["blocks"][0]["translation"] == "translated"
        assert len(requests) == 2
        assert requests[1]["headers"]["authorization"] == f"Bearer {saved_key}"
        assert requests[1]["body"]["model"] == "my-alias"
        assert saved_key not in json.dumps(rotated)
    finally:
        release_old_request.set()
        await app.stop()
        server.close()
        await server.wait_closed()
