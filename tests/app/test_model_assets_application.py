from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from puripuly_heart.app.services import model_assets
from puripuly_heart.app.services.model_assets import ModelAssetsApplication, ModelAssetsError
from puripuly_heart.app.services.model_assets_catalog import ModelAssetChoice
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_NANO_MODEL_ID,
    GIGAAM_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
    InstalledLocalSTTManifest,
    load_local_stt_asset_manifest,
)
from puripuly_heart.core.local_asr.local_stt_runtime_installer import LocalSTTRuntimeInstallError
from puripuly_heart.core.model_asset_diagnostics import model_asset_failure_diagnostics

GEMMA_ID = "gemma-test"
CHOICES = (
    ModelAssetChoice(COHERE_NANO_MODEL_ID, "Cohere Transcribe 2 Nano", "d.cohere_nano", "asr", 10),
    ModelAssetChoice(GIGAAM_MODEL_ID, "GigaAM-v4 e2e-RNN-T Q8_0", "d.gigaam", "asr", 15),
    ModelAssetChoice(LOCAL_QWEN_GPU_MODEL_ID, "Qwen GPU", "d.gpu", "asr", 20),
    ModelAssetChoice(
        GEMMA_ID,
        "Gemma",
        "d.gemma",
        "translation",
        30,
        importable=True,
        required_files=("model.gguf", "draft.gguf"),
    ),
)


class FakeProvisioning:
    def __init__(self) -> None:
        self.requests = []
        self.cancelled = []
        self.deleted = []
        self.active_backend = None
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.result = SimpleNamespace(
            cancelled=False,
            failed_model_ids=(),
            failure_codes=(),
            failure_diagnostics=None,
            recovery_diagnostics=(),
            secondary_diagnostics=(),
        )
        self.snapshot = SimpleNamespace(
            activity_for=lambda backend: object() if backend == self.active_backend else None
        )

    async def start_install(self, request, *, on_status=None):
        self.requests.append(request)
        on_status(SimpleNamespace(percent=42))
        self.started.set()
        await self.release.wait()
        return self.result

    async def cancel_install(self, backend, *, origin=None):
        self.cancelled.append((backend, origin))
        self.result = SimpleNamespace(
            cancelled=True,
            failed_model_ids=(),
            failure_codes=(),
            failure_diagnostics=None,
            recovery_diagnostics=(),
            secondary_diagnostics=(),
        )
        self.release.set()

    async def delete_model(self, model_id):
        self.deleted.append(model_id)


class FakeGemma:
    def __init__(self) -> None:
        self.installs = []
        self.deleted = []
        self.status = "missing"

    def install_state(self, model_id):
        return SimpleNamespace(status=self.status, failure_diagnostics=None)

    async def install_assets(self, **kwargs):
        self.installs.append(kwargs)
        kwargs["on_status"](SimpleNamespace(downloaded_bytes=3, total_bytes=4))
        self.status = "ready"
        return SimpleNamespace(recovery_diagnostics=(), secondary_diagnostics=())

    async def delete_assets(self, model_id):
        self.deleted.append(model_id)
        self.status = "missing"

    def cancel_assets(self, model_id):
        return True


def _service(tmp_path, *, active=frozenset()):
    provisioning = FakeProvisioning()
    gemma = FakeGemma()
    service = ModelAssetsApplication(
        provisioning=lambda: provisioning,
        gemma=lambda: gemma,
        locale=lambda: "zh-CN",
        active_model_ids=lambda: active,
        model_root=tmp_path,
        choices=CHOICES,
    )
    return service, provisioning, gemma


def _status(service, model_id):
    return service.entry(model_id).status


@pytest.mark.asyncio
async def test_entries_report_disk_integrity_without_touching_owners(tmp_path) -> None:
    service, provisioning, gemma = _service(tmp_path)
    gemma.status = "invalid"

    entries = {entry.model_id: entry for entry in await service.refresh()}

    assert entries[COHERE_NANO_MODEL_ID].status == "missing"
    assert entries[GEMMA_ID].status == "invalid"
    assert entries[GEMMA_ID].required_files == ("model.gguf", "draft.gguf")
    assert provisioning.requests == []


@pytest.mark.asyncio
async def test_gigaam_v3_install_is_not_offered_and_cannot_satisfy_v4_readiness(tmp_path):
    retired_id = "gigaam-v3-e2e-ctc-q8-0-transcribe-cpu"
    retired = tmp_path / retired_id
    retired.mkdir()
    installed = InstalledLocalSTTManifest(
        manifest_version=1,
        model_id=retired_id,
        engine="transcribe.cpp-cpu",
        install_dirname=retired_id,
        selected_source="huggingface",
        selected_revision="59717de63d50dd9dd93b3249da6ad3f2f1c4ad6b",
    )
    (retired / "installed-manifest.json").write_text(
        json.dumps(installed.to_dict()), encoding="utf-8"
    )
    (retired / "gigaam-v3-e2e-ctc-Q8_0.gguf").write_bytes(b"installed v3 model")
    service = ModelAssetsApplication(
        provisioning=lambda: None,
        gemma=lambda: None,
        locale=lambda: "en",
        model_root=tmp_path,
    )

    entries = {entry.model_id: entry for entry in await service.refresh()}

    assert retired_id not in entries
    assert entries[GIGAAM_MODEL_ID].status == "missing"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_asset", ["directory", "truncated"])
async def test_refresh_reinspects_replacement_install_and_clears_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_asset: str
) -> None:
    model_root = tmp_path / "private-model-root"
    model_root.mkdir()
    service, _provisioning, _gemma = _service(model_root)
    payload = b"synthetic model"
    canonical = load_local_stt_asset_manifest(GIGAAM_MODEL_ID)
    manifest = replace(canonical, files=(replace(canonical.files[0], size_bytes=len(payload)),))
    monkeypatch.setattr(
        model_assets,
        "load_local_stt_asset_manifest",
        lambda model_id: (
            manifest if model_id == GIGAAM_MODEL_ID else load_local_stt_asset_manifest(model_id)
        ),
    )
    chosen_source, source = next(iter(manifest.sources.items()))
    installed = InstalledLocalSTTManifest(
        manifest_version=manifest.installed_manifest_version,
        model_id=manifest.model_id,
        engine=manifest.engine,
        install_dirname=manifest.install_dirname,
        selected_source=chosen_source,
        selected_revision=source.revision,
    )
    install_dir = model_root / manifest.install_dirname
    replacement_dir = tmp_path / "replacement"
    for root in (install_dir, replacement_dir):
        root.mkdir()
        (root / manifest.installed_manifest_filename).write_text(
            json.dumps(installed.to_dict()), encoding="utf-8"
        )
        for asset in manifest.files:
            path = root / asset.relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

    await service.refresh()
    assert service.entry(GIGAAM_MODEL_ID).status == "installed"

    asset_path = replacement_dir / manifest.files[0].relative_path
    if invalid_asset == "directory":
        asset_path.unlink()
        asset_path.mkdir()
    else:
        asset_path.write_bytes(payload[:-1])
    install_dir.rename(tmp_path / "old-install")
    replacement_dir.rename(install_dir)

    await service.refresh()
    entry = service.entry(GIGAAM_MODEL_ID)
    assert entry.status == "invalid"
    assert [item.code for item in entry.secondary_diagnostics] == ["local_asr.invalid_assets"]
    assert model_root.name not in json.dumps(entry.to_dict())

    asset_path = install_dir / manifest.files[0].relative_path
    if invalid_asset == "directory":
        asset_path.rmdir()
    asset_path.write_bytes(payload)

    await service.refresh()
    entry = service.entry(GIGAAM_MODEL_ID)
    assert entry.status == "installed"
    assert entry.secondary_diagnostics == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "backend"),
    (
        (COHERE_NANO_MODEL_ID, "cpu"),
        (GIGAAM_MODEL_ID, "cpu"),
        (LOCAL_QWEN_GPU_MODEL_ID, "gpu"),
    ),
)
async def test_asr_download_reports_progress_for_the_selected_model_without_changing_settings(
    tmp_path, model_id: str, backend: str
) -> None:
    service, provisioning, _gemma = _service(tmp_path)

    task = asyncio.create_task(service.download(model_id))
    await provisioning.started.wait()

    assert _status(service, model_id) == "downloading"
    assert service.entry(model_id).progress_percent == 42
    with pytest.raises(ModelAssetsError) as busy:
        await service.download(COHERE_NANO_MODEL_ID)
    assert busy.value.failure_code == "task_busy"

    provisioning.release.set()
    await task
    request = provisioning.requests[0]
    assert (request.backend, request.explicit_gpu_intent) == (backend, backend == "gpu")
    assert request.model_ids == (model_id,)
    assert request.locale == "zh-CN" and request.preferred_source is None
    assert request.origin == "model_assets"
    assert len(provisioning.requests) == 1


@pytest.mark.asyncio
async def test_failure_is_recorded_on_the_entry_and_cleared_by_the_next_attempt(tmp_path) -> None:
    service, provisioning, _gemma = _service(tmp_path)
    provisioning.release.set()
    diagnostics = model_asset_failure_diagnostics(
        LocalSTTRuntimeInstallError("private", failure_code="connection_failed")
    )
    provisioning.result = SimpleNamespace(
        cancelled=False,
        failed_model_ids=(COHERE_NANO_MODEL_ID,),
        failure_codes=("connection_failed",),
        failure_diagnostics=diagnostics,
        recovery_diagnostics=(),
        secondary_diagnostics=(),
    )

    with pytest.raises(ModelAssetsError) as caught:
        await service.download(COHERE_NANO_MODEL_ID)

    assert caught.value.failure_code == "connection_failed"
    assert service.entry(COHERE_NANO_MODEL_ID).failure_code == "connection_failed"
    assert caught.value.failure_diagnostics is diagnostics
    assert service.entry(COHERE_NANO_MODEL_ID).failure_diagnostics is diagnostics
    provisioning.result = SimpleNamespace(
        cancelled=False,
        failed_model_ids=(),
        failure_codes=(),
        failure_diagnostics=None,
        recovery_diagnostics=(),
        secondary_diagnostics=(),
    )
    await service.download(COHERE_NANO_MODEL_ID)
    assert service.entry(COHERE_NANO_MODEL_ID).failure_code is None
    assert service.entry(COHERE_NANO_MODEL_ID).failure_diagnostics is None


@pytest.mark.asyncio
async def test_cancel_targets_the_model_assets_origin_and_is_not_reported_as_failure(
    tmp_path,
) -> None:
    service, provisioning, _gemma = _service(tmp_path)
    task = asyncio.create_task(service.download(COHERE_NANO_MODEL_ID))
    await provisioning.started.wait()

    assert await service.cancel(COHERE_NANO_MODEL_ID) is True
    with pytest.raises(ModelAssetsError) as caught:
        await task

    assert caught.value.failure_code == "cancelled"
    assert provisioning.cancelled == [("cpu", "model_assets")]
    assert service.entry(COHERE_NANO_MODEL_ID).failure_code is None
    assert not service.busy


@pytest.mark.asyncio
async def test_delete_refuses_models_in_use_and_otherwise_uses_the_owning_backend(
    tmp_path,
) -> None:
    service, provisioning, gemma = _service(tmp_path, active=frozenset({COHERE_NANO_MODEL_ID}))

    with pytest.raises(ModelAssetsError) as caught:
        await service.delete(COHERE_NANO_MODEL_ID)
    assert caught.value.failure_code == "model_in_use"
    assert provisioning.deleted == []

    gemma.status = "ready"
    entry = await service.delete(GEMMA_ID)
    assert gemma.deleted == [GEMMA_ID]
    assert entry.status == "missing"


@pytest.mark.asyncio
async def test_gemma_download_and_import_use_one_shot_sources(tmp_path) -> None:
    service, _provisioning, gemma = _service(tmp_path)

    with pytest.raises(ModelAssetsError) as missing:
        await service.import_directory(GEMMA_ID, tmp_path)
    assert missing.value.failure_code == "missing_file"
    assert gemma.installs == []

    for name in ("model.gguf", "draft.gguf"):
        (tmp_path / name).write_bytes(b"x")
    entry = await service.import_directory(GEMMA_ID, tmp_path)
    assert entry.status == "installed"
    assert gemma.installs[-1]["source"] == "local"
    assert {path.name for path in gemma.installs[-1]["files"]} == {"model.gguf", "draft.gguf"}

    await service.download(GEMMA_ID)
    assert gemma.installs[-1]["source"] is None
    assert gemma.installs[-1]["locale"] == "zh-CN"
