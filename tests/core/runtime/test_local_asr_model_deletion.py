from __future__ import annotations

import asyncio
import json

import pytest

from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRInstallRequest
from puripuly_heart.core.local_asr.local_stt_assets import (
    FUN_ASR_NANO_MODEL_ID,
    load_local_stt_asset_manifest,
)
from puripuly_heart.core.local_asr.local_stt_runtime_installer import LocalSTTRuntimeInstallError
from tests.core.runtime.test_local_asr_provisioning import (
    MutableProvisioningBackend,
    _all_states,
    _installed,
    _owner,
    _state,
)


@pytest.mark.asyncio
async def test_delete_removes_the_install_and_republishes_integrity(tmp_path) -> None:
    backend = MutableProvisioningBackend(_all_states())
    owner = _owner(backend, model_root=tmp_path)
    install = tmp_path / load_local_stt_asset_manifest(FUN_ASR_NANO_MODEL_ID).install_dirname
    install.mkdir()
    manifest = load_local_stt_asset_manifest(FUN_ASR_NANO_MODEL_ID)
    weights = install / manifest.files[0].relative_path
    weights.write_bytes(b"weights")
    (install / manifest.installed_manifest_filename).write_text(
        json.dumps(_installed(FUN_ASR_NANO_MODEL_ID).to_dict()), encoding="utf-8"
    )
    notes = tmp_path / f"{manifest.install_dirname}.deleting-user-notes"
    notes.mkdir()
    (notes / "letter.txt").write_bytes(b"unrelated")
    try:
        await owner.inspect_cpu((FUN_ASR_NANO_MODEL_ID,))
        assert owner.snapshot.state_for(FUN_ASR_NANO_MODEL_ID).integrity == "ready"
        (install / "recording.wav").write_bytes(b"private")
        with pytest.raises(LocalSTTRuntimeInstallError) as blocked:
            await owner.delete_model(FUN_ASR_NANO_MODEL_ID)
        assert blocked.value.failure_code == "install_failed"
        assert (install / "recording.wav").read_bytes() == b"private"
        assert weights.read_bytes() == b"weights"
        (install / "recording.wav").unlink()
        backend.states[FUN_ASR_NANO_MODEL_ID] = _state("missing", FUN_ASR_NANO_MODEL_ID)

        snapshot = await owner.delete_model(FUN_ASR_NANO_MODEL_ID)

        assert not install.exists()
        assert (notes / "letter.txt").read_bytes() == b"unrelated"
        assert snapshot.state_for(FUN_ASR_NANO_MODEL_ID).integrity == "missing"
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_delete_is_refused_while_the_backend_is_installing(tmp_path) -> None:
    backend = MutableProvisioningBackend(_all_states("missing"), release_install=asyncio.Event())
    owner = _owner(backend, model_root=tmp_path)
    install = tmp_path / load_local_stt_asset_manifest(FUN_ASR_NANO_MODEL_ID).install_dirname
    install.mkdir()
    try:
        task = owner.start_install(
            LocalASRInstallRequest("cpu", (FUN_ASR_NANO_MODEL_ID,), None, "activation")
        )
        await backend.install_started.wait()

        with pytest.raises(LocalSTTRuntimeInstallError) as caught:
            await owner.delete_model(FUN_ASR_NANO_MODEL_ID)

        assert caught.value.failure_code == "task_busy"
        assert install.exists()
        backend.release_install.set()
        await task
    finally:
        await owner.close()
