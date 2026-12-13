from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from puripuly_heart.core.local_asr import retired_cpu_assets as retirement_module
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_NANO_MODEL_ID,
    FUN_ASR_NANO_MODEL_ID,
    GIGAAM_MODEL_ID,
    KANARIA_JAPANESE_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
    load_local_stt_asset_manifest,
)
from puripuly_heart.core.local_asr.local_stt_runtime_installer import (
    LocalSTTProvisioningLease,
    LocalSTTRuntimeInstallError,
    ensure_local_stt_installed,
)
from puripuly_heart.core.local_asr.local_stt_transfer_scratch import TransferScratch
from puripuly_heart.core.local_asr.retired_cpu_assets import cleanup_retired_cpu_asr_assets

OLD_QWEN = "qwen3-asr-0.6b-int8-sherpa"
OLD_PARAKEET = "parakeet-tdt-0.6b-v3-int8-sherpa"
OLD_PARAKEET_JAPANESE = "parakeet-tdt-ctc-0.6b-ja-int8-sherpa"
OLD_ORUKEET = "orukeet-q8-0-transcribe-cpu"
OLD_GIGAAM = "gigaam-v3-e2e-ctc-q8-0-transcribe-cpu"
OLD_GRANITE = "granite-speech-5.0-470m-turboctc-multilingual-q8-0-transcribe-cpu"
OLD_FUN_ASR_MLT = "fun-asr-mlt-nano-2512-q8-0-transcribe-cpu"
OLD_TRANSCRIBE_CPP = (OLD_ORUKEET, OLD_GIGAAM, OLD_GRANITE, OLD_FUN_ASR_MLT)


def _payload_relative_path(model_id: str) -> str:
    if model_id == OLD_GIGAAM:
        return "gigaam-v3-e2e-ctc-Q8_0.gguf"
    if model_id == OLD_GRANITE:
        return "granite-speech-5.0-470m-turboctc-multilingual-Q8_0.gguf"
    if model_id == OLD_FUN_ASR_MLT:
        return "Fun-ASR-MLT-Nano-2512-Q8_0.gguf"
    if model_id == OLD_PARAKEET_JAPANESE:
        return "model.int8.onnx"
    return "transcribe-cpp/orukeet-Q8_0.gguf" if model_id == OLD_ORUKEET else "decoder.int8.onnx"


def _seed(root: Path, model_id: str, suffix: str = "") -> Path:
    directory = root / f"{model_id}{suffix}"
    directory.mkdir(parents=True)
    (directory / "installed-manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "model_id": model_id,
                "engine": (
                    "transcribe.cpp-cpu" if model_id in OLD_TRANSCRIBE_CPP else "sherpa-onnx"
                ),
                "install_dirname": model_id,
                "selected_source": "huggingface",
                "selected_revision": "prior-install",
            }
        ),
        encoding="utf-8",
    )
    payload = directory / _payload_relative_path(model_id)
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_bytes(b"synthetic-retired-payload")
    return directory


def test_retirement_reclaims_only_verified_transfer_for_retired_identity(tmp_path: Path) -> None:
    retired = TransferScratch.allocate(
        tmp_path / f"{OLD_GIGAAM}.staging-{uuid4().hex}", Path("retired.gguf")
    )
    (retired.payload / "retired.gguf.partial").write_bytes(b"interrupted")
    current = TransferScratch.allocate(
        tmp_path / f"{LOCAL_QWEN_GPU_MODEL_ID}.staging-{uuid4().hex}", Path("qwen.gguf")
    )
    keep = current.payload / "qwen.gguf.partial"
    keep.write_bytes(b"current")

    result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)

    assert result.removed_count == 1 and result.pending_count == 0
    assert not retired.directory.exists() and not retired.lease.exists()
    assert keep.read_bytes() == b"current"


def test_removes_recognized_main_backup_staging_deleting_without_restore(tmp_path) -> None:
    directories = [
        _seed(tmp_path, model_id, suffix)
        for model_id in (
            OLD_QWEN,
            OLD_PARAKEET,
            OLD_PARAKEET_JAPANESE,
            OLD_ORUKEET,
            OLD_GIGAAM,
            OLD_GRANITE,
            OLD_FUN_ASR_MLT,
        )
        for suffix in ("", ".backup", f".staging-{uuid4().hex}", f".deleting-{uuid4().hex}")
    ]
    directories.extend(
        _seed(tmp_path, model_id, ".staging-is-A1B2C3D4E5")
        for model_id in (OLD_GIGAAM, OLD_GRANITE, OLD_FUN_ASR_MLT, OLD_PARAKEET_JAPANESE)
    )
    protected = {}
    for name in (
        KANARIA_JAPANESE_MODEL_ID,
        LOCAL_QWEN_GPU_MODEL_ID,
        COHERE_NANO_MODEL_ID,
        GIGAAM_MODEL_ID,
        FUN_ASR_NANO_MODEL_ID,
        "unrelated",
    ):
        directory = tmp_path / name
        directory.mkdir()
        sentinel = directory / "sentinel"
        sentinel.write_bytes(name.encode())
        protected[sentinel] = sentinel.read_bytes()
    backup_only_root = tmp_path / "backup-only"
    _seed(backup_only_root, OLD_QWEN, ".backup")
    result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert result.removed_count == len(directories)
    assert result.pending_count == 0
    assert result.error_codes == ()
    assert all(not directory.exists() for directory in directories)
    assert all(path.read_bytes() == payload for path, payload in protected.items())
    second = cleanup_retired_cpu_asr_assets(model_root=backup_only_root)
    assert second.removed_count == 1
    assert not (backup_only_root / OLD_QWEN).exists()


@pytest.mark.parametrize("model_id", [OLD_QWEN, OLD_ORUKEET, OLD_GIGAAM])
def test_unknown_files_and_unrecognized_directories_are_protected(tmp_path, model_id) -> None:
    unknown_neighbor = _seed(tmp_path, model_id)
    (unknown_neighbor / "user-recording.wav").write_bytes(b"private")
    unrecognized = tmp_path / OLD_PARAKEET
    unrecognized.mkdir()
    (unrecognized / "decoder.int8.onnx").write_bytes(b"not-a-known-model")
    unrelated_residue = _seed(tmp_path, model_id, ".staging-user-notes")
    result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert result.removed_count == 0
    assert result.pending_count == 2
    assert result.error_codes == ("unrecognized_contents",)
    assert (unknown_neighbor / _payload_relative_path(model_id)).exists()
    assert (unknown_neighbor / "user-recording.wav").read_bytes() == b"private"
    assert unrecognized.exists() and unrelated_residue.exists()


@pytest.mark.parametrize("model_id", [OLD_QWEN, OLD_ORUKEET])
def test_partial_delete_failure_stays_recognized_and_retryable(
    tmp_path, monkeypatch, model_id
) -> None:
    directory = _seed(tmp_path, model_id)
    original = Path.unlink
    failed_payload = directory / _payload_relative_path(model_id)

    def fail_payload(path, *args, **kwargs):
        if path == failed_payload:
            raise PermissionError("private-path-must-not-appear")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_payload)
    failed = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert failed.removed_count == 0
    assert failed.pending_count == 1
    assert failed.error_codes == ("delete_failed",)
    assert (directory / ".retirement-pending.json").exists()
    assert "private" not in repr(failed)
    monkeypatch.setattr(Path, "unlink", original)
    retried = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert retried.removed_count == 1
    assert retried.pending_count == 0
    assert not directory.exists()
    assert cleanup_retired_cpu_asr_assets(model_root=tmp_path).removed_count == 0


def test_final_directory_removal_failure_retains_retry_identity(tmp_path, monkeypatch) -> None:
    directory = _seed(tmp_path, OLD_PARAKEET)
    original = Path.rmdir

    def fail_final(path):
        if path == directory:
            raise PermissionError("in-use")
        return original(path)

    monkeypatch.setattr(Path, "rmdir", fail_final)
    failed = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert failed.pending_count == 1
    assert (directory / ".retirement-pending.json").exists()
    monkeypatch.setattr(Path, "rmdir", original)
    assert cleanup_retired_cpu_asr_assets(model_root=tmp_path).removed_count == 1


def test_cleanup_respects_provisioning_lease(tmp_path) -> None:
    directory = _seed(tmp_path, OLD_QWEN)
    lease = LocalSTTProvisioningLease.acquire(model_root=tmp_path, wait=False)
    assert lease is not None
    try:
        result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
        assert result.removed_count == 0
        assert result.pending_count == 1
        assert result.error_codes == ("lease_busy",)
        assert directory.exists()
    finally:
        lease.close()
    assert cleanup_retired_cpu_asr_assets(model_root=tmp_path).removed_count == 1


@pytest.mark.parametrize("model_id", [OLD_QWEN, OLD_ORUKEET])
@pytest.mark.parametrize("position", ["model", "payload", "root"])
def test_symbolic_links_never_follow_or_remove_targets(tmp_path, position, model_id) -> None:
    target = tmp_path / "external"
    target.mkdir()
    sentinel = target / "decoder.int8.onnx"
    sentinel.write_bytes(b"preserve")
    root = tmp_path / "models"
    root.mkdir()
    try:
        if position == "model":
            (root / model_id).symlink_to(target, target_is_directory=True)
        elif position == "payload":
            directory = _seed(root, model_id)
            payload = directory / _payload_relative_path(model_id)
            payload.unlink()
            payload.symlink_to(sentinel)
        else:
            root.rmdir()
            root.symlink_to(target, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlink permission unavailable: {type(error).__name__}")
    result = cleanup_retired_cpu_asr_assets(model_root=root)
    assert result.removed_count == 0
    assert result.pending_count == 1
    assert result.error_codes == ("protected_reparse_point",)
    assert sentinel.read_bytes() == b"preserve"


def test_retirement_keeps_multiply_linked_payload_but_removes_owned_copy(tmp_path: Path) -> None:
    model = _seed(tmp_path, OLD_GIGAAM)
    owned_backup = _seed(tmp_path, OLD_GIGAAM, ".backup")
    weight = model / _payload_relative_path(OLD_GIGAAM)
    other = tmp_path / "linked-model.gguf"
    os.link(weight, other)
    assert weight.stat().st_nlink > 1

    result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)

    assert result.removed_count == 1 and result.pending_count == 1
    assert result.error_codes == ("protected_hardlink",)
    assert not owned_backup.exists()
    assert weight.samefile(other)
    assert other.read_bytes() == b"synthetic-retired-payload"


@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
def test_windows_junction_is_protected_without_following_target(tmp_path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    target = _seed(tmp_path / "external", OLD_QWEN)
    link = root / OLD_QWEN
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True
    )
    try:
        result = cleanup_retired_cpu_asr_assets(model_root=root)
        assert result.removed_count == 0
        assert result.pending_count == 1
        assert result.error_codes == ("protected_reparse_point",)
        assert (target / "decoder.int8.onnx").read_bytes() == b"synthetic-retired-payload"
    finally:
        link.rmdir()


@pytest.mark.parametrize(
    "model_id", [OLD_QWEN, OLD_ORUKEET, OLD_GIGAAM, OLD_GRANITE, OLD_FUN_ASR_MLT]
)
def test_payload_only_staging_requires_actual_matching_bytes(
    tmp_path, monkeypatch, model_id
) -> None:
    payload = b"known-export-payload"
    monkeypatch.setitem(
        retirement_module._RETIRED_PAYLOADS,
        model_id,
        {_payload_relative_path(model_id): (len(payload), hashlib.sha256(payload).hexdigest())},
    )
    matching = tmp_path / f"{model_id}.staging-{uuid4().hex}"
    matching_payload = matching / _payload_relative_path(model_id)
    matching_payload.parent.mkdir(parents=True)
    matching_payload.write_bytes(payload)
    unknown = tmp_path / f"{model_id}.staging-{uuid4().hex}"
    unknown_payload = unknown / _payload_relative_path(model_id)
    unknown_payload.parent.mkdir(parents=True)
    unknown_payload.write_bytes(b"x" * len(payload))
    result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert result.removed_count == 1
    assert result.pending_count == 1
    assert not matching.exists()
    assert unknown_payload.read_bytes() == b"x" * len(payload)


@pytest.mark.parametrize(
    ("model_id", "source"),
    [
        (OLD_QWEN, "huggingface"),
        (OLD_QWEN, "modelscope"),
        (OLD_PARAKEET, "huggingface"),
        (OLD_PARAKEET, "hf_mirror"),
        (OLD_ORUKEET, "huggingface"),
        (OLD_ORUKEET, "hf_mirror"),
    ],
)
def test_exact_old_setup_source_staging_is_cleaned_but_unknown_contents_survive(
    tmp_path, model_id, source
):
    recognized = _seed(tmp_path / "recognized", model_id, f".staging-{source}")
    protected = _seed(tmp_path / "protected", model_id, f".staging-{source}")
    (protected / "user-file").write_bytes(b"preserve")
    cleaned = cleanup_retired_cpu_asr_assets(model_root=recognized.parent)
    unknown = cleanup_retired_cpu_asr_assets(model_root=protected.parent)
    assert cleaned.removed_count == 1 and cleaned.pending_count == 0
    assert not recognized.exists()
    assert unknown.removed_count == 0 and unknown.pending_count == 1
    assert unknown.error_codes == ("unrecognized_contents",)
    assert (protected / "user-file").read_bytes() == b"preserve"


@pytest.mark.parametrize(
    ("model_id", "source"),
    [
        (OLD_QWEN, "hf_mirror"),
        (OLD_PARAKEET, "modelscope"),
        (OLD_QWEN, "user-notes"),
        (OLD_GIGAAM, "is-user-notes"),
    ],
)
def test_never_produced_old_setup_source_names_remain_unrecognized(tmp_path, model_id, source):
    candidate = _seed(tmp_path, model_id, f".staging-{source}")
    result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert result.removed_count == 0
    assert candidate.exists()


def test_old_setup_source_staging_partial_failure_remains_retryable(tmp_path, monkeypatch):
    directory = _seed(tmp_path, OLD_QWEN, ".staging-modelscope")
    original = Path.unlink

    def fail_payload(path, *args, **kwargs):
        if path == directory / "decoder.int8.onnx":
            raise PermissionError("controlled source-staging lock")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_payload)
    failed = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert failed.removed_count == 0 and failed.pending_count == 1
    assert failed.error_codes == ("delete_failed",)
    assert (directory / ".retirement-pending.json").exists()
    monkeypatch.setattr(Path, "unlink", original)
    retried = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert retried.removed_count == 1 and retried.pending_count == 0
    assert not directory.exists()


def test_orukeet_identity_requires_native_cpu_engine(tmp_path) -> None:
    directory = _seed(tmp_path, OLD_ORUKEET)
    identity = directory / "installed-manifest.json"
    payload = json.loads(identity.read_text(encoding="utf-8"))
    payload["engine"] = "sherpa-onnx"
    identity.write_text(json.dumps(payload), encoding="utf-8")
    result = cleanup_retired_cpu_asr_assets(model_root=tmp_path)
    assert result.removed_count == 0
    assert result.pending_count == 1
    assert result.error_codes == ("unrecognized_contents",)
    assert (directory / _payload_relative_path(OLD_ORUKEET)).exists()


@pytest.mark.parametrize(
    "retired_model_id",
    [
        OLD_ORUKEET,
        OLD_QWEN,
        OLD_PARAKEET,
        OLD_PARAKEET_JAPANESE,
        OLD_GIGAAM,
        OLD_GRANITE,
        OLD_FUN_ASR_MLT,
    ],
)
@pytest.mark.parametrize("identity_source", ["model_id", "manifest"])
async def test_retired_models_cannot_be_reinstalled_from_supplied_sources(
    tmp_path, retired_model_id, identity_source
) -> None:
    arguments = {"model_root": tmp_path / "models"}
    if identity_source == "model_id":
        arguments["model_id"] = retired_model_id
    else:
        arguments["manifest"] = replace(
            load_local_stt_asset_manifest(COHERE_NANO_MODEL_ID),
            model_id=retired_model_id,
            install_dirname=retired_model_id,
        )
    with pytest.raises(LocalSTTRuntimeInstallError) as error:
        await ensure_local_stt_installed(**arguments)
    assert error.value.failure_code == "retired_model"
    assert not arguments["model_root"].exists()
