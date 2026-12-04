from __future__ import annotations

import os
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from puripuly_heart.core.local_asr.local_stt_runtime_installer import (
    LocalSTTRuntimeInstallError,
    cleanup_local_stt_install_residue,
    delete_local_stt_install,
    ensure_local_stt_installed,
)
from tests.core.test_local_stt_runtime_installer import _ownership_manifest, _seed_owned_backup


def test_startup_retries_interrupted_owned_deletion_and_keeps_other_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _ownership_manifest()
    install = tmp_path / manifest.install_dirname
    _seed_owned_backup(install, manifest)
    foreign = tmp_path / f"{manifest.install_dirname}.deleting-user-notes"
    other = tmp_path / f"other-model.deleting-{uuid4().hex}"
    for path in (foreign, other):
        path.mkdir()
        (path / "model.int8.onnx").write_bytes(b"unrelated")
    loose_file = tmp_path / f"{manifest.install_dirname}.deleting-{uuid4().hex}"
    loose_file.write_bytes(b"unrelated")

    unlink = Path.unlink

    def interrupted_unlink(path, *args, **kwargs):
        if ".deleting-" in path.parent.name:
            raise PermissionError("injected deletion interruption")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupted_unlink)
        with pytest.raises(PermissionError):
            delete_local_stt_install(model_root=tmp_path, manifest=manifest)

    assert not install.exists()
    reconciled = cleanup_local_stt_install_residue(model_root=tmp_path, manifests=(manifest,))
    assert len(reconciled) == 1 and not reconciled[0].exists()
    assert loose_file.read_bytes() == b"unrelated"
    assert all((path / "model.int8.onnx").read_bytes() == b"unrelated" for path in (foreign, other))


def _link_directory(path: Path, target: Path) -> None:
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(path), str(target)],
            capture_output=True,
            check=True,
        )
    else:
        path.symlink_to(target, target_is_directory=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["residue", "root", "ancestor"])
async def test_startup_never_removes_links_or_mutates_redirected_model_roots(
    tmp_path: Path, location: str
) -> None:
    manifest = _ownership_manifest()
    target = tmp_path / "external"
    target.mkdir()
    root = tmp_path / "models"
    name = f"{manifest.install_dirname}.deleting-{uuid4().hex}"
    if location == "residue":
        root.mkdir()
        link = root / name
        _link_directory(link, target)
        preserved = target
    else:
        link = root
        _link_directory(link, target)
        if location == "ancestor":
            root = root / "child"
        preserved = (target / "child" if location == "ancestor" else target) / name
        preserved.mkdir(parents=True)
    sentinel = preserved / "model.int8.onnx"
    sentinel.write_bytes(b"preserve")
    try:
        if location == "residue":
            assert cleanup_local_stt_install_residue(model_root=root, manifests=(manifest,)) == ()
        else:
            with pytest.raises(LocalSTTRuntimeInstallError, match="reparse point"):
                cleanup_local_stt_install_residue(model_root=root, manifests=(manifest,))
            with pytest.raises(LocalSTTRuntimeInstallError, match="reparse point"):
                delete_local_stt_install(model_root=root, manifest=manifest)
            with pytest.raises(LocalSTTRuntimeInstallError, match="reparse point"):
                await ensure_local_stt_installed(model_root=root, manifest=manifest)
            assert not (preserved.parent / ".local-asr-provisioning.lock").exists()
        assert link.exists()
        assert sentinel.read_bytes() == b"preserve"
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


@pytest.mark.asyncio
@pytest.mark.parametrize("linked_name", ["model.int8.onnx", "installed-manifest.json"])
async def test_repair_and_deletion_refuse_multiply_linked_asset_paths(tmp_path, linked_name):
    manifest = _ownership_manifest()
    install = tmp_path / manifest.install_dirname
    _seed_owned_backup(install, manifest)
    path = install / linked_name
    payload = path.read_bytes()
    other = tmp_path / "external"
    os.link(path, other)
    assert path.stat().st_nlink > 1

    with pytest.raises(LocalSTTRuntimeInstallError, match="multiple hard links"):
        await ensure_local_stt_installed(model_root=tmp_path, manifest=manifest)
    with pytest.raises(LocalSTTRuntimeInstallError, match="multiple hard links"):
        delete_local_stt_install(model_root=tmp_path, manifest=manifest)

    assert path.samefile(other)
    assert path.read_bytes() == payload
