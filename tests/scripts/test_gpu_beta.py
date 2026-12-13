from __future__ import annotations

import os
import subprocess

import pytest

from scripts.gpu_beta.run import UnsafeWorkspace, Workspace, _wait_for_phase, matches_policy


def test_cleanup_after_kill_preserves_previous_results_and_unrelated_profile(tmp_path):
    result = tmp_path / "GPU-result-previous.json"
    result.write_bytes(b"previous")
    outside = tmp_path / "puripuly-heart"
    outside.mkdir()
    saved = outside / "settings.json"
    saved.write_bytes(b"original")
    workspace = Workspace(tmp_path, tmp_path)
    work = workspace.create()
    (work / "model.part").write_bytes(b"partial")
    resumed = Workspace(tmp_path, tmp_path)
    resumed.cleanup()
    resumed.cleanup()
    assert not work.parent.exists()
    assert result.read_bytes() == b"previous"
    assert saved.read_bytes() == b"original"


@pytest.mark.parametrize("stage", ["ticket", "folder", "marker", "removed_marker"])
def test_cleanup_recovers_incomplete_ownership_transition(tmp_path, stage):
    workspace = Workspace(tmp_path, tmp_path)
    work = workspace.create()
    work.rmdir()
    marker = work.parent / ".owner"
    if stage == "marker":
        marker.write_text(marker.read_text()[:7])
    else:
        marker.unlink()
    if stage == "ticket":
        work.parent.rmdir()
        workspace.ticket.write_text("")
    workspace.cleanup()
    assert not workspace.ticket.exists()
    assert not work.parent.exists()
    assert workspace.create().is_dir()
    workspace.cleanup()


def test_download_stall_not_absolute_phase_length_controls_timeout(tmp_path):
    progress = tmp_path / "transfer.progress"

    class Transfer:
        intervals = 0

        def wait(self, timeout):
            self.intervals += 1
            if self.intervals <= 9:
                progress.touch()
                os.utime(progress, (self.intervals, self.intervals))
            raise subprocess.TimeoutExpired("child", timeout)

    child = Transfer()
    with pytest.raises(subprocess.TimeoutExpired):
        _wait_for_phase(child, tmp_path, "first")
    assert child.intervals == 10


def test_cleanup_refuses_unowned_work(tmp_path):
    workspace = Workspace(tmp_path, tmp_path)
    work = workspace.create()
    (work.parent / ".owner").write_text("different")
    keep = work / "keep"
    keep.write_bytes(b"not ours")
    with pytest.raises(UnsafeWorkspace):
        workspace.cleanup()
    assert keep.read_bytes() == b"not ours"


def test_cleanup_does_not_follow_redirected_work_folder(tmp_path):
    workspace = Workspace(tmp_path, tmp_path)
    work = workspace.create()
    work.rmdir()
    target = tmp_path / "other"
    target.mkdir()
    (target / "keep").write_bytes(b"ok")
    if os.name == "nt":
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(work), str(target)], check=True)
    else:
        work.symlink_to(target, target_is_directory=True)
    with pytest.raises(UnsafeWorkspace):
        workspace.cleanup()
    assert (target / "keep").read_bytes() == b"ok"


def test_vulkan_after_unexpected_cuda_failure_is_not_a_cuda_pass():
    hardware = {"asr_cuda": True, "llm_cuda": True}
    actual = {
        "phase": "reuse",
        "asr_backend": "vulkan",
        "llm_backend": "vulkan",
        "asr_private_dlls": True,
        "llm_private_dlls": True,
        "asr_cuda_fallback": True,
        "llm_cuda_fallback": False,
    }
    assert not matches_policy(hardware, actual)
    actual["phase"] = "recovery"
    assert not matches_policy(hardware, actual)
    actual["llm_cuda_fallback"] = True
    assert matches_policy(hardware, actual)
    actual["asr_private_dlls"] = False
    assert not matches_policy(hardware, actual)
