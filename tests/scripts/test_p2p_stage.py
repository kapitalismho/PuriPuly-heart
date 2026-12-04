from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    sys.platform != "win32" or platform.machine() != "AMD64", reason="Windows x64 staging"
)
def test_corrupt_cached_node_archive_cannot_replace_a_staged_helper(tmp_path: Path) -> None:
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("PowerShell 7 is required")
    runtime = tmp_path / "isolated runtime"
    previous = runtime / "p2p" / "node.exe"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"already staged candidate")
    cache = tmp_path / "isolated cache"
    cache.mkdir()
    archive = cache / "node-v24.23.0-win-x64.zip"
    archive.write_bytes(b"corrupt cached download")

    result = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-File",
            str(ROOT / "scripts/ci/stage-p2p-helper.ps1"),
            "-RuntimeRoot",
            str(runtime),
            "-CacheDir",
            str(cache),
        ],
        capture_output=True,
        timeout=20,
    )
    assert result.returncode != 0
    assert b"SHA256 mismatch" in result.stderr and archive.name.encode() in result.stderr
    assert {file: file.read_bytes() for file in runtime.rglob("*") if file.is_file()} == {
        previous: b"already staged candidate"
    }
    assert archive.read_bytes() == b"corrupt cached download"
