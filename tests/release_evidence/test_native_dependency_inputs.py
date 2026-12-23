from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from puripuly_heart.release_evidence.native_distribution import stage_python_runtime


def test_python_runtime_staging_takes_only_the_runtime_from_the_official_package(
    tmp_path: Path,
) -> None:
    members = {
        "python.exe": b"patched executable",
        "python3.dll": b"patched stable ABI",
        "python314.dll": b"patched CPython core",
        "DLLs/_ssl.pyd": b"patched SSL extension",
        "DLLs/libssl-3.dll": b"patched OpenSSL",
        "DLLs/libcrypto-3.dll": b"patched crypto",
        "Lib/ssl.py": b"VALUE = 'patched stdlib'\n",
        "LICENSE.txt": b"unchanged upstream license",
    }
    package = tmp_path / "python.3.14.10.nupkg"
    with zipfile.ZipFile(package, "w") as archive:
        for name, data in members.items():
            archive.writestr("tools/" + name, data)
        archive.writestr("tools/include/Python.h", b"not a runtime input")
        archive.writestr("tools/Lib/site-packages/pip/__init__.py", b"build-only installer")
        archive.writestr("tools/Lib/ensurepip/__init__.py", b"build-only bootstrap")
        archive.writestr("tools/Lib/venv/scripts/nt/python.exe", b"unsupported embedded launcher")
    target = tmp_path / "artifact"
    target.mkdir()
    (target / "PuriPulyHeart.exe").write_bytes(b"window")

    report = stage_python_runtime(package, target)

    assert report["files"] == sorted(members)
    assert {
        path.relative_to(target).as_posix(): path.read_bytes()
        for path in target.rglob("*")
        if path.is_file()
    } == {**members, "PuriPulyHeart.exe": b"window"}


@pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("pwsh") is None,
    reason="Windows PowerShell 7 is required",
)
def test_native_input_preparation_reuses_pinned_cache_without_checksum_metadata(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repository"
    scripts = repo / "scripts/ci"
    scripts.mkdir(parents=True)
    script = scripts / "prepare-native-release-inputs.ps1"
    shutil.copy2(
        Path(__file__).resolve().parents[2] / "scripts/ci/prepare-native-release-inputs.ps1",
        script,
    )
    spec = repo / "native/windows_host/upstream-inputs.json"
    spec.parent.mkdir(parents=True)
    spec.write_text(
        json.dumps(
            {
                "inputs": {
                    "runtime-v1.zip": {
                        "url": "https://example.invalid/v1/runtime-v1.zip",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    inputs = tmp_path / "pinned inputs"
    inputs.mkdir()
    payload = b"cached pinned version"
    (inputs / "runtime-v1.zip").write_bytes(payload)
    completed = subprocess.run(
        [
            str(shutil.which("pwsh")),
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(script),
            "-PinnedInputRoot",
            str(inputs),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (inputs / "runtime-v1.zip").read_bytes() == payload
    assert not list(inputs.glob("*.download"))
    assert not (inputs / "verified-inputs.json").exists()


@pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("pwsh") is None,
    reason="Windows PowerShell 7 is required",
)
def test_native_input_preparation_repairs_old_input_then_reuses_it(
    tmp_path: Path,
) -> None:
    source = Path(__file__).resolve().parents[2] / "scripts/ci/prepare-native-release-inputs.ps1"
    script = tmp_path / "scripts/ci" / source.name
    script.parent.mkdir(parents=True)
    shutil.copy2(source, script)
    spec = tmp_path / "native/windows_host/upstream-inputs.json"
    spec.parent.mkdir(parents=True)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    filename = "runtime.zip"
    flat = inputs / filename
    flat.write_bytes(b"old release")
    expected = b"downloaded selected release"
    requests: list[str] = []

    class AssetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(expected)

        def log_message(self, *_args: str) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), AssetHandler) as server:
        spec.write_text(
            json.dumps(
                {
                    "inputs": {
                        filename: {
                            "url": f"http://127.0.0.1:{server.server_port}/{filename}",
                            "sha256": hashlib.sha256(expected).hexdigest(),
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            command = [
                str(shutil.which("pwsh")),
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(script),
                "-PinnedInputRoot",
                str(inputs),
            ]
            for _ in range(2):
                run = subprocess.run(command, capture_output=True, text=True, timeout=10)
                assert run.returncode == 0, run.stderr
                assert flat.read_bytes() == expected
                assert requests == [f"/{filename}"]
        finally:
            server.shutdown()
            worker.join()
