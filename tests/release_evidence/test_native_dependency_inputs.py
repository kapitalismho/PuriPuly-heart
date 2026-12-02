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

from puripuly_heart.release_evidence.native_distribution import prepare_python_inputs


@pytest.fixture
def python_inputs(tmp_path: Path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    version = "3.14.10"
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
    package = inputs / f"python.{version}.nupkg"
    with zipfile.ZipFile(package, "w") as archive:
        for name, data in members.items():
            archive.writestr("tools/" + name, data)
        archive.writestr("tools/include/Python.h", b"not a runtime input")
        archive.writestr("tools/Lib/site-packages/pip/__init__.py", b"build-only installer")
        archive.writestr("tools/Lib/ensurepip/__init__.py", b"build-only bootstrap")
        archive.writestr("tools/Lib/venv/scripts/nt/python.exe", b"unsupported embedded launcher")
    manifest = {
        "pythons": {"3.14": {"full_version": version, "standalone_release_date": "20261026"}},
        "dart_bridge_version": "reviewed-bridge",
    }
    (inputs / "manifest-20260908.json").write_text(json.dumps(manifest), encoding="utf-8")
    spec = {
        "versions": {
            "python": version,
            "python_build_release": "20260908",
            "python_dist_release": "20261026",
            "dart_bridge": "reviewed-bridge",
        },
    }
    spec_path = tmp_path / "upstream.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    return inputs, spec_path, members


def test_python_cache_derivation_packages_only_the_pinned_runtime(tmp_path: Path, python_inputs):
    inputs, spec, members = python_inputs
    report = prepare_python_inputs(spec, inputs, tmp_path / "cache")
    with zipfile.ZipFile(report["runtime_archive"]) as archive:
        assert set(archive.namelist()) == set(members)
        assert {name: archive.read(name) for name in archive.namelist()} == members
    manifest = json.loads(Path(report["manifest"]).read_text(encoding="utf-8"))
    assert manifest["pythons"]["3.14"] == {
        "full_version": "3.14.10",
        "standalone_release_date": "20261026",
    }
    assert manifest["dart_bridge_version"] == "reviewed-bridge"


def test_python_cache_derivation_rejects_disagreeing_upstream_manifest(
    tmp_path: Path, python_inputs
):
    inputs, spec, _ = python_inputs
    selected = json.loads(spec.read_text(encoding="utf-8"))
    selected["versions"]["dart_bridge"] = "different-bridge"
    spec.write_text(json.dumps(selected), encoding="utf-8")
    cache = tmp_path / "cache"

    with pytest.raises(ValueError, match="does not match the pinned CPython and Dart bridge"):
        prepare_python_inputs(spec, inputs, cache)

    assert not cache.exists()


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
                        "cache_path": "runtime/v1/runtime-v1.zip",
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
    assert (inputs / "cache/runtime/v1/runtime-v1.zip").read_bytes() == payload
    assert not list(inputs.glob("*.download"))
    assert not (inputs / "verified-inputs.json").exists()


@pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("pwsh") is None,
    reason="Windows PowerShell 7 is required",
)
def test_native_input_preparation_repairs_old_input_and_versioned_cache_then_reuses(
    tmp_path: Path,
) -> None:
    source = Path(__file__).resolve().parents[2] / "scripts/ci/prepare-native-release-inputs.ps1"
    script = tmp_path / "scripts/ci" / source.name
    script.parent.mkdir(parents=True)
    shutil.copy2(source, script)
    spec = tmp_path / "native/windows_host/upstream-inputs.json"
    spec.parent.mkdir(parents=True)
    inputs = tmp_path / "inputs"
    filename = "flet-build-template.zip"
    flat = inputs / filename
    relative = f"build-template/vNext/{filename}"
    cached = inputs / "cache" / relative
    cached.parent.mkdir(parents=True)
    flat.write_bytes(b"old release")
    cached.write_bytes(b"old release in new cache slot")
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
                            "cache_path": relative,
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
                assert cached.read_bytes() == expected
                assert requests == [f"/{filename}"]
        finally:
            server.shutdown()
            worker.join()
