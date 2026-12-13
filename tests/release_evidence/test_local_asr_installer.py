from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from puripuly_heart.core.local_asr.local_stt_assets import REQUIRED_CPU_LOCAL_STT_MODEL_IDS
from puripuly_heart.release_evidence.local_asr_installer import render_model_data
from puripuly_heart.release_evidence.native_installer_cleanup import (
    LEGACY_SCHEMA,
    NATIVE_SCHEMA,
    generate_include,
)

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Executable Windows Setup behavior")


@pytest.fixture()
def compiler():
    configured = os.environ.get("PURIPULY_HEART_TEST_ISCC")
    candidates = (
        [Path(configured)]
        if configured
        else [
            Path(os.environ.get(name, "C:/Program Files")) / "Inno Setup 7/ISCC.exe"
            for name in ("ProgramFiles", "ProgramFiles(x86)")
        ]
    )
    executable = next((path.resolve() for path in candidates if path.is_file()), None)
    if executable is None:
        pytest.skip("Inno Setup >=7.1 compiler is required; set PURIPULY_HEART_TEST_ISCC")
    version = subprocess.run(
        [str(executable), "--version"], capture_output=True, text=True, check=True
    )
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version.stdout)
    assert match and tuple(map(int, match.groups())) >= (7, 1, 0), version.stdout
    return executable


@WINDOWS
def test_full_setup_compiles_current_model_include_and_emits_canonical_product_metadata(
    tmp_path, compiler
):
    from puripuly_heart.release_evidence.release_identity import verify_pe_product_metadata

    include = tmp_path / "models.iss"
    include.write_text(render_model_data(None), encoding="utf-8")
    package = tmp_path / "package"
    destination = package / "app/puripuly_heart/data/models"
    destination.mkdir(parents=True)
    for model_id in REQUIRED_CPU_LOCAL_STT_MODEL_IDS:
        name = f"{model_id}.manifest.json"
        shutil.copyfile(ROOT / "src/puripuly_heart/data/models" / name, destination / name)
    inventory = []
    helper_binding = "p2p/node_modules/udx-native/prebuilds/win32-x64/udx-native.node"
    helper_payload = ("p2p/node.exe", "p2p/helper.cjs", helper_binding)
    for name in (
        "PuriPulyHeart.exe",
        "puripuly.exe",
        "PuriPulyHeartOverlay.exe",
        "PuriPulyHeartVoiceInput.exe",
        "PuriPulyHeartASRWorker.exe",
        "kanaria_asr_worker/PuriPulyHeartKanariaASRWorker.exe",
        "kanaria_asr_worker/onnxruntime.dll",
        *helper_payload,
    ):
        payload = f"nonexecuted packaging fixture {name}".encode()
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        inventory.append(
            {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        )
    native = package / "native-artifact-manifest.json"
    native.write_text(json.dumps({"schema": NATIVE_SCHEMA, "inventory": inventory}))
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "schema": LEGACY_SCHEMA,
                "inventory": [
                    {"path": "old.dll", "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
                ],
            }
        )
    )
    cleanup = tmp_path / "native-cleanup.iss"
    generate_include(legacy, native, cleanup)
    output = tmp_path / "full-setup"
    command = [
        str(compiler),
        "--no-ide-signtools",
        f"/DMyPackagedAppDir={package}",
        f"/DNativeCleanupInclude={cleanup}",
        f"/DLocalASRModelsInclude={include}",
        f"/O{output}",
        "/Fcompiled-full-setup",
        str(ROOT / "installer.iss"),
    ]
    binding = package / helper_binding
    payload = binding.read_bytes()
    binding.unlink()
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0
    assert "requires the staged Windows x64 P2P helper" in rejected.stdout + rejected.stderr
    binding.write_bytes(payload)
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    compressed = {
        line.partition(": ")[2].removeprefix("\\\\?\\")
        for line in compiled.stdout.splitlines()
        if line.lstrip().startswith("Compressing: ")
    }
    assert {str(package / name) for name in helper_payload} <= compressed
    identity = json.loads(
        (ROOT / "tests/config/public_compatibility_surfaces_snapshot.json").read_text()
    )["installer_identity"]["defines"]
    expected = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    values = verify_pe_product_metadata(
        output / "compiled-full-setup.exe",
        expected_version=expected,
        expected_product=identity["MyAppName"],
    )
    assert values["CompanyName"].strip() == identity["MyAppPublisher"]
