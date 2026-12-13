from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT as ROOT


def test_production_export_includes_locked_httpx_socks_transport(tmp_path: Path) -> None:
    from packaging.requirements import Requirement

    from puripuly_heart.release_evidence.native_distribution import filter_requirements

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    httpx = next(
        Requirement(value)
        for value in pyproject["project"]["dependencies"]
        if Requirement(value).name == "httpx"
    )
    assert httpx.extras == {"socks"}
    assert str(httpx.specifier) == ">=0.27"
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {package["name"]: package for package in lock["package"]}
    assert packages["httpx"]["optional-dependencies"]["socks"] == [{"name": "socksio"}]
    assert {"name": "httpx", "extra": ["socks"]} in packages["puripuly-heart"]["dependencies"]
    assert packages["socksio"]["wheels"]
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required to exercise the native production dependency export")
    exported = tmp_path / "exported.txt"
    subprocess.run(
        [
            uv,
            "export",
            "--locked",
            "--no-dev",
            "--no-emit-project",
            "--format",
            "requirements-txt",
            "--output-file",
            str(exported),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    filtered = tmp_path / "native-requirements.txt"
    filter_requirements(exported, filtered, ROOT)
    requirements = {
        Requirement(line.split(" \\", 1)[0]).name: Requirement(line.split(" \\", 1)[0])
        for line in filtered.read_text(encoding="utf-8").splitlines()
        if line and not line[0].isspace() and not line.startswith(("#", "--"))
    }
    assert "httpx" in requirements
    assert str(requirements["socksio"].specifier) == f"=={packages['socksio']['version']}"


@pytest.mark.parametrize("mismatch", [None, "tag", "identity-version", "voice-input-version"])
def test_native_release_version_gate_reads_identity_include_and_rejects_mismatches(
    tmp_path: Path, mismatch: str | None
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/release-native.yml").read_text(encoding="utf-8")
    )
    step = next(
        step for step in workflow["jobs"]["verify-version"]["steps"] if step.get("id") == "sync"
    )
    gate = tmp_path / "native-version-gate.py"
    gate.write_text("\n".join(step["run"].strip().splitlines()[1:-1]) + "\n", encoding="utf-8")
    checkout = tmp_path / "checkout"
    for relative in (
        "pyproject.toml",
        "native/overlay/Cargo.toml",
        "native/voice_input/Cargo.toml",
        "native/asr_worker/Cargo.toml",
        "native/kanaria_asr_worker/Cargo.toml",
        "src/puripuly_heart/__init__.py",
        "installer.iss",
        "installer/application-identity.iss",
    ):
        destination = checkout / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    version = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    parts = version.split(".")
    different_version = ".".join([*parts[:-1], str(int(parts[-1]) + 1)])
    if mismatch == "identity-version":
        identity = checkout / "installer/application-identity.iss"
        identity.write_text(
            identity.read_text(encoding="utf-8").replace(
                f'#define MyAppVersion "{version}"',
                f'#define MyAppVersion "{different_version}"',
                1,
            ),
            encoding="utf-8",
        )
    elif mismatch == "voice-input-version":
        manifest = checkout / "native/voice_input/Cargo.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace(
                f'version = "{version}"', f'version = "{different_version}"', 1
            ),
            encoding="utf-8",
        )
    tag = f"v{different_version if mismatch == 'tag' else version}"
    output = tmp_path / "github-output.txt"
    environment = dict(os.environ, TAG_NAME=tag, GITHUB_OUTPUT=str(output))
    bootstrap = """
import os
import runpy
import sys
from unittest.mock import patch

def git_identity(arguments, **kwargs):
    expected = (
        ["git", "rev-parse", "HEAD"],
        ["git", "rev-parse", "--verify", f"refs/tags/{os.environ['TAG_NAME']}^{{commit}}"],
    )
    if arguments not in expected:
        raise AssertionError(f"Unexpected external command: {arguments!r}")
    return "a" * 40 + "\\n"

with patch("subprocess.check_output", side_effect=git_identity):
    runpy.run_path(sys.argv[1], run_name="__main__")
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", bootstrap, str(gate)],
        cwd=checkout,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    print(
        json.dumps(
            {
                "mismatch": mismatch,
                "exit_code": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        )
    )
    if mismatch is None:
        assert completed.returncode == 0, completed.stderr
        assert dict(
            line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines()
        ) == {
            "version": version,
            "tag": tag,
            "source-sha": "a" * 40,
        }
    else:
        assert completed.returncode != 0
        assert "Version mismatch" in completed.stderr
        if mismatch == "identity-version":
            assert "installer/application-identity.iss" in completed.stderr
        assert not output.exists()


def test_chinese_installer_language_files_use_matching_message_keys() -> None:
    pattern = re.compile(r"^([A-Za-z][A-Za-z0-9]*)=")

    def extract_keys(path: Path) -> set[str]:
        keys: set[str] = set()
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            match = pattern.match(line)
            if match:
                keys.add(match.group(1))
        return keys

    simplified = extract_keys(ROOT / "installer" / "Languages" / "ChineseSimplified.isl")
    traditional = extract_keys(ROOT / "installer" / "Languages" / "ChineseTraditional.isl")

    assert traditional == simplified
