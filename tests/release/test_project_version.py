from __future__ import annotations

import importlib.util
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "read_project_version", ROOT / "scripts/ci/read-project-version.py"
)
project_version = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(project_version)


@pytest.mark.parametrize(
    "changed", [None, "tag", project_version.IDENTITY, "src/puripuly_heart/voice_input/Cargo.toml"]
)
def test_release_version_must_agree_everywhere(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changed: str | None
) -> None:
    versions = project_version.read_versions(ROOT)
    for path in versions:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, tmp_path / path)
    version = versions[project_version.SOURCE]
    tag = "v0.0.1" if changed == "tag" else f"v{version}"
    if changed not in (None, "tag"):
        path = tmp_path / changed
        path.write_text(
            path.read_text(encoding="utf-8").replace(f'"{version}"', '"0.0.1"', 1),
            encoding="utf-8",
        )
    if changed is None:
        project_version.main(["--tag", tag], tmp_path)
        assert capsys.readouterr().out.strip() == version
    else:
        with pytest.raises(SystemExit, match="Version mismatch"):
            project_version.main(["--tag", tag], tmp_path)


def test_chinese_installer_texts_have_the_same_messages() -> None:
    simplified, traditional = (
        set(
            re.findall(
                r"^([A-Za-z]\w*)=",
                (ROOT / f"installer/Languages/{name}.isl").read_text(encoding="utf-8-sig"),
                re.MULTILINE,
            )
        )
        for name in ("ChineseSimplified", "ChineseTraditional")
    )
    assert simplified == traditional
