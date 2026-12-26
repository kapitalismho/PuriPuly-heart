from __future__ import annotations

from pathlib import Path

import pytest

from scripts.release import rust_licenses


def _package(root: Path, name: str, license_name: str, files: dict[str, str]) -> dict:
    folder = root / name
    folder.mkdir()
    for file, text in files.items():
        (folder / file).write_text(text, encoding="utf-8")
    return {
        "id": name,
        "name": name,
        "version": "1.0.0",
        "license": license_name,
        "source": "registry",
        "repository": f"https://example.org/{name}",
        "homepage": None,
        "manifest_path": str(folder / "Cargo.toml"),
        "targets": [{"kind": ["proc-macro" if name == "derive" else "lib"]}],
    }


def test_shipped_crates_and_their_texts(tmp_path: Path) -> None:
    dual = {"LICENSE-MIT": "MIT of dual", "LICENSE-APACHE": "Apache", "NOTICE": "Notice of dual"}
    packages = [
        {**_package(tmp_path, "program", "AGPL-3.0", {}), "source": None},
        _package(tmp_path, "dual", "MIT OR Apache-2.0", dual),
        _package(tmp_path, "nested", "ISC", {"LICENSE": "ISC of nested"}),
        _package(tmp_path, "derive", "MIT", {}),
        _package(tmp_path, "builder", "MIT", {}),
    ]
    normal, build = [{"kind": None}], [{"kind": "build"}]
    edges = {
        "program": [("dual", normal), ("derive", normal), ("builder", build)],
        "dual": [("nested", normal)],
    }
    nodes = [
        {
            "id": package["id"],
            "deps": [
                {"pkg": name, "dep_kinds": kinds} for name, kinds in edges.get(package["id"], [])
            ],
        }
        for package in packages
    ]
    crates = rust_licenses.shipped_crates(
        {"packages": packages, "workspace_members": ["program"], "resolve": {"nodes": nodes}}
    )
    assert {crate.name for crate in crates} == {"dual", "nested"}
    text = rust_licenses.render(crates)
    for expected in ("MIT of dual", "Notice of dual", "ISC of nested"):
        assert expected in text
    assert "Apache\n" not in text


def test_crate_without_a_license_text_is_reported(tmp_path: Path) -> None:
    crate = rust_licenses.Crate("bare", "1.0.0", "BSL-1.0", "", tmp_path / "bare")
    crate.root.mkdir()
    with pytest.raises(RuntimeError, match="bare 1.0.0"):
        rust_licenses.license_texts(crate, tmp_path)
