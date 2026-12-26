from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from scripts.release.native_installer_cleanup import (
    NATIVE_SCHEMA,
    SHIPPED_SCHEMA,
    OwnedFile,
    normalize_windows_relative,
    obsolete_files,
    read_shipped,
    render_plan,
)

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows ownership cleanup handles")
OLD = b"official legacy file"
PROTECTED = (
    "settings.json",
    "Settings.json.bak",
    "secrets.json",
    ".env",
    ".env.local",
    "prompts/translation_prompt.md",
    "extensions/plugin.py",
    "models/model.onnx",
)


class Plan(NamedTuple):
    text: str
    manifest: bytes


def _row(path: str, data: bytes = OLD) -> dict:
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _manifest(*rows: dict) -> dict:
    return {"schema": NATIVE_SCHEMA, "inventory": list(rows)}


def _plan(*rows: dict, current: dict[str, bytes] | None = None) -> Plan:
    shipped = {"schema": SHIPPED_SCHEMA, "files": [list(row.values()) for row in rows]}
    files = current or {"native-only.exe": b"new"}
    manifest = json.dumps(_manifest(*(_row(path, data) for path, data in files.items()))).encode()
    return Plan(render_plan(json.dumps(shipped).encode(), manifest), manifest)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/root.dll",
        "\\root.dll",
        "C:\\root.dll",
        "C:relative.dll",
        "//host/share/file",
        "../user",
        "dir/../user",
        "dir/./file",
        "dir//file",
        "file:stream",
        "dir/file.",
        "dir /file",
        "dir/file ",
        "NUL",
        "con.txt",
        "dir/COM1.dll",
        "LPT².dat",
        "dir/wild*.dll",
        "dir/question?.dll",
        'dir/quote".dll',
        "dir/<name>",
        "dir/line\nfile",
        "dir/tab\tfile",
        "NUL .dll",
        "COM0.dat",
        "dir/CONIN$",
        "CONOUT$.txt",
        "CLOCK$",
    ],
)
def test_inventory_rejects_windows_aliases_and_unsafe_paths(path: str) -> None:
    with pytest.raises(ValueError):
        normalize_windows_relative(path)


def test_difference_keeps_current_paths_whatever_their_case_and_every_old_identity() -> None:
    shipped = [
        OwnedFile("MSVCP140_1.dll", 1, "a" * 64),
        OwnedFile("native-artifact-manifest.json", 1, "a" * 64),
        OwnedFile("old/module.dll", 1, "a" * 64),
        OwnedFile("old/module.dll", 2, "b" * 64),
        *(OwnedFile(path, 1, "a" * 64) for path in PROTECTED),
    ]
    current = [OwnedFile("msvcp140_1.DLL", 3, "c" * 64)]
    assert obsolete_files(shipped, current) == shipped[2:4]


def test_difference_rejects_a_file_that_becomes_a_folder() -> None:
    old = [OwnedFile("runtime", 1, "a" * 64)]
    with pytest.raises(ValueError, match="conflict"):
        obsolete_files(old, [OwnedFile("Runtime/new.dll", 1, "a" * 64)])


def test_shipped_list_covers_every_release_without_a_manifest_of_its_own() -> None:
    payload = json.loads((ROOT / "native/windows_host/shipped-files.json").read_text("utf-8"))
    paths = {file.path for file in read_shipped(payload)}
    assert {"0.1.0", "2.7.0", "2.8.0", "2.14.0", "3.0.0"} <= payload["releases"].keys()
    assert {"python312.dll", "python314.dll", "app/python.zip"} <= paths


def _invoke(
    tmp_path: Path, root: Path, plan: Plan, previous_manifest: Path | None = None
) -> tuple[subprocess.CompletedProcess, str]:
    plan_path = tmp_path / "plan.txt"
    current_path = tmp_path / "current.json"
    result_path = tmp_path / "result.txt"
    plan_path.write_text(plan.text, encoding="utf-8")
    current_path.write_bytes(plan.manifest)
    result_path.unlink(missing_ok=True)
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    process = subprocess.run(
        [
            str(powershell),
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "installer/native-cleanup.ps1"),
            "-Root",
            str(root),
            "-Plan",
            str(plan_path),
            "-CurrentManifest",
            str(current_path),
            "-ResultFile",
            str(result_path),
            *(["-PreviousManifest", str(previous_manifest)] if previous_manifest else []),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    detail = result_path.read_text(encoding="utf-8") if result_path.exists() else process.stderr
    return process, detail


@WINDOWS
def test_cleanup_removes_only_exact_owned_files_and_is_idempotent(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    (root / "old/deep").mkdir(parents=True)
    (root / "old/deep/exact.dll").write_bytes(b"official legacy file")
    (root / "old/user.dll").write_bytes(b"unlisted user content")
    (root / "native-only.exe").write_bytes(b"new")
    obsolete = ["python312.dll", "base_library.zip", "scipy/special/old.pyd", "numpy.libs/old.dll"]
    for relative in obsolete:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"official legacy file")
    (root / "app/puripuly_heart/data/prompts").mkdir(parents=True)
    (root / "app/puripuly_heart/data/prompts/translation_prompt.md").write_bytes(
        b"new prompt asset"
    )
    plan = _plan(_row("old/deep/exact.dll"), _row("absent.dll"), *(_row(path) for path in obsolete))

    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert not (root / "old/deep").exists()
    assert (root / "old/user.dll").read_bytes() == b"unlisted user content"
    assert (root / "native-only.exe").read_bytes() == b"new"
    assert all(not (root / path).exists() for path in obsolete)
    assert not (root / "scipy").exists()
    assert not (root / "numpy.libs").exists()
    assert (
        root / "app/puripuly_heart/data/prompts/translation_prompt.md"
    ).read_bytes() == b"new prompt asset"
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail


@WINDOWS
def test_bytecode_of_an_owned_module_goes_and_other_caches_stay(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    gone = [
        "site-packages/pkg/__pycache__/module.cpython-314.pyc",
        "site-packages/pkg/__pycache__/module.cpython-314.opt-1.pyc",
    ]
    kept = [
        "site-packages/pkg/__pycache__/theirs.cpython-314.pyc",
        "site-packages/pkg/__pycache__/module.txt",
        "site-packages/other/__pycache__/module.cpython-314.pyc",
    ]
    for relative in [*gone, *kept, "site-packages/pkg/module.py"]:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(OLD)
    (root / "site-packages/empty/deeper").mkdir(parents=True)
    process, detail = _invoke(tmp_path, root, _plan(_row("site-packages/pkg/module.py")))
    assert process.returncode == 0, detail
    assert "Removed legacy files: 3;" in detail
    assert not any((root / path).exists() for path in gone)
    assert all((root / path).is_file() for path in kept)
    assert not (root / "site-packages/empty").exists()


@WINDOWS
def test_protected_old_prompts_do_not_block_or_get_deleted(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    (root / "prompts").mkdir(parents=True)
    prompt = root / "prompts/translation_prompt.md"
    prompt.write_bytes(b"customized user prompt")
    exact = root / "old.dll"
    exact.write_bytes(b"official legacy file")
    plan = _plan(_row("prompts/translation_prompt.md"), _row("old.dll"))
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert prompt.read_bytes() == b"customized user prompt"
    assert not exact.exists()


@WINDOWS
@pytest.mark.parametrize("replacement", [b"changed legacy file!", b"short"])
def test_changed_obsolete_file_is_preserved_while_other_owned_files_are_removed(
    tmp_path: Path, replacement: bytes
) -> None:
    root = tmp_path / "installed"
    root.mkdir()
    exact = root / "a-exact.dll"
    changed = root / "z-changed.dll"
    exact.write_bytes(b"official legacy file")
    changed.write_bytes(replacement)
    plan = _plan(_row(exact.name), _row(changed.name))

    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert str(changed) in detail
    assert not exact.exists()
    assert changed.read_bytes() == replacement


@WINDOWS
@pytest.mark.parametrize("position", ["root", "root-ancestor", "candidate-ancestor"])
def test_junction_is_rejected_without_traversing_target(tmp_path: Path, position: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    if position == "candidate-ancestor":
        root = tmp_path / "installed"
        root.mkdir()
        link = root / "old"
        relative = "old/old.dll"
        target_file = outside / "old.dll"
    elif position == "root-ancestor":
        link = tmp_path / "parent-link"
        root = link / "installed"
        (outside / "installed").mkdir()
        relative = "old.dll"
        target_file = outside / "installed/old.dll"
    else:
        link = tmp_path / "installed"
        root = link
        relative = "old.dll"
        target_file = outside / "old.dll"
    target_file.write_bytes(b"official legacy file")
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(outside)],
        capture_output=True,
        check=True,
    )
    try:
        process, detail = _invoke(tmp_path, root, _plan(_row(relative)))
        assert process.returncode == (0 if position == "candidate-ancestor" else 20)
        assert str(link) in detail
        assert target_file.read_bytes() == b"official legacy file"
    finally:
        link.rmdir()


@WINDOWS
def test_hard_linked_obsolete_file_is_not_removed(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    root.mkdir()
    outside = tmp_path / "outside.dll"
    outside.write_bytes(b"official legacy file")
    path = root / "old.dll"
    os.link(outside, path)
    process, detail = _invoke(tmp_path, root, _plan(_row(path.name)))
    assert process.returncode == 0, detail
    assert str(path) in detail
    assert path.read_bytes() == outside.read_bytes() == b"official legacy file"


@WINDOWS
def test_delete_access_failure_preserves_file_and_retry_succeeds(tmp_path: Path) -> None:
    from ctypes import wintypes

    root = tmp_path / "installed"
    root.mkdir()
    path = root / "old.dll"
    path.write_bytes(b"official legacy file")
    plan = _plan(_row(path.name))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0, None)
    assert handle != wintypes.HANDLE(-1).value
    try:
        process, detail = _invoke(tmp_path, root, plan)
        assert process.returncode == 0, detail
        assert str(path) in detail
        assert path.read_bytes() == b"official legacy file"
    finally:
        assert kernel.CloseHandle(handle)
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert not path.exists()


@WINDOWS
def test_helper_refuses_a_plan_that_names_protected_data(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    (root / "prompts").mkdir(parents=True)
    prompt = root / "prompts/translation_prompt.md"
    prompt.write_bytes(OLD)
    (root / "old.dll").write_bytes(OLD)
    plan = _plan(_row("old.dll"))
    size, digest, _ = plan.text.splitlines()[2].split("\t")
    text = f"{plan.text}{size}\t{digest}\tprompts/translation_prompt.md\n"
    process, detail = _invoke(tmp_path, root, plan._replace(text=text))
    assert process.returncode == 20
    assert "prompts/translation_prompt.md" in detail
    assert prompt.read_bytes() == OLD
    assert (root / "old.dll").exists()


def _previous_version_upgrade(root: Path) -> tuple[Plan, dict, dict[str, bytes], dict[str, bytes]]:
    dropped = {
        "_runtime/engine-1/cpu/server.exe": b"previous engine",
        "site-packages/removed/__init__.py": b"previous package",
    }
    updated = "site-packages/kept/__init__.py"
    unchanged = "site-packages/kept/unchanged.py"
    current = {
        updated: b"new kept package",
        unchanged: b"same in both versions",
        "_runtime/engine-2/cpu/server.exe": b"new engine",
    }
    preserved = {
        "_runtime/engine-1/edited.json": b"changed by someone",
        "site-packages/removed/notes.txt": b"not listed by any version",
        "models/previous.gguf": b"user model",
        "assets/photo/downloaded.onnx": b"downloaded by Setup",
    }
    files = dropped | current | preserved
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    previous = _manifest(
        *(_row(path, content) for path, content in dropped.items()),
        _row(updated, b"previous kept package"),
        _row(unchanged, current[unchanged]),
        _row("_runtime/engine-1/edited.json", b"original"),
        _row("models/previous.gguf", b"user model"),
    )
    (root / "legacy-only.dll").write_bytes(OLD)
    plan = _plan(_row("legacy-only.dll"), current=current)
    return plan, previous, dropped, current | preserved


@WINDOWS
def test_upgrade_removes_files_only_the_previous_version_shipped(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    plan, previous, dropped, kept = _previous_version_upgrade(root)
    manifest = tmp_path / "previous.json"
    manifest.write_text(json.dumps(previous), encoding="utf-8")

    process, detail = _invoke(tmp_path, root, plan, manifest)

    assert process.returncode == 0, detail
    assert "Removed legacy files: 3;" in detail
    assert not any((root / path).exists() for path in (*dropped, "legacy-only.dll"))
    assert not (root / "_runtime/engine-1/cpu").exists()
    assert all((root / path).read_bytes() == content for path, content in kept.items())


@WINDOWS
@pytest.mark.parametrize("defect", ["not-json", "schema", "traversal", "hash"])
def test_unusable_previous_file_list_still_applies_the_shipped_plan(
    tmp_path: Path, defect: str
) -> None:
    root = tmp_path / "installed"
    plan, previous, dropped, kept = _previous_version_upgrade(root)
    outside = tmp_path / "outside.dll"
    outside.write_bytes(b"outside")
    if defect == "schema":
        previous["schema"] = "unknown/v9"
    elif defect == "traversal":
        previous["inventory"].append(_row("../outside.dll", b"outside"))
    elif defect == "hash":
        previous["inventory"].append({"path": "x.dll", "bytes": 1, "sha256": "not-a-hash"})
    manifest = tmp_path / "previous.json"
    manifest.write_text("{" if defect == "not-json" else json.dumps(previous), encoding="utf-8")

    process, detail = _invoke(tmp_path, root, plan, manifest)

    assert process.returncode == 0, detail
    assert "Previous version file list was not used" in detail
    assert outside.read_bytes() == b"outside"
    assert not (root / "legacy-only.dll").exists()
    assert all((root / path).read_bytes() == content for path, content in (dropped | kept).items())
