from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from puripuly_heart.config import prompts as prompts_module
from puripuly_heart.release_evidence.native_installer_cleanup import (
    LEGACY_SCHEMA,
    NATIVE_SCHEMA,
    PRUNING_SCHEMA,
    RETIRED_PYTHON_SCHEMA,
    cleanup_plan,
    generate_include,
    main,
    normalize_windows_relative,
    obsolete_owned_files,
    read_inventory,
)

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows ownership cleanup handles")


def _row(path: str, data: bytes = b"official legacy file") -> dict:
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _manifest(schema: str, *rows: dict) -> dict:
    return {"schema": schema, "inventory": list(rows)}


def _plan(*rows: dict) -> dict:
    legacy = _manifest(LEGACY_SCHEMA, *rows)
    native = _manifest(NATIVE_SCHEMA, _row("native-only.exe", b"new"))
    return cleanup_plan(json.dumps(legacy).encode(), json.dumps(native).encode())


def test_difference_preserves_shared_paths_regardless_of_hash_case_and_separator() -> None:
    legacy = _manifest(
        LEGACY_SCHEMA,
        _row("MSVCP140_1.dll"),
        _row("SOXR\\soxr.dll"),
        _row("old\\obsolete.dll"),
    )
    native = _manifest(
        NATIVE_SCHEMA,
        _row("msvcp140_1.DLL", b"repaired runtime"),
        _row("soxr/SoXr.dll", b"new soxr"),
    )

    assert [row.path for row in obsolete_owned_files(legacy, native)] == ["old/obsolete.dll"]


def test_known_packaged_user_data_is_preserved_even_if_absent_from_native_inventory() -> None:
    protected = [
        "settings.json",
        "Settings.json.bak",
        "secrets.json",
        ".env",
        ".env.local",
        "prompts/translation_prompt.md",
        "extensions/plugin.py",
        "models/model.onnx",
    ]
    legacy = _manifest(
        LEGACY_SCHEMA, *(_row(path) for path in protected), _row("runtime/obsolete.dll")
    )
    native = _manifest(NATIVE_SCHEMA, _row("app/puripuly_heart/data/prompts/translation_prompt.md"))

    assert [row.path for row in obsolete_owned_files(legacy, native)] == ["runtime/obsolete.dll"]
    plan = cleanup_plan(json.dumps(legacy).encode(), json.dumps(native).encode())
    assert plan["preserved_paths"] == sorted(protected, key=str.casefold)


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


@pytest.mark.parametrize(
    "rows",
    [
        [_row("folder/file"), _row("FOLDER\\FILE")],
        [_row("folder"), _row("folder/file")],
        [{**_row("file"), "bytes": True}],
        [{**_row("file"), "bytes": -1}],
        [{**_row("file"), "bytes": 2**63}],
        [{**_row("file"), "sha256": "0" * 63}],
        [{**_row("file"), "sha256": "g" * 64}],
        [{**_row("file"), "wildcard": True}],
    ],
)
def test_inventory_rejects_ambiguous_or_incomplete_ownership(rows: list[dict]) -> None:
    with pytest.raises(ValueError):
        read_inventory(_manifest(LEGACY_SCHEMA, *rows), LEGACY_SCHEMA)


@pytest.mark.parametrize(
    ("old", "new"),
    [("folder", "folder/new.dll"), ("folder/old.dll", "folder")],
)
def test_difference_rejects_file_directory_cutovers_that_cannot_copy_safely(
    old: str, new: str
) -> None:
    with pytest.raises(ValueError, match="conflicts"):
        obsolete_owned_files(
            _manifest(LEGACY_SCHEMA, _row(old)), _manifest(NATIVE_SCHEMA, _row(new))
        )


def test_plan_uses_exact_input_digest_and_empty_directory_order() -> None:
    legacy = json.dumps(_manifest(LEGACY_SCHEMA, _row("old/a/b.dll"), _row("old/c.dll"))).encode()
    native = json.dumps(_manifest(NATIVE_SCHEMA, _row("native.exe"))).encode()
    plan = cleanup_plan(legacy, native)

    assert plan["native_manifest_sha256"] == hashlib.sha256(native).hexdigest()
    assert plan["legacy_manifest_sha256"] == hashlib.sha256(legacy).hexdigest()
    assert plan["directories"] == ["old/a", "old"]
    changed = cleanup_plan(legacy, native + b"\n")
    assert changed["native_manifest_sha256"] != plan["native_manifest_sha256"]
    assert changed["inventory"] == plan["inventory"]


def test_generator_never_overwrites_manifests_and_invalid_input_creates_no_include(
    tmp_path: Path,
) -> None:
    legacy = tmp_path / "legacy.json"
    native = tmp_path / "native.json"
    output = tmp_path / "cleanup.iss"
    legacy.write_text(json.dumps(_manifest(LEGACY_SCHEMA, _row("old.dll"))), encoding="utf-8")
    native.write_text(json.dumps(_manifest(NATIVE_SCHEMA, _row("native.dll"))), encoding="utf-8")
    before = legacy.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        generate_include(legacy, native, legacy)
    assert legacy.read_bytes() == before
    native.write_text(json.dumps(_manifest(NATIVE_SCHEMA, _row("../user"))), encoding="utf-8")
    with pytest.raises(ValueError):
        generate_include(legacy, native, output)
    assert not output.exists()


def _selected_packaging() -> tuple[dict[str, bytes], dict[str, bytes], dict]:
    removed = {
        "site-packages/numpy/_core/tests/test_numeric.py": b"numpy-test",
        "site-packages/scipy/signal/tests/test_signaltools.py": b"scipy-test",
    }
    old_preloads = {
        f"_runtime/local_qwen/{name}": f"python-onnx-{name}".encode()
        for name in ("onnxruntime.dll", "onnxruntime_providers_shared.dll")
    }
    current = {
        **{
            path.replace("_runtime/local_qwen/", "site-packages/onnxruntime/capi/"): payload
            for path, payload in old_preloads.items()
        },
        "site-packages/numpy/testing/__init__.py": b"public-testing-helper",
        "site-packages/scipy/_lib/_testutils.py": b"scipy-import-helper",
    }
    obsolete = {**removed, **old_preloads}
    evidence = {
        "schema": PRUNING_SCHEMA,
        "removed_files": [_row(path, payload) for path, payload in removed.items()],
        "obsolete_files": [_row(path, payload) for path, payload in obsolete.items()],
    }
    return obsolete, current, evidence


def _selected_plan(
    current: dict[str, bytes], evidence: dict, *legacy_rows: dict, retired: tuple[dict, ...] = ()
) -> dict:
    return cleanup_plan(
        json.dumps(_manifest(LEGACY_SCHEMA, _row("legacy-only.dll"), *legacy_rows)).encode(),
        json.dumps(
            _manifest(NATIVE_SCHEMA, *(_row(path, payload) for path, payload in current.items()))
        ).encode(),
        json.dumps(evidence).encode(),
        retired_python_bytes=(
            json.dumps(_manifest(RETIRED_PYTHON_SCHEMA, *retired)).encode() if retired else None
        ),
    )


def test_packaging_cleanup_merges_exact_obsolete_identities_and_pins_both_inputs() -> None:
    obsolete, current, evidence = _selected_packaging()
    duplicate = evidence["removed_files"][0]
    plan = _selected_plan(current, evidence, duplicate)

    assert plan["inventory"] == sorted(
        [_row("legacy-only.dll"), *(_row(path, payload) for path, payload in obsolete.items())],
        key=lambda row: row["path"].casefold(),
    )
    assert not any(row["path"] in current for row in plan["inventory"])
    assert not any(row["path"].startswith("_runtime/") for row in evidence["removed_files"])
    assert (
        plan["packaging_pruning_sha256"]
        == hashlib.sha256(json.dumps(evidence).encode()).hexdigest()
    )
    assert (
        plan["native_manifest_sha256"]
        == hashlib.sha256(
            json.dumps(
                _manifest(
                    NATIVE_SCHEMA, *(_row(path, payload) for path, payload in current.items())
                )
            ).encode()
        ).hexdigest()
    )


@pytest.mark.parametrize(
    "defect",
    [
        "schema",
        "missing-array",
        "invalid-row",
        "unsafe-path",
        "duplicate-removed",
        "duplicate-obsolete",
        "mismatched-removed",
        "missing-obsolete",
        "unproven-obsolete",
        "claimed-preload-removal",
    ],
)
def test_packaging_cleanup_rejects_ambiguous_or_unproven_evidence(defect: str) -> None:
    _, current, evidence = _selected_packaging()
    row = evidence["removed_files"][0]
    if defect == "schema":
        evidence["schema"] = "unknown"
    elif defect == "missing-array":
        del evidence["removed_files"]
    elif defect == "invalid-row":
        row["bytes"] = True
    elif defect == "unsafe-path":
        row["path"] = "../outside.dll"
    elif defect == "duplicate-removed":
        evidence["removed_files"].append({**row, "path": row["path"].upper().replace("/", "\\")})
    elif defect == "duplicate-obsolete":
        evidence["obsolete_files"].append(dict(row))
    elif defect == "mismatched-removed":
        row["sha256"] = "0" * 64
    elif defect == "missing-obsolete":
        evidence["obsolete_files"] = evidence["obsolete_files"][1:]
    elif defect == "unproven-obsolete":
        evidence["obsolete_files"].append(_row("unknown-old.dll"))
    else:
        evidence["removed_files"].append(evidence["obsolete_files"][-1])
    with pytest.raises(ValueError):
        _selected_plan(current, evidence)


@pytest.mark.parametrize(
    "path",
    [
        "unins000.dat",
        "old/unowned.dll",
        "models/old/model.onnx",
        "settings.json",
        "site-packages/numpy/testing/__init__.py",
        "site-packages/Scripts/sherpa-onnx-c-api.dll",
        "kanaria_asr_worker/onnxruntime.dll",
        "site-packages/colorama/tests/test_ansi.py",
    ],
)
def test_packaging_cleanup_never_extends_to_unselected_or_user_paths(path: str) -> None:
    _, current, evidence = _selected_packaging()
    row = _row(path)
    evidence["removed_files"].append(row)
    evidence["obsolete_files"].append(row)
    with pytest.raises(ValueError):
        _selected_plan(current, evidence)


@pytest.mark.parametrize("defect", ["current-file", "current-parent", "current-child"])
def test_packaging_cleanup_rejects_current_path_and_ancestor_conflicts(defect: str) -> None:
    _, current, evidence = _selected_packaging()
    row = evidence["removed_files"][0]
    if defect == "current-file":
        current[row["path"].upper().replace("/", "\\")] = b"new-current-bytes"
    elif defect == "current-parent":
        current["site-packages/numpy/_core/tests"] = b"current-file"
    else:
        current[row["path"] + "/new"] = b"current-file"
    with pytest.raises(ValueError):
        _selected_plan(current, evidence)


def test_packaging_cleanup_preserves_independent_exact_ownership_alternatives() -> None:
    _, current, evidence = _selected_packaging()
    path = "_runtime/local_qwen/onnxruntime.dll"
    legacy = _row(path, b"legacy-onnx")
    selected = next(row for row in evidence["obsolete_files"] if row["path"] == path)
    retired = _row(path, b"native-2.10-onnx")
    plan = _selected_plan(current, evidence, legacy, retired=(retired,))
    item = next(row for row in plan["inventory"] if row["path"] == path)

    assert plan["schema"] == "puripuly-heart/native-installer-cleanup/v2"
    assert item == {
        **legacy,
        "alternative_identities": [
            {"bytes": selected["bytes"], "sha256": selected["sha256"]},
            {"bytes": retired["bytes"], "sha256": retired["sha256"]},
        ],
    }


@pytest.mark.parametrize("defect", ["missing", "changed"])
def test_packaging_cleanup_requires_matching_retained_python_onnxruntime(defect: str) -> None:
    _, current, evidence = _selected_packaging()
    path = "site-packages/onnxruntime/capi/onnxruntime.dll"
    if defect == "missing":
        del current[path]
    else:
        current[path] = b"different-build"
    old_path = "_runtime/local_qwen/onnxruntime.dll"
    with pytest.raises(ValueError):
        _selected_plan(current, evidence, retired=(_row(old_path, b"old-wheel-counterpart"),))


def test_generator_cli_accepts_optional_pruning_evidence_and_never_overwrites_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    obsolete, current, evidence = _selected_packaging()
    legacy = tmp_path / "legacy.json"
    native = tmp_path / "native.json"
    pruning = tmp_path / "native-packaging-pruning.json"
    output = tmp_path / "cleanup.iss"
    legacy.write_text(json.dumps(_manifest(LEGACY_SCHEMA, _row("legacy-only.dll"))))
    native.write_text(
        json.dumps(
            _manifest(NATIVE_SCHEMA, *(_row(path, payload) for path, payload in current.items()))
        )
    )
    pruning.write_text(json.dumps(evidence))
    original = pruning.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        generate_include(legacy, native, pruning, pruning)
    assert pruning.read_bytes() == original
    assert (
        main(
            [
                "--legacy-manifest",
                str(legacy),
                "--native-manifest",
                str(native),
                "--packaging-pruning",
                str(pruning),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["obsolete_files"] == len(obsolete) + 1
    assert result["native_manifest_sha256"] == hashlib.sha256(native.read_bytes()).hexdigest()
    assert output.stat().st_size > 0
    evidence["obsolete_files"].append(_row("../unowned"))
    pruning.write_text(json.dumps(evidence))
    output.unlink()
    with pytest.raises(ValueError):
        generate_include(legacy, native, output, pruning)
    assert not output.exists()


def test_retired_releases_accept_every_shipped_identity_of_a_path() -> None:
    dropped = "site-packages/bin/tool.exe"
    current = "site-packages/shared.py"
    first, second = _row(dropped, b"first release"), _row(dropped, b"second release")
    retired = _manifest(RETIRED_PYTHON_SCHEMA, _row("already-retired.dll"))
    retired["releases"] = [
        {"version": "2.0.0", "inventory": [second, _row(current, b"older shared")]},
        {"version": "1.0.0", "inventory": [first]},
    ]
    legacy = json.dumps(_manifest(LEGACY_SCHEMA, _row("legacy.dll"))).encode()
    native = json.dumps(_manifest(NATIVE_SCHEMA, _row(current, b"new shared"))).encode()

    plan = cleanup_plan(legacy, native, retired_python_bytes=json.dumps(retired).encode())

    owned = {row["path"]: row for row in plan["inventory"]}
    assert set(owned) == {"already-retired.dll", "legacy.dll", dropped}
    assert owned[dropped] == {
        **second,
        "alternative_identities": [{"bytes": first["bytes"], "sha256": first["sha256"]}],
    }
    retired["releases"][1]["inventory"].append(second)
    with pytest.raises(ValueError, match="duplicate"):
        cleanup_plan(legacy, native, retired_python_bytes=json.dumps(retired).encode())


def test_maintained_ownership_data_retires_known_upgrade_leftovers() -> None:
    data = ROOT / "native/windows_host"
    native = json.dumps(_manifest(NATIVE_SCHEMA, _row("PuriPulyHeart.exe"))).encode()

    plan = cleanup_plan(
        (data / "legacy-pyinstaller-v2.7.0.json").read_bytes(),
        native,
        retired_python_bytes=(data / "retired-native-python.json").read_bytes(),
    )

    roots = {"/".join(row["path"].split("/")[:2]) for row in plan["inventory"]}
    assert {
        "_runtime/llama.cpp-b10423",
        "_runtime/llama.cpp-b11537",
        "site-packages/elevenlabs",
        "site-packages/dashscope",
    } <= roots


def _invoke(
    tmp_path: Path, root: Path, plan: dict, previous_manifest: Path | None = None
) -> tuple[subprocess.CompletedProcess, str]:
    plan_path = tmp_path / "plan.json"
    result_path = tmp_path / "result.txt"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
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


def _selected_upgrade(
    root: Path,
) -> tuple[dict, dict[str, bytes], dict[str, bytes], dict[str, bytes]]:
    obsolete, current, evidence = _selected_packaging()
    protected = {
        "unins000.dat": b"installer-generated-data",
        "settings.json": b"saved-user-settings",
        "models/japanese/sentinel": b"separately-provisioned-model",
        "site-packages/scipy/signal/tests/user.py": b"unlisted-user-file",
        "_runtime/local_qwen/private.dll": b"unrecognized-runtime",
    }
    for path, payload in {
        "legacy-only.dll": b"official legacy file",
        **obsolete,
        **current,
        **protected,
    }.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    plan = _selected_plan(
        current,
        evidence,
        _row("_runtime/local_qwen/onnxruntime.dll", b"legacy-onnx"),
    )
    return plan, obsolete, current, protected


@WINDOWS
def test_selected_native_upgrade_removes_only_proven_obsolete_files_and_keeps_counterparts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "installed"
    plan, obsolete, current, protected = _selected_upgrade(root)
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert all(not (root / path).exists() for path in obsolete)
    assert not (root / "legacy-only.dll").exists()
    assert all((root / path).read_bytes() == payload for path, payload in current.items())
    assert all((root / path).read_bytes() == payload for path, payload in protected.items())
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert all((root / path).read_bytes() == payload for path, payload in current.items())
    assert all((root / path).read_bytes() == payload for path, payload in protected.items())


@WINDOWS
@pytest.mark.parametrize("cause", ["hash", "size", "locked", "hardlink", "junction"])
def test_selected_native_upgrade_makes_partial_progress_and_safely_retries(
    tmp_path: Path, cause: str
) -> None:
    root = tmp_path / "installed"
    plan, obsolete, current, protected = _selected_upgrade(root)
    relative = (
        "site-packages/numpy/_core/tests/test_numeric.py"
        if cause == "junction"
        else "_runtime/local_qwen/onnxruntime.dll"
    )
    path = root / relative
    original = obsolete[relative]
    outside = tmp_path / "outside"
    handle = None
    link = None
    if cause == "hash":
        path.write_bytes(b"x" * len(original))
    elif cause == "size":
        path.write_bytes(b"x")
    elif cause == "locked":
        handle = path.open("rb")
    elif cause == "hardlink":
        os.link(path, outside)
    else:
        link = path.parent
        link.rename(outside)
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True,
            check=True,
        )
    try:
        before = path.read_bytes()
        process, detail = _invoke(tmp_path, root, plan)
        assert process.returncode == 0, detail
        assert str(link or path) in detail
        assert path.read_bytes() == before
        assert all(not (root / name).exists() for name in obsolete if name != relative)
        assert not (root / "legacy-only.dll").exists()
        assert all((root / name).read_bytes() == payload for name, payload in current.items())
        assert all((root / name).read_bytes() == payload for name, payload in protected.items())
    finally:
        if handle is not None:
            handle.close()
        if link is not None:
            link.rmdir()
    if cause in {"hash", "size"}:
        path.write_bytes(original)
    elif cause == "hardlink":
        outside.unlink()
    elif cause == "junction":
        path.parent.mkdir()
        path.write_bytes(original)
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert not path.exists()
    if cause == "junction":
        assert (outside / path.name).read_bytes() == original
    assert all((root / name).read_bytes() == payload for name, payload in current.items())
    assert all((root / name).read_bytes() == payload for name, payload in protected.items())


@WINDOWS
@pytest.mark.parametrize("identity", ["legacy", "selected", "retired", "unrelated"])
@pytest.mark.parametrize("same_size", [False, True])
def test_selected_upgrade_accepts_only_complete_independent_identities_without_false_failure(
    tmp_path: Path, identity: str, same_size: bool
) -> None:
    root = tmp_path / "installed"
    _, obsolete, current, protected = _selected_upgrade(root)
    relative = "_runtime/local_qwen/onnxruntime.dll"
    path = root / relative
    selected = obsolete[relative]
    legacy = b"l" * len(selected) if same_size else b"legacy-onnx"
    _, _, evidence = _selected_packaging()
    retired = b"r" * (len(selected) if same_size else len(selected) + 1)
    plan = _selected_plan(
        current, evidence, _row(relative, legacy), retired=(_row(relative, retired),)
    )
    payload = {
        "legacy": legacy,
        "selected": selected,
        "retired": retired,
        "unrelated": b"x" * len(retired),
    }[identity]
    path.write_bytes(payload)

    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    if identity == "unrelated":
        assert path.read_bytes() == payload
        assert str(path) in detail
    else:
        assert not path.exists()
        assert "preserved inaccessible or changed paths: 0." in detail
    assert all(not (root / name).exists() for name in obsolete if name != relative)
    assert all((root / name).read_bytes() == data for name, data in current.items())
    assert all((root / name).read_bytes() == data for name, data in protected.items())


@WINDOWS
def test_native_python_upgrade_removes_old_distributions_and_loose_source(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    site = root / "site-packages"
    packages = {
        "onnxruntime": ("1.28.0", "1.32.0"),
        "sherpa_onnx": ("1.13.4", "1.13.8", "2.0.3"),
        "sherpa_onnx_core": ("1.13.4", "1.13.8", "2.0.3"),
        "zeroconf": ("0.150.0", "0.154.0"),
    }
    retained = {"onnxruntime": {"1.32.0"}, "zeroconf": {"0.154.0"}}
    old = {"third_party/soxr/zeroconf-0.150.0.tar.gz": b"old licensed source"}
    shared = "site-packages/zeroconf/__init__.py"
    prior_shared = {shared: b"old zeroconf module"}
    current = {
        "third_party/soxr/zeroconf-0.154.0.tar.gz": b"new licensed source",
        shared: b"new zeroconf module",
    }
    protected = {
        "site-packages/flet-1.0.5.dist-info/METADATA": b"not owned by this migration",
        "third_party/soxr/custom-source.tar.gz": b"user-supplied archive",
    }
    for name, versions in packages.items():
        for version in versions:
            files = current if version in retained.get(name, ()) else old
            prefix = f"site-packages/{name}-{version}.dist-info"
            files[f"{prefix}/METADATA"] = f"Name: {name}\nVersion: {version}\n".encode()
            files[f"{prefix}/WHEEL"] = b"Wheel-Version: 1.0\n"
    for path, content in (old | current | protected).items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)

    def versions(name: str) -> set[str]:
        return {
            dist.version
            for dist in importlib.metadata.Distribution.discover(name=name, path=[str(site)])
        }

    assert {name: versions(name) for name in packages} == {
        name: set(versions_) for name, versions_ in packages.items()
    }
    retired = tmp_path / "retired.json"
    retired.write_text(
        json.dumps(
            _manifest(
                RETIRED_PYTHON_SCHEMA,
                *(_row(path, content) for path, content in (old | prior_shared).items()),
            )
        )
    )
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(_manifest(LEGACY_SCHEMA, _row("already-absent.dll"))))
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps(_manifest(NATIVE_SCHEMA, *(_row(path, data) for path, data in current.items())))
    )
    plan = generate_include(legacy, native, tmp_path / "cleanup.iss", retired_python=retired)
    process, detail = _invoke(tmp_path, root, plan)

    assert process.returncode == 0, detail
    assert {name: versions(name) for name in packages} == {
        name: retained.get(name, set()) for name in packages
    }
    assert all(not (root / path).exists() for path in old)
    assert all((root / path).read_bytes() == data for path, data in (current | protected).items())


@WINDOWS
@pytest.mark.parametrize("defect", ["duplicate", "invalid-size", "invalid-hash", "not-array"])
def test_helper_rejects_invalid_alternative_identities_before_any_deletion(
    tmp_path: Path, defect: str
) -> None:
    root = tmp_path / "installed"
    plan, obsolete, current, protected = _selected_upgrade(root)
    item = next(row for row in plan["inventory"] if row["path"] == "legacy-only.dll")
    identity = {"bytes": item["bytes"], "sha256": item["sha256"]}
    if defect == "invalid-size":
        identity["bytes"] = True
    elif defect == "invalid-hash":
        identity["sha256"] = "not-a-hash"
    item["alternative_identities"] = identity if defect == "not-array" else [identity]
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode != 0
    assert detail
    assert (root / "legacy-only.dll").exists()
    assert all((root / name).read_bytes() == data for name, data in obsolete.items())
    assert all((root / name).read_bytes() == data for name, data in current.items())
    assert all((root / name).read_bytes() == data for name, data in protected.items())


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
@pytest.mark.parametrize(
    "unsafe", ["../outside.dll", "old.dll:stream", "old.dll.", "dir/../outside.dll"]
)
def test_helper_rejects_unsafe_candidates_before_touching_any_file(
    tmp_path: Path, unsafe: str
) -> None:
    root = tmp_path / "installed"
    root.mkdir()
    exact = root / "old.dll"
    outside = tmp_path / "outside.dll"
    exact.write_bytes(b"official legacy file")
    outside.write_bytes(b"official legacy file")
    plan = _plan(_row("old.dll"))
    plan["inventory"].append(_row(unsafe))
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode != 0
    assert detail
    assert exact.read_bytes() == outside.read_bytes() == b"official legacy file"


@WINDOWS
def test_helper_refuses_a_plan_that_attempts_protected_data_cleanup(tmp_path: Path) -> None:
    root = tmp_path / "installed"
    (root / "prompts").mkdir(parents=True)
    prompt = root / "prompts/translation_prompt.md"
    prompt.write_bytes(b"official legacy file")
    plan = _plan(_row("old.dll"))
    plan["inventory"].append(_row("prompts/translation_prompt.md"))
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode != 0
    assert "prompts/translation_prompt.md" in detail
    assert prompt.read_bytes() == b"official legacy file"


@WINDOWS
def test_empty_cleanup_inventory_succeeds_without_creating_or_deleting_the_root(
    tmp_path: Path,
) -> None:
    row = _row("common.dll")
    plan = cleanup_plan(
        json.dumps(_manifest(LEGACY_SCHEMA, row)).encode(),
        json.dumps(_manifest(NATIVE_SCHEMA, row)).encode(),
    )
    root = tmp_path / "absent"
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert not root.exists()


def _native_worker_upgrade(root: Path) -> tuple[dict, dict[str, bytes], dict[str, bytes]]:
    root.mkdir()
    old_names = (
        "PuriPulyHeartGpuWorker.exe",
        "transcribe.dll",
        "ggml.dll",
        "ggml-base.dll",
        "ggml-vulkan.dll",
        "ggml-cpu-x64.dll",
        "ggml-cpu-retired.dll",
    )
    prior = {name: f"prior-owned-{name}".encode() for name in old_names}
    for name, payload in prior.items():
        (root / name).write_bytes(payload)
    current = {
        name: f"current-owned-{name}".encode()
        for name in ("PuriPulyHeartASRWorker.exe", *old_names[1:-1])
    }
    current["_runtime/local_qwen/onnxruntime.dll"] = b"current-japanese-runtime"
    current["_runtime/local_qwen/onnxruntime_providers_shared.dll"] = b"current-japanese-shared"
    for name, payload in current.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    inventory = {
        "schema_version": 1,
        "cpu_selection": "upstream-cpuid",
        "build_id": "a" * 32,
        "files": [
            {"path": name, "sha256": hashlib.sha256(payload).hexdigest()}
            for name, payload in prior.items()
        ],
    }
    (root / "gpu-worker-runtime.json").write_text(json.dumps(inventory), encoding="utf-8")
    native_bytes = json.dumps(
        _manifest(NATIVE_SCHEMA, *(_row(name, payload) for name, payload in current.items()))
    ).encode()
    (root / "native-artifact-manifest.json").write_bytes(native_bytes)
    legacy_bytes = json.dumps(
        _manifest(
            LEGACY_SCHEMA,
            _row("historical-marker.dll"),
            _row("_runtime/local_qwen/onnxruntime.dll", b"old-cache-bytes"),
        )
    ).encode()
    return cleanup_plan(legacy_bytes, native_bytes), prior, current


@WINDOWS
def test_native_upgrade_retires_only_old_owned_worker_inventory_and_obsolete_dll(tmp_path):
    root = tmp_path / "installed"
    plan, prior, current = _native_worker_upgrade(root)
    protected = {
        "user.dll": b"unlisted-user-dll",
        "models/parakeet-tdt-ctc-0.6b-ja-int8-sherpa/sentinel": b"japanese-model",
        "models/qwen3-asr-1.7b-q6-k-transcribe-vulkan/sentinel": b"gpu-model",
        "settings.json": b"settings",
    }
    for name, payload in protected.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert not (root / "PuriPulyHeartGpuWorker.exe").exists()
    assert not (root / "ggml-cpu-retired.dll").exists()
    assert not (root / "gpu-worker-runtime.json").exists()
    assert all((root / name).read_bytes() == payload for name, payload in current.items())
    assert all((root / name).read_bytes() == payload for name, payload in protected.items())
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert all((root / name).read_bytes() == payload for name, payload in current.items())


def _previous_version_upgrade(root: Path) -> tuple[dict, dict, dict[str, bytes], dict[str, bytes]]:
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
    native = json.dumps(
        _manifest(NATIVE_SCHEMA, *(_row(path, data) for path, data in current.items()))
    ).encode()
    files = dropped | current | preserved | {"native-artifact-manifest.json": native}
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    previous = _manifest(
        NATIVE_SCHEMA,
        *(_row(path, content) for path, content in dropped.items()),
        _row(updated, b"previous kept package"),
        _row(unchanged, current[unchanged]),
        _row("_runtime/engine-1/edited.json", b"original"),
        _row("models/previous.gguf", b"user model"),
    )
    legacy = json.dumps(_manifest(LEGACY_SCHEMA, _row("legacy-only.dll"))).encode()
    (root / "legacy-only.dll").write_bytes(b"official legacy file")
    return cleanup_plan(legacy, native), previous, dropped, current | preserved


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
        previous["schema"] = LEGACY_SCHEMA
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


@WINDOWS
@pytest.mark.parametrize("cause", ["modified", "open-handle"])
def test_native_upgrade_partial_failure_keeps_old_inventory_for_safe_retry(tmp_path, cause):
    root = tmp_path / "installed"
    plan, prior, current = _native_worker_upgrade(root)
    worker = root / "PuriPulyHeartGpuWorker.exe"
    previous = tmp_path / "previous.json"
    inventory = "gpu-worker-runtime.json"
    listed = {**prior, inventory: (root / inventory).read_bytes()}
    previous.write_text(
        json.dumps(_manifest(NATIVE_SCHEMA, *(_row(name, data) for name, data in listed.items())))
    )
    handle = None
    try:
        if cause == "modified":
            worker.write_bytes(b"changed-unowned-worker")
        else:
            handle = worker.open("rb")
        process, detail = _invoke(tmp_path, root, plan, previous)
        assert process.returncode == 0, detail
        assert worker.exists()
        assert (root / "gpu-worker-runtime.json").exists()
        assert not (root / "ggml-cpu-retired.dll").exists()
        assert all((root / name).read_bytes() == payload for name, payload in current.items())
    finally:
        if handle is not None:
            handle.close()
    if cause == "modified":
        worker.write_bytes(prior[worker.name])
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode == 0, detail
    assert not worker.exists()
    assert not (root / "gpu-worker-runtime.json").exists()


@WINDOWS
@pytest.mark.parametrize("defect", ["current-hash", "unknown-entry", "traversal"])
def test_native_upgrade_rejects_unproven_ownership_before_deleting_anything(tmp_path, defect):
    root = tmp_path / "installed"
    plan, prior, current = _native_worker_upgrade(root)
    if defect == "current-hash":
        path = root / "native-artifact-manifest.json"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        inventory_path = root / "gpu-worker-runtime.json"
        inventory = json.loads(inventory_path.read_text())
        inventory["files"].append(
            {
                "path": "user.dll" if defect == "unknown-entry" else "../outside.dll",
                "sha256": hashlib.sha256(b"user-content").hexdigest(),
            }
        )
        inventory_path.write_text(json.dumps(inventory))
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode != 0
    assert (root / "PuriPulyHeartGpuWorker.exe").read_bytes() == prior["PuriPulyHeartGpuWorker.exe"]
    assert (root / "ggml-cpu-retired.dll").read_bytes() == prior["ggml-cpu-retired.dll"]
    assert (root / "gpu-worker-runtime.json").exists()
    assert all((root / name).read_bytes() == payload for name, payload in current.items())


@WINDOWS
@pytest.mark.parametrize(
    "inventory_name", ["gpu-worker-runtime.json", "native-artifact-manifest.json"]
)
def test_native_upgrade_never_follows_inventory_reparse_targets(tmp_path, inventory_name):
    root = tmp_path / "installed"
    plan, prior, current = _native_worker_upgrade(root)
    path = root / inventory_name
    target = tmp_path / inventory_name
    path.rename(target)
    original = target.read_bytes()
    try:
        path.symlink_to(target)
    except OSError as error:
        pytest.skip(f"symlink permission unavailable: {type(error).__name__}")
    process, detail = _invoke(tmp_path, root, plan)
    assert process.returncode != 0
    assert target.read_bytes() == original
    assert (root / "PuriPulyHeartGpuWorker.exe").read_bytes() == prior["PuriPulyHeartGpuWorker.exe"]
    assert (root / "ggml-cpu-retired.dll").exists()


@WINDOWS
def test_prompt_relocation_cleanup_preserves_customizations_and_usable_package_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "installed"
    packaged = root / "app/puripuly_heart/data/prompts"
    shutil.copytree(ROOT / "src/puripuly_heart/data/prompts", packaged)
    current = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in packaged.rglob("*")
        if path.is_file()
    }
    matching = root / "app/prompts/translation_prompt.md"
    matching.parent.mkdir(parents=True)
    matching.write_bytes((packaged / "translation_prompt.md").read_bytes())
    modified = root / "app/prompts/prompt-rules/target-language/english.md"
    modified.parent.mkdir(parents=True)
    customized = b"x" * len((packaged / "prompt-rules/target-language/english.md").read_bytes())
    modified.write_bytes(customized)
    unknown = root / "app/prompts/unrecognized.md"
    unknown.write_bytes(b"unrecognized custom prompt")
    user_prompt = root / "prompts/translation_prompt.md"
    user_prompt.parent.mkdir()
    user_prompt.write_bytes(b"saved user customization")
    legacy = _manifest(LEGACY_SCHEMA, _row("prompts/translation_prompt.md"))
    native = _manifest(
        NATIVE_SCHEMA, *(_row(path, content) for path, content in sorted(current.items()))
    )
    plan = cleanup_plan(json.dumps(legacy).encode(), json.dumps(native).encode())

    assert {row["path"]: (row["bytes"], row["sha256"]) for row in plan["inventory"]} == {
        path.replace("app/puripuly_heart/data/prompts/", "app/prompts/", 1): (
            len(content),
            hashlib.sha256(content).hexdigest(),
        )
        for path, content in current.items()
    }
    assert plan["preserved_paths"] == ["prompts/translation_prompt.md"]
    process, detail = _invoke(tmp_path, root, plan)

    assert process.returncode == 0, detail
    assert not matching.exists()
    assert modified.read_bytes() == customized
    assert unknown.read_bytes() == b"unrecognized custom prompt"
    assert user_prompt.read_bytes() == b"saved user customization"
    assert all((root / path).read_bytes() == content for path, content in current.items())
    monkeypatch.delenv("PURIPULY_HEART_PROMPTS_DIR", raising=False)
    monkeypatch.setenv("PURIPULY_HEART_NATIVE_RESOURCE_ROOT", str(root / "app"))
    prompts_module._reset_prompt_cache_for_tests()
    assert prompts_module.get_prompts_dir() == packaged
    rendered = prompts_module.render_translation_prompt_template(
        prompts_module.get_translation_prompt_template(),
        source_name="Korean",
        target_name="English",
    )
    assert "Use contractions" in rendered
    assert "## Examples" not in rendered
    assert "${" not in rendered


def test_prompt_relocation_cleanup_keeps_each_known_owned_identity() -> None:
    path = "app/prompts/translation_prompt.md"
    legacy_row = _row(path, b"known older bundled prompt")
    current_row = _row(
        "app/puripuly_heart/data/prompts/translation_prompt.md", b"byte-identical moved prompt"
    )
    legacy = _manifest(LEGACY_SCHEMA, legacy_row)
    native = _manifest(NATIVE_SCHEMA, current_row)

    plan = cleanup_plan(json.dumps(legacy).encode(), json.dumps(native).encode())

    assert plan["inventory"] == [
        {
            **legacy_row,
            "alternative_identities": [
                {"bytes": current_row["bytes"], "sha256": current_row["sha256"]}
            ],
        }
    ]
