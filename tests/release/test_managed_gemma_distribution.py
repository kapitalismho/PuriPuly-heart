from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.release import managed_gemma_distribution as distribution
from scripts.release.native_distribution import NativeArtifactLayout

ROOT = Path(__file__).resolve().parents[2]


def _write_package_provenance(package_root: Path) -> None:
    provenance_root = package_root / distribution.PROVENANCE_RELATIVE_DIR
    provenance_root.mkdir(parents=True)
    for name in distribution.PROVENANCE_FILENAMES:
        source = ROOT / distribution.PROVENANCE_RELATIVE_DIR / name
        target = provenance_root / name
        target.write_bytes(source.read_bytes())
    notice_path = package_root / "app" / distribution.NOTICE_RELATIVE_PATH
    notice_path.parent.mkdir(parents=True)
    notice_path.write_bytes((ROOT / "src" / distribution.NOTICE_RELATIVE_PATH).read_bytes())


def _write_package(package_root: Path) -> None:
    runtime_root = package_root / distribution.PACKAGED_RUNTIME_RELATIVE_DIR
    archives: dict[str, object] = {}
    for contract in distribution.ARCHIVES:
        backend_root = runtime_root / contract.backend
        backend_root.mkdir(parents=True)
        records = []
        for name in sorted(contract.required_files):
            path = backend_root / name
            path.write_bytes(f"{contract.backend}:{name}".encode())
            records.append({"path": name})
        archives[contract.backend] = {**contract.identity(), "files": records}
    _write_package_provenance(package_root)
    manifest = {
        "schema": distribution.MANIFEST_SCHEMA,
        "release": {
            "build": distribution.LLAMA_CPP_BUILD,
            "commit": distribution.LLAMA_CPP_COMMIT,
            "url": distribution.RELEASE_URL,
            "runtime_dirname": distribution.LLAMA_CPP_RUNTIME_DIRNAME,
            "packaged_relative_dir": distribution.PACKAGED_RUNTIME_RELATIVE_DIR.as_posix(),
        },
        "archives": archives,
        "provenance": list(distribution.PROVENANCE_FILENAMES),
    }
    (runtime_root / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_runtime_archive_stages_only_server_dependency_closure(tmp_path: Path) -> None:
    contract = distribution.ARCHIVES[0]
    archive_path = tmp_path / contract.filename
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name in sorted(distribution.COMMON_REQUIRED_FILES):
            archive.writestr(name, name)
        archive.writestr("llama-cli.exe", "excluded")
        archive.writestr("llama-quantize-impl.dll", "excluded")
        archive.writestr("llama-connect.exe", "excluded")

    records = distribution._extract_runtime_archive(
        archive_path,
        tmp_path / "runtime",
        contract,
    )

    assert {record["path"] for record in records} == distribution.COMMON_REQUIRED_FILES
    assert all(set(record) == {"path"} for record in records)
    assert {path.name for path in (tmp_path / "runtime").iterdir()} == (
        distribution.COMMON_REQUIRED_FILES
    )


@pytest.mark.parametrize(
    "forbidden_name",
    [
        "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
        "mtp-gemma-4-E4B-it.gguf",
        "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
        "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        "mmproj-model-f16.gguf",
    ],
)
def test_runtime_archive_rejects_model_artifacts(
    tmp_path: Path,
    forbidden_name: str,
) -> None:
    contract = distribution.ARCHIVES[0]
    archive_path = tmp_path / contract.filename
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name in sorted(distribution.COMMON_REQUIRED_FILES):
            archive.writestr(name, name)
        archive.writestr(forbidden_name, "model")

    with pytest.raises(RuntimeError, match="model artifact"):
        distribution._extract_runtime_archive(
            archive_path,
            tmp_path / "runtime",
            contract,
        )


def test_package_verifier_proves_both_backends_and_no_model_weights(tmp_path: Path) -> None:
    _write_package(tmp_path)

    result = distribution.verify_package(tmp_path)

    assert result["backends"] == ["cpu", "vulkan"]
    assert result["launched_backends"] == []
    assert result["model_artifacts"] == []


def test_runtime_root_validator_binds_release_and_required_files(tmp_path: Path) -> None:
    _write_package(tmp_path)
    runtime_root = tmp_path / distribution.PACKAGED_RUNTIME_RELATIVE_DIR

    manifest = distribution.validate_runtime_root(runtime_root)

    assert manifest["release"]["build"] == distribution.LLAMA_CPP_BUILD
    assert manifest["release"]["commit"] == distribution.LLAMA_CPP_COMMIT

    server = runtime_root / "vulkan" / "llama-server.exe"
    server.write_bytes(b"rebuilt pinned runtime")
    assert distribution.validate_runtime_root(runtime_root) == manifest
    server.unlink()
    with pytest.raises(RuntimeError, match="runtime file not found"):
        distribution.validate_runtime_root(runtime_root)


def test_runtime_manifest_rejects_wrong_archive_digest(tmp_path: Path) -> None:
    _write_package(tmp_path)
    runtime_root = tmp_path / distribution.PACKAGED_RUNTIME_RELATIVE_DIR
    manifest_path = runtime_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["archives"]["cpu"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(RuntimeError, match="cpu llama.cpp archive identity mismatch"):
        distribution.validate_runtime_root(runtime_root)


@pytest.mark.parametrize(
    "name",
    [
        "unexpected.gguf",
        "ggml-cuda.dll",
        "cublasLt64_13.dll",
        "nvrtc64_130_0.dll",
        "cudart64_12.dll",
        "cublas64_12.dll",
        "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
        "transcribe_cpp_native_cu12-0.6.0-py3-none-win_amd64.whl",
    ],
)
def test_package_verifier_rejects_downloads_anywhere_in_installed_tree(
    tmp_path: Path, name: str
) -> None:
    _write_package(tmp_path)
    payload = tmp_path / "puripuly_heart" / "data" / "models" / name
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"download")

    with pytest.raises(RuntimeError, match="found in package"):
        distribution.verify_package(tmp_path)


def test_package_verifier_accepts_provenance_line_ending_changes(tmp_path: Path) -> None:
    _write_package(tmp_path)
    provenance_root = tmp_path / distribution.PROVENANCE_RELATIVE_DIR
    for name in distribution.PROVENANCE_FILENAMES:
        path = provenance_root / name
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    notice = tmp_path / "app" / distribution.NOTICE_RELATIVE_PATH
    notice.write_bytes(notice.read_bytes().replace(b"\n", b"\r\n"))

    result = distribution.verify_package(tmp_path)

    assert result["backends"] == ["cpu", "vulkan"]


def test_package_verifier_rejects_empty_license(tmp_path: Path) -> None:
    _write_package(tmp_path)
    license_path = tmp_path / distribution.PROVENANCE_RELATIVE_DIR / "LICENSE"
    license_path.write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError, match="llama.cpp LICENSE is empty"):
        distribution.verify_package(tmp_path)


def test_package_verifier_rejects_stale_llama_cpp_notice(tmp_path: Path) -> None:
    _write_package(tmp_path)
    notice = tmp_path / "app" / distribution.NOTICE_RELATIVE_PATH
    notice.write_text(
        notice.read_text(encoding="utf-8").replace(distribution.RELEASE_URL, "old release"),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="notices lack the pinned llama.cpp distribution"):
        distribution.verify_package(tmp_path)


def test_package_verifier_rejects_nested_runtime_content(tmp_path: Path) -> None:
    _write_package(tmp_path)
    nested = tmp_path / distribution.PACKAGED_RUNTIME_RELATIVE_DIR / "cpu" / "nested"
    nested.mkdir()
    (nested / "llama-cli.exe").write_bytes(b"unexpected")

    with pytest.raises(RuntimeError, match="contains nested content"):
        distribution.verify_package(tmp_path)


@pytest.mark.parametrize(
    ("downloaded_asset", "error"),
    [(b"official archive", None), (b"changed archive!", "SHA-256"), (b"truncated", "size")],
)
def test_archive_download_publishes_only_verified_bytes(
    monkeypatch, tmp_path: Path, downloaded_asset: bytes, error: str | None
) -> None:
    official = b"official archive"
    contract = replace(
        distribution.ARCHIVES[0],
        size_bytes=len(official),
        sha256=hashlib.sha256(official).hexdigest(),
    )
    destination = tmp_path / contract.filename

    def respond(url: str, **_kwargs) -> io.BytesIO:
        assert url == contract.url
        return io.BytesIO(downloaded_asset)

    monkeypatch.setattr(distribution.urllib.request, "urlopen", respond)
    if error is None:
        distribution._download(contract, destination)
        assert destination.read_bytes() == official
    else:
        with pytest.raises(RuntimeError, match=f"archive {error} mismatch"):
            distribution._download(contract, destination)
        assert not destination.exists()
    assert not destination.with_suffix(".zip.partial").exists()


def test_cached_archive_rejects_same_size_tampering(monkeypatch, tmp_path: Path) -> None:
    original = b"official archive"
    contract = replace(
        distribution.ARCHIVES[0],
        size_bytes=len(original),
        sha256=hashlib.sha256(original).hexdigest(),
    )
    destination = tmp_path / contract.filename
    destination.write_bytes(b"changed archive!")
    monkeypatch.setattr(
        distribution.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("cached archives must be checked locally"),
    )

    with pytest.raises(RuntimeError, match="archive SHA-256 mismatch"):
        distribution._download(contract, destination)


def test_prepare_runtime_requires_the_complete_archive_before_replacement(
    monkeypatch, tmp_path: Path
) -> None:
    contract = distribution.ARCHIVES[0]
    monkeypatch.setattr(distribution, "ARCHIVES", (contract,))

    def download(_contract, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w") as archive:
            for name in sorted(contract.required_files - {"license-llvm-openmp"}):
                archive.writestr(name, name)

    monkeypatch.setattr(distribution, "_download", download)
    output = tmp_path / "prepared"
    output.mkdir()
    sentinel = output / "existing.txt"
    sentinel.write_bytes(b"keep existing output on failure")

    with pytest.raises(RuntimeError, match="missing required files.*license-llvm-openmp"):
        distribution.prepare_runtime(ROOT, tmp_path / "cache", output)

    assert sentinel.read_bytes() == b"keep existing output on failure"
    assert not list(tmp_path.glob(".prepared-*"))


def test_prepare_runtime_reuses_valid_output_without_replacement(
    monkeypatch, tmp_path: Path
) -> None:
    package_root = tmp_path / "package"
    _write_package(package_root)
    output_root = package_root / distribution.PACKAGED_RUNTIME_RELATIVE_DIR

    monkeypatch.setattr(
        distribution,
        "_download",
        lambda *_args, **_kwargs: pytest.fail("valid output should be reused"),
    )

    result = distribution.prepare_runtime(ROOT, tmp_path / "cache", output_root)

    assert result["release"]["build"] == distribution.LLAMA_CPP_BUILD


def test_notice_must_name_every_optional_runtime_download(tmp_path: Path) -> None:
    notice = ROOT / "src" / distribution.NOTICE_RELATIVE_PATH
    catalog = ROOT / distribution.DOWNLOAD_CATALOG
    distribution._validate_download_notice(notice, catalog)
    url, size, _ = distribution._CATALOG_ARCHIVE.findall(catalog.read_text(encoding="utf-8"))[0]
    changed = tmp_path / "catalog.rs"
    changed.write_text(f'url: "{url}",\nbytes: {size},\nsha256: "{"0" * 64}"', encoding="utf-8")
    with pytest.raises(RuntimeError, match=url.rsplit("/", 1)[-1]):
        distribution._validate_download_notice(notice, changed)


def test_native_layout_stages_the_pinned_packaged_runtime_root(tmp_path: Path) -> None:
    layout = NativeArtifactLayout.load(ROOT / "native/windows_host/artifact-layout.json")

    assert layout.resolve(tmp_path, "llama_runtime_root") == (
        tmp_path / distribution.PACKAGED_RUNTIME_RELATIVE_DIR
    )


def test_runtime_archive_requires_the_openmp_runtime_and_license(tmp_path: Path) -> None:
    contract = next(contract for contract in distribution.ARCHIVES if contract.backend == "cpu")
    assert {"libomp.dll", "license-llvm-openmp"} <= contract.required_files
    archive_path = tmp_path / contract.filename
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name in sorted(contract.required_files - {"license-llvm-openmp"}):
            archive.writestr(name, name)

    with pytest.raises(RuntimeError, match="missing required files.*license-llvm-openmp"):
        distribution._extract_runtime_archive(archive_path, tmp_path / "runtime", contract)


def _version_banner(build: str, commit: str) -> str:
    return f"version: 1.1.0-dev (build {build}, commit {commit})\n"


@pytest.mark.parametrize("commit_length", [9, 40], ids=["official-short", "full"])
def test_package_launch_accepts_canonical_versions_from_each_owned_backend(
    monkeypatch, tmp_path: Path, commit_length: int
) -> None:
    _write_package(tmp_path)
    monkeypatch.setenv("LLAMA_ARG_THREADS", "invalid")
    monkeypatch.setenv("HF_TOKEN", "synthetic-secret")
    monkeypatch.setenv("APPDATA", str(tmp_path / "user-llama-config"))
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path / "system-llama-config"))
    monkeypatch.setenv("PACKAGE_VERSION_SENTINEL", "preserved")
    observed = []
    output = _version_banner(
        distribution.LLAMA_CPP_BUILD.removeprefix("b"),
        distribution.LLAMA_CPP_COMMIT[:commit_length],
    )

    def launch(argv, *, env, **_kwargs):
        observed.append(tuple(argv))
        hidden = ("LLAMA_ARG_", "HF_TOKEN", "APPDATA", "PROGRAMDATA")
        assert not any(key.upper().startswith(hidden) for key in env)
        assert env["PACKAGE_VERSION_SENTINEL"] == "preserved"
        return subprocess.CompletedProcess(argv, 0, output + "built with Clang\n")

    monkeypatch.setattr(distribution.subprocess, "run", launch)

    result = distribution.verify_package(tmp_path, launch=True)

    runtime_root = tmp_path / distribution.PACKAGED_RUNTIME_RELATIVE_DIR
    assert observed == [
        (str(runtime_root / backend / "llama-server.exe"), "--version")
        for backend in ("cpu", "vulkan")
    ]
    assert result["launched_backends"] == ["cpu", "vulkan"]
    assert os.environ["LLAMA_ARG_THREADS"] == "invalid"


@pytest.mark.parametrize(
    ("defect", "returncode"),
    [
        ("dirty", 0),
        ("wrong-build", 0),
        ("wrong-commit", 0),
        ("extended-commit", 0),
        ("malformed", 0),
        ("failed-process", 1),
    ],
)
def test_package_launch_rejects_uncanonical_versions_with_backend_context(
    monkeypatch, tmp_path: Path, defect: str, returncode: int
) -> None:
    _write_package(tmp_path)
    build = distribution.LLAMA_CPP_BUILD.removeprefix("b")
    commit = distribution.LLAMA_CPP_COMMIT[:9]
    good_banner = _version_banner(build, commit)
    wrong_commit = ("1" if commit[0] == "0" else "0") + commit[1:]
    rejected_output = {
        "dirty": _version_banner(build, commit + "-dirty"),
        "wrong-build": _version_banner(build + "0", commit),
        "wrong-commit": _version_banner(build, wrong_commit),
        "extended-commit": _version_banner(build, distribution.LLAMA_CPP_COMMIT + "0"),
        "malformed": f"unrecognized: build {build}, commit {commit}",
        "failed-process": good_banner,
    }[defect]

    def launch(argv, **_kwargs):
        if Path(argv[0]).parent.name == "cpu":
            return subprocess.CompletedProcess(argv, 0, good_banner)
        return subprocess.CompletedProcess(argv, returncode, rejected_output)

    monkeypatch.setattr(distribution.subprocess, "run", launch)

    with pytest.raises(RuntimeError, match="vulkan packaged llama.cpp server version check failed"):
        distribution.verify_package(tmp_path, launch=True)


@pytest.mark.skipif(sys.platform != "win32", reason="requires the official Windows x64 binaries")
def test_real_official_package_launch_ignores_hostile_llama_environment(
    monkeypatch, tmp_path: Path
) -> None:
    configured_archives = os.environ.get("PURIPULY_HEART_TEST_LLAMA_ARCHIVES")
    if not configured_archives:
        pytest.skip("set PURIPULY_HEART_TEST_LLAMA_ARCHIVES to the pinned local archives")
    archives = Path(configured_archives)
    for contract in distribution.ARCHIVES:
        assert (archives / contract.filename).is_file()
    _write_package_provenance(tmp_path)
    distribution.prepare_runtime(
        ROOT, archives, tmp_path / distribution.PACKAGED_RUNTIME_RELATIVE_DIR
    )
    monkeypatch.setenv("LLAMA_ARG_THREADS", "invalid")

    result = distribution.verify_package(tmp_path, launch=True)

    assert result["launched_backends"] == ["cpu", "vulkan"]
    assert result["model_artifacts"] == []
    assert os.environ["LLAMA_ARG_THREADS"] == "invalid"
