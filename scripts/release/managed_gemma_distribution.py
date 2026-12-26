from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]
_INPUTS = json.loads(
    (REPO_ROOT / "native/windows_host/upstream-inputs.json").read_text(encoding="utf-8")
)
LLAMA_CPP_BUILD = _INPUTS["versions"]["llama_cpp"]
LLAMA_CPP_COMMIT = _INPUTS["versions"]["llama_cpp_commit"]
LLAMA_CPP_RUNTIME_DIRNAME = f"llama.cpp-{LLAMA_CPP_BUILD}"
COMMON_REQUIRED_FILES = frozenset(
    {
        "ggml-base.dll",
        "ggml-cpu-x64.dll",
        "ggml.dll",
        "libomp.dll",
        "license-llvm-openmp",
        "llama-common.dll",
        "llama-server-impl.dll",
        "llama-server.exe",
        "llama.dll",
        "mtmd.dll",
    }
)
MANIFEST_SCHEMA = "puripuly-heart/llama-cpp-runtime-distribution/v1"
RELEASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/tag/{LLAMA_CPP_BUILD}"
PACKAGED_RUNTIME_RELATIVE_DIR = Path("_runtime") / LLAMA_CPP_RUNTIME_DIRNAME
PROVENANCE_RELATIVE_DIR = Path("third_party") / "llama.cpp"
PROVENANCE_FILENAMES = ("LICENSE",)
NOTICE_RELATIVE_PATH = Path("puripuly_heart") / "data" / "THIRD_PARTY_NOTICES.txt"
DOWNLOAD_CATALOG = Path("src/puripuly_heart/core/crates/models/src/catalog.rs")
_CATALOG_ARCHIVE = re.compile(r'url: "([^"]+)",\s*bytes: ([\d_]+),\s*sha256: "([0-9a-f]{64})"')
_ON_DEMAND_PAYLOAD = re.compile(
    r"(?:ggml-cuda|cudart64_[\w.-]*|cublas(?:Lt)?64_[\w.-]*|nvrtc[\w.-]*)\.dll"
    r"|-win-cuda-|cudart-llama-|nvidia[-_](?:cuda|cublas)[-_]|transcribe[-_]cpp[-_]native[-_]cu\d+",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ArchiveContract:
    backend: str
    filename: str
    url: str
    size_bytes: int
    sha256: str
    required_files: frozenset[str]

    def identity(self) -> dict[str, int | str]:
        return {
            "filename": self.filename,
            "url": self.url,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


def _contract(backend: str, required_files: frozenset[str]) -> ArchiveContract:
    filename = f"llama-{LLAMA_CPP_BUILD}-bin-win-{backend}-x64.zip"
    pin = _INPUTS["inputs"][filename]
    return ArchiveContract(
        backend, filename, pin["url"], pin["bytes"], pin["sha256"], required_files
    )


ARCHIVES = (
    _contract("cpu", COMMON_REQUIRED_FILES),
    _contract("vulkan", COMMON_REQUIRED_FILES | {"ggml-vulkan.dll"}),
)


def _validate_archive_size(path: Path, size_bytes: int, contract: ArchiveContract) -> None:
    if size_bytes != contract.size_bytes:
        raise RuntimeError(
            f"llama.cpp archive size mismatch for {path}: "
            f"expected {contract.size_bytes}, found {size_bytes}"
        )


def _validate_archive_hash(path: Path, sha256: str, contract: ArchiveContract) -> None:
    if sha256 != contract.sha256:
        raise RuntimeError(f"llama.cpp archive SHA-256 mismatch for {path}")


def _download(contract: ArchiveContract, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        with destination.open("rb") as cached:
            _validate_archive_size(destination, os.fstat(cached.fileno()).st_size, contract)
            _validate_archive_hash(
                destination, hashlib.file_digest(cached, "sha256").hexdigest(), contract
            )
        return
    partial = destination.with_name(f"{destination.name}.partial")
    partial.unlink(missing_ok=True)
    digest = hashlib.sha256()
    try:
        with (
            urllib.request.urlopen(contract.url, timeout=60) as response,
            partial.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
            _validate_archive_size(destination, output.tell(), contract)
            _validate_archive_hash(destination, digest.hexdigest(), contract)
            output.flush()
            os.fsync(output.fileno())
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def _is_forbidden_model_name(name: str) -> bool:
    lowered = name.casefold()
    return lowered.endswith(".gguf") or "mmproj" in lowered


def runtime_member(name: str, backend_dll: str | None) -> bool:
    name = name.casefold()
    return (
        name in COMMON_REQUIRED_FILES
        or (name.startswith("ggml-cpu-") and name.endswith(".dll"))
        or name == backend_dll
    )


def extract_llama(
    archive: Path, destination: Path, backend_dll: str | None
) -> list[dict[str, str]]:
    selected: set[str] = set()
    records = []
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            if PurePosixPath(name).name != name or "\\" in name or ":" in name or name == "..":
                raise RuntimeError(f"unsafe llama.cpp archive member: {name}")
            if _is_forbidden_model_name(name):
                raise RuntimeError(f"llama.cpp runtime archive contains model artifact: {name}")
            if not runtime_member(name, backend_dll):
                continue
            if name.casefold() in selected:
                raise RuntimeError(f"duplicate llama.cpp runtime member: {name}")
            selected.add(name.casefold())
            with source.open(entry) as src, (destination / name).open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            records.append({"path": name})
    required = COMMON_REQUIRED_FILES | ({backend_dll} if backend_dll else set())
    if missing := required - selected:
        raise RuntimeError(
            f"llama.cpp runtime archive is missing required files: {sorted(missing)}"
        )
    return sorted(records, key=lambda item: item["path"].casefold())


def _extract_runtime_archive(
    archive: Path, destination: Path, contract: ArchiveContract
) -> list[dict[str, str]]:
    destination.mkdir(parents=True)
    return extract_llama(
        archive, destination, "ggml-vulkan.dll" if contract.backend == "vulkan" else None
    )


def _read_manifest(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid llama.cpp runtime manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"invalid llama.cpp runtime manifest object: {path}")
    return payload


def _expected_archive_map() -> dict[str, ArchiveContract]:
    return {contract.backend: contract for contract in ARCHIVES}


def _validate_manifest_identity(manifest: dict[str, object]) -> dict[str, dict[str, object]]:
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise RuntimeError("llama.cpp runtime manifest schema mismatch")
    release = manifest.get("release")
    expected_release = {
        "build": LLAMA_CPP_BUILD,
        "commit": LLAMA_CPP_COMMIT,
        "url": RELEASE_URL,
        "runtime_dirname": LLAMA_CPP_RUNTIME_DIRNAME,
        "packaged_relative_dir": PACKAGED_RUNTIME_RELATIVE_DIR.as_posix(),
    }
    if release != expected_release:
        raise RuntimeError("llama.cpp runtime manifest release identity mismatch")
    archives = manifest.get("archives")
    if not isinstance(archives, dict) or set(archives) != set(_expected_archive_map()):
        raise RuntimeError("llama.cpp runtime manifest backend set mismatch")
    normalized: dict[str, dict[str, object]] = {}
    for backend, contract in _expected_archive_map().items():
        entry = archives.get(backend)
        if not isinstance(entry, dict):
            raise RuntimeError(f"invalid {backend} llama.cpp runtime manifest entry")
        expected_identity = contract.identity()
        if {key: entry.get(key) for key in expected_identity} != expected_identity:
            raise RuntimeError(f"{backend} llama.cpp archive identity mismatch")
        files = entry.get("files")
        if not isinstance(files, list):
            raise RuntimeError(f"invalid {backend} llama.cpp runtime file inventory")
        normalized[backend] = entry
    return normalized


def _validate_runtime_tree(manifest_path: Path, runtime_root: Path) -> dict[str, object]:
    manifest = _read_manifest(manifest_path)
    archives = _validate_manifest_identity(manifest)
    expected_root_names = {"manifest.json", *archives.keys()}
    actual_root_names = {path.name for path in runtime_root.iterdir()}
    if actual_root_names != expected_root_names:
        raise RuntimeError(
            "llama.cpp runtime root inventory mismatch: "
            f"expected {sorted(expected_root_names)}, found {sorted(actual_root_names)}"
        )
    for backend, entry in archives.items():
        backend_root = runtime_root / backend
        if not backend_root.is_dir() or backend_root.is_symlink():
            raise RuntimeError(f"packaged llama.cpp backend directory not found: {backend_root}")
        records = entry["files"]
        record_names: set[str] = set()
        for raw_record in records:
            if not isinstance(raw_record, dict):
                raise RuntimeError(f"invalid {backend} llama.cpp runtime file record")
            name = raw_record.get("path")
            if (
                not isinstance(name, str)
                or PurePosixPath(name).name != name
                or "/" in name
                or "\\" in name
            ):
                raise RuntimeError(f"invalid {backend} llama.cpp runtime path: {name}")
            lowered = name.casefold()
            if lowered in record_names or not runtime_member(
                name, "ggml-vulkan.dll" if backend == "vulkan" else None
            ):
                raise RuntimeError(f"invalid {backend} llama.cpp runtime inventory member: {name}")
            if _is_forbidden_model_name(name):
                raise RuntimeError(f"model artifact found in llama.cpp runtime inventory: {name}")
            if not (backend_root / name).is_file():
                raise RuntimeError(f"{backend} llama.cpp runtime file not found: {name}")
            record_names.add(lowered)
        required = _expected_archive_map()[backend].required_files
        if not required.issubset(record_names):
            raise RuntimeError(
                f"{backend} llama.cpp runtime inventory is missing required files: "
                f"{sorted(required - record_names)}"
            )
        actual_entries = list(backend_root.iterdir())
        if any(not path.is_file() or path.is_symlink() for path in actual_entries):
            raise RuntimeError(f"{backend} llama.cpp runtime directory contains nested content")
        actual_names = {path.name.casefold() for path in actual_entries}
        if actual_names != record_names:
            raise RuntimeError(f"{backend} llama.cpp runtime directory inventory mismatch")
    return manifest


def _read_provenance_text(path: Path, *, label: str) -> str:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"{label} not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"{label} is not readable UTF-8 text: {path}") from exc
    if not text.strip():
        raise RuntimeError(f"{label} is empty: {path}")
    return text


def _validate_packaged_provenance(provenance_root: Path) -> None:
    for name in PROVENANCE_FILENAMES:
        _read_provenance_text(provenance_root / name, label=f"llama.cpp {name}")


def _validate_release_notice(path: Path) -> None:
    notice = _read_provenance_text(path, label="third-party notices")
    pins = [RELEASE_URL, LLAMA_CPP_COMMIT]
    for contract in ARCHIVES:
        pins.extend((contract.filename, str(contract.size_bytes), contract.sha256))
    if any(pin not in notice for pin in pins):
        raise RuntimeError(f"third-party notices lack the pinned llama.cpp distribution: {path}")


def _validate_download_notice(path: Path, catalog: Path) -> None:
    notice = path.read_text(encoding="utf-8")
    downloads = _CATALOG_ARCHIVE.findall(catalog.read_text(encoding="utf-8"))
    if not downloads:
        raise RuntimeError(f"no optional runtime downloads found in {catalog}")
    for url, size, sha256 in downloads:
        name = url.rsplit("/", 1)[-1]
        if f"{name} ({int(size)}; {sha256})" not in notice:
            raise RuntimeError(f"third-party notices lack the pinned runtime download: {name}")


def _validate_provenance(repo_root: Path) -> list[str]:
    provenance_root = repo_root / PROVENANCE_RELATIVE_DIR
    _validate_packaged_provenance(provenance_root)
    notice = repo_root / "src" / NOTICE_RELATIVE_PATH
    _validate_release_notice(notice)
    _validate_download_notice(notice, repo_root / DOWNLOAD_CATALOG)
    return list(PROVENANCE_FILENAMES)


def prepare_runtime(repo_root: Path, cache_dir: Path, output_root: Path) -> dict[str, object]:
    repo_root = repo_root.resolve()
    cache_dir = cache_dir.resolve()
    output_root = output_root.resolve()
    provenance = _validate_provenance(repo_root)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    if output_root.exists():
        try:
            existing = _validate_runtime_tree(output_root / "manifest.json", output_root)
        except RuntimeError:
            pass
        else:
            return existing
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}-", dir=output_root.parent)
    ).resolve()
    try:
        archive_manifest: dict[str, object] = {}
        for contract in ARCHIVES:
            archive_path = cache_dir / contract.filename
            _download(contract, archive_path)
            records = _extract_runtime_archive(
                archive_path,
                temporary_root / contract.backend,
                contract,
            )
            archive_manifest[contract.backend] = {**contract.identity(), "files": records}
        manifest: dict[str, object] = {
            "schema": MANIFEST_SCHEMA,
            "release": {
                "build": LLAMA_CPP_BUILD,
                "commit": LLAMA_CPP_COMMIT,
                "url": RELEASE_URL,
                "runtime_dirname": LLAMA_CPP_RUNTIME_DIRNAME,
                "packaged_relative_dir": PACKAGED_RUNTIME_RELATIVE_DIR.as_posix(),
            },
            "archives": archive_manifest,
            "provenance": provenance,
        }
        manifest_path = temporary_root / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _validate_runtime_tree(manifest_path, temporary_root)
        if output_root.exists():
            shutil.rmtree(output_root)
        os.replace(temporary_root, output_root)
        return _read_manifest(output_root / "manifest.json")
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)


def validate_runtime_root(runtime_root: Path) -> dict[str, object]:
    runtime_root = runtime_root.resolve()
    return _validate_runtime_tree(runtime_root / "manifest.json", runtime_root)


def _verify_packaged_runtime_version(executable: Path) -> None:
    hidden = ("LLAMA_", "HF_", "APPDATA", "PROGRAMDATA")
    environment = {
        key: value for key, value in os.environ.items() if not key.upper().startswith(hidden)
    }
    process = subprocess.run(
        [str(executable), "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=executable.parent,
        env=environment,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    match = re.search(
        r"^version: \S+ \(build ([0-9]{1,9}), commit ([0-9a-f]{9,40})\)$",
        process.stdout,
        re.MULTILINE,
    )
    if (
        process.returncode != 0
        or match is None
        or f"b{match[1]}" != LLAMA_CPP_BUILD
        or not LLAMA_CPP_COMMIT.startswith(match[2])
    ):
        raise RuntimeError(
            f"{executable.parent.name} packaged llama.cpp server version check failed "
            f"({process.returncode}): {process.stdout.strip()}"
        )


def verify_package(package_root: Path, *, launch: bool = False) -> dict[str, object]:
    package_root = package_root.resolve()
    runtime_root = package_root / PACKAGED_RUNTIME_RELATIVE_DIR
    manifest = _validate_runtime_tree(runtime_root / "manifest.json", runtime_root)
    provenance_root = package_root / PROVENANCE_RELATIVE_DIR
    _validate_packaged_provenance(provenance_root)
    _validate_release_notice(package_root / "app" / NOTICE_RELATIVE_PATH)
    forbidden = [
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("*")
        if path.is_file()
        and (_is_forbidden_model_name(path.name) or _ON_DEMAND_PAYLOAD.search(path.name))
    ]
    if forbidden:
        raise RuntimeError(
            f"managed Gemma model artifacts or GPU payloads found in package: {sorted(forbidden)}"
        )
    backends = sorted(manifest["archives"])
    if launch:
        for backend in backends:
            _verify_packaged_runtime_version(runtime_root / backend / "llama-server.exe")
    return {
        "schema": MANIFEST_SCHEMA,
        "package_root": str(package_root),
        "build": LLAMA_CPP_BUILD,
        "commit": LLAMA_CPP_COMMIT,
        "backends": backends,
        "launched_backends": backends if launch else [],
        "model_artifacts": [],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "build/native-inputs")
    prepare.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "build/llama.cpp" / LLAMA_CPP_RUNTIME_DIRNAME,
    )
    verify = commands.add_parser("verify-package")
    verify.add_argument("package_root", type=Path)
    verify.add_argument("--launch", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.command == "prepare":
        result = prepare_runtime(REPO_ROOT, arguments.cache_dir, arguments.output_root)
    else:
        result = verify_package(arguments.package_root, launch=arguments.launch)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
