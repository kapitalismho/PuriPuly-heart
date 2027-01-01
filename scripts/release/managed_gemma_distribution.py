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
SERVER = "llama-server.exe"
VULKAN_LIBRARY = "ggml-vulkan.dll"
VULKAN_DIRNAME = "vulkan"
REQUIRED_FILES = frozenset(
    {
        "ggml-base.dll",
        "ggml-cpu-x64.dll",
        VULKAN_LIBRARY,
        "ggml.dll",
        "libomp.dll",
        "license-llvm-openmp",
        "llama-common.dll",
        "llama-server-impl.dll",
        SERVER,
        "llama.dll",
        "mtmd.dll",
    }
)
MANIFEST_SCHEMA = "puripuly-heart/llama-cpp-runtime-distribution/v2"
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
    filename: str
    url: str
    size_bytes: int
    sha256: str

    def identity(self) -> dict[str, int | str]:
        return {
            "filename": self.filename,
            "url": self.url,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


def _contract(filename: str) -> ArchiveContract:
    pin = _INPUTS["inputs"][filename]
    return ArchiveContract(filename, pin["url"], pin["bytes"], pin["sha256"])


ARCHIVE = _contract(f"llama-{LLAMA_CPP_BUILD}-bin-win-vulkan-x64.zip")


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


def runtime_member(name: str) -> bool:
    name = name.casefold()
    return name in REQUIRED_FILES or (name.startswith("ggml-cpu-") and name.endswith(".dll"))


def packaged_path(name: str) -> str:
    return f"{VULKAN_DIRNAME}/{name}" if name.casefold() == VULKAN_LIBRARY else name


def extract_llama(archive: Path, destination: Path) -> list[str]:
    (destination / VULKAN_DIRNAME).mkdir(parents=True)
    selected: set[str] = set()
    paths = []
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            if PurePosixPath(name).name != name or "\\" in name or ":" in name or name == "..":
                raise RuntimeError(f"unsafe llama.cpp archive member: {name}")
            if _is_forbidden_model_name(name):
                raise RuntimeError(f"llama.cpp runtime archive contains model artifact: {name}")
            if not runtime_member(name):
                continue
            if name.casefold() in selected:
                raise RuntimeError(f"duplicate llama.cpp runtime member: {name}")
            selected.add(name.casefold())
            path = packaged_path(name)
            with source.open(entry) as src, (destination / path).open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            paths.append(path)
    if missing := REQUIRED_FILES - selected:
        raise RuntimeError(
            f"llama.cpp runtime archive is missing required files: {sorted(missing)}"
        )
    return sorted(paths, key=str.casefold)


def _release_identity() -> dict[str, str]:
    return {
        "build": LLAMA_CPP_BUILD,
        "commit": LLAMA_CPP_COMMIT,
        "url": RELEASE_URL,
        "runtime_dirname": LLAMA_CPP_RUNTIME_DIRNAME,
        "packaged_relative_dir": PACKAGED_RUNTIME_RELATIVE_DIR.as_posix(),
    }


def _read_manifest(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid llama.cpp runtime manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"invalid llama.cpp runtime manifest object: {path}")
    return payload


def _validate_runtime_tree(runtime_root: Path) -> dict[str, object]:
    manifest = _read_manifest(runtime_root / "manifest.json")
    expected = {
        "schema": MANIFEST_SCHEMA,
        "release": _release_identity(),
        "archive": ARCHIVE.identity(),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"llama.cpp runtime manifest {key} mismatch")
    files = manifest.get("files")
    if not isinstance(files, list) or not all(isinstance(path, str) for path in files):
        raise RuntimeError("invalid llama.cpp runtime file inventory")
    names = {path.rpartition("/")[2].casefold(): path for path in files}
    for name, path in names.items():
        if not runtime_member(name) or path.casefold() != packaged_path(name):
            raise RuntimeError(f"invalid llama.cpp runtime inventory member: {path}")
    if len(names) != len(files):
        raise RuntimeError("duplicate llama.cpp runtime inventory member")
    if missing := REQUIRED_FILES - names.keys():
        raise RuntimeError(f"llama.cpp runtime inventory is missing files: {sorted(missing)}")
    entries = list(runtime_root.rglob("*"))
    if any(path.is_symlink() for path in entries):
        raise RuntimeError("llama.cpp runtime directory contains links")
    recorded = {"manifest.json", *(path.casefold() for path in files)}
    actual = {
        path.relative_to(runtime_root).as_posix().casefold() for path in entries if path.is_file()
    }
    if missing := recorded - actual:
        raise RuntimeError(f"llama.cpp runtime files not found: {sorted(missing)}")
    if unexpected := actual - recorded:
        raise RuntimeError(f"unexpected llama.cpp runtime files: {sorted(unexpected)}")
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
    pins = [
        RELEASE_URL,
        LLAMA_CPP_COMMIT,
        ARCHIVE.filename,
        str(ARCHIVE.size_bytes),
        ARCHIVE.sha256,
    ]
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
            existing = _validate_runtime_tree(output_root)
        except RuntimeError:
            pass
        else:
            return existing
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}-", dir=output_root.parent)
    ).resolve()
    try:
        archive_path = cache_dir / ARCHIVE.filename
        _download(ARCHIVE, archive_path)
        manifest: dict[str, object] = {
            "schema": MANIFEST_SCHEMA,
            "release": _release_identity(),
            "archive": ARCHIVE.identity(),
            "files": extract_llama(archive_path, temporary_root),
            "provenance": provenance,
        }
        (temporary_root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _validate_runtime_tree(temporary_root)
        if output_root.exists():
            shutil.rmtree(output_root)
        os.replace(temporary_root, output_root)
        return _read_manifest(output_root / "manifest.json")
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)


def validate_runtime_root(runtime_root: Path) -> dict[str, object]:
    return _validate_runtime_tree(runtime_root.resolve())


def _verify_packaged_runtime_version(executable: Path, started_in: Path) -> None:
    hidden = ("LLAMA_", "HF_", "APPDATA", "PROGRAMDATA")
    environment = {
        key: value for key, value in os.environ.items() if not key.upper().startswith(hidden)
    }
    process = subprocess.run(
        [str(executable), "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=started_in,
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
            f"packaged llama.cpp server version check failed in {started_in.name} "
            f"({process.returncode}): {process.stdout.strip()}"
        )


def verify_package(package_root: Path, *, launch: bool = False) -> dict[str, object]:
    package_root = package_root.resolve()
    runtime_root = package_root / PACKAGED_RUNTIME_RELATIVE_DIR
    _validate_runtime_tree(runtime_root)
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
    if launch:
        for started_in in (runtime_root, runtime_root / VULKAN_DIRNAME):
            _verify_packaged_runtime_version(runtime_root / SERVER, started_in)
    return {
        "schema": MANIFEST_SCHEMA,
        "package_root": str(package_root),
        "build": LLAMA_CPP_BUILD,
        "commit": LLAMA_CPP_COMMIT,
        "launched": launch,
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
