from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.release.asr_worker_distribution import validate_asr_worker_runtime
from scripts.release.managed_gemma_distribution import verify_package
from scripts.release.native_pe import stage_vc_runtime, validate_pe_dependencies
from scripts.release.release_identity import (
    verify_packaged_license_payloads,
    verify_pe_product_metadata,
)

_LAYOUT_SCHEMA = "puripuly-heart/native-artifact-layout/v1"
_MANIFEST_SCHEMA = "puripuly-heart/native-artifact-manifest/v1"
_PRODUCT_EXECUTABLES = (
    "window_executable",
    "core_executable",
    "console_executable",
    "overlay_executable",
    "voice_input_executable",
    "asr_worker_executable",
    "kanaria_worker_executable",
    "tinyasr_worker_executable",
)
_LAYOUT_KEYS = frozenset(
    {
        *_PRODUCT_EXECUTABLES,
        "application_root",
        "llama_runtime_root",
        "ort_dll",
        "kanaria_ort_dll",
        "openvr_dll",
        "artifact_manifest",
    }
)
_PYTHON_SUFFIXES = frozenset({".py", ".pyc", ".pyd", ".pyo", ".pyi", ".whl"})
_REPOSITORY = Path(__file__).resolve().parents[2]
_FONT_RECORDS = (
    "third_party/noto-sans-cjk/SHA256SUMS.txt",
    "third_party/noto-sans/SHA256SUMS.txt",
)


def _safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or str(path) != value
        or "\\" in value
        or ":" in value
        or ".." in path.parts
    ):
        raise ValueError(f"native artifact path must be a normalized relative path: {value!r}")
    return path


@dataclass(frozen=True)
class NativeArtifactLayout:
    values: dict[str, str]

    @classmethod
    def load(cls, source: Path) -> NativeArtifactLayout:
        payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.pop("schema", None) != _LAYOUT_SCHEMA:
            raise ValueError(f"unexpected native artifact layout schema in {source}")
        if payload.keys() != _LAYOUT_KEYS:
            raise ValueError(
                f"native artifact layout keys differ: {sorted(payload.keys() ^ _LAYOUT_KEYS)}"
            )
        for value in payload.values():
            _safe_relative(value)
        return cls(payload)

    def resolve(self, target_root: Path, key: str) -> Path:
        return target_root / self.values[key]


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _recorded_fonts() -> dict[str, str]:
    rows = (
        line.split()
        for record in _FONT_RECORDS
        for line in (_REPOSITORY / record).read_text(encoding="utf-8").splitlines()
    )
    return {name: digest for digest, name in rows}


def verify_fonts(fonts: Path) -> dict[str, str]:
    recorded = _recorded_fonts()
    if differing := [name for name in recorded if _file_hash(fonts / name) != recorded[name]]:
        raise ValueError(f"fonts differ from their recorded source: {differing}")
    return recorded


def _required_files(target_root: Path, layout: NativeArtifactLayout) -> list[Path]:
    data = layout.resolve(target_root, "application_root") / "puripuly_heart/data"
    voice_actions = data / "voice_input/actions.json"
    required = [
        *(
            layout.resolve(target_root, key)
            for key in (*_PRODUCT_EXECUTABLES, "ort_dll", "kanaria_ort_dll", "openvr_dll")
        ),
        voice_actions,
        data / "vad/silero_vad.onnx",
        data / "models/smart-turn-v3.2-cpu.onnx",
        data / "protocol/client.schema.json",
        target_root / "flutter_windows.dll",
        target_root / "data/app.so",
        target_root / "data/icudtl.dat",
        target_root / "data/flutter_assets/AssetManifest.bin",
        target_root / "p2p/node.exe",
        target_root / "p2p/helper.cjs",
        *(data / "fonts" / name for name in _recorded_fonts()),
    ]
    if voice_actions.is_file():
        manifest = json.loads(voice_actions.read_text(encoding="utf-8"))
        required.extend(
            voice_actions.parent / _safe_relative(binding["binding_url"])
            for binding in manifest["default_bindings"]
        )
    return required


def validate_target(
    target_root: Path, layout_path: Path, vc_runtime_path: Path, version: str
) -> dict[str, Any]:
    layout = NativeArtifactLayout.load(layout_path)
    required = _required_files(target_root, layout)
    if missing := sorted(str(path) for path in required if not path.is_file()):
        raise FileNotFoundError(f"native artifact is incomplete: {missing}")
    python = sorted(
        path.relative_to(target_root).as_posix()
        for path in target_root.rglob("*")
        if path.suffix.lower() in _PYTHON_SUFFIXES or path.name.lower().startswith("python")
    )
    if python:
        raise ValueError(f"native artifact contains Python files: {python}")
    for key in _PRODUCT_EXECUTABLES:
        verify_pe_product_metadata(layout.resolve(target_root, key), expected_version=version)
    return {
        "asr_worker": validate_asr_worker_runtime(target_root),
        "fonts": verify_fonts(
            layout.resolve(target_root, "application_root") / "puripuly_heart/data/fonts"
        ),
        "licenses": verify_packaged_license_payloads(target_root),
        "llama": verify_package(target_root, launch=True),
        "pe": validate_pe_dependencies(target_root, vc_runtime_path),
    }


def create_manifest(target_root: Path, layout_path: Path) -> dict[str, Any]:
    destination = NativeArtifactLayout.load(layout_path).resolve(target_root, "artifact_manifest")
    inventory = []
    for path in sorted(target_root.rglob("*")):
        if path.is_file() and path != destination:
            inventory.append(
                {
                    "path": path.relative_to(target_root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _file_hash(path),
                }
            )
    manifest = {
        "schema": _MANIFEST_SCHEMA,
        "layout_schema": _LAYOUT_SCHEMA,
        "inventory": inventory,
    }
    _write_json(destination, manifest)
    return manifest


def _write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    vc_runtime = commands.add_parser("stage-vc-runtime")
    vc_runtime.add_argument("--cmake-build-dir", type=Path, required=True)
    validate = commands.add_parser("validate-target")
    validate.add_argument("--vc-runtime", type=Path, required=True)
    validate.add_argument("--version", required=True)
    manifest = commands.add_parser("manifest")
    for command in (vc_runtime, validate, manifest):
        command.add_argument("--target-root", type=Path, required=True)
        command.add_argument("--layout", type=Path, required=True)
    for command in (vc_runtime, validate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "stage-vc-runtime":
        layout = NativeArtifactLayout.load(args.layout)
        worker = PurePosixPath(layout.values["kanaria_worker_executable"]).parent
        result = stage_vc_runtime(args.target_root, args.cmake_build_dir, (str(worker),))
        _write_json(args.output, result)
    elif args.command == "validate-target":
        result = validate_target(args.target_root, args.layout, args.vc_runtime, args.version)
        _write_json(args.output, result)
    else:
        create_manifest(args.target_root, args.layout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
