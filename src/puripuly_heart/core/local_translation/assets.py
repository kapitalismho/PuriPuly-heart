from __future__ import annotations

import hashlib
import json
import shutil
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from puripuly_heart.config.paths import default_models_dir
from puripuly_heart.core.local_asr.local_stt_runtime_installer import (
    _acquire_asr_lease,
    _plain_path,
)
from puripuly_heart.core.local_asr.local_stt_transfer_scratch import cleanup_transfer_scratch

if TYPE_CHECKING:
    from puripuly_heart.core.messages import ErrorDiagnostics

GEMMA_MODEL_ID = "gemma-4-e4b-it-qat-ud-q4-k-xl"
GEMMA_REPO_ID = "unsloth/gemma-4-E4B-it-qat-GGUF"
GEMMA_REVISION = "8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265"
GEMMA_MODELSCOPE_REVISION = "b6fb3d3c190d41c1b92d6e9f1e03f34c5b49a134"
GEMMA_MODEL_FILENAME = "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"
GEMMA_DRAFT_FILENAME = "mtp-gemma-4-E4B-it.gguf"
GEMMA_INSTALL_DIRNAME = GEMMA_MODEL_ID
GEMMA_INSTALLED_MANIFEST_FILENAME = "installed-manifest.json"
GEMMA_INSTALLED_MANIFEST_VERSION = 1
GEMMA_UPSTREAM_REPO_ID = "google/gemma-4-E4B-it"
GEMMA_LICENSE = "Apache-2.0"
GEMMA_LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"
GEMMA_26B_MODEL_ID = "gemma-4-26b-a4b-it-qat-ud-q4-k-xl"
GEMMA_26B_REPO_ID = "unsloth/gemma-4-26B-A4B-it-qat-GGUF"
GEMMA_26B_REVISION = "7b92b5b28818151e8669af2e45e88d6086f490dd"
GEMMA_26B_MODELSCOPE_REVISION = "f5f82bed79bc0bc49b01e0e577bb3dc949ebc564"
GEMMA_26B_MODEL_FILENAME = "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"


class GemmaAssetError(RuntimeError):
    pass


class GemmaInstallMissingError(GemmaAssetError):
    pass


class GemmaInstallInvalidError(GemmaAssetError):
    pass


@dataclass(frozen=True, slots=True)
class GemmaAsset:
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class GemmaAssetSource:
    name: str
    revision: str
    repo_id: str = ""
    download_url_template: str = ""


@dataclass(frozen=True, slots=True)
class GemmaModelSpec:
    model_id: str
    repo_id: str
    revision: str
    model_filename: str
    draft_filename: str | None
    install_dirname: str
    upstream_repo_id: str
    license: str
    license_url: str
    assets: tuple[GemmaAsset, ...]
    sources: dict[str, GemmaAssetSource]


GEMMA_ASSETS = (
    GemmaAsset(
        filename=GEMMA_MODEL_FILENAME,
        size_bytes=4_215_695_776,
        sha256="df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3",
    ),
    GemmaAsset(
        filename=GEMMA_DRAFT_FILENAME,
        size_bytes=59_678_016,
        sha256="423074e537504b4f9ec5eafed5c639fac82c96631626efccacdd3c4039b20605",
    ),
)


def e4b_gemma_spec() -> GemmaModelSpec:
    return GemmaModelSpec(
        model_id=GEMMA_MODEL_ID,
        repo_id=GEMMA_REPO_ID,
        revision=GEMMA_REVISION,
        model_filename=GEMMA_MODEL_FILENAME,
        draft_filename=GEMMA_DRAFT_FILENAME,
        install_dirname=GEMMA_INSTALL_DIRNAME,
        upstream_repo_id=GEMMA_UPSTREAM_REPO_ID,
        license=GEMMA_LICENSE,
        license_url=GEMMA_LICENSE_URL,
        assets=GEMMA_ASSETS,
        sources={
            "huggingface": GemmaAssetSource(
                name="huggingface",
                repo_id=GEMMA_REPO_ID,
                revision=GEMMA_REVISION,
            ),
            "modelscope": GemmaAssetSource(
                name="modelscope",
                repo_id=GEMMA_REPO_ID,
                revision=GEMMA_MODELSCOPE_REVISION,
                download_url_template=(
                    f"https://www.modelscope.cn/api/v1/models/{GEMMA_REPO_ID}/repo"
                    f"?Revision={GEMMA_MODELSCOPE_REVISION}&FilePath={{path}}"
                ),
            ),
        },
    )


def gemma_26b_spec() -> GemmaModelSpec:
    return GemmaModelSpec(
        model_id=GEMMA_26B_MODEL_ID,
        repo_id=GEMMA_26B_REPO_ID,
        revision=GEMMA_26B_REVISION,
        model_filename=GEMMA_26B_MODEL_FILENAME,
        draft_filename=None,
        install_dirname=GEMMA_26B_MODEL_ID,
        upstream_repo_id="google/gemma-4-26B-A4B-it",
        license=GEMMA_LICENSE,
        license_url=GEMMA_LICENSE_URL,
        assets=(
            GemmaAsset(
                filename=GEMMA_26B_MODEL_FILENAME,
                size_bytes=14_249_047_104,
                sha256="a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891",
            ),
        ),
        sources={
            "huggingface": GemmaAssetSource(
                name="huggingface",
                repo_id=GEMMA_26B_REPO_ID,
                revision=GEMMA_26B_REVISION,
            ),
            "modelscope": GemmaAssetSource(
                name="modelscope",
                repo_id=GEMMA_26B_REPO_ID,
                revision=GEMMA_26B_MODELSCOPE_REVISION,
                download_url_template=(
                    f"https://www.modelscope.cn/api/v1/models/{GEMMA_26B_REPO_ID}/repo"
                    f"?Revision={GEMMA_26B_MODELSCOPE_REVISION}&FilePath={{path}}"
                ),
            ),
        },
    )


def resolve_gemma_spec(model_id: str | None = None) -> GemmaModelSpec:
    if model_id is None or model_id == GEMMA_MODEL_ID:
        return e4b_gemma_spec()
    if model_id == GEMMA_26B_MODEL_ID:
        return gemma_26b_spec()
    raise ValueError(f"unsupported Gemma model id: {model_id}")


@dataclass(frozen=True, slots=True)
class InstalledGemmaManifest:
    manifest_version: int
    model_id: str
    repo_id: str
    revision: str
    upstream_repo_id: str
    license: str
    license_url: str
    files: tuple[str, ...]
    recovery_diagnostics: tuple[ErrorDiagnostics, ...] = field(default=(), compare=False)
    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = field(default=(), compare=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_version": self.manifest_version,
            "model_id": self.model_id,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "upstream_repo_id": self.upstream_repo_id,
            "license": self.license,
            "license_url": self.license_url,
            "files": list(self.files),
        }

    @classmethod
    def expected(cls, spec: GemmaModelSpec | None = None) -> InstalledGemmaManifest:
        resolved = spec or e4b_gemma_spec()
        return cls(
            manifest_version=GEMMA_INSTALLED_MANIFEST_VERSION,
            model_id=resolved.model_id,
            repo_id=resolved.repo_id,
            revision=resolved.revision,
            upstream_repo_id=resolved.upstream_repo_id,
            license=resolved.license,
            license_url=resolved.license_url,
            files=tuple(asset.filename for asset in resolved.assets),
        )

    @classmethod
    def from_dict(
        cls,
        value: object,
        spec: GemmaModelSpec | None = None,
    ) -> InstalledGemmaManifest:
        if not isinstance(value, dict):
            raise GemmaInstallInvalidError("Gemma installed manifest must be an object")
        raw_files = value.get("files")
        if not isinstance(raw_files, list) or not all(isinstance(item, str) for item in raw_files):
            raise GemmaInstallInvalidError("Gemma installed manifest files are invalid")
        resolved = spec or e4b_gemma_spec()
        try:
            return cls(
                manifest_version=int(value["manifest_version"]),
                model_id=str(value["model_id"]),
                repo_id=str(value["repo_id"]),
                revision=str(value["revision"]),
                upstream_repo_id=resolved.upstream_repo_id,
                license=resolved.license,
                license_url=resolved.license_url,
                files=tuple(raw_files),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GemmaInstallInvalidError("Gemma installed manifest is invalid") from exc


GemmaInstallStatus = Literal["ready", "missing", "invalid"]


@dataclass(frozen=True, slots=True)
class GemmaInstallState:
    status: GemmaInstallStatus
    install_dir: Path
    manifest: InstalledGemmaManifest | None = None
    failure_diagnostics: ErrorDiagnostics | None = None


def default_gemma_install_dir(spec: GemmaModelSpec | None = None) -> Path:
    resolved = spec or e4b_gemma_spec()
    return default_models_dir() / resolved.install_dirname


def _sha256_file(path: Path, check_cancelled: Callable[[], None] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if check_cancelled is not None:
                check_cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def _load_installed_manifest(
    install_dir: Path,
    spec: GemmaModelSpec,
) -> InstalledGemmaManifest:
    path = install_dir / GEMMA_INSTALLED_MANIFEST_FILENAME
    if not path.is_file():
        raise GemmaInstallMissingError("Gemma installed manifest is missing")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GemmaInstallInvalidError("Gemma installed manifest is invalid") from exc
    manifest = InstalledGemmaManifest.from_dict(value, spec)
    if manifest != InstalledGemmaManifest.expected(spec):
        raise GemmaInstallInvalidError("Gemma installed manifest does not match the pinned model")
    return manifest


def validate_gemma_install(
    install_dir: Path | None = None,
    *,
    verify_checksums: bool = True,
    spec: GemmaModelSpec | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> InstalledGemmaManifest:
    resolved_spec = spec or e4b_gemma_spec()
    resolved = (install_dir or default_gemma_install_dir(resolved_spec)).resolve()
    return _validate_resolved_gemma_install(
        resolved,
        resolved_spec,
        verify_checksums=verify_checksums,
        check_cancelled=check_cancelled,
    )


def _validate_resolved_gemma_install(
    resolved: Path,
    spec: GemmaModelSpec,
    *,
    verify_checksums: bool,
    check_cancelled: Callable[[], None] | None,
) -> InstalledGemmaManifest:
    if not resolved.exists():
        raise GemmaInstallMissingError("Gemma model directory is missing")
    if not resolved.is_dir():
        raise GemmaInstallInvalidError("Gemma model path is not a directory")
    manifest = _load_installed_manifest(resolved, spec)
    for asset in spec.assets:
        if check_cancelled is not None:
            check_cancelled()
        path = resolved / asset.filename
        if not path.is_file():
            raise GemmaInstallInvalidError(f"missing required Gemma file: {asset.filename}")
        if path.stat().st_size != asset.size_bytes:
            raise GemmaInstallInvalidError(
                f"size mismatch for required Gemma file: {asset.filename}"
            )
        if verify_checksums and _sha256_file(path, check_cancelled) != asset.sha256:
            raise GemmaInstallInvalidError(
                f"checksum mismatch for required Gemma file: {asset.filename}"
            )
    return manifest


def inspect_gemma_install(
    install_dir: Path | None = None,
    *,
    verify_checksums: bool = False,
    spec: GemmaModelSpec | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> GemmaInstallState:
    resolved_spec = spec or e4b_gemma_spec()
    resolved = (install_dir or default_gemma_install_dir(resolved_spec)).resolve()
    try:
        manifest = _validate_resolved_gemma_install(
            resolved,
            resolved_spec,
            verify_checksums=verify_checksums,
            check_cancelled=check_cancelled,
        )
    except GemmaInstallMissingError:
        return GemmaInstallState(status="missing", install_dir=resolved)
    except GemmaInstallInvalidError as exc:
        from puripuly_heart.core.diagnostics import exception_diagnostics

        return GemmaInstallState(
            status="invalid",
            install_dir=resolved,
            failure_diagnostics=exception_diagnostics(
                exc,
                component="model_assets",
                operation="inspection",
                code="model_assets.inspect_failed",
                fields={"model_id": resolved_spec.model_id},
            ),
        )
    return GemmaInstallState(status="ready", install_dir=resolved, manifest=manifest)


RETIRED_MANAGED_GEMMA_INSTALLS: tuple[tuple[str, str], ...] = (
    ("gemma-4-12b-it-qat-ud-q4-k-xl", "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"),
)


def remove_retired_managed_gemma_installs(
    models_dir: Path | None = None,
    *,
    on_failure: Callable[[Path, OSError], None] | None = None,
) -> tuple[Path, ...]:
    root = models_dir or default_models_dir()
    removed: list[Path] = []
    for model_id, model_filename in RETIRED_MANAGED_GEMMA_INSTALLS:
        candidates: list[tuple[Path, bool]] = [(root / model_id, True)]
        candidates.extend(
            (path, False)
            for pattern in (f"{model_id}.staging-*", f"{model_id}.backup-*")
            for path in sorted(root.glob(pattern))
        )
        for candidate, require_retired_payload in candidates:
            if not candidate.is_symlink() and not candidate.exists():
                continue
            if require_retired_payload and not _holds_retired_install(
                candidate,
                model_id=model_id,
                model_filename=model_filename,
            ):
                continue
            try:
                _remove_path(candidate)
            except OSError as exc:
                if on_failure is not None:
                    on_failure(candidate, exc)
                continue
            removed.append(candidate)
    return tuple(removed)


def _holds_retired_install(install_dir: Path, *, model_id: str, model_filename: str) -> bool:
    if not install_dir.is_dir():
        return False
    if (install_dir / model_filename).is_file():
        return True
    manifest_path = install_dir / GEMMA_INSTALLED_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        return False
    return isinstance(value, dict) and value.get("model_id") == model_id


def _remove_path(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
        return
    shutil.rmtree(path)


def cleanup_gemma_install_residue(
    *,
    models_dir: Path | None = None,
    install_dirnames: tuple[str, ...] | None = None,
    wait_for_lease: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, ...] | None:
    resolved_root = (models_dir or default_models_dir()).absolute()
    resolved_dirnames = install_dirnames or (
        e4b_gemma_spec().install_dirname,
        gemma_26b_spec().install_dirname,
    )
    normalized_dirnames = tuple(dict.fromkeys(resolved_dirnames))
    if not normalized_dirnames or any(
        not name
        or name.startswith(".")
        or Path(name).name != name
        or any(not (character.isalnum() or character in "._-") for character in name)
        for name in normalized_dirnames
    ):
        raise ValueError("install_dirnames must contain safe directory names")
    root_info = _plain_path(resolved_root)
    if root_info is None or not stat.S_ISDIR(root_info.st_mode):
        return ()
    candidates = [
        residue
        for dirname in normalized_dirnames
        for pattern in (
            f"{dirname}.staging-*",
            f"{dirname}.backup-*",
            f"{dirname}.deleting-*",
        )
        for residue in sorted(resolved_root.glob(pattern))
    ]
    lease = _acquire_asr_lease(
        model_root=resolved_root,
        wait=wait_for_lease,
        cancel_event=cancel_event,
    )
    if lease is None:
        return None
    try:
        removed, _ = cleanup_transfer_scratch(resolved_root, set(normalized_dirnames))
        for residue in candidates:
            if residue.exists() or residue.is_symlink():
                if residue.is_symlink() or not residue.is_dir():
                    residue.unlink(missing_ok=True)
                else:
                    shutil.rmtree(residue)
                removed.append(residue)
        return tuple(removed)
    finally:
        lease.close()


__all__ = [
    "GEMMA_26B_MODEL_ID",
    "GEMMA_26B_REPO_ID",
    "GEMMA_26B_REVISION",
    "GEMMA_26B_MODELSCOPE_REVISION",
    "GEMMA_26B_MODEL_FILENAME",
    "GEMMA_ASSETS",
    "GEMMA_DRAFT_FILENAME",
    "GEMMA_INSTALL_DIRNAME",
    "GEMMA_INSTALLED_MANIFEST_FILENAME",
    "GEMMA_MODEL_FILENAME",
    "GEMMA_MODEL_ID",
    "GEMMA_REPO_ID",
    "GEMMA_REVISION",
    "GEMMA_MODELSCOPE_REVISION",
    "GEMMA_UPSTREAM_REPO_ID",
    "GEMMA_LICENSE",
    "GEMMA_LICENSE_URL",
    "RETIRED_MANAGED_GEMMA_INSTALLS",
    "GemmaAsset",
    "GemmaAssetSource",
    "GemmaAssetError",
    "GemmaInstallInvalidError",
    "GemmaInstallMissingError",
    "GemmaInstallState",
    "GemmaModelSpec",
    "InstalledGemmaManifest",
    "cleanup_gemma_install_residue",
    "default_gemma_install_dir",
    "e4b_gemma_spec",
    "gemma_26b_spec",
    "inspect_gemma_install",
    "remove_retired_managed_gemma_installs",
    "resolve_gemma_spec",
    "validate_gemma_install",
]
