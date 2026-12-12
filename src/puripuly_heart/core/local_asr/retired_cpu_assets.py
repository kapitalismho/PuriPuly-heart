from __future__ import annotations

import hashlib
import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from .local_stt_assets import default_local_stt_model_root
from .local_stt_runtime_installer import _acquire_asr_lease, _ProtectedASRPath
from .local_stt_transfer_scratch import cleanup_transfer_scratch

_GIGAAM_V3_MODEL_ID = "gigaam-v3-e2e-ctc-q8-0-transcribe-cpu"
_GRANITE_MODEL_ID = "granite-speech-5.0-470m-turboctc-multilingual-q8-0-transcribe-cpu"
_FUN_ASR_MLT_NANO_MODEL_ID = "fun-asr-mlt-nano-2512-q8-0-transcribe-cpu"
_PARAKEET_JAPANESE_MODEL_ID = "parakeet-tdt-ctc-0.6b-ja-int8-sherpa"
_INSTALLER_STAGED_MODEL_IDS = frozenset(
    {
        _GIGAAM_V3_MODEL_ID,
        _GRANITE_MODEL_ID,
        _FUN_ASR_MLT_NANO_MODEL_ID,
        _PARAKEET_JAPANESE_MODEL_ID,
    }
)
_RETIRED_PAYLOADS = {
    _GIGAAM_V3_MODEL_ID: {
        "gigaam-v3-e2e-ctc-Q8_0.gguf": (
            272151136,
            "9ccce4750dc813a493d96ca15ee251712bedec15ac9a02fa3d2bd732f08ae5eb",
        ),
    },
    _GRANITE_MODEL_ID: {
        "granite-speech-5.0-470m-turboctc-multilingual-Q8_0.gguf": (
            505663136,
            "f3efdc05b85b3a764bb5bb7022e69f61cafcecc11605c881c6396a6ed07ec91b",
        ),
    },
    _FUN_ASR_MLT_NANO_MODEL_ID: {
        "Fun-ASR-MLT-Nano-2512-Q8_0.gguf": (
            891271392,
            "419d350b220d5a1d398740ec1511c8ea751517f2157043a73a399b76b60f21e4",
        ),
    },
    "orukeet-q8-0-transcribe-cpu": {
        "transcribe-cpp/orukeet-Q8_0.gguf": (
            739508608,
            "cad2f52ac91cad829279422301989687c2cf02e19157352ed25ea501b90dbb7e",
        ),
    },
    "qwen3-asr-0.6b-int8-sherpa": {
        "conv_frontend.onnx": (
            44148281,
            "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
        ),
        "decoder.int8.onnx": (
            755914231,
            "4f6885be5959ae26af3089d38ee7972c5fafbeeb1cf8d5e76eab6d8b61ca5771",
        ),
        "encoder.int8.onnx": (
            182491662,
            "60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9",
        ),
        "tokenizer/merges.txt": (
            1671853,
            "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        ),
        "tokenizer/tokenizer_config.json": (
            12487,
            "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
        ),
        "tokenizer/vocab.json": (
            2776833,
            "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        ),
    },
    "parakeet-tdt-0.6b-v3-int8-sherpa": {
        "decoder.int8.onnx": (
            11845275,
            "179e50c43d1a9de79c8a24149a2f9bac6eb5981823f2a2ed88d655b24248db4e",
        ),
        "encoder.int8.onnx": (
            652184281,
            "acfc2b4456377e15d04f0243af540b7fe7c992f8d898d751cf134c3a55fd2247",
        ),
        "joiner.int8.onnx": (
            6355277,
            "3164c13fc2821009440d20fcb5fdc78bff28b4db2f8d0f0b329101719c0948b3",
        ),
        "tokens.txt": (93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    },
    "parakeet-tdt-ctc-0.6b-ja-int8-sherpa": {
        "model.int8.onnx": (
            655542604,
            "3addd00ef5bd1742078389e540b77394e4a508bdf2f4c9ad1b4a76d93e76598e",
        ),
        "tokens.txt": (28557, "732f64c53909f2620c713f4106b487d92e6f54a6915b3cd3d1dbd32f9f4f392a"),
    },
}
RETIRED_CPU_ASR_MODEL_IDS = frozenset(_RETIRED_PAYLOADS)
_RETIRED_ENGINES = {
    _GIGAAM_V3_MODEL_ID: "transcribe.cpp-cpu",
    _GRANITE_MODEL_ID: "transcribe.cpp-cpu",
    _FUN_ASR_MLT_NANO_MODEL_ID: "transcribe.cpp-cpu",
    "orukeet-q8-0-transcribe-cpu": "transcribe.cpp-cpu",
    "qwen3-asr-0.6b-int8-sherpa": "sherpa-onnx",
    "parakeet-tdt-0.6b-v3-int8-sherpa": "sherpa-onnx",
    "parakeet-tdt-ctc-0.6b-ja-int8-sherpa": "sherpa-onnx",
}
_RETIRED_SETUP_STAGING_SOURCES = {
    "orukeet-q8-0-transcribe-cpu": frozenset({"huggingface", "hf_mirror"}),
    "qwen3-asr-0.6b-int8-sherpa": frozenset({"huggingface", "modelscope"}),
    "parakeet-tdt-0.6b-v3-int8-sherpa": frozenset({"huggingface", "hf_mirror"}),
    "parakeet-tdt-ctc-0.6b-ja-int8-sherpa": frozenset({"huggingface", "hf_mirror"}),
}
_INSTALLED_MANIFEST = "installed-manifest.json"
_PENDING_MANIFEST = ".retirement-pending.json"


@dataclass(frozen=True, slots=True)
class RetiredLocalASRCleanupResult:
    removed_count: int
    pending_count: int
    error_codes: tuple[str, ...]


class _ProtectedAsset(ValueError):
    pass


def _is_reparse(path: Path) -> bool:
    info = path.lstat()
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise _ProtectedAsset("protected_hardlink")
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _candidate_model_id(name: str) -> str | None:
    for model_id in RETIRED_CPU_ASR_MODEL_IDS:
        if name in {model_id, f"{model_id}.backup"}:
            return model_id
        if name in {
            f"{model_id}.staging-{source}"
            for source in _RETIRED_SETUP_STAGING_SOURCES.get(model_id, ())
        }:
            return model_id
        for suffix in (".staging-", ".deleting-"):
            if name.startswith(f"{model_id}{suffix}"):
                token = name[len(model_id) + len(suffix) :]
                if len(token) == 32 and all(char in "0123456789abcdef" for char in token):
                    return model_id
                if (
                    model_id in _INSTALLER_STAGED_MODEL_IDS
                    and suffix == ".staging-"
                    and re.fullmatch(r"is-[0-9A-Z]{10}", token)
                ):
                    return model_id
    return None


def _scan_candidate(directory: Path, model_id: str) -> tuple[list[Path], list[Path]]:
    allowed_files = {*_RETIRED_PAYLOADS[model_id], _INSTALLED_MANIFEST, _PENDING_MANIFEST}
    allowed_dirs = {
        str(parent).replace("\\", "/")
        for name in allowed_files
        for parent in Path(name).parents
        if str(parent) != "."
    }
    files: list[Path] = []
    directories: list[Path] = []
    remaining = [directory]
    while remaining:
        parent = remaining.pop()
        if _is_reparse(parent):
            raise _ProtectedAsset("protected_reparse_point")
        for child in parent.iterdir():
            if _is_reparse(child):
                raise _ProtectedAsset("protected_reparse_point")
            relative = child.relative_to(directory).as_posix()
            if child.is_dir() and relative in allowed_dirs:
                directories.append(child)
                remaining.append(child)
            elif child.is_file() and relative in allowed_files:
                files.append(child)
            else:
                raise _ProtectedAsset("unrecognized_contents")
    return files, directories


def _matches_identity(path: Path, model_id: str) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError, UnicodeError, ValueError:
        return False
    return isinstance(payload, dict) and all(
        payload.get(key) == value
        for key, value in {
            "manifest_version": 1,
            "model_id": model_id,
            "engine": _RETIRED_ENGINES[model_id],
            "install_dirname": model_id,
        }.items()
    )


def _recognized(directory: Path, model_id: str, files: list[Path]) -> bool:
    for name in (_INSTALLED_MANIFEST, _PENDING_MANIFEST):
        identity_path = directory / name
        if identity_path in files and _matches_identity(identity_path, model_id):
            return True
    for path in files:
        expected = _RETIRED_PAYLOADS[model_id].get(path.relative_to(directory).as_posix())
        if expected is None or path.stat().st_size != expected[0]:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() == expected[1]:
            return True
    return False


def _remove_recognized(directory: Path, model_id: str, files: list[Path], dirs: list[Path]) -> None:
    pending = directory / _PENDING_MANIFEST
    identity = json.dumps(
        {
            "manifest_version": 1,
            "model_id": model_id,
            "engine": _RETIRED_ENGINES[model_id],
            "install_dirname": model_id,
        }
    )
    pending.write_text(identity, encoding="utf-8")
    for path in files:
        if path != pending:
            if _is_reparse(path):
                raise _ProtectedAsset("protected_reparse_point")
            path.unlink()
    for path in sorted(dirs, key=lambda item: len(item.parts), reverse=True):
        if _is_reparse(path):
            raise _ProtectedAsset("protected_reparse_point")
        path.rmdir()
    pending.unlink()
    try:
        directory.rmdir()
    except OSError:
        pending.write_text(identity, encoding="utf-8")
        raise


def cleanup_retired_cpu_asr_assets(
    *, model_root: Path | None = None
) -> RetiredLocalASRCleanupResult:
    root = (model_root or default_local_stt_model_root()).absolute()
    try:
        for ancestor in (root, *root.parents):
            if ancestor.exists() or ancestor.is_symlink():
                if _is_reparse(ancestor):
                    return RetiredLocalASRCleanupResult(0, 1, ("protected_reparse_point",))
        if not root.exists():
            return RetiredLocalASRCleanupResult(0, 0, ())
        lease = _acquire_asr_lease(model_root=root, wait=False)
    except _ProtectedASRPath:
        return RetiredLocalASRCleanupResult(0, 1, ("protected_reparse_point",))
    except _ProtectedAsset as exc:
        return RetiredLocalASRCleanupResult(0, 1, (str(exc),))
    except OSError:
        return RetiredLocalASRCleanupResult(0, 1, ("root_unavailable",))
    if lease is None:
        return RetiredLocalASRCleanupResult(0, 1, ("lease_busy",))
    removed = 0
    pending = 0
    errors: set[str] = set()
    try:
        transfers, busy = cleanup_transfer_scratch(root, RETIRED_CPU_ASR_MODEL_IDS)
        removed += len(transfers)
        if busy:
            pending += 1
            errors.add("lease_busy")
        for directory in root.iterdir():
            model_id = _candidate_model_id(directory.name)
            if model_id is None:
                continue
            try:
                if _is_reparse(directory):
                    raise _ProtectedAsset("protected_reparse_point")
                if not directory.is_dir():
                    raise _ProtectedAsset("unrecognized_contents")
                files, dirs = _scan_candidate(directory, model_id)
                if not _recognized(directory, model_id, files):
                    raise _ProtectedAsset("unrecognized_contents")
                _remove_recognized(directory, model_id, files, dirs)
                removed += 1
            except _ProtectedAsset as exc:
                pending += 1
                errors.add(str(exc))
            except OSError:
                pending += 1
                errors.add("delete_failed")
    except OSError:
        pending += 1
        errors.add("root_unavailable")
    finally:
        try:
            lease.close()
        except OSError:
            pending += 1
            errors.add("lease_release_failed")
    return RetiredLocalASRCleanupResult(removed, pending, tuple(sorted(errors)))
