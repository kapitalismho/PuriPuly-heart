from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

SHIPPED_SCHEMA = "puripuly-heart/shipped-files/v1"
NATIVE_SCHEMA = "puripuly-heart/native-artifact-manifest/v1"
PLAN_SCHEMA = "puripuly-heart/native-installer-cleanup/v3"
MANIFEST_NAME = "native-artifact-manifest.json"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RESERVED = re.compile(
    r"(?:CON|CONIN\$|CONOUT\$|CLOCK\$|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])(?: *\.| *$)",
    re.IGNORECASE,
)


class OwnedFile(NamedTuple):
    path: str
    bytes: int
    sha256: str


def normalize_windows_relative(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("ownership paths must be nonempty strings")
    normalized = value.replace("\\", "/")
    for part in normalized.split("/"):
        if (
            not part
            or part in {".", ".."}
            or part[-1] in " ."
            or any(ord(char) < 32 or char in '<>:"|?*' for char in part)
            or _RESERVED.match(part)
        ):
            raise ValueError(f"unsafe Windows relative ownership path: {value!r}")
    return normalized


def preserved_user_path(value: str) -> bool:
    root = normalize_windows_relative(value).split("/", 1)[0].casefold()
    return (
        root.split(".", 1)[0] in {"settings", "secrets", "prompts", "extensions", "models"}
        or root == ".env"
        or root.startswith(".env.")
    )


def _owned_files(rows: Iterable[tuple[Any, Any, Any]]) -> list[OwnedFile]:
    files = []
    for path, size, digest in rows:
        path = normalize_windows_relative(path)
        if type(size) is not int or not 0 <= size < 2**63:
            raise ValueError(f"invalid inventory size for {path}")
        if not isinstance(digest, str) or not _SHA256.match(digest):
            raise ValueError(f"invalid SHA256 for {path}")
        files.append(OwnedFile(path, size, digest))
    if not files:
        raise ValueError("a file list must not be empty")
    return files


def read_shipped(payload: dict[str, Any]) -> list[OwnedFile]:
    if payload.get("schema") != SHIPPED_SCHEMA:
        raise ValueError(f"expected schema {SHIPPED_SCHEMA}")
    return _owned_files(tuple(row) for row in payload["files"])


def read_manifest(payload: dict[str, Any]) -> list[OwnedFile]:
    if payload.get("schema") != NATIVE_SCHEMA:
        raise ValueError(f"expected schema {NATIVE_SCHEMA}")
    files = _owned_files((row["path"], row["bytes"], row["sha256"]) for row in payload["inventory"])
    if len({file.path.casefold() for file in files}) != len(files):
        raise ValueError("case-insensitive duplicate manifest path")
    return files


def _directories(paths: Iterable[str]) -> set[str]:
    return {path.rsplit("/", depth)[0] for path in paths for depth in range(1, path.count("/") + 1)}


def obsolete_files(shipped: list[OwnedFile], current: list[OwnedFile]) -> list[OwnedFile]:
    kept = {MANIFEST_NAME, *(file.path.casefold() for file in current)}
    obsolete = [
        file
        for file in shipped
        if file.path.casefold() not in kept and not preserved_user_path(file.path)
    ]
    gone = {file.path.casefold() for file in obsolete}
    if conflicts := (gone & _directories(kept)) | (kept & _directories(gone)):
        raise ValueError(f"a file and a directory of two releases conflict: {sorted(conflicts)}")
    return sorted(set(obsolete))


def render_plan(shipped_bytes: bytes, manifest_bytes: bytes) -> str:
    obsolete = obsolete_files(
        read_shipped(json.loads(shipped_bytes)), read_manifest(json.loads(manifest_bytes))
    )
    lines = [PLAN_SCHEMA, hashlib.sha256(manifest_bytes).hexdigest()]
    lines.extend(f"{file.bytes}\t{file.sha256}\t{file.path}" for file in obsolete)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shipped-files", required=True, type=Path)
    parser.add_argument("--native-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    plan = render_plan(args.shipped_files.read_bytes(), args.native_manifest.read_bytes())
    args.output.write_text(plan, encoding="utf-8", newline="\n")
    print(f"Cleanup plan: {plan.count(chr(10)) - 2} file identities")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
