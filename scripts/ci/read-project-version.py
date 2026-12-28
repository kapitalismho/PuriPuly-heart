from __future__ import annotations

import argparse
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = "src/puripuly_heart/core/Cargo.toml"
WORKERS = ("overlay", "voice_input", "asr_worker", "kanaria_asr_worker", "tinyasr_worker")
IDENTITY = "installer/application-identity.iss"


def read_versions(root: Path) -> dict[str, str]:
    def manifest(path: str) -> dict:
        return tomllib.loads((root / path).read_text(encoding="utf-8"))

    versions = {SOURCE: manifest(SOURCE)["workspace"]["package"]["version"]}
    for worker in WORKERS:
        path = f"src/puripuly_heart/{worker}/Cargo.toml"
        versions[path] = manifest(path)["package"]["version"]
    identity = (root / IDENTITY).read_text(encoding="utf-8")
    versions[IDENTITY] = re.search(
        r'^#define\s+MyAppVersion\s+"([^"]+)"', identity, re.MULTILINE
    ).group(1)
    return versions


def main(argv: list[str] | None = None, root: Path = REPO_ROOT) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag")
    args = parser.parse_args(argv)
    versions = read_versions(root)
    version = versions[SOURCE]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit(f"Expected MAJOR.MINOR.PATCH, found {version!r}")
    if args.tag not in (None, f"v{version}") or set(versions.values()) != {version}:
        raise SystemExit(f"Version mismatch: tag {args.tag}, {versions}")
    print(version)


if __name__ == "__main__":
    main()
