from __future__ import annotations

import argparse
import hashlib
import io
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZipFile, ZipInfo


def _canonical_wheel(path: Path) -> bytes:
    with ZipFile(path) as original, io.BytesIO() as data:
        with ZipFile(data, "w") as wheel:
            for name in sorted(
                original.namelist(),
                key=lambda name: (".dist-info/" in name, name.endswith("/RECORD"), name),
            ):
                entry = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                wheel.writestr(entry, original.read(name))
        return data.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Replace the maintained wheel.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    wheel_name = f"puri_scroll-{metadata['project']['version']}-py3-none-any.whl"
    maintained = root / "wheels" / wheel_name

    with tempfile.TemporaryDirectory(prefix="puri-wheel-") as tmp:
        staging = Path(tmp) / "src"
        for relative in (
            "pyproject.toml",
            "LICENSE",
            "src/puri_scroll/__init__.py",
            "src/flutter/puri_scroll/pubspec.yaml",
            "src/flutter/puri_scroll/lib/puri_scroll.dart",
            "src/flutter/puri_scroll/lib/reading_text.dart",
            "src/flutter/puri_scroll/lib/caption_slot.dart",
            "src/flutter/puri_scroll/lib/caption_column.dart",
            "src/flutter/puri_scroll/lib/reading_selection.dart",
        ):
            dest = staging / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((root / relative).read_bytes().replace(b"\r\n", b"\n"))
        out = Path(tmp) / "wheel"
        subprocess.run(
            ["uv", "build", "--wheel", "--no-sources", "--out-dir", str(out), str(staging)],
            check=True,
            env=os.environ | {"SOURCE_DATE_EPOCH": "1767225600"},
        )
        rebuilt = _canonical_wheel(out / wheel_name)
        if args.write:
            maintained.parent.mkdir(parents=True, exist_ok=True)
            maintained.write_bytes(rebuilt)
        elif not maintained.is_file() or rebuilt != maintained.read_bytes():
            parser.exit(1, f"{wheel_name} differs from the maintained wheel.\n")

    print(f"{hashlib.sha256(rebuilt).hexdigest()}  {maintained.name}")


if __name__ == "__main__":
    main()
