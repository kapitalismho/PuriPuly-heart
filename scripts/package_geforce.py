from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from scripts.release.native_pe import stage_vc_runtime

ROOT = Path(__file__).resolve().parents[1]


def package(worker: Path, tester: Path, output: Path) -> None:
    inventory = json.loads((worker / "asr-worker-runtime.json").read_text(encoding="utf-8"))
    profile = Path(inventory["target_dir"]) / "x86_64-pc-windows-msvc/release"
    sources = json.loads((profile / "asr-worker-runtime-sources.json").read_text(encoding="utf-8"))
    cmake = Path(sources["link_manifest"]).parents[1] / "build"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        stage = Path(scratch).resolve()
        (stage / "worker").mkdir()
        for item in inventory["files"]:
            name = item["path"]
            if Path(name).name != name:
                raise ValueError("invalid worker path")
            path = Path(shutil.copyfile(worker / name, stage / "worker" / name))
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"wrong release worker file: {name}")
        stage_vc_runtime(stage, cmake, ("worker",))
        notices = ROOT / "src/puripuly_heart/data/licenses"
        for lang in ("KO", "ZH"):
            archive = output / f"PuriPuly-GeForce-{lang}.zip"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.write(tester, f"PuriPuly-GeForce-{lang}.exe")
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        bundle.write(path, path.relative_to(stage))
                bundle.write(
                    ROOT / "third_party/llama.cpp/LICENSE", "third_party/llama.cpp/LICENSE"
                )
                for path in (
                    ROOT / "LICENSE",
                    notices.parent / "THIRD_PARTY_NOTICES.txt",
                    notices / "RUST-CRATES.txt",
                    *notices.glob("TRANSCRIBE-*.txt"),
                ):
                    bundle.write(path, "licenses/" + path.name)
            print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=Path, help="OutputDir of build-asr-worker-release.ps1")
    parser.add_argument(
        "tester", type=Path, help="cargo build -p puripuly-local --release --example geforce"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.worker, args.tester, args.output)
