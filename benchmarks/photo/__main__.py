from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


def read(path: Path):
    return json.loads(path.read_bytes())


def write(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def pixels(path: Path):
    with Image.open(path) as image:
        return image.size, hashlib.sha256(image.convert("RGB").tobytes()).digest()


def render(folder: Path, job: dict, variant: dict) -> dict:
    path = folder / "job.json"
    write(path, {**job, "output_dir": str(folder)})
    subprocess.run(
        [variant["renderer"], "--role", "photo", "--offline", path],
        env={**os.environ, **variant.get("env", {})},
        stdout=subprocess.DEVNULL,
        check=True,
    )
    return read(folder / "metadata.json")


def run_case(index: int, case: dict, common: dict, variants: dict, output: Path):
    folder = output / str(index)
    folder.mkdir()
    groups = {}
    results = {}
    original = None
    with TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        for name, variant in variants.items():
            blocks = variant["blocks"][case["id"]]
            job = {**common, **variant["paths"], **case["job"], "blocks": blocks}
            with TemporaryDirectory(dir=work) as staging:
                stage = Path(staging)
                results[name] = render(stage, job, variant)
                source = pixels(stage / "original.png")
                if original is None:
                    original = source
                    (stage / "original.png").replace(folder / "original.png")
                elif original != source:
                    raise ValueError(f"Different working photos for case {case['id']}")
                image = stage / "composite.png"
                key = pixels(image)
                if key not in groups:
                    saved = work / f"{len(groups)}.png"
                    image.replace(saved)
                    groups[key] = saved, []
                groups[key][1].append(name)
        options = list(groups.values())
        secrets.SystemRandom().shuffle(options)
        for slot, (image, _) in enumerate(options):
            image.replace(folder / f"{slot}.png")
    print(f"{case['id']}: {len(variants)} runs, {len(options)} distinct", flush=True)
    return {
        "id": case["id"],
        "focus": case.get("focus"),
        "groups": [members for _, members in options],
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a private photo comparison from frozen native photo jobs.",
        epilog=(
            "Study JSON: common = shared native job fields (model_path, runtime_path); "
            "cases = [{id, job: {source_path, target_language}, focus?: [x0,y0,x1,y1]}]; "
            "variants = {name: {renderer, blocks, env?, model_path?, runtime_path?}}. "
            "Each variant can override the common native model and runtime. "
            "blocks points to JSON mapping "
            "case IDs to PhotoBlock arrays in source pixels. focus uses working pixels. "
            "Paths are relative to the study. Open output/index.html locally."
        ),
    )
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.study.resolve().parent
    study = read(args.study)
    common = study["common"]
    for field in ("model_path", "runtime_path"):
        if common.get(field):
            common[field] = str(root / common[field])
    cases = study["cases"]
    variants = study["variants"]
    if not cases or len(variants) < 2 or len({case["id"] for case in cases}) != len(cases):
        parser.error("Use unique case IDs and at least two variants")
    for case in cases:
        job = case["job"]
        job["source_path"] = str(root / job["source_path"])
    for variant in variants.values():
        variant["paths"] = {
            field: str(root / variant[field])
            for field in ("model_path", "runtime_path")
            if variant.get(field)
        }
        variant["renderer"] = root / variant["renderer"]
        variant["blocks"] = read(root / variant["blocks"])

    output = args.output.resolve()
    output.mkdir(parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(run_case, index, case, common, variants, output)
            for index, case in enumerate(cases)
        ]
        rows = [job.result() for job in jobs]
    run = secrets.token_hex(12)
    write(output / "results.json", {"run": run, "cases": rows})
    deck = {
        "run": run,
        "variants": len(variants),
        "cases": [{"count": len(row["groups"]), "focus": row["focus"]} for row in rows],
    }
    answer = {"variants": list(variants), "groups": [row["groups"] for row in rows]}
    for key, data in [("deck", deck), ("answer", answer)]:
        (output / f"{key}.js").write_text(f"const {key} = {json.dumps(data)};\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("review.html"), output / "index.html")
    print(output / "index.html")


if __name__ == "__main__":
    main()
