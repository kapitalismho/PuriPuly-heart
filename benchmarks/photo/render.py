from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import (
    image_digest,
    ledger_guard,
    load_round_study,
    load_selection,
    median_or_none,
    new_stage_dir,
    pixel_identity,
    read_json,
    sha256_file,
    write_json,
)

REQUIRED_BLOCK_FIELDS = (
    "kept",
    "rendered",
    "kind",
    "font",
    "selected_size",
    "angle_degrees",
    "collision",
    "region_overflow",
    "typeset_ms",
    "erase_ms",
    "mask_ms",
)


def _normalize_block(block: dict) -> dict:
    normalized = dict(block)
    for field in REQUIRED_BLOCK_FIELDS:
        normalized.setdefault(field, None)
    if normalized.get("rendered") is None:
        normalized["rendered"] = not bool(normalized.get("kept", False))
    return normalized


def _frame_timings(metadata: dict, wall_ms: float) -> dict:
    return {
        "erased_gpu_ms": metadata.get("erased_gpu_ms"),
        "composition_gpu_ms": metadata.get("composition_gpu_ms"),
        "offline_artifact_wall_ms": metadata.get("offline_artifact_wall_ms"),
        "render_wall_ms": wall_ms,
        "gpu_timing_valid": bool(metadata.get("gpu_timing_valid", False)),
    }


def variant_runtime(study: dict, variant: dict) -> dict:
    common = study.get("common") or {}
    renderer = Path(variant["renderer"]).resolve()
    if not renderer.is_file():
        raise FileNotFoundError(f"renderer not found: {renderer}")
    model_path = variant.get("model_path") or common.get("model_path")
    if not model_path:
        model_path = renderer.parent / "assets" / "photo" / "mbnv4_text_seg.onnx"
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"photo model not found: {model_path}")
    runtime_path = variant.get("runtime_path") or common.get("runtime_path")
    if runtime_path:
        runtime_path = Path(runtime_path).resolve()
        if not runtime_path.is_file():
            raise FileNotFoundError(f"photo runtime not found: {runtime_path}")
    elif (renderer.parent / "onnxruntime.dll").is_file():
        runtime_path = (renderer.parent / "onnxruntime.dll").resolve()
    else:
        runtime_path = None
    return {
        "renderer": renderer,
        "model_path": model_path,
        "runtime_path": runtime_path,
        "env": variant.get("env") or {},
        "blocks": variant["blocks"],
    }


def _job_for_case(case: dict, runtime: dict, blocks: list[dict], output_dir: Path) -> dict:
    job = {
        "source_path": case["path"],
        "output_dir": str(output_dir),
        "model_path": str(runtime["model_path"]),
        "blocks": blocks,
        "target_language": case["target_language"],
    }
    if runtime["runtime_path"] is not None:
        job["runtime_path"] = str(runtime["runtime_path"])
    return job


def _render_job(runtime: dict, job: dict, stage_dir: Path) -> tuple[dict, float]:
    job_path = stage_dir / "job.json"
    write_json(job_path, job)
    env = {**os.environ, **runtime["env"]}
    started = time.perf_counter()
    completed = subprocess.run(
        [str(runtime["renderer"]), "--role", "photo", "--offline", str(job_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    wall_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else "no error output"
        raise RuntimeError(f"offline renderer failed with exit code {completed.returncode}: {tail}")
    metadata_path = stage_dir / "metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError("offline renderer did not write metadata.json")
    return read_json(metadata_path), wall_ms


def _block_diff(baseline: list[dict], variant: list[dict]) -> list[dict]:
    diffs: list[dict] = []
    if len(baseline) != len(variant):
        diffs.append(
            {
                "block_index": None,
                "block_id": None,
                "field": "block_count",
                "baseline": len(baseline),
                "variant": len(variant),
            }
        )
    for index in range(max(len(baseline), len(variant))):
        left = baseline[index] if index < len(baseline) else None
        right = variant[index] if index < len(variant) else None
        if left is None or right is None:
            diffs.append(
                {
                    "block_index": index,
                    "block_id": (right or left).get("block_id"),
                    "field": "missing_block",
                    "baseline": left is not None,
                    "variant": right is not None,
                }
            )
            continue
        for field in sorted(set(left) | set(right)):
            if left.get(field) != right.get(field):
                diffs.append(
                    {
                        "block_index": index,
                        "block_id": right.get("block_id", left.get("block_id")),
                        "field": field,
                        "baseline": left.get(field),
                        "variant": right.get(field),
                    }
                )
    return diffs


def render_case(
    index: int,
    case: dict,
    variants: list[str],
    runtimes: dict[str, dict],
    blocks_by_variant: dict[str, dict[str, list[dict]]],
    render_dir: Path,
) -> dict:
    folder = render_dir / str(index)
    folder.mkdir()
    results: dict[str, dict] = {}
    groups: dict[tuple, dict] = {}
    original_identity = None
    for name in variants:
        runtime = runtimes[name]
        blocks = blocks_by_variant[name][case["id"]]
        with TemporaryDirectory(dir=folder) as temporary:
            stage = Path(temporary)
            job = _job_for_case(case, runtime, blocks, stage)
            metadata, wall_ms = _render_job(runtime, job, stage)
            source = pixel_identity(stage / "original.png")
            if original_identity is None:
                original_identity = source
                shutil.copyfile(stage / "original.png", folder / "original.png")
            elif original_identity != source:
                raise ValueError(f"Different working photos for case {case['id']}")
            composite = image_digest(stage / "composite.png")
            erased = image_digest(stage / "erased.png")
            blocks_metadata = metadata.get("blocks")
            if not isinstance(blocks_metadata, list):
                raise RuntimeError("offline metadata has no blocks list")
            normalized_blocks = [_normalize_block(block) for block in blocks_metadata]
            results[name] = {
                "composite": composite,
                "erased": erased,
                "blocks": normalized_blocks,
                "frame_timings": _frame_timings(metadata, wall_ms),
            }
            key = (composite["width"], composite["height"], composite["sha256"])
            if key not in groups:
                saved = folder / f".group-{len(groups)}.png"
                shutil.copyfile(stage / "composite.png", saved)
                groups[key] = {"members": [], "path": saved}
            groups[key]["members"].append(name)
    options = list(groups.values())
    secrets.SystemRandom().shuffle(options)
    for slot, option in enumerate(options):
        option["path"].replace(folder / f"{slot}.png")
    baseline_name = variants[0]
    baseline_result = results[baseline_name]
    diff = {}
    for name in variants:
        result = results[name]
        block_diffs = (
            []
            if name == baseline_name
            else _block_diff(baseline_result["blocks"], result["blocks"])
        )
        diff[name] = {
            "composite_changed": (
                name != baseline_name and result["composite"] != baseline_result["composite"]
            ),
            "erased_changed": (
                name != baseline_name and result["erased"] != baseline_result["erased"]
            ),
            "block_diffs": block_diffs,
        }
    print(
        f"{case['id']}: {len(variants)} runs, {len(options)} distinct",
        flush=True,
    )
    return {
        "index": index,
        "id": case["id"],
        "set": case["set"],
        "type": case["type"],
        "source_language": case["source_language"],
        "target_language": case["target_language"],
        "focus": case.get("focus"),
        "working_size": case.get("working_size"),
        "groups": [option["members"] for option in options],
        "results": results,
        "diff": diff,
    }


def _timing_run(
    case: dict,
    runtime: dict,
    blocks: list[dict],
    baseline_name: str,
    candidate_name: str,
    pairs: int,
) -> dict:
    baseline_runs = []
    candidate_runs = []
    pair_rows = []
    with TemporaryDirectory() as root:
        root_path = Path(root)
        for pair_index in range(pairs):
            order = (
                [baseline_name, candidate_name]
                if pair_index % 2 == 0
                else [candidate_name, baseline_name]
            )
            timings = {}
            for name in order:
                stage = root_path / f"pair-{pair_index}-{name}"
                stage.mkdir()
                job = _job_for_case(case, runtime[name], blocks[name][case["id"]], stage)
                metadata, wall_ms = _render_job(runtime[name], job, stage)
                timings[name] = {
                    "offline_artifact_wall_ms": metadata.get("offline_artifact_wall_ms"),
                    "render_wall_ms": wall_ms,
                    "composition_gpu_ms": metadata.get("composition_gpu_ms"),
                }
            baseline_row = timings[baseline_name]
            candidate_row = timings[candidate_name]
            pair_rows.append(
                {
                    "order": order,
                    "baseline_ms": baseline_row["offline_artifact_wall_ms"],
                    "candidate_ms": candidate_row["offline_artifact_wall_ms"],
                    "diff_ms": (
                        candidate_row["offline_artifact_wall_ms"]
                        - baseline_row["offline_artifact_wall_ms"]
                        if isinstance(candidate_row["offline_artifact_wall_ms"], (int, float))
                        and isinstance(baseline_row["offline_artifact_wall_ms"], (int, float))
                        else None
                    ),
                    "render_wall_diff_ms": candidate_row["render_wall_ms"]
                    - baseline_row["render_wall_ms"],
                    "baseline_render_wall_ms": baseline_row["render_wall_ms"],
                    "candidate_render_wall_ms": candidate_row["render_wall_ms"],
                }
            )
            baseline_runs.append(baseline_row["offline_artifact_wall_ms"])
            candidate_runs.append(candidate_row["offline_artifact_wall_ms"])
    paired_diffs = [row["diff_ms"] for row in pair_rows]
    wall_diffs = [row["render_wall_diff_ms"] for row in pair_rows]
    return {
        "id": case["id"],
        "baseline_ms": median_or_none(baseline_runs),
        "candidate_ms": median_or_none(candidate_runs),
        "paired_diff_ms": median_or_none(paired_diffs),
        "render_wall_paired_diff_ms": median_or_none(wall_diffs),
        "pairs": pair_rows,
    }


def _timing_phase(
    cases: list[dict],
    variants: list[str],
    baseline: str,
    runtimes: dict[str, dict],
    blocks_by_variant: dict[str, dict[str, list[dict]]],
    pairs: int,
) -> dict:
    candidates = {}
    for candidate_name in [name for name in variants if name != baseline]:
        case_rows = []
        for case in cases:
            row = _timing_run(case, runtimes, blocks_by_variant, baseline, candidate_name, pairs)
            case_rows.append(row)
            print(
                f"timing {case['id']} {baseline}->{candidate_name}: "
                f"paired {row['paired_diff_ms']} ms",
                flush=True,
            )
        candidates[candidate_name] = {
            "metric": "offline_artifact_wall_ms",
            "pairs": pairs,
            "cases": case_rows,
            "median_paired_diff_ms": median_or_none([row["paired_diff_ms"] for row in case_rows]),
            "median_render_wall_paired_diff_ms": median_or_none(
                [row["render_wall_paired_diff_ms"] for row in case_rows]
            ),
            "median_baseline_ms": median_or_none([row["baseline_ms"] for row in case_rows]),
            "median_candidate_ms": median_or_none([row["candidate_ms"] for row in case_rows]),
        }
    return {
        "enabled": True,
        "baseline": baseline,
        "candidates": candidates,
    }


def render_round(
    round_dir: Path,
    *,
    workers: int = 1,
    baseline: str | None = None,
    timing: int = 0,
    blind: bool = False,
    variants: list[str] | None = None,
) -> dict:
    round_dir = Path(round_dir)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if type(timing) is not int or timing < 0:
        raise ValueError("timing pairs must be a non-negative integer")
    selection = load_selection(round_dir)
    study = load_round_study(round_dir)
    configured = study.get("variants") or {}
    if not configured:
        raise ValueError("study has no render variants")
    selected_names = variants or list(configured)
    for name in selected_names:
        if name not in configured:
            raise ValueError(f"unknown variant: {name}")
    if len(selected_names) < 2:
        raise ValueError("use at least two variants")
    baseline_name = baseline or study.get("baseline") or selected_names[0]
    if baseline_name not in selected_names:
        raise ValueError(f"baseline variant is not selected: {baseline_name}")
    ordered_variants = [baseline_name] + [name for name in selected_names if name != baseline_name]
    runtimes = {}
    for name in ordered_variants:
        runtimes[name] = variant_runtime(study, configured[name])
    cases = selection["selected"]
    for case in cases:
        path = Path(case["path"])
        if not path.is_file():
            raise FileNotFoundError(f"selected photo missing: {case['id']}")
        if sha256_file(path) != case["sha256"]:
            raise ValueError(f"selected photo hash mismatch: {case['id']}")
    blocks_by_variant = {}
    for name in ordered_variants:
        arm = configured[name].get("blocks")
        if not isinstance(arm, str) or not arm:
            raise ValueError(f"variant {name} requires a blocks arm")
        blocks_path = round_dir / "parse" / "blocks" / f"{arm}.json"
        if not blocks_path.is_file():
            raise FileNotFoundError(f"parsed blocks for arm {arm} missing: {blocks_path}")
        blocks_map = read_json(blocks_path)
        if not isinstance(blocks_map, dict):
            raise ValueError(f"parsed blocks file is invalid: {blocks_path}")
        for case in cases:
            if case["id"] not in blocks_map:
                raise ValueError(f"arm {arm} has no blocks for case {case['id']}")
        blocks_by_variant[name] = blocks_map
    render_dir = new_stage_dir(round_dir, "render", replace=True)
    with ledger_guard(round_dir) as ledger_info:
        with ThreadPoolExecutor(workers) as pool:
            futures = [
                pool.submit(
                    render_case,
                    index,
                    case,
                    ordered_variants,
                    runtimes,
                    blocks_by_variant,
                    render_dir,
                )
                for index, case in enumerate(cases)
            ]
            rows = [future.result() for future in futures]
        timing_info = {"enabled": False}
        if timing:
            timing_info = _timing_phase(
                cases, ordered_variants, baseline_name, runtimes, blocks_by_variant, timing
            )
    run = secrets.token_hex(12)
    variant_info = {}
    for name in ordered_variants:
        variant_info[name] = {
            "blocks": configured[name]["blocks"],
            "renderer_sha256": sha256_file(runtimes[name]["renderer"]),
            "env_keys": sorted(runtimes[name]["env"]),
        }
    changed = {}
    diff_counts = {}
    for name in ordered_variants:
        if name == baseline_name:
            continue
        changed_cases = [row["id"] for row in rows if row["diff"][name]["composite_changed"]]
        changed[name] = changed_cases
        diff_counts[name] = sum(len(row["diff"][name]["block_diffs"]) for row in rows)
    summary = {
        "cases": len(rows),
        "identical_cases": {name: len(rows) - len(changed[name]) for name in changed},
        "changed_cases": changed,
        "changed_counts": {name: len(changed[name]) for name in changed},
        "block_diff_counts": diff_counts,
    }
    results = {
        "run": run,
        "baseline": baseline_name,
        "variants": ordered_variants,
        "variant_info": variant_info,
        "ledger": ledger_info,
        "timing": timing_info,
        "summary": summary,
        "cases": rows,
    }
    write_json(render_dir / "results.json", results)
    if blind:
        deck = {
            "run": run,
            "variants": len(ordered_variants),
            "cases": [{"count": len(row["groups"]), "focus": row["focus"]} for row in rows],
        }
        answer = {
            "variants": ordered_variants,
            "groups": [row["groups"] for row in rows],
        }
        for key, data in (("deck", deck), ("answer", answer)):
            (render_dir / f"{key}.js").write_text(
                f"const {key} = {json.dumps(data)};\n",
                encoding="utf-8",
            )
        shutil.copyfile(Path(__file__).with_name("review.html"), render_dir / "index.html")
    return {
        "run": run,
        "baseline": baseline_name,
        "variants": ordered_variants,
        "ledger": ledger_info,
        "timing": timing_info,
        "summary": summary,
        "results_path": str(render_dir / "results.json"),
        "changed": changed,
    }
