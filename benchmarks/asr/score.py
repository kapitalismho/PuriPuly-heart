from __future__ import annotations

import argparse
import json
import math
import unicodedata
from collections import Counter
from functools import cache, partial
from pathlib import Path

METRICS = {"en": "WER", "ko": "CER", "ja": "CER", "zh": "CER"}


def units(text, language):
    if language not in METRICS:
        raise ValueError(f"Unsupported scoring language: {language}")
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = "".join(
        c if unicodedata.category(c)[0] in "LNM" else (" " if language == "en" else "")
        for c in text
    )
    return text.split() if language == "en" else list(text)


def distance(reference, hypothesis):
    start = 0
    ref_end, hyp_end = len(reference), len(hypothesis)
    while start < ref_end and start < hyp_end and reference[start] == hypothesis[start]:
        start += 1
    while start < ref_end and start < hyp_end and reference[ref_end - 1] == hypothesis[hyp_end - 1]:
        ref_end -= 1
        hyp_end -= 1
    if start == ref_end or start == hyp_end:
        return abs(ref_end - hyp_end)

    columns = range(start, hyp_end)
    previous = list(range(len(columns) + 1))
    for row in range(start, ref_end):
        a = reference[row]
        current = [row - start + 1]
        for j, col in enumerate(columns, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != hypothesis[col]))
            )
        previous = current
    return previous[-1]


def percentiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "p50": None, "p95": None, "max": None}

    def quantile(q):
        p = (len(values) - 1) * q
        lo = math.floor(p)
        hi = math.ceil(p)
        return values[lo] + (values[hi] - values[lo]) * (p - lo)

    return {"n": len(values), "p50": quantile(0.5), "p95": quantile(0.95), "max": values[-1]}


def bucket(duration):
    return "0.5-2s" if duration <= 2 else ">2-5s" if duration <= 5 else ">5-15s"


def accuracy(reference_text, hypothesis_text, language):
    reference = units(reference_text, language)
    hypothesis = units(hypothesis_text, language)
    return len(reference), distance(reference, hypothesis)


def classify_timings(rows, meta):
    warmups = meta.get("first_and_warmups", [])
    uninterrupted = (
        meta.get("settings", {}).get("resident") is True
        and {r["phase"] for r in warmups} >= {"first", "warmup"}
        and all(r["status"] == "ok" for r in warmups)
    )
    for row in rows:
        if row["status"] != "ok":
            uninterrupted = False
        elif "residency" not in row:
            row["_timing_basis"] = "legacy_uninterrupted" if uninterrupted else "unknown"
        elif row["residency"] in ("resident", "reloaded", "unknown"):
            row["_timing_basis"] = row["residency"]
        else:
            raise ValueError(f"Unknown residency evidence: {row['residency']!r}")


def aggregate(rows, score):
    speech = [r for r in rows if r["variant"] != "control"]
    reference_units = edits = raw_edits = raw_missing = 0
    for row in speech:
        hypothesis = row.get("text") if row["status"] == "ok" else ""
        count, errors = score(row["reference"] or "", hypothesis or "")
        reference_units += count
        edits += errors
        if row["status"] != "ok":
            raw_edits += count
        elif row.get("raw_text") is None:
            raw_missing += 1
        else:
            raw_edits += score(row["reference"], row["raw_text"])[1]
    successful = [r for r in rows if r["status"] == "ok"]
    warm = [r for r in successful if r["_timing_basis"] in ("resident", "legacy_uninterrupted")]
    controls = [r for r in rows if r["variant"] == "control"]
    raw_controls = [r["raw_text"] for r in controls if r.get("raw_text") is not None]
    return {
        "rows": len(rows),
        "speech_rows": len(speech),
        "status": dict(Counter(r["status"] for r in rows)),
        "failed_speech_ids": [r["id"] for r in speech if r["status"] != "ok"],
        "empty_speech": sum(
            not (r.get("text") or "").strip() and r["status"] == "ok" for r in speech
        ),
        "control_rows": len(controls),
        "control_false_outputs": sum(bool((r.get("text") or "").strip()) for r in controls),
        "control_output_text_counts": dict(Counter(r.get("text") or "" for r in controls)),
        "app_outcomes": dict(Counter(r["app_outcome"] for r in rows if r.get("app_outcome"))),
        "raw_speech_missing_on_success": raw_missing,
        "raw_pooled_error_rate": (
            raw_edits / reference_units if reference_units and not raw_missing else None
        ),
        "raw_control_observations": len(raw_controls),
        "raw_control_nonempty": sum(bool(text.strip()) for text in raw_controls),
        "speech_special_token_output_ids": [r["id"] for r in speech if "<|" in r.get("text", "")],
        "edits": edits,
        "reference_units": reference_units,
        "pooled_error_rate": edits / reference_units if reference_units else None,
        "failure_scoring": "All non-ok speech (including truncation, timeouts and initialization failures) is scored as an empty hypothesis; successful empty app outputs also retain all reference units.",
        "successful_timing_basis": dict(Counter(r["_timing_basis"] for r in successful)),
        "pcm_to_text_ms": percentiles([r["elapsed_ms"] for r in warm]),
        "rtf": percentiles([r["elapsed_ms"] / (1000 * r["duration_s"]) for r in warm]),
        "native_decode_ms": percentiles(
            [r["native"]["decode_seconds"] * 1000 for r in warm if r.get("native")]
        ),
        "outside_native_decode_ms": percentiles(
            [
                r["elapsed_ms"] - r["native"]["decode_seconds"] * 1000
                for r in warm
                if r.get("native")
            ]
        ),
        "cpu_seconds": sum(r.get("cpu_seconds") or 0 for r in rows),
    }


def summarize(results: Path):
    cells = {}
    for sidecar in results.glob("*-primary-meta.json"):
        if not sidecar.with_name(sidecar.name.removesuffix("-meta.json") + ".jsonl").is_file():
            raise ValueError(f"Incomplete primary results: missing rows for {sidecar.name}")
    for path in sorted(results.glob("*-primary.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        meta_path = path.with_name(path.stem + "-meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        expected = meta.get("rows")
        completed = (
            meta.get("completed_rows")
            if "cleanup_status" in meta
            else meta.get("completed_rows", expected)
        )
        if (
            not meta.get("utc_finished")
            or ("cleanup_status" in meta and meta["cleanup_status"] not in ("ok", "failed"))
            or type(expected) is not int
            or type(completed) is not int
            or not expected == completed == len(rows)
            or not rows
        ):
            raise ValueError(
                f"Incomplete primary results: {path.name} needs a finished sidecar matching "
                f"all {len(rows)} saved rows"
            )
        language = rows[0]["language"]
        if any(r["language"] != language for r in rows) or len({r["id"] for r in rows}) != len(
            rows
        ):
            raise ValueError(f"Mixed languages or duplicate primary ids: {path.name}")
        classify_timings(rows, meta)
        score = cache(partial(accuracy, language=language))
        parents = {r["noise_pair_id"] for r in rows if r["variant"] in ("noise15", "noise5")}
        groups = {
            variant: aggregate([r for r in rows if r["variant"] == variant], score)
            for variant in ("clean", "noise15", "noise5", "control")
        }
        groups["paired-clean"] = aggregate([r for r in rows if r["id"] in parents], score)
        durations = {
            variant: {
                b: aggregate(
                    [r for r in rows if r["variant"] == variant and bucket(r["duration_s"]) == b],
                    score,
                )
                for b in ("0.5-2s", ">2-5s", ">5-15s")
            }
            for variant in ("clean", "noise15", "noise5")
        }
        cells[path.stem.removesuffix("-primary")] = {
            "language": language,
            "metric": METRICS[language],
            "overall": aggregate(rows, score),
            "groups": groups,
            "duration_groups": durations,
            "run": {
                "metadata_file": meta_path.name,
                "collection_complete": True,
                "cleanup_status": (
                    "failed"
                    if meta.get("cleanup_error")
                    else meta.get("cleanup_status", "ok" if meta.get("cleanup") else "unknown")
                ),
                "cleanup_error": meta.get("cleanup_error"),
                "run_error": meta.get("run_error"),
                "initialization_error": meta.get("initialization_error"),
                "checkout": meta["host"]["checkout"],
                "initialize_ms": meta.get("initialize_ms"),
                "first_and_warmups": [
                    {key: row[key] for key in ("phase", "id", "status", "elapsed_ms")}
                    for row in meta.get("first_and_warmups", [])
                ],
                "model_bytes": sum(row["bytes"] for row in meta["verified_artifacts"]),
                "ram_available_bytes_before_load": meta["host"]["ram_available_bytes"],
                "resources": meta.get("resources_before_close"),
            },
        }
    replays = {
        p.stem.removesuffix("-replay-summary"): json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(results.glob("*-replay-summary.json"))
    }
    return {
        "normalization": "NFKC + casefold; retain Unicode L/N/M. EN punctuation becomes word separators (WER); KO/JA/ZH punctuation and whitespace are removed (Unicode character CER). No numeral, script, spelling or semantic-equivalence rewrite. Primary uses app-returned text; raw rates require a raw observation for every successful speech row.",
        "percentiles": "Linear interpolation at (n-1)*q. Successful resident calls only for speed; reloaded/unknown excluded. Legacy uninterrupted is inferred, not observed: recorded resident mode and successful first/warmups, with no preceding failure. All speech counts for accuracy, independent of timing eligibility or later cleanup failure.",
        "cells": cells,
        "replays": replays,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.results / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summarize(args.results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(output.as_posix())


if __name__ == "__main__":
    main()
