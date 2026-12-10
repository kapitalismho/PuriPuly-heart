from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter
from functools import cache, partial
from pathlib import Path

if __package__:
    from . import judge, runtime_contract
else:
    import judge
    import runtime_contract

METRICS = {"en": "WER", "ko": "CER", "ja": "CER", "zh": "CER"}
MEANING_LABELS = ("preserved", "changed", "unjudgeable")
LANGUAGE_FLAGS = ("same", "different", "uncertain")
NOISE = ("noise15", "noise5")
BUCKETS = ("0.5-2s", ">2-5s", ">5-15s")
WARM = ("resident", "legacy_uninterrupted")
KANARIA_CELLS = ("ja-kanaria-q8-greedy", "ja-kanaria-q8-beam4")
STUDY_WORKER_ADAPTERS = {
    "ja-parakeet-ja-sherpa204": "sherpa-worker",
    "ja-haas-ja-v1-int8": "sherpa-worker",
    **dict.fromkeys(KANARIA_CELLS, "kanaria"),
}
RANKS = {
    "meaning": {"preserved": 0, "changed": 1},
    "punctuation": {"acceptable": 0, "readability_issue": 1, "intent_changed": 2},
}
GATING_RULE = (
    "Failed or blank delivery is no_transcript on both axes and is not judged. A card with "
    "meaning_status=uncertain fixes the meaning axis to unjudgeable (reference_uncertain); "
    "punctuation_status=unassessable fixes the punctuation axis to unjudgeable "
    "(punctuation_unassessable). A pair is judged when at least one axis is open; judge output "
    "for a gated axis is kept as evidence only. An open axis takes the agreed A/B label; "
    "disagreement is unjudgeable; any terminal judge failure in either slot is judge_failure; "
    "a missing slot is pending. Exact matches are judged like any other pair."
)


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


def aggregate(rows, score, *, quality=None):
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
    warm = [r for r in successful if r["_timing_basis"] in WARM]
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
        **(quality(speech) if quality else {}),
    }


def primary_cells(results, hashes=None):
    for sidecar in results.glob("*-primary-meta.json"):
        if not sidecar.with_name(sidecar.name.removesuffix("-meta.json") + ".jsonl").is_file():
            raise ValueError(f"Incomplete primary results: missing rows for {sidecar.name}")
    for path in sorted(results.glob("*-primary.jsonl")):

        def load(file):
            data = file.read_bytes()
            if hashes is not None:
                hashes[file.name] = digest(data)
            return data

        rows = json_lines(load(path))
        meta_path = path.with_name(path.stem + "-meta.json")
        meta = json.loads(load(meta_path)) if meta_path.exists() else {}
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
        yield path.stem.removesuffix("-primary"), meta_path, rows, meta


def row_score(row, score):
    hypothesis = row.get("text") if row["status"] == "ok" else ""
    return score(row["reference"] or "", hypothesis or "")


def outcome_labels(row):
    if "_axes" in row:
        return {axis: row["_axes"][axis]["label"] for axis in judge.AXES}
    if "_meaning" in row:
        return {"meaning": row["_meaning"]["label"]}
    return {}


def compact(rows, score):
    speech = [r for r in rows if r["variant"] != "control"]
    units = edits = 0
    for row in speech:
        count, errors = row_score(row, score)
        units += count
        edits += errors
    result = {
        "rows": len(speech),
        "failed": sum(r["status"] != "ok" for r in speech),
        "reference_units": units,
        "edits": edits,
        "pooled_error_rate": edits / units if units else None,
    }
    for axis in RANKS:
        labels = [outcome_labels(r).get(axis) for r in speech]
        if speech and None not in labels:
            result[axis] = dict(Counter(labels))
    return result


def paired(pairs, score):
    baseline = compact([b for b, _ in pairs], score)
    candidate = compact([c for _, c in pairs], score)
    fewer, more = [], []
    for base, other in pairs:
        delta = row_score(other, score)[1] - row_score(base, score)[1]
        if delta:
            (fewer if delta < 0 else more).append(other["id"])
    rates = baseline["pooled_error_rate"], candidate["pooled_error_rate"]
    result = {
        "pairs": len(pairs),
        "baseline": baseline,
        "candidate": candidate,
        "error_rate_delta": None if None in rates else rates[1] - rates[0],
        "literal": {
            "candidate_fewer_edits": len(fewer),
            "candidate_more_edits": len(more),
            "equal_edits": len(pairs) - len(fewer) - len(more),
            "fewer_edit_ids": fewer,
            "more_edit_ids": more,
        },
    }
    for axis, ranks in RANKS.items():
        if axis not in baseline or axis not in candidate:
            continue
        transitions, gains, losses = Counter(), [], []
        unresolved = 0
        for base, other in pairs:
            before, after = outcome_labels(base)[axis], outcome_labels(other)[axis]
            transitions[f"{before}->{after}"] += 1
            if before not in ranks or after not in ranks:
                unresolved += 1
            elif ranks[after] != ranks[before]:
                (gains if ranks[after] < ranks[before] else losses).append(other["id"])
        result[axis] = {
            "transitions": dict(transitions),
            "gains": len(gains),
            "losses": len(losses),
            "unchanged": len(pairs) - len(gains) - len(losses) - unresolved,
            "unresolved": unresolved,
            "gain_ids": gains,
            "loss_ids": losses,
        }
    return result


def clean_scopes(clean):
    scopes = {}
    for row in clean:
        if row.get("cohort"):
            scopes.setdefault(row["cohort"], []).append(row)
    scopes[f"combined-{len(clean)}"] = clean
    return scopes


def cohorts(clean, stats, score):
    def breakdown(rows, field):
        groups = {}
        for row in rows:
            if row.get(field) is not None:
                groups.setdefault(str(row[field]), []).append(row)
        return {name: compact(groups[name], score) for name in sorted(groups)}

    return {
        name: {
            "overall": stats(scope),
            "duration": {
                b: compact([r for r in scope if bucket(r["duration_s"]) == b], score)
                for b in BUCKETS
            },
            "speaker": breakdown(scope, "speaker_id"),
            "dyad": breakdown(scope, "dyad_id"),
        }
        for name, scope in clean_scopes(clean).items()
    }


def cold_start(meta):
    first = next((r for r in meta.get("first_and_warmups", []) if r["phase"] == "first"), None)
    initialize = meta.get("initialize_ms")
    first_ms = first["elapsed_ms"] if first and first["status"] == "ok" else None
    return {
        "initialize_ms": initialize,
        "first_decode_ms": first_ms,
        "first_decode_status": first["status"] if first else None,
        "initialize_plus_first_decode_ms": (
            initialize + first_ms if initialize is not None and first_ms is not None else None
        ),
    }


def ram(meta):
    before = (meta.get("resource_phases") or {}).get("before_load") or {}
    load = (meta.get("resource_phases") or {}).get("load_and_native_warmup") or {}
    final = meta.get("resources_before_close") or {}
    baseline, peak = before.get("current_tree_rss_bytes"), final.get("sampled_peak_tree_rss_bytes")
    return {
        "before_load_tree_rss_bytes": baseline,
        "load_phase_peak_tree_rss_bytes": load.get("phase_sampled_peak_tree_rss_bytes"),
        "sampled_peak_tree_rss_bytes": peak,
        "peak_minus_before_load_bytes": (
            peak - baseline if peak is not None and baseline is not None else None
        ),
        "sum_process_peak_working_set_bytes": final.get("sum_process_peak_working_set_bytes"),
        "observed_processes": final.get("observed_processes"),
    }


def paired_input_evidence(row):
    audio, reference = row.get("sha256"), row.get("reference")
    if (
        not isinstance(audio, str)
        or len(audio) != 64
        or any(c not in "0123456789abcdef" for c in audio)
        or not isinstance(reference, str)
        or (
            "reference_sha256" in row
            and not (
                row["variant"] == "control" and reference == "" and row["reference_sha256"] is None
            )
            and row["reference_sha256"] != digest(reference.encode())
        )
    ):
        raise ValueError(f"Missing or invalid audio/reference evidence for {row['id']}")
    return (
        audio,
        reference,
        row["language"],
        row["variant"],
        row["duration_s"],
        row.get("cohort"),
        row.get("noise_pair_id"),
    )


def paired_rows(cell_rows, baseline, candidate):
    if baseline not in cell_rows or candidate not in cell_rows or baseline == candidate:
        raise ValueError(f"Paired comparison needs two present cells: {baseline}, {candidate}")
    (base_rows, score), (other_rows, _) = cell_rows[baseline], cell_rows[candidate]
    base = {r["id"]: r for r in base_rows}
    other = {r["id"]: r for r in other_rows}
    if base.keys() != other.keys():
        raise ValueError(f"Paired cells need identical inputs: {baseline}, {candidate}")
    for identity, row in base.items():
        if paired_input_evidence(row) != paired_input_evidence(other[identity]):
            raise ValueError(
                f"Paired cells need identical audio/reference evidence: "
                f"{baseline}, {candidate}/{identity}"
            )
    return base_rows, base, other, score


def compare(cells, cell_rows, baseline, candidate):
    base_rows, base, other, score = paired_rows(cell_rows, baseline, candidate)
    clean = [r for r in base_rows if r["variant"] == "clean"]
    scopes = {
        name: paired([(r, other[r["id"]]) for r in rows], score)
        for name, rows in clean_scopes(clean).items()
    }
    for variant in NOISE:
        rows = [r for r in base_rows if r["variant"] == variant]
        if rows:
            scopes[variant] = paired([(r, other[r["id"]]) for r in rows], score)
    warm = [
        (b, other[b["id"]])
        for b in base_rows
        if b["status"] == other[b["id"]]["status"] == "ok"
        and b["_timing_basis"] in WARM
        and other[b["id"]]["_timing_basis"] in WARM
    ]
    runs = cells[baseline]["run"], cells[candidate]["run"]
    peaks = [run["ram"]["sampled_peak_tree_rss_bytes"] for run in runs]
    return {
        "baseline": baseline,
        "candidate": candidate,
        "scopes": scopes,
        "non_speech_false_outputs": {
            "baseline": cells[baseline]["non_speech"]["control_false_outputs"],
            "candidate": cells[candidate]["non_speech"]["control_false_outputs"],
        },
        "timing": {
            "paired_warm_rows": len(warm),
            "baseline_pcm_to_text_ms": percentiles([b["elapsed_ms"] for b, _ in warm]),
            "candidate_pcm_to_text_ms": percentiles([c["elapsed_ms"] for _, c in warm]),
            "difference_ms": percentiles([c["elapsed_ms"] - b["elapsed_ms"] for b, c in warm]),
            "ratio": percentiles(
                [c["elapsed_ms"] / b["elapsed_ms"] for b, c in warm if b["elapsed_ms"] > 0]
            ),
            "baseline_rtf": percentiles(
                [b["elapsed_ms"] / (1000 * b["duration_s"]) for b, _ in warm]
            ),
            "candidate_rtf": percentiles(
                [c["elapsed_ms"] / (1000 * c["duration_s"]) for _, c in warm]
            ),
        },
        "cold_start": {"baseline": runs[0]["cold_start"], "candidate": runs[1]["cold_start"]},
        "ram": {
            "baseline": runs[0]["ram"],
            "candidate": runs[1]["ram"],
            "sampled_peak_tree_rss_delta_bytes": None if None in peaks else peaks[1] - peaks[0],
        },
    }


def cross_profile(cell_rows, order):
    rows = {cell: {r["id"]: r for r in cell_rows[cell][0]} for cell in order}
    ids = rows[order[0]].keys()
    if any(rows[cell].keys() != ids for cell in order):
        return None
    clean = [r for r in cell_rows[order[0]][0] if r["variant"] == "clean"]
    return {
        "cells": list(order),
        "scopes": {
            name: {
                axis: dict(
                    Counter(
                        "|".join(outcome_labels(rows[cell][r["id"]])[axis] for cell in order)
                        for r in scope
                    )
                )
                for axis in judge.AXES
            }
            for name, scope in clean_scopes(clean).items()
        },
    }


QUALITY = {
    "meaning": (
        "_meaning",
        "meaning_observations",
        lambda speech: {"meaning": meaning_counts(speech)},
    ),
    "axes": (
        "_axes",
        "observations",
        lambda speech: {axis: axis_counts(speech, axis) for axis in judge.AXES},
    ),
}
LITERAL_ONLY = {
    "kind": "literal_only",
    "complete_quality_evaluation": False,
    "note": "Literal WER/CER, delivery, timing and resources only. No meaning or punctuation judgments were obtained or imported; this is not a complete quality evaluation.",
}


def summarize(results: Path, *, primary=None, quality=None, comparisons=(), order=None):
    cells, cell_rows = {}, {}
    review = QUALITY.get(quality)
    for cell, meta_path, rows, meta in primary_cells(results) if primary is None else primary:
        language = rows[0]["language"]
        classify_timings(rows, meta)
        score = cache(partial(accuracy, language=language))
        stats = partial(aggregate, score=score, quality=review and review[2])
        by_id = {r["id"]: r for r in rows}
        noisy = {variant: [r for r in rows if r["variant"] == variant] for variant in NOISE}
        if any(r["noise_pair_id"] not in by_id for variant in NOISE for r in noisy[variant]):
            raise ValueError(f"Noisy rows without their clean parent: {cell}")
        parents = {r["noise_pair_id"] for variant in NOISE for r in noisy[variant]}
        groups = {
            variant: stats([r for r in rows if r["variant"] == variant])
            for variant in ("clean", *NOISE, "control")
        }
        groups["paired-clean"] = stats([r for r in rows if r["id"] in parents])
        durations = {
            variant: {
                b: stats(
                    [r for r in rows if r["variant"] == variant and bucket(r["duration_s"]) == b]
                )
                for b in BUCKETS
            }
            for variant in ("clean", *NOISE)
        }
        cell_rows[cell] = rows, score
        control = groups["control"]
        cells[cell] = {
            "language": language,
            "metric": METRICS[language],
            "overall": stats(rows),
            **(
                {review[1]: {r["id"]: r[review[0]] for r in rows if review[0] in r}}
                if review
                else {}
            ),
            "groups": groups,
            "duration_groups": durations,
            "cohorts": cohorts([r for r in rows if r["variant"] == "clean"], stats, score),
            "noise_pairs": {
                variant: paired([(by_id[r["noise_pair_id"]], r) for r in noisy[variant]], score)
                for variant in NOISE
                if noisy[variant]
            },
            "non_speech": {
                key: control[key]
                for key in (
                    "control_rows",
                    "control_false_outputs",
                    "control_output_text_counts",
                    "raw_control_observations",
                    "raw_control_nonempty",
                )
            },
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
                "cold_start": cold_start(meta),
                "model_bytes": sum(row["bytes"] for row in meta["verified_artifacts"]),
                "ram_available_bytes_before_load": meta["host"]["ram_available_bytes"],
                "ram": ram(meta),
                "resources": meta.get("resources_before_close"),
            },
        }
    replays = {
        p.stem.removesuffix("-replay-summary"): json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(results.glob("*-replay-summary.json"))
    }
    summary = {
        "evaluation": LITERAL_ONLY
        if review is None
        else {
            "kind": "external_meaning_ratings",
            "complete_quality_evaluation": False,
            "note": "Imported external meaning ratings (protocol v1/v2); no punctuation axis.",
        },
        "normalization": "NFKC + casefold; retain Unicode L/N/M. EN punctuation becomes word separators (WER); KO/JA/ZH punctuation and whitespace are removed (Unicode character CER). No numeral, script, spelling or semantic-equivalence rewrite. Primary uses app-returned text; raw rates require a raw observation for every successful speech row.",
        "percentiles": "Linear interpolation at (n-1)*q. Successful resident calls only for speed; reloaded/unknown excluded. Legacy uninterrupted is inferred, not observed: recorded resident mode and successful first/warmups, with no preceding failure. All speech counts for accuracy, independent of timing eligibility or later cleanup failure.",
        "paired_rules": "Paired scopes match the same input ids. Literal gains/losses compare per-row edit counts. Axis gains/losses compare resolved labels only (meaning: preserved < changed; punctuation: acceptable < readability_issue < intent_changed); any other outcome on either side is unresolved. Noise pairs compare each noisy row with its own clean parent.",
        "cells": cells,
        "paired_comparisons": [compare(cells, cell_rows, *pair) for pair in comparisons],
        "replays": replays,
    }
    if review is not None and order:
        summary["cross_profile"] = cross_profile(cell_rows, order)
    return summary


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_lines(data):
    return [json.loads(line) for line in data.split(b"\n") if line.strip()]


def indexed(rows, key):
    result = {}
    for row in rows:
        identity = row[key]
        if identity in result:
            raise ValueError(f"Duplicate {key}: {identity}")
        result[identity] = row
    return result


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def subset_models(protocol, config):
    cells = protocol["expected_cells"]
    if (
        not isinstance(cells, list)
        or not cells
        or not all(isinstance(cell, str) for cell in cells)
        or len(set(cells)) != len(cells)
    ):
        raise ValueError("Expected a nonempty list of distinct primary cells")
    models = json.loads(config)["models"]
    languages = set()
    for cell in cells:
        language, _, alias = cell.partition("-")
        model = models.get(alias)
        if (
            language not in METRICS
            or not nonblank(alias)
            or not isinstance(model, dict)
            or not isinstance(model.get("languages"), list)
            or language not in model["languages"]
            or not model.get("files")
        ):
            raise ValueError(f"Unsupported frozen model/language for primary cell: {cell}")
        languages.add(language)
    if languages != protocol["manifests"].keys():
        raise ValueError("Expected exactly one manifest per represented language")
    return models


def frozen_files(protocol_path):
    raw = protocol_path.read_bytes()
    protocol = json.loads(raw)
    version = protocol["schema_version"]
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("Unsupported meaning protocol version")
    expected = protocol["expected_cells"]
    if version == 1 and (
        len(expected) != len(set(expected))
        or Counter(cell.partition("-")[0] for cell in expected) != dict.fromkeys(METRICS, 6)
        or set(protocol["manifests"]) != METRICS.keys()
    ):
        raise ValueError("Expected four manifests and six distinct primary cells per language")
    reviewer = judge.load_judge(protocol, protocol_path.parent) if version == 3 else None
    if version < 3 and (
        set(protocol["evaluators"]) != {"A", "B"}
        or not all(
            nonblank(plan["provider"])
            and nonblank(plan["model"])
            and isinstance(plan["settings"], dict)
            for plan in protocol["evaluators"].values()
        )
    ):
        raise ValueError("Expected planned evaluator identity and settings for slots A and B")

    def verified(artifact):
        path = protocol_path.parent / artifact["path"]
        data = path.read_bytes()
        if digest(data) != artifact["sha256"]:
            raise ValueError(f"Frozen file hash mismatch: {path}")
        return data

    config = verified(protocol["execution"]["model_config"])
    models = subset_models(protocol, config) if version >= 2 else None
    if version < 3:
        verified(protocol["rubric"])
        verified(protocol["judge_prompt"])
    else:
        for pair in protocol.get("paired_comparisons", []):
            if (
                not isinstance(pair, dict)
                or set(pair) != {"baseline", "candidate"}
                or pair["baseline"] == pair["candidate"]
                or not {pair["baseline"], pair["candidate"]} <= set(expected)
            ):
                raise ValueError(f"Invalid paired comparison: {pair}")
    manifests = {
        language: indexed(json_lines(verified(artifact)), "id")
        for language, artifact in protocol["manifests"].items()
    }
    cards = {}
    for card in json_lines(verified(protocol["cards"])):
        key = card["language"], card["clean_id"]
        if key in cards:
            raise ValueError(f"Duplicate meaning card: {key}")
        if card["meaning_status"] not in ("clear", "uncertain") or not nonblank(
            card["meaning_note"]
        ):
            raise ValueError(f"Invalid meaning card: {key}")
        if version == 3:
            judge.annotations(card)
        cards[key] = card
    parents = set()
    for language, manifest in manifests.items():
        for row in manifest.values():
            variant = row["variant"]
            if row["language"] != language or variant not in (
                "clean",
                "noise15",
                "noise5",
                "control",
            ):
                raise ValueError(f"Invalid manifest row: {row['id']}")
            if variant == "control":
                continue
            parent = row["id"] if variant == "clean" else row["noise_pair_id"]
            key = language, parent
            if (
                parent not in manifest
                or manifest[parent]["variant"] != "clean"
                or not nonblank(row["reference"])
                or row["reference"] != manifest[parent]["reference"]
                or key not in cards
                or cards[key]["reference_sha256"] != digest(row["reference"].encode())
            ):
                raise ValueError(f"Frozen parent/reference/card mismatch: {row['id']}")
            if version == 3 and (
                not nonblank(row.get("cohort"))
                or row["cohort"] != manifest[parent].get("cohort")
                or row["cohort"] != cards[key].get("cohort")
            ):
                raise ValueError(f"Frozen cohort mismatch: {row['id']}")
            parents.add(key)
    if cards.keys() != parents:
        raise ValueError("Unexpected meaning cards without clean sources")
    return protocol, digest(raw), manifests, cards, models, reviewer


def bind_observation(row, cards, items, protocol_hash):
    language, text = row["language"], row["text"]
    parent = row["id"] if row["variant"] == "clean" else row["noise_pair_id"]
    card = cards[language, parent]
    binding = {"status": row["status"]}
    if row["status"] != "ok" or not text.strip():
        return {**binding, "basis": "delivery", "label": "no_transcript", "language_match": None}
    if card["meaning_status"] == "uncertain":
        return {
            **binding,
            "basis": "reference_uncertain",
            "label": "unjudgeable",
            "language_match": None,
        }
    if text == row["reference"]:
        return {**binding, "basis": "exact", "label": "preserved", "language_match": "same"}
    key = language, parent, text
    if key not in items:
        blind_id = digest(json.dumps([protocol_hash, *key], ensure_ascii=False).encode())
        items[key] = {
            "blind_id": blind_id,
            "language": language,
            "reference": row["reference"],
            "meaning_note": card["meaning_note"],
            "hypothesis": text,
        }
    return {**binding, "basis": "judged", "blind_id": items[key]["blind_id"]}


def bind_axes(row, cards, items):
    language, text = row["language"], row["text"]
    parent = row["id"] if row["variant"] == "clean" else row["noise_pair_id"]
    card = cards[language, parent]
    binding = {"status": row["status"], "blind_id": None}
    if row["status"] != "ok" or not text.strip():
        return {
            **binding,
            **{a: {"label": "no_transcript", "basis": "delivery"} for a in judge.AXES},
        }
    gated = {
        axis: {"label": "unjudgeable", "basis": basis}
        for axis in judge.AXES
        if (basis := judge.gate(card, axis))
    }
    if len(gated) == len(judge.AXES):
        return {**binding, **gated}
    item = judge.blind_item(language, row["reference"], card, text)
    items.setdefault(item["blind_id"], item)
    return {**binding, "blind_id": item["blind_id"], **gated}


def resolve_axes(decision, found):
    result = dict(decision)
    if decision["blind_id"] is None:
        return result
    entries = [found[decision["blind_id"]][slot] for slot in judge.SLOTS]
    complete = all(entry and entry["status"] == "ok" for entry in entries)
    for axis in judge.AXES:
        ratings = (
            dict(zip(judge.SLOTS, (e["judgment"][axis] for e in entries), strict=True))
            if complete
            else None
        )
        if axis in decision:
            result[axis] = {**decision[axis], **({"ratings": ratings} if ratings else {})}
            continue
        failures = [e["failure_class"] for e in entries if e and e["status"] == "judge_failure"]
        if failures:
            result[axis] = {
                "label": "judge_failure",
                "basis": "judge_failure",
                "failures": failures,
            }
        elif not complete:
            result[axis] = {"label": "pending", "basis": "pending"}
        else:
            a, b = ratings["A"], ratings["B"]
            agree = a["label"] == b["label"]
            result[axis] = {
                "label": a["label"] if agree else "unjudgeable",
                "basis": "agreed" if agree else "disagreement",
                "disagreement": not agree,
                "ratings": ratings,
            }
    return result


def load_ratings(directory, protocol, pack_hash, ids):
    ratings, evidence = {}, {}
    for slot, plan in protocol["evaluators"].items():
        prefix = directory / f"ratings-{slot}"
        header_bytes = prefix.with_suffix(".header.json").read_bytes()
        header = json.loads(header_bytes)
        expected = {
            "slot": slot,
            "pack_sha256": pack_hash,
            "prompt_sha256": protocol["judge_prompt"]["sha256"],
            "requested_provider": plan["provider"],
            "requested_model": plan["model"],
            "settings": plan["settings"],
        }
        if (
            any(header.get(k) != v for k, v in expected.items())
            or not nonblank(header.get("run_id"))
            or any(
                header[k] is not None and not nonblank(header[k])
                for k in ("actual_provider", "actual_model", "actual_revision")
            )
        ):
            raise ValueError(f"Invalid evaluator provenance for slot {slot}")
        data = prefix.with_suffix(".jsonl").read_bytes()
        by_id = indexed(json_lines(data), "blind_id")
        if by_id.keys() != ids:
            raise ValueError(f"Missing or unexpected blind IDs for slot {slot}")
        for rating in by_id.values():
            if (
                rating["label"] not in MEANING_LABELS
                or rating["language_match"] not in LANGUAGE_FLAGS
                or not nonblank(rating["reason"])
            ):
                raise ValueError(f"Invalid rating for {slot}: {rating['blind_id']}")
        ratings[slot] = by_id
        evidence[slot] = {
            "header": header,
            "header_sha256": digest(header_bytes),
            "ratings_sha256": digest(data),
        }
    if evidence["A"]["header"]["run_id"] == evidence["B"]["header"]["run_id"]:
        raise ValueError("Evaluator slots require independent run identities")
    return ratings, evidence


def meaning_counts(speech):
    labels = Counter(r["_meaning"]["label"] for r in speech)
    flags = Counter(r["_meaning"]["language_match"] for r in speech)
    return {
        **{label: labels[label] for label in (*MEANING_LABELS, "no_transcript")},
        "N": len(speech),
        "preserved_fraction": labels["preserved"] / len(speech) if speech else None,
        "disagreement": sum(r["_meaning"].get("disagreement", False) for r in speech),
        "language_match": {
            **{flag: flags[flag] for flag in LANGUAGE_FLAGS},
            "not_assessed": flags[None],
        },
        "language_disagreement": sum(
            r["_meaning"].get("language_disagreement", False) for r in speech
        ),
    }


def axis_counts(speech, axis):
    outcomes = [r["_axes"][axis] for r in speech]
    labels = Counter(o["label"] for o in outcomes)
    rated = [o for o in outcomes if o["basis"] in ("agreed", "disagreement")]
    both, either = Counter(), Counter()
    for outcome in rated:
        a, b = (set(outcome["ratings"][slot]["error_categories"]) for slot in judge.SLOTS)
        both.update(a & b)
        either.update(a | b)
    n = len(outcomes)
    return {
        **{
            label: labels[label]
            for label in (*judge.AXES[axis], "no_transcript", "judge_failure", "pending")
        },
        "N": n,
        "fraction_of_N": {label: count / n for label, count in labels.items()} if n else None,
        "judge_required": sum(
            o["basis"] in ("agreed", "disagreement", "judge_failure", "pending") for o in outcomes
        ),
        "judge_complete": len(rated),
        "disagreement": sum(o["basis"] == "disagreement" for o in outcomes),
        "unjudgeable_basis": dict(
            Counter(o["basis"] for o in outcomes if o["label"] == "unjudgeable")
        ),
        "judge_failure_classes": dict(
            Counter(f for o in outcomes if o["basis"] == "judge_failure" for f in o["failures"])
        ),
        "error_categories": {"cited_by_both": dict(both), "cited_by_either": dict(either)},
    }


def worker_fingerprint(cell, config, meta, rows):
    adapter = config.get("adapter")
    if cell in STUDY_WORKER_ADAPTERS and adapter != STUDY_WORKER_ADAPTERS[cell]:
        raise ValueError(f"Incorrect worker adapter for primary cell: {cell}")
    if adapter not in runtime_contract.WORKER_ADAPTERS:
        return None

    def verified(evidence, label):
        try:
            return runtime_contract.validate_runtime_evidence(config, evidence)
        except ValueError as error:
            raise ValueError(f"Invalid runtime evidence for {cell}/{label}: {error}") from error

    fingerprint = verified(meta.get("validated_runtime"), "initialize")
    generation = 1
    for observations in (meta.get("first_and_warmups", []), rows):
        for row in observations:
            label = f"{row['phase']}/{row['id']}"
            before = row.get("activation_generation_before")
            after = row.get("activation_generation_after")
            if (
                type(before) is not int
                or type(after) is not int
                or before != generation
                or after not in (generation, generation + 1)
            ):
                raise ValueError(f"Broken runtime generation chain for {cell}/{label}")
            if after != generation:
                reload_fingerprint = verified(row.get("reload_validated_runtime"), label)
                if reload_fingerprint != fingerprint:
                    raise ValueError(f"Runtime fingerprint changed on reload for {cell}/{label}")
                generation = after
            elif "reload_validated_runtime" in row:
                raise ValueError(f"Unexpected reload runtime evidence for {cell}/{label}")
    return fingerprint


def meaning_review(results, protocol_path, directory, *, export, judge_cache=None, comparisons=()):
    protocol, protocol_hash, manifests, cards, models, reviewer = frozen_files(protocol_path)
    axes = reviewer is not None
    if axes and not export and judge_cache is None:
        raise ValueError("Protocol version 3 import requires a judge cache directory")
    if not axes and judge_cache is not None:
        raise ValueError("A judge cache applies only to protocol version 3")
    expected = set(protocol["expected_cells"])
    model_config_hash = protocol["execution"]["model_config"]["sha256"]
    files, bindings, items = {}, {}, {}
    primary = []
    runtimes = {}
    for cell, meta_path, rows, meta in primary_cells(results, files):
        language, _, model = cell.partition("-")
        if cell not in expected:
            raise ValueError(f"Unexpected primary cell: {cell}")
        if meta.get("model_config_sha256") != model_config_hash:
            raise ValueError(f"Missing or mismatched frozen model configuration: {cell}")
        if models is not None:
            frozen_model = models[model]
            if (
                meta.get("model") != frozen_model
                or meta["settings"].get("language") != language
                or meta.get("verified_artifacts")
                != [
                    {"file": f["path"], "bytes": f["bytes"], "sha256": f["sha256"]}
                    for f in frozen_model["files"]
                ]
            ):
                raise ValueError(f"Frozen primary model/language evidence mismatch: {cell}")
        manifest = manifests[language]
        if (
            meta["mode"] != "primary"
            or meta["cell"] != cell
            or meta["inputs_sha256"] != protocol["manifests"][language]["sha256"]
            or {r["id"] for r in rows} != manifest.keys()
        ):
            raise ValueError(f"Frozen primary cell/manifest mismatch: {cell}")
        if axes and (fingerprint := worker_fingerprint(cell, models[model], meta, rows)):
            runtimes[cell] = fingerprint
        decisions = bindings[cell] = {}
        for row in rows:
            source = manifest[row["id"]]
            if (
                row["model"] != model
                or row["phase"] != "primary"
                or any(k not in row or row[k] != v for k, v in source.items())
            ):
                raise ValueError(f"Primary source mismatch: {cell}/{row['id']}")
            if row["variant"] != "control":
                decisions[row["id"]] = (
                    bind_axes(row, cards, items)
                    if axes
                    else bind_observation(row, cards, items, protocol_hash)
                )
        if not export:
            primary.append((cell, meta_path, rows, meta))
    if bindings.keys() != expected:
        raise ValueError(f"Missing primary cells: {sorted(expected - bindings.keys())}")
    if (
        all(cell in runtimes for cell in KANARIA_CELLS)
        and len({runtimes[c] for c in KANARIA_CELLS}) != 1
    ):
        raise ValueError("Kanaria greedy and beam4 require identical worker/runtime fingerprints")
    pack = b"".join(
        (json.dumps(item, ensure_ascii=False) + "\n").encode()
        for item in sorted(items.values(), key=lambda x: x["blind_id"])
    )
    pack_hash = digest(pack)
    index = {
        "protocol_sha256": protocol_hash,
        "model_config_sha256": model_config_hash,
        "manifest_sha256": {lang: spec["sha256"] for lang, spec in protocol["manifests"].items()},
        "cards_sha256": protocol["cards"]["sha256"],
        "pack_sha256": pack_hash,
        "primary_sha256": files,
        "observations": bindings,
    }
    pack_path, index_path = directory / "blind.jsonl", directory / "bindings.json"
    if export:
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise ValueError(f"Blind export requires an empty directory: {directory}")
        pack_path.write_bytes(pack)
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        if axes:
            header = {
                "protocol_sha256": protocol_hash,
                "blind_format": judge.BLIND_FORMAT,
                "pack_sha256": pack_hash,
                "items": len(items),
            }
            (directory / "pack.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
        return
    index_bytes = index_path.read_bytes()
    if pack_path.read_bytes() != pack or json.loads(index_bytes) != index:
        raise ValueError("Stale blind pack or private bindings: re-export before judging")
    if axes:
        judge.read_pack(directory, protocol_hash)
        found = judge.judgments(judge_cache, reviewer, list(items.values()))
        for cell, _, rows, _ in primary:
            for row in rows:
                if row["variant"] != "control":
                    row["_axes"] = resolve_axes(bindings[cell][row["id"]], found)
        pairs = [(p["baseline"], p["candidate"]) for p in protocol.get("paired_comparisons", [])]
        summary = summarize(
            results,
            primary=primary,
            quality="axes",
            comparisons=[*pairs, *comparisons],
            order=protocol["expected_cells"],
        )
        calls = judge.call_summary(judge_cache, found, protocol_hash, pack_hash)
        summary["evaluation"] = {
            "kind": "meaning_punctuation",
            **judge.evaluation_state(calls["pending"], sum(calls["judge_failures"].values())),
        }
        summary["quality_review"] = {
            "label": "AI text-judge proxy: two repeated stateless judgments (A/B) by one model against frozen references and source-only cards; not human listening",
            "schema_version": 3,
            "protocol_sha256": protocol_hash,
            "bindings_sha256": digest(index_bytes),
            "pack_sha256": pack_hash,
            "items": len(items),
            "judge": {**reviewer.settings, "hashes": reviewer.hashes},
            "runtime_fingerprints": runtimes,
            "gating": GATING_RULE,
            "calls": calls,
        }
        return summary
    ratings, evidence = load_ratings(
        directory, protocol, pack_hash, {v["blind_id"] for v in items.values()}
    )
    for cell, _, rows, _ in primary:
        for row in rows:
            if row["variant"] == "control":
                continue
            decision = row["_meaning"] = bindings[cell][row["id"]]
            if decision["basis"] == "judged":
                a, b = (ratings[slot][decision["blind_id"]] for slot in ("A", "B"))
                agree = a["label"] == b["label"]
                language_agree = a["language_match"] == b["language_match"]
                decision.update(
                    label=a["label"] if agree else "unjudgeable",
                    language_match=a["language_match"] if language_agree else "uncertain",
                    disagreement=not agree,
                    language_disagreement=not language_agree,
                    ratings={"A": a, "B": b},
                )
    summary = summarize(results, primary=primary, quality="meaning", comparisons=comparisons)
    summary["meaning_review"] = {
        "label": "AI semantic proxy",
        "protocol_sha256": protocol_hash,
        "bindings_sha256": digest(index_bytes),
        "pack_sha256": pack_hash,
        "evaluators": evidence,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--meaning-protocol", type=Path)
    parser.add_argument("--judge-cache", type=Path)
    parser.add_argument(
        "--compare",
        nargs=2,
        action="append",
        default=[],
        metavar=("BASELINE_CELL", "CANDIDATE_CELL"),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-blind", type=Path)
    mode.add_argument("--import-review", type=Path)
    args = parser.parse_args()
    directory = args.export_blind or args.import_review
    if bool(directory) != bool(args.meaning_protocol) or (args.export_blind and args.output):
        parser.error(
            "--meaning-protocol requires --export-blind DIR or --import-review DIR; --output is for summaries"
        )
    if args.judge_cache and not args.import_review:
        parser.error("--judge-cache is used with --import-review and a version 3 protocol")
    comparisons = [tuple(pair) for pair in args.compare]
    if directory:
        summary = meaning_review(
            args.results,
            args.meaning_protocol,
            directory,
            export=bool(args.export_blind),
            judge_cache=args.judge_cache,
            comparisons=comparisons,
        )
        if args.export_blind:
            print((directory / "blind.jsonl").as_posix())
            return
    else:
        summary = summarize(args.results, comparisons=comparisons)
    output = args.output or args.results / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.as_posix())


if __name__ == "__main__":
    main()
