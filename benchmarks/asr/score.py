from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter
from functools import cache, partial
from pathlib import Path

METRICS = {"en": "WER", "ko": "CER", "ja": "CER", "zh": "CER"}
MEANING_LABELS = ("preserved", "changed", "unjudgeable")
LANGUAGE_FLAGS = ("same", "different", "uncertain")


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


def aggregate(rows, score, *, meaning=False):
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
        **({"meaning": meaning_counts(speech)} if meaning else {}),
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


def summarize(results: Path, *, primary=None, meaning=False):
    cells = {}
    for cell, meta_path, rows, meta in primary_cells(results) if primary is None else primary:
        language = rows[0]["language"]
        classify_timings(rows, meta)
        stats = partial(
            aggregate, score=cache(partial(accuracy, language=language)), meaning=meaning
        )
        parents = {r["noise_pair_id"] for r in rows if r["variant"] in ("noise15", "noise5")}
        groups = {
            variant: stats([r for r in rows if r["variant"] == variant])
            for variant in ("clean", "noise15", "noise5", "control")
        }
        groups["paired-clean"] = stats([r for r in rows if r["id"] in parents])
        durations = {
            variant: {
                b: stats(
                    [r for r in rows if r["variant"] == variant and bucket(r["duration_s"]) == b]
                )
                for b in ("0.5-2s", ">2-5s", ">5-15s")
            }
            for variant in ("clean", "noise15", "noise5")
        }
        cells[cell] = {
            "language": language,
            "metric": METRICS[language],
            "overall": stats(rows),
            **(
                {"meaning_observations": {r["id"]: r["_meaning"] for r in rows if "_meaning" in r}}
                if meaning
                else {}
            ),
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
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported meaning protocol version")
    expected = protocol["expected_cells"]
    if version == 1 and (
        len(expected) != len(set(expected))
        or Counter(cell.partition("-")[0] for cell in expected) != dict.fromkeys(METRICS, 6)
        or set(protocol["manifests"]) != METRICS.keys()
    ):
        raise ValueError("Expected four manifests and six distinct primary cells per language")
    if set(protocol["evaluators"]) != {"A", "B"} or not all(
        nonblank(plan["provider"])
        and nonblank(plan["model"])
        and isinstance(plan["settings"], dict)
        for plan in protocol["evaluators"].values()
    ):
        raise ValueError("Expected planned evaluator identity and settings for slots A and B")

    def verified(artifact):
        path = protocol_path.parent / artifact["path"]
        data = path.read_bytes()
        if digest(data) != artifact["sha256"]:
            raise ValueError(f"Frozen file hash mismatch: {path}")
        return data

    config = verified(protocol["execution"]["model_config"])
    models = subset_models(protocol, config) if version == 2 else None
    verified(protocol["rubric"])
    verified(protocol["judge_prompt"])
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
            parents.add(key)
    if cards.keys() != parents:
        raise ValueError("Unexpected meaning cards without clean sources")
    return protocol, digest(raw), manifests, cards, models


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


def meaning_review(results, protocol_path, directory, *, export):
    protocol, protocol_hash, manifests, cards, models = frozen_files(protocol_path)
    expected = set(protocol["expected_cells"])
    model_config_hash = protocol["execution"]["model_config"]["sha256"]
    files, bindings, items = {}, {}, {}
    primary = []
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
                decisions[row["id"]] = bind_observation(row, cards, items, protocol_hash)
        if not export:
            primary.append((cell, meta_path, rows, meta))
    if bindings.keys() != expected:
        raise ValueError(f"Missing primary cells: {sorted(expected - bindings.keys())}")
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
        return
    index_bytes = index_path.read_bytes()
    if pack_path.read_bytes() != pack or json.loads(index_bytes) != index:
        raise ValueError("Stale blind pack or private bindings: re-export before judging")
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
    summary = summarize(results, primary=primary, meaning=True)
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-blind", type=Path)
    mode.add_argument("--import-review", type=Path)
    args = parser.parse_args()
    directory = args.export_blind or args.import_review
    if bool(directory) != bool(args.meaning_protocol) or (args.export_blind and args.output):
        parser.error(
            "--meaning-protocol requires --export-blind DIR or --import-review DIR; --output is for summaries"
        )
    if directory:
        summary = meaning_review(
            args.results, args.meaning_protocol, directory, export=bool(args.export_blind)
        )
        if args.export_blind:
            print((directory / "blind.jsonl").as_posix())
            return
    else:
        summary = summarize(args.results)
    output = args.output or args.results / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.as_posix())


if __name__ == "__main__":
    main()
