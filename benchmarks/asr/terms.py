"""Maintained Japanese term-recognition, hint-suite and side-effect tooling.

The fixture and reading-aware hints are committed text inputs. TTS audio is
generated locally from the pinned recipe; raw audio, model outputs and judge
responses stay outside the repository with the round.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import sys
import wave
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parent
DEFAULT_FIXTURE = BENCHMARK / "inputs" / "term-suite-ja.jsonl"
DEFAULT_HINTS = BENCHMARK / "inputs" / "hints-ja-reading.json"
DEFAULT_RECIPE = BENCHMARK / "inputs" / "term-tts-ja.json"
CATEGORIES = ("avatar", "user", "vrchat", "gear")


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def json_lines(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json_lines(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def load_fixture(path=DEFAULT_FIXTURE):
    rows = json_lines(path)
    if len(rows) != 80 or len({row.get("id") for row in rows}) != 80:
        raise ValueError("Term fixture requires 80 distinct rows")
    for row in rows:
        if (
            set(row) != {"id", "category", "reference", "reading", "target", "accepted"}
            or row["category"] not in CATEGORIES
            or not nonblank(row["reference"])
            or not nonblank(row["reading"])
            or not nonblank(row["target"])
            or not isinstance(row["accepted"], list)
            or not row["accepted"]
            or not all(nonblank(item) for item in row["accepted"])
            or row["target"] not in row["reference"]
        ):
            raise ValueError(f"Invalid term fixture row: {row.get('id')!r}")
    return rows


def load_hints(path=DEFAULT_HINTS):
    hints = json.loads(Path(path).read_bytes())
    if not isinstance(hints, list) or len(hints) != 41:
        raise ValueError("Reading-aware hint list requires 41 entries")
    result = {}
    for entry in hints:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"surface", "readings"}
            or not nonblank(entry["surface"])
            or not isinstance(entry["readings"], list)
            or not entry["readings"]
            or not all(nonblank(reading) for reading in entry["readings"])
            or entry["surface"] in result
        ):
            raise ValueError(f"Invalid hint entry: {entry!r}")
        result[entry["surface"]] = list(entry["readings"])
    return result


def load_recipe(path=DEFAULT_RECIPE):
    recipe = json.loads(Path(path).read_bytes())
    if recipe.get("schema_version") != 1 or recipe.get("language") != "ja":
        raise ValueError("Unsupported term TTS recipe")
    return recipe


def tts_sentence(row, recipe):
    tts = recipe["tts"]
    sentence = row["reference"]
    replacement = tts["target_substitutions"].get(row["target"], row["target"])
    if row["target"] not in sentence:
        raise ValueError(f"Target is not in sentence: {row['id']}")
    return sentence.replace(row["target"], replacement, 1)


def card_for(row):
    accepted = " / ".join(row["accepted"])
    meaning_note = (
        f"Target term: {row['target']}. Accepted spellings: {accepted}. "
        f"The spoken sentence contains the target term in context; preserve its meaning, "
        f"the rest of the sentence and any accepted spelling. "
        f"Orthographic variants treated as harmless by the rubric remain harmless."
    )
    if row["id"] in {"14a", "20a"}:
        punctuation_note = (
            "The sentence ends in 〜かな and may end with either 。 or ？; "
            "both sentence-final marks are acceptable and neither is a punctuation error. "
            "Optional commas may differ; other punctuation follows the rubric."
        )
    elif row["reference"].endswith("？"):
        punctuation_note = (
            "The reference is a question ending in ？; preserve the question intent and "
            "acceptable question punctuation. Optional commas may differ; mark forms are "
            "equivalent under the rubric."
        )
    elif row["reference"].endswith("！"):
        punctuation_note = (
            "The reference ends in an exclamation; ！ or 。 are valid style choices unless "
            "they change intent. Optional commas may differ."
        )
    else:
        punctuation_note = (
            "The reference ends with 。; a caption may omit the final 。 and optional commas "
            "may differ. Other punctuation follows the rubric."
        )
    return {
        "language": "ja",
        "clean_id": row["id"],
        "cohort": row["category"],
        "reference": row["reference"],
        "reference_sha256": digest_bytes(row["reference"].encode()),
        "meaning_status": "clear",
        "meaning_note": meaning_note,
        "punctuation_status": "assessable",
        "punctuation_note": punctuation_note,
    }


def katakana_to_hiragana(text):
    output = []
    for char in text:
        code = ord(char)
        if 0x30A1 <= code <= 0x30F6:
            output.append(chr(code - 0x60))
        else:
            output.append(char)
    return "".join(output)


def classify_term(text, accepted, readings):
    if any(spelling in text for spelling in accepted):
        return "exact"
    kana = katakana_to_hiragana(text)
    if any(reading in kana for reading in readings):
        return "sound_alike"
    return "miss"


def pcm16_mono_16k(samples, sample_rate):
    import numpy as np
    from scipy.signal import resample_poly

    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=0) if audio.shape[0] <= 8 else audio.mean(axis=1)
    audio = audio.reshape(-1)
    if sample_rate != 16000:
        ratio = Fraction(16000, int(sample_rate))
        audio = resample_poly(audio, ratio.numerator, ratio.denominator).astype(np.float32)
    return audio


def peak_limit_audio(audio, limit):
    import numpy as np

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > limit:
        return (audio * (limit / peak)).astype(np.float32), peak, True
    return audio.astype(np.float32), peak, False


def wav_bytes(audio, sample_rate=16000):
    import numpy as np

    pcm = np.clip(np.rint(audio * 32768.0), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())
    return buffer.getvalue()


def verify_checkpoint(checkpoint, recipe):
    checkpoint = Path(checkpoint)
    expected = recipe["tts"]["checkpoint_files"]
    for relative, artifact in expected.items():
        path = checkpoint.parent / relative if relative != checkpoint.name else checkpoint
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file missing: {path}")
        if path.stat().st_size != artifact["bytes"] or digest_file(path) != artifact["sha256"]:
            raise ValueError(f"Checkpoint file differs from pinned recipe: {relative}")


def command_cards(args):
    rows = load_fixture(args.fixture)
    cards = [card_for(row) for row in rows]
    write_json_lines(args.output, cards)
    print(json.dumps({"cards": len(cards), "sha256": digest_file(args.output)}))


def command_audio(args):
    import numpy as np

    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    rows = load_fixture(args.fixture)
    hints = load_hints(args.hints)
    recipe = load_recipe(args.recipe)
    tts = recipe["tts"]
    checkpoint = Path(args.checkpoint)
    verify_checkpoint(checkpoint, recipe)
    if args.limit:
        rows = rows[: args.limit]
    runtime = InferenceRuntime.from_key(
        RuntimeKey(checkpoint=str(checkpoint), model_device=tts["model_device"])
    )
    data_dir = Path(args.data_root) / "term-ja"
    data_dir.mkdir(parents=True, exist_ok=True)
    voices = tts["voices"]
    manifest = []
    report_rows = []
    attenuated = 0
    total_duration = 0.0
    for index, row in enumerate(rows):
        voice = voices[index % len(voices)]
        seed = int(tts["seed_base"]) + index
        sentence = tts_sentence(row, recipe)
        text = f"{tts['text_prefix']}{sentence}"
        request = SamplingRequest(
            text=text,
            voice_caption=voice["caption"],
            style_caption=tts["style_caption"],
            seed=seed,
        )
        result = runtime.synthesize(request)
        samples = result.audio.detach().cpu().numpy()
        audio = pcm16_mono_16k(samples, int(result.sample_rate))
        audio, peak_before, clipped = peak_limit_audio(audio, float(tts["peak_limit"]))
        attenuated += int(clipped)
        data = wav_bytes(audio)
        relative = f"term-ja/{row['id']}.wav"
        path = Path(args.data_root) / relative
        path.write_bytes(data)
        duration = len(audio) / 16000
        total_duration += duration
        accepted = row["accepted"]
        readings = hints.get(row["target"], [])
        manifest_row = {
            "id": row["id"],
            "language": "ja",
            "variant": "clean",
            "cohort": row["category"],
            "category": row["category"],
            "group": row["id"][:2],
            "reference": row["reference"],
            "reference_sha256": digest_bytes(row["reference"].encode()),
            "target": row["target"],
            "target_readings": readings,
            "accepted_spellings": accepted,
            "reading": row["reading"],
            "tts_text": sentence,
            "path": relative,
            "sha256": digest_bytes(data),
            "duration_s": duration,
        }
        manifest.append(manifest_row)
        report_rows.append(
            {
                "id": row["id"],
                "voice": voice["key"],
                "seed": seed,
                "seconds": duration,
                "peak_before_limit": peak_before,
                "attenuated": clipped,
                "path": relative,
                "sha256": manifest_row["sha256"],
            }
        )
        print(f"{row['id']} {duration:.2f}s {voice['key']} seed={seed}", flush=True)
    inputs = Path(args.inputs_dir)
    write_json_lines(inputs / "ja.jsonl", manifest)
    report = {
        "recipe": str(Path(args.recipe)),
        "recipe_sha256": digest_file(args.recipe),
        "fixture": str(Path(args.fixture)),
        "fixture_sha256": digest_file(args.fixture),
        "hints": str(Path(args.hints)),
        "hints_sha256": digest_file(args.hints),
        "checkpoint": str(checkpoint),
        "tts": {
            "code_commit": tts["code_commit"],
            "checkpoint_repository": tts["checkpoint_repository"],
            "checkpoint_revision": tts["checkpoint_revision"],
            "codec_repository": tts["codec_repository"],
            "codec_weights_sha256": tts["codec_weights_sha256"],
            "python": sys.version.split()[0],
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "numpy", "scipy", "soundfile")
                if _has_distribution(name)
            },
        },
        "rows": len(rows),
        "total_seconds": total_duration,
        "attenuated": attenuated,
        "peak_limit": tts["peak_limit"],
        "manifest_sha256": digest_file(inputs / "ja.jsonl"),
        "audio": report_rows,
    }
    Path(args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"rows": len(rows), "seconds": total_duration, "attenuated": attenuated}))


def _has_distribution(name):
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


SOURCE_BINDING_TEXT_FIELDS = (
    "language",
    "variant",
    "path",
    "sha256",
    "reference",
    "reference_sha256",
)


def source_identity(row, context):
    missing = [
        field for field in SOURCE_BINDING_TEXT_FIELDS if not nonblank(row.get(field))
    ]
    if not isinstance(row.get("duration_s"), (int, float)) or isinstance(
        row.get("duration_s"), bool
    ):
        missing.append("duration_s")
    if missing:
        raise ValueError(
            f"Missing source binding fields {missing} for {context}: {row.get('id')!r}"
        )
    return {
        field: row[field]
        for field in (*SOURCE_BINDING_TEXT_FIELDS, "duration_s")
    }


def matching_source(left, right, context):
    left_source = source_identity(left, context)
    right_source = source_identity(right, context)
    differences = [
        field
        for field in left_source
        if left_source[field] != right_source[field]
    ]
    if differences:
        raise ValueError(
            f"Source binding differs for {context}: {', '.join(differences)}"
        )


def load_primary(results):
    cells = {}
    for path in sorted(Path(results).glob("*-primary.jsonl")):
        meta_path = path.with_name(path.stem + "-meta.json")
        if not meta_path.is_file():
            raise ValueError(f"Missing meta for {path.name}")
        rows = json_lines(path)
        meta = json.loads(meta_path.read_bytes())
        if len(rows) != meta.get("rows") or meta.get("completed_rows") != len(rows):
            raise ValueError(f"Incomplete primary output: {path.name}")
        cells[meta["cell"]] = (rows, meta, path)
    return cells


def sign_test(wins, losses):
    trials = wins + losses
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, k) for k in range(0, min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**trials))


def term_group_scores(rows, fixture, hints):
    by_id = {row["id"]: row for row in rows}
    groups = defaultdict(dict)
    for item in fixture:
        row = by_id.get(item["id"])
        if row is None:
            raise ValueError(f"Missing term result: {item['id']}")
        status = "miss"
        if row["status"] == "ok" and isinstance(row.get("text"), str):
            status = classify_term(
                row["text"], item["accepted"], hints.get(item["target"], [])
            )
        groups[item["id"][:2]][item["id"]] = status
    return groups


def base_cell(cell):
    for suffix in ("-hints-app", "-hints-reading"):
        cell = cell.removesuffix(suffix)
    return cell


def profile_alias(cell):
    cell = base_cell(cell)
    return cell.split("-", 1)[1] if "-" in cell else cell


def command_score(args):
    fixture = load_fixture(args.fixture)
    hints = load_hints(args.hints)
    cells = load_primary(args.results)
    summary = {
        "fixture_sha256": digest_file(args.fixture),
        "hints_sha256": digest_file(args.hints),
        "cells": {},
        "paired": [],
    }
    group_scores = {}
    for cell, (rows, meta, _) in cells.items():
        row_by_id = {row["id"]: row for row in rows}
        counts = Counter()
        by_category = defaultdict(Counter)
        by_target = defaultdict(Counter)
        failures = []
        for item in fixture:
            row = row_by_id.get(item["id"])
            if row is None or row["status"] != "ok":
                status = "miss"
                if row is not None and row["status"] != "ok":
                    failures.append({"id": item["id"], "status": row["status"]})
            else:
                status = classify_term(
                    row.get("text", ""), item["accepted"], hints.get(item["target"], [])
                )
            counts[status] += 1
            by_category[item["category"]][status] += 1
            by_target[item["target"]][status] += 1
        groups = term_group_scores(rows, fixture, hints)
        group_scores[cell] = groups
        summary["cells"][cell] = {
            "model": (
                meta.get("model")
                if isinstance(meta.get("model"), str)
                else profile_alias(cell)
            ),
            "hints": meta.get("hints"),
            "rows": len(rows),
            "counts": {
                "exact": counts["exact"],
                "sound_alike": counts["sound_alike"],
                "miss": counts["miss"],
            },
            "categories": {
                category: {
                    "exact": by_category[category]["exact"],
                    "sound_alike": by_category[category]["sound_alike"],
                    "miss": by_category[category]["miss"],
                    "total": sum(by_category[category].values()),
                }
                for category in CATEGORIES
                if by_category[category]
            },
            "by_target": {
                target: {
                    "exact": values["exact"],
                    "sound_alike": values["sound_alike"],
                    "miss": values["miss"],
                }
                for target, values in sorted(by_target.items())
            },
            "failures": failures,
        }
    comparisons = []
    for pair in args.compare:
        if len(pair) != 2:
            raise ValueError("--compare requires BASELINE and CANDIDATE cells")
        baseline, candidate = pair
        if baseline not in group_scores or candidate not in group_scores:
            raise ValueError(f"Unknown term cell in comparison: {pair}")
        wins = losses = ties = 0
        changed = []
        for group in sorted(set(group_scores[baseline]) | set(group_scores[candidate])):
            base_exact = sum(
                status == "exact" for status in group_scores[baseline][group].values()
            )
            cand_exact = sum(
                status == "exact" for status in group_scores[candidate][group].values()
            )
            if cand_exact > base_exact:
                wins += 1
                changed.append({"group": group, "baseline": base_exact, "candidate": cand_exact})
            elif cand_exact < base_exact:
                losses += 1
                changed.append({"group": group, "baseline": base_exact, "candidate": cand_exact})
            else:
                ties += 1
        comparisons.append(
            {
                "baseline": baseline,
                "candidate": candidate,
                "groups": wins + losses + ties,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "sign_test_two_sided_p": sign_test(wins, losses),
                "changed_groups": changed,
            }
        )
    summary["paired"] = comparisons
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.as_posix())


def count_surface(text, surface):
    if not text or not surface:
        return 0
    return text.count(surface)


def command_side_effect(args):
    hints = load_hints(args.hints)
    baseline_cells = load_primary(args.baseline)
    side_cells = load_primary(args.side)
    result = {
        "clean_rows": 0,
        "profiles": {},
        "inserted_terms": [],
    }
    for cell, (rows, meta, _) in sorted(side_cells.items()):
        mode = (meta.get("hints") or {}).get("mode")
        if mode in (None, "none"):
            continue
        baseline_cell = base_cell(cell)
        if baseline_cell not in baseline_cells:
            raise ValueError(f"Missing baseline cell {baseline_cell} for {cell}")
        model = (
            meta.get("model")
            if isinstance(meta.get("model"), str)
            else profile_alias(baseline_cell)
        )
        base_rows = {row["id"]: row for row in baseline_cells[baseline_cell][0]}
        base_clean = {
            row["id"]: row
            for row in base_rows.values()
            if row.get("variant") == "clean"
        }
        clean_rows = [row for row in rows if row.get("variant") == "clean"]
        clean_ids = [row.get("id") for row in clean_rows]
        if len(clean_ids) != len(set(clean_ids)):
            raise ValueError(f"Duplicate clean row id in side-effect input: {cell}")
        if set(clean_ids) != set(base_clean):
            raise ValueError(
                f"Side-effect clean row ids differ from baseline: {cell}"
            )
        changed = []
        inserted = []
        for row in clean_rows:
            base = base_clean.get(row["id"])
            if base is None:
                raise ValueError(f"Missing baseline row {row['id']}")
            matching_source(base, row, f"{cell}/{row['id']}")
            before = base.get("text") or ""
            after = row.get("text") or ""
            if before != after or base.get("status") != row.get("status"):
                changed.append(
                    {
                        "id": row["id"],
                        "baseline_status": base.get("status"),
                        "status": row.get("status"),
                        "baseline_sha256": digest_bytes(before.encode()),
                        "text_sha256": digest_bytes(after.encode()),
                    }
                )
            for surface in hints:
                if count_surface(after, surface) > count_surface(before, surface):
                    inserted.append({"id": row["id"], "surface": surface})
        result["profiles"][cell] = {
            "model": model,
            "hint_mode": mode,
            "baseline_cell": baseline_cell,
            "clean_rows": len(clean_rows),
            "changed": len(changed),
            "changed_ids": [row["id"] for row in changed],
            "changed_rows": changed,
            "inserted_terms": inserted,
            "inserted_term_count": len(inserted),
        }
        result["clean_rows"] = max(result["clean_rows"], len(clean_rows))
        result["inserted_terms"].extend(inserted)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.as_posix())


def judge_module():
    if __package__:
        from . import judge as module
    else:
        import judge as module
    return module


def load_cards(path):
    cards = {}
    for card in json_lines(path):
        key = (card["language"], card["clean_id"])
        if key in cards:
            raise ValueError(f"Duplicate card: {key}")
        cards[key] = card
    return cards


def command_pack(args):
    review = Path(args.review)
    if review.exists() and any(review.iterdir()):
        raise ValueError(f"Review directory must be empty: {review}")
    protocol_path = Path(args.protocol)
    protocol_raw = protocol_path.read_bytes()
    protocol_hash = digest_bytes(protocol_raw)
    protocol = json.loads(protocol_raw)
    judge = judge_module()
    judge.load_judge(protocol, protocol_path.parent)
    cards = load_cards(args.cards)
    all_cells = load_primary(args.results)
    expected = set(protocol.get("expected_cells") or ())
    missing = sorted(expected - set(all_cells))
    if missing:
        raise ValueError(f"Missing expected result cells: {missing}")
    if args.cells is not None:
        if expected and not expected <= set(args.cells):
            omitted = sorted(expected - set(args.cells))
            raise ValueError(f"Pack omits expected result cells: {omitted}")
        unknown = sorted(set(args.cells) - set(all_cells))
        if unknown:
            raise ValueError(f"Unknown requested result cells: {unknown}")
        side_cells = {cell: all_cells[cell] for cell in args.cells}
    else:
        side_cells = all_cells
    model_config = (protocol.get("execution") or {}).get("model_config") or {}
    for cell, (_, meta, _) in side_cells.items():
        if expected and cell not in expected:
            raise ValueError(f"Cell is not in the frozen protocol: {cell}")
        language = cell.partition("-")[0]
        manifest = (protocol.get("manifests") or {}).get(language) or {}
        if "sha256" in manifest and meta.get("inputs_sha256") != manifest["sha256"]:
            raise ValueError(f"Frozen manifest hash mismatch: {cell}")
        if (
            "sha256" in model_config
            and meta.get("model_config_sha256") != model_config["sha256"]
        ):
            raise ValueError(f"Frozen model configuration hash mismatch: {cell}")
    baseline = load_primary(args.changed_against) if args.changed_against else {}
    items = {}
    bindings = {}
    for cell, (rows, meta, _) in side_cells.items():
        cell_binding = bindings[cell] = {}
        base_rows = {}
        if baseline:
            baseline_cell = base_cell(cell)
            if baseline_cell not in baseline:
                raise ValueError(f"Missing baseline cell {baseline_cell} for changed-output pack")
            base_rows = {row["id"]: row for row in baseline[baseline_cell][0]}
        for row in rows:
            if row.get("variant") == "control":
                continue
            source = source_identity(row, f"{cell}/{row.get('id')}")
            if baseline:
                base = base_rows.get(row["id"])
                if base is None:
                    raise ValueError(f"Missing baseline row {row['id']}")
                matching_source(base, row, f"{cell}/{row['id']}")
                if row.get("status") != "ok" or row.get("text") == base.get("text"):
                    continue
            card = cards.get((row["language"], row["id"]))
            if card is None:
                raise ValueError(f"Missing card for {row['language']}/{row['id']}")
            if card.get("reference") != source["reference"]:
                raise ValueError(
                    f"Card reference differs from manifest row: {row['language']}/{row['id']}"
                )
            if card.get("reference_sha256") != source["reference_sha256"] or card.get(
                "reference_sha256"
            ) != digest_bytes(source["reference"].encode()):
                raise ValueError(
                    f"Card reference hash differs from manifest row: {row['language']}/{row['id']}"
                )
            if row.get("status") != "ok" or not (row.get("text") or "").strip():
                cell_binding[row["id"]] = None
                continue
            item = judge.blind_item(
                row["language"], row["reference"], card, row["text"]
            )
            items[item["blind_id"]] = item
            cell_binding[row["id"]] = item["blind_id"]
    pack = b"".join(
        (json.dumps(item, ensure_ascii=False) + "\n").encode()
        for item in sorted(items.values(), key=lambda item: item["blind_id"])
    )
    pack_hash = digest_bytes(pack)
    review.mkdir(parents=True, exist_ok=True)
    (review / "blind.jsonl").write_bytes(pack)
    (review / "pack.json").write_text(
        json.dumps(
            {
                "protocol_sha256": protocol_hash,
                "blind_format": judge.BLIND_FORMAT,
                "pack_sha256": pack_hash,
                "items": len(items),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (review / "bindings.json").write_text(
        json.dumps(
            {"cells": bindings, "pack_sha256": pack_hash, "protocol_sha256": protocol_hash},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"items": len(items), "pack_sha256": pack_hash}))


def command_judge_summary(args):
    protocol_path = Path(args.protocol)
    protocol_raw = protocol_path.read_bytes()
    protocol_hash = digest_bytes(protocol_raw)
    protocol = json.loads(protocol_raw)
    module = judge_module()
    judge = module.load_judge(protocol, protocol_path.parent)
    review = Path(args.review)
    header, items = module.read_pack(review, protocol_hash)
    bindings_path = review / "bindings.json"
    if not bindings_path.is_file():
        raise ValueError("Missing blind pack bindings")
    bindings = json.loads(bindings_path.read_bytes())
    if (
        bindings.get("protocol_sha256") != protocol_hash
        or bindings.get("pack_sha256") != header["pack_sha256"]
    ):
        raise ValueError("Blind pack bindings do not match protocol and pack")
    expected = set(protocol.get("expected_cells") or ())
    bound_cells = set((bindings.get("cells") or {}))
    missing = sorted(expected - bound_cells)
    if missing:
        raise ValueError(f"Blind pack bindings omit expected cells: {missing}")
    found = module.judgments(Path(args.cache), judge, items)
    calls = module.call_summary(Path(args.cache), found, protocol_hash, header["pack_sha256"])
    axes = {axis: Counter() for axis in module.AXES}
    disagreements = Counter()
    for item in items:
        entries = found[item["blind_id"]]
        slots = [entries[slot] for slot in module.SLOTS]
        if any(entry is None for entry in slots):
            state = "pending"
            for axis in module.AXES:
                axes[axis][state] += 1
            continue
        if any(entry["status"] == "judge_failure" for entry in slots):
            state = "judge_failure"
            for axis in module.AXES:
                axes[axis][state] += 1
            continue
        for axis in module.AXES:
            labels = [entry["judgment"][axis]["label"] for entry in slots]
            if labels[0] == labels[1]:
                axes[axis][labels[0]] += 1
            else:
                axes[axis]["unjudgeable"] += 1
                disagreements[axis] += 1
    summary = {
        "protocol_sha256": protocol_hash,
        "pack_sha256": header["pack_sha256"],
        "items": len(items),
        "calls": calls,
        "evaluation": module.evaluation_state(
            calls["pending"], sum(calls["judge_failures"].values())
        ),
        "axes": {axis: dict(counts) for axis, counts in axes.items()},
        "disagreements": dict(disagreements),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cards = commands.add_parser("cards")
    cards.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    cards.add_argument("--output", type=Path, required=True)
    cards.set_defaults(handler=command_cards)
    audio = commands.add_parser("audio")
    audio.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    audio.add_argument("--hints", type=Path, default=DEFAULT_HINTS)
    audio.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    audio.add_argument("--checkpoint", type=Path, required=True)
    audio.add_argument("--data-root", type=Path, required=True)
    audio.add_argument("--inputs-dir", type=Path, required=True)
    audio.add_argument("--report", type=Path, required=True)
    audio.add_argument("--limit", type=int)
    audio.set_defaults(handler=command_audio)
    score = commands.add_parser("score")
    score.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    score.add_argument("--hints", type=Path, default=DEFAULT_HINTS)
    score.add_argument("--results", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--compare", nargs=2, action="append", default=[])
    score.set_defaults(handler=command_score)
    side = commands.add_parser("side-effect")
    side.add_argument("--hints", type=Path, default=DEFAULT_HINTS)
    side.add_argument("--baseline", type=Path, required=True)
    side.add_argument("--side", type=Path, required=True)
    side.add_argument("--output", type=Path, required=True)
    side.set_defaults(handler=command_side_effect)
    pack = commands.add_parser("pack")
    pack.add_argument("--protocol", type=Path, required=True)
    pack.add_argument("--cards", type=Path, required=True)
    pack.add_argument("--results", type=Path, required=True)
    pack.add_argument("--review", type=Path, required=True)
    pack.add_argument("--cells", nargs="*")
    pack.add_argument("--changed-against", type=Path)
    pack.set_defaults(handler=command_pack)
    judge_summary = commands.add_parser("judge-summary")
    judge_summary.add_argument("--protocol", type=Path, required=True)
    judge_summary.add_argument("--review", type=Path, required=True)
    judge_summary.add_argument("--cache", type=Path, required=True)
    judge_summary.add_argument("--output", type=Path, required=True)
    judge_summary.set_defaults(handler=command_judge_summary)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
