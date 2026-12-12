import hashlib
import json

import pytest

from benchmarks.asr.score import accuracy, meaning_review, summarize


@pytest.mark.parametrize(
    ("language", "reference", "hypothesis", "expected"),
    [
        ("en", "Go go home", "go home", (3, 1)),
        ("en", "go home", "GO go home!", (2, 1)),
        ("en", "a b c d e", "a c d f e", (5, 2)),
        ("en", "no shared words", "different", (3, 3)),
        ("en", "", "extra words", (0, 2)),
        ("ja", "朝、東京の駅へ。", "朝 京の新駅へ", (6, 2)),
        ("ja", "ｶﾞｯｺｳ", "ガッコウ。", (4, 0)),
        ("ja", "春です", "。", (3, 3)),
        ("ko", "안 돼요, ３개", "안돼요 2개.", (5, 1)),
        ("zh", "不買３桶。", "買3桶", (4, 1)),
        ("zh", "一桶", "1桶", (2, 1)),
    ],
)
def test_accuracy_keeps_reference_units_and_edits(language, reference, hypothesis, expected):
    assert accuracy(reference, hypothesis, language) == expected


def terminal_metadata(count, **fields):
    return {
        "rows": count,
        "utc_finished": "2026-11-01T12:00:00+00:00",
        "host": {"checkout": "test", "ram_available_bytes": 0},
        "verified_artifacts": [],
        "cleanup": "Owned backend closed",
        "settings": {"resident": True},
        "first_and_warmups": [
            {"id": str(i), "phase": phase, "status": "ok", "elapsed_ms": 10}
            for i, phase in enumerate(("first", "warmup", "warmup"))
        ],
        **fields,
    }


def test_scores_app_suppression_separately_and_retains_unsuccessful_speech(tmp_path):
    rows = [
        ("clean", "ok", "不走", "", "不走", 1),
        ("clean", "ok", "再见", "再见", "再见", 3),
        ("noise5", "truncated", "不走", "", None, 1),
        ("noise15", "timeout", "再见", "", None, 3),
        ("control", "ok", "", "", "不走", 2),
        ("control", "ok", "", "你好", "你好", 2),
    ]
    path = tmp_path / "zh-probe-primary.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for i, (variant, status, ref, text, raw_text, duration) in enumerate(rows):
            row = dict(
                id=str(i),
                language="zh",
                variant=variant,
                status=status,
                reference=ref,
                text=text,
                raw_text=raw_text,
                duration_s=duration,
                elapsed_ms=10,
                noise_pair_id={"noise5": "0", "noise15": "1"}.get(variant),
            )
            stream.write(json.dumps(row) + "\n")
    path.with_name("zh-probe-primary-meta.json").write_text(
        json.dumps(terminal_metadata(len(rows), completed_rows=len(rows))), encoding="utf-8"
    )
    cell = summarize(tmp_path)["cells"]["zh-probe"]
    overall = cell["overall"]
    assert cell["metric"] == "CER"
    assert (overall["edits"], overall["reference_units"]) == (6, 8)
    assert overall["raw_pooled_error_rate"] == 4 / 8
    assert overall["failed_speech_ids"] == ["2", "3"]
    assert overall["empty_speech"] == 1
    assert (overall["control_false_outputs"], overall["raw_control_nonempty"]) == (1, 2)
    assert cell["groups"]["noise5"]["pooled_error_rate"] == 1
    assert cell["duration_groups"]["clean"]["0.5-2s"]["pooled_error_rate"] == 1
    assert cell["duration_groups"]["clean"][">2-5s"]["pooled_error_rate"] == 0


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {"rows": 1, "completed_rows": 1},
        {"completed_rows": 1, "utc_finished": "finished"},
        {"rows": 2, "completed_rows": 1, "utc_finished": "finished"},
        {"rows": 1, "utc_finished": "finished", "cleanup_status": "ok"},
        {"rows": 1, "completed_rows": 1, "utc_finished": "finished", "cleanup_status": "pending"},
    ],
)
def test_rejects_incomplete_primary_instead_of_scoring_only_survivors(tmp_path, metadata):
    (tmp_path / "ko-trial-primary.jsonl").write_text('{"id":"only-survivor"}\n', encoding="utf-8")
    if metadata is not None:
        (tmp_path / "ko-trial-primary-meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete primary results"):
        summarize(tmp_path)


def test_warm_latency_tracks_order_across_variants_without_losing_accuracy_rows(tmp_path):
    examples = [
        ("clean", "ok", None, 20),
        ("clean", "timeout", None, 1000),
        ("noise5", "ok", None, 800),
        ("noise5", "ok", "reloaded", 600),
        ("noise5", "ok", "resident", 40),
    ]
    rows = [
        {
            "language": "ko",
            "id": str(i),
            "variant": variant,
            "noise_pair_id": "0" if variant == "noise5" else None,
            "reference": "안가",
            "status": status,
            "text": "안가" if i != 2 else "가",
            "duration_s": 1,
            "elapsed_ms": ms,
            "native": {"decode_seconds": ms / 2000},
            **({"residency": residency} if residency else {}),
        }
        for i, (variant, status, residency, ms) in enumerate(examples)
    ]
    (tmp_path / "ko-test-primary.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (tmp_path / "ko-test-primary-meta.json").write_text(
        json.dumps(terminal_metadata(5, cleanup=None, cleanup_error="worker close failed")),
        encoding="utf-8",
    )
    cell = summarize(tmp_path)["cells"]["ko-test"]
    overall = cell["overall"]
    assert (overall["edits"], overall["reference_units"]) == (3, 10)
    assert overall["successful_timing_basis"] == {
        "legacy_uninterrupted": 1,
        "unknown": 1,
        "reloaded": 1,
        "resident": 1,
    }
    assert overall["pcm_to_text_ms"] == {"n": 2, "p50": 30, "p95": 39, "max": 40}
    brief_noise = cell["duration_groups"]["noise5"]["0.5-2s"]
    assert brief_noise["reference_units"] == 6
    assert brief_noise["rtf"]["p50"] == 0.04
    assert brief_noise["native_decode_ms"]["p95"] == 20
    assert brief_noise["outside_native_decode_ms"]["p95"] == 20
    assert cell["run"]["collection_complete"] is True
    assert cell["run"]["cleanup_status"] == "failed"
    assert cell["run"]["cleanup_error"] == "worker close failed"


def save_lines(path, rows):
    path.write_bytes(
        b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
    )


def file_spec(path):
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


SUBSET = {"en": ("q6",), "zh": ("q5", "qwen-q6")}


def make_review(tmp_path, *, automatic_status=None, subset=None):
    results = tmp_path / "primary"
    results.mkdir()
    manifests, cells, cards = {}, [], []
    models = {
        name: {
            "adapter": "gguf",
            "languages": ["en", "ko", "ja", "zh", "ru"],
            "files": [
                {
                    "root": "model",
                    "path": f"{name}.gguf",
                    "bytes": len(name),
                    "sha256": hashlib.sha256(name.encode()).hexdigest(),
                }
            ],
        }
        for name in ("q5", "q6", "q8", "qwen-q6", "nano", "baseline")
    }
    config = tmp_path / "frozen-models.json"
    config.write_text(json.dumps({"models": models}), encoding="utf-8")
    config_spec = file_spec(config)
    for lang, reference in {"en": "Wait.", "ko": "잠깐", "ja": "待って", "zh": "等等"}.items():
        if subset is not None and lang not in subset:
            continue
        status = automatic_status or "ok"
        examples = [("certain", "clean", reference, reference if status == "ok" else "", status)]
        if lang == "zh" and automatic_status is None:
            examples += [
                ("target", "clean", "−1.5", "15", "ok"),
                ("repeat", "clean", "−1.5", "15", "ok"),
                ("noisy", "noise15", "−1.5", "15", "ok"),
                ("uncertain", "clean", "行", "行", "ok"),
                ("timeout", "clean", "先等一下", "先等", "timeout"),
                ("blank", "clean", "有人吗", " \t", "ok"),
                ("partial", "clean", "走后请锁门", "锁门", "ok"),
                ("translation", "clean", "您好", "hello", "ok"),
                ("control", "control", "", "音", "ok"),
            ]
        manifest, outputs = [], []
        for name, variant, ref, text, status in examples:
            row = {
                "id": name,
                "language": lang,
                "variant": variant,
                "sha256": hashlib.sha256(f"{lang}/{name}".encode()).hexdigest(),
                "reference": ref,
                "noise_pair_id": "target" if variant == "noise15" else None,
                "duration_s": 1,
            }
            manifest.append(row)
            outputs.append(
                {**row, "text": text, "status": status, "phase": "primary", "elapsed_ms": 5}
            )
            if variant == "clean":
                cards.append(
                    {
                        "language": lang,
                        "clean_id": name,
                        "reference_sha256": hashlib.sha256(ref.encode()).hexdigest(),
                        "meaning_status": "uncertain" if name == "uncertain" else "clear",
                        "meaning_note": "Ambiguous reply." if name == "uncertain" else ref,
                    }
                )
        path = tmp_path / f"{lang}.jsonl"
        save_lines(path, manifest)
        manifests[lang] = file_spec(path)
        for model in models if subset is None else subset[lang]:
            cell = f"{lang}-{model}"
            cells.append(cell)
            save_lines(
                results / f"{cell}-primary.jsonl", ({**row, "model": model} for row in outputs)
            )
            meta = terminal_metadata(
                len(outputs),
                completed_rows=len(outputs),
                cleanup_status="ok",
                mode="primary",
                cell=cell,
                inputs_sha256=manifests[lang]["sha256"],
                model_config_sha256=config_spec["sha256"],
            )
            if subset is not None:
                meta["settings"]["language"] = lang
                meta["model"] = models[model]
                artifact = models[model]["files"][0]
                meta["verified_artifacts"] = [
                    {
                        "file": artifact["path"],
                        "bytes": artifact["bytes"],
                        "sha256": artifact["sha256"],
                    }
                ]
            (results / f"{cell}-primary-meta.json").write_text(json.dumps(meta), encoding="utf-8")
    cards_path = tmp_path / "cards.jsonl"
    save_lines(cards_path, cards)
    rubric, prompt = tmp_path / "rubric.txt", tmp_path / "prompt.txt"
    rubric.write_bytes(b"Preserve numbers, units and speech acts.")
    prompt.write_bytes(b"Judge the single supplied item independently.")
    plan = {"provider": "fixture", "model": "fixture", "settings": {"reasoning": "high"}}
    spec = {
        "schema_version": 1 if subset is None else 2,
        "manifests": manifests,
        "expected_cells": cells,
        "execution": {"model_config": config_spec},
        "cards": file_spec(cards_path),
        "rubric": file_spec(rubric),
        "judge_prompt": file_spec(prompt),
        "evaluators": {"A": plan, "B": plan},
    }
    protocol = tmp_path / "meaning-protocol.json"
    protocol.write_text(json.dumps(spec), encoding="utf-8")
    return results, protocol, tmp_path / "review"


def fill_ratings(review, protocol):
    pack = review / "blind.jsonl"
    items = [json.loads(line) for line in pack.read_bytes().splitlines()]
    spec = json.loads(protocol.read_bytes())
    for slot in ("A", "B"):
        header = {
            "slot": slot,
            "pack_sha256": file_spec(pack)["sha256"],
            "prompt_sha256": spec["judge_prompt"]["sha256"],
            "run_id": f"independent-{slot}",
            "requested_provider": "fixture",
            "requested_model": "fixture",
            "settings": {"reasoning": "high"},
            "actual_provider": None,
            "actual_model": None,
            "actual_revision": None,
        }
        (review / f"ratings-{slot}.header.json").write_text(json.dumps(header), encoding="utf-8")
        ratings = []
        for item in items:
            label, flag = {
                "15": ("changed", "same"),
                "锁门": ("changed", "same") if slot == "A" else ("preserved", "different"),
                "hello": ("preserved", "different"),
            }[item["hypothesis"]]
            ratings.append(
                {
                    "blind_id": item["blind_id"],
                    "label": label,
                    "language_match": flag,
                    "reason": f"{slot}: {item['hypothesis']}",
                }
            )
        save_lines(review / f"ratings-{slot}.jsonl", ratings)
    return items


def test_blind_import_fans_out_judgments_without_rewriting_literal_or_delivery_results(tmp_path):
    results, protocol, review = make_review(tmp_path)
    meaning_review(results, protocol, review, export=True)
    items = fill_ratings(review, protocol)
    assert all(
        set(i) == {"blind_id", "language", "reference", "meaning_note", "hypothesis"} for i in items
    )
    assert sorted(i["hypothesis"] for i in items) == ["15", "15", "hello", "锁门"]
    summary = meaning_review(results, protocol, review, export=False)
    cell = summary["cells"]["zh-q5"]
    obs = cell["meaning_observations"]
    assert accuracy("−1.5", "15", "zh") == (2, 0)
    assert obs["target"]["blind_id"] == obs["noisy"]["blind_id"] != obs["repeat"]["blind_id"]
    for other in summary["cells"].values():
        if other["language"] == "zh":
            assert other["meaning_observations"]["noisy"]["blind_id"] == obs["target"]["blind_id"]
            assert other["overall"]["meaning"] == {
                "preserved": 2,
                "changed": 3,
                "no_transcript": 2,
                "unjudgeable": 2,
                "N": 9,
                "preserved_fraction": 2 / 9,
                "disagreement": 1,
                "language_match": {"same": 4, "different": 1, "uncertain": 1, "not_assessed": 3},
                "language_disagreement": 1,
            }
    assert obs["certain"]["basis"] == "exact" and obs["certain"]["label"] == "preserved"
    assert (
        obs["uncertain"]["basis"] == "reference_uncertain"
        and obs["uncertain"]["label"] == "unjudgeable"
    )
    assert obs["timeout"]["status"] == "timeout" and obs["timeout"]["label"] == "no_transcript"
    assert obs["blank"]["basis"] == "delivery" and obs["blank"]["status"] == "ok"
    partial = obs["partial"]
    assert partial["basis"] == "judged" and partial["label"] == "unjudgeable"
    assert partial["language_match"] == "uncertain"
    assert [r["reason"] for r in partial["ratings"].values()] == ["A: 锁门", "B: 锁门"]
    assert (
        obs["translation"]["label"] == "preserved"
        and obs["translation"]["language_match"] == "different"
    )
    assert "control" not in obs and cell["overall"]["control_false_outputs"] == 1
    assert cell["groups"]["control"]["meaning"]["N"] == 0
    assert cell["duration_groups"]["noise5"][">5-15s"]["meaning"]["preserved_fraction"] is None
    legacy = summarize(results)["cells"]["zh-q5"]
    assert "meaning" not in legacy["overall"] and "meaning_observations" not in legacy
    assert cell["overall"]["pooled_error_rate"] == legacy["overall"]["pooled_error_rate"]


@pytest.mark.parametrize(
    "change", ["missing B", "duplicate", "extra ID", "stale header", "same run"]
)
def test_rejects_incomplete_or_unbound_double_review(tmp_path, change):
    results, protocol, review = make_review(tmp_path)
    meaning_review(results, protocol, review, export=True)
    fill_ratings(review, protocol)
    path = review / "ratings-B.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if change == "missing B":
        save_lines(path, rows[:-1])
    elif change == "duplicate":
        save_lines(path, [*rows, rows[0]])
    elif change == "extra ID":
        save_lines(path, [*rows, {**rows[0], "blind_id": "unexpected"}])
    else:
        header = review / "ratings-B.header.json"
        override = {"run_id": "independent-A"} if change == "same run" else {"pack_sha256": "stale"}
        header.write_text(
            json.dumps({**json.loads(header.read_bytes()), **override}), encoding="utf-8"
        )
    with pytest.raises(ValueError, match="blind IDs|Duplicate blind_id|provenance|run identities"):
        meaning_review(results, protocol, review, export=False)


@pytest.mark.parametrize(
    "changed",
    [
        "cards.jsonl",
        "frozen-models.json",
        "meaning-protocol.json",
        "primary/zh-q5-primary.jsonl",
        "primary/zh-q5-primary-meta.json",
        "review/blind.jsonl",
    ],
)
def test_import_refuses_stale_evidence_even_when_text_is_unchanged(tmp_path, changed):
    results, protocol, review = make_review(tmp_path)
    meaning_review(results, protocol, review, export=True)
    with (tmp_path / changed).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="hash mismatch|Stale"):
        meaning_review(results, protocol, review, export=False)


@pytest.mark.parametrize("export", [True, False], ids=["export", "import"])
@pytest.mark.parametrize("config_evidence", ["wrong weights", "absent"])
def test_rejects_primary_without_the_frozen_model_mapping(tmp_path, export, config_evidence):
    results, protocol, review = make_review(tmp_path)
    if not export:
        meaning_review(results, protocol, review, export=True)
        fill_ratings(review, protocol)
    path = results / "zh-q6-primary-meta.json"
    meta = json.loads(path.read_bytes())
    if config_evidence == "wrong weights":
        alternative = json.loads((tmp_path / "frozen-models.json").read_bytes())
        alternative["models"]["q6"] = alternative["models"]["q5"]
        meta["model_config_sha256"] = hashlib.sha256(json.dumps(alternative).encode()).hexdigest()
    else:
        del meta["model_config_sha256"]
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen model configuration: zh-q6"):
        meaning_review(results, protocol, review, export=export)
    if export:
        assert not review.exists()


@pytest.mark.parametrize("loss", ["cell", "source", "parent", "reference hash"])
def test_no_blind_export_until_frozen_sources_and_entire_matrix_match(tmp_path, loss):
    results, protocol, review = make_review(tmp_path)
    if loss == "cell":
        for path in results.glob("ko-baseline-primary*"):
            path.unlink()
    elif loss == "source":
        path = results / "zh-q5-primary.jsonl"
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        rows[0]["sha256"] = rows[1]["sha256"]
        save_lines(path, rows)
    else:
        spec = json.loads(protocol.read_bytes())
        path = tmp_path / ("zh.jsonl" if loss == "parent" else "cards.jsonl")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if loss == "parent":
            next(r for r in rows if r["id"] == "noisy")["noise_pair_id"] = "absent"
            save_lines(path, rows)
            spec["manifests"]["zh"] = file_spec(path)
        else:
            rows[0]["reference_sha256"] = "wrong"
            save_lines(path, rows)
            spec["cards"] = file_spec(path)
        protocol.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(
        ValueError, match="Missing primary cells|source mismatch|reference/card mismatch"
    ):
        meaning_review(results, protocol, review, export=True)
    assert not review.exists()


@pytest.mark.parametrize("status", ["ok", "timeout"])
def test_empty_pack_requires_two_bound_empty_submissions(tmp_path, status):
    results, protocol, review = make_review(tmp_path, automatic_status=status)
    meaning_review(results, protocol, review, export=True)
    assert (review / "blind.jsonl").read_bytes() == b""
    with pytest.raises(FileNotFoundError, match="ratings-A"):
        meaning_review(results, protocol, review, export=False)
    fill_ratings(review, protocol)
    only_b_missing = review / "ratings-B.jsonl"
    only_b_missing.unlink()
    with pytest.raises(FileNotFoundError, match="ratings-B"):
        meaning_review(results, protocol, review, export=False)
    only_b_missing.write_bytes(b"")
    summary = meaning_review(results, protocol, review, export=False)
    counts = summary["cells"]["en-nano"]["overall"]["meaning"]
    assert counts["N"] == 1 and counts["preserved" if status == "ok" else "no_transcript"] == 1
    assert set(summary["meaning_review"]["evaluators"]) == {"A", "B"}
    save_lines(review / "ratings-A.jsonl", [{"blind_id": "not requested"}])
    with pytest.raises(ValueError, match="unexpected blind IDs"):
        meaning_review(results, protocol, review, export=False)


def test_subset_import_scores_only_declared_pairs_with_both_ratings(tmp_path):
    results, protocol, review = make_review(tmp_path, subset=SUBSET)
    meaning_review(results, protocol, review, export=True)
    items = fill_ratings(review, protocol)
    summary = meaning_review(results, protocol, review, export=False)
    cells = summary["cells"]
    assert cells.keys() == {"en-q6", "zh-q5", "zh-qwen-q6"}
    assert cells["en-q6"]["overall"]["meaning"]["preserved"] == 1
    blind_id = next(item["blind_id"] for item in items if item["hypothesis"] == "锁门")
    for cell in ("zh-q5", "zh-qwen-q6"):
        observation = cells[cell]["meaning_observations"]["partial"]
        assert observation["blind_id"] == blind_id and observation["label"] == "unjudgeable"
        assert {slot: r["label"] for slot, r in observation["ratings"].items()} == {
            "A": "changed",
            "B": "preserved",
        }


@pytest.mark.parametrize(
    ("cells", "error"),
    [
        ([], "nonempty"),
        ("en-q6", "list"),
        (["en-q6", None], "list"),
        (["en-q6", "zh-q5", "en-q6"], "distinct"),
        (["en", "zh-q5"], "model/language"),
        (["en-", "zh-q5"], "model/language"),
        (["en-unknown", "zh-q5"], "model/language"),
        (["ru-q6", "zh-q5"], "model/language"),
        (["zh-q5", "zh-q6"], "manifest"),
        (["en-q6", "zh-q5", "ja-q6"], "manifest"),
        (["en-q6", "zh-q5"], "Unexpected primary cell: zh-qwen-q6"),
        (["en-q6", "zh-q5", "zh-qwen-q6", "zh-nano"], "Missing primary cells"),
    ],
)
def test_subset_export_rejects_invalid_inventory(tmp_path, cells, error):
    results, protocol, review = make_review(tmp_path, subset=SUBSET)
    spec = json.loads(protocol.read_bytes())
    spec["expected_cells"] = cells
    protocol.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        meaning_review(results, protocol, review, export=True)
    assert not review.exists()


def test_schema_one_still_rejects_a_consistent_subset(tmp_path):
    results, protocol, review = make_review(tmp_path, subset=SUBSET)
    spec = json.loads(protocol.read_bytes())
    spec["schema_version"] = 1
    protocol.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="four manifests and six distinct primary cells"):
        meaning_review(results, protocol, review, export=True)


def test_subset_excludes_language_not_supported_by_the_frozen_alias(tmp_path):
    results, protocol, review = make_review(tmp_path, subset=SUBSET)
    config = tmp_path / "frozen-models.json"
    models = json.loads(config.read_bytes())
    models["models"]["q6"]["languages"] = ["zh"]
    config.write_text(json.dumps(models), encoding="utf-8")
    spec = json.loads(protocol.read_bytes())
    spec["execution"]["model_config"] = file_spec(config)
    protocol.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported frozen model/language.*en-q6"):
        meaning_review(results, protocol, review, export=True)


@pytest.mark.parametrize("mismatch", ["resolved model", "actual weights", "language", "row"])
def test_subset_export_binds_every_primary_row_and_model(tmp_path, mismatch):
    results, protocol, review = make_review(tmp_path, subset=SUBSET)
    path = results / "zh-q5-primary-meta.json"
    meta = json.loads(path.read_bytes())
    if mismatch == "resolved model":
        meta["model"] = json.loads((tmp_path / "frozen-models.json").read_bytes())["models"]["q6"]
    elif mismatch == "actual weights":
        meta["verified_artifacts"][0]["sha256"] = hashlib.sha256(b"other").hexdigest()
    elif mismatch == "language":
        meta["settings"]["language"] = "en"
    else:
        primary = results / "zh-q5-primary.jsonl"
        rows = [json.loads(line) for line in primary.read_bytes().splitlines()][1:]
        save_lines(primary, rows)
        meta["rows"] = meta["completed_rows"] = len(rows)
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="evidence mismatch|cell/manifest mismatch"):
        meaning_review(results, protocol, review, export=True)


@pytest.mark.parametrize("slot", ["A", "B"])
def test_subset_import_rejects_settings_not_frozen_for_either_slot(tmp_path, slot):
    results, protocol, review = make_review(tmp_path, subset=SUBSET)
    meaning_review(results, protocol, review, export=True)
    fill_ratings(review, protocol)
    path = review / f"ratings-{slot}.header.json"
    header = json.loads(path.read_bytes())
    header["settings"] = {}
    path.write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(ValueError, match=f"Invalid evaluator provenance for slot {slot}"):
        meaning_review(results, protocol, review, export=False)
