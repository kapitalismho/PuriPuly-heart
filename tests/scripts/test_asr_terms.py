import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.asr import judge, terms

ROOT = Path(__file__).resolve().parents[2]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def primary_result(
    directory,
    name,
    cell,
    model,
    rows,
    *,
    hints=None,
    inputs_sha256=None,
    model_config_sha256=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / f"{name}-primary.jsonl", rows)
    metadata = {
        "cell": cell,
        "model": model,
        "hints": hints or {"mode": "none", "supported": True, "entries": 0},
        "rows": len(rows),
        "completed_rows": len(rows),
    }
    if inputs_sha256 is not None:
        metadata["inputs_sha256"] = inputs_sha256
    if model_config_sha256 is not None:
        metadata["model_config_sha256"] = model_config_sha256
    (directory / f"{name}-primary-meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False),
        encoding="utf-8",
    )


def test_fixture_accounting_hints_and_cards_are_pinned_text():
    fixture = terms.load_fixture()
    assert len(fixture) == 80
    assert len({row["id"] for row in fixture}) == 80
    groups = {}
    categories = {}
    for row in fixture:
        groups.setdefault(row["id"][:2], []).append(row)
        categories[row["category"]] = categories.get(row["category"], 0) + 1
        assert row["target"] in row["reference"]
        assert row["target"] in row["accepted"]
    assert len(groups) == 40
    assert all(len(rows) == 2 for rows in groups.values())
    assert categories == {"avatar": 16, "user": 12, "vrchat": 30, "gear": 22}
    hints = terms.load_hints()
    assert len(hints) == 41
    assert hints["桔梗"] == ["ききょう"]
    assert terms.load_hints()["VRChat"] == ["ぶいあーるちゃっと"]
    assert all(terms.card_for(row)["reference_sha256"] for row in fixture)
    card = terms.card_for(next(row for row in fixture if row["id"] == "14a"))
    assert "？" in card["punctuation_note"] and "。" in card["punctuation_note"]
    assert card["meaning_status"] == "clear"
    assert card["punctuation_status"] == "assessable"
    assert "VRChat" in json.dumps(
        [terms.card_for(row) for row in fixture if row["target"] == "VRChat"],
        ensure_ascii=False,
    )


def test_tts_sentence_applies_recipe_substitutions_and_fixture_rejects_damage(tmp_path):
    recipe = terms.load_recipe()
    fixture = terms.load_fixture()
    converted = next(row for row in fixture if row["target"] == "VRChat")
    assert terms.tts_sentence(converted, recipe) == converted["reference"].replace(
        "VRChat", "ブイアールチャット"
    )
    broken = tmp_path / "broken.jsonl"
    write_jsonl(broken, fixture[:-1])
    with pytest.raises(ValueError, match="80 distinct rows"):
        terms.load_fixture(broken)
    duplicate = fixture[:-1] + [fixture[0]]
    write_jsonl(broken, duplicate)
    with pytest.raises(ValueError, match="80 distinct rows"):
        terms.load_fixture(broken)
    missing_target = {**fixture[0], "reference": "ない用語の文"}
    write_jsonl(broken, [missing_target, *fixture[1:]])
    with pytest.raises(ValueError, match="Invalid term fixture row"):
        terms.load_fixture(broken)


def test_term_classification_and_exact_sign_test():
    assert terms.classify_term("桔梗が好き", ["桔梗"], ["ききょう"]) == "exact"
    assert terms.classify_term("ききょうが好き", ["桔梗"], ["ききょう"]) == "sound_alike"
    assert terms.classify_term("キキョウが好き", ["桔梗"], ["ききょう"]) == "sound_alike"
    assert terms.classify_term("西瓜が好き", ["桔梗"], ["ききょう"]) == "miss"
    assert terms.sign_test(0, 0) == 1.0
    assert terms.sign_test(5, 0) == pytest.approx(2 / 32)
    assert terms.sign_test(0, 5) == pytest.approx(2 / 32)
    assert terms.sign_test(3, 1) == terms.sign_test(1, 3)
    assert terms.sign_test(4, 0) < terms.sign_test(3, 0)


def test_term_group_scoring_counts_every_sentence_once():
    fixture = terms.load_fixture()
    hints = terms.load_hints()
    rows = [
        {"id": row["id"], "status": "ok", "text": row["accepted"][0]}
        for row in fixture
    ]
    groups = terms.term_group_scores(rows, fixture, hints)
    assert len(groups) == 40
    assert all(len(values) == 2 for values in groups.values())
    assert all(status == "exact" for values in groups.values() for status in values.values())
    rows[0]["text"] = "別の文"
    groups = terms.term_group_scores(rows, fixture, hints)
    assert groups["01"]["01a"] == "miss"
    rows[0]["status"] = "failed"
    assert terms.term_group_scores(rows, fixture, hints)["01"]["01a"] == "miss"


def test_term_score_command_reports_counts_categories_and_sign_test(tmp_path):
    fixture = terms.load_fixture()
    hints = terms.load_hints()
    results = tmp_path / "results"
    exact_rows = [
        {"id": row["id"], "language": "ja", "status": "ok", "text": row["accepted"][0]}
        for row in fixture
    ]
    missing_rows = [
        {"id": row["id"], "language": "ja", "status": "ok", "text": "別の文"}
        for row in fixture
    ]
    primary_result(
        results, "ja-test", "ja-test", {"adapter": "worker", "model_id": "test"}, exact_rows
    )
    primary_result(
        results, "ja-miss", "ja-miss", {"adapter": "worker", "model_id": "miss"}, missing_rows
    )
    output = tmp_path / "term-score.json"
    terms.command_score(
        SimpleNamespace(
            fixture=terms.DEFAULT_FIXTURE,
            hints=terms.DEFAULT_HINTS,
            results=results,
            output=output,
            compare=[("ja-test", "ja-miss")],
        )
    )
    summary = json.loads(output.read_bytes())
    assert summary["cells"]["ja-test"]["model"] == "test"
    assert summary["cells"]["ja-test"]["counts"] == {
        "exact": 80,
        "sound_alike": 0,
        "miss": 0,
    }
    assert summary["cells"]["ja-miss"]["counts"]["miss"] == 80
    assert summary["cells"]["ja-test"]["categories"]["avatar"]["total"] == 16
    assert summary["cells"]["ja-test"]["categories"]["vrchat"]["total"] == 30
    paired = summary["paired"][0]
    assert paired["baseline"] == "ja-test" and paired["candidate"] == "ja-miss"
    assert paired["groups"] == 40 and paired["losses"] == 40 and paired["wins"] == 0
    assert paired["sign_test_two_sided_p"] < 0.001


def test_side_effect_reports_changed_rows_and_inserted_terms(tmp_path):
    fixture = terms.load_fixture()
    baseline = tmp_path / "baseline"
    side = tmp_path / "side"
    base_rows = [
        {
            "id": row["id"],
            "language": "ja",
            "variant": "clean",
            "path": f"audio/{row['id']}.wav",
            "sha256": terms.digest_bytes(row["id"].encode()),
            "duration_s": 1.0,
            "reference": "変更前の文",
            "reference_sha256": terms.digest_bytes("変更前の文".encode()),
            "status": "ok",
            "text": "変更前の文",
        }
        for row in fixture
    ]
    side_rows = [dict(row) for row in base_rows]
    side_rows[0]["text"] = "変更前の文 桔梗"
    side_rows[1]["text"] = "変更前の文"
    kanaria = {"adapter": "worker", "model_id": "kanaria-v1.0-ja-q8"}
    primary_result(baseline, "ja-kanaria-ja", "ja-kanaria-ja", kanaria, base_rows)
    primary_result(
        side,
        "ja-kanaria-ja-hints-reading",
        "ja-kanaria-ja-hints-reading",
        kanaria,
        side_rows,
        hints={"mode": "reading", "supported": True, "entries": 41},
    )
    output = tmp_path / "side-effect.json"
    terms.command_side_effect(
        SimpleNamespace(
            hints=terms.DEFAULT_HINTS,
            baseline=baseline,
            side=side,
            output=output,
        )
    )
    report = json.loads(output.read_bytes())
    assert report["clean_rows"] == 80
    profile = report["profiles"]["ja-kanaria-ja-hints-reading"]
    assert profile["model"] == "kanaria-ja"
    assert profile["changed"] == 1
    assert profile["changed_ids"] == [fixture[0]["id"]]
    assert report["inserted_terms"] == [{"id": fixture[0]["id"], "surface": "桔梗"}]
    assert report["inserted_terms"][0]["surface"] in terms.load_hints()
    side_rows[2]["sha256"] = terms.digest_bytes(b"different audio")
    primary_result(
        side,
        "ja-kanaria-ja-hints-reading",
        "ja-kanaria-ja-hints-reading",
        kanaria,
        side_rows,
        hints={"mode": "reading", "supported": True, "entries": 41},
    )
    with pytest.raises(ValueError, match="Source binding differs"):
        terms.command_side_effect(
            SimpleNamespace(
                hints=terms.DEFAULT_HINTS,
                baseline=baseline,
                side=side,
                output=tmp_path / "side-effect-mismatch.json",
            )
        )


JUDGE_ITEM = {
    "meaning": {
        "reason": "The statement is preserved.",
        "error_categories": [],
        "label": "preserved",
    },
    "punctuation": {
        "reason": "The punctuation is acceptable.",
        "error_categories": [],
        "label": "acceptable",
    },
}


def test_term_pack_and_judge_summary_enforce_frozen_coverage_and_card_binding(tmp_path):
    root = tmp_path / "round"
    root.mkdir()
    shutil.copytree(ROOT / "benchmarks/asr/judge", root / "judge")
    shutil.copyfile(ROOT / "benchmarks/asr/models.json", root / "models.json")
    reference = "テストです。"
    reference_hash = terms.digest_bytes(reference.encode())
    manifest_rows = [
        {
            "id": clean_id,
            "language": "ja",
            "variant": "clean",
            "path": f"term/{clean_id}.wav",
            "sha256": terms.digest_bytes(f"audio-{clean_id}".encode()),
            "duration_s": 1.0,
            "reference": reference,
            "reference_sha256": reference_hash,
        }
        for clean_id in ("a", "b")
    ]
    terms.write_json_lines(root / "term-inputs/ja.jsonl", manifest_rows)
    cards = [
        {
            "language": "ja",
            "clean_id": clean_id,
            "cohort": "avatar",
            "reference": reference,
            "reference_sha256": reference_hash,
            "meaning_status": "clear",
            "meaning_note": "Keep the statement.",
            "punctuation_status": "assessable",
            "punctuation_note": "A final 。 or an omitted final 。 is acceptable.",
        }
        for clean_id in ("a", "b")
    ]
    cards_path = root / "inputs/cards-ja.jsonl"
    terms.write_json_lines(cards_path, cards)
    template = json.loads(
        (ROOT / "benchmarks/asr/judge/protocol-term-ja.template.json").read_text(
            encoding="utf-8"
        )
    )
    template["expected_cells"] = ["ja-a", "ja-b"]
    template["manifests"] = {"ja": {"path": "term-inputs/ja.jsonl"}}
    template["cards"] = {"path": "inputs/cards-ja.jsonl"}
    template["execution"] = {"model_config": {"path": "models.json"}}
    template["paired_comparisons"] = []
    template_path = root / "template.json"
    template_path.write_text(json.dumps(template), encoding="utf-8")
    protocol_path = root / "protocol.json"
    judge.freeze(template_path, protocol_path)
    manifest_hash = terms.digest_file(root / "term-inputs/ja.jsonl")
    model_hash = terms.digest_file(root / "models.json")

    results = root / "results"

    def write_cell(cell, clean_id, text):
        row = next(row for row in manifest_rows if row["id"] == clean_id)
        primary_result(
            results,
            cell,
            cell,
            {"adapter": "worker", "model_id": clean_id},
            [{**row, "status": "ok", "text": text}],
            inputs_sha256=manifest_hash,
            model_config_sha256=model_hash,
        )

    def pack_args(review):
        return SimpleNamespace(
            protocol=protocol_path,
            cards=cards_path,
            results=results,
            review=review,
            cells=None,
            changed_against=None,
        )

    write_cell("ja-a", "a", "テストです")
    review = root / "review"
    with pytest.raises(ValueError, match="Missing expected result cells"):
        terms.command_pack(pack_args(review))
    write_cell("ja-b", "b", "テストです!")
    terms.command_pack(pack_args(review))
    header = json.loads((review / "pack.json").read_bytes())
    bindings = json.loads((review / "bindings.json").read_bytes())
    assert header["items"] == 2
    assert set(bindings["cells"]) == {"ja-a", "ja-b"}

    protocol = json.loads(protocol_path.read_bytes())
    loaded = judge.load_judge(protocol, root)
    items = terms.json_lines(review / "blind.jsonl")
    cache = root / "cache"
    (cache / "entries").mkdir(parents=True)
    for item in items:
        for slot in judge.SLOTS:
            key = loaded.key(item, slot)
            entry = {
                "cache_format": judge.CACHE_FORMAT,
                "key": key,
                "key_material": loaded.key_material(item, slot),
                "blind_id": item["blind_id"],
                "slot": slot,
                "status": "ok",
                "failure_class": None,
                "judgment": JUDGE_ITEM,
                "usage": {"cost": 0.001},
                "response_id": f"{item['blind_id']}-{slot}",
                "actual_provider": "Meta",
                "actual_model": "meta/muse-ember-1.1",
                "finish_reason": "stop",
                "latency_ms": 1.0,
            }
            (cache / "entries" / f"{key}.json").write_text(
                json.dumps(entry), encoding="utf-8"
            )
    summary_path = root / "judge-summary.json"
    terms.command_judge_summary(
        SimpleNamespace(
            protocol=protocol_path,
            review=review,
            cache=cache,
            output=summary_path,
        )
    )
    summary = json.loads(summary_path.read_bytes())
    assert summary["items"] == 2
    assert summary["calls"]["required_calls"] == 4
    assert summary["calls"]["ok"] == 4
    assert summary["calls"]["spend_usd"] == pytest.approx(0.004)
    assert summary["axes"] == {
        "meaning": {"preserved": 2},
        "punctuation": {"acceptable": 2},
    }
    assert summary["disagreements"] == {}
    assert summary["evaluation"]["status"] == "complete"

    missing_review = root / "missing-review"
    shutil.copytree(review, missing_review)
    incomplete = json.loads((missing_review / "bindings.json").read_bytes())
    del incomplete["cells"]["ja-b"]
    (missing_review / "bindings.json").write_text(
        json.dumps(incomplete), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Blind pack bindings omit expected cells"):
        terms.command_judge_summary(
            SimpleNamespace(
                protocol=protocol_path,
                review=missing_review,
                cache=cache,
                output=root / "missing-summary.json",
            )
        )

    cards[0]["reference"] = "別の文。"
    terms.write_json_lines(cards_path, cards)
    with pytest.raises(ValueError, match="Card reference differs"):
        terms.command_pack(pack_args(root / "card-mismatch-review"))
