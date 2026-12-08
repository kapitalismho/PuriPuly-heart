import json

import pytest

from benchmarks.asr.score import accuracy, summarize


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


def test_rejects_incomplete_primary_instead_of_scoring_only_survivors(tmp_path):
    (tmp_path / "ko-trial-primary.jsonl").write_text('{"id":"only-survivor"}\n', encoding="utf-8")
    (tmp_path / "ko-trial-primary-meta.json").write_text(
        '{"rows":2,"completed_rows":1}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Incomplete primary results"):
        summarize(tmp_path)
