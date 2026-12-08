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
