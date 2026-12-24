from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import pytest

from benchmarks.photo.capture import BudgetExceeded, Ledger
from benchmarks.photo.common import ledger_state, sha256_file, write_json
from benchmarks.photo.core import Core
from benchmarks.photo.parse import analyze_arm_case, parse_round
from benchmarks.photo.render import render_round
from benchmarks.photo.replay import RecordedServer, replay_round
from benchmarks.photo.review import blind_summary, review_round, review_summary_round
from tests.release_evidence.photo.conftest import block


def test_budget_ledger_refuses_request_beyond_limit(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path, max_requests=1)
    request_id = ledger.reserve("arm", "C001")
    ledger.finish(request_id, "arm", "C001", status="failed", error_code="photo_timeout")
    assert ledger.count() == 1
    with pytest.raises(BudgetExceeded):
        ledger.reserve("arm", "C002")
    assert ledger.count() == 1
    events = ledger.events()
    assert [event["event"] for event in events] == ["start", "finish"]
    reopened = Ledger(path, max_requests=1)
    with pytest.raises(BudgetExceeded):
        reopened.reserve("arm", "C002")
    events = reopened.events()
    assert len(events) == 2
    assert not any(event.get("case") == "C002" for event in events)


def test_replay_stages_send_zero_provider_requests(tmp_path, monkeypatch, reader):
    def fail_provider(*args, **kwargs):
        raise AssertionError("a service was asked outside capture")

    monkeypatch.setattr("benchmarks.photo.capture.Core", fail_provider)

    round_dir = tmp_path / "round"
    round_dir.mkdir()
    source = tmp_path / "source.png"
    source.write_bytes(b"synthetic-source")
    write_json(
        round_dir / "selection.json",
        {
            "manifest_version": 1,
            "selected": [
                {
                    "id": "C001",
                    "set": "core",
                    "type": "poster-event",
                    "source_language": "ja",
                    "target_language": "ko",
                    "orientation": "landscape",
                    "width": 32,
                    "height": 18,
                    "sha256": sha256_file(source),
                    "path": str(source),
                    "working_size": [32, 18],
                }
            ],
            "counts": {"total": 1},
        },
    )
    renderers = {}
    for name in ("baseline", "candidate"):
        folder = tmp_path / name
        folder.mkdir()
        renderer = folder / "PuriPulyHeartOverlay.exe"
        renderer.write_bytes(b"synthetic")
        model = folder / "model.onnx"
        model.write_bytes(b"synthetic")
        renderers[name] = (str(renderer), str(model))
    write_json(
        round_dir / "study.json",
        {
            "arms": {"arm": {"provider": "gemini", "prompt": {"layout": True, "font": True}}},
            "variants": {
                name: {
                    "renderer": renderers[name][0],
                    "blocks": "arm",
                    "model_path": renderers[name][1],
                }
                for name in ("baseline", "candidate")
            },
            "baseline": "baseline",
        },
    )
    ledger_path = round_dir / "capture" / "ledger.jsonl"
    ledger = Ledger(ledger_path, max_requests=1)
    request_id = ledger.reserve("arm", "C001")
    ledger.finish(request_id, "arm", "C001", status="completed")
    raw = {
        "arm": "arm",
        "case": "C001",
        "provider": "gemini",
        "requested_model": "synthetic-model",
        "target_language": "ko",
        "google": True,
        "coordinates": None,
        "sent_t": 1000.0,
        "finished_t": 1001.5,
        "status": "completed",
        "error_code": None,
        "usage": {"input_tokens": 5, "output_tokens": 7},
        "model": "synthetic-model",
        "deltas": [
            {
                "t": 1001.0,
                "text": '{"blocks":[{"box_2d":[100,100,400,400],"source":"Hello",'
                '"layout":"center","font":"round","translation":"안녕"}]}',
            }
        ],
    }
    write_json(round_dir / "capture" / "arms" / "arm" / "C001.json", raw)
    initial_ledger = ledger_state(round_dir)
    hello = block(0, [3.2, 1.8, 12.8, 7.2], "Hello", "안녕", layout="center", font="round")
    reader([raw["deltas"][0]["text"]], [(0, "center", "round")], [hello])

    def fake_digest(path):
        data = Path(path).read_bytes()
        return {
            "width": 32,
            "height": 18,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def fake_render_job(runtime, job, stage_dir):
        variant = runtime["renderer"].parent.name
        (stage_dir / "original.png").write_bytes(b"original")
        (stage_dir / "erased.png").write_bytes(b"erased")
        composite = b"baseline-composite" if variant == "baseline" else b"candidate-composite"
        (stage_dir / "composite.png").write_bytes(composite)
        metadata = {
            "blocks": [
                {
                    "block_id": 0,
                    "kept": False,
                    "kind": "Horizontal",
                    "font": {"family": "Synthetic", "source": "Bundled"},
                    "selected_size": 12.0 if variant == "baseline" else 13.0,
                    "angle_degrees": 0.0,
                    "collision": False,
                    "region_overflow": False,
                    "typeset_ms": 1.0,
                    "erase_ms": 1.0,
                    "mask_ms": 1.0,
                }
            ],
            "erased_gpu_ms": 0.1,
            "composition_gpu_ms": 0.2,
            "offline_artifact_wall_ms": 10.0,
            "gpu_timing_valid": True,
        }
        return metadata, 11.0

    monkeypatch.setattr("benchmarks.photo.render._render_job", fake_render_job)
    monkeypatch.setattr("benchmarks.photo.render.image_digest", fake_digest)
    monkeypatch.setattr(
        "benchmarks.photo.render.pixel_identity",
        lambda path: ((32, 18), fake_digest(path)["sha256"]),
    )
    parsed = parse_round(round_dir)
    assert parsed["arms"]["arm"]["parse_valid"] == 1
    assert ledger_state(round_dir) == initial_ledger
    rendered = render_round(round_dir, blind=True)
    assert rendered["summary"]["changed_counts"] == {"candidate": 1}
    assert rendered["ledger"]["unchanged"] is True
    assert rendered["results_path"]
    assert ledger_state(round_dir) == initial_ledger
    page = review_round(round_dir)
    assert page["changed_cases"] == 1
    assert page["unchanged_cases"] == 0
    assert Path(page["page"]).is_file()
    assert ledger_state(round_dir) == initial_ledger
    results = json.loads((round_dir / "render" / "results.json").read_text(encoding="utf-8"))
    judgments_path = tmp_path / "judgments.json"
    write_json(
        judgments_path,
        {
            "run": results["run"],
            "baseline": "baseline",
            "candidate": "candidate",
            "cases": [{"id": "C001", "verdict": "+", "note": "synthetic"}],
        },
    )
    summary = review_summary_round(round_dir, judgments_path)
    assert summary["improved"] == 1
    assert summary["changed_cases"] == 1
    assert summary["ledger"]["unchanged"] is True
    assert ledger_state(round_dir) == initial_ledger
    export_path = tmp_path / "export.json"
    baseline_slot = next(
        index
        for index, members in enumerate(results["cases"][0]["groups"])
        if "baseline" in members
    )
    write_json(
        export_path,
        {
            "run": results["run"],
            "index": 0,
            "revealed": True,
            "votes": [{"pick": [baseline_slot], "note": ""}],
        },
    )
    blind = blind_summary(export_path, round_dir=round_dir)
    assert blind["first_place"]["baseline"] == 1
    assert blind["no_difference"] == 0
    assert blind["all_poor"] == 0
    assert blind["ledger"]["unchanged"] is True
    assert ledger_state(round_dir) == initial_ledger

    with RecordedServer(
        {**raw, "finished_t": 1000.2, "deltas": [{**raw["deltas"][0], "t": 1000.1}]}
    ) as server:
        asked = urllib.request.Request(f"{server.url}/chat/completions", data=b"{}")
        with urllib.request.urlopen(asked, timeout=10) as answer:
            lines = answer.read().decode("utf-8").split("\n\n")
    chunks = [json.loads(line.removeprefix("data: "))["choices"][0] for line in lines[:2]]
    assert [chunk["delta"].get("content") for chunk in chunks] == [raw["deltas"][0]["text"], None]
    assert [chunk["finish_reason"] for chunk in chunks] == [None, "stop"]
    assert lines[2:] == ["data: [DONE]", ""]

    def fake_app(case, runtime, answer, block_count, export_dir, *, contour):
        assert (answer, block_count, contour) == (raw, 1, False)
        assert runtime["renderer"].parent.name == "candidate"
        export_dir.mkdir(parents=True)
        (export_dir / "app.png").write_bytes(b"exported")
        return {
            "phase": "completed",
            "snapshot_block_count": 1,
            "exported_block_count": 1,
            "shutdown": {"last_exit_code": 0, "shutdown_acknowledged": True},
        }

    monkeypatch.setattr("benchmarks.photo.replay.run_in_app", fake_app)
    monkeypatch.setattr("benchmarks.photo.replay.image_digest", fake_digest)
    monkeypatch.setattr(
        "benchmarks.photo.replay._compare_images",
        lambda app_path, offline_path: {
            "identical": True,
            "offline_size": [32, 18],
            "app_size": [32, 18],
            "difference": {"pixels": 0, "bbox": None, "dimensions_match": True},
        },
    )
    replayed = replay_round(round_dir, variant="candidate", cases=["C001"])
    assert replayed["identical"] == 1
    assert replayed["different"] == 0
    assert replayed["results"][0]["accepted_block_count"] == 1
    assert replayed["results"][0]["response_block_count"] == 1
    assert replayed["ledger"]["unchanged"] is True
    assert ledger_state(round_dir) == initial_ledger


@pytest.mark.skipif(
    not os.environ.get("PHOTO_CORE_EXECUTABLE"),
    reason="PHOTO_CORE_EXECUTABLE must name a built PuriPulyHeartCore.exe",
)
def test_core_reads_boxes_masks_and_broken_answers():
    case = {"id": "C001", "width": 1280, "height": 720, "path": "photo.png"}
    fields = '"source":"Hello","layout":"left","font":"hand","translation":"안녕"}]}'
    answers = {
        "box": ['{"blocks":[{"box_2d":[100,', f"200,300,400],{fields}"],
        "mask": ['{"blocks":[{"ma', f'sk":[[200,100],[400,150],[300,300]],{fields}'],
        "cut": [f'{{"blocks":[{{"box_2d":[100,200,300,400],{fields[:-2]}'],
    }
    results = {}
    with Core() as core:
        for name, texts in answers.items():
            raw = {
                "google": True,
                "sent_t": 1.0,
                "deltas": [{"t": 2.0 + at, "text": text} for at, text in enumerate(texts)],
            }
            results[name], _ = analyze_arm_case(core, raw, case, contour=name == "mask")
    want = [block(0, [256.0, 72.0, 512.0, 216.0], "Hello", "안녕", layout="left", font="hand")]
    assert results["box"]["blocks"] == results["mask"]["blocks"] == want
    assert results["mask"]["events"][0]["contour"] == [[200, 100], [400, 150], [300, 300]]
    assert results["box"]["time_to_first_block_ms"] == 2000.0
    assert results["cut"]["blocks"] == []
    assert results["cut"]["parse_error"] == "photo_parse_failed"
