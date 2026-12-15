from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.photo.capture import BudgetExceeded, Ledger
from benchmarks.photo.common import ledger_state, sha256_file, write_json
from benchmarks.photo.parse import parse_round
from benchmarks.photo.render import render_round
from benchmarks.photo.replay import ReplayConnection, replay_round
from benchmarks.photo.review import blind_summary, review_round, review_summary_round
from puripuly_heart.core.photo.lifecycle import PhotoRoute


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


def test_replay_stages_send_zero_provider_requests(tmp_path, monkeypatch):
    def fail_provider(*args, **kwargs):
        raise AssertionError("provider connection requested outside capture")

    monkeypatch.setattr("benchmarks.photo.capture.make_connection", fail_provider)
    for target in (
        "puripuly_heart.providers.photo.make_photo_connection",
        "puripuly_heart.providers.photo.GooglePhotoConnection.__init__",
        "puripuly_heart.providers.photo.OpenAIPhotoConnection.__init__",
        "puripuly_heart.providers.photo.LunaPhotoConnection.__init__",
        "puripuly_heart.providers.photo.RelayPhotoConnection.__init__",
        "puripuly_heart.providers.photo_custom.CustomPhotoConnection.__init__",
        "puripuly_heart.providers.photo_custom.PhotoChatClient.__init__",
        "puripuly_heart.core.chatgpt.session.ChatGptSession.__init__",
    ):
        monkeypatch.setattr(target, fail_provider)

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

    async def collect():
        connection = ReplayConnection(raw)
        await connection.preopen()
        events = [event async for event in connection.stream(None, "ko")]
        await connection.close()
        return events

    events = asyncio.run(collect())
    assert [type(event).__name__ for event in events] == [
        "PhotoRequestSent",
        "PhotoTextDelta",
        "PhotoStreamCompleted",
    ]

    class FakeBridge:
        def __init__(self, export_dir):
            self.ready = asyncio.Event()
            self.receipts = []
            self.export_dir = export_dir

        def send(self, payload):
            if payload.get("type") != "photo_debug_export":
                return False
            label = payload["label"]
            (self.export_dir / f"{label}.png").write_bytes(b"exported")
            write_json(
                self.export_dir / f"{label}.json",
                {"blocks": [{"block_id": 0}]},
            )
            return True

    class FakeLifecycle:
        def __init__(self, bridge):
            self.bridge = bridge
            self.snapshot = {"photo": None, "revision": 0}

        def pull(self, photo_id, reason):
            self.snapshot = {
                "photo": {
                    "photo_id": photo_id,
                    "phase": "completed",
                    "blocks": [{"block_id": 0}],
                    "failure_code": None,
                },
                "revision": 1,
            }
            self.bridge.receipts.append({"photo_id": photo_id, "revision": 1, "block_count": 1})
            return True

    class FakeSupervisor:
        last_exit_code = 0
        last_shutdown_acknowledged = True

    class FakeOwner:
        def __init__(self, **kwargs):
            self.resolve_route = kwargs["resolve_route"]
            self.bridge = FakeBridge(Path(kwargs["runner"].export_dir))
            self.lifecycle = FakeLifecycle(self.bridge)
            self.supervisor = FakeSupervisor()

        async def start(self):
            route = await self.resolve_route()
            assert isinstance(route, PhotoRoute)
            connection = route.connect("benchmark-replay")
            assert isinstance(connection, ReplayConnection)
            await connection.close()
            self.bridge.ready.set()
            self.lifecycle.snapshot = {
                "photo": {"photo_id": "offer", "phase": "offering", "blocks": []},
                "revision": 0,
            }

        async def close(self):
            return None

    monkeypatch.setattr("benchmarks.photo.replay.PhotoApplicationOwner", FakeOwner)
    monkeypatch.setattr("benchmarks.photo.replay.BLOCK_FADE_WAIT_MS", 0)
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
