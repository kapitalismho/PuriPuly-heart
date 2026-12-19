import copy
import json
import shutil
from pathlib import Path

import pytest

from benchmarks.asr import judge

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "benchmarks/asr/judge"
MODEL = "meta/muse-ember-1.1"
CANONICAL = "meta/muse-ember-1.1-20261208"
REFERENCE = "明日は三時ですか?"
HYPOTHESIS = "明日は3時ですか?"
JUDGMENT = {
    "meaning": {
        "reason": "The time and question are preserved.",
        "error_categories": [],
        "label": "preserved",
    },
    "punctuation": {
        "reason": "The question ending is acceptable.",
        "error_categories": [],
        "label": "acceptable",
    },
}
CARD = {
    "language": "ja",
    "clean_id": "c1",
    "cohort": "conversation",
    "reference": REFERENCE,
    "reference_sha256": judge.digest(REFERENCE.encode()),
    "meaning_status": "clear",
    "meaning_note": "The reference asks whether it is three o'clock.",
    "punctuation_status": "assessable",
    "punctuation_note": "A question mark is acceptable.",
}


def model_entry():
    return {
        "id": MODEL,
        "canonical_slug": CANONICAL,
        "reasoning": {"supported_efforts": ["max", "high"]},
        "pricing": {"prompt": "0.00000007", "completion": "0.00000035"},
    }


def endpoints_entry():
    return {
        "id": MODEL,
        "endpoints": [
            {
                "tag": "meta",
                "provider_name": "Meta",
                "supported_parameters": [
                    "max_tokens",
                    "reasoning",
                    "response_format",
                    "structured_outputs",
                ],
                "max_completion_tokens": 32768,
            }
        ],
    }


def success_response(number, *, provider="Meta", model=MODEL, judgment=None):
    return {
        "id": f"response-{number}",
        "provider": provider,
        "model": model,
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 40,
            "cost": 0.00002,
            "completion_tokens_details": {"reasoning_tokens": 8},
        },
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(judgment or JUDGMENT, ensure_ascii=False),
                    "reasoning": "Checked meaning and punctuation.",
                },
            }
        ],
    }


class FakeTransport:
    def __init__(self, responses=None, *, api_key=None):
        self.responses = list(responses or [])
        self.api_key = api_key
        self.posts = []
        self.requests = 0

    def get(self, url, *, authorized=False):
        if url == judge.MODELS_URL:
            data = [model_entry()]
        elif url.endswith("/endpoints"):
            data = endpoints_entry()
        elif url == judge.KEY_URL:
            data = {
                "is_free_tier": False,
                "limit": None,
                "limit_remaining": None,
                "free_model_daily_requests": {},
            }
        else:
            raise AssertionError(url)
        return 200, {}, json.dumps({"data": data}).encode()

    def post(self, url, body):
        self.posts.append(json.loads(body))
        self.requests += 1
        if self.responses:
            response = self.responses.pop(0)
            if callable(response):
                response = response(self.requests, json.loads(body))
            if isinstance(response, tuple):
                return response
            return 200, {}, json.dumps(response).encode()
        return 200, {}, json.dumps(success_response(self.requests)).encode()


def make_protocol(tmp_path):
    shutil.copytree(ASSETS, tmp_path / "judge")
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/ja.jsonl").write_text(
        json.dumps({"id": "c1", "language": "ja", "variant": "clean"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "inputs/cards-ja.jsonl").write_text(
        json.dumps(CARD, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    shutil.copyfile(ROOT / "benchmarks/asr/models.json", tmp_path / "models.json")
    protocol_path = tmp_path / "protocol.json"
    judge.freeze(ASSETS / "protocol-ja.template.json", protocol_path)
    return protocol_path, json.loads(protocol_path.read_bytes())


def make_pack(tmp_path, protocol_path):
    protocol_hash = judge.digest(protocol_path.read_bytes())
    item = judge.blind_item("ja", REFERENCE, CARD, HYPOTHESIS)
    data = (json.dumps(item, ensure_ascii=False) + "\n").encode()
    review = tmp_path / "review"
    review.mkdir()
    (review / "blind.jsonl").write_bytes(data)
    (review / "pack.json").write_text(
        json.dumps(
            {
                "protocol_sha256": protocol_hash,
                "blind_format": judge.BLIND_FORMAT,
                "pack_sha256": judge.digest(data),
                "items": 1,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return review, item


def run_once(tmp_path, protocol_path, review, cache, transport):
    return judge.run(
        protocol_path,
        review,
        cache,
        transport=transport,
        interval=0,
        sleep=lambda _: None,
    )


def test_freeze_binds_assets_and_paid_route_and_settings_are_data(tmp_path):
    protocol_path, protocol = make_protocol(tmp_path)
    assert protocol["judge"]["model"] == MODEL
    assert protocol["judge"]["provider"] == {
        "only": ["meta"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert protocol["judge"]["reasoning"] == {"effort": "max"}
    assert protocol["judge"]["max_tokens"] == 32768
    assert protocol["manifests"]["ja"]["sha256"] == judge.digest(
        (tmp_path / "inputs/ja.jsonl").read_bytes()
    )
    modified = copy.deepcopy(protocol)
    modified["judge"]["reasoning"]["effort"] = "high"
    modified["judge"]["model"] = "meta/another-model"
    loaded = judge.load_judge(modified, tmp_path)
    assert loaded.reasoning == {"effort": "high"}
    assert loaded.model == "meta/another-model"
    (tmp_path / "judge/prompt.md").write_text("changed prompt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen file hash mismatch"):
        judge.load_judge(protocol, tmp_path)


def test_request_uses_frozen_settings_and_paid_model_fields(tmp_path):
    protocol_path, _ = make_protocol(tmp_path)
    review, item = make_pack(tmp_path, protocol_path)
    transport = FakeTransport()
    record = run_once(tmp_path, protocol_path, review, tmp_path / "cache", transport)
    assert record["status"] == "complete" and record["complete_quality_evaluation"]
    assert len(transport.posts) == 2
    request = transport.posts[0]
    assert set(request) == {
        "model",
        "messages",
        "reasoning",
        "provider",
        "response_format",
        "max_tokens",
    }
    assert request["model"] == MODEL
    assert request["reasoning"] == {"effort": "max"}
    assert request["provider"] == {
        "only": ["meta"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert request["max_tokens"] == 32768
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True
    request_text = json.dumps(request, ensure_ascii=False)
    assert "c1" not in request_text and "blind_id" not in request_text
    assert "ja-parakeet" not in request_text and "elapsed_ms" not in request_text
    assert transport.posts[0] == transport.posts[1]


def test_ab_slots_cache_resume_and_corruption_protection(tmp_path):
    protocol_path, protocol = make_protocol(tmp_path)
    review, item = make_pack(tmp_path, protocol_path)
    cache_root = tmp_path / "cache"
    transport = FakeTransport()
    record = run_once(tmp_path, protocol_path, review, cache_root, transport)
    assert record["http_attempts"] == 2
    loaded = judge.load_judge(protocol, tmp_path)
    found = judge.judgments(cache_root, loaded, [item])[item["blind_id"]]
    assert set(found) == {"A", "B"}
    assert all(entry["status"] == "ok" for entry in found.values())
    assert found["A"]["key"] != found["B"]["key"]
    assert found["A"]["response_id"] != found["B"]["response_id"]
    entries = sorted((cache_root / "entries").glob("*.json"))
    assert len(entries) == 2

    resumed_transport = FakeTransport()
    resumed = run_once(tmp_path, protocol_path, review, cache_root, resumed_transport)
    assert resumed["http_attempts"] == 0 and resumed_transport.posts == []
    assert resumed["pending_before"] == 0 and resumed["status"] == "complete"

    first = entries[0]
    entry = json.loads(first.read_bytes())
    entry["slot"] = "B" if entry["slot"] == "A" else "A"
    first.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(ValueError, match="cache entry does not match"):
        judge.judgments(cache_root, loaded, [item])


def test_shared_response_id_and_judge_failure_are_not_completed_quality(tmp_path):
    protocol_path, protocol = make_protocol(tmp_path)
    review, item = make_pack(tmp_path, protocol_path)
    loaded = judge.load_judge(protocol, tmp_path)
    cache_root = tmp_path / "cache-failure"
    transport = FakeTransport(
        responses=[
            success_response(
                1,
                model=MODEL,
            )
        ]
    )
    # First response is valid; the second slot returns a truncated completion.
    transport.responses = [
        lambda number, body: success_response(number),
        lambda number, body: {
            **success_response(number),
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": '{"meaning":', "reasoning": None},
                }
            ],
        },
    ]
    record = run_once(tmp_path, protocol_path, review, cache_root, transport)
    assert record["pending_after"] == 0
    assert record["status"] == "settled_with_failures"
    assert not record["complete_quality_evaluation"]
    assert record["terminal_judge_failures"] == 1
    found = judge.judgments(cache_root, loaded, [item])[item["blind_id"]]
    assert sorted(entry["status"] for entry in found.values()) == ["judge_failure", "ok"]
    entries = list((cache_root / "entries").glob("*.json"))
    assert len(entries) == 2
    for entry_path in entries:
        entry = json.loads(entry_path.read_bytes())
        entry["response_id"] = "shared-response"
        entry_path.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(ValueError, match="share response id"):
        judge.judgments(cache_root, loaded, [item])


def test_wrong_route_stops_without_caching_a_judgment(tmp_path):
    protocol_path, _ = make_protocol(tmp_path)
    review, _ = make_pack(tmp_path, protocol_path)
    transport = FakeTransport(
        responses=[success_response(1, provider="Google Vertex", model="meta/other")]
    )
    record = run_once(tmp_path, protocol_path, review, tmp_path / "cache-wrong", transport)
    assert record["stop"]["reason"] == "wrong_route"
    assert record["pending_after"] == 2
    assert not list((tmp_path / "cache-wrong/entries").glob("*.json"))


def test_snapshot_problems_reject_route_changes_and_missing_requirements(tmp_path):
    protocol_path, protocol = make_protocol(tmp_path)
    loaded = judge.load_judge(protocol, tmp_path)
    metadata = {
        "model": model_entry(),
        "endpoints": endpoints_entry(),
    }
    assert judge.snapshot_problems(metadata, loaded) == []
    cases = []
    bad = copy.deepcopy(metadata)
    bad["model"]["canonical_slug"] = "meta/other"
    cases.append(bad)
    bad = copy.deepcopy(metadata)
    bad["endpoints"]["endpoints"][0]["tag"] = "google-vertex/global"
    bad["endpoints"]["endpoints"][0]["provider_name"] = "Google"
    cases.append(bad)
    bad = copy.deepcopy(metadata)
    bad["endpoints"]["endpoints"][0]["supported_parameters"].remove("response_format")
    cases.append(bad)
    bad = copy.deepcopy(metadata)
    bad["endpoints"]["endpoints"][0]["max_completion_tokens"] = 100
    cases.append(bad)
    bad = copy.deepcopy(metadata)
    bad["model"]["reasoning"]["supported_efforts"] = ["high"]
    cases.append(bad)
    bad = copy.deepcopy(metadata)
    bad["model"] = None
    cases.append(bad)
    for case in cases:
        assert judge.snapshot_problems(case, loaded)
