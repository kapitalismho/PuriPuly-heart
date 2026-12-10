import datetime
import hashlib
import json
import shutil
import sys
import threading
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.asr import judge, runtime_contract
from benchmarks.asr.score import meaning_review, summarize

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "benchmarks/asr/judge"
CELLS = (
    "ja-parakeet-ja-sherpa204",
    "ja-kanaria-q8-greedy",
    "ja-kanaria-q8-beam4",
    "ja-haas-ja-v1-int8",
)
CLEAN = [
    ("c1", "legacy-120", "spk01", "pair01", 1.5, "明日は三時ですか？", "clear", "assessable"),
    ("c2", "legacy-120", "spk02", "pair01", 3.0, "それは知らなかった。", "clear", "assessable"),
    (
        "c3",
        "added-80",
        "spk03",
        "pair02",
        7.0,
        "駅まで歩いて十分くらいです。",
        "clear",
        "assessable",
    ),
    ("c4", "added-80", "spk03", "pair02", 1.0, "うん。", "uncertain", "assessable"),
    ("c5", "legacy-120", "spk02", "pair01", 2.5, "えっと、あの", "clear", "unassessable"),
    ("c6", "added-80", "spk04", "pair02", 4.0, "ああ。", "uncertain", "unassessable"),
]
OUTPUTS = {
    "c1": ("明日は三時ですか？", "明日は3時ですか？", "明日は三時ですか？", "明日は3時です。"),
    "c2": ("それは知らなかった。", "それは知ってた。", "それは知らなかった。", None),
    "c3": (
        "駅まで歩いて十分くらいです。",
        "駅まで歩いて10分くらいです",
        "駅まで歩いて十分くらいです。",
        " ",
    ),
    "c4": ("うん。",) * 4,
    "c5": ("えっと、あの。",) * 4,
    "c6": ("ああ。",) * 4,
    "n15": ("明日は三時ですか？", "明日は3時ですか？", "明日は三時ですか？", "明日は三時ですか？"),
    "n5": ("明日は", "明日は3時ですか？", "明日は三時？", "明日は三時ですか？"),
    "k1": ("", "", "あ", ""),
}
VERDICTS = {
    "明日は三時ですか？": ("preserved", "acceptable"),
    "明日は3時ですか？": ("preserved", "acceptable"),
    "明日は3時です。": ("changed", "intent_changed"),
    "それは知らなかった。": ("preserved", "acceptable"),
    "それは知ってた。": ("changed", "acceptable"),
    "駅まで歩いて十分くらいです。": ("preserved", "acceptable"),
    "駅まで歩いて10分くらいです": ("preserved", "acceptable"),
    "うん。": ("unjudgeable", "acceptable"),
    "えっと、あの。": ("preserved", "intent_changed"),
    "明日は": ("changed", "readability_issue"),
    "明日は三時？": ("preserved", "acceptable"),
}
B_MEANING = {"駅まで歩いて10分くらいです": "changed"}
ITEMS = 11


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def save_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
    )


def runtime_proof(config, build_label="shared"):
    profile = config["provenance"]
    runtime = profile["runtime"]
    worker = config["worker"]
    activation = {
        "event": "ready",
        "protocol": 1,
        "backend": profile["actual_backend"],
        "requested_threads": worker["threads"],
    }
    if config["adapter"] == "kanaria":
        activation.update(
            engine="parapper-models ReazonSpeechOrtAsrEngine::new_with_decoding",
            parapper_commit=profile["source"]["commit"],
            model="AsrModel::KanariaJaLocal",
            precision="AsrPrecision::Int8Float32",
            ort_dylib_file="onnxruntime.dll",
            ort_api_version=runtime["ort_api_version"],
            decoding={"strategy": profile["decoding"]["strategy"]},
        )
        if "beam_size" in worker:
            activation["decoding"]["beam_size"] = worker["beam_size"]
        ort_dll = config["runtime_archive"]["files"][0]
        modules = [
            {"file": ort_dll["path"], "bytes": ort_dll["bytes"], "sha256": ort_dll["sha256"]}
        ]
        build = {"worker": {"bytes": 128, "sha256": sha(build_label)}}
    else:
        activation.update(
            engine="sherpa-onnx offline_recognizer._Recognizer",
            profile=worker["profile"],
            feature_dim=worker["feature_dim"],
            decoding="greedy_search",
            packages=runtime["packages"],
            python="3.14.0",
            onnxruntime={
                "module": "site-packages/sherpa_onnx/lib/onnxruntime.dll",
                "api_version": runtime["ort_api_version"],
            },
        )
        modules = [
            {"file": "onnxruntime.dll", "bytes": 128, "sha256": runtime["ort_dll_sha256"]},
            {"file": "_sherpa_onnx.pyd", "bytes": 128, "sha256": sha("pyd")},
        ]
        build = {role: {"bytes": 128, "sha256": sha(role)} for role in ("script", "interpreter")}
    return runtime_contract.runtime_evidence(config, activation, build, modules)


def make_study(tmp_path, *, timings=None, generic=False):
    registry = json.loads((ROOT / "benchmarks/asr/models.json").read_bytes())["models"]
    cells = ("ja-fixture",) if generic else CELLS
    if generic:
        models = {
            "fixture": {
                "adapter": "fixture",
                "languages": ["ja"],
                "files": registry["haas-ja-v1-int8"]["files"],
            }
        }
    else:
        models = {cell[3:]: registry[cell[3:]] for cell in cells}
    (tmp_path / "models.json").write_text(json.dumps({"models": models}), encoding="utf-8")
    manifest, cards = [], []
    for cid, cohort, speaker, dyad, duration, reference, meaning, punctuation in CLEAN:
        manifest.append(
            {
                "id": cid,
                "language": "ja",
                "variant": "clean",
                "noise_pair_id": None,
                "reference": reference,
                "reference_sha256": sha(reference),
                "duration_s": duration,
                "cohort": cohort,
                "speaker_id": speaker,
                "dyad_id": dyad,
                "sha256": sha(cid),
            }
        )
        cards.append(
            {
                "language": "ja",
                "clean_id": cid,
                "cohort": cohort,
                "reference": reference,
                "reference_sha256": sha(reference),
                "meaning_status": meaning,
                "meaning_note": f"Intended meaning: {reference}",
                "punctuation_status": punctuation,
                "punctuation_note": f"Intended sentence type: {reference}",
                "source_review": {"reviewer": "fixture"},
            }
        )
    parent = manifest[0]
    for nid, variant in (("n15", "noise15"), ("n5", "noise5")):
        manifest.append({**parent, "id": nid, "variant": variant, "noise_pair_id": "c1"})
    manifest.append(
        {
            "id": "k1",
            "language": "ja",
            "variant": "control",
            "noise_pair_id": None,
            "reference": "",
            "reference_sha256": None,
            "duration_s": 2.0,
            "cohort": None,
            "sha256": sha("k1"),
        }
    )
    save_lines(tmp_path / "inputs/ja.jsonl", manifest)
    save_lines(tmp_path / "inputs/cards-ja.jsonl", cards)
    shutil.copytree(ASSETS, tmp_path / "judge")
    protocol = tmp_path / "protocol.json"
    template = ASSETS / "protocol-ja.template.json"
    if generic:
        spec = json.loads(template.read_bytes())
        spec.update(expected_cells=list(cells), paired_comparisons=[])
        template = tmp_path / "generic-template.json"
        template.write_text(json.dumps(spec), encoding="utf-8")
    judge.freeze(template, protocol)
    frozen = json.loads(protocol.read_bytes())
    results = tmp_path / "runs"
    results.mkdir()
    timings = timings or {cell: 100 * (index + 1) for index, cell in enumerate(cells)}
    generation = (
        {}
        if generic
        else {
            "activation_generation_before": 1,
            "activation_generation_after": 1,
        }
    )
    for index, cell in enumerate(cells):
        alias = cell.removeprefix("ja-")
        rows = []
        for source in manifest:
            text = OUTPUTS[source["id"]][index]
            rows.append(
                {
                    **source,
                    "model": alias,
                    "phase": "primary",
                    "status": "timeout" if text is None else "ok",
                    "text": text or "",
                    "raw_text": text,
                    "elapsed_ms": timings[cell] * source["duration_s"],
                    "residency": "resident",
                    **generation,
                }
            )
        save_lines(results / f"{cell}-primary.jsonl", rows)
        meta = {
            "rows": len(rows),
            "completed_rows": len(rows),
            "cleanup_status": "ok",
            "utc_finished": "2026-12-10T00:00:00+00:00",
            "mode": "primary",
            "cell": cell,
            "inputs_sha256": frozen["manifests"]["ja"]["sha256"],
            "model_config_sha256": frozen["execution"]["model_config"]["sha256"],
            "model": models[alias],
            "settings": {"resident": True, "language": "ja"},
            "host": {"checkout": "fixture", "ram_available_bytes": 1},
            "verified_artifacts": [
                {"file": f["path"], "bytes": f["bytes"], "sha256": f["sha256"]}
                for f in models[alias]["files"]
            ],
            "initialize_ms": 1000.0 + index,
            "first_and_warmups": [
                {"phase": phase, "id": "c1", "status": "ok", "elapsed_ms": 50.0, **generation}
                for phase in ("first", "warmup", "warmup")
            ],
            "resource_phases": {"before_load": {"current_tree_rss_bytes": 100}},
            "resources_before_close": {"sampled_peak_tree_rss_bytes": 1000 + 500 * index},
        }
        if not generic:
            meta["validated_runtime"] = runtime_proof(models[alias])
        (results / f"{cell}-primary-meta.json").write_text(json.dumps(meta), encoding="utf-8")
    review = tmp_path / "review"
    meaning_review(results, protocol, review, export=True)
    return results, protocol, review, tmp_path / "judge-cache"


MODEL_ENTRY = {
    "id": judge.MODEL,
    "canonical_slug": "meta/muse-ember-1.1-20261208",
    "pricing": {"prompt": "0", "completion": "0"},
    "reasoning": {"mandatory": True, "supported_efforts": ["max", "high"]},
}
ENDPOINTS = {
    "id": judge.MODEL,
    "endpoints": [
        {
            "provider_name": "Meta",
            "tag": "meta",
            "pricing": {"prompt": "0", "completion": "0"},
            "max_completion_tokens": 943718,
            "supported_parameters": [
                "reasoning",
                "include_reasoning",
                "max_tokens",
                "response_format",
                "structured_outputs",
                "reasoning_effort",
            ],
        }
    ],
}


def completion(content, *, finish="stop", provider="Meta", model=judge.MODEL, refusal=None, n=0):
    return (
        200,
        {},
        json.dumps(
            {
                "id": f"gen-{n}",
                "provider": provider,
                "model": model,
                "choices": [
                    {
                        "finish_reason": finish,
                        "native_finish_reason": "completed",
                        "message": {"role": "assistant", "content": content, "refusal": refusal},
                    }
                ],
                "usage": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 900,
                    "completion_tokens_details": {"reasoning_tokens": 800},
                },
            }
        ).encode(),
    )


def verdict(meaning, punctuation):
    return json.dumps(
        {
            "meaning": {"reason": "r", "error_categories": [], "label": meaning},
            "punctuation": {"reason": "r", "error_categories": [], "label": punctuation},
        }
    )


class FakeOpenRouter:
    api_key = "test-key-not-for-storage"

    def __init__(self, script=(), model_entry=MODEL_ENTRY):
        self.script = list(script)
        self.model_entry = model_entry
        self.posts = []
        self.seen = Counter()

    def get(self, url, *, authorized=False):
        if url == judge.MODELS_URL:
            data = [self.model_entry]
        elif url.endswith("/endpoints"):
            data = ENDPOINTS
        else:
            assert authorized and url == judge.KEY_URL
            data = {
                "label": "sk-or-v1-masked-label",
                "is_free_tier": False,
                "free_model_daily_requests": {"used": 0, "limit": 1000, "remaining": 1000},
            }
        return 200, {}, json.dumps({"data": data}).encode()

    def post(self, url, body):
        assert url == judge.ENDPOINT
        request = json.loads(body)
        self.posts.append(request)
        if self.script:
            response = self.script.pop(0)
            if response is not None:
                return response(request) if callable(response) else response
        item = json.loads(request["messages"][1]["content"])
        hypothesis = item["hypothesis"]
        repeat = self.seen[body]
        self.seen[body] += 1
        meaning, punctuation = VERDICTS[hypothesis]
        if repeat:
            meaning = B_MEANING.get(hypothesis, meaning)
        return completion(verdict(meaning, punctuation), n=len(self.posts))


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds


def run(protocol, review, cache, transport, clock=None, **options):
    clock = clock or Clock()
    return judge.run(
        protocol,
        review,
        cache,
        transport=transport,
        now=clock.now,
        sleep=clock.sleep,
        report=lambda *_: None,
        **options,
    )


def import_review(results, protocol, review, cache):
    return meaning_review(results, protocol, review, export=False, judge_cache=cache)


def blind_items(review):
    return [json.loads(line) for line in (review / "blind.jsonl").read_bytes().splitlines()]


def test_blind_pack_judges_exact_matches_and_hides_identity_speed_and_scores(tmp_path):
    _, _, review, _ = make_study(tmp_path)
    items = blind_items(review)
    assert len(items) == ITEMS
    assert all(set(item) == judge.ITEM_FIELDS for item in items)
    hypotheses = Counter(item["hypothesis"] for item in items)
    assert hypotheses["明日は三時ですか？"] == 1
    assert "駅まで歩いて十分くらいです。" in hypotheses
    assert "ああ。" not in hypotheses and " " not in hypotheses
    pack = json.dumps(
        [{k: v for k, v in item.items() if k != "blind_id"} for item in items], ensure_ascii=False
    )
    for forbidden in (*CELLS, "kanaria", "elapsed", "pooled_error_rate", "c1", "spk01", "cohort"):
        assert forbidden not in pack


def test_request_uses_only_the_frozen_route_effort_schema_and_data(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)
    transport = FakeOpenRouter()
    run(protocol, review, cache, transport, max_calls=1)
    (request,) = transport.posts
    assert set(request) == {
        "model",
        "messages",
        "reasoning",
        "provider",
        "response_format",
        "max_tokens",
    }
    assert request["model"] == "meta/muse-ember-1.1:free"
    assert request["reasoning"] == {"effort": "max"}
    assert request["provider"] == {
        "only": ["meta"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert request["max_tokens"] == 32768
    schema = request["response_format"]["json_schema"]
    assert request["response_format"]["type"] == "json_schema" and schema["strict"] is True
    assert schema["schema"] == json.loads((ASSETS / "response-schema.json").read_bytes())
    system, user = request["messages"]
    assert system["content"] == (
        (ASSETS / "prompt.md").read_text(encoding="utf-8")
        + "\n"
        + (ASSETS / "rubric.md").read_text(encoding="utf-8")
    )
    data = json.loads(user["content"])
    assert set(data) == {"language", "reference", "reference_annotations", "hypothesis"}


def test_two_slots_are_separate_calls_and_resume_never_repeats_or_reuses(tmp_path):
    results, protocol, review, cache = make_study(tmp_path)
    first = run(protocol, review, cache, FakeOpenRouter(), max_calls=5)
    assert first["status"] == "incomplete"
    assert first["stop"]["reason"] == "call_budget"
    assert (first["pending_before"], first["pending_after"]) == (2 * ITEMS, 2 * ITEMS - 5)
    partial = import_review(results, protocol, review, cache)
    assert partial["evaluation"]["status"] == "incomplete"
    assert partial["evaluation"]["complete_quality_evaluation"] is False
    assert partial["quality_review"]["calls"]["pending"] == 2 * ITEMS - 5
    assert partial["quality_review"]["calls"]["runs"][0]["status"] == "incomplete"

    transport = FakeOpenRouter()
    second = run(protocol, review, cache, transport)
    assert second["status"] == "complete" and second["http_attempts"] == 2 * ITEMS - 5
    items = {item["blind_id"]: item for item in blind_items(review)}
    reviewer = judge.load_judge(json.loads(protocol.read_bytes()), protocol.parent)
    found = judge.judgments(cache, reviewer, items.values())
    for blind_id, slots in found.items():
        assert slots["A"]["slot"] == "A" and slots["B"]["slot"] == "B"
        assert slots["A"]["key"] != slots["B"]["key"]
        assert slots["A"]["response_id"] != slots["B"]["response_id"]
    third = run(protocol, review, cache, FakeOpenRouter())
    assert third["status"] == "complete" and third["http_attempts"] == 0
    stored = b"".join(p.read_bytes() for p in cache.rglob("*") if p.is_file())
    assert b"test-key-not-for-storage" not in stored and b"masked-label" not in stored


def test_complete_review_reports_axes_denominators_and_failure_classes(tmp_path):
    results, protocol, review, cache = make_study(tmp_path)
    run(protocol, review, cache, FakeOpenRouter())
    summary = import_review(results, protocol, review, cache)
    assert summary["evaluation"] == {
        "kind": "meaning_punctuation",
        "complete_quality_evaluation": True,
        "slots_settled": True,
        "status": "complete",
        "pending_calls": 0,
        "terminal_judge_failures": 0,
    }
    cells = summary["cells"]
    greedy = cells["ja-kanaria-q8-greedy"]["overall"]
    assert {k: greedy["meaning"][k] for k in ("preserved", "changed", "unjudgeable", "N")} == {
        "preserved": 4,
        "changed": 1,
        "unjudgeable": 3,
        "N": 8,
    }
    assert greedy["meaning"]["unjudgeable_basis"] == {
        "disagreement": 1,
        "reference_uncertain": 2,
    }
    assert greedy["meaning"]["judge_required"] == 6
    assert greedy["punctuation"]["acceptable"] == 6
    assert greedy["punctuation"]["unjudgeable_basis"] == {"punctuation_unassessable": 2}
    haas = cells["ja-haas-ja-v1-int8"]["overall"]
    assert (haas["meaning"]["no_transcript"], haas["meaning"]["changed"]) == (2, 1)
    assert haas["punctuation"]["intent_changed"] == 1
    observation = cells["ja-kanaria-q8-greedy"]["observations"]["c5"]
    assert observation["punctuation"]["basis"] == "punctuation_unassessable"
    assert observation["punctuation"]["ratings"]["A"]["label"] == "intent_changed"
    exact = cells["ja-parakeet-ja-sherpa204"]["observations"]["c1"]
    assert exact["meaning"]["basis"] == "agreed" and exact["blind_id"]
    noise = cells["ja-parakeet-ja-sherpa204"]["noise_pairs"]["noise5"]
    assert noise["meaning"]["loss_ids"] == ["n5"]
    assert noise["punctuation"]["transitions"] == {"acceptable->readability_issue": 1}
    calls = summary["quality_review"]["calls"]
    assert calls["required_calls"] == 2 * ITEMS and calls["ok"] == 2 * ITEMS
    assert calls["actual_routes"] == {f"Meta | {judge.MODEL}": 2 * ITEMS}
    assert calls["reasoning_tokens"]["max"] == 800


def test_cohort_speaker_and_beam_greedy_pairing(tmp_path):
    timings = {cell: 100 for cell in CELLS} | {"ja-kanaria-q8-beam4": 300}
    results, protocol, review, cache = make_study(tmp_path, timings=timings)
    run(protocol, review, cache, FakeOpenRouter())
    summary = import_review(results, protocol, review, cache)
    cohorts = summary["cells"]["ja-kanaria-q8-greedy"]["cohorts"]
    assert set(cohorts) == {"legacy-120", "added-80", "combined-6"}
    assert cohorts["legacy-120"]["overall"]["speech_rows"] == 3
    assert cohorts["added-80"]["speaker"]["spk03"]["rows"] == 2
    assert set(cohorts["combined-6"]["dyad"]) == {"pair01", "pair02"}
    (comparison,) = summary["paired_comparisons"]
    assert (comparison["baseline"], comparison["candidate"]) == (
        "ja-kanaria-q8-greedy",
        "ja-kanaria-q8-beam4",
    )
    combined = comparison["scopes"]["combined-6"]
    assert combined["literal"]["fewer_edit_ids"] == ["c1", "c2", "c3"]
    assert combined["meaning"]["gain_ids"] == ["c2"] and combined["meaning"]["losses"] == 0
    assert combined["meaning"]["unresolved"] == 3
    assert comparison["timing"]["ratio"]["p50"] == 3
    assert comparison["ram"]["sampled_peak_tree_rss_delta_bytes"] == 500
    assert comparison["cold_start"]["candidate"]["initialize_plus_first_decode_ms"] == 1052.0
    cross = summary["cross_profile"]["scopes"]["combined-6"]["meaning"]
    assert cross["preserved|changed|preserved|no_transcript"] == 1


@pytest.mark.parametrize(
    ("response", "failure"),
    [
        (completion("", finish="length"), "length"),
        (completion("", refusal="I cannot help."), "refusal"),
        (completion("   "), "empty_content"),
        (completion("The meaning is preserved."), "invalid_json"),
        (completion('```json\n{"meaning": {}}\n```'), "invalid_json"),
        (completion(verdict("same", "acceptable")), "schema_invalid"),
        (
            completion(
                verdict("preserved", "acceptable").replace(
                    '"label": "preserved"', '"label": "invalid", "label": "preserved"'
                )
            ),
            "invalid_json",
        ),
        (
            completion(verdict("preserved", "acceptable").replace('"r"', json.dumps(" \t "))),
            "schema_invalid",
        ),
        (completion(json.dumps({"meaning": {}, "punctuation": {}, "extra": 1})), "schema_invalid"),
        (
            completion(verdict("changed", "acceptable"), finish="content_filter"),
            "finish_content_filter",
        ),
    ],
)
def test_unusable_responses_are_terminal_judge_failures_not_repairs(tmp_path, response, failure):
    results, protocol, review, cache = make_study(tmp_path)
    transport = FakeOpenRouter(script=[response])
    record = run(protocol, review, cache, transport)
    assert record["slots_settled"] and not record["complete_quality_evaluation"]
    assert record["status"] == "settled_with_failures"
    assert len(transport.posts) == 2 * ITEMS
    summary = import_review(results, protocol, review, cache)
    assert summary["quality_review"]["calls"]["judge_failures"] == {failure: 1}
    assert summary["evaluation"]["status"] == "settled_with_failures"
    assert summary["evaluation"]["slots_settled"] is True
    assert summary["evaluation"]["complete_quality_evaluation"] is False
    assert summary["evaluation"]["terminal_judge_failures"] == 1
    failed = [
        (obs, outcome)
        for cell in summary["cells"].values()
        for obs in cell["observations"].values()
        for outcome in (obs["meaning"], obs["punctuation"])
        if outcome["label"] == "judge_failure"
    ]
    assert failed and all(outcome["failures"] == [failure] for _, outcome in failed)
    assert all(obs["status"] == "ok" for obs, _ in failed)


def test_transient_errors_and_minute_limits_retry_after_the_signalled_wait(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)
    clock = Clock()
    reset_ms = str(int((clock.t + 42) * 1000))
    script = [
        (503, {"Retry-After": "7"}, b'{"error":{"code":503,"message":"busy"}}'),
        (429, {"X-RateLimit-Reset": reset_ms}, b'{"error":{"code":429,"message":"slow down"}}'),
    ]
    transport = FakeOpenRouter(script=script)
    record = run(protocol, review, cache, transport, clock=clock, max_calls=3)
    assert record["outcomes"] == {"http_503": 1, "rate_limited": 1, "ok": 1}
    assert record["pending_after"] == 2 * ITEMS - 1
    assert clock.slept[:2] == [pytest.approx(10), pytest.approx(42 - 10)]
    attempts = (cache / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["kind"] for line in attempts] == ["transient", "rate_limit", "ok"]


def daily_response(reset):
    return (
        429,
        {"Retry-After": "1", "X-RateLimit-Limit": "1000", "X-RateLimit-Remaining": "0"},
        json.dumps(
            {
                "error": {
                    "code": 429,
                    "message": "Rate limit exceeded",
                    "metadata": {"headers": {"X-RateLimit-Reset": str(int(reset * 1000))}},
                }
            }
        ).encode(),
    )


def test_short_daily_reset_checkpoints_and_early_resume_makes_zero_posts(tmp_path):
    results, protocol, review, cache = make_study(tmp_path)
    clock = Clock()
    reset = clock.t + 120
    transport = FakeOpenRouter(script=[None, daily_response(reset)])
    stopped = run(protocol, review, cache, transport, clock=clock)
    assert len(transport.posts) == 2
    assert stopped["status"] == "incomplete" and stopped["pending_after"] == 2 * ITEMS - 1
    retry_at = judge.utc(reset + judge.RESET_MARGIN_S)
    assert stopped["stop"]["reason"] == "quota_exhausted"
    assert stopped["stop"]["resume_after"] == retry_at
    attempts = [json.loads(line) for line in (cache / "attempts.jsonl").read_bytes().splitlines()]
    assert attempts[-1]["resume_after"] == retry_at

    early = run(protocol, review, cache, transport, clock=clock)
    assert early["http_attempts"] == 0 and len(transport.posts) == 2
    assert early["stop"]["resume_after"] == retry_at and early["pending_after"] == 2 * ITEMS - 1

    resumed = run(protocol, review, cache, transport, clock=clock, wait_for_reset=True)
    assert resumed["status"] == "complete" and resumed["http_attempts"] == 2 * ITEMS - 1
    assert clock.t >= reset + judge.RESET_MARGIN_S
    assert import_review(results, protocol, review, cache)["evaluation"]["status"] == "complete"


@pytest.mark.parametrize("changed", ["canonical", "provider", "pricing", "parameters", None])
def test_waiting_runner_revalidates_after_daily_reset_before_serving_calls(tmp_path, changed):
    _, protocol, review, cache = make_study(tmp_path)
    clock = Clock()
    reset = clock.t + 60

    class ResetTransport(FakeOpenRouter):
        def get(self, url, *, authorized=False):
            status, headers, raw = super().get(url, authorized=authorized)
            if clock.t < reset or changed is None:
                return status, headers, raw
            data = json.loads(raw)["data"]
            if url == judge.MODELS_URL and changed == "canonical":
                data[0]["canonical_slug"] = "different-model"
            if url.endswith("/endpoints"):
                endpoint = data["endpoints"][0]
                if changed == "provider":
                    endpoint["tag"] = "different-provider"
                elif changed == "pricing":
                    endpoint["pricing"]["completion"] = "1"
                elif changed == "parameters":
                    endpoint["supported_parameters"].remove("response_format")
            return status, headers, json.dumps({"data": data}).encode()

    transport = ResetTransport(script=[None, daily_response(reset)])
    record = run(protocol, review, cache, transport, clock=clock, wait_for_reset=True)
    assert len(record["reset_snapshots"]) == 1
    assert clock.t >= reset + judge.RESET_MARGIN_S
    if changed:
        assert len(transport.posts) == 2
        assert record["stop"]["reason"] == "blocked" and record["pending_after"] == 2 * ITEMS - 1
    else:
        assert len(transport.posts) == 2 * ITEMS + 1 and record["status"] == "complete"


@pytest.mark.parametrize("changed", [False, True])
def test_concurrent_runner_rechecks_before_post_after_midnight_without_429(tmp_path, changed):
    results, protocol, review, cache = make_study(tmp_path)
    midnight = datetime.datetime(2026, 12, 11, tzinfo=datetime.UTC).timestamp()
    first_post = threading.Event()
    post_lock = threading.Lock()
    events = []

    class MidnightClock(Clock):
        def sleep(self, seconds):
            assert first_post.wait(timeout=5), "no POST before the rollover"
            super().sleep(seconds)

    clock = MidnightClock()
    clock.t = midnight - 1

    class MidnightTransport(FakeOpenRouter):
        def get(self, url, *, authorized=False):
            after_reset = clock.now() >= midnight
            events.append((url, after_reset))
            if after_reset and changed and url == judge.MODELS_URL:
                self.model_entry = {**MODEL_ENTRY, "canonical_slug": "different-model"}
            return super().get(url, authorized=authorized)

        def post(self, url, body):
            with post_lock:
                events.append((url, clock.now() >= midnight))
                result = super().post(url, body)
                first_post.set()
                return result

    transport = MidnightTransport()
    record = run(protocol, review, cache, transport, clock=clock, concurrency=3)
    metadata_urls = (judge.MODELS_URL, f"{judge.MODELS_URL}/{judge.MODEL}/endpoints", judge.KEY_URL)
    expected = [(url, False) for url in (*metadata_urls, judge.ENDPOINT)]
    expected += [(url, True) for url in metadata_urls]
    if not changed:
        expected += [(judge.ENDPOINT, True)] * (2 * ITEMS - 1)
    assert events == expected
    assert len(record["reset_snapshots"]) == 1
    if changed:
        assert record["stop"]["reason"] == "blocked"
        assert "canonical slug" in record["stop"]["problems"][0]
        assert record["pending_after"] == 2 * ITEMS - 1
    else:
        assert record["status"] == "complete"
        assert import_review(results, protocol, review, cache)["evaluation"][
            "complete_quality_evaluation"
        ]


def test_snapshot_started_before_midnight_does_not_authorize_a_post_after_it(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)
    midnight = datetime.datetime(2026, 12, 11, tzinfo=datetime.UTC).timestamp()
    clock = Clock()
    clock.t = midnight - 1

    class SlowSnapshot(FakeOpenRouter):
        def get(self, url, *, authorized=False):
            if url == judge.MODELS_URL and clock.now() >= midnight:
                self.model_entry = {**MODEL_ENTRY, "canonical_slug": "different-model"}
            if url == judge.KEY_URL:
                clock.t = midnight
            return super().get(url, authorized=authorized)

    record = run(protocol, review, cache, SlowSnapshot(), clock=clock)
    assert record["http_attempts"] == 0
    assert record["stop"]["reason"] == "blocked"
    assert "canonical slug" in record["stop"]["problems"][0]


def test_ambiguous_429_uses_fresh_account_quota_evidence(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)

    class ExhaustedAfterPost(FakeOpenRouter):
        def get(self, url, *, authorized=False):
            status, headers, raw = super().get(url, authorized=authorized)
            if url == judge.KEY_URL and self.posts:
                data = json.loads(raw)
                data["data"]["free_model_daily_requests"].update(used=1000, remaining=0)
                return status, {"Retry-After": "60"}, json.dumps(data).encode()
            return status, headers, raw

    transport = ExhaustedAfterPost(
        script=[(429, {}, b'{"error":{"message":"Rate limit exceeded"}}')]
    )
    clock = Clock()
    record = run(protocol, review, cache, transport, clock=clock)
    assert len(transport.posts) == 1
    assert record["stop"]["reason"] == "quota_exhausted"
    assert record["stop"]["resume_after"] == judge.utc(clock.t + 60 + judge.RESET_MARGIN_S)


def test_credential_echo_is_redacted_from_entries_attempts_and_run_stop(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)
    key = FakeOpenRouter.api_key
    response = completion(verdict("preserved", "acceptable").replace('"r"', json.dumps(key)))
    payload = json.loads(response[2])
    payload["choices"][0]["message"]["reasoning"] = f"Bearer {key}"
    payload["usage"][key] = f"echo {key}"
    transport = FakeOpenRouter(
        script=[
            (200, {}, json.dumps(payload).encode()),
            (401, {}, json.dumps({"error": {"message": f"Invalid bearer {key}"}}).encode()),
        ],
        model_entry={**MODEL_ENTRY, "description": f"echo {key}"},
    )
    record = run(protocol, review, cache, transport)
    assert record["stop"]["message"] == "Invalid bearer [redacted]"
    (entry_path,) = (cache / "entries").glob("*.json")
    entry = json.loads(entry_path.read_bytes())
    assert entry["judgment"]["meaning"]["reason"] == "[redacted]"
    assert entry["reasoning_summary"] == "Bearer [redacted]"
    assert all(key.encode() not in p.read_bytes() for p in cache.rglob("*") if p.is_file())


def test_cli_settled_failure_exit_retains_terminal_slot_without_retry(
    tmp_path, monkeypatch, capsys
):
    _, protocol, review, cache = make_study(tmp_path)
    run(protocol, review, cache, FakeOpenRouter(script=[completion("", finish="length")]))
    transport = FakeOpenRouter()
    monkeypatch.setattr(judge, "HttpTransport", lambda *args: transport)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "judge.py",
            "run",
            "--protocol",
            str(protocol),
            "--review",
            str(review),
            "--cache",
            str(cache),
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        judge.main()
    assert exit_info.value.code == 4 and transport.posts == []
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "settled_with_failures"
    assert payload["slots_settled"] and not payload["complete_quality_evaluation"]
    assert payload["terminal_judge_failures"] == 1


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ((404, {}, b'{"error":{"code":404,"message":"No endpoints found"}}'), "blocked"),
        ((400, {}, b'{"error":{"code":400,"message":"bad parameter"}}'), "blocked"),
        (completion(verdict("preserved", "acceptable"), provider="Google"), "wrong_route"),
        (
            completion(verdict("preserved", "acceptable"), model="meta/muse-ember-1.1"),
            "wrong_route",
        ),
    ],
)
def test_route_or_request_failures_stop_without_recording_a_judgment(tmp_path, response, reason):
    _, protocol, review, cache = make_study(tmp_path)
    transport = FakeOpenRouter(script=[response])
    record = run(protocol, review, cache, transport)
    assert record["stop"]["reason"] == reason
    assert len(transport.posts) == 1 and record["pending_after"] == 2 * ITEMS
    assert not (cache / "entries").exists()


def test_exhausted_transient_retries_leave_the_pair_pending(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)
    failure = (502, {}, b"upstream")
    transport = FakeOpenRouter(script=[failure] * judge.RETRY_LIMIT)
    record = run(protocol, review, cache, transport)
    assert record["stop"]["reason"] == "retries_exhausted"
    assert len(transport.posts) == judge.RETRY_LIMIT
    assert record["pending_after"] == 2 * ITEMS


def test_changed_live_metadata_blocks_before_any_call(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)
    transport = FakeOpenRouter(model_entry={**MODEL_ENTRY, "canonical_slug": "meta/muse-ember-2"})
    record = run(protocol, review, cache, transport)
    assert record["stop"]["reason"] == "blocked"
    assert "canonical slug" in record["stop"]["problems"][0]
    assert transport.posts == []


def test_cache_key_separates_slots_settings_and_pair_content(tmp_path):
    _, protocol, review, _ = make_study(tmp_path)
    reviewer = judge.load_judge(json.loads(protocol.read_bytes()), protocol.parent)
    item = blind_items(review)[0]
    keys = {reviewer.key(item, "A"), reviewer.key(item, "B")}
    for field, value in (
        ("hypothesis", item["hypothesis"] + "。"),
        ("reference", item["reference"] + "ね"),
        ("reference_annotations", {**item["reference_annotations"], "meaning_note": "Other."}),
    ):
        keys.add(reviewer.key({**item, field: value}, "A"))
    spec = json.loads(protocol.read_bytes())
    spec["judge"]["max_tokens"] = 65536
    keys.add(judge.load_judge(spec, protocol.parent).key(item, "A"))
    spec = json.loads(protocol.read_bytes())
    spec["judge"]["versions"]["rubric"] = "ja-meaning-punctuation-rubric-2"
    keys.add(judge.load_judge(spec, protocol.parent).key(item, "A"))
    assert len(keys) == 7


def test_incompatible_cache_is_ignored_but_preserved(tmp_path):
    results, protocol, review, cache = make_study(tmp_path)
    run(protocol, review, cache, FakeOpenRouter())
    old_entries = sorted(p.name for p in (cache / "entries").iterdir())
    old_pack = (review / "blind.jsonl").read_bytes()
    rubric = tmp_path / "judge/rubric.md"
    rubric.write_bytes(rubric.read_bytes() + b"\nOne more rule.\n")
    spec = json.loads(protocol.read_bytes())
    spec["judge"]["rubric"]["sha256"] = sha(rubric.read_bytes())
    protocol.write_text(json.dumps(spec), encoding="utf-8")
    shutil.rmtree(review)
    meaning_review(results, protocol, review, export=True)
    assert (review / "blind.jsonl").read_bytes() == old_pack
    summary = import_review(results, protocol, review, cache)
    assert summary["quality_review"]["calls"]["pending"] == 2 * ITEMS
    assert summary["quality_review"]["calls"]["runs"] == []
    assert summary["evaluation"]["status"] == "incomplete"
    assert old_entries == sorted(p.name for p in (cache / "entries").iterdir())


def test_slot_entry_cannot_stand_in_for_the_other_slot(tmp_path):
    results, protocol, review, cache = make_study(tmp_path)
    run(protocol, review, cache, FakeOpenRouter())
    reviewer = judge.load_judge(json.loads(protocol.read_bytes()), protocol.parent)
    item = blind_items(review)[0]
    a = cache / "entries" / f"{reviewer.key(item, 'A')}.json"
    b = cache / "entries" / f"{reviewer.key(item, 'B')}.json"
    entry = json.loads(a.read_bytes())
    entry["key"] = reviewer.key(item, "B")
    b.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        import_review(results, protocol, review, cache)


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        (("reasoning",), {"effort": "high"}, "maintained evaluator"),
        (("model",), "meta/muse-ember-1.1", "maintained evaluator"),
        (("provider", "allow_fallbacks"), True, "maintained evaluator"),
        (("versions", "aggregation"), "other", "versions"),
        (("max_tokens",), 0, "max_tokens"),
    ],
)
def test_protocol_rejects_any_evaluator_change(tmp_path, path, value, error):
    _, protocol, _, _ = make_study(tmp_path)
    spec = json.loads(protocol.read_bytes())
    target = spec["judge"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=error):
        judge.load_judge(spec, protocol.parent)


def test_protocol_rejects_missing_card_axes_and_crlf_assets(tmp_path):
    results, protocol, _, _ = make_study(tmp_path)
    cards = tmp_path / "inputs/cards-ja.jsonl"
    rows = [json.loads(line) for line in cards.read_bytes().splitlines()]
    del rows[0]["punctuation_status"]
    save_lines(cards, rows)
    spec = json.loads(protocol.read_bytes())
    spec["cards"]["sha256"] = sha(cards.read_bytes())
    protocol.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="punctuation_status"):
        meaning_review(results, protocol, tmp_path / "other-review", export=True)
    prompt = tmp_path / "judge/prompt.md"
    prompt.write_bytes(prompt.read_bytes().replace(b"\n", b"\r\n"))
    spec["judge"]["prompt"]["sha256"] = sha(prompt.read_bytes())
    with pytest.raises(ValueError, match="LF line endings"):
        judge.load_judge(spec, protocol.parent)


def test_runner_refuses_a_stale_pack_and_a_held_lock(tmp_path):
    _, protocol, review, cache = make_study(tmp_path)
    cache.mkdir()
    (cache / "runner.lock").write_text("other\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds"):
        run(protocol, review, cache, FakeOpenRouter())
    (cache / "runner.lock").unlink()
    with (review / "blind.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="re-export"):
        run(protocol, review, cache, FakeOpenRouter())


def test_literal_only_summary_is_labelled_and_supports_explicit_pairing(tmp_path):
    results, *_ = make_study(tmp_path)
    summary = summarize(results, comparisons=[("ja-kanaria-q8-greedy", "ja-kanaria-q8-beam4")])
    assert summary["evaluation"]["kind"] == "literal_only"
    assert summary["evaluation"]["complete_quality_evaluation"] is False
    scope = summary["paired_comparisons"][0]["scopes"]["combined-6"]
    assert "meaning" not in scope and scope["literal"]["candidate_fewer_edits"] == 3
    assert "observations" not in summary["cells"]["ja-kanaria-q8-greedy"]


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("missing initial", "runtime evidence.*initialize"),
        ("forged fingerprint", "runtime fingerprint"),
        ("wrong reported decoder", "Kanaria decoder"),
        ("different valid build", "identical worker/runtime fingerprints"),
        ("missing warmup proof", "runtime evidence.*first/"),
        ("different warmup build", "fingerprint changed on reload"),
        ("missing primary proof", "runtime evidence.*primary/"),
        ("discontinuous generations", "generation chain"),
    ],
)
def test_v3_rejects_unproved_or_mismatched_worker_runtime(tmp_path, damage, error):
    results, protocol, _, _ = make_study(tmp_path)
    beam = results / "ja-kanaria-q8-beam4-primary.jsonl"
    meta_path = beam.with_name(beam.stem + "-meta.json")
    meta = json.loads(meta_path.read_bytes())
    if damage == "missing initial":
        del meta["validated_runtime"]
    elif damage == "forged fingerprint":
        meta["validated_runtime"]["fingerprint"] = sha("forged fingerprint")
    elif damage == "wrong reported decoder":
        meta["validated_runtime"]["activation"]["decoding"] = {"strategy": "Greedy"}
    elif damage == "different valid build":
        meta["validated_runtime"] = runtime_proof(meta["model"], "different executable")
    elif damage in ("missing warmup proof", "different warmup build"):
        first = meta["first_and_warmups"][0]
        first["activation_generation_after"] = 2
        if damage == "different warmup build":
            first["reload_validated_runtime"] = runtime_proof(meta["model"], "different executable")
    else:
        rows = [json.loads(line) for line in beam.read_bytes().splitlines()]
        if damage == "missing primary proof":
            rows[0]["activation_generation_after"] = 2
        else:
            rows[1].update(activation_generation_before=2, activation_generation_after=2)
        save_lines(beam, rows)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    out = tmp_path / "re-export"
    with pytest.raises(ValueError, match=error):
        meaning_review(results, protocol, out, export=True)
    assert not out.exists()


def test_v3_accepts_verified_reload_even_when_decode_after_activation_fails(tmp_path):
    results, protocol, _, cache = make_study(tmp_path)
    greedy = results / "ja-kanaria-q8-greedy-primary.jsonl"
    meta_path = greedy.with_name(greedy.stem + "-meta.json")
    meta = json.loads(meta_path.read_bytes())
    meta["first_and_warmups"][-1].update(
        activation_generation_after=2,
        reload_validated_runtime=meta["validated_runtime"],
    )
    rows = [json.loads(line) for line in greedy.read_bytes().splitlines()]
    rows[0].update(
        activation_generation_before=2,
        activation_generation_after=3,
        reload_validated_runtime=meta["validated_runtime"],
        status="timeout",
        text="",
        error="TimeoutError",
    )
    for row in rows[1:]:
        row.update(activation_generation_before=3, activation_generation_after=3)
    rows[1].update(status="failed", text="", error="Replacement activation was not admitted")
    save_lines(greedy, rows)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    out = tmp_path / "re-export"
    meaning_review(results, protocol, out, export=True)
    summary = import_review(results, protocol, out, cache)
    runtimes = summary["quality_review"]["runtime_fingerprints"]
    assert runtimes[CELLS[1]] == runtimes[CELLS[2]] == meta["validated_runtime"]["fingerprint"]
    assert summary["cells"][CELLS[1]]["overall"]["meaning"]["no_transcript"] == 2


def test_generic_v3_profile_does_not_require_worker_evidence(tmp_path):
    results, protocol, review, cache = make_study(tmp_path, generic=True)
    summary = import_review(results, protocol, review, cache)
    assert summary["quality_review"]["runtime_fingerprints"] == {}
    assert summary["cells"]["ja-fixture"]["overall"]["meaning"]["pending"] == 6


@pytest.mark.parametrize(
    "damage", [None, "different WAV", "missing WAV", "different ref", "wrong ref hash"]
)
def test_literal_product_control_pair_requires_identical_input_evidence(tmp_path, damage):
    results, *_ = make_study(tmp_path)
    source = results / "ja-parakeet-ja-sherpa204-primary.jsonl"
    control = results / "ja-sherpa-ja-primary.jsonl"
    rows = [json.loads(line) for line in source.read_bytes().splitlines()]
    if damage == "different WAV":
        rows[0]["sha256"] = sha("different audio")
    elif damage == "missing WAV":
        del rows[0]["sha256"]
    elif damage == "different ref":
        rows[0].update(reference="改訂した文", reference_sha256=sha("改訂した文"))
    elif damage == "wrong ref hash":
        rows[0]["reference_sha256"] = sha("inconsistent")
    save_lines(control, rows)
    shutil.copyfile(
        source.with_name(source.stem + "-meta.json"), control.with_name(control.stem + "-meta.json")
    )
    comparisons = [("ja-sherpa-ja", "ja-parakeet-ja-sherpa204")]
    if damage:
        with pytest.raises(ValueError, match="audio/reference evidence"):
            summarize(results, comparisons=comparisons)
    else:
        result = summarize(results, comparisons=comparisons)["paired_comparisons"][0]
        assert result["scopes"]["combined-6"]["literal"]["equal_edits"] == 6
