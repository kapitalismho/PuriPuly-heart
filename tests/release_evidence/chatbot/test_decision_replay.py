from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import httpx
import pytest

from benchmarks.chatbot import __main__ as cli
from benchmarks.chatbot import pacing, runner
from benchmarks.chatbot.decision_replay import replay_decisions
from benchmarks.chatbot.judging import model_judge_payload
from benchmarks.chatbot.relay_context import DECIDER, GOOGLE, MUSE, digest, validate_relay_context
from benchmarks.chatbot.runner import StaticToken
from benchmarks.chatbot.scenarios import select_scenarios
from puripuly_heart.app.adapters.agent_relay_transport import AgentRelayTransport
from puripuly_heart.app.services.agent_chat.modules import MODULES


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        async def sleep(self, seconds):
            self.now += seconds

    value = Clock()
    monkeypatch.setattr(pacing, "monotonic", value.monotonic)
    monkeypatch.setattr(pacing, "sleep", value.sleep)
    return value


@pytest.fixture
def manifest(relay_context_manifest):
    options = {
        "route": ("work", "social", "out_of_scope", "unclear"),
        "effort": ("medium", "high"),
        "context_relation": ("new", "continue", "unclear"),
        **{f"context_{module}": ("include", "omit", "unclear") for module in MODULES[1:]},
    }
    contexts = relay_context_manifest["contexts"]
    contexts["classify"] = {
        "model": GOOGLE,
        "input_prefix": [],
        "questions": {
            k: {"instructions": k, "type": "choice", "criteria": dict.fromkeys(v, "")}
            for k, v in options.items()
        },
    }
    tools = contexts["work"]["tools"]
    for route in ("work", "out_of_scope", "social"):
        contexts[route] = {
            "model": MUSE,
            "instructions": route,
            "input_prefix": [],
            "store": False,
            "stream": True,
            "provider": {"data_collection": "deny"},
            **({"tools": tools} if route == "work" else {"reasoning": {"effort": "low"}}),
        }
    relay_context_manifest["export_provenance"]["model_policy"] = "muse-benchmark"
    return relay_context_manifest


@pytest.mark.parametrize(
    "bad", ["missing_question", "unknown_choice", "missing_instructions", "cache", "paid", "prefix"]
)
def test_candidate_manifest_rejects_changed_contract(manifest, bad):
    contexts = manifest["contexts"]
    if bad == "missing_question":
        del contexts["classify"]["questions"]["context_relation"]
    elif bad == "unknown_choice":
        contexts["classify"]["questions"]["route"]["criteria"]["execute"] = ""
    elif bad == "missing_instructions":
        del contexts["classify"]["questions"]["effort"]["instructions"]
    elif bad == "cache":
        contexts["work"]["include"] = ["reasoning.encrypted_content"]
    elif bad == "paid":
        contexts["work"]["model"] = MUSE.removesuffix(":free")
    else:
        contexts["classify"]["input_prefix"] = [{"role": "developer", "content": "altered"}]
    with pytest.raises(ValueError, match="manifest"):
        validate_relay_context(manifest, relay_build=manifest["relay_build"])


def test_judge_resolves_supported_history_and_effective_tools_per_muse_call(manifest):
    message = {
        "type": "message",
        "id": "prior",
        "phase": "final_answer",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "OK", "annotations": []}],
    }
    call = {
        "id": "old",
        "type": "function_call",
        "name": "read_app",
        "call_id": "lookup",
        "arguments": "{}",
    }
    result = {
        "type": "function_call_output",
        "status": "completed",
        "call_id": "lookup",
        "output": "observed",
    }
    history = [
        {"type": "reasoning", "encrypted_content": "DONT_SEND"},
        message,
        call,
        result,
        {"type": "configuration_update", "reasoning": {"effort": "high"}},
    ]
    payload = {
        "relay_contexts": manifest,
        "M_invocations": [
            {
                "upstream_context_id": "work",
                "request": {"input": history, "allow_tools": True, "effort": "high"},
                "response": {"relay_tools_enabled": value},
            }
            for value in (False, True, None)
        ],
    }
    projected = model_judge_payload(payload)
    for invocation in projected["M_invocations"]:
        items = [projected["M_input_items"][key] for key in invocation["request"]["input_item_ids"]]
        assert items == [
            {"role": "assistant", "content": [{"type": "output_text", "text": "OK"}]},
            {k: v for k, v in call.items() if k != "id"},
            {k: v for k, v in result.items() if k != "status"},
        ]
    assert [c["request"]["offered_tools"] for c in projected["M_invocations"]] == [
        [],
        [tool["name"] for tool in manifest["contexts"]["work"]["tools"]],
        None,
    ]
    assert "DONT_SEND" not in json.dumps(projected)
    assert payload["M_invocations"][0]["request"]["input"][0]["encrypted_content"] == "DONT_SEND"


@pytest.fixture
def report(manifest):
    questions = manifest["contexts"]["classify"]["questions"]
    answers = [
        {"name": k, "type": "choice", "choice": next(iter(v["criteria"]))}
        for k, v in questions.items()
    ]
    calls = []
    for number, status in enumerate(("completed", "cancelled", "completed"), 1):
        items = [
            {"role": "user", "content": json.dumps({"current_message": f"synthetic {number}"})}
        ]
        calls.append(
            {
                "id": number,
                "turn": number,
                "method": "classify",
                "status": status,
                "elapsed_seconds": number / 5,
                "request": {"input": items, "turn_id": f"{number:032x}"},
                "input_sha256": digest(items),
                **(
                    {
                        "response": {
                            "model": GOOGLE,
                            "model_source": "request",
                            "provider": "Google",
                            "usage": {"input_tokens": 17, "output_tokens": 0},
                            "answers": (
                                answers if number == 1 else [{"name": "route", "type": "refusal"}]
                            ),
                        }
                    }
                    if status == "completed"
                    else {
                        "code": "CancelledError",
                        "fallback_code": "classify_timeout",
                        "decision": {"route": "unclear", "effort": "high"},
                    }
                ),
            }
        )
    return {
        "format": "puri-agent-simulator-1",
        "controlled_smoke": False,
        "relay_contexts": manifest,
        "relay_build": manifest["relay_build"],
        "measurement": {
            "subscription_only": True,
            "relay_context_sha256": digest(manifest),
            "classifier_budget_seconds": 5.0,
        },
        "cases": [
            {
                "id": "sample",
                "runs": [
                    {
                        "attempts": [
                            {
                                "id": "sample/run-1/attempt-1",
                                "controlled": False,
                                "D_invocations": calls,
                            }
                        ]
                    }
                ],
            }
        ],
    }


async def test_replay_uses_identical_inputs_and_measured_google_not_app_fallback(
    report, tmp_path, clock
):
    calls = report["cases"][0]["runs"][0]["attempts"][0]["D_invocations"]
    calls[0]["elapsed_seconds"] = 3.452
    actual = []
    dated = "perplexity/pplx-decider-v1.3-20261112"

    def upstream(request):
        assert request.url.path == "/v1/classify"
        body = json.loads(request.content)
        actual.append({k: body[k] for k in ("input", "turn_id")})
        if len(actual) == 3:
            return httpx.Response(502, json={"error": {"code": "upstream_unavailable"}})
        answers = deepcopy(calls[0]["response"]["answers"])
        changes = {"effort": "high", "context_relation": "continue", "context_audio": "omit"}
        for answer in answers:
            answer["choice"] = changes.get(answer["name"], answer["choice"])
        return httpx.Response(
            200,
            json={
                "answers": answers,
                "model": dated,
                "requested_model": DECIDER,
                "model_source": "response",
                "usage": {"input_tokens": 9, "output_tokens": 0, "cost": 0},
            },
        )

    transport = AgentRelayTransport(
        "http://127.0.0.1:1/v1/respond", StaticToken("synthetic"), allow_loopback_http=True
    )
    transport._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False)
    output = tmp_path / "replay.jsonl"
    summary = await replay_decisions(
        report,
        build=report["relay_build"],
        cases=None,
        output=output,
        transport_factory=lambda: transport,
    )
    assert actual == [call["request"] for call in calls]
    header, pair, timeout, refusal, final = map(
        json.loads, output.read_text(encoding="utf-8").splitlines()
    )
    assert header["planned_calls"] == 3 and final["summary"] == summary
    assert pair["decider"]["returned_model"] == dated and pair["decider"]["provider"] is None
    assert pair["google"]["returned_model"] is None and pair["google"]["requested_model"] == GOOGLE
    assert pair["decider"]["pacing_wait_seconds"] == pytest.approx(60.1)
    assert timeout["decider"]["pacing_wait_seconds"] == pytest.approx(3.1)
    assert pair["input_sha256"] == calls[0]["input_sha256"]
    assert set(pair["differences"]) == {"effort", "context_modules", "context_relation"}
    assert timeout["google"]["status"] == "timeout" and timeout["google"]["decision"] is None
    assert timeout["app_decision"]["route"] == "unclear" and timeout["differences"] is None
    assert refusal["google"]["status"] == "refused" and refusal["decider"]["status"] == "failed"
    assert summary["google"]["timing_budgets"] == {
        "original": {"seconds": 1.0, "completed_or_refused": 1, "fraction_of_all_calls": 1 / 3},
        "configured": {"seconds": 5.0, "completed_or_refused": 2, "fraction_of_all_calls": 2 / 3},
    }
    assert summary["google"]["unknown_cost_usd_calls"] == 3
    assert (
        summary["decider"]["known_input_tokens"] == 18
        and summary["decider"]["unknown_cost_usd_calls"] == 1
    )


async def test_replay_rejects_tampered_input_before_opening_transport(report, tmp_path):
    call = report["cases"][0]["runs"][0]["attempts"][0]["D_invocations"][0]
    call["request"]["input"][0]["content"] = "changed"
    output = tmp_path / "private.jsonl"
    with pytest.raises(ValueError, match="changed frozen"):
        await replay_decisions(
            report,
            build=report["relay_build"],
            cases=None,
            output=output,
            transport_factory=lambda: pytest.fail("No live access"),
        )
    assert not output.exists()


async def test_replay_applies_frozen_timeout_instead_of_its_own_default(report, tmp_path, clock):
    class Slow:
        async def prepare(self):
            pass

        async def classify(self, **_):
            await asyncio.Future()

        async def close(self):
            pass

    report["measurement"]["classifier_budget_seconds"] = 0.005
    async with asyncio.timeout(0.8):
        summary = await replay_decisions(
            report,
            build=report["relay_build"],
            cases=None,
            output=tmp_path / "slow.jsonl",
            transport_factory=Slow,
        )
    assert summary["decider"]["statuses"] == {"timeout": 3}
    assert summary["decider"]["timing_budgets"]["configured"]["fraction_of_all_calls"] == 0


async def test_replay_flushes_external_cancellation_without_synthesizing_a_reply(
    report, tmp_path, clock
):
    class Cancelled:
        async def prepare(self):
            pass

        async def classify(self, **kwargs):
            raise asyncio.CancelledError

        async def close(self):
            pass

    output = tmp_path / "partial.jsonl"
    with pytest.raises(asyncio.CancelledError):
        await replay_decisions(
            report,
            build=report["relay_build"],
            cases=None,
            output=output,
            transport_factory=Cancelled,
        )
    header, pair = map(json.loads, output.read_text(encoding="utf-8").splitlines())
    assert header["planned_calls"] == 3
    assert pair["decider"]["status"] == "cancelled" and pair["decider"]["returned_model"] is None
    assert pair["google"]["status"] == "completed" and pair["differences"] is None


async def test_muse_refuses_api_billing_before_model_access(manifest, tmp_path, monkeypatch):
    path = tmp_path / "context.json"
    cli.write_json(path, manifest)
    monkeypatch.setattr(cli, "make_models", lambda *_: pytest.fail("Must not start sign-in"))
    args = cli.parser().parse_args(
        [
            "run",
            "--relay-context",
            str(path),
            "--relay-build",
            manifest["relay_build"],
            "--source-revision",
            "a" * 40,
        ]
    )
    with pytest.raises(ValueError, match="subscription-only"):
        await cli.execute(args)


async def test_rolling_google_tokens_constrain_dispatch_and_missing_usage_holds_only_google(
    manifest, clock
):
    classifier = deepcopy(manifest["contexts"]["classify"])
    classifier["questions"]["route"]["instructions"] = "s" * 27000
    gate = pacing.MuseCampaignPacing(classifier)

    async def dispatch(text, tokens):
        wait = await gate.before_speak(text, [])
        state = pacing.classification_input(
            text, recent_messages=[], active_task=None, last_puri_action=None
        )
        reserve = gate.start_google(state)
        gate.finish_google(reserve, {"usage": {"input_tokens": tokens}})
        return wait, reserve

    first_wait, first_bound = await dispatch("short", 5780)
    assert first_wait == pytest.approx(60.1) and first_bound > 27000
    long_text = "한" * 2500
    for _ in range(3):
        wait, tightened = await dispatch(long_text, 9000)
        assert wait == pytest.approx(10.1) and 9000 < tightened < first_bound
    wait, _ = await dispatch(long_text, None)
    assert wait > 10.1
    async with gate.muse() as muse_wait:
        assert muse_wait == 0
    wait, _ = await dispatch("next", 5780)
    assert wait == pytest.approx(60.1)


async def test_pacing_preserves_over_reservation_receipt_and_stops(manifest, clock):
    gate = pacing.MuseCampaignPacing(manifest["contexts"]["classify"])
    app = runner.ScenarioApp(select_scenarios(["recognition-capture-off"])[0])

    class Oversize:
        async def classify(self, **kwargs):
            return {"model": GOOGLE, "usage": {"input_tokens": 50001}}

    recording = runner.RecordingTransport(Oversize(), app, gate)
    await gate.before_speak("hi", [])
    with pytest.raises(pacing.MeasurementStopped, match="classifier_usage_exceeded_reservation"):
        await recording.classify(input=[{"role": "user", "content": "hi"}], turn_id="0" * 32)
    assert recording.calls[0]["response"]["usage"]["input_tokens"] == 50001
    with pytest.raises(pacing.MeasurementStopped, match="classifier_usage_exceeded_reservation"):
        await gate.before_speak("follow up", [])


@pytest.fixture
def muse_failure_wire():
    def make(reason, selected, cost):
        receipt = {
            "requested_model": MUSE,
            "model": MUSE,
            "selected_model": selected,
            "reason": reason,
            "usage": {"cost": cost},
        }
        payload = {
            "type": "error",
            "error": {"code": "service_shutdown", "provider_receipt": receipt},
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(payload)}\n\n",
        )

    return make


@pytest.mark.parametrize(
    ("charge", "selected", "expected", "provider_outcome"),
    [
        (0.01, "meta/muse-ember-1.1-20261208:free", "free_cost_conflict", "completed"),
        (0.01, "meta/muse-ember-1.1-20261208:free", "free_cost_conflict", "failed"),
        (0, DECIDER, "unexpected_model", "failed"),
        (None, None, None, "completed"),
        (None, None, None, "google_502"),
    ],
)
async def test_muse_continuation_evidence_and_qualification(
    manifest,
    clock,
    monkeypatch,
    tmp_path,
    charge,
    selected,
    expected,
    provider_outcome,
    muse_failure_wire,
):
    case = select_scenarios(["recognition-capture-off"])[0]
    monkeypatch.setattr(runner, "monotonic", clock.monotonic)
    google_starts = []

    class Tagged:
        def __init__(self, app):
            self.base = runner.controlled_transport(app)
            self.responses = 0

        def __getattr__(self, key):
            return getattr(self.base, key)

        async def classify(self, **kwargs):
            google_starts.append(clock.now)
            if provider_outcome == "google_502" and len(google_starts) == 1:
                clock.now += 0.75
                with monkeypatch.context() as patch:
                    patch.setattr(
                        self.base._client,
                        "_transport",
                        httpx.MockTransport(
                            lambda _: httpx.Response(
                                502, json={"error": {"code": "upstream_unavailable"}}
                            )
                        ),
                    )
                    return await self.base.classify(**kwargs)
            result = await self.base.classify(**kwargs)
            return {
                **result,
                "requested_model": GOOGLE,
                "model": GOOGLE,
                "usage": {"input_tokens": 500},
            }

        async def respond(self, **kwargs):
            self.responses += 1
            clock.now += 0.25
            if provider_outcome == "failed" and self.responses == 2:
                wire = muse_failure_wire(expected, selected, charge)
                with monkeypatch.context() as patch:
                    patch.setattr(
                        self.base._client, "_transport", httpx.MockTransport(lambda _: wire)
                    )
                    async for event in self.base.respond(**kwargs):
                        yield event
                return
            async for event in self.base.respond(**kwargs):
                if event["type"] == "completed":
                    event["response"].update(
                        requested_model=MUSE, model=MUSE, relay_tools_enabled=kwargs["allow_tools"]
                    )
                    if self.responses == 2:
                        event["response"]["usage"] = {} if charge is None else {"cost": charge}
                        if selected is not None:
                            event["response"]["selected_model"] = selected
                yield event

    class OfflineModels(runner.ControlledModels):
        attempts = []

        async def prepare(self):
            pass

        async def close(self):
            pass

    async def attempt(scenario, models, factory, **kwargs):
        return await runner.run_attempt(scenario, models, Tagged, **kwargs)

    monkeypatch.setattr(cli, "make_models", lambda *args, **kwargs: OfflineModels())
    monkeypatch.setattr(cli, "run_attempt", attempt)
    context, output = tmp_path / "context.json", tmp_path / "campaign.json"
    cli.write_json(context, manifest)
    args = cli.parser().parse_args(
        [
            "run",
            "--case",
            case.id,
            "--source-revision",
            "a" * 40,
            "--relay-context",
            str(context),
            "--relay-build",
            manifest["relay_build"],
            "--relay",
            "http://localhost:1/v1/respond",
            "--broker",
            "http://localhost:1",
            "--isolated-staging",
            "--subscription-only",
            "--output",
            str(output),
        ]
    )
    assert await cli.execute(args) == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    result = report["cases"][0]["runs"][0]["attempts"][0]
    calls = result["M_invocations"]
    assert calls[1]["pacing_wait_seconds"] == pytest.approx(3.1)
    assert calls[1]["elapsed_seconds"] == pytest.approx(0.25)
    assert result["D_invocations"][0]["pacing_wait_seconds"] == pytest.approx(60.1)
    if expected:
        assert result["status"] == "blocked" and result["error"] == expected
        assert calls[1]["measurement_exclusion"] == report["stopped_reason"] == expected
        assert (
            report["summary"]["saved_runs"] == 1
            and report["summary"]["case_statuses"]["incomplete"] == 1
        )
        if provider_outcome == "failed":
            assert calls[1]["status"] == "failed" and calls[1]["code"] == "service_shutdown"
            assert "response" not in calls[1]
            receipt = calls[1]["provider_receipt"]
        else:
            assert calls[1]["status"] == "completed"
            receipt = calls[1]["response"]
        assert receipt.get("selected_model") == selected
        journal = output.with_suffix(".attempts.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(entry)["M_invocations"][1] for entry in journal] == [calls[1]]
        assert "judgment" not in result and len(calls) == 2
        assert result["cost"]["known_puri_usd"] == charge
    else:
        assert report["summary"]["saved_runs"] == 3 and not report["live_pass"]
        assert result["judgment"]["status"] == "valid" and result["cost"]["unknown_puri_calls"] > 0
    if provider_outcome == "google_502":
        failed = result["D_invocations"][0]
        assert failed["status"] == "failed" and failed["http_status"] == 502
        assert failed["elapsed_seconds"] == pytest.approx(0.75) and "response" not in failed
        assert result["effective_decisions"][0]["source"] == "fallback"
        assert calls[0]["response"]["requested_model"] == MUSE
        assert google_starts[1] - google_starts[0] >= 0.75 + pacing.WINDOW_SECONDS


@pytest.mark.parametrize(
    ("model", "selected", "cost", "exclusion"),
    [
        ("perplexity/pplx-decider-v1.3-20261112", None, 0.03, "free_cost_conflict"),
        (DECIDER, "perplexity/other", 0, "unexpected_model"),
        ("different/model", None, None, "unexpected_model"),
        ("perplexity/pplx-decider-v1.3-20261112", None, None, None),
    ],
)
async def test_replay_retains_conflicts_without_counting_exact_free_pairs(
    report, clock, tmp_path, model, selected, cost, exclusion
):
    answers = report["cases"][0]["runs"][0]["attempts"][0]["D_invocations"][0]["response"][
        "answers"
    ]

    class Receipt:
        async def prepare(self):
            pass

        async def close(self):
            pass

        async def classify(self, **_):
            return {
                "requested_model": DECIDER,
                "model": model,
                "selected_model": selected,
                "usage": {} if cost is None else {"cost": cost},
                "answers": answers,
            }

    path = tmp_path / "pairs.jsonl"
    summary = await replay_decisions(
        report, build=report["relay_build"], cases=None, output=path, transport_factory=Receipt
    )
    pair = json.loads(path.read_text(encoding="utf-8").splitlines()[1])
    assert pair["decider"]["cost_usd"] == cost and pair["decider"]["selected_model"] == selected
    if exclusion:
        assert summary["stopped_reason"] == pair["decider"]["status"] == exclusion
        assert summary["attempted_pairs"] == 1 and summary["paired_decisions"] == 0
        assert summary["decider"]["known_cost_usd"] == (cost or 0)
        assert pair["decider"]["answers"] == answers and pair["differences"] is None
    else:
        assert summary["attempted_pairs"] == 3 and summary["paired_decisions"] == 1
        assert summary["decider"]["unknown_cost_usd_calls"] == 3


async def assert_failed_replay_wire(report, tmp_path, wire, receipt, exclusion):
    transport = AgentRelayTransport(
        "http://127.0.0.1:1/v1/respond", StaticToken("synthetic"), allow_loopback_http=True
    )
    transport._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: wire), trust_env=False
    )
    output = tmp_path / "rejected.jsonl"
    summary = await replay_decisions(
        report,
        build=report["relay_build"],
        cases=None,
        output=output,
        transport_factory=lambda: transport,
    )
    header, pair, end = map(json.loads, output.read_text(encoding="utf-8").splitlines())
    decider = pair["decider"]
    assert (
        header["planned_calls"] == 3
        and summary["attempted_pairs"] == 1
        and summary["paired_decisions"] == 0
    )
    assert decider["transport_status"] == "failed" and decider["code"] == "service_shutdown"
    assert decider["provider_receipt"] == receipt and decider["returned_model"] == receipt.get(
        "model"
    )
    assert (
        decider["answers"] is None and decider["decision"] is None and pair["differences"] is None
    )
    assert decider["status"] == summary["stopped_reason"] == exclusion
    cost = receipt.get("usage", {}).get("cost")
    assert decider["cost_usd"] == cost and summary["decider"]["known_cost_usd"] == (
        0 if cost is None else cost
    )
    assert summary["decider"]["unknown_cost_usd_calls"] == int(cost is None)
    assert end["summary"] == summary


@pytest.mark.parametrize(
    ("fields", "exclusion"),
    [
        ({"model": MUSE, "reason": "unexpected_model"}, "unexpected_model"),
        ({"reason": "unexpected_model"}, "unexpected_model"),
        (
            {"reason": "free_cost_conflict", "usage": {"input_tokens": 7, "cost": 0.014}},
            "free_cost_conflict",
        ),
    ],
)
async def test_failed_replay_wire_is_preserved_not_a_model_reply(
    report, clock, tmp_path, fields, exclusion
):
    receipt = {"requested_model": DECIDER, **fields}
    wire = httpx.Response(
        503, json={"error": {"code": "service_shutdown", "provider_receipt": receipt}}
    )
    await assert_failed_replay_wire(report, tmp_path, wire, receipt, exclusion)


async def test_muse_waits_for_previous_stream_to_finish_and_then_spaces_dispatch(manifest, clock):
    gate = pacing.MuseCampaignPacing(manifest["contexts"]["classify"])
    entered = asyncio.Event()

    async def another_call():
        entered.set()
        async with gate.muse() as waited:
            return waited

    async with gate.muse():
        task = asyncio.create_task(another_call())
        await entered.wait()
        assert not task.done()
        clock.now += 7
    assert await task == pytest.approx(7 + 3.1)


async def test_upper_history_projection_does_not_reject_smaller_actual_input(manifest, clock):
    gate = pacing.MuseCampaignPacing(manifest["contexts"]["classify"])
    text = "\u0000" * 7750
    await gate.before_speak(text, [])
    actual = pacing.classification_input(
        text, recent_messages=[], active_task=None, last_puri_action=None
    )
    assert gate.start_google(actual) < pacing.GOOGLE_TPM


async def test_refuses_concurrent_muse_campaign_before_signin(manifest, tmp_path, monkeypatch):
    path = tmp_path / "context.json"
    cli.write_json(path, manifest)
    monkeypatch.setattr(cli, "make_models", lambda *_: pytest.fail("Must not start sign-in"))
    args = cli.parser().parse_args(
        [
            "run",
            "--relay-context",
            str(path),
            "--relay-build",
            manifest["relay_build"],
            "--source-revision",
            "a" * 40,
            "--subscription-only",
            "--dialogue-concurrency",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="one active dialogue"):
        await cli.execute(args)
