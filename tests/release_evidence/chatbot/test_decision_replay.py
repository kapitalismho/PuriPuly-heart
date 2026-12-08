from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import httpx
import pytest

from benchmarks.chatbot import __main__ as cli
from benchmarks.chatbot.decision_replay import replay_decisions
from benchmarks.chatbot.judging import model_judge_payload
from benchmarks.chatbot.relay_context import DECIDER, GOOGLE, MUSE, digest, validate_relay_context
from benchmarks.chatbot.runner import StaticToken
from puripuly_heart.app.adapters.agent_relay_transport import AgentRelayTransport
from puripuly_heart.app.services.agent_chat.modules import MODULES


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


async def test_replay_uses_identical_inputs_and_measured_google_not_app_fallback(report, tmp_path):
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
        min_interval=0,
    )
    assert actual == [call["request"] for call in calls]
    header, pair, timeout, refusal, final = map(
        json.loads, output.read_text(encoding="utf-8").splitlines()
    )
    assert header["planned_calls"] == 3 and final["summary"] == summary
    assert pair["decider"]["returned_model"] == dated and pair["decider"]["provider"] is None
    assert pair["google"]["returned_model"] is None and pair["google"]["requested_model"] == GOOGLE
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


async def test_replay_applies_frozen_timeout_instead_of_its_own_default(report, tmp_path):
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
            min_interval=0,
        )
    assert summary["decider"]["statuses"] == {"timeout": 3}
    assert summary["decider"]["timing_budgets"]["configured"]["fraction_of_all_calls"] == 0


async def test_replay_flushes_external_cancellation_without_synthesizing_a_reply(report, tmp_path):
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
