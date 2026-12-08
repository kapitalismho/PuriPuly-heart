from __future__ import annotations

import asyncio
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from puripuly_heart.app.ports.agent_chat import AgentTransportError
from puripuly_heart.app.services.agent_chat.routing import extract_decision

from . import pacing
from .relay_context import (
    DECIDER,
    GOOGLE,
    call_receipt,
    candidate_exclusion,
    digest,
    reported_cost,
    validate_relay_context,
)

ORIGINAL_DECISION_BUDGET_SECONDS = 1.0


def _measurement(call: dict, target: str) -> dict:
    response = call_receipt(call)
    status = call["status"]
    usage = response.get("usage")
    decision = None
    if exclusion := candidate_exclusion(call, target):
        status = exclusion
    elif status == "completed":
        decision = asdict(extract_decision(response))
        if decision["reason"] == "classification_refused":
            status = "refused"
            decision = None
        elif decision["source"] != "model":
            status = "invalid"
            decision = None
    elif call.get("fallback_code") == "classify_timeout":
        status = "timeout"
    return {
        "status": status,
        **(
            {"provider_receipt": call["provider_receipt"], "transport_status": call["status"]}
            if "provider_receipt" in call
            else {}
        ),
        "code": call.get("code"),
        "elapsed_seconds": call.get("elapsed_seconds"),
        "pacing_wait_seconds": call.get("pacing_wait_seconds"),
        "requested_model": response.get("requested_model", target),
        "returned_model": (
            None if response.get("model_source") == "request" else response.get("model")
        ),
        "model_source": response.get("model_source"),
        "selected_model": response.get("selected_model"),
        "provider": response.get("provider"),
        "usage": usage,
        "cost_usd": reported_cost(usage),
        "answers": response.get("answers"),
        "decision": decision,
    }


def _capture(report, build, cases):
    manifest = validate_relay_context(report.get("relay_contexts"), relay_build=build)
    if (
        report.get("format") != "puri-agent-simulator-1"
        or report.get("controlled_smoke") is not False
        or report.get("relay_build") != build
        or manifest.get("export_provenance", {}).get("model_policy") != "muse-benchmark"
        or report.get("measurement", {}).get("relay_context_sha256") != digest(manifest)
        or not report.get("measurement", {}).get("subscription_only")
    ):
        raise ValueError("Replay requires a live subscription-only Muse benchmark from this build")
    attempts = {}
    for case in report["cases"]:
        if cases and case["id"] not in cases:
            continue
        for run in case["runs"]:
            for attempt in run["attempts"]:
                key = attempt["id"]
                if key in attempts or attempt.get("controlled") is not False:
                    raise ValueError("Duplicate or controlled decision capture")
                calls = attempt["D_invocations"]
                ids = set()
                for call in calls:
                    if (
                        call["id"] in ids
                        or call.get("method") != "classify"
                        or call.get("input_sha256") != digest(call["request"]["input"])
                    ):
                        raise ValueError("Invalid or changed frozen decision capture")
                    ids.add(call["id"])
                attempts[key] = calls
    if cases and set(cases) - {case["id"] for case in report["cases"]}:
        raise ValueError("Requested replay case absent from the source report")
    if not any(attempts.values()):
        raise ValueError("No captured decisions to replay")
    return attempts


def _tally(summary: dict, result: dict) -> None:
    status = result["status"]
    summary["statuses"][status] += 1
    elapsed = result["elapsed_seconds"]
    if status in {"completed", "refused"} and elapsed is not None:
        for timing in summary["timing_budgets"].values():
            timing["completed_or_refused"] += elapsed <= timing["seconds"]
    for field in ("cost_usd", "input_tokens", "output_tokens"):
        value = result["cost_usd"] if field == "cost_usd" else (result["usage"] or {}).get(field)
        if type(value) not in (int, float) or value < 0:
            summary["unknown_" + field + "_calls"] += 1
        else:
            summary["known_" + field] += value


async def replay_decisions(
    report,
    *,
    build,
    cases,
    output,
    transport_factory,
    min_interval=pacing.OPENROUTER_INTERVAL_SECONDS,
):
    if not math.isfinite(min_interval) or min_interval < pacing.OPENROUTER_INTERVAL_SECONDS:
        raise ValueError(
            f"Replay pacing must be finite and at least {pacing.OPENROUTER_INTERVAL_SECONDS} seconds"
        )
    attempts = _capture(report, build, cases)
    budget = report["measurement"].get("classifier_budget_seconds")
    if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("Replay requires the classifier budget frozen in the source report")
    n = sum(map(len, attempts.values()))
    header = {
        "format": "puri-decision-replay-1",
        "relay_build": build,
        "relay_context_sha256": digest(report["relay_contexts"]),
        "measurement": report["measurement"],
        "attempt_call_counts": {key: len(calls) for key, calls in attempts.items()},
        "planned_calls": n,
        "classifier_budget_seconds": budget,
        "min_interval_seconds": min_interval,
        "clean_window_seconds": pacing.WINDOW_SECONDS,
        "basis": "Client classify dispatch to terminal reply or failure; excludes pacing and token preparation. Refusals count as terminal replies, not usable classifications. Independent candidates, not chain latency or responder quality.",
    }
    summary = {
        "attempted_pairs": 0,
        "paired_decisions": 0,
        "divergent_decisions": 0,
        **{
            side: {
                "statuses": Counter(),
                "timing_budgets": {
                    "original": {
                        "seconds": ORIGINAL_DECISION_BUDGET_SECONDS,
                        "completed_or_refused": 0,
                    },
                    "configured": {"seconds": budget, "completed_or_refused": 0},
                },
                **{
                    key: 0
                    for field in ("cost_usd", "input_tokens", "output_tokens")
                    for key in ("known_" + field, "unknown_" + field + "_calls")
                },
            }
            for side in ("google", "decider")
        },
    }
    next_dispatch = pacing.monotonic() + pacing.WINDOW_SECONDS
    with Path(output).open("x", encoding="utf-8") as stream:

        def save(value):
            stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()

        save(header)
        for attempt_id, calls in attempts.items():
            if not calls:
                continue
            transport = transport_factory()
            try:
                for call in calls:
                    row = {
                        "attempt_id": attempt_id,
                        "call_id": call["id"],
                        "turn": call["turn"],
                        "input_sha256": call["input_sha256"],
                        "google": _measurement(call, GOOGLE),
                        "app_decision": call.get("decision"),
                    }
                    captured = {}
                    try:
                        await transport.prepare()
                        captured["pacing_wait_seconds"] = await pacing.wait_until(next_dispatch)
                        started = monotonic()
                        next_dispatch = pacing.monotonic() + min_interval
                        try:
                            async with asyncio.timeout(budget):
                                captured["response"] = await transport.classify(**call["request"])
                        finally:
                            captured["elapsed_seconds"] = monotonic() - started
                        captured["status"] = "completed"
                    except (TimeoutError, AgentTransportError, asyncio.CancelledError) as error:
                        captured["status"] = (
                            "timeout"
                            if isinstance(error, TimeoutError)
                            else (
                                "cancelled"
                                if isinstance(error, asyncio.CancelledError)
                                else "failed"
                            )
                        )
                        captured["code"] = getattr(error, "code", type(error).__name__)
                        if (receipt := getattr(error, "provider_receipt", None)) is not None:
                            captured["provider_receipt"] = receipt
                        if isinstance(error, asyncio.CancelledError):
                            raise
                    finally:
                        if "status" in captured:
                            row["decider"] = _measurement(captured, DECIDER)
                            left, right = row["google"]["decision"], row["decider"]["decision"]
                            row["differences"] = (
                                [
                                    field
                                    for field in (
                                        "route",
                                        "effort",
                                        "context_modules",
                                        "context_relation",
                                        "context_reason",
                                        "reason",
                                    )
                                    if left[field] != right[field]
                                ]
                                if left is not None and right is not None
                                else None
                            )
                            save(row)
                            summary["attempted_pairs"] += 1
                            summary["paired_decisions"] += row["differences"] is not None
                            summary["divergent_decisions"] += bool(row["differences"])
                            for side in ("google", "decider"):
                                _tally(summary[side], row[side])
                    if row["decider"]["status"] in {"unexpected_model", "free_cost_conflict"}:
                        summary["stopped_reason"] = row["decider"]["status"]
                        break
            finally:
                await transport.close()
            if "stopped_reason" in summary:
                break
        for side in ("google", "decider"):
            for timing in summary[side]["timing_budgets"].values():
                timing["fraction_of_all_calls"] = (
                    timing["completed_or_refused"] / summary["attempted_pairs"]
                )
        save({"summary": summary})
    return summary
