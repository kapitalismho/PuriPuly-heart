from __future__ import annotations

import json
from collections import Counter

from . import activation
from .delivery import (
    CUTOVER_END_MS,
    PRIORITY,
    UNITS,
    Provisional,
    Revision,
    SelfMT,
    Unit,
    PLAIN_FINAL,
    _replay,
    _scope_at,
    _summary,
)

TRANSITIONS = ("pinned", "drain", "drain_shadow")


def _per_unit(result: dict) -> dict:
    return {
        label: {
            "capture_route": row["capture_scope"]["route"],
            "crossed_cutover": row["crossed_cutover"],
            "first_readable_ms": row["first_readable_ms"],
            "final_translated_ms": row["final_translated_ms"],
            "missing_final_reason": row["missing_final_reason"],
            "selected_from": row["selected_from"],
        }
        for label, row in result["samples"].items()
    }


def _handoffs(result: dict) -> dict:
    rows = [r for r in result["admission_audit"] if r["status"] == "handed_off"]
    return {
        "count_by_boundary": dict(Counter(r["boundary"] for r in rows)),
        "units": sorted({r["unit"] for r in rows}),
    }


def _semantic_duplicates(result: dict) -> int:
    published = Counter()
    for r in result["admission_audit"]:
        if r["boundary"] == "caption" and r["status"] == "accepted":
            published[r["unit"]] += 1
    return sum(count - 1 for count in published.values() if count > 1)


def _asymmetric(trace, transition: str) -> dict:
    sender_trace = [row for row in trace if row[0] <= 1000]
    sender_trace.append((5750, *_scope_at(trace, 5500)))
    workload = (
        Unit("old_receiver_tag", "bob", "old-tag", 5550, 5600, 5700, 160, (Revision(5630, 60),), "pr472-n1"),
        Unit("fresh_receiver_tag", "bob", "fresh-tag", 5790, 5830, 5960, 160,
             (Revision(5880, 60, SelfMT(5840, 30, provisional=Provisional(5830, "I'm heading back now.", PLAIN_FINAL))),),
             "pr472-n1"),
    )
    result = _replay(trace, "ready_only", workload, sender_trace=sender_trace, transition=transition)
    return {
        label: {"final_translated_ms": row["final_translated_ms"], "missing_final_reason": row["missing_final_reason"],
                "selected_from": row["selected_from"]}
        for label, row in result["samples"].items()
    }


def run() -> dict:
    trace = [tuple(row) for row in activation.trace() if row[0] <= CUTOVER_END_MS]
    hazards = activation.run()["scenarios"]["delivery"]["hazards"]
    baseline_trace = [(*row[:3], "legacy") for index, row in enumerate(trace)
                      if index == 0 or row[1] != trace[index - 1][1]]
    baseline = _replay(baseline_trace, "existing_peer")
    baseline["summary"] = _summary(baseline, baseline, hazards)
    out = {
        "evidence": "Same deterministic delivery fixture as delivery.py; only the receiver-side transition rule changes. "
                    "Sender outbound authorization (no dispatch after an observed change, no dispatch for units "
                    "crossing a cutoff) and the room/session cutoff are unchanged.",
        "transitions": {
            "pinned": "delivery.py rule: drop in-flight work and whole units after any generation change",
            "drain": "Within the same session, work stamped with the unit's capture scope continues after a "
                     "generation/route change; new units use the new route",
            "drain_shadow": "drain, plus receiver Peer recognition stays warm during direct; a direct-captured unit "
                            "that crosses a cutoff (never dispatched by the sender) publishes from Peer",
        },
        "activation_trace": trace,
        "existing_peer": {"per_unit": _per_unit(baseline), "summary": baseline["summary"]},
        "direct": {},
    }
    for transition in TRANSITIONS:
        result = _replay(trace, "original_only", transition=transition)
        result["summary"] = _summary(result, baseline, hazards)
        out["direct"][transition] = {
            "per_unit": _per_unit(result),
            "handoffs": _handoffs(result),
            "caption_duplicates": _semantic_duplicates(result),
            "summary": result["summary"],
            "asymmetric_old_generation_control": _asymmetric(trace, transition),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=True, indent=2))
