from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
from adapters import gpu_events, record_core, record_worker
from core import join_text
from score import percentiles, units

SENTENCE_END = "。．.？?！!"
BOUNDARY_WINDOW_UNITS = 3
LEAKAGE_MATCH_RATIO = 0.5
SELF_PATHS = (
    "Self: the app's core plays the PCM at 1x through Talk's cutting (see vad_policy), its "
    "recognition queue and the recognizer; segments are joined here only for reading and "
    "scoring. Not exercised: opening a microphone, mute, translation and display."
)
PEER_PATHS = (
    "Peer: the app's core plays the PCM at 1x through Listen's cutting (4 s/5 s pause steps, 6 s "
    "deadline with 300 ms repeated, SmartTurn at the production threshold), its recognition "
    "queue and the recognizer; segments are joined here only for scoring. The mixed two-speaker "
    "window is one Peer channel: not loopback capture, captions or translation."
)
# How long a pause lasts at least when SmartTurn heard that the speaker would go on.
CONTINUED_PAUSE_MS = 800
PAUSE_TOLERANCE_S = 0.064


def reference_units(text):
    result = []
    for piece in re.split(f"([{re.escape(SENTENCE_END)}])", text):
        if piece and piece in SENTENCE_END:
            if result:
                result[-1][1] = True
        else:
            result.extend([unit, False] for unit in units(piece, "ja"))
    return result


def alignment(reference, hypothesis):
    """Levenshtein path as (operation, reference index, hypothesis index) tuples."""
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = [[0] * columns for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(columns):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, columns):
            cost[i][j] = min(
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
                cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )
    path, i, j = [], rows - 1, columns - 1
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            path.append(("match" if reference[i - 1] == hypothesis[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            path.append(("delete", i - 1, j))
            i -= 1
        else:
            path.append(("insert", i, j - 1))
            j -= 1
    return path[::-1]


def repeated_join(left, right):
    for size in range(min(len(left), len(right)), 1, -1):
        if left[-size:] == right[:size]:
            return "".join(right[:size])
    return ""


def boundary_cases(turns, rows, channel, language):
    if language != "ja":
        return []
    parts = sorted(
        (row for row in rows if row["channel"] == channel and row["source_end_s"] is not None),
        key=lambda row: row["source_end_s"],
    )
    bounds = {
        turn["id"]: (turn["offset_s"], turn["offset_s"] + turn["duration_s"]) for turn in turns
    }
    overlaps = [
        {turn_id for turn_id, span in bounds.items() if overlap_s(row, *span) > 0} for row in parts
    ]
    turns_by_id = {turn["id"]: turn for turn in turns}
    cases = {}
    attributable = {}
    for index, (left, right) in enumerate(zip(parts, parts[1:])):
        cut = left["source_end_s"]
        possible = sorted(
            turn_id
            for turn_id in overlaps[index] & overlaps[index + 1]
            if bounds[turn_id][0] < cut < bounds[turn_id][1]
        )
        if not possible:
            continue
        if cut in cases:
            cases[cut]["attribution"] = "multiple_segment_pairs_at_cut"
            continue
        case = cases[cut] = {
            "turn_id": possible[0] if len(possible) == 1 else None,
            "candidate_turn_ids": possible,
            "channel": channel,
            "left_segment": left["id"],
            "right_segment": right["id"],
            "cut_s": cut,
            "seal_reason": left.get("seal_reason"),
            "delivery_decision": left.get("delivery_decision"),
            "left_status": left["status"],
            "right_status": right["status"],
            "left_tail": left["text"][-12:],
            "right_head": right["text"][:12],
        }
        if len(possible) != 1:
            case["attribution"] = "multiple_source_turns_at_cut"
        elif not turns_by_id[possible[0]].get("reference_available"):
            case["attribution"] = "reference_unavailable"
        else:
            attributable.setdefault(possible[0], []).append((index, case))

    for turn_id, candidates in attributable.items():
        indexes = [i for i, involved in enumerate(overlaps) if turn_id in involved]
        turn_parts = [parts[i] for i in indexes]
        reason = (
            "segment_overlaps_multiple_source_turns"
            if any(len(overlaps[i]) > 1 for i in indexes)
            else (
                "missing_segment_transcript"
                if any(row["status"] != "final" or not row["text"] for row in turn_parts)
                else None
            )
        )
        candidates = [(i, case) for i, case in candidates if "attribution" not in case]
        if reason is not None:
            for _, case in candidates:
                case["attribution"] = reason
            continue
        if not candidates:
            continue
        reference = reference_units(turns_by_id[turn_id]["reference"])
        text_units = [units(row["text"], "ja") for row in turn_parts]
        hypothesis = [unit for part in text_units for unit in part]
        path = alignment([unit for unit, _ in reference], hypothesis)
        offsets = dict(zip(indexes, np.cumsum([len(part) for part in text_units]).tolist()))
        edits = {i: Counter() for i, _ in candidates}
        for operation, _, offset in path:
            if operation in {"insert", "delete"}:
                nearest = min(edits, key=lambda i: abs(offsets[i] - offset))
                if abs(offsets[nearest] - offset) <= BOUNDARY_WINDOW_UNITS:
                    edits[nearest][operation] += 1
        for index, case in candidates:
            join = offsets[index]
            aligned = [op[1] for op in path if op[0] != "insert" and op[2] < join]
            reference_closed = bool(aligned) and reference[aligned[-1]][1]
            raw = (parts[index].get("raw_text") or parts[index]["text"]).rstrip()
            closes = bool(raw) and raw[-1] in SENTENCE_END
            pos = indexes.index(index)
            case.update(
                attribution="scored",
                repeated_at_join=repeated_join(text_units[pos], text_units[pos + 1]),
                deleted_units_near_join=edits[index]["delete"],
                inserted_units_near_join=edits[index]["insert"],
                left_ends_with_sentence_closure=closes,
                reference_sentence_end_at_join=reference_closed,
                false_sentence_closure=closes and not reference_closed,
            )
    return list(cases.values())


def boundary_totals(cases):
    scored = [case for case in cases if case["attribution"] == "scored"]
    return {
        "joins": len(cases),
        "by_seal_reason": dict(Counter(case["seal_reason"] for case in cases)),
        "scored_joins": len(scored),
        "by_attribution": dict(Counter(case["attribution"] for case in cases)),
        "joins_with_deleted_units": sum(case["deleted_units_near_join"] > 0 for case in scored),
        "deleted_units_near_joins": sum(case["deleted_units_near_join"] for case in scored),
        "joins_with_inserted_units": sum(case["inserted_units_near_join"] > 0 for case in scored),
        "inserted_units_near_joins": sum(case["inserted_units_near_join"] for case in scored),
        "joins_with_repeated_text": sum(bool(case["repeated_at_join"]) for case in scored),
        "left_sentence_closures": sum(case["left_ends_with_sentence_closure"] for case in scored),
        "false_sentence_closures": sum(case["false_sentence_closure"] for case in scored),
        "window_units": BOUNDARY_WINDOW_UNITS,
        "definition": (
            "Japanese only: physical joins between consecutive segments inside a source turn. "
            "Score only when the turn's segments cannot contain another annotated turn and have "
            "final text. Other joins are retained with an attribution reason. Counts align "
            "normalized Japanese characters to the turn reference, assigning each insertion "
            f"or deletion to its nearest scored join within {BOUNDARY_WINDOW_UNITS} characters. "
            "Repeated text is an identical suffix/prefix of at least two characters. False "
            "closure is a sentence ending at the left segment without an aligned reference ending."
        ),
    }


def overlap_s(row, start, end):
    if row["source_end_s"] is None:
        return 0.0
    return max(0.0, min(row["source_end_s"], end) - max(row["source_start_s"], start))


def partner_leakage(partner_turns, self_turns, rows, channel, language):
    """Partner speech recognized on a single-speaker Self track."""
    rows = [row for row in rows if row["channel"] == channel]
    spans = [(t["offset_s"], t["offset_s"] + t["duration_s"]) for t in self_turns]
    turns = []
    for turn in partner_turns:
        start, end = turn["offset_s"], turn["offset_s"] + turn["duration_s"]
        covering = sorted(
            (row for row in rows if overlap_s(row, start, end) > 0),
            key=lambda row: row["source_start_s"],
        )
        partner_only = [row for row in covering if not any(overlap_s(row, *span) for span in spans)]
        text = join_text([row["text"] for row in covering if row["status"] == "final"])
        own = join_text(
            [
                t["reference"]
                for t in self_turns
                if any(
                    overlap_s(row, t["offset_s"], t["offset_s"] + t["duration_s"])
                    for row in covering
                )
            ]
        )
        hypothesis = units(text, language)
        unexplained = [
            hypothesis[op[2]]
            for op in alignment(units(own, language), hypothesis)
            if op[0] in ("insert", "sub")
        ]
        reference = units(turn["reference"], language)
        matched = sum(op[0] == "match" for op in alignment(reference, unexplained))
        nonempty_partner_only = [
            row for row in partner_only if row["status"] == "final" and row["text"]
        ]
        ratio = matched / len(reference) if reference else None
        turns.append(
            {
                "turn_id": turn["id"],
                "speaker_id": turn.get("speaker_id"),
                "covering_segments": [row["id"] for row in covering],
                "partner_only_segments": [row["id"] for row in partner_only],
                "partner_only_text": join_text([row["text"] for row in nonempty_partner_only]),
                "unexplained_units": len(unexplained),
                "reference_units": len(reference),
                "matched_reference_units": matched,
                "match_ratio": ratio,
                "likely_leakage": bool(nonempty_partner_only)
                or (ratio is not None and ratio >= LEAKAGE_MATCH_RATIO),
            }
        )
    return {
        "partner_turns": len(turns),
        "partner_turns_covered_by_segments": sum(bool(t["covering_segments"]) for t in turns),
        "partner_only_segments": sum(len(t["partner_only_segments"]) for t in turns),
        "partner_only_nonempty_turns": sum(bool(t["partner_only_text"]) for t in turns),
        "likely_leakage_turns": sum(t["likely_leakage"] for t in turns),
        "matched_reference_units": sum(t["matched_reference_units"] for t in turns),
        "reference_units": sum(t["reference_units"] for t in turns),
        "definition": (
            "Per partner turn: Self segments overlapping it, segments overlapping no Self "
            "turn (partner-only), and partner reference units Levenshtein-matched within the "
            "covering output units that the overlapping Self references do not explain "
            "(insertions/substitutions). Likely leakage = nonempty partner-only output or match "
            f"ratio >= {LEAKAGE_MATCH_RATIO}. Recognition errors can match common characters "
            "by chance; partner audibility in the track is not independently established."
        ),
        "turns": turns,
    }


def source_coverage(turns, rows, channels):
    coverage = []
    for channel in channels:
        for turn in turns:
            end = turn.get("speech_end_s")
            candidates = [
                row
                for row in rows
                if row["channel"] == channel
                and end is not None
                and row["source_end_s"] is not None
                and row["source_start_s"] <= end <= row["source_end_s"]
            ]
            finals = [row for row in candidates if row["status"] == "final" and row["text"]]
            first = min((row["consumer_final_s"] for row in finals), default=None)
            coverage.append(
                {
                    "id": turn["id"],
                    "channel": channel,
                    "speech_end_s": end,
                    "reference_available": turn.get("reference_available", False),
                    "input_end_covered": bool(candidates),
                    "nonempty_final_covers_end": bool(finals),
                    "segment_ids": [row["id"] for row in candidates],
                    "speech_end_to_consumer_ms": (
                        (first - end) * 1000 if first is not None else None
                    ),
                }
            )
    return coverage


def delivery_decision(segment):
    if segment["seal_reason"] != "delivery_pause":
        return segment["seal_reason"]
    if segment["smart_turn"]:
        decision = segment["smart_turn"][-1]
        paused_s = segment["ended_s"] - segment["silence_ms"] / 1000
        same_pause = decision["wall_s"] >= paused_s - PAUSE_TOLERANCE_S
        long_enough = segment["silence_ms"] >= CONTINUED_PAUSE_MS
        if same_pause and (decision["decision"] != "continue" or long_enough):
            return f"smart_turn_{decision['decision']}"
    return "non_smart_turn_pause"


def segment_status(segment):
    failure = segment.get("failure") or {}
    if failure.get("fields", {}).get("native_reason") == "output_truncated":
        return "truncated"
    if failure.get("category") == "timeout" or segment.get("record", {}).get("timeout"):
        return "timeout"
    return "dropped" if segment["outcome"] in ("open", "cancelled") else segment["outcome"]


def replay_row(adapter, run, segment, turns, peer):
    key = f"{segment['channel']}-{segment['number']}"
    status = segment_status(segment)
    row = {
        "id": key,
        "channel": segment["channel"],
        "source_start_s": segment["start_s"],
        "source_end_s": segment["end_s"],
        "status": status,
        "text": adapter.shown_text(segment["text"]),
        "raw_text": None,
        "detected_language": None,
        "configured_language": adapter.language_hint,
    }
    if segment["end_s"] is None:
        row["failure_reason"] = (run.failure or {}).get("code") or "no terminal"
        return row
    row.update(enqueue_s=segment["ended_s"], seal_reason=segment["seal_reason"])
    if peer:
        row.update(
            delivery_pause_s=segment["silence_ms"] / 1000,
            delivery_decision=delivery_decision(segment),
            smart_turn_incomplete=segment["unfinished"],
            genuine_onset=segment["onset"],
        )
        if segment["smart_turn"]:
            row["smart_turn_decisions"] = segment["smart_turn"]
    overlapping = [
        turn
        for turn in turns
        if turn["offset_s"] < segment["end_s"]
        and turn["offset_s"] + turn["duration_s"] > segment["start_s"]
    ]
    ends = [
        turn["speech_end_s"]
        for turn in overlapping
        if turn.get("speech_end_s") is not None
        and segment["start_s"] <= turn["speech_end_s"] <= segment["end_s"]
    ]
    row["estimated_speech_end_s"] = max(ends, default=None)
    row["source_turn_ids"] = [turn["id"] for turn in overlapping]
    row["endpoint_ms"] = (segment["ended_s"] - max(ends)) * 1000 if ends else None
    if record := segment.get("record"):
        row.update(
            decode_ms=(record["finished_s"] - record["started_s"]) * 1000,
            queue_wait_ms=(record["started_s"] - record["arrived_s"]) * 1000,
            activation_generation=record["activation_generation"],
        )
        if "reload_validated_runtime" in record:
            row["reload_validated_runtime"] = record["reload_validated_runtime"]
        if "result" in record:
            record_worker(row, record["result"])
        if record.get("timeout"):
            row["isolated_worker_timeout"] = True
    elif segment["decodes"]:
        decode = segment["decodes"][-1]
        row.update(decode_ms=decode["decode_ms"], queue_wait_ms=decode["queue_ms"])
        record_core(row, segment)
    if segment["outcome"] == "open":
        row["failure_reason"] = (run.failure or {}).get("code") or "no terminal"
        return row
    row.update(
        app_outcome=segment["outcome"],
        failure_reason=(segment["failure"] or {}).get("code"),
        producer_final_s=segment["closed_s"],
        consumer_final_s=segment["received_s"],
        final_consumer_queue_ms=(segment["received_s"] - segment["closed_s"]) * 1000,
        speech_end_to_consumer_ms=(segment["received_s"] - max(ends)) * 1000 if ends else None,
    )
    return row


def queue_timeline(run):
    """How many cut segments wait for their text, at every change."""
    changes = []
    for segment in run.segments:
        if segment["end_s"] is None:
            continue
        length = (segment["end_s"] - segment["start_s"]) * 1000
        changes.append((segment["ended_s"], 1, length, segment))
        if "closed_s" in segment:
            changes.append((segment["closed_s"], -1, -length, segment))
            if segment["decodes"]:
                started = segment["closed_s"] - segment["decodes"][-1]["decode_ms"] / 1000
                changes.append((started, 0, 0.0, segment))
    timeline, pending, buffered = [], 0, 0.0
    for at, change, length, segment in sorted(changes, key=lambda item: item[:3]):
        pending += change
        buffered += length
        timeline.append(
            {
                "observation": ("worker_dispatch", "segment_cut", "text_told")[change],
                "channel": segment["channel"],
                "source_s": segment["end_s"],
                "wall_s": at,
                "pending": pending,
                "buffered_audio_ms": max(0.0, buffered),
            }
        )
    return timeline


async def replay(adapter, manifest, pcm, variant, output):
    channels = adapter.channels
    peer = channels == ("peer",)
    run = await adapter.listen(pcm)
    rows = [replay_row(adapter, run, segment, manifest["turns"], peer) for segment in run.segments]
    kinds = "delivered failed expired dropped replaced merged empty suppressed truncated timeout"
    counts = Counter(dict.fromkeys(kinds.split(), 0))
    counts.update("delivered" if row["status"] == "final" else row["status"] for row in rows)
    timeline = queue_timeline(run)
    ingress_end = max(
        [manifest["duration_s"], *(s["ended_s"] for s in run.segments if s["end_s"] is not None)]
    )
    waiting = sum(
        s["end_s"] is not None and s.get("closed_s", ingress_end) >= ingress_end
        for s in run.segments
    )
    stopped = (run.failure or {}).get("code")
    smart_turn = Counter(decision["reason"] for decision in run.smart_turn)
    turns = source_coverage(manifest["turns"], rows, channels)
    attempts = gpu_events(run) if adapter.gpu else []
    waits = [e["gpu_queue_wait_seconds"] * 1000 for e in attempts if e["kind"] == "decode_timing"]
    native_ms = [
        e["decode_seconds"] * 1000
        for e in attempts
        if e["kind"] == "decode_attempt" and "decode_seconds" in e
    ]
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    cases = {
        channel: boundary_cases(manifest["turns"], rows, channel, manifest["language"])
        for channel in channels
    }
    single_speaker = "partner_turns" in manifest
    return {
        "segmentation": "peer-delivery" if peer else "self-vad",
        "vad_policy": adapter.rules()["peer" if peer else "self"],
        "window": {
            "replay_window_id": manifest["replay_window_id"],
            "kind": (
                f"single-speaker {manifest['speaker_id']} track"
                if single_speaker
                else "mixed two-speaker window"
            ),
        },
        "partner_leakage": (
            {
                channel: partner_leakage(
                    manifest["partner_turns"],
                    manifest["turns"],
                    rows,
                    channel,
                    manifest["language"],
                )
                for channel in channels
            }
            if single_speaker and "replay_range_frames" not in manifest
            else None
        ),
        "production_paths": PEER_PATHS if peer else SELF_PATHS,
        "boundary_totals": {channel: boundary_totals(found) for channel, found in cases.items()},
        "boundary_cases": cases,
        "smart_turn": (
            {
                "availability": "ready" if smart_turn["model"] else None,
                "decisions": run.smart_turn,
                "inference_count": smart_turn["model"],
                "busy_skip_count": smart_turn["busy"],
                "late_count": smart_turn["late"],
                "last_error": next(
                    (
                        decision["reason"]
                        for decision in reversed(run.smart_turn)
                        if decision["decision"] == "fallback"
                    ),
                    None,
                ),
            }
            if peer
            else None
        ),
        "language": manifest["language"],
        "variant": variant,
        "duration_s": manifest["duration_s"],
        "channels": channels,
        "admitted_source_end_s": manifest["duration_s"],
        "ingress_wall_s": ingress_end,
        "total_wall_s": run.total_s,
        "counts": dict(counts),
        "segments": len(rows),
        "counts_by_channel": {
            c: dict(Counter(r["status"] for r in rows if r["channel"] == c)) for c in channels
        },
        "max_pending_including_active": max((item["pending"] for item in timeline), default=0),
        "sealed_awaiting_terminal_at_ingress_end": waiting,
        "pending_at_ingress_end": waiting,
        "pending_after_drain": sum(s["outcome"] == "open" for s in run.segments),
        "recovery_after_ingress_s": run.total_s - ingress_end,
        "stop_reason": stopped,
        "segment_speech_end_to_consumer_ms": percentiles(
            [r.get("speech_end_to_consumer_ms") for r in rows if r["status"] == "final"]
        ),
        "source_turn_speech_end_to_consumer_ms": percentiles(
            [r["speech_end_to_consumer_ms"] for r in turns]
        ),
        "endpoint_ms": percentiles([r.get("endpoint_ms") for r in rows]),
        "queue_wait_ms": percentiles(
            waits if adapter.gpu else [r.get("queue_wait_ms") for r in rows]
        ),
        "decode_ms": percentiles(native_ms if adapter.gpu else [r.get("decode_ms") for r in rows]),
        "final_consumer_queue_ms": percentiles([r.get("final_consumer_queue_ms") for r in rows]),
        "endpoint_multi_source_turn_segments": sum(
            len(r.get("source_turn_ids", [])) > 1 for r in rows
        ),
        "source_turns": turns,
        "queue_timeline": timeline,
        "gpu_queue_events": list(attempts),
        "boundary": (
            "1x PCM -> the core's Self or Peer cutting -> its recognition queue and recognizer -> "
            "text told by the core -> benchmark reader. decode_ms is the worker's own time for GPU, "
            "from dispatch to answer for CPU; queue_wait_ms is from hand-over to dispatch. The "
            "timeline holds every change of the number of segments without text. Per-event "
            "failures/expiry retained. Not GUI, translation, network or displayed-caption timing."
        ),
        "contention": (
            "Same PCM heard by Talk and Listen at once, each cut by its own rules (synthetic simultaneous load, not two independent microphones)."
            if len(channels) > 1
            else None
        ),
        "speech_end": "Shared clean-source estimate inside source annotations; not acoustic or lexical ground truth.",
    }
