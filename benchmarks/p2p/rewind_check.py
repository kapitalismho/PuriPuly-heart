from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from route_panel_align import read  # noqa: E402
from route_panel_vad import CHUNK_MS, probabilities, segments  # noqa: E402

BUFFER_MS = 7000
DETECT_MS = 1000
DECODE_MS = 300
TRANSIT_MS = 40
D_EST_MS = 400
COVERED = 0.6
UNMATCHED = 0.2
STEP_MS = 100
CLIP_START_MS = 2000


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def union_overlap(a0, a1, spans):
    total, cursor = 0.0, a0
    for s0, s1 in sorted(spans):
        lo, hi = max(s0, cursor), min(s1, a1)
        if hi > lo:
            total += hi - lo
            cursor = hi
    return total


def turn_spans(lang, self_segs):
    manifest = json.loads((ROOT / f"benchmarks/asr/inputs/replay-{lang}.json").read_text(encoding="utf-8"))
    turns = [(t["speaker_id"], t["offset_s"] * 1000, (t["offset_s"] + t["duration_s"]) * 1000) for t in manifest["turns"]]
    best = None
    for shift in range(-1500, 1501, 20):
        score = sum(
            union_overlap(s["start_ms"], s["speech_end_ms"], [(a + CLIP_START_MS + shift, b + CLIP_START_MS + shift) for _, a, b in turns])
            for s in self_segs
        )
        if best is None or score > best[0]:
            best = (score, shift)
    shift = best[1]
    return [(spk, a + CLIP_START_MS + shift, b + CLIP_START_MS + shift) for spk, a, b in turns], shift


def single_sender(self_segs):
    return [
        {"sender": "A", "start": s["start_ms"], "end": s["speech_end_ms"], "dispatch": s["seal_ms"] + DECODE_MS}
        for s in self_segs
        if s["seal_ms"] is not None
    ]


def multi_sender(self_segs, turns):
    pieces = []
    speakers = sorted({spk for spk, _, _ in turns})
    for s in self_segs:
        if s["seal_ms"] is None:
            continue
        for spk in speakers:
            spans = []
            for who, a, b in turns:
                if who != spk:
                    continue
                lo, hi = max(a, s["start_ms"]), min(b, s["speech_end_ms"])
                if hi > lo:
                    spans.append([lo, hi])
            spans.sort()
            merged = []
            for lo, hi in spans:
                if merged and lo - merged[-1][1] < 500:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            for lo, hi in merged:
                if hi - lo < 250:
                    continue
                at_end = abs(hi - s["speech_end_ms"]) < 1
                hang = (s["seal_ms"] - s["speech_end_ms"]) if at_end else 500
                pieces.append({"sender": spk, "start": lo, "end": hi, "dispatch": hi + hang + DECODE_MS})
    return pieces


def evaluate(pieces, probs, origin, d_true, t, scenario, lost_sender, d_est=D_EST_MS):
    if scenario == "loss":
        t_det = t + DETECT_MS
        delivered = [
            p for p in pieces
            if p["dispatch"] + TRANSIT_MS < (t if p["sender"] == lost_sender else t_det)
        ]
    else:
        t_det = t
        delivered = [p for p in pieces if p["dispatch"] < t]
    delivered_ids = {id(p) for p in delivered}
    lost = [p for p in pieces if id(p) not in delivered_ids and p["start"] + d_true < t_det]
    buffer_start = t_det - BUFFER_MS
    i0 = max(0, int((buffer_start - origin) / CHUNK_MS))
    i1 = int((t_det - origin) / CHUNK_MS)
    window = probs[i0:i1]
    rsegs = segments(window, origin + i0 * CHUNK_MS)
    est = [(p["start"] + d_est + TRANSIT_MS, p["end"] + d_est + TRANSIT_MS) for p in delivered]
    true_delivered = [(p["start"] + d_true, p["end"] + d_true) for p in delivered]
    starts_inside = window[0] < 0.3 if len(window) else True
    classified = []
    for k, r in enumerate(rsegs):
        r0 = r["start_ms"]
        r1 = r["speech_end_ms"] if r["seal_ms"] is not None else t_det
        if k == 0 and (not starts_inside or r0 <= origin + i0 * CHUNK_MS + CHUNK_MS):
            classified.append((r0, r1, "before_buffer"))
            continue
        dur = max(r1 - r0, 1.0)
        cov = union_overlap(r0, r1, est) / dur
        kind = "covered" if cov >= COVERED else ("unmatched" if cov <= UNMATCHED else "ambiguous")
        classified.append((r0, r1, kind))
    result = defaultdict(float)
    for p in lost:
        l0, l1 = p["start"] + d_true, p["end"] + d_true
        length = (p["end"] - p["start"]) / 1000
        result["lost_s"] += length
        result["lost_units"] += 1
        if l0 < buffer_start:
            result["out_of_buffer_s"] += length
            continue
        seen = min(l1, t_det)
        best_kind, best = None, 0.0
        for r0, r1, kind in classified:
            ov = overlap(l0, seen, r0, r1)
            if ov > best:
                best, best_kind = ov, kind
        if best_kind == "unmatched" and best >= 0.5 * max(seen - l0, 1.0):
            result["recovered_s"] += length
        elif best_kind is None:
            result["not_detected_s"] += length
        elif best_kind == "before_buffer":
            result["out_of_buffer_s"] += length
        else:
            result[f"missed_{best_kind}_s"] += length
    for r0, r1, kind in classified:
        if kind != "unmatched":
            continue
        dup = union_overlap(r0, r1, true_delivered) / 1000
        if dup >= 0.3:
            result["duplicate_events"] += 1
            result["duplicate_s"] += dup
    tail_start = None
    if rsegs and rsegs[-1]["seal_ms"] is None:
        open_start = rsegs[-1]["start_ms"]
        last_end = max((e for _, e in est if e < t_det), default=None)
        if last_end is not None and open_start < last_end < t_det:
            tail_start = last_end
        elif not (len(rsegs) == 1 and not starts_inside) and open_start > buffer_start + CHUNK_MS:
            tail_start = open_start
    if tail_start is not None:
        for p in lost:
            l0, l1 = p["start"] + d_true, p["end"] + d_true
            length = (p["end"] - p["start"]) / 1000
            if l0 >= tail_start - 250:
                result["tail_recovered_s"] += length
            elif l1 > tail_start:
                result["tail_partial_s"] += (l1 - tail_start) / 1000
        dup = union_overlap(tail_start, t_det, true_delivered) / 1000
        if dup >= 0.3:
            result["tail_duplicate_events"] += 1
    last_end = max((e for _, e in est if e < t_det), default=None)
    cut = buffer_start if last_end is None or last_end < buffer_start else last_end
    result["resume_needed_ms"] = t_det - (last_end if last_end is not None else t_det - BUFFER_MS * 3)
    for p in lost:
        l0, l1 = p["start"] + d_true, p["end"] + d_true
        length = (p["end"] - p["start"]) / 1000
        if l0 >= cut - 250 and l0 >= buffer_start:
            result["resume_recovered_s"] += length
        elif l1 > cut:
            result["resume_partial_s"] += (l1 - cut) / 1000
    dup = union_overlap(cut, t_det, true_delivered) / 1000
    if dup >= 0.3:
        result["resume_duplicate_events"] += 1
        result["resume_duplicate_s"] += dup
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    d = args.directory
    vad = {b["block"]: b for b in json.loads((d / "vad.json").read_text(encoding="utf-8"))}
    metas = {m["block"]: m for m in json.loads((d / "align-blocks.json").read_text(encoding="utf-8"))}
    lags = {json.loads(l)["block"]: json.loads(l)["xcorr_lag_ms"] for l in (d / "align.jsonl").read_text(encoding="utf-8").splitlines() if l}
    report = {}
    for block, lang in (("b00-en-natural", "en"), ("b01-ja-natural", "ja")):
        self_segs = vad[block]["policies"]["self_500_decay"]
        probs, origin = probabilities(read(d / f"{block}-listener.wav"), metas[block]["lis_shift_ms"])
        d_true = lags[block]
        turns, shift = turn_spans(lang, self_segs)
        modes = {"one_sender": single_sender(self_segs), "per_speaker": multi_sender(self_segs, turns)}
        speech_s = sum(s["speech_end_ms"] - s["start_ms"] for s in self_segs if s["seal_ms"] is not None) / 1000
        for mode, pieces in modes.items():
            senders = sorted({p["sender"] for p in pieces})
            for scenario in ("loss", "planned"):
                targets = senders if scenario == "loss" else [None]
                rows = []
                for lost_sender in targets:
                    for t in range(9000 + CLIP_START_MS, 120000 + CLIP_START_MS - DETECT_MS, STEP_MS):
                        rows.append(evaluate(pieces, probs, origin, d_true, t, scenario, lost_sender))
                n = len(rows)
                keys = sorted({k for r in rows for k in r})
                summary = {k: round(sum(r.get(k, 0) for r in rows) / n, 3) for k in keys}
                summary["events"] = n
                summary["events_with_loss"] = round(sum(1 for r in rows if r.get("lost_units", 0) > 0) / n, 3)
                summary["events_with_duplicate"] = round(sum(1 for r in rows if r.get("duplicate_events", 0) > 0) / n, 3)
                lost = sum(r.get("lost_s", 0) for r in rows)
                summary["recovered_share_of_lost"] = round(sum(r.get("recovered_s", 0) for r in rows) / lost, 3) if lost else None
                summary["tail_share_of_lost"] = round(sum(r.get("tail_recovered_s", 0) for r in rows) / lost, 3) if lost else None
                summary["events_with_tail_duplicate"] = round(sum(1 for r in rows if r.get("tail_duplicate_events", 0) > 0) / n, 3)
                summary["resume_share_of_lost"] = round(sum(r.get("resume_recovered_s", 0) for r in rows) / lost, 3) if lost else None
                summary["events_with_resume_duplicate"] = round(sum(1 for r in rows if r.get("resume_duplicate_events", 0) > 0) / n, 3)
                needed = sorted(r["resume_needed_ms"] for r in rows if r.get("lost_units", 0) > 0)
                if needed:
                    summary["resume_needed_ms_p50_p90"] = [needed[len(needed) // 2], needed[int(len(needed) * 0.9)]]
                report[f"{lang}|{mode}|{scenario}"] = summary
        report[f"{lang}|meta"] = {
            "d_true_ms": d_true,
            "turn_shift_ms": shift,
            "self_segments": len(self_segs),
            "speech_s": round(speech_s, 1),
            "speakers": sorted({spk for spk, _, _ in turns}),
            "per_speaker_pieces": len(modes["per_speaker"]),
        }
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
