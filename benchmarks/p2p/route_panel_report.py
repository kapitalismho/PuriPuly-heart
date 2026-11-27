from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/asr"))

from score import accuracy, distance, units  # noqa: E402

FILLERS = {"uh", "um", "mm", "hmm", "mhm", "ah", "oh", "eh", "er", "erm", "uhm"}
JA_FILLERS = ("えーと", "えっと", "えー", "あのー", "あの", "なんか", "まあ", "うーん", "うん", "ええ", "あー", "そのー")


def content_units(text, language):
    if language == "ja":
        for filler in JA_FILLERS:
            text = (text or "").replace(filler, "")
        return units(text, language)
    out = []
    for word in units(text, language):
        if word in FILLERS or (out and out[-1] == word):
            continue
        out.append(word)
    return out


def content_accuracy(reference_text, hypothesis_text, language):
    reference = content_units(reference_text, language)
    hypothesis = content_units(hypothesis_text, language)
    return len(reference), distance(reference, hypothesis)

RATE = 48_000
TEXT_DELAYS = (0, 50, 150, 300)


def q(values, digits=0):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    arr = np.array(values, dtype=float)
    return {
        "n": len(arr),
        "p10": round(float(np.percentile(arr, 10)), digits),
        "p50": round(float(np.median(arr)), digits),
        "p90": round(float(np.percentile(arr, 90)), digits),
        "min": round(float(arr.min()), digits),
        "max": round(float(arr.max()), digits),
    }


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]


def voice(d):
    rows = load_jsonl(d / "align.jsonl")
    out = {}
    by_set = defaultdict(list)
    for r in rows:
        by_set[r.get("set", "?")].append(r)
    for name, rs in sorted(by_set.items()):
        good = [r for r in rs if r["status"] == "ok" and r.get("xcorr_r", 0) >= 0.8 and "end_lag_ms" in r]
        out[name] = {
            "clips": len(rs),
            "scored": len(good),
            "low_corr_or_missing": [(r["id"], r["status"], r.get("xcorr_r")) for r in rs if r not in good],
            "xcorr_lag_ms": q([r["xcorr_lag_ms"] for r in good]),
            "onset_lag_ms": q([r["onset_lag_ms"] for r in good]),
            "end_lag_ms": q([r["end_lag_ms"] for r in good]),
            "head_trim_ms": q([r["head_trim_ms"] for r in good]),
            "tail_trim_ms": q([r["tail_trim_ms"] for r in good]),
            "dropout_ms": q([r["dropout_ms"] for r in good]),
            "dropout_share_pct": q([100 * r["dropout_ms"] / max(r["ref_speech_ms"], 1) for r in good], 1),
            "level_delta_db": q([r["level_delta_db"] for r in good], 1),
            "xcorr_r": q([r["xcorr_r"] for r in good], 3),
        }
    blocks = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r.get("xcorr_r", 0) >= 0.8:
            blocks[r["block"]].append(r["xcorr_lag_ms"])
    out["by_block_median_lag_ms"] = {b: float(np.median(v)) for b, v in sorted(blocks.items())}
    return out, rows


def asr(d):
    results = {}
    texts = {}
    for path in sorted((d / "asr-results").glob("*-primary.jsonl")):
        model = path.stem.replace("-primary", "")
        for r in load_jsonl(path):
            clip, route = r["id"].rsplit("|", 1)
            lang = r["language"]
            hyp = r["text"] if r["status"] == "ok" else ""
            n, e = accuracy(r["reference"] or "", hyp or "", lang)
            cn, ce = content_accuracy(r["reference"] or "", hyp or "", lang)
            texts[(model, clip, route)] = {"n": n, "e": e, "cn": cn, "ce": ce, "text": hyp, "ref": r["reference"], "variant": r["variant"], "elapsed_ms": r["elapsed_ms"], "empty": not (hyp or "").strip()}
    pooled = defaultdict(lambda: [0, 0, 0, 0])
    content = defaultdict(lambda: [0, 0])
    paired = defaultdict(lambda: {"peer_worse": 0, "peer_better": 0, "same": 0, "peer_worse_examples": []})
    for (model, clip, route), v in texts.items():
        key = (model, v["variant"], route)
        pooled[key][0] += v["n"]
        pooled[key][1] += v["e"]
        pooled[key][2] += 1
        pooled[key][3] += v["empty"]
        content[key][0] += v["cn"]
        content[key][1] += v["ce"]
        if route == "self" and (model, clip, "peer") in texts:
            p = texts[(model, clip, "peer")]
            k = (model, v["variant"])
            if p["ce"] > v["ce"]:
                paired[k]["peer_worse"] += 1
                if len(paired[k]["peer_worse_examples"]) < 6:
                    paired[k]["peer_worse_examples"].append({"ref": v["ref"], "self": v["text"], "peer": p["text"]})
            elif p["ce"] < v["ce"]:
                paired[k]["peer_better"] += 1
            else:
                paired[k]["same"] += 1
    table = {
        f"{m}|{var}|{route}": {"error_rate_pct": round(100 * e / max(n, 1), 2), "content_error_rate_pct": round(100 * content[(m, var, route)][1] / max(content[(m, var, route)][0], 1), 2), "units": n, "clips": c, "empty": em}
        for (m, var, route), (n, e, c, em) in sorted(pooled.items())
    }
    return table, {f"{m}|{v}": x for (m, v), x in sorted(paired.items())}, texts


def endpoint(d, align_rows, texts):
    vad = json.loads((d / "vad.json").read_text(encoding="utf-8"))
    lags = {(r["block"], r["id"]): r for r in align_rows}
    rows = []
    for block in vad:
        if block["kind"] != "clips":
            continue
        for clip in block["clips"]:
            s = clip["start_sample"] * 1000 / RATE
            e = (clip["start_sample"] + clip["samples"]) * 1000 / RATE
            self_segs = [x for x in block["policies"]["self_500"] if s - 300 <= x["start_ms"] <= e and x["seal_ms"]]
            peer_segs = [x for x in block["policies"]["peer_500"] if s - 300 <= x["start_ms"] <= e + 1500 and x["seal_ms"]]
            row = {"block": block["block"], "set": block["set"], "id": clip["id"], "self_segments": len(self_segs), "peer_segments": len(peer_segs)}
            if self_segs and peer_segs:
                row["seal_delta_ms"] = peer_segs[-1]["seal_ms"] - self_segs[-1]["seal_ms"]
                row["first_seal_delta_ms"] = peer_segs[0]["seal_ms"] - self_segs[0]["seal_ms"]
                a = lags.get((block["block"], clip["id"]))
                if a and a.get("xcorr_lag_ms") is not None:
                    row["seal_delta_minus_lag_ms"] = row["seal_delta_ms"] - a["xcorr_lag_ms"]
                for model in {k[0] for k in texts}:
                    sv = texts.get((model, clip["id"], "self"))
                    pv = texts.get((model, clip["id"], "peer"))
                    if sv and pv:
                        row[f"lead_ms|{model}"] = row["seal_delta_ms"] + pv["elapsed_ms"] - sv["elapsed_ms"]
            rows.append(row)
    out = {}
    by_set = defaultdict(list)
    for r in rows:
        by_set[r["set"]].append(r)
    for name, rs in sorted(by_set.items()):
        both = [r for r in rs if "seal_delta_ms" in r]
        entry = {
            "clips": len(rs),
            "both_sealed": len(both),
            "self_split_clips": sum(r["self_segments"] > 1 for r in rs),
            "peer_split_clips": sum(r["peer_segments"] > 1 for r in rs),
            "self_missing": sum(r["self_segments"] == 0 for r in rs),
            "peer_missing": sum(r["peer_segments"] == 0 for r in rs),
            "seal_delta_ms": q([r["seal_delta_ms"] for r in both]),
            "seal_delta_minus_lag_ms": q([r.get("seal_delta_minus_lag_ms") for r in both]),
        }
        for key in sorted({k for r in both for k in r if k.startswith("lead_ms|")}):
            leads = [r[key] for r in both if key in r]
            entry[key] = q(leads)
            entry[key + "|wins_at_text_delay"] = {t: f"{sum(l - t > 0 for l in leads)}/{len(leads)}" for t in TEXT_DELAYS}
        out[name] = entry
    return out


def natural(d):
    vad = json.loads((d / "vad.json").read_text(encoding="utf-8"))
    out = {}
    for block in vad:
        if block["kind"] != "natural":
            continue
        pol = block["policies"]
        entry = {k: {"segments": len(v), "duration_ms": q([x["speech_end_ms"] - x["start_ms"] for x in v]), "decay_seals": sum(x["reason"] == "decay" for x in v)} for k, v in pol.items()}
        for side in ("self", "peer"):
            base = [x for x in pol[f"{side}_500"] if x["seal_ms"]]
            decay = [x for x in pol[f"{side}_500_decay"] if x["seal_ms"]]
            gains = []
            for seg in base:
                if seg["speech_end_ms"] - seg["start_ms"] <= 4000:
                    continue
                inside = [x for x in decay if seg["start_ms"] - 1 <= x["start_ms"] < seg["seal_ms"]]
                if len(inside) > 1:
                    gains.append({"turn_ms": seg["speech_end_ms"] - seg["start_ms"], "first_send_earlier_ms": seg["seal_ms"] - inside[0]["seal_ms"], "pieces": len(inside), "first_piece_ms": inside[0]["speech_end_ms"] - inside[0]["start_ms"]})
            entry[f"{side}_long_turns"] = sum(x["speech_end_ms"] - x["start_ms"] > 4000 for x in base)
            entry[f"{side}_decay_split_turns"] = len(gains)
            entry[f"{side}_decay_first_send_earlier_ms"] = q([g["first_send_earlier_ms"] for g in gains])
            entry[f"{side}_decay_pieces"] = q([g["pieces"] for g in gains])
        pairs = []
        for seg in [x for x in pol["self_500"] if x["seal_ms"]]:
            match = [x for x in pol["peer_500"] if x["seal_ms"] and seg["start_ms"] - 200 <= x["start_ms"] <= seg["start_ms"] + 1500]
            if match:
                pairs.append(match[0]["seal_ms"] - seg["seal_ms"])
        entry["self_vs_peer_first_matched_seal_delta_ms"] = q(pairs)
        lang = block["set"].split("-")[0]
        manifest = json.loads((ROOT / f"benchmarks/asr/inputs/replay-{lang}.json").read_text(encoding="utf-8"))
        origin = block["clips"][0]["start_sample"] * 1000 / RATE
        times = []
        for turn in manifest["turns"]:
            a = origin + turn["offset_s"] * 1000
            b = origin + (turn["offset_s"] + turn["duration_s"]) * 1000
            times += list(np.arange(a, b, 50.0))

        def availability(segs, t, delay):
            for seg in segs:
                if seg["seal_ms"] and seg["speech_end_ms"] >= t + delay:
                    return seg["seal_ms"] - t
            return None

        d_ms = 407.0
        combos = {
            "self_500_vs_peer_500": ("self_500", "peer_500"),
            "self_decay_vs_peer_500": ("self_500_decay", "peer_500"),
            "self_decay_vs_peer_decay": ("self_500_decay", "peer_500_decay"),
            "self_500_vs_self_decay": ("self_500", "self_500_decay"),
        }
        avail = {}
        for name, segs in pol.items():
            delay = d_ms if name.startswith("peer") else 0.0
            avail[name] = [availability(segs, t, delay) for t in times]
            entry[f"availability_ms|{name}"] = q(avail[name])
        for label, (a, b) in combos.items():
            diffs = [y - x for x, y in zip(avail[a], avail[b]) if x is not None and y is not None]
            entry[f"availability_diff_ms|{label}"] = q(diffs)
            entry[f"availability_diff_ms|{label}|share_b_later_pct"] = round(100 * sum(v > 0 for v in diffs) / max(len(diffs), 1), 1)
        out[block["set"]] = entry
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    d = args.directory
    voice_summary, align_rows = voice(d)
    table, paired, texts = asr(d) if (d / "asr-results").exists() else ({}, {}, {})
    report = {
        "voice": voice_summary,
        "asr_error_rate": table,
        "asr_paired_self_vs_peer": paired,
        "endpoint": endpoint(d, align_rows, texts) if (d / "vad.json").exists() else {},
        "natural": natural(d) if (d / "vad.json").exists() else {},
    }
    (d / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
