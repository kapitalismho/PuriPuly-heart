from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

RATE = 48_000
HOP = 48  # 1 ms envelope hop
WIN = 480  # 10 ms RMS window


def read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as stream:
        return np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(np.float32) / 32768


def timeline(stamps: np.ndarray, counts: np.ndarray) -> dict:
    ends = np.cumsum(counts)
    offsets = stamps - ends * 1e9 / RATE
    anchor = float(offsets.min())
    excess_ms = (offsets - anchor) / 1e6
    n = len(ends)
    half = max(n // 2, 1)
    early = float(offsets[:half].min())
    late = float(offsets[half:].min()) if n > 1 else early
    span_s = float((ends[-1] - ends[0]) / RATE) if n > 1 else 1.0
    return {
        "anchor_ns": anchor,
        "drift_ppm": (late - early) / 1e3 / max(span_s / 2, 1e-9),
        "arrival_excess_ms_p50": float(np.median(excess_ms)),
        "arrival_excess_ms_p95": float(np.percentile(excess_ms, 95)),
        "arrival_excess_ms_max": float(excess_ms.max()),
    }


def envelope(samples: np.ndarray) -> np.ndarray:
    power = np.convolve(samples.astype(np.float64) ** 2, np.ones(WIN) / WIN, mode="same")[::HOP]
    return 10 * np.log10(power + 1e-12)


def activity(env_db: np.ndarray, peak_db: float, floor_db: float = 30.0) -> np.ndarray:
    return env_db > max(peak_db - floor_db, -70.0)


def place(target, values, shift):
    src = values[max(-shift, 0) :]
    start = max(shift, 0)
    src = src[: len(target) - start]
    target[start : start + len(src)] = src


def window_lag(ref_env, lis_env, lo, hi, max_lag):
    ref = ref_env[lo:hi]
    best, best_lag, scores = -np.inf, None, []
    for lag in range(0, max_lag + 1):
        seg = lis_env[lo + lag : hi + lag]
        if len(seg) != len(ref):
            break
        a = ref - ref.mean()
        b = seg - seg.mean()
        score = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))
        scores.append(score)
        if score > best:
            best, best_lag = score, lag
    return best_lag, best, scores


def analyse_block(directory: Path, record: dict, max_lag_ms: int) -> list[dict]:
    name = record["block"]
    ref = read(directory / f"{name}-reference.wav")
    lis = read(directory / f"{name}-listener.wav")
    timing = np.load(directory / f"{name}-timing.npz")
    ref_t = timeline(timing["ref_stamps"], timing["ref_counts"])
    lis_t = timeline(timing["lis_stamps"], timing["lis_counts"])
    start_ns = record["stats"]["playback_start_requested_ns"]
    ref_shift = int(round((ref_t["anchor_ns"] - start_ns) / 1e6))
    lis_shift = int(round((lis_t["anchor_ns"] - start_ns) / 1e6))
    ref_env_raw = envelope(ref)
    lis_env_raw = envelope(lis)
    length = max(len(ref_env_raw) + ref_shift, len(lis_env_raw) + lis_shift) + max_lag_ms + 10
    ref_env = np.full(length, -120.0)
    lis_env = np.full(length, -120.0)
    place(ref_env, ref_env_raw, ref_shift)
    place(lis_env, lis_env_raw, lis_shift)
    ref_peak = float(ref_env.max())
    lis_peak = float(lis_env.max())
    ref_act = activity(ref_env, ref_peak)
    lis_act = activity(lis_env, lis_peak)
    stim = read(directory / f"{name}-stimulus.wav")
    rows = []
    for clip in record["clips"]:
        s_ms = clip["start_sample"] * 1000 // RATE
        e_ms = (clip["start_sample"] + clip["samples"]) * 1000 // RATE
        lo, hi = max(s_ms - 300, 0), e_ms + 300
        ref_idx = np.flatnonzero(ref_act[lo:hi])
        if not len(ref_idx):
            rows.append({"block": name, "id": clip["id"], "status": "no_reference_speech"})
            continue
        r_on, r_off = lo + ref_idx[0], lo + ref_idx[-1]
        lag, corr, scores = window_lag(ref_env, lis_env, lo, hi, max_lag_ms)
        lis_idx = np.flatnonzero(lis_act[lo : hi + max_lag_ms])
        row = {
            "block": name,
            "set": record["set"],
            "id": clip["id"],
            "status": "ok",
            "ref_onset_ms": int(r_on - s_ms),
            "ref_speech_ms": int(r_off - r_on),
            "xcorr_lag_ms": lag,
            "xcorr_r": round(corr, 3),
        }
        if len(lis_idx) and lag is not None:
            l_on, l_off = lo + lis_idx[0], lo + lis_idx[-1]
            row.update(
                onset_lag_ms=int(l_on - r_on),
                end_lag_ms=int(l_off - r_off),
                lis_speech_ms=int(l_off - l_on),
                head_trim_ms=int(l_on - r_on - lag),
                tail_trim_ms=int(r_off + lag - l_off),
            )
            ref_active = ref_act[lo:hi]
            lis_active = lis_act[lo + lag : hi + lag]
            mid = ref_active[(r_on - lo) : (r_off - lo)]
            mid_l = lis_active[(r_on - lo) : (r_off - lo)]
            row["dropout_ms"] = int((mid & ~mid_l).sum())
            row["level_delta_db"] = round(
                float(np.median(lis_env[lo + lag : hi + lag][ref_active]) - np.median(ref_env[lo:hi][ref_active])), 1
            )
        else:
            row["status"] = "no_listener_speech"
        rows.append(row)
    meta = {
        "block": name,
        "ref_timeline": ref_t,
        "lis_timeline": lis_t,
        "ref_shift_ms": ref_shift,
        "lis_shift_ms": lis_shift,
        "ref_peak_db": ref_peak,
        "lis_peak_db": lis_peak,
    }
    return rows, meta, (ref_env, lis_env, ref_shift, lis_shift)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--max-lag-ms", type=int, default=1500)
    args = parser.parse_args()
    records = [json.loads(l) for l in (args.directory / "blocks.jsonl").read_text(encoding="utf-8").splitlines() if l]
    out_rows, metas = [], []
    for record in records:
        rows, meta, _ = analyse_block(args.directory, record, args.max_lag_ms)
        out_rows += rows
        metas.append(meta)
        print(json.dumps(meta))
    with (args.directory / "align.jsonl").open("w", encoding="utf-8") as stream:
        for row in out_rows:
            stream.write(json.dumps(row) + "\n")
    with (args.directory / "align-blocks.json").open("w", encoding="utf-8") as stream:
        json.dump(metas, stream, indent=1)
    for row in out_rows[:12]:
        print(row)


if __name__ == "__main__":
    main()
