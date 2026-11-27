from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from puripuly_heart.core.vad.silero import SileroVadOnnx
from route_panel_align import RATE, read

CHUNK = 512
CHUNK_MS = CHUNK / 16


def probabilities(samples48: np.ndarray, shift_ms: int) -> tuple[np.ndarray, float]:
    engine = SileroVadOnnx(ROOT / "src/puripuly_heart/data/vad/silero_vad.onnx")
    samples = resample_poly(samples48.astype(np.float64), 1, 3).astype(np.float32)
    n = len(samples) // CHUNK
    probs = np.array(
        [engine.speech_probability(samples[i * CHUNK : (i + 1) * CHUNK], sample_rate_hz=16000) for i in range(n)]
    )
    return probs, float(shift_ms)


def segments(probs, origin_ms, hangover_ms=500, decay_after_ms=None, decay_hangover_ms=192, start=0.3, cont=0.2):
    out = []
    active = False
    seg_start = last_speech = None
    silence = 0
    for i, p in enumerate(probs):
        t = origin_ms + (i + 1) * CHUNK_MS
        if not active:
            if p >= start:
                active, seg_start, last_speech, silence = True, t - CHUNK_MS, t, 0
            continue
        if p >= cont:
            silence, last_speech = 0, t
            continue
        silence += 1
        hang = hangover_ms
        if decay_after_ms is not None and (t - seg_start) > decay_after_ms:
            hang = decay_hangover_ms
        if silence >= max(1, math.ceil(hang / CHUNK_MS)):
            out.append(
                {
                    "start_ms": seg_start,
                    "speech_end_ms": last_speech,
                    "seal_ms": t,
                    "reason": "decay" if hang != hangover_ms else "silence",
                }
            )
            active = False
    if active:
        out.append({"start_ms": seg_start, "speech_end_ms": last_speech, "seal_ms": None, "reason": "open"})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    d = args.directory
    records = [json.loads(l) for l in (d / "blocks.jsonl").read_text(encoding="utf-8").splitlines() if l]
    metas = {m["block"]: m for m in json.loads((d / "align-blocks.json").read_text(encoding="utf-8"))}
    result = []
    for record in records:
        name = record["block"]
        meta = metas[name]
        ref_p, ref_o = probabilities(read(d / f"{name}-reference.wav"), meta["ref_shift_ms"])
        lis_p, lis_o = probabilities(read(d / f"{name}-listener.wav"), meta["lis_shift_ms"])
        policies = {
            "self_500": segments(ref_p, ref_o),
            "self_500_decay": segments(ref_p, ref_o, decay_after_ms=4000),
            "peer_500": segments(lis_p, lis_o),
            "peer_500_decay": segments(lis_p, lis_o, decay_after_ms=4000),
        }
        result.append({"block": name, "set": record["set"], "kind": record["kind"], "clips": record["clips"], "policies": policies})
        print(name, {k: len(v) for k, v in policies.items()}, flush=True)
    (d / "vad.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
