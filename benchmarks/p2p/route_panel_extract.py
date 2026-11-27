from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from route_panel_align import RATE, read

PAD_BEFORE_MS = 200
PAD_AFTER_MS = 400


def write16(path: Path, samples48: np.ndarray) -> str:
    samples = resample_poly(samples48.astype(np.float64), 1, 3)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(pcm)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cut(samples: np.ndarray, start_ms: int, end_ms: int, shift_ms: int) -> np.ndarray:
    a = (start_ms - shift_ms) * RATE // 1000
    b = (end_ms - shift_ms) * RATE // 1000
    out = np.zeros(b - a, np.float32)
    src_a, src_b = max(a, 0), min(b, len(samples))
    if src_b > src_a:
        out[src_a - a : src_b - a] = samples[src_a:src_b]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    d = args.directory
    records = [json.loads(l) for l in (d / "blocks.jsonl").read_text(encoding="utf-8").splitlines() if l]
    metas = {m["block"]: m for m in json.loads((d / "align-blocks.json").read_text(encoding="utf-8"))}
    align = {}
    for line in (d / "align.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        align[(row["block"], row["id"])] = row
    manifests = {}
    for lang in ("en", "ja"):
        manifests[lang] = {
            json.loads(l)["id"]: json.loads(l)
            for l in (args.inputs / f"{lang}.jsonl").read_text(encoding="utf-8").splitlines()
            if l
        }
    out_inputs = d / "asr-inputs"
    out_data = d / "asr-data"
    rows_by_lang = {"en": [], "ja": []}
    for record in records:
        if record["kind"] != "clips":
            continue
        name = record["block"]
        meta = metas[name]
        ref = read(d / f"{name}-reference.wav")
        lis = read(d / f"{name}-listener.wav")
        lags = [a["xcorr_lag_ms"] for a in align.values() if a["block"] == name and a.get("xcorr_r", 0) >= 0.8]
        block_lag = int(np.median(lags))
        for clip in record["clips"]:
            src = manifests[record["language"]][clip["id"]]
            a = align.get((name, clip["id"]), {})
            lag = a["xcorr_lag_ms"] if a.get("xcorr_r", 0) >= 0.8 else block_lag
            s_ms = clip["start_sample"] * 1000 // RATE - PAD_BEFORE_MS
            e_ms = (clip["start_sample"] + clip["samples"]) * 1000 // RATE + PAD_AFTER_MS
            for route, samples, shift in (
                ("self", ref, meta["ref_shift_ms"]),
                ("peer", lis, meta["lis_shift_ms"] - lag),
            ):
                rel = f"{record['language']}/{route}/{clip['id']}.wav"
                digest = write16(out_data / rel, cut(samples, s_ms, e_ms, shift))
                rows_by_lang[record["language"]].append(
                    {
                        **{k: src.get(k) for k in ("language", "reference", "duration_s", "variant", "noise_pair_id", "speech_end_s")},
                        "id": f"{clip['id']}|{route}",
                        "path": rel,
                        "sha256": digest,
                    }
                )
            rows_by_lang[record["language"]].append(
                {
                    **{k: src.get(k) for k in ("language", "reference", "duration_s", "variant", "noise_pair_id", "speech_end_s")},
                    "id": f"{clip['id']}|source",
                    "path": src["path"],
                    "sha256": src["sha256"],
                    "source_data": True,
                }
            )
    out_inputs.mkdir(parents=True, exist_ok=True)
    for lang, rows in rows_by_lang.items():
        source_rows = [r for r in rows if r.pop("source_data", False)]
        for r in source_rows:
            target = out_data / r["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes((args.data_root / r["path"]).read_bytes())
        with (out_inputs / f"{lang}.jsonl").open("w", encoding="utf-8") as stream:
            for r in rows:
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(lang, len(rows))


if __name__ == "__main__":
    main()
