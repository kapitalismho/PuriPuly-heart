from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import psutil
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.p2p.voice_delay_audio import capture_trial

RATE = 48_000
GAP_S = 1.5
PRE_S = 2.0
POST_S = 3.0
TARGET_RMS_DBFS = -26.0
PEAK_CAP = 10 ** (-1 / 20)


def listener_pid() -> int:
    found = []
    for process in psutil.process_iter(["name", "cmdline"]):
        if (process.info["name"] or "").casefold() != "vrchat.exe":
            continue
        args = [a.casefold() for a in (process.info["cmdline"] or [])[1:]]
        if "--profile=1" in args:
            found.append(process.pid)
    if len(found) != 1:
        raise SystemExit(f"expected exactly one VRChat --profile=1 process, found {found}")
    return found[0]


def read16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000, 1, 2)
        return np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(np.float32) / 32768


def level(samples: np.ndarray) -> np.ndarray:
    frames = samples[: len(samples) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt((frames**2).mean(axis=1) + 1e-12)
    active = rms[rms > rms.max() * 10 ** (-30 / 20)]
    gain = 10 ** (TARGET_RMS_DBFS / 20) / np.sqrt((active**2).mean())
    gain = min(gain, PEAK_CAP / max(np.abs(samples).max(), 1e-9))
    return samples * gain


def to48(samples16: np.ndarray) -> np.ndarray:
    return resample_poly(samples16, 3, 1).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(pcm.tobytes())


def plan_blocks(data_root: Path, inputs: Path, block_s: float, only: set[str] | None):
    sets = []
    for lang in ("en", "ja"):
        rows = [json.loads(l) for l in (inputs / f"{lang}.jsonl").read_text(encoding="utf-8").splitlines() if l]
        for variant in ("clean", "noise15"):
            chosen = [r for r in rows if r["variant"] == variant]
            sets.append((f"{lang}-{variant}", lang, chosen))
    blocks = []
    for name, lang, rows in sets:
        if only and name not in only:
            continue
        current, length = [], 0.0
        for row in rows:
            current.append(row)
            length += row["duration_s"] + GAP_S
            if length >= block_s:
                blocks.append({"set": name, "language": lang, "kind": "clips", "rows": current})
                current, length = [], 0.0
        if current:
            blocks.append({"set": name, "language": lang, "kind": "clips", "rows": current})
    for lang in ("en", "ja"):
        name = f"{lang}-natural"
        if only and name not in only:
            continue
        manifest = json.loads((inputs / f"replay-{lang}.json").read_text(encoding="utf-8"))
        blocks.append(
            {
                "set": name,
                "language": lang,
                "kind": "natural",
                "rows": [{"id": manifest.get("replay_window_id", f"{lang}-natural"), "path": manifest["paths"]["clean"], "turns": manifest["turns"]}],
            }
        )
    return blocks


def build(block, data_root: Path):
    pieces = [np.zeros(int(PRE_S * RATE), np.float32)]
    cursor = len(pieces[0])
    clips = []
    for row in block["rows"]:
        audio = to48(level(read16(data_root / row["path"])))
        clips.append({"id": row["id"], "start_sample": cursor, "samples": len(audio)})
        pieces.append(audio)
        cursor += len(audio)
        gap = np.zeros(int(GAP_S * RATE), np.float32)
        pieces.append(gap)
        cursor += len(gap)
    pieces.append(np.zeros(int(POST_S * RATE), np.float32))
    return np.concatenate(pieces), clips


def stream_record(chunks):
    stamps = np.array([stamp for stamp, _ in chunks], dtype=np.int64)
    counts = np.array([len(values) for _, values in chunks], dtype=np.int64)
    samples = np.concatenate([values for _, values in chunks]) if chunks else np.zeros(0, np.float32)
    return samples.astype(np.float32), stamps, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=ROOT / "benchmarks/asr/inputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-s", type=float, default=110)
    parser.add_argument("--sets", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rest-s", type=float, default=3)
    args = parser.parse_args()
    blocks = plan_blocks(args.data_root, args.inputs, args.block_s, set(args.sets) if args.sets else None)
    if args.smoke:
        blocks = [{**blocks[0], "rows": blocks[0]["rows"][:4]}]
    args.output.mkdir(parents=True, exist_ok=True)
    pid = listener_pid()
    print(f"listener pid {pid}; {len(blocks)} blocks; ~{sum(sum(r.get('duration_s', 120) + GAP_S for r in b['rows']) + PRE_S + POST_S for b in blocks)/60:.1f} min", flush=True)
    ledger = args.output / "blocks.jsonl"
    for index, block in enumerate(blocks):
        name = f"b{index:02d}-{block['set']}"
        stimulus, clips = build(block, args.data_root)
        started = datetime.datetime.now().astimezone().isoformat()
        reference, listener, stats = capture_trial("same_pc_proctap", None, pid, stimulus)
        ref_samples, ref_stamps, ref_counts = stream_record(reference)
        lis_samples, lis_stamps, lis_counts = stream_record(listener)
        write_wav(args.output / f"{name}-stimulus.wav", stimulus)
        write_wav(args.output / f"{name}-reference.wav", ref_samples)
        write_wav(args.output / f"{name}-listener.wav", lis_samples)
        np.savez(
            args.output / f"{name}-timing.npz",
            ref_stamps=ref_stamps,
            ref_counts=ref_counts,
            lis_stamps=lis_stamps,
            lis_counts=lis_counts,
        )
        record = {
            "block": name,
            "set": block["set"],
            "language": block["language"],
            "kind": block["kind"],
            "started_at": started,
            "clips": clips,
            "stats": {k: v for k, v in stats.items() if k != "routes"},
            "routes": {k: (v or {}).get("name") for k, v in (stats.get("routes") or {}).items()},
        }
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        peak = float(np.abs(lis_samples).max()) if len(lis_samples) else 0.0
        print(f"{name}: {len(clips)} clips, invalid={stats.get('invalid_reason')}, listener_peak={peak:.3f}", flush=True)
        if stats.get("invalid_reason"):
            print("capture flagged; continuing", flush=True)
        time.sleep(args.rest_s)


if __name__ == "__main__":
    main()
