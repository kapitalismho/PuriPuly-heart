from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import wave
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

RATE = 16000
CHUNK = 512
PRE_ROLL_MS = 200
SENTENCE_END = (".", "?", "!", "。", "？", "！")


def read16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (RATE, 1, 2)
        return np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(np.float32) / 32768


def write16(path: Path, samples: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ami_tokens(sources: Path, agent: str):
    with zipfile.ZipFile(sources / "ami/ami_public_manual_1.6.2.zip") as archive:
        root = ET.fromstring(archive.read(f"words/ES2004d.{agent}.words.xml"))
    tokens = []
    for w in root:
        if w.tag != "w" or w.get("starttime") is None:
            continue
        tokens.append(
            {
                "start": float(w.get("starttime")),
                "end": float(w.get("endtime")),
                "text": w.text or "",
                "punc": w.get("punc") == "true",
            }
        )
    return tokens


def ingcrowd_units(sources: Path, dialogue: str, tier_id: str):
    root = ET.parse(sources / f"ingcrowd/japanese-themed-dialogue{dialogue}.eaf").getroot()
    slots = {t.get("TIME_SLOT_ID"): int(t.get("TIME_VALUE")) for t in root.iter("TIME_SLOT") if t.get("TIME_VALUE")}
    units = []
    for tier in root.iter("TIER"):
        if tier.get("TIER_ID") != tier_id:
            continue
        for a in tier.iter("ALIGNABLE_ANNOTATION"):
            s, e = slots.get(a.get("TIME_SLOT_REF1")), slots.get(a.get("TIME_SLOT_REF2"))
            text = re.sub(r"<[^>]+>", "", a.find("ANNOTATION_VALUE").text or "").strip()
            if s is not None and e is not None:
                units.append({"start": s / 1000, "end": e / 1000, "text": text})
    return sorted(units, key=lambda u: u["start"])


def mask(audio: np.ndarray, intervals, pad_s: float) -> np.ndarray:
    keep = np.zeros(len(audio), bool)
    for s, e in intervals:
        keep[max(0, int((s - pad_s) * RATE)) : min(len(audio), int((e + pad_s) * RATE))] = True
    return np.where(keep, audio, 0).astype(np.float32)


def vad_segments(audio: np.ndarray):
    from puripuly_heart.core.vad.silero import SileroVadOnnx
    from route_panel_vad import segments

    engine = SileroVadOnnx(ROOT / "src/puripuly_heart/data/vad/silero_vad.onnx")
    n = len(audio) // CHUNK
    probs = np.array([engine.speech_probability(audio[i * CHUNK : (i + 1) * CHUNK], sample_rate_hz=RATE) for i in range(n)])
    return [s for s in segments(probs, 0.0, decay_after_ms=4000) if s["seal_ms"] is not None]


def label_en(tokens, prev_end_s: float, next_start_s: float) -> str:
    words = [i for i, t in enumerate(tokens) if not t["punc"] and t["end"] <= prev_end_s + 0.15]
    if not words:
        return "unknown"
    k = words[-1]
    following = tokens[k + 1] if k + 1 < len(tokens) else None
    if following and following["punc"] and following["text"] in (".", "?", "!"):
        return "end"
    return "mid"


def label_ja(units, prev_end_s: float, next_start_s: float) -> str:
    b = (prev_end_s + next_start_s) / 2
    for u in units:
        if u["start"] <= b <= u["end"]:
            text = u["text"]
            if not text:
                return "unknown"
            pos = int(round((b - u["start"]) / max(u["end"] - u["start"], 1e-6) * len(text)))
            near = text[max(0, pos - 2) : pos + 2]
            return "end" if any(c in near for c in "。？！?!") else "mid"
    before = [u for u in units if u["end"] <= b and u["text"]]
    if not before:
        return "unknown"
    return "end" if before[-1]["text"].rstrip().endswith(("。", "？", "！", "?", "!")) else "mid"


def reference_en(tokens, start_s: float, end_s: float) -> str:
    parts = []
    for t in tokens:
        if start_s <= (t["start"] + t["end"]) / 2 <= end_s or (t["punc"] and parts and start_s <= t["start"] <= end_s + 0.05):
            if t["punc"]:
                if parts:
                    parts[-1] += t["text"]
            else:
                parts.append(t["text"])
    return " ".join(parts)


def prepare(args):
    out = args.output
    sources = args.sources
    rows = {"en": [], "ja": []}
    plan = []
    tokens = ami_tokens(sources, "B")
    words = [t for t in tokens if not t["punc"]]
    en_audio = mask(read16(sources / "ami/ES2004d.Mix-Headset.wav"), [(w["start"], w["end"]) for w in words], 0.15)
    units = ingcrowd_units(sources, "04", "speaker_1")
    ja_audio = mask(read16(sources / "ingcrowd/japanese-themed-dialogue04_audio.wav"), [(u["start"], u["end"]) for u in units], 0.1)
    for lang, audio in (("en", en_audio), ("ja", ja_audio)):
        write16(out / "streams" / f"{lang}.wav", audio)
        segs = vad_segments(audio)
        for i, s in enumerate(segs):
            a = max(0, int((s["start_ms"] - PRE_ROLL_MS) * RATE / 1000))
            b = int(s["seal_ms"] * RATE / 1000)
            rel = f"{lang}/seg{i:04d}.wav"
            digest = write16(out / "asr-data" / rel, audio[a:b])
            if lang == "en":
                ref = reference_en(tokens, s["start_ms"] / 1000 - 0.1, s["speech_end_ms"] / 1000 + 0.1)
            else:
                ref = ""
            rows[lang].append(
                {
                    "language": lang,
                    "reference": ref,
                    "duration_s": (b - a) / RATE,
                    "variant": "clean",
                    "noise_pair_id": None,
                    "speech_end_s": (s["speech_end_ms"] - s["start_ms"] + PRE_ROLL_MS) / 1000,
                    "id": f"{lang}-seg{i:04d}",
                    "path": rel,
                    "sha256": digest,
                }
            )
            label = None
            if i > 0:
                prev = segs[i - 1]
                if lang == "en":
                    label = label_en(tokens, prev["speech_end_ms"] / 1000, s["start_ms"] / 1000)
                else:
                    label = label_ja(units, prev["speech_end_ms"] / 1000, s["start_ms"] / 1000)
            plan.append({"id": f"{lang}-seg{i:04d}", "language": lang, **s, "boundary_label": label, "reference": rows[lang][-1]["reference"]})
        print(lang, len(segs), "segments", Counter(p["boundary_label"] for p in plan if p["language"] == lang))
    (out / "asr-inputs").mkdir(parents=True, exist_ok=True)
    for lang, items in rows.items():
        with (out / "asr-inputs" / f"{lang}.jsonl").open("w", encoding="utf-8") as stream:
            for r in items:
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "segments.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")


def sealed_snapshot(seg):
    if seg["reason"] == "decay":
        return SimpleNamespace(
            seal_reason="delivery_pause",
            delivery_pause_s=0.192,
            opened_at_monotonic_s=seg["start_ms"] / 1000,
            sealed_at_monotonic_s=seg["seal_ms"] / 1000,
            smart_turn_incomplete=False,
        )
    return SimpleNamespace(
        seal_reason="silence",
        delivery_pause_s=None,
        opened_at_monotonic_s=seg["start_ms"] / 1000,
        sealed_at_monotonic_s=seg["seal_ms"] / 1000,
        smart_turn_incomplete=False,
    )


def simulate(segs, texts, language, provider_id, target="ko", max_chars=400):
    from puripuly_heart.core.orchestrator.peer_caption import join_action
    from puripuly_heart.core.overlay.peer_caption_layout import estimate_peer_translation_lines

    decisions = []
    previous = None
    for i, seg in enumerate(segs):
        text = (texts.get(seg["id"]) or "").strip()
        if not text:
            decisions.append({"id": seg["id"], "action": "empty"})
            continue
        if previous is None:
            previous = {"source": text, "sealed": sealed_snapshot(seg), "end_ms": seg["speech_end_ms"]}
            decisions.append({"id": seg["id"], "action": "first"})
            continue
        separator = "" if previous["source"][-1:].isspace() or text[:1].isspace() else (" " if language == "en" else "")
        merged = previous["source"] + separator + text
        gap_s = (seg["start_ms"] - previous["end_ms"]) / 1000
        action = (
            join_action(
                previous["source"],
                text,
                language=language,
                gap_s=gap_s,
                expected_lines=estimate_peer_translation_lines(merged, language, target),
                provider_id=provider_id,
                sealed=previous["sealed"],
            )
            if len(merged) <= max_chars
            else "independent"
        )
        decisions.append(
            {
                "id": seg["id"],
                "action": action,
                "gap_s": round(gap_s, 3),
                "prev_reason": previous["sealed"].seal_reason,
                "prev_tail": previous["source"][-24:],
                "text": text,
            }
        )
        if action == "merge":
            previous = {"source": merged, "sealed": sealed_snapshot(seg), "end_ms": seg["speech_end_ms"]}
        else:
            previous = {"source": text, "sealed": sealed_snapshot(seg), "end_ms": seg["speech_end_ms"]}
    return decisions


def analyse(args):
    out = args.output
    plan = json.loads((out / "segments.json").read_text(encoding="utf-8"))
    arms = {
        "en": [("reference", None, "reference"), ("granite", "en-granite-primary.jsonl", "granite"), ("gemini", "en-gemini-primary.jsonl", "gemini_transcribe")],
        "ja": [("granite", "ja-granite-primary.jsonl", "granite"), ("parakeet", "ja-sherpa-ja-primary.jsonl", "sherpa"), ("gemini", "ja-gemini-primary.jsonl", "gemini_transcribe")],
    }
    report = {}
    for lang, lang_arms in arms.items():
        segs = [p for p in plan if p["language"] == lang]
        labels = {p["id"]: p["boundary_label"] for p in segs}
        reasons = {p["id"]: p["reason"] for p in segs}
        for name, file, provider in lang_arms:
            if file is None:
                texts = {p["id"]: p["reference"] for p in segs}
            else:
                path = out / "asr-results" / file
                if not path.exists():
                    continue
                texts = {}
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    texts[row["id"]] = row.get("text") or ""
            decisions = simulate(segs, texts, lang, provider)
            nonempty = [t.strip() for t in texts.values() if t and t.strip()]
            ends = Counter(
                "sentence_end" if t.endswith(SENTENCE_END) else ("comma" if t.endswith((",", "、", "，")) else "none")
                for t in nonempty
            )
            table = Counter()
            for d in decisions:
                if d["action"] in ("first", "empty"):
                    continue
                prev_id = segs[[p["id"] for p in segs].index(d["id"]) - 1]["id"]
                kind = "decay" if reasons[prev_id] == "decay" else ("silence_gap_over_1.5s" if d["gap_s"] > 1.5 else "silence")
                joined = "joined" if d["action"] in ("merge", "continuation") else "separate"
                table[(kind, labels[d["id"]], joined)] += 1
            report[f"{lang}-{name}"] = {
                "segments": len(segs),
                "nonempty": len(nonempty),
                "segment_endings": dict(ends),
                "actions": dict(Counter(d["action"] for d in decisions)),
                "boundaries": {"|".join(k): v for k, v in sorted(table.items())},
            }
            (out / f"decisions-{lang}-{name}.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "join_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "analyse"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sources", type=Path)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else analyse)(args)


if __name__ == "__main__":
    main()
