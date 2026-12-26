"""Replay audio through the app's Self rules and record the lines its conversation forms.

Every Self recognizer is served by the app's core the way it serves Talk: its own cutting, its
recognition queue (or the stream of a cloud service) and its joining of sentences the speaker
resumed. Each line the conversation would show is one caption/translation block. Nothing is
translated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

BENCHMARK = Path(__file__).resolve().parent
RATE = 16000
LONG_MIN_S = 15.0
LONG_FIXTURE = "long-{language}.jsonl"
POLICY = (
    "The app's core plays the PCM at 1x as Talk: Self cutting (default settings) -> recognition "
    "(local: one segment per utterance; Gemini Transcribe Live: a stream that opens with the "
    "first utterance and ends with the input) -> the conversation's joining of resumed "
    "sentences. A block is one line of the conversation in its last form. No translation, "
    "microphone, mute, overlay or chatbox."
)


def pcm16(samples):
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def vad_turn(segment):
    turn = {
        "utterance_id": f"{segment['channel']}-{segment['number']}",
        "vad_start_s": segment["start_s"],
        "began_s": segment["began_s"],
        "outcome": segment["outcome"],
        "text": segment["text"],
    }
    if segment["end_s"] is not None:
        turn.update(
            vad_end_s=segment["end_s"],
            sealed_s=segment["ended_s"],
            seal_reason=segment["seal_reason"],
            trailing_silence_ms=segment["silence_ms"],
        )
    if "closed_s" in segment:
        turn["final_s"] = segment["closed_s"]
    if segment.get("failure"):
        turn["failure_reason"] = segment["failure"]["code"]
    return turn


def blocks(run):
    """The conversation's lines, each with the recognized texts it was made of."""
    finals = [item for item in (*run.segments, *run.units) if item["text"]]
    finals.sort(key=lambda item: item["closed_s"])
    result = []
    for turn in sorted(run.turns.values(), key=lambda turn: turn["said_s"]):
        ready = [item for item in finals if item["closed_s"] <= turn["said_s"]]
        finals = finals[len(ready) :]
        whole = [index for index, item in enumerate(ready) if item["joined"]]
        parts = [item["text"] for item in ready[whole[-1] if whole else 0 :]]
        result.append({"text": turn["text"], "parts": parts, "commit_s": turn["said_s"]})
    return result


async def run_pipeline(adapter, samples, *, lead_s=0.5, tail_s=2.0):
    """Play ``samples`` (float32 mono 16 kHz) at 1x to the app as its user's voice.

    Returns VAD turns, recognizer outputs, conversation blocks and timings (seconds from the
    first sample of the padded input; ``audio_offset_s`` maps input time to that clock).
    """
    from core import join_text

    samples = np.asarray(samples, dtype=np.float32)
    lead, tail = (np.zeros(int(length * RATE), dtype=np.float32) for length in (lead_s, tail_s))
    audio = np.concatenate([lead, samples, tail])
    run = await adapter.listen(pcm16(audio))
    failures = [
        item["failure"]["code"] for item in (*run.segments, *run.units) if item.get("failure")
    ]
    if run.failure:
        failures.append(run.failure["code"])
    lines = blocks(run)
    turns = [vad_turn(segment) for segment in run.segments]
    units = [
        {"text": unit["text"], "received_s": unit["closed_s"]} for unit in run.units if unit["text"]
    ]
    return {
        "audio_offset_s": lead.size / RATE,
        "input_end_s": (lead.size + samples.size) / RATE,
        "fed_s": audio.size / RATE,
        "settled": all(turn["outcome"] != "open" for turn in turns),
        "vad_turns": turns,
        "recognizer_units": units,
        "blocks": lines,
        "failures": failures,
        "text": join_text(line["text"] for line in lines),
        "raw_text": join_text(item["text"] for item in units or turns),
    }


def long_fixture(source_root, inputs, data_root, language="ja"):
    """Freeze every isolated lexical SaSLaW segment longer than 15 s, plus the Self window.

    Long segments come from the same pinned silent-dialogue pool as the 200-clip fixture
    (publisher speech_segment PCM with its margins); the primary fixture's duration bins stop
    at 15 s, so none of these clips overlaps it. The frozen 120 s single-speaker Self window
    (clean and +15 dB) adds a continuous conversation track with pauses; its moderate-noise
    conversation stays out of the long-turn pool.
    """
    import prepare

    sources = json.loads((inputs / "sources.json").read_text(encoding="utf-8"))
    config = sources["languages"][language]
    window = json.loads((inputs / config["self_replay"]).read_text(encoding="utf-8"))
    groups = prepare.group_turns(prepare.japanese(source_root, config, False))
    groups.pop(window["source_session"], None)
    rows = []
    for turns in groups.values():
        previous_end = -1
        for index, turn in enumerate(turns):
            isolated = previous_end <= turn.start and (
                index + 1 == len(turns) or turn.end <= turns[index + 1].start
            )
            previous_end = max(previous_end, turn.end)
            if not (isolated and prepare.lexical(turn) and turn.duration > LONG_MIN_S):
                continue
            audio = prepare.samples(source_root / turn.audio)
            path = f"{language}-long/{turn.uid}.wav"
            rows.append(
                {
                    "id": f"{language}-long-{turn.uid}",
                    "language": language,
                    "kind": "long_turn",
                    "variant": "clean",
                    "path": path,
                    "sha256": prepare.emit(data_root / path, prepare.wav_bytes(audio), False),
                    "duration_s": len(audio) / RATE,
                    "reference": turn.ref,
                    "reference_turns": [
                        {"offset_s": 0.0, "duration_s": len(audio) / RATE, "reference": turn.ref}
                    ],
                    "source": config["dataset"],
                    "source_revision": config["revision"],
                    "license": config["license"],
                    "speaker_id": turn.speaker,
                    "conversation_id": turn.conversation,
                    "source_annotation_id": turn.annotation,
                    "source_start_s": turn.start,
                    "source_end_s": turn.end,
                }
            )
    rows.sort(key=lambda row: row["id"])
    turns = [t for t in window["turns"] if t.get("reference_available")]
    for variant, path in window["paths"].items():
        rows.append(
            {
                "id": f"{language}-long-{window['replay_window_id']}-{variant}",
                "language": language,
                "kind": "self_window",
                "variant": variant,
                "path": path,
                "sha256": window["sha256"][variant],
                "duration_s": window["duration_s"],
                "reference": "".join(t["reference"] for t in turns),
                "reference_turns": [
                    {
                        "offset_s": t["offset_s"],
                        "duration_s": t["duration_s"],
                        "reference": t["reference"],
                    }
                    for t in turns
                ],
                "unreferenced_turns": sum(
                    not t.get("reference_available") for t in window["turns"]
                ),
                "source": config["dataset"],
                "source_revision": config["revision"],
                "license": config["license"],
                "speaker_id": window["speaker_id"],
                "conversation_id": window["source_session"],
            }
        )
    target = inputs / LONG_FIXTURE.format(language=language)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return target, rows


def _cer(reference, hypothesis, language):
    from score import accuracy

    return accuracy(reference, hypothesis, language)


def score_long(rows, language="ja"):
    """Per-row block, error and latency evidence for the long study."""
    scored = []
    for row in rows:
        observed = row.get("pipeline") or {}
        blocks = observed.get("blocks", [])
        units, edits = _cer(row["reference"], row.get("text") or "", language)
        offset = observed.get("audio_offset_s", 0.0)
        turns = row["reference_turns"]
        ends = [offset + t["offset_s"] + t["duration_s"] for t in turns]
        commits = [b["commit_s"] for b in blocks]
        vad = observed.get("vad_turns", [])
        speech_end = max(ends) if ends else None
        scored.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "variant": row["variant"],
                "duration_s": row["duration_s"],
                "status": row["status"],
                "reference_units": units,
                "edits": edits,
                "cer": edits / units if units else None,
                "vad_turns": len(vad),
                "vad_turn_durations_s": [
                    t["vad_end_s"] - t["vad_start_s"] for t in vad if t.get("vad_end_s") is not None
                ],
                "recognizer_outputs": len(observed.get("recognizer_units", []))
                or sum(bool(t.get("text")) for t in vad),
                "blocks": len(blocks),
                "block_chars": [len(b["text"]) for b in blocks],
                "first_block_after_speech_start_s": (
                    commits[0] - (offset + turns[0]["offset_s"]) if commits and turns else None
                ),
                "last_block_after_speech_end_ms": (
                    (commits[-1] - speech_end) * 1000
                    if commits and speech_end is not None
                    else None
                ),
                "blocks_before_speech_end": (
                    sum(c < speech_end for c in commits) if speech_end is not None else None
                ),
                "settled": observed.get("settled"),
                "failures": observed.get("failures", []),
            }
        )
    return scored


def summarize_long(scored):
    from score import percentiles

    def pooled(items):
        units = sum(i["reference_units"] for i in items)
        edits = sum(i["edits"] for i in items)
        return {
            "rows": len(items),
            "reference_units": units,
            "edits": edits,
            "cer": edits / units if units else None,
            "blocks": percentiles([i["blocks"] for i in items]),
            "vad_turns": percentiles([i["vad_turns"] for i in items]),
            "recognizer_outputs": percentiles([i["recognizer_outputs"] for i in items]),
            "block_chars": percentiles([c for i in items for c in i["block_chars"]]),
            "single_block_rows": sum(i["blocks"] == 1 for i in items),
            "blocks_before_speech_end": sum(i["blocks_before_speech_end"] or 0 for i in items),
            "first_block_after_speech_start_s": percentiles(
                [i["first_block_after_speech_start_s"] for i in items]
            ),
            "last_block_after_speech_end_ms": percentiles(
                [i["last_block_after_speech_end_ms"] for i in items]
            ),
            "status": dict(Counter(i["status"] for i in items)),
            "unsettled": sum(not i["settled"] for i in items),
        }

    groups = {
        "long_turn": [i for i in scored if i["kind"] == "long_turn"],
        "self_window_clean": [
            i for i in scored if i["kind"] == "self_window" and i["variant"] == "clean"
        ],
        "self_window_noise15": [
            i for i in scored if i["kind"] == "self_window" and i["variant"] == "noise15"
        ],
    }
    by_length = {
        "15-20s": [i for i in groups["long_turn"] if i["duration_s"] <= 20],
        "20-30s": [i for i in groups["long_turn"] if 20 < i["duration_s"] <= 30],
        ">30s": [i for i in groups["long_turn"] if i["duration_s"] > 30],
    }
    return {
        "groups": {name: pooled(items) for name, items in groups.items() if items},
        "long_turn_by_length": {name: pooled(items) for name, items in by_length.items() if items},
        "rows": scored,
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture", help="Freeze the long-speech fixture and its audio")
    fixture.add_argument("--source-root", type=Path, required=True)
    fixture.add_argument("--inputs", type=Path, default=BENCHMARK / "inputs")
    fixture.add_argument("--data-root", type=Path, required=True)
    fixture.add_argument("--language", default="ja")
    scorer = commands.add_parser("score", help="Summarize long-study cells")
    scorer.add_argument("--results", type=Path, required=True)
    scorer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(BENCHMARK))
    if args.command == "fixture":
        target, rows = long_fixture(args.source_root, args.inputs, args.data_root, args.language)
        print(f"{target.as_posix()} {len(rows)} rows")
        return
    summary = {"policy": POLICY, "cells": {}}
    for path in sorted(args.results.glob("*-long.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        summary["cells"][path.stem.removesuffix("-long")] = summarize_long(score_long(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output.as_posix())


if __name__ == "__main__":
    main()
