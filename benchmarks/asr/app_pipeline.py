"""Replay audio through the app's Self policy and record the caption blocks it forms.

One pipeline serves every Self recognizer the way production feeds it:

- Production Self ``VadGating`` with the default-settings Self capture policy.
- Local recognizers (offline or streaming workers, app CPU backends) get one scoped turn per
  VAD utterance: ``begin_turn``, pre-roll and speech payloads, ``seal_turn`` at speech end.
- Gemini Transcribe Live gets the app's Self stream feed: the first VAD turn admits the
  stream, every later capture chunk (silence included) goes to ``send_stream_audio`` before
  the VAD events of that chunk, turn payloads already covered by the stream are skipped,
  and each VAD end still seals its turn.
- Recognizer finals drive a production ``SelfTranslationChannelOwner`` in low-latency mode
  (default ``TranslationRuntimeConfig`` timers), fed with the same VAD events. Each merge
  commit is one caption/translation block. No translation provider is attached.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np

BENCHMARK = Path(__file__).resolve().parent
ROOT = BENCHMARK.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from puripuly_heart.config.provider_values import GEMINI_TRANSCRIBE_STT_MODEL  # noqa: E402
from puripuly_heart.config.runtime_resolution import (  # noqa: E402
    GEMINI_TRANSCRIBE_STT_MAX_CUSTOM_VOCABULARY_TERMS,
)
from puripuly_heart.core.audio.format import AudioCaptureSpan  # noqa: E402
from puripuly_heart.core.audio.ownership import (  # noqa: E402
    AudioSegmentIdentity,
    AudioSegmentSettingsSnapshot,
)
from puripuly_heart.core.orchestrator.self_translation_channel import (  # noqa: E402
    SelfTranslationChannelOwner,
)
from puripuly_heart.core.stt.backend import (  # noqa: E402
    STTProviderInputTerminal,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTRecognitionUnit,
    STTSessionProjection,
)
from puripuly_heart.core.vad.gating import (  # noqa: E402
    SpeechChunk,
    SpeechEnd,
    SpeechStart,
    VadGating,
)
from puripuly_heart.core.vad.silero import SileroVadOnnx  # noqa: E402
from puripuly_heart.domain.events import STTFinalEvent  # noqa: E402
from puripuly_heart.domain.models import Transcript  # noqa: E402
from puripuly_heart.providers.stt.gemini_transcribe import (  # noqa: E402
    GeminiTranscribeSTTBackend,
    gemini_transcribe_language_codes,
)
from tests.helpers.translation_owners import compose_translation_test_harness  # noqa: E402

if __package__:
    from .adapters import turn_request
    from .replay import self_vad_policy
else:
    from adapters import turn_request
    from replay import self_vad_policy

RATE = 16000
CHUNK = 512
GEMINI_PROVIDER = "gemini_transcribe"
SETTLE_TIMEOUT_S = 12.0
LONG_MIN_S = 15.0
LONG_FIXTURE = "long-{language}.jsonl"
POLICY = (
    "Production Self VadGating (default Self capture policy) -> recognizer scoped session "
    "(local: one turn per VAD utterance; Gemini Transcribe Live: Self stream feed after the "
    "first VAD turn, covered turn payloads skipped, VAD ends seal turns, end_stream at input "
    "end) -> production SelfTranslationChannelOwner low-latency merge with default timers "
    "(400 ms post-end grace, 3 s awaiting-VAD/resume timeout) fed with the same VAD events "
    "through its legacy final/VAD entry points. A block is one merge commit. No translation "
    "provider, capture-owner ingress/retention, overlay or chatbox."
)

_recorders: dict[int, list] = {}
_original_commit = SelfTranslationChannelOwner._commit_merge


async def _recording_commit(self, buffer):
    blocks = _recorders.get(id(self))
    if blocks is not None and self.merge_buffer is buffer:
        text, _ = self._merged_draft(buffer)
        blocks.append({"text": text, "parts": list(buffer.parts), "commit_s": time.perf_counter()})
    await _original_commit(self, buffer)


SelfTranslationChannelOwner._commit_merge = _recording_commit


class _Chatbox:
    def enqueue(self, message) -> None:
        pass

    def send_typing(self, on: bool) -> None:
        pass

    def set_typing_reason(self, reason: str, active: bool) -> None:
        pass

    def send_immediate(self, text: str):
        return True, None

    def process_due(self) -> None:
        pass


def merge_text(parts):
    return SelfTranslationChannelOwner._merge_text(SelfTranslationChannelOwner, parts)


def capture_span(offset, count):
    return AudioCaptureSpan(
        capture_epoch=1,
        callback_sequence=offset // CHUNK,
        source_sample_rate_hz=RATE,
        source_start_sample=offset,
        source_end_sample=offset + count,
        source_start_monotonic_s=offset / RATE,
        source_end_monotonic_s=(offset + count) / RATE,
        normalized_sample_rate_hz=RATE,
        normalized_start_sample=offset,
        normalized_end_sample=offset + count,
    )


def pcm16(samples):
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def gemini_backend(api_key, language, vocabulary=()):
    """The app's Gemini Transcribe Live backend as wiring_stt_factory builds it for Self."""
    return GeminiTranscribeSTTBackend(
        api_key=api_key,
        model=GEMINI_TRANSCRIBE_STT_MODEL,
        language_codes=tuple(gemini_transcribe_language_codes(language)),
        custom_vocabulary=tuple(vocabulary[:GEMINI_TRANSCRIBE_STT_MAX_CUSTOM_VOCABULARY_TERMS]),
        sample_rate_hz=RATE,
    )


def gemini_api_key():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is required for the Gemini Transcribe Live profile")
    return key


@dataclass
class _Run:
    origin: float
    turns: dict = field(default_factory=dict)
    units: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    terminals: int = 0
    failures: list = field(default_factory=list)

    def now(self):
        return time.perf_counter() - self.origin


def gemini_request(language, epoch, order, utterance):
    settings = AudioSegmentSettingsSnapshot(
        GEMINI_PROVIDER,
        (GEMINI_PROVIDER,),
        (GEMINI_PROVIDER,),
        "microphone",
        language,
        (language,),
        RATE,
        0.3,
        400,
        500,
        0.2,
    )
    identity = STTProviderTurnIdentity(
        AudioSegmentIdentity(1, order, utterance, 1),
        epoch,
        uuid4().hex,
        settings_scope=settings.recognition_scope,
        recognizer_id=GEMINI_PROVIDER,
    )
    return STTProviderTurnRequest(identity, settings, channel="self")


async def run_pipeline(adapter, samples, *, language, lead_s=0.5, tail_s=2.0):
    """Feed ``samples`` (float32 mono 16 kHz) at 1x through the Self policy.

    Returns VAD turns, recognizer outputs, merge-commit blocks and timings (seconds from the
    first fed sample of the padded input; ``audio_offset_s`` maps input time to that clock).
    """
    lead = np.zeros(int(lead_s * RATE), dtype=np.float32)
    tail = np.zeros(int(tail_s * RATE), dtype=np.float32)
    audio = np.concatenate([lead, np.asarray(samples, dtype=np.float32), tail])
    if audio.size % CHUNK:
        audio = np.pad(audio, (0, CHUNK - audio.size % CHUNK))
    policy = self_vad_policy()
    gate = VadGating(
        SileroVadOnnx(ROOT / "src/puripuly_heart/data/vad/silero_vad.onnx"),
        sample_rate_hz=RATE,
        ring_buffer_ms=policy["ring_buffer_ms"],
        speech_threshold=policy["speech_threshold"],
        continuation_threshold=policy["continuation_threshold"],
        hangover_ms=policy["hangover_ms"],
    )
    harness = compose_translation_test_harness(
        stt=None, llm=None, osc=_Chatbox(), low_latency_mode=True
    )
    owner = harness.self_owner
    cloud = adapter.cloud
    epoch = f"pipeline-{uuid4().hex}"
    session = await adapter.backend.open_session(
        projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
    )
    run = _Run(origin=time.perf_counter())
    _recorders[id(owner)] = run.blocks
    active = {}
    stream_open = False
    order = 0

    async def receive():
        async for event in session.turn_events():
            at = run.now()
            if isinstance(event, STTRecognitionUnit):
                if not event.is_final:
                    continue
                run.units.append({"text": event.text, "received_s": at})
                await owner.handle_recognition_unit(event)
            elif isinstance(event, STTProviderTurnTerminal):
                row = run.turns[event.identity.provider_turn_id]
                row.update(outcome=event.outcome, text=event.text, final_s=at)
                if event.failure_reason:
                    row["failure_reason"] = event.failure_reason
                    run.failures.append(event.failure_reason)
                run.terminals += 1
                if event.text:
                    await harness.dispatch_stt_event(
                        STTFinalEvent(
                            utterance_id=row["utterance_id"],
                            transcript=Transcript(
                                utterance_id=row["utterance_id"],
                                text=event.text,
                                is_final=True,
                                created_at=owner.clock.now(),
                                channel="self",
                            ),
                        )
                    )
            elif isinstance(event, STTProviderInputTerminal):
                row = run.turns.get(event.identity.provider_turn_id)
                if row is not None:
                    row["input_terminal"] = event.outcome
                    row["submitted_s"] = at
                run.terminals += 1
                if event.outcome not in ("submitted",):
                    run.failures.append(event.failure_reason or event.outcome)

    async def send_turn(identity, payload, spans, sequence, context_only):
        if cloud and session.recognition_source_covers(spans):
            return
        await session.send_turn_audio(
            identity,
            payload,
            payload_sequence=sequence,
            source_ranges=spans,
            context_only=context_only,
        )

    async def handle(event, source_end):
        nonlocal stream_open, order
        if isinstance(event, SpeechStart):
            order += 1
            if cloud:
                request = gemini_request(language, epoch, order, event.utterance_id)
            else:
                request = turn_request(
                    "self", adapter.provider, language, epoch, order, event.utterance_id
                )
            key = request.identity.provider_turn_id
            start = source_end - (event.pre_roll.size + event.chunk.size) / RATE
            run.turns[key] = {
                "utterance_id": event.utterance_id,
                "vad_start_s": start,
                "began_s": run.now(),
                "outcome": "open",
                "text": "",
            }
            await session.begin_turn(request)
            stream_open = stream_open or cloud
            active["identity"] = request.identity
            active["sequence"] = 0
            if event.pre_roll.size:
                active["sequence"] += 1
                await send_turn(
                    request.identity,
                    pcm16(event.pre_roll),
                    event.pre_roll_capture,
                    active["sequence"],
                    True,
                )
            active["sequence"] += 1
            await send_turn(
                request.identity,
                pcm16(event.chunk),
                event.chunk_capture,
                active["sequence"],
                False,
            )
        elif isinstance(event, SpeechChunk):
            active["sequence"] += 1
            await send_turn(
                active["identity"],
                pcm16(event.chunk),
                event.chunk_capture,
                active["sequence"],
                False,
            )
        elif isinstance(event, SpeechEnd):
            identity = active.pop("identity")
            row = run.turns[identity.provider_turn_id]
            row.update(
                vad_end_s=source_end,
                sealed_s=run.now(),
                seal_reason=event.reason,
                trailing_silence_ms=event.trailing_silence_ms,
            )
            await session.seal_turn(
                identity,
                sealed_content_ranges=(),
                seal_reason=event.reason,
                observed_trailing_silence_ms=event.trailing_silence_ms,
            )
        await owner.handle_vad_event(event)

    receiver = asyncio.create_task(receive())
    try:
        run.origin = time.perf_counter()
        for offset in range(0, audio.size, CHUNK):
            source_end = (offset + CHUNK) / RATE
            await asyncio.sleep(max(0.0, run.origin + source_end - time.perf_counter()))
            chunk = audio[offset : offset + CHUNK]
            span = (capture_span(offset, CHUNK),)
            if stream_open:
                await session.send_stream_audio(pcm16(chunk), source_ranges=span)
            for event in gate.process_owned_chunk(chunk, span):
                await handle(event, source_end)
        fed_s = run.now()
        final = gate.seal_active(reason="source_eof")
        if final is not None:
            await handle(final, audio.size / RATE)
        if cloud and stream_open:
            await session.end_stream(reason="source_eof")
        deadline = time.perf_counter() + SETTLE_TIMEOUT_S
        while time.perf_counter() < deadline:
            settled = run.terminals >= len(run.turns) and owner.merge_buffer is None
            if settled and not cloud:
                break
            if (
                settled
                and cloud
                and run.now() - max([fed_s, *(u["received_s"] for u in run.units)]) > 1.0
            ):
                break
            await asyncio.sleep(0.05)
        settled = run.terminals >= len(run.turns) and owner.merge_buffer is None
    finally:
        receiver.cancel()
        await asyncio.gather(receiver, return_exceptions=True)
        await session.close()
        _recorders.pop(id(owner), None)
        await harness.stop()
    for block in run.blocks:
        block["commit_s"] -= run.origin
    for row in run.turns.values():
        row["utterance_id"] = str(row["utterance_id"])
    return {
        "audio_offset_s": lead.size / RATE,
        "input_end_s": (lead.size + np.asarray(samples).size) / RATE,
        "fed_s": fed_s,
        "settled": settled,
        "vad_turns": list(run.turns.values()),
        "recognizer_units": run.units,
        "blocks": run.blocks,
        "failures": run.failures,
        "text": merge_text([block["text"] for block in run.blocks]),
        "raw_text": merge_text(
            [u["text"] for u in run.units]
            if cloud
            else [row["text"] for row in run.turns.values() if row["text"]]
        ),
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
