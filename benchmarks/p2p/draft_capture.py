from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .source_latency import (
    BENCHMARK, CONDITIONS, FIXTURE_IDS, LEAD, PACKET, RATE, ROOT, TAIL,
    bundled_silero_vad_onnx_path, bundled_smart_turn_onnx_path, comparable, identity,
    measure_pass, model_config, np, read_pcm, segment_rows, sha256, source_relay,
    verify_models,
)

CONTINUATION_ID = "ihm-test-AMI_IS1009c_H01_FIO087_0168978_0169657"


def load_fixtures(data_root, gaps):
    manifest = BENCHMARK / "inputs/en.jsonl"
    clips = {row["id"]: row for line in manifest.read_text(encoding="utf-8").splitlines()
             if (row := json.loads(line))["variant"] == "clean"}
    pcm = {name: read_pcm(data_root / clips[name]["path"], clips[name]["sha256"])
           for name in (*FIXTURE_IDS, CONTINUATION_ID)}

    def sample(name, clip_ids, gap_ms=0):
        gap = gap_ms * RATE // 1000
        audio = (b"\0\0" * gap).join(pcm[clip_id] for clip_id in clip_ids)
        before_last = len(audio) // 2 - len(pcm[clip_ids[-1]]) // 2
        components = []
        offset = 0
        for clip_id in clip_ids:
            row = clips[clip_id]
            components.append({
                **{key: row[key] for key in (
                    "id", "path", "reference", "sha256", "source_revision", "speaker_id",
                    "source_start_s", "source_end_s", "speech_end_s", "speech_end_method", "license",
                )},
                "offset_sample": offset,
                "sample_count": len(pcm[clip_id]) // 2,
            })
            offset += len(pcm[clip_id]) // 2 + gap
        return ({
            "id": name, "reference": " ".join(clip["reference"] for clip in components),
            "components": components, "gap_samples": gap, "pcm16_sha256": hashlib.sha256(audio).hexdigest(),
            "speech_end_s": before_last / RATE + components[-1]["speech_end_s"],
        }, np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768)

    fixtures = [sample("warmup", (FIXTURE_IDS[0],))]
    if len(gaps) == 1:
        fixtures += [sample(name, (FIXTURE_IDS[index],))
                     for name, index in (("nine-numbers", 1), ("design-specification", 3))]
    return fixtures + [sample(f"continuation-{gap}", (FIXTURE_IDS[1], CONTINUATION_ID), gap)
                       for gap in gaps]


class Wire:
    def __init__(self, process):
        self.process = process
        self.pending = asyncio.Queue()
        self.received = {}

    def send(self, trial, row):
        sent = json.dumps({key: row[key] for key in ("id", "rev", "text", "final")},
                          ensure_ascii=False).encode("utf-8")
        row["send_ms"] = trial.ms(time.monotonic())
        self.process.stdin.write(sent + b"\n")
        self.pending.put_nowait((trial, row, sent))

    async def read(self):
        while (job := await self.pending.get()) is not None:
            trial, row, sent = job
            received = (await asyncio.wait_for(self.process.stdout.readline(), 4)).rstrip(b"\r\n")
            stamp = trial.ms(time.monotonic())
            if received != sent:
                raise RuntimeError("authenticated receiver did not return the exact revision packet")
            self.received.setdefault(trial.fixture["id"], []).append({
                "at_ms": stamp, **json.loads(received),
            })


class Observe:
    def __init__(self, wire):
        self.wire = wire
        self.rows = {}
        self.problems = []

    def bind(self, pipeline, owner, channel, trials, provenance, native):
        self.owner, self.channel, self.trials, self.native = owner, channel, trials, native
        turns = pipeline.translation_turns
        config = pipeline.translation_runtime_configuration.snapshot().value
        self.self_policy = {
            "low_latency_mode": config.low_latency_mode,
            "merge_gap_ms": config.low_latency_merge_gap_ms,
            "post_end_grace_ms": config.low_latency_finalize_wait_ms,
        } if channel == "self" else None
        sources_by_turn = {}
        self_open = {}

        def source(evidence):
            epochs = {epoch for _, values in evidence if values for epoch in values}
            if not evidence or not all(values for _, values in evidence) or len(epochs) != 1:
                self.problems.append({"unproven_segment_epochs": evidence})
                return None
            trial = trials.get(next(iter(epochs)))
            if trial is None:
                self.problems.append({"unowned_segment_epochs": evidence})
            return trial

        def add(trial, row):
            self.rows.setdefault(trial.fixture["id"], []).append(row)

        if channel == "self":
            on_draft = turns.on_draft_updated
            prepare = turns.prepare_draft_child

            async def draft(snapshot, request):
                stamp = time.monotonic()
                merge_id = snapshot.utterance_id
                key = merge_id, snapshot.source_revision, snapshot.source_closed
                if (key not in self_open and snapshot.source_text.strip()
                        and snapshot.status not in {"cancelled", "expired"}):
                    evidence = provenance.get((merge_id, snapshot.revision), ())
                    trial = source(evidence)
                    if trial is not None:
                        buffer = pipeline.self_translation_channel.merge_buffer
                        if buffer is not None and buffer.merge_id == merge_id:
                            sources_by_turn[merge_id] = list(map(str, buffer.utterance_ids))
                        children = turns._parents[merge_id].children
                        row = {
                            "at_ms": trial.ms(stamp), "id": str(merge_id), "rev": snapshot.source_revision,
                            "text": snapshot.source_text, "final": snapshot.source_closed,
                            "stage": "source_closed" if snapshot.source_closed else "revise_draft_snapshot",
                            "presentation_revision": snapshot.revision,
                            "source_part_ids": sources_by_turn.get(merge_id, []), "segments": evidence,
                            "child_ids": [str(child.utterance_id) for child in children],
                        }
                        self_open[key] = trial, row
                        add(trial, row)
                        if snapshot.source_closed:
                            self.wire.send(trial, row)
                await on_draft(snapshot, request)

            def prepare_primary(child):
                stamp = time.monotonic()
                if not child.canonical_attempt and child.target_index == 0:
                    merge_id = child.parent_utterance_id
                    revision = turns._parents[merge_id].source_revision
                    entry = self_open.get((merge_id, revision, False))
                    if (entry is None or entry[1]["text"] != child.transcript.text
                            or child.target_language != "ko"):
                        self.problems.append({"unmatched_primary_child": str(child.utterance_id)})
                    else:
                        trial, row = entry
                        if "eligible_ms" not in row:
                            row["eligible_ms"] = trial.ms(stamp)
                            self.wire.send(trial, row)
                return prepare(child)

            turns.on_draft_updated = draft
            turns.prepare_draft_child = prepare_primary
        else:
            on_child = turns.on_child_created

            async def child_created(child):
                stamp = time.monotonic()
                if child.channel == "peer":
                    transcript = child.transcript
                    evidence = provenance.get((transcript.utterance_id, None), ())
                    trial = source(evidence)
                    if trial is not None:
                        if child.target_language != "ko" or not transcript.is_final or not transcript.text.strip():
                            self.problems.append({"unexpected_peer_child": str(child.utterance_id)})
                        else:
                            add(trial, {
                                "at_ms": trial.ms(stamp), "id": str(child.utterance_id), "rev": 1,
                                "text": transcript.text, "final": True, "stage": "peer_on_child_created",
                                "parent_id": str(child.parent_utterance_id), "segments": evidence,
                            })
                await on_child(child)

            turns.on_child_created = child_created

    def proof(self, trial):
        return {
            "capture_epoch": trial.capture_epoch,
            "acoustic_end_sample": trial.acoustic_sample,
            "pcm_samples": len(trial.samples), "ingress_ms": trial.ingress,
            "settled_ms": trial.ms(trial.cutoff),
            "max_frame_lateness_ms": round(trial.max_lateness_ms, 3),
            "capture_finished": trial.capture_finished,
            "smart_turn_inferences_at_cutoff": trial.smart_turn_inferences,
            "segments": list(segment_rows(self.owner, trial, self.channel)),
            "intake": self.rows.get(trial.fixture["id"], []),
        }


def replay_events(rows):
    return [{key: row[key] for key in ("at_ms", "id", "rev", "text", "final")} for row in rows]


def validate(trace):
    for case in trace["cases"]:
        arms = case["arms"]
        early = arms["early"]
        closed = arms["closed"]
        intake = case["timing"]["self"]["intake"]
        if not closed or not all(arms.values()):
            raise RuntimeError(f"missing intake for {case['id']}")
        for timing in case["timing"].values():
            segments = {segment["id"]: segment for segment in timing["segments"]}
            if not timing["capture_finished"]:
                raise RuntimeError(f"incomplete paced feed for {case['id']}")
            for row in timing["intake"]:
                for segment_id, epochs in row["segments"]:
                    terminal = segments[segment_id]["terminal_ms"]
                    if (epochs != [timing["capture_epoch"]] or terminal is None
                            or not terminal <= row["at_ms"] <= timing["settled_ms"]):
                        raise RuntimeError(f"noncausal segment evidence for {case['id']}")
        active = {}
        final_ids = set()
        sent = [row for row in intake if "send_ms" in row]
        if len(sent) != len(early):
            raise RuntimeError(f"missing wire receipt for {case['id']}")
        for row, packet in zip(sent, early, strict=True):
            if packet != {**replay_events([row])[0], "at_ms": packet["at_ms"]}:
                raise RuntimeError(f"wire/source mismatch for {case['id']}")
            if not (row["at_ms"] <= row.get("eligible_ms", row["at_ms"]) <= row["send_ms"]
                    <= packet["at_ms"] <= case["timing"]["self"]["settled_ms"]):
                raise RuntimeError(f"noncausal sender record for {case['id']}")
            turn_id, revision, text = packet["id"], packet["rev"], packet["text"]
            if turn_id in final_ids:
                raise RuntimeError(f"revision after closure for {case['id']}")
            prev = active.get(turn_id)
            if packet["final"]:
                if prev != (revision, text):
                    raise RuntimeError(f"closure changed content without a draft for {case['id']}")
                final_ids.add(turn_id)
            else:
                if prev and (revision <= prev[0] or text == prev[1]):
                    raise RuntimeError(f"invalid revision for {case['id']}")
                active[turn_id] = revision, text
        if set(active) != final_ids:
            raise RuntimeError(f"unclosed Self turn for {case['id']}")
        changed = case["id"].startswith("continuation-")
        if changed:
            if len(closed) != 1 or len(early) < 3 or early[0]["at_ms"] >= 0:
                raise RuntimeError(f"no genuine in-speech same-id revision for {case['id']}")
            if len(intake[0]["segments"]) >= len(intake[-1]["segments"]):
                raise RuntimeError(f"no new production continuation segment for {case['id']}")
        elif len(closed) != 1 or len(early) != 2:
            raise RuntimeError(f"unchanged control unexpectedly split or revised for {case['id']}")
        for arm in ("peer0", "peer300"):
            ids = [event["id"] for event in arms[arm]]
            if len(ids) != len(set(ids)):
                raise RuntimeError(f"duplicate Peer intake for {case['id']} {arm}")
        case["peer_aggregate_matches_closed_words"] = {
            arm: comparable(" ".join(row["text"] for row in arms[arm]))
                 == comparable(" ".join(row["text"] for row in closed))
            for arm in ("peer0", "peer300")
        }


async def capture(args):
    gaps = args.probe_self_gaps or [args.gap_ms]
    fixtures = load_fixtures(args.data_root, gaps)
    conditions = CONDITIONS[:1] if args.probe_self_gaps else CONDITIONS
    model = model_config(json.loads((BENCHMARK / "models.json").read_text(encoding="utf-8"))["models"]["granite"])
    assets = verify_models(model, args)
    start = time.monotonic()
    observers = {}
    with TemporaryDirectory(prefix="p2p-draft-capture-") as directory:
        async with source_relay(args.deps_prefix) as relay:
            wire = Wire(relay)
            async with asyncio.TaskGroup() as group:
                group.create_task(wire.read())
                for position, (channel, delay) in enumerate(conditions, 1):
                    arm = "self" if channel == "self" else f"peer{delay}"
                    observer = observers[arm] = Observe(wire)
                    warm, _ = await measure_pass(
                        args, fixtures, None, channel, delay, 1, position, Path(directory), bind=observer.bind,
                    )
                    if not warm or observer.problems:
                        raise RuntimeError(f"{arm} capture not proven: {observer.problems}")
                wire.pending.put_nowait(None)
    elapsed = round(time.monotonic() - start, 3)
    cases = []
    for fixture, _ in fixtures[1:]:
        name = fixture["id"]
        early = wire.received.get(name, [])
        cases.append({
            "id": name, "reference": fixture["reference"],
            "arms": {"early": early, "closed": [row for row in early if row["final"]],
                     **{arm: replay_events(obs.rows.get(name, [])) for arm, obs in observers.items()
                        if arm != "self"}},
            "audio": {key: fixture[key] for key in ("components", "gap_samples", "pcm16_sha256")},
            "timing": {arm: obs.proof(next(trial for trial in obs.trials.values() if trial.fixture is fixture))
                       for arm, obs in observers.items()},
        })
    if args.probe_self_gaps:
        return {"cases": cases, "diagnostic_only": True, "capture_elapsed_s": elapsed}
    host = identity(ROOT, args.worker)
    host.pop("ram_available_bytes")
    trace = {
        "cases": cases,
        "capture_elapsed_s": elapsed,
        "source_language": "en", "target_language": "ko", "translation_enabled": False,
        "timing_boundary": "Mono ms relative to the scheduled source energy-end sample for each whole case; "
        "not WAV EOF, lexical truth or heard voice. Peer shifts every frame, 0 or 300 ms. "
        "Self stamps exact authenticated remote socket payload verified and returned by the isolated Node relay "
        "at the Python pipe consumer, including local IPC; committed-only reuses that same received closure packet. "
        "No provider starts, translation, displayed captions, or internet measurements.",
        "admission_boundary": "Self snapshot is inside revise_draft before scheduling; primary eligibility is "
        "prepare_draft_child after the production speculative occupancy/operation gate and before provider start. "
        "A snapshot without eligible_ms did not reach that gate. Only eligible nonempty revisions are sent, "
        "plus source closure. Peer is the production on_child_created intake before parent execution; rev=1 "
        "labels each independently finalized child.",
        "transport": {"node": subprocess.check_output(["node", "--version"], text=True).strip(),
                      "relay": "transport.cjs --source-relay", "hyperswarm": "4.17.2",
                      "hyperdht": "6.36.0", "dht-rpc": "6.28.0", "udx-native": "1.22.2"},
        "self_policy": observers["self"].self_policy,
        "benchmark_sha256": {name: sha256(Path(__file__).with_name(name))
                             for name in ("draft_capture.py", "source_latency.py", "transport.cjs")},
        "sample_rate": RATE, "packet_samples": PACKET, "lead_samples": LEAD, "tail_samples_min": TAIL,
        "silero_sha256": sha256(bundled_silero_vad_onnx_path()),
        "smart_turn_sha256": sha256(bundled_smart_turn_onnx_path()),
        "host": host, "model": model["model_id"], "model_revision": model["revision"],
        "verified_model_assets": assets,
        "warmups": {arm: {"native_activation": obs.native.activation,
                          "proof": obs.proof(obs.trials[1])} for arm, obs in observers.items()},
    }
    validate(trace)
    return trace


def main():
    parser = argparse.ArgumentParser(description="Capture causal Self draft and Peer intake with frozen AMI inputs")
    parser.add_argument("--deps-prefix", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--app-model-root", type=Path, required=True)
    parser.add_argument("--worker", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--gap-ms", type=int, default=832)
    parser.add_argument("--probe-self-gaps", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trace = asyncio.run(capture(args))
    args.output.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
