from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import subprocess
import time
import wave
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil

from . import segment_original_comparison as comparison
from . import source_latency as source
from . import voice_delay as voice
from .voice_delay_audio import capture_trial, inspect_audio

PRESPEC = Path(__file__).with_name("segment_original_panel_prespec.json")
NATURAL = {"silence", "delivery_pause", "vad_end"}
PINS = {"hyperswarm": "4.17.2", "hyperdht": "6.36.0", "dht-rpc": "6.28.0", "udx-native": "1.22.2"}


def now():
    return datetime.now().astimezone().isoformat()


def prepared_panel(data_root):
    prespec = json.loads(PRESPEC.read_text(encoding="utf-8"))
    manifest = source.BENCHMARK / "inputs/en.jsonl"
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != prespec["manifest_sha256"]:
        raise RuntimeError("public manifest changed from the frozen prespec")
    clean = {r["id"]: r for line in raw.splitlines() if (r := json.loads(line))["variant"] == "clean"}
    stimuli = {}
    for item in prespec["panel"]:
        key = item["id"]
        row = clean[key]
        if (not all(item[k] == row[k] for k in ("duration_s", "speaker_id", "reference", "sha256"))
                or item["meeting"] != row["conversation_id"] or row["language"] != "en"
                or not 1 <= row["duration_s"] < 4 or len(source.comparable(row["reference"])) < 3):
            raise RuntimeError("frozen fixture does not agree with the public input manifest")
        data = (data_root / row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise RuntimeError("frozen public clip hash mismatch")
        with wave.open(io.BytesIO(data), "rb") as reader:
            if ((reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (16000, 1, 2)
                    or not 16000 <= reader.getnframes() < 64000):
                raise RuntimeError("frozen public clip is not short mono PCM16")
            pcm = comparison.np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
        audio = voice.resample_poly(pcm.astype(comparison.np.float32) / 32768, 3, 1)
        stimuli[key] = comparison.np.pad(audio, (2 * voice.RATE, 3 * voice.RATE)).clip(-1, 1)
    return prespec, stimuli


def live_preflight(expected):
    if not expected:
        return None, "no_original_room_and_pair_authorization"
    state = voice.processes()
    if state["puri"]:
        return None, "packaged_puri_present"
    actual = sorted((r["profile"], r["pid"], r["created"]) for r in state["clients"])
    if actual != expected:
        return None, "original_process_identity_unavailable_or_changed"
    audio = inspect_audio(comparison.PATH, None, expected[1][1])
    if audio["problems"]:
        return None, "original_cable_or_B_process_route_not_ready"
    routes = audio["routes"]
    if (any(routes[key]["default_rate_hz"] != voice.RATE for key in ("playback", "reference"))
            or (routes["playback"]["index"], routes["reference"]["index"]) != (23, 26)):
        return None, "original_48k_cable_endpoints_unavailable_or_changed"
    return routes, None


def clean_chunks(clip):
    frames = comparison._CAPTURE_FRAME
    return [(i * comparison.NS // voice.RATE, clip[i:i + frames]) for i in range(0, len(clip), frames)]


def exact_words(text, reference):
    return source.comparable(text) == source.comparable(reference)


def safe_events(events, reference):
    result = {}
    for side, seq in events.items():
        result[side] = []
        for event in seq:
            row = dict(event)
            if "text" in row and (not row["matches_public_words"] or not exact_words(row["text"], reference)):
                raise RuntimeError("unverified words reached the evidence boundary")
            if row.get("worker_reply") is not None:
                row["worker_reply"] = {k: v for k, v in row["worker_reply"].items() if k != "worker_pid"}
            result[side].append(row)
    return result


def measure_endpoints(row):
    epoch, cutoff = row["capture_epoch"], row["cutoff_ns"]
    events, segments = row["events"], row["segments"]

    def native_final(event):
        reply = event.get("worker_reply")
        return (event["capture_epoch"] == epoch and event["outcome"] == "final" and event["current"]
                and event["text_authority"] == "authoritative" and reply is not None
                and 0 <= reply["at_ns"] <= event["at_ns"])

    def natural(segment, endpoint):
        return (segment["id"] == endpoint["segment_id"] and segment["capture_epochs"] == [epoch]
                and segment["reason"] in NATURAL and segment["outcome"] == "final"
                and segment["sealed_ms"] is not None)

    self_events, peer_events, peer_native = events["self"], events["peer"], events["peer_native"]
    receipts = sorted((e for e in self_events if native_final(e) and e["matches_public_words"]
                       and e.get("receipt_ns") is not None and any(natural(s, e) for s in segments["self"])
                       and e["at_ns"] <= e["send_ns"] <= e["receipt_ns"] <= cutoff),
                      key=lambda e: e["receipt_ns"])
    direct = receipts[0] if receipts else None
    self_structural = (len(segments["self"]) == len(self_events) == 1 and native_final(self_events[0])
                       and natural(segments["self"][0], self_events[0]))
    peer_structural = (len(peer_events) == len(peer_native) == len(segments["peer"]) == 1
                       and native_final(peer_native[0]) and natural(segments["peer"][0], peer_events[0])
                       and peer_native[0]["segment_id"] == peer_events[0]["segment_id"]
                       and peer_events[0]["capture_epochs"] == [epoch]
                       and peer_native[0]["at_ns"] <= peer_events[0]["at_ns"])
    peer = peer_events[0] if peer_structural and peer_events[0]["at_ns"] <= cutoff else None

    def category(side, finals, proven, terminal):
        if len(segments[side]) > 1 or len(finals) > 1 or (side == "peer" and len(peer_native) > 1):
            return "multiple_or_split"
        if not finals:
            return "missing_final"
        event, = finals
        if event["at_ns"] > cutoff:
            return "late_final"
        if not event["has_words"]:
            return "empty_words"
        if not proven:
            return "unproven_natural_final"
        if not event["matches_public_words"]:
            return "non_reference_words"
        return terminal

    self_terminal = "exact_with_verified_receipt" if direct is not None else "missing_receipt_by_cutoff"
    if len(self_events) == 1 and self_events[0].get("receipt_ns", 0) > cutoff:
        self_terminal = "late_authenticated_receipt"
    outcomes = {"self": category("self", self_events, self_structural, self_terminal),
                "peer": category("peer", peer_events, peer_structural, "exact_final")}
    secondary = None
    if direct is not None and peer is not None and peer["has_words"]:
        secondary = {"lead_ns": peer["at_ns"] - direct["receipt_ns"], "direct_receipt_ns": direct["receipt_ns"],
                     "peer_final_ns": peer["at_ns"], "self_exact": direct["matches_public_words"],
                     "peer_exact": peer["matches_public_words"]}
    primary = (outcomes == {"self": "exact_with_verified_receipt", "peer": "exact_final"})
    return {"outcomes": outcomes, "primary_eligible": primary,
            "primary_lead_ns": secondary["lead_ns"] if primary else None,
            "secondary_first_final": secondary,
            "self_send_to_receipt_ns": (direct["receipt_ns"] - direct["send_ns"] if direct is not None else None)}


def safe_capture(stats):
    return {k: v for k, v in stats.items()
            if k in {"capture_admission_closed_ns", "capture_admission_opened_ns", "cleanup_confirmed",
                     "listener", "playback", "playback_drained_observed_ns", "playback_start_requested_ns",
                     "proctap_backend_error_log_count", "reference", "sample_rate_hz"}}


async def captured_stimulus(expected, routes, clip, row):
    try:
        comparison.verify_clients(expected)
    except RuntimeError:
        return None, None, "original_process_identity_or_no_Puri_changed_before_capture"
    row["status"] = "attempted"
    ref, peer, stats = await asyncio.to_thread(
        capture_trial, comparison.PATH, None, expected[1][1], clip, expected_routes=routes,
    )
    row["capture"] = safe_capture(stats)
    try:
        comparison.verify_clients(expected)
    except RuntimeError:
        return None, None, "original_process_identity_or_no_Puri_changed_during_capture"
    if stats["invalid_reason"] or not stats["cleanup_confirmed"]:
        return None, None, "capture_route_timing_or_cleanup_failed"
    row["public_clip_identity"] = comparison.clip_identity(ref, peer, clip)
    if any(item["issue"] for item in row["public_clip_identity"].values()):
        return None, None, "unsafe_or_unverified_public_clip_on_capture"
    return {"self": ref, "peer": peer}, stats["playback_start_requested_ns"], None


def setup(args, prespec, route_issue):
    model = source.model_config(json.loads((source.BENCHMARK / "models.json").read_text(encoding="utf-8"))["models"]["granite"])
    smart = source.sha256(source.bundled_smart_turn_onnx_path())
    if smart != comparison.SMART_TURN_RESOURCE_SHA256:
        raise RuntimeError("bundled Smart Turn model does not match the shipped asset pin")
    host = source.identity(source.ROOT, args.worker)
    src_names = (Path(__file__).name, "segment_original_comparison.py", "segment_original_pipe.py",
                 "source_latency.py", "transport.cjs", "voice_delay_audio.py", "voice_delay_analysis.py")
    assets = [{**entry, "file": Path(entry["file"]).name} for entry in source.verify_models(model, args)]
    lock = json.loads((args.deps_prefix / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    if any(lock[f"node_modules/{name}"]["version"] != version for name, version in PINS.items()) or any(
        not item.get("resolved", "").startswith("https://registry.npmjs.org/")
        or not item.get("integrity", "").startswith("sha512-") for name, item in lock.items() if name
    ):
        raise RuntimeError("isolated npm dependency lock does not satisfy the four pins and integrity gate")
    source.emit(kind="setup", started_at=now(), prespec_sha256=source.sha256(PRESPEC),
                manifest_sha256=prespec["manifest_sha256"],
                checkout=host["checkout"], host={k: host[k] for k in ("os", "cpu", "python", "versions")},
                worker_build=host["worker_runtime_inventory"]["build_id"], worker_components=host["worker_build"],
                model={k: model[k] for k in ("model_id", "revision", "languages")}, model_assets=assets,
                smart_turn_sha256=smart, silero_sha256=source.sha256(source.bundled_silero_vad_onnx_path()),
                packages=PINS, package_lock_sha256=source.sha256(args.deps_prefix / "package-lock.json"),
                package_integrity_count=len(lock) - 1,
                node=subprocess.check_output(["node", "--version"], text=True).strip(),
                files={name: source.sha256(Path(__file__).with_name(name)) for name in src_names},
                live_initial_gate="pass" if route_issue is None else route_issue,
                clock=time.get_clock_info("perf_counter").implementation,
                audio_boundary="RAM-only PCM16 Windows named pipe; captured then paced on one clock")


def publish(**row):
    if row["kind"] == "cleanup" and "owned_worker_pids" in row:
        pids = row.pop("owned_worker_pids")
        row["owned_worker_count"] = len(pids)
        row["owned_workers_absent"] = all(not psutil.pid_exists(pid) for pid in pids)
    source.emit(**row)


async def main(args):
    expected = [(str(i), int(pid), float(created)) for i, (pid, created) in enumerate(args.profile_identity)]
    prespec, stimuli = prepared_panel(args.data_root)
    routes, route_issue = live_preflight(expected)
    setup(args, prespec, route_issue)
    replay = {side: comparison.PacedPackets(side) for side in ("self", "peer")}
    anchor = prespec["panel"][-1]
    planned = [(epoch, item, arm) for epoch, (item, arm) in enumerate(
        ((item, arm) for item in prespec["panel"] for arm in item["order"]), 2)]
    ledger = []
    records = {}
    with TemporaryDirectory(prefix="puri-segment-panel-") as temp:
        try:
            async with source.source_relay(args.deps_prefix) as relay:
                source.emit(kind="transport_ready", exact_noise_keys_verified=True, scope="private loopback DHT")
                observer = comparison.Observe(relay)
                async with asyncio.TaskGroup() as tasks:
                    recv = tasks.create_task(observer.recv())
                    async with comparison.recognition(args, replay, observer, Path(temp), emit=publish) as (pipeline, observed):
                        clip = stimuli[anchor["id"]]
                        proof_packets = clean_chunks(clip)
                        proof_started = now()
                        proof = await comparison.replay_attempt(1, anchor, {side: proof_packets for side in replay},
                                                                0, replay, observer, pipeline)
                        proof.update(measure_endpoints(proof))
                        proof.pop("direct_lead_ms")
                        proof["events"] = safe_events(proof["events"], anchor["reference"])
                        gates = (proof["primary_eligible"] and proof["smart_turn_at_cutoff"]["availability"] == "ready"
                                 and set(observed.activations) == {"self", "peer"} and len(observed.encoded_paths) == 2
                                 and not observed.waves
                                 and all(not p.exists() and not p.parent.exists() for p in observed.encoded_paths)
                                 and all(proof["events"][s][0]["worker_reply"]["audio_seconds"] >= 1
                                         for s in ("self", "peer_native")))
                        source.emit(kind="proof", started_at=proof_started, fixture=anchor["id"],
                                    group="public_only_warmup", gate_passed=gates, activations=observed.activations, **proof)
                        if not gates:
                            raise RuntimeError("public RAM-only proof or Smart Turn readiness gate failed")
                        for epoch, item, arm in planned:
                            row = {"kind": "trial", "epoch": epoch, "slot": item["slot"], "group": item["group"],
                                   "fixture": item["id"], "condition": arm, "status": "not_attempted"}
                            ledger.append(row)
                            records[epoch] = row
                            if arm == "vrchat" and route_issue:
                                row["reason"] = route_issue
                                continue
                            row["started_at"] = now()
                            source.emit(kind="attempt_start", **{k: row[k] for k in (
                                "epoch", "slot", "condition", "fixture", "started_at",
                            )})
                            try:
                                stimulus = stimuli[item["id"]]
                                if arm == "clean":
                                    row["status"] = "attempted"
                                    packets = clean_chunks(stimulus)
                                    streams, origin = {side: packets for side in replay}, 0
                                else:
                                    streams, origin, route_issue = await captured_stimulus(expected, routes, stimulus, row)
                                    if route_issue:
                                        row["reason"] = route_issue
                                        continue
                                result = await comparison.replay_attempt(epoch, item, streams, origin, replay, observer, pipeline)
                                row.update(result)
                                row.pop("direct_lead_ms")
                            finally:
                                streams = None
                        deadline = time.monotonic() + 4
                        while any("send_ns" in event and "receipt_ns" not in event and "receipt_issue" not in event
                                  for row in ledger for event in row.get("events", {}).get("self", ())) and time.monotonic() < deadline:
                            await asyncio.sleep(.02)
                        for row in ledger:
                            if "events" in row:
                                row.update(measure_endpoints(row))
                                row["events"] = safe_events(row["events"], anchor["reference"] if row["group"] == "repeat_anchor"
                                                            else prespec["panel"][row["slot"] - 1]["reference"])
                                row["status"] = "measured"
                        source.emit(kind="observation", unbound_events=dict(observer.unknown),
                                    memory_audio_windows=len(observed.encoded_paths), live_final_gate=route_issue)
                    observer.pending.put_nowait(None)
                    await recv
            source.emit(kind="cleanup", owned_relay_closed=True)
        finally:
            for epoch, item, arm in planned:
                row = records.get(epoch)
                if row is None:
                    row = {"kind": "trial", "epoch": epoch, "slot": item["slot"], "group": item["group"],
                           "fixture": item["id"], "condition": arm, "status": "not_attempted",
                           "reason": "runtime_or_proof_blocked"}
                elif row["status"] != "measured" and "events" in row:
                    row["events"] = safe_events(row["events"], item["reference"])
                source.emit(**row)
    source.emit(kind="cleanup", task_temporary_directory_removed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one frozen public panel through RAM-only native source pairs")
    parser.add_argument("--deps-prefix", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--app-model-root", type=Path, required=True)
    parser.add_argument("--worker", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--profile-identity", action="append", nargs=2, default=[], metavar=("PID", "CREATE_TIME"))
    parser.add_argument("--original-room-confirmed", action="store_true")
    args = parser.parse_args()
    if (args.original_room_confirmed and len(args.profile_identity) != 2
            or args.profile_identity and not args.original_room_confirmed):
        parser.error("original VRChat capture requires owner confirmation and exact profile-0/1 identities")
    asyncio.run(main(args))
