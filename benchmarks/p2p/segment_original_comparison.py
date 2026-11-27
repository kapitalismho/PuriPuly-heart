from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from puripuly_heart.core.audio.smart_turn import SMART_TURN_RESOURCE_SHA256
from puripuly_heart.providers.stt import local_cpp

from . import source_latency as source
from . import voice_delay as voice
from .voice_delay_analysis import (
    _CAPTURE_FRAME, _as_frames, _clip_match, _clip_window_issue, _spectral_shape, _speech,
)
from .voice_delay_audio import capture_trial
from .segment_original_pipe import MemoryWaveFactory

np = source.np
PATH = "same_pc_proctap"
CLIPS = (source.FIXTURE_IDS[2], source.FIXTURE_IDS[1], source.FIXTURE_IDS[3])
NS = 1_000_000_000


def verify_clients(expected):
    state = voice.processes()
    clients = sorted((p["profile"], p["pid"], p["created"]) for p in state["clients"])
    if clients != expected or state["puri"]:
        raise RuntimeError("original VRChat process identity or no-Puri condition changed")


def pad_window(samples):
    return np.pad(samples, (0, -len(samples) % _CAPTURE_FRAME))


def clip_identity(reference, listener, stimulus):
    prepared, levels = _as_frames(pad_window(stimulus))
    active = _speech(levels)
    window = slice(active[0], active[-1] + 1)
    levels = levels[window]
    template = _spectral_shape(prepared)[window]
    result = {}
    for route, chunks in (("self", reference), ("peer", listener)):
        if not chunks:
            result[route] = {"issue": "no_capture"}
            continue
        signal = pad_window(np.concatenate([samples for _, samples in chunks]))
        samples, rms = _as_frames(signal)
        speech = _speech(rms)
        if not len(speech) or len(rms) < len(template):
            result[route] = {"issue": "no_speech_or_insufficient_capture"}
            continue
        match = _clip_match(samples, rms, template, levels, levels >= .10 * levels.max())
        if not match["matched"] or match["additional_match"]:
            match["issue"] = "public_clip_not_uniquely_identified"
        else:
            match["issue"] = _clip_window_issue(
                np.ones((len(rms), _CAPTURE_FRAME), dtype=bool), speech,
                match["first_template_frame"], len(template),
            )
        result[route] = match
    return result


@dataclass
class Replay:
    epoch: int
    reference_text: str
    captured_origin: int
    origin: int
    events: dict = field(default_factory=lambda: {"self": [], "peer": [], "peer_native": []})
    ingress: dict = field(default_factory=dict)
    pending: list[tuple[dict, bytes]] = field(default_factory=list, repr=False)
    cutoff_ns: int | None = None

    def ns(self):
        return time.perf_counter_ns() - self.origin

    @property
    def capture_epoch(self):
        return self.epoch

    def ms(self, monotonic_s):
        return round((monotonic_s * NS - self.origin) / 1e6, 3)


class PacedPackets:
    def __init__(self, channel):
        self.channel = channel
        self.queue = asyncio.Queue()

    async def frames(self):
        while (job := await self.queue.get()) is not None:
            trial, chunks, done = job
            offset = 0
            report = trial.ingress[self.channel] = {"callback_count": len(chunks), "max_late_ns": 0}
            for seq, (captured_at, samples) in enumerate(chunks):
                target = captured_at - trial.captured_origin
                deadline = trial.origin + target
                while (left := deadline - time.perf_counter_ns()) > 0:
                    await asyncio.sleep(left / NS)
                observed = trial.ns()
                if seq == 0:
                    report.update(first_target_ns=target, first_delivered_ns=observed)
                report.update(last_target_ns=target, last_delivered_ns=observed,
                              max_late_ns=max(report["max_late_ns"], observed - target))
                end = offset + len(samples)
                yield source.AudioFrameF32(samples, voice.RATE, capture=source.AudioCaptureSpan(
                    trial.epoch, seq, voice.RATE, offset, end,
                    deadline / NS - len(samples) / voice.RATE, deadline / NS,
                ))
                offset = end
            report["sample_count"] = offset
            done.set()
            del chunks, job

    async def close(self):
        self.queue.put_nowait(None)


class Observe:
    def __init__(self, relay):
        self.relay = relay
        self.trials = {}
        self.unknown = Counter()
        self.pending = asyncio.Queue()

    def native(self, channel, event, worker):
        identity = event.identity
        segment = identity.segment
        if (trial := self.trials.get(segment.capture_epoch)) is None:
            self.unknown[channel] += 1
            return
        stamp = trial.ns()
        text = event.text
        row = {
            "at_ns": stamp, "segment_id": str(segment.segment_id),
            "capture_epoch": segment.capture_epoch, "activation_generation": segment.activation_generation,
            "provider_epoch_id": identity.provider_epoch_id, "provider_turn_id": identity.provider_turn_id,
            "native_request_ids": [p.native_request_id for p in event.provenance if p.native_request_id],
            "native_observed_ns": (round(event.observed_at * NS) - trial.origin
                                   if event.observed_at is not None else None),
            "worker_reply": ({**worker, "at_ns": worker["at_ns"] - trial.origin}
                             if worker is not None and worker["at_ns"] > trial.origin else None),
            "outcome": event.outcome, "text_authority": event.text_authority,
            "current": event.is_current is None or event.is_current(),
            "has_words": bool(source.comparable(text)),
            "matches_public_words": source.comparable(text) == source.comparable(trial.reference_text),
        }
        if row["matches_public_words"]:
            row["text"] = text
        trial.events[channel].append(row)
        if (channel == "self" and row["current"] and row["matches_public_words"]
                and row["outcome"] == "final" and row["text_authority"] == "authoritative"
                and trial.cutoff_ns is None):
            packet = json.dumps({"id": row["segment_id"], "text": text}, ensure_ascii=False).encode()
            row["send_ns"] = trial.ns()
            self.relay.stdin.write(packet + b"\n")
            self.pending.put_nowait((trial, row, packet))

    async def recv(self):
        while (job := await self.pending.get()) is not None:
            trial, row, packet = job
            try:
                received = (await asyncio.wait_for(self.relay.stdout.readline(), 4)).rstrip(b"\r\n")
                stamp = trial.ns()
                if received != packet:
                    row["receipt_issue"] = "no_exact_receiver_payload"
                else:
                    row["receipt_ns"] = stamp
            except TimeoutError:
                row["receipt_issue"] = "receiver_payload_timeout"

    def bind(self, pipeline, observed):
        self_owner, peer_owner = pipeline.self_capture, pipeline.peer_capture
        self_final, peer_final = self_owner.note_recognition_terminal, peer_owner.admit_provider_terminal
        child_created = pipeline.translation_turns.on_child_created

        def self_terminal(event):
            self.native("self", event, observed.last_response.get("self"))
            return self_final(event)

        def peer_terminal(event):
            self.native("peer_native", event, observed.last_response.get("peer"))
            return peer_final(event)

        async def peer_text(child):
            if child.channel == "peer" and child.transcript.is_final:
                text, segment = child.transcript.text, child.parent_utterance_id
                epochs = source.segment_epochs(peer_owner, "peer", segment)
                trial = self.trials.get(epochs[0]) if epochs and len(epochs) == 1 else None
                if trial is None:
                    self.unknown["peer"] += 1
                else:
                    row = {"at_ns": trial.ns(), "segment_id": str(segment),
                           "transcript_id": str(child.transcript.utterance_id), "capture_epochs": epochs,
                           "child_id": str(child.utterance_id), "has_words": bool(source.comparable(text)),
                           "matches_public_words": source.comparable(text) == source.comparable(trial.reference_text)}
                    if row["matches_public_words"]:
                        row["text"] = text
                    trial.events["peer"].append(row)
            await child_created(child)

        self_owner.note_recognition_terminal = self_terminal
        peer_owner.admit_provider_terminal = peer_terminal
        pipeline.translation_turns.on_child_created = peer_text


@asynccontextmanager
async def recognition(args, replay, observer, temp, *, emit=source.emit):
    clock = source.SystemClock()
    settings = source.AppSettingsVNext()
    intent = settings.intent
    settings = replace(settings, intent=replace(
        intent,
        stt=replace(intent.stt, provider="local_granite"),
        peer_stt=replace(intent.peer_stt, provider="local_granite"),
        languages=replace(intent.languages, source_language="en", target_language="ko"),
        translation=replace(intent.translation, model="custom_http", http_extension_id=None),
        osc=replace(intent.osc, chatbox_send=False, chatbox_clear=False,
                    vrc_mic_intercept=False, activation_notice_enabled=False),
    ))
    inputs = source.runtime_pipeline_inputs_from_vnext(settings, peer_translation_enabled=False)
    observed = MemoryWaveFactory(args.worker)

    async def local_ready(*_):
        return True

    def ignore(*_):
        pass

    def unexpected_admission(_):
        raise RuntimeError("unexpected capture admission effect")

    capture = source.CaptureOwnerFactory(
        canonical_provider=lambda: settings,
        self_admission=source.create_self_capture_admission_adapter(
            state_provider=lambda _: source.SelfCaptureAdmissionState(True, True, None, True, "ready", 1),
            validate_gpu_activation=local_ready, effect_sink=unexpected_admission,
        ),
        ensure_peer_local_ready=local_ready, clock=clock, log_basic=ignore, log_diagnostic=ignore,
        source_wrapper=lambda value: value, self_state_sink=ignore, self_diagnostic_sink=ignore,
        peer_state_sink=ignore, peer_diagnostic_sink=ignore, local_asr_diagnostic_sink=ignore,
    )

    def compose_capture(channel, factory, *params):
        owner = factory(*params)
        owner._source_factory = lambda *_: replay[channel]
        return owner

    pipeline = await source.compose_runtime_pipeline(
        inputs=inputs, secrets=source.InMemorySecretStore(), config_path=temp / "unused.json",
        clock=clock, runtime_logging=None, managed_release=None, managed_delegate_ready=ignore,
        local_asr_factory=lambda secrets: source.LocalASRProviderRuntimeFactory(
            provider_factory=source.SharedSTTProviderFactory(
                secrets=secrets, clock=clock, reset_deadline_s=2.0, gpu_model_path=None,
                asr_process_factory=observed, cpu_model_root=args.app_model_root,
            ),
            provisioning=source.LocalASRProvisioningOwner(model_root=args.app_model_root), clock=clock,
        ),
        self_capture_factory=lambda *values: compose_capture("self", capture.compose_self, *values),
        peer_capture_factory=lambda *values: compose_capture("peer", capture.compose_peer, *values),
        vrc_mic_state=None, vrc_mic_audio_gate=None, receiver_active=False, stt_failure_sink=ignore,
        http_extensions=source.HttpExtensionRegistry(temp / "unused-extensions"),
    )
    previous_write = local_cpp._write_audio
    local_cpp._write_audio = observed.encode
    try:
        if pipeline.llm_runtime.provider is not None:
            raise RuntimeError("an unexpected translation provider was configured")
        observer.bind(pipeline, observed)
        source.replace_translation_runtime_enabled(pipeline.translation_runtime_configuration, False)
        start = pipeline.start_callbacks
        await start.start_output(False)
        await start.open_self_ingress()
        await start.open_peer_ingress()
        await start.start_translation_turns()
        await start.start_local_asr()
        self_config = inputs.self_capture_session
        peer_config = source.build_peer_capture_session_config_from_vnext(settings)
        for channel, owner, config in (("self", pipeline.self_capture, self_config),
                                       ("peer", pipeline.peer_capture, peer_config)):
            state = await owner.apply_intent(config, enabled=True)
            if not state.effective_active or state.provider_id != "local_granite":
                raise RuntimeError(f"{channel} Granite did not start")
            emit(kind="recognizer", channel=channel, provider=state.provider_id,
                        vad_threshold=config.vad_speech_threshold, hangover_ms=config.vad_hangover_ms,
                        pre_roll_ms=(config.ring_buffer_ms if channel == "self" else config.vad_pre_roll_ms))
        smart = pipeline.peer_capture._smart_turn_owner
        deadline = time.monotonic() + 4
        while smart.snapshot.availability == "loading" and time.monotonic() < deadline:
            await asyncio.sleep(.02)
        emit(kind="smart_turn_ready", availability=smart.snapshot.availability,
                    last_error=smart.snapshot.last_error, inference_count=smart.snapshot.inference_count)
        yield pipeline, observed
    finally:
        try:
            await pipeline.resource_owner.close()
        finally:
            pipeline.ui_events.shutdown(immediate=True)
            local_cpp._write_audio = previous_write
        if observed.waves or any(path.exists() or path.parent.exists() for path in observed.encoded_paths):
            raise RuntimeError("owned native audio ingress did not settle")
    emit(kind="cleanup", runtime_closed=True, owned_worker_pids=sorted(observed.worker_pids),
                memory_audio_windows=len(observed.encoded_paths), no_owned_audio_files_or_dirs_remain=True)


def score(trial, pipeline):
    rows = trial.events
    segments = {channel: list(source.segment_rows(owner, trial, channel))
                for channel, owner in (("self", pipeline.self_capture), ("peer", pipeline.peer_capture))}
    own = rows["self"]
    peer = rows["peer"]
    native = rows["peer_native"]

    def endpoint(events, path):
        if not events:
            return "missing_final"
        if len(events) != 1:
            return "multiple_finals_or_terminals"
        event = events[0]
        if not event["has_words"]:
            return "missing_words"
        if not event["matches_public_words"]:
            return "wrong_words_redacted"
        if len(segments[path]) != 1 or segments[path][0]["id"] != event["segment_id"]:
            return "unproven_single_segment"
        segment = segments[path][0]
        if segment["capture_epochs"] != [trial.epoch] or segment["reason"] not in {
            "silence", "delivery_pause", "vad_end",
        }:
            return "not_a_natural_single_segment"
        if path == "self":
            if (not event["current"] or event["outcome"] != "final" or event["text_authority"] != "authoritative"
                    or "receipt_ns" not in event or event["receipt_ns"] > trial.cutoff_ns):
                return "no_on_time_authenticated_receipt"
        elif not (len(native) == 1 and native[0]["segment_id"] == event["segment_id"]
                  and native[0]["outcome"] == "final" and native[0]["current"]
                  and event["at_ns"] <= trial.cutoff_ns):
            return "unproven_peer_final"
        return "matched"

    outcomes = {"self": endpoint(own, "self"), "peer": endpoint(peer, "peer")}
    lead = (peer[0]["at_ns"] - own[0]["receipt_ns"]) / 1e6 if all(
        status == "matched" for status in outcomes.values()) else None
    return {"events": rows, "segments": segments, "outcomes": outcomes, "direct_lead_ms": lead}


async def replay_attempt(epoch, fixture, captured, player_origin, replay, observer, pipeline):
    trial = Replay(epoch, fixture["reference"], player_origin, time.perf_counter_ns() + NS // 4)
    observer.trials[epoch] = trial
    done = {side: asyncio.Event() for side in replay}
    for side in replay:
        replay[side].queue.put_nowait((trial, captured[side], done[side]))
    await asyncio.wait_for(asyncio.gather(*(event.wait() for event in done.values())), 15)
    await asyncio.sleep(.6)
    trial.cutoff_ns = trial.ns()
    smart = pipeline.peer_capture._smart_turn_owner.snapshot
    return {"capture_epoch": epoch, "replay_origin_ns": trial.origin, "cutoff_ns": trial.cutoff_ns,
            "ingress": trial.ingress, "smart_turn_at_cutoff": {
                "availability": smart.availability, "inference_count": smart.inference_count,
                "late_count": smart.late_count, "busy_skip_count": smart.busy_skip_count,
                "last_error": smart.last_error,
            }, **score(trial, pipeline)}


async def prove_memory_decode(clip, fixture, replay, observer, pipeline, observed):
    chunks = [(index * NS // voice.RATE, clip[index:index + _CAPTURE_FRAME])
              for index in range(0, len(clip), _CAPTURE_FRAME)]
    proof = await replay_attempt(1, fixture, {side: chunks for side in replay}, 0, replay, observer, pipeline)
    source.emit(kind="public_fixture_ram_only_proof", **proof)
    if (proof["outcomes"] != {"self": "matched", "peer": "matched"}
            or len(observed.encoded_paths) != 2 or observed.waves
            or set(observed.activations) != {"self", "peer"}
            or any(path.exists() or path.parent.exists() for path in observed.encoded_paths)):
        raise RuntimeError("both unchanged native Granite workers must decode full public windows in RAM first")
    for side in ("self", "peer_native"):
        row, = proof["events"][side]
        if row["worker_reply"] is None or row["worker_reply"]["audio_seconds"] < 1:
            raise RuntimeError("full native decode window was not confirmed")


async def main(args):
    expected = [(str(i), int(pid), float(created)) for i, (pid, created) in enumerate(args.profile_identity)]
    verify_clients(expected)
    args.path, args.device = PATH, None
    _, clips, doctor = voice.snapshot(args)
    verify_clients(expected)
    if doctor["problems"]:
        raise RuntimeError("read-only route preflight rejected: " + "; ".join(doctor["problems"]))
    routes = doctor["audio"]["routes"]
    manifest = source.BENCHMARK / "inputs/en.jsonl"
    trial_keys = (source.FIXTURE_IDS[0],) if args.remaining_fixture_only else CLIPS
    fixtures = {row["id"]: {key: row[key] for key in (
        "id", "reference", "duration_s", "sha256", "source_revision", "license",
    )} for line in manifest.read_text(encoding="utf-8").splitlines()
                if (row := json.loads(line))["variant"] == "clean" and row["id"] in source.FIXTURE_IDS}
    assert all(fixtures[key]["duration_s"] < 4 for key in trial_keys)
    model = source.model_config(json.loads((source.BENCHMARK / "models.json").read_text(encoding="utf-8"))
                                ["models"]["granite"])
    smart_turn_hash = source.sha256(source.bundled_smart_turn_onnx_path())
    if smart_turn_hash != SMART_TURN_RESOURCE_SHA256:
        raise RuntimeError("bundled Smart Turn model does not match the shipped asset pin")
    source.emit(kind="setup", started_at=datetime.now().astimezone().isoformat(),
                mode="captured_then_paced_common_callback_clock", clock=time.get_clock_info("perf_counter").implementation,
                host=source.identity(source.ROOT, args.worker), assets=source.verify_models(model, args),
                model=model, node=subprocess.check_output(["node", "--version"], text=True).strip(),
                packages={"hyperswarm": "4.17.2", "hyperdht": "6.36.0", "dht-rpc": "6.28.0", "udx-native": "1.22.2"},
                worker_audio_ingress="in-memory mono PCM16 WAV via local Windows named pipe",
                fixtures=[fixtures[key] for key in CLIPS], profiles=doctor["profiles"],
                packaged_puri_processes=doctor["packaged_puri_processes"], routes=routes,
                files={path: source.sha256(Path(__file__).with_name(path)) for path in (
                    Path(__file__).name, "source_latency.py", "transport.cjs", "voice_delay_audio.py", "voice_delay_analysis.py",
                    "segment_original_pipe.py",
                )}, silero_sha256=source.sha256(source.bundled_silero_vad_onnx_path()),
                smart_turn_sha256=smart_turn_hash)
    replay = {side: PacedPackets(side) for side in ("self", "peer")}
    outcomes = Counter()
    with TemporaryDirectory(prefix="puri-segment-original-") as temp:
        async with source.source_relay(args.deps_prefix) as relay:
            source.emit(kind="transport_ready", exact_noise_keys_verified=True, scope="private loopback DHT")
            observer = Observe(relay)
            async with asyncio.TaskGroup() as tasks:
                recv = tasks.create_task(observer.recv())
                async with recognition(args, replay, observer, Path(temp)) as (pipeline, observed):
                    proof_key = source.FIXTURE_IDS[1]
                    await prove_memory_decode(clips[proof_key], fixtures[proof_key], replay, observer, pipeline, observed)
                    for epoch, key in enumerate(trial_keys, 2):
                        started = datetime.now().astimezone().isoformat()
                        warmup = epoch == 2 and not args.remaining_fixture_only
                        trial = {"kind": "trial", "fixture": key, "warmup": warmup, "started_at": started}
                        source.emit(kind="attempt_started", fixture=key, warmup=warmup, started_at=started)
                        try:
                            verify_clients(expected)
                            ref, peer, stats = await asyncio.to_thread(
                                capture_trial, PATH, None, expected[1][1], clips[key], expected_routes=routes,
                            )
                            trial["capture"] = stats
                            verify_clients(expected)
                            if stats["invalid_reason"] or not stats["cleanup_confirmed"]:
                                trial["issue"] = "capture_fault_or_incomplete_cleanup"
                                break
                            matches = trial["public_clip_identity"] = clip_identity(ref, peer, clips[key])
                            if any(row["issue"] for row in matches.values()):
                                trial["issue"] = "public_clip_not_verified_on_both_routes"
                                break
                            trial.update(await replay_attempt(epoch, fixtures[key], {"self": ref, "peer": peer},
                                                              stats["playback_start_requested_ns"], replay, observer, pipeline))
                            if warmup:
                                trial["activation"] = observed.activations
                            if not warmup:
                                for side, status in trial["outcomes"].items():
                                    outcomes[f"{side}:{status}"] += 1
                        finally:
                            source.emit(**trial)
                            ref = peer = None
                    source.emit(kind="memory_audio_accounting", public_control_windows=2,
                                captured_decode_windows=len(observed.encoded_paths) - 2)
                observer.pending.put_nowait(None)
                await recv
                source.emit(kind="observations", scored_counts=dict(outcomes), unbound_events=dict(observer.unknown))
        source.emit(kind="cleanup", owned_relay_closed=True)
    source.emit(kind="cleanup", task_temporary_directory_removed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare same public clip's direct segment final and existing Peer original")
    parser.add_argument("--deps-prefix", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--app-model-root", type=Path, required=True)
    parser.add_argument("--worker", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--profile-identity", action="append", nargs=2, metavar=("PID", "CREATE_TIME"), required=True)
    parser.add_argument("--remaining-fixture-only", action="store_true")
    args = parser.parse_args()
    if len(args.profile_identity) != 2:
        parser.error("expected explicit profile 0 and profile 1 process identities, in that order")
    asyncio.run(main(args))
