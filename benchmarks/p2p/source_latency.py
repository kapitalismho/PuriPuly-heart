from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "asr"))
from run import BENCHMARK, ROOT, model_config, read_pcm, verify_models
from adapters import ObservedFactory
from resources import identity, sha256

from puripuly_heart.app.ports.self_capture_admission import SelfCaptureAdmissionState
from puripuly_heart.app.wiring.wiring_capture_runtime import CaptureOwnerFactory
from puripuly_heart.app.wiring.wiring_composition import create_self_capture_admission_adapter
from puripuly_heart.app.wiring.wiring_local_asr_provider_runtime import (
    LocalASRProviderRuntimeFactory,
    SharedSTTProviderFactory,
)
from puripuly_heart.app.wiring.wiring_runtime_pipeline import (
    compose_runtime_pipeline,
    runtime_pipeline_inputs_from_vnext,
)
from puripuly_heart.app.wiring.wiring_stt_factory import build_peer_capture_session_config_from_vnext
from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import (
    replace_translation_runtime_enabled,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.audio.format import AudioCaptureSpan, AudioFrameF32
from puripuly_heart.core.audio.smart_turn import bundled_smart_turn_onnx_path
from puripuly_heart.core.clock import SystemClock
from puripuly_heart.core.http_extensions.registry import HttpExtensionRegistry
from puripuly_heart.core.runtime.local_asr_provisioning import LocalASRProvisioningOwner
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.vad.bundled import bundled_silero_vad_onnx_path
from puripuly_heart.domain.events import UIEventType

RATE = 16000
PACKET = 512
LEAD = RATE // 4
TAIL = RATE * 5 // 2
CONDITIONS = (("self", 0), ("peer", 0), ("peer", 300))
FIXTURE_IDS = (
    "ihm-test-AMI_TS3003d_H02_MTD0010ID_0097748_0097915",
    "ihm-test-AMI_IS1009c_H01_FIO087_0037914_0038091",
    "ihm-test-AMI_TS3003d_H00_MTD009PM_0058157_0058347",
    "ihm-test-AMI_ES2004d_H01_FEE013_0151326_0151659",
)


def emit(**row):
    print(json.dumps(row, ensure_ascii=True), flush=True)


@asynccontextmanager
async def source_relay(prefix):
    child = await asyncio.create_subprocess_exec(
        "node", str(Path(__file__).with_name("transport.cjs")), str(prefix), "--source-relay",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    try:
        if (await asyncio.wait_for(child.stdout.readline(), 30)).strip() != b"READY":
            raise RuntimeError("source relay did not establish its authenticated stream")
        yield child
    finally:
        child.stdin.close()
        try:
            await asyncio.wait_for(child.wait(), 8)
        except TimeoutError:
            child.kill()
            await child.wait()
            raise
    if child.returncode != 0:
        raise RuntimeError(f"source relay exited {child.returncode}")


@dataclass
class Trial:
    fixture: dict
    samples: np.ndarray
    delay_ms: int
    warmup: bool
    origin: float = field(default_factory=lambda: time.monotonic() + 0.1)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    events: list[dict] = field(default_factory=list)
    seen: dict[str, str] = field(default_factory=dict)
    ingress: dict[str, float] = field(default_factory=dict)
    max_lateness_ms: float = 0.0

    @property
    def acoustic_sample(self):
        return LEAD + round(self.fixture["speech_end_s"] * RATE)

    def ms(self, stamp):
        return round((stamp - self.origin - self.acoustic_sample / RATE) * 1000, 3)


class PacedCapture:
    def __init__(self):
        self.trials = asyncio.Queue()

    async def frames(self):
        epoch = 0
        while (trial := await self.trials.get()) is not None:
            epoch += 1
            audio = np.pad(trial.samples, (LEAD, TAIL))
            audio = np.pad(audio, (0, -len(audio) % PACKET))
            receiver_origin = trial.origin + trial.delay_ms / 1000
            for offset in range(0, len(audio), PACKET):
                end = offset + PACKET
                deadline = receiver_origin + end / RATE
                await asyncio.sleep(max(0, deadline - time.monotonic()))
                now = time.monotonic()
                trial.max_lateness_ms = max(trial.max_lateness_ms, (now - deadline) * 1000)
                for label, boundary in (
                    ("first_frame", PACKET),
                    ("acoustic_end_frame", trial.acoustic_sample),
                    ("wav_end_frame", LEAD + len(trial.samples)),
                    ("last_feed_frame", len(audio)),
                ):
                    if offset < boundary <= end:
                        trial.ingress[label] = trial.ms(now)
                yield AudioFrameF32(
                    audio[offset:end], RATE,
                    capture=AudioCaptureSpan(
                        epoch, offset // PACKET, RATE, offset, end,
                        receiver_origin + offset / RATE, deadline,
                    ),
                )
            trial.ready.set()

    async def close(self):
        self.trials.put_nowait(None)


async def collect(queue, channel, relay, current):
    while True:
        event = await queue.get()
        now = time.monotonic()
        trial = current[0]
        if trial is None or event.channel != channel:
            continue
        authority = event.delivery_authority
        if authority is not None and not authority.is_current():
            continue
        if channel == "self":
            if event.type != UIEventType.SELF_TURN_UPDATED:
                continue
            snapshot = event.payload
            if snapshot.status in {"cancelled", "expired"}:
                continue
            text = snapshot.source_text
            event_id = str(snapshot.utterance_id)
            final = snapshot.source_closed
        else:
            if event.type not in {UIEventType.TRANSCRIPT_FINAL, UIEventType.TRANSCRIPT_PARTIAL}:
                continue
            text = event.payload.text
            event_id = str(event.utterance_id)
            final = event.type == UIEventType.TRANSCRIPT_FINAL
        kind = "final" if final else "draft"
        row = {
            "at_ms": trial.ms(now), "id": event_id, "text": text,
            "type": kind, "peer_revision": event.peer_caption_revision,
        }
        trial.events.append(row)
        if not final:
            continue
        old = trial.seen.get(event_id)
        row["same_id"] = None if old is None else "duplicate" if old == text else "revision"
        trial.seen[event_id] = text
        if channel == "self" and text.strip() and old is None:
            sent = json.dumps({"id": event_id, "text": text}, ensure_ascii=False).encode("utf-8")
            row["send_ms"] = trial.ms(time.monotonic())
            relay.stdin.write(sent + b"\n")
            await relay.stdin.drain()
            got = (await asyncio.wait_for(relay.stdout.readline(), 4)).rstrip(b"\r\n")
            row["receipt_ms"] = trial.ms(time.monotonic())
            if got != sent:
                raise RuntimeError("authenticated receiver did not return the exact original")


def segment_rows(owner, trial, channel):
    ledgers = owner._segment_ledgers if channel == "self" else owner.segment_ledgers
    for ledger in ledgers:
        receipts = {r.identity.segment_id: r for r in ledger.terminal_receipts}
        segments = {s.identity.segment_id: s for s in ledger.snapshots}
        segments.update({key: r.segment for key, r in receipts.items()})
        for key, segment in segments.items():
            if segment.opened_at_monotonic_s < trial.origin:
                continue
            receipt = receipts.get(key)
            yield {
                "id": str(key), "opened_ms": trial.ms(segment.opened_at_monotonic_s),
                "sealed_ms": (trial.ms(segment.sealed_at_monotonic_s)
                              if segment.sealed_at_monotonic_s is not None else None),
                "reason": segment.seal_reason, "content_samples": segment.content_sample_count,
                "context_samples": segment.context_sample_count,
                "failed_source_samples": segment.failed_source_sample_count,
                "endpoint_model": segment.settings.delivery_availability,
                "delivery_pause_s": segment.delivery_pause_s,
                "terminal_ms": trial.ms(receipt.terminal_at_monotonic_s) if receipt else None,
                "outcome": receipt.outcome if receipt else segment.state,
                "failure_reason": receipt.failure_reason if receipt else None,
            }


async def measure_pass(args, fixtures, relay, channel, delay, repeat, position, temp):
    source = PacedCapture()
    clock = SystemClock()
    settings = AppSettingsVNext()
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
    inputs = runtime_pipeline_inputs_from_vnext(settings, peer_translation_enabled=False)
    observed = ObservedFactory(args.worker)

    async def local_ready(*_):
        return True

    def log(*_):
        pass

    def unexpected_admission(effect):
        raise RuntimeError(f"unexpected capture admission effect: {effect}")

    def compose_capture(factory, *params):
        owner = factory(*params)
        owner._source_factory = lambda *_: source
        return owner

    capture = CaptureOwnerFactory(
        canonical_provider=lambda: settings,
        self_admission=create_self_capture_admission_adapter(
            state_provider=lambda _: SelfCaptureAdmissionState(True, True, None, True, "ready", 1),
            validate_gpu_activation=local_ready, effect_sink=unexpected_admission,
        ),
        ensure_peer_local_ready=local_ready, clock=clock, log_basic=log, log_diagnostic=log,
        source_wrapper=lambda value: value, self_state_sink=log, self_diagnostic_sink=log,
        peer_state_sink=log, peer_diagnostic_sink=log, local_asr_diagnostic_sink=log,
    )
    pipeline = await compose_runtime_pipeline(
        inputs=inputs, secrets=InMemorySecretStore(), config_path=temp / "unused.json",
        clock=clock, runtime_logging=None, managed_release=None, managed_delegate_ready=log,
        local_asr_factory=lambda secrets: LocalASRProviderRuntimeFactory(
            provider_factory=SharedSTTProviderFactory(
                secrets=secrets, clock=clock, reset_deadline_s=2.0, gpu_model_path=None,
                asr_process_factory=observed, cpu_model_root=args.app_model_root,
            ),
            provisioning=LocalASRProvisioningOwner(model_root=args.app_model_root), clock=clock,
        ),
        self_capture_factory=lambda *values: compose_capture(capture.compose_self, *values),
        peer_capture_factory=lambda *values: compose_capture(capture.compose_peer, *values),
        vrc_mic_state=None, vrc_mic_audio_gate=None, receiver_active=False, stt_failure_sink=log,
        http_extensions=HttpExtensionRegistry(temp / "unused-extensions"),
    )
    current = [None]
    watcher = asyncio.create_task(collect(pipeline.ui_events, channel, relay, current))
    rows = []
    try:
        if pipeline.llm_runtime.provider is not None:
            raise RuntimeError("expected no external translation provider")
        replace_translation_runtime_enabled(pipeline.translation_runtime_configuration, False)
        start = pipeline.start_callbacks
        await start.start_output(False)
        await start.open_self_ingress()
        await start.open_peer_ingress()
        await start.start_translation_turns()
        await start.start_local_asr()
        capture_config = (
            inputs.self_capture_session if channel == "self"
            else build_peer_capture_session_config_from_vnext(settings)
        )
        owner = pipeline.self_capture if channel == "self" else pipeline.peer_capture
        state = await owner.apply_intent(capture_config, enabled=True)
        if not state.effective_active:
            raise RuntimeError(f"could not start {channel} capture: {state!r}")
        config = pipeline.translation_runtime_configuration.snapshot().value
        emit(kind="pass", round=repeat, position=position, channel=channel, delay_ms=delay,
             provider=state.provider_id, language=capture_config.source_language if channel == "self"
             else state.effective_language.source_language,
             vad_threshold=capture_config.vad_speech_threshold, hangover_ms=capture_config.vad_hangover_ms,
             pre_roll_ms=capture_config.ring_buffer_ms if channel == "self" else capture_config.vad_pre_roll_ms,
             low_latency_mode=config.low_latency_mode if channel == "self" else None,
             merge_gap_ms=config.low_latency_merge_gap_ms if channel == "self" else None)
        for index, (fixture, samples) in enumerate(fixtures):
            trial = Trial(fixture, samples, delay, warmup=index == 0)
            current[0] = trial
            observed.last_native = None
            source.trials.put_nowait(trial)
            await asyncio.wait_for(trial.ready.wait(), 12)
            await asyncio.sleep(0.35)
            if watcher.done():
                watcher.result()
            segments = list(segment_rows(owner, trial, channel))
            finals = [
                event for event in trial.events
                if event["type"] == "final" and event["same_id"] != "duplicate" and event["text"].strip()
            ]
            row = dict(
                kind="trial", round=repeat, channel=channel, delay_ms=delay, warmup=trial.warmup,
                fixture=fixture["id"], acoustic_end_sample=trial.acoustic_sample - LEAD,
                wav_sample_count=len(samples), ingress_ms=trial.ingress,
                max_frame_lateness_ms=round(trial.max_lateness_ms, 3), segments=segments,
                events=trial.events, native=observed.last_native,
                smart_turn_inferences=(owner._smart_turn_owner.snapshot.inference_count
                                       if channel == "peer" else None),
                final_count=len(finals),
            )
            emit(**row)
            rows.append((fixture, finals))
            if trial.warmup and (not finals or observed.activation is None or observed.last_native is None):
                raise RuntimeError(f"{channel} warm-up did not reach the real native and source finals")
        emit(kind="activation", round=repeat, channel=channel, delay_ms=delay,
             native=observed.activation)
        return rows[1:]
    finally:
        watcher.cancel()
        try:
            with suppress(asyncio.CancelledError):
                await watcher
        finally:
            await pipeline.resource_owner.close()


def comparable(text):
    return re.findall(r"\w+(?:'\w+)?", text.casefold())


def paired(round_number, passes):
    for index, (fixture, self_finals) in enumerate(passes[("self", 0)]):
        direct = self_finals[0] if len(self_finals) == 1 else {}
        for delay in (0, 300):
            _, peer_finals = passes[("peer", delay)][index]
            peer = peer_finals[0] if len(peer_finals) == 1 else {}
            equivalent = bool(direct and peer and comparable(direct["text"]) == comparable(peer["text"]))
            success = equivalent and "receipt_ms" in direct
            emit(kind="paired", round=round_number, fixture=fixture["id"], delay_ms=delay,
                 self_final_count=len(self_finals), peer_final_count=len(peer_finals),
                 text_equivalent=equivalent,
                 direct_reference_equal=bool(direct and comparable(direct["text"]) == comparable(fixture["reference"])),
                 peer_reference_equal=bool(peer and comparable(peer["text"]) == comparable(fixture["reference"])),
                 self_commit_ms=direct.get("at_ms"), direct_receipt_ms=direct.get("receipt_ms"),
                 relay_ipc_ms=(round(direct["receipt_ms"] - direct["send_ms"], 3) if "receipt_ms" in direct else None),
                 peer_final_ms=peer.get("at_ms"),
                 direct_advantage_ms=round(peer["at_ms"] - direct["receipt_ms"], 3) if success else None)


async def main(args):
    from tempfile import TemporaryDirectory

    manifest = BENCHMARK / "inputs/en.jsonl"
    by_id = {row["id"]: row for line in manifest.read_text(encoding="utf-8").splitlines()
             if (row := json.loads(line))["variant"] == "clean"}
    fixtures = []
    for fixture_id in FIXTURE_IDS:
        row = by_id[fixture_id]
        pcm = read_pcm(args.data_root / row["path"], row["sha256"])
        fixtures.append((row, np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768))
    model = model_config(json.loads((BENCHMARK / "models.json").read_text(encoding="utf-8"))["models"]["granite"])
    emit(kind="setup", host=identity(ROOT, args.worker), model=model,
         assets=verify_models(model, args), fixtures=[{k: row[k] for k in (
             "id", "reference", "sha256", "source_revision", "speech_end_s", "speech_end_method", "license"
         )} for row, _ in fixtures],
         silero_sha256=sha256(bundled_silero_vad_onnx_path()),
         smart_turn_sha256=sha256(bundled_smart_turn_onnx_path()),
         rate=RATE, packet_samples=PACKET, lead_samples=LEAD, tail_samples_min=TAIL,
         boundary="Trial timestamps are mono ms relative to the scheduled source energy-end sample; "
         "receiver drops no packets and shifts every frame deadline by its delay; feed end includes silence. "
         "At-ms is the production transcript event queue consumer; send/receipt include Python/Node IPC.")
    with TemporaryDirectory(prefix="p2p-source-latency-") as directory:
        async with source_relay(args.deps_prefix) as relay:
            for n in range(args.rounds):
                order = CONDITIONS[n % len(CONDITIONS):] + CONDITIONS[:n % len(CONDITIONS)]
                passes = {}
                for i, condition in enumerate(order, 1):
                    passes[condition] = await measure_pass(
                        args, fixtures, relay, *condition, n + 1, i, Path(directory)
                    )
                paired(n + 1, passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paced production Self/Peer local ASR and P2P source receipt")
    parser.add_argument("--deps-prefix", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--app-model-root", type=Path, required=True)
    parser.add_argument("--worker", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 3), default=3)
    asyncio.run(main(parser.parse_args()))
