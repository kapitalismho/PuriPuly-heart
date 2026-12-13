from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import puripuly_heart.app.wiring.wiring_local_asr_provider_runtime as runtime_wiring
from puripuly_heart.app.adapters.self_capture.self_capture_provider import (
    SelfCaptureProviderAdapter,
)
from puripuly_heart.app.services.application_shutdown import (
    ApplicationShutdownCoordinator,
    application_shutdown_callback,
)
from puripuly_heart.app.wiring.wiring_audio_test import AudioTestCaptureControl
from puripuly_heart.app.wiring.wiring_stt_factory import create_stt_backend_from_resolved_config
from puripuly_heart.core.audio.format import (
    AudioCaptureDiscontinuity,
    AudioCaptureSpan,
    AudioFrameF32,
    float32_to_pcm16le_bytes,
)
from puripuly_heart.core.audio.gate import VrcMicAudioGate
from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.audio.source import AudioSourceOpenFailure
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    ProviderRuntimeGpuRecoveryRequest,
    ProviderRuntimeRecoveryChannel,
)
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.runtime.audio_vad_loop import run_audio_vad_loop
from puripuly_heart.core.runtime.gpu_asr import SharedGpuASRRuntime
from puripuly_heart.core.runtime.local_asr_provider_runtime import LocalASRProviderRuntimeOwner
from puripuly_heart.core.self_capture import SelfCaptureFailureReason, SelfCaptureSessionConfig
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.stt.backend import STTProviderTurnTerminal, STTProviderTurnUpdate
from puripuly_heart.core.stt.rolling import RollingMemberBinding
from puripuly_heart.core.stt.scoped_engine import STTRecognitionWatchdogs
from puripuly_heart.core.vad.gating import VadGating
from puripuly_heart.core.voice_input.authority import InputSession
from puripuly_heart.core.voice_input.capture import VoiceCommandCapture
from puripuly_heart.core.voice_input.microphone import SharedMicrophone
from puripuly_heart.core.voice_input.recognition import CommandRecording, recognize_command
from puripuly_heart.providers.stt import gemini_transcribe as gemini_module
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend
from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend
from puripuly_heart.providers.stt.qwen_audio import QwenAudioStreamingSTTBackend
from tests.app.test_canonical_settings_persistence import _provider_settings_owner
from tests.app.test_recognition_probe import ControlledLocalBackend, ProbeRuntime, request
from tests.app.test_wiring_local_asr_provider_runtime import (
    _gpu_build_request,
    _production_gpu_owner,
    _recognize_gpu_speech,
    _retention_settings,
)
from tests.core.runtime.test_gpu_asr import FakeASRWorkerClient, FakeASRWorkerFactory
from tests.core.runtime.test_local_asr_provider_runtime import FakeProvisioningPort
from tests.core.runtime.test_self_capture_session import build_owner
from tests.core.test_stt_scoped_engine import ControlledScopedSession, segment_events
from tests.helpers.vad import SequenceVadEngine
from tests.providers.test_gemini_transcribe_backend import _final as gemini_final
from tests.providers.test_gemini_transcribe_lifecycle import (
    _FakeLiveSession,
    _RecordingFactory,
    _stub_resources,
)
from tests.providers.test_local_cpu_backends import _scoped_request
from tests.providers.test_qwen_audio import ScriptedSocket, SocketFactory, control, native


async def until(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.001)


class Device:
    def __init__(self):
        self.input = asyncio.Queue()
        self.closed = asyncio.Event()

    async def frames(self):
        while True:
            frame, consumed = await self.input.get()
            yield frame
            consumed.set()

    async def close(self):
        self.closed.set()

    def put(self, value, count=128, *, old=False, interrupted=False):
        now = time.monotonic() - int(old)
        samples = np.full(count, value, dtype=np.float32)
        span = AudioCaptureSpan(0, 0, 16000, 0, count, now, now)
        consumed = asyncio.Event()
        loss = AudioCaptureDiscontinuity("unknown_loss", now) if interrupted else None
        self.input.put_nowait(
            (AudioFrameF32(samples, 16000, capture=span, discontinuity_before=loss), consumed)
        )
        return consumed


class StreamSession:
    def __init__(self, *, fail=False):
        self.writes = []
        self.events = asyncio.Queue()
        self.fail = fail
        self.closed = asyncio.Event()
        self.sealed = asyncio.Event()

    async def begin_turn(self, req):
        self.request = req

    async def send_turn_audio(self, identity, pcm, **options):
        self.writes.append(pcm)
        self.events.put_nowait(
            STTProviderTurnUpdate(
                identity, len(self.writes), "stable", "append", "plausible prefix"
            )
        )
        if self.fail and len(self.writes) == 2:
            raise OSError("lost final write")

    async def seal_turn(self, identity, **options):
        self.sealed.set()

    def finish(self, text):
        self.events.put_nowait(
            STTProviderTurnTerminal(
                self.request.identity, "final", text, text_authority="authoritative"
            )
        )

    async def turn_events(self):
        while True:
            yield await self.events.get()

    async def stop(self):
        await self.close()

    async def close(self):
        self.closed.set()

    async def abort_turn(self, identity, *, reason):
        await self.close()


class Rig:
    def __init__(
        self,
        tmp_path,
        monkeypatch,
        *,
        local=False,
        fail=False,
        hold_decode=False,
        provider=None,
        backend_factory=None,
    ):
        self.opening = threading.Event()
        self.opening.set()
        self.open_failed = False
        self.devices = []
        self.sessions = []
        self.prepare = asyncio.Event()
        self.preparing = asyncio.Event()
        self.outcomes = []
        self.turn = 0
        self.local = local
        main_thread = threading.get_ident()

        def open_device(config):
            assert threading.get_ident() != main_thread
            assert self.opening.wait(3)
            if self.open_failed:
                raise OSError("no microphone")
            device = Device()
            self.devices.append(device)
            return device

        class Backend:
            async def open_session(_self, **options):
                self.preparing.set()
                await self.prepare.wait()
                session = StreamSession(fail=fail)
                self.sessions.append(session)
                return session

        self.providers = ProbeRuntime(
            tmp_path,
            monkeypatch,
            backend_factory
            or (
                lambda cfg: (
                    ControlledLocalBackend(tmp_path, cfg.channel, hold=hold_decode)
                    if local
                    else Backend()
                )
            ),
        )
        if not local:
            self.providers.requests["self"] = request("self", provider=provider or "deepgram")
        self.req = self.providers.requests["self"]
        self.config = SelfCaptureSessionConfig(
            self.req.provider_id, self.req.provider_signature, self.req.runtime_signature, (), 16000
        )
        self.mic = SharedMicrophone(open_device)
        self.capture = VoiceCommandCapture(
            self.mic,
            lambda: self.config,
            lambda config, warm: self.req,
            lambda: self.providers.runtime,
            lambda *args, **kwargs: self.native.acknowledge_capture(*args, **kwargs),
            self.outcomes.append,
        )
        self.native = InputSession(
            "session", "left", self.capture, on_retired=self.capture.session_ended
        )
        self.origin = time.perf_counter_ns() // 1_000_000
        self.send("started", epoch=0, clock_ms=self.origin)
        self.send("rearmed")

    def send(self, kind, *, epoch=1, **extra):
        now = time.perf_counter_ns() // 1_000_000
        if kind == "candidate":
            self.turn += 1
        self.native.accept(
            json.dumps(
                dict(
                    v=1,
                    session="session",
                    seq=self.native.seq + 1,
                    ms=now - self.origin if kind != "started" else 0,
                    kind=kind,
                    epoch=epoch,
                    turn=self.turn,
                    **extra,
                )
            ).encode()
            + b"\n"
        )

    def kinds(self):
        return [event.kind for event in self.outcomes]

    async def close(self):
        self.opening.set()
        self.prepare.set()
        for backend in self.providers.backends:
            if hasattr(backend, "release"):
                backend.release.set()
        self.native.retire("disabled")
        await self.capture.close()
        await self.providers.close()


@pytest.mark.parametrize("fail", [False, True])
async def test_cold_ready_is_mic_plus_buffer_and_streaming_never_replays_a_failed_prefix(
    tmp_path, monkeypatch, fail
):
    rig = Rig(tmp_path, monkeypatch, fail=fail)
    rig.opening.clear()
    try:
        rig.send("candidate")
        rig.send("admitted")
        await asyncio.wait_for(rig.preparing.wait(), 1)
        assert rig.kinds() == []
        rig.opening.set()
        await until(lambda: rig.kinds() == ["capture_ready"])
        device = rig.devices[0]
        await asyncio.wait_for(device.put(0.75, old=True).wait(), 1)
        await asyncio.wait_for(device.put(0.25).wait(), 1)
        assert not rig.sessions
        rig.prepare.set()
        await until(lambda: rig.sessions and rig.sessions[0].writes)
        session = rig.sessions[0]
        assert session.request.settings.source_language == rig.req.config.source_language
        await asyncio.wait_for(device.put(0.5).wait(), 1)
        await until(lambda: len(session.writes) == 2)
        assert session.writes == [
            float32_to_pcm16le_bytes(np.full(128, v, np.float32)) for v in (0.25, 0.5)
        ]
        if fail:
            await until(lambda: "failed" in rig.kinds())
        rig.send("released")
        await asyncio.wait_for(device.closed.wait(), 1)
        if not fail:
            await asyncio.wait_for(session.sealed.wait(), 1)
            assert rig.kinds() == ["capture_ready", "capture_ended"]
            session.finish("distinct command")
            await until(lambda: "transcript_ready" in rig.kinds())
            assert rig.outcomes[-1].text == "distinct command"
            assert "distinct command" not in json.dumps(rig.capture.last_command)
        else:
            session.finish("late prefix")
            assert rig.kinds() == ["capture_ready", "failed"]
        assert len(rig.devices) == len(rig.sessions) == 1
        assert not rig.providers.normal_events
    finally:
        await rig.close()


@pytest.mark.parametrize(
    "end", ["brush", "outside", "cap", "interrupted", "lost", "epoch_neutral", "epoch_eof"]
)
async def test_warm_intake_discards_held_tail_and_restores_current_gate(tmp_path, monkeypatch, end):
    rig = Rig(tmp_path, monkeypatch)
    source = await rig.mic(rig.config)
    signal = asyncio.Queue()
    gate = VrcMicAudioGate(SimpleNamespace(muted=True), enabled=False, receiver_active=True)
    vad = SimpleNamespace(
        chunk_samples=128,
        process_chunk=lambda chunk: signal.put_nowait(chunk) or (),
        reset=lambda: signal.put_nowait("boundary"),
    )
    ordinary = asyncio.create_task(
        run_audio_vad_loop(
            source=source,
            vad=vad,
            sink=object(),
            target_sample_rate_hz=16000,
            audio_gate=gate,
        )
    )
    device = rig.devices[0]
    try:
        device.put(0.1, count=192)
        assert np.allclose(await asyncio.wait_for(signal.get(), 1), 0.1)
        rig.send("candidate")
        if end != "brush":
            rig.send("admitted")
            assert rig.kinds() == ["capture_ready"]
            await asyncio.wait_for(rig.preparing.wait(), 1)
        await asyncio.wait_for(device.put(0.2).wait(), 1)
        if end == "lost":
            rig.native.retire("pipe_eof")
        elif end.startswith("epoch_"):
            rig.send("cancelled", reason="tracking")
            rig.turn = 0
            rig.send("lost", reason="tracking")
            rig.send("waiting", epoch=0, reason="neutral")
            await asyncio.wait_for(device.put(0.6).wait(), 1)
            assert signal.empty()
            if end == "epoch_neutral":
                rig.send("rearmed", epoch=2)
            else:
                rig.native.retire("pipe_eof")
        elif end == "interrupted":
            await asyncio.wait_for(device.put(0.4, interrupted=True).wait(), 1)
            assert rig.outcomes[-1].reason == "microphone_interrupted"
            rig.send("released")
            await asyncio.wait_for(device.put(0.6).wait(), 1)
            assert signal.empty()
            rig.send("rearmed")
        else:
            if end == "cap":
                await asyncio.wait_for(device.put(0.3, count=96000).wait(), 1)
                assert rig.outcomes[-1].reason == "limit"
                rig.send("cancelled", reason="limit")
            else:
                rig.send("cancelled", reason=end)
            await asyncio.wait_for(device.put(0.6).wait(), 1)
            assert signal.empty()
            rig.send("rearmed")
        gate.set_enabled(True)
        device.put(0.7, old=True)
        device.put(0.8)
        assert await asyncio.wait_for(signal.get(), 1) == "boundary"
        assert np.all(await asyncio.wait_for(signal.get(), 1) == 0)
        gate.set_enabled(False)
        device.put(0.9)
        assert np.allclose(await asyncio.wait_for(signal.get(), 1), 0.9)
        terminal = "failed" if end == "interrupted" else "cancelled"
        assert terminal in rig.kinds() and "transcript_ready" not in rig.kinds()
        if end == "brush":
            assert not rig.providers.construction and "capture_ready" not in rig.kinds()
        assert len(rig.devices) == 1
    finally:
        ordinary.cancel()
        await asyncio.gather(ordinary, return_exceptions=True)
        await source.close()
        await rig.close()


async def test_real_local_session_decodes_once_without_closing_conversation_and_then_accepts_ordinary_turn(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path, monkeypatch, local=True)
    engine = await rig.providers.attach("self")
    ordinary = await engine.session_factory(engine.probe_settings, "local-epoch")
    source = await rig.mic(rig.config)
    try:
        rig.send("candidate")
        rig.send("admitted")
        device = rig.devices[0]
        await asyncio.wait_for(device.put(0.25).wait(), 1)
        await source.close()
        assert not device.closed.is_set()
        await asyncio.wait_for(device.put(0.5).wait(), 1)
        backend = rig.providers.backends[0]
        assert not backend.decoded and rig.kinds() == ["capture_ready"]
        rig.send("released")
        await asyncio.wait_for(device.closed.wait(), 1)
        rig.send("rearmed")
        await until(lambda: "transcript_ready" in rig.kinds())
        assert len(backend.decoded) == 1 and np.array_equal(
            backend.decoded[0], np.repeat([0.25, 0.5], 128)
        )
        assert not rig.providers.normal_events and rig.outcomes[-1].text == backend.text
        req = _scoped_request(channel="self")
        await ordinary.begin_turn(req)
        await ordinary.send_turn_audio(
            req.identity,
            b"\x00\x40" * 320,
            payload_sequence=1,
            source_ranges=(),
            context_only=False,
        )
        await ordinary.seal_turn(
            req.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=200,
        )
        result = await asyncio.wait_for(anext(ordinary.turn_events()), 1)
        assert result.identity == req.identity and result.text == backend.text
        assert backend.loads == 1 and backend.decoded[-1].size == 320
    finally:
        await source.close()
        await ordinary.close()
        await rig.close()


async def test_superseding_active_local_inference_only_publishes_latest_queued_command(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path, monkeypatch, local=True, hold_decode=True)
    engine = await rig.providers.attach("self")
    backend = rig.providers.backends[0]
    try:
        for turn in range(1, 5):
            rig.send("candidate")
            rig.send("admitted")
            await until(lambda: rig.native.ready)
            await asyncio.wait_for(rig.devices[-1].put(turn / 8).wait(), 1)
            rig.send("released")
            await asyncio.wait_for(rig.devices[-1].closed.wait(), 1)
            rig.send("rearmed")
            if turn == 1:
                await until(backend.entered.is_set)
        assert engine is rig.providers.runtime.current_provider("self")
        assert len(backend.decoded) == 1 and np.allclose(backend.decoded[0], 0.125)
        backend.release.set()
        await until(lambda: "transcript_ready" in rig.kinds())
        assert [event.identity.turn for event in rig.outcomes if event.text] == [4]
        assert len(backend.decoded) == 2 and np.allclose(backend.decoded[-1], 0.5)
        assert not rig.providers.normal_events
    finally:
        await rig.close()


@pytest.mark.parametrize("phase", ["microphone", "startup", "write", "finalize", "result"])
async def test_phase_failure_retires_authority_not_ordinary_capture(tmp_path, monkeypatch, phase):
    rig = Rig(tmp_path, monkeypatch)
    try:
        await rig.providers.attach("self")
        short = 0.03
        monkeypatch.setattr(
            runtime_wiring,
            "_recognition_watchdogs",
            lambda _config, **_options: STTRecognitionWatchdogs(
                readiness_timeout_s=short,
                write_timeout_s=short,
                final_timeout_s=short,
                drain_timeout_s=short,
            ),
        )
        rig.open_failed = phase == "microphone"
        if phase != "startup":
            rig.prepare.set()
        if phase in {"write", "finalize"}:

            async def stalled(*args, **kwargs):
                await asyncio.Event().wait()

            monkeypatch.setattr(
                StreamSession, "send_turn_audio" if phase == "write" else "seal_turn", stalled
            )
        rig.send("candidate")
        rig.send("admitted")
        if phase not in {"microphone", "startup"}:
            await until(lambda: rig.native.ready)
            await asyncio.wait_for(rig.devices[0].put(0.5).wait(), 1)
            rig.send("released")
        await until(lambda: "failed" in rig.kinds())
        assert rig.outcomes[-1].reason == (
            "microphone_failed" if phase == "microphone" else phase + "_timeout"
        )
        assert "transcript_ready" not in rig.kinds() and not rig.providers.normal_events
        if rig.devices:
            await asyncio.wait_for(rig.devices[0].closed.wait(), 1)
    finally:
        await rig.close()


async def test_late_startup_that_returns_after_cancellation_releases_slot_for_next_turn(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path, monkeypatch)
    await rig.providers.attach("self")
    backend_type = type(rig.providers.backends[0])
    original = backend_type.open_session
    late = StreamSession()
    opening = asyncio.Event()

    async def delayed(self, **options):
        opening.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return late

    monkeypatch.setattr(backend_type, "open_session", delayed)
    try:
        rig.send("candidate")
        rig.send("admitted")
        await asyncio.wait_for(opening.wait(), 1)
        rig.send("cancelled", reason="outside")
        rig.send("rearmed")
        monkeypatch.setattr(backend_type, "open_session", original)
        rig.prepare.set()
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready)
        await asyncio.wait_for(rig.devices[-1].put(0.5).wait(), 1)
        rig.send("released")
        await until(lambda: rig.sessions and rig.sessions[-1].sealed.is_set())
        assert late.closed.is_set() and not hasattr(late, "request")
        rig.sessions[-1].finish("fresh command")
        await until(lambda: "transcript_ready" in rig.kinds())
        assert [(event.identity.turn, event.text) for event in rig.outcomes if event.text] == [
            (2, "fresh command")
        ]
    finally:
        await rig.close()


@pytest.mark.parametrize("ordinary_first", [False, True])
async def test_cold_sealed_decode_shares_backend_without_blocking_talk_or_reactivation(
    tmp_path, monkeypatch, ordinary_first
):
    rig = Rig(tmp_path, monkeypatch, local=True, hold_decode=True)
    runtime = rig.providers.runtime
    source = ordinary = None
    try:
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        rig.send("released")
        await asyncio.wait_for(rig.devices[0].closed.wait(), 1)
        await until(lambda: rig.providers.backends and rig.providers.backends[0].entered.is_set())
        backend = rig.providers.backends[0]
        if ordinary_first:
            incompatible = replace(
                rig.req,
                runtime_signature=("ja",),
                config=replace(rig.req.config, source_language="ja", drain_timeout_s=0.03),
            )
            refused = await asyncio.wait_for(runtime.replace_provider(incompatible, start=True), 1)
            assert refused.status == "failed" and refused.failure_stage == "provider_reclaim"
            assert runtime.current_provider("self") is None and len(rig.providers.backends) == 1

        async def enable():
            result = await asyncio.wait_for(
                runtime.replace_provider(replace(rig.req, warmup=True), start=True), 1
            )
            assert result.status == "applied"
            return await rig.mic(rig.config)

        source = await enable()
        if ordinary_first:
            await source.close()
            await asyncio.wait_for(runtime.release_channel("self", mode="abort"), 1)
            assert runtime.current_provider("self") is None and backend.closes == 0
            source = await enable()
        rig.devices[-1].put(0.75)
        frame = await asyncio.wait_for(anext(source.frames()), 1)
        engine = runtime.current_provider("self")
        ordinary = await engine.session_factory(engine.probe_settings, "local-epoch")
        req = _scoped_request(channel="self")
        await ordinary.begin_turn(req)
        await ordinary.send_turn_audio_f32(req.identity, frame.samples, payload_sequence=1)
        await ordinary.seal_turn(
            req.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=0,
        )
        assert np.allclose(frame.samples, 0.75) and rig.kinds() == [
            "capture_ready",
            "capture_ended",
        ]
        assert backend.loads == 1 and backend.closes == 0 and len(rig.providers.backends) == 1
        backend.release.set()
        await until(lambda: "transcript_ready" in rig.kinds())
        event = await asyncio.wait_for(anext(ordinary.turn_events()), 1)
        assert event.identity == req.identity and event.text == backend.text
        assert len(backend.decoded) == 2 and np.allclose(backend.decoded[1], 0.75)
        await ordinary.close()
        await runtime.release_channel("self", mode="abort")
        assert backend.closes == 1
    finally:
        for backend in rig.providers.backends:
            backend.release.set()
        if ordinary is not None:
            await ordinary.close()
        if source is not None:
            await source.close()
        await rig.close()


async def test_qwen_run_task_starts_while_command_mic_is_opening(tmp_path, monkeypatch):
    socket = ScriptedSocket(ready=False, finish=True)
    rig = Rig(
        tmp_path,
        monkeypatch,
        provider="qwen_audio",
        backend_factory=lambda cfg: QwenAudioStreamingSTTBackend(
            api_key="offline", channel=cfg.channel, websocket_factory=SocketFactory([socket])
        ),
    )
    rig.opening.clear()
    try:
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: socket.task_ids)
        task = socket.task_ids[0]
        assert not rig.native.ready and not rig.devices
        assert [json.loads(message)["header"]["action"] for message in socket.sent] == ["run-task"]
        rig.opening.set()
        await until(lambda: rig.native.ready)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        assert not any(isinstance(message, bytes) for message in socket.sent)
        await socket.push(control(task, "task-started"))
        await until(lambda: any(isinstance(message, bytes) for message in socket.sent))
        await socket.push(native(task, text="fresh command"))
        rig.send("released")
        await until(lambda: "transcript_ready" in rig.kinds())
        assert rig.outcomes[-1].text == "fresh command" and not rig.providers.normal_events
    finally:
        await rig.close()


@pytest.mark.parametrize(
    ("channel", "ordinary_provider", "command_provider", "change_device"),
    [
        ("self", "local_cohere_gpu", "local_cohere_gpu", True),
        ("peer", "local_cohere_gpu", "local_cohere_gpu", True),
        ("peer", "local_qwen_gpu", "local_cohere_gpu", False),
    ],
)
async def test_gpu_command_refuses_mismatched_attachment_then_decodes_without_evicting_ordinary(
    tmp_path, channel, ordinary_provider, command_provider, change_device
):
    client = FakeASRWorkerClient()
    runtime, workers, self_events, peer_events = _production_gpu_owner(tmp_path, client)
    active = channel == "peer"
    ordinary = _gpu_build_request(channel, provider=ordinary_provider, warmup=active)
    command = _gpu_build_request("self", provider=command_provider, warmup=False)
    if change_device:
        command = replace(command, gpu_device_id="auto")

    async def recognize(req):
        recording = CommandRecording(16_000)
        recording.capture(AudioFrameF32(np.ones(1600, dtype=np.float32), 16_000))
        recording.seal()
        return await asyncio.wait_for(
            recognize_command(runtime, req, recording, lambda *_: None, pytest.fail), 1
        )

    try:
        await runtime.start()
        attached = await runtime.replace_provider(ordinary, start=active)
        assert attached.status == "applied"
        engine = runtime.current_provider(channel)
        before = runtime.snapshot.gpu
        with pytest.raises(RuntimeError, match="configured recognition provider unavailable"):
            await recognize(command)
        assert runtime.snapshot.gpu == before
        assert workers.modes == (["discovery", "persistent"] if active else ["discovery"])
        assert not client.transcribe_calls

        compatible = _gpu_build_request("self", provider=ordinary_provider, warmup=False)
        assert await recognize(compatible) == "self-1"
        assert runtime.current_provider(channel) is engine
        if not active:
            await runtime.start_channel(channel)
        terminal = await _recognize_gpu_speech(
            runtime,
            channel,
            peer_events if active else self_events,
            settings=_retention_settings(ordinary_provider),
        )
        assert (terminal.outcome, terminal.text) == ("final", f"{channel}-2")
        assert runtime.snapshot.gpu.active_channels == {channel}
        assert runtime.snapshot.gpu.configured_model_id == ordinary.model_id
        assert client.activate_calls == [(tmp_path / "model.gguf", ordinary.gpu_device_id)]
        assert not client.cancel_calls and not client.is_closed
    finally:
        await runtime.close()


async def test_gpu_supersession_with_busy_dispatcher_withdraws_pending_without_displacing_ordinary(
    tmp_path, monkeypatch
):
    gate = asyncio.Event()
    client = FakeASRWorkerClient(transcribe_gate=gate)
    gpu = SharedGpuASRRuntime(process_factory=FakeASRWorkerFactory([client]))
    rig = Rig(
        tmp_path,
        monkeypatch,
        provider="local_qwen_gpu",
        backend_factory=lambda cfg: LocalGpuSTTBackend(
            gpu, cfg.channel, tmp_path / "model.gguf", "model", "vk:0"
        ),
    )
    rig.providers.factory.gpu_model_path = tmp_path / "model.gguf"
    engine = await rig.providers.attach("self")
    ordinary = await engine.session_factory(engine.probe_settings, "local-epoch")

    async def submit_ordinary(order):
        req = _scoped_request(order, channel="self")
        await ordinary.begin_turn(req)
        await ordinary.send_turn_audio(
            req.identity, b"\0\1" * 64, payload_sequence=1, source_ranges=(), context_only=False
        )
        await ordinary.seal_turn(
            req.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=0,
        )
        return req

    try:
        first = await submit_ordinary(1)
        await asyncio.wait_for(client.started.wait(), 2)
        for _ in range(10):
            rig.send("candidate")
            rig.send("admitted")
            await until(lambda: rig.native.ready and gpu.pending_count == 0)
            await asyncio.wait_for(rig.devices[-1].put(0.25).wait(), 1)
            rig.send("released")
            rig.send("rearmed")
            await until(lambda: gpu.pending_count == 1)
        gate.set()
        event = await asyncio.wait_for(anext(ordinary.turn_events()), 2)
        assert event.identity == first.identity and event.text == "self-1"
        await until(lambda: "transcript_ready" in rig.kinds())
        assert [(o.identity.turn, o.text) for o in rig.outcomes if o.text] == [(10, "self-2")]
        fresh = await submit_ordinary(2)
        event = await asyncio.wait_for(anext(ordinary.turn_events()), 2)
        assert event.identity == fresh.identity and event.text == "self-3"
        assert (
            gpu.pending_count == 0 and len(client.activate_calls) == 1 and not client.cancel_calls
        )
    finally:
        gate.set()
        await ordinary.close()
        await rig.close()
        await gpu.close()


async def test_failed_temporary_device_close_wakes_talk_and_blocks_exclusive_diagnostics(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path, monkeypatch)
    rig.send("candidate")
    rig.send("admitted")
    await until(lambda: rig.native.ready)
    device = rig.devices[0]
    closing, fail, retry = asyncio.Event(), asyncio.Event(), asyncio.Event()
    close = device.close

    async def blocked_close():
        closing.set()
        await fail.wait()
        if not retry.is_set():
            raise OSError("device close failed")
        await close()

    device.close = blocked_close
    exclusive = AudioTestCaptureControl(
        lambda: None,
        lambda: False,
        lambda _: asyncio.sleep(0),
        lambda: None,
        lambda: None,
        lambda _: asyncio.sleep(0),
        lambda: rig.mic.temporary_usage,
        rig.mic.interrupt_temporary_usage,
    )
    source = None
    try:
        rig.send("cancelled", reason="outside")
        await asyncio.wait_for(closing.wait(), 1)
        opening = asyncio.create_task(rig.mic(rig.config))
        await until(lambda: rig.mic.conversation is not None)
        fail.set()
        with pytest.raises(AudioSourceOpenFailure):
            await asyncio.wait_for(opening, 1)
        assert exclusive.state("self").source_open
        with pytest.raises(OSError):
            await exclusive.set_enabled("self", False)
        assert exclusive.state("self").busy and len(rig.devices) == 1
        retry.set()
        await exclusive.set_enabled("self", False)
        assert device.closed.is_set() and not exclusive.state("self").busy
        rig.send("rearmed")
        source = await rig.mic(rig.config)
        rig.devices[-1].put(0.5)
        assert np.allclose((await asyncio.wait_for(anext(source.frames()), 1)).samples, 0.5)
    finally:
        fail.set()
        retry.set()
        if source is not None:
            await source.close()
        await rig.close()


async def test_shutdown_reports_unsettled_command_advances_phases_and_retries_cleanup(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path, monkeypatch)
    rig.prepare.set()
    entered, release, later = asyncio.Event(), asyncio.Event(), asyncio.Event()
    try:
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        rig.send("released")
        await until(lambda: rig.sessions and rig.sessions[0].sealed.is_set())
        session = rig.sessions[0]

        async def close():
            entered.set()
            await release.wait()
            session.closed.set()

        session.close = close
        session.finish("never publish")
        await asyncio.wait_for(entered.wait(), 1)
        host = ApplicationShutdownCoordinator(
            [
                application_shutdown_callback(
                    phase=phase,
                    owner_name=owner,
                    callback_name="close",
                    callback=callback,
                    timeout_seconds=None,
                )
                for phase, owner, callback in (
                    ("stop_external_producers", "capture", rig.capture.close),
                    (
                        "close_providers_and_output_adapters",
                        "providers",
                        rig.providers.runtime.close,
                    ),
                    ("emit_final_shutdown_diagnostics", "next owner", later.set),
                )
            ]
        )
        with pytest.raises(ExceptionGroup):
            await asyncio.wait_for(host.shutdown(), 4)
        assert host.snapshot.terminal and later.is_set()
        assert [(f.owner_name, f.timed_out) for f in host.snapshot.failures] == [
            ("capture", True),
            ("providers", True),
        ]
        assert not session.closed.is_set() and not any(o.text for o in rig.outcomes)
        release.set()
        await asyncio.wait_for(rig.capture.close(), 1)
        await asyncio.wait_for(rig.providers.runtime.close(), 1)
        assert session.closed.is_set() and not any(o.text for o in rig.outcomes)
    finally:
        release.set()
        await rig.close()


async def ordinary_speech(engine):
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=engine.probe_settings)
    for event in segment_events(ledger, start_sample=20, now=time.monotonic()):
        await engine.handle_owned_vad_event(event)


@pytest.mark.parametrize("local", [False, True])
async def test_warm_mic_command_completes_while_ordinary_connection_still_opening(
    tmp_path, monkeypatch, local
):
    rig = Rig(tmp_path, monkeypatch, local=local)
    engine = await rig.providers.attach("self")
    source = await rig.mic(rig.config)
    opening, resume = asyncio.Event(), asyncio.Event()
    events = []
    engine.event_sink = events.append
    original = engine.session_factory
    ordinary = ControlledScopedSession()
    ordinary.terminal_on_seal = ("final", "ordinary after handshake")

    async def slow_open(settings, epoch):
        opening.set()
        await resume.wait()
        return await original(settings, epoch) if local else ordinary

    engine.session_factory = slow_open
    work = asyncio.create_task(ordinary_speech(engine))
    try:
        await asyncio.wait_for(opening.wait(), 1)
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        assert len(rig.devices) == 1 and not work.done()
        rig.prepare.set()
        rig.send("released")
        if not local:
            await until(lambda: rig.sessions and rig.sessions[0].sealed.is_set())
            assert rig.sessions[0].writes == [
                float32_to_pcm16le_bytes(np.full(128, 0.25, np.float32))
            ]
            rig.sessions[0].finish("buffered command")
        await until(lambda: any(outcome.text for outcome in rig.outcomes))
        assert not work.done()
        resume.set()
        await asyncio.wait_for(work, 2)
        await until(lambda: any(isinstance(e, STTProviderTurnTerminal) for e in events))
        assert [e.text for e in events if isinstance(e, STTProviderTurnTerminal)] == [
            "synthetic recognition" if local else "ordinary after handshake"
        ]
        if local:
            assert len(rig.providers.backends) == 1 and rig.providers.backends[0].loads == 1
    finally:
        resume.set()
        await asyncio.gather(work, return_exceptions=True)
        await source.close()
        await rig.close()


def credential_settings(tmp_path, factory):
    settings = _provider_settings_owner(tmp_path / "settings.json", factory.secrets)
    settings.secret_binding = factory.stt_credentials
    return settings


@pytest.mark.parametrize("delete", [False, True])
async def test_ordinary_cloud_speech_reads_current_secret_despite_withheld_command_and_gpu_preference(
    tmp_path, monkeypatch, delete
):
    rig = Rig(tmp_path, monkeypatch)
    rig.providers.factory.secrets.set("deepgram_api_key", "controlled-A")
    settings = credential_settings(tmp_path, rig.providers.factory)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr(
        runtime_wiring,
        "create_stt_backend_from_resolved_config",
        create_stt_backend_from_resolved_config,
    )
    opened = []
    command = StreamSession()
    ordinary = ControlledScopedSession()
    ordinary.terminal_on_seal = ("final", "fresh ordinary")

    async def connect(backend, *, projection):
        opened.append((projection.command, await backend.resolve_api_key()))
        return command if projection.command else ordinary

    monkeypatch.setattr(DeepgramRealtimeSTTBackend, "open_session", connect)
    runtime = rig.providers.runtime
    try:
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        rig.send("released")
        await asyncio.wait_for(command.sealed.wait(), 1)
        req = replace(rig.req, gpu_device_id="another-saved-device")
        if delete:
            assert await settings.change_secret("deepgram_api_key", "")
            rejected = await asyncio.wait_for(runtime.replace_provider(req, start=True), 1)
            assert rejected.status == "failed" and rejected.failure_stage == "provider_build"
            assert opened == [(True, "controlled-A")] and runtime.current_provider("self") is None
        assert await settings.change_secret("deepgram_api_key", "controlled-B")
        applied = await asyncio.wait_for(runtime.replace_provider(req, start=True), 1)
        assert applied.status == "applied"
        engine = runtime.current_provider("self")
        events = []
        engine.event_sink = events.append
        await asyncio.wait_for(ordinary_speech(engine), 1)
        assert [e.text for e in events if isinstance(e, STTProviderTurnTerminal)] == [
            "fresh ordinary"
        ]
        assert opened == [(True, "controlled-A"), (False, "controlled-B")]
        assert not any(outcome.text for outcome in rig.outcomes)
        command.finish("original command")
        await until(lambda: rig.outcomes[-1].text == "original command")
    finally:
        await rig.close()


@pytest.mark.parametrize("provider", ["local_qwen_gpu", "local_cohere_gpu"])
@pytest.mark.parametrize("active_decode", [False, True])
async def test_gpu_retry_revokes_old_generation_and_ordinary_decodes_on_replacement(
    tmp_path, monkeypatch, active_decode, provider
):
    rig = Rig(tmp_path, monkeypatch, provider=provider)
    monkeypatch.setattr(
        runtime_wiring,
        "create_stt_backend_from_resolved_config",
        create_stt_backend_from_resolved_config,
    )
    rig.providers.factory.gpu_model_path = tmp_path / "controlled-model.gguf"
    await rig.providers.runtime.close()
    gate = asyncio.Event()
    clients = []

    def gpu_factory(sink):
        worker = FakeASRWorkerClient(transcribe_gate=gate if not clients else None)
        clients.append(worker)

        class Workers(FakeASRWorkerFactory):
            async def start(self, *, mode, **kwargs):
                return worker if mode == "persistent" else FakeASRWorkerClient()

        return SharedGpuASRRuntime(process_factory=Workers([]), diagnostic_sink=sink)

    runtime = rig.providers.runtime = LocalASRProviderRuntimeOwner(
        provider_factory=rig.providers.factory,
        gpu_runtime_factory=gpu_factory,
        provisioning=FakeProvisioningPort(),
    )
    rig.req = replace(rig.req, config=replace(rig.req.config, drain_timeout_s=0.15))
    recovery = ProviderRuntimeGpuRecoveryRequest(
        device_id=rig.req.gpu_device_id,
        channels=(ProviderRuntimeRecoveryChannel(replace(rig.req, warmup=True), start=True),),
        reason="manual_retry",
    )
    try:
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready and clients[0].activate_calls)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        if active_decode:
            rig.send("released")
            await asyncio.wait_for(clients[0].started.wait(), 1)
            capture_task = rig.capture._worker
            assert capture_task is not None
            async with asyncio.timeout(1):
                with pytest.raises(TimeoutError):
                    await runtime.recover_gpu(recovery)
            assert not capture_task.done()
            assert rig.outcomes[-1].reason == "provider_recovery"
            assert not clients[0].is_closed and not clients[0].cancel_calls and len(clients) == 1
            gate.set()
            done, _ = await asyncio.wait({capture_task}, timeout=2)
            assert capture_task in done and capture_task.cancelled()
            assert clients[0].is_closed and not clients[0].cancel_calls and len(clients) == 1
        snapshot = await asyncio.wait_for(runtime.recover_gpu(recovery), 2)
        assert snapshot.gpu.phase == "ready" and len(clients) == 2
        assert snapshot.gpu.configured_model_id == LOCAL_GPU_MODEL_BY_PROVIDER[provider]
        assert clients[0].is_closed and clients[1].activate_calls
        assert [e.reason for e in rig.outcomes if e.kind == "cancelled"] == ["provider_recovery"]
        if not active_decode:
            rig.send("released")
        rig.send("rearmed")
        events = []
        engine = runtime.current_provider("self")
        engine.event_sink = events.append
        await asyncio.wait_for(ordinary_speech(engine), 2)
        await until(lambda: any(isinstance(e, STTProviderTurnTerminal) for e in events))
        assert [e.text for e in events if isinstance(e, STTProviderTurnTerminal)] == ["self-1"]
        assert len(clients[0].transcribe_calls) == int(active_decode)
        assert len(clients[1].transcribe_calls) == 1 and not any(e.text for e in rig.outcomes)
    finally:
        gate.set()
        await rig.close()


@pytest.mark.parametrize("stuck", ["open", "close"])
async def test_dead_native_device_handoff_bounds_talk_activation_and_recovers_fresh_audio(
    tmp_path, monkeypatch, stuck
):
    rig = Rig(tmp_path, monkeypatch)
    monkeypatch.setattr("puripuly_heart.core.voice_input.microphone._HANDOFF_TIMEOUT_S", 0.1)
    owner, *_ = build_owner()
    owner._source_factory = rig.mic
    frames = []

    async def receive(*, source, **kwargs):
        async for frame in source.frames():
            frames.append(frame.samples.copy())

    owner._run_audio_loop = receive
    gate, entering, closing = threading.Event(), threading.Event(), asyncio.Event()
    open_device = rig.mic.open_device
    opens = []

    def acquire(config):
        opens.append(config)
        entering.set()
        if stuck == "open":
            assert gate.wait(5)
        return open_device(config)

    rig.mic.open_device = acquire
    finish = asyncio.Event()
    try:
        rig.send("candidate")
        rig.send("admitted")
        await until(entering.is_set)
        if stuck == "close":
            await until(lambda: rig.native.ready)
            close = rig.devices[0].close

            async def blocked_close():
                closing.set()
                await finish.wait()
                await close()

            rig.devices[0].close = blocked_close
        rig.native.retire("worker_exit")
        if stuck == "close":
            await asyncio.wait_for(closing.wait(), 1)
        talk, cleanup = await asyncio.wait_for(
            asyncio.gather(
                owner.apply_intent(rig.config, enabled=True),
                rig.capture.close(),
                return_exceptions=True,
            ),
            1,
        )
        assert (
            talk.failure_reason == SelfCaptureFailureReason.SOURCE_OPEN_FAILED
            and not talk.effective_active
        )
        assert isinstance(cleanup, TimeoutError) and rig.mic.temporary_usage and len(opens) == 1
        assert not any(e.text for e in rig.outcomes)
        gate.set()
        finish.set()
        await rig.mic.settle()
        assert not rig.mic.temporary_usage and rig.devices[0].closed.is_set()
        assert (await owner.apply_intent(rig.config, enabled=True)).effective_active
        await asyncio.wait_for(rig.devices[1].put(0.75).wait(), 1)
        assert len(opens) == 2 and len(frames) == 1 and np.allclose(frames[0], 0.75)
    finally:
        gate.set()
        finish.set()
        await owner.close()
        await rig.close()


def local_talk_owner(rig, local_request):
    runtime = rig.providers.runtime
    owner, *_ = build_owner(
        provider=SelfCaptureProviderAdapter(
            runtime, SimpleNamespace(reset_provider_channel=lambda _: asyncio.sleep(0))
        ),
        vad_factory=lambda _: VadGating(
            SequenceVadEngine([1.0, 1.0, 0.0]),
            sample_rate_hz=16000,
            ring_buffer_ms=64,
            speech_threshold=0.5,
            hangover_ms=64,
        ),
        sink=SimpleNamespace(handle_vad_event=lambda e: runtime.handle_owned_vad_event("self", e)),
    )
    owner._source_factory = rig.mic
    owner._run_audio_loop = run_audio_vad_loop
    owner._provider_request_factory = lambda config, warmup: local_request
    config = replace(
        rig.config,
        provider_id=local_request.provider_id,
        provider_signature=local_request.provider_signature,
        runtime_signature=local_request.runtime_signature,
        source_language=local_request.config.source_language,
        local_cpu=True,
        warmup=False,
    )
    return owner, config


async def assert_local_phrase(rig, owner, config, local):
    assert (await asyncio.wait_for(owner.apply_intent(config, enabled=True), 1)).effective_active
    ordinary = []
    rig.providers.runtime.current_provider("self").event_sink = ordinary.append
    await asyncio.wait_for(rig.devices[-1].put(0.75, count=8192).wait(), 1)
    await until(lambda: any(isinstance(e, STTProviderTurnTerminal) for e in ordinary))
    assert [e.text for e in ordinary if isinstance(e, STTProviderTurnTerminal)] == [local.text]
    assert len(local.decoded) == 1 and np.all(local.decoded[0] == 24575 / 32768)


async def test_blocked_vault_read_does_not_block_recording_cancellation_or_publish_late(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path, monkeypatch)
    gate, entered = threading.Event(), threading.Event()
    loop_thread = threading.get_ident()
    reads, builds = [], []

    class Vault(InMemorySecretStore):
        def get(self, key):
            assert threading.get_ident() != loop_thread
            reads.append(key)
            if len(reads) == 1:
                entered.set()
                assert gate.wait(5)
            return "controlled"

    create = runtime_wiring.create_stt_backend_from_resolved_config

    local = ControlledLocalBackend(tmp_path, "self")
    local_request = request("self")
    runtime = rig.providers.runtime

    def construct(config, **kwargs):
        if config.provider == local_request.provider_id:
            return local
        builds.append(threading.get_ident())
        return create(config, **kwargs)

    monkeypatch.setattr(runtime_wiring, "create_stt_backend_from_resolved_config", construct)
    rig.providers.factory.secrets = Vault()
    rig.prepare.set()
    owner, talk_config = local_talk_owner(rig, local_request)
    try:
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: entered.is_set() and rig.native.ready)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        rig.send("cancelled", reason="outside")
        assert rig.outcomes[-1].kind == "cancelled" and not builds
        rig.send("rearmed")
        async with runtime.isolated_recognition_provider("self", rig.req) as (probe, _):
            assert probe is None
        await assert_local_phrase(rig, owner, talk_config, local)
        assert not gate.is_set() and not builds and not rig.sessions
        await owner.apply_intent(talk_config, enabled=False)
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready)
        await asyncio.wait_for(rig.devices[-1].put(0.75).wait(), 1)
        rig.send("released")
        assert reads == ["deepgram_api_key"] and not rig.sessions
        gate.set()
        await until(lambda: rig.sessions and rig.sessions[0].sealed.is_set())
        assert reads == ["deepgram_api_key"] * 2 and builds == [loop_thread]
        assert rig.sessions[0].writes == [float32_to_pcm16le_bytes(np.full(128, 0.75, np.float32))]
        rig.sessions[0].finish("fresh after vault")
        await until(lambda: "transcript_ready" in rig.kinds())
        assert [(o.identity.turn, o.text) for o in rig.outcomes if o.text] == [
            (2, "fresh after vault")
        ]
    finally:
        gate.set()
        await owner.close()
        await rig.close()


@pytest.mark.parametrize(
    "recovery", ["fresh", "failed_then_fresh", "stalled_then_fresh", "stalled_shutdown"]
)
async def test_private_cloud_cleanup_debt_allows_local_speech_and_recovers(
    tmp_path, monkeypatch, recovery
):
    local = ControlledLocalBackend(tmp_path, "self")
    local_request = request("self")
    resources = []
    live = _FakeLiveSession()
    connect_live = _RecordingFactory(live)
    stalled, clear = asyncio.Event(), asyncio.Event()
    stall = False
    stalled_closes = 0
    failed_closes = 0

    def prepare(_key, languages, terms):
        item = _stub_resources(languages, terms)
        if not resources:
            close = item.async_transport.aclose

            async def controlled_close():
                nonlocal stalled_closes, failed_closes
                if stall and not clear.is_set():
                    stalled_closes += 1
                    stalled.set()
                    await clear.wait()
                if not clear.is_set():
                    failed_closes += 1
                    raise PermissionError("transport cleanup failed")
                await close()

            item.async_transport.aclose = controlled_close
        resources.append(item)
        return item

    def connect(*, model, config):
        if len(resources) == 1:
            raise ConnectionError("startup failed")
        return connect_live(model=model, config=config)

    def build(config):
        if config.provider == local_request.provider_id:
            return local
        assert not resources or resources[0].async_transport.closed
        return gemini_module.GeminiTranscribeSTTBackend(
            api_key="synthetic", live_connect_factory=connect
        )

    monkeypatch.setattr(gemini_module, "_prepare_gemini_resources_sync", prepare)
    rig = Rig(tmp_path, monkeypatch, provider="gemini_transcribe", backend_factory=build)
    rig.req = replace(rig.req, config=replace(rig.req.config, drain_timeout_s=0.1))
    owner, talk_config = local_talk_owner(rig, local_request)

    async def failed_press():
        failures = rig.kinds().count("failed")
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.kinds().count("failed") == failures + 1)
        rig.send("released")
        rig.send("rearmed")

    try:
        await failed_press()
        assert len(resources) == 1 and not resources[0].async_transport.closed
        if recovery == "failed_then_fresh":
            attempts = failed_closes
            await failed_press()
            assert failed_closes == attempts + 1
            (diagnostic,) = (
                d for d in rig.providers.runtime.diagnostics if d.event == "private_cloud_cleanup"
            )
            assert (diagnostic.outcome, diagnostic.channel, diagnostic.provider_id) == (
                "failed",
                "self",
                "gemini_transcribe",
            )
            assert diagnostic.failure_diagnostics.fields["cleanup_confirmed"] is False
        elif recovery != "fresh":
            stall = True
            await failed_press()
            assert stalled.is_set() and not clear.is_set()
            await failed_press()
            assert stalled_closes == 1
        await assert_local_phrase(rig, owner, talk_config, local)
        assert len(resources) == 1 and not resources[0].async_transport.closed
        await owner.apply_intent(talk_config, enabled=False)
        if recovery == "stalled_shutdown":
            runtime = rig.providers.runtime
            with pytest.raises(ExceptionGroup) as incomplete:
                await asyncio.wait_for(runtime.close(), 1)
            assert incomplete.value.subgroup(TimeoutError) is not None
            assert not resources[0].async_transport.closed
            clear.set()
            await asyncio.wait_for(runtime.close(), 1)
            assert resources[0].async_transport.closed and stalled_closes == 1
            assert not any(o.text for o in rig.outcomes)
            return
        clear.set()
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready and connect_live.context is not None)
        await asyncio.wait_for(rig.devices[-1].put(0.5).wait(), 1)
        rig.send("released")
        await until(lambda: any("activity_end" in write for write in live.sent))
        live.push(gemini_final("fresh command"))
        await until(lambda: rig.outcomes[-1].text == "fresh command")
        assert [(o.identity.turn, o.text) for o in rig.outcomes if o.text] == [
            (rig.turn, "fresh command")
        ]
        assert len(resources) == 2 and all(r.async_transport.closed for r in resources)
        assert not rig.providers.normal_events
        if recovery == "failed_then_fresh":
            await owner.close()
            await asyncio.wait_for(rig.close(), 2)
            assert rig.providers.runtime.snapshot.closed
            assert [
                d for d in rig.providers.runtime.diagnostics if d.event == "private_cloud_cleanup"
            ] == [diagnostic]
    finally:
        clear.set()
        await owner.close()
        await rig.close()


async def rolling_connection_key(backend):
    if isinstance(backend, DeepgramRealtimeSTTBackend):
        return await backend.resolve_api_key()
    return backend.api_key


@pytest.mark.parametrize(
    ("attached", "round_trip"),
    [(False, False), (True, False), (True, True)],
    ids=["detached", "attached", "attached-key-round-trip"],
)
@pytest.mark.parametrize("error", ["quota_exceeded", "401 unauthorized"])
async def test_rolling_command_preserves_member_exclusions_until_committed_rotation(
    tmp_path, monkeypatch, attached, round_trip, error
):
    rig = Rig(tmp_path, monkeypatch, provider="rolling_free")
    monkeypatch.setattr(
        runtime_wiring,
        "create_stt_backend_from_resolved_config",
        create_stt_backend_from_resolved_config,
    )
    req = rig.req = replace(
        rig.req,
        config=replace(
            rig.req.config, provider_options={"members": ("elevenlabs_scribe", "deepgram")}
        ),
    )
    store = rig.providers.factory.secrets
    store.set("elevenlabs_scribe_api_key", "old")
    store.set("deepgram_api_key", "fallback")
    settings = credential_settings(tmp_path, rig.providers.factory)
    opened, sessions = [], []

    async def connect(backend, *, projection):
        key = await rolling_connection_key(backend)
        opened.append((key, projection.command))
        if key == "old":
            raise RuntimeError(error)
        session = StreamSession()
        sessions.append(session)
        return session

    monkeypatch.setattr(DeepgramRealtimeSTTBackend, "open_session", connect)
    monkeypatch.setattr(ElevenLabsScribeSTTBackend, "open_session", connect)

    async def command(text):
        start = len(sessions)
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready and len(sessions) > start)
        await asyncio.wait_for(rig.devices[-1].put(0.25).wait(), 1)
        rig.send("released")
        await asyncio.wait_for(sessions[-1].sealed.wait(), 1)
        sessions[-1].finish(text)
        await until(lambda: rig.outcomes[-1].text == text)
        rig.send("rearmed")

    runtime = rig.providers.runtime
    try:
        if attached:
            assert (await runtime.replace_provider(req, start=False)).status == "applied"
            ordinary = runtime.current_provider("self")
            session = await ordinary.session_factory(ordinary.probe_settings, "ordinary-old")
            await session.close()
        else:
            await command("first cold command")
        assert opened == [("old", not attached), ("fallback", not attached)]
        await command("fallback command")
        assert opened[2:] == [("fallback", True)]
        assert await settings.change_secret("elevenlabs_scribe_api_key", "new")
        await command("rotated command")
        assert opened[3:] == [("new", True)]

        if attached:
            rig.send("candidate")
            rig.send("admitted")
            await until(
                lambda: rig.native.ready and len(opened) == 5 and hasattr(sessions[-1], "request")
            )
            private = sessions[-1]
            assert await settings.change_secret("elevenlabs_scribe_api_key", "replacement")
            if round_trip:
                assert await settings.change_secret("elevenlabs_scribe_api_key", "new")

            async def late_write(*args, **kwargs):
                raise RuntimeError(error)

            private.send_turn_audio = late_write
            await asyncio.wait_for(rig.devices[-1].put(0.5).wait(), 1)
            await until(lambda: rig.outcomes[-1].kind == "failed")
            rig.send("released")
            rig.send("rearmed")
            await command("new binding survives obsolete write")
            assert opened[4:] == [("new", True), ("new" if round_trip else "replacement", True)]
        else:
            assert await settings.change_secret("elevenlabs_scribe_api_key", "old")
            await command("excluded again")
            assert opened[4:] == [("old", True), ("fallback", True)]
            assert (await runtime.replace_provider(req, start=False)).status == "applied"
            ordinary = runtime.current_provider("self")
            fresh = await ordinary.session_factory(ordinary.probe_settings, "explicit-rebuild")
            await fresh.close()
            assert opened[6:] == [("old", False), ("fallback", False)]
        assert not rig.providers.normal_events
    finally:
        await rig.close()


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("change", ["replace", "delete", "delete_during_admission"])
async def test_rolling_private_fallback_uses_current_member_at_socket_admission(
    tmp_path, monkeypatch, attached, change
):
    rig = Rig(tmp_path, monkeypatch, provider="rolling_free")
    runtime = rig.providers.runtime
    rig.req = replace(
        rig.req,
        config=replace(
            rig.req.config, provider_options={"members": ("elevenlabs_scribe", "deepgram")}
        ),
    )
    monkeypatch.setattr(
        runtime_wiring,
        "create_stt_backend_from_resolved_config",
        create_stt_backend_from_resolved_config,
    )
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    handshake, resume = asyncio.Event(), asyncio.Event()
    preparing, admit = asyncio.Event(), asyncio.Event()
    opened, sessions = [], []
    key_name = "deepgram_api_key"

    prepare = RollingMemberBinding.prepare_backend

    async def hold_fallback_admission(binding):
        await prepare(binding)
        if change == "delete_during_admission" and binding.name.value == "deepgram":
            preparing.set()
            await admit.wait()

    monkeypatch.setattr(RollingMemberBinding, "prepare_backend", hold_fallback_admission)
    store = rig.providers.factory.secrets
    store.set("elevenlabs_scribe_api_key", "higher")
    store.set(key_name, "old")
    settings = credential_settings(tmp_path, rig.providers.factory)

    async def connect(backend, *, projection):
        assert projection.command
        key = await rolling_connection_key(backend)
        opened.append(key)
        if key == "higher":
            handshake.set()
            await resume.wait()
            raise ConnectionError("transient")
        session = StreamSession()
        sessions.append(session)
        return session

    monkeypatch.setattr(ElevenLabsScribeSTTBackend, "open_session", connect)
    monkeypatch.setattr(DeepgramRealtimeSTTBackend, "open_session", connect)

    async def record():
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.native.ready and handshake.is_set())
        await asyncio.wait_for(rig.devices[-1].put(0.25).wait(), 1)
        rig.send("released")

    async def finish(text):
        await until(lambda: sessions and sessions[-1].sealed.is_set())
        sessions[-1].finish(text)
        await until(lambda: rig.outcomes[-1].text == text)

    try:
        if attached:
            assert (await runtime.replace_provider(rig.req, start=False)).status == "applied"
        await record()
        if change == "delete_during_admission":
            resume.set()
            await asyncio.wait_for(preparing.wait(), 1)
        assert await settings.change_secret(key_name, "new" if change == "replace" else "")
        resume.set()
        admit.set()
        if change == "replace":
            await finish("new key command")
            assert opened == ["higher", "new"]
        else:
            await until(lambda: rig.outcomes[-1].kind == "failed")
            assert opened == ["higher"] and not sessions and not any(o.text for o in rig.outcomes)
        rig.send("rearmed")
        assert await settings.change_secret(key_name, "restored")
        sessions.clear()
        await record()
        await finish("fresh command")
        assert opened[-2:] == ["higher", "restored"] and "old" not in opened
        assert [o.text for o in rig.outcomes if o.text] == (
            ["new key command", "fresh command"] if change == "replace" else ["fresh command"]
        )
        assert not rig.providers.normal_events
    finally:
        resume.set()
        admit.set()
        await rig.close()
