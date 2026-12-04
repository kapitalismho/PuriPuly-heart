from __future__ import annotations

import asyncio
import socket
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
from pythonosc.osc_message_builder import OscMessageBuilder

from puripuly_heart.core.audio.format import AudioCaptureSpan, AudioFrameF32
from puripuly_heart.core.audio.gate import VrcMicAudioGate
from puripuly_heart.core.clock import SystemClock
from puripuly_heart.core.osc.receiver import VRC_OSC_MUTE_ADDRESS, VrcMicState, VrcOscReceiver
from puripuly_heart.core.peer_capture import (
    PeerCaptureAdmission,
    PeerCaptureAdmissionStatus,
    PeerCaptureLanguageFacts,
    PeerCaptureResolvedTarget,
    PeerCaptureSessionConfig,
    PeerCaptureTargetIntent,
    PeerCaptureTargetResolution,
    PeerCaptureTargetStatus,
)
from puripuly_heart.core.runtime.audio_vad_loop import run_audio_vad_loop
from puripuly_heart.core.runtime.direct_voice import DirectVoiceChannel, DirectVoiceSnapshot
from puripuly_heart.core.runtime.direct_voice_capture import DIRECT_VOICE_PROVIDER_ID
from puripuly_heart.core.runtime.peer_channel import PeerCaptureSessionOwner
from puripuly_heart.core.runtime.receiver import VrcMicReceiverRuntime
from puripuly_heart.core.runtime.self_capture import SelfCaptureSessionOwner
from puripuly_heart.core.self_capture import (
    SelfCaptureAdmission,
    SelfCaptureAdmissionStatus,
    SelfCaptureSessionConfig,
)
from puripuly_heart.core.vad.gating import VadGating


class _Source:
    def __init__(self) -> None:
        self.frames_queue: asyncio.Queue[tuple[AudioFrameF32, asyncio.Event] | None] = (
            asyncio.Queue()
        )
        self.cursor = 0
        self.terminal_reason: str | None = None
        self.closed = False

    async def frames(self) -> AsyncIterator[AudioFrameF32]:
        while (item := await self.frames_queue.get()) is not None:
            frame, processed = item
            yield frame
            processed.set()

    async def push(
        self,
        samples: np.ndarray,
        *,
        sample_rate_hz: int = 16_000,
        captured_at: float | None = None,
    ) -> None:
        start_time = time.monotonic() if captured_at is None else captured_at
        count = samples.shape[0]
        capture = AudioCaptureSpan(
            capture_epoch=0,
            callback_sequence=self.cursor,
            source_sample_rate_hz=sample_rate_hz,
            source_start_sample=self.cursor,
            source_end_sample=self.cursor + count,
            source_start_monotonic_s=start_time,
            source_end_monotonic_s=start_time + count / sample_rate_hz,
        )
        self.cursor += count
        processed = asyncio.Event()
        self.frames_queue.put_nowait(
            (
                AudioFrameF32(
                    samples,
                    sample_rate_hz=sample_rate_hz,
                    channels=samples.shape[1] if samples.ndim == 2 else 1,
                    capture=capture,
                ),
                processed,
            )
        )
        await asyncio.wait_for(processed.wait(), timeout=1)

    async def close(self) -> None:
        self.closed = True


class _SignalVad:
    def speech_probability(self, samples: np.ndarray, *, sample_rate_hz: int) -> float:
        assert sample_rate_hz == 16_000
        return float(np.max(np.abs(samples)) >= 0.1)

    def reset(self) -> None:
        pass


def _vad(_config: object) -> VadGating:
    return VadGating(_SignalVad(), sample_rate_hz=16_000, ring_buffer_ms=50, hangover_ms=0)


class _Legacy:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"direct capture accessed legacy provider member {name}")

    async def handle_owned_vad_event(self, event: object) -> None:
        raise AssertionError(f"direct capture emitted legacy VAD event {event!r}")

    async def handle_vad_event(self, event: object) -> None:
        raise AssertionError(f"direct capture emitted legacy VAD event {event!r}")


def _build_legacy_request(*_args: object) -> object:
    raise AssertionError("direct capture tried to build a legacy provider request")


class _Session:
    def __init__(self, on_translation) -> None:
        self.audio: asyncio.Queue[bytes] = asyncio.Queue()
        self.on_translation = on_translation
        self.closed = False

    async def send_audio(self, pcm: bytes) -> None:
        self.audio.put_nowait(pcm)

    async def close(self) -> None:
        self.closed = True
        self.on_translation("retired translation")

    async def next_audio(self) -> bytes:
        return await asyncio.wait_for(self.audio.get(), timeout=1)


class _CaptureChannel:
    def __init__(self, channel, targets: tuple[str, ...]) -> None:
        self.sessions: asyncio.Queue[tuple[str, _Session]] = asyncio.Queue()
        self.snapshots: asyncio.Queue[DirectVoiceSnapshot] = asyncio.Queue()
        self.captured: list[tuple[int, bool]] = []
        self.channel = DirectVoiceChannel(
            channel=channel,
            source_language="ko",
            target_languages=targets,
            open_session=self._open_session,
            publish=self._publish,
            on_failure=self._on_failure,
        )

    async def _open_session(self, *, target_language, on_translation, **_kwargs) -> _Session:
        session = _Session(on_translation)
        self.sessions.put_nowait((target_language, session))
        return session

    async def _publish(self, snapshot: DirectVoiceSnapshot) -> None:
        self.snapshots.put_nowait(snapshot)

    def _on_failure(self, language, reason) -> None:
        raise AssertionError((language, reason))

    def feed(self, pcm: bytes, *, speech: bool) -> None:
        self.captured.append((len(pcm) // 2, speech))
        self.channel.feed(pcm, speech=speech)

    def gate_closed(self) -> None:
        self.channel.gate_closed()

    def retire(self) -> None:
        self.channel.retire()

    async def close(self) -> None:
        await self.channel.close()

    async def next_session(self) -> tuple[str, _Session]:
        return await asyncio.wait_for(self.sessions.get(), timeout=1)


class _SelfAdmission:
    async def admit(self, _config: SelfCaptureSessionConfig) -> SelfCaptureAdmission:
        return SelfCaptureAdmission(SelfCaptureAdmissionStatus.ADMITTED)


class _PeerAdmission:
    allowed = False

    async def admit(self, _config: PeerCaptureSessionConfig) -> PeerCaptureAdmission:
        return PeerCaptureAdmission(
            PeerCaptureAdmissionStatus.ADMITTED
            if self.allowed
            else PeerCaptureAdmissionStatus.REJECTED
        )


class _TargetResolver:
    async def resolve(self, target: PeerCaptureTargetIntent) -> PeerCaptureTargetResolution:
        return PeerCaptureTargetResolution(
            PeerCaptureTargetStatus.RESOLVED, PeerCaptureResolvedTarget(target)
        )


def _pcm(value: int) -> bytes:
    return np.full(512, value, dtype="<i2").tobytes()


async def test_self_mute_packets_admit_real_pause_and_drain_only_synthetic_silence():
    state = VrcMicState()
    receiver = VrcMicReceiverRuntime(
        state=state, port=0, receiver_factory=VrcOscReceiver, mute_delay_s=10.0
    )
    await receiver.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    gate = VrcMicAudioGate(state=state, receiver_active=True)
    source = _Source()
    live = _CaptureChannel("self", ("en", "ja"))
    legacy = _Legacy()
    capture = SelfCaptureSessionOwner(
        admission=_SelfAdmission(),
        provider=legacy,
        provider_request_factory=_build_legacy_request,
        source_factory=lambda _config: source,
        vad_factory=_vad,
        run_audio_loop=partial(run_audio_vad_loop, audio_gate=gate),
        vad_sink=legacy,
        get_direct_voice=lambda _config: live,
    )
    config = SelfCaptureSessionConfig(
        DIRECT_VOICE_PROVIDER_ID, ("voice",), ("voice", "en", "ja"), ("mic",), 16_000
    )

    async def packet(muted: bool) -> None:
        message = OscMessageBuilder(address=VRC_OSC_MUTE_ADDRESS)
        message.add_arg(muted)
        client.sendto(message.build().dgram, ("127.0.0.1", receiver.effective_port))
        async with asyncio.timeout(1):
            while state.capture_muted is not muted:
                await asyncio.sleep(0)

    try:
        await packet(False)
        snapshot = await capture.apply_intent(config, enabled=True)
        assert snapshot.effective_active
        await source.push(np.full(512, 0.5, dtype=np.float32))
        sessions = dict([await live.next_session(), await live.next_session()])
        assert sessions.keys() == {"en", "ja"}
        for session in sessions.values():
            assert await session.next_audio() == _pcm(16_384)

        await source.push(np.zeros(512, dtype=np.float32))
        for session in sessions.values():
            assert await session.next_audio() == _pcm(0)
        await source.push(np.full(256, -0.5, dtype=np.float32))

        await packet(True)
        assert state.muted is False
        withdrawn_at = time.monotonic()
        for session in sessions.values():
            tail = await session.next_audio()
            assert tail == bytes(3_200)
        await source.push(np.full(512, -0.75, dtype=np.float32))
        assert live.captured == [(512, True), (512, False)]

        await packet(False)
        await source.push(np.full(512, -0.75, dtype=np.float32), captured_at=withdrawn_at)
        await source.push(np.full(512, 0.25, dtype=np.float32))
        for session in sessions.values():
            resumed = await session.next_audio()
            while not any(resumed):
                resumed = await session.next_audio()
            assert resumed == _pcm(8192)
        assert live.captured == [(512, True), (512, False), (512, True)]
        stopped = await capture.cancel()
        assert not stopped.effective_active
        assert source.closed and all(session.closed for session in sessions.values())
        assert live.snapshots.empty()
    finally:
        await capture.close()
        await receiver.close()
        client.close()


async def test_peer_direct_capture_resamples_with_consent_and_retires_on_replacement_and_loss():
    legacy = _Legacy()
    admission = _PeerAdmission()
    sources: list[_Source] = []
    channels: list[_CaptureChannel] = []

    def open_source(_config, _target):
        source = _Source()
        sources.append(source)
        return source

    def acquire(_config: PeerCaptureSessionConfig):
        live = _CaptureChannel("peer", ("en" if not channels else "de",))
        channels.append(live)
        return live

    capture = PeerCaptureSessionOwner(
        admission=admission,
        target_resolver=_TargetResolver(),
        provider=legacy,
        clock=SystemClock(),
        provider_request_factory=_build_legacy_request,
        source_factory=open_source,
        vad_factory=_vad,
        run_audio_loop=run_audio_vad_loop,
        vad_sink=legacy,
        get_direct_voice=acquire,
    )
    config = PeerCaptureSessionConfig(
        DIRECT_VOICE_PROVIDER_ID,
        ("voice",),
        ("voice", "en"),
        ("desktop",),
        PeerCaptureTargetIntent(kind="default_output_device"),
        PeerCaptureLanguageFacts(source_mode="manual", source_language="ko"),
        16_000,
        0.5,
        900,
        100,
    )
    wave = 0.1 * np.sin(2 * np.pi * 1_000 * np.arange(9_216) / 48_000)
    stereo = np.column_stack((0.75 + wave, -0.25 + wave)).astype(np.float32)
    try:
        denied = await capture.apply_intent(config, enabled=True)
        assert not denied.effective_active
        assert not sources and not channels
        admission.allowed = True
        initial = await capture.apply_intent(config, enabled=True)
        assert initial.effective_active
        await sources[0].push(stereo, sample_rate_hz=48_000)
        language, first = await channels[0].next_session()
        assert language == "en"
        pcm = np.frombuffer(await first.next_audio(), dtype="<i2")
        assert pcm.shape == (512,)
        settled = pcm[64:].astype(np.float32)
        np.testing.assert_allclose(settled.mean(), 8192, atol=2)
        assert np.argmax(np.abs(np.fft.rfft(settled - settled.mean()))) == 28
        first.on_translation("first translation")
        snapshot = await asyncio.wait_for(channels[0].snapshots.get(), timeout=1)
        assert snapshot.translations == ("first translation",)

        replacement = await capture.apply_intent(
            replace(config, runtime_signature=("voice", "de")), enabled=True
        )
        assert replacement.effective_active and replacement.generation != initial.generation
        assert first.closed and sources[0].closed and channels[0].snapshots.empty()
        await sources[1].push(stereo, sample_rate_hz=48_000)
        language, second = await channels[1].next_session()
        assert language == "de"
        assert await second.next_audio() == pcm.tobytes()
        loop_task = capture.loop_task
        assert loop_task is not None
        sources[1].terminal_reason = "target_exited"
        sources[1].frames_queue.put_nowait(None)
        await asyncio.wait_for(loop_task, timeout=1)
        assert capture.snapshot.failure_reason == "source_lost"
        assert second.closed and sources[1].closed and channels[1].snapshots.empty()
    finally:
        await capture.close()
