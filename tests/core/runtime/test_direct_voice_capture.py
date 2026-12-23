from __future__ import annotations

import asyncio
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import pytest
from pythonosc.osc_message_builder import OscMessageBuilder

from puripuly_heart.core.audio.format import (
    AudioCaptureSpan,
    AudioFrameF32,
    float32_to_pcm16le_bytes,
)
from puripuly_heart.core.audio.gate import VrcMicAudioGate
from puripuly_heart.core.audio.streaming_resampler import MonoFirstStreamingResampler
from puripuly_heart.core.clock import SystemClock
from puripuly_heart.core.osc.receiver import VRC_OSC_MUTE_ADDRESS, VrcMicState, VrcOscReceiver
from puripuly_heart.core.owned_thread import wait_for_owned_future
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
from puripuly_heart.core.peer_sharing.sender import SelfSourceSender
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

    def queue_audio(
        self,
        samples: np.ndarray,
        *,
        sample_rate_hz: int = 16_000,
        captured_at: float | None = None,
    ) -> asyncio.Event:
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
        return processed

    async def push(self, samples: np.ndarray, **kwargs) -> None:
        processed = self.queue_audio(samples, **kwargs)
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

    def prepare(self) -> None:
        self.channel.prepare()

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


@asynccontextmanager
async def _osc_gate():
    state = VrcMicState()
    receiver = VrcMicReceiverRuntime(
        state=state, port=0, receiver_factory=VrcOscReceiver, mute_delay_s=10.0
    )
    await receiver.start()
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    gate = VrcMicAudioGate(state=state, receiver_active=True)

    async def packet(muted: bool) -> None:
        message = OscMessageBuilder(address=VRC_OSC_MUTE_ADDRESS)
        message.add_arg(muted)
        client.sendto(message.build().dgram, ("127.0.0.1", receiver.effective_port))
        async with asyncio.timeout(1):
            while state.capture_muted is not muted:
                await asyncio.sleep(0)

    try:
        yield state, gate, packet
    finally:
        await receiver.close()
        client.close()


def _self_capture(source_factory, acquire, gate=None):
    legacy = _Legacy()
    return SelfCaptureSessionOwner(
        admission=_SelfAdmission(),
        provider=legacy,
        provider_request_factory=_build_legacy_request,
        source_factory=source_factory,
        vad_factory=_vad,
        run_audio_loop=partial(run_audio_vad_loop, audio_gate=gate),
        vad_sink=legacy,
        audio_gate=gate,
        get_direct_voice=acquire,
    )


def _self_config(*targets: str) -> SelfCaptureSessionConfig:
    return SelfCaptureSessionConfig(
        DIRECT_VOICE_PROVIDER_ID, ("voice",), ("voice", *targets), ("mic",), 16_000
    )


async def test_translated_audio_without_self_originals_does_not_displace_listener_audio():
    source = _Source()
    live = _CaptureChannel("self", ("en",))
    capture = _self_capture(lambda _: source, lambda _: live)
    readiness = []
    sender = SelfSourceSender(lambda *_: pytest.fail("unexpected original"), readiness.append)
    sender.set_scope("room")
    capture.bind_source_sender(sender)
    try:
        assert (await capture.apply_intent(_self_config("en"), enabled=True)).effective_active
        _, session = await live.next_session()
        await source.push(np.full(512, 0.5, dtype=np.float32))
        assert await session.next_audio() == _pcm(16_384)
        assert not sender.ready and True not in readiness
    finally:
        await capture.close()


async def test_self_mute_packets_admit_real_pause_and_drain_only_synthetic_silence():
    async with _osc_gate() as (state, gate, packet):
        await _assert_self_mute(state, gate, packet)


async def _assert_self_mute(state, gate, packet) -> None:
    source = _Source()
    live = _CaptureChannel("self", ("en", "ja"))
    capture = _self_capture(lambda _: source, lambda _: live, gate)
    config = _self_config("en", "ja")

    try:
        await packet(False)
        snapshot = await capture.apply_intent(config, enabled=True)
        assert snapshot.effective_active
        ambient = np.full(512, 0.01, dtype=np.float32)
        sessions = dict([await live.next_session(), await live.next_session()])
        assert sessions.keys() == {"en", "ja"}
        await source.push(ambient)
        assert live.captured == [(512, False)] and all(s.audio.empty() for s in sessions.values())
        await source.push(np.full(512, 0.5, dtype=np.float32))
        for session in sessions.values():
            assert await session.next_audio() == float32_to_pcm16le_bytes(ambient) + _pcm(16_384)

        await source.push(np.zeros(512, dtype=np.float32))
        for session in sessions.values():
            assert await session.next_audio() == _pcm(0)
        await source.push(np.full(256, -0.5, dtype=np.float32))
        for session in sessions.values():
            assert await session.next_audio() == _pcm(-16_384)[:512]

        await packet(True)
        assert state.muted is False
        withdrawn_at = time.monotonic()
        for session in sessions.values():
            tail = await session.next_audio()
            assert tail == bytes(3_200)
        await source.push(np.full(512, -0.75, dtype=np.float32))
        assert live.captured == [(512, False), (512, True), (512, False), (256, False)]

        await packet(False)
        await source.push(np.full(512, -0.75, dtype=np.float32), captured_at=withdrawn_at)
        await source.push(np.full(512, 0.25, dtype=np.float32))
        for session in sessions.values():
            resumed = await session.next_audio()
            while not any(resumed):
                resumed = await session.next_audio()
            assert resumed == _pcm(8192)
        assert live.captured == [
            (512, False),
            (512, True),
            (512, False),
            (256, False),
            (512, True),
        ]
        stopped = await capture.cancel()
        assert not stopped.effective_active
        assert source.closed and all(session.closed for session in sessions.values())
        assert live.snapshots.empty()
    finally:
        await capture.close()


@pytest.mark.parametrize("initial_mute", [None, True])
async def test_self_waits_for_known_permission_then_prepares_without_frames(initial_mute):
    async with _osc_gate() as (_state, gate, packet):
        source = _Source()
        live = _CaptureChannel("self", ("en",))
        if initial_mute is not None:
            await packet(initial_mute)
        capture = _self_capture(lambda _: source, lambda _: live, gate)
        try:
            assert (await capture.apply_intent(_self_config("en"), enabled=True)).effective_active
            await source.push(np.zeros(512, dtype=np.float32))
            assert live.sessions.empty()
            await packet(False)
            _, first = await live.next_session()
            await packet(True)
            async with asyncio.timeout(1):
                while not first.closed:
                    await asyncio.sleep(0)
            await packet(False)
            _, second = await live.next_session()
            ambient = np.full(512, 0.01, dtype=np.float32)
            await source.push(ambient)
            assert first.audio.empty() and second.audio.empty()
            assert live.captured and not any(speech for _, speech in live.captured)
            await source.push(np.full(512, 0.25, dtype=np.float32))
            assert await second.next_audio() == float32_to_pcm16le_bytes(ambient) + _pcm(8192)
        finally:
            await capture.close()


async def test_unknown_osc_grace_expiry_allows_speech_but_not_idle_setup():
    async with _osc_gate() as (_state, gate, _packet):
        now = time.monotonic()
        gate.monotonic = lambda: now
        gate.reset()
        source = _Source()
        live = _CaptureChannel("self", ("en",))
        capture = _self_capture(lambda _: source, lambda _: live, gate)
        try:
            assert (await capture.apply_intent(_self_config("en"), enabled=True)).effective_active
            await source.push(np.full(512, 0.25, dtype=np.float32))
            assert live.sessions.empty()
            now += gate.initial_sync_grace_s + 1
            await source.push(np.zeros(512, dtype=np.float32), captured_at=now)
            assert live.sessions.empty()
            await source.push(np.full(512, 0.5, dtype=np.float32), captured_at=now + 0.032)
            _, session = await live.next_session()
            assert await session.next_audio() == _pcm(0) + _pcm(16_384)
        finally:
            await capture.close()


async def test_self_unmute_during_source_open_discards_queued_muted_capture():
    async with _osc_gate() as (_state, gate, packet):
        source = _Source()
        live = _CaptureChannel("self", ("en",))

        async def open_source(_config):
            await packet(True)
            source.queue_audio(np.full(512, -0.75, dtype=np.float32))
            await packet(False)
            source.queue_audio(np.full(512, 0.25, dtype=np.float32))
            return source

        await packet(False)
        capture = _self_capture(open_source, lambda _: live, gate)
        try:
            assert (await capture.apply_intent(_self_config("en"), enabled=True)).effective_active
            _, session = await live.next_session()
            assert await session.next_audio() == _pcm(8192)
            assert live.captured == [(512, True)]
        finally:
            await capture.close()


async def test_self_native_tail_sends_available_unaligned_pcm_before_mute_only():
    rate = 48_000
    phrase = np.full(9216, 0.5, dtype=np.float32)
    ending = np.full(1531, -0.375, dtype=np.float32)
    reference = MonoFirstStreamingResampler(input_sample_rate_hz=rate)
    expected = [
        float32_to_pcm16le_bytes(reference.resample_chunk(native)) for native in (phrase, ending)
    ]
    buffered_at_cutoff = reference.flush().size
    admitted = sum(len(pcm) // 2 for pcm in expected)
    assert admitted % 512 and buffered_at_cutoff

    async with _osc_gate() as (_state, gate, packet):
        source = _Source()
        live = _CaptureChannel("self", ("en",))
        capture = _self_capture(lambda _: source, lambda _: live, gate)
        try:
            await packet(False)
            assert (await capture.apply_intent(_self_config("en"), enabled=True)).effective_active
            started_at = time.monotonic() - (phrase.size + ending.size) / rate
            await source.push(phrase, sample_rate_hz=rate, captured_at=started_at)
            _, session = await live.next_session()
            assert await session.next_audio() == expected[0]
            await source.push(
                ending, sample_rate_hz=rate, captured_at=started_at + phrase.size / rate
            )
            assert await session.next_audio() == expected[1]
            await packet(True)
            await source.push(np.full(10_000, 0.9375, dtype=np.float32), sample_rate_hz=rate)
            assert await session.next_audio() == bytes(3_200)
            assert sum(count for count, _ in live.captured) == admitted
        finally:
            await capture.close()


def _peer_capture(source_factory, acquire, admission):
    legacy = _Legacy()
    return PeerCaptureSessionOwner(
        admission=admission,
        target_resolver=_TargetResolver(),
        provider=legacy,
        clock=SystemClock(),
        provider_request_factory=_build_legacy_request,
        source_factory=source_factory,
        vad_factory=_vad,
        run_audio_loop=run_audio_vad_loop,
        vad_sink=legacy,
        get_direct_voice=acquire,
    )


def _peer_config() -> PeerCaptureSessionConfig:
    return PeerCaptureSessionConfig(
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


async def test_peer_direct_capture_resamples_with_consent_and_retires_on_replacement_and_loss():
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

    capture = _peer_capture(open_source, acquire, admission)
    config = _peer_config()
    wave = 0.1 * np.sin(2 * np.pi * 1_000 * np.arange(9_216) / 48_000)
    stereo = np.column_stack((0.75 + wave, -0.25 + wave)).astype(np.float32)
    try:
        denied = await capture.apply_intent(config, enabled=True)
        assert not denied.effective_active
        assert not sources and not channels
        admission.allowed = True
        initial = await capture.apply_intent(config, enabled=True)
        assert initial.effective_active
        assert not channels[0].captured
        language, first = await channels[0].next_session()
        assert language == "en"
        assert first.audio.empty()
        await sources[0].push(stereo, sample_rate_hz=48_000)
        pcm = np.frombuffer(await first.next_audio(), dtype="<i2")
        assert pcm.size >= 512
        settled = pcm[64:512].astype(np.float32)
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


class _HeldSource(_Source):
    def __init__(self) -> None:
        super().__init__()
        self.closing = asyncio.Event()
        self.native_close = asyncio.get_running_loop().create_future()
        self.close_attempts = 0

    async def close(self) -> None:
        if self.closed:
            return
        self.close_attempts += 1
        self.closing.set()
        try:
            await wait_for_owned_future(self.native_close)
        finally:
            self.closed = True


def _capture_for(channel, source_factory, acquire):
    if channel == "self":
        return _self_capture(source_factory, acquire), _self_config("en")
    admission = _PeerAdmission()
    admission.allowed = True
    return _peer_capture(source_factory, acquire, admission), _peer_config()


@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_superseding_stop_keeps_native_source_owned_until_held_close_settles(channel):
    source = _HeldSource()
    live = _CaptureChannel(channel, ("en",))
    capture, config = _capture_for(channel, lambda *_: source, lambda _: live)
    stops = []
    try:
        started = await capture.apply_intent(config, enabled=True)
        assert started.effective_active
        await source.push(np.full(512, 0.5, dtype=np.float32))
        _, session = await live.next_session()
        assert await session.next_audio() == _pcm(16_384)

        first = asyncio.create_task(capture.apply_intent(config, enabled=False))
        stops.append(first)
        await asyncio.wait_for(source.closing.wait(), timeout=1)
        second = asyncio.create_task(capture.apply_intent(config, enabled=False))
        stops.append(second)
        async with asyncio.timeout(1):
            while capture.snapshot.generation < started.generation + 2:
                await asyncio.sleep(0)
        if channel == "peer":
            first.cancel()
        assert capture.snapshot.cleanup_debt == 1
        assert source.close_attempts == 1 and not source.closed and not second.done()
        assert not live.channel.active
        source.native_close.set_result(None)
        assert not (await asyncio.wait_for(second, timeout=1)).effective_active
        assert source.closed and session.closed and capture.snapshot.cleanup_debt == 0
        assert source.close_attempts == 1 and live.snapshots.empty()
    finally:
        if not source.native_close.done():
            source.native_close.set_result(None)
        await asyncio.gather(*stops, return_exceptions=True)
        await capture.close()


class _RetryCloseChannel(_CaptureChannel):
    def __init__(self, channel) -> None:
        super().__init__(channel, ("en",))
        self.close_attempts = 0
        self.close_allowed = False

    async def close(self) -> None:
        self.close_attempts += 1
        if not self.close_allowed:
            raise RuntimeError("direct session close unconfirmed")
        await super().close()


@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_unconfirmed_direct_cleanup_prevents_opening_replacement_source(channel):
    live = _RetryCloseChannel(channel)
    replacement = _CaptureChannel(channel, ("en",))
    sources: list[_Source] = []

    def open_source(*_args):
        source = _Source()
        sources.append(source)
        return source

    def acquire(_config):
        return live if len(sources) == 1 else replacement

    capture, config = _capture_for(channel, open_source, acquire)
    try:
        assert (await capture.apply_intent(config, enabled=True)).effective_active
        await sources[0].push(np.full(512, 0.5, dtype=np.float32))
        _, session = await live.next_session()
        assert await session.next_audio() == _pcm(16_384)

        with pytest.raises(RuntimeError, match="close unconfirmed"):
            await capture.apply_intent(config, enabled=False)
        assert sources[0].closed and not live.channel.active
        with pytest.raises(RuntimeError, match="close unconfirmed"):
            await capture.apply_intent(config, enabled=True)
        assert len(sources) == 1 and live.close_attempts == 2

        live.close_allowed = True
        assert (await capture.apply_intent(config, enabled=True)).effective_active
        assert len(sources) == 2 and live.close_attempts == 3 and session.closed
        await sources[1].push(np.full(512, 0.25, dtype=np.float32))
        _, current = await replacement.next_session()
        assert await current.next_audio() == _pcm(8192)
        assert live.snapshots.empty()
    finally:
        live.close_allowed = True
        await capture.close()


@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_shutdown_retries_unconfirmed_direct_close(channel):
    source = _Source()
    live = _RetryCloseChannel(channel)
    capture, config = _capture_for(channel, lambda *_: source, lambda _: live)
    try:
        assert (await capture.apply_intent(config, enabled=True)).effective_active
        await source.push(np.full(512, 0.5, dtype=np.float32))
        _, session = await live.next_session()
        assert await session.next_audio() == _pcm(16_384)
        with pytest.raises(RuntimeError, match="close unconfirmed"):
            await capture.close()
        assert source.closed and not live.channel.active
        assert live.close_attempts == 1
        live.close_allowed = True
        await capture.close()
        assert live.close_attempts == 2 and session.closed
    finally:
        live.close_allowed = True
        await capture.close()
