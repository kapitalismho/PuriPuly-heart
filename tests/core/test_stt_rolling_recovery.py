from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest
from deepgram.listen.v1.socket_client import AsyncV1SocketClient
from google.genai.errors import ClientError

from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.core.audio.format import float32_to_pcm16le_bytes
from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.stt.backend import (
    STTChannelAvailability,
    STTProviderEpochEnded,
    STTProviderTurnTerminal,
    STTRecognitionUnitTerminal,
    STTSessionProjection,
)
from puripuly_heart.core.stt.rolling import (
    RollingProviderDefinition,
    RollingProviderState,
    RollingSTTBackend,
)
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart
from puripuly_heart.providers.stt import sdk_network
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend
from tests.core.test_stt_scoped_engine import settings, span, stream_input, wait_until, watchdogs
from tests.helpers.scoped_provider_sessions import (
    FakeScribeWebSocket,
    _gemini_message,
    _gemini_session,
)
from tests.providers.test_deepgram_reuse import _installed_callback_payload, _InstalledSdkWire

_SCRIBE = STTProviderName.ELEVENLABS_SCRIBE
_DEEPGRAM = STTProviderName.DEEPGRAM
_GEMINI = STTProviderName.GEMINI_TRANSCRIBE


def _samples(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _pcm(*values: float) -> bytes:
    return float32_to_pcm16le_bytes(_samples(*values))


def _new_turn(ledger, *, first_sample, content, pre_roll=(), capture_epoch=1):
    identity = uuid4()
    now = asyncio.get_running_loop().time()
    return (
        ledger.observe_vad_event(
            SpeechStart(
                identity,
                _samples(*pre_roll),
                _samples(*content),
                pre_roll_capture=(
                    (
                        replace(
                            span(1, first_sample - len(pre_roll), first_sample),
                            capture_epoch=capture_epoch,
                        ),
                    )
                    if pre_roll
                    else ()
                ),
                chunk_capture=(
                    replace(
                        span(2, first_sample, first_sample + len(content)),
                        capture_epoch=capture_epoch,
                    ),
                ),
            ),
            now_monotonic_s=now,
        ),
        ledger.observe_vad_event(
            SpeechEnd(identity, trailing_silence_ms=500, reason="silence"),
            now_monotonic_s=now + 0.001,
        ),
    )


class _CloudWires:
    def __init__(self, monkeypatch, *, scribe_open_failures=0, deepgram_open_failures=0):
        self.attempts = []
        self.wires = {_SCRIBE: [], _DEEPGRAM: []}

        async def connect_scribe(_url, *, additional_headers):
            self.attempts.append(_SCRIBE)
            if self.attempts.count(_SCRIBE) <= scribe_open_failures:
                raise ConnectionError("controlled Scribe handshake failure")
            socket = FakeScribeWebSocket()
            self.wires[_SCRIBE].append(socket)
            return socket

        @asynccontextmanager
        async def connect_deepgram(_key, **_options):
            self.attempts.append(_DEEPGRAM)
            if self.attempts.count(_DEEPGRAM) <= deepgram_open_failures:
                raise ConnectionError("controlled Deepgram handshake failure")
            wire = _InstalledSdkWire()
            self.wires[_DEEPGRAM].append(wire)
            try:
                yield AsyncV1SocketClient(websocket=wire)
            finally:
                await wire.close()

        monkeypatch.setattr(sdk_network, "deepgram_listen_connect", connect_deepgram)
        self.backends = {
            _SCRIBE: ElevenLabsScribeSTTBackend(
                api_key="controlled", language_code="en", websocket_factory=connect_scribe
            ),
            _DEEPGRAM: DeepgramRealtimeSTTBackend(api_key="controlled", language="en"),
        }

    def definition(self, member):
        return RollingProviderDefinition(member, lambda: self.backends[member], lambda: True)

    def wire(self, member):
        return self.wires[member][-1]

    def pcm(self, member):
        wire = self.wire(member)
        if member is _SCRIBE:
            return b"".join(base64.b64decode(frame["audio_base_64"]) for frame in wire.sent)
        return b"".join(frame for frame in wire.writes if isinstance(frame, bytes))

    def commits(self, member):
        wire = self.wire(member)
        if member is _SCRIBE:
            return wire.commits
        return sum(
            json.loads(frame)["type"] == "Finalize"
            for frame in wire.writes
            if isinstance(frame, str)
        )

    @staticmethod
    def final(wire, text):
        if isinstance(wire, FakeScribeWebSocket):
            wire.push("committed_transcript", text=text)
        else:
            wire.messages.put_nowait(
                _installed_callback_payload(
                    {"alternatives": [{"transcript": text, "confidence": 1, "words": []}]},
                    finalize=True,
                )
            )

    @staticmethod
    def fail(wire, code, status):
        if isinstance(wire, FakeScribeWebSocket):
            wire.push(code, error="PRIVATE_MEMBER_FAILURE")
        else:
            wire.messages.put_nowait(
                json.dumps(
                    {
                        "type": "Error",
                        "variant": "ServiceError",
                        "err_code": code,
                        "description": "PRIVATE_MEMBER_FAILURE",
                        "status_code": status,
                    }
                )
            )


def _engine(rolling, attempted_turns, failures, channel):
    async def open_session(_settings, epoch):
        return await rolling.open_session(projection=STTSessionProjection("scoped", epoch))

    return ScopedRecognitionEngine(
        session_factory=open_session,
        backend_close=rolling.close,
        channel=channel,
        event_sink=attempted_turns.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _: watchdogs(readiness_timeout_s=0.5, final_timeout_s=0.5),
    )


async def _deliver(engine, events):
    for event in events:
        await engine.handle_owned_vad_event(event)


def _finals(events):
    return [
        event
        for event in events
        if isinstance(event, STTProviderTurnTerminal) and event.outcome == "final"
    ]


@pytest.mark.parametrize(
    "primary, phase, code, status, state, channel, mode",
    [
        (_SCRIBE, "idle", "auth_error", None, "auth_failed", "self", "standby"),
        (_SCRIBE, "after_pcm", "quota_exceeded", None, "free_quota_exhausted", "peer", "standby"),
        (
            _DEEPGRAM,
            "idle",
            "ASR_PAYMENT_REQUIRED",
            None,
            "free_quota_exhausted",
            "peer",
            "standby",
        ),
        (_DEEPGRAM, "after_pcm", "INVALID_AUTH", None, "auth_failed", "self", "standby"),
        (_DEEPGRAM, "after_pcm", "FUTURE_ERROR", 402, "available", "self", "standby"),
        (_SCRIBE, "after_pcm", "rate_limited", None, "available", "peer", "same_member"),
        (_SCRIBE, "after_pcm", "quota_exceeded", None, "free_quota_exhausted", "self", "budget"),
        (_SCRIBE, "idle", "auth_error", None, "auth_failed", "self", "excluded"),
        (_SCRIBE, "after_pcm", "auth_error", None, "auth_failed", "peer", "new_epoch"),
    ],
)
async def test_rolling_scoped_channel_recovers_on_fresh_turn_only(
    monkeypatch, primary, phase, code, status, state, channel, mode
):
    cloud = _CloudWires(
        monkeypatch,
        scribe_open_failures=2 if mode == "budget" else int(primary is _DEEPGRAM),
        deepgram_open_failures=2 if mode == "budget" else 0,
    )
    standby = _DEEPGRAM if primary is _SCRIBE else _SCRIBE
    definitions = [cloud.definition(primary)]
    if mode != "excluded":
        definitions.append(cloud.definition(standby))
    rolling = RollingSTTBackend(tuple(definitions), channel=channel)
    events = []
    failures = []
    engine = _engine(rolling, events, failures, channel)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("rolling_free"))
    initial = _new_turn(ledger, first_sample=100, content=(0.2,) * 4)
    speaking = asyncio.create_task(_deliver(engine, initial))
    fresh_task = None
    try:
        await wait_until(
            lambda: speaking.done() or (cloud.wires[primary] and cloud.commits(primary) == 1)
        )
        if speaking.done():
            await speaking
        assert cloud.wires[primary] and cloud.commits(primary) == 1
        retired = cloud.wire(primary)
        assert cloud.pcm(primary) == _pcm(*((0.2,) * 4))
        if phase == "idle":
            cloud.final(retired, "initial complete")
            await speaking
            await wait_until(lambda: len(_finals(events)) == 1)
        cloud.fail(retired, code, status)
        cloud.final(retired, "late retired result")
        if phase == "idle":
            await wait_until(
                lambda: any(isinstance(event, STTProviderEpochEnded) for event in events)
            )
        else:
            await speaking
            await wait_until(
                lambda: any(
                    isinstance(event, STTProviderTurnTerminal) and event.outcome == "failed"
                    for event in events
                )
            )
            failed = next(event for event in events if isinstance(event, STTProviderTurnTerminal))
            assert failed.identity.segment == initial[0].segment.identity
            assert (
                failed.failure_diagnostics.category
                == {
                    "auth_failed": "auth",
                    "free_quota_exhausted": "quota",
                    "available": "unknown" if status == 402 else "rate_limit",
                }[state]
            )
            assert "PRIVATE_MEMBER_FAILURE" not in repr(failed.failure_diagnostics)
        assert rolling.status(primary).state is RollingProviderState(state)
        initial_attempts = [_SCRIBE, _DEEPGRAM] if primary is _DEEPGRAM else [_SCRIBE]
        if mode == "budget":
            initial_attempts = [_SCRIBE, _DEEPGRAM] * 2 + [_SCRIBE]
        assert cloud.attempts == initial_attempts

        fresh = _new_turn(
            ledger,
            first_sample=106,
            content=(0.6,) * 4,
            pre_roll=(0.2, 0.2, 0.5, 0.5),
            capture_epoch=2 if mode == "new_epoch" else 1,
        )
        if mode in {"excluded", "budget"}:
            await _deliver(engine, fresh)
            assert len(failures) == 1
            if mode == "budget":
                assert rolling.status(standby).state is RollingProviderState.AVAILABLE
            assert cloud.attempts == initial_attempts
            assert len(_finals(events)) == (phase == "idle")
            return

        successor = primary if mode == "same_member" else standby
        fresh_task = asyncio.create_task(_deliver(engine, fresh))
        await wait_until(
            lambda: bool(cloud.wires[successor])
            and cloud.wire(successor) is not retired
            and cloud.commits(successor) == 1
        )
        prefix = () if phase == "after_pcm" and mode == "standby" else (0.2, 0.2)
        assert cloud.pcm(successor) == _pcm(*prefix, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6)
        cloud.final(cloud.wire(successor), "fresh result")
        await fresh_task
        await wait_until(lambda: len(_finals(events)) == (2 if phase == "idle" else 1))
        result = _finals(events)[-1]
        assert (result.text, result.identity.segment, result.identity.recognizer_id) == (
            "fresh result",
            fresh[0].segment.identity,
            successor.value,
        )
        assert cloud.attempts == [*initial_attempts, successor]
        assert not failures
    finally:
        for task in (speaking, fresh_task):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await engine.close()


async def test_independent_rolling_failure_keeps_turn_standby_and_rejects_old_stream_pcm(
    monkeypatch,
):
    cloud = _CloudWires(monkeypatch)
    connections = []

    class GeminiBackend:
        async def open_session(self, *, projection):
            session, live = await _gemini_session(epoch=projection.provider_epoch_id)
            connections.append(live)
            return session

    rolling = RollingSTTBackend(
        (
            RollingProviderDefinition(_GEMINI, GeminiBackend, lambda: True),
            cloud.definition(_DEEPGRAM),
        ),
        channel="peer",
    )
    events = []
    failures = []
    engine = _engine(rolling, events, failures, "peer")
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("rolling_free"))
    first = _new_turn(ledger, first_sample=100, content=(0.2,) * 4)
    fresh_task = None
    try:
        await _deliver(engine, first)
        old = connections[0]
        await engine.handle_stream_input(stream_input(ledger, 104, 108, speech_observed=True))
        assert b"".join(frame["audio"]["data"] for frame in old.sent if "audio" in frame) == _pcm(
            0.2, 0.2, 0.2, 0.2, 0.4, 0.4, 0.4, 0.4
        )
        old.push(ClientError(403, {"error": {"status": "PERMISSION_DENIED"}}))
        old.push(_gemini_message(final="late old stream"))
        await wait_until(lambda: any(isinstance(event, STTProviderEpochEnded) for event in events))
        ended = next(event for event in events if isinstance(event, STTProviderEpochEnded))
        assert ended.channel_availability is STTChannelAvailability.RECOVERING
        assert rolling.status(_GEMINI).state is RollingProviderState.AUTH_FAILED
        await engine.handle_stream_input(stream_input(ledger, 108, 110))
        assert cloud.attempts == []
        await engine.handle_stream_input(stream_input(ledger, 107, 108, speech_observed=True))
        assert cloud.attempts == []
        await engine.handle_stream_input(stream_input(ledger, 110, 114, speech_observed=True))
        assert cloud.attempts == [_DEEPGRAM] and cloud.pcm(_DEEPGRAM) == b""
        fresh = _new_turn(
            ledger,
            first_sample=110,
            pre_roll=(0.4, 0.4, 0.5, 0.5),
            content=(0.6,) * 4,
        )
        fresh_task = asyncio.create_task(_deliver(engine, fresh))
        await wait_until(lambda: cloud.commits(_DEEPGRAM) == 1)
        assert cloud.pcm(_DEEPGRAM) == _pcm(0.5, 0.5, 0.6, 0.6, 0.6, 0.6)
        cloud.final(cloud.wire(_DEEPGRAM), "fresh standby result")
        await fresh_task
        await wait_until(lambda: len(_finals(events)) == 1)
        result = _finals(events)[0]
        assert (result.text, result.identity.segment, result.identity.recognizer_id) == (
            "fresh standby result",
            fresh[0].segment.identity,
            _DEEPGRAM.value,
        )
        assert cloud.attempts == [_DEEPGRAM] and len(connections) == 1
        assert not any(isinstance(event, STTRecognitionUnitTerminal) for event in events)
        assert not failures
    finally:
        if fresh_task is not None and not fresh_task.done():
            fresh_task.cancel()
            await asyncio.gather(fresh_task, return_exceptions=True)
        await engine.close()
