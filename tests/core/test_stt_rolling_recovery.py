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
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
from puripuly_heart.core.stt.backend import (
    STTChannelAvailability,
    STTProviderEpochEnded,
    STTProviderInputTerminal,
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
from puripuly_heart.providers.stt import gemini_transcribe, sdk_network
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend
from tests.core.test_external_network import (
    certificates as certificates,
)
from tests.core.test_external_network import (
    isolated_network_environment as isolated_network_environment,
)
from tests.core.test_external_network import loopback_websocket_server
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


def _engine(rolling, attempted_turns, failures, channel, **options):
    async def open_session(_settings, epoch):
        return await rolling.open_session(projection=STTSessionProjection("scoped", epoch))

    return ScopedRecognitionEngine(
        session_factory=open_session,
        backend_close=rolling.close,
        channel=channel,
        event_sink=attempted_turns.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _: watchdogs(readiness_timeout_s=0.5, final_timeout_s=0.5),
        **options,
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


@pytest.mark.parametrize("handoff", ["direct", "multi-hop", "new-capture-epoch", "cancelled"])
async def test_independent_rolling_failure_keeps_turn_standby_and_rejects_old_stream_pcm(
    monkeypatch, handoff
):
    multi_hop = handoff != "direct"
    cloud = _CloudWires(monkeypatch, scribe_open_failures=int(multi_hop))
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
            *((cloud.definition(_SCRIBE),) if multi_hop else ()),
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
        initial_dials = [_SCRIBE] if multi_hop else []
        await engine.handle_stream_input(stream_input(ledger, 108, 110))
        assert cloud.attempts == initial_dials
        await engine.handle_stream_input(stream_input(ledger, 107, 108, speech_observed=True))
        assert cloud.attempts == initial_dials
        await engine.handle_stream_input(stream_input(ledger, 110, 114, speech_observed=True))
        standby = _SCRIBE if multi_hop else _DEEPGRAM
        preopened_dials = [*initial_dials, standby]
        assert cloud.attempts == preopened_dials and cloud.pcm(standby) == b""
        if multi_hop:
            scribe = cloud.wire(_SCRIBE)
            cloud.fail(scribe, "quota_exceeded", None)
            await wait_until(
                lambda: any(
                    isinstance(event, STTProviderEpochEnded)
                    and event.reason == "scribe_quota_exceeded"
                    for event in events
                )
            )
            assert rolling.status(_SCRIBE).state is RollingProviderState.FREE_QUOTA_EXHAUSTED
            assert scribe.sent == []
            await engine.handle_stream_input(stream_input(ledger, 110, 114, speech_observed=True))
            assert cloud.attempts == preopened_dials
        if handoff == "cancelled":
            await engine.abort(reason="cancelled")
        reset = handoff in {"new-capture-epoch", "cancelled"}
        prefix = (0.7, 0.7) if reset else (0.4, 0.4)
        fresh = _new_turn(
            ledger,
            first_sample=110,
            pre_roll=(*prefix, 0.5, 0.5),
            content=(0.6,) * 4,
            capture_epoch=2 if handoff == "new-capture-epoch" else 1,
        )
        fresh_task = asyncio.create_task(_deliver(engine, fresh))
        await wait_until(lambda: cloud.wires[_DEEPGRAM] and cloud.commits(_DEEPGRAM) == 1)
        expected_prefix = prefix if reset else ()
        assert cloud.pcm(_DEEPGRAM) == _pcm(*expected_prefix, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6)
        cloud.final(cloud.wire(_DEEPGRAM), "fresh standby result")
        await fresh_task
        await wait_until(lambda: len(_finals(events)) == 1)
        result = _finals(events)[0]
        assert (result.text, result.identity.segment, result.identity.recognizer_id) == (
            "fresh standby result",
            fresh[0].segment.identity,
            _DEEPGRAM.value,
        )
        dials = [*preopened_dials, _DEEPGRAM] if multi_hop else preopened_dials
        assert cloud.attempts == dials and len(connections) == 1
        assert not any(isinstance(event, STTRecognitionUnitTerminal) for event in events)
        assert not failures
    finally:
        if fresh_task is not None and not fresh_task.done():
            fresh_task.cancel()
            await asyncio.gather(fresh_task, return_exceptions=True)
        await engine.close()


@pytest.mark.parametrize(
    "member, standby_status, standby_state",
    [
        (_DEEPGRAM, None, None),
        (_GEMINI, None, None),
        (_GEMINI, 402, RollingProviderState.FREE_QUOTA_EXHAUSTED),
        (_DEEPGRAM, 401, RollingProviderState.AUTH_FAILED),
    ],
    ids=["deepgram-only", "gemini-only", "deepgram-credit-excluded", "gemini-auth-excluded"],
)
async def test_rolling_ambiguous_payment_readiness_recovers_after_bounded_attempts(
    member, standby_status, standby_state, certificates, monkeypatch, caplog
):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    standby = _GEMINI if member is _DEEPGRAM else _DEEPGRAM
    attempts = []
    wire = []
    rejected = True

    def provider(request):
        return _DEEPGRAM if request.path.startswith("/v1/listen?") else _GEMINI

    def process_request(connection, request):
        selected = provider(request)
        attempts.append(selected)
        if selected is standby:
            body = (
                {"err_code": "ASR_PAYMENT_REQUIRED"}
                if selected is _DEEPGRAM
                else {"error": {"status": "UNAUTHENTICATED"}}
            )
            return connection.respond(standby_status, json.dumps(body))
        if rejected:
            return connection.respond(
                402, json.dumps({"err_code": "unknown-origin", "detail": "PRIVATE_PAYMENT_BODY"})
            )
        return None

    async def handler(socket):
        assert provider(socket.request) is member
        if member is _DEEPGRAM:
            wire.append(await socket.recv())
            wire.append(json.loads(await socket.recv()))
            await socket.send(
                _installed_callback_payload(
                    {
                        "alternatives": [
                            {"transcript": "fresh recovery", "confidence": 1, "words": []}
                        ]
                    },
                    finalize=True,
                )
            )
        else:
            setup = json.loads(await socket.recv())["setup"]
            assert setup["model"] == "models/gemini-3.5-transcribe-live"
            await socket.send(json.dumps({"setupComplete": {}}))
            audio = json.loads(await socket.recv())["realtime_input"]["audio"]["data"]
            wire.append(base64.b64decode(audio))
            wire.append(json.loads(await socket.recv())["realtime_input"])
            await socket.send(
                json.dumps(
                    {
                        "serverContent": {
                            "inputTranscription": {"text": "fresh recovery", "finished": True}
                        }
                    }
                )
            )
        await socket.wait_closed()

    def member_definition(selected, backend):
        return RollingProviderDefinition(selected, lambda: backend, lambda: True)

    definitions = {
        _DEEPGRAM: member_definition(
            _DEEPGRAM, DeepgramRealtimeSTTBackend(api_key="controlled-key", language="en")
        ),
        _GEMINI: member_definition(
            _GEMINI, gemini_transcribe.GeminiTranscribeSTTBackend(api_key="controlled-key")
        ),
    }
    selected = (member,) if standby_status is None else (member, standby)
    rolling = RollingSTTBackend(tuple(definitions[name] for name in selected), channel="peer")
    events = []
    failures = []
    clock = 0.0
    engine = _engine(rolling, events, failures, "peer", monotonic_clock=lambda: clock)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("rolling_free"))
    async with loopback_websocket_server(
        handler, ssl=contexts["valid"], process_request=process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            sdk_network, "_DEEPGRAM_LISTEN_URL", f"wss://localhost:{port}/v1/listen"
        )
        create_client = gemini_transcribe._create_genai_client_sync

        def local_client(api_key, options):
            options.base_url = f"https://localhost:{port}"
            return create_client(api_key, options)

        monkeypatch.setattr(gemini_transcribe, "_create_genai_client_sync", local_client)
        try:
            first = _new_turn(ledger, first_sample=100, content=(0.2,) * 4)
            await _deliver(engine, first)
            expected_attempts = [member] * 3
            if standby_status is not None:
                expected_attempts.insert(int(member is _GEMINI), standby)
                assert rolling.status(standby).state is standby_state
            assert attempts == expected_attempts
            assert not wire
            response = rolling.status(member)
            assert response.state is RollingProviderState.AVAILABLE
            assert (
                response.last_failure_diagnostics.status_code,
                response.last_failure_diagnostics.category,
            ) == (402, "unknown")
            failure = next(event for event in events if isinstance(event, STTProviderTurnTerminal))
            assert failure.identity.segment == first[0].segment.identity
            assert failure.outcome == "failed"
            assert failure.channel_availability is STTChannelAvailability.RECOVERING
            assert failure.failure_diagnostics.category == "unknown"
            readiness = [
                record[0]
                for log in caplog.records
                if (record := getattr(log, DIAGNOSTIC_RECORD_ATTRIBUTE, None))
                and record[0].fields.get("provider") == "rolling_free"
                and record[0].operation == "readiness"
                and record[0].causes
            ]
            assert len(readiness) >= 3
            assert all(
                payload.category == "unknown"
                and payload.status_code is None
                and any(
                    cause.category == "unknown"
                    and cause.status_code == 402
                    and cause.fields.get("provider") == member.value
                    for cause in payload.causes
                )
                for payload in readiness
            )
            assert "PRIVATE_PAYMENT_BODY" not in repr(readiness) + caplog.text

            rejected = False
            during_cooldown = _new_turn(ledger, first_sample=110, content=(0.3,) * 4)
            await _deliver(engine, during_cooldown)
            assert attempts == expected_attempts and not wire and not failures
            clock = 1.0
            fresh = _new_turn(ledger, first_sample=120, content=(0.6,) * 4)
            await _deliver(engine, fresh)
            await wait_until(
                lambda: (
                    any(isinstance(event, STTRecognitionUnitTerminal) for event in events)
                    if member is _GEMINI
                    else bool(_finals(events))
                )
            )
            assert attempts == [*expected_attempts, member]
            if member is _GEMINI:
                assert wire == [_pcm(*(0.6,) * 4), {"audioStreamEnd": True}]
                submitted = [
                    event for event in events if isinstance(event, STTProviderInputTerminal)
                ]
                assert [(event.identity.segment, event.outcome) for event in submitted] == [
                    (fresh[0].segment.identity, "submitted")
                ]
                final = [
                    event.unit for event in events if isinstance(event, STTRecognitionUnitTerminal)
                ]
                assert [(event.text, event.identity.stream.recognizer_id) for event in final] == [
                    ("fresh recovery", member.value)
                ]
            else:
                assert wire == [_pcm(*(0.6,) * 4), {"type": "Finalize"}]
                assert [(event.text, event.identity.segment) for event in _finals(events)] == [
                    ("fresh recovery", fresh[0].segment.identity)
                ]
            assert not failures
        finally:
            await engine.close()
