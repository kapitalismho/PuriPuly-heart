from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from http import HTTPStatus

import pytest
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.stt.backend import (
    PermanentSTTScopedSessionError,
    STTProviderEpochEnded,
    STTProviderTurnTerminal,
    STTScopedWriteFailure,
    STTSessionProjection,
)
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine, STTRecognitionWatchdogs
from puripuly_heart.providers.stt import soniox
from tests.core.test_external_network import certificates as certificates
from tests.core.test_external_network import (
    isolated_network_environment as isolated_network_environment,
)
from tests.core.test_external_network import loopback_websocket_server
from tests.core.test_stt_scoped_engine import segment_events, settings, wait_until
from tests.providers.test_soniox_reuse import _next, _request, _seal

_KEY = "synthetic-soniox-recovery-key"
_FIN = {"text": "<fin>", "is_final": True}


def _engine_watchdogs(_settings) -> STTRecognitionWatchdogs:
    return STTRecognitionWatchdogs(connect_retry_base_s=0.001, connect_retry_max_s=0.002)


@asynccontextmanager
async def _server(
    handler, *, ping_interval=1.0, process_request=None
) -> AsyncIterator[soniox.SonioxRealtimeSTTBackend]:
    async def route(connection):
        assert connection.request.headers["Authorization"] == f"Bearer {_KEY}"
        await handler(connection, endpoint)

    async with serve(
        route, "127.0.0.1", 0, ping_interval=None, process_request=process_request
    ) as server:
        port = server.sockets[0].getsockname()[1]
        endpoint = f"ws://127.0.0.1:{port}"
        yield soniox.SonioxRealtimeSTTBackend(
            api_key=_KEY,
            endpoint=endpoint,
            language_hints=("en",),
            enable_language_identification=True,
            keepalive_interval_s=ping_interval,
        )


async def _start(ws, endpoint, *, token="original"):
    config = json.loads(await ws.recv())
    assert config["enable_reconnect"] is True
    assert "api_key" not in config
    await ws.send(
        json.dumps(
            {
                "type": "reconnect",
                "reconnect_token": token,
                "reconnect_url": f"{endpoint}/resume?opaque=fixture",
            }
        )
    )


async def _send_audio(session, request, payload, sequence):
    await session.send_turn_audio(
        request.identity, payload, payload_sequence=sequence, source_ranges=(), context_only=False
    )


def _token(text, start, end, speaker):
    return {
        "text": text,
        "start_ms": start,
        "end_ms": end,
        "is_final": True,
        "language": "en",
        "speaker": speaker,
    }


async def _result(ws, seq, *tokens):
    await ws.send(json.dumps({"seq": seq, "tokens": tokens}))


async def _request_frame(ws):
    while True:
        frame = await ws.recv()
        if isinstance(frame, bytes):
            return frame
        control = json.loads(frame)
        if control.get("type") != "ping":
            return control
        await ws.send(json.dumps({"type": "pong", "id": control["id"]}))


async def _resumed(ws, last_request, *, token):
    await ws.send(
        json.dumps({"type": "reconnected", "last_request": last_request, "reconnect_token": token})
    )


@pytest.mark.asyncio
async def test_missing_pong_during_audio_replays_only_pending_suffix_and_reuses_stream():
    pending_audio_received = asyncio.Event()
    replayed = asyncio.Event()
    original_closed = asyncio.Event()
    original_close_codes = []
    resumed_close_codes = []
    sent_on_original = []
    received_reconnect = []
    resumed_requests = []

    async def handler(ws, endpoint):
        if ws.request.path == "/":
            await _start(ws, endpoint)
            acknowledged = False
            try:
                while True:
                    frame = await ws.recv()
                    if isinstance(frame, bytes):
                        sent_on_original.append(frame)
                        if len(sent_on_original) == 3:
                            pending_audio_received.set()
                        continue
                    ping = json.loads(frame)
                    pong_id = ping["id"]
                    if pending_audio_received.is_set():
                        pong_id -= 1
                    await ws.send(json.dumps({"type": "pong", "id": pong_id}))
                    if not acknowledged and sent_on_original == [b"accepted"]:
                        await _result(ws, 1, _token("first", 0, 60, "1"))
                        acknowledged = True
            except ConnectionClosed:
                original_close_codes.append(ws.close_code)
                original_closed.set()
            return

        assert ws.request.path == "/resume?opaque=fixture"
        received_reconnect.append(json.loads(await ws.recv()))
        await _resumed(ws, 1, token="rotated")
        resumed_requests.append(await _request_frame(ws))
        resumed_requests.append(await _request_frame(ws))
        replayed.set()
        resumed_requests.append(await _request_frame(ws))
        await _result(ws, 1, _token("duplicate", 0, 60, "6"))
        await _result(ws, 2, _token(" second", 60, 130, "2"), _FIN)
        await ws.wait_closed()
        resumed_close_codes.append(ws.close_code)

    async with _server(handler, ping_interval=0.10) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"accepted", 1)
            first = await _next(session)
            assert first.text == "first"
            for payload in (b"unacknowledged-a", b"unacknowledged-b"):
                await session.send_audio(payload)
            await asyncio.wait_for(pending_audio_received.wait(), timeout=1)
            await asyncio.wait_for(replayed.wait(), timeout=2)
            await asyncio.wait_for(original_closed.wait(), timeout=1)
            await _seal(session, request)
            second, terminal = await _next(session), await _next(session)
            assert second.text == " second"
            assert isinstance(terminal, STTProviderTurnTerminal)
            assert (terminal.identity, terminal.text, terminal.epoch_disposition) == (
                request.identity,
                "first second",
                "reuse",
            )
            assert [
                (run.speaker_id, run.source_start_ms, run.source_end_ms)
                for run in terminal.final_speaker_runs
            ] == [("1", 0, 60), ("2", 60, 130)]
            assert {run.session_scope for run in terminal.final_speaker_runs} == {
                session.speaker_session_scope
            }
            assert [(run.text, run.language) for run in terminal.final_language_runs] == [
                ("first second", "en")
            ]
        finally:
            await session.close()
    assert original_close_codes == [4000]
    assert resumed_close_codes == [1000]
    assert received_reconnect == [
        {"type": "reconnect", "reconnect_token": "original", "last_seq": 1}
    ]
    assert sent_on_original == [b"accepted", b"unacknowledged-a", b"unacknowledged-b"]
    assert resumed_requests == [b"unacknowledged-a", b"unacknowledged-b", {"type": "finalize"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", [True, False])
async def test_lost_finalize_retries_attempt_then_recovers_with_rotating_token(acknowledged):
    attempts = []
    replayed = []

    async def handler(ws, endpoint):
        if ws.request.path == "/":
            await _start(ws, endpoint)
            assert await _request_frame(ws) == b"first"
            await _result(ws, 1, _token("first", 0, 80, "1"))
            assert await _request_frame(ws) == {"type": "finalize"}
            await ws.close(code=1012)
            return

        attempts.append(json.loads(await ws.recv()))
        if len(attempts) == 1:
            await ws.close(code=1012)
            return
        if len(attempts) == 2:
            await _resumed(ws, int(acknowledged) + 1, token="second")
            if not acknowledged:
                replayed.append(await _request_frame(ws))
            await _result(ws, 1, _FIN)
            await _result(ws, 2, _token(" final", 80, 150, "1"), _FIN)
            replayed.append(await _request_frame(ws))
            await ws.close(code=1012)
            return
        await _resumed(ws, 3, token="third")
        replayed.append(await _request_frame(ws))
        await _result(ws, 3, _token("fresh", 190, 310, "1"), _FIN)
        await ws.wait_closed()

    async with _server(handler) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"first", 1)
            assert (await _next(session)).text == "first"
            await _seal(session, request)
            assert (await _next(session)).text == " final"
            terminal = await _next(session)
            assert (terminal.text, terminal.epoch_disposition) == ("first final", "reuse")

            next_request = _request(2)
            await session.begin_turn(next_request)
            await _send_audio(session, next_request, b"later", 1)
            await _seal(session, next_request)
            assert (await _next(session)).text == "fresh"
            next_terminal = await _next(session)
            assert (next_terminal.identity, next_terminal.text) == (next_request.identity, "fresh")
            assert (
                next_terminal.final_speaker_runs[0].session_scope
                == terminal.final_speaker_runs[0].session_scope
            )
        finally:
            await session.close()
    assert [(item["reconnect_token"], item["last_seq"]) for item in attempts] == [
        ("original", 1),
        ("original", 1),
        ("second", 2),
    ]
    expected_replay = [] if acknowledged else [{"type": "finalize"}]
    assert replayed == [*expected_replay, b"later", {"type": "finalize"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interruption", "attempt_count", "outcome", "reason"),
    [
        ("expired", 1, "failed", "soniox_reconnect_refused"),
        ("404", 1, "failed", "soniox_reconnect_refused"),
        ("silence", 2, "failed", "soniox_reconnect_timeout"),
        ("replacement", 1, "cancelled", "provider_replaced"),
        ("flap", 2, "failed", "soniox_reconnect_exhausted"),
    ],
)
async def test_soniox_engine_settles_native_failure_before_fresh_recognition(
    monkeypatch, interruption, attempt_count, outcome, reason
):
    monkeypatch.setattr(soniox, "_RECOVERY_TIMEOUT_S", 0.50)
    monkeypatch.setattr(soniox, "_RECOVERY_ATTEMPT_TIMEOUT_S", 0.32)
    requests = []
    sockets = []
    received = []
    settling = asyncio.Event()
    release_reply = asyncio.Event()
    original_audio = []
    fresh_audio = []
    http_refusals = []

    def process_request(ws, request):
        if interruption == "404" and request.path.startswith("/resume"):
            status = HTTPStatus(int(interruption))
            http_refusals.append(status.value)
            settling.set()
            return ws.respond(status, "Controlled missing resume route")
        return None

    async def handler(ws, endpoint):
        sockets.append(ws)
        if ws.request.path != "/":
            requests.append(json.loads(await ws.recv()))
            settling.set()
            if interruption == "expired":
                await ws.send(json.dumps({"error_type": "reconnect_failed", "error_code": 400}))
            elif interruption == "flap":
                await _resumed(ws, len(original_audio) + 1, token=f"attempt-{len(requests)}")
                await ws.close(code=1012)
            elif interruption == "replacement":
                await release_reply.wait()
                try:
                    await _resumed(ws, len(original_audio) + 1, token="retired")
                    await _result(ws, 1, _token("must not publish", 0, 10, "3"), _FIN)
                except ConnectionClosed:
                    pass
            await ws.wait_closed()
            return

        if len(sockets) == 1:
            await _start(ws, endpoint)
            while isinstance(frame := await _request_frame(ws), bytes):
                original_audio.append(frame)
            assert frame == {"type": "finalize"}
            await ws.close(code=1012)
            return

        assert all(old.close_code is not None for old in sockets[:-1])
        await _start(ws, endpoint, token="fresh")
        while isinstance(frame := await _request_frame(ws), bytes):
            fresh_audio.append(frame)
        assert frame == {"type": "finalize"}
        await _result(ws, 1, _token("fresh phrase", 0, 210, "7"), _FIN)
        await ws.wait_closed()

    async with _server(handler, process_request=process_request) as backend:

        async def factory(_settings, epoch):
            return await backend.open_session(
                projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
            )

        engine = ScopedRecognitionEngine(
            session_factory=factory,
            channel="peer",
            event_sink=received.append,
            watchdog_resolver=_engine_watchdogs,
        )
        ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
        ending = None
        try:
            start, chunk, end = segment_events(ledger, start_sample=0, now=100)
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(chunk)
            ending = asyncio.create_task(engine.handle_owned_vad_event(end))
            await asyncio.wait_for(settling.wait(), timeout=2)
            if interruption == "replacement":
                await engine.abort(reason="provider_replaced")
                release_reply.set()
            await asyncio.wait_for(ending, timeout=2)
            await wait_until(lambda: engine.cleanup_debt == 0, timeout=2)

            start, chunk, end = segment_events(ledger, start_sample=20, now=101)
            start = replace(
                start,
                event=replace(
                    start.event, pre_roll=-start.event.pre_roll, chunk=-start.event.chunk
                ),
            )
            chunk = replace(chunk, event=replace(chunk.event, chunk=-chunk.event.chunk))
            await asyncio.wait_for(engine.handle_owned_vad_event(start), timeout=2)
            await engine.handle_owned_vad_event(chunk)
            await asyncio.wait_for(engine.handle_owned_vad_event(end), timeout=2)
            terminals = [event for event in received if isinstance(event, STTProviderTurnTerminal)]
            assert [(event.outcome, event.text) for event in terminals] == [
                (outcome, ""),
                ("final", "fresh phrase"),
            ]
            assert terminals[0].failure_reason == reason
            if http_refusals:
                assert terminals[0].failure_diagnostics.status_code == http_refusals[0]
                assert terminals[0].failure_retryable is True
            assert (
                terminals[0].identity.provider_epoch_id != terminals[1].identity.provider_epoch_id
            )
            assert terminals[1].identity.segment == start.segment.identity
        finally:
            release_reply.set()
            if ending is not None:
                ending.cancel()
                await asyncio.gather(ending, return_exceptions=True)
            await engine.close()
    assert len(requests) + len(http_refusals) == attempt_count
    assert all(frame["last_seq"] == 0 for frame in requests)
    original_pcm, fresh_pcm = b"".join(original_audio), b"".join(fresh_audio)
    assert len(original_pcm) == len(fresh_pcm) > 0
    assert all(
        int.from_bytes(original_pcm[i : i + 2], "little", signed=True)
        == -int.from_bytes(fresh_pcm[i : i + 2], "little", signed=True)
        for i in range(0, len(original_pcm), 2)
    )
    assert all(ws.close_code is not None for ws in sockets)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limit", "value"), [("_MAX_REPLAY_REQUESTS", 1), ("_MAX_REPLAY_BYTES", 3)]
)
async def test_pong_reclaims_retention_but_unacked_overflow_never_writes_extra_pcm(
    monkeypatch, limit, value
):
    monkeypatch.setattr(soniox, limit, value)
    actual = []

    async def handler(ws, endpoint):
        assert ws.request.path == "/"
        await _start(ws, endpoint)
        acknowledged = False
        async for frame in ws:
            if isinstance(frame, bytes):
                actual.append(frame)
                continue
            if frame == "":
                return
            control = json.loads(frame)
            assert control["type"] == "ping"
            if not acknowledged:
                await ws.send(json.dumps({"type": "pong", "id": control["id"]}))
                if actual == [b"abc"]:
                    await _result(ws, 1, _token("accepted", 0, 100, "1"))
                    acknowledged = True

    async with _server(handler, ping_interval=0.15) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"abc", 1)
            assert (await _next(session)).text == "accepted"
            await _send_audio(session, request, b"def", 2)
            with pytest.raises(STTScopedWriteFailure) as failed:
                await _send_audio(session, request, b"g", 3)
            assert failed.value.terminal.failure_reason == "soniox_replay_buffer_overflow"
            assert failed.value.terminal.failure_retryable is True
            assert await _next(session) == failed.value.terminal
            assert isinstance(await _next(session), STTProviderEpochEnded)
        finally:
            await session.close()
    assert actual == [b"abc", b"def"]


@pytest.mark.asyncio
async def test_ping_failure_reaches_close_before_held_send_and_retains_unconfirmed_socket(
    monkeypatch,
):
    monkeypatch.setattr(soniox, "_RECOVERY_TIMEOUT_S", 0.15)
    writing = asyncio.Event()
    closing = asyncio.Event()
    release = asyncio.Event()
    close_codes = []
    dials = []

    class HeldSocket:
        offered = False

        async def send(self, frame):
            if isinstance(frame, bytes):
                writing.set()
                await release.wait()
                raise ConnectionResetError()

        async def recv(self):
            if not self.offered:
                self.offered = True
                return json.dumps(
                    {
                        "type": "reconnect",
                        "reconnect_url": "wss://example.test/resume",
                        "reconnect_token": "held",
                    }
                )
            await asyncio.Future()

        async def close(self, *, code=1000):
            close_codes.append(code)
            closing.set()
            await release.wait()

    async def connect(url, **_kwargs):
        dials.append(url)
        return HeldSocket()

    monkeypatch.setattr(soniox.network_clients, "external_websocket_connect", connect)
    backend = soniox.SonioxRealtimeSTTBackend(
        api_key=_KEY, endpoint="wss://example.test", language_hints=(), keepalive_interval_s=0.03
    )
    session = await backend.open_session(
        projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
    )
    work = None
    try:
        request = _request(1)
        await session.begin_turn(request)
        work = asyncio.create_task(_send_audio(session, request, b"held", 1))
        await asyncio.wait_for(writing.wait(), timeout=1)
        await asyncio.wait_for(closing.wait(), timeout=1)
        assert not release.is_set() and not work.done()
        with pytest.raises(STTScopedWriteFailure) as failed:
            await asyncio.wait_for(work, timeout=1)
        assert failed.value.terminal.failure_reason == "soniox_reconnect_timeout"
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(session.close(), timeout=0.05)
        assert close_codes == [4000]
        assert dials == ["wss://example.test"]
        assert not release.is_set()
    finally:
        release.set()
        if work is not None:
            await asyncio.gather(work, return_exceptions=True)
        await asyncio.wait_for(session.close(), timeout=1)
    assert close_codes == [4000]


@pytest.mark.asyncio
async def test_failed_audio_receipt_waits_for_physical_replay(monkeypatch):
    reconnect_requested = asyncio.Event()
    reply = asyncio.Event()
    wire = []
    send = ClientConnection.send

    async def fault(connection, message, **kwargs):
        if connection.request.path == "/" and message == b"not-written":
            raise ConnectionResetError()
        return await send(connection, message, **kwargs)

    async def handler(ws, endpoint):
        if ws.request.path == "/":
            await _start(ws, endpoint)
            await ws.wait_closed()
            return
        request = json.loads(await ws.recv())
        assert request == {"type": "reconnect", "reconnect_token": "original", "last_seq": 0}
        reconnect_requested.set()
        await reply.wait()
        await _resumed(ws, 0, token="new")
        wire.append(await _request_frame(ws))
        wire.append(await _request_frame(ws))
        await _result(ws, 1, _token("retained audio", 0, 220, "4"), _FIN)
        await ws.wait_closed()

    monkeypatch.setattr(ClientConnection, "send", fault)
    async with _server(handler) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        work = None
        try:
            await wait_until(lambda: session._reconnect_token is not None)
            request = _request(1)
            await session.begin_turn(request)
            work = asyncio.create_task(_send_audio(session, request, b"not-written", 1))
            await asyncio.wait_for(reconnect_requested.wait(), timeout=1)
            assert not work.done()
            reply.set()
            await asyncio.wait_for(work, timeout=1)
            await _seal(session, request)
            assert (await _next(session)).text == "retained audio"
            terminal = await _next(session)
            assert (terminal.identity, terminal.text) == (request.identity, "retained audio")
        finally:
            reply.set()
            if work is not None:
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
            await session.close()
    assert wire == [b"not-written", {"type": "finalize"}]


@pytest.mark.asyncio
async def test_stream_replaced_notification_does_not_reconnect_or_publish_later_frames():
    sockets = []

    async def handler(ws, endpoint):
        sockets.append(ws)
        await _start(ws, endpoint)
        assert await _request_frame(ws) == b"speech"
        await ws.send(json.dumps({"error_type": "connection_replaced", "error_code": 400}))
        await _result(ws, 1, _token("retired result", 0, 100, "9"), _FIN)
        await ws.wait_closed()

    async with _server(handler) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"speech", 1)
            terminal, epoch = await _next(session), await _next(session)
            assert (terminal.text, terminal.outcome, terminal.failure_retryable) == (
                "",
                "failed",
                True,
            )
            assert isinstance(epoch, STTProviderEpochEnded)
            assert epoch.reason == "soniox_connection_replaced"
        finally:
            await session.close()
        assert [ws.close_code for ws in sockets] == [4000]


@pytest.mark.asyncio
@pytest.mark.parametrize("pong_received", [True, False], ids=["pong-queued", "pong-missing"])
async def test_stalled_projection_handles_pong_or_recovers_without_losing_the_response(
    monkeypatch, pong_received
):
    blocked = asyncio.Event()
    drain = asyncio.Event()
    pong_sent = asyncio.Event()
    resumed = asyncio.Event()
    sockets = []
    emit = soniox._SonioxSession._emit_scoped_token

    async def block_result(session, final_token, *args, **kwargs):
        if final_token.text == "backpressured":
            blocked.set()
            await drain.wait()
        return await emit(session, final_token, *args, **kwargs)

    async def handler(ws, endpoint):
        sockets.append(ws)
        if ws.request.path != "/":
            assert not pong_received
            assert json.loads(await ws.recv()) == {
                "type": "reconnect",
                "reconnect_token": "original",
                "last_seq": 1,
            }
            await _resumed(ws, 1, token="new")
            await _result(ws, 2, _token(" queued", 130, 210, "3"))
            resumed.set()
            assert await _request_frame(ws) == {"type": "finalize"}
            await _result(ws, 3, _FIN)
            await ws.wait_closed()
            return

        await _start(ws, endpoint)
        assert await _request_frame(ws) == b"speech"
        await _result(ws, 1, _token("backpressured", 0, 130, "3"))
        try:
            async for frame in ws:
                if frame == "":
                    return
                payload = json.loads(frame)
                if payload["type"] == "ping":
                    if not pong_sent.is_set():
                        await _result(ws, 2, _token(" queued", 130, 210, "3"))
                        pong_sent.set()
                    if pong_received:
                        await ws.send(json.dumps({"type": "pong", "id": payload["id"]}))
                elif payload["type"] == "finalize":
                    await _result(ws, 3, _FIN)
        except ConnectionClosed:
            pass

    monkeypatch.setattr(soniox._SonioxSession, "_emit_scoped_token", block_result)
    async with _server(handler, ping_interval=0.10) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"speech", 1)
            await asyncio.wait_for(blocked.wait(), timeout=1)
            await asyncio.wait_for(pong_sent.wait(), timeout=1)
            if pong_received:
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(sockets[0].wait_closed(), timeout=0.30)
            else:
                await asyncio.wait_for(resumed.wait(), timeout=1)
            assert not drain.is_set()
            drain.set()
            await _seal(session, request)
            assert [(await _next(session)).text for _ in range(2)] == ["backpressured", " queued"]
            terminal = await _next(session)
            assert (terminal.identity, terminal.text) == (request.identity, "backpressured queued")
        finally:
            drain.set()
            await session.close()
    assert [ws.close_code for ws in sockets] == ([1000] if pong_received else [4000, 1000])


@pytest.mark.asyncio
async def test_stop_retains_socket_acquired_after_dial_cancellation(monkeypatch):
    acquired = asyncio.Event()
    release_dial = asyncio.Event()
    resume_frames = []
    resume_close_codes = []
    connect = soniox.network_clients.external_websocket_connect

    async def delayed_connect(url, **kwargs):
        socket = await connect(url, **kwargs)
        if "/resume?" in url:
            acquired.set()
            while not release_dial.is_set():
                try:
                    await release_dial.wait()
                except asyncio.CancelledError:
                    continue
        return socket

    async def handler(ws, endpoint):
        if ws.request.path == "/":
            await _start(ws, endpoint)
            assert await _request_frame(ws) == b"interrupted"
            await ws.close(code=1012)
            return
        try:
            async for frame in ws:
                resume_frames.append(frame)
        except ConnectionClosed:
            resume_close_codes.append(ws.close_code)

    monkeypatch.setattr(soniox.network_clients, "external_websocket_connect", delayed_connect)
    async with _server(handler) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"interrupted", 1)
            await asyncio.wait_for(acquired.wait(), timeout=1)
            await session.stop()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(session.close(), timeout=0.07)
            assert resume_close_codes == []
        finally:
            release_dial.set()
            await asyncio.wait_for(session.close(), timeout=1)
    assert resume_close_codes == [4000]
    assert resume_frames == []


@pytest.mark.asyncio
async def test_unsequenced_stream_stays_live_during_audio_and_silence_without_replay_limits():
    heartbeat_during_audio = asyncio.Event()
    heartbeat_after_final = asyncio.Event()
    audio_counts = [0]
    sockets = []

    async def handler(ws, _endpoint):
        sockets.append(ws)
        config = json.loads(await ws.recv())
        assert config["enable_reconnect"] is True
        async for frame in ws:
            if isinstance(frame, bytes):
                audio_counts[-1] += 1
                if audio_counts == [1]:
                    await ws.send(json.dumps({"tokens": [_token("first", 0, 80, "1")]}))
                continue
            if frame == "":
                return
            data = json.loads(frame)
            if data["type"] == "ping":
                if audio_counts == [1]:
                    heartbeat_during_audio.set()
                if len(audio_counts) == 2:
                    heartbeat_after_final.set()
                await ws.send(json.dumps({"type": "pong", "id": data["id"]}))
            else:
                assert data["type"] == "finalize"
                tokens = [_FIN] if len(audio_counts) == 1 else [_token("fresh", 80, 150, "1"), _FIN]
                await ws.send(json.dumps({"tokens": tokens}))
                audio_counts.append(0)

    async with _server(handler, ping_interval=0.08) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            first = _request(1)
            await session.begin_turn(first)
            await _send_audio(session, first, b"first", 1)
            assert (await _next(session)).text == "first"
            await asyncio.wait_for(heartbeat_during_audio.wait(), timeout=1)
            for request in range(2, 521):
                await _send_audio(session, first, b"pcm", request)
            await _seal(session, first)
            terminal = await _next(session)
            assert (terminal.identity, terminal.text) == (first.identity, "first")
            await asyncio.wait_for(heartbeat_after_final.wait(), timeout=1)
            second = _request(2)
            await session.begin_turn(second)
            await _send_audio(session, second, b"fresh-pcm", 1)
            await _seal(session, second)
            assert (await _next(session)).text == "fresh"
            terminal = await _next(session)
            assert (terminal.identity, terminal.text) == (second.identity, "fresh")
        finally:
            await session.close()
    assert audio_counts == [520, 1, 0]
    assert [ws.close_code for ws in sockets] == [1000]


@pytest.mark.asyncio
async def test_stop_during_confirmed_takeover_ends_stream_with_normal_close(monkeypatch):
    replay_held = asyncio.Event()
    old_closed = asyncio.Event()
    arrivals = []
    close_codes = []
    send = ClientConnection.send

    async def hold_replay(connection, message, **kwargs):
        if connection.request.path.startswith("/resume") and message == b"second":
            replay_held.set()
            await asyncio.Future()
        await send(connection, message, **kwargs)

    async def handler(ws, endpoint):
        if ws.request.path == "/":
            await _start(ws, endpoint)
            assert await _request_frame(ws) == b"first"
            assert await _request_frame(ws) == b"second"
            await old_closed.wait()
            await ws.close(code=1012)
            return
        assert json.loads(await ws.recv())["type"] == "reconnect"
        await _resumed(ws, 0, token="new")
        async for frame in ws:
            arrivals.append(frame)
        close_codes.append(ws.close_code)

    monkeypatch.setattr(ClientConnection, "send", hold_replay)
    async with _server(handler) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"first", 1)
            await _send_audio(session, request, b"second", 2)
            old_closed.set()
            await asyncio.wait_for(replay_held.wait(), timeout=1)
            await session.stop()
        finally:
            old_closed.set()
            await session.close()
    assert arrivals == [b"first"]
    assert close_codes == [1000]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN])
async def test_resume_only_auth_rejection_still_retires_nonretryably(status):
    denied = []

    def process_request(ws, request):
        if request.path.startswith("/resume"):
            denied.append(request.path)
            return ws.respond(status, "Controlled auth refusal")
        return None

    async def handler(ws, endpoint):
        await _start(ws, endpoint)
        assert await _request_frame(ws) == b"audio"
        await ws.close(code=1012)

    async with _server(handler, process_request=process_request) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"audio", 1)
            terminal = await _next(session)
            assert terminal.failure_reason == "soniox_reconnect_refused"
            assert terminal.failure_diagnostics.status_code == status
            assert terminal.failure_diagnostics.category == "auth"
            assert not terminal.failure_retryable
        finally:
            await session.close()
    assert denied == ["/resume?opaque=fixture"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["start", "verify", "resume", "same-origin"])
async def test_soniox_redirect_policy_at_verified_tls_boundary(certificates, monkeypatch, stage):
    root, _, contexts = certificates
    monkeypatch.setenv("SSL_CERT_FILE", str(root))
    monkeypatch.setenv("NO_PROXY", "localhost")
    options = {"ssl": contexts["valid"], "ping_interval": None}
    target_upgrades = []
    target_frames = []
    redirects = []
    primary = []

    async def target(ws):
        target_upgrades.append(ws.request.headers.get("Authorization"))
        async for frame in ws:
            target_frames.append(frame)

    async def source(ws):
        primary.append(ws.request.path)
        assert ws.request.headers["Authorization"] == f"Bearer {_KEY}"
        await _start(ws, endpoint)
        if stage == "resume":
            assert await _request_frame(ws) == b"possibly-accepted"
            await ws.close(code=1012)
        else:
            assert await _request_frame(ws) == b"healthy"
            await ws.wait_closed()

    def process_request(ws, request):
        is_resume = request.path.startswith("/resume")
        if (is_resume and stage != "resume") or (not is_resume and request.path != "/redirect"):
            return None
        redirects.append(request.path)
        response = ws.respond(HTTPStatus.TEMPORARY_REDIRECT, "Controlled redirect")
        response.headers["Location"] = "/direct" if stage == "same-origin" else target_url
        return response

    async with loopback_websocket_server(target, **options) as sink:
        target_url = f"wss://localhost:{sink.sockets[0].getsockname()[1]}/sink"
        async with loopback_websocket_server(
            source, process_request=process_request, **options
        ) as server:
            endpoint = f"wss://localhost:{server.sockets[0].getsockname()[1]}"
            backend = soniox.SonioxRealtimeSTTBackend(
                api_key=_KEY,
                language_hints=(),
                endpoint=endpoint if stage == "resume" else endpoint + "/redirect",
            )
            if stage == "start":
                with pytest.raises(PermanentSTTScopedSessionError):
                    await backend.open_session()
            elif stage == "verify":
                with pytest.raises(soniox.InvalidHandshake):
                    await backend.verify_api_key(_KEY, endpoint=backend.endpoint)
            else:
                session = await backend.open_session(
                    projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
                )
                try:
                    request = _request(1)
                    await session.begin_turn(request)
                    payload = b"possibly-accepted" if stage == "resume" else b"healthy"
                    await _send_audio(session, request, payload, 1)
                    if stage == "resume":
                        terminal = await _next(session)
                        assert terminal.failure_reason == "soniox_protocol_ambiguity"
                        assert not terminal.failure_retryable
                finally:
                    await session.close()
            assert target_upgrades == target_frames == []

            if stage == "start":
                async with soniox.network_clients.external_websocket_connect(
                    backend.endpoint, additional_headers={"Authorization": f"Bearer {_KEY}"}
                ) as unrestricted:
                    await unrestricted.send("control proves the target accepts verified TLS")
                assert target_upgrades == [None]

    expected_redirect = "/resume?opaque=fixture" if stage == "resume" else "/redirect"
    assert redirects == [expected_redirect] * (2 if stage == "start" else 1)
    assert primary == {"resume": ["/"], "same-origin": ["/direct"]}.get(stage, [])
    assert target_frames == (
        ["control proves the target accepts verified TLS"] if stage == "start" else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "limit"),
    [("_MAX_DEFERRED_RESPONSES", 1), ("_MAX_DEFERRED_RESPONSE_BYTES", 210)],
)
async def test_pong_read_ahead_overflow_is_not_a_transport_reconnect(monkeypatch, name, limit):
    monkeypatch.setattr(soniox, name, limit)
    emit = soniox._SonioxSession._emit_scoped_token
    sockets = []

    async def hold(session, final_token, *args, **kwargs):
        if final_token.text == "hold":
            await asyncio.Future()
        return await emit(session, final_token, *args, **kwargs)

    async def handler(ws, endpoint):
        sockets.append(ws)
        assert ws.request.path == "/"
        await _start(ws, endpoint)
        assert await _request_frame(ws) == b"audio"
        await _result(ws, 1, _token("hold", 0, 100, "1"))
        ping = json.loads(await ws.recv())
        await _result(ws, 2, _token("buffered", 100, 200, "1"))
        await _result(ws, 3, _token("over limit", 200, 300, "1"))
        await ws.send(json.dumps({"type": "pong", "id": ping["id"]}))
        await ws.wait_closed()

    monkeypatch.setattr(soniox._SonioxSession, "_emit_scoped_token", hold)
    async with _server(handler, ping_interval=0.10) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"audio", 1)
            terminal, epoch = await _next(session), await _next(session)
            assert terminal.failure_reason == "soniox_token_buffer_overflow"
            assert terminal.failure_retryable
            assert epoch.reason == terminal.failure_reason
        finally:
            await session.close()
    assert [ws.close_code for ws in sockets] == [1000]


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["refused", "resumed", "revoked", "projection-stalled"])
async def test_already_queued_authoritative_final_precedes_recovery_failure(monkeypatch, recovery):
    blocked = asyncio.Event()
    release_projection = asyncio.Event()
    finalize_written = asyncio.Event()
    disconnect = asyncio.Event()
    resume_requested = asyncio.Event()
    release_refusal = asyncio.Event()
    sessions = []
    sockets = []
    attempts = []
    received = []
    old_pcm = []
    fresh_pcm = []
    emit = soniox._SonioxSession._emit_scoped_token
    seal = soniox._SonioxSession.seal_turn

    async def hold_first_response(session, final_token, *args, **kwargs):
        if final_token.text == "original":
            blocked.set()
            await release_projection.wait()
        return await emit(session, final_token, *args, **kwargs)

    async def observe_finalize_receipt(session, *args, **kwargs):
        await seal(session, *args, **kwargs)
        if session is sessions[0]:
            finalize_written.set()

    async def process_request(ws, request):
        if not request.path.startswith("/resume"):
            return None
        attempts.append(request.path)
        resume_requested.set()
        if recovery == "resumed":
            return None
        if recovery == "revoked":
            await release_refusal.wait()
        return ws.respond(HTTPStatus.GONE, "Controlled resume expiry")

    async def handler(ws, endpoint):
        sockets.append(ws)
        if len(sockets) == 1:
            await _start(ws, endpoint)
            while isinstance(frame := await _request_frame(ws), bytes):
                old_pcm.append(frame)
                if len(old_pcm) == 1:
                    await _result(ws, 1, _token("original", 0, 100, "1"))
            assert frame == {"type": "finalize"}
            await finalize_written.wait()
            await _result(ws, 2, _token(" tail", 100, 230, "1"), _FIN)
            await disconnect.wait()
            await ws.close(code=1012)
            return

        if recovery == "resumed":
            assert json.loads(await ws.recv()) == {
                "type": "reconnect",
                "reconnect_token": "original",
                "last_seq": 1,
            }
            await _resumed(ws, len(old_pcm) + 1, token="resumed")
            await _result(ws, 2, _token("must not reappear", 100, 230, "1"), _FIN)
            next_seq = 3
        else:
            assert ws.request.path == "/"
            assert sockets[0].close_code == 1012
            await _start(ws, endpoint, token="fresh")
            next_seq = 1

        while isinstance(frame := await _request_frame(ws), bytes):
            fresh_pcm.append(frame)
        assert frame == {"type": "finalize"}
        await _result(ws, next_seq, _token("fresh", 260, 360, "1"), _FIN)
        await ws.wait_closed()

    monkeypatch.setattr(soniox._SonioxSession, "_emit_scoped_token", hold_first_response)
    monkeypatch.setattr(soniox._SonioxSession, "seal_turn", observe_finalize_receipt)
    async with _server(handler, ping_interval=0.10, process_request=process_request) as backend:

        async def factory(_settings, epoch):
            session = await backend.open_session(
                projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
            )
            sessions.append(session)
            return session

        engine = ScopedRecognitionEngine(
            session_factory=factory,
            channel="peer",
            event_sink=received.append,
            watchdog_resolver=_engine_watchdogs,
        )
        ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
        ending = None
        try:
            start, chunk, end = segment_events(ledger, start_sample=0, now=100)
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(chunk)
            await asyncio.wait_for(blocked.wait(), timeout=1)
            ending = asyncio.create_task(engine.handle_owned_vad_event(end))
            await asyncio.wait_for(finalize_written.wait(), timeout=1)
            await wait_until(lambda: bool(sessions[0]._deferred_responses))
            disconnect.set()
            await asyncio.wait_for(resume_requested.wait(), timeout=1)
            if recovery == "revoked":
                await engine.abort(reason="provider_replaced")
                release_refusal.set()
            if recovery != "projection-stalled":
                release_projection.set()
            await asyncio.wait_for(ending, timeout=1)
            assert release_projection.is_set() == (recovery != "projection-stalled")
            if recovery != "resumed":
                await wait_until(lambda: engine.cleanup_debt == 0, timeout=2)

            start, chunk, end = segment_events(ledger, start_sample=20, now=101)
            start = replace(
                start,
                event=replace(
                    start.event, pre_roll=-start.event.pre_roll, chunk=-start.event.chunk
                ),
            )
            chunk = replace(chunk, event=replace(chunk.event, chunk=-chunk.event.chunk))
            await asyncio.wait_for(engine.handle_owned_vad_event(start), timeout=2)
            await engine.handle_owned_vad_event(chunk)
            await asyncio.wait_for(engine.handle_owned_vad_event(end), timeout=2)
            first, fresh = [
                event for event in received if isinstance(event, STTProviderTurnTerminal)
            ]
            assert (fresh.outcome, fresh.text, fresh.text_authority) == (
                "final",
                "fresh",
                "authoritative",
            )
            assert fresh.identity.segment == start.segment.identity
            assert (first.identity.provider_epoch_id == fresh.identity.provider_epoch_id) == (
                recovery == "resumed"
            )
            if recovery == "revoked":
                assert (first.outcome, first.text) == ("cancelled", "")
            elif recovery == "projection-stalled":
                assert (first.outcome, first.failure_reason) == (
                    "failed",
                    "soniox_reconnect_refused",
                )
            else:
                assert (first.outcome, first.text, first.text_authority) == (
                    "final",
                    "original tail",
                    "authoritative",
                )
                assert first.provenance[-1].barrier == "manual_finalize"
            if recovery in {"revoked", "projection-stalled"}:
                assert all(
                    not getattr(event, "text", "")
                    for event in received
                    if getattr(event, "identity", None) == first.identity
                )
            assert all("must not reappear" not in getattr(event, "text", "") for event in received)
        finally:
            release_projection.set()
            release_refusal.set()
            disconnect.set()
            if ending is not None:
                ending.cancel()
                await asyncio.gather(ending, return_exceptions=True)
            await engine.close()

    assert attempts == ["/resume?opaque=fixture"]
    assert len(sockets) == 2
    original, fresh = b"".join(old_pcm), b"".join(fresh_pcm)
    assert len(original) == len(fresh) > 0
    assert all(
        int.from_bytes(original[i : i + 2], "little", signed=True)
        == -int.from_bytes(fresh[i : i + 2], "little", signed=True)
        for i in range(0, len(original), 2)
    )


async def test_command_receives_failure_without_resuming_or_replaying_after_disconnect():
    paths = []

    async def handler(ws, endpoint):
        paths.append(ws.request.path)
        assert json.loads(await ws.recv())["enable_reconnect"] is False
        assert await _request_frame(ws) == b"command audio"
        await _result(ws, 1, _token("prefix", 0, 60, "1"))
        await ws.close(code=1012)

    async with _server(handler) as backend:
        session = await backend.open_session(
            projection=STTSessionProjection("scoped", "epoch-1", command=True)
        )
        try:
            request = _request(1)
            await session.begin_turn(request)
            await _send_audio(session, request, b"command audio", 1)
            while not isinstance(event := await _next(session), STTProviderTurnTerminal):
                pass
            assert event.identity == request.identity and event.text_authority != "authoritative"
        finally:
            await session.close()
    assert paths == ["/"]
