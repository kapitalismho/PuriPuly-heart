from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedOK

from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.stt.backend import (
    STTProviderEpochEnded,
    STTProviderTurnTerminal,
    STTSessionProjection,
)
from puripuly_heart.core.stt.custom import CustomSTTConfigurationError
from puripuly_heart.core.stt.custom_connection import RealtimePCM, validate_custom_stt_connection
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine, STTRecognitionWatchdogs
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart
from puripuly_heart.providers.stt.custom import CustomSTTBackend, _StreamingOpenAIRealtimeSession
from tests.providers.test_custom_stt import SCOPED_PROJECTION, _FakeWebSocket, _scoped_request

_FINAL = "conversation.item.input_audio_transcription.completed"
_COMMITTED = "input_audio_buffer.committed"


def _settings(endpoint, *, profile="official"):
    return dict(
        mode="realtime",
        compatibility="openai_realtime",
        realtime_profile=profile,
        endpoint=endpoint,
        model="synthetic-model",
    )


async def _seal(session, order=1):
    turn = _scoped_request(order)
    await session.begin_turn(turn)
    await session.send_turn_audio(
        turn.identity, bytes(6400), payload_sequence=1, source_ranges=(), context_only=False
    )
    await session.seal_turn(
        turn.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=224,
    )
    return turn.identity


def test_realtime_pcm_causal_chunks_match_one_shot_and_continuous_speech_band_signal():
    def signal(t):
        tones = sum(
            amplitude * np.sin(2 * np.pi * frequency * t)
            for frequency, amplitude in ((330, 0.45), (1150, 0.28), (2900, 0.18))
        )
        return (0.8 + 0.15 * np.cos(2 * np.pi * 3 * t)) * tones

    sample_count = 12013
    source = np.round(32767 * signal(np.arange(sample_count) / 16000)).astype("<i2")
    source_pcm = source.tobytes()
    whole = RealtimePCM(16000, 24000).convert(source_pcm)
    stream = RealtimePCM(16000, 24000)
    sizes = (1, 1, 5, 13, 320, 7, 2, 381, 97, 33)
    offset = 0
    wire_count = 0
    chunks = []
    while offset < sample_count:
        end = min(offset + sizes[len(chunks) % len(sizes)], sample_count)
        output = stream.convert(source_pcm[2 * offset : 2 * end])
        assert output and len(output) % 2 == 0
        chunks.append(output)
        wire_count += len(output) // 2
        assert wire_count == (3 * end + 1) // 2
        offset = end
    assert b"".join(chunks) == whole
    converted = np.frombuffer(whole, dtype="<i2") / 32767
    wire_time = np.maximum(np.arange(wire_count) - 1, 0) / 24000
    expected = signal(wire_time)
    assert np.linalg.norm(converted - expected) / np.linalg.norm(expected) < 0.07
    assert np.max(np.abs(converted)) == pytest.approx(np.max(np.abs(expected)), rel=0.05)
    assert 0 <= 2 * len(converted) - 3 * sample_count <= 1

    for prefix in (b"\x00\x00", b"\xff\x7f", b"\x00\x80"):
        stream.reset()
        assert stream.convert(prefix) == prefix * 2
        changing_sample = b"\x00\x80" if prefix != b"\x00\x80" else b"\xff\x7f"
        assert stream.convert(changing_sample) != prefix


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [24000, 48000])
async def test_official_native_pcm_rate_and_unsupported_rates_agree_before_connect(rate):
    sockets = []

    async def connect(*_, **__):
        ws = _FakeWebSocket([json.dumps({"type": "session.updated"})], hang=True)
        sockets.append(ws)
        return ws

    options = _settings("ws://rate.invalid/v1") | dict(
        sample_rate_hz=rate, websocket_connect=connect
    )
    if rate != 24000:
        assert (await validate_custom_stt_connection(**options)).status == "compatibility_mismatch"
        backend = CustomSTTBackend(**options)
        try:
            with pytest.raises(CustomSTTConfigurationError, match="16 or 24 kHz"):
                await backend.open_session(projection=SCOPED_PROJECTION)
        finally:
            await backend.close()
        assert sockets == []
        return

    class CompletingSocket(_FakeWebSocket):
        async def send(self, payload, *, text=None):
            await super().send(payload, text=text)
            if json.loads(payload)["type"] == "input_audio_buffer.commit":
                await self.push(json.dumps({"type": _COMMITTED, "item_id": "native"}))
                await self.push(
                    json.dumps({"type": _FINAL, "item_id": "native", "transcript": "final"})
                )

    async def complete(*_, **__):
        ws = CompletingSocket([json.dumps({"type": "session.updated"})], hang=True)
        sockets.append(ws)
        return ws

    options["websocket_connect"] = complete
    assert (await validate_custom_stt_connection(**options)).status == "ready"
    backend = CustomSTTBackend(**options)
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    try:
        identity = await _seal(session)
        terminal = await asyncio.wait_for(anext(session.turn_events()), 1)
        assert (terminal.identity, terminal.text) == (identity, "final")
        assert [base64.b64decode(json.loads(socket.sent[1])["audio"]) for socket in sockets] == [
            bytes(9600),
            bytes(6400),
        ]
    finally:
        await session.close()
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["commit", "cancel", "fail-append"])
async def test_actual_scoped_owner_counts_only_written_realtime_pcm(action, monkeypatch, caplog):
    allow_events = asyncio.Event()
    if action != "fail-append":
        allow_events.set()
    original_events = _StreamingOpenAIRealtimeSession.turn_events

    async def gated_events(self):
        await allow_events.wait()
        async for event in original_events(self):
            yield event

    monkeypatch.setattr(_StreamingOpenAIRealtimeSession, "turn_events", gated_events)
    attempted_appends = []

    class Socket(_FakeWebSocket):
        async def send(self, payload, *, text=None):
            event = json.loads(payload)
            if event["type"] == "input_audio_buffer.append":
                attempted_appends.append(base64.b64decode(event["audio"]))
                if action == "fail-append":
                    raise OSError(10054, "controlled write failure")
            await super().send(payload, text=text)
            if event["type"] == "input_audio_buffer.commit":
                await self.push(json.dumps({"type": _COMMITTED, "item_id": "accepted"}))
                await self.push(
                    json.dumps({"type": _FINAL, "item_id": "accepted", "transcript": "spoken"})
                )

    ws = Socket([json.dumps({"type": "session.updated"})], hang=True)

    async def connect(*_, **__):
        return ws

    backend = CustomSTTBackend(**_settings("http://127.0.0.1:1"), websocket_connect=connect)
    emitted = []

    async def open_session(_, epoch_id):
        return await backend.open_session(projection=STTSessionProjection("scoped", epoch_id))

    engine = ScopedRecognitionEngine(
        session_factory=open_session,
        event_sink=emitted.append,
        watchdog_resolver=lambda _: STTRecognitionWatchdogs(
            readiness_timeout_s=1, write_timeout_s=1, final_timeout_s=1
        ),
    )
    settings = replace(_scoped_request().settings, provider_id="custom_realtime")
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings)
    segment_id = uuid4()
    sample_count = 3200 if action == "fail-append" else 1
    start = ledger.observe_vad_event(
        SpeechStart(
            segment_id, np.empty(0, dtype=np.float32), np.full(sample_count, 0.25, dtype=np.float32)
        ),
        now_monotonic_s=1.0,
    )
    end = ledger.observe_vad_event(SpeechEnd(segment_id), now_monotonic_s=1.3)
    with caplog.at_level(logging.INFO, logger="puripuly_heart.core.stt.scoped_engine"):
        try:
            await asyncio.wait_for(engine.handle_owned_vad_event(start), 1)
            if action == "fail-append":
                assert len(attempted_appends) == 1
                assert [json.loads(packet)["type"] for packet in ws.sent] == ["session.update"]
                assert not any(
                    "payload_received" in record.getMessage() for record in caplog.records
                )
                allow_events.set()
                await asyncio.wait_for(engine.handle_owned_vad_event(end), 1)
            else:
                assert [json.loads(packet)["type"] for packet in ws.sent] == [
                    "session.update",
                    "input_audio_buffer.append",
                ]
                assert attempted_appends == [b"\x00\x20" * 2]
                if action == "commit":
                    await asyncio.wait_for(engine.handle_owned_vad_event(end), 1)
                    assert [json.loads(packet)["type"] for packet in ws.sent] == [
                        "session.update",
                        "input_audio_buffer.append",
                        "input_audio_buffer.commit",
                    ]
                else:
                    await asyncio.wait_for(engine.abort(), 1)
        finally:
            allow_events.set()
            await engine.close()
            await backend.close()
    assert ws.closed
    records = [
        dict(part.split("=", 1) for part in record.getMessage().split()[2:])
        for record in caplog.records
        if record.getMessage().startswith("[Recognition] terminal ")
    ]
    assert len(records) == 1 and records[0]["utterance_id"] == str(segment_id)
    expected = {
        "commit": ("final", "1", "1"),
        "cancel": ("cancelled", "1", "1"),
        "fail-append": ("failed", "0", "0"),
    }
    assert (
        tuple(records[0][name] for name in ("outcome", "successful_payloads", "successful_samples"))
        == expected[action]
    )
    if action == "cancel":
        assert [json.loads(packet)["type"] for packet in ws.sent] == [
            "session.update",
            "input_audio_buffer.append",
        ]
    if action == "fail-append":
        assert records[0]["cause"] == "audio_write_failed"
    if action == "commit":
        assert [event.text for event in emitted if isinstance(event, STTProviderTurnTerminal)] == [
            "spoken"
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["legacy", "official"])
@pytest.mark.parametrize("route", ["validation", "runtime"])
async def test_realtime_uses_correct_item_and_equivalent_legacy_event_ids(profile, route):
    async def handler(ws):
        await ws.recv()
        await ws.send(json.dumps({"type": "session.updated"}))
        order = 0
        async for packet in ws:
            if json.loads(packet)["type"] != "input_audio_buffer.commit":
                continue
            order += 1
            if order == 1:
                messages = [
                    {"type": _COMMITTED, "item": {"id": 7}},
                    {"type": _FINAL, "item_id": 8, "event_id": 5, "transcript": "wrong item"},
                    {"type": _FINAL, "item_id": 7, "event_id": 6, "transcript": "numeric result"},
                ]
                if profile == "official":
                    messages.extend(
                        [
                            {"type": _COMMITTED, "item_id": "seven"},
                            {
                                "type": _FINAL,
                                "item_id": "seven",
                                "event_id": "final-seven",
                                "transcript": "official result",
                            },
                        ]
                    )
            else:
                messages = [
                    {"type": _COMMITTED, "item_id": "new"},
                    {
                        "type": _FINAL,
                        "item_id": "new",
                        "event_id": "6",
                        "transcript": "late duplicate event",
                    },
                    {"type": _FINAL, "item_id": "new", "event_id": 9, "transcript": "fresh result"},
                ]
            try:
                for message in messages:
                    await ws.send(json.dumps(message))
            except ConnectionClosedOK:
                break

    async with serve(handler, "127.0.0.1", 0) as server:
        options = _settings(
            f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", profile=profile
        )
        if route == "validation":
            validation = await asyncio.wait_for(validate_custom_stt_connection(**options), 1)
            assert validation.status == "ready"
            return
        backend = CustomSTTBackend(**options)
        session = await backend.open_session(projection=SCOPED_PROJECTION)
        try:
            stream = session.turn_events()
            identity = await _seal(session)
            first = await asyncio.wait_for(anext(stream), 1)
            assert first.identity == identity
            if profile == "legacy":
                assert (
                    first.text,
                    first.provenance[0].native_item_id,
                    first.provenance[0].native_event_id,
                ) == ("numeric result", "7", "6")
                successor = await _seal(session, order=2)
                second = await asyncio.wait_for(anext(stream), 1)
                assert (second.identity, second.text, second.provenance[0].native_event_id) == (
                    successor,
                    "fresh result",
                    "9",
                )
            else:
                assert (first.text, first.provenance[0].native_item_id) == (
                    "official result",
                    "seven",
                )
        finally:
            await session.close()
            await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["utf8-bytes", "candidate-count", "omit-unknown-fields"])
@pytest.mark.parametrize("route", ["validation", "runtime"])
async def test_unbound_finals_share_byte_and_count_limits_in_validator_and_runtime(limit, route):
    count = 9 if limit == "candidate-count" else 4
    text = "漫" * 100000 if limit == "utf8-bytes" else "right result"
    final = {"type": _FINAL, "content_index": 0, "transcript": text}
    if limit == "omit-unknown-fields":
        final["unknown"] = [{"unneeded": "x" * 300000}]

    async def handler(ws):
        await ws.recv()
        await ws.send(json.dumps({"type": "session.updated"}))
        async for packet in ws:
            if json.loads(packet)["type"] == "input_audio_buffer.commit":
                try:
                    for index in range(count):
                        await ws.send(
                            json.dumps(final | {"item_id": f"item-{index}"}, ensure_ascii=False)
                        )
                    await ws.send(json.dumps({"type": _COMMITTED, "item_id": "item-0"}))
                except ConnectionClosedOK:
                    return

    accepted = limit == "omit-unknown-fields"
    async with serve(handler, "127.0.0.1", 0) as server:
        options = _settings(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        if route == "validation":
            validation = await asyncio.wait_for(validate_custom_stt_connection(**options), 1)
            assert validation.status == ("ready" if accepted else "compatibility_mismatch")
            return
        backend = CustomSTTBackend(**options)
        session = await backend.open_session(projection=SCOPED_PROJECTION)
        try:
            identity = await _seal(session)
            stream = session.turn_events()
            terminal = await asyncio.wait_for(anext(stream), 1)
            assert isinstance(terminal, STTProviderTurnTerminal) and terminal.identity == identity
            if accepted:
                assert (terminal.outcome, terminal.text) == ("final", "right result")
            else:
                assert (terminal.outcome, terminal.text, terminal.failure_reason) == (
                    "failed",
                    "",
                    "provider_protocol_error",
                )
                assert isinstance(await asyncio.wait_for(anext(stream), 1), STTProviderEpochEnded)
        finally:
            await session.close()
            await backend.close()
