from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import pytest
from websockets.asyncio.server import serve

from puripuly_heart.core.audio.ownership import (
    AudioSegmentIdentity,
    AudioSegmentSettingsSnapshot,
)
from puripuly_heart.core.stt.backend import (
    STTProviderEpochEnded,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTScopedTurnSession,
    STTScopedWriteFailure,
    STTSessionProjection,
)
from puripuly_heart.core.stt.custom import (
    CUSTOM_STT_VALIDATION_AUTH_FAILURE,
    CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH,
    CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE,
    CUSTOM_STT_VALIDATION_READY,
    CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED,
    CUSTOM_STT_VALIDATION_UNREACHABLE,
    CustomSTTConfigurationError,
    classify_http_failure,
    sanitize_custom_stt_text,
    sanitize_endpoint_for_display,
)
from puripuly_heart.core.stt.custom_connection import (
    pcm16le_to_wav,
    validate_custom_stt_connection,
)
from puripuly_heart.providers.stt import custom as custom_module
from puripuly_heart.providers.stt.custom import (
    CustomSTTBackend,
    _StreamingOpenAIRealtimeSession,
)

SCOPED_PROJECTION = STTSessionProjection(mode="scoped", provider_epoch_id="epoch-1")


class _FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self) -> object:
        if isinstance(self._payload, str):
            raise ValueError("not json")
        return self._payload


class _FakeAsyncClient:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.closed = False

    async def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        return await self._handler(url, **kwargs)

    async def aclose(self) -> None:
        self.closed = True

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


class _FakeWebSocket:
    def __init__(self, messages: list[object], *, hang: bool = False) -> None:
        self.sent: list[str | bytes] = []
        self._messages = list(messages)
        self._hang = hang
        self._closed = asyncio.Event()
        self._available = asyncio.Event()
        self.closed = False

    async def send(self, payload: str | bytes, *, text: bool | None = None) -> None:
        assert text is True or (text is None and isinstance(payload, str))
        self.sent.append(payload)

    def __aiter__(self) -> _FakeWebSocket:
        return self

    async def __anext__(self) -> object:
        if self._messages:
            return self._messages.pop(0)
        if self._hang:
            while not self._messages and not self.closed:
                self._available.clear()
                await self._available.wait()
            if self._messages:
                return self._messages.pop(0)
        raise StopAsyncIteration

    async def recv(self) -> object:
        if not self._messages:
            raise TimeoutError("no message")
        return self._messages.pop(0)

    async def close(self) -> None:
        self.closed = True
        self._closed.set()
        self._available.set()

    async def push(self, message: object) -> None:
        self._messages.append(message)
        self._available.set()


def _backend(**kwargs: Any) -> CustomSTTBackend:
    values = {
        "mode": "offline",
        "compatibility": "openai_transcription",
        "endpoint": "http://127.0.0.1:8000",
        "model": "whisper-1",
        "api_key": "sk-secret-value",
        "source_language": "en",
    }
    values.update(kwargs)
    return CustomSTTBackend(**values)


def _scoped_request(
    order: int = 1,
    *,
    channel: str = "peer",
    provider_epoch_id: str = "epoch-1",
) -> STTProviderTurnRequest:
    identity = STTProviderTurnIdentity(
        segment=AudioSegmentIdentity(
            activation_generation=1,
            segment_order=order,
            segment_id=uuid4(),
            capture_epoch=1,
        ),
        provider_epoch_id=provider_epoch_id,
        provider_turn_id=f"turn-{order}",
    )
    return STTProviderTurnRequest(
        identity=identity,
        settings=AudioSegmentSettingsSnapshot(
            provider_id="custom",
            provider_signature=("custom",),
            runtime_signature=("custom",),
            source_mode="desktop",
            source_language="en",
            expected_languages=("en",),
            target_sample_rate_hz=16000,
            vad_speech_threshold=0.4,
            vad_hangover_ms=800,
            vad_pre_roll_ms=500,
        ),
        channel=channel,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_scoped_offline_seal_dispatches_http_and_reports_error_distinct_from_empty(
    monkeypatch: pytest.MonkeyPatch,
    channel: str,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def success(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        started.set()
        await release.wait()
        return _FakeResponse(200, {"text": "same same"})

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(success))
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(channel=channel)
    await session.begin_turn(request)
    await session.send_turn_audio(
        request.identity,
        b"\x00\x00" * 160,
        payload_sequence=1,
        source_ranges=(),
        context_only=False,
    )
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    release.set()
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert isinstance(terminal, STTProviderTurnTerminal)
    assert terminal.outcome == "final"
    assert terminal.text == "same same"
    await session.close()

    async def failure(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        return _FakeResponse(500, {"error": "no"})

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(failure))
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(2)
    await session.begin_turn(request)
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "failed"
    assert terminal.text == ""
    assert terminal.failure_reason is not None
    await session.close()

    async def empty(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        return _FakeResponse(200, {"text": " "})

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(empty))
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(3)
    await session.begin_turn(request)
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "empty"
    assert terminal.text_authority == "authoritative"
    await session.close()

    async def transport_eof(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        raise httpx.ReadError("unexpected EOF")

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(transport_eof))
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(4)
    await session.begin_turn(request)
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "failed"
    assert terminal.failure_reason == CUSTOM_STT_VALIDATION_UNREACHABLE
    await session.close()

    never = asyncio.Event()

    async def hanging(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        await never.wait()
        raise AssertionError

    monkeypatch.setattr(custom_module, "_OFFLINE_TOTAL_TIMEOUT_S", 0.01)
    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(hanging))
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(5)
    await session.begin_turn(request)
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    with pytest.raises(RuntimeError, match="already sealed"):
        await session.seal_turn(
            request.identity,
            sealed_content_ranges=(),
            seal_reason="duplicate",
            observed_trailing_silence_ms=800,
        )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "failed"
    assert terminal.failure_reason == "offline_total_timeout"
    await session.close()


@pytest.mark.asyncio
async def test_scoped_offline_cancel_keeps_successor_wav_fresh() -> None:
    request_started = asyncio.Event()
    request_cancelled = asyncio.Event()
    wavs: list[bytes] = []

    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        wavs.append(kwargs["files"]["file"][1])
        if len(wavs) == 1:
            request_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                request_cancelled.set()
                return _FakeResponse(200, {"text": "stale"})
        return _FakeResponse(200, {"text": "fresh"})

    async def submit(
        session: STTScopedTurnSession, request: STTProviderTurnRequest, chunks: tuple[bytes, ...]
    ) -> None:
        await session.begin_turn(request)
        for sequence, chunk in enumerate(chunks, start=1):
            await session.send_turn_audio(
                request.identity,
                chunk,
                payload_sequence=sequence,
                source_ranges=(),
                context_only=sequence == 1 and len(chunks) > 1,
            )
        await session.seal_turn(
            request.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=800,
        )

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(handler))
    first_session = await backend.open_session(projection=SCOPED_PROJECTION)
    assert isinstance(first_session, STTScopedTurnSession)
    first_request = _scoped_request()
    first_audio = (b"\x01\x80" * 160, b"\xff\x7f" * 320)
    first_events = first_session.turn_events()
    try:
        await submit(first_session, first_request, first_audio)
        await asyncio.wait_for(request_started.wait(), timeout=1)
        await first_session.abort_turn(first_request.identity, reason="toggle_off")
        terminal = await asyncio.wait_for(anext(first_events), timeout=1)
        assert isinstance(terminal, STTProviderTurnTerminal)
        assert (terminal.identity, terminal.outcome, terminal.text) == (
            first_request.identity,
            "cancelled",
            "",
        )
        ended = await asyncio.wait_for(anext(first_events), timeout=1)
        assert isinstance(ended, STTProviderEpochEnded)
        assert (ended.provider_epoch_id, ended.reason) == ("epoch-1", "toggle_off")
        await asyncio.wait_for(request_cancelled.wait(), timeout=1)
    finally:
        await first_session.close()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(first_events), timeout=1)

    successor = await backend.open_session(
        projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-2")
    )
    assert isinstance(successor, STTScopedTurnSession)
    successor_request = _scoped_request(2, provider_epoch_id="epoch-2")
    successor_audio = b"\x60\x00" * 240
    try:
        await submit(successor, successor_request, (successor_audio,))
        final = await asyncio.wait_for(anext(successor.turn_events()), timeout=1)
        assert isinstance(final, STTProviderTurnTerminal)
        assert (final.identity, final.outcome, final.text) == (
            successor_request.identity,
            "final",
            "fresh",
        )
    finally:
        await successor.close()
    assert wavs == [
        pcm16le_to_wav(b"".join(first_audio), sample_rate_hz=16000),
        pcm16le_to_wav(successor_audio, sample_rate_hz=16000),
    ]


@pytest.mark.asyncio
async def test_realtime_self_projection_keeps_turn_detection_null_and_scoped_guard_rejects_nonnull() -> (
    None
):
    ws = _FakeWebSocket([], hang=True)

    async def connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        return ws

    backend = _backend(
        mode="realtime",
        compatibility="openai_realtime",
        websocket_connect=connect,
        extra={"turn_detection": {"type": "server_vad"}},
    )
    session = await backend.open_session()
    assert json.loads(ws.sent[0])["session"]["turn_detection"] is None
    await session.close()

    guarded = _StreamingOpenAIRealtimeSession(
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        api_key="sk-secret-value",
        source_language="en",
        sample_rate_hz=16000,
        extra={"turn_detection": {"type": "server_vad"}},
        projection=SCOPED_PROJECTION,
    )
    with pytest.raises(CustomSTTConfigurationError, match="turn_detection=null"):
        await guarded.begin_turn(_scoped_request())


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_realtime_scoped_commit_uses_native_item_and_ignores_duplicate_final(
    channel: str,
) -> None:
    committed = json.dumps(
        {
            "type": "input_audio_buffer.committed",
            "event_id": "commit-event-1",
            "item_id": "item-1",
        }
    )
    final = json.dumps(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": "event-1",
            "item_id": "item-1",
            "transcript": "same same",
        }
    )
    ws = _FakeWebSocket([], hang=True)
    session = _StreamingOpenAIRealtimeSession(
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        api_key="sk-secret-value",
        source_language="en",
        sample_rate_hz=16000,
        extra={},
        projection=SCOPED_PROJECTION,
    )
    session._ws = ws
    session._recv_task = asyncio.create_task(session._receive_loop())
    request = _scoped_request(channel=channel)
    await session.begin_turn(request)
    await session.send_turn_audio(
        request.identity,
        b"\x00\x00" * 160,
        payload_sequence=1,
        source_ranges=(),
        context_only=False,
    )
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    await ws.push(committed)
    await ws.push(final)
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "final"
    assert terminal.text == "same same"
    assert terminal.provenance[0].native_item_id == "item-1"

    second = _scoped_request(2)
    await session.begin_turn(second)
    await session.seal_turn(
        second.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    await ws.push(final)
    await ws.push(
        json.dumps(
            {
                "type": "input_audio_buffer.committed",
                "event_id": "commit-event-2",
                "item_id": "item-2",
            }
        )
    )
    await ws.push(
        json.dumps(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": "event-2",
                "item_id": "item-2",
                "transcript": "same same",
            }
        )
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.identity == second.identity
    assert terminal.text == "same same"
    assert terminal.provenance[0].native_item_id == "item-2"
    assert session._event_projection.scoped_event_depth == 0
    await session.close()


@pytest.mark.asyncio
async def test_realtime_unkeyed_late_a_cannot_terminalize_queued_b() -> None:
    ws = _FakeWebSocket([], hang=True)
    session = _StreamingOpenAIRealtimeSession(
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        api_key="sk-secret-value",
        source_language="en",
        sample_rate_hz=16000,
        extra={},
        projection=SCOPED_PROJECTION,
    )
    session._ws = ws
    session._recv_task = asyncio.create_task(session._receive_loop())
    first = _scoped_request(1)
    await session.begin_turn(first)
    await session.seal_turn(
        first.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    await ws.push(json.dumps({"type": "input_audio_buffer.committed", "item_id": "item-a"}))
    await ws.push(
        json.dumps(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "item-a",
                "transcript": "first",
            }
        )
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "final"

    second = _scoped_request(2)
    await session.begin_turn(second)
    await session.seal_turn(
        second.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    await ws.push(json.dumps({"type": "input_audio_buffer.committed", "item_id": "item-b"}))
    await ws.push(
        json.dumps(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "late-a-text",
            }
        )
    )
    stream = session.turn_events()
    terminal = await asyncio.wait_for(stream.__anext__(), timeout=1)
    ended = await asyncio.wait_for(stream.__anext__(), timeout=1)
    assert terminal.identity == second.identity
    assert terminal.outcome == "failed"
    assert terminal.text == ""
    assert terminal.failure_reason == "ambiguous_unkeyed_terminal"
    assert terminal.epoch_disposition == "retire"
    assert isinstance(ended, STTProviderEpochEnded)
    await session.close()


@pytest.mark.asyncio
async def test_realtime_unkeyed_unsolicited_duplicate_retires_before_b() -> None:
    ws = _FakeWebSocket([], hang=True)
    session = _StreamingOpenAIRealtimeSession(
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        api_key="sk-secret-value",
        source_language="en",
        sample_rate_hz=16000,
        extra={},
        projection=SCOPED_PROJECTION,
    )
    session._ws = ws
    session._recv_task = asyncio.create_task(session._receive_loop())
    first = _scoped_request(1)
    await session.begin_turn(first)
    await session.seal_turn(
        first.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    await ws.push(json.dumps({"type": "input_audio_buffer.committed", "item_id": "item-a"}))
    await ws.push(
        json.dumps(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "item-a",
                "transcript": "same same",
            }
        )
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "final"
    await ws.push(
        json.dumps(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "same same",
            }
        )
    )
    ended = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert isinstance(ended, STTProviderEpochEnded)
    assert ended.reason == "ambiguous_unkeyed_terminal"
    with pytest.raises(RuntimeError, match="epoch is retired"):
        await session.begin_turn(_scoped_request(2))
    await session.close()


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (
            [
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "transcript": " ",
                    }
                )
            ],
            "empty",
        ),
        (
            [
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.failed",
                    }
                )
            ],
            "failed",
        ),
        ([json.dumps({"type": "error", "error": {"message": "runtime"}})], "failed"),
        ([], "failed"),
    ],
    ids=["empty", "native-failed", "error-event", "eof"],
)
@pytest.mark.asyncio
async def test_realtime_scoped_terminal_matrix(
    messages: list[object],
    expected: str,
) -> None:
    session = _StreamingOpenAIRealtimeSession(
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        api_key="sk-secret-value",
        source_language="en",
        sample_rate_hz=16000,
        extra={},
        projection=SCOPED_PROJECTION,
    )
    session._ws = _FakeWebSocket(messages)
    request = _scoped_request()
    await session.begin_turn(request)
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    await session._receive_loop()
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == expected
    assert terminal.epoch_disposition == "retire"
    if expected == "empty":
        with pytest.raises(RuntimeError, match="epoch is retired"):
            await session.begin_turn(_scoped_request(2))
    await session.close()


@pytest.mark.asyncio
async def test_realtime_scoped_timeout_retires_before_another_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(custom_module, "_STREAM_FINAL_TIMEOUT_S", 0.01)
    ws = _FakeWebSocket([], hang=True)
    session = _StreamingOpenAIRealtimeSession(
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        api_key="sk-secret-value",
        source_language="en",
        sample_rate_hz=16000,
        extra={},
        projection=SCOPED_PROJECTION,
    )
    session._ws = ws
    request = _scoped_request()
    await session.begin_turn(request)
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "failed"
    assert terminal.failure_reason == "final_timeout"
    assert terminal.epoch_disposition == "retire"
    with pytest.raises(RuntimeError, match="unavailable"):
        await session.begin_turn(_scoped_request(2))


@pytest.mark.asyncio
async def test_offline_session_emits_one_final_transcript() -> None:
    captured: dict[str, Any] = {}

    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        captured["data"] = kwargs.get("data")
        captured["files"] = kwargs.get("files")
        return _FakeResponse(200, {"text": "hello there"})

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(handler))
    session = await backend.open_session()
    await session.send_audio(b"\x00\x00" * 160)
    await session.on_speech_end()
    event = await anext(session.events())
    await session.close()

    assert event.is_final is True
    assert event.text == "hello there"
    assert captured["url"].endswith("/v1/audio/transcriptions")
    assert captured["data"]["model"] == "whisper-1"
    assert captured["data"]["language"] == "en"
    assert captured["headers"]["Authorization"] == "Bearer sk-secret-value"


@pytest.mark.asyncio
async def test_offline_session_preserves_utterance_order() -> None:
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    pcm = (b"\x10\x00" * 80, b"\x20\x00" * 160, b"\x30\x00" * 240)
    wavs: list[bytes] = []

    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        wavs.append(kwargs["files"]["file"][1])
        index = len(wavs)
        if index == 1:
            first_started.set()
            await release_first.wait()
        return _FakeResponse(200, {"text": str(index)})

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(handler))
    session = await backend.open_session()
    try:
        await session.send_audio(pcm[0])
        async with asyncio.TaskGroup() as boundaries:
            boundaries.create_task(session.on_speech_end())
            await asyncio.wait_for(first_started.wait(), timeout=1)
            await session.send_audio(pcm[1])
            boundaries.create_task(session.on_speech_end())
            await asyncio.sleep(0)
            await session.send_audio(pcm[2])
            release_first.set()
        await session.on_speech_end()
        events = session.events()
        transcripts = [await asyncio.wait_for(anext(events), timeout=1) for _ in pcm]
        assert [(event.text, event.is_final) for event in transcripts] == [
            ("1", True),
            ("2", True),
            ("3", True),
        ]
    finally:
        await session.close()
    assert wavs == [pcm16le_to_wav(chunk, sample_rate_hz=16000) for chunk in pcm]


@pytest.mark.asyncio
async def test_offline_empty_result_still_finalizes() -> None:
    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        return _FakeResponse(200, {"text": "   "})

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(handler))
    session = await backend.open_session()
    await session.send_audio(b"\x00\x00" * 80)
    await session.on_speech_end()
    event = await anext(session.events())
    await session.close()

    assert event.is_final is True
    assert event.text == ""


@pytest.mark.asyncio
async def test_offline_failure_does_not_leak_secret_and_next_utterance_progresses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    responses = [
        _FakeResponse(401, {"error": "invalid sk-secret-value PRIVATE_CUSTOM_BODY"}),
        _FakeResponse(200, {"text": "valid successor"}),
    ]
    calls = []

    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        calls.append((url, kwargs))
        return responses.pop(0)

    backend = _backend(http_client_factory=lambda **_: _FakeAsyncClient(handler))
    session = await backend.open_session()
    try:
        await session.send_audio(b"\x00\x00" * 80)
        await session.on_speech_end()
        failed = await asyncio.wait_for(anext(session.events()), timeout=1)
        assert failed.is_final is True
        assert failed.text == ""
        assert len(calls) == 1
        assert caplog.records
        for record in caplog.records:
            rendered = record.getMessage() + repr(record.args) + repr(record.exc_info)
            assert "sk-secret-value" not in rendered
            assert "PRIVATE_CUSTOM_BODY" not in rendered

        await session.send_audio(b"\x00\x40" * 80)
        await session.on_speech_end()
        recovered = await asyncio.wait_for(anext(session.events()), timeout=1)
        assert (recovered.is_final, recovered.text) == (True, "valid successor")
        assert len(calls) == 2
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_offline_session_merges_extra_into_form_and_query() -> None:
    captured: dict[str, Any] = {}

    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        captured["url"] = url
        captured["data"] = kwargs.get("data")
        return _FakeResponse(200, {"text": "hello there"})

    backend = _backend(
        http_client_factory=lambda **_: _FakeAsyncClient(handler),
        extra={"prompt": "custom hint", "max_tokens": 32},
    )
    session = await backend.open_session()
    await session.send_audio(b"\x00\x00" * 160)
    await session.on_speech_end()
    event = await anext(session.events())
    await session.close()

    assert event.text == "hello there"
    assert captured["data"]["prompt"] == "custom hint"
    assert captured["data"]["max_tokens"] == "32"
    assert "prompt=" in captured["url"]


@pytest.mark.asyncio
async def test_realtime_session_appends_extra_query_params() -> None:
    ws = _FakeWebSocket(
        [
            json.dumps({"type": "session.updated"}),
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "text": "hello",
                }
            ),
        ],
        hang=True,
    )

    async def connect(url: str, **kwargs: object) -> _FakeWebSocket:
        captured["url"] = url
        _ = kwargs
        return ws

    captured: dict[str, Any] = {}
    backend = CustomSTTBackend(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="http://127.0.0.1:8000",
        model="gpt-4o-mini-transcribe",
        extra={"model": "speaches-model", "language": "en"},
        websocket_connect=connect,
    )
    session = await backend.open_session()
    await session.send_audio(b"\x00\x00" * 80)
    await session.on_speech_end()
    event = await anext(session.events())
    await session.close()

    assert event.text == "hello"
    assert captured["url"].startswith("ws://127.0.0.1:8000/v1/realtime?")
    assert "model=speaches-model" in captured["url"]
    assert "language=en" in captured["url"]


@pytest.mark.asyncio
async def test_realtime_validation_with_extra_model_query() -> None:
    ws = _FakeWebSocket([json.dumps({"type": "session.updated"})])

    async def connect(url: str, **kwargs: object) -> _FakeWebSocket:
        captured["url"] = url
        _ = kwargs
        return ws

    captured: dict[str, Any] = {}
    result = await validate_custom_stt_connection(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="http://127.0.0.1:8000",
        model="gpt-4o-mini-transcribe",
        extra={"model": "speaches-model"},
        websocket_connect=connect,
    )
    assert result.status == CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED
    assert "model=speaches-model" in captured["url"]


def test_normalize_custom_stt_extra_rejects_secrets_and_reserved() -> None:
    from puripuly_heart.core.stt.custom import normalize_custom_stt_extra

    assert normalize_custom_stt_extra(None) == {}
    assert normalize_custom_stt_extra({"prompt": "x", "num": 3}) == {"prompt": "x", "num": 3}
    with pytest.raises(Exception):
        normalize_custom_stt_extra({"api_key": "secret"})
    with pytest.raises(Exception):
        normalize_custom_stt_extra({"file": "x"})


@pytest.mark.asyncio
async def test_offline_validation_sends_extra_form_fields() -> None:
    captured: dict[str, Any] = {}

    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        captured["data"] = kwargs.get("data")
        captured["url"] = url
        return _FakeResponse(200, {"text": ""})

    result = await validate_custom_stt_connection(
        mode="offline",
        compatibility="openai_transcription",
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        extra={"prompt": "hello"},
        http_client_factory=lambda **_: _FakeAsyncClient(handler),
    )
    assert result.status == CUSTOM_STT_VALIDATION_READY
    assert captured["data"]["prompt"] == "hello"
    assert "prompt=hello" in captured["url"]


@pytest.mark.asyncio
async def test_streaming_session_discards_partials_and_keeps_finals() -> None:
    ws = _FakeWebSocket(
        [
            json.dumps({"type": "session.updated"}),
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.delta",
                    "text": "hel",
                }
            ),
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "text": "hello",
                }
            ),
        ],
        hang=True,
    )

    async def connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        _ = args, kwargs
        return ws

    backend = CustomSTTBackend(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="http://127.0.0.1:8000",
        model="gpt-4o-mini-transcribe",
        websocket_connect=connect,
    )
    session = await backend.open_session()
    pcm16le = b"\xfb\xff\x00\x80"
    await session.send_audio(pcm16le)
    await session.on_speech_end()
    event = await anext(session.events())
    await session.close()

    assert event.is_final is True
    assert event.text == "hello"
    assert [json.loads(item)["type"] for item in ws.sent] == [
        "session.update",
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
    ]
    assert ws.sent[1] == b'{"type": "input_audio_buffer.append", "audio": "+/8AgA=="}'


@pytest.mark.asyncio
async def test_offline_validation_ready_requires_transcription_shape() -> None:
    async def handler(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        return _FakeResponse(200, {"text": ""})

    result = await validate_custom_stt_connection(
        mode="offline",
        compatibility="openai_transcription",
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        http_client_factory=lambda **_: _FakeAsyncClient(handler),
    )
    assert result.status == CUSTOM_STT_VALIDATION_READY


@pytest.mark.asyncio
async def test_offline_validation_classifies_auth_and_unreachable() -> None:
    async def unauthorized(url: str, **kwargs: Any) -> _FakeResponse:
        _ = url, kwargs
        return _FakeResponse(401, {"error": "nope"})

    auth = await validate_custom_stt_connection(
        mode="offline",
        compatibility="openai_transcription",
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        http_client_factory=lambda **_: _FakeAsyncClient(unauthorized),
    )
    assert auth.status == CUSTOM_STT_VALIDATION_AUTH_FAILURE

    def boom(**kwargs: Any) -> _FakeAsyncClient:
        _ = kwargs

        async def handler(url: str, **inner: Any) -> _FakeResponse:
            _ = url, inner
            raise httpx.ConnectError("down")

        return _FakeAsyncClient(handler)

    unreachable = await validate_custom_stt_connection(
        mode="offline",
        compatibility="openai_transcription",
        endpoint="http://127.0.0.1:8000",
        model="whisper-1",
        http_client_factory=boom,
    )
    assert unreachable.status == CUSTOM_STT_VALIDATION_UNREACHABLE


def test_endpoint_and_secret_sanitization() -> None:
    assert (
        sanitize_endpoint_for_display("https://user:pass@example.test:8443/v1?api_key=secret")
        == "https://example.test:8443/v1"
    )
    assert "secret" not in sanitize_endpoint_for_display("//user:secret@example.test/v1")
    assert sanitize_endpoint_for_display("http://example.test:notaport/v1")
    sanitized = sanitize_custom_stt_text(
        "Bearer sk-secret-value failed for https://user:token@host/v1",
        secret="sk-secret-value",
    )
    assert "sk-secret-value" not in sanitized
    assert "token" not in sanitized
    assert "[redacted]" in sanitized


def test_http_404_model_failure_is_model_unavailable() -> None:
    assert (
        classify_http_failure(404, "model_not_found: unknown model")
        == CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE
    )
    assert (
        classify_http_failure(404, "no such route") == CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH
    )


@pytest.mark.asyncio
async def test_realtime_validation_handshake_is_not_ready() -> None:
    ws = _FakeWebSocket([json.dumps({"type": "session.updated"})])

    async def connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        _ = args, kwargs
        return ws

    result = await validate_custom_stt_connection(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="http://127.0.0.1:8000",
        model="gpt-4o-mini-transcribe",
        websocket_connect=connect,
    )
    assert result.status == CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["legacy", "official"])
async def test_realtime_wire_parity_and_native_final_order_on_loopback(profile: str) -> None:
    exchanges = []
    first_final_sent = asyncio.Event()
    acknowledge_first = asyncio.Event()
    model = "gpt-live-transcribe" if profile == "official" else "synthetic-legacy-model"

    def completed(item: str, transcript: str) -> dict:
        return {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": item,
            "event_id": f"final-{item}",
            "content_index": 0,
            "transcript": transcript,
        }

    def committed(item: str) -> dict:
        return {"type": "input_audio_buffer.committed", "item_id": item}

    async def handler(ws):
        await ws.send(json.dumps({"type": "session.created"}))
        update = json.loads(await ws.recv())
        turns = []
        headers = {name: ws.request.headers.get(name) for name in ("Authorization", "OpenAI-Beta")}
        exchanges.append((urlsplit(ws.request.path), headers, update, turns))
        is_validation = len(exchanges) == 1
        await ws.send(json.dumps({"type": "session.updated"}))
        audio = bytearray()
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == "input_audio_buffer.append":
                audio.extend(base64.b64decode(event["audio"]))
                continue
            assert event["type"] == "input_audio_buffer.commit"
            turns.append(bytes(audio))
            audio.clear()
            turn = len(turns)
            if is_validation:
                response = (completed("probe", "contract response"), committed("probe"))
            elif turn == 1:
                await ws.send(json.dumps(completed("wrong", "not this turn")))
                await ws.send(json.dumps(completed("one", "first final")))
                first_final_sent.set()
                await acknowledge_first.wait()
                response = (committed("one"), completed("one", "duplicate"))
            else:
                response = (
                    completed("one", "old on second turn"),
                    committed("two"),
                    completed("two", " "),
                )
            for message in response:
                await ws.send(json.dumps(message))

    async with serve(handler, "127.0.0.1", 0) as server:
        settings = {
            "mode": "realtime",
            "compatibility": "openai_realtime",
            "endpoint": f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}",
            "model": model,
            "api_key": "synthetic-only",
            "source_language": "en-US",
            "realtime_profile": profile,
            "extra": (
                {"tenant": "synthetic", "model": "legacy-override"}
                if profile == "legacy"
                else {"Model": "ignored-url-model", "intent": "conversation"}
            ),
        }
        validation = await validate_custom_stt_connection(**settings)
        assert validation.status == CUSTOM_STT_VALIDATION_READY
        session = await CustomSTTBackend(**settings).open_session(projection=SCOPED_PROJECTION)
        stream = session.turn_events()

        def tone(amplitude):
            return struct.pack(
                "<3200h",
                *(
                    round(amplitude * math.sin(index * math.tau * 400 / 16000))
                    for index in range(3200)
                ),
            )

        async def submit(order, pcm):
            request = _scoped_request(order)
            await session.begin_turn(request)
            for sequence, (start, stop) in enumerate(((0, 62), (62, 3146), (3146, len(pcm))), 1):
                await session.send_turn_audio(
                    request.identity,
                    pcm[start:stop],
                    payload_sequence=sequence,
                    source_ranges=(),
                    context_only=False,
                )
            await session.seal_turn(
                request.identity,
                sealed_content_ranges=(),
                seal_reason="silence",
                observed_trailing_silence_ms=800,
            )
            return request.identity

        try:
            first_pcm = tone(12000)
            second_pcm = tone(4000)
            first_id = await submit(1, first_pcm)
            await asyncio.wait_for(first_final_sent.wait(), timeout=1)
            receive_first = asyncio.create_task(anext(stream))
            try:
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(receive_first), timeout=0.03)
            finally:
                acknowledge_first.set()
            first = await asyncio.wait_for(receive_first, timeout=1)
            assert isinstance(first, STTProviderTurnTerminal)
            assert (first.identity, first.outcome, first.text) == (first_id, "final", "first final")
            assert first.provenance[0].native_item_id == "one"
            second_id = await submit(2, second_pcm)
            second = await asyncio.wait_for(anext(stream), timeout=1)
            assert isinstance(second, STTProviderTurnTerminal)
            assert (second.identity, second.outcome, second.text) == (second_id, "empty", "")
            assert second.provenance[0].native_item_id == "two"
        finally:
            acknowledge_first.set()
            await session.close()

    probe_wire, runtime_wire = exchanges
    assert probe_wire[:3] == runtime_wire[:3]
    path, headers, update, turns = runtime_wire
    assert path.path == "/v1/realtime"
    assert headers["Authorization"] == "Bearer synthetic-only"
    assert update["type"] == "session.update"
    assert len(turns) == 2
    if profile == "legacy":
        assert headers["OpenAI-Beta"] == "realtime=v1"
        assert parse_qs(path.query) == {"tenant": ["synthetic"], "model": ["legacy-override"]}
        assert update["session"] == {
            "input_audio_transcription": {"model": model, "language": "en"},
            "turn_detection": None,
        }
        assert probe_wire[3] == [bytes(6400)]
        assert turns == [first_pcm, second_pcm]
    else:
        assert headers["OpenAI-Beta"] is None
        assert parse_qs(path.query) == {"intent": ["transcription"]}
        assert update["session"] == {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"model": model, "languages": ["en"]},
                    "turn_detection": None,
                }
            },
        }
        assert probe_wire[3] == [bytes(9600)]
        for pcm, amplitude in zip(turns, (12000, 4000), strict=True):
            samples = struct.unpack("<4800h", pcm)
            assert max(samples) == pytest.approx(amplitude, rel=0.02)
            rising_crossings = sum(a < 0 <= b for a, b in zip(samples, samples[1:]))
            assert rising_crossings == pytest.approx(80, abs=1)


@pytest.mark.parametrize(
    ("response", "status"),
    [
        (
            {"type": "conversation.item.input_audio_transcription.completed", "transcript": ""},
            CUSTOM_STT_VALIDATION_TRANSCRIPTION_UNVERIFIED,
        ),
        (
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "error": {"code": "model_not_found", "message": "sensitive-synthetic-text"},
            },
            CUSTOM_STT_VALIDATION_MODEL_UNAVAILABLE,
        ),
        (
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "text": "legacy only",
            },
            CUSTOM_STT_VALIDATION_COMPATIBILITY_MISMATCH,
        ),
    ],
)
@pytest.mark.asyncio
async def test_official_validation_requires_text_and_preserves_failure_privacy(response, status):
    ws = _FakeWebSocket(
        [
            json.dumps({"type": "session.created"}),
            json.dumps({"type": "session.updated"}),
            json.dumps({"type": "input_audio_buffer.committed", "item_id": "accepted"}),
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "accepted",
                    "content_index": 1,
                    "transcript": "not the audio content part",
                }
            ),
            json.dumps({**response, "item_id": "accepted"}),
        ]
    )

    async def connect(*_args, **_kwargs):
        return ws

    observed = await validate_custom_stt_connection(
        mode="realtime",
        compatibility="openai_realtime",
        realtime_profile="official",
        endpoint="wss://custom.invalid/v1",
        model="gpt-transcribe",
        api_key="sensitive-synthetic-token",
        websocket_connect=connect,
    )
    assert observed.status == status
    assert "sensitive-synthetic" not in str(observed)
    assert ws.closed


@pytest.mark.asyncio
async def test_official_abort_keeps_unacknowledged_final_out_of_replacement() -> None:
    old_final_sent = asyncio.Event()
    old_socket_closed = asyncio.Event()
    connections = 0

    async def handler(ws):
        nonlocal connections
        connections += 1
        original = connections == 1
        assert json.loads(await ws.recv())["type"] == "session.update"
        await ws.send('{"type":"session.updated"}')
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] != "input_audio_buffer.commit":
                continue
            item_id = "retired" if original else "fresh"
            await ws.send(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": item_id,
                        "transcript": item_id,
                    }
                )
            )
            if original:
                old_final_sent.set()
                await ws.wait_closed()
                old_socket_closed.set()
            else:
                await ws.send(
                    json.dumps({"type": "input_audio_buffer.committed", "item_id": item_id})
                )

    async with serve(handler, "127.0.0.1", 0) as server:
        backend = _backend(
            mode="realtime",
            compatibility="openai_realtime",
            realtime_profile="official",
            model="gpt-live-transcribe",
            endpoint=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}",
        )

        async def submit(session, epoch_id):
            request = _scoped_request(provider_epoch_id=epoch_id)
            await session.begin_turn(request)
            await session.send_turn_audio(
                request.identity,
                b"\x01\x02" * 3200,
                payload_sequence=1,
                source_ranges=(),
                context_only=False,
            )
            await session.seal_turn(
                request.identity,
                sealed_content_ranges=(),
                seal_reason="silence",
                observed_trailing_silence_ms=800,
            )
            return request.identity

        old = await backend.open_session(projection=SCOPED_PROJECTION)
        try:
            old_identity = await submit(old, "epoch-1")
            await asyncio.wait_for(old_final_sent.wait(), timeout=1)
            await old.abort_turn(old_identity, reason="channel_disabled")
            await asyncio.wait_for(old_socket_closed.wait(), timeout=1)
            stream = old.turn_events()
            old_terminal = await asyncio.wait_for(anext(stream), timeout=1)
            assert isinstance(old_terminal, STTProviderTurnTerminal)
            assert (old_terminal.identity, old_terminal.outcome, old_terminal.text) == (
                old_identity,
                "cancelled",
                "",
            )
            assert isinstance(
                await asyncio.wait_for(anext(stream), timeout=1), STTProviderEpochEnded
            )
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(anext(stream), timeout=1)
        finally:
            await old.close()

        fresh = await backend.open_session(
            projection=STTSessionProjection(mode="scoped", provider_epoch_id="epoch-2")
        )
        try:
            fresh_identity = await submit(fresh, "epoch-2")
            terminal = await asyncio.wait_for(anext(fresh.turn_events()), timeout=1)
            assert isinstance(terminal, STTProviderTurnTerminal)
            assert (terminal.identity, terminal.outcome, terminal.text) == (
                fresh_identity,
                "final",
                "fresh",
            )
        finally:
            await fresh.close()


@pytest.mark.asyncio
async def test_realtime_connect_auth_failure_is_not_unreachable() -> None:
    async def connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        _ = args, kwargs
        raise ConnectionError("401 unauthorized")

    result = await validate_custom_stt_connection(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="http://127.0.0.1:8000",
        model="gpt-4o-mini-transcribe",
        websocket_connect=connect,
    )
    assert result.status == CUSTOM_STT_VALIDATION_AUTH_FAILURE


@pytest.mark.asyncio
async def test_realtime_ignores_finals_before_speech_end() -> None:
    ws = _FakeWebSocket(
        [
            json.dumps({"type": "session.updated"}),
            json.dumps(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "text": "early",
                }
            ),
        ],
        hang=True,
    )

    async def connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        _ = args, kwargs
        return ws

    backend = CustomSTTBackend(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="http://127.0.0.1:8000",
        model="gpt-4o-mini-transcribe",
        websocket_connect=connect,
    )
    session = await backend.open_session()
    await session.send_audio(b"\x00\x00" * 80)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(session.events()), timeout=0.05)
    await session.close()


@pytest.mark.asyncio
async def test_realtime_close_does_not_raise_cancelled_error() -> None:
    ws = _FakeWebSocket([json.dumps({"type": "session.updated"})], hang=True)

    async def connect(*args: object, **kwargs: object) -> _FakeWebSocket:
        _ = args, kwargs
        return ws

    backend = CustomSTTBackend(
        mode="realtime",
        compatibility="openai_realtime",
        endpoint="http://127.0.0.1:8000",
        model="gpt-4o-mini-transcribe",
        websocket_connect=connect,
    )
    session = await backend.open_session()
    await session.close()
    assert ws.closed is True


class _StartupWebSocket(_FakeWebSocket):
    def __init__(self, *, block_update=False, block_close=False):
        super().__init__([], hang=True)
        self.update_started = asyncio.Event()
        self.update_release = asyncio.Event()
        self.update_cancelled = asyncio.Event()
        self.close_started = asyncio.Event()
        self.close_release = asyncio.Event()
        self.close_failure = None
        self.audio = bytearray()
        if not block_update:
            self.update_release.set()
        if not block_close:
            self.close_release.set()

    async def send(self, payload, *, text=None):
        packet = json.loads(payload)
        if packet["type"] == "session.update":
            self.update_started.set()
            try:
                await self.update_release.wait()
            except asyncio.CancelledError:
                self.update_cancelled.set()
                raise
        await super().send(payload, text=text)
        if packet["type"] == "input_audio_buffer.append":
            self.audio.extend(base64.b64decode(packet["audio"]))
        if packet["type"] == "input_audio_buffer.commit":
            await self.push(
                json.dumps(
                    {
                        "type": "input_audio_buffer.committed",
                        "item_id": "owned-synthetic-item",
                        "event_id": "owned-synthetic-commit",
                    }
                )
            )
            await self.push(
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "owned-synthetic-item",
                        "event_id": "owned-synthetic-final",
                        "transcript": "isolated synthetic final",
                    }
                )
            )

    async def close(self):
        self.close_started.set()
        await self.close_release.wait()
        if self.close_failure is not None:
            raise self.close_failure
        await super().close()


@pytest.mark.parametrize("timeout", [False, True])
async def test_realtime_partial_startup_drains_socket_close_on_cancel_and_timeout(timeout):
    live_socket = _StartupWebSocket()
    opening_socket = _StartupWebSocket(block_update=True, block_close=True)
    sockets = iter((live_socket, opening_socket))

    async def connect(*args, **kwargs):
        return next(sockets)

    backend = _backend(mode="realtime", compatibility="openai_realtime", websocket_connect=connect)
    live = await backend.open_session()

    async def opening_session():
        async with asyncio.timeout(0.02 if timeout else 5):
            return await backend.open_session()

    opening = asyncio.create_task(opening_session())
    try:
        await asyncio.wait_for(opening_socket.update_started.wait(), 1)
        if not timeout:
            opening.cancel()
        await asyncio.wait_for(opening_socket.close_started.wait(), 1)
        assert opening_socket.update_cancelled.is_set()
        assert not opening.done() and not opening_socket.closed
        assert not live_socket.closed
        if not timeout:
            opening.cancel()
            await asyncio.sleep(0)
            assert not opening.done()
        opening_socket.close_release.set()
        with pytest.raises(TimeoutError if timeout else asyncio.CancelledError):
            await opening
        assert opening_socket.closed and not live_socket.closed
        await backend.close()
        assert not live_socket.closed
    finally:
        opening_socket.close_release.set()
        await asyncio.gather(opening, return_exceptions=True)
        await live.close()
        await backend.close()


async def test_realtime_failed_startup_cleanup_remains_owned_for_backend_close_retry():
    live_socket = _StartupWebSocket()
    opening_socket = _StartupWebSocket(block_update=True)
    opening_socket.close_failure = RuntimeError("controlled startup cleanup failure")
    sockets = iter((live_socket, opening_socket))

    async def connect(*args, **kwargs):
        return next(sockets)

    backend = _backend(mode="realtime", compatibility="openai_realtime", websocket_connect=connect)
    live = await backend.open_session()
    opening = asyncio.create_task(backend.open_session())
    try:
        await asyncio.wait_for(opening_socket.update_started.wait(), 1)
        opening.cancel()
        with pytest.raises(RuntimeError):
            await opening
        assert not opening_socket.closed
        with pytest.raises(RuntimeError):
            await backend.close()
        assert not opening_socket.closed and not live_socket.closed
        opening_socket.close_failure = None
        await backend.close()
        assert opening_socket.closed and not live_socket.closed
    finally:
        opening_socket.close_failure = None
        await asyncio.gather(opening, return_exceptions=True)
        await live.close()
        await backend.close()


async def test_commit_failure_retains_transport_cause_and_known_reason() -> None:
    class FailingCommitSocket(_FakeWebSocket):
        async def send(self, payload, *, text=None):
            if json.loads(payload)["type"] == "input_audio_buffer.commit":
                raise OSError(10054, "PRIVATE_SOCKET_DETAIL")
            await super().send(payload, text=text)

    ws = FailingCommitSocket([], hang=True)

    async def connect(*args, **kwargs):
        return ws

    backend = _backend(mode="realtime", compatibility="openai_realtime", websocket_connect=connect)
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request()
    try:
        await session.begin_turn(request)
        with pytest.raises(STTScopedWriteFailure) as caught:
            await session.seal_turn(
                request.identity,
                sealed_content_ranges=(),
                seal_reason="speech_end",
                observed_trailing_silence_ms=None,
            )
        terminal = await asyncio.wait_for(anext(session.turn_events()), timeout=1)
        assert caught.value.terminal == terminal
        assert terminal.outcome == "failed"
        assert terminal.failure_reason == "commit_write_failed"
        assert terminal.failure_diagnostics.fields["recognition_cause"] == "commit_write_failed"
        assert terminal.failure_diagnostics.fields["errno"] == 10054
        assert terminal.failure_diagnostics.turn_id == str(request.identity.segment.segment_id)
        assert "PRIVATE" not in repr(terminal.failure_diagnostics)
    finally:
        await session.close()


async def test_offline_cleanup_failure_retains_client_until_confirmed_close() -> None:
    class Client(_FakeAsyncClient):
        fail = True

        async def aclose(self):
            if self.fail:
                raise PermissionError(13, "PRIVATE_HTTP_PATH")
            await super().aclose()

    client = Client(None)
    session = await _backend(http_client_factory=lambda **kwargs: client).open_session()
    with pytest.raises(PermissionError) as caught:
        await session.close()
    assert caught.value.failure_diagnostics.fields["cleanup_confirmed"] is False
    assert caught.value.failure_diagnostics.fields["errno"] == 13
    assert session._client is client and not client.closed
    client.fail = False
    await session.close()
    assert client.closed and session._client is None
