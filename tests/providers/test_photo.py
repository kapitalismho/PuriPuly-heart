from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path

import httpx
import pytest
from websockets.asyncio.server import serve

from puripuly_heart.core.network_clients import first_party_user_agent
from puripuly_heart.core.photo.image import load_prepared_photo
from puripuly_heart.core.photo.parsing import PhotoBlockParser
from puripuly_heart.core.photo.protocol import (
    PhotoProviderError,
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoTextDelta,
)
from puripuly_heart.providers.photo import (
    GooglePhotoConnection,
    LunaPhotoConnection,
    OpenAIPhotoConnection,
    RelayPhotoConnection,
)


class SyntheticSession:
    token_generation = 1

    def __init__(self) -> None:
        self.calls = 0
        self.invalidated = 0

    async def access_token(self) -> str:
        self.calls += 1
        return "synthetic-session-token"

    def invalidate_access_token(self, token: str) -> None:
        assert token == "synthetic-session-token"
        self.invalidated += 1


async def synthetic_photo(tmp_path: Path):
    fixtures = Path(__file__).parents[1] / "core" / "photo" / "fixtures"
    source = tmp_path / "source.png"
    jpeg = tmp_path / "send.jpg"
    source.write_bytes((fixtures / "synthetic.png").read_bytes())
    jpeg.write_bytes((fixtures / "synthetic.jpg").read_bytes())
    return await load_prepared_photo(
        {
            "source_path": str(source),
            "jpeg_path": str(jpeg),
            "width": 1001,
            "height": 777,
            "scale": 720 / 777,
            "offset_x": (1280 - round(1001 * 720 / 777)) // 2,
            "offset_y": 0,
            "preparation_ms": 1.0,
        },
        directory=tmp_path,
    )


class ControlledGoogle:
    def __init__(self, chunks: list[dict | str], *, status: int = 200, metadata_status: int = 200):
        self.chunks = chunks
        self.status = status
        self.metadata_status = metadata_status
        self.metadata_body = None
        self.requests = []
        self.connections = 0
        self.gate = asyncio.Event()
        self.headers_gate = asyncio.Event()
        self.headers_gate.set()
        self.pause_after = None
        self.error_body = None
        self.error_headers = ""
        self.post_received = asyncio.Event()
        self.disconnected = asyncio.Event()
        self.writers = set()
        self.handlers = set()

    async def __aenter__(self):
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}/v1beta/models"
        return self

    async def __aexit__(self, *exc):
        self.gate.set()
        self.headers_gate.set()
        self.server.close()
        await self.server.wait_closed()
        for writer in list(self.writers):
            writer.close()
        if self.handlers:
            await asyncio.gather(*list(self.handlers), return_exceptions=True)

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        self.writers.add(writer)
        self.connections += 1
        try:
            while True:
                first = await reader.readline()
                if not first:
                    return
                method, target, _ = first.decode("ascii").strip().split(" ")
                headers = {}
                while (line := await reader.readline()) != b"\r\n":
                    if not line:
                        return
                    key, value = line.decode("ascii").split(":", 1)
                    headers[key.lower()] = value.strip()
                body = await reader.readexactly(int(headers.get("content-length", 0)))
                self.requests.append(
                    (method, target, json.loads(body) if body else None, headers, time.monotonic())
                )
                if method == "GET":
                    model = target.rsplit("/", 1)[1]
                    data = json.dumps(self.metadata_body or {"name": f"models/{model}"}).encode()
                    writer.write(
                        f"HTTP/1.1 {self.metadata_status} Metadata\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode()
                        + data
                    )
                    await writer.drain()
                    continue
                self.post_received.set()
                await self.headers_gate.wait()
                if self.error_body is not None:
                    data = json.dumps(self.error_body).encode()
                    writer.write(
                        f"HTTP/1.1 {self.status} Error\r\nContent-Type: application/json\r\n{self.error_headers}Content-Length: {len(data)}\r\n\r\n".encode()
                        + data
                    )
                    await writer.drain()
                    continue
                writer.write(
                    f"HTTP/1.1 {self.status} Stream\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".encode()
                )
                await writer.drain()
                for index, chunk in enumerate(self.chunks):
                    if index == self.pause_after:
                        await self.gate.wait()
                    data = (
                        "data: " + (chunk if isinstance(chunk, str) else json.dumps(chunk)) + "\n\n"
                    ).encode()
                    writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    await writer.drain()
                writer.write(b"0\r\n\r\n")
                await writer.drain()
        except ConnectionError, asyncio.IncompleteReadError:
            pass
        finally:
            self.writers.discard(writer)
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()
            self.handlers.discard(task)
            self.disconnected.set()


def _google_chunk(text: str | None = None, *, finish: str | None = None, thought: bool = False):
    candidate = {"content": {"parts": []}}
    if text is not None:
        candidate["content"]["parts"].append({"text": text, "thought": thought})
    if finish is not None:
        candidate["finishReason"] = finish
    return {"candidates": [candidate]}


def response_message(identifier="answer", phase="final_answer", text=""):
    return {
        "id": identifier,
        "type": "message",
        "role": "assistant",
        "phase": phase,
        "content": [{"type": "output_text", "text": text}],
    }


def response_item(item=None, *, index=0, done=False):
    return {
        "type": "response.output_item.done" if done else "response.output_item.added",
        "output_index": index,
        "item": response_message() if item is None else item,
    }


def response_delta(text, *, identifier="answer", index=0, sequence=None):
    event = {
        "type": "response.output_text.delta",
        "item_id": identifier,
        "output_index": index,
        "content_index": 0,
        "delta": text,
    }
    if sequence is not None:
        event["sequence_number"] = sequence
    return event


async def test_luna_dedicated_preopen_send_timing_partial_blocks_and_completion(tmp_path: Path):
    photo = await synthetic_photo(tmp_path)
    requests = []
    connections = []
    release = asyncio.Event()
    disconnected = asyncio.Event()
    block = '{"bbox":[200,100,600,300],"source":"Hello","translation":"안녕"}'

    async def handle(socket):
        connections.append(socket.request.headers.get("Authorization"))
        try:
            requests.append((json.loads(await socket.recv()), time.monotonic()))
            await socket.send(json.dumps(response_item()))
            await socket.send(json.dumps(response_delta('{"blocks":[' + block)))
            await release.wait()
            await socket.send(json.dumps(response_delta("]}")))
            await socket.send(
                json.dumps(
                    {
                        "type": "response.completed",
                        "response": {
                            "status": "completed",
                            "model": "gpt-6-luna",
                            "usage": {"input_tokens": 10, "output_tokens": 20},
                        },
                    }
                )
            )
            await socket.wait_closed()
        finally:
            disconnected.set()

    session = SyntheticSession()
    async with serve(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        connection = LunaPhotoConnection(session, endpoint=f"ws://127.0.0.1:{port}")
        await connection.preopen()
        await asyncio.sleep(0.03)
        assert connections == ["Bearer synthetic-session-token"]
        assert requests == []
        assert session.calls == 1
        assert connection.connect_ms > 0
        pull_time = time.monotonic()
        stream = connection.stream(photo, "ko")
        sent = await anext(stream)
        assert isinstance(sent, PhotoRequestSent)
        delta = await anext(stream)
        assert isinstance(delta, PhotoTextDelta)
        assert pull_time <= sent.monotonic_time <= requests[0][1]
        events = PhotoBlockParser().feed(delta.text)
        assert any(event.kind == "block_complete" for event in events)
        request = requests[0][0]
        assert request["model"] == "gpt-6-luna"
        assert request["reasoning"] == {"effort": "none"}
        assert request["store"] is False
        assert request["prompt_cache_options"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in json.dumps(request["input"])
        assert "temperature" not in request
        assert request["text"]["format"]["strict"] is True
        assert request["text"]["format"]["schema"]["properties"]["blocks"]["items"]["required"] == [
            "bbox",
            "source",
            "layout",
            "font",
            "translation",
        ]
        assert (
            request["input"][0]["content"][0]["image_url"]
            == f"data:image/jpeg;base64,{photo.jpeg_base64}"
        )
        assert str(photo.source_path) not in json.dumps(request)
        assert not release.is_set()
        release.set()
        remaining = [event async for event in stream]
        assert isinstance(remaining[-1], PhotoStreamCompleted)
        assert remaining[-1].usage == {"input_tokens": 10, "output_tokens": 20}
        await asyncio.wait_for(disconnected.wait(), 1)


@pytest.mark.parametrize(
    ("model", "level"),
    [
        ("gemini-3.5-flash-lite", None),
        ("gemini-helium", None),
        ("gemini-helium", "low"),
        ("gemini-helium", "medium"),
    ],
)
async def test_google_metadata_only_preopen_and_selected_body_thought_filtering_partial_stream(
    tmp_path: Path,
    model: str,
    level: str | None,
):
    photo = await synthetic_photo(tmp_path)
    block = '{"box_2d":[100,200,400,600],"source":"Hello","translation":"안녕"}'
    chunks = [
        _google_chunk("private thought", thought=True),
        _google_chunk('{"blocks":[' + block),
        _google_chunk("]}", finish="STOP"),
        {"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 20}},
    ]
    async with ControlledGoogle(chunks) as server:
        server.pause_after = 2
        connection = GooglePhotoConnection(
            "synthetic-key", model=model, base_url=server.base_url, thinking_level=level
        )
        await connection.preopen()
        assert [(method, body) for method, _, body, _, _ in server.requests] == [("GET", None)]
        assert connection.connect_ms > 0
        pull_time = time.monotonic()
        stream = connection.stream(photo, "ko")
        sent = await anext(stream)
        assert isinstance(sent, PhotoRequestSent)
        delta = await anext(stream)
        assert delta == PhotoTextDelta('{"blocks":[' + block)
        events = PhotoBlockParser(google=True).feed(delta.text)
        assert any(event.kind == "block_complete" for event in events)
        assert server.connections == 1
        assert [request[0] for request in server.requests] == ["GET", "POST"]
        method, target, body, headers, received = server.requests[-1]
        assert pull_time <= sent.monotonic_time <= received
        assert target.endswith(f"/{model}:streamGenerateContent?alt=sse")
        assert headers["x-goog-api-key"] == "synthetic-key"
        part = body["contents"][0]["parts"][0]
        assert part["inline_data"] == {"mime_type": "image/jpeg", "data": photo.jpeg_base64}
        config = body["generationConfig"]
        assert config["thinkingConfig"] == {"thinkingLevel": (level or "minimal").upper()}
        if model == "gemini-helium":
            assert part["mediaResolution"] == {"level": "MEDIA_RESOLUTION_ULTRA_HIGH"}
            assert "mediaResolution" not in config
            assert config["maxOutputTokens"] > 8192
        else:
            assert "mediaResolution" not in part
            assert config["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"
            assert config["maxOutputTokens"] == 8192
        assert not {"temperature", "topP", "topK"}.intersection(config)
        schema = config["responseJsonSchema"]["properties"]["blocks"]["items"]
        assert schema["required"] == ["box_2d", "source", "layout", "font", "translation"]
        assert schema["properties"]["box_2d"]["items"] == {"type": "integer"}
        assert "normalized to 0-1000" in body["systemInstruction"]["parts"][0]["text"]
        assert not server.gate.is_set()
        server.gate.set()
        remaining = [event async for event in stream]
        assert remaining[-1] == PhotoStreamCompleted(
            {"promptTokenCount": 10, "candidatesTokenCount": 20}, model
        )
        await asyncio.wait_for(server.disconnected.wait(), 1)


async def test_google_send_start_is_observable_before_response_headers(tmp_path: Path):
    photo = await synthetic_photo(tmp_path)
    async with ControlledGoogle([_google_chunk('{"blocks":[]}', finish="STOP")]) as server:
        server.headers_gate.clear()
        connection = GooglePhotoConnection("synthetic-key", base_url=server.base_url)
        await connection.preopen()
        stream = connection.stream(photo, "ko")
        sent = await asyncio.wait_for(anext(stream), 1)
        assert isinstance(sent, PhotoRequestSent)
        await asyncio.wait_for(server.post_received.wait(), 1)
        assert not server.headers_gate.is_set()
        server.headers_gate.set()
        result = [event async for event in stream]
        assert isinstance(result[-1], PhotoStreamCompleted)


@pytest.mark.parametrize(
    ("chunks", "status", "code", "retryable", "quota"),
    [
        ([_google_chunk('{"blocks":[]}')], 200, "photo_stream_incomplete", True, False),
        (
            [_google_chunk("partial", finish="MAX_TOKENS")],
            200,
            "photo_stream_incomplete",
            True,
            False,
        ),
        ([_google_chunk("unsafe", finish="SAFETY")], 200, "photo_content_rejected", False, False),
        (
            [{"promptFeedback": {"blockReason": "SAFETY"}}],
            200,
            "photo_content_rejected",
            False,
            False,
        ),
        (
            [{"error": {"code": 429, "message": "secret-image-text-private-path"}}],
            200,
            "photo_quota_exhausted",
            True,
            True,
        ),
        ([], 429, "photo_quota_exhausted", True, True),
        ([], 401, "photo_authentication_failed", False, False),
        ([], 400, "photo_request_rejected", False, False),
        ([], 503, "photo_provider_unavailable", True, False),
    ],
)
async def test_google_failures_never_create_completion_and_are_sanitized(
    tmp_path, caplog, chunks, status, code, retryable, quota
):
    photo = await synthetic_photo(tmp_path)
    async with ControlledGoogle(chunks, status=status) as server:
        connection = GooglePhotoConnection("synthetic-key", base_url=server.base_url)
        events = []
        with pytest.raises(PhotoProviderError) as failure:
            async for event in connection.stream(photo, "ko"):
                events.append(event)
        assert isinstance(events[0], PhotoRequestSent)
        assert not any(isinstance(event, PhotoStreamCompleted) for event in events)
        assert (failure.value.code, failure.value.retryable, failure.value.quota) == (
            code,
            retryable,
            quota,
        )
        assert str(failure.value) == code
        assert "synthetic-key" not in caplog.text
        assert "secret-image-text-private-path" not in caplog.text
        assert str(photo.source_path) not in caplog.text


async def test_preopen_rejection_consumes_no_send_or_photo_payload(tmp_path):
    photo = await synthetic_photo(tmp_path)
    async with ControlledGoogle([], metadata_status=403) as server:
        connection = GooglePhotoConnection("synthetic-key", base_url=server.base_url)
        events = []
        with pytest.raises(PhotoProviderError, match="photo_authentication_failed"):
            async for event in connection.stream(photo, "ko"):
                events.append(event)
        assert events == []
        assert [(request[0], request[2]) for request in server.requests] == [("GET", None)]


@pytest.mark.parametrize(
    ("terminal", "code", "retryable"),
    [
        (
            {
                "type": "error",
                "error": {
                    "code": "subscription_sharing_usage_limit_exceeded",
                    "message": "secret-image-text-private-path",
                },
            },
            "photo_usage_limit",
            False,
        ),
        ({"type": "response.incomplete", "response": {}}, "photo_stream_incomplete", True),
        (
            {"type": "response.failed", "response": {"error": {"code": "invalid_access_token"}}},
            "photo_authentication_failed",
            False,
        ),
        ({"type": "response.refusal.done"}, "photo_content_rejected", False),
    ],
)
async def test_luna_terminal_errors_are_safe_and_not_success(
    tmp_path, caplog, terminal, code, retryable
):
    photo = await synthetic_photo(tmp_path)
    session = SyntheticSession()

    async def handle(socket):
        await socket.recv()
        await socket.send(json.dumps(response_item()))
        await socket.send(json.dumps(response_delta('{"blocks":[')))
        await socket.send(json.dumps(terminal))
        await socket.wait_closed()

    async with serve(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        connection = LunaPhotoConnection(session, endpoint=f"ws://127.0.0.1:{port}")
        events = []
        with pytest.raises(PhotoProviderError) as failure:
            async for event in connection.stream(photo, "ko"):
                events.append(event)
        assert (failure.value.code, failure.value.retryable) == (code, retryable)
        assert [type(event) for event in events] == [PhotoRequestSent, PhotoTextDelta]
        assert session.invalidated == (1 if code == "photo_authentication_failed" else 0)
        assert "secret-image-text-private-path" not in caplog.text
        assert "synthetic-session-token" not in caplog.text


async def test_luna_cancel_drains_transport_and_does_not_leave_consumer_hanging(tmp_path):
    photo = await synthetic_photo(tmp_path)
    disconnected = asyncio.Event()

    async def handle(socket):
        await socket.recv()
        await socket.wait_closed()
        disconnected.set()

    async with serve(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        connection = LunaPhotoConnection(SyntheticSession(), endpoint=f"ws://127.0.0.1:{port}")
        stream = connection.stream(photo, "ko")
        assert isinstance(await anext(stream), PhotoRequestSent)
        waiting = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        await asyncio.wait_for(disconnected.wait(), 1)
        assert not any(
            task.get_name() in {"photo-provider-stream", "photo-provider-close"}
            for task in asyncio.all_tasks()
        )


async def test_google_close_cancels_response_wait_and_drains_socket(tmp_path):
    photo = await synthetic_photo(tmp_path)
    async with ControlledGoogle([]) as server:
        server.headers_gate.clear()
        connection = GooglePhotoConnection("synthetic-key", base_url=server.base_url)
        stream = connection.stream(photo, "ko")
        assert isinstance(await anext(stream), PhotoRequestSent)
        await asyncio.wait_for(server.post_received.wait(), 1)
        await connection.close()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), 1)
        assert not any(
            task.get_name() in {"photo-provider-stream", "photo-provider-close"}
            for task in asyncio.all_tasks()
        )


async def test_early_consumer_close_drains_repeatedly_cancelled_cleanup(tmp_path):
    photo = await synthetic_photo(tmp_path)
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    disconnected = asyncio.Event()

    async def handle(socket):
        await socket.recv()
        await socket.wait_closed()
        disconnected.set()

    class SlowCloseLuna(LunaPhotoConnection):
        async def _close_transport(self):
            cleanup_started.set()
            await release_cleanup.wait()
            await super()._close_transport()

    async with serve(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        connection = SlowCloseLuna(SyntheticSession(), endpoint=f"ws://127.0.0.1:{port}")
        stream = connection.stream(photo, "ko")
        assert isinstance(await anext(stream), PhotoRequestSent)
        closing = asyncio.create_task(stream.aclose())
        await asyncio.wait_for(cleanup_started.wait(), 1)
        closing.cancel()
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.sleep(0)
        assert not closing.done()
        release_cleanup.set()
        await asyncio.wait_for(closing, 1)
        await asyncio.wait_for(disconnected.wait(), 1)
        assert not any(
            task.get_name() in {"photo-provider-stream", "photo-provider-close"}
            for task in asyncio.all_tasks()
        )


async def test_google_invalid_key_reason_is_terminal_authentication_not_generic_bad_request(
    tmp_path, caplog
):
    photo = await synthetic_photo(tmp_path)
    async with ControlledGoogle([], metadata_status=400) as server:
        server.metadata_body = {
            "error": {
                "code": 400,
                "message": "private-secret-value",
                "details": [{"reason": "API_KEY_INVALID"}],
            }
        }
        connection = GooglePhotoConnection("synthetic-key", base_url=server.base_url)
        events = []
        with pytest.raises(PhotoProviderError) as failure:
            async for event in connection.stream(photo, "ko"):
                events.append(event)
        assert events == []
        assert failure.value.code == "photo_authentication_failed"
        assert failure.value.retryable is False
        assert "private-secret-value" not in caplog.text


async def test_luna_primary_failure_survives_sanitized_cleanup_failure(tmp_path, caplog):
    photo = await synthetic_photo(tmp_path)

    async def handle(socket):
        await socket.recv()
        await socket.send(
            json.dumps(
                {
                    "type": "error",
                    "error": {"code": "subscription_sharing_usage_limit_exceeded"},
                }
            )
        )
        await socket.wait_closed()

    class FailingCloseLuna(LunaPhotoConnection):
        async def _close_transport(self):
            await super()._close_transport()
            raise OSError("private-close-secret")

    async with serve(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        connection = FailingCloseLuna(SyntheticSession(), endpoint=f"ws://127.0.0.1:{port}")
        with pytest.raises(PhotoProviderError) as failure:
            async for _ in connection.stream(photo, "ko"):
                pass
        assert failure.value.code == "photo_usage_limit"
        assert "photo_transport_failed" in caplog.text
        assert "private-close-secret" not in caplog.text
        assert not any(
            task.get_name() in {"photo-provider-stream", "photo-provider-close"}
            for task in asyncio.all_tasks()
        )


async def test_api_baseline_streams_partial_blocks_without_setup_requests_or_paid_replay(tmp_path):
    photo = await synthetic_photo(tmp_path)
    events = [
        response_item(),
        response_delta('{"blocks":[{"bbox":[0,0,100,100],"source":"one","translation":"하나"}'),
        response_delta("]}"),
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "model": "gpt-6-luna",
                "usage": {"output_tokens": 30},
            },
        },
    ]
    async with ControlledGoogle(events) as server:
        server.pause_after = 2
        connection = OpenAIPhotoConnection("synthetic-api-key")
        connection.endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/responses"
        await connection.preopen()
        assert server.requests == []
        stream = connection.stream(photo, "ko")
        assert isinstance(await anext(stream), PhotoRequestSent)
        first = await anext(stream)
        assert isinstance(first, PhotoTextDelta)
        parsed = PhotoBlockParser().feed(first.text)
        assert any(event.kind == "block_complete" for event in parsed)
        assert not server.gate.is_set()
        server.gate.set()
        remaining = [event async for event in stream]
        assert remaining[-1] == PhotoStreamCompleted({"output_tokens": 30}, "gpt-6-luna")
        assert len(server.requests) == 1
        assert server.requests[0][2]["model"] == "gpt-6-luna"
        assert server.requests[0][2]["prompt_cache_options"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in json.dumps(server.requests[0][2]["input"])
        assert server.requests[0][2]["text"]["format"]["schema"]["properties"]["blocks"]["items"][
            "required"
        ] == ["bbox", "source", "layout", "font", "translation"]
        assert server.requests[0][3]["authorization"] == "Bearer synthetic-api-key"
        assert server.requests[0][3]["user-agent"] != first_party_user_agent()
        assert "http-referer" not in server.requests[0][3]


@pytest.mark.parametrize(
    "terminal",
    [
        {"type": "response.incomplete", "response": {"status": "incomplete"}},
        {"type": "response.refusal.delta", "delta": "private refusal"},
        {"type": "response.output_text.delta", "delta": '{"blocks":['},
    ],
)
async def test_api_uncertain_or_unusable_output_never_authorizes_automatic_retry(
    tmp_path, terminal
):
    photo = await synthetic_photo(tmp_path)
    async with ControlledGoogle([terminal]) as server:
        connection = OpenAIPhotoConnection("synthetic-api-key")
        connection.endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/responses"
        events = []
        with pytest.raises(PhotoProviderError) as failure:
            async for event in connection.stream(photo, "ko"):
                events.append(event)
        assert failure.value.retryable is False
        assert not any(isinstance(event, PhotoStreamCompleted) for event in events)
        assert len(server.requests) == 1


async def test_relay_uses_dedicated_photo_contract_without_per_photo_coordination(tmp_path):
    photo = await synthetic_photo(tmp_path)
    tokens = []

    async def token():
        tokens.append(True)
        return "synthetic-puri-token"

    bbox = [250, 100, 500, 300]
    document = json.dumps(
        {"blocks": [{"bbox": bbox, "source": "known\n?", "translation": "알려짐\n?"}]}
    )

    events = [
        {"type": "text_delta", "text": document[: len(document) // 2]},
        {"type": "text_delta", "text": document[len(document) // 2 :]},
        {
            "type": "completed",
            "response": {"status": "completed", "model": "gpt-6-luna", "usage": {}},
        },
    ]
    async with ControlledGoogle(events) as server:
        endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/photo"
        connection = RelayPhotoConnection(endpoint, token, allow_loopback_http=True)
        await connection.preopen()
        assert server.requests == []
        result = [event async for event in connection.stream(photo, "ko")]
        assert isinstance(result[-1], PhotoStreamCompleted)
        parser = PhotoBlockParser()
        parsed = [
            stage
            for event in result
            if isinstance(event, PhotoTextDelta)
            for stage in parser.feed(event.text)
        ]
        blocks = parser.finish()
        assert [event.kind for event in parsed] == ["bbox_ready", "source_ready", "block_complete"]
        assert blocks[0].bbox == tuple(bbox)
        assert blocks[0].source == "known\n?"
        assert blocks[0].translation == "알려짐\n?"
        mapped = photo.map_box(blocks[0].bbox, google=False)
        assert mapped.bbox == pytest.approx(
            (
                (bbox[0] - photo.offset_x) / photo.scale,
                (bbox[1] - photo.offset_y) / photo.scale,
                (bbox[2] - photo.offset_x) / photo.scale,
                (bbox[3] - photo.offset_y) / photo.scale,
            )
        )
        assert not mapped.corrected
        assert len(server.requests) == 1
        sent = server.requests[0][2]
        assert set(sent) == {
            "photo_protocol",
            "request_id",
            "image_base64",
            "image_size",
            "target_language",
        }
        assert server.requests[0][3]["x-puripuly-photo-layout"] == "1"
        assert server.requests[0][3]["x-puripuly-photo-font"] == "1"
        assert sent["photo_protocol"] == 2
        assert sent["image_size"] == [1280, 720]
        assert sent["image_base64"] == photo.jpeg_base64
        assert sent["target_language"] == "ko"
        assert server.requests[0][3]["authorization"] == "Bearer synthetic-puri-token"
        assert server.requests[0][3]["user-agent"] == first_party_user_agent()
        assert "http-referer" not in server.requests[0][3]


@pytest.mark.parametrize(
    ("code", "headers", "expected"),
    [
        ("service_allowance_exhausted", "Retry-After: 3600\r\n", "photo_allowance_exhausted"),
        ("service_allowance_exhausted", "", "photo_allowance_exhausted"),
        ("service_busy", "Retry-After: 1\r\n", "photo_quota_exhausted"),
    ],
)
async def test_relay_allowance_exhaustion_is_distinct_from_transient_rate_limits(
    tmp_path, code, headers, expected
):
    photo = await synthetic_photo(tmp_path)

    async def token():
        return "synthetic-puri-token"

    async with ControlledGoogle([], status=429) as server:
        server.error_body = {"error": {"code": code}}
        server.error_headers = headers
        endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/photo"
        connection = RelayPhotoConnection(endpoint, token, allow_loopback_http=True)
        await connection.preopen()
        with pytest.raises(PhotoProviderError) as failure:
            async for _ in connection.stream(photo, "ko"):
                pass
    error = failure.value
    assert error.code == expected
    if expected == "photo_allowance_exhausted":
        assert not error.retryable
        assert 0 < error.retry_after <= (3600 if headers else 86400)
    else:
        assert error.retry_after is None


@pytest.mark.parametrize(
    ("status", "kwargs", "expected", "invalidates", "shape"),
    [
        (
            401,
            {"json": {"error": {"code": "service_authentication_failed", "message": "private"}}},
            "photo_authentication_failed",
            True,
            "public_error_envelope",
        ),
        (403, {"text": "<html>private</html>"}, "photo_stream_invalid", False, "html"),
        (
            401,
            {
                "headers": {"CF-Mitigated": "challenge"},
                "json": {"error": {"code": "service_authentication_failed", "message": "private"}},
            },
            "photo_stream_invalid",
            False,
            "edge_challenge",
        ),
        (
            401,
            {"headers": {"CF-Ray": "1234567890abcdef-ICN"}, "text": "private"},
            "photo_request_rejected",
            False,
            "unknown",
        ),
    ],
)
async def test_photo_relay_does_not_replay_or_invalidate_unverified_requests(
    tmp_path, photo_runtime_diagnostics, status, kwargs, expected, invalidates, shape
):
    photo = await synthetic_photo(tmp_path)
    rejected = []
    requests = []

    async def token():
        return "replacement-token" if rejected else "synthetic-puri-token"

    def relay(request):
        requests.append(request.headers["authorization"])
        if len(requests) == 1:
            return httpx.Response(status, **kwargs)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                b'data: {"type":"completed","response":{"status":"completed",'
                b'"model":"gpt-6-luna"}}\n\n'
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(relay)) as client:
        endpoint = "https://puripuly-relay.salee.sarl/v1/photo"
        connection = RelayPhotoConnection(
            endpoint, token, client=client, invalidate=rejected.append
        )
        events = []
        with pytest.raises(PhotoProviderError) as failure:
            async for event in connection.stream(photo, "ko"):
                events.append(event)
        assert not any(isinstance(event, PhotoStreamCompleted) for event in events)
        assert failure.value.code == expected
        assert not failure.value.retryable
        assert rejected == (["synthetic-puri-token"] if invalidates else [])
        assert len(requests) == 1
        next_connection = RelayPhotoConnection(
            endpoint, token, client=client, invalidate=rejected.append
        )
        result = [event async for event in next_connection.stream(photo, "ko")]
        assert result == [PhotoStreamCompleted({}, "gpt-6-luna")]
        assert requests[-1] == (
            "Bearer replacement-token" if invalidates else "Bearer synthetic-puri-token"
        )
    (record,) = photo_runtime_diagnostics.diagnostic_history({})["records"]
    assert record["operation"] == "photo_relay"
    assert record["code"] == expected
    assert record["category"] == ("auth" if invalidates else "invalid_response")
    assert record["status_code"] == status
    assert record["fields"]["response_shape"] == shape
    if shape == "unknown":
        assert record["fields"]["cf_ray"] == "1234567890abcdef-ICN"
    persisted = photo_runtime_diagnostics.log_file.read_text(encoding="utf-8")
    assert record["diagnostic_id"] in persisted
    for value in ("private", "synthetic-puri-token", photo.jpeg_base64):
        assert value not in repr(record) + persisted


async def test_api_completion_drains_sse_terminator_and_reuses_the_connection(tmp_path):
    photo = await synthetic_photo(tmp_path)
    events = [
        {"type": "response.output_text.delta", "delta": '{"blocks":[]}'},
        {"type": "response.completed", "response": {"status": "completed", "model": "gpt-6-luna"}},
        "[DONE]",
    ]
    async with (
        ControlledGoogle(events) as server,
        httpx.AsyncClient(
            trust_env=False,
            limits=httpx.Limits(max_connections=1),
            timeout=2,
        ) as client,
    ):
        server.pause_after = 2
        endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/responses"
        connection = OpenAIPhotoConnection("synthetic-api-key", client=client)
        connection.endpoint = endpoint
        async with contextlib.aclosing(connection.stream(photo, "ko")) as stream:
            assert isinstance(await anext(stream), PhotoRequestSent)
            assert isinstance(await anext(stream), PhotoTextDelta)
            assert isinstance(await anext(stream), PhotoStreamCompleted)
            assert not server.gate.is_set()
            server.gate.set()
            assert [event async for event in stream] == []
        following = OpenAIPhotoConnection("synthetic-api-key", client=client)
        following.endpoint = endpoint
        result = [event async for event in following.stream(photo, "ko")]
        assert isinstance(result[-1], PhotoStreamCompleted)
        assert len(server.requests) == 2
        assert server.connections == 1


async def test_api_consumer_failure_releases_single_connection_pool_for_next_photo(tmp_path):
    photo = await synthetic_photo(tmp_path)
    events = (
        [response_item()]
        + [response_delta("invalid photo JSON") for _ in range(80)]
        + [
            {
                "type": "response.completed",
                "response": {"status": "completed", "model": "gpt-6-luna"},
            },
        ]
    )
    async with (
        ControlledGoogle(events) as server,
        httpx.AsyncClient(
            trust_env=False,
            limits=httpx.Limits(max_connections=1),
            timeout=2,
        ) as client,
    ):
        endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/responses"
        connection = OpenAIPhotoConnection("synthetic-api-key", client=client)
        connection.endpoint = endpoint
        async with contextlib.aclosing(connection.stream(photo, "ko")) as stream:
            assert isinstance(await anext(stream), PhotoRequestSent)
            assert isinstance(await anext(stream), PhotoTextDelta)
        server.chunks = [
            {"type": "response.output_text.delta", "delta": '{"blocks":[]}'},
            {
                "type": "response.completed",
                "response": {"status": "completed", "model": "gpt-6-luna"},
            },
        ]
        following = OpenAIPhotoConnection("synthetic-api-key", client=client)
        following.endpoint = endpoint
        result = [event async for event in following.stream(photo, "ko")]
        assert isinstance(result[-1], PhotoStreamCompleted)
        assert len(server.requests) == 2


async def test_portrait_preparation_maps_boxes_and_prompts_in_its_upright_canvas(tmp_path):
    from puripuly_heart.providers.photo import _luna_payload

    source = tmp_path / "source.png"
    jpeg = tmp_path / "send.jpg"
    fixtures = Path(__file__).parents[1] / "core" / "photo" / "fixtures"
    source.write_bytes((fixtures / "synthetic.png").read_bytes())
    jpeg.write_bytes((fixtures / "synthetic.jpg").read_bytes())
    photo = await load_prepared_photo(
        {
            "source_path": str(source),
            "jpeg_path": str(jpeg),
            "width": 2160,
            "height": 3840,
            "scale": 1 / 3,
            "offset_x": 0,
            "offset_y": 0,
            "preparation_ms": 1.0,
        },
        directory=tmp_path,
    )
    assert photo.send_size == (720, 1280)
    assert photo.map_box((0, 640, 720, 1280), google=False).bbox == (0.0, 1920.0, 2160.0, 3840.0)
    assert photo.map_box((500, 0, 1000, 1000), google=True).bbox == (0.0, 1920.0, 2160.0, 3840.0)
    text = _luna_payload(photo, "ko")["input"][0]["content"][1]["text"]
    assert text.endswith("The image is 720x1280 pixels.")


async def test_openrouter_one_bbox_translation_request_reaches_consumer_without_geometry_followup(
    tmp_path,
):
    from puripuly_heart.providers.photo import OpenRouterPhotoConnection

    photo = await synthetic_photo(tmp_path)
    bbox = [250, 100, 500, 300]
    document = json.dumps(
        {"blocks": [{"bbox": bbox, "source": "known\n?", "translation": "알려짐\n?"}]}
    )
    events = [
        {"type": "response.output_text.delta", "delta": document},
        {
            "type": "response.completed",
            "response": {"status": "completed", "model": "openai/gpt-6-luna"},
        },
    ]
    credentials = []

    async def credential():
        credentials.append(True)
        return "synthetic-openrouter-key"

    async with ControlledGoogle(events) as server:
        connection = OpenRouterPhotoConnection(credential)
        connection.endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/responses"
        parser = PhotoBlockParser()
        received = []
        async for event in connection.stream(photo, "ko"):
            if isinstance(event, PhotoTextDelta):
                received.extend(parser.feed(event.text))
        blocks = parser.finish()
        assert len(blocks) == 1
        assert blocks[0].bbox == tuple(bbox)
        assert blocks[0].translation == "알려짐\n?"
        assert [event.kind for event in received] == [
            "bbox_ready",
            "source_ready",
            "block_complete",
        ]
        mapped = photo.map_box(blocks[0].bbox, google=False)
        assert not mapped.corrected
        assert len(server.requests) == len(credentials) == 1
        assert server.requests[0][3]["user-agent"] != first_party_user_agent()
        assert server.requests[0][3]["http-referer"] == "https://puripulyheart.salee.sarl"
        assert server.requests[0][3]["x-openrouter-title"] == "PuriPuly-heart"
        sent = server.requests[0][2]
        assert sent["prompt_cache_options"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in json.dumps(sent["input"])
        assert sent["provider"] == {
            "only": ["openai"],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        assert sent["text"]["format"]["schema"]["properties"]["blocks"]["items"]["required"] == [
            "bbox",
            "source",
            "layout",
            "font",
            "translation",
        ]
        assert (
            sent["input"][0]["content"][0]["image_url"]
            == f"data:image/jpeg;base64,{photo.jpeg_base64}"
        )


@contextlib.asynccontextmanager
async def photo_response_wire(route, events, *, pause_after=None):
    if route == "ws":
        requests = []
        gate = asyncio.Event()

        async def handle(socket):
            requests.append(json.loads(await socket.recv()))
            for index, event in enumerate(events):
                if index == pause_after:
                    await gate.wait()
                await socket.send(json.dumps(event))
            await socket.wait_closed()

        async with serve(handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            connection = LunaPhotoConnection(SyntheticSession(), endpoint=f"ws://127.0.0.1:{port}")
            try:
                yield connection, requests, gate
            finally:
                gate.set()
    else:
        async with ControlledGoogle(events) as server:
            server.pause_after = pause_after
            if route == "openrouter":
                from puripuly_heart.providers.photo import OpenRouterPhotoConnection

                async def credential():
                    return "synthetic-key"

                connection = OpenRouterPhotoConnection(credential)
            else:
                connection = OpenAIPhotoConnection("synthetic-key")
            connection.endpoint = server.base_url.removesuffix("/v1beta/models") + "/v1/responses"
            yield connection, server.requests, server.gate


def response_completed(*messages):
    return {
        "type": "response.completed",
        "response": {
            "object": "response",
            "status": "completed",
            "model": "gpt-6-luna",
            "output": list(messages),
            "usage": {"output_tokens": 30},
        },
    }


@pytest.mark.parametrize("route", ["ws", "http", "openrouter"])
@pytest.mark.parametrize(
    ("commentary", "conflicting_replay"),
    [
        ('{"blocks": not JSON', False),
        ('{"blocks":[]}', False),
        pytest.param('{"blocks":[]}', True, id="conflicting-replay"),
    ],
)
async def test_numbered_final_deltas_reach_lifecycle_once_before_completion(
    tmp_path, route, commentary, conflicting_replay
):
    from puripuly_heart.core.photo.capture import PhotoCapture
    from puripuly_heart.core.photo.lifecycle import PhotoLifecycle, PhotoRoute

    photo = await synthetic_photo(tmp_path)
    bbox = [250, 100, 500, 300]
    translation = "Room 7\n호실 11"
    block = {"bbox": bbox, "source": "FINAL\n?", "translation": translation}
    first = '{"blocks":[' + json.dumps(block, ensure_ascii=False)
    opening, rest = first.split("Room 7")
    middle, closing = rest.split("호실 11")
    replay = response_delta("7", index=1, sequence=8)
    message = response_message("comment", "commentary", commentary)
    final = response_message("answer", "final_answer", first + "]}")
    prefix = [
        response_item(message),
        response_delta(commentary, identifier="comment", sequence=0),
        response_item(message, done=True),
        response_item(final, index=1),
        response_delta(opening + "Room ", index=1, sequence=5),
        replay,
        replay,
        response_delta(middle + "호실 ", index=1),
        replay,
        response_delta("1", index=1, sequence=11),
        response_delta("1", index=1, sequence=13),
        response_delta(closing, index=1, sequence=15),
    ]
    events = prefix + [
        response_delta("]}", index=1, sequence=15 if conflicting_replay else 20),
        response_item(final, index=1, done=True),
        response_completed(message, final),
    ]
    snapshots = []
    async with photo_response_wire(route, events, pause_after=len(prefix)) as (
        connection,
        requests,
        release,
    ):
        selected = PhotoRoute("controlled", lambda model: connection)

        async def resolve():
            return selected

        async def prepare(*args, **kwargs):
            return photo

        owner = PhotoLifecycle(
            resolve_route=resolve,
            target_language=lambda: "ko",
            publish=snapshots.append,
            diagnostic=lambda *args: None,
            prepare=prepare,
            temporary_root=tmp_path,
        )
        try:
            captured = PhotoCapture(photo.source_path, 1, (1, 2), 1_234_000_000, time.monotonic())
            assert await owner.captured(captured)
            identifier = owner.snapshot["photo"]["photo_id"]
            assert owner.pull(identifier, "pull")
            async with asyncio.timeout(2):
                while not owner.snapshot["photo"]["blocks"]:
                    await asyncio.sleep(0.001)
            staged = owner.snapshot["photo"]
            assert staged["phase"] == "requesting"
            assert not release.is_set()
            assert owner.request_starts == len(requests) == 1
            assert staged["blocks"][0]["source"] == "FINAL\n?"
            assert staged["blocks"][0]["translation"] == translation
            expected = photo.map_box(tuple(bbox), google=False)
            assert staged["blocks"][0]["bbox"] == list(expected.bbox)
            preparations = [
                snapshot["photo"]["preparations"]
                for snapshot in snapshots
                if snapshot["photo"] and snapshot["photo"]["preparations"]
            ]
            assert preparations[0][0]["source"] is None
            assert any(items[0]["source_line_count"] == 2 for items in preparations)
            assert all(
                item["bbox"] == staged["blocks"][0]["bbox"]
                for items in preparations
                for item in items
            )
            release.set()
            async with asyncio.timeout(2):
                while owner.snapshot["photo"]["phase"] == "requesting":
                    await asyncio.sleep(0.001)
            settled = owner.snapshot["photo"]
            if conflicting_replay:
                assert settled["phase"] == "failed"
                assert settled["failure_code"] == "photo_stream_invalid"
            else:
                assert settled["phase"] == "completed"
            assert settled["blocks"] == staged["blocks"]
            assert owner.request_starts == len(requests) == 1
        finally:
            release.set()
            await owner.close()


@pytest.mark.parametrize("route", ["ws", "http"])
@pytest.mark.parametrize("numbered", [False, True], ids=["unnumbered", "numbered"])
@pytest.mark.parametrize(
    "mode", ["anonymous", "unphased_item", "late_final", "identified_without_added"]
)
async def test_single_unphased_answer_remains_supported_without_assuming_its_phase(
    tmp_path, route, mode, numbered
):
    photo = await synthetic_photo(tmp_path)
    text = '{"blocks":[]}'
    item = response_message(phase=None, text=text)
    events = []
    if mode not in ("anonymous", "identified_without_added"):
        events.append(response_item(item))
    delta = (
        {"type": "response.output_text.delta", "delta": text}
        if mode == "anonymous"
        else response_delta(text)
    )
    if numbered:
        first = {**delta, "delta": text[:-2], "sequence_number": 0.0}
        last = {**delta, "delta": text[-2:], "sequence_number": 2**53 - 1}
        events.extend([first, first, last, last])
    else:
        events.append(delta)
    terminal = {**item, "phase": "final_answer"} if mode == "late_final" else item
    events.append(response_completed(terminal))
    async with photo_response_wire(route, events) as (connection, requests, release):
        result = [event async for event in connection.stream(photo, "ko")]
        assert "".join(event.text for event in result if isinstance(event, PhotoTextDelta)) == text
        assert isinstance(result[-1], PhotoStreamCompleted)
        assert len(requests) == 1


def invalid_photo_outputs():
    comment = response_message("comment", "commentary", '{"blocks":[]}')
    unphased = response_message("answer", None, '{"blocks":[]}')
    other = response_message("other", None, '{"blocks":[]}')
    numbered = response_delta('{"blocks":[]}', sequence=3)
    return [
        [
            response_item(comment),
            response_delta('{"blocks":[]}', identifier="comment"),
            response_completed(comment),
        ],
        [
            response_item(unphased),
            response_delta('{"blocks":[]}'),
            response_item(other, index=1),
            response_delta('{"blocks":[]}', identifier="other", index=1),
            response_completed(unphased, other),
        ],
        [response_item(comment), response_delta('{"blocks":[]}', identifier="wrong")],
        [response_item(comment), {"type": "response.output_text.delta", "delta": '{"blocks":[]}'}],
        [response_item(), response_item(response_message("other"), index=1)],
        [response_delta('{"blocks":[]}'), response_item()],
        [response_item(index=True)],
        [response_item({"type": "reasoning", "id": "answer"}), response_delta('{"blocks":[]}')],
        [response_item(comment), response_item({**comment, "phase": "final_answer"}, done=True)],
        [response_item(comment), response_item(index=1), response_delta('{"blocks":[]}')],
        [
            {"type": "response.output_text.delta", "delta": '{"blocks":[]}{"blocks":[]}'},
            response_completed(comment, response_message()),
        ],
        [response_item(unphased), {**response_delta('{"blocks":[]}'), "content_index": 1}],
        [response_item({**response_message(), "role": "user"})],
        [
            response_item(comment),
            response_item(unphased, index=1),
            response_delta('{"blocks":[]}', index=1),
            response_completed(comment, unphased),
        ],
        pytest.param(
            [response_item(unphased), numbered, {**numbered, "delta": "conflict"}],
            id="same-sequence-different-text",
        ),
        pytest.param(
            [
                response_item(unphased),
                numbered,
                response_delta("", sequence=7),
                response_delta(""),
                numbered,
            ],
            id="older-replay-after-unnumbered-delta",
        ),
        pytest.param(
            [
                response_item(unphased),
                numbered,
                response_item(unphased, done=True),
                response_item(comment, index=1),
                {**numbered, "item_id": "comment", "output_index": 1},
                response_completed({**unphased, "phase": "final_answer"}, comment),
            ],
            id="same-sequence-different-item",
        ),
        pytest.param(
            [
                response_item(unphased),
                numbered,
                {key: value for key, value in numbered.items() if key != "content_index"},
            ],
            id="same-sequence-different-content-index",
        ),
        pytest.param(
            [response_item(unphased), numbered, response_item(unphased, done=True), numbered],
            id="replay-after-item-done",
        ),
        *(
            pytest.param(
                [response_item(unphased), {**numbered, "sequence_number": sequence}],
                id=f"invalid-sequence-{sequence}",
            )
            for sequence in (None, True, -1, 0.5, "1", 2**53)
        ),
    ]


@pytest.mark.parametrize("route", ["ws", "http"])
@pytest.mark.parametrize("events", invalid_photo_outputs())
async def test_invalid_responses_output_never_publishes_photo_text(tmp_path, route, events):
    photo = await synthetic_photo(tmp_path)
    received = []
    terminal = (
        events if events[-1]["type"] == "response.completed" else [*events, response_completed()]
    )
    async with photo_response_wire(route, terminal) as (connection, requests, release):
        with pytest.raises(PhotoProviderError) as failure:
            async for event in connection.stream(photo, "ko"):
                received.append(event)
        assert failure.value.code == "photo_stream_invalid"
        assert not failure.value.retryable
        assert not any(
            isinstance(event, (PhotoTextDelta, PhotoStreamCompleted)) for event in received
        )
        assert len(requests) == 1
