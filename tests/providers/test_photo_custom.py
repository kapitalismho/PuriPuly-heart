from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from puripuly_heart.app.adapters.photo_provider import PhotoProviderAdapter, photo_route_kind
from puripuly_heart.config.photo_server import parse_photo_extra_body, photo_endpoint
from puripuly_heart.config.settings_vnext.schema import PhotoIntent
from puripuly_heart.core.photo.coordinates import calibrated_coordinates, inferred_coordinates
from puripuly_heart.core.photo.image import PhotoImageError, PreparedPhoto
from puripuly_heart.core.photo.parsing import PhotoBlock, PhotoBlockParser
from puripuly_heart.core.photo.prompt import custom_photo_prompt
from puripuly_heart.core.photo.protocol import PhotoProviderError, PhotoRequestSent, PhotoTextDelta
from puripuly_heart.providers.photo_custom import PhotoChatClient


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/", "/v1/chat/completions/"])
def test_base_url(suffix):
    assert (
        photo_endpoint("http://127.0.0.1:11434" + suffix)
        == "http://127.0.0.1:11434/v1/chat/completions"
    )
    assert photo_endpoint("https://host/chat/completions") == "https://host/chat/completions"
    assert (
        photo_endpoint("https://[::1]:1234/api/v1") == "https://[::1]:1234/api/v1/chat/completions"
    )


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://host",
        "http://",
        "http://user:pass@host",
        "https://@host",
        "https://host/?",
        "http://host:65536",
        "http://999.0.0.1",
        "http://127.0.0.001:8080",
        "http://host?q=x",
        "http://foo#bar",
        "http://a b",
        "http://foo\\bar",
    ],
)
def test_invalid_url(url):
    with pytest.raises(ValueError):
        photo_endpoint(url)


@pytest.mark.parametrize(
    "body",
    [
        "[1]",
        "bad",
        '{"model":"override"}',
        '{"messages":[]}',
        '{"stream":false}',
        '{"options":{"messages":[]}}',
        '{"chat_template_kwargs":{"apiKey":"x"}}',
        '{"auth-token":"x"}',
        '{"authentication":"example-secret"}',
        '{"params":[{"clientKey":"x"}]}',
        '{"auth_options":{"name":"authentication","value":"x"}}',
        '{"extra_headers":{}}',
        '{"a":[{"client_secret":1}]}',
        '{"temp":NaN}',
    ],
)
def test_invalid_body(body):
    with pytest.raises(ValueError):
        parse_photo_extra_body(body)


@pytest.mark.parametrize(
    ("model", "mode"),
    [
        ("org/Qwen3-VL-8B-Q4_K_M", "normalized_xyxy"),
        ("Qwen4-35B-A3B", "normalized_xyxy"),
        ("unsloth/Qwen4-35B-A3B-UD-Q3_K_XL.gguf", "normalized_xyxy"),
        ("qwen4:35b", "normalized_xyxy"),
        ("Qwen4.5-35B", None),
        ("notqwen4", None),
        ("Qwen2.5vl:7b", "pixel_xyxy"),
        ("gemma4:26b", "normalized_yxyx"),
        ("gemma-3-27b", None),
        ("local-model", None),
        ("notgemma4", None),
    ],
)
def test_family_conventions(model, mode):
    assert inferred_coordinates(model) == mode


@pytest.mark.parametrize(
    ("mode", "boxes"),
    [
        ("pixel_xyxy", [(80, 105, 352, 162), (916, 303, 1133, 359)]),
        ("normalized_xyxy", [(62, 146, 275, 225), (716, 421, 885, 499)]),
        ("normalized_yxyx", [(146, 62, 225, 275), (421, 716, 499, 885)]),
    ],
)
def test_probe_and_portrait_mapping(mode, boxes):
    blocks = [
        PhotoBlock(box, word, word) for box, word in zip(boxes, ("NORTH", "RIVER"), strict=True)
    ]
    assert calibrated_coordinates(blocks) == mode
    with pytest.raises(PhotoProviderError, match="uncertain"):
        calibrated_coordinates([blocks[0], blocks[0]])
    image = PreparedPhoto("jpeg", Path("file"), 600, 1280, 1, 60, 0, 1)
    box = {
        "pixel_xyxy": (72, 256, 576, 640),
        "normalized_xyxy": (100, 200, 800, 500),
        "normalized_yxyx": (200, 100, 500, 800),
    }[mode]
    assert image.map_box(box, google=False, coordinates=mode).bbox == (12, 256, 516, 640)
    with pytest.raises(PhotoImageError, match="coordinate_space_mismatch"):
        image.map_box((0, 0, 1500, 1600), google=False, coordinates=mode)


@pytest.fixture
def wire(monkeypatch):
    requests = []
    replies = []

    def respond(request):
        requests.append(request)
        response = replies.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    original = httpx.AsyncClient

    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return original(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return requests, replies


def reply(text):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text, "reasoning": "[]"}, "finish_reason": "stop"}]
        },
    )


def sse(*deltas, end="data: [DONE]\n\n"):
    data = "".join(
        "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n" for delta in deltas
    )
    return httpx.Response(
        200, text=data + end, headers={"content-type": "text/event-stream; charset=utf-8"}
    )


def chat(extra=None):
    return PhotoChatClient(
        "https://private-host/v1/chat/completions", "private-id", "private-key", extra or {}
    )


async def collect(client):
    return [
        delta
        async for delta in client.stream(
            "jpeg", custom_photo_prompt("ko", 1280, 720, "normalized_xyxy")
        )
    ]


async def test_reasoning_is_not_an_answer_and_streaming_releases_complete_blocks(wire, caplog):
    caplog.set_level(logging.DEBUG)
    requests, replies = wire
    first = '{"blocks":[{"bbox_2d":[0,0,500,500],"source":"hi","translation":"안녕"}'
    replies.append(
        sse(
            {"reasoning_content": "[wrong]", "reasoning": "{}"},
            {"content": "<thi"},
            {"content": 'nk>{"blocks":[]}</th'},
            {"content": "ink>" + first},
            {"content": "]}"},
        )
    )
    parts = await collect(chat({"temperature": 0.2}))
    assert parts == [first, "]}"]
    parser = PhotoBlockParser(custom=True)
    assert parser.feed(parts[0])[-1].translation == "안녕"
    payload = json.loads(requests[0].content)
    assert payload["stream"] and payload["temperature"] == 0.2 and "reasoning_effort" not in payload
    assert payload["messages"][1]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,jpeg"
    assert requests[0].headers["authorization"] == "Bearer private-key"
    assert "private-" not in caplog.text


async def test_inline_thinking_is_discarded_without_changing_quoted_photo_text(wire):
    _, replies = wire
    parts = ["[answer] {<th", 'ink>{"wrong":2}</think>"blocks":[{"source":"<think>show</think>"}]}']
    replies.append(sse(*({"content": part} for part in parts)))
    assert "".join(await collect(chat())) == '{"blocks":[{"source":"<think>show</think>"}]}'


async def test_multiline_sse_frames_preserve_incremental_answers(wire):
    _, replies = wire
    replies.append(
        httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'event: message\r\ndata: {"choices":\r\n: keepalive\r\ndata: [{"delta":{"content":"{"}}]}\r\n\r\n'
                'data: {"choices":[{"delta":{"content":"}"}}]}\n\ndata: [DONE]\n\n'
            ),
        )
    )
    assert await collect(chat()) == ["{", "}"]


@pytest.mark.parametrize("streaming", [False, True])
async def test_top_level_array_cannot_masquerade_as_empty_photo(wire, streaming):
    _, replies = wire
    body = '[{"blocks":[]},{"blocks":[{"bbox":[1,2,3,4],"source":"A","translation":"B"}]}]'
    replies.append(sse({"content": "["}, {"content": body[1:]}) if streaming else reply(body))
    with pytest.raises(PhotoProviderError, match="photo_stream_invalid"):
        await collect(chat())


async def test_schema_retry_respects_error_location_not_echoed_request(wire):
    requests, replies = wire
    client = chat()
    for error in [
        {
            "error": {"message": "unknown model"},
            "request": {"response_format": {"type": "json_schema"}},
        },
        {
            "detail": [
                {
                    "loc": ["body", "model"],
                    "msg": "invalid choice",
                    "request": {"response_format": {}},
                }
            ]
        },
        {"message": "invalid value", "request": {"response_format": {}}},
        {"message": 'invalid input; request: {"response_format":{"type":"json_schema"}}'},
        {"error": {"param": "model", "message": "invalid value when response_format is set"}},
    ]:
        replies.append(httpx.Response(422, json=error))
        with pytest.raises(PhotoProviderError):
            await collect(client)
    assert len(requests) == 5
    replies.extend(
        [
            httpx.Response(
                422,
                json={
                    "detail": [
                        {
                            "loc": ["body", "response_format"],
                            "msg": "Extra inputs are not permitted",
                        }
                    ]
                },
            ),
            reply('{"blocks":[]}'),
        ]
    )
    assert await collect(client) == ['{"blocks":[]}']
    assert "response_format" not in json.loads(requests[-1].content)


@pytest.mark.parametrize("status", [400, 422])
async def test_schema_retry_is_once_and_cached_only_on_success(wire, status):
    requests, replies = wire
    client = chat()
    for code in (500, 200):
        replies.extend(
            [
                httpx.Response(status, json={"error": {"message": "unsupported response_format"}}),
                reply('<think>[]</think>{"blocks":[]}') if code == 200 else httpx.Response(code),
            ]
        )
    with pytest.raises(PhotoProviderError):
        await collect(client)
    assert await collect(client) == ['{"blocks":[]}']
    replies.append(reply('{"blocks":[]}'))
    await collect(client)
    assert ["response_format" in json.loads(r.content) for r in requests] == [
        True,
        False,
        True,
        False,
        False,
    ]


@pytest.mark.parametrize("status", [301, 401, 403, 404, 408, 429, 500, 503])
async def test_no_schema_retry_for_other_statuses(wire, status):
    requests, replies = wire
    replies.append(
        httpx.Response(status, text="response_format", headers={"Location": "https://elsewhere/"})
    )
    with pytest.raises(PhotoProviderError):
        await collect(chat())
    assert len(requests) == 1


async def test_no_schema_retry_after_output_timeout_or_explicit_override(wire):
    requests, replies = wire
    client = chat()
    for failure in [
        sse({"content": "{"}, end='data: {"error":"json_schema"}\n\n'),
        httpx.ReadTimeout("private-timeout"),
        httpx.Response(400, text="bad model"),
        httpx.Response(
            422,
            json={
                "detail": [
                    {
                        "loc": ["body", "model"],
                        "msg": "missing",
                        "input": {"response_format": {"type": "json_schema"}},
                    }
                ]
            },
        ),
        httpx.Response(400, text="authentication required for response_format"),
        sse({"reasoning": "{}"}),
        sse({"content": "{}"}, end=""),
    ]:
        replies.append(failure)
        with pytest.raises(PhotoProviderError) as error:
            await collect(client)
        assert "private" not in str(error.value)
    replies.append(httpx.Response(422, text="response_format"))
    with pytest.raises(PhotoProviderError):
        await collect(chat(parse_photo_extra_body('{"response_format":{"type":"json_object"}}')))
    assert json.loads(requests[-1].content)["response_format"] == {"type": "json_object"}
    assert len(requests) == 8


async def test_route_identity_is_private_and_calibration_precedes_upload(wire, tmp_path):
    requests, replies = wire
    settings = PhotoIntent(route="custom", model="private-alias")
    store = {"local_llm_api_key": "ignored"}
    cache = tmp_path / "coordinates.json"

    def adapter():
        return PhotoProviderAdapter(
            None,
            lambda: store,
            selected_route=lambda: "custom",
            photo_settings=lambda: settings,
            calibration_path=cache,
        )

    owner = adapter()
    route = await owner.resolve_route()
    assert photo_route_kind(route) == "custom" and "private" not in route.identity
    image = PreparedPhoto("actual-image", Path("file"), 1280, 720, 1, 0, 0, 0)

    async def run(route):
        conn = route.connect(None)
        await conn.preopen()
        return [event async for event in conn.stream(image, "ko")]

    assert not requests
    replies.append(reply('{"blocks":[]}'))
    with pytest.raises(PhotoProviderError, match="uncertain"):
        await run(route)
    assert len(requests) == 1 and b"actual-image" not in requests[0].content
    probe = '{"blocks":[{"bbox_2d":[146,62,225,275],"source":"NORTH","translation":"NORTH"},{"bbox_2d":[421,716,499,885],"source":"RIVER","translation":"RIVER"}]}'
    replies.extend([reply(probe), reply('{"blocks":[]}'), reply('{"blocks":[]}')])
    for current in [route, None]:
        events = await run(current or await adapter().resolve_route())
        assert (
            isinstance(events[0], PhotoRequestSent) and events[0].coordinates == "normalized_yxyx"
        )
        assert isinstance(events[1], PhotoTextDelta)
    assert [b"actual-image" in r.content for r in requests] == [False, False, True, True]
    assert all("authorization" not in r.headers for r in requests)
    assert b"box_2d" in requests[-1].content and "private" not in cache.read_text()
    original = settings
    for changes in [
        dict(base_url="https://other"),
        dict(model="alias"),
        dict(extra_body={"temperature": 1}),
        dict(coordinates="pixel_xyxy"),
    ]:
        settings = replace(original, **changes)
        assert (await owner.resolve_route()).identity != route.identity
    settings = original
    store["photo_api_key"] = "another-key"
    assert (await owner.resolve_route()).identity != route.identity
    assert owner.custom_coordinates is None
    replies.append(reply(probe))
    assert await owner.test_coordinates() == "normalized_yxyx"
    replies.append(reply('{"blocks":[]}'))
    with pytest.raises(ValueError):
        await owner.test_coordinates()
    assert owner.custom_coordinates == "normalized_yxyx"
    restarted = adapter()
    await restarted.resolve_route()
    assert restarted.custom_coordinates == "normalized_yxyx"
    for settings in [
        replace(original, base_url="ftp://bad"),
        replace(original, base_url="http://999.0.0.1"),
        replace(original, model=" "),
        replace(original, extra_body={"token": "secret"}),
    ]:
        assert await owner.resolve_route() is None


async def test_keepalive_probe_has_deadline_and_does_not_block_a_healthy_pull(
    wire, monkeypatch, tmp_path
):
    requests, replies = wire
    settings = PhotoIntent(route="custom", model="alias")
    owner = PhotoProviderAdapter(
        None,
        dict,
        selected_route=lambda: "custom",
        photo_settings=lambda: settings,
        calibration_path=tmp_path / "cache.json",
    )
    route = await owner.resolve_route()
    entered = asyncio.Event()

    class Keepalive(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            while True:
                yield b": keepalive\n\n"
                await asyncio.sleep(0.005)

    monkeypatch.setattr("puripuly_heart.app.adapters.photo_provider._CALIBRATION_TIMEOUT", 0.5)
    replies.extend(
        [
            httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Keepalive()),
            reply(
                '{"blocks":[{"bbox":[80,105,352,162],"source":"NORTH","translation":"NORTH"},{"bbox":[916,303,1133,359],"source":"RIVER","translation":"RIVER"}]}'
            ),
            reply('{"blocks":[]}'),
        ]
    )
    test = asyncio.create_task(owner.test_coordinates())
    async with asyncio.timeout(3):
        await entered.wait()
        conn = route.connect(None)
        image = PreparedPhoto("actual", Path("file"), 1280, 720, 1, 0, 0, 0)
        events = [event async for event in conn.stream(image, "ko")]
        assert events[0].coordinates == "pixel_xyxy" and not test.done()
        with pytest.raises(ValueError, match="calibration failed"):
            await test
    assert owner.custom_coordinates == "pixel_xyxy"
    assert len(requests) == 3 and b"actual" in requests[-1].content
