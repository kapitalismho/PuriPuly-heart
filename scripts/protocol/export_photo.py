"""Write how the Python core asks photo services and what it makes of their answers.

python scripts/protocol/export_photo.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from unittest.mock import patch

import httpx

from puripuly_heart.app.adapters.photo_provider import PhotoProviderAdapter
from puripuly_heart.config.settings_vnext.schema import PhotoIntent
from puripuly_heart.core import network_clients
from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.photo.coordinates import calibrated_coordinates, calibration_request
from puripuly_heart.core.photo.image import PhotoImageError, PreparedPhoto
from puripuly_heart.core.photo.parsing import PhotoBlock, PhotoBlockParser, PhotoParseError
from puripuly_heart.core.photo.prompt import photo_instructions, render_photo_prompt
from puripuly_heart.core.photo.protocol import (
    PhotoProviderError,
    PhotoStreamCompleted,
    PhotoTextDelta,
)
from puripuly_heart.providers.photo import (
    GooglePhotoConnection,
    LunaPhotoConnection,
    OpenAIPhotoConnection,
    RelayPhotoConnection,
)
from puripuly_heart.providers.photo_custom import CustomPhotoConnection, PhotoChatClient

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "protocol/values/photo"
JPEG = "/9j/2Q=="
KEY = "test-key"
MODES = ("pixel_xyxy", "normalized_xyxy", "normalized_yxyx")
SEEDS = 260
GOOD = '{"blocks":[{"bbox":[80,105,352,162],"source":"NORTH","translation":"북쪽"}]}'
OPTIONS = {
    "temperature": 0.2,
    "top_k": 40,
    "chat_template_kwargs": {"enable_thinking": False, "note": "끝\u007f"},
    "min_p": 1e-05,
}


def picture(width: int = 2560, height: int = 1440, **placed: Any) -> PreparedPhoto:
    return PreparedPhoto(
        **{
            "source_path": Path("source.png"),
            "jpeg_base64": JPEG,
            "source_width": width,
            "source_height": height,
            "scale": 0.5,
            "offset_x": 0,
            "offset_y": 0,
            "preparation_ms": 0.0,
        }
        | placed
    )


class Token:
    async def access_token(self) -> str:
        return KEY

    def invalidate_access_token(self, token: str) -> None:
        pass


class Socket:
    def __init__(self, events: list[Any]) -> None:
        self.sent: list[str] = []
        self.events = iter(events)

    async def send(self, text: str) -> None:
        self.sent.append(text)

    async def recv(self) -> str:
        for event in self.events:
            return event if isinstance(event, str) else json.dumps(event)
        raise OSError

    async def close(self) -> None:
        pass


class Server:
    def __init__(self) -> None:
        self.bodies: list[bytes] = []
        self.answers: list[tuple[int, dict, bytes]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["content-length"])
                server.bodies.append(self.rfile.read(length))
                status, headers, body = server.answers.pop(0)
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_: Any) -> None:
                pass

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self._http.server_port}/v1/chat/completions"

    def __enter__(self) -> Server:
        Thread(target=self._http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self._http.shutdown()
        self._http.server_close()


def problem(error: PhotoProviderError) -> dict:
    told: dict[str, Any] = {"code": error.code}
    if error.retryable:
        told["again"] = True
    if error.quota:
        told["quota"] = True
    if error.retry_after is not None:
        told["wait"] = error.retry_after
    return told


async def heard(connection: Any, image: PreparedPhoto, language: str) -> dict:
    texts: list[str] = []
    told: dict[str, Any] = {}
    try:
        async for event in connection.stream(image, language):
            if isinstance(event, PhotoTextDelta):
                texts.append(event.text)
            elif isinstance(event, PhotoStreamCompleted):
                told = {"model": event.model, "usage": event.usage}
    except PhotoProviderError as error:
        told = {"problem": problem(error)}
    return {"text": "".join(texts), **told}


def answering(
    bodies: list[bytes], status: int, headers: dict[str, str], body: bytes
) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"name": request.url.path.removeprefix("/v1beta/")})
        bodies.append(request.content)
        return httpx.Response(status, headers=headers, content=body)

    return answer


async def asked(
    service: str,
    *,
    language: str = "ko",
    image: PreparedPhoto | None = None,
    answer: tuple[int, dict[str, str], bytes] = (500, {}, b""),
    detail: tuple[bool, bool] = (True, True),
    tuning: dict[str, str] | None = None,
) -> tuple[bytes, dict]:
    bodies: list[bytes] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(answering(bodies, *answer)))
    layout, font = detail

    async def token() -> str:
        return KEY

    if service in ("gemini-helium", "gemini-3.5-flash-lite"):
        connection: Any = GooglePhotoConnection(
            KEY,
            model=service,
            http_factory=lambda: client,
            layout=layout,
            font=font,
            **tuning or {},
        )
    elif service == "openai":
        connection = OpenAIPhotoConnection(KEY, client=client, layout=layout, font=font)
    else:
        connection = RelayPhotoConnection("https://relay.example/v1/photo", token, client=client)
        connection._request_id = "0" * 32
    traced = client.stream

    def stream(*arguments: Any, extensions: dict, **options: Any) -> Any:
        connection._sent()
        return traced(*arguments, **options)

    client.stream = stream  # type: ignore[method-assign]
    result = await heard(connection, image or picture(), language)
    await client.aclose()
    return bodies[0], result


async def asked_chatgpt(
    events: list[Any], language: str = "ko", image: PreparedPhoto | None = None, **options: Any
) -> tuple[str, dict]:
    socket = Socket(events)

    async def connect(*_: Any, **__: Any) -> Socket:
        return socket

    with patch.object(network_clients, "external_websocket_connect", connect):
        result = await heard(
            LunaPhotoConnection(Token(), **options),  # type: ignore[arg-type]
            image or picture(),
            language,
        )
    return socket.sent[0], result


async def asked_custom(
    server: Server,
    answers: list[tuple[int, dict, bytes]],
    *,
    mode: str = "pixel_xyxy",
    options: dict | None = None,
    language: str = "ko",
    image: PreparedPhoto | None = None,
    rounds: int = 1,
) -> tuple[list[str], list[dict]]:
    server.answers = list(answers)
    server.bodies = []
    client = PhotoChatClient(server.address, "own-model", KEY, options or {})

    async def coordinates() -> str:
        return mode

    results = []
    for _ in range(rounds):
        connection = CustomPhotoConnection(client, coordinates)
        results.append(await heard(connection, image or picture(), language))
    return [body.decode() for body in server.bodies], results


def digest(value: bytes | str) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


async def requests() -> dict:
    details = {"plain": (False, False), "layout": (True, False), "font": (True, True)}
    portrait = picture(1440, 2560)
    whole = {}
    digests = []
    with Server() as server:
        for service in ("gemini-helium", "gemini-3.5-flash-lite", "openai", "relay"):
            body, _ = await asked(service)
            whole[service] = body.decode()
            for language in SUPPORTED_LANGUAGES:
                body, _ = await asked(service, language=language, image=portrait)
                digests.append([service, language, "font", digest(body)])
            for name, detail in details.items():
                body, _ = await asked(service, image=portrait, detail=detail)
                if service != "relay":
                    digests.append([service, "ko", name, digest(body)])
        whole["chatgpt"], _ = await asked_chatgpt([])
        for language in SUPPORTED_LANGUAGES:
            body, _ = await asked_chatgpt([], language, portrait)
            digests.append(["chatgpt", language, "font", digest(body)])
        custom = []
        refusal = [(500, {}, b"")]
        for mode in MODES:
            for options in ({}, OPTIONS, {"response_format": {"type": "json_object"}}):
                bodies, _ = await asked_custom(server, refusal, mode=mode, options=options)
                custom.append({"mode": mode, "options": options, "body": bodies[0]})
    tuned = []
    for service in ("gemini-helium", "gemini-3.5-flash-lite"):
        for thinking in ("minimal", "low", "medium"):
            for resolution in ("MEDIA_RESOLUTION_HIGH", "MEDIA_RESOLUTION_ULTRA_HIGH"):
                tuning = {"thinking_level": thinking, "media_resolution": resolution}
                body, _ = await asked(service, tuning=tuning)
                tuned.append([service, thinking, resolution, digest(body)])
    jpeg, prompt = calibration_request()
    return {
        "whole": [{"service": service, "body": body} for service, body in whole.items()],
        "digests": digests,
        "tuned": tuned,
        "custom": custom,
        "measuring": {
            "picture": digest(jpeg),
            "instructions": prompt.instructions,
            "user_message": prompt.user_message,
            "schema": prompt.schema,
        },
    }


def contract() -> dict:
    def variant(*, layout: bool, font: bool) -> dict:
        prompt = render_photo_prompt("en", layout=layout, font=font)
        return {
            "instructions": photo_instructions(layout=layout, font=font),
            "schema": prompt.schema,
        }

    return {
        **variant(layout=False, font=False),
        "layout": variant(layout=True, font=False),
        "font": variant(layout=True, font=True),
        "languages": {code: language.name for code, language in SUPPORTED_LANGUAGES.items()},
    }


def block(block: PhotoBlock) -> dict:
    return {name: value for name, value in asdict(block).items() if value is not None}


def parsed(naming: str, chunks: list[str]) -> dict:
    parser = PhotoBlockParser(google=naming == "google", custom=naming == "any")
    events = []
    for chunk in chunks:
        found = []
        for event in parser.feed(chunk):
            told = {name: value for name, value in asdict(event).items() if value is not None}
            told.pop("contour", None)
            told.pop("source_line_count", None)
            found.append(told)
        events.append(found)
    try:
        blocks: list[dict] | None = [block(found) for found in parser.finish()]
    except PhotoParseError:
        blocks = None
    return {"naming": naming, "chunks": chunks, "events": events, "blocks": blocks}


def answers() -> list[dict]:
    chance = random.Random(720)
    one = {
        "source": "NORTH\nEXIT",
        "layout": "heading_left",
        "font": "round",
        "translation": "북쪽 😀",
    }
    texts = {
        "pixels": [
            GOOD,
            '{"blocks":[]}',
            '```json\n{"blocks": [\n {"bbox": [ -1, 2 ,3 , 4 ], "source": "a\\"b\\u00e9\\ud83d\\ude00", "layout": "nowhere", "font": "serif", "translation": "ㄱ\\n"}\n]}\n```',
            json.dumps({"blocks": [{"bbox": [1, 2, 3, 4], **one}, {**one, "bbox": [5, 6, 7, 8]}]}),
            '{"style":{"a":[1,"}"]},"blocks":[{"font":{"x":"]"},"bbox":[1,2,3,4],"text_style":null,"source":"","translation":" "}],"weight":7}',
            '{"blocks":[{"bbox":[1,2,3],"source":"a","translation":"b"}]}',
            '{"blocks":[{"bbox":[1.5,2,3,4],"source":"a","translation":"b"}]}',
            '{"blocks":[{"bbox":[1,2,3,4],"bbox":[1,2,3,4],"source":"a","translation":"b"}]}',
            '{"blocks":[{"bbox":[1,2,3,4],"source":"a"}]}',
            '{"blocks":[{"bbox":[01,2,3,4],"source":"a","translation":"b"}]}',
            '{"blocks":[{"bbox":[1,2,3,4],"source":"a\nb","translation":"b"}]}',
            '{"blocks":[],"blocks":[]}',
            '{"other":1,"blocks":[]}',
            '[{"bbox":[1,2,3,4]}]',
            '{"blocks":[{"bbox":[1,2,3,4],"source":"a","fontSize":12,"translation":"b"},]}',
            '{"blocks":[]}{"blocks":[1]}',
            '{"palette":nope,"blocks":[]}',
            "",
        ],
        "google": [
            json.dumps({"blocks": [{"box_2d": [146, 63, 225, 275], **one}]}, ensure_ascii=False),
            GOOD,
        ],
        "any": [
            json.dumps({"blocks": [{"bbox_2d": [1, 2, 3, 4], **one}]}),
            GOOD,
            '{"blocks":[{"box_2d":[1,2,3,4],"bbox":[1,2,3,4],"source":"a","translation":"b"}]}',
        ],
    }
    cases = []
    for naming, whole in texts.items():
        for text in whole:
            cases.append(parsed(naming, [text]))
            cases.append(parsed(naming, list(text)) | {"events": None})
    for _ in range(SEEDS):
        naming = chance.choice(list(texts))
        text = list(chance.choice(texts[naming]))
        for _ in range(chance.randint(0, 2)):
            at = chance.randrange(len(text) + 1)
            text[at : at + chance.randint(0, 2)] = chance.choice(
                ["", '"', "\\", ",", "}", "]", "[", "{", "0", "-", " ", "\n", "\\u", "é", ":"]
            )
        chunks = []
        while text:
            size = chance.randint(1, 40)
            chunks.append("".join(text[:size]))
            text = text[size:]
        case = parsed(naming, chunks)
        if not re.search(r"\\ud[89a-f]", json.dumps(case["events"]).replace("\\ud83d\\ude00", "")):
            cases.append(case)
    return cases


def sse(*events: Any) -> bytes:
    return "".join(
        f"data: {event if isinstance(event, str) else json.dumps(event, ensure_ascii=False)}\n\n"
        for event in events
    ).encode()


def google_scripts() -> list[bytes]:
    def said(text: Any, **more: Any) -> dict:
        return {"candidates": [{"content": {"parts": [{"text": text}]}, **more}]}

    stop = {"finishReason": "STOP"}
    return [
        sse(said('{"blo'), said("cks", modelVersion="gemini-x"), said('":[]}', **stop)),
        sse(
            {"modelVersion": "gemini-y", "usageMetadata": {"totalTokenCount": 7}},
            said("a"),
            said("", **stop),
            "[DONE]",
        ),
        b": note\r\ndata: " + json.dumps(said("a", **stop)).encode() + b"\r\n\r\n",
        b"data:" + json.dumps(said("a", **stop)).encode(),
        sse({"candidates": [{"content": {"parts": [{"text": "x", "thought": True}]}, **stop}]}),
        sse(said("a")),
        sse(said("a", **stop), said("b")),
        sse(said("a", **stop), said("b", **stop)),
        sse(said(3, **stop)),
        sse(said("a", finishReason="SAFETY")),
        sse(said("a", finishReason="MAX_TOKENS")),
        sse(said("a", safetyRatings=[{"blocked": True}])),
        sse(said("a", safetyRatings=[{"blocked": False}], **stop)),
        sse({"promptFeedback": {"blockReason": "OTHER"}}),
        sse({"candidates": [{}, {}]}),
        sse({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}),
        sse({"error": {"code": 503, "status": "UNAVAILABLE"}}),
        sse({"error": {"code": 400, "status": "INVALID_ARGUMENT"}}),
        sse({"error": {"code": 403, "status": "PERMISSION_DENIED"}}),
        sse({"error": "broken"}),
        sse([1]),
        sse("{"),
        b"",
    ]


def response_scripts() -> list[list[Any]]:
    def item(index: int, name: str, phase: str | None = None, kind: str = "message") -> dict:
        told: dict[str, Any] = {"type": kind, "id": name}
        if kind == "message":
            told["role"] = "assistant"
        if phase:
            told["phase"] = phase
        return {"output_index": index, "item": told}

    def added(*arguments: Any, **options: Any) -> dict:
        return {"type": "response.output_item.added", **item(*arguments, **options)}

    def done(*arguments: Any, **options: Any) -> dict:
        return {"type": "response.output_item.done", **item(*arguments, **options)}

    def delta(text: Any, index: int | None = None, name: str | None = None, **more: Any) -> dict:
        place = {} if index is None else {"output_index": index, "item_id": name}
        return {"type": "response.output_text.delta", "delta": text, **place, **more}

    def completed(*output: dict, **more: Any) -> dict:
        response = {"status": "completed", "output": [told["item"] for told in output], **more}
        return {"type": "response.completed", "response": response}

    final, comment = "final_answer", "commentary"
    failing = [
        {"code": "insufficient_quota"},
        {"code": "invalid_api_key"},
        {"code": "rate_limit_exceeded"},
        {"code": "content_filter"},
        {"code": "server_error"},
        {"code": 429},
        {"code": 500},
        None,
        "broken",
    ]
    return [
        [delta("a"), delta("b"), completed(model="luna-1", usage={"total_tokens": 3})],
        [delta("a", 0, "m"), completed(item(0, "m"))],
        [delta("a", 0, "m"), completed(item(0, "other"))],
        [delta("a", 0, "m"), completed(item(0, "m", comment))],
        [delta("a", 0, "m"), completed(item(0, "m"), item(1, "n"))],
        [delta("a", 0, "m"), delta("b", 1, "n"), completed()],
        [added(0, "m", final), delta("a", 0, "m"), done(0, "m", final), completed()],
        [added(0, "m"), delta("a", 0, "m"), done(0, "m", final), completed(item(0, "m", final))],
        [added(0, "m"), delta("a", 0, "m"), done(0, "m"), completed(item(0, "m"))],
        [added(0, "m"), delta("a", 0, "m"), completed()],
        [
            added(0, "r", kind="reasoning"),
            done(0, "r", kind="reasoning"),
            added(1, "c", comment),
            delta("thinking", 1, "c"),
            done(1, "c", comment),
            added(2, "m", final),
            delta("a", 2, "m"),
            delta("b", 2, "m"),
            done(2, "m", final),
            completed(item(0, "r", kind="reasoning"), item(1, "c", comment), item(2, "m", final)),
        ],
        [
            added(0, "c"),
            delta("x", 0, "c"),
            done(0, "c"),
            added(1, "m"),
            delta("a", 1, "m"),
            done(1, "m"),
            completed(item(0, "c", comment), item(1, "m", final)),
        ],
        [added(0, "c"), added(1, "m"), completed()],
        [added(0, "m", comment), delta("a", 0, "m"), completed()],
        [added(0, "m", final), done(0, "m", comment)],
        [added(0, "m", final), added(1, "n", final)],
        [added(1, "m"), added(0, "n")],
        [added(0, "m"), added(1, "m")],
        [added(0, "m", "other")],
        [done(0, "m")],
        [added(0, "m"), done(0, "m"), done(0, "m")],
        [added(0, "m"), done(0, "m"), delta("a", 0, "m")],
        [added(0, "m"), delta("a")],
        [delta("a"), added(0, "m")],
        [added(0, "r", kind="reasoning"), delta("a", 0, "r")],
        [added(0, "m", final), delta("a", 0, "m"), completed(item(0, "m", final), item(1, "n"))],
        [{"type": "response.output_item.added", "output_index": 0, "item": {"id": "m"}}],
        [
            {
                "type": "response.output_item.added",
                "output_index": True,
                "item": item(0, "m")["item"],
            }
        ],
        [delta(3)],
        [delta("a", content_index=0), completed()],
        [delta("a", content_index=1)],
        [delta("a", sequence_number=1), delta("a", sequence_number=1), completed()],
        [delta("a", sequence_number=1), delta("b", sequence_number=1)],
        [delta("a", sequence_number=2), delta("b", sequence_number=1)],
        [delta("a", sequence_number=1.0), delta("b", sequence_number=2.5)],
        [delta("a", sequence_number=-1)],
        [delta("a"), completed({"item": {"type": "message", "role": "user", "id": "m"}})],
        [
            delta("a"),
            completed(
                {
                    "item": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "refusal"}],
                    }
                }
            ),
        ],
        [{"type": "response.refusal.delta", "delta": "no"}],
        [{"type": "response.completed", "response": {"status": "incomplete"}}],
        [{"type": "response.completed", "response": {}}],
        [{"type": "response.completed"}],
        [{"type": "completed", "response": {"status": "completed"}}],
        [{"type": "text_delta", "text": "a"}, delta("b"), completed()],
        [{"type": "response.created"}, delta("a"), completed()],
        [delta("a")],
        *([{"type": "response.failed", "response": {"error": error}}] for error in failing),
        *([{"type": "error", "error": error}] for error in failing),
        [{"type": "response.incomplete", "response": {"error": {"code": "max_tokens"}}}],
        [{"type": "response.incomplete"}],
        ["{"],
        ["[1]"],
    ]


def relay_scripts() -> list[list[Any]]:
    done = {
        "type": "completed",
        "response": {"status": "completed", "model": "m", "usage": {"a": 1}},
    }
    return [
        [{"type": "text_delta", "text": '{"blocks"'}, {"type": "text_delta", "text": ":[]}"}, done],
        [
            {"type": "text_delta", "text": ""},
            {"type": "completed", "response": {"status": "completed"}},
        ],
        [{"type": "text_delta", "text": "a"}],
        [{"type": "text_delta", "text": 3}],
        [{"type": "completed", "response": {"status": "incomplete"}}],
        [{"type": "completed"}],
        [{"type": "response.completed", "response": {"status": "completed"}}],
        [{"type": "response.output_text.delta", "delta": "a"}],
        [{"type": "error", "error": {"code": "rate_limit_exceeded"}}],
        [{"type": "error", "error": {"code": "service_unavailable"}}],
        [{"type": "error"}],
        [{"type": "heartbeat"}, done],
        [
            {
                "type": "completed",
                "response": {"status": "completed", "output": [{"content": [{"type": "refusal"}]}]},
            }
        ],
    ]


def refusals() -> list[tuple[int, dict[str, str], bytes]]:
    as_json = {"content-type": "application/json"}

    def error(**fields: Any) -> bytes:
        return json.dumps({"error": fields}).encode()

    return [
        (400, as_json, error(status="INVALID_ARGUMENT", details=[{"reason": "API_KEY_INVALID"}])),
        (400, as_json, error(status="INVALID_ARGUMENT")),
        (400, as_json, error(status="UNAUTHENTICATED")),
        (401, as_json, error(code="service_authentication_failed")),
        (401, as_json, error(code="other")),
        (401, {"content-type": "text/plain"}, error(code="service_authentication_failed")),
        (403, as_json, error(code="service_authentication_failed")),
        (404, as_json, b"not json"),
        (408, {}, b""),
        (409, {}, b""),
        (429, as_json, error(status="RESOURCE_EXHAUSTED", code=429)),
        (429, as_json | {"retry-after": "90"}, error(code="service_allowance_exhausted")),
        (429, as_json | {"retry-after": "9999999"}, error(code="service_allowance_exhausted")),
        (429, as_json | {"retry-after": "90"}, error(code="service_rate_limited")),
        (429, {"content-type": "text/html"}, b"<html></html>"),
        (500, as_json, error(code="internal")),
        (503, {"content-type": "text/html"}, b"<!doctype html><html></html>"),
        (302, {"location": "https://example.com"}, b""),
        (200, as_json, b"{}"),
        (200, {"content-type": "text/html"}, b"<html></html>"),
    ]


def custom_scripts() -> list[list[tuple[int, dict, bytes]]]:
    as_json = {"content-type": "application/json"}
    as_events = {"content-type": "text/event-stream; charset=utf-8"}

    def said(text: Any, finish: Any = None, **more: Any) -> dict:
        return {"choices": [{"delta": {"content": text, **more}, "finish_reason": finish}]}

    def whole(text: Any, **more: Any) -> bytes:
        return json.dumps({"choices": [{"message": {"content": text}, **more}]}).encode()

    good = (200, as_events, sse(said(GOOD), said(None, "stop"), "[DONE]"))
    streams = [
        good[2],
        sse(said("<think>{no"), said("}</thi"), said("nk>ok: " + GOOD), said("", "stop")),
        sse(said("[a] <thin"), said("g>" + GOOD), "[DONE]"),
        sse(said('{"a":"<think>x</think>"}'), "[DONE]"),
        sse(said('[{"a":1}]'), "[DONE]"),
        sse(said("nothing here"), "[DONE]"),
        sse(said(GOOD)),
        sse(said(GOOD, "stop"), said("more")),
        sse(said(GOOD, "length")),
        sse(said(GOOD, refusal="no"), "[DONE]"),
        sse(said(GOOD, tool_calls=[{}]), "[DONE]"),
        sse(said(3), "[DONE]"),
        sse({"choices": []}, said(GOOD), {"choices": [{"finish_reason": "stop"}]}),
        sse({"choices": [{}, {}]}),
        sse({"error": {"message": "broken"}}),
        sse("{"),
        b"data: " + json.dumps(said(GOOD, "stop")).encode(),
        b"data:"
        + json.dumps(said(GOOD, "stop"), indent=1).replace("\n", "\ndata:").encode()
        + b"\n\n",
    ]
    wholes = [
        whole(GOOD, finish_reason="stop"),
        whole(GOOD),
        whole("```json\n" + GOOD),
        whole(None),
        whole(GOOD, finish_reason="length"),
        b'{"choices":[]}',
        b"broken",
    ]
    errors = [
        {"error": {"message": "response_format is not supported by this model"}},
        {"error": {"message": "Unsupported value", "param": "response_format"}},
        {"error": {"message": "Unsupported value", "param": "temperature"}},
        {"error": "Invalid JSON schema for the grammar"},
        {"error": {"message": "Unknown model: json_schema invalid"}},
        {"error": {"message": "Invalid API key for response_format"}},
        {"detail": [{"loc": ["body", "response_format", "type"], "msg": "Input should be text"}]},
        {"detail": [{"loc": ["body", "messages"], "msg": "response_format invalid"}]},
        {"detail": [{"loc": ["body"], "msg": "json schema not allowed"}, {}]},
        {"message": "json-schema: not implemented {response_format}"},
        {"error": {"message": "bad request {response_format unsupported}"}},
        {"error": {"loc": "body", "message": "response_format unsupported"}},
        [],
        7,
    ]
    bodies = [json.dumps(error).encode() for error in errors]
    bodies.append(b"response_format is unavailable: not available")
    return [
        *([(200, as_events, stream)] for stream in streams),
        *([(200, as_json, body)] for body in wholes),
        *([(400, as_json, body), good, good] for body in bodies),
        [(422, as_json, bodies[0]), (422, as_json, bodies[0]), good],
        [(422, as_json, bodies[0]), (200, as_json, b"broken"), good],
        *([(status, as_json, bodies[0])] for status in (401, 404, 429, 500, 302)),
    ]


async def services() -> dict:
    as_events = {"content-type": "text/event-stream"}

    def told(status: int, headers: dict, body: bytes) -> dict:
        return {"status": status, "headers": headers, "body": body.decode()}

    google = [(200, as_events, body) for body in google_scripts()] + refusals()[:-2]
    openai = [(200, as_events, sse(*events)) for events in response_scripts()] + refusals()
    openai += [
        (200, as_events, sse({"type": "response.created"}) + b"data: {"),
        (200, {"content-type": "Text/Event-Stream; charset=utf-8"}, b"event: x\n\ndata: 1\n\n"),
    ]
    relay = [(200, as_events, sse(*events)) for events in relay_scripts()] + refusals()
    result: dict[str, list] = {"google": [], "openai": [], "relay": [], "chatgpt": [], "custom": []}
    for service, name, answers in (
        ("google", "gemini-helium", google),
        ("openai", "openai", openai),
        ("relay", "relay", relay),
    ):
        for answer in answers:
            _, heard = await asked(name, answer=answer)
            result[service].append({"answer": told(*answer), "heard": heard})
    for events in response_scripts():
        _, heard = await asked_chatgpt(events)
        result["chatgpt"].append({"events": events, "heard": heard})
    with Server() as server:
        for script in custom_scripts():
            rounds = 2 if len(script) == 3 else 1
            bodies, results = await asked_custom(server, script, rounds=rounds)
            result["custom"].append(
                {
                    "answers": [told(*answer) for answer in script[: len(bodies)]],
                    "schemas": ["response_format" in json.loads(body) for body in bodies],
                    "heard": results,
                }
            )
    return result


def boxes() -> list[dict]:
    chance = random.Random(72)
    pictures = [
        picture(),
        picture(1440, 2560),
        picture(1000, 1000, scale=0.72, offset_x=280),
        picture(4096, 1000, scale=0.3125, offset_y=204),
        picture(640, 360, scale=2.0),
    ]
    cases = []
    for image in pictures:
        width, height = image.send_size
        stated: list[tuple[int, ...]] = [
            (0, 0, width, height),
            (-2, -2, width + 2, height + 2),
            (-3, 0, 100, 100),
            (10, 10, 10, 20),
            (20, 10, 10, 20),
            (width - 1, height - 1, width + 1, height + 1),
            (10**400, 0, 1, 1),
        ]
        stated += [
            tuple(
                chance.randint(-5, 1010) if chance.random() < 0.5 else chance.randint(-3, width + 3)
                for _ in range(4)
            )
            for _ in range(25)
        ]
        for a, b, c, d in list(stated[7:]):
            stated.append((min(a, c), min(b, d), max(a, c), max(b, d)))
        results = []
        for box in stated[:6] + stated[7:]:
            for name, google, mode in (
                ("pixels", False, None),
                ("google", True, None),
                *((mode, False, mode) for mode in MODES),
            ):
                try:
                    mapped = image.map_box(box, google=google, coordinates=mode)  # type: ignore[arg-type]
                    results.append([name, box, list(mapped.bbox), mapped.corrected])
                except PhotoImageError as error:
                    results.append([name, box, error.code])
        cases.append(
            {
                "size": [image.source_width, image.source_height],
                "scale": image.scale,
                "offset": [image.offset_x, image.offset_y],
                "boxes": results,
            }
        )
    return cases


def coordinates() -> dict:
    words = {
        "NORTH": (80, 105, 352, 162),
        "RIVER": (916, 303, 1133, 359),
        "PARK": (362, 583, 558, 639),
    }

    def stated(mode: str, box: tuple[int, ...]) -> tuple[int, ...]:
        x0, y0, x1, y1 = box
        if mode == "pixel_xyxy":
            return box
        across = (round(x0 * 1000 / 1280), round(x1 * 1000 / 1280))
        down = (round(y0 * 1000 / 720), round(y1 * 1000 / 720))
        if mode == "normalized_xyxy":
            return across[0], down[0], across[1], down[1]
        return down[0], across[0], down[1], across[1]

    answers = []
    for mode in MODES:
        answers.append([(name.lower(), stated(mode, box)) for name, box in words.items()])
        answers.append([(name, stated(mode, box)) for name, box in list(words.items())[:1]])
        answers.append([(f" {name} ", stated(mode, box)) for name, box in list(words.items())[1:]])
    answers += [
        [("NORTH", words["NORTH"]), ("RIVER", stated("normalized_yxyx", words["RIVER"]))],
        [("NORTH", words["NORTH"]), ("RIVER", words["RIVER"]), ("EXIT", (0, 0, 9, 9))],
        [("NORTH", (80, 105, 2000, 162)), ("RIVER", words["RIVER"])],
        [],
    ]
    cases = []
    for answer in answers:
        blocks = [PhotoBlock(box, word, word) for word, box in answer]  # type: ignore[arg-type]
        try:
            found: str | None = calibrated_coordinates(blocks)
        except PhotoProviderError:
            found = None
        cases.append({"blocks": answer, "coordinates": found})
    settings = [
        {},
        {"model": " own-model ", "extra_body": {"b": {"z": 1, "a": 1e-05}, "a": "끝"}},
        {"model": "gemma-4", "coordinates": "pixel_xyxy", "base_url": "https://photo.example/v1/"},
        {"model": "own-model", "coordinates": "elsewhere"},
        {"model": "own-model", "base_url": "ftp://photo.example"},
        {"model": "own-model", "extra_body": {"stream": False}},
        {"model": "qwen2.5-vl"},
    ]
    servers = []
    for fields in settings:
        for key in ("", " own-key ", "키"):
            adapter = PhotoProviderAdapter(
                session=None,  # type: ignore[arg-type]
                secret_store=lambda: None,  # type: ignore[arg-type,return-value]
            )
            route = adapter._custom_route(PhotoIntent(**fields), key.strip())
            servers.append(
                {
                    "settings": fields,
                    "key": key,
                    "identity": route.identity if route else None,
                    "endpoint": adapter._custom.client.endpoint if adapter._custom else None,
                    "coordinates": adapter.custom_coordinates,
                }
            )
    return {"measured": cases, "servers": servers}


def run[Result](work: Awaitable[Result]) -> Result:
    async def wait() -> Result:
        return await work

    return asyncio.run(wait())


def write(name: str, value: object) -> None:
    def lines(value: object) -> str:
        if isinstance(value, list):
            return (
                "[\n" + ",\n".join(json.dumps(item, ensure_ascii=False) for item in value) + "\n]"
            )
        return json.dumps(value, ensure_ascii=False)

    if isinstance(value, dict):
        text = (
            "{\n"
            + ",\n".join(f"{json.dumps(key)}: {lines(item)}" for key, item in value.items())
            + "\n}"
        )
    else:
        text = lines(value)
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    logging.disable()
    write("contract", contract())
    write("requests", run(requests()))
    write("answers", answers())
    write("services", run(services()))
    write("boxes", boxes())
    write("coordinates", coordinates())


if __name__ == "__main__":
    main()
