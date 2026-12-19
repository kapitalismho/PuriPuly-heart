from __future__ import annotations

import contextlib
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

import httpx

from puripuly_heart.core.http_client_logging import suppress_http_client_logs
from puripuly_heart.core.photo.image import PreparedPhoto
from puripuly_heart.core.photo.prompt import PhotoPrompt, custom_photo_prompt
from puripuly_heart.core.photo.protocol import (
    PhotoProviderError,
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoStreamEvent,
    PhotoTextDelta,
)
from puripuly_heart.providers.photo import _classified, _PhotoConnection, _status_error


def _invalid() -> PhotoProviderError:
    return PhotoProviderError("photo_stream_invalid", retryable=False)


def _schema_rejection(body: bytes) -> bool:
    try:
        error = json.loads(body)
    except ValueError:
        error = body.decode("utf-8", errors="replace")
    if isinstance(error, dict):
        error = error.get("error", error.get("detail", error))
    if isinstance(error, list):
        if len(error) != 1:
            return False
        error = error[0]
    if isinstance(error, dict):
        location = error.get("loc", [])
        if not isinstance(location, list):
            return False
        fields = [*location, error.get("param"), error.get("field")]
        target = any(field in ("response_format", "json_schema") for field in fields)
        if not target and any(field and field != "body" for field in fields):
            return False
        message = " ".join(
            value
            for key in ("message", "msg", "code", "type", "detail")
            if isinstance(value := error.get(key), str)
        )
    elif isinstance(error, str):
        message = error
        target = False
    else:
        return False
    message = message.partition("{")[0].lower().replace("_", " ").replace("-", " ")
    if any(
        marker in message
        for marker in (
            "api key",
            "authentication",
            "unauthorized",
            "forbidden",
            "rate limit",
            "model not found",
            "unknown model",
            "timeout",
            "timed out",
        )
    ):
        return False
    if target:
        return True
    return ("response format" in message or "json schema" in message) and any(
        marker in message
        for marker in (
            "unsupported",
            "not support",
            "not available",
            "not allowed",
            "not permitted",
            "invalid",
            "unknown",
            "unrecognized",
            "not implemented",
            "not accept",
        )
    )


class _Answer:
    _markers = re.compile(r'["\\<{\[\]]')

    def __init__(self) -> None:
        self.pending = ""
        self.thinking = False
        self.started = False
        self.bracket_depth = 0
        self.quoted = False
        self.escaped = False

    def feed(self, text: str) -> str:
        text = self.pending + text
        self.pending = ""
        kept = []
        start = 0
        cursor = 0
        while cursor < len(text):
            if self.thinking:
                end = text.find("</think>", cursor)
                if end < 0:
                    self.pending = text[max(cursor, len(text) - 7) :]
                    break
                self.thinking = False
                start = cursor = end + 8
                continue
            if self.escaped:
                self.escaped = False
                cursor += 1
                continue
            match = self._markers.search(text, cursor)
            if match is None:
                break
            cursor = match.start()
            char = text[cursor]
            if not self.quoted and char == "<":
                if text.startswith("<think>", cursor) or (
                    len(text) - cursor < 7 and "<think>".startswith(text[cursor:])
                ):
                    if self.started:
                        kept.append(text[start:cursor])
                    if len(text) - cursor < 7:
                        self.pending = text[cursor:]
                        start = len(text)
                        break
                    self.thinking = True
                    cursor += 7
                    continue
            elif not self.started:
                if char == "[":
                    self.bracket_depth += 1
                elif char == "]":
                    self.bracket_depth = max(0, self.bracket_depth - 1)
                elif char == "{":
                    if self.bracket_depth:
                        raise _invalid()
                    start = cursor
                    self.started = True
            else:
                if char == '"':
                    self.quoted = not self.quoted
                elif self.quoted and char == "\\":
                    self.escaped = True
            cursor += 1
        if self.started and not self.thinking:
            kept.append(text[start:])
        return "".join(kept)


def _choice(data: object, *, streamed: bool) -> tuple[str, bool]:
    if not isinstance(data, dict) or data.get("error"):
        raise _invalid()
    choices = data.get("choices")
    if streamed and choices == []:
        return "", False
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise _invalid()
    choice = choices[0]
    finish = choice.get("finish_reason")
    if finish not in (None, "stop"):
        raise PhotoProviderError("photo_stream_incomplete", retryable=False)
    message = choice.get("delta" if streamed else "message")
    if message is None and finish == "stop":
        return "", True
    if not isinstance(message, dict) or message.get("refusal") or message.get("tool_calls"):
        raise _invalid()
    text = message.get("content")
    if text is not None and not isinstance(text, str):
        raise _invalid()
    return text or "", finish == "stop"


async def _content(response: httpx.Response) -> AsyncIterator[str]:
    if "text/event-stream" not in response.headers.get("content-type", "").lower():
        text, _ = _choice(json.loads(await response.aread()), streamed=False)
        yield text
        return
    finished = False
    data = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        if line or not data:
            continue
        payload = "\n".join(data).strip()
        data.clear()
        if payload == "[DONE]":
            return
        text, stop = _choice(json.loads(payload), streamed=True)
        if text:
            if finished:
                raise _invalid()
            yield text
        finished |= stop
    if data or not finished:
        raise PhotoProviderError("photo_stream_incomplete", retryable=False)


@dataclass(slots=True, repr=False)
class PhotoChatClient:
    endpoint: str
    model: str
    api_key: str
    extra_body: dict[str, object]
    _omit_schema: bool = field(default=False, init=False)

    async def stream(self, jpeg: str, prompt: PhotoPrompt) -> AsyncIterator[str]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model,
            "stream": True,
            "messages": [
                {"role": "system", "content": prompt.instructions},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{jpeg}"},
                        },
                        {"type": "text", "text": prompt.user_message},
                    ],
                },
            ],
            **self.extra_body,
        }
        automatic = not self._omit_schema and "response_format" not in payload
        if automatic:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "blocks", "strict": True, "schema": prompt.schema},
            }
        try:
            async with contextlib.AsyncExitStack() as stack:
                stack.enter_context(suppress_http_client_logs())
                client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        timeout=httpx.Timeout(300, connect=20),
                        trust_env=False,
                        follow_redirects=False,
                    )
                )
                for attempt in range(2):
                    async with client.stream(
                        "POST", self.endpoint, headers=headers, json=payload
                    ) as response:
                        if (
                            automatic
                            and attempt == 0
                            and response.status_code in (400, 422)
                            and _schema_rejection(await response.aread())
                        ):
                            del payload["response_format"]
                            continue
                        if response.status_code != 200:
                            raise _status_error(response.status_code)
                        answer = _Answer()
                        async for chunk in _content(response):
                            if delta := answer.feed(chunk):
                                yield delta
                        if not answer.started:
                            raise _invalid()
                        if attempt:
                            self._omit_schema = True
                        return
        except (httpx.HTTPError, OSError, ValueError, PhotoProviderError) as exc:
            error = _classified(exc)
            raise PhotoProviderError(error.code, retryable=False) from None


class CustomPhotoConnection(_PhotoConnection):
    google = False
    model = "custom"

    def __init__(
        self,
        client: PhotoChatClient,
        coordinates: Callable[[], Awaitable[str]],
        *,
        layout: bool = True,
        font: bool = True,
    ) -> None:
        super().__init__()
        self._client = client
        self._coordinates = coordinates
        self._layout = layout
        self._font = font

    async def preopen(self) -> None:
        if self._closed:
            raise PhotoProviderError("photo_connection_closed", retryable=False)

    async def _exchange(
        self, image: PreparedPhoto, target_language: str
    ) -> AsyncIterator[PhotoStreamEvent]:
        coordinates = await self._coordinates()
        prompt = custom_photo_prompt(
            target_language,
            *image.send_size,
            coordinates,
            layout=self._layout,
            font=self._font,
        )
        yield PhotoRequestSent(time.monotonic(), coordinates)
        async with contextlib.aclosing(self._client.stream(image.jpeg_base64, prompt)) as stream:
            async for delta in stream:
                yield PhotoTextDelta(delta)
        yield PhotoStreamCompleted({}, self.model)

    async def _close_transport(self) -> None:
        self._client = None
