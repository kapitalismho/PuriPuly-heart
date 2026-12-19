from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from websockets.exceptions import ConnectionClosed, InvalidStatus

from puripuly_heart.core import network_clients
from puripuly_heart.core.chatgpt.oauth import ChatGptAuthError
from puripuly_heart.core.chatgpt.session import ChatGptAccessTokenPort
from puripuly_heart.core.diagnostics import emit_failure
from puripuly_heart.core.external_network import NetworkConfigurationError
from puripuly_heart.core.first_party_http import response_evidence, response_media_type
from puripuly_heart.core.messages import (
    CONTENT_POLICY_METADATA_ONLY,
    DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
    DiagnosticCategory,
    ErrorDiagnostics,
)
from puripuly_heart.core.photo.image import PreparedPhoto
from puripuly_heart.core.photo.prompt import render_photo_prompt
from puripuly_heart.core.photo.protocol import (
    GEMINI_PHOTO_FALLBACK_MODEL,
    GEMINI_PHOTO_PRIMARY_MODEL,
    PhotoProviderConnection,
    PhotoProviderError,
    PhotoRequestSent,
    PhotoStreamCompleted,
    PhotoStreamEvent,
    PhotoTextDelta,
)
from puripuly_heart.core.qq_auth_diagnostics import exception_fields, safe_fields
from puripuly_heart.providers.photo_output import PhotoResponseOutput

logger = logging.getLogger(__name__)


def _status_error(status: int) -> PhotoProviderError:
    if status in (401, 403):
        return PhotoProviderError("photo_authentication_failed", retryable=False)
    if status == 429:
        return PhotoProviderError("photo_quota_exhausted", quota=True)
    if status >= 500 or status in (408, 409):
        return PhotoProviderError("photo_provider_unavailable")
    return PhotoProviderError("photo_request_rejected", retryable=False)


def _event_error(error: Any, *, incomplete: bool = False) -> PhotoProviderError:
    if not isinstance(error, dict):
        return PhotoProviderError(
            "photo_stream_incomplete" if incomplete else "photo_stream_invalid"
        )
    code = error.get("code")
    if code in (
        "subscription_sharing_usage_limit_exceeded",
        "insufficient_quota",
        "billing_hard_limit_reached",
    ):
        return PhotoProviderError("photo_usage_limit", retryable=False)
    if code in ("invalid_api_key", "invalid_access_token", "token_expired", "authentication_error"):
        return PhotoProviderError("photo_authentication_failed", retryable=False)
    status = error.get("status")
    if status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
        return PhotoProviderError("photo_authentication_failed", retryable=False)
    if (
        code == 429
        or status == "RESOURCE_EXHAUSTED"
        or code in ("rate_limit_exceeded", "resource_exhausted")
    ):
        return PhotoProviderError("photo_quota_exhausted", quota=True)
    if type(code) is int:
        return _status_error(code)
    if code in ("content_filter", "content_policy_violation", "safety"):
        return PhotoProviderError("photo_content_rejected", retryable=False)
    return PhotoProviderError(
        "photo_stream_incomplete" if incomplete else "photo_provider_unavailable"
    )


async def _http_error(response: httpx.Response) -> PhotoProviderError:
    default = _status_error(response.status_code)
    try:
        payload = json.loads(await response.aread())
    except ValueError, UnicodeDecodeError:
        return default
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return default
    for detail in error.get("details") or []:
        if isinstance(detail, dict) and detail.get("reason") in (
            "API_KEY_INVALID",
            "API_KEY_EXPIRED",
        ):
            return PhotoProviderError("photo_authentication_failed", retryable=False)
    if error.get("status") in ("UNAUTHENTICATED", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED"):
        return _event_error(error)
    return default


def first_party_photo_http_error(
    response: httpx.Response,
    *,
    operation: str,
    body: bytes,
    auth_code: str = "service_authentication_failed",
) -> PhotoProviderError:
    status = response.status_code
    evidence = response_evidence(response, body=body)
    code = None
    shape = evidence.get("response_shape", "unknown")
    if shape == "unknown" and response_media_type(response) == "application/json":
        try:
            payload = json.loads(body)
        except ValueError, RecursionError:
            shape = "non_json"
        else:
            envelope = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(envelope, dict) and isinstance(envelope.get("code"), str):
                code = envelope["code"]
                shape = "public_error_envelope"
    if status == 401 and code == auth_code:
        error = PhotoProviderError("photo_authentication_failed", retryable=False)
    elif status == 429 and code == "service_allowance_exhausted":
        header = response.headers.get("retry-after", "")
        error = PhotoProviderError(
            "photo_allowance_exhausted",
            retryable=False,
            retry_after=(
                min(int(header), 7 * 86400)
                if header.isascii() and header.isdigit() and len(header) <= 12
                else 86400 - time.time() % 86400
            ),
        )
    elif status == 200 or (shape in {"html", "edge_challenge"} and status != 429):
        error = PhotoProviderError("photo_stream_invalid", retryable=False)
    elif status in (401, 403):
        error = PhotoProviderError("photo_request_rejected", retryable=False)
    else:
        error = _status_error(status)
    category: DiagnosticCategory
    if error.code == "photo_authentication_failed":
        category = "auth"
    elif status == 429:
        category = "rate_limit"
    elif error.code == "photo_provider_unavailable":
        category = "service_unavailable"
    else:
        category = "invalid_response"
    emit_photo_service_failure(
        error.code,
        operation=operation,
        category=category,
        status_code=status,
        retry_after_ms=int(error.retry_after * 1000) if error.retry_after is not None else None,
        fields={
            **response.extensions.get("connection_diagnostics", {}),
            "stage": "protocol_parse",
            "dispatch_certainty": "response_received",
            "response_shape": shape,
            **evidence,
        },
    )
    return error


def emit_photo_service_failure(
    code: str,
    *,
    operation: str,
    category: DiagnosticCategory,
    fields: dict[str, object],
    status_code: int | None = None,
    retry_after_ms: int | None = None,
) -> None:
    emit_failure(
        logger,
        ErrorDiagnostics(
            component="provider.photo",
            operation=operation,
            code=code,
            category=category,
            visibility=DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
            content_policy=CONTENT_POLICY_METADATA_ONLY,
            status_code=status_code,
            retry_after_ms=retry_after_ms,
            fields=safe_fields(fields),
        ),
        severity="warning",
    )


def report_first_party_photo_transport_failure(
    exc: BaseException, *, operation: str, code: str = "photo_transport_failed"
) -> None:
    fields = exception_fields(exc)
    fields.setdefault("stage", "request_send")
    status = fields.pop("http_status", None)
    emit_photo_service_failure(
        code,
        operation=operation,
        category="timeout" if fields.get("network_error_kind") == "timeout" else "network",
        status_code=status if type(status) is int else None,
        fields=fields,
    )


def _classified(error: Exception) -> PhotoProviderError:
    if isinstance(error, PhotoProviderError):
        return error
    if isinstance(error, ChatGptAuthError):
        return PhotoProviderError("photo_authentication_failed", retryable=False)
    if isinstance(error, InvalidStatus):
        return _status_error(error.response.status_code)
    if isinstance(error, httpx.HTTPStatusError):
        return _status_error(error.response.status_code)
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return PhotoProviderError("photo_timeout")
    if isinstance(error, (ConnectionClosed, httpx.HTTPError, OSError)):
        return PhotoProviderError("photo_transport_failed")
    return PhotoProviderError("photo_stream_invalid", retryable=False)


def _report(error: PhotoProviderError) -> None:
    logger.warning(
        "photo_provider_failure code=%s retryable=%s quota=%s",
        error.code,
        error.retryable,
        error.quota,
    )


async def _settle(task: asyncio.Task[Any]) -> None:
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
        except BaseException:
            break
    with contextlib.suppress(BaseException):
        task.result()


def _luna_payload(
    image: PreparedPhoto,
    target_language: str,
    *,
    layout: bool = True,
    font: bool = True,
    profile: str = "current",
) -> dict:
    prompt = render_photo_prompt(
        target_language, *image.send_size, layout=layout, font=font, profile=profile
    )
    return {
        "model": "gpt-6-luna",
        "store": False,
        "prompt_cache_options": {"mode": "explicit"},
        "reasoning": {"effort": "none"},
        "instructions": prompt.instructions,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{image.jpeg_base64}",
                    },
                    {"type": "input_text", "text": prompt.user_message},
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "blocks",
                "schema": prompt.schema,
                "strict": True,
            }
        },
    }


class _PhotoConnection(ABC):
    google: bool
    model: str

    def __init__(self) -> None:
        self._closed = False
        self._producer: asyncio.Task[None] | None = None
        self._cleanup: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[PhotoStreamEvent | PhotoProviderError | None] | None = None
        self._preopen_lock = asyncio.Lock()
        self.connect_ms = 0.0

    @abstractmethod
    def _exchange(
        self, image: PreparedPhoto, target_language: str
    ) -> AsyncIterator[PhotoStreamEvent]: ...

    @abstractmethod
    async def _close_transport(self) -> None: ...

    @abstractmethod
    async def preopen(self) -> None: ...

    async def stream(
        self, image: PreparedPhoto, target_language: str
    ) -> AsyncIterator[PhotoStreamEvent]:
        if self._closed:
            raise PhotoProviderError("photo_connection_closed", retryable=False)
        if self._producer is not None:
            raise PhotoProviderError("photo_request_in_progress", retryable=False)
        queue: asyncio.Queue[PhotoStreamEvent | PhotoProviderError | None] = asyncio.Queue(32)
        self._queue = queue

        async def produce() -> None:
            try:
                async with contextlib.aclosing(self._exchange(image, target_language)) as exchange:
                    async for event in exchange:
                        await queue.put(event)
            except Exception as exc:
                error = _classified(exc)
                _report(error)
                await queue.put(error)
            await queue.put(None)

        producer = asyncio.create_task(produce(), name="photo-provider-stream")
        self._producer = producer
        primary: BaseException | None = None
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                if isinstance(event, PhotoProviderError):
                    raise event from None
                yield event
        except BaseException as exc:
            primary = exc
            raise
        finally:
            try:
                await self.close()
            except Exception:
                if primary is None:
                    raise

    def _sent(self) -> None:
        if self._queue is None:
            raise RuntimeError("photo request has no owner")
        self._queue.put_nowait(PhotoRequestSent(time.monotonic()))

    async def close(self) -> None:
        self._closed = True
        producer = self._producer
        if producer is not None:
            producer.cancel()
            await _settle(producer)
            self._producer = None
        if self._cleanup is None:

            async def close_transport() -> None:
                async with self._preopen_lock:
                    await self._close_transport()

            self._cleanup = asyncio.create_task(close_transport(), name="photo-provider-close")
        await _settle(self._cleanup)
        try:
            self._cleanup.result()
        except Exception as exc:
            error = _classified(exc)
            _report(error)
            raise error from None
        if self._queue is not None:
            with contextlib.suppress(asyncio.QueueFull):
                self._queue.put_nowait(None)


class LunaPhotoConnection(_PhotoConnection):
    google = False

    def __init__(
        self,
        session: ChatGptAccessTokenPort,
        *,
        model: str = "gpt-6-luna",
        endpoint: str = "wss://api.openai.com/v1/responses",
        timeout: float = 240.0,
        layout: bool = True,
        font: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self._session = session
        self._endpoint = endpoint
        self._timeout = timeout
        self._layout = layout
        self._font = font
        self._socket: Any = None
        self._token: str | None = None

    async def preopen(self) -> None:
        async with self._preopen_lock:
            if self._closed:
                raise PhotoProviderError("photo_connection_closed", retryable=False)
            if self._socket is not None:
                return
            try:
                started = time.monotonic()
                token = await self._session.access_token()
                self._token = token
                socket = await network_clients.external_websocket_connect(
                    self._endpoint,
                    additional_headers={"Authorization": f"Bearer {token}"},
                    max_size=4 * 1024 * 1024,
                    open_timeout=15,
                )
                if self._closed:
                    await socket.close()
                    raise PhotoProviderError("photo_connection_closed", retryable=False)
                self._socket = socket
                self.connect_ms = (time.monotonic() - started) * 1000
            except Exception as exc:
                error = _classified(exc)
                if error.code == "photo_authentication_failed" and self._token is not None:
                    self._session.invalidate_access_token(self._token)
                _report(error)
                raise error from None

    async def _exchange(
        self, image: PreparedPhoto, target_language: str
    ) -> AsyncIterator[PhotoStreamEvent]:
        await self.preopen()
        payload = json.dumps(
            {
                "type": "response.create",
                **_luna_payload(image, target_language, layout=self._layout, font=self._font),
            }
        )
        answer = PhotoResponseOutput()
        async with asyncio.timeout(self._timeout):
            self._sent()
            await self._socket.send(payload)
            while True:
                event = json.loads(await self._socket.recv())
                if not isinstance(event, dict):
                    raise PhotoProviderError("photo_stream_invalid", retryable=False)
                kind = event.get("type")
                text = answer.accept(event)
                if text:
                    yield PhotoTextDelta(text)
                if kind == "response.completed":
                    response = event.get("response") or {}
                    if response.get("status") not in (None, "completed"):
                        raise PhotoProviderError("photo_stream_incomplete")
                    for output in response.get("output") or []:
                        for part in output.get("content") or []:
                            if part.get("type") == "refusal":
                                raise PhotoProviderError("photo_content_rejected", retryable=False)
                    text = answer.finish(response)
                    if text:
                        yield PhotoTextDelta(text)
                    yield PhotoStreamCompleted(
                        usage=response.get("usage") or {}, model=response.get("model") or self.model
                    )
                    return
                elif kind in ("response.failed", "response.incomplete", "error"):
                    response = event.get("response") or {}
                    error = _event_error(
                        event.get("error") or response.get("error"),
                        incomplete=kind == "response.incomplete",
                    )
                    if error.code == "photo_authentication_failed" and self._token is not None:
                        self._session.invalidate_access_token(self._token)
                    raise error
                elif kind in ("response.refusal.delta", "response.refusal.done"):
                    raise PhotoProviderError("photo_content_rejected", retryable=False)

    async def _close_transport(self) -> None:
        if self._socket is not None:
            await self._socket.close()
            self._socket = None
        self._token = None


class GooglePhotoConnection(_PhotoConnection):
    google = True

    def __init__(
        self,
        api_key: str,
        *,
        model: str = GEMINI_PHOTO_PRIMARY_MODEL,
        thinking_level: str | None = None,
        media_resolution: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/models",
        timeout: float = 240.0,
        http_factory: Callable[[], httpx.AsyncClient] | None = None,
        layout: bool = True,
        font: bool = True,
        profile: str = "current",
    ) -> None:
        super().__init__()
        self.model = model
        self._profile = profile
        helium = model == GEMINI_PHOTO_PRIMARY_MODEL
        if thinking_level is None:
            thinking_level = "minimal"
        if media_resolution is None:
            media_resolution = "MEDIA_RESOLUTION_ULTRA_HIGH" if helium else "MEDIA_RESOLUTION_HIGH"
        if thinking_level not in ("minimal", "low", "medium") or media_resolution not in (
            "MEDIA_RESOLUTION_HIGH",
            "MEDIA_RESOLUTION_ULTRA_HIGH",
        ):
            raise ValueError("unsupported Gemini photo request options")
        self._thinking_level = thinking_level.upper()
        self._media_resolution = media_resolution
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._layout = layout
        self._font = font
        self._http_factory = http_factory or (
            lambda: network_clients.external_async_client(
                timeout=httpx.Timeout(timeout, connect=20),
                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            )
        )
        self._http: httpx.AsyncClient | None = None
        self._preopened = False

    async def preopen(self) -> None:
        async with self._preopen_lock:
            if self._closed:
                raise PhotoProviderError("photo_connection_closed", retryable=False)
            if self._preopened:
                return
            try:
                started = time.monotonic()
                if self._http is None:
                    self._http = self._http_factory()
                response = await self._http.get(
                    f"{self._base_url}/{self.model}",
                    headers={"x-goog-api-key": self._api_key},
                )
                if response.status_code != 200:
                    raise await _http_error(response)
                metadata = response.json()
                if metadata.get("name") != f"models/{self.model}":
                    raise PhotoProviderError("photo_request_rejected", retryable=False)
                if self._closed:
                    raise PhotoProviderError("photo_connection_closed", retryable=False)
                self._preopened = True
                self.connect_ms = (time.monotonic() - started) * 1000
            except Exception as exc:
                error = _classified(exc)
                _report(error)
                raise error from None

    async def _exchange(
        self, image: PreparedPhoto, target_language: str
    ) -> AsyncIterator[PhotoStreamEvent]:
        await self.preopen()
        prompt = render_photo_prompt(
            target_language,
            *image.send_size,
            google=True,
            layout=self._layout,
            font=self._font,
            profile=self._profile,
        )
        image_part = {"inline_data": {"mime_type": "image/jpeg", "data": image.jpeg_base64}}
        config = {
            "maxOutputTokens": 65536 if self.model == GEMINI_PHOTO_PRIMARY_MODEL else 8192,
            "thinkingConfig": {"thinkingLevel": self._thinking_level},
            "responseMimeType": "application/json",
            "responseJsonSchema": prompt.schema,
        }
        if self._media_resolution == "MEDIA_RESOLUTION_ULTRA_HIGH":
            image_part["mediaResolution"] = {"level": self._media_resolution}
        else:
            config["mediaResolution"] = self._media_resolution
        body = {
            "systemInstruction": {"parts": [{"text": prompt.instructions}]},
            "contents": [{"role": "user", "parts": [image_part, {"text": prompt.user_message}]}],
            "generationConfig": config,
        }
        sent = False

        async def trace(name: str, info: dict[str, Any]) -> None:
            nonlocal sent
            if name.endswith("send_request_headers.started") and not sent:
                sent = True
                self._sent()

        usage: dict[str, Any] = {}
        returned_model = self.model
        finished = False
        async with asyncio.timeout(self._timeout):
            assert self._http is not None
            async with self._http.stream(
                "POST",
                f"{self._base_url}/{self.model}:streamGenerateContent?alt=sse",
                headers={"x-goog-api-key": self._api_key},
                json=body,
                extensions={"trace": trace},
            ) as response:
                if response.status_code != 200:
                    raise await _http_error(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    chunk = json.loads(raw)
                    if not isinstance(chunk, dict):
                        raise PhotoProviderError("photo_stream_invalid", retryable=False)
                    if chunk.get("error"):
                        raise _event_error(chunk["error"])
                    feedback = chunk.get("promptFeedback") or {}
                    if feedback.get("blockReason"):
                        raise PhotoProviderError("photo_content_rejected", retryable=False)
                    usage = chunk.get("usageMetadata") or usage
                    returned_model = chunk.get("modelVersion") or returned_model
                    candidates = chunk.get("candidates") or []
                    if len(candidates) > 1:
                        raise PhotoProviderError("photo_stream_invalid", retryable=False)
                    for candidate in candidates:
                        if any(
                            rating.get("blocked") for rating in candidate.get("safetyRatings") or []
                        ):
                            raise PhotoProviderError("photo_content_rejected", retryable=False)
                        reason = candidate.get("finishReason")
                        if reason and reason != "STOP":
                            if reason in (
                                "SAFETY",
                                "RECITATION",
                                "BLOCKLIST",
                                "PROHIBITED_CONTENT",
                                "SPII",
                                "IMAGE_SAFETY",
                            ):
                                raise PhotoProviderError("photo_content_rejected", retryable=False)
                            raise PhotoProviderError("photo_stream_incomplete")
                        for part in (candidate.get("content") or {}).get("parts") or []:
                            if part.get("thought") is True:
                                continue
                            text = part.get("text")
                            if text is not None:
                                if not isinstance(text, str) or finished:
                                    raise PhotoProviderError(
                                        "photo_stream_invalid", retryable=False
                                    )
                                if text:
                                    yield PhotoTextDelta(text)
                        if reason == "STOP":
                            finished = True
        if not finished:
            raise PhotoProviderError("photo_stream_incomplete")
        yield PhotoStreamCompleted(usage=usage, model=returned_model)

    async def _close_transport(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None


class OpenAIPhotoConnection(_PhotoConnection):
    google = False
    model = "gpt-6-luna"
    endpoint = "https://api.openai.com/v1/responses"
    _relayed = False

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 240.0,
        layout: bool = True,
        font: bool = True,
        profile: str = "current",
    ) -> None:
        super().__init__()
        self._profile = profile
        self._api_key = api_key
        self._http = client
        self._owns_http = client is None
        self._timeout = timeout
        self._layout = layout
        self._font = font
        self.request_bytes = 0
        self._invalidate: Callable[[str], None] | None = None

    async def preopen(self) -> None:
        async with self._preopen_lock:
            if self._closed:
                raise PhotoProviderError("photo_connection_closed", retryable=False)
            if not self._api_key:
                raise PhotoProviderError("photo_authentication_failed", retryable=False)
            if self._http is None:
                self._http = network_clients.external_async_client(
                    timeout=httpx.Timeout(self._timeout, connect=20),
                    follow_redirects=False,
                    limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
                )

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._relayed:
            headers["User-Agent"] = network_clients.first_party_user_agent()
            headers["X-Puripuly-Photo-Layout"] = "1"
            headers["X-Puripuly-Photo-Font"] = "1"
        return headers

    def _body(self, image: PreparedPhoto, target_language: str) -> dict:
        return {
            **_luna_payload(
                image, target_language, layout=self._layout, font=self._font, profile=self._profile
            ),
            "stream": True,
            "max_output_tokens": 8192,
        }

    async def _exchange(
        self, image: PreparedPhoto, target_language: str
    ) -> AsyncIterator[PhotoStreamEvent]:
        await self.preopen()
        body = json.dumps(self._body(image, target_language), separators=(",", ":")).encode()
        self.request_bytes = len(body)
        sent = False

        async def trace(name: str, info: dict) -> None:
            nonlocal sent
            if name.endswith("send_request_headers.started") and not sent:
                sent = True
                self._sent()

        headers = self._headers()
        try:
            async with asyncio.timeout(self._timeout):
                assert self._http is not None
                async with self._http.stream(
                    "POST",
                    self.endpoint,
                    headers=headers,
                    content=body,
                    extensions={"trace": trace},
                ) as response:
                    if response.status_code != 200:
                        if not self._relayed:
                            raise await _http_error(response)
                        error_body = (
                            b""
                            if "response_shape" in response_evidence(response)
                            else await response.aread()
                        )
                        error = first_party_photo_http_error(
                            response, operation="photo_relay", body=error_body
                        )
                        if error.code == "photo_authentication_failed" and self._invalidate:
                            self._invalidate(self._api_key)
                        raise error
                    if response_media_type(response) != "text/event-stream" or (
                        self._relayed and "response_shape" in response_evidence(response)
                    ):
                        if self._relayed:
                            raise first_party_photo_http_error(
                                response, operation="photo_relay", body=b""
                            )
                        raise PhotoProviderError("photo_stream_invalid", retryable=False)
                    data: list[str] = []
                    completed = False
                    answer = None if self._relayed else PhotoResponseOutput()
                    async for line in response.aiter_lines():
                        if completed:
                            continue
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip(" "))
                        elif not line and data:
                            event = json.loads("\n".join(data))
                            data.clear()
                            if not isinstance(event, dict):
                                raise PhotoProviderError("photo_stream_invalid", retryable=False)
                            kind = event.get("type")
                            text = answer.accept(event) if answer is not None else ""
                            if text:
                                yield PhotoTextDelta(text)
                            if kind == "text_delta":
                                if not self._relayed or not isinstance(event.get("text"), str):
                                    raise PhotoProviderError(
                                        "photo_stream_invalid", retryable=False
                                    )
                                if event["text"]:
                                    yield PhotoTextDelta(event["text"])
                            elif kind == "response.output_text.delta":
                                if self._relayed:
                                    raise PhotoProviderError(
                                        "photo_stream_invalid", retryable=False
                                    )
                            elif kind in ("response.completed", "completed"):
                                if self._relayed != (kind == "completed"):
                                    raise PhotoProviderError(
                                        "photo_stream_invalid", retryable=False
                                    )
                                result = event.get("response")
                                if (
                                    not isinstance(result, dict)
                                    or result.get("status") != "completed"
                                ):
                                    raise PhotoProviderError("photo_stream_incomplete")
                                for output in result.get("output") or []:
                                    for part in output.get("content") or []:
                                        if part.get("type") == "refusal":
                                            raise PhotoProviderError(
                                                "photo_content_rejected", retryable=False
                                            )
                                if answer is not None:
                                    text = answer.finish(result)
                                    if text:
                                        yield PhotoTextDelta(text)
                                yield PhotoStreamCompleted(
                                    usage=result.get("usage") or {},
                                    model=result.get("model") or self.model,
                                )
                                completed = True
                            elif kind in ("response.failed", "response.incomplete", "error"):
                                result = event.get("response") or {}
                                raise _event_error(
                                    event.get("error") or result.get("error"),
                                    incomplete=kind == "response.incomplete",
                                )
                            elif kind in ("response.refusal.delta", "response.refusal.done"):
                                raise PhotoProviderError("photo_content_rejected", retryable=False)
                    if not completed:
                        raise PhotoProviderError("photo_stream_incomplete")
        except Exception as exc:
            error = _classified(exc)
            if self._relayed and isinstance(exc, (httpx.RequestError, OSError)):
                report_first_party_photo_transport_failure(
                    exc, operation="photo_relay", code=error.code
                )
            if sent:
                error.retryable = False
            raise error from None

    async def _close_transport(self) -> None:
        if self._http is not None and self._owns_http:
            await self._http.aclose()
        self._http = None


class OpenRouterPhotoConnection(OpenAIPhotoConnection):
    model = "openai/gpt-6-luna"
    endpoint = "https://openrouter.ai/api/v1/responses"

    def __init__(
        self,
        credential: Callable[[], Awaitable[str]],
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__("", client=client)
        self._credential = credential

    async def preopen(self) -> None:
        if self._closed:
            raise PhotoProviderError("photo_connection_closed", retryable=False)
        self._api_key = await self._credential()
        await super().preopen()

    def _headers(self) -> dict[str, str]:
        return {**super()._headers(), **network_clients.openrouter_app_headers()}

    def _body(self, image: PreparedPhoto, target_language: str) -> dict:
        return {
            **super()._body(image, target_language),
            "model": self.model,
            "provider": {
                "only": ["openai"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        }


class RelayPhotoConnection(OpenAIPhotoConnection):
    _relayed = True

    def __init__(
        self,
        endpoint: str,
        token: Callable[[], Awaitable[str]],
        *,
        client: httpx.AsyncClient | None = None,
        allow_loopback_http: bool = False,
        invalidate: Callable[[str], None] | None = None,
    ) -> None:
        parsed = urlsplit(endpoint)
        if (
            not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path != "/v1/photo"
            or not (
                parsed.scheme == "https"
                or allow_loopback_http
                and parsed.scheme == "http"
                and parsed.hostname in {"127.0.0.1", "::1"}
            )
        ):
            raise ValueError("Photo Relay requires HTTPS or explicit source loopback HTTP")
        super().__init__("", client=client)
        self.endpoint = endpoint
        self._token = token
        self._request_id = uuid4().hex
        self._invalidate = invalidate

    async def preopen(self) -> None:
        if self._closed:
            raise PhotoProviderError("photo_connection_closed", retryable=False)
        self._api_key = await self._token()
        try:
            await super().preopen()
        except NetworkConfigurationError as error:
            report_first_party_photo_transport_failure(error, operation="photo_relay")
            raise PhotoProviderError("photo_transport_failed", retryable=False) from None

    def _body(self, image: PreparedPhoto, target_language: str) -> dict:
        return {
            "photo_protocol": 2,
            "request_id": self._request_id,
            "image_base64": image.jpeg_base64,
            "image_size": list(image.send_size),
            "target_language": target_language,
        }


def make_photo_connection(
    *,
    route: str,
    chatgpt_session: ChatGptAccessTokenPort | None = None,
    gemini_api_key: str | None = None,
    model: str | None = None,
) -> PhotoProviderConnection:
    if route == "luna" and chatgpt_session is not None and model in (None, "gpt-6-luna"):
        return LunaPhotoConnection(chatgpt_session)
    if route == "google" and gemini_api_key:
        model = GEMINI_PHOTO_PRIMARY_MODEL if model is None else model
        if model == GEMINI_PHOTO_PRIMARY_MODEL or model == GEMINI_PHOTO_FALLBACK_MODEL:
            return GooglePhotoConnection(gemini_api_key, model=model)
    raise PhotoProviderError("photo_request_rejected", retryable=False)
