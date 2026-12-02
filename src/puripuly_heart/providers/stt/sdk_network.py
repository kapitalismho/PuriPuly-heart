from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from puripuly_heart.core import network_clients

_DEEPGRAM_LISTEN_URL = "wss://api.deepgram.com/v1/listen"
DEEPGRAM_FAILURE_CATEGORIES = {
    "ASR_PAYMENT_REQUIRED": "quota",
    "INVALID_AUTH": "auth",
    "INSUFFICIENT_PERMISSIONS": "auth",
}


def _deepgram_handshake_error(response: Response) -> Exception:
    from deepgram.core.api_error import ApiError

    status = response.status_code
    body: Any = (
        "Websocket initialized with invalid credentials."
        if status == 401
        else "Unexpected error when initializing websocket connection."
    )
    category = None
    if response.body and len(response.body) <= 4096:
        try:
            payload = json.loads(response.body)
        except ValueError, RecursionError:
            pass
        else:
            code = payload.get("err_code") if isinstance(payload, dict) else None
            if isinstance(code, str) and code in DEEPGRAM_FAILURE_CATEGORIES:
                body = {"err_code": code}
                category = DEEPGRAM_FAILURE_CATEGORIES[code]
    failure = ApiError(status_code=status, body=body)
    if category is not None:
        failure.diagnostic_category = category
    return failure


@asynccontextmanager
async def deepgram_listen_connect(
    api_key: str,
    *,
    _close_deadline: Callable[[], float] | None = None,
    _cleanup_callback: Callable[[Exception], None] | None = None,
    _bind_abort: Callable[[Callable[[], None]], None] | None = None,
    **options: Any,
):
    from deepgram.listen.v1.socket_client import AsyncV1SocketClient

    query = httpx.QueryParams()
    for name, value in options.items():
        if value is None:
            continue
        if name == "keyterm" and isinstance(value, (list, tuple)):
            for term in value:
                query = query.add(name, term)
        else:
            query = query.add(name, value)
    headers = {"Authorization": f"Token {api_key}", "X-Deepgram-Session-ID": str(uuid4())}

    class DeepgramConnection(ClientConnection):
        async def handshake(self, *args: Any, **kwargs: Any) -> None:
            try:
                await super().handshake(*args, **kwargs)
            except InvalidStatus as exc:
                raise _deepgram_handshake_error(exc.response) from exc

        async def close(self, *args: Any, **kwargs: Any) -> None:
            graceful_failure: Exception | None = None
            try:
                if not asyncio.current_task().cancelling():
                    if _close_deadline is None:
                        await super().close(*args, **kwargs)
                    else:
                        async with asyncio.timeout_at(_close_deadline()):
                            await super().close(*args, **kwargs)
            except TimeoutError as exc:
                graceful_failure = exc
            finally:
                if not self.connection_lost_waiter.done():
                    self.transport.abort()
                await self.wait_closed()
                task = self.keepalive_task
                if task is not None and task is not asyncio.current_task():
                    await asyncio.gather(task, return_exceptions=True)
            if graceful_failure is not None and _cleanup_callback is not None:
                _cleanup_callback(graceful_failure)

    async with network_clients.external_websocket_connect(
        f"{_DEEPGRAM_LISTEN_URL}?{query}",
        additional_headers=headers,
        create_connection=DeepgramConnection,
    ) as protocol:
        if _bind_abort is not None:
            _bind_abort(protocol.transport.abort)
        yield AsyncV1SocketClient(websocket=protocol)
