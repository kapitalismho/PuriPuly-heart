from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from contextlib import suppress
from typing import Any, Protocol
from uuid import uuid4

from puripuly_heart import __version__
from puripuly_heart.app.services.client_state.store import StateStore, StateView
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.protocol.schema import SchemaError, protocol_version, validate

logger = logging.getLogger(__name__)

MAX_CLIENT_MESSAGE_BYTES = 1024 * 1024
STATE_INTERVAL = 0.03
WRITE_TIMEOUT = 5.0
MAX_PENDING = 512


class ClientServicePort(Protocol):
    store: StateStore

    async def prepare(self) -> None: ...

    def attach(self, client: ClientSession) -> None: ...

    def detach(self, client: ClientSession, *, farewell: bool) -> None: ...

    def feeds_changed(self, client: ClientSession) -> None: ...

    def submit(self, client: ClientSession, command: dict[str, Any]) -> None: ...

    def cancel(self, client: ClientSession, identifier: str) -> dict[str, Any]: ...

    def flush(self) -> None: ...


class _SlowClient(Exception):
    pass


def encode(message: dict[str, Any]) -> bytes:
    return (
        json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        + b"\n"
    )


def rejection(code: str, **values: object) -> dict[str, Any]:
    return {"type": "error", "code": code, "values": values}


def incompatible() -> dict[str, Any]:
    return rejection(
        "incompatible_protocol", supported=[protocol_version()], core_version=__version__
    )


def _report(exception: Exception, operation: str) -> None:
    emit_failure(
        logger,
        exception_diagnostics(
            exception,
            component="control.session",
            operation=operation,
            code="control_request_failed",
        ),
    )


class ClientSession:
    def __init__(
        self,
        service: ClientServicePort,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        hello: dict[str, Any],
    ) -> None:
        self.id = uuid4().hex
        self.name = hello["client"]["name"]
        self.attends = bool(hello.get("attend", False))
        self._service = service
        self._reader = reader
        self._writer = writer
        self._view = StateView(service.store, frozenset(hello.get("feeds", ())))
        self._direct: deque[dict[str, Any]] = deque()
        self._levels: dict[str, Any] = {}
        self._wake = asyncio.Event()
        self._posted = asyncio.Event()
        self._closing = False
        self._farewell = False

    @property
    def feeds(self) -> frozenset[str]:
        return self._view.feeds

    def post(self, message: dict[str, Any]) -> None:
        self._direct.append(message)
        self._posted.set()
        self._wake.set()

    def post_levels(self, channel: str, sample: dict[str, Any]) -> None:
        self._levels[channel] = sample
        self._wake.set()

    def close(self, reason: str) -> None:
        if not self._closing:
            self._closing = True
            self.post({"type": "closing", "reason": reason})

    async def run(self, instance_id: str) -> None:
        await self._service.prepare()
        self.post(
            {
                "type": "welcome",
                "protocol": protocol_version(),
                "core_version": __version__,
                "instance_id": instance_id,
                "session": self.id,
            }
        )
        unsubscribe = self._service.store.observe(self._wake.set)
        self._service.attach(self)
        receive = asyncio.create_task(self._receive(), name=f"client:{self.id}:receive")
        send = asyncio.create_task(self._send(), name=f"client:{self.id}:send")
        try:
            done, _ = await asyncio.wait({receive, send}, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except ConnectionError, TimeoutError, _SlowClient:
            pass
        finally:
            unsubscribe()
            self._service.detach(self, farewell=self._farewell)
            for task in (receive, send):
                task.cancel()
            await asyncio.gather(receive, send, return_exceptions=True)

    async def _send(self) -> None:
        loop = asyncio.get_running_loop()
        next_state = 0.0
        while True:
            await self._wake.wait()
            self._wake.clear()
            if len(self._direct) > MAX_PENDING:
                raise _SlowClient
            if self._direct:
                self._posted.clear()
                if any(message["type"] != "accepted" for message in self._direct):
                    self._service.flush()
                pending, self._direct = self._direct, deque()
                welcome = pending[0]["type"] == "welcome"
                if welcome:
                    await self._write(pending.popleft())
                await self._write_state()
                next_state = loop.time() + STATE_INTERVAL
                for message in pending:
                    await self._write(message)
                    if message["type"] == "closing":
                        return
            if self._levels:
                levels, self._levels = self._levels, {}
                await self._write({"type": "levels", "channels": levels})
            delay = next_state - loop.time()
            if delay > 0:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._posted.wait(), delay)
                    continue
            await self._write_state()
            next_state = loop.time() + STATE_INTERVAL

    async def _write_state(self) -> None:
        message = self._view.take()
        if message is not None:
            await self._write(message)

    async def _write(self, message: dict[str, Any]) -> None:
        self._writer.write(encode(message))
        await asyncio.wait_for(self._writer.drain(), WRITE_TIMEOUT)

    async def _receive(self) -> None:
        while True:
            try:
                line = await self._reader.readline()
            except asyncio.LimitOverrunError, ValueError:
                self.post(rejection("message_too_large"))
                self.close("protocol_error")
                await asyncio.sleep(WRITE_TIMEOUT)
                return
            if not line.endswith(b"\n"):
                return
            try:
                message = json.loads(line)
                validate("ClientMessage", message)
            except (UnicodeError, ValueError) as exc:
                self.post(self._invalid(message if isinstance(exc, SchemaError) else None, exc))
                continue
            if not self._handle(message):
                return

    def _handle(self, message: dict[str, Any]) -> bool:
        kind = message["type"]
        if kind == "bye":
            self._farewell = True
            return False
        if kind == "sync":
            self._view.reset()
            self._wake.set()
        elif kind == "watch":
            self._view.watch(frozenset(message["feeds"]))
            self._service.feeds_changed(self)
            self._wake.set()
        elif kind == "command":
            self._submit(message)
        elif kind == "cancel":
            self.post(self._service.cancel(self, message["id"]))
        return True

    @staticmethod
    def _invalid(message: object, exc: Exception) -> dict[str, Any]:
        rule = str(exc) if isinstance(exc, SchemaError) else "not a JSON object"
        identifier = message.get("id") if isinstance(message, dict) else None
        if isinstance(identifier, str):
            return {
                "type": "refused",
                "id": identifier[:128],
                "error": {"code": "invalid_message", "detail": rule},
            }
        return rejection("invalid_message", rule=rule)

    def _submit(self, message: dict[str, Any]) -> None:
        try:
            self._service.submit(self, message)
        except Exception as exc:
            _report(exc, "client_command")
            self.post(
                {
                    "type": "refused",
                    "id": message["id"],
                    "error": {"code": "internal_error", "detail": None},
                }
            )


class ClientSessions:
    def __init__(self, service: ClientServicePort) -> None:
        self._service = service
        self._sessions: set[ClientSession] = set()

    async def serve(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        hello: dict[str, Any],
        *,
        instance_id: str,
    ) -> None:
        session = ClientSession(self._service, reader, writer, hello)
        self._sessions.add(session)
        try:
            await session.run(instance_id)
        except Exception as exc:
            _report(exc, "client_state")
            writer.write(encode({"type": "closing", "reason": "failed"}))
        finally:
            self._sessions.discard(session)

    def close(self, reason: str) -> None:
        for session in tuple(self._sessions):
            session.close(reason)


__all__ = [
    "ClientServicePort",
    "ClientSession",
    "ClientSessions",
    "MAX_CLIENT_MESSAGE_BYTES",
    "encode",
    "incompatible",
    "rejection",
]
