"""A client that knows only the protocol: no application code, just its schema and a socket.

Interactive use against a core started for the occasion:
    python scripts/protocol/client.py launch -- python -m puripuly_heart.main run-headless ...
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA = Path(__file__).resolve().parents[2] / "src/puripuly_heart/data/protocol/client.schema.json"
MAX_LINE = 16 * 1024 * 1024


class ProtocolFailure(RuntimeError):
    def __init__(self, message: Mapping[str, Any]) -> None:
        self.message = dict(message)
        super().__init__(json.dumps(self.message))


class CoreClient:
    def __init__(
        self,
        endpoint: Mapping[str, Any],
        *,
        name: str = "reference",
        feeds: Iterable[str] = (),
        attend: bool = False,
        protocol: int | None = None,
        check: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.state: dict[str, Any] = {"sections": {}, "collections": {}}
        self.version: int | None = None
        self.full_states = 0
        self.levels: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []
        self.closing: str | None = None
        self.welcome: dict[str, Any] | None = None
        self._hello = {
            "type": "hello",
            "protocol": protocol or json.loads(SCHEMA.read_text("utf-8"))["x-protocol"],
            "token": endpoint["token"],
            "instance_id": endpoint["instance_id"],
            "client": {"name": name, "version": "1"},
            "attend": attend,
            "feeds": list(feeds),
        }
        self._check = check
        self._finished: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._changed = asyncio.Condition()
        self._reading: asyncio.Task[None] | None = None
        self._reader: asyncio.StreamReader
        self._writer: asyncio.StreamWriter

    async def __aenter__(self) -> CoreClient:
        await self.connect()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(
            "127.0.0.1", self.endpoint["port"], limit=MAX_LINE
        )
        await self.send(self._hello)
        first = await self._receive()
        if first is None or first["type"] != "welcome":
            raise ProtocolFailure(first or {"type": "disconnected"})
        self.welcome = first
        self.version = None
        self._reading = asyncio.create_task(self._read())
        await self.wait(lambda state: self.version is not None)

    async def close(self) -> None:
        with contextlib.suppress(ConnectionError):
            await self.send({"type": "bye"})
        await self.drop()

    async def drop(self) -> None:
        self._writer.close()
        with contextlib.suppress(ConnectionError):
            await self._writer.wait_closed()
        if self._reading is not None:
            self._reading.cancel()
            await asyncio.gather(self._reading, return_exceptions=True)

    async def send(self, message: Mapping[str, Any]) -> None:
        self._writer.write(json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")
        await self._writer.drain()

    async def _receive(self) -> dict[str, Any] | None:
        line = await self._reader.readline()
        if not line:
            return None
        message = json.loads(line)
        if self._check is not None:
            self._check(message)
        return message

    async def _read(self) -> None:
        try:
            while (message := await self._receive()) is not None:
                await self._handle(message)
        except ConnectionError:
            pass
        finally:
            for waiting in self._finished.values():
                if not waiting.done():
                    waiting.set_exception(ProtocolFailure({"type": "disconnected"}))
            async with self._changed:
                self._changed.notify_all()

    async def _handle(self, message: dict[str, Any]) -> None:
        kind = message["type"]
        if kind == "state":
            if message["previous"] is not None and message["previous"] != self.version:
                await self.send({"type": "sync"})
                return
            self._apply(message)
        elif kind == "levels":
            self.levels.append(message["channels"])
        elif kind in ("finished", "refused"):
            waiting = self._finished.pop(message["id"], None)
            if waiting is not None and not waiting.done():
                waiting.set_result(message)
        elif kind == "closing":
            self.closing = message["reason"]
        if kind != "levels":
            self.messages.append(message)
        async with self._changed:
            self._changed.notify_all()

    def _apply(self, message: dict[str, Any]) -> None:
        if message["previous"] is None:
            self.state = {"sections": {}, "collections": {}}
            self.full_states += 1
        self.version = message["version"]
        self.state["sections"].update(message["sections"])
        for name, update in message["collections"].items():
            items = {} if update["reset"] else self.state["collections"].get(name, {})
            for key in update["drop"]:
                items.pop(key, None)
            for item in update["put"]:
                items[item["id"]] = item
            if update["order"] is not None:
                items = {key: items[key] for key in update["order"]}
            self.state["collections"][name] = items

    @property
    def sections(self) -> dict[str, Any]:
        return self.state["sections"]

    @property
    def revision(self) -> int:
        return self.sections["settings"]["revision"]

    def items(self, name: str) -> list[dict[str, Any]]:
        return list(self.state["collections"].get(name, {}).values())

    async def start(
        self,
        name: str,
        *,
        revision: int | None = None,
        identifier: str | None = None,
        **values: Any,
    ) -> tuple[str, asyncio.Future[dict[str, Any]]]:
        identifier = identifier or uuid.uuid4().hex
        waiting = asyncio.get_running_loop().create_future()
        self._finished[identifier] = waiting
        command = {"type": "command", "id": identifier, "name": name, "arguments": values}
        if revision is not None:
            command["revision"] = revision
        await self.send(command)
        return identifier, waiting

    async def command(
        self, name: str, *, revision: int | None = None, timeout: float = 60, **values: Any
    ) -> dict[str, Any]:
        _, waiting = await self.start(name, revision=revision, **values)
        return await asyncio.wait_for(waiting, timeout)

    async def change(self, **changes: Any) -> dict[str, Any]:
        return await self.command("settings.apply", revision=self.revision, changes=changes)

    async def cancel(self, identifier: str) -> None:
        await self.send({"type": "cancel", "id": identifier})

    async def wait(
        self, condition: Callable[[dict[str, Any]], Any], *, timeout: float = 30
    ) -> dict[str, Any]:
        async with asyncio.timeout(timeout), self._changed:
            while not (self.state["sections"] and condition(self.state["sections"])):
                if self._reading is not None and self._reading.done():
                    raise ProtocolFailure({"type": "disconnected"})
                await self._changed.wait()
        return self.state["sections"]


class LaunchedCore:
    """Starts a core the way a window does and reads where to reach it."""

    def __init__(self, command: list[str], *, env: Mapping[str, str] | None = None) -> None:
        self._command = command
        self._env = env
        self.process: asyncio.subprocess.Process
        self.report: dict[str, Any] = {}

    async def __aenter__(self) -> LaunchedCore:
        self.process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            env=self._env,
        )
        async with asyncio.timeout(120):
            line = await self.process.stdout.readline()
        if not line:
            raise ProtocolFailure({"type": "exited", "code": await self.process.wait()})
        self.report = json.loads(line)
        if self.report["state"] == "failed":
            raise ProtocolFailure(self.report)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self.process.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.process.wait(), 60)
        if self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


async def _session(command: list[str]) -> int:
    async with LaunchedCore(command) as core, CoreClient(core.report, attend=True) as client:
        print(json.dumps(client.state, ensure_ascii=False))
        while line := await asyncio.to_thread(sys.stdin.readline):
            request = json.loads(line)
            result = await client.command(
                request["name"],
                revision=request.get("revision"),
                **request.get("arguments", {}),
            )
            print(json.dumps(result, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    launch = commands.add_parser("launch", help="start a core, print its state, relay commands")
    launch.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    return asyncio.run(_session(command))


if __name__ == "__main__":
    raise SystemExit(main())
