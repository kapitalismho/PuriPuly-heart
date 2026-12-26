"""A client that knows only the protocol: no application code, just its schema and a connection.

The core is spoken to on its own input and output, and every further client opens its pipe.

Interactive use against a core started for the occasion:
    python scripts/protocol/client.py launch --config FILE
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import hashlib
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "src/puripuly_heart/core"
CORE = RUST / "target/debug/PuriPulyHeartCore.exe"
SCHEMA = ROOT / "src/puripuly_heart/data/protocol/client.schema.json"
MAX_LINE = 16 * 1024 * 1024


class ProtocolFailure(RuntimeError):
    def __init__(self, message: Mapping[str, Any]) -> None:
        self.message = dict(message)
        super().__init__(json.dumps(self.message))


type Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]


class LaunchReport(dict[str, Any]):
    settings: Path
    streams: Streams | None = None


def pipe_name(settings: Path) -> str:
    whoami = ["whoami", "/user", "/fo", "csv", "/nh"]
    answer = subprocess.run(whoami, capture_output=True, text=True, check=True).stdout
    [(_, user)] = csv.reader(answer.splitlines())
    path = os.path.normcase(os.path.realpath(settings))
    return rf"\\.\pipe\puripuly-heart.{user}.{hashlib.sha256(path.encode('utf-8')).hexdigest()}"


async def open_pipe(name: str) -> Streams:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=MAX_LINE, loop=loop)
    protocol = asyncio.StreamReaderProtocol(reader, loop=loop)
    transport, _ = await loop.create_pipe_connection(lambda: protocol, name)
    return reader, asyncio.StreamWriter(transport, protocol, reader, loop)


async def open_streams(report: LaunchReport) -> Streams:
    streams, report.streams = report.streams, None
    return streams or await open_pipe(await asyncio.to_thread(pipe_name, report.settings))


class CoreClient:
    def __init__(
        self,
        report: LaunchReport,
        *,
        name: str = "reference",
        feeds: Iterable[str] = (),
        attend: bool = False,
        protocol: int | None = None,
        check: Callable[[Mapping[str, Any]], None] | None = None,
        shown: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.report = report
        self.name = name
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
            "client": {"name": name, "version": "1"},
            "attend": attend,
            "feeds": list(feeds),
        }
        self._check = check
        self._shown = shown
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
        self._reader, self._writer = await open_streams(self.report)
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
        await self._stop_reading()

    async def vanish(self) -> None:
        self._writer.transport.abort()
        await self._stop_reading()

    async def _stop_reading(self) -> None:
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
        sections = self.state["sections"]
        sections.update(message["sections"])
        for name, part in message.get("parts", {}).items():
            held = sections[name]
            fields = {"fields": {**held["fields"], **part["fields"]}} if "fields" in part else {}
            sections[name] = {**held, **part, **fields}
        for name, update in message["collections"].items():
            items = {} if update["reset"] else self.state["collections"].get(name, {})
            for key in update["drop"]:
                items.pop(key, None)
            for item in update["put"]:
                items[item["id"]] = item
            if update["order"] is not None:
                items = {key: items[key] for key in update["order"]}
            self.state["collections"][name] = items
        if self._shown is not None:
            self._shown(sections)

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
    """Starts a core the way a window does."""

    def __init__(self, core: Path, settings: Path, *, env: Mapping[str, str] | None = None) -> None:
        self._command = [str(core), "--config", str(settings), "run-headless", "--attended"]
        self._settings = settings
        self._env = env
        self.process: asyncio.subprocess.Process
        self.report = LaunchReport()

    async def __aenter__(self) -> LaunchedCore:
        self.process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env=self._env,
            limit=MAX_LINE,
        )
        async with asyncio.timeout(120):
            line = await self.process.stdout.readline()
        if not line:
            raise ProtocolFailure({"type": "exited", "code": await self.process.wait()})
        self.report = LaunchReport(json.loads(line))
        if self.report["state"] == "failed":
            raise ProtocolFailure(self.report)
        self.report.settings = self._settings
        self.report.streams = self.process.stdout, self.process.stdin
        return self

    def abandon(self) -> None:
        for descriptor in (0, 1):
            self.process._transport.get_pipe_transport(descriptor).close()

    async def __aexit__(self, *_exc: object) -> None:
        self.process.stdin.close()
        if self.process.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.process.wait(), 60)
        if self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


async def _session(core: Path, settings: Path) -> int:
    async with (
        LaunchedCore(core, settings) as launched,
        CoreClient(launched.report, attend=True) as client,
    ):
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
    launch.add_argument("--config", type=Path, required=True, help="the settings file it uses")
    launch.add_argument("--core", type=Path, default=CORE, help="default: %(default)s")
    args = parser.parse_args()
    return asyncio.run(_session(args.core, args.config))


if __name__ == "__main__":
    raise SystemExit(main())
