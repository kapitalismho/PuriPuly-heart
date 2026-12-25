"""One conversation with the app's own Puri, held by its core.

``PuriPulyHeartCore rehearse`` runs the conversation, its tools, cards and transport as they
ship, and asks the pretended app (``ScenarioApp``) for everything Puri reads or changes.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXECUTABLE = ROOT / "src/puripuly_heart/core/target/release/PuriPulyHeartCore.exe"
LONGEST_LINE = 2**26
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_executable = EXECUTABLE


class CoreError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def use(executable: str | Path) -> None:
    global _executable
    _executable = Path(executable)
    facts.cache_clear()


@lru_cache(maxsize=1)
def facts() -> dict:
    printed = subprocess.run(
        [str(_executable), "rehearse", "--facts"],
        capture_output=True,
        check=True,
        creationflags=HIDDEN,
    )
    return json.loads(printed.stdout)


class Rehearsal:
    """The window's side of the conversation: what it shows and what the user presses."""

    def __init__(self, app=None) -> None:
        self.app = app
        self.state: dict = {"busy": False, "cards": [], "reply": None}
        self.messages: list[dict] = []
        self.failures: list[dict] = []
        self.installation_id: str | None = None
        self.on_chat = lambda: None
        self.on_decision = lambda decision: None
        self._process: asyncio.subprocess.Process | None = None
        self._reading: asyncio.Task | None = None
        self._answering: set[asyncio.Task] = set()
        self._waiting: dict[int, asyncio.Future] = {}
        self._asked = 0
        self._opened: asyncio.Future | None = None
        self._changed = asyncio.Event()
        self._ended: CoreError | None = None

    async def start(self) -> None:
        self._process = await asyncio.create_subprocess_exec(
            str(_executable),
            "rehearse",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=LONGEST_LINE,
            creationflags=HIDDEN,
        )
        self._reading = asyncio.create_task(self._read())

    async def open(self, *, locale: str, relay: str, broker: str, log: str = "") -> None:
        self._opened = asyncio.get_running_loop().create_future()
        self._say({"do": "open", "locale": locale, "relay": relay, "broker": broker, "log": log})
        self.installation_id = await self._opened

    async def ask(self, name: str, **values) -> object:
        if self._ended:
            raise self._ended
        self._asked += 1
        done = asyncio.get_running_loop().create_future()
        self._waiting[self._asked] = done
        self._say({"do": name, "id": self._asked, **values})
        return await done

    def key_checked(self, provider: str, code: str | None) -> None:
        self._say({"do": "key_checked", "provider": provider, "code": code})

    def happened(self, event: dict) -> None:
        self._say({"do": "happened", "event": event})

    async def settle(self) -> None:
        while self.state["busy"]:
            if self._ended:
                raise self._ended
            self._changed.clear()
            await self._changed.wait()

    async def close(self) -> None:
        if self._process is None:
            return
        self._say({"do": "close"})
        try:
            await asyncio.wait_for(self._process.wait(), 10)
        except TimeoutError:
            self._process.kill()
            await self._process.wait()
        await self._reading

    def _say(self, line: dict) -> None:
        stdin = self._process.stdin
        if not stdin.is_closing():
            stdin.write(json.dumps(line, ensure_ascii=False).encode("utf-8") + b"\n")

    async def _read(self) -> None:
        ended = CoreError("core_ended")
        try:
            async for line in self._process.stdout:
                event = json.loads(line)
                if event["event"] == "refused":
                    ended = CoreError(event["reason"])
                    continue
                self._take(event)
        finally:
            self._ended = ended
            self._changed.set()
            for task in self._answering:
                task.cancel()
            for waiting in (*self._waiting.values(), self._opened):
                if waiting is not None and not waiting.done():
                    waiting.set_exception(ended)

    def _take(self, event: dict) -> None:
        match event["event"]:
            case "open":
                self._opened.set_result(event["installation_id"])
            case "chat":
                self.state = event["state"]
                known = {message["id"]: index for index, message in enumerate(self.messages)}
                for message in event["messages"]:
                    if message["id"] in known:
                        self.messages[known[message["id"]]] = message
                    else:
                        self.messages.append(message)
                self._changed.set()
                self.on_chat()
            case "decided":
                self.on_decision(event["decision"])
            case "failed":
                self.failures.append(event["failure"])
            case "done":
                self._waiting.pop(event["id"]).set_result(event["result"])
            case "settings_opened":
                self.app.navigate(event["section"], event["provider"])
            case "request":
                task = asyncio.create_task(self._answer(event))
                self._answering.add(task)
                task.add_done_callback(self._answering.discard)

    async def _answer(self, asked: dict) -> None:
        line = {"do": "answer", "id": asked["id"]}
        try:
            line["result"] = await self._result(asked)
        except (KeyError, ValueError) as error:
            line["refused"] = str(error) or type(error).__name__
        self._say(line)

    async def _result(self, asked: dict) -> dict:
        app = self.app
        match asked["ask"]:
            case "query":
                return await app.query(asked["name"], asked["values"])
            case "submit":
                return await app.submit(
                    asked["name"],
                    asked["values"],
                    request_id=asked["request_id"],
                    expected_revision=asked["expected_revision"],
                )
            case "wait":
                return await app.wait(asked["operation_id"])
            case "check_key":
                return app.check_key(asked["credential"])
        raise ValueError("unsupported")
