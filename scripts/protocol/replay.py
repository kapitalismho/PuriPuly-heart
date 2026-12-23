"""Replay the reference recordings against a core and compare what it does.

python scripts/protocol/replay.py                    every recording, with this repository's core
python scripts/protocol/replay.py spoken-line        one of them
python scripts/protocol/replay.py --core "a command" another core
python scripts/protocol/replay.py --record           keep what this core does as the reference

A recording names fixed text or recorded speech, what the stand-in recognition and translation
services answer, the commands a client sends, and what must come out: command results, the
translation requests with their context, the conversation, OSC messages and caption scenes.

A translation is a text, a text for each language, or {"text": ...} or {"error": status}, both
with "after": seconds. The steps:

{"command": name, "arguments": {...}}  "client" names who sends it, "wait": false sends the next
                                       step at once, "based_on" names a remembered revision
{"remember": name}                     keep the settings revision every client sees now
{"asked": count}                       wait for this many translation requests
{"conversation": count}                wait for this many finished lines
{"quiet": seconds}                     wait until nothing has come out for this long
{"kill": "core"}                       end the core without warning and start it again
{"kill": "window"}                     vanish without a farewell; nothing the core sends afterwards
                                       is compared, only that all its processes end

"clients" lists the clients, the first being the window; at the end each must hold the same state,
and "disagrees" names the sections that differ. "settings" lists settings whose final
values are compared, or "presets" for the slots.

A core under test is run as COMMAND --config FILE run-headless --attended, prints a LaunchReport,
speaks the client protocol, and honours the variables described in stand_in_core.py. One that talks
to its caption renderers over standard input and output starts the program in
PURIPULY_STAND_IN_RENDERER instead of them, see stand_in_renderer.py.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import difflib
import http.server
import json
import os
import shlex
import socket
import struct
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import psutil
from client import CoreClient, LaunchedCore, ProtocolFailure

ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ROOT / "protocol/recordings"
REVISED = ("settings.apply", "languages.swap", "prompt.reset")
SLOT_REVISED = ("presets.apply", "presets.save", "presets.clear", "presets.rename")
QUIET_SECONDS = 1.2
LIMIT_SECONDS = 40.0
TRANSLATION_SECONDS = 0.5
KILLED_SECONDS = 5.0
ABANDONED_SECONDS = 5.0
ABANDONED_ON_PORT_SECONDS = 45.0
SETTINGS = RECORDINGS / "profile/settings.json"
RENDERER = [
    sys._base_executable,
    "-I",
    "-S",
    str(Path(__file__).resolve().with_name("stand_in_renderer.py")),
]


class Services:
    """Recognition and translation over HTTP, answering only what the recording says.

    A line translated into several languages is answered one language after another.
    """

    def __init__(self, heard: list[str], translations: Mapping[str, Any]) -> None:
        remaining = list(heard)
        asked: list[str] = []
        self.asked = asked

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def answer(self, status: int, value: object) -> None:
                body = json.dumps(value, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                with contextlib.suppress(ConnectionError):
                    self.end_headers()
                    self.wfile.write(body)

            def do_GET(self) -> None:
                self.answer(200, {"object": "list", "data": [{"id": "stand-in"}]})

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                if self.path.endswith("/transcriptions"):
                    self.answer(200, {"text": remaining.pop(0) if remaining else ""})
                    return
                request = json.loads(body)
                asked.append(request["messages"][-1]["content"])
                answer = translate(request)
                time.sleep(answer["after"])
                if "error" in answer:
                    self.answer(answer["error"], {"error": {"message": "stand-in failure"}})
                    return
                self.answer(
                    200,
                    {
                        "id": "stand-in",
                        "object": "chat.completion",
                        "model": "stand-in",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": answer["text"]},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    },
                )

        def translate(request: Mapping[str, Any]) -> dict[str, Any]:
            asked = request["messages"][-1]["content"]
            known = max(translations, key=asked.rfind, default="")
            answer = (translations[known] if known and known in asked else None) or {"error": 500}
            turn = 1
            if isinstance(answer, dict) and not answer.keys() & {"text", "error"}:
                wording = json.dumps(request["messages"], ensure_ascii=False)
                answer, turn = next(
                    (text, turn)
                    for turn, (language, text) in enumerate(answer.items(), 1)
                    if language in wording
                )
            if isinstance(answer, str):
                answer = {"text": answer}
            return {"after": TRANSLATION_SECONDS * turn, **answer}

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _osc_text(data: bytes, position: int) -> tuple[str, int]:
    end = data.index(b"\0", position)
    return data[position:end].decode("utf-8"), (end + 4) & ~3


def osc_message(data: bytes) -> tuple[str, list[Any]]:
    address, position = _osc_text(data, 0)
    tags, position = _osc_text(data, position)
    values: list[Any] = []
    for tag in tags[1:]:
        if tag == "s":
            text, position = _osc_text(data, position)
            values.append(text)
        elif tag in "if":
            values.append(struct.unpack_from(f">{tag}", data, position)[0])
            position += 4
        elif tag in "TF":
            values.append(tag == "T")
        else:
            raise ValueError(f"unexpected OSC argument type {tag}")
    return address, values


class Outputs:
    """Everything a core sends besides protocol messages."""

    def __init__(self, scenes: Path) -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.setblocking(False)
        self.port: int = self._socket.getsockname()[1]
        self._scenes = scenes
        self._packets: list[tuple[str, list[Any]]] = []
        self.count = 0

    def poll(self) -> int:
        with contextlib.suppress(BlockingIOError):
            while True:
                self._packets.append(osc_message(self._socket.recv(65535)))
        written = self._scenes.stat().st_size if self._scenes.is_file() else 0
        self.count = len(self._packets) + written
        return self.count

    def osc(self) -> dict[str, list[Any]]:
        messages: dict[str, list[Any]] = {}
        for address, values in self._packets:
            value = values[0] if len(values) == 1 else values
            sent = messages.setdefault(address, [])
            if not sent or sent[-1] != value:
                sent.append(value)
        return dict(sorted(messages.items()))

    def scenes(self) -> list[list[dict[str, Any]]]:
        shown: list[list[dict[str, Any]]] = []
        if not self._scenes.is_file():
            return shown
        for line in self._scenes.read_text(encoding="utf-8").splitlines():
            blocks = json.loads(line)["blocks"]
            scene = [scene_block(block) for block in blocks]
            if not shown or shown[-1] != scene:
                shown.append(scene)
        return shown

    def close(self) -> None:
        self._socket.close()


def scene_block(block: Mapping[str, Any]) -> dict[str, Any]:
    lines = [{"text": block["primary_text"], "language": block.get("primary_language")}]
    if block["secondary_enabled"] and block["secondary_text"]:
        lines.append({"text": block["secondary_text"], "language": block.get("secondary_language")})
    for line, name in zip(lines, ("primary", "secondary"), strict=False):
        if readings := block.get(f"{name}_readings"):
            line["readings"] = readings
    return {"channel": block["channel"], "variant": block["block_variant"], "lines": lines}


def conversation_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    def lines(texts: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{"text": item["text"], "language": item["language"]} for item in texts]

    return {
        "channel": entry["channel"],
        "origin": entry["origin"],
        "source": lines(entry["source"]),
        "translations": lines(entry["translations"]),
        "failed": entry["failed"],
    }


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def isolated_environment(profile: Path) -> dict[str, str]:
    for name in ("AppData/Roaming", "AppData/Local"):
        (profile / name).mkdir(parents=True)
    environment = {
        name: value for name, value in os.environ.items() if not name.endswith("_API_KEY")
    }
    return {
        **environment,
        "USERPROFILE": str(profile),
        "HOME": str(profile),
        "APPDATA": str(profile / "AppData/Roaming"),
        "LOCALAPPDATA": str(profile / "AppData/Local"),
        "PURIPULY_HEART_SECRETS_PASSPHRASE": "recording",
        "PYTHONUTF8": "1",
    }


async def until(condition: Callable[[], bool], what: str) -> None:
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            while not condition():
                await asyncio.sleep(0.05)
    except TimeoutError:
        raise TimeoutError(f"the core never reached: {what}") from None


def processes(pid: int) -> list[psutil.Process]:
    first = psutil.Process(pid)
    return [first, *first.children(recursive=True)]


async def ended(family: list[psutil.Process], seconds: float) -> list[str]:
    names = {process.pid: process.name() for process in family}
    _, alive = await asyncio.to_thread(psutil.wait_procs, family, timeout=seconds)
    for process in alive:
        with contextlib.suppress(psutil.NoSuchProcess):
            process.kill()
    return sorted(names[process.pid] for process in alive)


class Play:
    def __init__(self, recording: Mapping[str, Any], core: list[str], directory: Path) -> None:
        self._recording = recording
        self._services = Services(recording.get("heard", []), recording.get("translations", {}))
        self._outputs = Outputs(directory / "scenes.jsonl")
        config = directory / "settings.json"
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
        settings["intent"]["osc"].update(
            connection_mode="manual",
            port=self._outputs.port,
            send_port=self._outputs.port,
            receive_port=free_port(),
        )
        config.write_text(json.dumps(settings), encoding="utf-8")
        self._environment = isolated_environment(directory / "profile")
        self._environment["PURIPULY_STAND_IN_SCENES"] = str(directory / "scenes.jsonl")
        self._environment["PURIPULY_STAND_IN_RENDERER"] = json.dumps(RENDERER)
        for sound in ("microphone", "loopback"):
            path = recording.get(sound)
            self._environment[f"PURIPULY_STAND_IN_{sound.upper()}"] = (
                str(ROOT / path) if path else ""
            )
        self._command = [*core, "--config", str(config), "run-headless", "--attended"]
        self._launched: LaunchedCore | None = None
        self._clients: dict[str, CoreClient] = {}
        self._remembered: dict[str, dict[str, int]] = {}
        self._results: list[dict[str, Any] | asyncio.Task[dict[str, Any]]] = []

    @property
    def _app(self) -> CoreClient:
        return next(iter(self._clients.values()))

    async def run(self) -> dict[str, Any]:
        try:
            await self._start()
            for step in self._recording["steps"]:
                if step.get("kill") == "window":
                    return await self._kill_window()
                await self._step(step)
            await self._quiet(QUIET_SECONDS)
            return await self._outcome()
        finally:
            await self._stop()
            self._outputs.close()
            self._services.close()

    async def _start(self) -> None:
        launched = LaunchedCore(self._command, env=self._environment)
        self._launched = await launched.__aenter__()
        for name in self._recording.get("clients", ["replay"]):
            client = CoreClient(
                self._launched.report,
                name=name,
                attend=not self._clients,
                feeds=("conversation",),
            )
            await client.connect()
            self._clients[name] = client

    async def _stop(self) -> None:
        for client in reversed(self._clients.values()):
            await client.close()
        self._clients = {}
        if self._launched is not None:
            await self._launched.__aexit__()
            self._launched = None

    async def _step(self, step: Mapping[str, Any]) -> None:
        if "command" in step:
            task = asyncio.create_task(self._run_command(step))
            self._results.append(task)
            await (task if step.get("wait", True) else asyncio.sleep(0))
        elif "remember" in step:
            self._remembered[step["remember"]] = {
                name: client.revision for name, client in self._clients.items()
            }
        elif "asked" in step:
            await until(
                lambda: len(self._services.asked) >= step["asked"],
                f"{step['asked']} translation requests",
            )
        elif "conversation" in step:
            await until(
                lambda: self._settled_entries() >= step["conversation"],
                f"{step['conversation']} finished conversation entries",
            )
        elif "quiet" in step:
            await self._quiet(step["quiet"])
        else:
            await self._kill_core()

    async def _run_command(self, step: Mapping[str, Any]) -> dict[str, Any]:
        sender = step.get("client")
        client = self._clients[sender] if sender else self._app
        name = step["command"]
        arguments = json.loads(
            json.dumps(step.get("arguments", {})).replace("$services", self._services.url)
        )
        if name in SLOT_REVISED:
            slots = client.sections["presets"]["slots"]
            slot = next(slot for slot in slots if slot["slot"] == arguments["slot"])
            arguments["slot_revision"] = slot["revision"]
        revision = client.revision if name in REVISED else None
        if "based_on" in step:
            revision = self._remembered[step["based_on"]][client.name]
        shown = {"client": sender, "command": name} if sender else {"command": name}
        try:
            return {**shown, **outcome(await client.command(name, revision=revision, **arguments))}
        except ProtocolFailure:
            return {**shown, "lost": True}

    def _settled_entries(self) -> int:
        entries = self._app.items("conversation")
        return sum(bool(entry["translations"]) or entry["failed"] for entry in entries)

    async def _quiet(self, seconds: float) -> None:
        quiet_since, seen = time.monotonic(), (self._outputs.poll(), self._app.version)
        while time.monotonic() - quiet_since < seconds:
            await asyncio.sleep(0.05)
            now = (self._outputs.poll(), self._app.version)
            if now != seen:
                quiet_since, seen = time.monotonic(), now

    def _kept(self) -> dict[str, Any]:
        sections = self._app.sections
        slots = sections.get("presets", {}).get("slots", [])
        shown = ("slot", "alias", "revision", "state", "active", "values")
        presets = [{name: slot[name] for name in shown} for slot in slots]
        return {**sections["settings"]["values"], "presets": presets}

    async def _kill_core(self) -> None:
        family = processes(self._launched.process.pid)
        before = self._kept()
        self._launched.process.kill()
        left = await ended(family, KILLED_SECONDS)
        for client in self._clients.values():
            await client.vanish()
        self._clients = {}
        await self._stop()
        await self._start()
        with contextlib.suppress(TimeoutError):
            await until(lambda: self._kept() == before, "the settings it had")
        after = self._kept()
        self._results.append(
            {
                "killed": "core",
                "left": left,
                "changed": [name for name in before if after[name] != before[name]],
            }
        )

    async def _kill_window(self) -> dict[str, Any]:
        self._outputs.poll()
        outcome = await self._outcome()
        family = processes(self._launched.process.pid)
        for client in self._clients.values():
            await client.vanish()
        self._clients = {}
        self._launched.abandon()
        on_port = "port" in self._launched.report
        left = await ended(family, ABANDONED_ON_PORT_SECONDS if on_port else ABANDONED_SECONDS)
        outcome["results"].append({"killed": "window", "left": left})
        return outcome

    async def _outcome(self) -> dict[str, Any]:
        app = self._app
        kept = self._kept()
        watched = self._recording.get("settings")
        others = {
            client.name: [
                name for name in app.sections if client.sections[name] != app.sections[name]
            ]
            for client in self._clients.values()
            if client is not app
        }
        return {
            "results": [
                await result if isinstance(result, asyncio.Task) else result
                for result in self._results
            ],
            **({"settings": {name: kept[name] for name in watched}} if watched else {}),
            **({"disagrees": others} if others else {}),
            "requests": list(self._services.asked),
            "conversation": [conversation_entry(item) for item in app.items("conversation")],
            "alerts": [alert["message"]["id"] for alert in app.sections["alerts"]],
            "osc": self._outputs.osc(),
            "scenes": self._outputs.scenes(),
        }


def outcome(answer: Mapping[str, Any]) -> dict[str, Any]:
    if answer["type"] == "refused":
        return {"refused": answer["error"]["code"]}
    operation = answer["operation"]
    return {
        "status": operation["status"],
        **({"message": operation["message"]["id"]} if operation["message"] else {}),
    }


def pretty(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


async def replay(path: Path, core: list[str], *, record: bool) -> bool:
    recording = json.loads(path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="replay-", ignore_cleanup_errors=True) as directory:
        try:
            actual = await Play(recording, core, Path(directory)).run()
        except Exception as exc:
            print(f"differs  {path.stem}: {type(exc).__name__}: {exc}")
            return False
    if record:
        recording["expected"] = actual
        path.write_text(pretty(recording), encoding="utf-8", newline="\n")
        print(f"recorded {path.stem}")
        return True
    expected = recording["expected"]
    if actual == expected:
        print(f"same     {path.stem}")
        return True
    print(f"differs  {path.stem}")
    sys.stdout.writelines(
        difflib.unified_diff(
            pretty(expected).splitlines(keepends=True),
            pretty(actual).splitlines(keepends=True),
            "reference",
            "this core",
        )
    )
    return False


async def replay_all(names: list[str], core: list[str], *, record: bool) -> bool:
    paths = [RECORDINGS / f"{name}.json" for name in names] or sorted(RECORDINGS.glob("*.json"))
    return all([await replay(path, core, record=record) for path in paths])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*")
    parser.add_argument("--core", help="command that starts the core under test")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    core = (
        [part.strip('"') for part in shlex.split(args.core, posix=os.name != "nt")]
        if args.core
        else [sys.executable, str(Path(__file__).with_name("stand_in_core.py"))]
    )
    return 0 if asyncio.run(replay_all(args.names, core, record=args.record)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
