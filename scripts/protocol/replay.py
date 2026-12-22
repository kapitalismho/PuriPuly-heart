"""Replay the reference recordings against a core and compare what it does.

python scripts/protocol/replay.py                    every recording, with this repository's core
python scripts/protocol/replay.py spoken-line        one of them
python scripts/protocol/replay.py --core "a command" another core
python scripts/protocol/replay.py --record           keep what this core does as the reference

A recording names fixed text or recorded speech, what the stand-in recognition and translation
services answer, the commands a client sends, and what must come out: command results, the
conversation, OSC messages and caption scenes.

A core under test is run as COMMAND --config FILE run-headless --attended, prints a LaunchReport,
speaks the client protocol, and honours the variables described in stand_in_core.py.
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

from client import CoreClient, LaunchedCore

ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ROOT / "protocol/recordings"
REVISED = ("settings.apply", "languages.swap", "prompt.reset")
QUIET_SECONDS = 1.2
LIMIT_SECONDS = 40.0
TRANSLATION_SECONDS = 0.5
SETTINGS = RECORDINGS / "profile/settings.json"


class Services:
    """Recognition and translation over HTTP, answering only what the recording says.

    A line translated into several languages is answered one language after another.
    """

    def __init__(self, heard: list[str], translations: Mapping[str, Any]) -> None:
        remaining = list(heard)

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def answer(self, status: int, value: object) -> None:
                body = json.dumps(value, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self.answer(200, {"object": "list", "data": [{"id": "stand-in"}]})

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                if self.path.endswith("/transcriptions"):
                    self.answer(200, {"text": remaining.pop(0) if remaining else ""})
                    return
                text, turn = translate(json.loads(body))
                time.sleep(TRANSLATION_SECONDS * turn)
                if text is None:
                    self.answer(500, {"error": {"message": "stand-in failure"}})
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
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    },
                )

        def translate(request: Mapping[str, Any]) -> tuple[str | None, int]:
            asked = request["messages"][-1]["content"]
            answer = next((value for text, value in translations.items() if text in asked), None)
            if not isinstance(answer, dict):
                return answer, 1
            wording = json.dumps(request["messages"], ensure_ascii=False)
            return next(
                (text, turn)
                for turn, (language, text) in enumerate(answer.items(), 1)
                if language in wording
            )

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


async def perform(recording: Mapping[str, Any], core: list[str], directory: Path) -> dict[str, Any]:
    services = Services(recording.get("heard", []), recording.get("translations", {}))
    outputs = Outputs(directory / "scenes.jsonl")
    config = directory / "settings.json"
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    settings["intent"]["osc"].update(
        connection_mode="manual",
        port=outputs.port,
        send_port=outputs.port,
        receive_port=free_port(),
    )
    config.write_text(json.dumps(settings), encoding="utf-8")
    environment = isolated_environment(directory / "profile")
    environment["PURIPULY_STAND_IN_SCENES"] = str(directory / "scenes.jsonl")
    for sound in ("microphone", "loopback"):
        path = recording.get(sound)
        environment[f"PURIPULY_STAND_IN_{sound.upper()}"] = str(ROOT / path) if path else ""
    command = [*core, "--config", str(config), "run-headless", "--attended"]
    results: list[dict[str, Any]] = []
    try:
        async with (
            LaunchedCore(command, env=environment) as launched,
            CoreClient(launched.report, name="replay", attend=True, feeds=("conversation",)) as app,
        ):

            def settled_entries() -> int:
                entries = app.items("conversation")
                return sum(bool(entry["translations"]) or entry["failed"] for entry in entries)

            for step in recording["steps"]:
                if "conversation" in step:
                    wanted = step["conversation"]
                    await until(
                        lambda count=wanted: settled_entries() >= count,
                        f"{wanted} finished conversation entries",
                    )
                    continue
                arguments = json.loads(
                    json.dumps(step.get("arguments", {})).replace("$services", services.url)
                )
                name = step["command"]
                answer = await app.command(
                    name, revision=app.revision if name in REVISED else None, **arguments
                )
                results.append({"command": name, **outcome(answer)})
            quiet_since, seen = time.monotonic(), (outputs.poll(), app.version)
            while time.monotonic() - quiet_since < QUIET_SECONDS:
                await asyncio.sleep(0.05)
                now = (outputs.poll(), app.version)
                if now != seen:
                    quiet_since, seen = time.monotonic(), now
            return {
                "results": results,
                "conversation": [conversation_entry(item) for item in app.items("conversation")],
                "alerts": [alert["message"]["id"] for alert in app.sections["alerts"]],
                "osc": outputs.osc(),
                "scenes": outputs.scenes(),
            }
    finally:
        outputs.close()
        services.close()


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
            actual = await perform(recording, core, Path(directory))
        except TimeoutError as exc:
            print(f"differs  {path.stem}: {exc}")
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
