"""Replay the reference recordings against a core and compare what it does.

python scripts/protocol/replay.py                    every recording, with this repository's core
python scripts/protocol/replay.py spoken-line        one of them
python scripts/protocol/replay.py --core "a command" another core
python scripts/protocol/replay.py --record           keep what this core does as the reference

When a recording differs, its profile with the core's log is kept in a folder of the temporary
directory, named in the output; happened.jsonl there holds each step and each message the clients
received, with the time.

A recording names fixed text or recorded speech, what the stand-in recognition and translation
services answer, the commands a client sends, and what must come out: command results, the
translation requests with their context, the conversation, OSC messages, caption scenes, the
switches of the dashboard, and which sentences reached recognition, whole or in part.

"microphone" and "loopback" are a WAV file, or a list of sentences from sound/ and pauses in
seconds. "microphone_script" and "loopback_script" say what happens to the device, see
stand_in_core.py. "heard" says how recognition behaves, see stand_in_services.py, and
"recognition_opens_after" how many seconds a connection to it takes.

A translation is a text, a text for each language, or {"text": ...} or {"error": status}, both
with "after": seconds or a condition.

"puri" and "photos" list what the models behind this repository's Relay answer, one after another,
see stand_in_cloud.py. With "puri" the outcome holds the messages and cards of the chat, what the
sorting model was asked, and what each request added for Puri's model; with "photos" the last state
of every photo in the headset, the taps on the hand, and what the photo model was asked. A command
finds the services at $services and $recognition, the user's own photo server at $photos, and the
first card of the chat as $card. The steps:

{"command": name, "arguments": {...}}  "client" names who sends it, "wait": false sends the next
                                       step at once, "based_on" names a remembered revision
{"remember": name}                     keep the settings revision every client sees now
{"quiet": seconds}                     wait until nothing has come out for this long
{"wait": seconds}                      let the recorded sound go on
{"muted": true or false}               VRChat reports its microphone switch
{"avatar": id}                         VRChat reports another avatar; from here on "osc" lists what
                                       the core tells it, also what the one before knew already
{"vrchat": {parameter: value}}         VRChat sends values of our parameters, all at once; a list is
                                       sent one after another, and the result says whether the core
                                       saved only a few of them
{"game_log": [text, ...]}              the game writes these lines into its log; the first ones
                                       start it
{"photo": file name}                   the user takes a photo in the game
{"user": "pull"}, {"user": "hide"}     what the user does with the photo in the headset; the result
                                       says how many photos the model had been sent before
{"gesture": act}                       "hold", "release" or "brush" at the wrist, see
                                       stand_in_voice_input.py
{"cli": [word, ...]}                   the command line is asked for this, while the window looks on
{"look": switch}                       write down what this switch of the dashboard shows now
{"look": "cards"}, {"look": "voice"}   the same for the cards of the chat, and for the result of the
                                       last voice command
{"kill": "speech worker"}              end the process that recognizes speech in the middle of its
                                       next work
{"kill": "core"}                       end the core without warning and start it again
{"kill": "window"}                     vanish without a farewell; nothing the core sends afterwards
                                       is compared, only that all its processes end

Any other step is a condition to wait for, all of its parts together:

{"asked": count}                       this many translation requests
{"conversation": count}                this many finished lines
{"hearing": sentence, "word": word}    recognition received this word, or any of the sentence
{"heard": count}                       recognition finished this many segments
{"shown": text}                        a caption scene contained this text
{"talk": state}, {"listen": state},    the switch is off, starting, on or warning
{"translation": state},
{"captions": state}
{"setting": {setting: value}}          the window sees these values
{"replies": count}                     Puri has answered this often
{"card": kind}                         the chat shows such a card
{"photo": {field: value}}              the headset was last shown a photo like this; "photo" is its
                                       file name
{"photo_requests": count}              the photo model was asked this often
{"taps": count}                        the hand was tapped this often for a photo
{"voice": {field: value}}              the state of voice control
{"voice_result": true}                 a voice command has a result
{"told": {parameter: value}}           the core sent VRChat these values last

"window" in what is expected is what the first client was shown during the whole play: every line in
"live", with the states it stayed in long enough to be seen and its last text; every alert, also one
that is gone at the end; and what changed in the other sections between the first state and the last
one. A recording with "whole_state" compares all of these sections instead of the changes, except
the choices, which export_view.py covers. Ports, devices, revisions and the version of the program
are left out. A recording made before "window" existed is played without it.

"levels" lists the channels whose level meter the window watches, as the settings do; "window" then
holds, for each, whether it showed speech and which failures.

"clients" lists the clients, the first being the window; at the end each must hold the same state,
and "disagrees" names the sections that differ. "settings" lists settings whose final
values are compared, or "presets" for the slots. "needs" names an installed speech model; without
it the recording is skipped.

Where the two cores differ on purpose, and only there, "differs" names the "core" it is about, says
why in "because", and holds what this core "plays" instead of parts of the recording and the parts
of the outcome that are "expected" of it instead.

A core under test is run as COMMAND --config FILE run-headless --attended, prints a LaunchReport,
speaks the client protocol, and honours the variables described in stand_in_core.py. Its proxy
refuses every address that is not on this computer. One that talks to its caption renderers over
standard input and output starts the program in PURIPULY_STAND_IN_RENDERER instead of them, see
stand_in_renderer.py.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import difflib
import json
import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import psutil
from client import CoreClient, LaunchedCore, ProtocolFailure
from PIL import Image
from stand_in_cloud import Cloud
from stand_in_services import LIMIT_SECONDS, Condition, Services, Sound

ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ROOT / "protocol/recordings"
REVISED = ("settings.apply", "languages.swap", "prompt.reset")
SLOT_REVISED = ("presets.apply", "presets.save", "presets.clear", "presets.rename")
QUIET_SECONDS = 1.2
SEEN_SECONDS = 0.15
SPEECH = 0.5
ARRIVED_SECONDS = 0.3
FEW_CHANGES = 3
KILLED_SECONDS = 5.0
ABANDONED_SECONDS = 5.0
ABANDONED_ON_PORT_SECONDS = 45.0
NOT_SHOWN = ("send_port", "receive_port", "diagnostic_id", "revision")
IDENTIFIER = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}|\b[0-9a-f]{32}\b")
NOT_COMPARED = ("app", "live", "alerts")
DEVICES = "audio."
CHOICE = (".applies", ".available", ".selectable", ".reason")
SETTINGS = RECORDINGS / "profile/settings.json"
MODELS = Path(os.environ.get("LOCALAPPDATA", ""), "puripuly-heart/models")
SPEECH_WORKERS = ("PuriPulyHeartASRWorker.exe", "PuriPulyHeartKanariaASRWorker.exe")
COPIED_BYTES = 1_000_000
KEPT_BYTES = 20_000_000
WORKING_SECONDS = 0.04
RESTING_SECONDS = 1.0
PARAMETERS = "/avatar/parameters/"
MUTE_ADDRESS = f"{PARAMETERS}MuteSelf"
AVATAR_ADDRESS = "/avatar/change"
SWITCHES = ("talk", "listen", "translation", "captions")
GAME = (str(Path(os.environ.get("SYSTEMROOT", "")) / "System32/PING.EXE"), "-t", "127.0.0.1")
PHOTO_SIZE = (1280, 720)
PHOTO_FIELDS = (
    "photo",
    "phase",
    "offer_open",
    "visible",
    "target_language",
    "blocks",
    "excluded_blocks",
    "failure_code",
)
PHOTO_PROCESS = [sys.executable, str(Path(__file__).with_name("stand_in_photo.py"))]
VOICE_INPUT = [
    sys._base_executable,
    "-S",
    str(Path(__file__).with_name("stand_in_voice_input.py")),
]
RENDERER = [
    sys._base_executable,
    "-I",
    "-S",
    str(Path(__file__).resolve().with_name("stand_in_renderer.py")),
]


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


def osc_packet(address: str, value: bool | int | str) -> bytes:
    def padded(text: str) -> bytes:
        return text.encode() + b"\0" * (4 - len(text) % 4)

    if isinstance(value, bool):
        return padded(address) + padded(",T" if value else ",F")
    if isinstance(value, int):
        return padded(address) + padded(",i") + struct.pack(">i", value)
    return padded(address) + padded(",s") + padded(value)


class Outputs:
    """Everything a core sends besides protocol messages."""

    def __init__(self, scenes: Path) -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.setblocking(False)
        self.port: int = self._socket.getsockname()[1]
        self._scenes = scenes
        self.packets: list[tuple[str, list[Any]]] = []
        self._avatars: list[int] = []
        self.count = 0

    def poll(self) -> int:
        with contextlib.suppress(BlockingIOError):
            while True:
                self.packets.append(osc_message(self._socket.recv(65535)))
        written = self._scenes.stat().st_size if self._scenes.is_file() else 0
        self.count = len(self.packets) + written
        return self.count

    def osc(self) -> dict[str, list[Any]]:
        messages: dict[str, list[Any]] = {}
        repeated: set[str] = set()
        for number, (address, values) in enumerate(self.packets):
            if number in self._avatars:
                repeated.clear()
            value = values[0] if len(values) == 1 else values
            sent = messages.setdefault(address, [])
            if address not in repeated or sent[-1] != value:
                sent.append(value)
                repeated.add(address)
        return dict(sorted(messages.items()))

    def avatar(self) -> None:
        """A new avatar knows nothing yet, so whatever it is told counts again."""
        self.poll()
        self._avatars.append(len(self.packets))

    def told(self, address: str) -> Any:
        self.poll()
        known = [values for sent_to, values in self.packets if sent_to == address]
        return known[-1][0] if known else None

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

    def shown(self, text: str) -> bool:
        lines = (line for scene in self.scenes() for block in scene for line in block["lines"])
        return any(text in line["text"] for line in lines)

    def tell(self, port: int, message: bytes) -> None:
        self._socket.sendto(message, ("127.0.0.1", port))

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


def pieces(value: Any, path: str) -> Iterator[tuple[str, Any]]:
    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        for name in ("id", "slot", "number", "value"):
            if all(name in item for item in value):
                for item in value:
                    rest = {key: part for key, part in item.items() if key != name}
                    yield from pieces(rest, f"{path}.{item[name]}")
                return
    if not isinstance(value, dict) or not value or value.keys() == {"id", "values"}:
        yield path, value
        return
    for name, part in value.items():
        if name not in NOT_SHOWN:
            yield from pieces(part, f"{path}.{name}" if path else name)


class Window:
    """What the user of a window was shown, however many states the core sent for it."""

    def __init__(self) -> None:
        self._first: dict[str, Any] | None = None
        self._last: dict[str, Any] = {}
        self._cores = 0
        self._live: dict[tuple[str, int, str | None], dict[str, Any]] = {}
        self._since: dict[tuple[str, int, str | None], float] = {}
        self._commands: list[str] = []
        self._alerts: dict[tuple[int, str], dict[str, Any]] = {}

    def meet_core(self) -> None:
        self._cores += 1

    def show(self, sections: Mapping[str, Any]) -> None:
        self._last = dict(sections)
        if self._first is None:
            self._first = self._last
        for alert in sections["alerts"]:
            self._alerts[self._cores, alert["id"]] = {
                "message": alert["message"],
                "tone": alert["tone"],
            }
        live, now = sections["live"], time.monotonic()
        for whose in ("self", "peer"):
            if (turn := live[whose]) is None:
                continue
            key = whose, self._cores, turn["id"]
            seen = self._live.setdefault(key, {"states": []})
            states = seen["states"]
            if states[-1:] != [turn["status"]]:
                if states and now - self._since[key] < SEEN_SECONDS:
                    states.pop()
                states.append(turn["status"])
                self._since[key] = now
            seen.update(source=turn["source"], translations=turn["translations"])
        command = live["voice_command"]
        if command is not None and self._commands[-1:] != [command["text"]]:
            self._commands.append(command["text"])

    @staticmethod
    def _pieces(sections: Mapping[str, Any]) -> dict[str, Any]:
        fields = sections["choices"]["fields"]
        usable = {name: rule for name, rule in fields.items() if not name.startswith(DEVICES)}
        compared = {name: part for name, part in sections.items() if name not in NOT_COMPARED}
        shown = pieces({**compared, "choices": usable}, "")
        return {
            path: part
            for path, part in shown
            if not path.startswith("choices.") or path.endswith(CHOICE)
        }

    def outcome(self, *, whole: bool = False) -> dict[str, Any]:
        before = {} if whole else self._pieces(self._first)
        after = self._pieces(self._last)
        if whole:
            after = {path: part for path, part in after.items() if not path.startswith("choices.")}
        return {
            "live": {
                name: turns
                for name in ("self", "peer")
                if (turns := [turn for (whose, *_), turn in self._live.items() if whose == name])
            },
            "latest": self._last["live"]["latest"],
            **({"voice_commands": self._commands} if self._commands else {}),
            "alerts": list(self._alerts.values()),
            "state" if whole else "changed": {
                path: after.get(path)
                for path in sorted(before.keys() | after.keys())
                if path not in before or before[path] != after.get(path)
            },
        }


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def isolated_environment(profile: Path) -> dict[str, str]:
    for name in ("AppData/Roaming", "AppData/Local"):
        (profile / name).mkdir(parents=True)
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().endswith(("_API_KEY", "_PROXY"))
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


@asynccontextmanager
async def no_internet() -> AsyncIterator[dict[str, str]]:
    """The proxy of every core under test: it refuses whatever is not on this computer."""

    async def refuse(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError, asyncio.IncompleteReadError):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\n\r\n")
            await writer.drain()
        writer.close()

    server = await asyncio.start_server(refuse, "127.0.0.1", 0)
    proxy = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    try:
        yield {"HTTP_PROXY": proxy, "HTTPS_PROXY": proxy, "NO_PROXY": "127.0.0.1,localhost"}
    finally:
        server.close()


async def until(condition: Callable[[], bool], what: str) -> None:
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            while not condition():
                await asyncio.sleep(0.02)
    except TimeoutError:
        raise TimeoutError(f"the core never reached: {what}") from None


def processes(pid: int) -> list[psutil.Process]:
    first = psutil.Process(pid)
    return [first, *first.children(recursive=True)]


def speech_workers(pid: int) -> list[psutil.Process]:
    return [process for process in processes(pid)[1:] if process.name() in SPEECH_WORKERS]


def worked(process: psutil.Process) -> float:
    times = process.cpu_times()
    return times.user + times.system


def lend_model(name: str, profile: Path) -> None:
    models = profile / "AppData/Local/puripuly-heart/models" / name
    models.mkdir(parents=True)
    for file in (MODELS / name).iterdir():
        lend = shutil.copyfile if file.stat().st_size < COPIED_BYTES else os.link
        lend(file, models / file.name)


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
        self._directory = directory
        self._happened: list[dict[str, Any]] = []
        self._window = Window()
        self._outputs = Outputs(directory / "scenes.jsonl")
        self._receive_port = free_port()
        self._config = directory / "settings.json"
        self._environment = isolated_environment(directory / "profile")
        self._environment["PURIPULY_STAND_IN_SCENES"] = str(directory / "scenes.jsonl")
        self._environment["PURIPULY_STAND_IN_RENDERER"] = json.dumps(RENDERER)
        self._environment["SONIOX_API_KEY"] = "stand-in"
        sounds = []
        for device, channel in (("microphone", "self"), ("loopback", "peer")):
            played = recording.get(device, "")
            if isinstance(played, list):
                sounds.append(Sound(channel, played))
                sounds[-1].save(directory / f"{device}.wav")
                played = directory / f"{device}.wav"
            name = f"PURIPULY_STAND_IN_{device.upper()}"
            self._environment[name] = str(ROOT / played) if played else ""
            self._environment[f"{name}_SCRIPT"] = recording.get(f"{device}_script", "")
        if model := recording.get("needs"):
            lend_model(model, directory / "profile")
        self._services = Services(
            recording.get("heard", {}),
            recording.get("translations", {}),
            sounds,
            self._met,
            recording.get("recognition_opens_after", 0.0),
        )
        self._photos = directory / "profile/Pictures/VRChat"
        self._photo_log = directory / "photo-shown.jsonl"
        self._photo_acts = directory / "photo-acts.txt"
        self._environment["PURIPULY_STAND_IN_PHOTO_SHOWN"] = str(self._photo_log)
        self._environment["PURIPULY_STAND_IN_PHOTO_ACTS"] = str(self._photo_acts)
        if "photos" in recording:
            self._photos.mkdir(parents=True)
            self._environment["PURIPULY_STAND_IN_PHOTO"] = json.dumps(PHOTO_PROCESS)
        self._hand_log = directory / "hand-shown.jsonl"
        self._gestures = directory / "gestures.txt"
        self._environment["PURIPULY_STAND_IN_VOICE_INPUT"] = json.dumps(VOICE_INPUT)
        self._environment["PURIPULY_STAND_IN_VOICE_INPUT_SHOWN"] = str(self._hand_log)
        self._environment["PURIPULY_STAND_IN_VOICE_INPUT_ACTS"] = str(self._gestures)
        self._game = directory / f"stand-in-game-{os.urandom(4).hex()}.exe"
        self._game_log: Path | None = None
        self._played: subprocess.Popen[bytes] | None = None
        self._game_logs = directory / "profile/AppData/LocalLow/VRChat/VRChat"
        self._environment["PURIPULY_STAND_IN_GAME"] = self._game.name
        self._cloud: Cloud | None = None
        if "puri" in recording or "photos" in recording:
            answers = recording.get("puri", []), recording.get("photos", [])
            self._cloud = Cloud(*answers, self._services.wait)
        self._core = core
        self._command = [*core, "--config", str(self._config), "run-headless", "--attended"]
        self._launched: LaunchedCore | None = None
        self._clients: dict[str, CoreClient] = {}
        self._remembered: dict[str, dict[str, int]] = {}
        self._results: list[dict[str, Any] | asyncio.Task[dict[str, Any]]] = []

    def _write_settings(self) -> None:
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
        settings["intent"]["osc"].update(
            connection_mode="manual",
            port=self._outputs.port,
            send_port=self._outputs.port,
            receive_port=self._receive_port,
        )
        settings["intent"]["stt"]["soniox"]["endpoint"] = self._services.soniox
        if self._cloud is not None:
            settings["intent"]["translation"]["openrouter_broker_base_url"] = self._cloud.broker
            self._environment["PURIPULY_AGENT_BROKER_URL"] = self._cloud.broker
            self._environment["PURIPULY_AGENT_RELAY_URL"] = self._cloud.relay
        self._config.write_text(json.dumps(settings), encoding="utf-8")

    @property
    def _app(self) -> CoreClient:
        return next(iter(self._clients.values()))

    async def run(self) -> dict[str, Any]:
        try:
            cloud = self._cloud or contextlib.nullcontext()
            async with no_internet() as proxy, self._services, cloud:
                self._environment.update(proxy)
                self._write_settings()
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
        finally:
            self._outputs.close()

    async def _start(self) -> None:
        launched = LaunchedCore(self._command, env=self._environment)
        self._launched = await launched.__aenter__()
        self._window.meet_core()
        for name in self._recording.get("clients", ["replay"]):
            client = CoreClient(
                self._launched.report,
                name=name,
                attend=not self._clients,
                feeds=(
                    "conversation",
                    *(["chat"] if "puri" in self._recording else []),
                    *(f"levels.{channel}" for channel in self._recording.get("levels", [])),
                ),
                check=partial(self._note, name),
                shown=None if self._clients else self._window.show,
            )
            await client.connect()
            self._clients[name] = client

    def _note(self, who: str, what: Mapping[str, Any]) -> None:
        self._happened.append({"at": datetime.now().isoformat(), "who": who, "what": what})

    def keep(self, name: str) -> Path:
        """What explains a difference: the logs, and what the player did and received, and when."""

        def left_out(directory: str, names: list[str]) -> list[str]:
            large = [one for one in names if (Path(directory) / one).stat().st_size > KEPT_BYTES]
            return ["models", self._game.name, *large]

        kept = Path(tempfile.mkdtemp(prefix=f"differs-{name}-"))
        shutil.copytree(self._directory, kept, dirs_exist_ok=True, ignore=left_out)
        with (kept / "happened.jsonl").open("w", encoding="utf-8") as happened:
            happened.writelines(
                json.dumps(one, ensure_ascii=False) + "\n" for one in self._happened
            )
        return kept

    async def _stop(self) -> None:
        for client in reversed(self._clients.values()):
            await client.close()
        self._clients = {}
        if self._launched is not None:
            await self._launched.__aexit__()
            self._launched = None
        if self._played is not None:
            self._played.kill()
            await asyncio.to_thread(self._played.wait)

    async def _step(self, step: Mapping[str, Any]) -> None:
        self._note("player", step)
        if "command" in step:
            task = asyncio.create_task(self._run_command(step))
            self._results.append(task)
            await (task if step.get("wait", True) else asyncio.sleep(0))
        elif "cli" in step:
            self._results.append(await asyncio.to_thread(self._command_line, step["cli"]))
            await self._quiet(ARRIVED_SECONDS)
        elif "remember" in step:
            self._remembered[step["remember"]] = {
                name: client.revision for name, client in self._clients.items()
            }
        elif "quiet" in step:
            await self._quiet(step["quiet"])
        elif step.keys() == {"wait"}:
            await asyncio.sleep(step["wait"])
        elif "photo" in step and isinstance(step["photo"], str):
            Image.new("RGB", PHOTO_SIZE, "white").save(self._photos / step["photo"])
        elif "user" in step:
            asked = len(self._cloud.photographed)
            with self._photo_acts.open("a", encoding="utf-8") as acts:
                acts.write(step["user"] + "\n")
            self._results.append({"user": step["user"], "photo_requests_before": asked})
        elif "gesture" in step:
            with self._gestures.open("a", encoding="utf-8") as gestures:
                gestures.write(step["gesture"] + "\n")
        elif "game_log" in step:
            self._write_game_log(step["game_log"])
        elif "muted" in step:
            self._tell(MUTE_ADDRESS, step["muted"])
        elif "avatar" in step:
            self._outputs.avatar()
            self._tell(AVATAR_ADDRESS, step["avatar"])
        elif "vrchat" in step:
            await self._turn_dials(step["vrchat"])
        elif step.get("look") == "cards":
            self._results.append({"cards": [nameless(card) for card in self._cards()]})
        elif step.get("look") == "voice":
            result = self._app.sections["voice_control"]["result"]
            self._results.append({"voice": result and nameless(result)})
        elif "look" in step:
            switch = self._app.sections["dashboard"][step["look"]]
            self._results.append({"switch": step["look"], "shows": shown_switch(switch)})
        elif step.get("kill") == "speech worker":
            await self._kill_worker()
        elif step.get("kill") == "core":
            await self._kill_core()
        else:
            await until(lambda: self._met(step), json.dumps(step, ensure_ascii=False))

    def _command_line(self, words: list[str]) -> dict[str, Any]:
        asked = [*self._core, "cli", "--config", str(self._config), *words]
        answer = subprocess.run(
            asked, env=self._environment, capture_output=True, encoding="utf-8", timeout=60
        )
        status = json.loads(answer.stdout)["status"]
        return {"cli": " ".join(words), "status": status, "exit": answer.returncode}

    def _write_game_log(self, lines: list[str]) -> None:
        if self._game_log is None:
            shutil.copy(GAME[0], self._game)
            self._played = subprocess.Popen(
                [str(self._game), *GAME[1:]],
                stdout=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self._game_logs.mkdir(parents=True, exist_ok=True)
            started = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(time.time() + 1))
            self._game_log = self._game_logs / f"output_log_{started}.txt"
        now = time.strftime("%Y.%m.%d %H:%M:%S")
        with self._game_log.open("a", encoding="utf-8", newline="\n") as log:
            log.writelines(f"{now} Debug      -  [Behaviour] {line}\n\n" for line in lines)

    def _tell(self, address: str, value: bool | int | str) -> None:
        self._outputs.tell(self._receive_port, osc_packet(address, value))

    async def _turn_dials(self, values: Mapping[str, Any]) -> None:
        before = self._app.revision
        for name, value in values.items():
            for one in value if isinstance(value, list) else [value]:
                self._tell(PARAMETERS + name, one)
        for name, value in values.items():
            if isinstance(value, list):
                await self._quiet(QUIET_SECONDS)
                saved = self._app.revision - before
                self._results.append({"quick_changes": name, "reduced": saved <= FEW_CHANGES})

    def _met(self, condition: Condition) -> bool:
        return all(self._holds(name, wanted, condition) for name, wanted in condition.items())

    def _holds(self, name: str, wanted: Any, condition: Condition) -> bool:
        match name:
            case "asked":
                return len(self._services.asked) >= wanted
            case "heard":
                return self._services.finished >= wanted
            case "conversation":
                return self._settled_entries() >= wanted
            case "shown":
                return self._outputs.shown(wanted)
            case "hearing":
                words = [word for hearing in self._services.hearings for word in hearing.words()]
                text = condition.get("word")
                return any(word.sentence == wanted and text in (None, word.text) for word in words)
            case "word":
                return True
            case "setting":
                kept = self._app.sections["settings"]["values"]
                return all(kept[setting] == value for setting, value in wanted.items())
            case "photo":
                seen = self._photo_states()
                return bool(seen) and wanted.items() <= seen[-1].items()
            case "photo_requests":
                return len(self._cloud.photographed) >= wanted
            case "taps":
                return self._taps() >= wanted
            case "card":
                return any(card["kind"] == wanted for card in self._cards())
            case "replies":
                kinds = [item["kind"] for item in self._app.items("chat_messages")]
                return kinds.count("assistant") >= wanted
            case "told":
                return all(
                    self._outputs.told(PARAMETERS + parameter) == value
                    for parameter, value in wanted.items()
                )
            case "talk" | "listen" | "translation" | "captions":
                return self._app.sections["dashboard"][name]["state"] == wanted
            case "voice":
                control = self._app.sections["voice_control"]
                return wanted.items() <= control.items()
            case "voice_result":
                return (self._app.sections["voice_control"]["result"] is not None) == wanted
        raise ValueError(f"unknown condition {name}")

    async def _run_command(self, step: Mapping[str, Any]) -> dict[str, Any]:
        sender = step.get("client")
        client = self._clients[sender] if sender else self._app
        name = step["command"]
        arguments = json.loads(
            json.dumps(step.get("arguments", {}))
            .replace("$services", self._services.url)
            .replace("$recognition", self._services.recognition)
            .replace("$photos", self._cloud.own_server if self._cloud else "")
        )
        if arguments.get("card") == "$card":
            arguments["card"] = self._cards()[0]["id"]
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

    def _cards(self) -> list[dict[str, Any]]:
        return self._app.sections["chat"]["cards"]

    def _taps(self) -> int:
        return sum("haptic" in shown for shown in written(self._photo_log))

    def _photo_states(self) -> list[dict[str, Any]]:
        states = [shown["photo"] for shown in written(self._photo_log) if shown.get("photo")]
        return [{**state, "photo": Path(state["path"]).name} for state in states]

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

    async def _kill_worker(self) -> None:
        pid = self._launched.process.pid
        await until(lambda: bool(speech_workers(pid)), "a speech worker")
        [worker] = speech_workers(pid)
        loaded = worked(worker)
        rest_since = time.monotonic()
        while time.monotonic() - rest_since < RESTING_SECONDS:
            await asyncio.sleep(0.05)
            if worked(worker) - loaded >= WORKING_SECONDS:
                loaded, rest_since = worked(worker), time.monotonic()
        await until(lambda: worked(worker) - loaded >= WORKING_SECONDS, "work for that worker")
        worker.suspend()
        worker.kill()
        self._results.append({"killed": "speech worker"})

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
            "window": self._named(
                self._window.outcome(whole=self._recording.get("whole_state", False))
                | ({"levels": self._levels()} if "levels" in self._recording else {})
            ),
            "osc": self._outputs.osc(),
            "scenes": self._outputs.scenes(),
            "dashboard": {name: shown_switch(app.sections["dashboard"][name]) for name in SWITCHES},
            **({"heard": heard} if (heard := self._services.summary()) else {}),
            **({"chat": self._chat()} if "puri" in self._recording else {}),
            **({"photos": self._photo_outcome()} if "photos" in self._recording else {}),
            **({"hand": hand} if (hand := self._hand()) else {}),
        }

    def _hand(self) -> list[str | list[str]]:
        return [shown.get("cue") or shown["lines"] for shown in written(self._hand_log)]

    def _named(self, shown: dict[str, Any]) -> dict[str, Any]:
        text = json.dumps(shown, ensure_ascii=False, sort_keys=True)
        places = {self._services.url: "$services", self._services.recognition: "$recognition"}
        if self._cloud is not None:
            places |= {self._cloud.own_server: "$photos", self._cloud.broker: "$broker"}
        places[json.dumps(str(self._directory))[1:-1]] = "$profile"
        for place, name in places.items():
            text = text.replace(place, name)
        return json.loads(IDENTIFIER.sub("$id", text))

    def _levels(self) -> dict[str, Any]:
        shown = {}
        for channel in self._recording["levels"]:
            samples = [sample[channel] for sample in self._app.levels if channel in sample]
            shown[channel] = {
                "speech": any(sample["probability"] >= SPEECH for sample in samples),
                "failures": sorted({one["id"] for sample in samples if (one := sample["failure"])}),
            }
        return shown

    def _photo_outcome(self) -> dict[str, Any]:
        last = {state["photo"]: state for state in self._photo_states()}
        return {
            "shown": [{name: state.get(name) for name in PHOTO_FIELDS} for state in last.values()],
            "taps": self._taps(),
            "asked": self._cloud.told_photos(),
        }

    def _chat(self) -> dict[str, Any]:
        chat = self._app.sections["chat"]
        return {
            "messages": [nameless(item) for item in self._app.items("chat_messages")],
            "busy": chat["busy"],
            "cards": [nameless(card) for card in chat["cards"]],
            "sorted": self._cloud.sorted,
            "asked": self._cloud.told(),
        }


def written(log: Path) -> list[dict[str, Any]]:
    try:
        text = log.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]


def nameless(item: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in item.items() if name != "id" and value}


def shown_switch(switch: Mapping[str, Any]) -> str:
    return " ".join(filter(None, (switch["state"], switch["code"])))


def outcome(answer: Mapping[str, Any]) -> dict[str, Any]:
    if answer["type"] == "refused":
        return {"refused": answer["error"]["code"]}
    operation = answer["operation"]
    return {
        "status": operation["status"],
        **({"message": operation["message"]["id"]} if operation["message"] else {}),
    }


def pretty(value: object, *, sort_keys: bool = False) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=sort_keys) + "\n"


def own_differences(recording: Mapping[str, Any], core: list[str]) -> dict[str, Any]:
    name = "python" if Path(core[0]).stem.startswith("python") else "rust"
    differs = recording.get("differs", {})
    return differs if differs.get("core") == name else {}


def difference(expected: object, actual: object) -> None:
    sys.stdout.writelines(
        difflib.unified_diff(
            pretty(expected, sort_keys=True).splitlines(keepends=True),
            pretty(actual, sort_keys=True).splitlines(keepends=True),
            "reference",
            "this core",
        )
    )


async def replay(path: Path, core: list[str], *, record: bool) -> bool:
    recording = json.loads(path.read_text(encoding="utf-8"))
    if (model := recording.get("needs")) and not (MODELS / model).is_dir():
        print(f"skipped  {path.stem}: the speech model {model} is not installed")
        return True
    differs = own_differences(recording, core)
    with tempfile.TemporaryDirectory(prefix="replay-", ignore_cleanup_errors=True) as directory:
        play = Play({**recording, **differs.get("plays", {})}, core, Path(directory))
        try:
            actual = await play.run()
        except Exception as exc:
            print(f"differs  {path.stem}: {type(exc).__name__}: {exc}")
            print(f"kept     {path.stem}: {play.keep(path.stem)}")
            return False
        own = differs.get("expected", {})
        if record:
            shared = {part: recording["expected"][part] for part in own}
            own.update({part: actual[part] for part in own})
            recording["expected"] = {**actual, **shared}
            path.write_text(pretty(recording), encoding="utf-8", newline="\n")
            print(f"recorded {path.stem}")
            return True
        expected = {**recording["expected"], **own}
        if "window" not in expected:
            del actual["window"]
        if actual == expected:
            print(f"same     {path.stem}")
            return True
        print(f"differs  {path.stem}")
        print(f"kept     {path.stem}: {play.keep(path.stem)}")
    difference(expected, actual)
    return False


async def replay_all(names: list[str], core: list[str], *, record: bool, jobs: int) -> bool:
    paths = [RECORDINGS / f"{name}.json" for name in names] or sorted(RECORDINGS.glob("*.json"))
    turn = asyncio.Semaphore(jobs)

    async def in_turn(path: Path) -> bool:
        async with turn:
            return await replay(path, core, record=record)

    return all(await asyncio.gather(*map(in_turn, paths)))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*")
    parser.add_argument("--core", help="command that starts the core under test")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--jobs", type=int, default=4, help="how many play at once")
    args = parser.parse_args()
    core = (
        [part.strip('"') for part in shlex.split(args.core, posix=os.name != "nt")]
        if args.core
        else [sys.executable, str(Path(__file__).with_name("stand_in_core.py"))]
    )
    return 0 if asyncio.run(replay_all(args.names, core, record=args.record, jobs=args.jobs)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
