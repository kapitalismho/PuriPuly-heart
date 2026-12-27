"""Watch the running app during the owner's checks and say afterwards what happened.

python -m scripts.owner_checks.record                 record until Ctrl+C, ask, write the report
python -m scripts.owner_checks.record --report FOLDER ask and write the report of an earlier record

It starts nothing in the app and changes nothing. It follows the app as a second client, reads new
lines of its log and looks at its processes. Nothing is printed between start and stop.

A record holds times, states, counts, codes and setting names. What was said, names of people and
devices, addresses and keys are dropped where they arrive: only named fields that hold codes are kept, and
of those anything that does not have the shape of a code becomes "unlisted". The folder is outside
the app's own, and nothing is sent anywhere.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import json
import msvcrt
import os
import re
import sys
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import psutil

from scripts.owner_checks import judge
from scripts.protocol.client import SCHEMA, Streams, open_pipe, pipe_name

HOME = Path(os.environ.get("LOCALAPPDATA", ""))
SETTINGS = HOME / "puripuly-heart/settings.json"
RECORDS = HOME / "puripuly-heart-checks"
LOG = "puripuly_heart.log"
OLDER_LOG = "puripuly_heart.backup.log"
WINDOW = "puripulyheart.exe"
PROGRAMS = {"vrchat.exe": "vrchat", "vrserver.exe": "steamvr"}

RETRY_SECONDS = 0.5
LOG_SECONDS = 1.0
LOOK_SECONDS = 10.0
MEMORY_SECONDS = 60.0
BEAT_SECONDS = 5.0
STALLED_SECONDS = 20.0
MARK_SECONDS = 60.0
CHECK_SECONDS = 30.0
ANSWER_SECONDS = 30.0
UNNOTICED_SECONDS = 2.0
FIRST_LOG_BYTES = 4 * 1024 * 1024

TOPICS = ["caption_shown", "osc_sent", "gap"]
SWITCHES = ("talk", "listen", "translation", "captions")
COMMANDS = {"accounts.sign_in", "accounts.sign_out", "chat.confirm"}
ENDED = {"applied", "noop", "degraded", "failed", "persistence_failed", "rejected"} | {
    "cancelled",
    "interrupted",
    "action_required",
}

WORD = re.compile(r"[A-Za-z0-9_.:()\-]{1,80}")
LIST = re.compile(r"[A-Za-z0-9_.:(),{}\"\-]{1,400}")
IDENTIFIER = re.compile(r"[0-9a-f]{8}-?([0-9a-f]{4}-?){3}[0-9a-f]{12}")
LINE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) \[(\w+)\] pid=(\d+) [\w.:]+: (.*)")
CONTROL = re.compile(r"\[Control\] ([a-z_.]+) ([a-z_]+)(?: ([\w.]+))?(?: (by|service)=(\w+))?$")
HAND = re.compile(r"\[VoiceInput\] Controller (?:input )?(started|ended|lost)(?: reason=(\S+))?$")
PHOTO = re.compile(r"\[Photo\] (\w+) photo_id=(\S+) attempt_id=(\d+)(.*)")
FAILED = re.compile(r"([a-z_]+(?:\.[a-z_]+)*): ([a-z0-9_.]+) \[[0-9a-f]{32}\]")
RETURN = re.compile(r"\[SignIn\] return refused service=(\w+) reason=(\w+)$")
TAG = re.compile(r"\[([A-Za-z ]{1,24})\]")
HEARD = "[VoiceCommand] heard="
FAILURE = "[Failure] "
VOICE_FACTS = ("result", "reason", "decided_by", "goals", "omitted", "speak_ms") + (
    "recognize_ms",
    "decide_ms",
    "execute_ms",
)
PHOTO_STAGES = {"connection", "accepted", "result", "first_display", "request_failed", "failed"}
FAILURE_FACTS = ("component", "operation", "code", "category", "severity", "disposition")


def word(value: object, shape: re.Pattern[str] = WORD) -> str | None:
    if value is None:
        return None
    text = str(value)
    listed = shape.fullmatch(text) and not IDENTIFIER.search(text)
    return text if listed else "unlisted"


def name_problem(where: str, problem: Exception) -> str:
    """The kind of a problem and its line here; what it says could quote a conversation."""
    trace, line = problem.__traceback__, 0
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == __file__:
            line = trace.tb_lineno
        trace = trace.tb_next
    return f"{where}.{type(problem).__name__}.{line}"


class Record:
    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._file = (folder / judge.RECORD).open("a", encoding="utf-8", newline="\n")
        self.began = time.time()

    def write(self, kind: str, at: float | None = None, **facts: Any) -> None:
        known = {name: value for name, value in facts.items() if value is not None}
        line = {"at": round(time.time() if at is None else at, 3), "kind": kind, **known}
        self._file.write(json.dumps(line) + "\n")
        self._file.flush()

    def blind(self, since: float, why: str, until: float | None = None) -> None:
        self.write("blind", since=round(since, 3), until=round(until or time.time(), 3), why=why)

    def close(self) -> None:
        self._file.close()


class Shown:
    """Turns what every client is shown into facts, and keeps none of the text."""

    def __init__(self, record: Record) -> None:
        self._record = record
        self._last: dict[str, Any] = {}
        self._settings: dict[str, Any] = {}
        self._lines: dict[str, dict[str, Any]] = {}
        self._count = 0
        self._operations: set[str] = set()
        self._direct: set[tuple[Any, Any]] = set()
        self._target: str | None = None

    def another_core(self) -> None:
        self._lines, self._operations, self._direct = {}, set(), set()

    def _moved(self, name: str, /, **facts: Any) -> None:
        if self._last.get(name) != facts:
            self._last[name] = facts
            self._record.write(name.partition(" ")[0], **facts)

    def update(self, state: Mapping[str, Any], *, before_us: bool) -> None:
        sections = state["sections"]
        for name in SWITCHES:
            if switch := sections.get("dashboard", {}).get(name):
                facts = {"on": switch["on"], "state": switch["state"], "code": word(switch["code"])}
                self._moved(f"switch {name}", name=name, **facts)
                if (device := switch.get("device")) and device["way"]:
                    way = word(device["way"])
                    self._moved("microphone", way=way, stands_in=device["fallback"])
        if captions := sections.get("captions"):
            self._target = word(captions["effective_target"])
            self._moved(
                "captions",
                target=self._target,
                wanted=word(captions["target"]),
                lifecycle=word(captions["lifecycle"]),
                failure=word(captions["failure_code"]),
            )
        if accounts := sections.get("accounts"):
            signing = accounts["sign_in"] or {}
            provider, phase = word(signing.get("provider")), word(signing.get("phase"))
            self._moved("signing_in", service=provider, phase=phase)
            self._moved("trial", state=word(accounts["managed"]["trial"]))
        if voice := sections.get("voice_control"):
            facts = {name: voice[name] for name in ("enabled", "available", "ready")}
            self._moved("voice_control", **facts)
        if link := sections.get("direct_link"):
            people = link["people"]
            waits = {"direct_link.preparing"}
            ready = [
                person["link"] == "direct"
                or person["link"] == "linked"
                and link["message"] is None
                and (person["note"] or {}).get("id") not in waits
                for person in people
            ]
            self._moved(
                "direct_link",
                active=link["active"],
                mode=word(link["mode"]),
                route=word(link["receive_route"]),
                people=len(people),
                linked=sum(ready),
            )
        if settings := sections.get("settings"):
            values = settings["values"]
            changed = [name for name in values if self._settings.get(name) != values[name]]
            if self._settings and changed:
                self._record.write("settings", names=sorted(changed))
            self._settings = values
            service = word(values.get("translation.connection"))
            self._moved("translator", service=service)
        for speech in sections.get("live", {}).get("direct_link", []):
            known = (speech["number"], speech["turn"])
            if known not in self._direct:
                self._direct.add(known)
                if not before_us:
                    self._record.write("direct_line")
        collections = state["collections"]
        for operation in collections.get("operations", {}).get("put", []):
            self._operation(operation, before_us)
        conversation = collections.get("conversation", {})
        for entry in conversation.get("put", []):
            self._entry(entry, before_us)
        for identity in conversation.get("drop", []):
            if identity in self._lines:
                self._once(self._lines[identity], "withdrawn")

    def _operation(self, operation: Mapping[str, Any], before_us: bool) -> None:
        name, status, identity = (operation[key] for key in ("command", "status", "id"))
        if name not in COMMANDS or status not in ENDED or identity in self._operations:
            return
        self._operations.add(identity)
        if not before_us:
            self._record.write("asked", command=name, status=status, code=word(operation["code"]))

    def _line(self, identity: str, channel: str) -> dict[str, Any]:
        if identity not in self._lines:
            self._count += 1
            self._lines[identity] = {"number": self._count, "channel": channel}
        return self._lines[identity]

    def _once(self, line: dict[str, Any], kind: str, **facts: Any) -> None:
        if not line.get(kind):
            line[kind] = True
            if not line.get("before_us"):
                self._record.write(kind, line=line["number"], channel=line["channel"], **facts)

    def _entry(self, entry: Mapping[str, Any], before_us: bool) -> None:
        new = entry["id"] not in self._lines
        line = self._line(entry["id"], entry["channel"])
        if new and before_us:
            line["before_us"] = True
        origin = entry["origin"]["id"].removeprefix("source.") if entry["origin"] else None
        self._once(line, "line", origin=word(origin))
        if not entry["active"]:
            self._once(line, "said", words=any(part["text"].strip() for part in entry["source"]))
        if entry["translations"]:
            service = (self._last.get("translator") or {}).get("service")
            self._once(line, "translated", service=service)
        if entry["failed"]:
            service = (self._last.get("translator") or {}).get("service")
            self._once(line, "line_failed", service=service)

    def event(self, event: Mapping[str, Any], since: float) -> None:
        topic = event["topic"]
        if topic == "gap":
            return self._record.blind(since, "events_were_lost")
        turn = event.get("utterance_id")
        if turn is None:
            return
        *_, high, low = turn.split("-")
        channel = event["channel"]
        line = self._line(f"{channel}:{int(high, 16) << 48 | int(low, 16)}", channel)
        if topic == "osc_sent":
            self._once(line, "chatbox")
        else:
            self._once(line, "caption", target=self._target)


class App:
    """Follows the core over its pipe: what the windows are shown, and what it announces."""

    def __init__(self, record: Record, settings: Path, folder: Callable[[Path], None]) -> None:
        self._record = record
        self._settings = settings
        self._folder = folder
        self._shown = Shown(record)
        self._instance: str | None = None
        self._sequence = 0
        self._already_ran: bool | None = None
        self._version: int | None = None
        self._first_state = True
        self._lost: float | None = None
        self._checked = 0
        self._told: str | None = None
        self.core: int | None = None

    async def follow(self) -> None:
        name = await asyncio.to_thread(pipe_name, self._settings)
        present = False
        try:
            while True:
                asked = time.time()
                try:
                    answer = await self._ask_who(name)
                except FileNotFoundError:
                    if present:
                        self._record.write("app_gone", at=self._lost)
                    self._already_ran = bool(self._already_ran)
                    present, self._lost, self.core = False, None, None
                    await asyncio.sleep(RETRY_SECONDS)
                    continue
                except OSError, ValueError, TimeoutError:
                    answer = None
                if self._already_ran is None:
                    self._already_ran = True
                present = True
                if answer is None:
                    self._lost = self._lost or asked
                elif answer["phase"] == "serving":
                    self.core = answer["pid"]
                    try:
                        await self._stay(name, answer["instance_id"])
                    except OSError, TimeoutError:
                        pass
                    except Exception as exc:
                        self._trouble(exc)
                    self._lost = self._lost or time.time()
                await asyncio.sleep(RETRY_SECONDS)
        finally:
            self._tell_lost()

    def _tell_lost(self) -> None:
        if self._lost is not None and time.time() - self._lost > UNNOTICED_SECONDS:
            self._record.blind(self._lost, "not_connected_to_the_app")
        self._lost = None

    def _trouble(self, problem: Exception) -> None:
        what = name_problem("app", problem)
        if what != self._told:
            self._told = what
            self._record.write("recorder_trouble", what=what)

    async def _ask_who(self, name: str) -> dict[str, Any]:
        async with asyncio.timeout(ANSWER_SECONDS):
            reader, writer = await open_pipe(name)
            try:
                writer.write(b'{"type":"instance"}\n')
                await writer.drain()
                return json.loads(await reader.readline())
            finally:
                writer.close()

    async def _stay(self, name: str, instance: str) -> None:
        again = instance == self._instance
        ran_before = bool(self._already_ran and self._instance is None)
        if self._instance and not again and self._lost is not None:
            self._record.write("app_gone", at=self._lost)
            self._lost = None
        streams: list[Streams] = []
        try:
            async with asyncio.timeout(ANSWER_SECONDS):
                for _ in range(2):
                    streams.append(await open_pipe(name))
                window, events = streams
                version = await self._greet(window)
                if not again:
                    self._shown.another_core()
                    self._sequence = self._checked = 0
                await self._subscribe(events, instance, ran_before)
            self._instance = instance
            self._tell_lost()
            if ran_before:
                self._ran_before()
            self._record.write("app", version=version, again=again, ran_before=ran_before)
            self._first_state = True
            followers = [
                asyncio.ensure_future(self._read_window(window, ran_before)),
                asyncio.ensure_future(self._read_events(events)),
                asyncio.ensure_future(self._check(name)),
            ]
            try:
                await asyncio.wait(followers, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for follower in followers:
                    follower.cancel()
                ends = await asyncio.gather(*followers, return_exceptions=True)
            for end in ends:
                if isinstance(end, Exception) and not isinstance(end, OSError):
                    self._trouble(end)
        finally:
            for _, writer in streams:
                writer.close()

    def _ran_before(self) -> None:
        began = self._record.began
        with contextlib.suppress(psutil.Error):
            began = psutil.Process(self.core).create_time()
        self._record.blind(began, "the_app_ran_before_the_record", self._record.began)

    async def _check(self, name: str) -> None:
        """Asks for two things that are only read: that the core still answers, and what its log
        lost. The log cannot tell the second itself."""
        silent = False
        while True:
            asked = time.time()
            try:
                async with asyncio.timeout(ANSWER_SECONDS):
                    await self._query(name, "settings.current")
                    values = {"after": self._checked, "limit": 100}
                    history = await self._query(name, "diagnostics.history", **values)
            except TimeoutError:
                if not silent:
                    self._record.write("silent", at=asked)
                silent = True
                continue
            except OSError:
                await asyncio.sleep(RETRY_SECONDS)
                continue
            if silent:
                self._record.write("answers")
                silent = False
            if any(record["component"] == "runtime_logging" for record in history["records"]):
                self._record.blind(asked - CHECK_SECONDS, "the_log_lost_lines")
            self._checked = history["next_after"]
            if not history["truncated"]:
                await asyncio.sleep(CHECK_SECONDS)

    async def _query(self, name: str, query: str, **values: Any) -> dict[str, Any]:
        reader, writer = await open_pipe(name)
        try:
            arguments = {"name": query, "values": values}
            await self._send(
                writer, protocol=1, request_id="owner-checks", method="query", arguments=arguments
            )
            answer = json.loads(await reader.readline() or b"{}")
        finally:
            writer.close()
        if "result" not in answer:
            raise OSError("no result")
        return answer["result"]

    async def _greet(self, streams: Streams) -> str | None:
        reader, writer = streams
        protocol = json.loads(SCHEMA.read_text("utf-8"))["x-protocol"]
        await self._send(
            writer,
            type="hello",
            protocol=protocol,
            client={"name": "owner checks", "version": "1"},
            attend=False,
            feeds=["conversation"],
        )
        welcome = json.loads(await reader.readline())
        if welcome["type"] != "welcome":
            raise ValueError(welcome.get("code", "no_welcome"))
        return word(welcome["core_version"])

    async def _subscribe(self, streams: Streams, instance: str, ran_before: bool) -> None:
        reader, writer = streams
        arguments: dict[str, Any] = {"topics": TOPICS}
        if not ran_before:
            arguments |= {"after": self._sequence, "cursor_instance_id": instance}
        await self._send(
            writer, protocol=1, request_id="owner-checks", method="subscribe", arguments=arguments
        )
        answer = json.loads(await reader.readline())
        if "error" in answer:
            raise ValueError("subscription_refused")

    @staticmethod
    async def _send(writer: asyncio.StreamWriter, **message: Any) -> None:
        writer.write(json.dumps(message).encode() + b"\n")
        await writer.drain()

    async def _read_window(self, streams: Streams, ran_before: bool) -> None:
        reader, writer = streams
        while line := await reader.readline():
            message = json.loads(line)
            if message["type"] != "state":
                continue
            if message["previous"] is not None and message["previous"] != self._version:
                await self._send(writer, type="sync")
                continue
            self._version = message["version"]
            if app := message["sections"].get("app"):
                self._folder(Path(app["log_directory"]))
            self._shown.update(message, before_us=self._first_state and ran_before)
            self._first_state = False

    async def _read_events(self, streams: Streams) -> None:
        reader, _ = streams
        since = time.time()
        while line := await reader.readline():
            event = json.loads(line)["event"]
            self._shown.event(event, since)
            self._sequence = event["sequence"]
            since = time.time()


def open_shared(path: Path) -> IO[bytes]:
    """Opens a log so that the app can still rename and replace it."""
    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID] + [
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    read, share_all, existing = 0x80000000, 0x7, 3
    handle = create(str(path), read, share_all, None, existing, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY), "rb")


class LogFile:
    def __init__(self, record: Record) -> None:
        self._record = record
        self._folder: Path | None = None
        self._file: int | None = None
        self._at = 0
        self._rest = b""
        self._read_at = time.time()

    def found(self, folder: Path) -> None:
        self._folder = folder

    async def follow(self) -> None:
        while True:
            await asyncio.to_thread(self.read)
            await asyncio.sleep(LOG_SECONDS)

    def read(self) -> None:
        if self._folder is None:
            return
        try:
            file = open_shared(self._folder / LOG)
        except FileNotFoundError:
            return
        except OSError:
            if time.time() - self._read_at > STALLED_SECONDS:
                self._record.blind(self._read_at, "the_log_could_not_be_read")
                self._read_at = time.time()
            return
        with file:
            identity, size = os.fstat(file.fileno()).st_ino, os.fstat(file.fileno()).st_size
            if self._file is None:
                self._at = max(0, size - FIRST_LOG_BYTES)
            elif identity != self._file or size < self._at:
                self._finish_older()
                self._at, self._rest = 0, b""
            self._file = identity
            file.seek(self._at)
            new = file.read()
        self._at += len(new)
        self._read_at = time.time()
        self._take(new)

    def _finish_older(self) -> None:
        try:
            with open_shared(self._folder / OLDER_LOG) as older:
                if os.fstat(older.fileno()).st_ino == self._file:
                    older.seek(self._at)
                    return self._take(older.read())
        except OSError:
            pass
        self._record.blind(self._read_at, "log_lines_were_lost")

    def _take(self, new: bytes) -> None:
        *lines, self._rest = (self._rest + new).split(b"\n")
        for line in lines:
            if match := LINE.match(line.decode("utf-8", errors="replace").rstrip("\r")):
                at, level, _, text = match.groups()
                when = datetime.fromisoformat(at).timestamp()
                if when >= self._record.began:
                    for kind, facts in read_line(level, text):
                        self._record.write(kind, at=when, **facts)


def read_line(level: str, text: str) -> Iterator[tuple[str, dict[str, Any]]]:
    if text.startswith(("[Conversation]", "[Context]")):
        return
    if match := CONTROL.match(text):
        command, status, code, note, value = match.groups()
        facts = {note: word(value)} if note else {}
        yield "command", {"command": command, "status": status, "code": word(code), **facts}
    elif text.startswith(HEARD):
        try:
            _, end = json.JSONDecoder().raw_decode(text, len(HEARD))
        except ValueError:
            yield "voice_command", {"result": "unlisted"}
            return
        pairs = (part.partition("=") for part in text[end:].split())
        facts = {name: word(value, LIST) for name, _, value in pairs if name in VOICE_FACTS}
        yield "voice_command", facts
    elif match := HAND.match(text):
        yield "hand", {"state": match[1], "reason": word(match[2])}
    elif text == "[OSC Control] avatar changed":
        yield "avatar_changed", {}
    elif match := PHOTO.match(text):
        stage, photo, attempt, more = match.groups()
        pairs = dict(part.split("=", 1) for part in more.split() if "=" in part)
        if stage in PHOTO_STAGES:
            facts = {name: word(pairs.get(name)) for name in ("outcome", "failure_code")}
            yield "photo", {"stage": stage, "photo": photo[:8], "attempt": int(attempt), **facts}
    elif text.startswith(FAILURE):
        try:
            failure = json.loads(text[len(FAILURE) :])
        except ValueError:
            failure = {}
        yield "failure", {name: word(failure.get(name)) for name in FAILURE_FACTS}
    elif match := re.match(r"\[Lifecycle\] stop reason=(\w+)", text):
        yield "app_stopping", {"reason": word(match[1])}
    elif text.startswith("[Lifecycle] panicked"):
        yield "failure", {"component": "core", "code": "panicked", "severity": "error"}
    elif match := re.match(r"\[GPU ASR\] backend=(\w+)", text):
        yield "gpu", {"backend": word(match[1])}
    elif match := re.match(r"caption renderer ended: Code\(Some\((-?\d+)\)\)", text):
        yield "captions_ended", {"exit": int(match[1])}
    elif match := RETURN.match(text):
        yield "return_refused", {"service": word(match[1]), "reason": word(match[2])}
    elif match := FAILED.match(text):
        severity = level.lower()
        yield "failure", {"component": match[1], "code": word(match[2]), "severity": severity}
    elif level in ("WARNING", "ERROR"):
        tag = TAG.match(text)
        yield "warning", {"about": tag[1] if tag else "untagged", "level": level.lower()}


class Processes:
    def __init__(
        self, record: Record, core: Callable[[], int | None], programs: Mapping[str, str]
    ) -> None:
        self._record = record
        self._core = core
        self._programs = programs
        self._ran: dict[str, bool] = {}
        self._ours: dict[int, str] = {}
        self._labels: dict[int, str] = {}
        self._started: dict[str, int] = {}
        self._measured = 0.0

    async def follow(self) -> None:
        while True:
            await asyncio.to_thread(self.look)
            await asyncio.sleep(LOOK_SECONDS)

    def look(self) -> None:
        running: dict[int, tuple[str, int, psutil.Process]] = {}
        for process in psutil.process_iter():
            with contextlib.suppress(psutil.Error):
                running[process.pid] = (process.name().lower(), process.ppid(), process)
        names = {name for name, _, _ in running.values()}
        for name, program in self._programs.items():
            if self._ran.get(program, False) != (name in names):
                self._ran[program] = name in names
                self._record.write("program", name=program, runs=name in names)
        core = self._core()
        ours = self._family(running, core) if core in running else {}
        for pid, name in ours.items():
            if pid not in self._ours:
                self._record.write("process", name=name, runs=True)
                count = self._started[name] = self._started.get(name, 0) + 1
                self._labels[pid] = name if count == 1 else f"{name} ({count})"
        for pid, name in self._ours.items():
            if pid not in ours:
                self._record.write("process", name=name, runs=False)
        self._ours = ours
        if ours and time.monotonic() - self._measured >= MEMORY_SECONDS:
            self._measured = time.monotonic()
            megabytes: dict[str, float] = {}
            for pid in ours:
                with contextlib.suppress(psutil.Error):
                    used = running[pid][2].memory_info().private / 1_000_000
                    megabytes[self._labels[pid]] = round(used, 1)
            self._record.write("memory", megabytes=megabytes)

    @staticmethod
    def _family(running: Mapping[int, tuple[str, int, Any]], core: int) -> dict[int, str]:
        family = {core}
        parent = running[core][1]
        if running.get(parent, ("",))[0] == WINDOW:
            family.add(parent)
        grew = True
        while grew:
            children = {pid for pid, (_, above, _) in running.items() if above in family}
            grew = not children <= family
            family |= children
        return {pid: word(running[pid][0]) or "" for pid in family}


async def keep_time(record: Record) -> None:
    last, marked = time.time(), time.time()
    while True:
        await asyncio.sleep(BEAT_SECONDS)
        now = time.time()
        if now - last > STALLED_SECONDS:
            record.blind(last, "the_pc_slept_or_the_recorder_was_held_up", now)
        if now - marked >= MARK_SECONDS:
            record.write("still_recording")
            marked = now
        last = now


async def record_until(
    stop: asyncio.Event,
    folder: Path,
    settings: Path = SETTINGS,
    programs: Mapping[str, str] = PROGRAMS,
) -> None:
    record = Record(folder)
    log = LogFile(record)
    app = App(record, settings, log.found)
    processes = Processes(record, lambda: app.core, programs)

    async def kept(what: str, follow: Callable[[], Awaitable[None]]) -> None:
        while True:
            try:
                await follow()
            except Exception as exc:
                failed = time.time()
                record.write("recorder_trouble", what=name_problem(what, exc))
                await asyncio.sleep(1)
                record.blind(failed - LOOK_SECONDS, f"recorder_{what}_failed")

    record.write("started")
    followers = [
        asyncio.create_task(kept("app", app.follow)),
        asyncio.create_task(kept("log", log.follow)),
        asyncio.create_task(kept("processes", processes.follow)),
        asyncio.create_task(kept("time", lambda: keep_time(record))),
    ]
    try:
        await stop.wait()
    finally:
        await asyncio.sleep(2 * LOG_SECONDS)
        for follower in followers:
            follower.cancel()
        await asyncio.gather(*followers, return_exceptions=True)
        log.read()
        record.write("stopped")
        record.close()


def report(folder: Path, *, ask: bool) -> Path:
    facts = judge.read(folder)
    answers = judge.ask(facts) if ask else {}
    path = folder / "report.md"
    path.write_text(judge.report(facts, answers), encoding="utf-8", newline="\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--report", type=Path, metavar="FOLDER")
    parser.add_argument("--no-questions", action="store_true")
    parser.add_argument("--config", type=Path, default=SETTINGS, help="default: %(default)s")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    folder = args.report
    if folder is None:
        folder = RECORDS / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        print("기록을 시작했습니다. 이제 평소처럼 쓰세요. 끝나면 이 창에서 Ctrl+C를 누르세요.")
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(record_until(asyncio.Event(), folder, args.config))
        print("\n기록을 마쳤습니다.")
    print(f"보고서: {report(folder, ask=not args.no_questions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
