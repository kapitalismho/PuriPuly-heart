"""Show that the recorder tells working runs from broken ones, before it is trusted.

python -m scripts.owner_checks.prove                 every pair, with this repository's debug build
python -m scripts.owner_checks.prove photo puri      some of them
python -m scripts.owner_checks.prove --core PATH     another core

Each kind of check runs once as it should and once deliberately broken. The core is real; devices,
services, the caption program, the hand and the game are the stand-ins of scripts/protocol. The
recorder watches from outside as it will during a game. Everything runs in a window station of its
own, so that the clipboard of the person at this PC is neither read nor changed.

What the record keeps is searched for the texts of the plays, for keys and for addresses.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import ctypes
import hashlib
import hmac
import json
import msvcrt
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil

from scripts.owner_checks import judge, record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))

from client import CORE
from replay import GAME, RECORDINGS, Play
from sign_in import CHINA, QQ_SECRET, World

LINE = "안녕하세요, 오늘 뭐 해요?"
OTHER = "저녁에 같이 영화 볼래요?"
PRIVATE = re.compile(
    r"stand-in-(?:key|token|refresh|discord-token)|sk-|https?:|127\.0\.0\.1|@|usr_|\\\\"
    r"|[^\x00-\x7f]"
)
SILENT_RENDERER = """
import json, sys
json.loads(sys.stdin.buffer.readline())
for number, line in enumerate(sys.stdin.buffer):
    if number == 0:
        print(json.dumps({"type": "ready"}), flush=True)
"""

type Steps = list[dict[str, Any]]


@dataclass
class Case:
    """One run and the answers its report must give."""

    expected: Mapping[str, str]
    play: Callable[[Path, Path], Awaitable[None]]
    tried: tuple[str, ...] = ()
    no: tuple[str, ...] = ()
    trouble: str | None = None
    unseen: bool = False
    evening: float | None = None
    game: bool = True


def recording(name: str) -> dict[str, Any]:
    return json.loads((RECORDINGS / f"{name}.json").read_text("utf-8"))


def changed(name: str, more: Mapping[str, Any]) -> dict[str, Any]:
    """A recording whose first change of settings also sets these."""
    play = recording(name)
    step = next(step for step in play["steps"] if step.get("command") == "settings.apply")
    step["arguments"]["changes"].update(more)
    return play


class Watched(Play):
    """A play with a recorder beside it, and steps that break something on purpose."""

    late = False

    def __init__(self, play: Mapping[str, Any], core: Path, folder: Path) -> None:
        super().__init__(play, core, folder / "play")
        self._records = folder / "record"
        self._stop_recording = asyncio.Event()
        self._recorder: asyncio.Task[None] | None = None
        self._held: Any = None
        if play.get("renderer"):
            command = [sys._base_executable, "-I", "-S", "-c", play["renderer"]]
            self._environment["PURIPULY_STAND_IN_RENDERER"] = json.dumps(command)

    async def _start(self) -> None:
        if self._recorder is None and not self._recording.get("record_late"):
            self._begin()
            await asyncio.sleep(1)
        await super()._start()
        await asyncio.sleep(1.5)

    def _begin(self) -> None:
        self._recorder = asyncio.create_task(
            record.record_until(self._stop_recording, self._records, self._config, PROGRAMS)
        )

    async def _step(self, step: Mapping[str, Any]) -> None:
        if "copy" in step:
            copy_text(step["copy"])
        elif "lock_settings" in step:
            self._held = open_alone(self._config)
        elif "record" in step:
            self._begin()
            await asyncio.sleep(1.5)
        elif "freeze" in step:
            await self._freeze(step["freeze"])
        elif "cut" in step:
            await self._cut(step["cut"])
        else:
            await super()._step(step)

    async def _freeze(self, seconds: float) -> None:
        core = next(
            child
            for child in psutil.Process().children(recursive=True)
            if child.name().lower() == self._core.name.lower()
        )
        patience, record.ANSWER_SECONDS = record.ANSWER_SECONDS, 2.0
        try:
            await asyncio.sleep(1)
            core.suspend()
            await asyncio.sleep(seconds)
            core.resume()
            await asyncio.sleep(3)
        finally:
            record.ANSWER_SECONDS = patience

    async def _cut(self, seconds: float) -> None:
        """The recorder loses its pipe and cannot open another for a while."""
        real, streams = record.open_pipe, record.App._read_window

        async def refuse(_name: str) -> None:
            raise PermissionError("cut")

        record.open_pipe = refuse
        self._cuts.set()
        await asyncio.sleep(seconds)
        record.open_pipe, record.App._read_window = real, streams
        await asyncio.sleep(2)

    async def run(self) -> dict[str, Any]:
        self._cuts = asyncio.Event()
        read = record.App._read_window

        async def cuttable(app: Any, streams: Any, ran_before: bool) -> None:
            reading = asyncio.ensure_future(read(app, streams, ran_before))
            cut = asyncio.ensure_future(self._cuts.wait())
            await asyncio.wait({reading, cut}, return_when=asyncio.FIRST_COMPLETED)
            for one in (reading, cut):
                one.cancel()
            self._cuts.clear()
            if reading.done() and not reading.cancelled():
                reading.result()

        record.App._read_window = cuttable
        try:
            return await super().run()
        finally:
            record.App._read_window = read

    async def _outcome(self) -> dict[str, Any]:
        await asyncio.sleep(self._recording.get("settle", 1.5))
        return {}

    async def _stop(self) -> None:
        if self._held is not None:
            ctypes.windll.kernel32.CloseHandle(self._held)
            self._held = None
        restarting = any(step.get("kill") == "core" for step in self._recording["steps"])
        if self._recorder is None or (restarting and not self._stop_ready()):
            return await super()._stop()
        self._stop_recording.set()
        await self._recorder
        await super()._stop()

    def _stop_ready(self) -> bool:
        self._stops = getattr(self, "_stops", 0) + 1
        return self._stops > 1


def played(play: Mapping[str, Any]) -> Callable[[Path, Path], Awaitable[None]]:
    async def run(core: Path, folder: Path) -> None:
        (folder / "play").mkdir()
        await Watched(copy.deepcopy(play), core, folder).run()

    return run


def signed_in(act: Callable[[World, Any], Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    async def run(core: Path, folder: Path) -> None:
        directory = folder / "play"
        directory.mkdir()
        world = World(core, directory)
        async with world.running():
            profile = world.profile()
            stop = asyncio.Event()
            recorder = asyncio.create_task(
                record.record_until(stop, folder / "record", profile / "settings.json", PROGRAMS)
            )
            try:
                await asyncio.sleep(1)
                async with world.app(profile) as app:
                    await asyncio.sleep(1.5)
                    await act(world, app)
                    await asyncio.sleep(1.5)
                    stop.set()
                    await recorder
            finally:
                stop.set()
                await recorder

    return run


async def chatgpt(world: World, app: Any) -> None:
    await world.sign_in(app, "chatgpt", select_translation=True, enable_translation=True)
    await world.translated(app)


async def openrouter(world: World, app: Any) -> None:
    await world.sign_in(app, "openrouter")
    await app.change(**{"translation.connection": "openrouter"})
    await world.translated(app)


async def discord(world: World, app: Any) -> None:
    await world.sign_in(app, "discord", enable_translation=True)
    await world.translated(app)


async def qq(world: World, app: Any, *, right: bool = True) -> None:
    await app.change(**CHINA)
    number = "10001"
    credential = hmac.new(QQ_SECRET.encode(), number.encode(), hashlib.sha256).hexdigest()
    await world.sign_in(
        app,
        "qq",
        qq_identity=number,
        credential=credential if right else "0" * 64,
        enable_translation=right,
    )
    if right:
        await world.translated(app)


def declined(service: str) -> Callable[[World, Any], Awaitable[None]]:
    async def act(world: World, app: Any) -> None:
        await world.sign_in(app, service, decline=True)

    return act


async def openrouter_without_state(world: World, app: Any) -> None:
    """The browser comes back without the state the core insists on."""
    consent = world.companies.consent

    def without_state(url: str, *, decline: bool = False) -> str:
        return re.sub(r"[?&]state=[^&]*", "", consent(url, decline=decline))

    world.companies.consent = without_state
    _, finished = await app.start("accounts.sign_in", provider="openrouter", open_browser=False)
    shown = await app.wait(
        lambda state: (state["accounts"]["sign_in"] or {}).get("authorization_url")
    )
    url = shown["accounts"]["sign_in"]["authorization_url"]
    with contextlib.suppress(OSError):
        await world.browse(without_state(url))
    done, _ = await asyncio.wait({finished}, timeout=5)
    if not done:
        await app.command("accounts.cancel_sign_in")
        await finished


async def signed_out(world: World, app: Any) -> None:
    await world.sign_in(app, "openrouter")
    await app.command("accounts.sign_out", provider="openrouter")


HEADSET = {"overlay.mode": "steamvr"}
CLIPBOARD = {"clipboard.enabled": True}


def typed(steps: Steps, translations: Mapping[str, Any], more: Mapping[str, Any]) -> dict[str, Any]:
    play = changed("typed-line", more)
    play["steps"] = play["steps"][:3] + steps
    play["translations"] = dict(translations)
    return play


def with_steps(play: dict[str, Any], change: Callable[[Steps], Steps]) -> dict[str, Any]:
    play["steps"] = change(play["steps"])
    return play


def voice(text: str, steps: Steps | None = None) -> dict[str, Any]:
    play = recording("voice-command")
    play["heard"]["en-hello"]["text"] = text
    if steps is not None:
        play["steps"] = play["steps"][:-2] + steps
    return play


def photos(answer: Any) -> dict[str, Any]:
    play = recording("photo-translated")
    if answer is not None:
        play["photos"] = [answer] * 4
        play["steps"][-2:] = [{"photo": {"phase": "failed"}}]
    return play


def pairs() -> dict[str, tuple[Case, Case]]:
    broken = {"error": 500}
    fine = {LINE: "Hi, what are you up to today?", OTHER: "Want to watch a movie together?"}
    copying: Steps = [{"copy": LINE}, {"conversation": 1}]
    writing: Steps = [{"command": "text.submit", "arguments": {"text": LINE}}, {"conversation": 1}]
    silent = {"renderer": SILENT_RENDERER}
    no_wait: Steps = [{"wait": 8.0}]
    avatar = recording("avatar-with-wrong-defaults")
    start, menu = avatar["steps"][:3], {"vrchat": {"PuriPuly_ChatboxSource": True}}
    confirm = recording("puri-change-accepted")["steps"]
    evening = typed([*writing, {"wait": 2.0}], fine, {})
    killed = recording("killed-core")
    deaf = changed("spoken-line", HEADSET)
    deaf["heard"] = [{"error": 500}]
    deaf["steps"] = [*deaf["steps"][:4], {"wait": 8.0}]
    silent_voice = voice("Hide the captions")
    silent_voice["steps"] = [*silent_voice["steps"][:4], {"wait": 11.0}]
    overwritten = {
        **avatar,
        "steps": [
            *start,
            {"avatar": "avtr_00000000-0000-4000-8000-000000000002"},
            {"wait": 5.0},
            menu,
            {"wait": 1.0},
        ],
    }
    return {
        "own-captions": (
            Case({"own_captions": judge.WORKED}, played(changed("spoken-line", HEADSET))),
            Case(
                {"own_captions": judge.FAILED},
                played(
                    {
                        **changed("spoken-line", HEADSET),
                        **silent,
                        "settle": judge.SETTLING_SECONDS + 1.0,
                    }
                ),
            ),
        ),
        "others-captions": (
            Case({"others_captions": judge.WORKED}, played(changed("heard-line", HEADSET))),
            Case(
                {"others_captions": judge.FAILED},
                played(
                    {
                        **changed("heard-line", HEADSET),
                        **silent,
                        "settle": judge.SETTLING_SECONDS + 1.0,
                    }
                ),
            ),
        ),
        "chatbox": (
            Case({"own_chatbox": judge.WORKED}, played(changed("spoken-line", HEADSET))),
            Case(
                {"own_chatbox": judge.FAILED},
                played(deaf),
                tried=("own_chatbox",),
            ),
        ),
        "desktop-captions": (
            Case({"desktop_captions": judge.WORKED}, played(recording("spoken-line"))),
            Case(
                {"desktop_captions": judge.FAILED},
                played(
                    {**recording("spoken-line"), **silent, "settle": judge.SETTLING_SECONDS + 1.0}
                ),
            ),
        ),
        "chatgpt": (
            Case({"sign_in_chatgpt": judge.WORKED}, signed_in(chatgpt)),
            Case({"sign_in_chatgpt": judge.FAILED}, signed_in(declined("chatgpt"))),
        ),
        "openrouter": (
            Case({"sign_in_openrouter": judge.WORKED}, signed_in(openrouter)),
            Case(
                {"sign_in_openrouter": judge.FAILED},
                signed_in(openrouter_without_state),
                trouble="without the proof (state)",
            ),
        ),
        "discord": (
            Case({"sign_in_discord": judge.WORKED}, signed_in(discord)),
            Case({"sign_in_discord": judge.FAILED}, signed_in(declined("discord"))),
        ),
        "qq": (
            Case({"sign_in_qq": judge.WORKED}, signed_in(qq)),
            Case(
                {"sign_in_qq": judge.FAILED},
                signed_in(lambda world, app: qq(world, app, right=False)),
            ),
        ),
        "puri": (
            Case({"puri": judge.WORKED}, played(recording("puri-change-accepted"))),
            Case(
                {"puri": judge.FAILED},
                played(
                    with_steps(
                        recording("puri-change-accepted"),
                        lambda _: [*confirm[:4], {"lock_settings": True}, confirm[-2], *no_wait],
                    )
                ),
            ),
        ),
        "clipboard": (
            Case({"clipboard": judge.WORKED}, played(typed(copying, fine, CLIPBOARD))),
            Case({"clipboard": judge.FAILED}, played(typed(copying, {LINE: broken}, CLIPBOARD))),
        ),
        "typing": (
            Case({"typing": judge.WORKED}, played(typed(writing, fine, {}))),
            Case({"typing": judge.FAILED}, played(typed(writing, {LINE: broken}, {}))),
        ),
        "voice": (
            Case({"voice_command": judge.WORKED}, played(voice("Hide the captions"))),
            Case(
                {"voice_command": judge.FAILED, "voice_failure": judge.WORKED},
                played(voice("Bananas are yellow", [{"wait": 10.0}])),
            ),
        ),
        "avatar": (
            Case(
                {"avatar_menu": judge.WORKED, "avatar_swap": judge.WORKED},
                played(
                    {
                        **avatar,
                        "steps": [
                            *start,
                            {"avatar": "avtr_00000000-0000-4000-8000-000000000002"},
                            {"wait": 11.0},
                            menu,
                            {"wait": 1.0},
                        ],
                    }
                ),
            ),
            Case(
                {"avatar_menu": judge.FAILED},
                played(
                    {
                        **avatar,
                        "steps": [*start, {"lock_settings": True}, menu, {"wait": 8.0}],
                    }
                ),
            ),
        ),
        "avatar-swap": (
            Case(
                {"avatar_swap": judge.WORKED, "avatar_menu": judge.NOT_TRIED},
                played({**overwritten, "steps": overwritten["steps"][:-2]}),
            ),
            Case(
                {"avatar_swap": judge.FAILED},
                played(overwritten),
                no=("touched_menu",),
            ),
        ),
        "sign-out": (
            Case({"sign_out": judge.WORKED}, signed_in(signed_out)),
            Case({"sign_out": judge.FAILED}, signed_in(signed_out), no=("sign_out_clear",)),
        ),
        "accident": (
            Case({"voice_accident": judge.WORKED}, played(silent_voice), game=False),
            Case(
                {"voice_accident": judge.FAILED, "voice_words": judge.YOURS},
                played(voice("Bananas are yellow", [{"wait": 10.0}])),
                no=("voice_accident",),
                game=False,
            ),
        ),
        "photo": (
            Case({"photo": judge.WORKED}, played(photos(None))),
            Case({"photo": judge.FAILED}, played(photos(broken))),
        ),
        "evening": (
            Case({"evening": judge.WORKED}, played(evening), evening=3.0),
            Case(
                {"evening": judge.FAILED},
                played(killed),
                evening=3.0,
                trouble="the core ended without saying why",
            ),
        ),
        "frozen": (
            Case({"evening": judge.WORKED}, played(evening), evening=3.0),
            Case(
                {"evening": judge.FAILED},
                played(typed([{"freeze": 5.0}, *writing], fine, {})),
                evening=3.0,
                trouble="the app did not answer from",
            ),
        ),
        "recorder": (
            Case({"typing": judge.WORKED, "clipboard": judge.NOT_TRIED}, played(evening)),
            Case(
                {"typing": judge.WORKED, "clipboard": judge.YOURS},
                played(typed([{"cut": 4.0}, *writing], fine, {})),
                unseen=True,
            ),
        ),
        "late": (
            Case({"typing": judge.WORKED}, played(evening)),
            Case(
                {"typing": judge.YOURS},
                played(
                    {**typed([*writing, {"record": True}, {"wait": 2.0}], fine, {})}
                    | {"record_late": True}
                ),
                unseen=True,
            ),
        ),
    }


PROGRAMS: dict[str, str] = {}


@asynccontextmanager
async def game_and_steamvr(folder: Path, *, game: bool) -> AsyncIterator[None]:
    """Processes that only have the names the recorder looks for."""
    running = []
    PROGRAMS.clear()
    for program in ("vrchat", "steamvr") if game else ("steamvr",):
        path = folder / f"{program}-stand-in-{os.urandom(3).hex()}.exe"
        shutil.copy(GAME[0], path)
        PROGRAMS[path.name.lower()] = program
        running.append(
            subprocess.Popen(
                [str(path), *GAME[1:]],
                stdout=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        )
    try:
        yield
    finally:
        for process in running:
            process.kill()
            process.wait()


class StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        *((f"number{index}", wintypes.DWORD) for index in range(7)),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", wintypes.LPVOID),
        ("handles", wintypes.HANDLE * 3),
    ]


class ProcessInformation(ctypes.Structure):
    _fields_ = [
        ("process", wintypes.HANDLE),
        ("thread", wintypes.HANDLE),
        ("process_id", wintypes.DWORD),
        ("thread_id", wintypes.DWORD),
    ]


def window_station() -> str:
    user32 = ctypes.WinDLL("user32")
    user32.GetProcessWindowStation.restype = ctypes.c_void_p
    name = ctypes.create_unicode_buffer(256)
    station = ctypes.c_void_p(user32.GetProcessWindowStation())
    user32.GetUserObjectInformationW(station, 2, name, ctypes.sizeof(name), None)
    return name.value


def again_in_own_window_station() -> int:
    """Runs this command in a station of its own. What it starts stays there."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name in ("CreateWindowStationW", "CreateDesktopW"):
        getattr(user32, name).restype = ctypes.c_void_p
    station = user32.CreateWindowStationW(None, 0, 0x37F, None)
    if not station or not user32.SetProcessWindowStation(ctypes.c_void_p(station)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not user32.CreateDesktopW("Default", None, None, 0, 0x01FF, None):
        raise ctypes.WinError(ctypes.get_last_error())
    startup = StartupInfo(cb=ctypes.sizeof(StartupInfo), dwFlags=0x100)
    startup.lpDesktop = f"{window_station()}\\Default"
    for index, stream in enumerate((sys.__stdin__, sys.__stdout__, sys.__stderr__)):
        handle = msvcrt.get_osfhandle(stream.fileno())
        os.set_handle_inheritable(handle, True)
        startup.handles[index] = handle
    command = subprocess.list2cmdline([sys.executable, "-m", "scripts.owner_checks.prove"])
    line = ctypes.create_unicode_buffer(f"{command} {subprocess.list2cmdline(sys.argv[1:])}")
    started = ProcessInformation()
    if not kernel32.CreateProcessW(
        None, line, None, None, True, 0, None, None, ctypes.byref(startup), ctypes.byref(started)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    code = wintypes.DWORD()
    kernel32.WaitForSingleObject(started.process, 0xFFFFFFFF)
    kernel32.GetExitCodeProcess(started.process, ctypes.byref(code))
    return code.value


def copy_text(text: str) -> None:
    if window_station() == "WinSta0":
        raise RuntimeError("this would replace the clipboard of the person at this PC")
    user32, kernel32 = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32")
    user32.SetClipboardData.restype = ctypes.c_void_p
    kernel32.GlobalAlloc.restype = kernel32.GlobalLock.restype = ctypes.c_void_p
    data = text.encode("utf-16-le") + b"\0\0"
    memory = kernel32.GlobalAlloc(0x2, len(data))
    ctypes.memmove(kernel32.GlobalLock(ctypes.c_void_p(memory)), data, len(data))
    kernel32.GlobalUnlock(ctypes.c_void_p(memory))
    if not user32.OpenClipboard(None):
        raise ctypes.WinError()
    try:
        if not user32.EmptyClipboard() or not user32.SetClipboardData(13, ctypes.c_void_p(memory)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        user32.CloseClipboard()


def open_alone(path: Path) -> Any:
    """Holds a file so that nobody else can open or replace it."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = ctypes.c_void_p
    handle = kernel32.CreateFileW(str(path), 0x80000000, 0, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return ctypes.c_void_p(handle)


@dataclass
class Result:
    answers: dict[str, str]
    report: str
    problems: list[str] = field(default_factory=list)


def owner(facts: judge.Facts, case: Case) -> dict[str, str]:
    """An owner who saw everything work except for what the case says."""
    given = {}
    for row in judge.rows(facts):
        for question in row.questions:
            given[question.key] = "1" if question.number else "yes"
            if question.key in case.no:
                given[question.key] = "no"
        if row.key in case.tried:
            given[f"tried_{row.key}"] = "yes"
    return given


async def run_case(case: Case, core: Path) -> Result:
    with tempfile.TemporaryDirectory(prefix="owner-", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        async with game_and_steamvr(folder, game=case.game):
            await case.play(core, folder)
        kept = (folder / "record" / judge.RECORD).read_text("utf-8")
        facts = judge.read(folder / "record")
        hour = judge.EVENING_SECONDS
        judge.EVENING_SECONDS = case.evening or hour
        try:
            given = owner(facts, case)
            found = {row.key: judge.settled(row, facts, given).answer for row in judge.rows(facts)}
            report = judge.report(facts, given)
        finally:
            judge.EVENING_SECONDS = hour
    result = Result(found, f"{kept}\n{report}")
    for key, answer in case.expected.items():
        if found[key] != answer:
            result.problems.append(f"{key}: expected {answer}, got {found[key]}")
    if private := PRIVATE.search(kept) or PRIVATE.search(report):
        result.problems.append(f"the record keeps {private.group()!r}")
    if case.trouble and case.trouble not in report:
        result.problems.append(f"no trouble like {case.trouble!r}")
    if case.unseen != bool(facts.blind):
        result.problems.append(f"unseen time: {facts.blind}")
    for fact in facts.of("recorder_trouble"):
        result.problems.append(f"the recorder had trouble: {fact['what']}")
    return result


async def prove(names: list[str], core: Path, show: bool) -> bool:
    good = True
    for name, cases in pairs().items():
        if names and name not in names:
            continue
        for how, case in zip(("working", "broken"), cases, strict=True):
            result = await run_case(case, core)
            print(f"{'differs' if result.problems else 'right  '} {name} {how}", flush=True)
            for problem in result.problems:
                print(f"        {problem}")
            if show or result.problems:
                print(result.report)
            good &= not result.problems
    return good


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*")
    parser.add_argument("--core", type=Path, default=CORE, help="default: %(default)s")
    parser.add_argument("--show", action="store_true", help="print every report")
    args = parser.parse_args()
    if unknown := set(args.names) - set(pairs()):
        parser.error(f"unknown {', '.join(sorted(unknown))}")
    sys.stdout.reconfigure(encoding="utf-8")
    if window_station() == "WinSta0":
        return again_in_own_window_station()
    record.CHECK_SECONDS = 1.0
    return 0 if asyncio.run(prove(args.names, args.core, args.show)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
