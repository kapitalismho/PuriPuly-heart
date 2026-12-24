"""Two whole apps in two homes, each behind its own router, joined by Direct Link.

python scripts/protocol/two_homes.py --core "a command"          every home with every pair of helpers
python scripts/protocol/two_homes.py --homes one-home --who rust-node
python scripts/protocol/two_homes.py --scene evening             the friend comes after 5 minutes, the
                                                                 line fails twice, the address changes
python scripts/protocol/two_homes.py --scene room                they meet in a VRChat room instead

It needs WSL with a Linux that has ip, nft, python3, node and cargo, `npm ci` done in native/p2p, and
scripts/ci/stage-p2p-helper.ps1 run once, unless --core lies in the folder of an installed app. The
cores run on Windows as usual. Only their helper for Direct Link runs in Linux, in a network of its
own that has no way to the real one, see homes/lab.py. The first name in --who is Ada's, who invites
and waits, the second is Bob's, who joins.

"node" is native/p2p/helper.cjs. The core gets no setting for it: it runs from a folder laid out
like an installed app and starts what is packaged there, p2p\\node.exe with p2p\\helper.cjs. Only
that script is another one, homes/packaged_helper.cjs, which starts the real one in the home. "rust"
is this repository's own helper built for Linux, which the core has to be told to use.

Ada and Bob each say their sentence every few seconds. Their speakers play another sentence, which
stands for the game's sound: it must be translated while Direct Link is down, and must not be while
it is up.

More than 15 s until both hear each other directly is wrong, except behind a random router, where
the helpers have to guess the port.

No helper can join random-random and provider-closed. Where node-node ran too and never connected
there, a pair that never connects is told as "impossible" and does not count as wrong.

The homes, by what their routers do:

ordinary   a connection keeps its port, only whoever was written to may answer, for 30 s
random     the same, but every destination sees another port
double     an ordinary router behind another ordinary router
provider   both homes share the provider's address; "closed": and it does not lead back inside
one-home   both PCs behind one ordinary router
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from replay import Play, no_internet

ROOT = Path(__file__).resolve().parents[2]
HOMES_FOLDER = ROOT / "scripts/protocol/homes"
CORE = ROOT / "native/core/target/debug/PuriPulyHeartCore.exe"
STAGED = ROOT / "build/p2p"
WSL = str(Path(os.environ.get("SYSTEMROOT", "")) / "System32/wsl.exe")
FOLDER = "/var/tmp/puripuly-homes"

ORDINARY = {"ports": "kept", "hairpin": False, "forgets": 30}
RANDOM = {**ORDINARY, "ports": "random"}
DOUBLE = {**ORDINARY, "outer": ORDINARY}
HOMES: dict[str, dict[str, Any]] = {
    "ordinary-ordinary": {"ada": ORDINARY, "bob": ORDINARY},
    "ordinary-random": {"ada": ORDINARY, "bob": RANDOM},
    "random-ordinary": {"ada": RANDOM, "bob": ORDINARY},
    "random-random": {"ada": RANDOM, "bob": RANDOM},
    "double-ordinary": {"ada": DOUBLE, "bob": ORDINARY},
    "ordinary-double": {"ada": ORDINARY, "bob": DOUBLE},
    "provider": {"ada": ORDINARY, "bob": ORDINARY, "provider": {**ORDINARY, "hairpin": True}},
    "provider-closed": {"ada": ORDINARY, "bob": ORDINARY, "provider": ORDINARY},
    "one-home": {"ada": ORDINARY, "bob": "with ada"},
}
UNJOINABLE = ("random-random", "provider-closed")
PAIRS = ("rust-rust", "rust-node", "node-rust", "node-node")

APART = ["direct: never"]
ADDRESSES = {"ada": "192.168.1.10", "bob": "192.168.1.11"}
ENTERS = 10.0
CONNECTS = 60.0
SLOW = 15.0
RETURNS = 90.0
SPOKEN = 30.0
SETTLES = 12.0
WAITS = {"friend": 3.0, "evening": 300.0}
OUTAGES = (15.0, 60.0)
SAID = {"ada": "nice to meet you", "bob": "반갑습니다"}
GAME = {"ada": "게임할래요", "bob": "another world"}
SENTENCES = {"ada": ("en-hello", "ko-game"), "bob": ("ko-hello", "en-world")}
TRANSLATIONS = {
    "nice to meet you": "안녕, 만나서 반가워.",
    "another world": "다른 월드에 가 보자.",
    "반갑습니다": "Hello, good to see you.",
    "게임할래요": "Shall we play tonight?",
}
LANGUAGES = {"ada": ("en", "ko"), "bob": ("ko", "en")}
WORLD = "wrld_00000000-0000-4000-8000-00000000000{}:12345~private({})~region(jp)"
USERS = {
    "ada": ("Ada", "usr_00000000-0000-4000-8000-000000000001"),
    "bob": ("Bob", "usr_00000000-0000-4000-8000-000000000002"),
}


def linux(command: list[str], *, root: bool = False, **options: Any) -> subprocess.Popen[bytes]:
    user = ["-u", "root"] if root else []
    return subprocess.Popen([WSL, *user, "--cd", "/", "--exec", *command], **options)


def in_linux(path: Path) -> str:
    drive, rest = path.resolve().as_posix().split(":", 1)
    return f"/mnt/{drive.lower()}{rest}"


def build_core() -> None:
    manifest, target = ROOT / "native/core/Cargo.toml", CORE.parents[1]
    command = ["cargo", "build", "--quiet", "--locked", "-p", "puripuly-heart-core"]
    where = ["--manifest-path", str(manifest), "--target-dir", str(target)]
    subprocess.run([*command, *where], check=True)


def prepare() -> None:
    """Copies the Node helper and builds this repository's helper for Linux."""
    crate = f"""[package]
name = "homes-helper"
version = "0.0.0"
edition = "2024"

[[bin]]
name = "rust"
path = "{in_linux(HOMES_FOLDER / "helper.rs")}"

[dependencies]
data-encoding = "2.11"
hmac = "0.13"
libudx = "=1.8.3"
peeroxide = "=1.8.3"
peeroxide-dht = "=1.8.3"
serde_json = {{ version = "1", features = ["preserve_order"] }}
sha2 = "0.11"
tokio = {{ version = "1", features = ["full"] }}
"""
    script = f"""set -e
mkdir -p {FOLDER}/crate {FOLDER}/helpers
cd {FOLDER}/crate
cat > Cargo.toml
cp '{in_linux(ROOT / "native/core/Cargo.lock")}' Cargo.lock
export PATH="$HOME/.cargo/bin:$PATH" CARGO_HOME={FOLDER}/cargo CARGO_TARGET_DIR={FOLDER}/target
cargo build --quiet --release
cp {FOLDER}/target/release/rust {FOLDER}/helpers/rust
rm -rf {FOLDER}/p2p
cp -r '{in_linux(ROOT / "native/p2p")}' {FOLDER}/p2p
"""
    building = linux(["bash", "-c", script], stdin=subprocess.PIPE)
    building.communicate(crate.encode())
    if building.returncode:
        raise SystemExit("the helper could not be built for Linux")


def lay_out(core: Path, folder: Path, way: list[str]) -> Path:
    """The app's folder as Setup leaves it, without copying it, and with a p2p that leads home."""
    packaged = core.parent / "p2p"
    if packaged.is_dir():
        others = shutil.ignore_patterns(packaged.name)
        shutil.copytree(core.parent, folder, ignore=others, copy_function=os.link)
    else:
        packaged = STAGED
        folder.mkdir()
        os.link(core, folder / core.name)
    helper = folder / "p2p"
    helper.mkdir()
    os.link(packaged / "node.exe", helper / "node.exe")
    shutil.copy(HOMES_FOLDER / "packaged_helper.cjs", helper / "helper.cjs")
    (helper / "home.json").write_text(json.dumps(way), encoding="utf-8")
    return folder / core.name


class Lab:
    def __init__(self, homes: str, number: int) -> None:
        self.homes = HOMES[homes]
        self.name = f"homes{os.getpid() % 10_000}x{number}"
        self._orders = asyncio.Lock()

    async def __aenter__(self) -> Lab:
        script = in_linux(HOMES_FOLDER / "lab.py")
        words = ["python3", script, self.name, FOLDER, json.dumps(self.homes)]
        self._process = await asyncio.create_subprocess_exec(
            *[WSL, "-u", "root", "--cd", "/", "--exec", *words],
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        async with asyncio.timeout(120):
            if not await self._process.stdout.readline():
                raise RuntimeError("the homes could not be built")
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._process.stdin.close()
        await self._process.wait()

    async def order(self, router: str, **order: Any) -> dict[str, Any]:
        async with self._orders:
            self._process.stdin.write(json.dumps({"router": router, **order}).encode() + b"\n")
            await self._process.stdin.drain()
            return json.loads(await self._process.stdout.readline())

    def helper(self, who: str, kind: str) -> list[str]:
        script = in_linux(HOMES_FOLDER / "lab.py")
        words = ["python3", script, "--enter", self.name, who, FOLDER, kind]
        return [WSL, "-u", "root", "--cd", "/", "--exec", *words]

    async def another_address(self) -> None:
        """What a provider does at night: Ada's line is reached at another address afterwards."""
        if "provider" in self.homes:
            await self.order("ada", address="100.64.0.77", way="100.64.0.1")
        else:
            outer = "outer-ada" if "outer" in self.homes["ada"] else "ada"
            await self.order(outer, address="5.5.5.77")

    async def unplug(self, away: bool) -> None:
        outer = "outer-ada" if "outer" in self.homes["ada"] else "ada"
        await self.order(outer, cable=not away)

    @property
    def routers(self) -> list[str]:
        return ["ada"] if self.homes["bob"] == "with ada" else ["ada", "bob"]

    async def helper_of(self, who: str) -> bool:
        router = who if who in self.routers else "ada"
        return ADDRESSES[who] in (await self.order(router))["inside"]

    async def reached(self) -> tuple[set[str], set[str]]:
        reached: set[str] = set()
        strange: set[str] = set()
        for router in self.routers:
            report = await self.order(router)
            reached |= set(report["reached"])
            strange |= set(report["strange"])
        return reached, strange


class Person(Play):
    def __init__(
        self, who: str, core: list[str], directory: Path, kind: str, helper: list[str]
    ) -> None:
        if kind == "node":
            core = [str(lay_out(Path(core[0]), directory / "app", helper)), *core[1:]]
        mine, game = SENTENCES[who]
        recording = {
            "microphone": [3.0, mine, 5.0] * 80,
            "loopback": [1.0, game, 7.0] * 80,
            "translations": TRANSLATIONS,
            "steps": [],
        }
        super().__init__(recording, core, directory)
        self.who = who
        self.began = time.monotonic()
        self.routes: list[tuple[float, str]] = []
        self.lines: list[tuple[float, str]] = []
        self.chatbox: list[tuple[float, str]] = []
        self._packets = 0
        self._known: set[str] = set()
        self._environment.pop("PURIPULY_STAND_IN_LINK", None)
        if kind != "node":
            self._environment["PURIPULY_STAND_IN_LINK"] = json.dumps(helper)

    @asynccontextmanager
    async def living(self) -> AsyncIterator[Person]:
        try:
            async with no_internet() as proxy, self._services:
                self._environment.update(proxy)
                self._write_settings()
                try:
                    await self._start()
                    watching = asyncio.create_task(self._watch())
                    try:
                        yield self
                    finally:
                        watching.cancel()
                finally:
                    await self._stop()
        finally:
            self._outputs.close()

    async def _watch(self) -> None:
        while True:
            now = time.monotonic()
            route = self.link["receive_route"]
            if not self.routes or self.routes[-1][1] != route:
                self.routes.append((now, route))
            for entry in self._app.items("conversation"):
                if entry["channel"] == "peer" and entry["translations"]:
                    if entry["id"] not in self._known:
                        self._known.add(entry["id"])
                        self.lines.append((now, json.dumps(entry, ensure_ascii=False)))
            self._outputs.poll()
            packets = self._outputs.packets[self._packets :]
            self._packets += len(packets)
            self.chatbox += [(now, str(values)) for _, values in packets]
            await asyncio.sleep(0.02)

    @property
    def link(self) -> dict[str, Any]:
        return self._app.sections["direct_link"]

    @property
    def direct(self) -> bool:
        return self.link["receive_route"] == "direct"

    async def get_ready(self) -> None:
        mine, other = LANGUAGES[self.who]
        changes = {
            "languages.source": mine,
            "languages.target": other,
            "languages.peer_source": other,
            "languages.peer_target": mine,
            "translation.selection": "local_llm",
            "local_llm.base_url": "$services",
            "local_llm.model": "stand-in",
            "recognition.self": "custom_offline",
            "recognition.peer": "custom_offline",
            "stt.custom.endpoint": "$services",
            "stt.custom.model": "stand-in",
            "overlay.mode": "desktop",
        }
        await self.tell("settings.apply", changes=changes)
        await self.tell("translation.set", enabled=True)
        await self.tell("capture.set", channel="peer", enabled=True, accept_terms=True)
        await self.tell("capture.set", channel="self", enabled=True)

    async def tell(self, command: str, **arguments: Any) -> None:
        answer = await self._run_command({"command": command, "arguments": arguments})
        if answer.get("status") not in ("applied", "noop"):
            raise RuntimeError(f"{self.who}: {command} ended with {answer}")

    async def turn_on(self) -> None:
        await self.tell("direct_link.start", accept_notice=True)

    async def invite(self) -> str:
        answer = await self._app.command("direct_link.invite")
        return answer["result"]["invitation"]

    def heard(self, text: str, since: float, until: float = float("inf")) -> list[float]:
        return [at for at, line in self.lines if text in line and since <= at < until]

    def wrote_to_vrchat(self, text: str, since: float = 0.0) -> bool:
        return any(text in line for at, line in self.chatbox if at >= since)

    def _write_game_log(self, lines: list[str]) -> None:
        """Direct Link believes a log only while the game holds it open, as VRChat does."""
        if self._game_log is None:
            shutil.copy(os.environ["COMSPEC"], self._game)
            self._game_logs.mkdir(parents=True, exist_ok=True)
            self._game_log = self._game_logs / time.strftime("output_log_%Y-%m-%d_%H-%M-%S.txt")
            with self._game_log.open("ab") as log:
                self._played = subprocess.Popen(
                    [str(self._game)],
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            time.sleep(0.5)
            with self._game_log.open("ab") as log:
                log.write(b"\r\n")
        super()._write_game_log(lines)

    def enter_room(self, number: int, others: list[str]) -> None:
        name, user = USERS[self.who]
        present = [f"OnPlayerJoined {USERS[one][0]} ({USERS[one][1]})" for one in others]
        self._write_game_log(
            [
                f"Joining {WORLD.format(number, USERS['ada'][1])}",
                f"Entering Room: Stand-in World {number}",
                f"OnPlayerJoined {name} ({user})",
                f'Initialized PlayerAPI "{name}" is local',
                *present,
            ]
        )


async def after(began: float, met: Callable[[], bool], limit: float) -> float | None:
    while not met():
        if time.monotonic() - began > limit:
            return None
        await asyncio.sleep(0.02)
    return round(time.monotonic() - began, 1)


class Findings(dict[str, Any]):
    """What was seen, and which of it is not as it has to be."""

    def __init__(self) -> None:
        super().__init__()
        self.wrong: list[str] = []

    def time(self, what: str, seconds: float | None) -> bool:
        self[what] = "never" if seconds is None else seconds
        if seconds is None:
            self.wrong.append(f"{what}: never")
        return seconds is not None

    def must(self, what: str, holds: bool) -> None:
        if not holds:
            self.wrong.append(what)


async def both_hear(ada: Person, bob: Person, found: Findings, when: str) -> None:
    """Each hears the other's own words, once each time they are said, and not the game."""
    began = time.monotonic()
    pair = ((ada, SAID["bob"], bob), (bob, SAID["ada"], ada))
    waits = [after(began, lambda p=p, t=t: bool(p.heard(t, began)), SPOKEN) for p, t, _ in pair]
    for (person, _, _), waited in zip(pair, await asyncio.gather(*waits), strict=True):
        found.time(f"{when}, {person.who} reads the other", waited)
    await asyncio.sleep(SETTLES)
    ended = time.monotonic()
    for person, words, other in pair:
        times = person.heard(words, began)
        close = [b - a for a, b in zip(times, times[1:], strict=False) if b - a < 3.0]
        found.must(f"{when}, {person.who} read a sentence twice", not close)
        since = began + 3.0
        game = [at for at in person.heard(GAME[person.who], since, ended) if person.direct]
        found.must(f"{when}, {person.who} also translated the game's sound", not game)
        own = other.wrote_to_vrchat(TRANSLATIONS[words], began)
        found.must(f"{when}, {other.who}'s own words did not reach VRChat", own)


async def falls_back(ada: Person, bob: Person, found: Findings, when: str) -> None:
    began = time.monotonic()
    left = after(began, lambda: not ada.direct and not bob.direct, SPOKEN)
    if found.time(f"{when}, back to the game's sound", await left):
        for person in (ada, bob):
            heard = after(began, lambda p=person: bool(p.heard(GAME[p.who], began)), SPOKEN)
            found.time(f"{when}, {person.who} reads the game's sound", await heard)


async def at_home(lab: Lab, person: Person, found: Findings) -> bool:
    """A helper anywhere else would be on the real network, so it is stopped at once."""
    began = time.monotonic()
    while not await lab.helper_of(person.who):
        if time.monotonic() - began > ENTERS:
            await person.tell("direct_link.stop")
            found.must(f"{person.who}'s helper is not in the home", False)
            return False
        await asyncio.sleep(0.05)
    return True


async def connect(lab: Lab, ada: Person, bob: Person, wait: float, found: Findings) -> bool:
    await ada.turn_on()
    if not await at_home(lab, ada, found):
        return False
    invitation = await ada.invite()
    await asyncio.sleep(wait)
    await bob.turn_on()
    began = time.monotonic()
    if not await at_home(lab, bob, found):
        return False
    await bob.tell("direct_link.join", invitation=invitation)
    direct = await after(began, lambda: ada.direct and bob.direct, CONNECTS)
    if RANDOM not in lab.homes.values():
        found.must(f"direct only after {SLOW:.0f} s", direct is None or direct <= SLOW)
    return found.time("direct", direct)


async def friend(lab: Lab, ada: Person, bob: Person, wait: float, found: Findings) -> None:
    if await connect(lab, ada, bob, wait, found):
        await both_hear(ada, bob, found, "first")


async def evening(lab: Lab, ada: Person, bob: Person, wait: float, found: Findings) -> None:
    if not await connect(lab, ada, bob, wait, found):
        return
    await both_hear(ada, bob, found, "first")
    for seconds in OUTAGES:
        when = f"line gone {seconds:.0f} s"
        began = time.monotonic()
        await lab.unplug(True)
        if lab.homes["bob"] != "with ada" and seconds > SPOKEN:
            await falls_back(ada, bob, found, when)
        await asyncio.sleep(max(0.0, seconds - (time.monotonic() - began)))
        await lab.unplug(False)
        back = time.monotonic()
        returned = await after(back, lambda: ada.direct and bob.direct, RETURNS)
        if not found.time(f"{when}, direct again", returned):
            return
    await both_hear(ada, bob, found, "after the outages")
    began = time.monotonic()
    await lab.another_address()
    await after(began, lambda: not ada.direct or not bob.direct, 10.0)
    returned = await after(time.monotonic(), lambda: ada.direct and bob.direct, RETURNS)
    if found.time("another address, direct again", returned):
        await both_hear(ada, bob, found, "at another address")
    await stop(lab, ada, bob, found)


async def stop(lab: Lab, ada: Person, bob: Person, found: Findings) -> None:
    began = time.monotonic()
    await ada.tell("direct_link.stop")
    found.must("ada's screen still shows Direct Link after Stop", not ada.link["active"])
    left = await after(began, lambda: not bob.direct, 10.0)
    found.time("after Stop, bob is back to the game's sound", left)
    await asyncio.sleep(3.0)
    if lab.homes["bob"] != "with ada":
        await lab.order("ada", report=True)
        await asyncio.sleep(10.0)
        sent = (await lab.order("ada", report=True))["sent"]
        found["packets from ada after Stop"] = sent
        found.must("ada's helper still sends after Stop", sent == 0)
    ended = time.monotonic()
    found.must(
        "ada's words still reach bob after Stop", not bob.heard(SAID["ada"], began + 3.0, ended)
    )


async def room(lab: Lab, ada: Person, bob: Person, wait: float, found: Findings) -> None:
    for person in (ada, bob):
        await person.turn_on()
        if not await at_home(lab, person, found):
            return
    began = time.monotonic()
    ada.enter_room(1, ["bob"])
    bob.enter_room(1, ["ada"])
    if not found.time(
        "direct in the room", await after(began, lambda: ada.direct and bob.direct, CONNECTS)
    ):
        return
    await both_hear(ada, bob, found, "in the room")
    began = time.monotonic()
    ada.enter_room(2, [])
    left = await after(began, lambda: not ada.direct and not bob.direct, 30.0)
    found.time("ada leaves, no longer direct", left)
    apart = time.monotonic()
    await asyncio.sleep(20.0)
    late = bob.heard(SAID["ada"], apart + 2.0) or ada.heard(SAID["bob"], apart + 2.0)
    found.must("words crossed into another room", not late)
    began = time.monotonic()
    bob.enter_room(2, ["ada"])
    ada._write_game_log([f"OnPlayerJoined {USERS['bob'][0]} ({USERS['bob'][1]})"])
    if found.time(
        "direct in the next room", await after(began, lambda: ada.direct and bob.direct, CONNECTS)
    ):
        await both_hear(ada, bob, found, "in the next room")
    await stop(lab, ada, bob, found)


SCENES = {"friend": friend, "evening": evening, "room": room}


async def run(
    scene: str, homes: str, who: str, wait: float | None, core: list[str], number: int
) -> Findings:
    found = Findings()
    kinds = who.split("-")
    installed = (Path(core[0]).parent / "p2p").is_dir()
    folder = tempfile.TemporaryDirectory(
        prefix="two-homes-",
        dir=None if installed else ROOT / "build",
        ignore_cleanup_errors=True,
    )
    with folder as directory:
        async with Lab(homes, number) as lab:
            people = []
            for name, kind in zip(("ada", "bob"), kinds, strict=True):
                (Path(directory) / name).mkdir()
                helper = lab.helper(name, kind)
                people.append(Person(name, core, Path(directory) / name, kind, helper))
            ada, bob = people
            try:
                async with ada.living(), bob.living():
                    await asyncio.gather(ada.get_ready(), bob.get_ready())
                    wait = WAITS.get(scene, 0.0) if wait is None else wait
                    await SCENES[scene](lab, ada, bob, wait, found)
                    reached, strange = await lab.reached()
                    known = ("5.5.5.", "100.64.0.", "192.168.")
                    others = [one for one in reached if not one.startswith(known)]
                    found.must(f"packets for {others}", not others)
                    found.must(f"other traffic: {sorted(strange)}", not strange)
                    for person, other in ((ada, "bob"), (bob, "ada")):
                        words = (SAID[other], TRANSLATIONS[SAID[other]])
                        crossed = any(person.wrote_to_vrchat(text) for text in words)
                        found.must(f"{person.who} sent {other}'s words to VRChat", not crossed)
            except Exception as error:
                found.wrong.append(f"{type(error).__name__}: {error}")
            if found.wrong:
                kept = Path(tempfile.mkdtemp(prefix=f"homes-{homes}-{who}-"))
                for person in people:
                    routes = [(round(at - person.began, 1), route) for at, route in person.routes]
                    (kept / f"{person.who}-routes.json").write_text(json.dumps(routes), "utf-8")
                    for log in Path(directory, person.who).glob("*.log"):
                        shutil.copy(log, kept / f"{person.who}-{log.name}")
                found["kept in"] = str(kept)
    return found


async def run_all(arguments: argparse.Namespace) -> bool:
    core = shlex.split(arguments.core, posix=False) if arguments.core else [str(CORE)]
    places = asyncio.Semaphore(arguments.jobs)
    runs = [
        (homes, who)
        for homes in arguments.homes
        for who in arguments.who
        for _ in range(arguments.times)
    ]
    results: list[dict[str, Any]] = []

    async def in_turn(number: int, homes: str, who: str) -> None:
        async with places:
            found = await run(arguments.scene, homes, who, arguments.wait, core, number)
        results.append({"homes": homes, "who": who, "found": dict(found), "wrong": found.wrong})
        shown = "; ".join(f"{what} {value}" for what, value in found.items())
        print("wrong" if found.wrong else "well ", homes, who, "-", shown, flush=True)
        for one in found.wrong:
            print("       ", one, flush=True)

    await asyncio.gather(*(in_turn(n, *one) for n, one in enumerate(runs)))
    if arguments.report:
        arguments.report.write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
    never = [one for one in results if one["homes"] in UNJOINABLE and one["wrong"] == APART]
    apart = [one["homes"] for one in never if one["who"] == "node-node"]
    impossible = [one for one in never if one["homes"] in apart]
    wrong = [one for one in results if one["wrong"] and one not in impossible]
    for told, ones in (("impossible", impossible), ("wrong", wrong)):
        for one in ones:
            print(f"{told}:", one["homes"], one["who"], "-", "; ".join(one["wrong"]), flush=True)
    return not wrong


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--core", help="the core to run, by default a debug build of this repository"
    )
    parser.add_argument("--scene", choices=SCENES, default="friend")
    parser.add_argument("--homes", nargs="+", choices=HOMES, default=list(HOMES))
    parser.add_argument("--who", nargs="+", default=list(PAIRS), metavar="ADA-BOB")
    parser.add_argument("--wait", type=float, help="seconds between the invitation and the friend")
    parser.add_argument("--times", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--report", type=Path, help="write all findings to this file")
    parser.add_argument("--prepared", action="store_true", help="do not build the helper again")
    arguments = parser.parse_args()
    if not arguments.prepared:
        prepare()
    if not arguments.core:
        build_core()
    with contextlib.suppress(KeyboardInterrupt):
        return 0 if asyncio.run(run_all(arguments)) else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
