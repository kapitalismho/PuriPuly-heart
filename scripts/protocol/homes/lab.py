"""Two homes with their own routers and the internet between them, in Linux network namespaces.

Run as root by two_homes.py inside WSL. Nothing here has a way to the real network: the internet is
one bridge with the nodes of a private HyperDHT on it, and each home hangs on it by its router.

lab.py NAME FOLDER HOMES       builds the homes, prints {"ready": true} and takes orders, one JSON
                               object per line: {"router": "ada", ...} is passed to that router
lab.py --enter NAME WHO FOLDER HELPER ARGUMENTS
                               runs the helper of Direct Link in the home of ada or bob

HOMES is one of the names in two_homes.py, written as what each router does.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = 24
INTERNET = "5.5.5"
FIRST_NODE = f"{INTERNET}.1:49737"
PEOPLE = {"ada": 10, "bob": 11}
SILENCE = (
    "add table ip quiet",
    "add chain ip quiet out { type filter hook output priority 0; }",
    "add rule ip quiet out icmp type destination-unreachable drop",
)


def ip(*words: str) -> None:
    subprocess.run(["ip", *words], check=True)


class Lab:
    def __init__(self, name: str, folder: Path, homes: dict[str, object]) -> None:
        self.name = name
        self.folder = folder
        self.homes = homes
        self.spaces: list[str] = []
        self.routers: dict[str, subprocess.Popen[str]] = {}
        self.nodes: subprocess.Popen[str] | None = None
        self.wires = 0

    def space(self, what: str) -> str:
        name = f"{self.name}-{what}"
        ip("netns", "add", name)
        self.spaces.append(name)
        ip("-n", name, "link", "set", "lo", "up")
        for rule in SILENCE:
            subprocess.run(["ip", "netns", "exec", name, "nft", rule], check=True)
        for switch in ("ip_forward=1", "conf.all.rp_filter=0", "conf.default.rp_filter=0"):
            sysctl = ["sysctl", "-qw", f"net.ipv4.{switch}"]
            subprocess.run(["ip", "netns", "exec", name, *sysctl], check=True)
        return name

    def street(self, where: str, name: str) -> None:
        ip("-n", where, "link", "add", name, "type", "bridge")
        ip("-n", where, "link", "set", name, "up")

    def wire(self, where: str, bridge: str, to: str, called: str) -> None:
        self.wires += 1
        end = f"w{self.wires}"
        ip("link", "add", end, "netns", where, "type", "veth", "peer", "name", called, "netns", to)
        ip("-n", where, "link", "set", end, "master", bridge)
        ip("-n", where, "link", "set", end, "up")
        ip("-n", to, "link", "set", called, "up")

    def router(self, who: str, kind: object, wan: tuple[str, str], address: str, lan: str) -> str:
        name = self.space(f"r-{who}")
        self.wire(*wan, name, "wan")
        self.street(name, "lan")
        ip("-n", name, "addr", "add", f"{address}/24", "dev", "wan")
        ip("-n", name, "addr", "add", f"{lan}.1/24", "dev", "lan")
        gateway = address.rsplit(".", 1)[0] + ".1"
        if not address.startswith(INTERNET):
            ip("-n", name, "route", "add", "default", "via", gateway)
        ways = [
            ["rule", "add", "pref", "10", "iif", "lan", "table", "100"],
            ["rule", "add", "pref", "20", "table", "local"],
            ["rule", "del", "pref", "0", "table", "local"],
            ["route", "add", "default", "dev", "tun0", "table", "100"],
            ["route", "add", f"{lan}.0/24", "dev", "lan", "table", "100"],
            ["route", "add", "local", f"{lan}.1", "dev", "lan", "table", "100"],
        ]
        command = [sys.executable, str(HERE / "router.py"), json.dumps(kind), address]
        router = subprocess.Popen(
            ["ip", "netns", "exec", name, *command, json.dumps(ways)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert router.stdout is not None
        json.loads(router.stdout.readline())
        self.routers[who] = router
        return name

    def person(self, who: str, home: str, lan: str) -> None:
        name = self.space(who)
        self.wire(home, "lan", name, "eth")
        ip("-n", name, "addr", "add", f"{lan}.{PEOPLE[who]}/24", "dev", "eth")
        ip("-n", name, "route", "add", "default", "via", f"{lan}.1")

    def build(self) -> None:
        internet = self.space("internet")
        self.street(internet, "street")
        for number in range(1, NODES + 1):
            ip("-n", internet, "addr", "add", f"{INTERNET}.{number}/24", "dev", "street")
        street = (internet, "street")
        if provider := self.homes.get("provider"):
            shared = self.router("provider", provider, street, f"{INTERNET}.150", "100.64.0")
            street = (shared, "lan")
        for place, who in enumerate(PEOPLE):
            home = self.homes[who]
            if home == "with ada":
                self.person(who, f"{self.name}-r-ada", "192.168.1")
                continue
            behind = street
            address = f"{'100.64.0' if provider else INTERNET}.{100 + 100 * place}"
            if outer := home.get("outer"):
                behind = (self.router(f"outer-{who}", outer, street, address, "192.168.0"), "lan")
                address = "192.168.0.2"
            self.person(who, self.router(who, home, behind, address, "192.168.1"), "192.168.1")
        self.nodes = subprocess.Popen(
            ["ip", "netns", "exec", internet, "node", str(HERE / "nodes.cjs"), str(self.folder)]
            + [INTERNET, str(NODES)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert self.nodes.stdout is not None
        if self.nodes.stdout.readline().strip() != "ready":
            raise RuntimeError("the nodes of the private DHT did not start")

    def run(self) -> None:
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            order = json.loads(line)
            router = self.routers[order.pop("router")]
            assert router.stdin is not None and router.stdout is not None
            router.stdin.write(json.dumps(order) + "\n")
            router.stdin.flush()
            print(router.stdout.readline().strip(), flush=True)

    def clear(self) -> None:
        for name in reversed(self.spaces):
            running = subprocess.run(
                ["ip", "netns", "pids", name], capture_output=True, text=True, check=False
            )
            for process in running.stdout.split():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(process), signal.SIGKILL)
            subprocess.run(["ip", "netns", "del", name], check=False)


def in_linux(path: str) -> str:
    drive = re.fullmatch(r"([A-Za-z]):[\\/](.*)", path)
    if drive is None:
        return path
    return f"/mnt/{drive[1].lower()}/" + drive[2].replace("\\", "/")


def enter(name: str, who: str, folder: Path, helper: str, arguments: list[str]) -> int:
    if helper == "node":
        command = ["node", str(HERE / "node_helper.cjs"), str(folder), FIRST_NODE, *arguments]
    else:
        command = [str(folder / "helpers" / helper), "--bootstrap", FIRST_NODE, *arguments]
    first = json.loads(sys.stdin.buffer.readline() or b"{}")
    if "grants" in first:
        first["grants"] = in_linux(first["grants"])
    child = subprocess.Popen(
        ["ip", "netns", "exec", f"{name}-{who}", *command], stdin=subprocess.PIPE
    )
    assert child.stdin is not None
    with contextlib.suppress(BrokenPipeError):
        child.stdin.write(json.dumps(first).encode() + b"\n")
        child.stdin.flush()
        for line in sys.stdin.buffer:
            child.stdin.write(line)
            child.stdin.flush()
        child.stdin.close()
    return child.wait()


def main() -> int:
    if sys.argv[1] == "--enter":
        name, who, folder, helper, *arguments = sys.argv[2:]
        return enter(name, who, Path(folder), helper, arguments)
    for ending in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(ending, lambda *_: sys.exit(1))
    lab = Lab(sys.argv[1], Path(sys.argv[2]), json.loads(sys.argv[3]))
    try:
        lab.build()
        lab.run()
    finally:
        lab.clear()
    return 0


if __name__ == "__main__":
    sys.exit(main())
