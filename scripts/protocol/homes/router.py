"""A home router for UDP, run inside its own network namespace by lab.py.

What it does to a packet is written here and not left to the kernel, because routers differ in
exactly this: which outside port a connection gets, who may answer on it, how long it is
remembered, and whether two people behind it reach each other through the outside address.

It takes orders on standard input, one JSON object per line, and answers each with one line:
{"cable": false}         the internet side is unplugged, true plugs it in again
{"address": "5.5.5.77"}  the provider gave it another address
{"report": true}         what went through since the last report
"""

from __future__ import annotations

import fcntl
import json
import os
import random
import selectors
import socket
import struct
import subprocess
import sys
import time

TUN = "/dev/net/tun"
TUNSETIFF = 0x400454CA
IFF_TUN = 0x0001
IFF_NO_PI = 0x1000
UDP = 17
LARGEST = 65_535

type Address = tuple[str, int]


def checksum(header: bytes) -> int:
    total = sum(struct.unpack(f"!{len(header) // 2}H", header))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return ~total & 0xFFFF


def packet(source: Address, target: Address, body: bytes) -> bytes:
    length = 28 + len(body)
    addresses = socket.inet_aton(source[0]) + socket.inet_aton(target[0])
    header = struct.pack("!BBHHHBBH", 0x45, 0, length, 0, 0x4000, 64, UDP, 0) + addresses
    header = header[:10] + struct.pack("!H", checksum(header)) + header[12:]
    return header + struct.pack("!HHHH", source[1], target[1], 8 + len(body), 0) + body


class Opening:
    """One outside port and the people who were written to through it."""

    def __init__(self, inside: Address, outside: socket.socket) -> None:
        self.inside = inside
        self.outside = outside
        self.written: dict[Address, float] = {}


class Router:
    def __init__(self, kind: dict[str, object], address: str) -> None:
        self.random_ports = kind["ports"] == "random"
        self.hairpin = bool(kind["hairpin"])
        self.forgets = float(kind["forgets"])
        self.address = address
        self.cable = True
        self.openings: dict[object, Opening] = {}
        self.selector = selectors.DefaultSelector()
        self.tun = os.open(TUN, os.O_RDWR | os.O_NONBLOCK)
        fcntl.ioctl(self.tun, TUNSETIFF, struct.pack("16sH", b"tun0", IFF_TUN | IFF_NO_PI))
        self.clear_report()

    def clear_report(self) -> None:
        self.sent = 0
        self.refused = 0
        self.last_sent: float | None = None
        self.inside: set[str] = set()
        self.reached: set[str] = set()
        self.strange: set[str] = set()

    def open(self, inside: Address) -> Opening:
        outside = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        outside.setblocking(False)
        wanted = [] if self.random_ports else [inside[1]]
        for port in [*wanted, *(random.randrange(20_000, 60_000) for _ in range(50))]:
            try:
                outside.bind((self.address, port))
                break
            except OSError:
                continue
        opening = Opening(inside, outside)
        self.selector.register(outside, selectors.EVENT_READ, opening)
        return opening

    def close(self, name: object) -> None:
        opening = self.openings.pop(name)
        self.selector.unregister(opening.outside)
        opening.outside.close()

    def forget(self) -> None:
        now = time.monotonic()
        for name, opening in list(self.openings.items()):
            opening.written = {
                who: at for who, at in opening.written.items() if now - at < self.forgets
            }
            if not opening.written:
                self.close(name)

    def outward(self, data: bytes) -> None:
        if len(data) < 28 or data[0] >> 4 != 4:
            return
        start = (data[0] & 0x0F) * 4
        target_ip = socket.inet_ntoa(data[16:20])
        if data[9] != UDP:
            self.strange.add(f"protocol {data[9]} to {target_ip}")
            return
        source_port, target_port, length = struct.unpack("!HHH", data[start : start + 6])
        inside = (socket.inet_ntoa(data[12:16]), source_port)
        target = (target_ip, target_port)
        self.inside.add(inside[0])
        self.sent += 1
        self.last_sent = time.monotonic()
        self.reached.add(target_ip)
        if not self.cable or (target_ip == self.address and not self.hairpin):
            return
        name = (inside, target) if self.random_ports else inside
        opening = self.openings.get(name)
        if opening is None:
            opening = self.openings[name] = self.open(inside)
        opening.written[target] = time.monotonic()
        try:
            opening.outside.sendto(data[start + 8 : start + length], target)
        except OSError:
            self.refused += 1

    def inward(self, opening: Opening) -> None:
        try:
            body, source = opening.outside.recvfrom(LARGEST)
        except OSError:
            return
        written = opening.written.get(source)
        if not self.cable or written is None or time.monotonic() - written >= self.forgets:
            self.refused += 1
            return
        os.write(self.tun, packet(source, opening.inside, body))

    def obey(self, order: dict[str, object]) -> dict[str, object]:
        if "cable" in order:
            self.cable = bool(order["cable"])
        if "address" in order:
            for name in list(self.openings):
                self.close(name)
            new = str(order["address"])
            for act, address in (("del", self.address), ("add", new)):
                subprocess.run(["ip", "addr", act, f"{address}/24", "dev", "wan"], check=True)
            if order.get("way"):
                way = ["ip", "route", "replace", "default", "via", str(order["way"])]
                subprocess.run(way, check=True)
            self.address = new
        report = {
            "sent": self.sent,
            "refused": self.refused,
            "quiet_for": None if self.last_sent is None else time.monotonic() - self.last_sent,
            "inside": sorted(self.inside),
            "reached": sorted(self.reached),
            "strange": sorted(self.strange),
        }
        if "report" in order:
            self.clear_report()
        return report

    def run(self) -> None:
        self.selector.register(self.tun, selectors.EVENT_READ, "tun")
        self.selector.register(sys.stdin, selectors.EVENT_READ, "orders")
        print(json.dumps({"ready": True}), flush=True)
        while True:
            for key, _ in self.selector.select(timeout=1.0):
                if key.data == "tun":
                    self.outward(os.read(self.tun, LARGEST))
                elif key.data == "orders":
                    line = sys.stdin.readline()
                    if not line:
                        return
                    print(json.dumps(self.obey(json.loads(line))), flush=True)
                elif key.fileobj.fileno() != -1:
                    self.inward(key.data)
            self.forget()


if __name__ == "__main__":
    router = Router(json.loads(sys.argv[1]), sys.argv[2])
    if len(sys.argv) > 3:
        subprocess.run(["ip", "link", "set", "tun0", "up"], check=True)
        for words in json.loads(sys.argv[3]):
            subprocess.run(["ip", *words], check=True)
    router.run()
