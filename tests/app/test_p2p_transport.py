from __future__ import annotations

import asyncio
import socket
import sys
import threading
from contextlib import asynccontextmanager

import pytest

from puripuly_heart.app import p2p_transport as transport
from puripuly_heart.app.p2p_transport_process import network_snapshot

_HELPER = """\
import base64, hashlib, json, os, sys, time
from pathlib import Path
root = Path(sys.argv[1])
mode = sys.argv[2]

def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)

def payload(text):
    return base64.b64encode(text.encode()).decode()

def connected(link):
    emit('connected', link=link, key='a1'*32, handshake=os.urandom(64).hex())

start = json.loads(sys.stdin.readline())
assert start['op'] == 'init'
grants = Path(start['grants'])
assert not set(os.environ).difference({'SYSTEMROOT', 'SystemRoot', 'WINDIR', 'windir', 'LC_CTYPE'})
emit('identity', key=hashlib.sha256(bytes.fromhex(start['seed'])).hexdigest())
emit('bootstrapped')
emit('listening')
link = 0
for line in sys.stdin:
    row = json.loads(line)
    op = row['op']
    if op == 'stop':
        sys.exit(0)
    if op == 'topic':
        if row['topic'] is not None and not link:
            link = 1
            connected(link)
            if mode == 'two':
                emit('connected', link=2, key='a2'*32, handshake=os.urandom(64).hex())
    if op == 'drop':
        dropped = row['link']
        emit('disconnected', link=dropped)
        if mode != 'two':
            link += 1
            connected(link)
    if op in ('send', 'control') and (row['link'] == link or mode == 'two'):
        wire = row['link']
        if row['body'] == payload('hold'):
            emit('frame', link=wire, body=payload('handoff pending'))
            if mode in ('content', 'two'):
                while not (root/'release').exists():
                    time.sleep(.005)
                if (grants/str(row['grant'])).exists():
                    (root/'stale-delivery').touch()
            continue
        if row['body'] == payload('crash'):
            sys.exit(81)
        if op == 'send' and not (grants/str(row['grant'])).exists():
            continue
        emit('sent', link=wire)
        emit('frame', link=wire, body=row['body'])
"""


@asynccontextmanager
async def _owner(tmp_path, monkeypatch, mode):
    helper = tmp_path / "helper.py"
    helper.write_text(_HELPER, encoding="utf-8")
    monkeypatch.setattr(
        transport, "_bundled_command", lambda: (sys.executable, str(helper), str(tmp_path), mode)
    )
    monkeypatch.setattr(transport, "_RETRY_DELAYS", (0.01,))
    monkeypatch.setattr(transport, "_REBIND_DELAY", 0.01)
    monkeypatch.setattr(transport, "_NETWORK_SAMPLE", 0.01)
    monkeypatch.setattr(transport, "_TICK", 0.01)
    monkeypatch.setenv("NODE_OPTIONS", "--require=forbidden")
    network = {("test", "1")}
    monkeypatch.setattr(transport, "network_snapshot", lambda: frozenset(network))
    keys = []
    connections = asyncio.Queue()
    disconnected = []
    frames = asyncio.Queue()
    owner = transport.P2PTransport(
        on_local_key=keys.append,
        on_connect=lambda link, key, handshake: connections.put_nowait((link, key, handshake)),
        on_frame=lambda link, body: frames.put_nowait((link, body)),
        on_disconnect=disconnected.append,
    )
    owner.set_topic(b"a" * 32)
    try:
        async with asyncio.timeout(5):
            await owner.start()
            yield owner, keys, connections, disconnected, frames, network
    finally:
        await asyncio.wait_for(owner.stop(), 3)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows adapter table")
def test_network_snapshot_lists_the_addresses_of_every_connected_adapter():
    psutil = pytest.importorskip("psutil")
    interfaces = psutil.net_if_stats()
    expected = {
        (name, entry.address)
        for name, entries in psutil.net_if_addrs().items()
        if name in interfaces and interfaces[name].isup
        for entry in entries
        if entry.family in {socket.AF_INET, socket.AF_INET6}
    }
    assert expected
    assert network_snapshot() == expected


async def test_slow_network_check_does_not_hold_back_messages(tmp_path, monkeypatch):
    async with _owner(tmp_path, monkeypatch, "content") as (owner, _, connected, _, frames, _):
        link, _, _ = await connected.get()
        checking, release = threading.Event(), threading.Event()

        def slow_snapshot():
            checking.set()
            release.wait(3)
            return frozenset({("test", "1")})

        monkeypatch.setattr(transport, "network_snapshot", slow_snapshot)
        try:
            assert await asyncio.to_thread(checking.wait, 1)
            assert owner.send(link, b"while checking")
            assert await asyncio.wait_for(frames.get(), 1) == (link, b"while checking")
            assert not release.is_set()
        finally:
            release.set()


@pytest.mark.parametrize("mode", ["content", "two"])
async def test_cutoff_cancels_unflushed_handoff_before_releasing_old_helper(
    tmp_path, monkeypatch, mode
):
    async with _owner(tmp_path, monkeypatch, mode) as (owner, keys, connected, lost, frames, _):
        old, remote, old_handshake = await connected.get()
        assert owner.send(old, b"hold")
        assert await frames.get() == (old, b"handoff pending")
        if mode == "two":
            other, _, _ = await connected.get()
            owner.cutoff(other)
            assert not lost
            owner.cutoff(old)
            assert lost == [old]
            assert not owner.send(old, b"late")
            (tmp_path / "release").touch()
            assert owner.send(other, b"fresh")
            assert await frames.get() == (other, b"fresh")
            assert lost == [old] and len(keys) == 1
        else:
            owner.set_topic(b"b" * 32)
            assert lost == [old]
            assert not owner.send(old, b"late")
            (tmp_path / "release").touch()
            fresh, same_remote, new_handshake = await connected.get()
            assert old != fresh and old_handshake != new_handshake and same_remote == remote
            assert len(keys) == 2 and keys[0] == keys[1]
            assert owner.send(fresh, b"fresh")
            assert await frames.get() == (fresh, b"fresh")
    assert not (tmp_path / "stale-delivery").exists()


async def test_control_handoff_preserves_link_but_overflow_fails_closed(tmp_path, monkeypatch):
    async with _owner(tmp_path, monkeypatch, "control") as (owner, _, connected, lost, frames, _):
        link, _, _ = await connected.get()
        assert owner.send(link, b"hold", sensitive=False)
        assert await frames.get() == (link, b"handoff pending")
        owner.cutoff()
        owner.set_topic(None)
        assert owner.send(link, b"withdraw", sensitive=False)
        owner.set_topic(b"b" * 32)
        assert not lost
        for _ in range(transport._MAX_PENDING - 2):
            assert owner.send(link, b"hold", sensitive=False)
        assert not owner.send(link, b"overflow")
        assert lost == [link]
        assert not owner.send(link, b"heartbeat after failed original")
        fresh, _, _ = await connected.get()
        assert fresh != link and owner.send(fresh, b"fresh")
        assert await frames.get() == (fresh, b"fresh")


async def test_loop_network_change_and_crash_rejoin_without_redirecting_old_ids(
    tmp_path, monkeypatch
):
    async with _owner(tmp_path, monkeypatch, "control") as (
        owner,
        keys,
        connected,
        lost,
        frames,
        network,
    ):
        first, _, _ = await connected.get()
        network.add(("test", "2"))
        second, _, _ = await connected.get()
        assert lost == [first] and not owner.send(first, b"late")
        assert owner.send(second, b"crash")
        third, _, _ = await connected.get()
        assert lost == [first, second] and not owner.send(second, b"late")
        assert len({first, second, third}) == 3 and len(keys) == 3 and len(set(keys)) == 1
        sample = b"a" * transport.MAX_FRAME_BYTES
        assert owner.send(third, sample)
        assert await frames.get() == (third, sample)
        assert not owner.send(third, sample + b"!") and lost[-1] == third
