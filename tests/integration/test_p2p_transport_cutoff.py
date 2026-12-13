from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack

import psutil

from puripuly_heart.app import p2p_transport
from tests.integration.p2p_fixture import until
from tests.integration.test_p2p_runtime import private_dht


async def test_suspended_helper_cannot_flush_revoked_recipient_after_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(
        p2p_transport, "network_snapshot", lambda: frozenset({("test", "loopback")})
    )
    topic = os.urandom(32)
    keys = {}
    links = {name: {} for name in "ABC"}
    lost = {name: [] for name in "ABC"}
    received = {name: [] for name in "ABC"}
    hosts = {}
    async with private_dht(tmp_path, monkeypatch) as pid_file, AsyncExitStack() as stack:
        for name in "ABC":
            host = p2p_transport.P2PTransport(
                on_local_key=lambda key, name=name: keys.update({name: key}),
                on_connect=lambda link, key, binding, name=name: links[name].update(
                    {key: (link, binding)}
                ),
                on_disconnect=lost[name].append,
                on_frame=lambda link, data, name=name: received[name].append((link, data)),
            )
            hosts[name] = host
            stack.push_async_callback(host.stop)
            host.set_topic(topic)
            await host.start()
        await until(lambda: all(len(edges) == 2 for edges in links.values()), "private Noise mesh")
        sender = hosts["A"]
        to_b, _ = links["A"][keys["B"]]
        to_c, binding = links["A"][keys["C"]]
        at_b, _ = links["B"][keys["A"]]
        at_c, same_binding = links["C"][keys["A"]]
        assert binding == same_binding
        assert sender.send(to_b, b"before")
        await until(lambda: received["B"] == [(at_b, b"before")], "first authorized handoff")

        proc = sender._proc
        assert proc is not None
        owned = {int(pid) for pid in pid_file.read_text().splitlines()}
        grant_dirs = [host._grant_dir for host in hosts.values()]
        assert proc.pid in owned
        helper = psutil.Process(proc.pid)
        helper.suspend()
        try:
            assert sender.send(to_b, b"revoked")
            await asyncio.sleep(0)
            sender.cutoff(to_b)
            assert lost["A"] == [to_b]
            assert not sender.send(to_b, b"late")
            assert sender.send(to_c, b"current")
        finally:
            helper.resume()
        await until(lambda: received["C"] == [(at_c, b"current")], "uninterrupted C delivery")
        await until(lambda: at_b in lost["B"], "retired B stream closed at destination")
        assert received["B"] == [(at_b, b"before")]
        assert lost["C"] == [] and links["C"][keys["A"]] == (at_c, binding)
        assert sender._proc is proc
    assert all(not psutil.pid_exists(pid) for pid in owned)
    assert all(directory is not None and not directory.exists() for directory in grant_dirs)
