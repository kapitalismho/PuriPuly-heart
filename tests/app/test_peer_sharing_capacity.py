from __future__ import annotations

import hashlib
import json

from puripuly_heart.app.services.peer_sharing import _SharingRun
from puripuly_heart.core.peer_sharing.session import Original, Outbound
from tests.core.test_peer_caption_lifecycle import idle, turn_loop
from tests.core.test_peer_sharing_receiver import route
from tests.core.test_peer_sharing_session import Network, key, unit


class ReceiverNetwork(Network):
    def __init__(self, receiver, monkeypatch):
        super().__init__("abc")
        self.run = _SharingRun(self.clients["b"], receiver)
        self.link_ids = {"a": 1, "c": 2}
        monkeypatch.setattr(self.run.transport, "send", self.send)

    def send(self, link, data, *, sensitive):
        peer = next(name for name, link_id in self.link_ids.items() if link_id == link)
        super().enqueue("b", [Outbound(key(peer), json.loads(data))])
        return True

    def enqueue(self, name, events):
        if name == "b":
            self.run.apply(events)
        else:
            super().enqueue(name, events)

    def deliver(self, source, dest, frame):
        if dest == "b":
            self.run._frame(self.link_ids[source], json.dumps(frame).encode())
        else:
            super().deliver(source, dest, frame)

    def connect(self, a, b):
        if "b" not in (a, b):
            return super().connect(a, b)
        peer = a if b == "b" else b
        self.links += 1
        binding = hashlib.sha512(str(self.links).encode()).digest()
        self.run._connect(self.link_ids[peer], bytes.fromhex(key(peer)), binding)
        self.enqueue(peer, self.clients[peer].connected(key("b"), binding.hex()))
        self.flush()


async def test_saturated_listener_drains_and_reopens_without_revoking_its_own_source(monkeypatch):
    limits = {"max_requests": 1, "max_shared_waiting": 1}
    async with route(caption_limits=limits) as (receiver, _, harness, backend, events, _clock):
        lab = ReceiverNetwork(receiver, monkeypatch)
        lab.auto("abc")
        a, b, c = lab.clients.values()
        assert receiver.direct and b.direct
        scope = b.scope
        backend.block = True

        queued = a.publish(a.scope, unit("q", "later", gemini=True))
        packet = next(e.frame for e in queued if isinstance(e, Outbound) and e.peer == key("b"))
        offered = b.receive(key("a"), packet)
        assert any(isinstance(e, Original) for e in offered)
        lab.say("a", unit("first", "first", gemini=True))
        assert receiver.direct and b.direct
        lab.enqueue("c", c.publish(c.scope, unit("second", "second", gemini=True)))
        lab.flush()
        lab.run.apply(offered)
        lab.deliver("a", "b", packet)
        await turn_loop()
        assert [request.text for request in backend.calls] == ["first"]
        assert [e.text for e in harness.peer_runtime.translation_history] == ["first", "second"]
        assert not receiver.direct and not b.direct and a.direct and c.direct
        assert b.scope == scope and b.ready and b.can_publish
        lab.say("b", unit("reverse", "reverse", gemini=True))
        assert [n for n, o in lab.originals if o.unit.unit_id == "reverse"] == ["a", "c"]
        lab.say("a", unit("fallback", "fallback", gemini=True))
        assert [dest for _, dest, e in lab.wire if e.frame.get("id") == "fallback"] == ["c"]

        lab.step(3)
        assert not receiver.direct and not b.direct
        backend.completions[0].set_result(None)
        await turn_loop()
        assert [request.text for request in backend.calls] == ["first", "second"]
        lab.step(4)
        assert b.direct and receiver.direct and b.scope == scope
        backend.completions[1].set_result(None)
        await receiver.drain_direct()
        await idle(harness)
        assert [e.source_text for e in events if e.type == "translation_final"] == [
            "first",
            "second",
        ]
        backend.block = False
        lab.deliver("a", "b", packet)
        retransmit = {**packet, "generation": b.generation}
        lab.deliver("a", "b", retransmit)
        lab.deliver("a", "b", retransmit)
        await receiver.drain_direct()
        await idle(harness)
        lab.say("c", unit("fresh", "fresh native", gemini=True))
        await receiver.drain_direct()
        await idle(harness)
        expected = ["first", "second", "later", "fresh native"]
        assert [request.text for request in backend.calls] == expected
        assert [e.source_text for e in events if e.type == "translation_final"] == expected
