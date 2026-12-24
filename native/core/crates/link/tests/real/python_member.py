from __future__ import annotations

import asyncio
import json
import sys
import threading

from puripuly_heart.app import p2p_transport
from puripuly_heart.app.services.peer_sharing import _SharingRun
from puripuly_heart.core.peer_sharing.contracts import RoomObservation, SourceUnit
from puripuly_heart.core.peer_sharing.session import SharingSession


def say(*words: object) -> None:
    print(json.dumps(words, ensure_ascii=False), flush=True)


class Receiver:
    can_receive = True

    def set_scope(self, session: str | None, generation: int, direct: bool) -> None:
        say("direct", direct)

    def admit(self, original: object) -> bool:
        say("heard", original.unit.text)
        return True


class Sender:
    ready = True

    def set_scope(self, scope: str | None) -> None:
        self.scope = scope

    def set_dispatch_active(self, active: bool) -> None:
        pass


async def main(own: str, helper: list[str]) -> None:
    p2p_transport._bundled_command = lambda: tuple(helper)
    p2p_transport.network_snapshot = lambda: frozenset({("test", "loopback")})
    session = SharingSession()
    run = _SharingRun(session, Receiver())
    run.sender = Sender()
    await run.transport.start()
    run.watching = True
    run.apply(session.enable_auto())
    ticking = asyncio.create_task(run.tick())
    lines: asyncio.Queue[str] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def read() -> None:
        for line in sys.stdin:
            loop.call_soon_threadsafe(lines.put_nowait, line)
        loop.call_soon_threadsafe(lines.put_nowait, '["stop"]')

    threading.Thread(target=read, daemon=True).start()
    spoken = 0
    while True:
        match json.loads(await lines.get()):
            case ["room", instance, members]:
                run.room(RoomObservation(instance, frozenset(members), own, True), True)
            case ["say", text]:
                spoken += 1
                unit = SourceUnit(str(spoken), text, 0.25, "decay", 0.5, False)
                run._publish(run.sender.scope, unit)
            case ["stop"]:
                break
    run.apply(session.stop())
    ticking.cancel()
    await run.transport.stop()


asyncio.run(main(sys.argv[1], json.loads(sys.argv[2])))
