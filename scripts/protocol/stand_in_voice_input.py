"""Takes the place of the process that watches the hand at the wrist for a voice command.

PURIPULY_STAND_IN_VOICE_INPUT names it as a JSON array; the core adds --session, --hand and
--actions as for its own program. It writes every tap on the hand it is asked for to
PURIPULY_STAND_IN_VOICE_INPUT_SHOWN and does what the user does, one line each, as
PURIPULY_STAND_IN_VOICE_INPUT_ACTS gets longer:

hold       reach for the wrist and hold the trigger
release    let go
brush      come near without meaning it
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

LOOK_AGAIN_SECONDS = 0.02
MEANT_SECONDS = 0.1


class Wrist:
    def __init__(self, session: str) -> None:
        self._session = session
        self._began = time.perf_counter_ns()
        self._seq = 0
        self._epoch = 0
        self._turn = 0

    def tell(self, kind: str, **more: object) -> None:
        self._seq += 1
        frame = {
            "v": 1,
            "session": self._session,
            "seq": self._seq,
            "ms": (time.perf_counter_ns() - self._began) // 1_000_000,
            "epoch": self._epoch,
            "turn": self._turn,
            "kind": kind,
            **more,
        }
        sys.stdout.write(json.dumps(frame) + "\n")
        sys.stdout.flush()

    def start(self) -> None:
        self.tell("started", clock_ms=time.perf_counter_ns() // 1_000_000)
        self._epoch = 1
        self.tell("rearmed")

    def do(self, act: str) -> None:
        if act == "release":
            self.tell("released")
            self.tell("rearmed")
            return
        self._turn += 1
        self.tell("candidate")
        time.sleep(MEANT_SECONDS)
        if act == "hold":
            self.tell("admitted")
        else:
            self.tell("cancelled", reason="brush")
            self.tell("rearmed")


def lines(path: Path) -> list[str]:
    with suppress(FileNotFoundError):
        return path.read_text(encoding="utf-8").split()
    return []


def follow_user(wrist: Wrist, acts: Path, done: int) -> None:
    while True:
        time.sleep(LOOK_AGAIN_SECONDS)
        for act in lines(acts)[done:]:
            done += 1
            wrist.do(act)


def main() -> None:
    shown = Path(os.environ["PURIPULY_STAND_IN_VOICE_INPUT_SHOWN"])
    acts = Path(os.environ["PURIPULY_STAND_IN_VOICE_INPUT_ACTS"])
    wrist = Wrist(sys.argv[sys.argv.index("--session") + 1])
    done = len(lines(acts))
    wrist.start()
    threading.Thread(target=follow_user, args=(wrist, acts, done), daemon=True).start()
    for line in sys.stdin:
        with shown.open("a", encoding="utf-8") as sink:
            sink.write(line)


if __name__ == "__main__":
    main()
