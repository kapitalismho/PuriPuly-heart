"""Takes the place of a caption renderer on standard input and output and writes down every scene.

replay.py names it in PURIPULY_STAND_IN_RENDERER, a JSON list of the program and its arguments. A
core that talks to its renderers this way starts it instead of either of them.
"""

from __future__ import annotations

import json
import os
import sys


def say(kind: str, **details: object) -> None:
    print(json.dumps({"type": kind, **details}), flush=True)


def main() -> None:
    start = json.loads(sys.stdin.buffer.readline() or "null")
    if start is None:
        return
    if start["type"] != "start":
        raise ValueError(f"expected start, not {start['type']}")
    ready = False
    with open(os.environ["PURIPULY_STAND_IN_SCENES"], "a", encoding="utf-8", newline="\n") as shown:
        for line in sys.stdin.buffer:
            message = json.loads(line)
            kind = message.pop("type")
            if kind == "scene":
                shown.write(json.dumps(message, ensure_ascii=False) + "\n")
                shown.flush()
                if not ready:
                    ready = True
                    say("ready")
                say("applied", scene=message["number"])
            elif kind == "interaction":
                say("interaction", mode=message["mode"])
            elif kind not in ("notice", "clear_notice", "bounds", "look"):
                raise ValueError(f"unexpected message {kind}")


if __name__ == "__main__":
    main()
