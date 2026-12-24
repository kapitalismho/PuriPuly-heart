"""Write how the Python app reads VRChat's log to protocol/values/scene.

python scripts/protocol/export_scene.py            write every file
python scripts/protocol/export_scene.py --check    compare with the files already there

lines.json       log lines, and orders of them with the crowd and the room after each line;
                 the step -1 is the quiet moment after which a count is trusted
selection.json   log files of one start of VRChat, and the one Python reads
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/scene"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

WORLD = "wrld_12345678-1234-4234-8234-123456789012"
OTHER = "wrld_87654321-1234-4234-8234-123456789012"
USERS = [f"usr_{digit * 8}-1111-4111-8111-{digit * 12}" for digit in "123"]
STAMP = "2026.09.07 01:48:58 Debug      -  "
QUIET = -1


def access(kind: str) -> str:
    return f"{kind}({USERS[0]})"


INSTANCES = (
    f"{WORLD}:12345~{access('private')}~canRequestInvite~region(jp)~nonce(ab_C-9)",
    f"{WORLD}:12345~{access('friends')}~region(eu)",
    f"{WORLD}:12345~{access('friends')}~canRequestInvite",
    f"{WORLD}:12345~{access('hidden')}~{access('hidden')}",
    f"{WORLD}:12345~{access('private')}~region(jp)~region(eu)",
    f"{WORLD}:12345~{access('private')}~strict",
    f"{WORLD}:12345~group(grp_1)~groupAccessType(plus)~region(us)",
    f"{WORLD}:12345",
    f"{OTHER}:777~region(jp)~{access('hidden')}",
    f"{WORLD}:abc",
    "wrld_short:12345",
    f"{WORLD}:12345~{access('private')} ",
)
ORDINARY = (
    "Entering Room: Testville",
    f"Joining {INSTANCES[0]}",
    f"Joining {INSTANCES[8]}",
    f"OnPlayerJoined Self ({USERS[0]})",
    f"OnPlayerJoined Peer ({USERS[1]})",
    f"OnPlayerJoined Third (one) ({USERS[2]})",
    f"OnPlayerLeft Peer ({USERS[1]})",
    f"OnPlayerLeft Third (one) ({USERS[2]})",
    'Initialized PlayerAPI "Self" is local',
    'Initialized PlayerAPI "Peer" is remote',
    "OnLeftRoom",
    f"Performing post login checks for Self ({USERS[0]})",
)
RARE = (
    *(f"Joining {instance}" for instance in INSTANCES),
    f"OnPlayerJoined Self ({USERS[1]})",
    f"OnPlayerJoined Peer ({USERS[0]})",
    f"OnPlayerJoined   Padded name\x1f ({USERS[1]})",
    f"OnPlayerJoined   ({USERS[2]})",
    f"OnPlayerJoined  ({USERS[2]})",
    f"OnPlayerJoined Bro\ufffdken ({USERS[2]})",
    "OnPlayerJoined Guest (usr_guest-1)",
    "OnPlayerJoined Nobody",
    "OnPlayerJoined Nobody (usr_)",
    f"OnPlayerJoined Nobody ({USERS[0]}) ",
    f"OnPlayerJoinedLate Peer ({USERS[1]})",
    f"OnPlayerLeft Self ({USERS[0]})",
    f"OnPlayerLeft Anyone ({USERS[2]})",
    "OnPlayerLeft Nobody",
    "OnPlayerLeftish",
    "OnPlayerLeftRoom",
    "OnPlayerLeftRoom now",
    "OnLeftRoom now",
    'Initialized PlayerAPI "Peer" is local',
    'Initialized PlayerAPI "" is local',
    'Initialized PlayerAPI "Self" is local now',
    "Joining wrld",
    "Joining or Creating Room: Testville",
    f"post LOGIN checks for Self ({USERS[0]})",
    f"Performing post login checks for Peer ({USERS[1]})",
    "Performing post login checks for Nobody",
)
PLAIN = (
    "",
    "OnPlayerJoined without a time",
    f"2026.09.07 01:49:00 Debug      -  [UdonBehaviour] OnPlayerJoined X ({USERS[2]})",
    f"2026.09.07 01:49:00 Info       -  [Behaviour] OnPlayerJoined X ({USERS[2]})",
    f"2026.9.7 01:49:00 Log -  [Behaviour] OnPlayerJoined X ({USERS[2]})",
    f"2026.09.07 01:49:00 Warning -\t[Behaviour]OnPlayerJoined Tight ({USERS[2]})",
    f"2026.09.07 01:49:00 Error -  [Behaviour]  OnPlayerJoined Wide ({USERS[2]})",
)


def written_lines() -> list[str]:
    behaviour = [f"{STAMP}[Behaviour] {payload}" for payload in ORDINARY + RARE]
    return behaviour + list(PLAIN)


def orders(count: int) -> list[list[int]]:
    ordinary = list(range(len(ORDINARY)))
    calm = [1, 0, 3, 4, 8, QUIET]
    chance = random.Random(720)
    found = [
        calm,
        [11, *calm, 5, 6, QUIET, 7, 10, 3, 8, QUIET],
        [*calm, 2, 0, 3, 8, QUIET],
        [0, 1, 3, 8, QUIET, 6],
        [1, 0, 8, 3, QUIET, 6, QUIET],
    ]
    for line in range(count):
        found.append([1, 0, 3, 4, 8, QUIET, line, 5, QUIET])
        found.append([line, 1, line, 0, 3, line, 8, QUIET])
    for _ in range(150):
        order = list(calm[: chance.randrange(7)])
        for _ in range(chance.randrange(6, 24)):
            kind = chance.random()
            if kind < 0.7:
                order.append(chance.choice(ordinary))
            elif kind < 0.85:
                order.append(QUIET)
            else:
                order.append(chance.randrange(count))
        found.append(order)
    return found


def lines() -> dict[str, Any]:
    from puripuly_heart.core.vrchat_scene_parser import parse_vrchat_scene_line
    from puripuly_heart.core.vrchat_scene_tracker import (
        VrchatRoomTracker,
        VrchatScenePresenceTracker,
    )

    texts = written_lines()
    rooms: list[dict[str, Any]] = []
    runs = []
    for order in orders(len(texts)):
        crowd, room = VrchatScenePresenceTracker(), VrchatRoomTracker()
        crowds, seen = [], []
        for step in order:
            if step == QUIET:
                crowd.settle_if_quiet()
            else:
                event = parse_vrchat_scene_line(texts[step])
                if event is not None:
                    crowd.on_event(event)
                event = parse_vrchat_scene_line(texts[step], include_room=True)
                if event is not None:
                    room.on_event(event)
            snapshot = crowd.snapshot()
            crowds.append(snapshot.participant_count or snapshot.status)
            found = room.observation()
            if found is None:
                seen.append(None)
                continue
            shown = {
                "instance": found.instance,
                "members": sorted(found.members),
                "own": found.own_id,
                "eligible": found.eligible,
                "names": dict(sorted(found.names.items())),
            }
            if shown not in rooms:
                rooms.append(shown)
            seen.append(rooms.index(shown))
        runs.append({"steps": order, "crowd": crowds, "rooms": seen})
    return {"lines": texts, "rooms": rooms, "runs": runs}


def selection() -> list[dict[str, Any]]:
    from puripuly_heart.core.vrchat_scene_tailer import VrchatSceneLogCandidate, select_vrchat_log

    chance = random.Random(721)
    started = 1_000_000.25
    cases = []
    for _ in range(400):
        now = started + chance.choice((2, 20, 100, 4_000))
        files = []
        for number in range(chance.randrange(1, 5)):
            written = 1_000_000 + chance.choice((-6, -5, -3, -1, 0, 0, 1, 3, 60, 119, 125, 300))
            created = started + chance.choice((-121, -119, -4, -0.5, -0.0005, 0, 1, 60, 119, 121))
            modified = chance.choice(
                (now, now - 1, now - 29, now - 31, started - 2, started - 0.5, started + 1)
            )
            files.append((f"output_log_{number}.txt", float(written), created, float(modified)))
        chosen = select_vrchat_log(
            tuple(VrchatSceneLogCandidate(Path(name), *times) for name, *times in files),
            create_time=started,
            now=now,
        )
        cases.append(
            {
                "started": started,
                "now": now,
                "files": files,
                "chosen": None if chosen is None else chosen.path.name,
            }
        )
    return cases


def text(value: Any) -> str:
    if isinstance(value, dict):
        parts = [f"{json.dumps(name)}: {rows(part)}" for name, part in value.items()]
        return "{\n" + ",\n".join(parts) + "\n}\n"
    return rows(value) + "\n"


def rows(values: list[Any]) -> str:
    return "[\n" + ",\n".join(json.dumps(value, ensure_ascii=False) for value in values) + "\n]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, value in (("lines", lines()), ("selection", selection())):
        path, written = VALUES / f"{name}.json", text(value).encode("utf-8")
        if check:
            if not path.is_file() or path.read_bytes() != written:
                different.append(path.name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(written)
    if different:
        print("different:", ", ".join(different))
    return 1 if different else 0


if __name__ == "__main__":
    raise SystemExit(main())
