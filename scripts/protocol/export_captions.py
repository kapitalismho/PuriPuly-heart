"""Write what the Python caption presenter shows for typed lines to protocol/values/captions.

python scripts/protocol/export_captions.py            write every file
python scripts/protocol/export_captions.py --check    compare with the files already there

typed-lines.json   lines, translations, failures, waits and display changes in many orders,
                   and the captions after each of them
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/captions"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

SEQUENCES = 60
STEPS = 24
WAITS = (0.5, 1.0, 3.0, 4.5, 8.0)


async def sequence(seed: int) -> list[dict[str, Any]]:
    from puripuly_heart.core.overlay.sink import (
        SelfTranscriptFinal,
        TranslationFinal,
        UtteranceClosed,
    )
    from tests.helpers.caption_timeline import Timeline, presenter_for

    choose = random.Random(seed)
    timeline = Timeline()
    presenter = presenter_for(timeline)
    waiting: list[int] = []
    lines = 0
    events = 0

    async def emit(kind: type, line: int, **fields: Any) -> None:
        nonlocal events
        events += 1
        await presenter.emit(
            kind(
                event_id=str(events),
                seq=events,
                utterance_id=UUID(int=line),
                channel="self",
                created_at=timeline.clock.now(),
                **fields,
            )
        )

    steps = []
    for _ in range(STEPS):
        event = choose.choices(("typed", "translated", "failed", "wait", "view"), (5, 5, 1, 4, 1))[
            0
        ]
        step: dict[str, Any] = {"event": event}
        if event == "typed":
            lines += 1
            waiting.append(lines)
            step["line"] = lines
            await emit(
                SelfTranscriptFinal,
                lines,
                text=f" line {lines} ",
                source_language="ko",
                target_language="en",
            )
        elif event in ("translated", "failed"):
            if not waiting:
                continue
            line = waiting.pop(choose.randrange(len(waiting)))
            step["line"] = line
            if event == "translated":
                await emit(
                    TranslationFinal,
                    line,
                    text=f"translation {line}",
                    source_language="ko",
                    target_language="en",
                )
            await emit(UtteranceClosed, line, is_final=event == "translated")
        elif event == "wait":
            seconds = choose.choice(WAITS)
            step["ms"] = round(seconds * 1000)
            await timeline.advance(seconds)
        else:
            step["show_translation"] = choose.random() < 0.5
            await presenter.update_display_preferences(
                show_translation=step["show_translation"], show_peer_original=True
            )
        await timeline.advance(0)
        snapshot = presenter.snapshot()
        expirations = presenter.snapshot_expirations()
        step["lower_slot"] = snapshot.lower_slot
        step["blocks"] = [
            {
                "line": UUID(block.id.split(":", 1)[1]).int,
                "appearance": block.appearance_seq,
                "variant": block.block_variant,
                "primary": [block.primary_text, block.primary_language],
                "secondary": (
                    [block.secondary_text, block.secondary_language]
                    if block.secondary_enabled and block.secondary_text
                    else None
                ),
                "secondary_enabled": block.secondary_enabled,
                "expires_ms": round((expirations[block.id] or 0) * 1000),
            }
            for block in snapshot.blocks
        ]
        steps.append(step)
    await presenter.close()
    return steps


def exported() -> dict[str, str]:
    sequences = [asyncio.run(sequence(seed)) for seed in range(SEQUENCES)]
    lines = ",\n".join(json.dumps(steps, ensure_ascii=False) for steps in sequences)
    return {"typed-lines.json": f"[\n{lines}\n]\n"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, content in exported().items():
        path = VALUES / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                different.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    if different:
        print("differs:", ", ".join(different))
    return bool(different)


if __name__ == "__main__":
    sys.exit(main())
