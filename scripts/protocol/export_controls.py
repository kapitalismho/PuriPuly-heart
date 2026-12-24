"""Write what the Python app does with each value VRChat may send to protocol/values/controls.

python scripts/protocol/export_controls.py            write every file
python scripts/protocol/export_controls.py --check    compare with the files already there

wishes.json    every parameter with every number or switch it accepts, and what Python then sets;
               null where it does nothing
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/controls"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

LANGUAGES = ("self_source", "self_target", "peer_source", "peer_target")


class Wishes:
    def __init__(self) -> None:
        self.heard: list[list[Any]] = []

    def __getattr__(self, name: str) -> Any:
        async def set_value(*values: Any, **languages: Any) -> bool:
            changed = [[kind, code] for kind, code in languages.items() if code != "before"]
            self.heard += changed or [[name, *values]]
            return True

        return set_value


async def wishes() -> dict[str, Any]:
    from puripuly_heart.app.services.osc.control_router import OscControlRouter
    from puripuly_heart.core.osc.control_codec import OscControlCodecError, decode_control_message
    from puripuly_heart.core.osc.control_schema import OSC_PARAMETER_DEFINITIONS

    application = Wishes()
    router = OscControlRouter(
        application, language_state_provider=lambda: ("before",) * len(LANGUAGES)
    )
    found: dict[str, Any] = {}
    for name, definition in OSC_PARAMETER_DEFINITIONS.items():
        rows = []
        for value in (False, True, *range(-1, 300)):
            try:
                message = decode_control_message(definition.address, value)
            except OscControlCodecError:
                continue
            application.heard.clear()
            result = await router.dispatch(message)
            assert result.applied and len(application.heard) <= 1
            rows.append([value, *application.heard] if application.heard else [value, None])
        found[name] = rows
    await router.close()
    return found


def text(found: dict[str, Any]) -> str:
    parts = []
    for name, rows in found.items():
        listed = ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        parts.append(f"{json.dumps(name)}: [\n{listed}\n]")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    path, written = VALUES / "wishes.json", text(asyncio.run(wishes())).encode("utf-8")
    if check:
        same = path.is_file() and path.read_bytes() == written
        if not same:
            print("different:", path.name)
        return 0 if same else 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
