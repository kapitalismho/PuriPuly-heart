"""Takes the place of the desktop caption window and writes down every scene it is shown."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from websockets.asyncio.client import connect

CAPABILITIES = {
    "execution_contract": {"version": 1, "revision": "r2"},
    "speaker_identity_presentation": {
        "version": 2,
        "policy": "immutable_first_readable_style",
    },
}


async def record(manifest: dict[str, object], scenes: Path) -> None:
    identity = {"overlay_instance_id": manifest["overlay_instance_id"]}
    async with connect(str(manifest["bridge_url"]), max_size=None) as bridge:

        async def report(kind: str, **fields: object) -> None:
            event = json.dumps({"type": kind, **identity, **fields})
            print(event, flush=True)
            await bridge.send(event)

        await bridge.send(
            json.dumps(
                {
                    "type": "auth",
                    "session_token": manifest["session_token"],
                    "contract_version": manifest["contract_version"],
                    "runtime_generation": 1,
                    "capabilities": CAPABILITIES,
                    **identity,
                }
            )
        )
        ready = False
        with scenes.open("a", encoding="utf-8", newline="\n") as output:
            async for raw in bridge:
                message = json.loads(raw)
                if message["type"] == "snapshot":
                    output.write(json.dumps(message["payload"], ensure_ascii=False) + "\n")
                    output.flush()
                    if not ready:
                        ready = True
                        await report(
                            "overlay_ready", runtime_generation=1, capabilities=CAPABILITIES
                        )
                elif message["type"] == "shutdown":
                    await report("shutdown_ack")
                    await report("shutdown_complete")
                    return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    manifest = json.loads(parser.parse_args().config.read_text(encoding="utf-8"))
    asyncio.run(record(manifest, Path(os.environ["PURIPULY_STAND_IN_SCENES"])))


if __name__ == "__main__":
    main()
