"""Takes the place of the process that offers and shows photos in the headset.

PURIPULY_STAND_IN_PHOTO names it as a JSON array. The Python core adds --config and speaks over a
WebSocket; a core that adds nothing speaks over standard input and output, one JSON message a
line, begins with {"type": "start"} and ends by closing the input. The messages are the same.

It writes every state it is shown to PURIPULY_STAND_IN_PHOTO_SHOWN and does what the user does,
one line each, as PURIPULY_STAND_IN_PHOTO_ACTS gets longer:

pull    take the photo that is offered
hide    put the photo away
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from PIL import Image

LOOK_AGAIN_SECONDS = 0.02
PROTOCOL_VERSION = 4

Message = dict[str, Any]
Send = Callable[[Message], Awaitable[None]]


class PhotoWindow:
    def __init__(self, send: Send) -> None:
        self._send = send
        self._shown = Path(os.environ["PURIPULY_STAND_IN_PHOTO_SHOWN"])
        self._acts = Path(os.environ["PURIPULY_STAND_IN_PHOTO_ACTS"])
        self._photo: Message | None = None
        self._drawn: tuple[str, int] | None = None

    async def run(self, messages: AsyncIterator[Message]) -> None:
        user = asyncio.create_task(self._follow_user(self._lines()))
        try:
            await self._send({"type": "photo_ready"})
            async for message in messages:
                await self._receive(message)
        finally:
            user.cancel()

    def _lines(self) -> list[str]:
        with suppress(FileNotFoundError):
            return self._acts.read_text(encoding="utf-8").split()
        return []

    async def _follow_user(self, done: list[str]) -> None:
        number = len(done)
        while True:
            await asyncio.sleep(LOOK_AGAIN_SECONDS)
            for act in self._lines()[number:]:
                number += 1
                photo_id = self._photo["photo_id"]
                if act == "pull":
                    pull = {"type": "photo_pull", "photo_id": photo_id, "event_id": f"act-{number}"}
                    await self._send(pull)
                elif act == "hide":
                    await self._send({"type": "photo_hidden", "photo_id": photo_id})

    async def _receive(self, message: Message) -> None:
        match message["type"]:
            case "photo_snapshot":
                await self._show(message)
            case "photo_prepare":
                await self._send(await asyncio.to_thread(prepared, message))
            case "photo_haptic":
                self._write({"haptic": True})

    async def _show(self, message: Message) -> None:
        photo = self._photo = message["photo"]
        self._write({"photo": photo})
        blocks = photo["blocks"] if photo else []
        await self._send(
            {
                "type": "photo_state_received",
                "photo_id": photo and photo["photo_id"],
                "attempt_id": photo["attempt_id"] if photo else 0,
                "revision": message["revision"],
                "block_count": len(blocks),
            }
        )
        if blocks and self._drawn != (photo["photo_id"], photo["attempt_id"]):
            self._drawn = photo["photo_id"], photo["attempt_id"]
            await self._send(
                {
                    "type": "photo_first_block_drawn",
                    "photo_id": photo["photo_id"],
                    "attempt_id": photo["attempt_id"],
                    "block_id": blocks[0]["block_id"],
                }
            )

    def _write(self, shown: Message) -> None:
        with self._shown.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(shown, ensure_ascii=False) + "\n")


def prepared(message: Message) -> Message:
    started = time.monotonic()
    place = Path(message["output_dir"]) / f"{message['photo_id']}-{message['attempt_id']}"
    source, jpeg = place.with_suffix(".png"), place.with_suffix(".jpg")
    with Image.open(message["source_path"]) as photo:
        photo.save(source)
        photo.convert("RGB").save(jpeg)
        width, height = photo.size
    return {
        "type": "photo_prepared",
        "photo_id": message["photo_id"],
        "attempt_id": message["attempt_id"],
        "source_path": str(source),
        "jpeg_path": str(jpeg),
        "width": width,
        "height": height,
        "scale": 1.0,
        "offset_x": 0,
        "offset_y": 0,
        "preparation_ms": (time.monotonic() - started) * 1000,
        "decode_ms": 0.0,
        "resize_ms": 0.0,
        "jpeg_ms": 0.0,
    }


async def over_socket(manifest: Message) -> None:
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed

    draws = {"X-Puripuly-Photo-Layout": "1", "X-Puripuly-Photo-Font": "1"}
    async with connect(
        manifest["bridge_url"], proxy=None, max_size=None, additional_headers=draws
    ) as connection:

        async def send(message: Message) -> None:
            await connection.send(json.dumps(message))

        async def messages() -> AsyncIterator[Message]:
            with suppress(ConnectionClosed):
                async for text in connection:
                    message = json.loads(text)
                    if message["type"] == "shutdown":
                        await send({"type": "photo_shutdown_complete"})
                        return
                    yield message

        await send(
            {
                "type": "photo_auth",
                "protocol_version": PROTOCOL_VERSION,
                "role": "photo",
                "session_token": manifest["session_token"],
                "instance_id": manifest["instance_id"],
                "generation": manifest["generation"],
            }
        )
        await PhotoWindow(send).run(messages())


async def over_pipe() -> None:
    async def send(message: Message) -> None:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    async def messages() -> AsyncIterator[Message]:
        while line := await asyncio.to_thread(sys.stdin.readline):
            yield json.loads(line)

    first = json.loads(await asyncio.to_thread(sys.stdin.readline))
    if first["type"] != "start":
        raise SystemExit(f"the first message was {first['type']}")
    await PhotoWindow(send).run(messages())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    config = parser.parse_known_args()[0].config
    if config is None:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        asyncio.run(over_pipe())
    else:
        asyncio.run(over_socket(json.loads(config.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
