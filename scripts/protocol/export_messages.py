"""Write what the Python core answers to messages it must refuse.

python scripts/protocol/export_messages.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from puripuly_heart.app.services.client_state.service import ClientService
from puripuly_heart.cli.session import ClientSession
from puripuly_heart.cli.transport import ControlServer
from puripuly_heart.protocol.schema import protocol_version, validate

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "protocol/values/messages/refusals.json"
IDENTIFIER = "0123456789abcdef"
INSTANCE = "instance"
TOKEN = "token"

CLIENT_LINES: list[Any] = [
    "",
    "not json",
    "[1,",
    5,
    None,
    [],
    {},
    {"type": "nothing"},
    {"type": 1},
    {"id": "short", "type": "nothing"},
    {"id": "€" * 200, "type": "nothing"},
    {"type": "sync"},
    {"type": "sync", "more": 1},
    {"type": "bye"},
    {"type": "watch"},
    {"type": "watch", "feeds": "chat"},
    {"type": "watch", "feeds": ["chat", "levels.self"]},
    {"type": "watch", "feeds": ["chat", "chat"]},
    {"type": "watch", "feeds": ["chat", "camera"]},
    {"type": "watch", "feeds": [1]},
    {"type": "cancel"},
    {"type": "cancel", "id": 1},
    {"type": "cancel", "id": "short"},
    {"type": "cancel", "id": "語" * 16},
    {"type": "cancel", "id": "語" * 128},
    {"type": "cancel", "id": "x" * 129},
    {"type": "command", "id": IDENTIFIER},
    {"type": "command", "id": IDENTIFIER, "name": "app.stop", "arguments": []},
    {"type": "command", "id": IDENTIFIER, "name": "app.stop", "arguments": {}},
    {"type": "command", "id": IDENTIFIER, "name": "app.stop", "arguments": {}, "revision": -1},
    {"type": "command", "id": IDENTIFIER, "name": "app.stop", "arguments": {}, "revision": 1.0},
    {"type": "command", "id": IDENTIFIER, "name": "app.stop", "arguments": {}, "revision": True},
    {"type": "command", "id": IDENTIFIER, "name": "app.stop", "arguments": {}, "revision": None},
]

COMMANDS: list[tuple[str, dict[str, Any]]] = [
    ("app.stop", {}),
    ("app.stop", {"now": True}),
    ("app.start", {}),
    ("語" * 100, {}),
    ("capture.set", {}),
    ("capture.set", {"channel": "self"}),
    ("capture.set", {"channel": "other", "enabled": True}),
    ("capture.set", {"channel": 1, "enabled": True}),
    ("capture.set", {"channel": "self", "enabled": 1}),
    ("capture.set", {"channel": "self", "enabled": True, "accept_terms": None}),
    ("text.submit", {"text": "語" * 65536}),
    ("text.submit", {"text": "語" * 65537}),
    ("overlay.calibrate", {"action": "change", "field": "distance", "value": 1.5}),
    ("overlay.calibrate", {"action": "change", "field": "distance", "value": [1]}),
    ("settings.apply", {}),
    ("settings.apply", {"changes": {"audio.unknown": 1}}),
    ("settings.apply", {"changes": {"overlay.background_alpha": 1}}),
    ("settings.apply", {"changes": {"overlay.background_alpha": 1.01}}),
    ("settings.apply", {"changes": {"overlay.background_alpha": "1"}}),
    ("settings.apply", {"changes": {"peer_vad.hangover_ms": 60000}}),
    ("settings.apply", {"changes": {"peer_vad.hangover_ms": 60001}}),
    ("settings.apply", {"changes": {"peer_vad.hangover_ms": 1.5}}),
    ("settings.apply", {"changes": {"locale": "x" * 4097}}),
    ("settings.apply", {"changes": {"vocabulary.terms": ["a", 1]}}),
    ("settings.apply", {"changes": {"vocabulary.terms": ["a"] * 1001}}),
    ("settings.apply", {"changes": {"vocabulary.terms": ["a", "b" * 4097]}}),
    ("settings.apply", {"changes": {"osc.connection": {"mode": "manual"}}}),
    (
        "settings.apply",
        {"changes": {"osc.connection": {"mode": "manual", "send_port": 0, "receive_port": 1}}},
    ),
    ("presets.apply", {"slot": 4, "slot_revision": 1}),
    ("presets.apply", {"slot": 0, "slot_revision": 1}),
    ("presets.apply", {"slot": 3, "slot_revision": -1}),
    ("presets.save", {"slot": 1, "slot_revision": 1, "swap": 1}),
    ("presets.save", {"slot": 1, "slot_revision": 1, "swap": "both"}),
    ("presets.activate", {"slot": None}),
    ("presets.activate", {"slot": "1"}),
    ("presets.activate", {"slot": 9}),
    ("credentials.set", {"credential": "deepl_api_key", "value": "x" * 65537}),
    ("chat.dictation.stop", {"send": "yes"}),
]

HELLO = {"type": "hello", "protocol": protocol_version(), "client": {"name": "a", "version": ""}}
OPENINGS: list[Any] = [
    "not json",
    5,
    [],
    {},
    {"request_id": "r"},
    {"protocol": 2, "request_id": "r"},
    {"protocol": 1, "request_id": "r"},
    {"protocol": 1, "request_id": 5, "method": "nothing"},
    {"protocol": 1, "request_id": "r", "method": "nothing"},
    {"protocol": 1, "request_id": "r", "method": "query", "arguments": []},
    {"protocol": 1, "request_id": "r", "method": "query", "arguments": {}},
    {"protocol": 1, "request_id": "r", "method": "query", "arguments": {"name": ""}},
    {"protocol": 1, "request_id": "r", "method": "query", "arguments": {"name": "x" * 257}},
    {
        "protocol": 1,
        "request_id": "r",
        "method": "query",
        "arguments": {"name": "app", "values": None},
    },
    {"protocol": 1, "request_id": "r", "method": "submit", "arguments": {"name": "app.stop"}},
    {"protocol": 1, "request_id": "r", "method": "operation"},
    {"protocol": 1, "request_id": "r", "method": "cancel", "arguments": {"operation_id": 1}},
    *(
        {
            "protocol": 1,
            "request_id": "r",
            "method": "wait",
            "arguments": {"operation_id": "o", "timeout": timeout},
        }
        for timeout in (True, "1", -1, 3601)
    ),
    *(
        {"protocol": 1, "request_id": "r", "method": "subscribe", "arguments": arguments}
        for arguments in (
            {},
            {"topics": []},
            {"topics": ["a"] * 17},
            {"topics": ["a", 1]},
            {"topics": ["a"], "channel": "both"},
            {"topics": ["a"], "channel": 1},
            {"topics": ["a"], "include_transcripts": None},
            {"topics": ["a"], "include_translations": 1},
            {"topics": ["a"], "after": -1},
            {"topics": ["a"], "after": 1.0},
            {"topics": ["a"], "cursor_instance_id": "x" * 65},
        )
    ),
    {**HELLO, "protocol": 1},
    {**HELLO, "protocol": None},
    {**HELLO, "attend": 1},
    {**HELLO, "id": IDENTIFIER},
    {**HELLO, "client": {"name": "", "version": ""}},
    {**HELLO, "client": {"name": "a", "version": "x" * 65}},
    {**HELLO, "feeds": ["chat", "chat"]},
]


def text(line: Any) -> str:
    return line if isinstance(line, str) else json.dumps(line, ensure_ascii=False)


def client_answer(line: str) -> dict[str, Any] | None:
    try:
        message = json.loads(line)
    except ValueError as exc:
        return ClientSession._invalid(None, exc)
    try:
        validate("ClientMessage", message)
    except ValueError as exc:
        return ClientSession._invalid(message, exc)
    return None


def command_answer(name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
    service = ClientService.__new__(ClientService)
    service._closing = False
    service._operations = SimpleNamespace(get=lambda _identifier: None, full=False)
    refusal = service._refusal(
        {"id": IDENTIFIER, "name": name, "arguments": arguments, "revision": 1}
    )
    return refusal and refusal["error"]


async def opening_answer(port: int, line: str) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except ValueError:
        value = None
    if isinstance(value, dict):
        line = json.dumps({**value, "token": TOKEN, "instance_id": INSTANCE})
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(line.encode("utf-8") + b"\n")
    answer = json.loads(await reader.readline())
    writer.close()
    return answer


async def openings() -> list[dict[str, Any]]:
    control = SimpleNamespace(query=None, submit=None)
    server = ControlServer(control, instance_id=INSTANCE, token=TOKEN)
    port = await server.start()
    try:
        return [
            {"line": line, "answer": await opening_answer(port, line)}
            for line in map(text, OPENINGS)
        ]
    finally:
        await server.close()


def main() -> None:
    values = {
        "client": [
            {"line": line, "answer": client_answer(line)} for line in map(text, CLIENT_LINES)
        ],
        "commands": [
            {"name": name, "arguments": arguments, "answer": command_answer(name, arguments)}
            for name, arguments in COMMANDS
        ],
        "openings": asyncio.run(openings()),
    }
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(
        json.dumps(values, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
