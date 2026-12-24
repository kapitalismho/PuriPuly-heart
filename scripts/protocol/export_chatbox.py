"""Export what the Python core sends to VRChat, for comparison with the Rust core.

python scripts/protocol/export_chatbox.py

Writes protocol/values/chatbox and protocol/values/osc.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import socket
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID

from puripuly_heart.app.ports.vrchat_osc_presence import VrchatOscPresence
from puripuly_heart.app.services.osc.control_runtime import OscControlIntegrationOwner
from puripuly_heart.app.services.osc.state_publisher import OscCanonicalState, OscStatePublisher
from puripuly_heart.app.services.vrc_mic_sync import VrcMicSyncOwner
from puripuly_heart.composition.application_runtime import (
    MANUAL_INPUT_TYPING_IDLE_TIMEOUT_S,
    MANUAL_SUBMIT_TYPING_TIMEOUT_S,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    chatbox_retention,
    compose_chatbox_with_previous,
    format_chatbox_source,
    valid_chatbox_source_format,
)
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
from puripuly_heart.core.orchestrator.configuration import TranslationRuntimeConfig
from puripuly_heart.core.osc import control_schema as schema
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.core.osc.control_codec import OscControlCodecError, decode_control_message
from puripuly_heart.core.osc.oscquery import ZeroconfOscQueryService
from puripuly_heart.core.osc.oscquery_contract import (
    OscQueryAdvertisement,
    OscQueryServiceInfo,
)
from puripuly_heart.core.osc.receiver import VrcOscReceiver
from puripuly_heart.core.osc.receiver_contract import VrcMicState
from puripuly_heart.core.osc.udp_sender import VrchatOscUdpSender
from puripuly_heart.core.runtime.output import OutputRuntime
from puripuly_heart.domain.events import SelfTurnPresentation, SelfTurnTargetPresentation
from puripuly_heart.domain.models import Translation

VALUES = Path(__file__).resolve().parents[2] / "protocol/values"
WIDTH = 20
PREVIOUS_BELOW = "{original}\\n{translation}\\n{previous_original} / {previous_translation:3}"

TEXTS = (
    "",
    "Hi, what are you up to today?",
    "안녕하세요, 오늘 뭐 해요? 저는 지금 친구들이랑 월드를 돌아다니고 있어요. " * 6,
    "こんにちは、今日は何をしますか?" * 14,
    "全角\u3000スペースで\u3000区切った\u3000文章です。\u3000" * 12,
    "今天天气很好，我们一起去公园散步吧！" * 12,
    "👩‍👩‍👧‍👦 family 👍🏽 emoji 🇰🇷 flags " * 9,
    "e\u0301a\u0300o\u0302 combining n\u0303 marks " * 12,
    "가각힣 decomposed " * 12,
    "supercalifragilisticexpialidocious" * 11,
    "short " + "x" * 150 + " tail",
    "a" * 144,
    "a" * 145,
    "a" * 143 + " b",
    "a" * 144 + " b",
    "a" * 144 + "   " + "b" * 144,
    "well-known state-of-the-art e-mail--dash - spaced -- " * 6,
    "one\ntwo\n\nthree lines of text\n" * 9,
    "line\r\nbreaks\rmixed\x0bup\x0c" * 12,
    "tab\tseparated\twords\t\there\n\tindented " * 8,
    "nbsp\u00a0joined\u00a0words and\u2003em\u2003spaces\u2009thin " * 8,
    "\u00a0" * 160 + "after",
    "word " * 28 + "\u3000 \u3000 " + "word " * 10,
    "zero\u200bwidth\u200bspace\u2060joiner\ufeffmark " * 9,
    "\x1c\x1d separators \x1e\x1f \x85 next " * 9,
    "  leading and trailing  ",
    "مرحبا كيف حالك اليوم؟ " * 12,
    "สวัสดีครับวันนี้คุณทำอะไรอยู่" * 9,
    "Zażółć gęślą jaźń — «цитата» “quotes” … " * 7,
    " ".join("w" * length for length in range(1, 30)),
    "   ".join("w" * length for length in range(25, 1, -1)),
)

FORMATS = (
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    PREVIOUS_BELOW,
    "{translation}",
    "{translation}\\n{original}",
    "\\n\\n{translation} | {original}\\n \\n",
    "{previous_original:0}\\n{translation}",
    "{previous_original:999999999999999999999999}\\n{translation}",
    "{previous_translation}\\n\\n{translation}",
    "{previous_original:\u0663\u0660}\\n{translation}",
    "{previous_original:x}\\n{translation}",
    "{original:5} {translation}",
    "{previous_original} {translation}",
    "{original}",
    "",
    "{translation}" + "." * 107,
    "{translation}" + "." * 108,
    "{translation} {unknown} {{original}} {Original}",
    "{translation}\n{original}",
)


def write(area: str, name: str, value: object) -> None:
    path = VALUES / area / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, list):
        rows = ",\n".join(json.dumps(row, ensure_ascii=False) for row in value)
        text = f"[\n{rows}\n]\n"
    else:
        text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def pages() -> list[dict[str, Any]]:
    paginator = ChatboxPaginator(sender=_Sender([], []), clock=FakeClock())
    values = []
    for width in (1, 7, WIDTH, 144):
        paginator.max_chars = width
        for text in TEXTS:
            text = text.strip()
            if not text:
                continue
            wrapped = paginator._split_text(text)
            assert len(text) <= width or wrapped == textwrap.wrap(
                text,
                width=width,
                break_long_words=True,
                break_on_hyphens=False,
                replace_whitespace=False,
            )
            values.append(
                {
                    "width": width,
                    "text": text,
                    "pages": wrapped,
                    "sliced": [text[at : at + width] for at in range(0, len(text), width)],
                }
            )
    return values


def formats() -> list[dict[str, Any]]:
    lines = (
        ("안녕하세요", "Hello"),
        ("first\nsecond", " padded "),
        ("", "translation only"),
        ("{translation}", "{original} \\1 $1"),
    )
    values = []
    for template in FORMATS:
        for original, translation in lines:
            current = chatbox_retention(template, original, translation, templated=True)
            entry = {
                "format": template,
                "valid": valid_chatbox_source_format(template),
                "original": original,
                "translation": translation,
                "composed": format_chatbox_source(template, original, translation),
                "seconds": None if current is None else current.seconds,
                "stacked": [],
            }
            for previous in (("before", "earlier"), ("before", None), ("", "earlier")):
                kept = chatbox_retention(template, *previous, templated=False)
                for templated in (True, False):
                    now = chatbox_retention(template, original, translation, templated=templated)
                    if now is None or kept is None:
                        continue
                    entry["stacked"].append(
                        {
                            "previous": previous,
                            "templated": templated,
                            "text": compose_chatbox_with_previous(now, "body text", kept),
                        }
                    )
            values.append(entry)
    return values


class _Sender:
    def __init__(self, failing: list[int], failing_typing: list[int]) -> None:
        self.failing = failing
        self.failing_typing = failing_typing
        self.clock: FakeClock | None = None
        self.log: list[dict[str, Any]] = []
        self.sends = 0
        self.typings = 0

    def _record(self, name: str, value: object, delivered: bool) -> None:
        assert self.clock is not None
        at = round(self.clock.now() * 1000)
        self.log.append({"at": at, name: value, "delivered": delivered})
        if not delivered:
            raise OSError("refused")

    def send_message(self, address: str, *values: object) -> None:
        raise AssertionError(address)

    def send_chatbox(self, text: str) -> None:
        self.sends += 1
        self._record("send", text, self.sends not in self.failing)

    def send_typing(self, is_typing: bool) -> None:
        self.typings += 1
        self._record("typing", is_typing, self.typings not in self.failing_typing)


class _Line:
    def __init__(
        self,
        turn: int,
        source: str,
        targets: int,
        settings: dict[str, Any],
        *,
        spoken: bool,
        closed: bool,
    ) -> None:
        self.spoken = spoken
        self.closed = closed
        self.turn = turn
        self.source = source
        self.settings = settings
        self.targets: list[dict[str, Any]] = [{"state": "pending"} for _ in range(targets)]
        self.revision = 0
        self.shown: list[tuple[int, str]] = []
        self.withdrawn = False

    def state(self) -> dict[str, Any]:
        waiting = any(target["state"] == "pending" for target in self.targets)
        failed = all(target["state"] == "failed" for target in self.targets)
        phase = "failed" if failed else "complete"
        return {
            "turn": self.turn,
            "spoken": self.spoken,
            "source": self.source,
            "targets": [dict(target) for target in self.targets],
            "phase": "open" if not self.closed else "closed" if waiting else phase,
        }


class Player:
    def __init__(self, failing: list[int], failing_typing: list[int]) -> None:
        self.clock = FakeClock(_now=0.0)
        self.sender = _Sender(failing, failing_typing)
        self.sender.clock = self.clock
        self.paginator = ChatboxPaginator(sender=self.sender, clock=self.clock, max_chars=WIDTH)
        self.output = OutputRuntime(chatbox=self.paginator, clock=self.clock)
        self.settings: dict[str, Any] = {
            "include_source": False,
            "source_format": DEFAULT_CHATBOX_SOURCE_FORMAT,
            "notices": True,
        }
        self.lines: dict[int, _Line] = {}
        self.typing: dict[str, float] = {}

    async def settle(self) -> None:
        for _ in range(20):
            await asyncio.sleep(0)

    async def advance(self, at: int) -> None:
        end = at / 1000
        while True:
            due = [*self.typing.values()]
            if self.paginator._pending_pages:
                due.append(self.paginator._next_page_at)
            wake = min(due, default=end)
            if wake > end or not due:
                break
            self.clock.advance(max(0.0, wake - self.clock.now()))
            for reason in [key for key, until in self.typing.items() if until <= wake]:
                del self.typing[reason]
                self.output.set_self_chatbox_typing_reason(reason, False)
            self.paginator.process_due()
            await self.settle()
        self.clock.advance(end - self.clock.now())

    async def publish(self, line: _Line, index: int) -> None:
        if line.withdrawn:
            return
        target = line.targets[index]
        dual = len(line.targets) == 2
        source_format = line.settings["source_format"]
        include_source = line.settings["include_source"]
        arguments: dict[str, Any] = {
            "publication_id": UUID(int=line.turn),
            "channel": "self",
            "transcript_text": line.source,
            "include_source": include_source and not dual,
            "source_format": source_format,
            "retention_format": source_format if include_source else None,
            "is_current": lambda: not line.withdrawn,
        }
        key = {"turn_generation": 0, "turn_order": line.turn}
        if target["state"] == "source_only":
            if index == 0:
                arguments.update(translation_text=None, include_source=include_source)
                await self.output.publish_chatbox(**arguments, **(key if dual else {}))
        elif not dual:
            if target["state"] == "failed":
                await self.output.publish_chatbox(**arguments, translation_text=None)
            else:
                await self.output.publish_chatbox(
                    **arguments,
                    **key,
                    translation_text=target["text"],
                    target_indexes=(0,),
                    target_languages=("en",),
                )
        else:
            ready = [
                (position, item["text"].strip())
                for position, item in enumerate(line.targets)
                if item["state"] == "ready"
            ]
            if ready == line.shown:
                return
            line.shown = ready
            line.revision += 1
            await self.output.publish_chatbox(
                **arguments,
                **key,
                translation_text="\n".join(text for _, text in ready),
                presentation_revision=line.revision,
                target_indexes=tuple(position for position, _ in ready),
                target_languages=tuple(("en", "ja")[position] for position, _ in ready),
            )

    async def speak(self, line: _Line) -> None:
        line.revision += 1
        targets = tuple(
            SelfTurnTargetPresentation(
                language,
                0,
                target["state"],
                (
                    Translation(utterance_id=UUID(int=line.turn), translated_text=target["text"])
                    if target["state"] == "ready"
                    else None
                ),
            )
            for language, target in zip(("en", "ja"), line.targets, strict=False)
        )
        phase = line.state()["phase"]
        await self.output.publish_self_turn(
            SelfTurnPresentation(
                utterance_id=UUID(int=line.turn),
                turn_generation=0,
                turn_order=line.turn,
                revision=line.revision,
                source_revision=0,
                source_text=line.source,
                source_language="ko",
                source_closed=line.closed,
                status="active" if phase in ("open", "closed") else phase,
                targets=targets,
                created_at=0.0,
            ),
            TranslationRuntimeConfig(
                chatbox_include_source=line.settings["include_source"],
                chatbox_source_format=line.settings["source_format"],
                fallback_transcript_only=True,
            ),
            is_current=lambda: not line.withdrawn,
        )

    async def play(self, action: dict[str, Any]) -> None:
        await self.advance(action["at"])
        match action["do"]:
            case "turn":
                line = self.lines[action["turn"]]
                answered = action.pop("answered")
                if line.spoken:
                    await self.speak(line)
                else:
                    await self.publish(line, answered)
            case "submitted":
                if self.lines[action["turn"]].spoken:
                    await self.speak(self.lines[action["turn"]])
            case "withdrawn":
                self.lines[action["turn"]].withdrawn = True
                self.paginator.process_due()
                await self.output._flush_self_streams()
            case "settings":
                self.output.activation_notice_enabled = action["notices"]
            case "disclosed":
                self.output.publish_system_disclosure_chatbox(text=action["text"])
            case "announced":
                self.output.publish_system_immediate_chatbox(text=action["text"])
            case "typing":
                self.type(action["reason"], action["on"])
            case "stop_typing":
                self.typing.clear()
                self.output.clear_self_chatbox_typing_reasons()
            case "closed":
                await self.output.close()
        await self.settle()

    def type(self, reason: str, on: bool) -> None:
        limit = (
            MANUAL_INPUT_TYPING_IDLE_TIMEOUT_S
            if reason == "input"
            else MANUAL_SUBMIT_TYPING_TIMEOUT_S
        )
        if on:
            self.typing[reason] = self.clock.now() + limit
        else:
            self.typing.pop(reason, None)
        self.output.set_self_chatbox_typing_reason(reason, on)


WORDS = "alpha bravo-one charlie 안녕하세요 こんにちは今日は delta echo foxtrot golf hotel".split()


def sentence(rng: random.Random) -> str:
    text = " ".join(rng.choice(WORDS) for _ in range(rng.choice((1, 1, 2, 4, 7, 11))))
    return text + rng.choice(("", "", "!", "\nnext"))


def answers(rng: random.Random, line: _Line) -> Iterator[int]:
    order = list(range(len(line.targets)))
    rng.shuffle(order)
    if rng.random() < 0.15:
        for target in line.targets:
            target["state"] = "source_only"
        yield 0
        return
    for index in order:
        line.targets[index] = rng.choices(
            ({"state": "ready", "text": sentence(rng)}, {"state": "failed"}), (5, 1)
        )[0]
        yield index


async def timeline(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    failing = sorted(rng.sample(range(1, 12), rng.choice((0, 0, 1, 3))))
    failing_typing = sorted(rng.sample(range(1, 6), rng.choice((0, 0, 1, 2))))
    player = Player(failing, failing_typing)
    spoken = seed % 2 == 0
    pending: dict[int, Iterator[int]] = {}
    actions: list[dict[str, Any]] = []
    now = 0

    async def act(do: str, **values: Any) -> None:
        action = {"at": now, "do": do, **values}
        actions.append(action)
        await player.play(action)

    for _ in range(rng.randrange(6, 16)):
        now += rng.choice((0, 0, 200, 500, 1000, 2500, 3000, 3000, 4000, 9000))
        choice = rng.random()
        opened = next((line for line in player.lines.values() if not line.closed), None)
        if choice < 0.3 and opened is not None and not opened.withdrawn:
            opened.closed = True
            await act("turn", **opened.state(), answered=None)
        elif choice < 0.3 or not player.lines:
            turn = len(player.lines) + 1
            line = _Line(
                turn,
                sentence(rng),
                rng.choice((1, 1, 2)),
                dict(player.settings),
                spoken=spoken,
                closed=not spoken or rng.random() < 0.6,
            )
            player.lines[turn] = line
            pending[turn] = answers(rng, line)
            await act("submitted", **line.state())
        elif choice < 0.72 and pending:
            queued = player.paginator._pending_messages or ()
            if not spoken and any(message.self_turn_key is not None for message in queued):
                continue
            turn = rng.choice(list(pending)) if spoken else min(pending)
            answered = next(pending[turn], None)
            if answered is None:
                del pending[turn]
                continue
            await act("turn", **player.lines[turn].state(), answered=answered)
        elif choice < 0.77:
            turn = rng.choice(list(player.lines))
            pending.pop(turn, None)
            await act("withdrawn", turn=turn)
        elif choice < 0.84:
            player.settings = {
                "include_source": rng.random() < 0.8,
                "source_format": rng.choice(FORMATS[:3]),
                "notices": rng.random() < 0.8,
            }
            await act("settings", **player.settings)
        elif choice < 0.89:
            await act("disclosed", text=sentence(rng))
        elif choice < 0.92:
            await act("announced", text=" PuriPuly ON! ")
        elif choice < 0.99:
            await act("typing", reason=rng.choice(("input", "submitted")), on=rng.random() < 0.7)
        else:
            await act("stop_typing")
    now += rng.choice((0, 1000, 60_000))
    await act("closed")
    return {
        "width": WIDTH,
        "failing": failing,
        "failing_typing": failing_typing,
        "actions": actions,
        "sent": player.sender.log,
    }


def captured(send: Callable[[VrchatOscUdpSender], None]) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(2.0)
        sender = VrchatOscUdpSender(host="127.0.0.1", port=receiver.getsockname()[1])
        try:
            send(sender)
            return receiver.recv(65535).hex()
        finally:
            sender.close()


def packets() -> dict[str, Any]:
    texts = ["", "a", "abc", "abcd", *(text[:144] for text in TEXTS if text)]
    return {
        "chatbox": [
            {"text": text, "packet": captured(lambda sender, text=text: sender.send_chatbox(text))}
            for text in texts
        ],
        "typing": {
            str(on).lower(): captured(lambda sender, on=on: sender.send_typing(on))
            for on in (True, False)
        },
        "parameters": [
            {
                "name": name,
                "value": value,
                "packet": captured(
                    lambda sender, item=definition, value=value: sender.send_message(
                        item.address, value
                    )
                ),
            }
            for name, definition in schema.OSC_PARAMETER_DEFINITIONS.items()
            for value in ((True, False) if definition.value_type == "bool" else (0, 7, 255))
        ],
    }


def parameters() -> dict[str, Any]:
    def accepted(name: str) -> list[Any]:
        found: list[Any] = []
        for value in (False, True, *range(-1, 300)):
            try:
                decode_control_message(f"{schema.OSC_PARAMETER_ADDRESS_PREFIX}{name}", value)
            except OscControlCodecError:
                continue
            found.append(value)
        return found

    translators = [
        (model, connection)
        for model in schema.TRANSLATION_MODEL_ID_BY_VALUE
        for connection in ("cpu", "gpu", "public_api", "managed")
    ]

    def translator(model: str, connection: str) -> int | None:
        try:
            return schema.translation_model_id_for_selection(model, connection)
        except KeyError:
            return None

    return {
        "languages": dict(schema.LANGUAGE_ID_BY_CODE),
        "recognizers": {
            name: identifier
            for name, identifier in schema.ASR_ID_BY_PROVIDER.items()
            if name != "custom"
        },
        "translators": [
            {"model": model, "connection": connection, "id": translator(model, connection)}
            for model, connection in translators
        ],
        "accepted": {name: accepted(name) for name in schema.OSC_PARAMETER_DEFINITIONS},
        "fresh": OscStatePublisher.values_for_state(OscCanonicalState()),
        "changed": OscStatePublisher.values_for_state(
            OscCanonicalState(
                self_capture=True,
                captions=True,
                chatbox_source=True,
                self_source_language="ja",
                self_secondary_source_language="zh-TW",
                self_target_language="zh-CN",
                self_secondary_target_language="fr",
                peer_source_language="de",
                peer_target_language="ru",
                self_asr="soniox",
                peer_asr="custom_realtime",
                translation_model="managed_gemma",
                translation_connection="gpu",
                active_preset=2,
            )
        ),
    }


def oscquery() -> list[dict[str, Any]]:
    service = ZeroconfOscQueryService()
    advertisement = OscQueryAdvertisement(host="127.0.0.1", port=49152, parameters={})
    service._query_tree = service._build_query_tree(advertisement)
    service._host_info = service._build_host_info(advertisement)
    targets = (
        "/",
        "/avatar",
        "/avatar/",
        "/avatar//parameters",
        "/avatar/change",
        "/avatar/change?ACCESS",
        "/avatar/change?VALUE",
        "/avatar/parameters",
        "/avatar/parameters/PuriPuly_Talk",
        "/avatar/parameters/PuriPuly_Talk?ACCESS",
        "/avatar/parameters/PuriPuly_Talk?value",
        "/avatar/parameters/PuriPuly_Talk?VALUE=1",
        "/avatar/parameters/PuriPuly_Talk?ACCESS&VALUE",
        "/avatar/parameters/PuriPuly_Talk?TYPE",
        "/avatar/parameters/PuriPuly_Preset?VALUE",
        "/avatar/parameters/MuteSelf",
        "/avatar/parameters/MuteSelf?VALUE",
        "/?HOST_INFO",
        "/?host_info",
        "/?HOST_INFO&HOST_INFO",
        "/missing?HOST_INFO",
        "/missing",
        "/missing?VALUE",
        "/missing?TYPE",
        "/avatar?",
    )
    values = []
    for target in targets:
        status, payload = service._resolve_query_target(target)
        body = json.dumps(payload, separators=(",", ":"))
        values.append({"target": target, "status": status, "body": body})
    return values


CONFIGURED_SEND_PORT = 9100
GAME_SEND_PORT = 9123
COMPARED_FIELDS = ("observation_succeeded", "remote_delivery")


def comparable(value: Any, ports: dict[int, str]) -> Any:
    if isinstance(value, dict):
        if "component" in value:
            return {
                "keys": sorted(value),
                "fields": {
                    name: value["fields"][name]
                    for name in COMPARED_FIELDS
                    if name in value["fields"]
                },
                **{
                    name: value[name]
                    for name in ("component", "operation", "code", "category", "status_code")
                },
            }
        if value.get("observed_at") is not None:
            return {"keys": sorted(value)}
        return {
            name: "id" if name == "diagnostic_id" else comparable(item, ports)
            for name, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [comparable(item, ports) for item in value]
    return ports.get(value, value) if type(value) is int else value


class _Reports(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        reported = getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE, None)
        if reported is None or reported[0].diagnostic_id in self.seen:
            return
        diagnostics, severity, disposition, stage, _ = reported
        self.seen.add(diagnostics.diagnostic_id)
        self.records.append(
            {
                "operation": diagnostics.operation,
                "code": diagnostics.code,
                "severity": severity,
                "disposition": disposition,
                "stage": None if diagnostics.operation == "publish_state" else stage,
            }
        )

    def take(self) -> list[dict[str, Any]]:
        taken, self.records = self.records, []
        return taken


REPORTS = _Reports()


async def chatbox_failures() -> list[dict[str, Any]]:
    player = Player([1, 2], [1, 3])
    values = []
    for name, action in (
        ("typing", {"do": "typing", "reason": "input", "on": True}),
        ("typing", {"do": "typing", "reason": "speech", "on": True}),
        ("typing stopped", {"do": "stop_typing"}),
        ("announcement", {"do": "announced", "text": "notice"}),
        ("page", {"do": "disclosed", "text": "notice"}),
    ):
        await player.play({"at": 0, **action})
        values.append({"name": name, "reports": REPORTS.take()})
    return values


class _Game:
    def __init__(self) -> None:
        self.answers: dict[str, tuple[int, object]] = {}

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._answer, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        self.speak({"OSC_IP": "127.0.0.1", "OSC_PORT": GAME_SEND_PORT})

    def speak(self, info: object, *, status: int = 200, avatar: int = 200) -> None:
        self.answers = {"/?HOST_INFO": (status, info), "/avatar": (avatar, {})}

    async def _answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request = await reader.readuntil(b"\r\n\r\n")
        status, payload = self.answers[request.split()[1].decode()]
        body = json.dumps(payload).encode()
        writer.write(
            f"HTTP/1.1 {status} Answer\r\nContent-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n".encode() + body
        )
        await writer.drain()
        writer.close()


class _QuietQueryService(ZeroconfOscQueryService):
    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()
        self.broken = False

    async def start(self, services_changed: Any = None) -> None:
        await self.gate.wait()
        if self.broken:
            raise OSError("refused")
        self.started = True

    async def advertise_receiver(self, advertisement: OscQueryAdvertisement) -> None:
        self.advertisement = advertisement

    async def discover_vrchat(self, *, preferred_service_id: str | None = None) -> Any:
        await self.gate.wait()
        return await super().discover_vrchat(preferred_service_id=preferred_service_id)

    def announce(self, name: str, port: int) -> None:
        self._services[name] = OscQueryServiceInfo(
            service_id=name, host="127.0.0.1", query_port=port, is_vrchat=True
        )


class _MuteSender(VrchatOscUdpSender):
    def send_message(self, address: str, *values: object) -> None:
        if self.host == "":
            raise OSError("refused")


class _Connection:
    def __init__(self, receive_port: int) -> None:
        self.service = _QuietQueryService()
        self.sender = _MuteSender(host="127.0.0.1", port=CONFIGURED_SEND_PORT)
        self.settings = AppSettingsVNext()
        self.choose("automatic", receive_port)
        receiver = VrcMicSyncOwner(
            state_provider=VrcMicState,
            gate_provider=lambda: None,
            receiver_factory=VrcOscReceiver,
            diagnostics_sink=lambda _event, _metadata: None,
            error_sink=lambda _message: None,
            host="127.0.0.1",
            port=receive_port,
        )
        self.owner = OscControlIntegrationOwner(
            receiver_owner=receiver,
            settings_provider=lambda: self.settings,
            apply_settings=lambda _settings: None,
            application_provider=lambda: None,
            sender_provider=lambda: self.sender,
            state_provider=OscCanonicalState,
            language_state_provider=lambda: ("ko", "en", "en", "ko"),
            translation_model_normalizer=lambda settings: settings,
            query_service=self.service,
            local_listener_probe=self._probe,
            discovery_timeout_seconds=0.5,
        )
        self.values: list[dict[str, Any]] = []

    @staticmethod
    async def _probe(_host: str, _port: int) -> VrchatOscPresence:
        return VrchatOscPresence(vrchat_running=False, osc_listening=None)

    def choose(self, mode: str, receive_port: int, *, mute_sync: bool = False) -> None:
        osc = replace(
            self.settings.intent.osc,
            connection_mode=mode,
            port=CONFIGURED_SEND_PORT,
            send_port=CONFIGURED_SEND_PORT,
            receive_port=receive_port,
            vrc_mic_intercept=mute_sync,
        )
        self.settings = replace(self.settings, intent=replace(self.settings.intent, osc=osc))

    async def configure(self) -> None:
        await self.owner.configure(enabled=self.settings.intent.osc.vrc_mic_intercept)

    def _ports(self, output: dict[str, Any]) -> dict[int, str]:
        ports = {output["configured_receive_port"]: "configured"}
        if output["effective_receive_port"] is not None:
            ports.setdefault(output["effective_receive_port"], "bound")
        return ports

    def note(self, name: str) -> None:
        output = self.owner.output_snapshot()
        self.values.append(
            {
                "name": name,
                "output": comparable(output, self._ports(output)),
                "reports": REPORTS.take(),
            }
        )

    async def rediscover(self, name: str) -> None:
        result = await self.owner.retry_automatic_discovery()
        self.values.append(
            {
                "name": name,
                "result": comparable(result, self._ports(result["output"])),
                "reports": REPORTS.take(),
            }
        )


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


async def statuses() -> list[dict[str, Any]]:
    game = _Game()
    await game.start()
    connection = _Connection(free_port())
    owner = connection.owner
    await connection.configure()
    connection.note("starting")
    await connection.rediscover("asked while starting")
    connection.service.gate.set()
    await owner.wait_automatic_query_start()
    connection.note("no game")
    connection.service.announce("VRChat-Client-1", game.port)
    await owner.query_runtime.refresh()
    connection.note("game found")
    await connection.rediscover("asked with a game")
    game.speak({"OSC_IP": "127.0.0.1", "OSC_PORT": GAME_SEND_PORT}, avatar=503)
    await connection.rediscover("asked with a silent avatar")
    game.speak({"OSC_IP": "127.0.0.1"})
    await connection.rediscover("asked without a port")
    game.speak({}, status=500)
    await connection.rediscover("asked with a broken game")
    connection.service.gate.clear()
    await connection.rediscover("asked without an answer")
    connection.service.gate.set()
    game.speak({"OSC_IP": "127.0.0.1", "OSC_PORT": GAME_SEND_PORT})
    await owner.query_runtime.refresh()
    connection.note("game is back")

    connection.choose("off", free_port())
    await connection.configure()
    connection.note("off")
    connection.choose("off", connection.settings.intent.osc.receive_port, mute_sync=True)
    await connection.configure()
    connection.note("off with mute sync")
    connection.choose("manual", free_port())
    await connection.configure()
    connection.note("fixed ports")
    await connection.rediscover("asked with fixed ports")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as occupant:
        occupant.bind(("127.0.0.1", 0))
        connection.choose("manual", occupant.getsockname()[1])
        await connection.configure()
        connection.note("port in use")
    connection.sender.host = ""
    owner._publish_full()
    connection.note("nothing could be sent")
    connection.sender.host = "127.0.0.1"
    owner._publish_full()
    connection.note("sending works again")
    await owner.close()
    connection.note("closed")
    await connection.rediscover("asked after the end")

    failing = _Connection(free_port())
    failing.service.broken = True
    failing.service.gate.set()
    await failing.configure()
    await failing.owner.wait_automatic_query_start()
    failing.note("discovery failed to start")
    await failing.owner.close()

    broken = _Game()
    await broken.start()
    broken.speak({}, status=500)
    both = _Connection(free_port())
    both.service.gate.set()
    await both.configure()
    await both.owner.wait_automatic_query_start()
    both.service.announce("VRChat-Client-0", broken.port)
    both.service.announce("VRChat-Client-1", game.port)
    await both.rediscover("asked with a broken and a working game")
    await both.owner.close()
    game.server.close()
    broken.server.close()
    return connection.values + failing.values + both.values


async def export() -> None:
    product = logging.getLogger("puripuly_heart")
    product.setLevel(logging.INFO)
    write("chatbox", "pages", pages())
    write("chatbox", "formats", formats())
    write("chatbox", "timelines", [await timeline(seed) for seed in range(400)])
    write("osc", "packets", packets())
    write("osc", "parameters", parameters())
    write("osc", "oscquery", oscquery())
    product.addHandler(REPORTS)
    write("osc", "chatbox_failures", await chatbox_failures())
    write("osc", "status", await statuses())


if __name__ == "__main__":
    asyncio.run(export())
