"""Write how the Python app understands a spoken command to protocol/values/voice.

python scripts/protocol/export_voice.py            write every file
python scripts/protocol/export_voice.py --check    compare with the files already there

phrases.json    what a sentence means without asking a service, and the presets it names
requests.json   what is sent to each service, byte for byte
answers.json    what a service's answer means for a sentence, and what a broken answer is
feedback.json   how a finished command sounds, what the wrist shows the first and the second time
                it fails, and what stays in the settings
log.json        what the log keeps of a command
hints.json      the words the recognition of a command expects
sounds.json     the checksum of each sound at each volume
gestures.json   what the lines of the controller program do, with the clock and the microphone
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import random
import re
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/voice"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

CATALOGS = (
    (("Harbor", 11), ("별빛", 17), ("Aurora", 21)),
    (("山", 21), ("주말", 32), ("Evening", 56)),
    (("Blue", 4), ("Blue Sky", 8), ("", 0)),
    (("Night", 1), ("ＮＩＧＨＴ", 1), ("Number One", 3)),
    (("Sky and see", 2), ("두 번째", 3), ("Ёлка", 5)),
)
WORDED = ("tests/core/test_local_decision.py", "tests/core/test_voice_decisions.py")
VALUES_SAID = (
    "일본어",
    "영어",
    "러시아어",
    "중국어 간체",
    "韓国語",
    "英語",
    "中国語簡体字",
    "日语",
    "韩语",
    "繁體中文",
    "японский",
    "английский",
    "упрощённый китайский",
    "Japanese",
    "French",
    "simplified Chinese",
    "Chinese",
    "자동",
    "自動判定",
    "自动",
    "авто",
    "auto",
    "off",
    "영어로, 아니 일본어",
    "英語、いや、日本語",
    "英语，不对日语",
    "English, actually Korean",
    "2",
    "2번",
    "두 번째",
    "二",
    "第三",
    "３",
    "two",
    "third",
    "номер два",
    "первый",
    "1 말고 3",
    "one, sorry, two",
    "7",
    "Harbor",
    "별빛",
    "Aurora",
    "山",
    "주말",
    "Evening",
    "Blue Sky",
    "이",
)
POLITE = (
    "",
    "",
    "",
    "Please ",
    "could you ",
    "let's ",
    "пожалуйста, ",
    "请",
    "좀 ",
    "지금 ",
    "今から",
)
ENDINGS = ("", "", "", ".", "!", "?", "。", "...", " please", ", пожалуйста")
JOINS = (
    " and ",
    ", but ",
    ", ",
    " и ",
    ", а ",
    "、",
    "，",
    "并",
    " 그리고 ",
    "고 ",
    "て、",
    "하고, ",
)


def catalog(number: int):
    from puripuly_heart.core.voice_input.decision import CatalogSlot, DecisionContext

    return DecisionContext(
        tuple(
            CatalogSlot(slot, alias, revision)
            for slot, (alias, revision) in enumerate(CATALOGS[number], 1)
        )
    )


def rules() -> list[str]:
    from puripuly_heart.core.voice_input import local_decision as local
    from puripuly_heart.core.voice_input import local_phrases as words

    patterns = [
        *local._PRESETS,
        *(rule for _, rule in local._SWITCHES),
        *(rule for _, rule, _ in local._KEEP),
        local._OVERRIDE,
        *(rule for rule, _, _ in local._CAPTURE),
        local._PROHIBITION,
        local._STATUS,
        *(rule for _, rule in local._LANGUAGE_RULES),
        local._SECONDARY_OFF,
        *local._CONVERSATION,
        *(rule for _, _, rule in words._PREDICATES),
    ]
    return [rule if isinstance(rule, str) else rule.pattern for rule in patterns]


class Speaker:
    """Says something one of the rules is about."""

    def __init__(self, chance: random.Random) -> None:
        self.chance = chance

    def say(self, pattern: str) -> str:
        self.groups: dict[int, bool] = {}
        return self._all(re._parser.parse(pattern))

    def _all(self, parsed: Any) -> str:
        return "".join(self._one(*part) for part in parsed)

    def _one(self, kind: Any, value: Any) -> str:
        name = str(kind)
        chance = self.chance
        if name == "LITERAL":
            return chr(value)
        if name == "IN":
            return self._member(value)
        if name == "BRANCH":
            return self._all(chance.choice(value[1]))
        if name == "SUBPATTERN":
            if value[0] is not None:
                self.groups[value[0]] = True
            return self._all(value[3])
        if name in ("MAX_REPEAT", "MIN_REPEAT"):
            low, high, part = value
            if len(part) == 1 and str(part[0][0]) == "ANY":
                return chance.choice(VALUES_SAID)
            return "".join(self._all(part) for _ in range(chance.randint(low, min(high, 1))))
        if name == "GROUPREF_EXISTS":
            group, yes, no = value
            part = yes if self.groups.get(group) else no
            return self._all(part) if part else ""
        return ""

    def _member(self, members: Any) -> str:
        kind, value = self.chance.choice(members)
        if str(kind) == "RANGE":
            return chr(self.chance.randint(*value))
        return chr(value) if str(kind) == "LITERAL" else ""


def wide(text: str) -> str:
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text)


def altered(text: str, chance: random.Random) -> str:
    kind = chance.randrange(12)
    if kind == 0:
        return wide(text)
    if kind == 1:
        return text.upper()
    if kind == 2:
        return f"  {text.replace(' ', '  ')} "
    if kind == 3 and len(text) > 2:
        at = chance.randrange(len(text))
        return text[:at] + text[at + 1 :]
    if kind == 4:
        at = chance.randrange(len(text) + 1)
        return text[:at] + " " + text[at:]
    if kind == 5:
        return text.title()
    return text


def written_in_tests() -> list[str]:
    found = []
    for name in WORDED:
        for node in ast.walk(ast.parse((ROOT / name).read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and (" " in node.value or not node.value.isascii())
            ):
                found.append(node.value)
    return found


def sentences() -> list[str]:
    chance = random.Random(720)
    speaker = Speaker(chance)
    patterns = rules()
    found = written_in_tests()
    for pattern in patterns:
        for _ in range(14):
            said = speaker.say(pattern)
            found.append(altered(chance.choice(POLITE) + said + chance.choice(ENDINGS), chance))
    for _ in range(500):
        first, second = (speaker.say(chance.choice(patterns)) for _ in range(2))
        found.append(altered(first + chance.choice(JOINS) + second, chance))
    return [text for text in dict.fromkeys(found) if "\n" not in text and len(text) <= 160]


def meant(settings: Any) -> Any:
    if settings is None:
        return None
    goals = [
        [goal.intent.value, asdict(goal.argument) if is_dataclass(goal.argument) else goal.argument]
        for goal in settings.goals
    ]
    return {"goals": goals, "omissions": [str(omission) for omission in settings.omissions]}


def understood(call: Any, *arguments: Any) -> Any:
    from puripuly_heart.core.voice_input.decision import RejectedDecision

    try:
        return meant(call(*arguments))
    except RejectedDecision as refused:
        return str(refused)


def phrases() -> dict[str, Any]:
    from puripuly_heart.core.voice_input.decision import RejectedDecision
    from puripuly_heart.core.voice_input.local_decision import interpret_local, validate_preset

    cases = []
    for index, text in enumerate(sentences()):
        number = 0 if index % 3 else index // 3 % len(CATALOGS)
        context = catalog(number)
        named = []
        for slot in (1, 2, 3):
            try:
                validate_preset(text, context, slot)
            except RejectedDecision:
                continue
            named.append(slot)
        cases.append([text, number, understood(interpret_local, text, context), named])
    return {"catalogs": CATALOGS, "cases": cases}


def answering(respond: Any, build: Any, text: str, number: int) -> Any:
    import httpx

    from puripuly_heart.core.voice_input.decision import (
        DecisionTransient,
        DecisionUnavailable,
        RejectedDecision,
    )
    from puripuly_heart.providers import decision

    async def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(respond))

    async def ask() -> Any:
        from contextlib import AsyncExitStack

        async with AsyncExitStack() as resources:
            return await build(decision).classify(text, catalog(number), lambda: 1.0, resources)

    known = decision.open_client
    decision.open_client = client
    try:
        return ["accepted", meant(asyncio.run(ask()))]
    except RejectedDecision as refused:
        return ["rejected", str(refused)]
    except DecisionUnavailable as refused:
        return ["unavailable", str(refused)]
    except DecisionTransient:
        return ["unavailable", "temporary_provider_failure"]
    finally:
        decision.open_client = known


SERVICES = {
    "openrouter_decider": lambda decision: decision.DeciderDecisions("synthetic", "someone"),
    "gemini_decision": lambda decision: decision.GeminiDecisions("synthetic"),
}


def requests() -> list[dict[str, Any]]:
    import httpx

    cases = []
    for service, build in SERVICES.items():
        for number, text in (
            (0, '전부 켜되 "듣기"는 끄고\\말하기는 그대로.\t앱도 종료해 \x1f\x7f 😀'),
            (4, "Поставь Ёлку, пожалуйста"),
        ):
            sent: list[httpx.Request] = []

            def respond(request: httpx.Request, sent: list = sent) -> httpx.Response:
                sent.append(request)
                return httpx.Response(501)

            answering(respond, build, text, number)
            headers = {
                name: sent[0].headers.get(name)
                for name in (
                    "content-type",
                    "authorization",
                    "http-referer",
                    "x-openrouter-title",
                    "x-goog-api-key",
                )
            }
            cases.append(
                {
                    "service": service,
                    "catalog": number,
                    "text": text,
                    "headers": headers,
                    "body": sent[0].content.decode("utf-8"),
                }
            )
    return cases


def usual() -> dict[str, str]:
    from puripuly_heart.providers.decision_settings import DECIDER_QUESTIONS

    first = {name: next(iter(ask["criteria"])) for name, ask in DECIDER_QUESTIONS.items()}
    return {**first, "scope": "apply", "preset": "none"}


def chosen(chance: random.Random) -> dict[str, str]:
    from puripuly_heart.providers.decision_settings import DECIDER_QUESTIONS

    answers = usual()
    changed = {}
    for name in chance.sample(sorted(answers), chance.randrange(1, 5)):
        criteria = (
            ["none", "1", "2", "3"]
            if name == "preset"
            else list(DECIDER_QUESTIONS[name]["criteria"])
        )
        changed[name] = chance.choice(criteria)
    talk, listen = (
        {"absent": changed.get("all", "none")}.get(changed.get(key, "absent"), changed.get(key))
        for key in ("talk", "listen")
    )
    if chance.random() < 0.85:
        on = [key for key, value in (("talk", talk), ("listen", listen)) if value == "on"]
        changed["capture"] = "both" if len(on) == 2 else on[0] if on else "none"
    if chance.random() < 0.8 and changed.get("scope", "apply") != "apply":
        del changed["scope"]
    if chance.random() < 0.6:
        directions = chance.choice(
            ["both", "self", "peer", "secondary", "self_peer", "both_secondary"]
        )
        changed["directions"] = directions
        for key, wanted in (
            ("primary_value", {"both", "self"}),
            ("peer_value", {"peer"}),
            ("secondary_value", {"secondary"}),
        ):
            if wanted & set(directions.split("_")):
                changed[key] = chance.choice(["ja", "en", "zh-CN", "zh-TW", "ko"])
    return {name: value for name, value in changed.items() if value != answers[name]}


SAID_TO_SERVICES = (
    "Turn everything on, stop listening to me",
    "Start my mic and listen to my partner in Traditional Chinese",
    "Stop recognizing the other speaker",
    "I said enable the microphone",
    "Show status then turn captions off",
    "내 말과 상대방 말을 인식해 줘, 간체로",
    "전부 끄고 마이크는 켜 줘",
    "프리셋 두 번째로 바꾸고 듣기 꺼",
    "마이크 켜지 말고 상태 알려 줘",
    "マイクをオンにして、繁体字で",
    "相手の声を拾って、全部オフ",
    "設定を見せて、その後字幕をオンにして",
    "打开所有功能，关闭麦克风",
    "识别对方的声音，用简体",
    "如果可以就打开麦克风",
    "Включи всё, кроме микрофона",
    "Выключи прослушивание собеседника",
    "Use slot 2 and make the words disappear",
    "Harbor, no, Aurora please",
)


def native(service: str, answers: dict[str, str], **changes: Any) -> dict[str, Any]:
    said: dict[str, Any] = {
        name: {"type": "choice", "choice": value} for name, value in answers.items()
    }
    if service == "gemini_decision":
        said["scope"]["confidence"] = 0.6
        return {"answers": said, **changes}
    return {
        "model": "perplexity/pplx-decider-v1.3:free",
        "provider": "Perplexity",
        "usage": {"cost": 0},
        "answers": said,
        **changes,
    }


def responses() -> list[dict[str, Any]]:
    import httpx

    cases: list[dict[str, Any]] = []

    def add(service: str, status: int, body: str, text: str = "Hide captions") -> None:
        def respond(_: httpx.Request) -> httpx.Response:
            return httpx.Response(status, content=body.encode("utf-8"))

        result = answering(respond, SERVICES[service], text, 0)
        cases.append(
            {"service": service, "status": status, "body": body, "text": text, "result": result}
        )

    hides = {**usual(), "captions": "off"}
    for service in SERVICES:
        good = native(service, hides)
        texts = [json.dumps(good)]
        for name in ("model", "provider", "usage", "answers"):
            texts.append(json.dumps({key: value for key, value in good.items() if key != name}))
        for changes in (
            {"model": "perplexity/pplx-decider-v1.3-20261112"},
            {"model": "perplexity/other"},
            {"provider": "Other"},
            {"usage": {"cost": 0.0}},
            {"usage": {"cost": 0.01}},
            {"usage": {"cost": True}},
            {"usage": {"cost": "0"}},
            {"usage": []},
            {"error": None},
            {"answers": []},
            {"answers": {**good["answers"], "more": {"type": "choice", "choice": "no"}}},
            {"answers": {**good["answers"], "talk": {"type": "text", "choice": "on"}}},
            {"answers": {**good["answers"], "talk": "on"}},
            {"answers": {**good["answers"], "talk": {"type": "choice", "choice": "maybe"}}},
            {"answers": {**good["answers"], "talk": {"type": "choice", "choice": None}}},
        ):
            texts.append(json.dumps({**good, **changes}))
        for scope, confidence in (
            ("apply", 0.59),
            ("apply", 1),
            ("mention", 0.1),
            ("apply", None),
            ("apply", True),
        ):
            answers = {**good["answers"]}
            answers["scope"] = {"type": "choice", "choice": scope, "confidence": confidence}
            texts.append(json.dumps({**good, "answers": answers}))
        repeated = json.dumps(good)[:-1] + ', "answers": {}}'
        texts += ["", "[]", "null", "{", '{"a": NaN}', repeated]
        for body in texts:
            add(service, 200, body)
        for status in (201, 204, 301, 400, 401, 402, 403, 404, 408, 410, 429, 500, 501, 503):
            add(service, status, "{}" if status != 204 else "")
        for code in ("safety", "blocklist", "other", 7):
            add(service, 400, json.dumps({"error": {"code": code}}))
        add(service, 400, '{"error": "safety"}')
    return cases


def answers() -> dict[str, Any]:
    from puripuly_heart.providers.decision_settings import decode_answers

    chance = random.Random(721)
    texts = [text for text in written_in_tests() if len(text) <= 160] + list(SAID_TO_SERVICES) * 6
    base = usual()
    cases = []
    while len(cases) < 1200:
        text, changed = chance.choice(texts), chosen(chance)
        number = chance.randrange(2)
        result = understood(decode_answers, text, catalog(number), {**base, **changed})
        cases.append([text, number, changed, result])
    return {
        "catalogs": CATALOGS,
        "usual": base,
        "cases": cases,
        "responses": responses(),
    }


STATUSES = (
    "applied",
    "applied",
    "noop",
    "rejected",
    "partial",
    "degraded",
    "failed",
    "cancelled",
    "skipped",
    "unattempted",
)
REASONS = (
    "empty_preset",
    "desktop_peer_consent_required",
    "capture_not_converged",
    "state_changed",
    "execution_timeout",
    "slot_revision_conflict",
    "superseded",
    "input_retired",
    "tracking",
    "interpretation_omissions",
    "connect_voice_classifier",
    "classification_refused",
    "outside",
    "brush",
    "limit",
    "microphone_not_ready",
    "microphone_failed",
    "microphone_interrupted",
    "recognition_failed",
    "sealed_timeout",
    "disabled",
    "hand_changed",
    "turn_timeout",
    "deadline",
    "host_stopping",
    "configuration_unavailable",
    "settings_changed",
    "invalid_operand",
    "script",
)
GOALS = (
    ("apply_preset", {"slot": 2, "revision": 7}),
    ("set_lang_both", "ja"),
    ("set_self_target", "zh-TW"),
    ("set_peer_source", "en"),
    ("set_peer_auto", None),
    ("set_self_dst2", None),
    ("set_self_dst2", "ru"),
    ("toggle_talk", True),
    ("toggle_captions", False),
    ("toggle_all", {"talk": "keep", "listen": False, "translation": True, "captions": True}),
)


def receipt(chance: random.Random) -> dict[str, Any]:
    goals = []
    for intent, argument in chance.sample(GOALS, chance.randrange(4)):
        row = {
            "intent": intent,
            "argument": argument,
            "status": chance.choice(STATUSES),
            "reason": chance.choice(REASONS),
        }
        if intent.startswith("toggle_"):
            wanted = argument if intent == "toggle_all" else {intent[7:]: argument}
            row["controls"] = {
                key: {
                    "requested": on,
                    "status": chance.choice(STATUSES),
                    "reason": chance.choice(REASONS),
                }
                for key, on in wanted.items()
                if on != "keep"
            }
        goals.append(row)
    if chance.random() < 0.2:
        goals = [observing(chance)]
    elif chance.random() < 0.1:
        goals.append(observing(chance))
    return {
        "status": chance.choice([status for status in STATUSES if status != "unattempted"]),
        "reason": chance.choice([None, *REASONS]),
        "goals": goals,
    }


def observing(chance: random.Random) -> dict[str, Any]:
    active = chance.choice([None, 1, 3])
    observation = {
        "presets": [
            {"slot": slot, "active": slot == active, "state": "matching"} for slot in (1, 2, 3)
        ],
        "languages": {
            "self_source": chance.choice(["ko", "en"]),
            "self_target": chance.choice(["ja", "zh-CN"]),
        },
        "controls": {
            key: {"effective": chance.random() < 0.5}
            for key in ("talk", "listen", "translation", "captions")
        },
    }
    return {"intent": "status", "argument": None, "status": "applied", "observation": observation}


def feedback() -> dict[str, Any]:
    from functools import partial

    from puripuly_heart.app.services.voice_feedback import VoiceFeedbackOwner, voice_result
    from puripuly_heart.core.i18n import t_for_locale

    localize = partial(t_for_locale, "en")

    def left(made: Any) -> Any:
        return (
            None
            if made is None
            else [[[li.text, li.kind, li.reason] for li in made.lines], made.note]
        )

    def answer(event: dict[str, Any], made: dict[str, Any] | None) -> list[Any]:
        cues: list[str] = []
        texts: list[list[str]] = []
        owner = VoiceFeedbackOwner(
            receipt=lambda _operation: made,
            show=lambda lines: texts.append(list(lines)),
            cues=(cues.append,),
            localize=localize,
        )
        shown = []
        for turn in (1, 2):
            texts.clear()
            owner.observe({"session": "s", "epoch": 1, "turn": turn, "terminal": True, **event})
            shown.append(texts[0] if texts else [])
        return [cues[0] if cues else None, *shown, left(voice_result(event, made, localize))]

    chance = random.Random(722)
    receipts = []
    for _ in range(300):
        made = receipt(chance)
        event = {"kind": "execution", **made}
        receipts.append({"receipt": made, "answer": answer(event, made)})
    ends = []
    for kind, status in (
        ("cancelled", None),
        ("failed", None),
        ("decision", "rejected"),
        ("decision", "unavailable"),
        ("decision", "cancelled"),
    ):
        for reason in REASONS:
            event = {"kind": kind, "status": status, "reason": reason}
            ends.append({**event, "answer": answer(event, None)})
    return {"receipts": receipts, "ends": ends}


def log() -> list[dict[str, Any]]:
    from puripuly_heart.app.services.voice_command_log import VoiceCommandLog
    from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
    from puripuly_heart.core.voice_input.capture import VoiceCommandOutcome
    from puripuly_heart.core.voice_input.decision import (
        DecisionResult,
        DecisionStatus,
        RouteTrial,
        VoiceDecisionOutcome,
    )
    from puripuly_heart.core.voice_input.recognition import CommandRecording

    def ready(turn: int, at: int = 1_000) -> dict[str, Any]:
        return {"kind": "capture_ready", "turn": turn, "at_ms": at}

    def ended(turn: int, sound: list[list[float]]) -> dict[str, Any]:
        return {
            "kind": "capture_ended",
            "turn": turn,
            "at_ms": 2_500,
            "recognizer": "soniox",
            "sound": sound,
        }

    def heard(turn: int, text: str) -> dict[str, Any]:
        return {"kind": "transcript_ready", "turn": turn, "at_ms": 2_801, "text": text}

    def decided(turn: int, status: str, route: str | None, reason: str | None, *trials: Any):
        return {
            "kind": "decision",
            "turn": turn,
            "at_ms": 5_600,
            "status": status,
            "route": route,
            "reason": reason,
            "trials": trials,
        }

    def carried(turn: int, made: dict[str, Any], omissions: tuple[str, ...]) -> dict[str, Any]:
        return {"kind": "execution", "turn": turn, "at_ms": 5_934, "omissions": omissions, **made}

    chance = random.Random(724)
    soft, loud = [[8_000, 0.03125], [16_000, -0.5]], [[27_200, 1.0]]
    cases = [
        [
            ready(3),
            ended(3, soft),
            heard(3, "번역 껴 줘"),
            decided(
                3,
                "rejected",
                "gemini_decision",
                "nothing",
                ("openrouter_decider", "route_timeout", 2_200),
                ("gemini_decision", "nothing", 600),
            ),
        ],
        [
            ready(1),
            ended(1, loud),
            heard(1, "a"),
            decided(1, "cancelled", None, "input_lost", ("openrouter_decider", "no_key", 0)),
        ],
        [ready(1), ended(1, [[3, 0.0]]), {**ready(1, 2_600), "kind": "failed", "reason": "x"}],
        [{**ready(1, 500), "kind": "cancelled", "reason": "brush"}],
        [
            {**ready(1, 500), "kind": "cancelled", "reason": "outside"},
            ready(2),
            {**ready(2, 1_400), "kind": "failed", "reason": "recognition_failed"},
        ],
    ]
    for turn in range(1, 25):
        made = receipt(chance)
        omissions = chance.choice(((), ("unsupported",), ("invalid", "unclear")))
        trials = chance.choice(((), (("gemini_decision", "accepted", 431),)))
        cases.append(
            [
                ready(turn),
                ended(turn, chance.choice((soft, loud))),
                heard(turn, "전부 켜"),
                decided(turn, "accepted", "gemini_decision" if trials else "local", None, *trials),
                carried(turn, made, omissions),
            ]
        )

    import numpy as np

    def written(steps: list[dict[str, Any]]) -> list[Any]:
        lines: list[Any] = []
        now = [0.0]
        made: list[Any] = [None]
        kept = VoiceCommandLog(
            lambda *, heard, facts: lines.append([heard, facts]),
            lambda _operation: made[0],
            clock=lambda: now[0],
        )
        for step in steps:
            now[0] = step["at_ms"] / 1000
            who = VoiceInputIdentity("s", 1, step["turn"])
            if step["kind"] == "decision":
                status = DecisionStatus(step["status"])
                result = DecisionResult(status, step["route"], step["reason"])
                trials = tuple(RouteTrial(*trial) for trial in step["trials"])
                kept.decision(VoiceDecisionOutcome(who, result, trials))
            elif step["kind"] == "execution":
                made[0] = {"goals": step["goals"], "omissions": step["omissions"]}
                told = {"session": "s", "epoch": 1, "operation_id": "op", "terminal": True}
                kept.execution({**step, **told})
            else:
                audio = None
                if "sound" in step:
                    recording = CommandRecording(16_000)
                    for length, level in step["sound"]:
                        recording._append(np.full(length, level, np.float32))
                    audio = recording.measured(step["recognizer"])
                kept.capture(
                    VoiceCommandOutcome(
                        step["kind"], who, step.get("reason"), step.get("text"), audio
                    )
                )
        return lines

    return [{"steps": steps, "written": written(steps)} for steps in cases]


def hints() -> list[dict[str, Any]]:
    from dataclasses import replace

    from puripuly_heart.app.wiring.wiring_stt_factory import (
        build_self_capture_session_config_from_vnext,
    )
    from puripuly_heart.app.wiring.wiring_voice_command_hints import (
        build_voice_command_stt_request,
    )
    from puripuly_heart.config.settings_vnext.preset_projection import snapshot_preset
    from puripuly_heart.config.settings_vnext.preset_schema import PresetSettings, PresetSlot
    from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext

    def speaking(settings: AppSettingsVNext, **languages: str) -> AppSettingsVNext:
        intent = settings.intent
        changed = replace(intent.languages, **languages)
        return replace(settings, intent=replace(intent, languages=changed))

    def used(target: str, secondary: str, peer: str) -> dict[str, str]:
        return {
            "target_language": target,
            "secondary_target_language": secondary,
            "peer_source_language": peer,
        }

    no_presets = [["", None], ["", None], ["", None]]
    presets = [
        [" 친구방 ", used("ja", "", "en")],
        ["", used("th", "ru", "ko")],
        ["Aurora", used("zh-TW", "en", "zh-CN")],
    ]
    asked = [
        ("soniox", source, used("zh-CN", "", "ja"), ["VRChat", " 마이크 "], presets)
        for source in ("ko", "en", "ja", "zh-CN", "zh-TW", "ru", "th")
    ]
    for source in ("ko", "en", "ja", "zh-CN", "zh-TW", "ru", "th"):
        asked.append(("soniox", source, used("en", "ko", ""), None, no_presets))
    for provider in (
        "deepgram",
        "gemini_transcribe",
        "elevenlabs_scribe",
        "qwen_audio",
        "rolling_free",
        "local_kanaria_ja",
        "local_cpu_auto",
    ):
        asked.append((provider, "ja", used("en", "", "zh-CN"), ["ことば"], presets))
    cases = []
    for provider, source, languages, own, slots in asked:
        settings = speaking(AppSettingsVNext(), source_language=source, **languages)
        saved = [
            PresetSlot(number, alias, 1, chosen and snapshot_preset(speaking(settings, **chosen)))
            for number, (alias, chosen) in enumerate(slots, 1)
        ]
        intent = settings.intent
        stt = replace(
            intent.stt,
            provider=provider,
            custom_vocabulary_enabled=own is not None,
            custom_terms={source: own or ["unused"]},
        )
        settings = replace(
            settings,
            intent=replace(intent, stt=stt, presets=PresetSettings(slots=tuple(saved))),
        )
        config = build_self_capture_session_config_from_vnext(settings)
        request = build_voice_command_stt_request(config, settings)
        resolved = request.config
        cases.append(
            {
                "provider": provider,
                "source": source,
                "languages": languages,
                "own": own,
                "presets": slots,
                "words": request.command_terms or resolved.custom_terms.get(source, ()),
            }
        )
    return cases


def sounds() -> list[list[Any]]:
    from zlib import crc32

    from puripuly_heart.core.voice_input.sounds import CommandSounds

    played: list[bytes] = []
    player = CommandSounds(ROOT / "src/puripuly_heart/data/voice_input/sounds", play=played.append)
    cases = []
    for name in ("ready", "applied", "turned_off", "check"):
        for volume in (10, 30, 70, 100):
            player.play(name, volume)
            cases.append([name, volume, crc32(played[-1])])
    return cases


CALM = (
    ("rearmed", None),
    ("candidate", None),
    ("admitted", None),
    ("released", None),
    ("rearmed", None),
)
WRONG = (
    ("waiting", "runtime"),
    ("waiting", "neutral"),
    ("waiting", None),
    ("cancelled", "brush"),
    ("cancelled", "outside"),
    ("cancelled", "limit"),
    ("cancelled", None),
    ("lost", "tracking"),
    ("lost", "neutral"),
    ("rearmed", "input"),
    ("started", None),
    ("ready", None),
    *CALM,
)


def lines_of_one_session(chance: random.Random) -> list[dict[str, Any]]:
    now = 50_000
    steps: list[dict[str, Any]] = []
    seq, epoch, turn, ms, last = 0, 0, 0, 0, 0
    origin = now

    def tell(kind: str, reason: str | None) -> None:
        nonlocal seq, ms, now
        wait = chance.choice((5, 40, 200, 200, 900, 2_500) if chance.random() < 0.9 else (6_100,))
        now += wait
        lag = (
            chance.choice((0, 0, 0, 3, 40)) if chance.random() < 0.97 else chance.choice((-5, 251))
        )
        ms = max(ms, now - origin - lag) if lag >= 0 else now - origin - lag
        seq += 1
        frame: dict[str, Any] = {
            "v": 1,
            "session": "$",
            "seq": seq,
            "ms": ms,
            "epoch": epoch,
            "turn": turn,
            "kind": kind,
        }
        if reason is not None:
            frame["reason"] = reason
        if kind == "started":
            frame["clock_ms"] = origin + ms
        if chance.random() < 0.02:
            name = chance.choice(("v", "seq", "epoch", "turn", "ms", "session", "clock_ms"))
            frame[name] = (
                "other" if name == "session" else frame.get(name, 0) + chance.choice((1, -1))
            )
        text = json.dumps(frame)
        if chance.random() < 0.005:
            text = text[:-1]
        steps.append({"now": now, "line": text})

    tell("started", None)
    for _ in range(chance.randrange(1, 4)):
        for _ in range(chance.randrange(2)):
            epoch = turn = 0
            tell("waiting", chance.choice(("runtime", "tracking", "input", "neutral")))
        epoch, turn = last + 1, 0
        last = epoch
        tell("rearmed", None)
        ends = False
        for _ in range(chance.randrange(4)):
            turn += 1
            tell("candidate", None)
            opened = chance.random() < 0.8
            if opened:
                steps.append({"now": now, "microphone": chance.random() < 0.95})
            if chance.random() < 0.15:
                tell("cancelled", chance.choice(("brush", "outside", "input")))
            else:
                tell("admitted", None)
                if not opened and chance.random() < 0.7:
                    steps.append({"now": now, "microphone": True})
                if chance.random() < 0.1:
                    ends = True
                    break
                if chance.random() < 0.8:
                    tell("released", None)
                else:
                    tell("cancelled", chance.choice(("outside", "tracking", "limit", "brush")))
            if chance.random() < 0.06:
                tell(*chance.choice(WRONG))
            tell("rearmed", None)
        if ends or chance.random() < 0.6:
            turn = 0
            tell("lost", chance.choice(("runtime", "tracking", "input")))
        else:
            break
    return steps


def gestures() -> list[dict[str, Any]]:
    from puripuly_heart.core.voice_input import authority

    chance = random.Random(723)
    clock = [0]
    known = authority._clock_ms
    authority._clock_ms = lambda: clock[0]

    async def run(steps: list[dict[str, Any]]) -> list[Any]:
        said: list[Any] = []
        clock[0] = steps[0]["now"]
        session = authority.InputSession(
            "00000000-0000-4000-8000-000000000001", "left", lambda event: said.append(event)
        )
        seen = []
        for step in steps:
            clock[0] = step["now"]
            said.clear()
            if "line" in step:
                line = step["line"].replace('"$"', json.dumps(session.session))
                try:
                    session.accept(line.encode("utf-8") + b"\n")
                except authority.FrameError as wrong:
                    session.retire(str(wrong))
            else:
                here = authority.VoiceInputIdentity(session.session, session.epoch, session.turn)
                session.acknowledge_capture(
                    here, microphone_available=step["microphone"], buffer_available=True
                )
            sealed = [event.can_seal for event in said if event.kind == "released"]
            seen.append(
                [
                    session.state,
                    session.reason,
                    session.epoch,
                    session.turn,
                    session.available,
                    session.capture_available,
                    session.ready,
                    sealed[0] if sealed else None,
                ]
            )
        session.retire("disabled")
        return seen

    cases = []
    try:
        for _ in range(120):
            steps = lines_of_one_session(chance)
            seen = asyncio.run(run(steps))
            failed = next((i for i, row in enumerate(seen) if row[0] == "failed"), len(seen))
            kept = steps[: failed + 2]
            cases.append({"steps": kept, "seen": seen[: failed + 2]})
    finally:
        authority._clock_ms = known
    return cases


def text(value: Any) -> str:
    if isinstance(value, dict):
        parts = [
            f"{json.dumps(name)}: "
            + (rows(part) if isinstance(part, list) else json.dumps(part, ensure_ascii=False))
            for name, part in value.items()
        ]
        return "{\n" + ",\n".join(parts) + "\n}\n"
    return rows(value) + "\n"


def rows(values: list[Any]) -> str:
    return "[\n" + ",\n".join(json.dumps(value, ensure_ascii=False) for value in values) + "\n]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, value in (
        ("phrases", phrases()),
        ("requests", requests()),
        ("answers", answers()),
        ("feedback", feedback()),
        ("log", log()),
        ("hints", hints()),
        ("sounds", sounds()),
        ("gestures", gestures()),
    ):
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
