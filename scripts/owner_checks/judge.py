"""Turns a record into one answer for each of the owner's checks, and asks what no record can know.

Four answers are possible: worked, failed, not tried, only you can tell. Nothing that was not seen
counts as working. A check the owner says he tried, and of which a complete record shows nothing,
has failed. Once something was hidden from the recorder, what it did not see is "only you can
tell", unless the owner says he did not try it.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

RECORD = "record.jsonl"
WORKED = "worked"
FAILED = "failed"
NOT_TRIED = "not tried"
YOURS = "only you can tell"

EVENING_SECONDS = 3600
AFTER_AVATAR_SECONDS = 10
CAUSE_SECONDS = 3
SETTLING_SECONDS = 15
CARD_SECONDS = 60
SHORTLY_BEFORE = 5
UNDER_WAY_SECONDS = 120
WATCHED_SHARE = 0.9
GREW_SAMPLES = 40
GREW_MEGABYTES = 100
GREW_SHARE = 0.2
ENOUGH_SHARE = 0.9
SHOWN_TIMES = 5
SERVICES = {
    "chatgpt": ("ChatGPT", ("chatgpt",)),
    "openrouter": ("OpenRouter", ("openrouter",)),
    "discord": ("Discord", ("managed",)),
    "qq": ("QQ", ("managed_china",)),
}
GOOD = ("applied", "noop")
HER_OWN_LOOKS = ("accounts.managed.refresh", "osc.discovery.retry", "models.retry")
REFUSED_RETURNS = {
    "no_state": "the browser came back without the proof (state) that belongs to this sign-in",
    "other_state": "the browser came back with the proof (state) of another sign-in",
    "no_answer": "the browser came back without an answer",
}
BLIND = {
    "the_app_ran_before_the_record": "the app already ran before the record began",
    "the_log_lost_lines": "the app lost lines of its log, and may have lost more later",
    "not_connected_to_the_app": "the app ran, but the recorder was not connected to it",
    "events_were_lost": "the app announced more than the recorder could read",
    "the_log_could_not_be_read": "the log could not be read",
    "log_lines_were_lost": "the log started over before it was read",
    "the_pc_slept_or_the_recorder_was_held_up": "the PC slept, or the recorder was held up",
    "the_recorder_ended_without_being_stopped": "the recorder ended without being stopped",
}

LINE_FACTS = ("line", "said", "translated", "line_failed", "withdrawn", "chatbox", "caption")

type Fact = Mapping[str, Any]
type Span = tuple[float, float]


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    choices: tuple[str, ...] = ()

    @property
    def number(self) -> bool:
        return not self.choices


YES_NO = ("yes", "no")


def yes_no(key: str, text: str) -> Question:
    return Question(key, text, YES_NO)


@dataclass
class Row:
    key: str
    part: str
    title: str
    answer: str
    seen: list[str] = field(default_factory=list)
    rests_on: str = ""
    questions: tuple[Question, ...] = ()
    tried: str = ""
    tried_as: str = ""

    @property
    def tried_key(self) -> str:
        return f"tried_{self.tried_as or self.key}"


class Facts:
    def __init__(self, facts: Iterable[Fact]) -> None:
        self.all = sorted(facts, key=lambda fact: fact["at"])
        if not self.all:
            raise SystemExit("the record is empty")
        self.began = self.all[0]["at"]
        self.ended = self.all[-1]["at"]
        self.blind = [
            (fact["since"], fact["until"], fact["why"])
            for fact in self.all
            if fact["kind"] == "blind"
        ]
        if not self.of("stopped"):
            why = "the_recorder_ended_without_being_stopped"
            self.blind.append((self.ended, self.ended, why))
        self.missed_some = bool(self.blind or self.of("recorder_trouble"))

    def of(self, kind: str, **wanted: Any) -> list[Fact]:
        return [
            fact
            for fact in self.all
            if fact["kind"] == kind
            and all(fact.get(name) == value for name, value in wanted.items())
        ]

    def at(self, moment: float, kind: str, **wanted: Any) -> Fact | None:
        before = [fact for fact in self.of(kind, **wanted) if fact["at"] <= moment]
        return before[-1] if before else None

    def runs(self, program: str) -> list[tuple[float, float]]:
        times, since = [], None
        for fact in self.of("program", name=program):
            if fact["runs"] and since is None:
                since = fact["at"]
            elif not fact["runs"] and since is not None:
                times.append((since, fact["at"]))
                since = None
        return times + ([(since, self.ended)] if since is not None else [])

    def ran(self, program: str, moment: float) -> bool:
        return any(since <= moment <= until for since, until in self.runs(program))

    def hidden(self) -> list[Span]:
        return [(since, until) for since, until, _ in self.blind]

    def app_ran(self) -> list[tuple[float, float]]:
        times, since = [], None
        for fact in self.all:
            if fact["kind"] == "app" and since is None:
                since = fact["at"]
            elif fact["kind"] == "app_gone" and since is not None:
                times.append((since, fact["at"]))
                since = None
        return times + ([(since, self.ended)] if since is not None else [])

    def causes(self, since: float, until: float) -> str:
        """The failures the app itself reported around a time."""
        codes = [
            f"{fact.get('component', kind)}: {fact[name]}"
            for kind, name in (("failure", "code"), ("captions", "failure"))
            for fact in self.of(kind)
            if since - 1 <= fact["at"] <= until + CAUSE_SECONDS and fact.get(name)
        ]
        return ", ".join(dict.fromkeys(codes)) or "the app named no cause"

    def lines(self) -> dict[int, dict[str, Any]]:
        """Every line of the conversation, with the time each thing happened to it."""
        lines: dict[int, dict[str, Any]] = {}
        for fact in self.all:
            if fact["kind"] in LINE_FACTS:
                line = lines.setdefault(fact["line"], {"channel": fact["channel"]})
                line.setdefault(fact["kind"], fact["at"])
                for name in ("origin", "service", "target", "words"):
                    if name in fact:
                        line.setdefault(name, fact[name])
        return {number: line for number, line in lines.items() if "line" in line}


def overlap(left: Iterable[Span], right: Iterable[Span]) -> list[Span]:
    right = list(right)
    both = ((max(a, c), min(b, d)) for a, b in left for c, d in right)
    return [(since, until) for since, until in both if since < until]


def length(spans: Iterable[Span]) -> float:
    total, reached = 0.0, float("-inf")
    for since, until in sorted(spans):
        total += max(0.0, until - max(since, reached))
        reached = max(reached, until)
    return total


def read(folder: Path) -> Facts:
    facts = []
    for line in (folder / RECORD).read_text("utf-8").splitlines():
        try:
            facts.append(json.loads(line))
        except ValueError:
            continue
    return Facts(facts)


def clock(moment: float) -> str:
    return datetime.fromtimestamp(moment).strftime("%H:%M:%S")


def times(facts: Iterable[float]) -> str:
    moments = [clock(at) for at in facts]
    more = f" and {len(moments) - SHOWN_TIMES} more" if len(moments) > SHOWN_TIMES else ""
    return ", ".join(moments[:SHOWN_TIMES]) + more


def seconds(gaps: list[float]) -> str:
    return f"{median(gaps):.1f} s in the middle, {max(gaps):.1f} s at most"


STATE = "what the app shows its windows"
LOG = "the app's log"


def sign_in(facts: Facts, service: str) -> Row:
    name, connections = SERVICES[service]
    title = f"{name} sign-in, then one translated line"
    row = Row(f"sign_in_{service}", "At the desk", title, NOT_TRIED, rests_on=f"{LOG}; {STATE}")
    row.tried = f"{name} 로그인"
    ended = [
        fact
        for command in ("accounts.sign_in", "auth.login")
        for fact in facts.of("command", command=command, service=service)
    ]
    good = [fact for fact in ended if fact["status"] in GOOD]
    for fact in ended:
        cause = f" ({fact['code']})" if fact.get("code") else ""
        row.seen.append(f"{clock(fact['at'])} sign-in {fact['status']}{cause}")
    returned = facts.of("return_refused", service=service)
    for fact in returned:
        reason = REFUSED_RETURNS.get(fact["reason"], fact["reason"])
        row.seen.append(f"{clock(fact['at'])} {reason}")
    if not good:
        refused = [fact for fact in ended if fact["status"] not in ("cancelled", "interrupted")]
        if refused or returned:
            row.answer = FAILED
        if refused:
            row.seen.append(f"cause: {facts.causes(refused[-1]['at'], refused[-1]['at'])}")
        return row
    since = good[-1]["at"]
    after = [
        line
        for line in facts.lines().values()
        if line["line"] >= since and line.get("service") in connections
    ]
    translated = [line["translated"] for line in after if "translated" in line]
    failed = [line for line in after if "line_failed" in line]
    if translated:
        row.answer = WORKED
        row.seen.append(f"{clock(translated[0])} first line translated through it")
    elif failed:
        row.answer = FAILED
        cause = facts.causes(failed[0]["line"], failed[0]["line_failed"])
        row.seen.append(f"{clock(failed[0]['line_failed'])} the line failed ({cause})")
    else:
        row.seen.append("no line was translated through it afterwards")
    return row


def puri(facts: Facts) -> Row:
    row = Row("puri", "At the desk", "Puri changes a setting after her card is pressed", NOT_TRIED)
    row.rests_on = f"{LOG}, which names who asked for a change; {STATE}"
    row.tried = "푸리 카드로 설정 바꾸기"
    pressed = [fact["at"] for fact in facts.of("asked", command="chat.confirm")]
    changed = [
        fact for fact in facts.of("command", by="puri") if fact["command"] not in HER_OWN_LOOKS
    ]
    after = [
        fact
        for fact in changed
        if any(-SHORTLY_BEFORE <= fact["at"] - at <= CARD_SECONDS for at in pressed)
    ]
    for fact in changed:
        cause = f" ({fact['code']})" if fact.get("code") else ""
        card = "after a card" if fact in after else "without a card"
        told = f"{fact['command']} {fact['status']}{cause} {card}"
        row.seen.append(f"{clock(fact['at'])} {told}")
    if any(fact["status"] == "applied" for fact in after):
        row.answer = WORKED
    elif any(fact["status"] not in (*GOOD, "cancelled") for fact in after):
        row.answer = FAILED
    elif pressed and not after:
        row.answer = YOURS if facts.missed_some else FAILED
        row.seen.append(f"card pressed at {times(pressed)}, no change was seen to follow")
    return row


def copied(facts: Facts) -> Row:
    title = "A text copied in another program is translated"
    row = Row("clipboard", "At the desk", title, NOT_TRIED, rests_on=STATE)
    row.tried = "다른 프로그램에서 글 복사해 번역하기"
    lines = to_translate(row, facts, "clipboard")
    return delivered(row, facts, lines, "translated", "copied texts were translated")


def to_translate(row: Row, facts: Facts, origin: str) -> list[dict[str, Any]]:
    lines = [line for line in facts.lines().values() if line.get("origin") == origin]
    wanted = [
        line
        for line in lines
        if (facts.at(line["line"], "switch", name="translation") or {}).get("on")
        or "translated" in line
        or "line_failed" in line
    ]
    if len(wanted) < len(lines):
        row.seen.append(f"{len(lines) - len(wanted)} while translation was off, not counted")
    return wanted


def delivered(row: Row, facts: Facts, lines: list[dict[str, Any]], what: str, said: str) -> Row:
    """Whether lines arrived somewhere. Left out are lines that were taken back or held no words,
    and one that is still under way at the end."""
    lines = [
        line
        for line in lines
        if what in line
        or line.get("withdrawn", float("inf")) - line["line"] > SETTLING_SECONDS
        and line.get("words", True)
        and ("line_failed" in line or facts.ended - line["line"] > SETTLING_SECONDS)
    ]
    if not lines:
        row.questions = ()
        return row
    good = [line for line in lines if what in line]
    row.seen.append(f"{len(good)} of {len(lines)} {said}")
    spoken = [
        line[what] - line["line"]
        for line in good
        if line["channel"] == "self" and line.get("origin") == "mic" and line[what] > line["line"]
    ]
    if spoken:
        row.seen.append(f"{seconds(spoken)} after the line first appeared in the app")
    missed = [line for line in lines if what not in line]
    if missed:
        first = missed[0]
        cause = facts.causes(first["line"], first.get("line_failed", first["line"]))
        captions = facts.at(first["line"], "captions") or {}
        if what == "caption" and captions.get("failure"):
            cause = f"captions: {captions['failure']}"
        row.seen.append(f"missing at {times(line['line'] for line in missed)} ({cause})")
    row.answer = WORKED if len(good) >= ENOUGH_SHARE * len(lines) else FAILED
    return row


def drawn_in(facts: Facts, lines: list[dict[str, Any]], place: str) -> list[dict[str, Any]]:
    """The lines that belonged in one place, with captions drawn elsewhere left out."""
    return [
        (
            line
            if line.get("target") == place
            else {name: value for name, value in line.items() if name != "caption"}
        )
        for line in lines
        if captions_on(facts, line["line"]) == place
    ]


def conversation(facts: Facts) -> list[Row]:
    part = "In VRChat with the headset"
    spoken = [
        line
        for line in facts.lines().values()
        if (line["channel"] == "peer" or line.get("origin") == "mic")
        and facts.ran("vrchat", line["line"])
    ]
    on = drawn_in(facts, spoken, "steamvr")
    own = [line for line in on if line["channel"] == "self"]
    others = [line for line in on if line["channel"] == "peer"]
    to_chatbox = [line for line in spoken if line["channel"] == "self"]
    rests = f"{STATE}; the caption program confirms every line it drew"
    readable = yes_no("captions_readable", "헤드셋에서 자막 글자를 읽을 수 있었나요?")
    made_sense = yes_no("translation_sense", "번역은 대체로 말이 됐나요?")
    chatbox = yes_no("chatbox_seen", "VRChat 챗박스에 내 말이 떴나요?")
    rows = []
    for key, title, lines, what, said, questions, basis, tried in (
        (
            "own_captions",
            "Conversation: own speech reaches the captions",
            own,
            "caption",
            "own lines were drawn in the headset",
            (readable, made_sense),
            rests,
            "헤드셋에서 말하고 내 말을 자막으로 보기",
        ),
        (
            "own_chatbox",
            "Conversation: own speech reaches the chatbox",
            to_chatbox,
            "chatbox",
            "own lines were sent to VRChat",
            (chatbox,),
            "the app announces every line it sends; VRChat does not confirm it",
            "VRChat에서 말해 챗박스에 띄우기",
        ),
        (
            "others_captions",
            "Conversation: other people's speech reaches the captions",
            others,
            "caption",
            "lines of other people were drawn in the headset",
            (readable, made_sense),
            rests,
            "헤드셋에서 다른 사람 말을 자막으로 보기",
        ),
    ):
        row = Row(key, part, title, NOT_TRIED, rests_on=basis, questions=questions, tried=tried)
        delivered(row, facts, lines, what, said)
        fell_back = sum(line.get("target") == "desktop" for line in lines)
        if what == "caption" and fell_back:
            row.seen.append(f"{fell_back} were drawn on the desktop instead of in the headset")
        rows.append(row)
    return rows


def captions_on(facts: Facts, moment: float) -> str | None:
    """Where captions belonged at a time, also when they failed there. Captions meant for the
    headset that are on the desktop belong there only while SteamVR does not run."""
    switch = facts.at(moment, "switch", name="captions")
    if switch is None or not switch["on"]:
        return None
    captions = facts.at(moment, "captions") or {}
    wanted, shown = captions.get("wanted"), captions.get("target")
    if wanted == "steamvr" and not facts.ran("steamvr", moment):
        return shown or wanted
    return wanted


def commands(facts: Facts) -> list[Fact]:
    return [fact for fact in facts.of("voice_command") if facts.ran("steamvr", fact["at"])]


def voice(facts: Facts) -> Row:
    part, title = "In VRChat with the headset", "A voice command with a controller"
    row = Row("voice_command", part, title, NOT_TRIED, rests_on=LOG)
    row.tried = "컨트롤러 손목 제스처로 음성 명령"
    said = commands(facts)
    good = [fact for fact in said if fact.get("result") in GOOD]
    bad = [fact for fact in said if fact.get("result") not in (*GOOD, "cancelled")]
    if good:
        row.answer = WORKED
        row.questions = (
            yes_no("vibration", "음성 명령 때 진동을 느꼈나요?"),
            yes_no("voice_notice", "음성 명령 결과 안내가 보였나요?"),
        )
        row.seen.append(f"{len(good)} carried out, first at {clock(good[0]['at'])}")
        row.seen.append(f"goals: {good[0].get('goals', 'not named')}")
    elif bad:
        row.answer = FAILED
    if bad:
        row.seen.append(f"{len(bad)} not carried out ({reasons(bad)})")
    lost = facts.of("hand", state="ended") + facts.of("hand", state="lost")
    lost = [fact for fact in lost if fact.get("reason") not in (None, "disabled")]
    if lost:
        row.seen.append(f"the controllers were lost meanwhile ({reasons(lost)})")
    return row


def reasons(facts: Iterable[Fact]) -> str:
    counts = Counter(str(fact.get("reason") or fact.get("result")) for fact in facts)
    return ", ".join(f"{reason} {count}x" for reason, count in counts.most_common())


def avatar(facts: Facts) -> list[Row]:
    part = "In VRChat with the headset"
    changed = facts.of("command", by="avatar")
    good = [fact for fact in changed if fact["status"] == "applied"]
    bad = [fact for fact in changed if fact["status"] not in GOOD]
    menu = Row("avatar_menu", part, "The avatar menu changes a setting", NOT_TRIED, rests_on=LOG)
    menu.tried = "아바타 메뉴로 설정 바꾸기"
    swaps = facts.of("avatar_changed")

    def after_swap(fact: Fact) -> bool:
        return any(0 <= fact["at"] - swap["at"] <= AFTER_AVATAR_SECONDS for swap in swaps)

    chosen = [fact for fact in good if not after_swap(fact)]
    if chosen:
        menu.answer = WORKED
        menu.seen.append(f"{len(chosen)} changes, at {times(fact['at'] for fact in chosen)}")
    elif bad:
        menu.answer = FAILED
    if bad:
        codes = ", ".join(str(fact.get("code") or fact["status"]) for fact in bad)
        menu.seen.append(f"{len(bad)} refused ({codes})")
    title = "Changing the avatar overwrites no setting"
    swap = Row("avatar_swap", part, title, NOT_TRIED, rests_on=LOG, tried="아바타 바꾸기")
    if swaps:
        moved = [fact for fact in good if after_swap(fact)]
        swap.seen.append(f"avatar changed at {times(fact['at'] for fact in swaps)}")
        swap.answer = WORKED
        if not moved:
            swap.seen.append(f"no setting changed within {AFTER_AVATAR_SECONDS} s of it")
        else:
            swap.answer = YOURS
            swap.seen.append(f"a setting changed right after it at {times(f['at'] for f in moved)}")
            text = "아바타를 바꾼 직후 아바타 메뉴를 직접 만졌나요?"
            swap.questions = (yes_no("touched_menu", text),)
    return [menu, swap]


def photo(facts: Facts) -> Row:
    part = "In VRChat with the headset"
    title = "A photo from VRChat's camera is offered, pulled and readable"
    row = Row("photo", part, title, NOT_TRIED, rests_on=LOG)
    row.tried = "VRChat 카메라로 찍은 사진을 헤드셋에서 번역하기"
    photos: dict[str, dict[str, Fact]] = {}
    for fact in facts.of("photo"):
        photos.setdefault(fact["photo"], {})[fact["stage"]] = fact
    for stages in photos.values():
        told = [
            f"{name} {clock(stages[stage]['at'])}"
            for stage, name in (
                ("connection", "noticed"),
                ("accepted", "pulled"),
                ("result", "answered"),
                ("first_display", "first shown"),
                ("failed", "failed"),
            )
            if stage in stages
        ]
        if stages.get("result", {}).get("outcome") == "no_text":
            told.append("no text was found in it")
        if "failed" in stages:
            told.append(f"cause: {stages['failed'].get('failure_code')}")
        row.seen.append(", ".join(told))
    shown = [stages for stages in photos.values() if {"result", "first_display"} <= stages.keys()]
    broken = [stages for stages in photos.values() if "failed" in stages]
    no_text = [
        stages for stages in photos.values() if stages.get("result", {}).get("outcome") == "no_text"
    ]
    unfinished = [
        stages
        for stages in photos.values()
        if "accepted" in stages
        and stages not in no_text
        and facts.ended - stages["accepted"]["at"] > UNDER_WAY_SECONDS
    ]
    if shown:
        row.answer = WORKED
        row.questions = (yes_no("photo_readable", "번역된 사진을 헤드셋에서 읽을 수 있었나요?"),)
    elif broken or unfinished:
        row.answer = FAILED
    elif no_text:
        row.answer = YOURS
    elif any("accepted" in stages for stages in photos.values()):
        row.answer = YOURS
        row.seen.append("still under way when the record ended")
    return row


def breakdowns(facts: Facts) -> list[str]:
    """What stopped working for everything that was going on."""
    told = []
    stops = facts.of("app_stopping")
    vanished = [
        fact["at"]
        for fact in facts.of("app_gone")
        if not any(-5 <= fact["at"] - stop["at"] <= 30 for stop in stops)
    ]
    if vanished:
        told.append(f"the core ended without saying why at {times(vanished)}")
    if lost := [stop["at"] for stop in stops if stop["reason"] == "WindowLost"]:
        told.append(f"the core stopped because its window was gone at {times(lost)}")
    if panicked := facts.of("failure", code="panicked"):
        told.append(f"the core failed at {times(fact['at'] for fact in panicked)}")
    for fact in facts.of("silent"):
        back = next((a["at"] for a in facts.of("answers") if a["at"] > fact["at"]), None)
        until = f"to {clock(back)}" if back else "on"
        told.append(f"the app did not answer from {clock(fact['at'])} {until}")
    ended = [
        fact
        for fact in facts.of("captions_ended")
        if fact["exit"] != 0
        and not any(abs(fact["at"] - until) <= 30 for _, until in facts.runs("steamvr"))
    ]
    if ended:
        told.append(f"the caption program ended with an error at {times(f['at'] for f in ended)}")
    return told


def trouble(facts: Facts) -> list[str]:
    """What went wrong without being asked for."""
    told = breakdowns(facts)
    failures: dict[tuple[Any, ...], list[float]] = {}
    for fact in facts.of("failure"):
        name = tuple(fact.get(part) for part in ("component", "operation", "code", "disposition"))
        failures.setdefault(name, []).append(fact["at"])
    for name, moments in failures.items():
        component, operation, code, disposition = name
        effect = f", {disposition}" if disposition else ""
        told.append(f"{component} {operation}: {code}{effect}, {len(moments)}x at {times(moments)}")
    warnings: dict[str, list[float]] = {}
    for fact in facts.of("warning"):
        warnings.setdefault(fact["about"], []).append(fact["at"])
    for about, moments in warnings.items():
        told.append(f"warning from [{about}], {len(moments)}x at {times(moments)}")
    return told


def restarts(facts: Facts) -> list[str]:
    started = Counter(fact["name"] for fact in facts.of("process", runs=True))
    return [
        f"{name} started {count} times; the app starts some programs again when a switch is used"
        for name, count in started.items()
        if count > 1
    ]


def memory(facts: Facts) -> dict[str, list[float]]:
    """Megabytes, once a minute, for each time a program ran."""
    used: dict[str, list[float]] = {}
    for fact in facts.of("memory"):
        for name, megabytes in fact["megabytes"].items():
            used.setdefault(name, []).append(megabytes)
    return used


def ends(values: list[float]) -> tuple[float, float, float]:
    return values[0], values[-1], max(values)


def grew(facts: Facts) -> list[str]:
    """Programs that kept growing. One jump, such as loading a model, is not growing."""
    told = []
    for name, values in memory(facts).items():
        settled = values[len(values) // 5 :]
        if len(settled) < GREW_SAMPLES:
            continue
        part = len(settled) // 4
        parts = [median(settled[index * part : (index + 1) * part]) for index in range(4)]
        steps = [after - before for before, after in zip(parts, parts[1:], strict=False)]
        grown = parts[-1] - parts[0]
        if min(steps) > grown / 10 and grown > max(GREW_MEGABYTES, parts[0] * GREW_SHARE):
            told.append(f"{name} kept growing, from {parts[0]:.0f} to {parts[-1]:.0f} MB")
    return told


def evening(facts: Facts) -> Row:
    part, title = "In VRChat with the headset", "One ordinary evening with the app running"
    row = Row("evening", part, title, NOT_TRIED, tried="앱을 켜고 평소처럼 한 시간 넘게 플레이하기")
    row.rests_on = f"{LOG}; the processes and their memory, looked at every 10 s"
    both = overlap(facts.runs("vrchat"), facts.app_ran())
    played, hidden = length(both), length(overlap(both, facts.hidden()))
    row.seen.append(f"VRChat and the app ran together for {played / 60:.0f} min")
    if played < EVENING_SECONDS:
        return row
    problems = breakdowns(facts) + grew(facts)
    row.seen += problems or ["no program was seen breaking down or growing without end"]
    row.seen.append(f"{len(facts.of('failure'))} failures reported, listed under Trouble")
    text = "한 시간 넘게 앱을 켜고 플레이하는 동안 앱에 눈에 띄는 문제가 없었나요?"
    row.questions = (yes_no("evening_fine", text),)
    if problems:
        row.answer = FAILED
    elif played - hidden < max(EVENING_SECONDS, WATCHED_SHARE * played):
        row.answer, row.questions = YOURS, ()
        row.seen.append(f"{hidden / 60:.0f} min of it were hidden from the recorder")
    else:
        row.answer = WORKED
    return row


def voice_rows(facts: Facts) -> list[Row]:
    part = "Voice Control in the headset"
    said = [fact for fact in commands(facts) if fact.get("result") != "cancelled"]
    good = [fact for fact in said if fact.get("result") in GOOD]
    rest = [fact for fact in said if fact.get("result") not in GOOD]
    rows = []
    own = Row("voice_words", part, "About 15 commands in the owner's own words", NOT_TRIED)
    own.rests_on, own.tried = LOG, "음성 명령을 여러 번 내 말로 해보기"
    if said:
        own.answer = YOURS
        own.seen.append(f"{len(said)} commands: {len(good)} carried out, {len(rest)} not")
        if rest:
            own.seen.append(reasons(rest))
        took = [
            sum(int(fact[name]) for name in ("recognize_ms", "decide_ms", "execute_ms")) / 1000
            for fact in good
            if all(name in fact for name in ("recognize_ms", "decide_ms", "execute_ms"))
        ]
        if took:
            own.seen.append(f"from the end of speech to the result {seconds(took)}")
        own.questions = (
            Question("voice_first", "음성 명령 중 처음 한 번에 된 것은 몇 개였나요?"),
            Question("voice_again", "다시 말해야 했던 것은 몇 개였나요?"),
            Question("voice_wrong", "엉뚱한 것이 바뀐 적은 몇 번이었나요?"),
        )
    rows.append(own)
    missed = Row("voice_failure", part, "A failed or partial command is understood", NOT_TRIED)
    missed.rests_on = LOG
    missed.tried, missed.tried_as = own.tried, own.key
    if rest:
        missed.answer = YOURS
        missed.seen.append(f"{len(rest)} such commands, at {times(fact['at'] for fact in rest)}")
        text = "명령이 안 됐거나 일부만 됐을 때, 헤드셋만 보고 이유를 알 수 있었나요?"
        missed.questions = (yes_no("voice_failure_clear", text),)
    rows.append(missed)
    for key, title, text in (
        (
            "voice_sounds",
            "The four sounds can be told apart and are pleasant",
            "네 가지 소리(준비, 적용, 꺼짐, 확인)가 구분되고 듣기 좋았나요?",
        ),
        (
            "voice_text",
            "The text above the fingertips can be read and stays long enough",
            "손끝 위 글자를 읽을 수 있었고 충분히 오래 떠 있었나요?",
        ),
    ):
        row = Row(key, part, title, NOT_TRIED, rests_on="nothing in the record; the owner's answer")
        row.tried, row.tried_as = own.tried, own.key
        if said:
            row.answer = YOURS
            row.questions = (yes_no(key, text),)
        rows.append(row)
    title = "The gesture does not start by accident in other VR games"
    accident = Row("voice_accident", part, title, NOT_TRIED)
    accident.rests_on, accident.tried = LOG, "음성 조작을 켠 채 다른 VR 게임 하기"
    ready = facts.of("voice_control", available=True)
    elsewhere = [
        (since, until)
        for since, until in facts.runs("steamvr")
        if not any(a < until and since < b for a, b in facts.runs("vrchat"))
    ]
    if elsewhere and ready:
        inside = [
            fact
            for fact in commands(facts)
            if any(since <= fact["at"] <= until for since, until in elsewhere)
        ]
        minutes = sum(until - since for since, until in elsewhere) / 60
        accident.answer = YOURS
        accident.seen.append(f"SteamVR ran {minutes:.0f} min without VRChat")
        accident.seen.append(f"the gesture recorded {len(inside)} commands in that time")
        text = "다른 VR 게임을 하는 동안 음성 명령 제스처가 실수로 켜지지 않았나요?"
        accident.questions = (yes_no("voice_accident", text),)
    rows.append(accident)
    return rows


def pc_rows(facts: Facts) -> list[Row]:
    part = "The PC app"
    rows = []
    out = Row("sign_out", part, "Signing out says what happened and what to do", NOT_TRIED)
    out.rests_on = LOG
    out.tried, out.tried_as = "로그아웃", out.key
    ended = [
        fact
        for command in ("accounts.sign_out", "auth.logout")
        for fact in facts.of("command", command=command)
    ]
    if ended:
        out.answer = YOURS
        for fact in ended:
            out.seen.append(f"{clock(fact['at'])} {fact.get('service')}: {fact['status']}")
        text = "로그아웃했을 때 앱이 무슨 일이 있었고 무엇을 하면 되는지 알려줬나요?"
        out.questions = (yes_no("sign_out_clear", text),)
    rows.append(out)
    used = Row("trial_used", part, "A used-up trial says what happened and what to do", NOT_TRIED)
    used.rests_on = STATE
    used.tried, used.tried_as = "체험을 다 써서 끝나는 것", used.key
    states = facts.of("trial")
    over = [
        now
        for before, now in zip([{}, *states], states, strict=False)
        if now.get("state") == "exhausted" and before.get("state") != "exhausted"
    ]
    if over:
        used.answer = YOURS
        used.seen.append(f"the trial was used up at {times(fact['at'] for fact in over)}")
        text = "체험을 다 썼을 때 앱이 무슨 일이 있었고 무엇을 하면 되는지 알려줬나요?"
        used.questions = (yes_no("trial_clear", text),)
    rows.append(used)
    title = "Desktop captions over VRChat"
    desktop = Row("desktop_captions", part, title, NOT_TRIED, rests_on=STATE)
    desktop.tried = "VRChat 화면 위에 데스크톱 자막 띄우기"
    played = [line for line in facts.lines().values() if facts.ran("vrchat", line["line"])]
    lines = drawn_in(facts, played, "desktop")
    text = "VRChat 화면 위에서 데스크톱 자막이 제자리에 알맞은 크기로 보였나요?"
    desktop.questions = (yes_no("desktop_place", text),)
    rows.append(delivered(desktop, facts, lines, "caption", "lines were drawn on the desktop"))
    title = "Typing with a real Korean, Japanese or Chinese input method"
    typing = Row("typing", part, title, NOT_TRIED, rests_on=STATE, tried="앱에 직접 글 입력하기")
    typed = to_translate(typing, facts, "you")
    text = "한국어/일본어/중국어 입력기로 칠 때 글자가 빠지거나 겹치지 않았나요?"
    typing.questions = (yes_no("typing_fine", text),)
    rows.append(delivered(typing, facts, typed, "translated", "typed lines were translated"))
    return rows


def device_rows(facts: Facts) -> list[Row]:
    part = "Only if it is at hand"
    spoken = [
        line
        for line in facts.lines().values()
        if line["channel"] == "self" and line.get("origin") == "mic"
    ]

    def way(moment: float) -> str | None:
        microphone = facts.at(moment, "microphone")
        return microphone.get("way") if microphone else None

    rows = []
    mme = Row("mme", part, "A microphone that needs MME", NOT_TRIED, rests_on=STATE)
    mme.tried, mme.tried_as = "MME로만 열리는 마이크", mme.key
    lines = [line for line in spoken if way(line["line"]) == "mme"]
    if lines:
        mme.answer = WORKED
        mme.seen.append(f"{len(lines)} lines recognized from it")
    rows.append(mme)
    title = "A Bluetooth headset microphone"
    bluetooth = Row("bluetooth", part, title, NOT_TRIED)
    bluetooth.tried, bluetooth.tried_as = "블루투스 헤드셋 마이크로 말하기", bluetooth.key
    bluetooth.rests_on = "the owner's answer; the record keeps no device names"
    if spoken:
        text = "블루투스 헤드셋 마이크로 말했고, 잘 알아들었나요? (안 썼으면 Enter)"
        bluetooth.questions = (yes_no("bluetooth", text),)
    rows.append(bluetooth)
    cuda = Row("cuda", part, "An NVIDIA card (CUDA, Gemma 26B)", NOT_TRIED, rests_on=LOG)
    cuda.tried, cuda.tried_as = "NVIDIA 그래픽카드(CUDA)로 음성 인식", cuda.key
    used = [fact for fact in facts.of("gpu") if str(fact["backend"]).lower().startswith("cuda")]
    if used:
        cuda.answer = YOURS
        cuda.seen.append(f"speech recognition used CUDA at {times(fact['at'] for fact in used)}")
        cuda.questions = (yes_no("cuda", "CUDA로 음성 인식과 Gemma 26B가 잘 됐나요?"),)
    rows.append(cuda)
    return rows


def link_rows(facts: Facts) -> list[Row]:
    part = "Two homes (Direct Link)"
    states = facts.of("direct_link")
    linked = [fact for fact in states if fact["linked"]]
    peers = [line for line in facts.lines().values() if line["channel"] == "peer"]
    rows = []

    def add(key: str, title: str) -> Row:
        row = Row(key, part, title, NOT_TRIED, rests_on=STATE)
        row.tried, row.tried_as = "두 집에서 Direct Link", "direct_link"
        rows.append(row)
        return row

    found = add("link_discovery", "Discovery: each side shows the other as connected")
    active = [fact for fact in states if fact["active"] and fact["people"]]
    if linked:
        found.answer = WORKED
        first = next((fact for fact in active if fact["at"] <= linked[0]["at"]), linked[0])
        found.seen.append(
            f"connected at {clock(linked[0]['at'])}, {linked[0]['at'] - first['at']:.0f} s after "
            f"someone else was in the instance; {max(fact['linked'] for fact in linked)} at most"
        )
        found.seen.append("this record shows one side only")
    elif active:
        found.answer = YOURS
        found.seen.append("people were there, none connected; not everyone has the app")
        text = "Direct Link를 켠 상대와 같은 인스턴스에 있었고 연결도 됐나요?"
        found.questions = (yes_no("link_seen", text),)
    delivery = add("link_delivery", "Direct delivery: an utterance arrives as a translated caption")
    direct = facts.of("direct_line")
    drawn = [
        line
        for line in peers
        if {"caption", "translated"} <= line.keys()
        and (facts.at(line["line"], "direct_link") or {}).get("route") == "direct"
    ]
    if direct:
        delivery.answer = WORKED if drawn else FAILED
        delivery.seen.append(f"{len(direct)} lines arrived directly, {len(drawn)} were drawn")
    back = add("link_fallback", "Fallback: game audio takes over when the link drops")
    again = add("link_recovery", "Recovery: direct lines resume without a restart")
    dropped: float | None = None
    for before, now in zip(states, states[1:], strict=False):
        there = before["people"] and now["people"] >= before["people"]
        listens = (facts.at(now["at"], "switch", name="listen") or {}).get("state", "on") == "on"
        network = now["route"] == "off"
        if not now["active"] or not listens or not (there or network or not before["people"]):
            dropped = None
        elif before["route"] == "direct" and now["route"] != "direct":
            dropped = now["at"]
            resumed = [fact["at"] for fact in states if fact["at"] > dropped]
            resumed = [
                at for at in resumed if (facts.at(at, "direct_link") or {}).get("route") == "direct"
            ]
            until = resumed[0] if resumed else facts.ended
            heard = [line for line in peers if dropped <= line["line"] < until]
            through = [line for line in heard if "translated" in line]
            back.seen.append(f"{clock(dropped)} the link dropped")
            if through:
                back.answer = WORKED if back.answer != FAILED else FAILED
                back.seen.append(f"next line translated at {clock(through[0]['line'])}")
            elif heard:
                back.answer = FAILED
                back.seen.append(f"{len(heard)} lines were heard and none was translated")
            else:
                back.seen.append("no line was heard until it returned")
        elif now["route"] == "direct" and before["route"] != "direct" and dropped is not None:
            started = [fact["at"] for fact in facts.of("app", again=False)]
            if any(dropped < at < now["at"] for at in started):
                again.answer = FAILED
                again.seen.append(f"{clock(now['at'])} direct again, after the app was restarted")
            else:
                again.answer = WORKED if again.answer != FAILED else FAILED
                again.seen.append(f"{clock(now['at'])} direct again")
            dropped = None
    stopped = add("link_stop", "Stop: the screen shows sharing as off")
    for before, now in zip(states, states[1:], strict=False):
        if before["active"] and not now["active"]:
            stopped.answer = YOURS
            stopped.seen.append(f"{clock(now['at'])} sharing off; what the other side got is there")
            text = "Direct Link를 끈 뒤 상대에게 내 말이 더 가지 않았나요?"
            stopped.questions = (yes_no("link_stopped", text),)
    for key, title in (
        ("link_once", "Exclusive ingestion: each line is translated once"),
        ("link_room", "Room move: earlier speech never reaches the new room"),
        ("link_servers", "No Direct Link traffic goes to our servers"),
    ):
        row = add(key, title)
        row.rests_on = "needs both sides or the network; this record cannot show it"
        if linked:
            row.answer = YOURS
    return rows


def rows(facts: Facts) -> list[Row]:
    return [
        *(sign_in(facts, service) for service in SERVICES),
        puri(facts),
        copied(facts),
        *conversation(facts),
        voice(facts),
        *avatar(facts),
        photo(facts),
        evening(facts),
        *voice_rows(facts),
        *pc_rows(facts),
        *device_rows(facts),
        *link_rows(facts),
    ]


def settled(row: Row, facts: Facts, answers: Mapping[str, str]) -> Row:
    """What the owner said, and what was hidden from the recorder, decide what is left open."""
    given = {
        question.key: answers[question.key] for question in row.questions if question.key in answers
    }
    for question in row.questions:
        if question.key in given:
            row.seen.append(f"owner, {question.key.replace('_', ' ')}: {given[question.key]}")
    if row.answer == NOT_TRIED:
        if given.get("bluetooth"):
            row.answer = WORKED if given["bluetooth"] == "yes" else FAILED
        elif answers.get(row.tried_key) == "yes":
            row.answer = YOURS if facts.missed_some else FAILED
            row.seen.append("the owner tried it, and the record shows no result")
            if facts.missed_some:
                row.seen.append("the recorder did not see everything")
        elif facts.missed_some and answers.get(row.tried_key) != "no":
            row.answer = YOURS
            row.seen.append("not seen, but the recorder did not see everything")
        return row
    if row.answer == FAILED or not row.questions:
        return row
    if row.key == "avatar_swap":
        if given:
            row.answer = WORKED if given["touched_menu"] == "yes" else FAILED
        return row
    asked = [question for question in row.questions if not question.number]
    if any(given.get(question.key) == "no" for question in asked):
        row.answer = FAILED
    elif any(question.key not in given for question in row.questions):
        row.answer = YOURS
    elif asked:
        row.answer = WORKED
    return row


type Say = Callable[[str], str]


def ask(facts: Facts, say: Say = input) -> dict[str, str]:
    """Asks after the game. Only fixed answers are taken, so that the report holds no names."""
    answers: dict[str, str] = {}
    found = rows(facts)
    questions = {question.key: question for row in found for question in row.questions}
    missing = {
        row.tried_key: row.tried
        for row in reversed(found)
        if row.answer == NOT_TRIED and row.tried and (facts.missed_some or not row.tried_as)
    }
    if questions:
        print("\n기록만으로 알 수 없는 것을 묻겠습니다. y = 예, n = 아니요, Enter = 모름/건너뛰기")
    for question in questions.values():
        if answer := one(question, say):
            answers[question.key] = answer
    if missing:
        print("\n기록에는 없는 것들입니다. 해보셨다면 y를 누르세요.")
    for key, tried in reversed(missing.items()):
        if answer := one(yes_no(key, f"{tried}: 해보셨나요?"), say):
            answers[key] = answer
    return answers


def one(question: Question, say: Say) -> str | None:
    hint = "숫자" if question.number else "y/n"
    while True:
        try:
            given = say(f"  {question.text} [{hint}] ").strip().lower()
        except EOFError:
            return None
        if not given:
            return None
        if question.number and given.isdecimal() and len(given) <= 3:
            return given
        if not question.number and given in ("y", "yes", "예", "ㅛ"):
            return "yes"
        if not question.number and given in ("n", "no", "아니요", "ㅜ"):
            return "no"


def report(facts: Facts, answers: Mapping[str, str]) -> str:
    found = [settled(row, facts, answers) for row in rows(facts)]
    versions = dict.fromkeys(str(fact.get("version")) for fact in facts.of("app"))
    day = datetime.fromtimestamp(facts.began).strftime("%Y-%m-%d")
    out = [
        f"## Owner checks, {day}, {clock(facts.began)} to {clock(facts.ended)}",
        "",
        f"App version: {', '.join(versions) or 'the app was never seen'}. "
        + ", ".join(f"{sum(row.answer == a for row in found)} {a}" for a in ANSWERS)
        + ".",
        "",
        "### What the recorder did not see",
        "",
    ]
    for since, until, why in facts.blind:
        out.append(f"- {clock(since)} to {clock(until)}: {BLIND.get(why, why.replace('_', ' '))}.")
    for fact in facts.of("recorder_trouble"):
        out.append(f"- {clock(fact['at'])}: trouble in the recorder itself ({fact['what']}).")
    if not facts.of("app"):
        out.append("- The app was never seen running.")
    if out[-1] == "":
        out.append("- Nothing is known to be missing.")
    for part in dict.fromkeys(row.part for row in found):
        out += ["", f"### {part}", "", "| Check | Answer | What happened | Rests on |"]
        out.append("| --- | --- | --- | --- |")
        for row in found:
            if row.part == part:
                seen = "; ".join(row.seen) or "nothing in the record"
                out.append(f"| {row.title} | **{row.answer}** | {seen} | {row.rests_on} |")
    out += ["", "### Trouble", ""]
    out += [f"- {line}" for line in trouble(facts) + restarts(facts) + grew(facts)] or ["- None."]
    if used := memory(facts):
        out += ["", "### Memory", "", "| Program | Minutes | At first | At last | At most |"]
        out.append("| --- | --- | --- | --- | --- |")
        for name, values in used.items():
            first, last, most = (f"{number:.0f} MB" for number in ends(values))
            out.append(f"| {name} | {len(values)} | {first} | {last} | {most} |")
    return "\n".join(out) + "\n"


ANSWERS = (WORKED, FAILED, NOT_TRIED, YOURS)
