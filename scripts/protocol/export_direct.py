"""Write what the Python core does with direct voice translation, sound for sound.

python scripts/protocol/export_direct.py
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from puripuly_heart.core.runtime import direct_voice
from puripuly_heart.core.runtime.direct_voice import DirectVoiceChannel, DirectVoiceSnapshot

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "protocol/values/direct"
SEED = 719
RUNS = 40
PIECE_MS = 128
PIECE_SAMPLES = PIECE_MS * 16
SETTLE = 24

SENTENCES = {
    "ko": (
        "안녕하세요.",
        "오늘 뭐 했어?",
        "그냥 집에서 영화를 봤어",
        "3.5점이래!",
        "음... 잘 모르겠어.",
        "네.",
        "진짜? 대박이다!",
        "「좋아요!」",
    ),
    "en": (
        "Hello there.",
        "What did you do today?",
        "I just stayed home and watched a film",
        "It got 3.5 points!",
        "Hmm... I am not sure.",
        "Yes.",
        "Really? That is great!",
        '"I like it!"',
    ),
    "ja": (
        "こんにちは。",
        "今日は何をした？",
        "家で映画を見ただけ",
        "3.5点だって！",
        "うーん… よくわからない。",
        "はい。",
        "本当？すごい！",
        "「好きです！」",
    ),
}
LANGUAGES = (
    ("self", "ko", ("en", "ja")),
    ("self", "ko", ("en",)),
    ("self", "en", ("ko", "ja")),
    ("peer", "en", ("ko",)),
    ("peer", "ja", ("ko",)),
    ("peer", "ko", ("ko",)),
)


class Clock:
    now = 0

    def read(self) -> int:
        return self.now


@dataclass
class Session:
    target: str
    on_source: Callable[[str, str | None], None]
    on_translation: Callable[[str], None]
    on_error: Callable[[], None]
    world: World
    open: bool = False
    closed: bool = False

    async def send_audio(self, pcm: bytes) -> None:
        samples = memoryview(pcm).cast("h")
        if any(samples):
            said = " ".join(str(samples[at]) for at in range(0, len(samples), PIECE_SAMPLES))
        else:
            said = f"silence {len(samples)}"
        self.world.tell(self.target, f"send {said}")
        await self.world.writes[self.target].wait()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.world.tell(self.target, "close")


class Recorded(DirectVoiceChannel):
    world: World

    def _queue_snapshot(self, turn: Any, *, final: bool) -> None:
        super()._queue_snapshot(turn, final=final)
        snapshot = self._finals[-1] if final else self._preview
        assert snapshot is not None
        self.world.snapshot(snapshot)


@dataclass
class World:
    clock: Clock
    channel: str
    source: str
    targets: tuple[str, ...]
    events: list[list[Any]] = field(default_factory=list)
    told: list[tuple[int, str, str]] = field(default_factory=list)
    voices: dict[UUID, int] = field(default_factory=dict)
    sessions: dict[str, Session] = field(default_factory=dict)
    opens: dict[str, asyncio.Event] = field(default_factory=dict)
    writes: dict[str, asyncio.Event] = field(default_factory=dict)
    sounded: bool = False

    def __post_init__(self) -> None:
        for gates in (self.opens, self.writes):
            for target in self.targets:
                gates[target] = asyncio.Event()
                gates[target].set()
        self.voice = Recorded(
            channel=self.channel,
            source_language=self.source,
            target_languages=self.targets,
            open_session=self.open_session,
            publish=self.publish,
            on_failure=lambda target, reason: self.tell("failures", f"{target} {reason}"),
            reserve_turn=self.began,
            reserve_continuation=self.began,
            on_target_progress=lambda target: self.tell("failures", f"{target} works"),
        )
        self.voice.world = self

    def tell(self, stream: str, what: str) -> None:
        self.told.append((self.clock.now, stream, what))

    def began(self, voice: UUID, predecessor: UUID | None = None) -> None:
        self.voices[voice] = len(self.voices)
        after = "" if predecessor is None else f" after {self.voices[predecessor]}"
        self.tell("voices", f"began {self.voices[voice]}{after}")

    def snapshot(self, snapshot: DirectVoiceSnapshot) -> None:
        text = [snapshot.source_text, *snapshot.translations]
        kind = "final" if snapshot.final else "text"
        number = self.voices[snapshot.utterance_id]
        self.tell("voices", f"{kind} {number} {json.dumps(text, ensure_ascii=False)}")

    async def publish(self, snapshot: DirectVoiceSnapshot) -> None:
        pass

    async def open_session(
        self,
        *,
        source_language: str,
        target_language: str,
        echo_target_language: bool,
        on_source: Callable[[str, str | None], None],
        on_translation: Callable[[str], None],
        on_error: Callable[[], None],
    ) -> Session:
        assert source_language == self.source
        assert echo_target_language == (self.channel == "self")
        session = Session(target_language, on_source, on_translation, on_error, self)
        self.sessions[target_language] = session
        self.tell(target_language, "open")
        try:
            await self.opens[target_language].wait()
        except asyncio.CancelledError:
            await session.close()
            raise
        session.open = True
        return session

    async def pass_time(self, until: int) -> None:
        loop = asyncio.get_running_loop()
        while True:
            for _ in range(SETTLE):
                await asyncio.sleep(0)
            timers = [
                handle.when()
                for handle in loop._scheduled
                if not handle.cancelled()  # type: ignore[attr-defined]
            ]
            following = min((at for at in timers if at > self.clock.now), default=until + 1)
            if following > until:
                break
            self.clock.now = following
        self.clock.now = until
        for _ in range(SETTLE):
            await asyncio.sleep(0)

    async def do(self, *event: Any) -> None:
        kind, *rest = event
        match kind:
            case "sound":
                if self.voice._gated or not self.sounded:
                    self.voice.prepare()
                self.sounded = True
                number, speech = rest
                piece = number.to_bytes(2, "little") * PIECE_SAMPLES
                self.voice.feed(piece, speech=speech)
            case "pause":
                self.voice.gate_closed()
            case "source" | "translation" | "error":
                target, *text = rest
                session = self.sessions.get(target)
                if session is None or session.closed or not session.open:
                    return
                {
                    "source": session.on_source,
                    "translation": session.on_translation,
                    "error": session.on_error,
                }[kind](*text)
            case "hold opening":
                self.opens[rest[0]].clear()
            case "open":
                self.opens[rest[0]].set()
            case "hold writing":
                self.writes[rest[0]].clear()
            case "write":
                self.writes[rest[0]].set()
        self.events.append([self.clock.now, *event])
        for _ in range(SETTLE):
            await asyncio.sleep(0)


def fragments(chance: random.Random, text: str) -> list[str]:
    pieces = []
    while text:
        size = chance.choice((1, 3, 6, 10, 40, 500))
        pieces.append(text[:size])
        text = text[size:]
    return pieces


def script(chance: random.Random, world: World) -> list[tuple[int, tuple[Any, ...]]]:
    plan: list[tuple[int, tuple[Any, ...]]] = []
    at = chance.randrange(0, 2_000)
    pieces: dict[int, bool] = {}
    long = chance.random() < 0.15
    muted = None
    for _ in range(chance.randrange(3, 8)):
        chosen = [chance.randrange(8) for _ in range(chance.choice((1, 1, 2, 3, 5)))]
        if long:
            chosen = [2] * chance.randrange(6, 40)
        length = max(300, 900 * len(chosen) if not long else 9_000)
        for moment in range(at, at + length, PIECE_MS):
            pieces[moment] = chance.random() < 0.93
        for target in world.targets:
            lag = chance.choice((300, 700, 1_500, 4_000))
            silent = chance.random() < 0.06
            speak = chance.choice((world.source, world.source, world.source, target))
            joint = "" if world.source == "ja" else " "
            heard = joint.join(SENTENCES[speak][number] for number in chosen)
            said = joint.join(SENTENCES[target][number] for number in chosen)
            for offset, part in enumerate(fragments(chance, heard)):
                moment = at + 400 + offset * chance.choice((60, 200, 500))
                language = chance.choice((None, None, speak, f"{speak}-X", "und"))
                if not silent:
                    plan.append((moment, ("source", target, part, language)))
            if chance.random() < 0.6 and not silent:
                blank = chance.choice(("", " "))
                plan.append((at + length + 700, ("source", target, blank, None)))
            if speak == target and world.channel == "peer":
                continue
            for offset, part in enumerate(fragments(chance, said)):
                moment = at + 400 + lag + offset * chance.choice((60, 200, 700))
                if not silent:
                    plan.append((moment, ("translation", target, part)))
        ends = at + length
        quiet = chance.choice((300, 900, 1_500, 3_000, 9_000, 14_000, 25_000))
        muted = ends + chance.randrange(-400, min(900, quiet)) if chance.random() < 0.3 else None
        if muted is not None:
            plan.append((muted, ("pause",)))
        target = chance.choice(world.targets)
        if chance.random() < 0.12:
            plan.append((at + chance.randrange(length), ("error", target)))
        if chance.random() < 0.15:
            since = at - chance.randrange(400)
            plan.append((since, ("hold opening", target)))
            plan.append((since + chance.choice((500, 3_000, 9_000)), ("open", target)))
        if chance.random() < 0.15:
            since = at + chance.randrange(length)
            plan.append((since, ("hold writing", target)))
            plan.append((since + chance.choice((90, 700, 1_900, 5_000)), ("write", target)))
        for moment in range(at, ends + quiet, PIECE_MS):
            pieces.setdefault(moment, False)
            if muted is not None and moment >= muted:
                del pieces[moment]
        at = ends + quiet
    if muted is None:
        for moment in range(at, at + 20_000, PIECE_MS):
            pieces[moment] = False
    for number, moment in enumerate(sorted(pieces), 1):
        plan.append((moment, ("sound", number, pieces[moment])))
    return sorted(((max(0, moment), event) for moment, event in plan), key=lambda item: item[0])


async def run(number: int) -> dict[str, Any]:
    chance = random.Random(SEED * 1_000 + number)
    clock = Clock()
    asyncio.get_running_loop().time = clock.read  # type: ignore[method-assign]
    channel, source, targets = LANGUAGES[number % len(LANGUAGES)]
    world = World(clock, channel, source, targets)
    try:
        for moment, event in script(chance, world):
            await world.pass_time(moment)
            await world.do(*event)
        await world.pass_time(clock.now + (45_000 if world.voice._gated else 200))
    finally:
        told = sorted(world.told, key=lambda row: (row[0], row[1]))
        await world.voice.close()
    return {
        "channel": channel,
        "source": source,
        "targets": targets,
        "until": clock.now,
        "events": world.events,
        "told": told,
    }


def in_milliseconds() -> None:
    for name, value in vars(direct_voice).copy().items():
        if name.endswith("_S") and isinstance(value, float):
            setattr(direct_voice, name, round(value * 1_000))


def main() -> None:
    in_milliseconds()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for number in range(RUNS):
        lines.append(
            json.dumps(asyncio.run(run(number)), ensure_ascii=False, separators=(",", ":"))
        )
    (OUTPUT / "runs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
