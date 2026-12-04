from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

from puripuly_heart.core.runtime import direct_voice
from puripuly_heart.core.runtime.direct_voice import (
    DirectVoiceChannel,
    DirectVoiceFailureReason,
    DirectVoiceSnapshot,
)


class Clock:
    now = 100.0

    def read(self) -> float:
        return self.now

    async def advance(self, seconds: float = 0.0) -> None:
        self.now += seconds
        for _ in range(5):
            await asyncio.sleep(0)


@pytest.fixture
async def clock(monkeypatch) -> Clock:
    controlled = Clock()
    monkeypatch.setattr(asyncio.get_running_loop(), "time", controlled.read)
    return controlled


@dataclass
class Session:
    source: Callable[[str, str | None], None]
    translation: Callable[[str], None]
    error: Callable[[], None]
    audio: list[bytes] = field(default_factory=list)
    close_entered: bool = False
    closed: bool = False
    release_close: asyncio.Event | None = None
    release_write: asyncio.Event | None = None

    async def send_audio(self, pcm: bytes) -> None:
        if self.release_write is not None:
            await self.release_write.wait()
        self.audio.append(pcm)

    async def close(self) -> None:
        self.close_entered = True
        if self.release_close is not None:
            await self.release_close.wait()
        self.closed = True


class Harness:
    def __init__(self, targets: tuple[str, ...] = ("en", "ja")) -> None:
        self.sessions: dict[str, list[Session]] = {target: [] for target in targets}
        self.startup: dict[str, asyncio.Event] = {}
        self.writes: dict[str, asyncio.Event] = {}
        self.snapshots: list[DirectVoiceSnapshot] = []
        self.failures: list[tuple[str, DirectVoiceFailureReason]] = []
        self.channel = DirectVoiceChannel(
            channel="self",
            source_language="ko",
            target_languages=targets,
            open_session=self.open_session,
            publish=self.publish,
            on_failure=lambda target, reason: self.failures.append((target, reason)),
        )

    async def open_session(
        self, *, source_language, target_language, on_source, on_translation, on_error
    ) -> Session:
        session = Session(
            on_source, on_translation, on_error, release_write=self.writes.get(target_language)
        )
        self.sessions[target_language].append(session)
        if target_language in self.startup:
            await self.startup[target_language].wait()
        return session

    async def publish(self, snapshot: DirectVoiceSnapshot) -> None:
        self.snapshots.append(snapshot)


async def test_target_first_and_canonical_source_across_utterances(clock):
    h = Harness()
    h.startup["en"] = asyncio.Event()
    first_pcm = b"\x01\x00" * 4
    try:
        h.channel.feed(first_pcm, speech=True)
        await clock.advance()
        en = h.sessions["en"][0]
        ja = h.sessions["ja"][0]
        assert not en.audio
        assert ja.audio[0] is first_pcm
        ja.source("noncanonical", "ko-KR")
        ja.translation("早い")
        await clock.advance()
        first = h.snapshots[-1]
        assert (first.source_text, first.translations, first.final) == ("", ("", "早い"), False)

        h.startup["en"].set()
        await clock.advance()
        assert en.audio[0] is first_pcm
        en.source("안녕", "ko-KR")
        en.translation("Hello")
        await clock.advance()
        both = h.snapshots[-1]
        assert both.utterance_id == first.utterance_id
        assert both.revision > first.revision
        assert (both.source_text, both.translations) == ("안녕", ("Hello", "早い"))

        h.channel.feed(b"\0\0", speech=False)
        await clock.advance(4.3)
        final = h.snapshots[-1]
        assert final.final and final.utterance_id == first.utterance_id
        assert final.revision > both.revision
        ja.translation("late after settlement")
        await clock.advance()
        assert h.snapshots[-1] == final

        next_pcm = b"\x02\x00" * 4
        h.channel.feed(next_pcm, speech=True)
        await clock.advance()
        assert en.audio[-1] is ja.audio[-1] is next_pcm
        assert h.sessions == {"en": [en], "ja": [ja]}
        ja.source("noncanonical again", "ko")
        ja.translation("次")
        await clock.advance()
        second = h.snapshots[-1]
        assert second.utterance_id != final.utterance_id
        assert (second.source_text, second.translations) == ("", ("", "次"))
    finally:
        await h.channel.close()


async def test_gate_drains_paced_audio_but_can_receive_after_three_seconds(clock):
    h = Harness(("en",))
    captured = b"\x04\x00" * 4
    try:
        h.channel.feed(captured, speech=True)
        h.channel.gate_closed()
        await clock.advance()
        session = h.sessions["en"][0]
        assert session.audio == [captured]
        await clock.advance(0.05)
        assert session.audio == [captured]
        await clock.advance(0.051)
        assert session.audio == [captured, bytes(3200)]
        for count in range(2, 31):
            await clock.advance(0.101)
            assert len(session.audio) == 1 + count
        await clock.advance(0.55)
        assert session.audio[1:] == [bytes(3200)] * 30
        session.source("끝까지", "ko")
        session.translation("The final words")
        await clock.advance()
        preview = h.snapshots[-1]
        assert preview.translations == ("The final words",) and not preview.final
        await clock.advance(0.7)
        assert h.snapshots[-1] == preview
        await clock.advance(0.3)
        assert h.snapshots[-1].final
        assert h.snapshots[-1].utterance_id == preview.utterance_id
        assert h.snapshots[-1].translations == preview.translations
        assert not h.failures
    finally:
        await h.channel.close()


async def test_gate_reopen_cancels_remaining_padding_without_replay(clock):
    h = Harness(("en",))
    first, second = b"\x02\x00", b"\x03\x00"
    try:
        h.channel.feed(first, speech=True)
        h.channel.gate_closed()
        await clock.advance()
        await clock.advance(0.101)
        session = h.sessions["en"][0]
        assert session.audio == [first, bytes(3200)]
        h.channel.feed(second, speech=True)
        for _ in range(4):
            await clock.advance(0.101)
        assert session.audio == [first, bytes(3200), second]
    finally:
        await h.channel.close()


async def test_overflow_retires_only_slow_target_without_replaying_queued_speech(clock):
    h = Harness()
    h.startup["en"] = asyncio.Event()
    first, continued, fresh = b"\x02\x00" * 16_000, b"\x03\x00" * 16_000, b"\x04\x00"
    try:
        for packet in (first, continued, continued):
            h.channel.feed(packet, speech=True)
            await clock.advance()
        retired = h.sessions["en"][0]
        ja = h.sessions["ja"][0]
        assert h.failures == [("en", "audio_backpressure")]
        assert ja.audio == [first, continued, continued]
        assert not retired.audio

        h.channel.feed(continued, speech=True)
        await clock.advance()
        assert h.sessions["en"] == [retired]
        retired.source("retired source", "ko")
        retired.translation("retired translation")
        retired.error()
        ja.translation("使える")
        await clock.advance()
        assert h.snapshots[-1].source_text == ""
        assert h.snapshots[-1].translations == ("", "使える")

        h.channel.feed(b"\0\0", speech=False)
        h.startup["en"].set()
        h.channel.feed(fresh, speech=True)
        await clock.advance()
        replacement = h.sessions["en"][1]
        assert replacement.audio == [fresh]
        assert h.failures == [("en", "audio_backpressure")]
        replacement.source("새 발화", "ko")
        replacement.translation("Fresh speech")
        await clock.advance()
        assert h.snapshots[-1].source_text == "새 발화"
        assert h.snapshots[-1].translations == ("Fresh speech", "使える")
    finally:
        await h.channel.close()


@pytest.mark.parametrize(
    ("hold", "deadline", "failure"),
    [("startup", 6.1, "startup_failed"), ("writes", 2.1, "transport_failed")],
)
async def test_hung_session_is_bounded_without_an_audio_overflow(clock, hold, deadline, failure):
    h = Harness()
    held = getattr(h, hold)
    held["en"] = asyncio.Event()
    try:
        first, fresh = b"\x02\0", b"\x03\0"
        h.channel.feed(first, speech=True)
        await clock.advance()
        retired, healthy = h.sessions["en"][0], h.sessions["ja"][0]
        assert not retired.audio
        assert healthy.audio == [first]
        healthy.translation("使える")
        await clock.advance()
        assert h.snapshots[-1].translations == ("", "使える")

        await clock.advance(deadline)
        assert h.failures == [("en", failure)]
        if hold == "writes":
            assert retired.closed

        h.channel.feed(b"\0\0", speech=False)
        held["en"].set()
        h.channel.feed(fresh, speech=True)
        await clock.advance()
        assert h.sessions["en"][1].audio == [fresh]
        assert healthy.audio[-1] is fresh and len(h.sessions["ja"]) == 1
    finally:
        await h.channel.close()


@pytest.mark.parametrize(
    ("target", "detected", "source"),
    [("ja", "ja-JP", "日本語"), ("zh-TW", "zh-Hans", "中文"), ("pt", "pt-PT", "Português")],
)
async def test_stall_preserves_source_but_same_language_target_does_not_reconnect(
    clock, target, detected, source
):
    h = Harness(("en", target))
    try:
        h.channel.feed(b"\x02\0", speech=True)
        await clock.advance()
        primary, secondary = h.sessions["en"][0], h.sessions[target][0]
        primary.source(source, detected)
        secondary.source(source, detected)
        await clock.advance(4.3)
        assert not h.failures
        await clock.advance(0.8)
        assert h.failures == [("en", "translation_stalled")]
        assert primary.closed and not secondary.closed
        old = h.snapshots[-1]
        assert (old.source_text, old.translations, old.final) == (source, ("", ""), True)

        fresh = b"\x03\0"
        h.channel.feed(fresh, speech=True)
        await clock.advance()
        assert secondary.audio[-1] is fresh
        current = h.sessions["en"][1]
        assert current.audio == [fresh]
        primary.translation("retired callback")
        current.source("한국어", "ko-KR")
        current.translation("Korean")
        secondary.translation("Other target")
        await clock.advance()
        result = h.snapshots[-1]
        assert result.utterance_id != old.utterance_id
        assert result.target_languages == ("en", target)
        assert (result.source_text, result.translations) == ("한국어", ("Korean", "Other target"))
    finally:
        await h.channel.close()


async def test_length_cuts_preserve_text_and_retirement_waits_for_cleanup(clock, monkeypatch):
    monkeypatch.setattr(direct_voice, "_MAX_CAPTION_CHARS", 8)
    h = Harness(("en",))
    h.channel.feed(b"\x02\0", speech=True)
    await clock.advance()
    session = h.sessions["en"][0]
    session.translation("One two three")
    await clock.advance()
    completed, active = h.snapshots
    assert completed.final and not active.final
    assert completed.utterance_id != active.utterance_id
    assert (completed.translations, active.translations) == (("One two",), ("three",))

    session.release_close = asyncio.Event()
    h.channel.retire()
    closer = asyncio.create_task(h.channel.close())
    try:
        session.translation("late")
        session.error()
        h.channel.feed(b"\x03\0", speech=True)
        await clock.advance()
        assert session.close_entered and not closer.done()
        assert h.snapshots == [completed, active] and not h.failures
    finally:
        session.release_close.set()
        await closer
    assert session.closed
