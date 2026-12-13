from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

import pytest

from puripuly_heart.core.runtime import direct_voice
from puripuly_heart.core.runtime.direct_voice import (
    DirectVoiceChannel,
    DirectVoiceFailureReason,
    DirectVoiceSnapshot,
    DirectVoiceStartupCleanupError,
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
    issued: list[bytes] = field(default_factory=list)
    close_attempts: int = 0
    close_failures: int = 0
    close_entered: bool = False
    closed: bool = False
    release_close: asyncio.Event | None = None
    release_write: asyncio.Event | None = None

    async def send_audio(self, pcm: bytes) -> None:
        self.issued.append(pcm)
        if self.release_write is not None:
            await self.release_write.wait()
        self.audio.append(pcm)

    async def close(self) -> None:
        self.close_attempts += 1
        self.close_entered = True
        if self.release_close is not None:
            await self.release_close.wait()
        if self.close_failures:
            self.close_failures -= 1
            raise OSError("synthetic private cleanup error")
        self.closed = True


class Harness:
    def __init__(
        self, targets: tuple[str, ...] = ("en", "ja"), *, track_continuations: bool = False
    ) -> None:
        self.sessions: dict[str, list[Session]] = {target: [] for target in targets}
        self.startup: dict[str, asyncio.Event] = {}
        self.writes: dict[str, asyncio.Event] = {}
        self.startup_cleanup: dict[str, Session] = {}
        self.reservations: list[UUID] = []
        self.continuations: list[tuple[UUID, UUID]] = []
        self.progress: list[str] = []
        self.snapshots: list[DirectVoiceSnapshot] = []
        self.failures: list[tuple[str, DirectVoiceFailureReason]] = []
        self.channel = DirectVoiceChannel(
            channel="self",
            source_language="ko",
            target_languages=targets,
            open_session=self.open_session,
            publish=self.publish,
            on_failure=lambda target, reason: self.failures.append((target, reason)),
            reserve_turn=self.reservations.append,
            reserve_continuation=self._reserve_continuation if track_continuations else None,
            on_target_progress=self.progress.append,
        )

    def _reserve_continuation(self, new: UUID, predecessor: UUID) -> None:
        self.continuations.append((new, predecessor))

    async def open_session(
        self, *, source_language, target_language, on_source, on_translation, on_error
    ) -> Session:
        session = Session(
            on_source, on_translation, on_error, release_write=self.writes.get(target_language)
        )
        self.sessions[target_language].append(session)
        if target_language in self.startup:
            try:
                await self.startup[target_language].wait()
            except asyncio.CancelledError:
                await session.close()
                raise
        if pending := self.startup_cleanup.pop(target_language, None):
            raise DirectVoiceStartupCleanupError(pending.close)
        return session

    async def publish(self, snapshot: DirectVoiceSnapshot) -> None:
        self.snapshots.append(snapshot)


async def test_target_first_and_canonical_source_across_utterances(clock):
    h = Harness()
    h.startup["en"] = asyncio.Event()
    first_pcm = b"\x01\x00" * 4
    try:
        h.channel.prepare()
        await clock.advance()
        en = h.sessions["en"][0]
        ja = h.sessions["ja"][0]
        en.source("before admission", "ko")
        ja.translation("before admission")
        h.channel.feed(b"\x01\x00", speech=False)
        await clock.advance()
        assert not (en.issued or ja.issued or h.reservations or h.snapshots or h.progress)
        h.channel.feed(first_pcm, speech=True)
        assert len(h.reservations) == 1 and not h.snapshots
        await clock.advance()
        assert h.sessions == {"en": [en], "ja": [ja]}
        assert not en.audio
        assert ja.audio[0] is first_pcm
        ja.source("noncanonical", "ko-KR")
        ja.translation(" ")
        assert not h.progress
        ja.translation("早い")
        await clock.advance()
        first = h.snapshots[-1]
        assert h.reservations == [first.utterance_id] and h.progress == ["ja"]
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
        assert h.progress == ["ja", "en"]
        ja.translation("late after settlement")
        await clock.advance()
        assert h.snapshots[-1] == final

        next_pcm = b"\x02\x00" * 4
        h.channel.feed(next_pcm, speech=True)
        assert len(h.reservations) == 2
        await clock.advance()
        assert en.audio[-1] is ja.audio[-1] is next_pcm
        assert h.sessions == {"en": [en], "ja": [ja]}
        ja.source("noncanonical again", "ko")
        ja.translation("次")
        await clock.advance()
        second = h.snapshots[-1]
        assert second.utterance_id == h.reservations[1] != final.utterance_id
        assert (second.source_text, second.translations) == ("", ("", "次"))
    finally:
        await h.channel.close()


async def test_gate_drains_paced_audio_but_can_receive_after_three_seconds(clock):
    h = Harness(("en",))
    captured = b"\x04\x00" * 4
    try:
        h.channel.feed(captured, speech=True)
        await clock.advance()
        session = h.sessions["en"][0]
        hold = session.release_write = asyncio.Event()
        gate = clock.now
        h.channel.gate_closed()
        await clock.advance()
        assert session.issued == [captured]
        await clock.advance(0.05)
        assert session.issued == [captured]
        for count in range(1, 31):
            await clock.advance(gate + count / 10 + 0.010 - clock.now)
            assert len(session.issued) == 1 + count
            await clock.advance(0.060)
            hold.set()
            await clock.advance()
            hold.clear()
        await clock.advance(0.55)
        assert session.issued == session.audio == [captured] + [bytes(3200)] * 30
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


async def test_muted_translation_keeps_only_its_own_audio_clock_running_until_quiet(clock):
    h = Harness()
    try:
        h.channel.feed(b"\x01\0", speech=True)
        await clock.advance()
        en, ja = h.sessions["en"][0], h.sessions["ja"][0]
        h.channel.gate_closed()
        ja.translation("四時")
        await clock.advance()
        for _ in range(28):
            await clock.advance(0.101)
        en.translation("Not three")
        ja.translation(" ")
        for _ in range(6):
            await clock.advance(0.101)
        assert en.audio[1:] == [bytes(3200)] * 34
        assert ja.audio[1:] == [bytes(3200)] * 30
        assert h.snapshots[-1].translations == ("Not three", "四時")
        en.translation(", but four")
        for _ in range(10):
            await clock.advance(0.101)
        final = h.snapshots[-1]
        assert final.final and final.translations == ("Not three, but four", "四時")
        sent = len(en.audio)
        en.translation(" stale")
        await clock.advance(0.2)
        assert len(en.audio) == sent and h.snapshots[-1] == final
    finally:
        await h.channel.close()


async def test_late_muted_fragment_restarts_padding_but_never_past_settlement(clock):
    h = Harness(("en",))
    try:
        h.channel.feed(b"\x01\0", speech=True)
        await clock.advance()
        session = h.sessions["en"][0]
        h.channel.gate_closed()
        await clock.advance()
        for _ in range(32):
            await clock.advance(0.101)
        assert len(session.audio) == 31
        session.translation("late")
        await clock.advance()
        await clock.advance(0.101)
        assert session.audio[1:] == [bytes(3200)] * 31
        for _ in range(47):
            session.translation(" more")
            await clock.advance(0.101)
        assert h.snapshots[-1].final
        sent = len(session.audio)
        await clock.advance(0.2)
        assert len(session.audio) == sent
    finally:
        await h.channel.close()


async def test_slow_target_and_late_timer_do_not_burst_silence_or_hold_sibling(clock):
    h = Harness()
    captured, zero = b"\x01\x00", bytes(3200)
    try:
        h.channel.feed(captured, speech=True)
        await clock.advance()
        en, ja = h.sessions["en"][0], h.sessions["ja"][0]
        hold = en.release_write = asyncio.Event()
        h.channel.gate_closed()
        await clock.advance()
        for _ in range(4):
            await clock.advance(0.101)
        assert en.issued == [captured, zero] and en.audio == [captured]
        assert ja.audio == [captured] + [zero] * 4

        hold.set()
        await clock.advance(0.001)
        await clock.advance(0.085)
        assert en.issued == en.audio == [captured, zero]
        await clock.advance(0.020)
        assert en.audio == [captured, zero, zero]
        assert ja.audio == [captured] + [zero] * 5

        await clock.advance(0.380)
        await clock.advance(0.085)
        assert en.audio == [captured] + [zero] * 3
        assert ja.audio == [captured] + [zero] * 6
        await clock.advance(0.020)
        assert en.audio == [captured] + [zero] * 4
        assert ja.audio == [captured] + [zero] * 7

        await clock.advance(0.185)
        await clock.advance(0.020)
        assert en.audio == [captured] + [zero] * 5
        assert ja.audio == [captured] + [zero] * 8
    finally:
        await h.channel.close()


async def test_gate_reopen_cancels_remaining_padding_without_replay(clock):
    h = Harness(("en",))
    first, second = b"\x02\x00", b"\x03\x00"
    try:
        h.channel.feed(first, speech=True)
        await clock.advance()
        h.channel.gate_closed()
        await clock.advance()
        await clock.advance(0.101)
        session = h.sessions["en"][0]
        assert session.audio == [first, bytes(3200)]
        h.channel.feed(second, speech=True)
        await clock.advance()
        assert session.audio == [first, bytes(3200), second]
        for _ in range(4):
            await clock.advance(0.101)
        assert session.audio == [first, bytes(3200), second]
    finally:
        await h.channel.close()


async def test_mute_discards_unsent_pcm_for_connecting_target_and_resume_is_fresh(clock):
    h = Harness()
    h.startup["en"] = asyncio.Event()
    spoken, fresh = b"\x02\0", b"\x03\0"
    try:
        h.channel.feed(spoken, speech=True)
        await clock.advance()
        en, ja = h.sessions["en"][0], h.sessions["ja"][0]
        assert not en.issued and ja.issued == [spoken]
        h.channel.gate_closed()
        h.startup["en"].set()
        await clock.advance()
        await clock.advance(0.101)
        assert not en.issued
        assert ja.issued == [spoken, bytes(3200)]

        h.channel.prepare()
        ambient = b"\x01\0"
        h.channel.feed(ambient, speech=False)
        await clock.advance()
        replacement = h.sessions["en"][1]
        assert not replacement.issued and ja.issued[-1] == ambient
        h.channel.feed(fresh, speech=True)
        await clock.advance()
        assert replacement.issued == [fresh] and not en.issued
        assert ja.issued == [spoken, bytes(3200), ambient, fresh]
    finally:
        await h.channel.close()


async def test_mute_preserves_only_an_already_issued_write(clock):
    h = Harness(("en",))
    h.writes["en"] = asyncio.Event()
    issued, unsent, fresh = b"\x02\0", b"\x03\0", b"\x04\0"
    try:
        h.channel.feed(issued, speech=True)
        await clock.advance()
        session = h.sessions["en"][0]
        assert session.issued == [issued] and not session.audio
        h.channel.feed(unsent, speech=True)
        h.channel.gate_closed()
        await clock.advance(0.350)
        h.writes["en"].set()
        await clock.advance()
        await clock.advance(0.085)
        assert session.audio == session.issued == [issued]
        await clock.advance(0.020)
        assert session.issued == [issued, bytes(3200)]

        h.channel.feed(fresh, speech=True)
        await clock.advance(0.2)
        assert session.issued == [issued, bytes(3200), fresh]
    finally:
        await h.channel.close()


async def test_mute_without_issued_audio_abandons_empty_turn(clock):
    h = Harness(("en",))
    h.channel.feed(b"\x02\0", speech=True)
    try:
        (abandoned,) = h.reservations
        h.channel.gate_closed()
        await clock.advance(4.3)
        assert not h.sessions["en"] and not h.snapshots and not h.failures

        h.channel.feed(b"\x03\0", speech=True)
        assert len(h.reservations) == 2
        await clock.advance()
        session = h.sessions["en"][0]
        session.translation("fresh")
        await clock.advance()
        assert h.snapshots[-1].utterance_id == h.reservations[1] != abandoned
        assert h.snapshots[-1].translations == ("fresh",)
    finally:
        await h.channel.close()


async def test_expired_standby_keeps_fresh_speech_while_its_socket_is_closing(clock):
    h = Harness()
    first, following = b"\x03\x00", b"\x04\x00"
    try:
        h.channel.prepare()
        await clock.advance()
        en, ja = h.sessions["en"][0], h.sessions["ja"][0]
        en.release_close = asyncio.Event()
        await clock.advance(29.9)
        assert not en.close_entered and not ja.closed
        await clock.advance(0.2)
        assert en.close_entered and not en.closed and ja.closed
        h.channel.feed(b"\x01\x00", speech=False)
        await clock.advance(30)
        assert len(h.sessions["ja"]) == 1 and not h.reservations
        h.channel.feed(first, speech=True)
        h.channel.feed(following, speech=False)
        await clock.advance()
        assert h.sessions["en"] == [en]
        assert h.sessions["ja"][1].audio == [first, following]
        en.translation("stale")
        en.release_close.set()
        await clock.advance()
        current = h.sessions["en"][1]
        assert en.closed and current.audio == [first, following]
        assert not en.issued and not ja.issued and not h.snapshots
        en.translation("late from retired standby")
        current.translation("fresh")
        await clock.advance()
        assert h.snapshots[-1].translations == ("fresh", "")
    finally:
        if h.sessions["en"] and h.sessions["en"][0].release_close is not None:
            h.sessions["en"][0].release_close.set()
        await h.channel.close()


async def test_failed_setup_stays_idle_until_speech_and_preserves_other_used_lane(clock):
    h = Harness()
    h.startup["en"] = asyncio.Event()
    try:
        h.channel.prepare()
        await clock.advance()
        en, ja = h.sessions["en"][0], h.sessions["ja"][0]
        await clock.advance(6.1)
        h.channel.feed(b"\x01\x00", speech=False)
        await clock.advance(20)
        assert h.failures == [("en", "startup_failed")]
        assert h.sessions == {"en": [en], "ja": [ja]} and not h.reservations
        h.startup["en"].set()
        speech, pause = b"\x03\x00", b"\x00\x00"
        h.channel.feed(speech, speech=True)
        await clock.advance()
        current = h.sessions["en"][1]
        current.translation("English")
        ja.translation("日本語")
        await clock.advance(35)
        h.channel.feed(pause, speech=False)
        await clock.advance()
        assert not en.issued and current.audio == ja.audio == [speech, pause]
        assert h.snapshots[-1].final and h.snapshots[-1].translations == ("English", "日本語")
    finally:
        await h.channel.close()


@pytest.mark.parametrize("prior_speech", [False, True])
async def test_speech_after_standby_open_timeout_waits_for_cancelled_opener_cleanup(
    clock, prior_speech
):
    h = Harness()
    h.startup["en"] = asyncio.Event()
    release = asyncio.Event()
    try:
        h.channel.prepare()
        await clock.advance()
        en, ja = h.sessions["en"][0], h.sessions["ja"][0]
        en.release_close = release
        prior, speech, pause = b"\x03\x00", b"\x07\x00", b"\x00\x00"
        await clock.advance(5.7)
        if prior_speech:
            h.channel.feed(prior, speech=True)
            h.channel.feed(pause, speech=False)
        await clock.advance(0.4)
        assert en.close_entered and not en.closed
        h.channel.feed(speech, speech=True)
        h.channel.feed(pause, speech=False)
        await clock.advance()
        expected_ja = [prior, pause, speech, pause] if prior_speech else [speech, pause]
        assert h.sessions["en"] == [en] and ja.issued == expected_ja
        en.translation("stale")
        h.startup["en"].set()
        release.set()
        await clock.advance()
        assert en.closed and not en.issued
        assert [s.issued for s in h.sessions["en"]] == [[], [speech, pause]]
        h.sessions["en"][1].translation("recovered")
        await clock.advance()
        assert h.snapshots[-1].translations == ("recovered", "")
        assert h.failures == [("en", "startup_failed")]
    finally:
        release.set()
        await h.channel.close()


@pytest.mark.parametrize("speech_during_close", [True, False])
async def test_fresh_utterance_survives_one_expired_standby_close_failure(
    clock, speech_during_close
):
    h = Harness()
    release = asyncio.Event()
    try:
        h.channel.prepare()
        await clock.advance()
        en = h.sessions["en"][0]
        en.close_failures = 1
        if speech_during_close:
            en.release_close = release
        await clock.advance(30.1)
        h.channel.feed(b"\x01\x00", speech=False)
        await clock.advance(5)
        assert en.close_attempts == 1 and not en.closed and not h.reservations
        en.release_close = release
        speech, pause = b"\x07\x00", b"\x00\x00"
        h.channel.feed(speech, speech=True)
        h.channel.feed(pause, speech=False)
        await clock.advance()
        assert h.sessions["en"] == [en] and h.sessions["ja"][1].issued == [speech, pause]
        release.set()
        await clock.advance()
        assert en.closed and en.close_attempts == 2
        assert [s.issued for s in h.sessions["en"]] == [[], [speech, pause]]
        en.translation("stale")
        h.sessions["en"][1].translation("recovered")
        await clock.advance()
        assert h.snapshots[-1].translations == ("recovered", "")
        assert h.failures == [("en", "cleanup_failed")]
    finally:
        release.set()
        await h.channel.close()


@pytest.mark.parametrize("outcome", ["mute", "retire", "failed_retry"])
async def test_unusable_expiry_retry_does_not_send_waiting_audio(clock, outcome):
    h = Harness(("en",))
    release = asyncio.Event()
    try:
        h.channel.prepare()
        await clock.advance()
        en = h.sessions["en"][0]
        en.close_failures = 2 if outcome == "failed_retry" else 1
        await clock.advance(30.1)
        assert en.close_attempts == 1 and not en.closed
        en.release_close = release
        h.channel.feed(b"\x07\x00", speech=True)
        await clock.advance()
        assert en.close_attempts == 2 and h.sessions["en"] == [en]
        if outcome == "mute":
            h.channel.gate_closed()
        elif outcome == "retire":
            h.channel.retire()
        release.set()
        await clock.advance()
        if outcome == "failed_retry":
            assert h.failures == [("en", "cleanup_failed")] * 2 and not en.closed
            h.channel.feed(b"\x08\x00", speech=True)
            await clock.advance()
        else:
            assert en.closed
        en.translation("stale")
        await clock.advance()
        assert not h.snapshots
        assert en.close_attempts == 2 and not en.issued and h.sessions["en"] == [en]
        if outcome != "retire":
            fresh = b"\x09\x00"
            h.channel.feed(b"\x00\x00", speech=False)
            h.channel.feed(fresh, speech=True)
            await clock.advance()
            assert en.closed and h.sessions["en"][1].issued == [fresh]
            h.sessions["en"][1].translation("fresh")
            await clock.advance()
            assert h.snapshots[-1].translations == ("fresh",)
    finally:
        release.set()
        await h.channel.close()


async def test_stop_revokes_speech_waiting_for_failed_standby_to_close(clock):
    h = Harness(("en",))
    release = asyncio.Event()
    h.channel.prepare()
    await clock.advance()
    (old,) = h.sessions["en"]
    old.release_close = release
    old.error()
    h.channel.feed(b"\x03\x00", speech=True)
    await clock.advance()
    assert h.reservations and old.close_entered and not old.issued
    closer = asyncio.create_task(h.channel.close())
    try:
        await clock.advance()
        assert not closer.done()
        old.translation("retired")
    finally:
        release.set()
        await closer
    assert old.closed and h.sessions["en"] == [old] and not h.snapshots
    assert h.failures == [("en", "transport_failed")]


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


async def test_target_cleanup_retry_blocks_replacement_but_not_other_target(clock):
    h = Harness()
    first, during_cleanup, fresh = b"\x02\0", b"\x03\0", b"\x04\0"
    try:
        h.channel.feed(first, speech=True)
        await clock.advance()
        en, ja = h.sessions["en"][0], h.sessions["ja"][0]
        en.close_failures = 1
        en.error()
        await clock.advance()
        assert h.failures == [("en", "transport_failed"), ("en", "cleanup_failed")]
        assert en.close_attempts == 1 and not en.closed

        en.release_close = asyncio.Event()
        h.channel.gate_closed()
        h.channel.feed(during_cleanup, speech=True)
        await clock.advance()
        assert en.close_attempts == 2 and not en.closed
        assert h.sessions["en"] == [en]
        en.translation("late failed target")
        ja.translation("available")
        await clock.advance()
        assert h.snapshots[-1].translations == ("", "available")
        assert h.progress == ["ja"]
        assert ja.audio == [first, during_cleanup]

        en.release_close.set()
        await clock.advance()
        h.channel.feed(fresh, speech=True)
        await clock.advance()
        assert en.closed
        recovery = h.sessions["en"][1]
        assert recovery.audio == [fresh]
        recovery.source("새 발화", "ko")
        assert h.progress == ["ja"]
        recovery.translation("recovered")
        assert h.progress == ["ja", "en"]
    finally:
        await h.channel.close()


async def test_channel_close_reports_and_retries_only_unconfirmed_cleanup(clock):
    h = Harness()
    h.channel.feed(b"\x02\0", speech=True)
    await clock.advance()
    en, ja = h.sessions["en"][0], h.sessions["ja"][0]
    en.close_failures = 1
    h.channel.retire()
    en.source("retired source", "ko")
    en.translation("retired translation")
    en.error()
    with pytest.raises(RuntimeError, match="Direct voice session cleanup incomplete"):
        await h.channel.close()
    assert not h.channel.active
    assert not en.closed and ja.closed
    assert h.failures == [("en", "cleanup_failed")]
    assert not h.snapshots and not h.progress
    await h.channel.close()
    await h.channel.close()
    assert en.closed and en.close_attempts == 2
    assert ja.close_attempts == 1
    assert h.failures == [("en", "cleanup_failed")]


async def test_startup_cleanup_debt_survives_factory_failure(clock):
    h = Harness(("en",))
    late = Session(lambda *_: None, lambda *_: None, lambda: None)
    h.startup_cleanup["en"] = late
    h.channel.feed(b"\x02\0", speech=True)
    await clock.advance()
    assert h.failures == [("en", "startup_failed"), ("en", "cleanup_failed")]
    assert not late.close_attempts
    await h.channel.close()
    assert late.closed and late.close_attempts == 1


@pytest.mark.parametrize(
    ("prior", "incoming", "expected"),
    [
        ("One two", " three", ("One two", "three")),
        ("Earlier", "abcdefghijklmnopqr", ("Earlier", "abcdefgh", "ijklmnop", "qr")),
    ],
)
async def test_length_rollover_reserves_each_continuation_before_publishing(
    clock, monkeypatch, prior, incoming, expected
):
    monkeypatch.setattr(direct_voice, "_MAX_CAPTION_CHARS", 8)
    h = Harness(("en",), track_continuations=True)
    try:
        h.channel.feed(b"\x02\0", speech=True)
        await clock.advance()
        session = h.sessions["en"][0]
        if prior:
            session.translation(prior)
        session.translation(incoming)
        (first,) = h.reservations
        assert not h.snapshots
        assert len(h.continuations) == len(expected) - 1
        await clock.advance()

        ids = [first, *(new for new, _ in h.continuations)]
        assert len(set(ids)) == len(expected)
        assert h.continuations == list(zip(ids[1:], ids[:-1], strict=True))
        assert [snapshot.utterance_id for snapshot in h.snapshots] == ids
        assert [snapshot.translations[0] for snapshot in h.snapshots] == list(expected)
        assert all(snapshot.final for snapshot in h.snapshots[:-1])
        assert not h.snapshots[-1].final

        await clock.advance(4.3)
        h.channel.feed(b"\x03\0", speech=True)
        assert len(h.reservations) == 2 and h.reservations[-1] not in ids
        assert len(h.continuations) == len(expected) - 1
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
    assert h.reservations == [completed.utterance_id, active.utterance_id]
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
