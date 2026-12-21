from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Literal, Protocol
from uuid import UUID, uuid4

from puripuly_heart.core.owned_thread import wait_for_owned_future

DirectVoiceChannelName = Literal["self", "peer"]
DirectVoiceFailureReason = Literal[
    "startup_failed",
    "audio_backpressure",
    "transport_failed",
    "translation_stalled",
    "cleanup_failed",
]

_START_TIMEOUT_S = 6.0
_STANDBY_TIMEOUT_S = 30.0
_WRITE_TIMEOUT_S = 2.0
_TICK_S = 0.1
_HANGOVER_S = 0.5
_PRE_ROLL_BYTES = 16_000
_ABANDON_S = 4.25
_SETTLE_MAX_S = 8.0
_PAUSE_CLOSE_S = 1.2
_SOURCE_CAUGHT_UP_S = 0.8
_SOURCE_QUIET_S = 2.5
_MIN_SENTENCE_CHARS = 6
_TRANSLATION_SETTLE_S = 1.5
_TRANSLATION_QUIET_S = 2.5
_TRANSLATION_MAX_S = 6.0
_IDLE_TICK_S = _SETTLE_MAX_S + 5.0
_TEXT_QUIET_S = 0.9
_TRANSLATION_STALL_S = 5.0
_MAX_CAPTION_CHARS = 400
_DISPLAY_CUT_S = 6.0
_DISPLAY_CUT_GRACE_S = 1.5
_QUEUE_BYTES = 64_000
_QUEUE_FRAMES = 128
_TAIL_FRAME_S = 0.1
_TAIL_FRAMES = 30
_QUIET_TAIL_FRAMES = math.ceil(_TEXT_QUIET_S / _TAIL_FRAME_S)
_SILENCE = bytes(3_200)
_TERMINATORS = frozenset(".?!。？！…‼⁇⁈⁉．")
_CLOSERS = frozenset("\"'”’」』）)]】》")

logger = logging.getLogger(__name__)


def _sentence_ends(text: str) -> list[int]:
    ends: list[int] = []
    index, size = 0, len(text)
    while index < size:
        if text[index] not in _TERMINATORS:
            index += 1
            continue
        end = index
        while end < size and text[end] in _TERMINATORS:
            end += 1
        dots_only = not text[index:end].strip(".")
        while end < size and text[end] in _CLOSERS:
            end += 1
        if not dots_only or end == size or text[end].isspace():
            ends.append(end)
        index = end
    return ends


_SCRIPTS = {"ko": "\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f", "ja": "\u3040-\u30ff"}
_SCRIPT_RUNS = {
    language: re.compile(rf"[{chars}]+(?:[\s,.!?、。！？]*[{chars}]+)*[,.!?、。！？]*\s*")
    for language, chars in _SCRIPTS.items()
}


def _script_languages(text: str) -> set[str]:
    return {language for language, run in _SCRIPT_RUNS.items() if run.search(text)}


def _drop_foreign_script(text: str, family: str) -> str:
    for language, run in _SCRIPT_RUNS.items():
        if language != family:
            text = run.sub("", text)
    return text


def _ends_sentence(text: str) -> bool:
    stripped = text.rstrip()
    ends = _sentence_ends(stripped)
    return bool(ends) and ends[-1] == len(stripped)


_UNSPACED = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _joiner(left: str, right: str) -> str:
    if not left or not right or left[-1].isspace() or right[0].isspace():
        return ""
    return "" if _UNSPACED.match(left[-1]) and _UNSPACED.match(right[0]) else " "


def _source_cut(existing: str, fragment: str) -> int | None:
    combined = existing + fragment
    for end in _sentence_ends(combined):
        if end > len(existing) and sum(not c.isspace() for c in combined[:end]) >= (
            _MIN_SENTENCE_CHARS
        ):
            return end - len(existing)
    return None


def _translation_cut(existing: str, fragment: str, need: int) -> int | None:
    wanted = max(need, len(_sentence_ends(existing)) + 1)
    ends = _sentence_ends(existing + fragment)
    if len(ends) < wanted:
        return None
    cut = ends[wanted - 1] - len(existing)
    return cut if cut > 0 else None


@dataclass(frozen=True, slots=True)
class DirectVoiceSnapshot:
    channel: DirectVoiceChannelName
    utterance_id: UUID
    source_language: str
    target_languages: tuple[str, ...]
    source_text: str
    translations: tuple[str, ...]
    revision: int
    final: bool


class DirectVoiceSession(Protocol):
    async def send_audio(self, pcm: bytes) -> None: ...

    async def close(self) -> None: ...


class DirectVoiceStartupCleanupError(RuntimeError):
    def __init__(self, retry_cleanup: Callable[[], Awaitable[None]]) -> None:
        super().__init__("Direct voice session startup cleanup incomplete")
        self.retry_cleanup = retry_cleanup


class OpenDirectVoiceSession(Protocol):
    def __call__(
        self,
        *,
        source_language: str,
        target_language: str,
        echo_target_language: bool,
        on_source: Callable[[str, str | None], None],
        on_translation: Callable[[str], None],
        on_error: Callable[[], None],
    ) -> Awaitable[DirectVoiceSession]: ...


def _language_family(code: str) -> str:
    base = code.lower().partition("-")[0]
    return "no" if base == "nb" else base


@dataclass(slots=True)
class _Target:
    index: int
    language: str
    queue: deque[tuple[bytes, bool]] = field(default_factory=deque)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    standby: asyncio.TimerHandle | None = None
    cleanup: Callable[[], Awaitable[None]] | None = None
    queued_bytes: int = 0
    tail_frames: int = 0
    next_tail_at: float = 0.0
    active: bool = True
    ready: bool = False
    used: bool = False
    has_speech: bool = False
    sent_speech_at: float | None = None
    heard_at: float | None = None
    source_at: float | None = None
    translated_at: float | None = None
    has_translation: bool = False
    has_input: bool = False
    same_language: bool = False
    other_language: bool = False

    def reset_speech_evidence(self) -> None:
        self.has_speech = False
        self.tail_frames = 0
        self.sent_speech_at = None

    def reset_translation_evidence(self) -> None:
        self.has_translation = self.has_input = self.same_language = self.other_language = False

    def cancel_standby(self) -> None:
        if self.standby is not None:
            self.standby.cancel()
            self.standby = None

    def discard_queued_audio(self) -> None:
        self.queue.clear()
        self.queued_bytes = 0


@dataclass(slots=True)
class _Turn:
    text: list[str]
    done: list[bool]
    translation_at: list[float | None]
    utterance_id: UUID | None = None
    revision: int = 0
    source_at: float | None = None
    source_closed_at: float | None = None
    opened_at: float | None = None
    predecessor: UUID | None = None
    paused: bool = False
    continued: bool = False


class DirectVoiceChannel:
    def __init__(
        self,
        *,
        channel: DirectVoiceChannelName,
        source_language: str,
        target_languages: tuple[str, ...],
        open_session: OpenDirectVoiceSession,
        publish: Callable[[DirectVoiceSnapshot], Awaitable[None]],
        on_failure: Callable[[str, DirectVoiceFailureReason], None],
        reserve_turn: Callable[[UUID], None] | None = None,
        reserve_continuation: Callable[[UUID, UUID], None] | None = None,
        on_target_progress: Callable[[str], None] | None = None,
    ) -> None:
        self._channel = channel
        self._echo = channel == "self"
        self._source_language = source_language
        self._target_languages = target_languages
        self._open_session = open_session
        self._publish = publish
        self._on_failure = on_failure
        self._reserve_turn = reserve_turn
        self._reserve_continuation = reserve_continuation
        self._on_target_progress = on_target_progress
        self._targets: list[_Target | None] = [None] * len(target_languages)
        self._closing_unused: dict[int, _Target] = {}
        self._failed_burst = [-1] * len(target_languages)
        self._speech_burst = 0
        self._speaking = False
        self._gated = False
        self._closed = False
        self._last_speech_at: float | None = None
        self._source_idle_at: float | None = None
        self._tick_handle: asyncio.TimerHandle | None = None
        self._turn = self._new_turn()
        self._next: _Turn | None = None
        self._held: deque[bytes] = deque()
        self._held_bytes = 0
        self._finals: deque[DirectVoiceSnapshot] = deque()
        self._preview: DirectVoiceSnapshot | None = None
        self._publish_task: asyncio.Task[None] | None = None
        self._retired_lanes: tuple[_Target, ...] = ()

    @property
    def active(self) -> bool:
        return not self._closed

    def prepare(self) -> None:
        if self._closed:
            return
        loop = asyncio.get_running_loop()
        for index, lane in enumerate(self._targets):
            if lane is None:
                lane = self._new_lane(index)
                lane.standby = loop.call_later(_STANDBY_TIMEOUT_S, self._retire_unused, lane)

    def _new_lane(self, index: int) -> _Target:
        lane = _Target(index, self._target_languages[index])
        self._targets[index] = lane
        if index not in self._closing_unused:
            self._start_lane_task(lane, self._run_lane(lane))
        return lane

    def _retire_unused(self, lane: _Target) -> None:
        self._revoke(lane)
        self._targets[lane.index] = None
        if lane.task is not None:
            self._closing_unused[lane.index] = lane

    def _new_turn(self) -> _Turn:
        count = len(self._target_languages)
        return _Turn([""] * (1 + count), [False] * count, [None] * count)

    def _voice_active(self, now: float) -> bool:
        return self._last_speech_at is not None and now - self._last_speech_at <= _HANGOVER_S

    def _drop_held(self) -> None:
        self._held.clear()
        self._held_bytes = 0

    def feed(self, pcm: bytes, *, speech: bool) -> None:
        if self._closed or not pcm:
            return
        now = asyncio.get_running_loop().time()
        if self._gated:
            self._gated = False
            for lane in self._targets:
                if lane is not None and lane.active:
                    lane.tail_frames = 0
        if speech:
            if not self._speaking:
                self._speech_burst += 1
            self._last_speech_at = now
            self._schedule_tick()
        self._speaking = speech
        if self._voice_active(now):
            if self._held:
                self._held.append(pcm)
                pcm = b"".join(self._held)
                self._drop_held()
            self._fan_out(pcm, speech)
            return
        self._held.append(pcm)
        self._held_bytes += len(pcm)
        while self._held_bytes > _PRE_ROLL_BYTES:
            expired = self._held.popleft()
            self._held_bytes -= len(expired)
            self._fan_out(bytes(len(expired)), False)

    def _fan_out(self, pcm: bytes, speech: bool) -> None:
        packet = (pcm, speech)
        for index, lane in enumerate(self._targets):
            if lane is None:
                if not speech or self._failed_burst[index] == self._speech_burst:
                    continue
                lane = self._new_lane(index)
            if not lane.active:
                if speech and lane.task is None and self._failed_burst[index] != self._speech_burst:
                    self._start_lane_task(lane, self._close_lane(lane))
                continue
            if not lane.used and not lane.queue:
                if not speech:
                    continue
                lane.cancel_standby()
                closing = self._closing_unused.get(index)
                if closing is not None and closing.task is None:
                    self._retry_unused_close(closing, lane)
            if len(lane.queue) >= _QUEUE_FRAMES or lane.queued_bytes + len(pcm) > _QUEUE_BYTES:
                self._fail(lane, "audio_backpressure")
                continue
            if speech and self._turn.utterance_id is None:
                self._reserve(self._turn)
            lane.queue.append(packet)
            lane.queued_bytes += len(pcm)
            lane.wake.set()

    def gate_closed(self) -> None:
        if self._closed:
            return
        already_gated, self._gated = self._gated, True
        self._speaking = False
        self._drop_held()
        started = False
        for lane in self._targets:
            if lane is None or not lane.active:
                continue
            if not lane.used:
                self._retire_unused(lane)
                continue
            if already_gated:
                continue
            lane.discard_queued_audio()
            if lane.has_speech:
                started = True
                lane.tail_frames = _TAIL_FRAMES
                lane.next_tail_at = asyncio.get_running_loop().time() + _TAIL_FRAME_S
            lane.wake.set()
        if not already_gated and not started and self._turn.revision == 0:
            self._turn.utterance_id = None

    def _accepts(self, lane: _Target) -> bool:
        return self.active and lane.active and lane.has_speech

    def _on_source(self, lane: _Target, text: str, language: str | None) -> None:
        now = asyncio.get_running_loop().time()
        lane.heard_at = now
        if not self._accepts(lane):
            return
        family = _language_family(lane.language)
        caught_up = lane.source_at is None or (
            lane.translated_at is not None and lane.translated_at >= lane.source_at
        )
        if text.strip():
            lane.source_at = now
            lane.has_input = True
            lane.other_language |= any(script != family for script in _script_languages(text))
        if language and language.lower() not in {"auto", "und"}:
            same = _language_family(language) == family
            lane.same_language |= same
            lane.other_language |= not same
        if lane.index != 0:
            if text.strip() and caught_up:
                self._resync(lane, now)
            return
        if text.strip():
            self._source_idle_at = None
            self._route_source(text)
            if caught_up:
                self._resync(lane, now)
        else:
            self._source_idle_at = asyncio.get_running_loop().time()
            if text:
                self._route_source(text)
            self._schedule_tick()

    def _on_translation(self, lane: _Target, text: str) -> None:
        lane.heard_at = asyncio.get_running_loop().time()
        if not self._accepts(lane):
            return
        text = _drop_foreign_script(text, _language_family(lane.language))
        if text.strip():
            lane.translated_at = lane.heard_at
            if self._gated and lane.tail_frames < _QUIET_TAIL_FRAMES:
                if not lane.tail_frames:
                    lane.next_tail_at = asyncio.get_running_loop().time() + _TAIL_FRAME_S
                    lane.wake.set()
                lane.tail_frames = _QUIET_TAIL_FRAMES
            if not lane.has_translation:
                lane.has_translation = True
                if self._on_target_progress is not None:
                    self._on_target_progress(lane.language)
        self._route_translation(lane.index, text)

    def _resync(self, lane: _Target, now: float) -> None:
        turn = self._turn
        closed = turn.source_closed_at
        if closed is None or turn.done[lane.index]:
            return
        if not turn.paused and turn.text[1 + lane.index].strip():
            return
        at = turn.translation_at[lane.index]
        if now - (closed if at is None else at) < _SOURCE_CAUGHT_UP_S:
            return
        if any(turn.done) or any(text.strip() for text in turn.text[1:]):
            turn.done[lane.index] = True
            turn.continued = True
            return
        self._reopen()

    def _reopen(self) -> None:
        turn = self._turn
        turn.source_closed_at = None
        turn.paused = False
        upcoming, self._next = self._next, None
        if upcoming is not None and upcoming.text[0].strip():
            self._route_source(_joiner(turn.text[0], upcoming.text[0]) + upcoming.text[0])

    def _source_only(self, lane: _Target) -> bool:
        if self._echo or lane.other_language:
            return False
        return lane.has_input and (
            lane.same_language
            or _language_family(self._source_language) == _language_family(lane.language)
        )

    def _retry_unused_close(self, closing: _Target, waiting: _Target) -> None:
        self._start_lane_task(closing, self._close_lane(closing), retry_for=waiting)

    def _start_lane_task(
        self, lane: _Target, work: Coroutine[None, None, None], *, retry_for: _Target | None = None
    ) -> None:
        task = lane.task = asyncio.create_task(work)
        task.add_done_callback(lambda _: self._release_lane(lane, retry_for))

    def _release_lane(self, lane: _Target, retry_for: _Target | None) -> None:
        lane.active = False
        lane.task = None
        if self._closing_unused.get(lane.index) is lane:
            waiting = self._targets[lane.index]
            if lane.cleanup is None:
                del self._closing_unused[lane.index]
                if waiting is not None and waiting.active:
                    self._start_lane_task(waiting, self._run_lane(waiting))
            elif waiting is not None and waiting.queue:
                if waiting is retry_for:
                    self._revoke(waiting)
                else:
                    self._retry_unused_close(lane, waiting)
            return
        if lane.cleanup is None:
            self._targets[lane.index] = None

    def _session_failed(self, lane: _Target) -> None:
        self._fail(lane, "transport_failed" if lane.ready else "startup_failed")

    def _fail(self, lane: _Target, reason: DirectVoiceFailureReason) -> None:
        if self._closed or not lane.active:
            return
        if not lane.used:
            self._retire_unused(lane)
        else:
            self._revoke(lane)
        self._failed_burst[lane.index] = self._speech_burst
        self._on_failure(lane.language, reason)

    def _revoke(self, lane: _Target) -> None:
        lane.active = False
        lane.cancel_standby()
        lane.discard_queued_audio()
        if lane.task is None:
            self._targets[lane.index] = None
        elif lane.task is not asyncio.current_task():
            lane.task.cancel()

    def _report_cleanup_failure(self, lane: _Target) -> None:
        self._failed_burst[lane.index] = self._speech_burst
        self._on_failure(lane.language, "cleanup_failed")

    async def _close_lane(self, lane: _Target) -> None:
        assert lane.cleanup is not None
        try:
            await lane.cleanup()
        except Exception:
            self._report_cleanup_failure(lane)
        else:
            lane.cleanup = None

    async def _run_lane(self, lane: _Target) -> None:
        opened = False
        try:
            loop = asyncio.get_running_loop()
            open_deadline = loop.call_later(_START_TIMEOUT_S, self._fail, lane, "startup_failed")
            try:
                session = await self._open_session(
                    source_language=self._source_language,
                    target_language=lane.language,
                    echo_target_language=self._echo,
                    on_source=lambda text, language: self._on_source(lane, text, language),
                    on_translation=lambda text: self._on_translation(lane, text),
                    on_error=lambda: self._session_failed(lane),
                )
            finally:
                open_deadline.cancel()
            lane.cleanup = session.close
            opened = True
            lane.ready = True
            while lane.active:
                if lane.queue:
                    pcm, speech = lane.queue.popleft()
                    lane.queued_bytes -= len(pcm)
                else:
                    lane.wake.clear()
                    if not lane.tail_frames:
                        await lane.wake.wait()
                        continue
                    now = loop.time()
                    if lane.next_tail_at <= now:
                        lane.next_tail_at = now + _TAIL_FRAME_S
                    try:
                        async with asyncio.timeout_at(lane.next_tail_at):
                            await lane.wake.wait()
                        continue
                    except TimeoutError:
                        if lane.wake.is_set() or not lane.tail_frames:
                            continue
                        lane.tail_frames -= 1
                        issued_at = loop.time()
                        if issued_at - lane.next_tail_at >= _TAIL_FRAME_S / 2:
                            lane.next_tail_at = issued_at
                        lane.next_tail_at += _TAIL_FRAME_S
                        pcm, speech = _SILENCE, False
                issued_at = loop.time()
                async with asyncio.timeout(_WRITE_TIMEOUT_S):
                    lane.used = True
                    lane.has_speech |= speech
                    await session.send_audio(pcm)
                if speech and lane.has_speech:
                    lane.sent_speech_at = issued_at
        except DirectVoiceStartupCleanupError as error:
            lane.cleanup = error.retry_cleanup
            self._fail(lane, "startup_failed")
            self._report_cleanup_failure(lane)
        except Exception:
            self._session_failed(lane)
        finally:
            if opened:
                await self._close_lane(lane)

    def _schedule_tick(self) -> None:
        if self._tick_handle is None and not self._closed:
            self._tick_handle = asyncio.get_running_loop().call_later(_TICK_S, self._tick)

    def _tick(self) -> None:
        self._tick_handle = None
        if self._closed:
            return
        now = asyncio.get_running_loop().time()
        speech_end = self._last_speech_at
        voice = self._voice_active(now)
        if speech_end is not None and not voice:
            self._check_lane_health(now, speech_end)
        turn = self._turn
        if turn.utterance_id is not None:
            if turn.revision == 0 and self._next is None:
                if not voice and (speech_end is None or now - speech_end >= _ABANDON_S):
                    turn.utterance_id = None
                    self._reset_lane_evidence(speech=True)
            elif not voice and speech_end is not None and now - speech_end >= _SETTLE_MAX_S:
                if turn.source_closed_at is None:
                    turn.source_closed_at = now
                turn.done = [True] * len(turn.done)
                self._try_finish(now)
            elif turn.source_closed_at is None and self._display_cut_due(now):
                self._rollover()
            else:
                if turn.source_closed_at is None and self._source_settled(now):
                    turn.paused = True
                    self._close_source(now)
                self._try_finish(now)
        if (
            self._turn.utterance_id is not None
            or self._next is not None
            or (speech_end is not None and now - speech_end < _IDLE_TICK_S)
        ):
            self._schedule_tick()

    def _check_lane_health(self, now: float, speech_end: float) -> None:
        limit = speech_end + _SETTLE_MAX_S
        for lane in self._targets:
            if lane is None or not lane.active:
                continue
            if not lane.has_speech and not any(speech for _, speech in lane.queue):
                continue
            if not lane.ready or lane.sent_speech_at is None:
                if now >= limit:
                    self._fail(lane, "transport_failed" if lane.ready else "startup_failed")
            elif lane.heard_at is None or lane.heard_at < lane.sent_speech_at:
                stall = min(limit, max(speech_end, lane.sent_speech_at) + _TRANSLATION_STALL_S)
                if now >= stall:
                    self._fail(lane, "translation_stalled")

    def _display_cut_due(self, now: float) -> bool:
        turn = self._turn
        if turn.opened_at is None or not turn.revision or not turn.text[0].strip():
            return False
        age = now - turn.opened_at
        if age < _DISPLAY_CUT_S:
            return False
        return age >= _DISPLAY_CUT_S + _DISPLAY_CUT_GRACE_S or all(
            lane is None
            or not lane.active
            or lane.source_at is None
            or (lane.translated_at is not None and lane.translated_at >= lane.source_at)
            for lane in self._targets
        )

    def _source_settled(self, now: float) -> bool:
        turn = self._turn
        if not any(text.strip() for text in turn.text):
            return False
        speech_end = self._last_speech_at
        if speech_end is not None and now - speech_end < _PAUSE_CLOSE_S:
            return False
        idle = self._source_idle_at
        if idle is not None and (speech_end is None or idle >= speech_end + _SOURCE_CAUGHT_UP_S):
            return True
        last = turn.source_at
        if last is None:
            last = max((at for at in turn.translation_at if at is not None), default=None)
        return last is None or now - last >= _SOURCE_QUIET_S

    def _close_source(self, now: float) -> None:
        turn = self._turn
        turn.source_closed_at = now
        need = max(1, len(_sentence_ends(turn.text[0])))
        for index, text in enumerate(turn.text[1:]):
            if _ends_sentence(text) and len(_sentence_ends(text)) >= need:
                turn.done[index] = True
        self._try_finish(now)

    def _lane_settled(self, index: int, now: float) -> bool:
        turn = self._turn
        lane = self._targets[index]
        if lane is None or not lane.active:
            return True
        if not lane.has_speech and not any(speech for _, speech in lane.queue):
            return True
        if not lane.ready or lane.sent_speech_at is None:
            return False
        if self._source_only(lane):
            return True
        closed = turn.source_closed_at
        assert closed is not None
        if now - closed >= _TRANSLATION_MAX_S:
            return True
        text, at = turn.text[1 + index], turn.translation_at[index]
        if not text.strip() or at is None:
            return False
        if _ends_sentence(text) and now - at >= _TRANSLATION_SETTLE_S:
            return True
        return now - max(at, closed) >= _TRANSLATION_QUIET_S

    def _try_finish(self, now: float) -> None:
        turn = self._turn
        if turn.utterance_id is None or turn.source_closed_at is None:
            return
        for index, done in enumerate(turn.done):
            if not done and self._lane_settled(index, now):
                turn.done[index] = True
        if all(turn.done):
            self._complete_turn(now)

    def _reset_lane_evidence(self, *, speech: bool) -> None:
        if speech:
            self._speaking = False
        for lane in self._targets:
            if lane is not None:
                lane.reset_translation_evidence()
                if speech:
                    lane.reset_speech_evidence()

    def _complete_turn(self, now: float) -> None:
        finished = self._turn
        if finished.revision:
            self._queue_snapshot(finished, final=True)
        promoted, self._next = self._next, None
        self._turn = self._new_turn()
        self._reset_lane_evidence(
            speech=promoted is None and not finished.continued and not self._voice_active(now)
        )
        if promoted is None or not any(text.strip() for text in promoted.text):
            return
        self._turn = promoted
        promoted.opened_at = now
        self._reserve(promoted)
        for index, text in enumerate(promoted.text[1:]):
            lane = self._targets[index]
            if lane is not None and text.strip():
                lane.has_translation = True
        source = promoted.text[0]
        cut = _source_cut("", source)
        if cut is not None and source[cut:].strip():
            promoted.text[0] = source[:cut]
            self._next = remainder = self._new_turn()
            remainder.text[0] = source[cut:].lstrip()
            remainder.source_at = promoted.source_at
            need = len(_sentence_ends(promoted.text[0]))
            for index, text in enumerate(promoted.text[1:]):
                boundary = _translation_cut("", text, need)
                if boundary is None:
                    continue
                tail = text[boundary:].lstrip()
                if tail:
                    promoted.text[1 + index] = text[:boundary]
                    remainder.text[1 + index] = tail
                    remainder.translation_at[index] = promoted.translation_at[index]
        self._queue_snapshot(promoted, final=False)
        if cut is not None:
            self._close_source(now)

    def _route_source(self, text: str) -> None:
        turn = self._turn
        if turn.source_closed_at is not None:
            self._append_next(0, text)
            return
        cut = _source_cut(turn.text[0], text) if text.strip() else None
        if cut is None:
            self._append_text(0, text)
            return
        self._append_text(0, text[:cut])
        self._close_source(asyncio.get_running_loop().time())
        if text[cut:].strip():
            self._route_source(text[cut:])

    def _route_translation(self, index: int, text: str) -> None:
        turn = self._turn
        if turn.done[index]:
            self._append_next(1 + index, text)
            return
        if turn.source_closed_at is None or not text.strip():
            self._append_text(1 + index, text)
            return
        need = len(_sentence_ends(turn.text[0]))
        cut = _translation_cut(turn.text[1 + index], text, need)
        if cut is None:
            self._append_text(1 + index, text)
            return
        self._append_text(1 + index, text[:cut])
        self._turn.done[index] = True
        if text[cut:].strip():
            self._append_next(1 + index, text[cut:])
        self._try_finish(asyncio.get_running_loop().time())

    def _append_next(self, index: int, text: str) -> None:
        upcoming = self._next
        if upcoming is None:
            if not text.strip():
                return
            upcoming = self._next = self._new_turn()
        if not upcoming.text[index]:
            text = text.lstrip()
        if not text:
            return
        if len(upcoming.text[index]) + len(text) > _MAX_CAPTION_CHARS:
            now = asyncio.get_running_loop().time()
            turn = self._turn
            if turn.source_closed_at is None:
                turn.source_closed_at = now
            turn.done = [True] * len(turn.done)
            self._complete_turn(now)
            if self._turn.source_closed_at is None:
                self._append_text(index, text)
            elif index == 0:
                self._route_source(text)
            else:
                self._route_translation(index - 1, text)
            return
        upcoming.text[index] += text
        if not text.isspace():
            self._mark_text(upcoming, index)

    def _mark_text(self, turn: _Turn, index: int) -> None:
        now = asyncio.get_running_loop().time()
        if turn is self._turn and turn.opened_at is None:
            turn.opened_at = now
        if index:
            turn.translation_at[index - 1] = now
        else:
            turn.source_at = now
        self._schedule_tick()

    def _append_text(self, index: int, text: str) -> None:
        predecessor = None
        while text:
            turn = self._turn
            current = turn.text[index]
            remaining = _MAX_CAPTION_CHARS - len(current)
            if not current:
                text = text.lstrip()
            elif len(text) > remaining:
                continuation = text.lstrip()
                if not continuation:
                    turn.text[index] += text[:remaining]
                    return
                predecessor = self._rollover()
                turn = self._turn
                remaining = _MAX_CAPTION_CHARS
                text = continuation
            if not text:
                return
            part, text = text[:remaining], text[remaining:]
            turn.text[index] += part
            if part and not part.isspace():
                self._mark_text(turn, index)
                if turn.utterance_id is None:
                    self._reserve(turn, predecessor)
                self._queue_snapshot(turn, final=False)
            if not text or text.isspace():
                return
            predecessor = self._rollover()

    def _rollover(self) -> UUID:
        finished = self._turn
        assert finished.utterance_id is not None
        if finished.revision:
            self._queue_snapshot(finished, final=True)
        continuation = self._turn = self._new_turn()
        continuation.predecessor = finished.utterance_id
        continuation.source_closed_at = finished.source_closed_at
        continuation.paused = finished.paused
        continuation.done = list(finished.done)
        return finished.utterance_id

    def _reserve(self, turn: _Turn, predecessor: UUID | None = None) -> None:
        turn.utterance_id = utterance_id = uuid4()
        predecessor = predecessor or turn.predecessor
        if predecessor is not None and self._reserve_continuation is not None:
            self._reserve_continuation(utterance_id, predecessor)
        elif self._reserve_turn is not None:
            self._reserve_turn(utterance_id)

    def _queue_snapshot(self, turn: _Turn, *, final: bool) -> None:
        assert turn.utterance_id is not None
        turn.revision += 1
        snapshot = DirectVoiceSnapshot(
            self._channel,
            turn.utterance_id,
            self._source_language,
            self._target_languages,
            turn.text[0].strip(),
            tuple(text.strip() for text in turn.text[1:]),
            turn.revision,
            final,
        )
        if final:
            self._finals.append(snapshot)
            self._preview = None
        else:
            self._preview = snapshot
        if self._publish_task is None:
            self._publish_task = asyncio.create_task(self._publish_snapshots())

    async def _publish_snapshots(self) -> None:
        try:
            while self.active:
                if self._finals:
                    snapshot = self._finals.popleft()
                elif self._preview is not None:
                    snapshot, self._preview = self._preview, None
                else:
                    return
                try:
                    await self._publish(snapshot)
                except Exception:
                    logger.warning("Direct voice caption could not be published")
        finally:
            self._publish_task = None

    def retire(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._tick_handle is not None:
            self._tick_handle.cancel()
            self._tick_handle = None
        retired = []
        for lane in self._targets:
            if lane is not None and lane.active:
                self._revoke(lane)
                retired.append(lane)
        self._retired_lanes = tuple(retired)
        self._turn = self._new_turn()
        self._next = None
        self._drop_held()
        self._finals.clear()
        self._preview = None
        if self._publish_task is not None and self._publish_task is not asyncio.current_task():
            self._publish_task.cancel()

    async def close(self) -> None:
        self.retire()
        retired, self._retired_lanes = self._retired_lanes, ()
        tasks = []
        lanes = (*self._targets, *self._closing_unused.values())
        for lane in lanes:
            if lane is None:
                continue
            if (
                lane.task is None
                and lane.cleanup is not None
                and not any(lane is item for item in retired)
            ):
                self._start_lane_task(lane, self._close_lane(lane))
            if lane.task is not None:
                tasks.append(lane.task)
        if self._publish_task is not None and self._publish_task is not asyncio.current_task():
            tasks.append(self._publish_task)
        if tasks:
            await wait_for_owned_future(asyncio.gather(*tasks, return_exceptions=True))
        if any(lane is not None and lane.cleanup is not None for lane in lanes):
            raise RuntimeError("Direct voice session cleanup incomplete")
