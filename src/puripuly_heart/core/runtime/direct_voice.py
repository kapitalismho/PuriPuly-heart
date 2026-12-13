from __future__ import annotations

import asyncio
import logging
import math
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
_SETTLE_MIN_S = 4.25
_SETTLE_MAX_S = 8.0
_TEXT_QUIET_S = 0.9
_TRANSLATION_STALL_S = 5.0
_MAX_CAPTION_CHARS = 400
_QUEUE_BYTES = 64_000
_QUEUE_FRAMES = 128
_TAIL_FRAME_S = 0.1
_TAIL_FRAMES = 30
_QUIET_TAIL_FRAMES = math.ceil(_TEXT_QUIET_S / _TAIL_FRAME_S)
_SILENCE = bytes(3_200)

logger = logging.getLogger(__name__)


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
    has_translation: bool = False
    has_input: bool = False
    same_language: bool = False
    other_language: bool = False

    def reset_evidence(self) -> None:
        self.has_speech = False
        self.tail_frames = 0
        self.sent_speech_at = None
        self.has_translation = self.has_input = self.same_language = self.other_language = False

    def cancel_standby(self) -> None:
        if self.standby is not None:
            self.standby.cancel()
            self.standby = None

    def discard_queued_audio(self) -> None:
        self.queue.clear()
        self.queued_bytes = 0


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
        self._last_text_at: float | None = None
        self._settle_handle: asyncio.TimerHandle | None = None
        self._utterance_id: UUID | None = None
        self._revision = 0
        self._text = [""] * (1 + len(target_languages))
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

    def feed(self, pcm: bytes, *, speech: bool) -> None:
        if self._closed or not pcm:
            return
        loop = asyncio.get_running_loop()
        reopening, self._gated = self._gated, False
        if speech:
            if not self._speaking:
                self._speech_burst += 1
            self._last_speech_at = loop.time()
            if self._settle_handle is None:
                self._settle_handle = loop.call_later(_SETTLE_MIN_S, self._settle)
        self._speaking = speech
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
            if reopening:
                lane.tail_frames = 0
            if len(lane.queue) >= _QUEUE_FRAMES or lane.queued_bytes + len(pcm) > _QUEUE_BYTES:
                self._fail(lane, "audio_backpressure")
                continue
            if speech and self._utterance_id is None:
                self._reserve_utterance()
            lane.queue.append(packet)
            lane.queued_bytes += len(pcm)
            lane.wake.set()

    def gate_closed(self) -> None:
        if self._closed:
            return
        already_gated, self._gated = self._gated, True
        self._speaking = False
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
        if not already_gated and not started and self._revision == 0:
            self._utterance_id = None

    def _accepts(self, lane: _Target) -> bool:
        return self.active and lane.active and lane.has_speech

    def _on_source(self, lane: _Target, text: str, language: str | None) -> None:
        if not self._accepts(lane):
            return
        if text.strip():
            lane.has_input = True
        if language and language.lower() not in {"auto", "und"}:
            same = _language_family(language) == _language_family(lane.language)
            lane.same_language |= same
            lane.other_language |= not same
        if lane.index == 0:
            self._append_text(0, text)

    def _on_translation(self, lane: _Target, text: str) -> None:
        if not self._accepts(lane):
            return
        if text.strip():
            if self._gated and lane.tail_frames < _QUIET_TAIL_FRAMES:
                if not lane.tail_frames:
                    lane.next_tail_at = asyncio.get_running_loop().time() + _TAIL_FRAME_S
                    lane.wake.set()
                lane.tail_frames = _QUIET_TAIL_FRAMES
            if not lane.has_translation:
                lane.has_translation = True
                if self._on_target_progress is not None:
                    self._on_target_progress(lane.language)
        self._append_text(1 + lane.index, text)

    def _source_only(self, lane: _Target) -> bool:
        if lane.other_language:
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
                async with asyncio.timeout(_WRITE_TIMEOUT_S):
                    lane.used = True
                    lane.has_speech |= speech
                    await session.send_audio(pcm)
                if speech and lane.has_speech:
                    lane.sent_speech_at = loop.time()
        except DirectVoiceStartupCleanupError as error:
            lane.cleanup = error.retry_cleanup
            self._fail(lane, "startup_failed")
            self._report_cleanup_failure(lane)
        except Exception:
            self._session_failed(lane)
        finally:
            if opened:
                await self._close_lane(lane)

    def _settle(self) -> None:
        self._settle_handle = None
        if self._last_speech_at is None:
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        speech_end = self._last_speech_at
        limit = speech_end + _SETTLE_MAX_S
        due = max(speech_end + _SETTLE_MIN_S, (self._last_text_at or 0.0) + _TEXT_QUIET_S)
        for lane in self._targets:
            if lane is None or not lane.active:
                continue
            if not lane.has_speech and not any(speech for _, speech in lane.queue):
                continue
            if not lane.ready or lane.sent_speech_at is None:
                due = max(due, limit)
                if now >= limit:
                    self._fail(lane, "transport_failed" if lane.ready else "startup_failed")
            elif not lane.has_translation and not self._source_only(lane):
                stall = min(limit, max(speech_end, lane.sent_speech_at) + _TRANSLATION_STALL_S)
                if now >= stall:
                    self._fail(lane, "translation_stalled")
                else:
                    due = max(due, stall)
        due = min(due, limit)
        if now < due:
            self._settle_handle = loop.call_at(due, self._settle)
            return
        self._last_speech_at = self._last_text_at = None
        self._speaking = False
        for lane in self._targets:
            if lane is not None:
                lane.reset_evidence()
        self._finish_utterance()

    def _append_text(self, index: int, text: str) -> None:
        predecessor = None
        while text:
            current = self._text[index]
            remaining = _MAX_CAPTION_CHARS - len(current)
            if not current:
                text = text.lstrip()
            elif len(text) > remaining:
                continuation = text.lstrip()
                if not continuation:
                    self._text[index] += text[:remaining]
                    return
                predecessor = self._rollover_utterance()
                remaining = _MAX_CAPTION_CHARS
                text = continuation
            if not text:
                return
            part, text = text[:remaining], text[remaining:]
            self._text[index] += part
            if part and not part.isspace():
                self._last_text_at = asyncio.get_running_loop().time()
                if self._utterance_id is None:
                    self._reserve_utterance(predecessor)
                self._queue_snapshot(final=False)
            if not text or text.isspace():
                return
            predecessor = self._rollover_utterance()

    def _rollover_utterance(self) -> UUID:
        assert self._utterance_id is not None
        predecessor = self._utterance_id
        self._finish_utterance()
        return predecessor

    def _reserve_utterance(self, predecessor: UUID | None = None) -> None:
        self._utterance_id = utterance_id = uuid4()
        if predecessor is not None and self._reserve_continuation is not None:
            self._reserve_continuation(utterance_id, predecessor)
        elif self._reserve_turn is not None:
            self._reserve_turn(utterance_id)

    def _finish_utterance(self) -> None:
        if self._revision:
            self._queue_snapshot(final=True)
            self._revision = 0
            self._text = [""] * len(self._text)
        self._utterance_id = None

    def _queue_snapshot(self, *, final: bool) -> None:
        assert self._utterance_id is not None
        self._revision += 1
        snapshot = DirectVoiceSnapshot(
            self._channel,
            self._utterance_id,
            self._source_language,
            self._target_languages,
            self._text[0].strip(),
            tuple(text.strip() for text in self._text[1:]),
            self._revision,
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
        if self._settle_handle is not None:
            self._settle_handle.cancel()
            self._settle_handle = None
        retired = []
        for lane in self._targets:
            if lane is not None and lane.active:
                self._revoke(lane)
                retired.append(lane)
        self._retired_lanes = tuple(retired)
        self._utterance_id = None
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
