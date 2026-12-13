from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from puripuly_heart.core.peer_sharing.contracts import SourceUnit
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart

if TYPE_CHECKING:
    import numpy as np

    from puripuly_heart.core.audio.format import AudioCaptureSpan
    from puripuly_heart.core.audio.ownership import CaptureStreamInput
    from puripuly_heart.core.stt.backend import STTProviderTurnTerminal, STTRecognitionUnit


@dataclass(frozen=True, slots=True, eq=False)
class _Scope:
    key: str
    since: float


@dataclass(slots=True)
class _Piece:
    scope: _Scope
    start: float
    gap: float | None
    end: float | None = None
    seal: Literal["silence", "decay"] | None = None


class SelfSourceSender:
    def __init__(
        self,
        on_source: Callable[[str, SourceUnit], None],
        on_ready: Callable[[bool], None],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._on_source = on_source
        self._on_ready = on_ready
        self.clock = clock
        self.scope: _Scope | None = None
        self.capture: SelfSourceCapture | None = None
        self.ready = False
        self._dispatch_active = False

    def set_scope(self, scope_key: str | None) -> None:
        if (self.scope.key if self.scope else None) == scope_key:
            return
        self.scope = _Scope(scope_key, self.clock()) if scope_key is not None else None
        self._dispatch_active = False
        if self.capture is not None:
            self.capture.cutoff()
        self.refresh()

    def set_dispatch_active(self, active: bool) -> None:
        self._dispatch_active = active

    def sharing_segments(self) -> bool:
        return self._dispatch_active and self.ready

    def set_capture(self, generation: int | None, provider: str | None = None) -> None:
        existing = self.capture
        if existing and (existing.generation, existing.provider) == (generation, provider):
            return
        if existing:
            existing.cutoff()
        self.capture = (
            SelfSourceCapture(self, generation, provider)
            if generation is not None and provider is not None
            else None
        )
        self.refresh()

    def refresh(self) -> None:
        ready = self.scope is not None and self.capture is not None and self.capture.ready
        if self.ready != ready:
            self.ready = ready
            self._on_ready(ready)

    def publish(self, scope: _Scope, unit: SourceUnit) -> None:
        if self.ready and scope is self.scope:
            self._on_source(scope.key, unit)


class SelfSourceCapture:
    def __init__(self, sender: SelfSourceSender, generation: int, provider: str) -> None:
        self.sender = sender
        self.generation = generation
        self.provider = provider
        self._member = provider
        self._started_at = sender.clock()
        self._epoch: str | None = None
        self._epoch_scope: _Scope | None = None
        self._last_provider_audio: float | None = None
        self._failed = False
        self._last_speech: float | None = None
        self._previous_end: float | None = None
        self._pieces: OrderedDict[UUID, _Piece] = OrderedDict()
        self._sent_ids: set[UUID] = set()

    @property
    def scope(self) -> _Scope | None:
        return self.sender.scope if self.sender.capture is self else None

    @property
    def ready(self) -> bool:
        if self._member == "gemini_transcribe":
            return self._last_provider_audio is not None and self._epoch_scope is self.scope
        return not self._failed and self._member != "rolling_free"

    @property
    def can_resume_stream(self) -> bool:
        return self._member == "gemini_transcribe" and self.sender.ready

    def cutoff(self) -> None:
        self._break_continuity()
        self._pieces.clear()

    def _break_continuity(self) -> None:
        self._epoch_scope = None
        self._last_provider_audio = None
        self._last_speech = self._previous_end = None
        self._sent_ids.clear()

    def session_opened(self, epoch: str, member: str, scope: _Scope | None) -> None:
        self._epoch = epoch
        self._sent_ids.clear()
        self._member = member
        self._epoch_scope = scope if scope is self.scope else None
        self._last_provider_audio = None
        self._failed = False
        self.sender.refresh()

    def session_retired(self, epoch: str | None) -> None:
        if self._epoch == epoch:
            self._epoch = None
            self._epoch_scope = None
            self._last_provider_audio = None
            self._member = self.provider
            self.sender.refresh()

    def _owned(self, ranges: tuple[AudioCaptureSpan, ...], count: int, scope: _Scope) -> bool:
        floor = max(self._started_at, scope.since)
        total = 0
        for span in ranges:
            if span.source_start_monotonic_s < floor or span.normalized_start_sample is None:
                return False
            total += span.normalized_sample_count
        return total == count

    def needs_fresh_writer(self, ranges: tuple[AudioCaptureSpan, ...], samples: int) -> bool:
        scope = self.scope
        return (
            self._member == "gemini_transcribe"
            and scope is not None
            and self._epoch_scope is not scope
            and samples > 0
            and self._owned(ranges, samples, scope)
        )

    def onset_context(
        self,
        context: np.ndarray,
        ranges: tuple[AudioCaptureSpan, ...],
        speech: tuple[AudioCaptureSpan, ...],
        speech_samples: int,
    ) -> tuple[np.ndarray, tuple[AudioCaptureSpan, ...]]:
        scope = self._epoch_scope
        if (
            self._member != "gemini_transcribe"
            or scope is None
            or not self._owned(speech, speech_samples, scope)
        ):
            return context, ranges
        # Keep only whole, authorized spans of optional lookback. Never infer a
        # sample's capture time from the arrival of the frame or the VAD commit.
        floor = max(self._started_at, scope.since)
        total = skipped = first = 0
        for index, span in enumerate(ranges):
            if span.normalized_start_sample is None:
                return context[:0], ()
            total += span.normalized_sample_count
            if span.source_start_monotonic_s < floor:
                skipped, first = total, index + 1
        if total != context.size:
            return context[:0], ()
        return (context[skipped:], ranges[first:]) if first else (context, ranges)

    def provider_audio(self, ranges: tuple[AudioCaptureSpan, ...], samples: int) -> None:
        scope = self._epoch_scope
        if scope is None or self._member != "gemini_transcribe":
            return
        if not self._owned(ranges, samples, scope):
            self._epoch_scope = None
            self._last_provider_audio = None
        else:
            self._last_provider_audio = ranges[-1].source_end_monotonic_s
        self.sender.refresh()

    def observe_input(self, event: CaptureStreamInput) -> None:
        scope = self.scope
        if scope is None:
            return
        if event.boundary_reason == "source_discontinuity":
            self._break_continuity()
            open_ids = [uid for uid, piece in self._pieces.items() if piece.seal is None]
            for uid in open_ids:
                del self._pieces[uid]
            self.sender.refresh()
        elif (
            event.speech_observed
            and event.capture
            and self._owned(event.capture, event.chunk.size, scope)
        ):
            self._last_speech = event.capture[-1].source_end_monotonic_s

    def observe_vad(self, event: object) -> None:
        scope = self.scope
        if scope is None:
            return
        if isinstance(event, SpeechStart):
            if not event.chunk_capture or not (
                self._owned(event.chunk_capture, event.chunk.size, scope)
                and self._owned(event.pre_roll_capture, event.pre_roll.size, scope)
            ):
                self._previous_end = None
                return
            start = event.chunk_capture[0].source_start_monotonic_s
            gap = None if self._previous_end is None else max(0.0, start - self._previous_end)
            self._pieces[event.utterance_id] = _Piece(scope, start, gap)
            if len(self._pieces) > 4096:
                self._pieces.popitem(last=False)
        elif isinstance(event, SpeechEnd):
            piece = self._pieces.get(event.utterance_id)
            end = self._last_speech
            if (
                piece is not None
                and end is not None
                and end >= piece.start
                and event.reason in ("silence", "decay")
            ):
                piece.end = self._previous_end = end
                piece.seal = event.reason
            else:
                self._pieces.pop(event.utterance_id, None)
                self._previous_end = None

    def discard_piece(self, unit_id: UUID) -> None:
        self._pieces.pop(unit_id, None)

    def segment_terminal(self, terminal: STTProviderTurnTerminal) -> None:
        identity = terminal.identity
        piece = self._pieces.pop(identity.segment.segment_id, None)
        if identity.segment.activation_generation != self.generation:
            return
        if self._epoch is None or identity.provider_epoch_id == self._epoch:
            if terminal.outcome in ("failed", "degraded", "expired"):
                self._failed = terminal.channel_availability != "continue"
            elif terminal.outcome in ("final", "empty"):
                self._failed = False
            self.sender.refresh()
        if (
            piece is None
            or piece.scope is not self.scope
            or piece.end is None
            or piece.seal is None
            or terminal.outcome != "final"
            or terminal.text_authority != "authoritative"
            or not terminal.text.strip()
            or (identity.recognizer_id or self.provider) == "gemini_transcribe"
        ):
            return
        self.sender.publish(
            piece.scope,
            SourceUnit(
                str(identity.segment.segment_id),
                terminal.text,
                piece.gap,
                piece.seal,
                max(0.0, self.sender.clock() - piece.end),
                False,
            ),
        )

    def event_terminal(self, unit: STTRecognitionUnit) -> None:
        scope = self._epoch_scope
        stream = unit.identity.stream
        end = self._last_speech if self._last_speech is not None else self._last_provider_audio
        if (
            scope is None
            or scope is not self.scope
            or self._last_provider_audio is None
            or stream.channel != "self"
            or stream.activation_generation != self.generation
            or self._member != "gemini_transcribe"
            or stream.provider_epoch_id != self._epoch
            or end is None
            or not unit.is_final
            or not unit.text.strip()
            or unit.identity.unit_id in self._sent_ids
        ):
            return
        self._sent_ids.add(unit.identity.unit_id)
        self.sender.publish(
            scope,
            SourceUnit(
                str(unit.identity.unit_id),
                unit.text,
                None,
                None,
                max(0.0, self.sender.clock() - end),
                True,
            ),
        )
