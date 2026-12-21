from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_OFFLINE_PROVIDERS
from puripuly_heart.core.peer_sharing.contracts import SourceUnit
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart

if TYPE_CHECKING:
    import numpy as np

    from puripuly_heart.core.audio.format import AudioCaptureSpan
    from puripuly_heart.core.audio.ownership import CaptureStreamInput
    from puripuly_heart.core.stt.backend import (
        STTProviderTurnIdentity,
        STTProviderTurnTerminal,
        STTRecognitionUnit,
    )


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
    preview_sent: int = 0
    preview_retired: int = 0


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
        self._session_seen = False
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
        for segment_id, piece in tuple(self._pieces.items()):
            self._cancel_piece_preview(piece, segment_id)
        self._break_continuity()
        self._pieces.clear()

    def _break_continuity(self) -> None:
        self._epoch_scope = None
        self._last_provider_audio = None
        self._last_speech = self._previous_end = None
        self._sent_ids.clear()

    def session_opened(self, epoch: str, member: str, scope: _Scope | None) -> None:
        self._epoch = epoch
        self._session_seen = True
        self._sent_ids.clear()
        self._member = member
        self._epoch_scope = scope if scope is self.scope else None
        self._last_provider_audio = None
        self._failed = False
        self.sender.refresh()

    def session_retired(self, epoch: str | None) -> None:
        if self._epoch == epoch:
            self.cancel_previews()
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
            open_ids = [uid for uid, piece in self._pieces.items() if piece.seal is None]
            for uid in open_ids:
                piece = self._pieces[uid]
                self._cancel_piece_preview(piece, uid)
                del self._pieces[uid]
            self._break_continuity()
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
            for uid, piece in tuple(self._pieces.items()):
                if piece.seal is None:
                    self._cancel_piece_preview(piece, uid)
                    self._pieces.pop(uid, None)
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
        elif isinstance(event, SpeechChunk):
            if event.speech_observed:
                piece = self._pieces.get(event.utterance_id)
                if piece is not None:
                    self._cancel_piece_preview(piece, event.utterance_id)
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
                if piece is not None:
                    self._cancel_piece_preview(piece, event.utterance_id)
                self._pieces.pop(event.utterance_id, None)
                self._previous_end = None

    def can_share_preview(self, segment_id: UUID) -> bool:
        scope = self.scope
        piece = self._pieces.get(segment_id)
        return (
            scope is not None
            and piece is not None
            and piece.scope is scope
            and piece.end is None
            and piece.seal is None
            and self.provider in LOCAL_OFFLINE_PROVIDERS
            and self.sender.sharing_segments()
        )

    def publish_preview(
        self,
        identity: STTProviderTurnIdentity,
        attempt: int,
        text: str,
    ) -> bool:
        segment_id = identity.segment.segment_id
        if (
            attempt not in (1, 2)
            or not text.strip()
            or identity.segment.activation_generation != self.generation
            or (
                self._session_seen
                and (self._epoch is None or identity.provider_epoch_id != self._epoch)
            )
            or not self.can_share_preview(segment_id)
        ):
            return False
        piece = self._pieces[segment_id]
        if piece.preview_sent == attempt or attempt <= piece.preview_retired:
            return False
        if piece.preview_sent:
            self._cancel_piece_preview(piece, segment_id)
        piece.preview_sent = attempt
        self.sender.publish(
            piece.scope,
            SourceUnit(str(segment_id), text, None, None, 0.0, False, "preview", attempt),
        )
        return True

    def cancel_preview(self, segment_id: UUID, attempt: int | None = None) -> None:
        piece = self._pieces.get(segment_id)
        if piece is None or not piece.preview_sent:
            return
        if attempt is not None and piece.preview_sent != attempt:
            return
        self._cancel_piece_preview(piece, segment_id)

    def cancel_previews(self) -> None:
        for segment_id, piece in tuple(self._pieces.items()):
            if piece.preview_sent:
                self._cancel_piece_preview(piece, segment_id)

    def _cancel_piece_preview(self, piece: _Piece, segment_id: UUID) -> None:
        attempt = piece.preview_sent
        if not attempt:
            return
        piece.preview_sent = 0
        piece.preview_retired = max(piece.preview_retired, attempt)
        scope = self.scope
        if (
            scope is None
            or piece.scope is not scope
            or self.provider not in LOCAL_OFFLINE_PROVIDERS
            or not self.sender.sharing_segments()
        ):
            return
        self.sender.publish(
            piece.scope,
            SourceUnit(str(segment_id), "", None, None, 0.0, False, "cancel", attempt),
        )

    def discard_piece(self, unit_id: UUID) -> None:
        piece = self._pieces.pop(unit_id, None)
        if piece is not None:
            self._cancel_piece_preview(piece, unit_id)

    def segment_terminal(self, terminal: STTProviderTurnTerminal) -> None:
        identity = terminal.identity
        segment_id = identity.segment.segment_id
        piece = self._pieces.pop(segment_id, None)
        if identity.segment.activation_generation != self.generation:
            return
        publish = (
            piece is not None
            and piece.scope is self.scope
            and piece.end is not None
            and piece.seal is not None
            and terminal.outcome == "final"
            and terminal.text_authority == "authoritative"
            and bool(terminal.text.strip())
            and (identity.recognizer_id or self.provider) != "gemini_transcribe"
        )
        if piece is not None and piece.preview_sent and not publish:
            self._cancel_piece_preview(piece, segment_id)
        if self._epoch is None or identity.provider_epoch_id == self._epoch:
            if terminal.outcome in ("failed", "degraded", "expired"):
                self._failed = terminal.channel_availability != "continue"
            elif terminal.outcome in ("final", "empty"):
                self._failed = False
            self.sender.refresh()
        if not publish or piece is None or piece.end is None:
            return
        self.sender.publish(
            piece.scope,
            SourceUnit(
                str(segment_id),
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
