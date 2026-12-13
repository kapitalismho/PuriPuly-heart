from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

import numpy as np

from puripuly_heart.core.audio.format import AudioCaptureSpan


class PeerRecoveryAudio:
    def __init__(self) -> None:
        self.direct = False
        self.boundary = 0
        self._frames: deque[tuple[np.ndarray, AudioCaptureSpan]] = deque()
        self._samples = 0
        self._truncated = False
        self._cut: float | None = None
        self._room_floor: float | None = None
        self._original_end = False
        self.skip_leading_speech = False
        self.on_fallback: Callable[[], None] | None = None

    def discard_frames(self) -> None:
        self._frames.clear()
        self._samples = 0
        self._truncated = False
        self.skip_leading_speech = False

    def discard(self) -> None:
        self.discard_frames()
        self._cut = None
        self._room_floor = None
        self._original_end = False

    def room_cutoff(self, now: float) -> None:
        self.discard()
        self.boundary += 1
        self._room_floor = now
        self._cut = now

    def route(self, direct: bool) -> None:
        if self.direct == direct:
            return
        self.direct = direct
        if direct:
            self.discard_frames()
            self.boundary += 1
        elif self._frames and self.on_fallback is not None:
            self.on_fallback()

    def received(self, receipt_s: float, end_delay_s: float, *, estimated: bool) -> None:
        end = receipt_s - end_delay_s + 0.4
        floor = self._cut if estimated else self._room_floor
        self._cut = end if floor is None else max(floor, end)
        self._original_end = True

    @property
    def recovering(self) -> bool:
        return bool(self._frames) or self._cut is not None

    def retain(self, pcm: np.ndarray, span: AudioCaptureSpan) -> None:
        self._frames.append((pcm, span))
        self._samples += pcm.size
        assert span.normalized_sample_rate_hz is not None
        limit = 7 * span.normalized_sample_rate_hz
        while self._samples > limit:
            first, mapping = self._frames.popleft()
            self._samples -= first.size
            self._truncated = True
            keep = limit - self._samples
            if keep > 0:
                assert mapping.normalized_end_sample is not None
                end = mapping.normalized_end_sample
                suffix = first[-keep:].copy() if first.size > limit else first[-keep:]
                self._frames.appendleft((suffix, mapping.slice_normalized(end - keep, end)))
                self._samples += keep

    def pop(self) -> tuple[np.ndarray, AudioCaptureSpan] | None:
        while self._frames:
            pcm, span = self._frames.popleft()
            self._samples -= pcm.size
            if (self._truncated and self._cut is None) or (
                self._original_end
                and self._cut is not None
                and self._cut < span.source_start_monotonic_s
            ):
                self.skip_leading_speech = True
            self._truncated = False
            selected = self.after_cut(pcm, span)
            if selected is not None:
                return selected
        return None

    def after_cut(
        self, pcm: np.ndarray, span: AudioCaptureSpan
    ) -> tuple[np.ndarray, AudioCaptureSpan] | None:
        cut = self._cut
        if cut is None:
            return pcm, span
        start, end = span.source_start_monotonic_s, span.source_end_monotonic_s
        if end <= cut:
            return None
        self._cut = None
        self._original_end = False
        if cut <= start:
            return pcm, span
        trim = math.ceil(pcm.size * (cut - start) / (end - start))
        if trim >= pcm.size:
            return None
        assert span.normalized_start_sample is not None and span.normalized_end_sample is not None
        return pcm[trim:], span.slice_normalized(
            span.normalized_start_sample + trim, span.normalized_end_sample
        )
