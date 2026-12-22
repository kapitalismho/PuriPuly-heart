from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

import numpy as np

from puripuly_heart.core.audio.ownership import SegmentContinuation

LOCAL_CONTINUATION_AUDIO_LIMIT_S = 12.0


@dataclass(frozen=True, slots=True)
class LocalJoinedAudio:
    segment_ids: tuple[UUID, ...]
    audio: np.ndarray | bytes = field(repr=False)
    own_audio: np.ndarray | bytes = field(repr=False)
    is_current: Callable[[], bool] = field(repr=False)

    def accepts(self, text: str) -> bool:
        return any(char.isalnum() for char in text) and self.is_current()


@dataclass(slots=True)
class LocalContinuationAudio:
    sample_rate_hz: int
    _segments: list[tuple[UUID, np.ndarray | bytes]] = field(
        init=False, default_factory=list, repr=False
    )

    def seal(
        self,
        segment_id: UUID,
        audio: np.ndarray | bytes,
        continuation: SegmentContinuation | None,
    ) -> LocalJoinedAudio | None:
        earlier_ids = continuation.segment_ids if continuation is not None else ()
        retained_ids = [retained_id for retained_id, _ in self._segments]
        earlier = (
            self._segments[retained_ids.index(earlier_ids[0]) :]
            if earlier_ids and set(earlier_ids) <= set(retained_ids)
            else []
        )
        segments = [*earlier, (segment_id, audio)]
        self._segments = []
        if continuation is None or not self._within_limit(segments):
            return None
        self._segments = segments
        if not earlier:
            return None
        blocks = [block for _, block in segments]
        return LocalJoinedAudio(
            segment_ids=tuple(earlier_id for earlier_id, _ in earlier),
            audio=b"".join(blocks) if isinstance(audio, bytes) else np.concatenate(blocks),
            own_audio=audio,
            is_current=continuation.is_current,
        )

    def clear(self) -> None:
        self._segments = []

    def _within_limit(self, segments: list[tuple[UUID, np.ndarray | bytes]]) -> bool:
        samples = sum(
            len(block) // 2 if isinstance(block, bytes) else block.size for _, block in segments
        )
        return samples <= self.sample_rate_hz * LOCAL_CONTINUATION_AUDIO_LIMIT_S


__all__ = ["LOCAL_CONTINUATION_AUDIO_LIMIT_S", "LocalContinuationAudio", "LocalJoinedAudio"]
