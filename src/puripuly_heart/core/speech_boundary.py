from __future__ import annotations

from typing import Literal, TypeAlias

SpeechBoundaryReason: TypeAlias = Literal[
    "silence",
    "decay",
    "soft_pause",
    "max_duration",
    "source_eof",
    "source_discontinuity",
    "delivery_pause",
    "delivery_deadline",
]


def boundary_wait_ms(
    reason: SpeechBoundaryReason | None,
    *,
    observed_tail_ms: int,
) -> int | None:
    return observed_tail_ms if reason is not None else None
