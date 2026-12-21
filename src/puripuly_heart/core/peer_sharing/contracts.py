from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, slots=True, repr=False)
class RoomObservation:
    instance: str
    members: frozenset[str]
    own_id: str | None
    eligible: bool
    names: Mapping[str, str] = field(default_factory=dict, compare=False)


@dataclass(frozen=True, slots=True, repr=False)
class SourceUnit:
    unit_id: str
    text: str
    gap_s: float | None
    seal: Literal["silence", "decay"] | None
    end_delay_s: float
    estimated: bool
    stage: Literal["preview", "cancel", "final"] = "final"
    attempt: int = 0


@dataclass(frozen=True, slots=True, repr=False)
class ReceivedOriginal:
    session: str
    sender: str
    run: str
    generation: int
    unit: SourceUnit
