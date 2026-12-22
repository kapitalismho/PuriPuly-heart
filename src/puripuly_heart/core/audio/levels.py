from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class SpeechEngine(Protocol):
    def speech_probability(self, samples: np.ndarray, *, sample_rate_hz: int) -> float: ...

    def reset(self) -> None: ...


@dataclass(frozen=True, slots=True)
class AudioLevel:
    level: float
    probability: float


class AudioLevelTap:
    """Lets a running capture's speech detector report its level while someone watches."""

    __slots__ = ("observer",)

    def __init__(self) -> None:
        self.observer: Callable[[AudioLevel], None] | None = None

    def meter(self, engine: SpeechEngine) -> SpeechEngine:
        return _MeteredEngine(engine, self)


class _MeteredEngine:
    __slots__ = ("_engine", "_tap")

    def __init__(self, engine: SpeechEngine, tap: AudioLevelTap) -> None:
        self._engine = engine
        self._tap = tap

    def speech_probability(self, samples: np.ndarray, *, sample_rate_hz: int) -> float:
        probability = self._engine.speech_probability(samples, sample_rate_hz=sample_rate_hz)
        observer = self._tap.observer
        if observer is not None:
            observer(AudioLevel(min(1.0, float(np.max(np.abs(samples)))), float(probability)))
        return probability

    def reset(self) -> None:
        self._engine.reset()


__all__ = ["AudioLevel", "AudioLevelTap"]
