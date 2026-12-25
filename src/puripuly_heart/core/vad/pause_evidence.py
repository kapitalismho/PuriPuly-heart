from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLEAR_SPEECH_PROBABILITY = 0.5
MIN_CLEAR_SPEECH_BLOCKS = 4
SPEECH_HINT_PROBABILITY = 0.07
MIN_SPEECH_ABOVE_PAUSE_DB = 15.0
_MIN_POWER = 1e-12


@dataclass(slots=True)
class PauseEvidence:
    _clear_speech_blocks: int = 0
    _speech_powers: list[float] = field(default_factory=list)
    _pause_powers: list[float] = field(default_factory=list)
    _speech_hint: bool = False

    def observe(self, block: np.ndarray, *, probability: float, speech_observed: bool) -> None:
        power = float(np.dot(block, block)) / block.size
        if speech_observed:
            self._speech_powers.append(power)
            self._pause_powers.clear()
        else:
            self._pause_powers.append(power)
        self._clear_speech_blocks += probability >= CLEAR_SPEECH_PROBABILITY
        self._speech_hint = self._speech_hint or probability >= SPEECH_HINT_PROBABILITY

    def begin_early_recognition(self) -> None:
        self._speech_hint = False

    def only_silence_followed(self) -> bool:
        if (
            self._speech_hint
            or self._clear_speech_blocks < MIN_CLEAR_SPEECH_BLOCKS
            or not self._pause_powers
        ):
            return False
        speech = float(np.percentile(self._speech_powers, 75))
        pause = float(np.median(self._pause_powers))
        ratio = max(speech, _MIN_POWER) / max(pause, _MIN_POWER)
        return ratio >= 10 ** (MIN_SPEECH_ABOVE_PAUSE_DB / 10)


__all__ = ["PauseEvidence"]
