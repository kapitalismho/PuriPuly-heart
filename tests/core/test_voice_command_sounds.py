from __future__ import annotations

import io
import wave
from typing import get_args

import numpy as np

from puripuly_heart.app.services.voice_feedback import Cue
from puripuly_heart.core.voice_input.sounds import CommandSounds
from puripuly_heart.runtime_layout import current_runtime_layout

SOUNDS = current_runtime_layout().package_resource("data", "voice_input", "sounds")


def _samples(sound: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(sound), "rb") as source:
        assert source.getnchannels() == 1
        return np.frombuffer(source.readframes(source.getnframes()), "<i2").astype(float)


def test_every_cue_has_its_own_short_sound_that_follows_the_volume() -> None:
    played: list[bytes] = []
    sounds = CommandSounds(SOUNDS, played.append)
    full = {}
    for cue in get_args(Cue):
        sounds.play(cue, 100)
        full[cue] = _samples(played[-1])
        assert 0 < len(full[cue]) / 48000 < 0.6
        sounds.play(cue, 30)
        assert np.allclose(_samples(played[-1]), full[cue] * 0.3, atol=1)
    assert len({samples.tobytes() for samples in full.values()}) == len(full)

    count = len(played)
    sounds.play("ready", 0)
    assert len(played) == count
