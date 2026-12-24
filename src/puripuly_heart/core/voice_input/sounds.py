from __future__ import annotations

import ctypes
import io
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

_SND_ASYNC = 0x0001
_SND_NODEFAULT = 0x0002
_SND_MEMORY = 0x0004


def _play(sound: bytes) -> None:
    ctypes.WinDLL("winmm").PlaySoundW(sound, None, _SND_ASYNC | _SND_NODEFAULT | _SND_MEMORY)


class CommandSounds:
    def __init__(self, directory: Path, play: Callable[[bytes], None] = _play) -> None:
        self._directory = directory
        self._play = play
        self._loaded: dict[tuple[str, int], bytes] = {}

    def play(self, name: str, volume: int) -> None:
        if volume <= 0:
            return
        sound = self._loaded.get((name, volume))
        if sound is None:
            sound = self._loaded[name, volume] = self._load(name, volume)
        self._play(sound)

    def _load(self, name: str, volume: int) -> bytes:
        with wave.open(str(self._directory / f"{name}.wav"), "rb") as source:
            shape = source.getparams()
            samples = np.frombuffer(source.readframes(shape.nframes), "<i2")
        scaled = np.round(samples * (volume / 100)).astype("<i2")
        out = io.BytesIO()
        with wave.open(out, "wb") as target:
            target.setparams(shape)
            target.writeframes(scaled.tobytes())
        return out.getvalue()
