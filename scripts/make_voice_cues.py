from __future__ import annotations

import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "src/puripuly_heart/data/voice_input/sounds"
RATE = 48000
LOUDNESS_DBA = -26.0
G5, C6, E6 = 783.99, 1046.5, 1318.51

Note = tuple[float, float, float, float]
Voice = Callable[[float, int], np.ndarray]


def a_weight(x: np.ndarray) -> np.ndarray:
    f2 = np.fft.rfftfreq(len(x), 1 / RATE) ** 2
    gain = (12194**2 * f2 * f2) / (
        (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194**2)
    )
    return np.fft.irfft(np.fft.rfft(x) * gain * 1.2589, len(x))


def loudest(x: np.ndarray) -> float:
    window = RATE // 10
    y = np.pad(a_weight(x), (window, window)) ** 2
    mean = np.convolve(y, np.ones(window) / window, "valid")
    return 10 * np.log10(mean.max() + 1e-12)


def mallet(hz: float, n: int) -> np.ndarray:
    t = np.arange(n) / RATE
    body = np.sin(2 * np.pi * hz * t)
    second = 0.16 * np.sin(2 * np.pi * hz * 3.93 * t) * np.exp(-t / 0.022)
    top = 0.05 * np.sin(2 * np.pi * hz * 9.1 * t) * np.exp(-t / 0.006)
    knock = 0.10 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.012)
    return (body + second + top + knock) * np.minimum(1, t / 0.003)


def sag(hz: float, n: int) -> np.ndarray:
    t = np.arange(n) / RATE
    drop = hz * 2 ** (-5 / 12 * np.clip(t / 0.26, 0, 1) ** 1.3)
    phase = 2 * np.pi * np.cumsum(drop) / RATE
    return (np.sin(phase) + 0.25 * np.sin(2 * phase)) * np.minimum(1, t / 0.004)


def tidy(x: np.ndarray) -> np.ndarray:
    n = len(x)
    f = np.fft.rfftfreq(2 * n, 1 / RATE)
    gain = 1 / np.sqrt(1 + (130 / np.maximum(f, 1)) ** 4) / np.sqrt(1 + (f / 5500) ** 4)
    return np.fft.irfft(np.fft.rfft(x, 2 * n) * gain, 2 * n)[:n]


def render(notes: list[Note], voice: Voice) -> np.ndarray:
    total = int(RATE * (max(start + decay for start, _, _, decay in notes) + 10) / 1000)
    out = np.zeros(total)
    for start_ms, hz, level, decay_ms in notes:
        at = int(RATE * start_ms / 1000)
        n = min(total - at, int(RATE * decay_ms / 1000))
        t = np.arange(n) / RATE
        decay = 10 ** (-3 * t / (decay_ms / 1000))
        fade = np.minimum(1, (n - np.arange(n)) / (RATE * 0.012))
        note = voice(hz, n) * decay * fade
        out[at : at + n] += note * level / 10 ** (loudest(np.pad(note, (0, RATE // 5))) / 20)
    out = tidy(out)
    out[-int(RATE * 0.008) :] *= np.linspace(1, 0, int(RATE * 0.008))
    return out * 10 ** ((LOUDNESS_DBA - loudest(out)) / 20)


CUES: dict[str, tuple[list[Note], Voice]] = {
    "ready": ([(0, C6, 1.0, 160)], mallet),
    "applied": ([(0, C6, 0.9, 140), (105, E6, 1.0, 250)], mallet),
    "turned_off": ([(0, E6, 0.9, 140), (105, C6, 1.0, 250)], mallet),
    "check": ([(0, G5, 0.85, 120), (130, G5, 1.0, 420)], sag),
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, (notes, voice) in CUES.items():
        with wave.open(str(OUTPUT / f"{name}.wav"), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(np.round(render(notes, voice) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()
