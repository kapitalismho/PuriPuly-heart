"""Write how the Python core resamples microphone sound to protocol/values/microphone.

python scripts/protocol/export_microphone.py            write every file
python scripts/protocol/export_microphone.py --check    compare with the files already there

{rate}-{channels}.wav   half a second of the test sound below, recorded at that rate with that many
                        channels in blocks of 10 ms, as recognition receives it: 16 kHz, one channel

The test sound is a sweep from 100 Hz to 7 kHz at 0.4 and, in the second channel, a 440 Hz tone at 0.2.
At rates above 24 kHz the first channel also has a 9.5 kHz tone at 0.1, which 16 kHz cannot carry.
"""

from __future__ import annotations

import argparse
import io
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/microphone"
sys.path.insert(0, str(ROOT / "src"))

SECONDS = 0.5
FORMATS = (
    (8_000, 1),
    (16_000, 2),
    (22_050, 1),
    (32_000, 1),
    (44_100, 1),
    (44_100, 2),
    (48_000, 1),
    (48_000, 2),
    (96_000, 2),
    (192_000, 1),
)


def test_sound(rate: int, channels: int) -> np.ndarray:
    at = np.arange(round(rate * SECONDS)) / rate
    highest = min(7_000.0, rate * 0.4)
    sweep = 0.4 * np.sin(2 * np.pi * (100.0 * at + (highest - 100.0) * at * at / (2 * SECONDS)))
    if rate > 24_000:
        sweep = sweep + 0.1 * np.sin(2 * np.pi * 9_500.0 * at)
    sound = [sweep, 0.2 * np.sin(2 * np.pi * 440.0 * at)][:channels]
    return np.stack(sound, axis=1).astype(np.float32)


def resampled(rate: int, channels: int) -> bytes:
    from puripuly_heart.core.audio.streaming_resampler import MonoFirstStreamingResampler

    resampler = MonoFirstStreamingResampler(input_sample_rate_hz=rate, input_channels=channels)
    sound = test_sound(rate, channels)
    block = rate // 100
    pieces = [
        resampler.resample_chunk(sound[start : start + block])
        for start in range(0, len(sound), block)
    ]
    heard = np.concatenate([*pieces, resampler.flush()])
    file = io.BytesIO()
    with wave.open(file, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(16_000)
        recording.writeframes(np.round(heard * 32_767.0).astype("<i2").tobytes())
    return file.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    VALUES.mkdir(parents=True, exist_ok=True)
    for rate, channels in FORMATS:
        path = VALUES / f"{rate}-{channels}.wav"
        content = resampled(rate, channels)
        if check:
            if not path.is_file() or path.read_bytes() != content:
                different.append(path.name)
        else:
            path.write_bytes(content)
    if different:
        print("different:", ", ".join(different))
    return 1 if different else 0


if __name__ == "__main__":
    raise SystemExit(main())
