"""This repository's core with recorded sound and a caption recorder in place of the devices.

It is the core command replay.py uses by default. Another core takes part by accepting the
same arguments and honouring the same variables:

PURIPULY_STAND_IN_MICROPHONE  a WAV file heard once by whoever opens the microphone
PURIPULY_STAND_IN_LOOPBACK    a WAV file heard once by whoever listens to the speakers
PURIPULY_STAND_IN_SCENES      where stand_in_captions.py writes the scenes it is shown
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import wave
from collections.abc import AsyncIterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from puripuly_heart.core.audio import desktop_source, source  # noqa: E402
from puripuly_heart.core.audio.format import AudioFrameF32  # noqa: E402
from puripuly_heart.core.audio.source import PhysicalCaptureProgression  # noqa: E402
from puripuly_heart.core.overlay import process_runners  # noqa: E402

BLOCK_SECONDS = 0.02
LEAD_SECONDS = 0.6


class RecordedSound:
    resolved_channels = 1
    resolved_device_index = 0
    used_default_fallback = False

    def __init__(self, path: str) -> None:
        self.resolved_device_name = Path(path).name if path else "silence"
        self.actual_sample_rate_hz = 48_000
        speech = np.zeros(0, dtype=np.float32)
        if path:
            with wave.open(path) as recording:
                self.actual_sample_rate_hz = recording.getframerate()
                pcm = np.frombuffer(recording.readframes(recording.getnframes()), dtype="<i2")
                speech = pcm.reshape(-1, recording.getnchannels()).mean(axis=1) / 32768.0
        lead = np.zeros(round(LEAD_SECONDS * self.actual_sample_rate_hz), dtype=np.float32)
        self._sound = np.concatenate([lead, speech.astype(np.float32)])
        self._closed = asyncio.Event()

    @property
    def opened_channels(self) -> int:
        return 1

    def opened_input_metadata(self) -> dict[str, object]:
        return {
            "device_index": 0,
            "name": self.resolved_device_name,
            "host_api": "recording",
            "sample_rate": self.actual_sample_rate_hz,
            "channels": 1,
        }

    async def frames(self) -> AsyncIterator[AudioFrameF32]:
        size = round(BLOCK_SECONDS * self.actual_sample_rate_hz)
        progression = PhysicalCaptureProgression(sample_rate_hz=self.actual_sample_rate_hz)
        started = time.monotonic()
        position = 0
        while not self._closed.is_set():
            block = self._sound[position : position + size]
            position += size
            capture = progression.observe_frame(
                sample_count=size,
                observed_at_monotonic_s=started + (position - size) / self.actual_sample_rate_hz,
            )
            progression.mark_admitted(capture)
            yield AudioFrameF32(
                samples=np.pad(block, (0, size - len(block))),
                sample_rate_hz=self.actual_sample_rate_hz,
                capture=capture,
            )
            ahead = position / self.actual_sample_rate_hz - (time.monotonic() - started)
            if ahead > 0:
                await asyncio.sleep(ahead)

    async def close(self) -> None:
        self._closed.set()


def stand_in() -> None:
    microphone = os.environ.get("PURIPULY_STAND_IN_MICROPHONE", "")
    loopback = os.environ.get("PURIPULY_STAND_IN_LOOPBACK", "")
    recorder = Path(__file__).with_name("stand_in_captions.py")

    def captions(_executable_path: Path, manifest_path: Path) -> tuple[str, ...]:
        return (sys.executable, str(recorder), "--config", str(manifest_path))

    source.SoundDeviceAudioSource = lambda **_kwargs: RecordedSound(microphone)
    source.resolve_sounddevice_input_device = lambda **_kwargs: None
    desktop_source.DesktopLoopbackAudioSource = lambda **_kwargs: RecordedSound(loopback)
    process_runners.DesktopOverlayRunner.prepare = lambda _self, _manifest: Path(sys.executable)
    process_runners.DesktopOverlayRunner.build_command = staticmethod(captions)


if __name__ == "__main__":
    stand_in()
    from puripuly_heart.main import main

    raise SystemExit(main())
