"""This repository's core with recorded sound and a caption recorder in place of the devices.

It is the core command replay.py uses by default. Another core takes part by accepting the
same arguments and honouring the same variables:

PURIPULY_STAND_IN_MICROPHONE  a WAV file heard once by whoever opens the microphone
PURIPULY_STAND_IN_LOOPBACK    a WAV file heard once by whoever listens to the speakers
PURIPULY_STAND_IN_SCENES      where stand_in_captions.py writes the scenes it is shown
PURIPULY_STAND_IN_PHOTO       the program that takes the place of the photo process, as JSON array,
                              see stand_in_photo.py; without it no photo process starts
PURIPULY_STAND_IN_VOICE_INPUT the same for the process that watches the hand for a voice command,
                              see stand_in_voice_input.py
PURIPULY_STAND_IN_GAME        the name of the process that counts as the game when its log is read

What happens to the devices meanwhile stands in PURIPULY_STAND_IN_MICROPHONE_SCRIPT and
PURIPULY_STAND_IN_LOOPBACK_SCRIPT, rules separated by semicolons:

    FROM-TO absent        the device is not there; FROM- without an end lasts forever
    FROM-TO silent        it is open and delivers nothing
    FROM-TO lost          this core only: its sound is lost on the way and missed
    FROM-TO refuse WAY    microphone only: it does not open; so does "stuck", which keeps the
                          opener waiting, and "zeros", which delivers silence. WAY is wasapi,
                          converted (by Windows) or mme; without it the rule holds for all three

Times are seconds since the device was first opened, or with @ since the core started. A device
that was gone goes on where its sound would be by now.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import wave
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from puripuly_heart.core import vrchat_scene_service  # noqa: E402
from puripuly_heart.core.audio import desktop_source, source  # noqa: E402
from puripuly_heart.core.audio.format import AudioFrameF32  # noqa: E402
from puripuly_heart.core.audio.source import PhysicalCaptureProgression  # noqa: E402
from puripuly_heart.core.overlay import process_runners  # noqa: E402
from puripuly_heart.core.photo import process as photo_process  # noqa: E402
from puripuly_heart.core.voice_input import process as voice_input_process  # noqa: E402
from puripuly_heart.runtime_layout import current_runtime_layout  # noqa: E402

BLOCK_SECONDS = 0.02
LEAD_SECONDS = 0.6
LOOK_AGAIN_SECONDS = 0.02
WAYS = ("wasapi", "converted", "mme")
STARTED = time.monotonic()
TARGET = vrchat_scene_service.ProcessCaptureTargetIntent


class Device:
    """A recording that takes the place of a device, and what befalls that device."""

    def __init__(self, path: str, script: str, known: tuple[str, ...]) -> None:
        self.name = Path(path).name if path else "silence"
        self.rate = 48_000
        speech = np.zeros(0, dtype=np.float32)
        if path:
            with wave.open(path) as recording:
                self.rate = recording.getframerate()
                pcm = np.frombuffer(recording.readframes(recording.getnframes()), dtype="<i2")
                speech = pcm.reshape(-1, recording.getnchannels()).mean(axis=1) / 32768.0
        lead = np.zeros(round(LEAD_SECONDS * self.rate), dtype=np.float32)
        self.sound = np.concatenate([lead, speech.astype(np.float32)])
        self.first_opened: float | None = None
        self.cut_off: float | None = None
        self._rules = []
        for rule in filter(None, map(str.strip, script.split(";"))):
            span, what, *way = rule.split()
            if what not in known or len(way) > 1 or not set(way) <= set(WAYS):
                raise ValueError(f"not a stand-in script: {script!r}")
            begin, _, end = span.partition("-")
            self._rules.append((begin, end or "inf", what, way[0] if way else None))

    def in_force(self, what: str, way: str | None, now: float) -> bool:
        return any(
            what == rule
            and only in (None, way)
            and self._reached(begin, now)
            and not self._reached(end, now)
            for begin, end, rule, only in self._rules
        )

    def _reached(self, moment: str, now: float) -> bool:
        origin = STARTED if moment.startswith("@") else self.first_opened
        return origin is not None and now - origin >= float(moment.removeprefix("@"))

    def open(self, way: str | None = None) -> None:
        now = time.monotonic()
        self.first_opened = self.first_opened or now
        while self.in_force("stuck", way, time.monotonic()):
            time.sleep(LOOK_AGAIN_SECONDS)
        for what in ("absent", "refuse"):
            if self.in_force(what, way, time.monotonic()):
                raise OSError(f"stand-in: {what}")


class RecordedSound:
    resolved_channels = 1
    resolved_device_index = 0
    used_default_fallback = False
    opened_channels = 1

    def __init__(self, device: Device, way: str | None = None, *, goes_on: bool = False) -> None:
        device.open(way)
        self.resolved_device_name = device.name
        self.actual_sample_rate_hz = device.rate
        self._device = device
        self._way = way
        now = time.monotonic()
        self._began = device.first_opened if goes_on else device.cut_off or now
        device.cut_off = None
        self._missed = max(0.0, now - self._began)
        self._closed = asyncio.Event()

    def opened_input_metadata(self) -> dict[str, object]:
        return {
            "device_index": 0,
            "name": self.resolved_device_name,
            "host_api": "recording",
            "sample_rate": self.actual_sample_rate_hz,
            "channels": 1,
        }

    async def frames(self) -> AsyncIterator[AudioFrameF32]:
        rate = self.actual_sample_rate_hz
        size = round(BLOCK_SECONDS * rate)
        progression = PhysicalCaptureProgression(sample_rate_hz=rate)
        block = int(self._missed / BLOCK_SECONDS)
        while not self._closed.is_set():
            due = self._began + block * BLOCK_SECONDS
            if self._device.in_force("absent", self._way, time.monotonic()):
                await self._closed.wait()
                return
            silent = self._device.in_force("silent", self._way, due)
            if not silent:
                capture = progression.observe_frame(sample_count=size, observed_at_monotonic_s=due)
            if not silent and not self._device.in_force("lost", self._way, due):
                samples = np.zeros(size, dtype=np.float32)
                if not self._device.in_force("zeros", self._way, due):
                    heard = self._device.sound[block * size : (block + 1) * size]
                    samples[: len(heard)] = heard
                progression.mark_admitted(capture)
                yield AudioFrameF32(samples=samples, sample_rate_hz=rate, capture=capture)
            block += 1
            ahead = self._began + block * BLOCK_SECONDS - time.monotonic()
            if ahead > 0:
                await asyncio.sleep(ahead)

    async def close(self) -> None:
        if self._device.in_force("absent", self._way, time.monotonic()):
            self._device.cut_off = self._began
        self._closed.set()


class StandInPhotoRunner:
    def __init__(self, executable_path: Path | None = None) -> None:
        self._command = json.loads(os.environ.get("PURIPULY_STAND_IN_PHOTO", "[]"))

    def prepare(self, _manifest: dict) -> Path:
        if not self._command:
            raise FileNotFoundError("stand-in: no photo process")
        return Path(self._command[0])

    async def spawn(self, executable: Path, manifest_path: Path, *, task_factory: Callable) -> Any:
        process = await asyncio.create_subprocess_exec(
            str(executable),
            *self._command[1:],
            "--config",
            str(manifest_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return photo_process._AsyncioOverlayProcess(process=process, task_factory=task_factory)


class StandInGame:
    @staticmethod
    def vrchat(executable: str) -> Any:
        return TARGET.vrchat(str(Path(executable).with_name("VRChat.exe")))


async def spawn_stand_in_voice_input(session: str, hand: str) -> asyncio.subprocess.Process:
    command = json.loads(os.environ.get("PURIPULY_STAND_IN_VOICE_INPUT", "[]"))
    if not command:
        raise FileNotFoundError("stand-in: no voice input process")
    actions = voice_input_process.launch_paths(current_runtime_layout())[1]
    return await asyncio.create_subprocess_exec(
        *command,
        "--session",
        session,
        "--hand",
        hand,
        "--actions",
        str(actions),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def stand_in() -> None:
    def device(name: str, *known: str) -> Device:
        script = os.environ.get(f"{name}_SCRIPT", "")
        return Device(os.environ.get(name, ""), script, ("absent", "silent", "lost", *known))

    microphone = device("PURIPULY_STAND_IN_MICROPHONE", "refuse", "stuck", "zeros")
    speakers = device("PURIPULY_STAND_IN_LOOPBACK")
    recorder = Path(__file__).with_name("stand_in_captions.py")
    asked_for = [""]

    def captions(_executable_path: Path, manifest_path: Path) -> tuple[str, ...]:
        return (sys.executable, str(recorder), "--config", str(manifest_path))

    def find_microphone(*, host_api: str = "", device: str = "") -> None:
        asked_for[0] = host_api

    def open_microphone(*, wasapi_auto_convert: bool = False, **_kwargs: object) -> RecordedSound:
        host_api, asked_for[0] = asked_for[0], ""
        direct = "wasapi" if host_api == "Windows WASAPI" else "mme"
        return RecordedSound(microphone, "converted" if wasapi_auto_convert else direct)

    source.SoundDeviceAudioSource = open_microphone
    source.resolve_sounddevice_input_device = find_microphone
    desktop_source.DesktopLoopbackAudioSource = lambda **_kwargs: RecordedSound(
        speakers, goes_on=True
    )
    process_runners.DesktopOverlayRunner.prepare = lambda _self, _manifest: Path(sys.executable)
    process_runners.DesktopOverlayRunner.build_command = staticmethod(captions)
    photo_process.PhotoProcessRunner = StandInPhotoRunner
    voice_input_process.spawn_worker = spawn_stand_in_voice_input
    if game := os.environ.get("PURIPULY_STAND_IN_GAME"):
        vrchat_scene_service._VRCHAT_EXECUTABLE_BASENAME = game.casefold()
        vrchat_scene_service.ProcessCaptureTargetIntent = StandInGame


if __name__ == "__main__":
    stand_in()
    from puripuly_heart.main import main

    raise SystemExit(main())
