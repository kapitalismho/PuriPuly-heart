from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial

from puripuly_heart.app.ports.audio_test import AudioTestChannel
from puripuly_heart.app.services.audio_test import AudioTestChannelPlan
from puripuly_heart.core.audio.audio_test_vad import AudioTestVadSettings
from puripuly_heart.core.audio.levels import AudioLevel, AudioLevelTap
from puripuly_heart.core.diagnostics import safe_exception_fields

logger = logging.getLogger(__name__)

RETRY_INTERVAL = 2.0
CAPTURE_START_LIMIT = 2.0


@dataclass(frozen=True, slots=True)
class LevelReading:
    channel: AudioTestChannel
    level: float = 0.0
    probability: float = 0.0
    threshold: float = 0.0
    speech: bool = False
    failure: str | None = None
    fallback: bool = False


@dataclass(slots=True)
class AudioLevelMeters:
    taps: Mapping[str, AudioLevelTap]
    plan: Callable[[AudioTestChannel], AudioTestChannelPlan]
    vad_settings: Callable[[AudioTestChannel], AudioTestVadSettings]
    capturing: Callable[[AudioTestChannel], bool]
    signature: Callable[[], object]
    _watched: Mapping[str, Callable[[LevelReading], None]] = field(default_factory=dict)
    _tasks: dict[str, tuple[object, asyncio.Task[None]]] = field(default_factory=dict)
    _devices: dict[str, asyncio.Lock] = field(init=False)
    _yielded_until: dict[str, float] = field(default_factory=dict)
    _closed: bool = False

    def __post_init__(self) -> None:
        self._devices = {channel: asyncio.Lock() for channel in self.taps}
        for channel, tap in self.taps.items():
            tap.guard = partial(self._yield_device, channel)

    def watch(self, watched: Mapping[str, Callable[[LevelReading], None]]) -> None:
        if not self._closed:
            self._watched = dict(watched)
            self.refresh()

    def refresh(self) -> None:
        for channel, tap in self.taps.items():
            watching = channel in self._watched
            capturing = watching and self.capturing(channel)
            tap.observer = self._tap_reader(channel) if capturing else None
            if capturing:
                self._yielded_until.pop(channel, None)
            now = asyncio.get_running_loop().time()
            measuring = (
                watching and not capturing and now >= self._yielded_until.get(channel, -math.inf)
            )
            running = self._tasks.get(channel)
            signature = self.signature()
            if running is not None and (
                not measuring or running[0] != signature or running[1].done()
            ):
                self._stop(channel)
                running = None
            if measuring and running is None:
                self._tasks[channel] = (
                    signature,
                    asyncio.get_running_loop().create_task(
                        self._measure(channel), name=f"audio-level:{channel}"
                    ),
                )

    def _stop(self, channel: str) -> asyncio.Task[None] | None:
        running = self._tasks.pop(channel, None)
        if running is None:
            return None
        running[1].cancel()
        return running[1]

    @asynccontextmanager
    async def _yield_device(self, channel: str) -> AsyncIterator[None]:
        self._yielded_until[channel] = math.inf
        until = -math.inf
        try:
            self._stop(channel)
            async with self._devices[channel]:
                yield
            until = asyncio.get_running_loop().time() + CAPTURE_START_LIMIT
        finally:
            self._yielded_until[channel] = until

    async def close(self) -> None:
        self._closed = True
        self._watched = {}
        for tap in self.taps.values():
            tap.observer = None
        stopped = [task for channel in tuple(self._tasks) if (task := self._stop(channel))]
        await asyncio.gather(*stopped, return_exceptions=True)

    def _publish(self, reading: LevelReading) -> None:
        sink = self._watched.get(reading.channel)
        if sink is not None:
            sink(reading)

    def _tap_reader(self, channel: AudioTestChannel) -> Callable[[AudioLevel], None]:
        def read(sample: AudioLevel) -> None:
            threshold = self.vad_settings(channel).speech_threshold
            self._publish(
                LevelReading(
                    channel,
                    sample.level,
                    sample.probability,
                    threshold,
                    sample.probability >= threshold,
                )
            )

        return read

    async def _measure(self, channel: AudioTestChannel) -> None:
        reported = None
        while True:
            failure = "no_audio_frames"
            try:
                async with self._devices[channel]:
                    await self._measure_once(channel)
            except Exception as exc:
                failure = getattr(exc, "reason", None) or f"{channel}_source_open_failed"
                if failure != reported:
                    reported = failure
                    logger.info(
                        "[Capture] level_measurement channel=%s exception_class=%s",
                        channel,
                        safe_exception_fields(exc)["exception_class"],
                    )
                if asyncio.current_task().cancelling():
                    raise asyncio.CancelledError from exc
            self._publish(
                LevelReading(
                    channel,
                    threshold=self.vad_settings(channel).speech_threshold,
                    failure=failure,
                )
            )
            await asyncio.sleep(RETRY_INTERVAL)

    async def _measure_once(self, channel: AudioTestChannel) -> None:
        plan = self.plan(channel)
        settings = self.vad_settings(channel)
        probe = await asyncio.to_thread(plan.probe_factory, settings)
        acquired: list[object] = []
        try:
            opened = await plan.opener.open(on_acquired=acquired.append)
            fallback = bool(opened.device.get("default_fallback"))
            self._publish(
                LevelReading(channel, threshold=settings.speech_threshold, fallback=fallback)
            )
            async for frame in opened.source.frames():
                current = self.vad_settings(channel)
                if current != settings:
                    settings = current
                    probe.reconfigure(settings)
                for sample in probe.process(frame):
                    self._publish(
                        LevelReading(
                            channel,
                            sample.level,
                            sample.probability,
                            sample.threshold,
                            sample.probability >= sample.threshold,
                            fallback=fallback,
                        )
                    )
        finally:
            for source in acquired:
                await source.close()


__all__ = ["AudioLevelMeters", "LevelReading"]
