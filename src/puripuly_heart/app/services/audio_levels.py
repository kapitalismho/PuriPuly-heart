from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from puripuly_heart.app.ports.audio_test import AudioTestChannel
from puripuly_heart.app.services.audio_test import AudioTestChannelPlan
from puripuly_heart.core.audio.audio_test_vad import AudioTestVadSettings
from puripuly_heart.core.audio.levels import AudioLevel, AudioLevelTap

logger = logging.getLogger(__name__)

RETRY_INTERVAL = 2.0


@dataclass(frozen=True, slots=True)
class LevelReading:
    channel: AudioTestChannel
    level: float = 0.0
    probability: float = 0.0
    threshold: float = 0.0
    speech: bool = False
    failure: str | None = None


@dataclass(slots=True)
class AudioLevelMeters:
    """Measures a channel only while it is watched, borrowing its running capture when it has one."""

    taps: Mapping[str, AudioLevelTap]
    plan: Callable[[AudioTestChannel], AudioTestChannelPlan]
    vad_settings: Callable[[AudioTestChannel], AudioTestVadSettings]
    capturing: Callable[[AudioTestChannel], bool]
    signature: Callable[[], object]
    _watched: Mapping[str, Callable[[LevelReading], None]] = field(default_factory=dict)
    _tasks: dict[str, tuple[object, asyncio.Task[None]]] = field(default_factory=dict)
    _closed: bool = False

    def watch(self, watched: Mapping[str, Callable[[LevelReading], None]]) -> None:
        if not self._closed:
            self._watched = dict(watched)
            self.refresh()

    def refresh(self) -> None:
        for channel, tap in self.taps.items():
            watching = channel in self._watched
            capturing = watching and self.capturing(channel)
            tap.observer = self._tap_reader(channel) if capturing else None
            running = self._tasks.get(channel)
            signature = self.signature()
            if running is not None and (
                not watching or capturing or running[0] != signature or running[1].done()
            ):
                running[1].cancel()
                self._tasks.pop(channel)
                running = None
            if watching and not capturing and running is None:
                self._tasks[channel] = (
                    signature,
                    asyncio.get_running_loop().create_task(
                        self._measure(channel), name=f"audio-level:{channel}"
                    ),
                )

    async def release(self, channel: AudioTestChannel) -> None:
        running = self._tasks.pop(channel, None)
        if running is not None:
            running[1].cancel()
            await asyncio.gather(running[1], return_exceptions=True)

    async def close(self) -> None:
        self._closed = True
        self._watched = {}
        for tap in self.taps.values():
            tap.observer = None
        for channel in tuple(self._tasks):
            await self.release(channel)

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
        while True:
            failure = "no_audio_frames"
            try:
                await self._measure_once(channel)
            except Exception as exc:
                failure = getattr(exc, "reason", None) or f"{channel}_source_open_failed"
                logger.info(
                    "[Capture] level_measurement channel=%s exception_class=%s",
                    channel,
                    type(exc).__name__,
                )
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
                        )
                    )
        finally:
            for source in acquired:
                await source.close()


__all__ = ["AudioLevelMeters", "LevelReading"]
