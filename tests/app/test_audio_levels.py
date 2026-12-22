from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from puripuly_heart.app.services.audio_levels import AudioLevelMeters
from puripuly_heart.core.audio.levels import AudioLevelTap


class ExclusiveDevice:
    def __init__(self):
        self.holder = None
        self.refused = 0

    async def acquire(self, holder):
        await asyncio.sleep(0.01)
        if self.holder is not None:
            self.refused += 1
            raise RuntimeError("device in use")
        self.holder = holder

    async def release(self):
        await asyncio.sleep(0.01)
        self.holder = None


class Source:
    def __init__(self, device):
        self.device = device

    async def frames(self):
        while True:
            await asyncio.sleep(0.005)
            yield object()

    async def close(self):
        await self.device.release()


class Opener:
    def __init__(self, device):
        self.device = device

    async def open(self, *, on_acquired):
        await self.device.acquire("meter")
        source = Source(self.device)
        on_acquired(source)
        return SimpleNamespace(source=source)


@pytest.mark.asyncio
async def test_meter_gives_the_microphone_to_talk_and_takes_it_back():
    device = ExclusiveDevice()
    tap = AudioLevelTap()
    talking = False
    settings = SimpleNamespace(speech_threshold=0.5)
    sample = SimpleNamespace(level=0.2, probability=0.1, threshold=0.5)
    probe = SimpleNamespace(process=lambda _frame: [sample])
    meters = AudioLevelMeters(
        taps={"self": tap},
        plan=lambda _channel: SimpleNamespace(
            probe_factory=lambda _settings: probe, opener=Opener(device)
        ),
        vad_settings=lambda _channel: settings,
        capturing=lambda _channel: talking,
        signature=lambda: "same",
    )
    readings = []

    async def keep_refreshing():
        while True:
            meters.refresh()
            await asyncio.sleep(0)

    async def measured():
        readings.clear()
        async with asyncio.timeout(5):
            while not readings:
                await asyncio.sleep(0.005)
        return readings[-1]

    meters.watch({"self": readings.append})
    refreshing = asyncio.create_task(keep_refreshing())
    try:
        assert (await measured()).failure is None
        async with tap.opening_device():
            await device.acquire("talk")
        await asyncio.sleep(0.05)
        assert device.holder == "talk"
        talking = True
        await asyncio.sleep(0.02)
        await device.release()
        talking = False
        assert (await measured()).failure is None
        assert device.refused == 0

        meters.watch({})
        await asyncio.sleep(0.05)
        assert device.holder is None
    finally:
        refreshing.cancel()
        await meters.close()
