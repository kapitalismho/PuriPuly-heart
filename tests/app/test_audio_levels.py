from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from puripuly_heart.app.services import audio_levels
from puripuly_heart.app.services.audio_levels import AudioLevelMeters
from puripuly_heart.app.wiring import wiring_capture_runtime
from puripuly_heart.core.audio.levels import AudioLevelTap
from puripuly_heart.core.audio.native_audio import native_audio_lock


class ExclusiveDevice:
    def __init__(self):
        self.holder = None
        self.refused = 0
        self.close_fails = False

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
        if self.device.close_fails:
            raise OSError("capture did not end cleanly")


class Opener:
    def __init__(self, device):
        self.device = device

    async def open(self, *, on_acquired):
        await self.device.acquire("meter")
        source = Source(self.device)
        on_acquired(source)
        return SimpleNamespace(source=source, device={})


def level_meters(device, tap, talking=lambda: False):
    settings = SimpleNamespace(speech_threshold=0.5)
    sample = SimpleNamespace(level=0.2, probability=0.1, threshold=0.5)
    probe = SimpleNamespace(process=lambda _frame: [sample])
    return AudioLevelMeters(
        taps={"self": tap},
        plan=lambda _channel: SimpleNamespace(
            probe_factory=lambda _settings: probe, opener=Opener(device)
        ),
        vad_settings=lambda _channel: settings,
        capturing=lambda _channel: talking(),
        signature=lambda: "same",
    )


@pytest.mark.asyncio
async def test_meter_gives_the_microphone_to_talk_and_takes_it_back():
    device = ExclusiveDevice()
    tap = AudioLevelTap()
    talking = False
    meters = level_meters(device, tap, lambda: talking)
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


@pytest.mark.asyncio
async def test_meter_whose_device_fails_to_close_does_not_come_back_for_it(monkeypatch):
    monkeypatch.setattr(audio_levels, "RETRY_INTERVAL", 0.01)
    device = ExclusiveDevice()
    device.close_fails = True
    tap = AudioLevelTap()
    meters = level_meters(device, tap)
    measured = asyncio.Event()

    meters.watch({"self": lambda reading: measured.set() if reading.failure is None else None})
    try:
        await asyncio.wait_for(measured.wait(), 5)
        async with tap.opening_device():
            await device.acquire("talk")
        await asyncio.sleep(0.1)
        assert (device.holder, device.refused) == ("talk", 0)
    finally:
        await meters.close()


@pytest.mark.asyncio
async def test_listen_opened_while_audio_library_is_busy_holds_nothing_up(monkeypatch):
    closed = []

    async def close():
        closed.append(True)

    def open_source(_config, _target):
        with native_audio_lock:
            return SimpleNamespace(close=close)

    monkeypatch.setattr(
        wiring_capture_runtime, "create_peer_capture_source_adapter", lambda **_options: open_source
    )
    monkeypatch.setattr(
        wiring_capture_runtime,
        "compose_peer_capture_session_owner",
        lambda **parts: parts["source_factory"],
    )

    def ignore(*_args):
        return None

    open_peer = wiring_capture_runtime.CaptureOwnerFactory(
        canonical_provider=ignore,
        self_admission=None,
        admit_peer_local=ignore,
        clock=None,
        log_basic=ignore,
        log_diagnostic=ignore,
        source_wrapper=ignore,
        self_state_sink=ignore,
        self_diagnostic_sink=ignore,
        peer_state_sink=ignore,
        peer_diagnostic_sink=ignore,
        local_asr_diagnostic_sink=ignore,
    ).compose_peer(None, None, None)

    release = threading.Event()
    held = threading.Event()

    def hold():
        with native_audio_lock:
            held.set()
            release.wait(5)

    microphone = asyncio.create_task(asyncio.to_thread(hold))
    await asyncio.to_thread(held.wait, 5)
    opening = asyncio.create_task(open_peer(None, None))
    await asyncio.sleep(0.05)
    assert not opening.done()
    opening.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await opening
    assert closed == [True]
    await microphone
