from __future__ import annotations

import asyncio
import ctypes
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from puripuly_heart.core.audio.native_audio import (
    close_loopback_manager,
    import_sounddevice,
    open_loopback_manager,
)
from puripuly_heart.core.audio.source import SoundDeviceAudioSource


@pytest.mark.asyncio
async def test_native_audio_calls_from_different_threads_never_overlap(monkeypatch):
    inside = threading.Lock()
    overlaps = []

    def exclusive(*_args, **_kwargs):
        if not inside.acquire(blocking=False):
            overlaps.append(threading.get_ident())
            return
        time.sleep(0.003)
        inside.release()

    class Manager:
        __init__ = terminate = exclusive

    class Stream:
        samplerate = 48_000
        start = stop = close = exclusive

        def __init__(self, **_options):
            exclusive()

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=Stream))
    library = SimpleNamespace(PyAudio=Manager)

    async def list_outputs():
        for _ in range(6):
            manager = await asyncio.to_thread(open_loopback_manager, library)
            await asyncio.to_thread(close_loopback_manager, manager)

    async def open_microphone():
        for _ in range(6):
            source = await asyncio.to_thread(SoundDeviceAudioSource)
            await source.close()

    await asyncio.gather(list_outputs(), list_outputs(), open_microphone(), open_microphone())

    assert overlaps == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows audio needs COM on each thread")
def test_microphone_can_be_opened_from_a_thread_that_did_not_load_the_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    import_sounddevice()
    results = []

    def ask():
        kind, qualifier = ctypes.c_int(), ctypes.c_int()
        results.append(
            ctypes.WinDLL("ole32").CoGetApartmentType(ctypes.byref(kind), ctypes.byref(qualifier))
        )

    worker = threading.Thread(target=ask)
    worker.start()
    worker.join()

    assert results == [0]
