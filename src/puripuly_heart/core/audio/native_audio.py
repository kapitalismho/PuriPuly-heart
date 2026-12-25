from __future__ import annotations

import ctypes
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from types import ModuleType
from typing import Any

native_audio_lock = threading.RLock()
_open_inputs = 0


@cache
def _make_com_available_to_worker_threads() -> None:
    if sys.platform != "win32":
        return
    usage = ctypes.c_void_p()
    ctypes.OleDLL("ole32").CoIncrementMTAUsage(ctypes.byref(usage))


def import_sounddevice() -> ModuleType:
    _make_com_available_to_worker_threads()
    if "sounddevice" not in sys.modules:
        with native_audio_lock:
            import sounddevice
    else:
        import sounddevice

    return sounddevice


@contextmanager
def microphone_inventory(*, refresh: bool = True) -> Iterator[None]:
    with native_audio_lock:
        if refresh and sys.platform == "win32" and not _open_inputs:
            sd = sys.modules.get("sounddevice")
            initialized = getattr(sd, "_initialized", None)
            if initialized == 1:
                sd._terminate()
            if initialized in (0, 1):
                sd._initialize()
        yield


def open_input_stream(sd: ModuleType, **options: Any) -> Any:
    global _open_inputs
    with native_audio_lock:
        stream = sd.InputStream(**options)
        _open_inputs += 1
        return stream


def close_input_stream(stream: Any) -> None:
    global _open_inputs
    with native_audio_lock:
        stream.close()
        _open_inputs -= 1


def open_loopback_manager(pyaudio: Any) -> Any:
    with native_audio_lock:
        _make_com_available_to_worker_threads()
        return pyaudio.PyAudio()


def close_loopback_manager(manager: Any) -> None:
    with native_audio_lock:
        manager.terminate()


__all__ = [
    "close_input_stream",
    "close_loopback_manager",
    "import_sounddevice",
    "microphone_inventory",
    "native_audio_lock",
    "open_input_stream",
    "open_loopback_manager",
]
