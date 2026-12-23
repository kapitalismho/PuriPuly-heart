from __future__ import annotations

import ctypes
import sys
import threading
from functools import cache
from types import ModuleType
from typing import Any

native_audio_lock = threading.RLock()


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


def open_loopback_manager(pyaudio: Any) -> Any:
    with native_audio_lock:
        _make_com_available_to_worker_threads()
        return pyaudio.PyAudio()


def close_loopback_manager(manager: Any) -> None:
    with native_audio_lock:
        manager.terminate()


__all__ = [
    "close_loopback_manager",
    "import_sounddevice",
    "native_audio_lock",
    "open_loopback_manager",
]
