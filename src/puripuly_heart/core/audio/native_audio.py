from __future__ import annotations

import threading
from types import ModuleType
from typing import Any

native_audio_lock = threading.RLock()


def import_sounddevice() -> ModuleType:
    with native_audio_lock:
        import sounddevice

        return sounddevice


def open_loopback_manager(pyaudio: Any) -> Any:
    with native_audio_lock:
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
