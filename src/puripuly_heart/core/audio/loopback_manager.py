from __future__ import annotations

import threading
from typing import Any

_LIFETIME = threading.Lock()


def open_loopback_manager(pyaudio: Any) -> Any:
    with _LIFETIME:
        return pyaudio.PyAudio()


def close_loopback_manager(manager: Any) -> None:
    with _LIFETIME:
        manager.terminate()


__all__ = ["close_loopback_manager", "open_loopback_manager"]
