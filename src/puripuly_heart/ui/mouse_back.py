from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable

VK_XBUTTON1 = 0x05
KEY_DOWN = 0x8000
KEY_PRESSED_SINCE_LAST = 0x0001
POLL_INTERVAL_S = 0.05

KeyState = Callable[[int], int]


def windows_key_state() -> KeyState | None:
    if sys.platform != "win32":
        return None
    import ctypes

    get_async_key_state = ctypes.WinDLL("user32").GetAsyncKeyState
    get_async_key_state.argtypes = [ctypes.c_int]
    get_async_key_state.restype = ctypes.c_short
    return lambda key: int(get_async_key_state(key)) & 0xFFFF


class MouseBackButton:
    def __init__(
        self,
        on_back: Callable[[], None],
        *,
        run_task: Callable[..., object],
        key_state: KeyState | None = None,
        interval_s: float = POLL_INTERVAL_S,
    ) -> None:
        self._on_back = on_back
        self._run_task = run_task
        self._key_state = key_state
        self._interval_s = interval_s
        self._generation = 0
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        if self._key_state is None or active == self._active:
            return
        self._active = active
        self._generation += 1
        if active:
            self._run_task(self._poll, self._generation)

    async def _poll(self, generation: int) -> None:
        state = self._key_state
        if state is None:
            return
        down = bool(state(VK_XBUTTON1) & KEY_DOWN)
        while generation == self._generation:
            await asyncio.sleep(self._interval_s)
            if generation != self._generation:
                return
            value = state(VK_XBUTTON1)
            pressed = bool(value & KEY_DOWN)
            if not down and (pressed or value & KEY_PRESSED_SINCE_LAST):
                self._on_back()
            down = pressed


__all__ = ["MouseBackButton", "windows_key_state"]
