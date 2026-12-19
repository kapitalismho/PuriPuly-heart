from __future__ import annotations

import asyncio

from puripuly_heart.ui.mouse_back import KEY_DOWN, KEY_PRESSED_SINCE_LAST, MouseBackButton


async def test_back_fires_once_per_press_and_stops_when_inactive() -> None:
    states = iter(
        [0, 0, KEY_DOWN | KEY_PRESSED_SINCE_LAST, KEY_DOWN, KEY_DOWN, 0, KEY_PRESSED_SINCE_LAST]
    )
    presses: list[int] = []
    drained = asyncio.Event()
    tasks: list[asyncio.Task] = []

    def key_state(_key: int) -> int:
        value = next(states, None)
        if value is None:
            drained.set()
            return 0
        return value

    button = MouseBackButton(
        lambda: presses.append(1),
        run_task=lambda coroutine, *args: tasks.append(asyncio.create_task(coroutine(*args))),
        key_state=key_state,
        interval_s=0,
    )
    button.set_active(True)
    await asyncio.wait_for(drained.wait(), timeout=2.0)
    button.set_active(False)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=2.0)

    assert len(presses) == 2


async def test_held_button_when_activated_does_not_fire() -> None:
    presses: list[int] = []
    polls = 0
    tasks: list[asyncio.Task] = []

    def key_state(_key: int) -> int:
        nonlocal polls
        polls += 1
        return KEY_DOWN

    button = MouseBackButton(
        lambda: presses.append(1),
        run_task=lambda coroutine, *args: tasks.append(asyncio.create_task(coroutine(*args))),
        key_state=key_state,
        interval_s=0,
    )
    button.set_active(True)
    while polls < 5:
        await asyncio.sleep(0)
    button.set_active(False)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=2.0)

    assert presses == []
