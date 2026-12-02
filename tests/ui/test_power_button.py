from __future__ import annotations

from types import SimpleNamespace

import pytest

ft = pytest.importorskip("flet")

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_ON_ACTIVE_CONTROL,
    COLOR_ON_WARNING_CONTROL,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_TRANS_TONAL,
    COLOR_WARNING_CONTROL,
)
from tests.ui.test_motion import LoopPage, Mount

HOVER_ENTER = SimpleNamespace(data="true")
HOVER_LEAVE = SimpleNamespace(data="false")


def _button() -> PowerButton:
    return PowerButton(label="STT", icon="MIC", on_click=lambda: None)


def test_power_button_set_state_transitions_and_renders_icon_and_label_only() -> None:
    btn = _button()

    column = btn.content.content
    assert column.controls == [btn._icon_slot, btn._label_control]

    btn.set_state(False, needs_key=False, status_text="Off")
    assert btn.bgcolor == COLOR_TRANS_TONAL
    assert btn._icon_control.color == COLOR_SECONDARY
    assert btn._label_control.color == COLOR_SECONDARY
    assert btn._icon_control.visible is True
    assert btn._progress_control.visible is False
    assert btn.border is None

    btn.set_state(False, is_starting=True, status_text="Starting")
    assert btn.bgcolor == COLOR_SURFACE
    assert btn.border is None
    assert btn._icon_control.visible is False
    assert btn._progress_control.visible is True
    assert btn._progress_control.color == COLOR_PRIMARY
    assert btn._label_control.color == COLOR_PRIMARY

    btn.set_state(True, needs_key=False, status_text="On", helper_text="Ready now")
    assert btn.bgcolor == COLOR_ACTIVE_CONTROL
    assert btn._icon_control.color == COLOR_ON_ACTIVE_CONTROL
    assert btn._label_control.color == COLOR_ON_ACTIVE_CONTROL
    assert btn._icon_control.visible is True
    assert btn._progress_control.visible is False

    btn.set_state(False, needs_key=True, status_text="Needs key", helper_text="Enter API key")
    assert btn.bgcolor == COLOR_WARNING_CONTROL
    assert btn._icon_control.color == btn._label_control.color == COLOR_ON_WARNING_CONTROL

    btn.set_label("NEW")
    assert btn._label_control.value == "NEW"


def test_power_button_hover_off_state_scales_only() -> None:
    btn = _button()
    btn.set_state(False)
    btn._on_hover(HOVER_ENTER)
    assert btn.scale == 1.02
    assert btn.bgcolor == COLOR_TRANS_TONAL
    assert btn._icon_control.color == COLOR_SECONDARY
    assert btn._label_control.color == COLOR_SECONDARY
    btn._on_hover(HOVER_LEAVE)
    assert btn.scale == 1.0


def test_power_button_hover_on_state_scales_only() -> None:
    btn = _button()
    btn.set_state(True)
    btn._on_hover(HOVER_ENTER)
    assert btn.scale == 1.02
    assert btn.bgcolor == COLOR_ACTIVE_CONTROL
    assert btn._icon_control.color == COLOR_ON_ACTIVE_CONTROL
    assert btn._label_control.color == COLOR_ON_ACTIVE_CONTROL
    btn._on_hover(HOVER_LEAVE)
    assert btn.scale == 1.0


def test_power_button_hover_warning_state_scales_only() -> None:
    btn = _button()
    btn.set_state(False, needs_key=True)
    btn._on_hover(HOVER_ENTER)
    assert btn.scale == 1.02
    assert btn.bgcolor == COLOR_WARNING_CONTROL
    assert btn._icon_control.color == COLOR_ON_WARNING_CONTROL
    assert btn._label_control.color == COLOR_ON_WARNING_CONTROL
    btn._on_hover(HOVER_LEAVE)
    assert btn.scale == 1.0


def test_power_button_hover_starting_state_keeps_surface() -> None:
    btn = _button()
    btn.set_state(False, is_starting=True)
    btn._on_hover(HOVER_ENTER)
    assert btn.scale == 1.0
    assert btn.bgcolor == COLOR_SURFACE
    assert btn._icon_control.color == COLOR_SECONDARY
    assert btn._label_control.color == COLOR_PRIMARY


def test_power_button_state_change_keeps_scale_while_hovering() -> None:
    btn = _button()
    btn.set_state(False)
    btn._on_hover(HOVER_ENTER)
    assert btn.scale == 1.02
    btn.set_state(True)
    assert btn.bgcolor == COLOR_ACTIVE_CONTROL
    assert btn.scale == 1.02
    btn._on_hover(HOVER_LEAVE)
    assert btn.scale == 1.0


def test_power_button_press_survives_starting_and_settles_without_hover_lift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = LoopPage()
    btn = _button()
    try:
        Mount(monkeypatch, btn, page)
        btn.did_mount()
        btn._on_hover(HOVER_ENTER)
        btn._on_tap_down(None)
        assert btn.scale == motion.PRESS_SCALE

        btn.set_state(True, is_starting=True)
        assert btn._progress_control.visible
        assert not btn._icon_control.visible
        assert btn.scale == motion.PRESS_SCALE
        page.drain()
        assert btn.scale == 1.0

        btn.set_state(True)
        assert btn.scale == 1.02
    finally:
        page.loop.close()


def test_power_button_shakes_once_per_new_warning_and_retires_it_on_unmount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = LoopPage()
    btn = _button()
    btn.set_state(False, needs_key=True)
    try:
        Mount(monkeypatch, btn, page)
        btn.did_mount()
        btn.set_state(False, needs_key=True)
        assert btn.offset == ft.Offset(0, 0)

        btn.set_state(False)
        btn.set_state(False, needs_key=True)
        assert btn.offset.x > 0
        page.drain(0.08)
        displaced = btn.offset
        assert displaced.x < 0

        btn.set_state(False, needs_key=True)
        assert btn.offset == displaced
        btn.set_state(False)
        assert btn.offset == ft.Offset(0, 0)

        btn.set_state(False, needs_key=True)
        assert btn.offset.x > 0
        btn.will_unmount()
        page.drain(0.08)
        assert btn.offset == ft.Offset(0, 0)
    finally:
        page.loop.close()


def test_power_button_off_tab_warning_is_painted_without_shaking_on_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = LoopPage()
    btn = _button()
    try:
        mount = Mount(monkeypatch, btn, page)
        btn.did_mount()
        btn.set_state(True, is_starting=True)
        btn.will_unmount()
        updates = mount.updates

        btn.set_state(False, needs_key=True)
        assert btn.bgcolor == COLOR_WARNING_CONTROL
        assert btn.offset == ft.Offset(0, 0)
        assert mount.updates == updates

        btn.did_mount()
        btn.set_state(False, needs_key=True)
        page.drain(0.08)
        assert btn.bgcolor == COLOR_WARNING_CONTROL
        assert btn.offset == ft.Offset(0, 0)
    finally:
        page.loop.close()
