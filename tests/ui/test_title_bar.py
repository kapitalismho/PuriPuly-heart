from __future__ import annotations

from types import SimpleNamespace

import pytest

ft = pytest.importorskip("flet")

from puripuly_heart.ui.components.title_bar import TitleBar
from puripuly_heart.ui.theme import (
    COLOR_ERROR,
    COLOR_NEUTRAL_DARK,
    COLOR_ON_ACCENT,
    COLOR_SECONDARY,
)
from tests.ui.test_motion import LoopPage, Mount


class DummyWindow:
    def __init__(self) -> None:
        self.minimized = False
        self.maximized = False


class DummyPage:
    def __init__(self) -> None:
        self.window = DummyWindow()
        self.updated = 0

    def update(self) -> None:
        self.updated += 1


def test_title_bar_window_controls_and_hover() -> None:
    page = DummyPage()
    close_calls: list[str] = []
    bar = TitleBar(page, on_close=lambda: close_calls.append("close"))

    assert bar.border is None

    bar._minimize(None)
    assert page.window.minimized is True
    assert not hasattr(bar, "_maximize_btn")
    assert page.window.maximized is False

    bar._close(None)
    assert close_calls == ["close"]
    assert page.updated == 1

    minimize, close = bar.content.controls[1].controls
    for button, color, background in (
        (minimize, COLOR_NEUTRAL_DARK, None),
        (close, COLOR_ON_ACCENT, COLOR_ERROR),
    ):
        highlight, resting = button.content.controls
        assert highlight.bgcolor == background
        assert highlight.content.color == color
        assert highlight.animate is None
        button.on_hover(SimpleNamespace(control=button, data=True))
        assert highlight.opacity == 1.0
        assert resting.content.opacity == 0.0
        assert highlight.animate_opacity == ft.Animation(150, ft.AnimationCurve.EASE_OUT)
        button.on_hover(SimpleNamespace(control=button, data=False))
        assert highlight.opacity == 0.0
        assert resting.content.opacity == 1.0


def test_theme_button_press_and_rapid_glyph_swap_never_rotate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = LoopPage()
    page.theme_mode = ft.ThemeMode.LIGHT
    try:

        def toggle() -> None:
            page.theme_mode = (
                ft.ThemeMode.LIGHT if page.theme_mode == ft.ThemeMode.DARK else ft.ThemeMode.DARK
            )
            bar.apply_theme(page.theme_mode, animate=True)

        bar = TitleBar(page, on_close=lambda: None, on_toggle_theme=toggle)
        button = bar.content.controls[1].controls[0]
        icon = button.icon
        highlight, resting = icon.controls
        assert button.tooltip is None
        assert button.style.bgcolor == ft.Colors.TRANSPARENT
        assert button.style.overlay_color == ft.Colors.TRANSPARENT
        assert resting.color == COLOR_SECONDARY
        assert highlight.color == COLOR_NEUTRAL_DARK
        assert resting.opacity == 1.0
        assert highlight.opacity == 0.0
        assert resting.animate_opacity == ft.Animation(150, ft.AnimationCurve.EASE_OUT)
        assert highlight.animate_opacity == ft.Animation(150, ft.AnimationCurve.EASE_OUT)
        Mount(monkeypatch, button, page)
        Mount(monkeypatch, icon, page)
        assert icon.opacity == 1.0

        button.on_hover(SimpleNamespace(control=button, data=True))
        assert highlight.opacity == 1.0
        assert resting.opacity == 0.0

        button.on_click(None)
        assert button.scale == 0.92
        assert resting.icon == ft.Icons.LIGHT_MODE_OUTLINED
        assert highlight.icon == ft.Icons.LIGHT_MODE_OUTLINED
        assert highlight.opacity == 1.0
        assert resting.opacity == 0.0
        assert icon.offset.y * icon.height == pytest.approx(4.5)
        assert icon.opacity == 0.0
        assert icon.rotate is None

        button.on_click(None)
        assert button.icon is icon
        assert resting.icon == ft.Icons.DARK_MODE_OUTLINED
        assert highlight.icon == ft.Icons.DARK_MODE_OUTLINED
        assert icon.rotate is None
        page.drain(0.12)
        assert button.scale == 1.0
        assert icon.offset == ft.Offset(0, 0)
        assert icon.opacity == 1.0
        assert icon.animate_opacity == ft.Animation(190, ft.AnimationCurve.EASE_OUT_CUBIC)

        button.on_hover(SimpleNamespace(control=button, data=False))
        assert highlight.opacity == 0.0
        assert resting.opacity == 1.0
    finally:
        page.loop.close()
