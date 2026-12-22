from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui.flet_runtime import update_control_if_mounted
from puripuly_heart.ui.theme import (
    COLOR_KEY_FACE,
    COLOR_ON_ACCENT,
    COLOR_PRIMARY,
    COLOR_PRIMARY_CONTAINER,
    COLOR_SECONDARY,
)

KEY_HEIGHT = 66
KEY_DEPTH = 9
KEY_LABEL = 26
KEY_PADDING = 14
_RADIUS = 18
_ON_SINK = KEY_DEPTH * 0.66
_EDGE_SHADE = 0.28
_SINK = ft.Animation(160, ft.AnimationCurve.EASE_OUT)


class PressKey(ft.GestureDetector):
    def __init__(self, on_press: Callable[[], None]) -> None:
        self._on_press = on_press
        self._on = False
        self._held = False
        self._hovered = False
        self._label = ft.Text(
            "", weight=ft.FontWeight.BOLD, no_wrap=True, style=ft.TextStyle(height=1.12)
        )
        self._shade = ft.Container(
            bgcolor=ft.Colors.with_opacity(_EDGE_SHADE, ft.Colors.BLACK),
            border_radius=_RADIUS,
            animate_opacity=_SINK,
        )
        self._edge = ft.Container(
            self._shade,
            left=0,
            right=0,
            top=KEY_DEPTH,
            height=KEY_HEIGHT,
            border_radius=_RADIUS,
            animate=_SINK,
        )
        self._face = ft.Container(
            self._label,
            left=0,
            right=0,
            height=KEY_HEIGHT,
            border_radius=_RADIUS,
            alignment=ft.Alignment.CENTER,
            animate=_SINK,
            animate_position=_SINK,
        )
        super().__init__(
            ft.Stack([self._edge, self._face], height=KEY_HEIGHT + KEY_DEPTH),
            mouse_cursor=ft.MouseCursor.CLICK,
            on_tap_down=lambda _e: self._hold(True),
            on_tap_cancel=lambda _e: self._hold(False),
            on_tap=lambda _e: self._press(),
            on_enter=lambda _e: self._hover(True),
            on_exit=lambda _e: self._hover(False),
        )
        self._settle()

    def name(self, text: str, size: int, font_family: str | None) -> None:
        self._label.value = text
        self._label.size = size
        self._label.font_family = font_family

    def show(self, on: bool) -> None:
        self._on = on
        self._settle()

    def _press(self) -> None:
        self._hold(False)
        self._on_press()

    def _hold(self, held: bool) -> None:
        self._held = held
        self._settle()
        update_control_if_mounted(self)

    def _hover(self, hovered: bool) -> None:
        self._hovered = hovered
        self._settle()
        update_control_if_mounted(self)

    def _settle(self) -> None:
        on = self._on
        self._face.top = KEY_DEPTH if self._held else _ON_SINK if on else 0
        self._face.bgcolor = COLOR_PRIMARY if on else COLOR_KEY_FACE
        self._edge.bgcolor = COLOR_PRIMARY if on else COLOR_PRIMARY_CONTAINER
        self._shade.opacity = 1.0 if on else 0.0
        self._label.color = (
            COLOR_ON_ACCENT if on else COLOR_PRIMARY if self._hovered else COLOR_SECONDARY
        )


__all__ = ["KEY_DEPTH", "KEY_HEIGHT", "KEY_LABEL", "KEY_PADDING", "PressKey"]
