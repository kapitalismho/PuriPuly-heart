from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import (
    COLOR_ERROR,
    COLOR_NEUTRAL_DARK,
    COLOR_ON_ACCENT,
    COLOR_SECONDARY,
    COLOR_TITLE_HOVER,
    COLOR_WINDOW_BACKGROUND,
)

_WINDOW_BUTTON_SIZE = 40
_WINDOW_ICON_SIZE = 18
_WINDOW_HOVER = ft.Animation(150, ft.AnimationCurve.EASE_OUT)
_THEME_ICON_SWAP = ft.Animation(190, ft.AnimationCurve.EASE_OUT_CUBIC)


def _window_button(icon: ft.IconData, on_click: Callable, *, close: bool = False) -> ft.Container:
    resting = ft.Icon(
        icon,
        size=_WINDOW_ICON_SIZE,
        color=COLOR_SECONDARY,
        opacity=1.0,
        animate_opacity=_WINDOW_HOVER,
    )
    highlight = ft.Container(
        content=ft.Icon(
            icon, size=_WINDOW_ICON_SIZE, color=COLOR_ON_ACCENT if close else COLOR_NEUTRAL_DARK
        ),
        alignment=ft.Alignment.CENTER,
        bgcolor=COLOR_ERROR if close else None,
        border_radius=ft.BorderRadius.only(top_right=16) if close else None,
        opacity=0.0,
        animate_opacity=_WINDOW_HOVER,
    )

    def on_hover(event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event)
        resting.opacity = 0.0 if hovered else 1.0
        highlight.opacity = 1.0 if hovered else 0.0
        update_control_if_mounted(event.control)

    return ft.Container(
        content=ft.Stack(
            [highlight, ft.Container(content=resting, alignment=ft.Alignment.CENTER)],
            fit=ft.StackFit.EXPAND,
        ),
        width=_WINDOW_BUTTON_SIZE,
        height=_WINDOW_BUTTON_SIZE,
        on_click=on_click,
        on_hover=on_hover,
    )


class TitleBar(ft.Container):
    """Custom draggable title bar with window controls."""

    def __init__(
        self,
        page: ft.Page,
        *,
        on_close: Callable[[], None],
        on_toggle_theme: Callable[[], None] | None = None,
    ):
        self._page = page
        self._on_close = on_close

        controls = [
            _window_button(ft.Icons.REMOVE, self._minimize),
            _window_button(ft.Icons.CLOSE, self._close, close=True),
        ]
        self._motion = motion.MotionScope()
        self._theme_btn: ft.IconButton | None = None
        if on_toggle_theme is not None:
            icon = ft.Icon(
                ft.Icons.DARK_MODE_OUTLINED,
                size=_WINDOW_ICON_SIZE,
                offset=ft.Offset(0, 0),
                opacity=1.0,
                animate_offset=motion.INSTANT,
                animate_opacity=motion.INSTANT,
            )

            def toggle_theme(_event: ft.ControlEvent) -> None:
                motion.press(button, depth=0.92, scope=self._motion)
                on_toggle_theme()

            button = self._theme_btn = ft.IconButton(
                icon=icon,
                width=_WINDOW_BUTTON_SIZE,
                height=_WINDOW_BUTTON_SIZE,
                scale=1.0,
                animate_scale=motion.INSTANT,
                on_click=toggle_theme,
                style=ft.ButtonStyle(
                    padding=0,
                    shape=ft.RoundedRectangleBorder(radius=FOUNDATION_DESIGN_TOKENS.radius.control),
                    color={
                        ft.ControlState.DEFAULT: COLOR_SECONDARY,
                        ft.ControlState.HOVERED: COLOR_NEUTRAL_DARK,
                    },
                    bgcolor={
                        ft.ControlState.DEFAULT: ft.Colors.TRANSPARENT,
                        ft.ControlState.HOVERED: COLOR_TITLE_HOVER,
                    },
                    animation_duration=0,
                ),
            )
            self.apply_theme(page.theme_mode)
            controls.insert(0, self._theme_btn)
        window_controls = ft.Row(controls, spacing=0)

        drag_area = ft.WindowDragArea(
            content=ft.Container(expand=True, height=48),
            expand=True,
        )

        super().__init__(
            content=ft.Row(
                [drag_area, window_controls],
                expand=True,
                spacing=0,
            ),
            bgcolor=COLOR_WINDOW_BACKGROUND,
            height=48,
            border_radius=ft.BorderRadius.only(top_left=16, top_right=16),
        )

    def apply_theme(self, mode: ft.ThemeMode, *, animate: bool = False) -> None:
        if self._theme_btn is None:
            return
        icon = self._theme_btn.icon
        dark = mode == ft.ThemeMode.DARK
        glyph = ft.Icons.LIGHT_MODE_OUTLINED if dark else ft.Icons.DARK_MODE_OUTLINED
        self._theme_btn.tooltip = t("theme.switch_to_light" if dark else "theme.switch_to_dark")
        changed = icon.icon != glyph
        icon.icon = glyph
        if not animate:
            self._motion.reset(update=False)
        elif changed:
            motion.slide_in(
                icon, dy=4.5 / _WINDOW_ICON_SIZE, animation=_THEME_ICON_SWAP, scope=self._motion
            )

    def will_unmount(self) -> None:
        self._motion.reset(update=False)

    def _minimize(self, _):
        self._page.window.minimized = True
        self._page.update()

    def _close(self, _):
        self._on_close()
