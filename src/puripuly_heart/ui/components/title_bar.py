from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.theme import (
    COLOR_NEUTRAL_DARK,
    COLOR_ON_ACCENT,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_WINDOW_BACKGROUND,
)

_WINDOW_BUTTON_SIZE = 40
_TITLE_BAR_HEIGHT = 48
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
        bgcolor=COLOR_PRIMARY if close else None,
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
        height=_TITLE_BAR_HEIGHT if close else _WINDOW_BUTTON_SIZE,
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
        self._theme_icon: ft.Stack | None = None
        self._theme_resting_icon: ft.Icon | None = None
        self._theme_highlight_icon: ft.Icon | None = None
        if on_toggle_theme is not None:
            resting = self._theme_resting_icon = ft.Icon(
                ft.Icons.DARK_MODE_OUTLINED,
                size=_WINDOW_ICON_SIZE,
                color=COLOR_SECONDARY,
                opacity=1.0,
                animate_opacity=_WINDOW_HOVER,
            )
            highlight = self._theme_highlight_icon = ft.Icon(
                ft.Icons.DARK_MODE_OUTLINED,
                size=_WINDOW_ICON_SIZE,
                color=COLOR_NEUTRAL_DARK,
                opacity=0.0,
                animate_opacity=_WINDOW_HOVER,
            )
            icon = self._theme_icon = ft.Stack(
                [highlight, resting],
                width=_WINDOW_ICON_SIZE,
                height=_WINDOW_ICON_SIZE,
                alignment=ft.Alignment.CENTER,
                offset=ft.Offset(0, 0),
                opacity=1.0,
                animate_offset=motion.INSTANT,
                animate_opacity=motion.INSTANT,
            )

            def on_theme_hover(event: ft.ControlEvent) -> None:
                hovered = is_hover_active(event)
                resting.opacity = 0.0 if hovered else 1.0
                highlight.opacity = 1.0 if hovered else 0.0
                update_control_if_mounted(event.control)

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
                on_hover=on_theme_hover,
                style=ft.ButtonStyle(
                    padding=0,
                    color=COLOR_SECONDARY,
                    bgcolor=ft.Colors.TRANSPARENT,
                    overlay_color=ft.Colors.TRANSPARENT,
                    animation_duration=0,
                ),
            )
            self.apply_theme(page.theme_mode)
            controls.insert(0, self._theme_btn)
        window_controls = ft.Row(controls, spacing=0)

        drag_area = ft.WindowDragArea(
            content=ft.Container(expand=True, height=_TITLE_BAR_HEIGHT),
            expand=True,
        )

        super().__init__(
            content=ft.Row(
                [drag_area, window_controls],
                expand=True,
                spacing=0,
            ),
            bgcolor=COLOR_WINDOW_BACKGROUND,
            height=_TITLE_BAR_HEIGHT,
            border_radius=ft.BorderRadius.only(top_left=16, top_right=16),
        )

    def apply_theme(self, mode: ft.ThemeMode, *, animate: bool = False) -> None:
        if (
            self._theme_btn is None
            or self._theme_icon is None
            or self._theme_resting_icon is None
            or self._theme_highlight_icon is None
        ):
            return
        dark = mode == ft.ThemeMode.DARK
        glyph = ft.Icons.LIGHT_MODE_OUTLINED if dark else ft.Icons.DARK_MODE_OUTLINED
        changed = self._theme_resting_icon.icon != glyph
        self._theme_resting_icon.icon = glyph
        self._theme_highlight_icon.icon = glyph
        if not animate:
            self._motion.reset(update=False)
        elif changed:
            motion.slide_in(
                self._theme_icon,
                dy=4.5 / _WINDOW_ICON_SIZE,
                animation=_THEME_ICON_SWAP,
                scope=self._motion,
            )

    def will_unmount(self) -> None:
        self._motion.reset(update=False)

    def _minimize(self, _):
        self._page.window.minimized = True
        self._page.update()

    def _close(self, _):
        self._on_close()
