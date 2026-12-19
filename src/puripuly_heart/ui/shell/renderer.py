from __future__ import annotations

import flet as ft

from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS
from puripuly_heart.ui.motion import SCRIM_COLOR, SCRIM_FADE
from puripuly_heart.ui.shell.contract import AppShellRegions, AppShellSlots
from puripuly_heart.ui.theme import COLOR_WINDOW_BACKGROUND

APP_SHELL_LAYOUT_SPACING = 0
APP_SHELL_ROOT_PADDING = 0
APP_SHELL_RADIUS = FOUNDATION_DESIGN_TOKENS.radius.card


def _rounded_root(*layers: ft.Control) -> ft.Container:
    return ft.Container(
        content=ft.Stack(list(layers), expand=True, fit=ft.StackFit.EXPAND),
        expand=True,
        padding=APP_SHELL_ROOT_PADDING,
        bgcolor=COLOR_WINDOW_BACKGROUND,
        border_radius=APP_SHELL_RADIUS,
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
    )


def compose_app_shell(slots: AppShellSlots) -> AppShellRegions:
    content_area = ft.Container(
        expand=True,
        padding=slots.content_padding,
        content=slots.content,
    )
    layout = ft.Column(
        controls=[
            slots.title_bar,
            content_area,
            slots.bottom_nav,
        ],
        expand=True,
        spacing=APP_SHELL_LAYOUT_SPACING,
    )
    scrim = ft.Container(bgcolor=SCRIM_COLOR, opacity=0.0, animate_opacity=SCRIM_FADE)
    scrim_layer = ft.TransparentPointer(content=scrim)
    if slots.debug_panel is None:
        return AppShellRegions(
            root=_rounded_root(layout, scrim_layer),
            layout=layout,
            content_area=content_area,
            debug_stack=None,
            scrim=scrim,
        )

    debug_stack = ft.Stack(
        controls=[layout, slots.debug_panel],
        fit=ft.StackFit.EXPAND,
        expand=True,
    )
    return AppShellRegions(
        root=_rounded_root(debug_stack, scrim_layer),
        layout=layout,
        content_area=content_area,
        debug_stack=debug_stack,
        scrim=scrim,
    )


__all__ = [
    "APP_SHELL_LAYOUT_SPACING",
    "APP_SHELL_ROOT_PADDING",
    "compose_app_shell",
]
