from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS
from puripuly_heart.ui.shell.renderer import APP_SHELL_RADIUS

COVER_WIDTH = FOUNDATION_DESIGN_TOKENS.window.width
COVER_HEIGHT = FOUNDATION_DESIGN_TOKENS.window.height


class WindowCover:
    def __init__(self, page: ft.Page, *, on_closed: Callable[[], None] | None = None) -> None:
        self.page = page
        self._on_closed = on_closed
        self.scope = motion.MotionScope()
        self.surface = ft.Container(
            ft.Stack(clip_behavior=ft.ClipBehavior.NONE),
            width=COVER_WIDTH,
            height=COVER_HEIGHT,
            border_radius=APP_SHELL_RADIUS,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        )
        self.dialog = ft.AlertDialog(
            content=self.surface,
            content_padding=0,
            actions_padding=0,
            inset_padding=0,
            bgcolor=ft.Colors.TRANSPARENT,
            barrier_color=ft.Colors.TRANSPARENT,
            elevation=0,
            on_dismiss=self._dismissed,
        )

    @property
    def layers(self) -> list[ft.Control]:
        return self.surface.content.controls

    @property
    def is_open(self) -> bool:
        return bool(self.dialog.open)

    def open(self) -> None:
        self.page.show_dialog(self.dialog)

    def close(self) -> None:
        self.scope.reset(update=False)
        if self.is_open:
            motion.close_modal(self.page, self.dialog)

    def _dismissed(self, _event: object = None) -> None:
        self.scope.reset(update=False)
        if self._on_closed is not None:
            self._on_closed()


__all__ = ["COVER_HEIGHT", "COVER_WIDTH", "WindowCover"]
