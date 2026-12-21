from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import COLOR_ON_PRIMARY_CONTAINER, COLOR_PRIMARY_CONTAINER

_PEEK = 72
_TUCK = 32
_INSET = 12
_RADIUS = 16
_ARROW_SIZE = 34


class ListenLinkTile(ft.Container):
    def __init__(self, button: PowerButton, *, on_open: Callable[[], None]) -> None:
        self._button = button
        self._linked = False
        self._hovered = False
        self._behind = ft.Container(
            ft.Icon(
                ft.Icons.ARROW_FORWARD_ROUNDED, size=_ARROW_SIZE, color=COLOR_ON_PRIMARY_CONTAINER
            ),
            bgcolor=COLOR_PRIMARY_CONTAINER,
            border_radius=_RADIUS,
            left=_INSET,
            right=_INSET,
            bottom=0,
            height=_PEEK + _TUCK,
            padding=ft.Padding.only(top=_TUCK),
            alignment=ft.Alignment.CENTER,
            visible=False,
            opacity=0.0,
            animate_opacity=motion.HOVER_LIFT,
            on_click=lambda _e: on_open(),
        )
        self._front = ft.Container(
            button, left=0, right=0, top=0, bottom=0, animate_position=motion.HOVER_LIFT
        )
        super().__init__(
            ft.Stack([self._behind, self._front], expand=True), expand=True, on_hover=self._hover
        )

    def _hover(self, event: ft.ControlEvent) -> None:
        self._hovered = is_hover_active(event)
        self._sync()

    def will_unmount(self) -> None:
        self._hovered = False
        self._arrange()

    def _sync(self) -> None:
        self._arrange()
        update_control_if_mounted(self)

    def _arrange(self) -> None:
        shown = self._linked and self._hovered
        self._behind.visible = self._linked
        self._behind.opacity = 1.0 if shown else 0.0
        self._front.bottom = _PEEK if shown else 0

    def set_linked(self, linked: bool) -> None:
        if linked == self._linked:
            return
        self._linked = linked
        self.apply_locale()
        self._sync()

    def apply_locale(self) -> None:
        self._button.set_icon(ft.Icons.LINK if self._linked else ft.Icons.RECORD_VOICE_OVER)
        self._button.set_label("LINK" if self._linked else t("dashboard.peer_label"))


__all__ = ["ListenLinkTile"]
