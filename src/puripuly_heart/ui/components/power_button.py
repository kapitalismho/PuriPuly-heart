from typing import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.loading_spinner import create_button_spinner
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_ON_ACCENT,
    COLOR_ON_ACTIVE_CONTROL,
    COLOR_ON_WARNING_CONTROL,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_TRANS_TONAL,
    COLOR_WARNING_CONTROL,
)

_HOVER_SCALE = 1.02
_HOVER_ANIMATION = ft.Animation(200, ft.AnimationCurve.EASE_OUT)


class PowerButton(ft.Container):
    """STT/TRANS toggle button with ON/OFF/Warning states."""

    def __init__(
        self,
        label: str,
        icon: str,
        on_click: Callable[[], None],
        icon_size: int = 80,
        label_size: int = 32,
        color_on: str | None = None,
    ):
        self._label = label
        self._icon = icon
        self._on_click = on_click
        self._is_on = False
        self._needs_key = False
        self._is_starting = False
        self._hovered = False
        self._motion = motion.MotionScope()
        self._motion_mounted = False
        self._color_on = color_on if color_on is not None else COLOR_ACTIVE_CONTROL
        self._on_color = COLOR_ON_ACCENT if color_on is not None else COLOR_ON_ACTIVE_CONTROL

        self._icon_control = ft.Icon(icon=icon, size=icon_size, color=COLOR_SECONDARY)
        self._progress_control = create_button_spinner(
            icon_size, semantics_label=label, color=COLOR_PRIMARY
        )
        self._icon_slot = ft.Stack(
            controls=[self._icon_control, self._progress_control],
            width=icon_size,
            height=icon_size,
            alignment=ft.Alignment.CENTER,
        )
        self._label_control = ft.Text(
            label,
            size=label_size,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )

        content_container = ft.Container(
            content=ft.Column(
                [
                    self._icon_slot,
                    self._label_control,
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=10,
            ),
            alignment=ft.Alignment.CENTER,
        )

        super().__init__(
            content=content_container,
            bgcolor=COLOR_TRANS_TONAL,
            border_radius=16,
            expand=True,
            on_click=lambda _: self._on_click(),
            on_hover=self._on_hover,
            on_tap_down=self._on_tap_down,
            animate_offset=motion.INSTANT,
            offset=ft.Offset(0, 0),
            animate_scale=_HOVER_ANIMATION,
            scale=1.0,
        )

    def set_state(
        self,
        is_on: bool,
        needs_key: bool = False,
        *,
        is_starting: bool = False,
        status_text: str | None = None,
        helper_text: str | None = None,
    ):
        """Update button visual state."""
        _ = (status_text, helper_text)
        warning_started = needs_key and not self._needs_key
        if not needs_key and self._needs_key:
            motion.cancel(self, channels=("offset",), update=False)
        starting_changed = self._is_starting != is_starting
        self._is_on = is_on
        self._needs_key = needs_key
        self._is_starting = is_starting
        if self.disabled:
            motion.cancel(self, channels=("scale",), update=False)
        if starting_changed or self.disabled:
            self._sync_hover_lift(update=False)
        self._icon_control.visible = not is_starting
        self._progress_control.visible = is_starting

        if needs_key:
            self.bgcolor = COLOR_WARNING_CONTROL
            self._icon_control.color = COLOR_ON_WARNING_CONTROL
            self._label_control.color = COLOR_ON_WARNING_CONTROL
        elif is_starting:
            self.bgcolor = COLOR_SURFACE
            self._icon_control.color = COLOR_SECONDARY
            self._label_control.color = COLOR_PRIMARY
        elif is_on:
            self.bgcolor = self._color_on
            self._icon_control.color = self._on_color
            self._label_control.color = self._on_color
        else:
            self.bgcolor = COLOR_TRANS_TONAL
            self._icon_control.color = COLOR_SECONDARY
            self._label_control.color = COLOR_SECONDARY

        self.border = None

        if not self._motion_mounted:
            return

        if warning_started:
            motion.shake(self, scope=self._motion)
        if not warning_started or not motion.is_animating(self):
            update_control_if_mounted(self)

    def _on_hover(self, event: ft.ControlEvent) -> None:
        """Lift the button while the pointer is over it."""
        self._hovered = is_hover_active(event)
        self._sync_hover_lift()

    def _on_tap_down(self, _event: object) -> None:
        if self.disabled or self._is_starting:
            return
        motion.press(self, animation=_HOVER_ANIMATION, scope=self._motion)

    def _sync_hover_lift(self, *, update: bool = True) -> None:
        motion.hover_lift(
            self,
            self._hovered and not self._is_starting,
            scale=_HOVER_SCALE,
            animation=_HOVER_ANIMATION,
            update=update,
        )

    def did_mount(self) -> None:
        self._motion_mounted = True

    def will_unmount(self) -> None:
        self._motion_mounted = False
        self._hovered = False
        self._sync_hover_lift(update=False)
        self._motion.reset(update=False)

    def set_icon(self, icon: str) -> None:
        self._icon = icon
        self._icon_control.icon = icon
        if self._motion_mounted:
            update_control_if_mounted(self._icon_control)

    def set_label(self, label: str) -> None:
        self._label = label
        self._label_control.value = label
        if self._motion_mounted:
            update_control_if_mounted(self._label_control)
