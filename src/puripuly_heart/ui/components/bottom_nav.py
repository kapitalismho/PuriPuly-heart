from typing import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.theme import (
    COLOR_DIVIDER,
    COLOR_ON_PRIMARY_CONTAINER,
    COLOR_PRIMARY,
    COLOR_PRIMARY_CONTAINER,
    COLOR_SECONDARY,
    COLOR_WINDOW_BACKGROUND,
)

SETTINGS_TAB_INDEX = 2


class BottomNavBar(ft.Container):
    """Bottom 4-tab navigation bar with icons only."""

    def __init__(
        self,
        on_change: Callable[[int], None],
        *,
        on_settings_back: Callable[[], None] | None = None,
    ):
        self._on_change = on_change
        self._on_settings_back = on_settings_back
        self._selected = 0
        self._settings_back = False
        self._motion = motion.MotionScope()

        self._tabs = [
            ft.Icons.GRID_VIEW,
            ft.Icons.CHAT_BUBBLE_OUTLINE,
            ft.Icons.SETTINGS,
            ft.Icons.INFO_OUTLINE,
        ]

        self._icons: list[ft.Icon] = []
        self._tab_containers: list[ft.Container] = []
        self._build_tabs()

        tabs_row = ft.Row(
            controls=self._build_tabs_with_dividers(),
            expand=True,
            spacing=0,
        )

        super().__init__(
            content=tabs_row,
            bgcolor=COLOR_WINDOW_BACKGROUND,
            height=80,
            border=ft.Border.only(top=ft.BorderSide(1, COLOR_DIVIDER)),
        )

    def _build_tabs(self):
        """Build tab containers with icons only."""
        self._tab_containers = []
        self._icons = []
        for i, icon_name in enumerate(self._tabs):
            is_selected = i == self._selected
            icon_color = COLOR_PRIMARY if is_selected else COLOR_SECONDARY

            icon = ft.Icon(
                icon=icon_name,
                size=30,
                color=icon_color,
                scale=1.0,
                animate_scale=motion.INSTANT,
            )
            self._icons.append(icon)

            container = ft.Container(
                content=icon,
                expand=True,
                alignment=ft.Alignment.CENTER,
                animate=motion.HOVER_LIFT,
                on_click=lambda _, idx=i: self._on_tab_click(idx),
                on_hover=lambda e, idx=i: self._on_tab_hover(e, idx),
            )
            self._tab_containers.append(container)

    def _build_tabs_with_dividers(self) -> list[ft.Control]:
        """Build tabs with vertical dividers between them."""
        result: list[ft.Control] = []
        for i, tab in enumerate(self._tab_containers):
            result.append(tab)
            if i < len(self._tab_containers) - 1:
                result.append(ft.VerticalDivider(width=1, color=COLOR_DIVIDER, thickness=1))
        return result

    def _on_tab_click(self, index: int):
        """Handle tab click."""
        if index == SETTINGS_TAB_INDEX and self._settings_back:
            if self._on_settings_back is not None:
                self._on_settings_back()
            return
        if self._selected != index:
            self.select(index)
            self._on_change(index)

    def _on_tab_hover(self, e, index: int):
        """Handle tab hover."""
        if index == SETTINGS_TAB_INDEX and self._settings_back:
            icon = self._icons[index]
            icon.color = COLOR_PRIMARY if is_hover_active(e) else COLOR_ON_PRIMARY_CONTAINER
            update_control_if_mounted(icon)
            return
        if index != self._selected:
            icon = self._icons[index]
            icon.color = COLOR_PRIMARY if is_hover_active(e) else COLOR_SECONDARY
            update_control_if_mounted(icon)

    def select(self, index: int) -> None:
        if self._selected == index:
            return
        previous = self._icons[self._selected]
        motion.cancel(previous, update=False)
        previous.color = COLOR_SECONDARY
        self._selected = index
        selected = self._icons[index]
        selected.color = COLOR_PRIMARY
        motion.pop(selected, start=0.86, peak=1.14, scope=self._motion)
        update_control_if_mounted(self)

    @property
    def settings_back(self) -> bool:
        return self._settings_back

    def set_settings_back(self, active: bool) -> None:
        if self._settings_back == active:
            return
        self._settings_back = active
        container = self._tab_containers[SETTINGS_TAB_INDEX]
        icon = self._icons[SETTINGS_TAB_INDEX]
        motion.cancel(icon, update=False)
        icon.icon = ft.Icons.ARROW_BACK_ROUNDED if active else self._tabs[SETTINGS_TAB_INDEX]
        icon.size = 34 if active else 30
        if active:
            icon.color = COLOR_ON_PRIMARY_CONTAINER
        else:
            icon.color = COLOR_PRIMARY if self._selected == SETTINGS_TAB_INDEX else COLOR_SECONDARY
        container.bgcolor = COLOR_PRIMARY_CONTAINER if active else None
        motion.pop(icon, start=motion.POP_SCALE, animation=motion.POP, scope=self._motion)
        update_control_if_mounted(container)

    def will_unmount(self) -> None:
        self._motion.reset(update=False)
