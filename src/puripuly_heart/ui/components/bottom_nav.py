from typing import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.shell.active_tab_indicator import ActiveTabIndicator
from puripuly_heart.ui.theme import (
    COLOR_DIVIDER,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_WINDOW_BACKGROUND,
)


class BottomNavBar(ft.Container):
    """Bottom 4-tab navigation bar with icons only."""

    def __init__(self, on_change: Callable[[int], None]):
        self._on_change = on_change
        self._selected = 0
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
        self._indicator = ActiveTabIndicator(
            tabs_row, tab_count=len(self._tabs), selected=self._selected
        )

        super().__init__(
            content=self._indicator.bar,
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
        if self._selected != index:
            self.select(index)
            self._on_change(index)

    def _on_tab_hover(self, e, index: int):
        """Handle tab hover."""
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
        self._indicator.select(index)
        motion.pop(selected, start=0.86, peak=1.14, scope=self._motion)
        update_control_if_mounted(self)

    def will_unmount(self) -> None:
        self._motion.reset(update=False)
