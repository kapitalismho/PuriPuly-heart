from dataclasses import field

import flet as ft
from flet.controls.padding import PaddingValue
from flet.controls.scrollable_control import ScrollableControl


@ft.control("PuriScrollView")
class PuriScrollView(ft.LayoutControl, ScrollableControl):
    content: ft.Control
    reverse: bool = False
    follow_to_end: bool = False

    def before_update(self) -> None:
        if self.auto_scroll:
            raise ValueError("Use follow_to_end, not native auto_scroll, for PuriScrollView")
        super().before_update()


@ft.control("PuriListView")
class PuriListView(ft.LayoutControl, ScrollableControl):
    controls: list[ft.Control] = field(default_factory=list)
    spacing: float = 0
    padding: PaddingValue | None = None


__all__ = ["PuriListView", "PuriScrollView"]
