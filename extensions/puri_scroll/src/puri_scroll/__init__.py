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


@ft.control("PuriReadingText")
class PuriReadingText(ft.Text):
    reading_runs: list[tuple[str, str | None]] = field(default_factory=list)
    reading_size: float = 14
    reading_band: int = 18
    reserve_readings: bool = False


@ft.control("PuriCaptionSlot")
class PuriCaptionSlot(ft.Column):
    compact: bool = False


@ft.control("PuriCaptionColumn")
class PuriCaptionColumn(ft.Column):
    turns: list[tuple[int, float, int | None]] = field(default_factory=list)
    reset_epoch: int = 0


__all__ = [
    "PuriCaptionColumn",
    "PuriCaptionSlot",
    "PuriListView",
    "PuriReadingText",
    "PuriScrollView",
]
