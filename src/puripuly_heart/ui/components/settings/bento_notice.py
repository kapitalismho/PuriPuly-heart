from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.settings.highlighter import fit_text, font_for_text
from puripuly_heart.ui.components.window_cover import COVER_HEIGHT, COVER_WIDTH, WindowCover
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import (
    COLOR_ON_ACCENT,
    COLOR_ON_BACKGROUND,
    COLOR_ON_PRIMARY_CONTAINER,
    COLOR_PRIMARY,
    COLOR_SURFACE,
    COLOR_TRANS_TONAL,
    COLOR_WINDOW_BACKGROUND,
)

GAP = 16
TILE_RADIUS = 24
TILE_TEXT = 44
_TEXT_LEFT = 30
_TEXT_TOP = 26
_TRACKS = 12
_START_TEXT = 60
_LATER_TEXT = 34
_BUTTON_LIFT = 1.02
_ENTER_DISTANCE = 26
_ENTER_DELAY_S = 0.1
_ENTER_STAGGER_S = 0.16


@dataclass(frozen=True, slots=True)
class Cell:
    column: int
    columns: int
    row: int
    rows: int

    @property
    def left(self) -> float:
        return GAP + (self.column - 1) * (_track(COVER_WIDTH) + GAP)

    @property
    def top(self) -> float:
        return GAP + (self.row - 1) * (_track(COVER_HEIGHT) + GAP)

    @property
    def width(self) -> float:
        return _span(COVER_WIDTH, self.columns)

    @property
    def height(self) -> float:
        return _span(COVER_HEIGHT, self.rows)


def _track(length: float) -> float:
    return (length - GAP * (_TRACKS + 1)) / _TRACKS


def _span(length: float, count: int) -> float:
    return _track(length) * count + GAP * (count - 1)


def bento_tile(
    cell: Cell,
    text: str = "",
    *art: ft.Control,
    primary: bool = False,
    size: int = TILE_TEXT,
    lines: int = 2,
) -> ft.Container:
    layers = list(art)
    if text:
        shown, fitted = fit_text(text, cell.width - 2 * _TEXT_LEFT, size, lines=lines)
        layers.append(
            ft.Text(
                shown,
                size=fitted,
                weight=ft.FontWeight.BOLD,
                font_family=font_for_text(text),
                color=COLOR_ON_ACCENT if primary else COLOR_ON_BACKGROUND,
                style=ft.TextStyle(height=1.2),
                left=_TEXT_LEFT,
                top=_TEXT_TOP,
            )
        )
    return _placed(
        cell,
        ft.Stack(layers, clip_behavior=ft.ClipBehavior.NONE, fit=ft.StackFit.EXPAND),
        COLOR_PRIMARY if primary else COLOR_SURFACE,
    )


def _placed(cell: Cell, content: ft.Control, bgcolor: str) -> ft.Container:
    return ft.Container(
        content,
        left=cell.left,
        top=cell.top,
        width=cell.width,
        height=cell.height,
        bgcolor=bgcolor,
        border_radius=TILE_RADIUS,
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        offset=ft.Offset(0, 0),
        opacity=1.0,
    )


class BentoNotice:
    def __init__(
        self,
        page: ft.Page,
        *,
        tiles: Sequence[ft.Container],
        start: Cell,
        later: Cell,
        on_start: Callable[[], None],
        on_closed: Callable[[], None] | None = None,
    ) -> None:
        self._on_start = on_start
        self._ready = False
        self.start_cell = start
        self.cover = WindowCover(page, on_closed=on_closed)
        self.start_button = self._button(
            start, t("notice.start"), _START_TEXT, COLOR_PRIMARY, COLOR_ON_ACCENT, self._start
        )
        self.later_button = self._button(
            later,
            t("notice.later"),
            _LATER_TEXT,
            COLOR_TRANS_TONAL,
            COLOR_ON_PRIMARY_CONTAINER,
            self.close,
        )
        self._tiles = (*tiles, self.later_button, self.start_button)
        self.grid = ft.Container(
            ft.Stack(list(self._tiles), clip_behavior=ft.ClipBehavior.NONE),
            width=COVER_WIDTH,
            height=COVER_HEIGHT,
            bgcolor=COLOR_WINDOW_BACKGROUND,
        )
        self.cover.layers.append(self.grid)

    @property
    def dialog(self) -> ft.AlertDialog:
        return self.cover.dialog

    def _button(
        self,
        cell: Cell,
        label: str,
        size: int,
        bgcolor: str,
        color: str,
        on_click: Callable[[], None],
    ) -> ft.Container:
        text, fitted = fit_text(label, cell.width - 2 * _TEXT_LEFT, size)
        button = _placed(
            cell,
            ft.Text(text, size=fitted, weight=ft.FontWeight.BOLD, color=color),
            bgcolor,
        )
        button.alignment = ft.Alignment.CENTER
        button.on_click = lambda _e: on_click()
        button.on_hover = lambda event: motion.hover_lift(
            button, is_hover_active(event), scale=_BUTTON_LIFT
        )
        button.on_tap_down = lambda _e: motion.press(button, scope=self.cover.scope)
        button.scale = 1.0
        button.animate_scale = motion.HOVER_LIFT
        return button

    def _start(self) -> None:
        if self._ready:
            self._ready = False
            self._on_start()

    def _arrive(self) -> None:
        self._ready = True

    def open(self) -> None:
        self.cover.open()
        scope = self.cover.scope
        for index, tile in enumerate(self._tiles):
            motion.slide_in(
                tile,
                dy=_ENTER_DISTANCE / tile.height,
                animation=motion.MODAL_OPEN,
                delay=_ENTER_DELAY_S + index * _ENTER_STAGGER_S,
                page=self.cover.page,
                scope=scope,
            )
        settled_s = (
            _ENTER_DELAY_S
            + (len(self._tiles) - 1) * _ENTER_STAGGER_S
            + motion.MODAL_OPEN.duration / 1000
        )
        if not scope.later(self.cover.page, settled_s, self._arrive):
            self._arrive()

    def close(self) -> None:
        self.cover.close()

    def remove_grid(self) -> None:
        if self.grid in self.cover.layers:
            self.cover.layers.remove(self.grid)
            update_control_if_mounted(self.cover.surface)


__all__ = ["GAP", "BentoNotice", "Cell", "bento_tile"]
