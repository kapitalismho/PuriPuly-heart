from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import flet as ft
import flet.canvas as cv

from puripuly_heart.app.services.voice_feedback import ResultLine, VoiceResult
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.settings.highlighter import (
    MarkedText,
    ems,
    fit_text,
    font_for_text,
    wrap_text,
)
from puripuly_heart.ui.components.settings.voice_control_notice import ACCENT_MARK, quoted
from puripuly_heart.ui.components.settings.voice_gesture import Badge
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.theme import (
    COLOR_ON_ACCENT,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_TRANS_TONAL,
)

CUT_RADIUS = 16
PICTURE_WIDTH = 272
PICTURE_TOP = 96
TITLE_SIZE = 44
TITLE_LEFT = 24
_TITLE_TOP = 22
_PICTURE_HEIGHT = 593
_SLIDE = ft.Animation(480, ft.AnimationCurve.EASE_OUT_CUBIC)
_TINT = ft.Animation(300, ft.AnimationCurve.EASE_OUT)
_FADE = ft.Animation(250, ft.AnimationCurve.EASE_OUT)

BUTTON_SIZE = 112
_BUTTON_BOTTOM = 20
_BUTTON_LIFT = 1.05
_BADGE_BOX = 104

RESULT_WIDTH = 318
_RESULT_HEIGHT = 440
_RESULT_CAP = 84
_RESULT_HEARD = 28
_RESULT_HEARD_LINES = 3
_RESULT_GAP = 16
_RESULT_BREAK_BELOW = 34
_RESULT_SPREAD = 1.35
_RESULT_FEW = 3
_WHY_TOP = 6
_LINE_PITCH = 1.34
_WHY_SHARE = 0.6
_DRAW_DELAY_S = 0.12
_DRAW_STAGGER_S = 0.09
SURFACE_MARK = ft.Colors.with_opacity(0.38, COLOR_PRIMARY)


class Cut(ft.Container):
    def __init__(self, *layers: ft.Control) -> None:
        self.title = ft.Text(
            "",
            left=TITLE_LEFT,
            top=_TITLE_TOP,
            weight=ft.FontWeight.BOLD,
            color=COLOR_ON_BACKGROUND,
            no_wrap=True,
            style=ft.TextStyle(height=1.1),
        )
        self.body = ft.Container(
            ft.Stack([*layers, self.title], clip_behavior=ft.ClipBehavior.NONE),
            left=0,
            top=0,
            right=0,
            bottom=0,
            animate_opacity=_FADE,
        )
        self.span = (0.0, 0.0)
        super().__init__(
            ft.Stack([self.body], clip_behavior=ft.ClipBehavior.NONE),
            top=0,
            bottom=0,
            bgcolor=COLOR_SURFACE,
            border_radius=CUT_RADIUS,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            animate_position=_SLIDE,
            animate=_TINT,
        )

    def name(self, text: str, size: int) -> None:
        self.title.value = text
        self.title.size = size
        self.title.font_family = font_for_text(text)

    def place(self, left: float, width: float, within: float, *, animate: bool) -> None:
        self.span = (left, width)
        self.animate_position = _SLIDE if animate else motion.INSTANT
        self.animate = _TINT if animate else motion.INSTANT
        self.left = left
        self.right = within - left - width


class Picture(ft.Container):
    def __init__(self, *layers: ft.Control, on_click: Callable[[], None] | None = None) -> None:
        super().__init__(
            ft.Stack(list(layers), clip_behavior=ft.ClipBehavior.NONE),
            top=PICTURE_TOP,
            width=PICTURE_WIDTH,
            height=_PICTURE_HEIGHT,
            on_click=(lambda _e: on_click()) if on_click is not None else None,
        )

    def center_in(self, width: float, *, animate: bool) -> None:
        self.animate_position = _SLIDE if animate else motion.INSTANT
        self.left = (width - PICTURE_WIDTH) / 2


class RoundButton(ft.Container):
    def __init__(self, on_click: Callable[[], None]) -> None:
        self._face: tuple[bool, Badge] | None = None
        self._canvas = cv.Canvas(width=BUTTON_SIZE, height=BUTTON_SIZE)
        self._disc = ft.Container(
            self._canvas,
            width=BUTTON_SIZE,
            height=BUTTON_SIZE,
            border_radius=BUTTON_SIZE / 2,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            animate=_TINT,
            scale=1.0,
            animate_scale=motion.HOVER_LIFT,
        )
        self._frame = ft.Container(
            self._disc, scale=ft.Scale(1.0, alignment=ft.Alignment.BOTTOM_CENTER)
        )
        self._label = ft.Text(
            "", weight=ft.FontWeight.BOLD, no_wrap=True, style=ft.TextStyle(height=1.25)
        )
        super().__init__(
            ft.Column(
                [self._frame, self._label],
                spacing=10,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            width=BUTTON_SIZE,
            bottom=_BUTTON_BOTTOM,
            on_click=lambda _e: on_click(),
            on_hover=lambda event: motion.hover_lift(
                self._disc, is_hover_active(event), scale=_BUTTON_LIFT
            ),
            on_tap_down=lambda _e: motion.press(self._disc, depth=0.9),
        )

    def name(self, text: str, size: int) -> None:
        self._label.value = text
        self._label.size = size
        self._label.font_family = font_for_text(text)

    def place(self, center: float, size: float, *, animate: bool) -> None:
        curve = _SLIDE if animate else motion.INSTANT
        self.animate_position = self._frame.animate_scale = curve
        self.left = center - BUTTON_SIZE / 2
        self._frame.scale = ft.Scale(size / BUTTON_SIZE, alignment=ft.Alignment.BOTTOM_CENTER)

    def show(self, on: bool, badge: Badge) -> None:
        if self._face == (on, badge):
            return
        self._face = (on, badge)
        ground = COLOR_PRIMARY if on else COLOR_TRANS_TONAL
        color = COLOR_ON_ACCENT if on else COLOR_SECONDARY
        self._disc.bgcolor = ground
        self._label.color = COLOR_ON_BACKGROUND if on else COLOR_SECONDARY
        self._canvas.shapes = badge(color, ground, BUTTON_SIZE / _BADGE_BOX)


def _small(text: str, *, left: float = 0, top: float = 0) -> ft.Container:
    return ft.Container(
        ft.Text(
            wrap_text(text, RESULT_WIDTH, _RESULT_HEARD),
            size=_RESULT_HEARD,
            weight=ft.FontWeight.BOLD,
            font_family=font_for_text(text),
            max_lines=_RESULT_HEARD_LINES,
            overflow=ft.TextOverflow.ELLIPSIS,
            style=ft.TextStyle(height=1.3),
        ),
        width=RESULT_WIDTH,
        padding=ft.Padding.only(left=left, top=top),
    )


def _rows(text: str) -> tuple[Sequence[str], int]:
    size = int(RESULT_WIDTH / (ems(text) + 0.24))
    if size >= _RESULT_BREAK_BELOW:
        return (text,), size
    wrapped, size = fit_text(text, RESULT_WIDTH * 0.97, _RESULT_CAP, lines=2)
    return wrapped.split("\n"), size


class ResultView(ft.Column):
    def __init__(self, result: VoiceResult, heard: str | None) -> None:
        self._lines: list[tuple[ResultLine, list[MarkedText]]] = []
        self._small: list[ft.Container] = []
        fitted = [(line, *_rows(line.text)) for line in result.lines]
        taken = _RESULT_GAP
        if heard:
            heard = quoted(heard)
            rows = min(
                _RESULT_HEARD_LINES, math.ceil(ems(heard) * _RESULT_HEARD / RESULT_WIDTH + 0.2)
            )
            taken += rows * _RESULT_HEARD * 1.3
        notes = sum(line.reason is not None for line in result.lines) + (result.note is not None)
        count = sum(len(rows) for _line, rows, _size in fitted) + notes * _WHY_SHARE
        cap = int(min(_RESULT_CAP, (_RESULT_HEIGHT - taken) / count / _LINE_PITCH))
        smallest = min(cap, *(size for _line, _rows, size in fitted))
        mixed = any(line.kind != "failed" for line in result.lines)
        controls: list[ft.Control] = []
        if heard:
            controls += [self._quiet(heard), ft.Container(height=_RESULT_GAP)]
        for index, (line, rows, size) in enumerate(fitted):
            even = len(fitted) > _RESULT_FEW or (mixed and line.kind == "failed")
            spread = 1.0 if even else _RESULT_SPREAD
            size = min(cap, size, int(smallest * spread))
            marks = [
                MarkedText(
                    row,
                    size,
                    color=COLOR_ON_ACCENT,
                    mark=ACCENT_MARK,
                    underline=line.kind == "noop",
                )
                for row in rows
            ]
            self._lines.append((line, marks))
            controls.append(
                ft.Container(
                    ft.Column(marks, spacing=round(size * 0.08), tight=True),
                    margin=ft.Margin.only(
                        left=round(size * 0.12), top=round(cap * 0.17) if index else 0
                    ),
                )
            )
            if line.reason is not None:
                controls.append(self._quiet(line.reason, left=6, top=_WHY_TOP))
        if result.note is not None:
            controls += [ft.Container(height=_RESULT_GAP), self._quiet(result.note)]
        super().__init__(controls, spacing=0, tight=True)
        self.paint(live=True)

    def _quiet(self, text: str, *, left: float = 0, top: float = 0) -> ft.Container:
        control = _small(text, left=left, top=top)
        self._small.append(control)
        return control

    def paint(self, *, live: bool) -> None:
        quiet = ft.Colors.with_opacity(0.85, COLOR_ON_ACCENT) if live else COLOR_SECONDARY
        for control in self._small:
            control.content.color = quiet
        for line, marks in self._lines:
            if line.kind == "failed":
                color = ft.Colors.with_opacity(0.78, COLOR_ON_ACCENT) if live else COLOR_SECONDARY
            else:
                color = COLOR_ON_ACCENT if live else COLOR_ON_BACKGROUND
            mark = ACCENT_MARK if live else SURFACE_MARK
            for text in marks:
                text.paint(color, mark if line.kind in ("applied", "noop") else None)

    def draw(self, scope: motion.MotionScope | None) -> None:
        marks = [mark for _line, group in self._lines for mark in group]
        for index, mark in enumerate(marks):

            def draw(mark: MarkedText = mark) -> None:
                mark.draw()
                update_control_if_mounted(mark)

            delay = _DRAW_DELAY_S + index * _DRAW_STAGGER_S
            if scope is None or not scope.later(self, delay, draw):
                mark.draw(motion.INSTANT)


__all__ = [
    "BUTTON_SIZE",
    "CUT_RADIUS",
    "PICTURE_TOP",
    "PICTURE_WIDTH",
    "RESULT_WIDTH",
    "TITLE_LEFT",
    "TITLE_SIZE",
    "Cut",
    "Picture",
    "ResultView",
    "RoundButton",
]
