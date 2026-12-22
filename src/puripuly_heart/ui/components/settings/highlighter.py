from __future__ import annotations

import re
from itertools import pairwise

import flet as ft

from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import get_locale

LINE_HEIGHT = 1.15
MARK_SHARE = 0.44
UNDERLINE = 8
DRAW = ft.Animation(420, ft.AnimationCurve.EASE_OUT_CUBIC)

_SMALLEST = 12
_BALANCE_STEP = 0.25
_MARK_OUTSET = 14
_MARK_BOTTOM = 5
_MARK_RADIUS = 10
_BREAK = re.compile(r"(?<!→) (?!\d)|(?<=[ぁ-ん])(?=[ァ-ヶ一-龯\d])")


def ems(text: str) -> float:
    return sum(
        1.0 if char >= "\u1100" else 0.35 if char == " " else 0.95 if char.isupper() else 0.62
        for char in text
    )


def font_for_text(text: str) -> str | None:
    if any("\u3040" <= char <= "\u30ff" for char in text):
        return font_for_language("ja")
    if any("\uac00" <= char <= "\ud7a3" for char in text):
        return font_for_language("ko")
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return font_for_language("zh-CN")
    return font_for_language(get_locale())


def _fill_rows(pieces: list[str], limit: float) -> list[str]:
    rows = [""]
    for piece in pieces:
        if rows[-1] and ems((rows[-1] + piece).strip()) > limit:
            rows.append(piece)
        else:
            rows[-1] += piece
    return [row.strip() for row in rows]


def wrap_text(text: str, width: float, size: int) -> str:
    if "\n" in text:
        return text
    cuts = [0, *(found.start() for found in _BREAK.finditer(text)), len(text)]
    pieces = [text[start:end] for start, end in pairwise(cuts)]
    limit = width / size
    rows = _fill_rows(pieces, limit)
    while len(rows) > 1 and limit > _BALANCE_STEP:
        limit -= _BALANCE_STEP
        tighter = _fill_rows(pieces, limit)
        if len(tighter) > len(rows):
            break
        rows = tighter
    return "\n".join(rows)


def fit_text(text: str, width: float, size: int, *, lines: int = 1) -> tuple[str, int]:
    lines = max(lines, text.count("\n") + 1)
    while True:
        wrapped = wrap_text(text, width, size)
        rows = wrapped.split("\n")
        if size <= _SMALLEST or (len(rows) <= lines and max(map(ems, rows)) * size <= width):
            return wrapped, size
        size -= 1


class Stroke(ft.Container):
    def __init__(
        self, height: int, *, outset: float = _MARK_OUTSET, bottom: float = _MARK_BOTTOM
    ) -> None:
        self._ink = ft.Container(
            border_radius=_MARK_RADIUS, offset=ft.Offset(-1, 0), animate_offset=DRAW
        )
        self._drawn = False
        super().__init__(
            self._ink,
            left=-outset,
            right=-outset,
            bottom=bottom,
            height=height,
            border_radius=_MARK_RADIUS,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        )

    def paint(self, color: str, *, fade: ft.Animation | None = None) -> None:
        self._ink.animate = fade
        self._ink.bgcolor = color

    def draw(self, drawn: bool, animation: ft.Animation = DRAW) -> None:
        if drawn != self._drawn:
            self._drawn = drawn
            self._ink.animate_offset = animation
            self._ink.offset = ft.Offset(0 if drawn else -1, 0)


class MarkedText(ft.Stack):
    def __init__(
        self, text: str, size: int, *, color: str, mark: str | None, underline: bool = False
    ) -> None:
        self._stroke = Stroke(
            UNDERLINE if underline else round(size * LINE_HEIGHT * MARK_SHARE),
            outset=round(size * 0.12),
            bottom=0 if underline else round(size * 0.045),
        )
        self._label = ft.Text(
            text,
            size=size,
            weight=ft.FontWeight.BOLD,
            font_family=font_for_text(text),
            no_wrap=True,
            max_lines=1,
            style=ft.TextStyle(height=LINE_HEIGHT),
        )
        self.paint(color, mark)
        super().__init__([self._stroke, self._label], clip_behavior=ft.ClipBehavior.NONE)

    def paint(self, color: str, mark: str | None) -> None:
        self._label.color = color
        self._stroke.visible = mark is not None
        if mark is not None:
            self._stroke.paint(mark, fade=DRAW)

    def draw(self, animation: ft.Animation = DRAW) -> None:
        self._stroke.draw(True, animation)


__all__ = [
    "DRAW",
    "LINE_HEIGHT",
    "MARK_SHARE",
    "UNDERLINE",
    "MarkedText",
    "Stroke",
    "ems",
    "fit_text",
    "font_for_text",
    "wrap_text",
]
