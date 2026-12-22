from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.settings.bento_notice import BentoNotice, Cell, bento_tile
from puripuly_heart.ui.components.settings.highlighter import MarkedText, ems, font_for_text
from puripuly_heart.ui.components.settings.voice_gesture import (
    ON_SURFACE,
    RING_RADIUS,
    HoldLoop,
    Pad,
    Person,
    Rings,
    VoiceBars,
    chat_off,
)
from puripuly_heart.ui.flet_runtime import update_control_if_mounted
from puripuly_heart.ui.i18n import get_locale, t
from puripuly_heart.ui.theme import COLOR_ON_ACCENT, COLOR_PRIMARY, COLOR_SECONDARY

ACCENT_MARK = ft.Colors.with_opacity(0.34, COLOR_ON_ACCENT)

_PHRASE_TURN_S = 2.8
_PHRASE_LEAVE_S = 0.2
_PHRASE_DRAW_S = 0.45
_PHRASE_SAID = 48
_PHRASE_DONE = 86
_CHAT_ICON = 190
_HOLD_Y = 250
_RING_REACH = 0.95


def examples() -> tuple[tuple[str, str], ...]:
    language = t("language.ko" if get_locale() == "ja" else "language.ja")
    return (
        (t("settings.voice.say.preset"), t("voice.feedback.preset", slot=2)),
        (t("settings.voice.say.captions"), t("voice.feedback.control.captions.on")),
        (t("settings.voice.say.language"), t("voice.feedback.self_target", language=language)),
        (t("settings.voice.say.off"), t("settings.voice.all_off")),
    )


def quoted(text: str) -> str:
    return t("settings.voice.quote", text=text)


class PhraseRoll(ft.Container):
    def __init__(self, width: float, scope: motion.MotionScope, **box: object) -> None:
        self._scope = scope
        self._width = width
        self._index = -1
        self._mark: MarkedText | None = None
        super().__init__(offset=ft.Offset(0, 0), opacity=0.0, **box)

    def start(self) -> None:
        self._index = (self._index + 1) % len(examples())
        said, done = examples()[self._index]
        size = min(_PHRASE_DONE, int(self._width / (ems(done) + 0.24)))
        self._mark = MarkedText(done, size, color=COLOR_ON_ACCENT, mark=ACCENT_MARK)
        said = quoted(said)
        self.content = ft.Column(
            [
                ft.Text(
                    said,
                    size=min(_PHRASE_SAID, int(self._width / ems(said))),
                    weight=ft.FontWeight.BOLD,
                    font_family=font_for_text(said),
                    color=COLOR_ON_ACCENT,
                    no_wrap=True,
                ),
                ft.Container(self._mark, margin=ft.Margin.only(left=round(size * 0.12))),
            ],
            spacing=24,
            tight=True,
        )
        motion.slide_in(self, dy=0.12, scope=self._scope)
        self._scope.later(self, _PHRASE_DRAW_S, self._draw, key=(self, "draw"))
        self._scope.later(self, _PHRASE_TURN_S, self._leave, key=self)

    def _draw(self) -> None:
        self._mark.draw()
        update_control_if_mounted(self._mark)

    def _leave(self) -> None:
        self.animate_offset = self.animate_opacity = motion.MODAL_CLOSE
        self.offset = ft.Offset(0, -0.1)
        self.opacity = 0.0
        update_control_if_mounted(self)
        self._scope.later(self, _PHRASE_LEAVE_S, self.start, key=self)


class VoiceControlNotice(BentoNotice):
    def __init__(
        self,
        page: ft.Page,
        *,
        on_accept: Callable[[], None],
        on_closed: Callable[[], None] | None = None,
    ) -> None:
        raise_cell, hold_cell = Cell(1, 4, 1, 6), Cell(5, 4, 1, 6)
        say_cell, chat_cell = Cell(1, 8, 7, 6), Cell(9, 4, 1, 6)
        rings = Rings(1.4, COLOR_PRIMARY, x=190, y=_HOLD_Y, radius=RING_RADIUS)
        pad = Pad(1.4, ON_SURFACE, x=190, y=_HOLD_Y)
        self._bars = VoiceBars(unit=7, color=COLOR_ON_ACCENT, right=38, top=34)
        self._words = ft.Container(left=30, right=30, bottom=28)
        super().__init__(
            page,
            tiles=(
                bento_tile(
                    raise_cell,
                    t("settings.voice.notice.head"),
                    Person(0.64, ON_SURFACE, x=192, y=232),
                    lines=1,
                ),
                bento_tile(hold_cell, t("settings.voice.step.hold"), rings, pad, lines=1),
                bento_tile(say_cell, "", self._bars, self._words, primary=True),
                bento_tile(
                    chat_cell,
                    t("settings.voice.notice.chat"),
                    chat_off(_CHAT_ICON, COLOR_SECONDARY, right=26, bottom=24),
                ),
            ),
            start=Cell(9, 4, 7, 4),
            later=Cell(9, 4, 11, 2),
            on_start=on_accept,
            on_closed=on_closed,
        )
        self._loop = HoldLoop(pad, rings, self.cover.scope, reach=_RING_REACH)
        self._phrases = PhraseRoll(say_cell.width - 60, self.cover.scope)
        self._words.content = self._phrases

    def open(self) -> None:
        super().open()
        scope = self.cover.scope
        scope.later(self.cover.page, 0.7, self._loop.start)
        scope.later(self.cover.page, 0.8, self._phrases.start)
        scope.later(self.cover.page, 0.8, lambda: self._bars.start(scope))


__all__ = ["ACCENT_MARK", "PhraseRoll", "VoiceControlNotice", "examples", "quoted"]
