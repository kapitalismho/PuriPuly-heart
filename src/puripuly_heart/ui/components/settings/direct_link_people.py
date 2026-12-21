from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import flet as ft

from puripuly_heart.core.overlay.protocol import SPEAKER_IDENTITY_STYLES
from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import (
    is_control_mounted,
    is_hover_active,
    update_control_if_mounted,
)
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import get_locale
from puripuly_heart.ui.theme import (
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    SPEAKER_COLORS,
)

PersonLink = Literal["none", "linked", "direct"]

CARD_HEIGHT = 689
_CARD_RADIUS = 16
_EDGE = 56
_NAME_SIZE = 112
_NAME_WIDTH = 720
_LINE_HEIGHT = 1.15
_NAME_BOX = 129
_PITCH = 196
_TIGHT_PITCH = 158
_TIGHT_TOP = 48
_CAPTION_SIZE = 34
_CAPTION_TOP = 137
_CAPTION_HEIGHT = 46
_CAPTION_EMS = 20.5
_SAY_SIZE = 44
_SAY_BOTTOM = 58
_BIG_SIZE = 72
_PLUS_SIZE = 96
_PLUS_HOVER_SCALE = 1.08

_MARK_OUTSET = 14
_MARK_RADIUS = 10
_MARK_SHARE = 0.44
_UNDERLINE = 8
_PALE = 0.2
_FULL = 0.38
_LIVE_SCALE = 1.03

_REFLOW = ft.Animation(420, ft.AnimationCurve.EASE_OUT_BACK)
_DRAW = ft.Animation(420, ft.AnimationCurve.EASE_OUT_CUBIC)
_SWELL = ft.Animation(320, ft.AnimationCurve.EASE_OUT_BACK)
_INK_FADE = ft.Animation(600, ft.AnimationCurve.EASE_OUT)
_ENTER_OFFSET = 0.14
_ENTER_STAGGER_S = 0.06

_QUIET_S = 2.0
_SETTLE_S = 0.25
_CAPTION_HOLD_S = 5.0


def _ems(text: str) -> float:
    return sum(1.0 if char >= "\u1100" else 0.95 if char.isupper() else 0.62 for char in text)


def _font_for_text(text: str) -> str | None:
    if any("\u3040" <= char <= "\u30ff" for char in text):
        return font_for_language("ja")
    if any("\uac00" <= char <= "\ud7a3" for char in text):
        return font_for_language("ko")
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return font_for_language("zh-CN")
    return font_for_language(get_locale())


def _latest_part(text: str) -> tuple[str, bool]:
    width = 0.0
    for index in range(len(text) - 1, -1, -1):
        width += _ems(text[index])
        if width > _CAPTION_EMS:
            return text[index + 1 :], True
    return text, False


class _CaptionLine(ft.Container):
    def __init__(self, scope: motion.MotionScope) -> None:
        self._scope = scope
        self._slots = [
            ft.Container(
                left=0, right=0, top=0, bottom=0, visible=False, alignment=ft.Alignment.CENTER_LEFT
            )
            for _ in range(2)
        ]
        self.text = ""
        super().__init__(
            ft.Stack(self._slots),
            height=_CAPTION_HEIGHT,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )

    @staticmethod
    def _content(text: str, color: str) -> ft.Control:
        shown, trimmed = _latest_part(text)
        label = ft.Text(
            shown,
            size=_CAPTION_SIZE,
            weight=ft.FontWeight.BOLD,
            font_family=_font_for_text(text),
            color=color,
            no_wrap=True,
            max_lines=1,
        )
        if not trimmed:
            return label
        return ft.ShaderMask(
            content=label,
            shader=ft.LinearGradient(
                begin=ft.Alignment.CENTER_LEFT,
                end=ft.Alignment.CENTER_RIGHT,
                colors=[ft.Colors.TRANSPARENT, ft.Colors.BLACK, ft.Colors.BLACK],
                stops=[0.0, 0.14, 1.0],
            ),
            blend_mode=ft.BlendMode.DST_IN,
        )

    def grow(self, text: str, color: str) -> None:
        self.text = text
        self._slots[0].content = self._content(text, color)

    def swap(self, text: str, color: str) -> None:
        if text == self.text and text:
            self._slots[0].content = self._content(text, color)
            return
        shown, spare = self._slots
        if self.text:
            motion.slide_out(shown, dy=-motion.TEXT_SWAP_OFFSET, scope=self._scope)
        self.text = text
        if not text:
            return
        self._slots = [spare, shown]
        motion.cancel(spare, update=False)
        spare.content = self._content(text, color)
        spare.visible = True
        motion.slide_in(spare, dy=motion.TEXT_SWAP_OFFSET, scope=self._scope)

    def reset(self) -> None:
        self.text = ""
        for slot in self._slots:
            motion.cancel(slot, update=False)
            slot.visible = False


class _Stroke(ft.Container):
    def __init__(self, height: int) -> None:
        self._ink = ft.Container(
            border_radius=_MARK_RADIUS, offset=ft.Offset(-1, 0), animate_offset=_DRAW
        )
        self._drawn = False
        super().__init__(
            self._ink,
            left=-_MARK_OUTSET,
            right=-_MARK_OUTSET,
            bottom=5,
            height=height,
            border_radius=_MARK_RADIUS,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        )

    def paint(self, color: str, *, fade: ft.Animation | None = None) -> None:
        self._ink.animate = fade
        self._ink.bgcolor = color

    def draw(self, drawn: bool, animation: ft.Animation = _DRAW) -> None:
        if drawn != self._drawn:
            self._drawn = drawn
            self._ink.animate_offset = animation
            self._ink.offset = ft.Offset(0 if drawn else -1, 0)


class _PersonRow(ft.Container):
    def __init__(self, name: str, scope: motion.MotionScope) -> None:
        self._scope = scope
        self.name = name
        self.link: PersonLink = "none"
        self.color = COLOR_SECONDARY
        self.live = False
        self.turn: str | None = None
        self.translated = False
        self.note = ""
        size = min(_NAME_SIZE, int(_NAME_WIDTH / max(_ems(name), 1.0)))
        self._mark_height = round(size * _LINE_HEIGHT * _MARK_SHARE)
        self._label = ft.Text(
            name,
            size=size,
            weight=ft.FontWeight.BOLD,
            font_family=_font_for_text(name),
            no_wrap=True,
            max_lines=1,
            style=ft.TextStyle(height=_LINE_HEIGHT),
        )
        self._base = _Stroke(_UNDERLINE)
        self._base.animate = _SWELL
        self._ink = _Stroke(self._mark_height)
        self._ink.animate_opacity = motion.INSTANT
        self._ink.opacity = 0.0
        self._word = ft.Container(
            ft.Stack([self._base, self._ink, self._label], clip_behavior=ft.ClipBehavior.NONE),
            animate_scale=motion.POP,
        )
        self._set_word_scale(1.0)
        self.caption = _CaptionLine(scope)
        self.holder = ft.Container(
            ft.Stack(
                [
                    ft.Container(
                        self._word,
                        left=0,
                        right=0,
                        top=0,
                        height=_NAME_BOX,
                        alignment=ft.Alignment.BOTTOM_LEFT,
                    ),
                    ft.Container(self.caption, left=0, right=0, top=_CAPTION_TOP),
                ],
                clip_behavior=ft.ClipBehavior.NONE,
            ),
            offset=ft.Offset(0, 0),
            animate_offset=motion.INSTANT,
            opacity=1.0,
            animate_opacity=motion.INSTANT,
        )
        super().__init__(
            self.holder,
            left=_EDGE,
            right=_EDGE,
            top=0,
            height=_CAPTION_TOP + _CAPTION_HEIGHT,
            animate_position=motion.INSTANT,
        )
        self._paint()

    def _set_word_scale(self, scale: float) -> None:
        self._word.scale = ft.Scale(scale, alignment=ft.Alignment(-1, 0.4))

    def _paint(self) -> None:
        none = self.link == "none"
        self._label.color = (
            ft.Colors.with_opacity(0.75, COLOR_SECONDARY) if none else COLOR_ON_BACKGROUND
        )
        direct = self.link == "direct"
        self._base.height = self._mark_height if direct else _UNDERLINE
        self._base.draw(not none)
        if not none:
            self._base.paint(
                ft.Colors.with_opacity(_PALE if direct else 1.0, self.color), fade=_DRAW
            )
            self._ink.paint(ft.Colors.with_opacity(_FULL, self.color))

    def set_link(self, link: PersonLink, color: str) -> None:
        if (link, color) == (self.link, self.color):
            return
        self.link, self.color = link, color
        if link != "direct":
            self.end_speech()
        self._paint()

    def set_note(self, note: str) -> None:
        if note == self.note:
            return
        self.note = note
        if self.turn is None:
            self.caption.swap(note, COLOR_SECONDARY)

    def set_live(self, live: bool) -> None:
        if live == self.live:
            return
        self.live = live
        self._set_word_scale(_LIVE_SCALE if live else 1.0)
        if live:
            self._scope.cancel((self, "pen"))
            self._ink.animate_opacity = motion.INSTANT
            self._ink.opacity = 1.0
            self._ink.draw(True)
            return
        self._ink.animate_opacity = _INK_FADE
        self._ink.opacity = 0.0
        self._scope.later(self, _INK_FADE.duration / 1000, self._lift_pen, key=(self, "pen"))

    def _lift_pen(self) -> None:
        if not self.live:
            self._ink.draw(False, motion.INSTANT)
            update_control_if_mounted(self)

    def end_speech(self) -> None:
        self._scope.cancel((self, "quiet"))
        self._scope.cancel((self, "clear"))
        self.set_live(False)
        if self.turn is not None:
            self.turn = None
            self.caption.swap(self.note, COLOR_SECONDARY)

    def _quiet(self) -> None:
        self.set_live(False)
        update_control_if_mounted(self)

    def _clear(self) -> None:
        self.end_speech()
        update_control_if_mounted(self)

    def _hold(self, quiet_s: float, clear_s: float) -> None:
        self._scope.later(self, quiet_s, self._quiet, key=(self, "quiet"))
        self._scope.later(self, clear_s, self._clear, key=(self, "clear"))

    def original(self, turn: str, text: str) -> None:
        if turn != self.turn:
            self.turn = turn
            self.translated = False
            self.caption.swap(text, COLOR_SECONDARY)
        elif not self.translated:
            self.caption.grow(text, COLOR_SECONDARY)
        self.set_live(True)
        self._hold(_QUIET_S, _QUIET_S + _CAPTION_HOLD_S)

    def translation(self, turn: str, text: str, *, final: bool) -> None:
        if turn != self.turn or not text.strip():
            return
        self.translated = True
        self.caption.swap(text.strip(), COLOR_ON_BACKGROUND)
        self._hold(_SETTLE_S if final else _QUIET_S, _CAPTION_HOLD_S)

    def withdraw(self, turn: str) -> None:
        if turn == self.turn:
            self.end_speech()


@dataclass(frozen=True, slots=True)
class PersonView:
    number: int
    name: str
    link: PersonLink
    palette_index: int | None = None
    note: str = ""


@dataclass(frozen=True, slots=True)
class PeopleView:
    people: tuple[PersonView, ...] = ()
    can_invite: bool = False
    can_leave: bool = False
    say: str = ""
    big: str = ""
    asleep: bool = False


class DirectLinkPeopleCard(ft.Container):
    def __init__(
        self,
        *,
        leave_button: ft.Control,
        on_invite: Callable[[], None],
        motion_scope: motion.MotionScope,
    ) -> None:
        self._scope = motion_scope
        self._rows: dict[int, _PersonRow] = {}
        self._leave = leave_button
        self._view = PeopleView()
        self._big = ft.Text(
            "", size=_BIG_SIZE, weight=ft.FontWeight.BOLD, style=ft.TextStyle(height=1.3)
        )
        self._big_box = ft.Container(
            self._big, left=_EDGE, right=_EDGE, top=0, bottom=0, visible=False
        )
        self._say = ft.Text(
            "", size=_SAY_SIZE, weight=ft.FontWeight.BOLD, color=COLOR_ON_BACKGROUND
        )
        self._say_box = ft.Container(
            self._say, left=_EDGE, right=_EDGE, bottom=_SAY_BOTTOM, visible=False
        )
        self._plus_icon = ft.Icon(ft.Icons.ADD_ROUNDED, size=_PLUS_SIZE, color=COLOR_SECONDARY)
        self._plus = ft.Container(
            ft.Container(
                self._plus_icon,
                on_click=lambda _e: on_invite(),
                on_hover=self._hover_plus,
                on_tap_down=motion.press_event,
                scale=1.0,
                animate_scale=motion.HOVER_LIFT,
            ),
            left=_EDGE - 12,
            top=0,
            height=_NAME_BOX,
            alignment=ft.Alignment.CENTER_LEFT,
            animate_position=motion.INSTANT,
            visible=False,
        )
        self._leave_box = ft.Container(leave_button, right=16, top=14, visible=False)
        self._stack = ft.Stack(clip_behavior=ft.ClipBehavior.NONE)
        super().__init__(
            self._stack,
            height=CARD_HEIGHT,
            expand=True,
            bgcolor=COLOR_SURFACE,
            border_radius=_CARD_RADIUS,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )
        self._arrange()

    def _hover_plus(self, event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event)
        self._plus_icon.color = COLOR_PRIMARY if hovered else COLOR_SECONDARY
        motion.hover_lift(event.control, hovered, scale=_PLUS_HOVER_SCALE, update=False)
        update_control_if_mounted(self._plus)

    def _arrange(self) -> None:
        self._stack.controls = [
            self._big_box,
            *self._rows.values(),
            self._plus,
            self._say_box,
            self._leave_box,
        ]

    def _place(self, items: Sequence[ft.Container], *, animate: bool) -> None:
        tight = bool(self._view.say)
        pitch = _TIGHT_PITCH if tight else _PITCH
        block = (len(items) - 1) * pitch + _NAME_BOX
        top = (CARD_HEIGHT - block) / 2
        if tight:
            top = min(_TIGHT_TOP, top)
        for index, item in enumerate(items):
            item.animate_position = _REFLOW if animate else motion.INSTANT
            item.top = top + index * pitch

    def render(self, view: PeopleView, *, animate: bool = True) -> None:
        if view == self._view:
            return
        previous, self._view = self._view, view
        numbers = [person.number for person in view.people]
        for number in tuple(self._rows):
            if number not in numbers or self._rows[number].name != self._name_of(number):
                self._forget(number)
        entered = []
        for person in view.people:
            row = self._rows.get(person.number)
            if row is None:
                row = self._rows[person.number] = _PersonRow(person.name, self._scope)
                entered.append(row)
            row.set_link(person.link, self._color(person.palette_index))
            row.set_note(person.note)
        self._rows = {number: self._rows[number] for number in numbers}
        self._plus.visible = view.can_invite
        self._leave_box.visible = view.can_leave
        big = view.big or ("Zzz..." if view.asleep else "")
        if big:
            self._big.value = big
        self._big.color = COLOR_SECONDARY if view.asleep else COLOR_ON_BACKGROUND
        self._big_box.alignment = ft.Alignment.CENTER if view.asleep else ft.Alignment.CENTER_LEFT
        self._big_box.visible = bool(big)
        if view.say:
            self._say.value = view.say
        self._say_box.visible = bool(view.say)
        items = [*self._rows.values(), *((self._plus,) if view.can_invite else ())]
        settled = [item for item in items if item not in entered]
        self._place(items, animate=animate)
        for row in entered:
            row.animate_position = motion.INSTANT
        if not previous.can_invite or not settled:
            self._plus.animate_position = motion.INSTANT
        self._arrange()
        update_control_if_mounted(self)
        if not animate:
            return
        for index, row in enumerate(entered):
            self._enter(row.holder, index)
        if big and big != (previous.big or ("Zzz..." if previous.asleep else "")):
            self._enter(self._big_box, 0, dy=0.03)
        if view.say and view.say != previous.say:
            self._enter(self._say_box, 0, dy=0.5)

    def _enter(self, control: ft.Control, index: int, *, dy: float = _ENTER_OFFSET) -> None:
        motion.slide_in(
            control,
            dy=dy,
            animation=motion.MODAL_OPEN,
            delay=index * _ENTER_STAGGER_S,
            scope=self._scope,
        )

    def _name_of(self, number: int) -> str | None:
        return next((p.name for p in self._view.people if p.number == number), None)

    @staticmethod
    def _color(palette_index: int | None) -> str:
        if palette_index is None:
            return SPEAKER_COLORS["gray"]
        return SPEAKER_COLORS[SPEAKER_IDENTITY_STYLES[palette_index]]

    def _forget(self, number: int) -> None:
        row = self._rows.pop(number)
        row.end_speech()
        self._scope.cancel((row, "pen"))
        motion.cancel(row.holder, update=False)

    def speak(self, number: int, kind: str, turn: str, text: str, final: bool) -> None:
        row = self._rows.get(number)
        if row is None or row.link != "direct" or not is_control_mounted(self):
            return
        if kind == "original":
            row.original(turn, text)
        elif kind == "translation":
            row.translation(turn, text, final=final)
        else:
            row.withdraw(turn)
        update_control_if_mounted(row)

    def reset(self) -> None:
        for number in tuple(self._rows):
            self._forget(number)
        self._view = PeopleView()
        self._arrange()


__all__ = ["CARD_HEIGHT", "DirectLinkPeopleCard", "PeopleView", "PersonView"]
