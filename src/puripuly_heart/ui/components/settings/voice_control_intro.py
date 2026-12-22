from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.settings.highlighter import (
    MarkedText,
    ems,
    fit_text,
    font_for_text,
)
from puripuly_heart.ui.components.settings.voice_control_notice import ACCENT_MARK, quoted
from puripuly_heart.ui.components.settings.voice_gesture import (
    HAND,
    ON_PRIMARY,
    ON_SURFACE,
    Person,
    Rings,
)
from puripuly_heart.ui.components.window_cover import COVER_HEIGHT, COVER_WIDTH, WindowCover
from puripuly_heart.ui.flet_runtime import update_control_if_mounted
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import COLOR_ON_ACCENT, COLOR_PRIMARY

_SCALE = 1.1
_CENTER_X = 850
_CENTER_Y = 310
_ZOOM = 1.6
_ZOOM_X = 660
_ZOOM_Y = 380
_MOUTH = 62
_BELOW = 700

_EDGE = 64
_WORD_WIDTH = 480
_WORD_SIZE = 128
_WORD_TOP = 230
_HOLD_SIZE = 160
_HOLD_TOP = 560
_TYPED_SIZE = 50
_TYPED_TOP = 424
_DONE_TOP = 330

_FLOOD = ft.Animation(480, ft.AnimationCurve.EASE_OUT_CUBIC)
_SPRING = ft.Animation(650, ft.AnimationCurve.EASE_OUT_BACK)
_GLIDE = ft.Animation(600, ft.AnimationCurve.EASE_IN_OUT_CUBIC)
_LAND = ft.Animation(620, ft.AnimationCurve.EASE_IN_OUT_CUBIC)
_WORD_IN = ft.Animation(380, ft.AnimationCurve.EASE_OUT_BACK)
_WORD_OUT = ft.Animation(200, ft.AnimationCurve.EASE_IN)
_FLY = ft.Animation(420, ft.AnimationCurve.EASE_OUT_CUBIC)
_NOD = ft.Animation(250, ft.AnimationCurve.EASE_IN_OUT)
_INK = ft.Animation(300, ft.AnimationCurve.EASE_IN_OUT)
_INK_DELAY_S = 0.32
_TYPING_S = 1.4
_LANDED_S = 0.82


@dataclass(frozen=True, slots=True)
class Box:
    left: float
    top: float
    width: float
    height: float
    radius: float = 0.0
    color: str = COLOR_PRIMARY


@dataclass(frozen=True, slots=True)
class Landing:
    boxes: Sequence[Box]
    person_x: float
    person_y: float
    person_scale: float


class VoiceControlIntro:
    def __init__(
        self,
        cover: WindowCover,
        *,
        origin: Box,
        right_hand: bool,
        phrase: tuple[str, str],
        landing: Callable[[], Landing],
        on_covered: Callable[[], None],
    ) -> None:
        self._cover = cover
        self._scope = cover.scope
        self._right = right_hand
        self._landing = landing
        self._on_covered = on_covered
        self._covered = False
        self._landed = False
        self._raised = False
        self._center_x = COVER_WIDTH - _CENTER_X if right_hand else _CENTER_X
        side = -1 if right_hand else 1
        self._hand_x = self._center_x + HAND[0] * _SCALE * side
        self._hand_y = _CENTER_Y + HAND[1] * _SCALE

        self._flood = self._sheet(origin, _FLOOD)
        self._person = Person(_SCALE, ON_PRIMARY, x=self._center_x, y=_CENTER_Y, raised=False)
        self._person.face(right_hand)
        self._person.offset = ft.Offset(0, _BELOW / self._person.height)
        self._rings = Rings(1.0, COLOR_ON_ACCENT, x=self._hand_x, y=self._hand_y, radius=100)
        self._rings.level = 3
        self._camera = ft.Container(
            ft.Stack([self._rings, self._person], clip_behavior=ft.ClipBehavior.NONE),
            left=0,
            top=0,
            width=COVER_WIDTH,
            height=COVER_HEIGHT,
            scale=ft.Scale(1.0, alignment=ft.Alignment.TOP_LEFT),
            offset=ft.Offset(0, 0),
            animate_scale=_GLIDE,
            animate_offset=_GLIDE,
        )
        said, done = phrase
        self._raise_word = self._word(t("settings.voice.step.head"), _WORD_SIZE, _WORD_TOP)
        self._hold_word = self._word(t("settings.voice.step.hold"), _HOLD_SIZE, _HOLD_TOP)
        self._speak_word = self._word(t("settings.voice.step.speak"), _WORD_SIZE, _WORD_TOP)
        self._chars, self._typed = self._typing(quoted(said))
        size = min(_WORD_SIZE, int(_WORD_WIDTH / (ems(done) + 0.24)))
        self._mark = MarkedText(done, size, color=COLOR_ON_ACCENT, mark=ACCENT_MARK)
        self._done = self._beside(self._mark, _DONE_TOP)
        self._stage = ft.Container(
            ft.Stack(
                [
                    self._flood,
                    self._camera,
                    self._raise_word,
                    self._hold_word,
                    self._speak_word,
                    self._typed,
                    self._done,
                ],
                clip_behavior=ft.ClipBehavior.NONE,
            ),
            width=COVER_WIDTH,
            height=COVER_HEIGHT,
            on_click=lambda _e: self.land(),
        )

    @staticmethod
    def _sheet(box: Box, animation: ft.Animation) -> ft.Container:
        return ft.Container(
            left=box.left,
            top=box.top,
            right=COVER_WIDTH - box.left - box.width,
            bottom=COVER_HEIGHT - box.top - box.height,
            border_radius=box.radius,
            bgcolor=box.color,
            animate_position=animation,
            animate=animation,
        )

    @staticmethod
    def _spread(sheet: ft.Container, box: Box) -> None:
        sheet.left, sheet.top = box.left, box.top
        sheet.right = COVER_WIDTH - box.left - box.width
        sheet.bottom = COVER_HEIGHT - box.top - box.height
        sheet.border_radius = box.radius
        sheet.bgcolor = box.color
        update_control_if_mounted(sheet)

    def _beside(self, content: ft.Control, top: float) -> ft.Container:
        box = ft.Container(content, top=top, offset=ft.Offset(0, 0), opacity=0.0)
        if self._right:
            box.right = _EDGE
        else:
            box.left = _EDGE
        return box

    def _word(self, text: str, size: int, top: float) -> ft.Container:
        shown, fitted = fit_text(text, _WORD_WIDTH, size)
        return self._beside(
            ft.Text(
                shown,
                size=fitted,
                weight=ft.FontWeight.BOLD,
                font_family=font_for_text(text),
                color=COLOR_ON_ACCENT,
                no_wrap=True,
                style=ft.TextStyle(height=1.15),
            ),
            top,
        )

    def _typing(self, text: str) -> tuple[list[ft.Container], ft.Container]:
        size = min(_TYPED_SIZE, int(_WORD_WIDTH / ems(text)))
        length = ems(text) * size
        cursor = COVER_WIDTH - _EDGE - length if self._right else _EDGE
        middle_y = _TYPED_TOP + size * 0.65
        chars = []
        for char in text:
            width = ems(char) * size
            chars.append(
                ft.Container(
                    ft.Text(
                        char,
                        size=size,
                        weight=ft.FontWeight.BOLD,
                        font_family=font_for_text(text),
                        color=COLOR_ON_ACCENT,
                        no_wrap=True,
                        style=ft.TextStyle(height=1.3),
                    ),
                    offset=ft.Offset(
                        (self._center_x - cursor - width / 2) / width,
                        (_CENTER_Y + _MOUTH * _SCALE - middle_y) / (size * 1.3),
                    ),
                    scale=0.2,
                    opacity=0.0,
                    animate_offset=_FLY,
                    animate_scale=_FLY,
                    animate_opacity=ft.Animation(150, ft.AnimationCurve.EASE_OUT),
                )
            )
            cursor += width
        typed = self._beside(ft.Row(chars, spacing=0, tight=True), _TYPED_TOP)
        typed.opacity = 1.0
        return chars, typed

    def play(self) -> None:
        self._cover.layers.append(self._stage)
        update_control_if_mounted(self._cover.surface)
        for delay, step in self._steps():
            self._scope.later(self._cover.page, delay, step)

    def _steps(self) -> list[tuple[float, Callable[[], None]]]:
        pad = self._person.pad
        whole = Box(0, 0, COVER_WIDTH, COVER_HEIGHT)
        steps: list[tuple[float, Callable[[], None]]] = [
            (0.05, lambda: self._spread(self._flood, whole)),
            (0.4, self._lift),
            (0.56, self._cover_up),
            (1.0, lambda: self._raise(True, _SPRING)),
            (1.1, lambda: self._show(self._raise_word)),
            (2.2, lambda: self._hide(self._raise_word)),
            (2.2, self._approach),
            (2.4, lambda: self._show(self._hold_word)),
            (2.9, lambda: pad.pull_trigger(True)),
            (3.13, lambda: pad.squeeze_grip(True)),
            (3.3, lambda: self._hide(self._hold_word)),
            (3.32, lambda: self._rings.emit(self._scope, reach=2.7)),
            (4.4, lambda: self._aim(1.0, 0, 0, _GLIDE)),
            (4.55, lambda: self._show(self._speak_word)),
            (6.3, lambda: pad.pull_trigger(False)),
            (6.45, lambda: self._hide(self._speak_word)),
            (6.5, lambda: pad.squeeze_grip(False)),
            (6.55, lambda: self._raise(False, _GLIDE)),
            (6.75, lambda: self._hide(self._typed)),
            (6.85, lambda: self._show(self._done)),
            (7.1, self._draw),
            (8.35, self.land),
        ]
        pace = _TYPING_S / len(self._chars)
        steps += [
            (4.8 + index * pace, lambda char=char: self._fly(char))
            for index, char in enumerate(self._chars)
        ]
        steps += [
            (4.8 + index * 0.25, lambda index=index: self._person.nod(index % 2 == 0, _NOD))
            for index in range(6)
        ]
        return steps

    def _cover_up(self) -> None:
        if not self._covered:
            self._covered = True
            self._on_covered()

    def _lift(self) -> None:
        self._person.animate_offset = _SPRING
        self._person.offset = ft.Offset(0, 0)
        update_control_if_mounted(self._person)

    def _raise(self, raised: bool, animation: ft.Animation) -> None:
        self._raised = raised
        self._person.raise_hand(raised, animation)

    def _approach(self) -> None:
        x = COVER_WIDTH - _ZOOM_X if self._right else _ZOOM_X
        self._aim(_ZOOM, x - self._hand_x * _ZOOM, _ZOOM_Y - self._hand_y * _ZOOM, _GLIDE)

    def _aim(self, scale: float, x: float, y: float, animation: ft.Animation) -> None:
        self._camera.animate_scale = self._camera.animate_offset = animation
        self._camera.scale = ft.Scale(scale, alignment=ft.Alignment.TOP_LEFT)
        self._camera.offset = ft.Offset(x / COVER_WIDTH, y / COVER_HEIGHT)
        update_control_if_mounted(self._camera)

    def _show(self, word: ft.Container) -> None:
        motion.slide_in(word, dy=0.4, animation=_WORD_IN, scope=self._scope)

    @staticmethod
    def _hide(word: ft.Container) -> None:
        motion.cancel(word, update=False)
        word.animate_offset = word.animate_opacity = _WORD_OUT
        word.offset = ft.Offset(0, -0.4)
        word.opacity = 0.0
        update_control_if_mounted(word)

    @staticmethod
    def _fly(char: ft.Container) -> None:
        char.offset = ft.Offset(0, 0)
        char.scale = 1.0
        char.opacity = 1.0
        update_control_if_mounted(char)

    def _draw(self) -> None:
        self._mark.draw()
        update_control_if_mounted(self._mark)

    def land(self) -> None:
        if self._landed:
            return
        self._landed = True
        self._scope.reset(update=False)
        self._cover_up()
        landing = self._landing()
        part = COVER_WIDTH / len(landing.boxes)
        sheets = [
            self._sheet(Box(index * part, 0, part + 1, COVER_HEIGHT), _LAND)
            for index in range(len(landing.boxes))
        ]
        layers = self._stage.content.controls
        layers[layers.index(self._flood) : layers.index(self._flood) + 1] = sheets
        for word in (
            self._raise_word,
            self._hold_word,
            self._speak_word,
            self._typed,
            self._done,
        ):
            self._hide(word)
        settled = Person(_SCALE, ON_SURFACE, x=self._center_x, y=_CENTER_Y, raised=self._raised)
        settled.face(self._right)
        settled.opacity = 0.0
        self._camera.content.controls.append(settled)
        update_control_if_mounted(self._stage)
        self._person.nod(False, _NOD)
        self._person.pad.release()
        self._person.animate_offset = _LAND
        self._person.offset = ft.Offset(0, 0)
        self._person.raise_hand(True, _LAND)
        scale = landing.person_scale / _SCALE
        self._aim(
            scale,
            landing.person_x - self._center_x * scale,
            landing.person_y - _CENTER_Y * scale,
            _LAND,
        )
        page = self._cover.page
        self._scope.later(page, motion.ENTER_FRAME_S, lambda: settled.raise_hand(True, _LAND))
        self._scope.later(page, _INK_DELAY_S, lambda: self._change_ink(settled))
        for index, (sheet, box) in enumerate(zip(sheets, landing.boxes, strict=True)):
            self._scope.later(
                page,
                motion.ENTER_FRAME_S + index * 0.045,
                lambda sheet=sheet, box=box: self._spread(sheet, box),
            )
        self._scope.later(page, _LANDED_S, self._cover.close)

    def _change_ink(self, settled: Person) -> None:
        self._person.animate_opacity = settled.animate_opacity = _INK
        self._person.opacity = 0.0
        settled.opacity = 1.0
        update_control_if_mounted(self._camera)


__all__ = ["Box", "Landing", "VoiceControlIntro"]
