from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import flet as ft
import flet.canvas as cv

from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import update_control_if_mounted
from puripuly_heart.ui.theme import (
    COLOR_ON_ACCENT,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SURFACE,
)

_TRIGGER = "M-17 8C-17 -3 17 -3 17 8C17 22 20 38 25 53C28 65 17 69 0 69C-17 69 -28 65 -25 53C-20 38 -17 22 -17 8Z"
_HANDLE = (
    "M0 -88C36 -88 57 -69 57 -42C57 -20 42 -10 37 8L31 66C29 84 17 92 0 92"
    "C-17 92 -29 84 -31 66L-37 8C-42 -10 -57 -20 -57 -42C-57 -69 -36 -88 0 -88Z"
)
_GRIP = "M-45 -5H-27C-17 -5 -11 2 -11 11V17C-11 27 -17 33 -27 33H-45C-55 33 -61 27 -61 17V11C-61 2 -55 -5 -45 -5Z"
_SHOULDERS = (
    "M-36 70V126C-36 152 -62 160 -112 170C-176 184 -204 226 -204 296Q-204 340 -160 340"
    "H160Q204 340 204 296C204 226 176 184 112 170C62 160 36 152 36 126V70Z"
)
_HEAD = (
    "M0 -118C46 -118 84 -80 84 -34V14C84 60 46 98 0 98C-46 98 -84 60 -84 14V-34"
    "C-84 -80 -46 -118 0 -118Z"
)
_HEADSET = (
    "M-68 -60H68Q100 -60 100 -30V4Q100 36 68 36H42Q29 36 20 24Q0 0 -20 24"
    "Q-29 36 -42 36H-68Q-100 36 -100 4V-30Q-100 -60 -68 -60Z"
)
_SPEAKER = (
    "M-38 -11H-29L-17 -23Q-12 -27 -12 -20V20Q-12 27 -17 23L-29 11H-38Q-42 11 -42 7"
    "V-7Q-42 -11 -38 -11Z"
)
_WAVES = (
    "M-1 -11Q4 -7 4 0Q4 7 -1 11",
    "M11 -21Q20 -12 20 0Q20 12 11 21",
    "M23 -31Q36 -18 36 0Q36 18 23 31",
)
_BUZZ = ("M-31 -14L-38 -7L-31 0L-38 7L-31 14", "M31 -14L38 -7L31 0L38 7L31 14")
_CHAT_OFF = ("M4 5H20V16H8L4 20Z", "M3 3L21 21")

_HALO = 9
_PAD_WIDTH = 132
_PAD_HEIGHT = 192
_TRIGGER_WIDTH = 56
_TRIGGER_HEIGHT = 69
_TRIGGER_SCALE = 0.74
_TRIGGER_TOP = -66
_TRIGGER_PRESSED = 0.76
_LIP = 8
_GRIP_BOX = (-61, -5, 50, 38, 16)
_GRIP_TRAVEL = 11
_HELD = 0.95
_PRESS = ft.Animation(170, ft.AnimationCurve.EASE_OUT)
_RELEASE = ft.Animation(210, ft.AnimationCurve.EASE_OUT_BACK)

PERSON_SIZE = 480
PERSON_CENTER = (240, 130)
HAND = (-184, -4)
_HAND_SCALE = 0.86
_HAND_LOWERED = (-78, 326)
_HAND_LOWER = ft.Animation(190, ft.AnimationCurve.EASE_IN)
_HAND_RISE = ft.Animation(420, ft.AnimationCurve.EASE_OUT_BACK)
_NOD = 6

_CYCLE_S = 2.8
_LOUDEST = 3
RING_RADIUS = 118
_RING_WIDTH = 11
_RING_START = 0.7
_RING_GROW = ft.Animation(1230, ft.AnimationCurve.EASE_OUT_CUBIC)
_RING_APPEAR = ft.Animation(220, ft.AnimationCurve.EASE_OUT)
_RING_FADE = ft.Animation(1000, ft.AnimationCurve.EASE_OUT)
_RING_OPACITY = 0.75

_BAR_SHAPE = (6, 12, 20, 12, 6)
_BAR_STEP_S = 0.31
_BAR_MOVE = ft.Animation(310, ft.AnimationCurve.EASE_IN_OUT)
_BAR_LEVELS = (1.0, 0.72, 0.4, 0.62)


@dataclass(frozen=True, slots=True)
class Ink:
    ground: str
    control: str
    body: tuple[str, float]
    button: tuple[str, float]
    well: tuple[str, float]
    pressed: str = COLOR_ON_BACKGROUND


ON_SURFACE = Ink(
    COLOR_SURFACE,
    COLOR_PRIMARY,
    (COLOR_PRIMARY, 0.32),
    (COLOR_PRIMARY, 0.36),
    (ft.Colors.BLACK, 0.3),
)
ON_PRIMARY = Ink(
    COLOR_PRIMARY,
    COLOR_ON_ACCENT,
    (COLOR_ON_ACCENT, 1.0),
    (COLOR_ON_ACCENT, 0.62),
    (ft.Colors.BLACK, 0.22),
)


def trace(
    path: str, *, scale: float = 1.0, x: float = 0.0, y: float = 0.0, mirror: bool = False
) -> list[cv.Path.PathElement]:
    across = -scale if mirror else scale
    elements: list[cv.Path.PathElement] = []
    at_x = at_y = 0.0
    for command, body in re.findall(r"([MLHVCQZ])([^MLHVCQZ]*)", path):
        values = [float(value) for value in re.findall(r"-?\d*\.?\d+", body)]
        if command == "Z":
            elements.append(cv.Path.Close())
            continue
        if command == "H":
            values = [values[0], at_y]
        elif command == "V":
            values = [at_x, values[0]]
        at_x, at_y = values[-2:]
        points = [
            (x if index % 2 == 0 else y) + value * (across if index % 2 == 0 else scale)
            for index, value in enumerate(values)
        ]
        shape = {
            "M": cv.Path.MoveTo,
            "C": cv.Path.CubicTo,
            "Q": cv.Path.QuadraticTo,
        }.get(command, cv.Path.LineTo)
        elements.append(shape(*points))
    return elements


def _fill(elements: list[cv.Path.PathElement], color: str, opacity: float = 1.0) -> cv.Path:
    shade = color if opacity == 1.0 else ft.Colors.with_opacity(opacity, color)
    return cv.Path(elements, paint=ft.Paint(color=shade, style=ft.PaintingStyle.FILL))


def _line(elements: list[cv.Path.PathElement], color: str, width: float) -> cv.Path:
    return cv.Path(
        elements,
        paint=ft.Paint(
            color=color,
            stroke_width=width,
            stroke_cap=ft.StrokeCap.ROUND,
            stroke_join=ft.StrokeJoin.ROUND,
            style=ft.PaintingStyle.STROKE,
        ),
    )


def _layer(controls: Sequence[ft.Control], **box: object) -> ft.Container:
    return ft.Container(ft.Stack(list(controls), clip_behavior=ft.ClipBehavior.NONE), **box)


class Pad(ft.Container):
    def __init__(self, scale: float, ink: Ink, *, x: float, y: float) -> None:
        self._gear: dict[str, ft.Container] = {}
        center = (_PAD_WIDTH / 2, _PAD_HEIGHT / 2)
        size = scale * _TRIGGER_SCALE
        width, height = _TRIGGER_WIDTH * size, _TRIGGER_HEIGHT * size
        place = {
            "left": center[0] * scale - width / 2,
            "top": (center[1] + _TRIGGER_TOP) * scale,
            "width": width,
            "height": height,
        }

        def trigger(*layers: tuple[str, float]) -> cv.Canvas:
            return cv.Canvas(
                [
                    _fill(trace(_TRIGGER, scale=size, x=width / 2), color, opacity)
                    for color, opacity in layers
                ],
                width=width,
                height=height,
            )

        self._lip = ft.Container(
            trigger((ink.control, 1.0), ink.well),
            offset=ft.Offset(0, _LIP / _TRIGGER_HEIGHT),
            animate_offset=_PRESS,
            **place,
        )
        self._trigger = _layer(
            [
                trigger((ink.ground, 1.0), ink.button),
                self._pressed("trigger", trigger((ink.pressed, 1.0))),
            ],
            scale=ft.Scale(1.0, alignment=ft.Alignment.TOP_CENTER),
            animate_scale=_PRESS,
            **place,
        )
        left, top, grip_width, grip_height, radius = (value * scale for value in _GRIP_BOX)
        self._grip = _layer(
            [
                self._slab(color, opacity, grip_width, grip_height, radius)
                for color, opacity in ((ink.ground, 1.0), ink.button)
            ]
            + [
                self._pressed("grip", self._slab(ink.pressed, 1.0, grip_width, grip_height, radius))
            ],
            left=center[0] * scale + left,
            top=center[1] * scale + top,
            width=grip_width,
            height=grip_height,
            offset=ft.Offset(0, 0),
            animate_offset=_PRESS,
        )
        handle = trace(_HANDLE, scale=scale, x=center[0] * scale, y=center[1] * scale)
        self._held = _layer(
            [
                self._grip,
                cv.Canvas(
                    [_line(handle, ink.ground, _HALO * scale), _fill(handle, ink.control)],
                    width=_PAD_WIDTH * scale,
                    height=_PAD_HEIGHT * scale,
                ),
                self._lip,
                self._trigger,
            ],
            scale=1.0,
            animate_scale=_PRESS,
        )
        super().__init__(
            self._held,
            left=x - center[0] * scale,
            top=y - center[1] * scale,
            width=_PAD_WIDTH * scale,
            height=_PAD_HEIGHT * scale,
        )

    @staticmethod
    def _slab(
        color: str, opacity: float, width: float, height: float, radius: float
    ) -> ft.Container:
        shade = color if opacity == 1.0 else ft.Colors.with_opacity(opacity, color)
        return ft.Container(width=width, height=height, border_radius=radius, bgcolor=shade)

    def _pressed(self, name: str, art: ft.Control) -> ft.Container:
        self._gear[name] = ft.Container(art, opacity=0.0, animate_opacity=_PRESS)
        return self._gear[name]

    def _tint(self, name: str, down: bool) -> ft.Animation:
        animation = _PRESS if down else _RELEASE
        self._gear[name].opacity = 1.0 if down else 0.0
        return animation

    def pull_trigger(self, down: bool) -> None:
        animation = self._tint("trigger", down)
        self._trigger.animate_scale = animation
        self._trigger.scale = ft.Scale(
            _TRIGGER_PRESSED if down else 1.0, alignment=ft.Alignment.TOP_CENTER
        )
        self._lip.animate_offset = animation
        self._lip.offset = ft.Offset(0, 0 if down else _LIP / _TRIGGER_HEIGHT)
        update_control_if_mounted(self)

    def squeeze_grip(self, down: bool) -> None:
        animation = self._tint("grip", down)
        self._grip.animate_offset = animation
        self._grip.offset = ft.Offset(_GRIP_TRAVEL / _GRIP_BOX[2] if down else 0, 0)
        self._held.animate_scale = animation
        self._held.scale = _HELD if down else 1.0
        update_control_if_mounted(self)

    def release(self) -> None:
        self.pull_trigger(False)
        self.squeeze_grip(False)

    def face(self, right: bool) -> None:
        self.flip = ft.Flip(flip_x=right)


class Person(ft.Container):
    def __init__(self, scale: float, ink: Ink, *, x: float, y: float, raised: bool = True) -> None:
        size = PERSON_SIZE * scale
        center_x, center_y = (value * scale for value in PERSON_CENTER)
        self._center_x = center_x

        def drawn(path: str) -> list[cv.Path.PathElement]:
            return trace(path, scale=scale, x=center_x, y=center_y)

        self._head = ft.Container(
            cv.Canvas(
                [
                    _fill(drawn(_HEAD), ink.ground),
                    _fill(drawn(_HEAD), *ink.body),
                    _fill(drawn(_HEADSET), ink.pressed),
                ],
                width=size,
                height=size,
            ),
            offset=ft.Offset(0, 0),
        )
        self.pad = Pad(
            scale * _HAND_SCALE,
            ink,
            x=center_x + HAND[0] * scale,
            y=center_y + HAND[1] * scale,
        )
        self.pad.offset = self._hand_offset(raised)
        super().__init__(
            ft.Stack(
                [
                    cv.Canvas([_fill(drawn(_SHOULDERS), *ink.body)], width=size, height=size),
                    self._head,
                    self.pad,
                ],
                clip_behavior=ft.ClipBehavior.NONE,
            ),
            left=x - center_x,
            top=y - center_y,
            width=size,
            height=size,
        )

    @staticmethod
    def _hand_offset(raised: bool) -> ft.Offset:
        if raised:
            return ft.Offset(0, 0)
        return ft.Offset(
            _HAND_LOWERED[0] / (_PAD_WIDTH * _HAND_SCALE),
            _HAND_LOWERED[1] / (_PAD_HEIGHT * _HAND_SCALE),
        )

    def raise_hand(self, raised: bool, animation: ft.Animation) -> None:
        self.pad.animate_offset = animation
        self.pad.offset = self._hand_offset(raised)
        update_control_if_mounted(self.pad)

    def nod(self, down: bool, animation: ft.Animation) -> None:
        self._head.animate_offset = animation
        self._head.offset = ft.Offset(0, -_NOD / PERSON_SIZE if down else 0)
        update_control_if_mounted(self._head)

    def face(self, right: bool) -> None:
        self.flip = ft.Flip(flip_x=right)

    def stand(self, right: bool, *, x: float) -> None:
        self.face(right)
        self.animate_position = motion.INSTANT
        self.left = x - self._center_x
        self.pad.animate_opacity = self.pad.animate_offset = motion.INSTANT
        self.pad.opacity = 1.0
        self.pad.offset = self._hand_offset(True)

    def change_hand(self, right: bool, scope: motion.MotionScope, *, x: float) -> None:
        def turn() -> None:
            self.face(right)
            self.animate_position = _HAND_RISE
            self.left = x - self._center_x
            update_control_if_mounted(self)

        def rise() -> None:
            self.pad.animate_opacity = _HAND_RISE
            self.pad.opacity = 1.0
            self.raise_hand(True, _HAND_RISE)

        self.pad.animate_opacity = _HAND_LOWER
        self.pad.opacity = 0.0
        self.raise_hand(False, _HAND_LOWER)
        lowered_s = _HAND_LOWER.duration / 1000
        if not scope.later(self, lowered_s, turn, key=(self, "turn")):
            turn()
        if not scope.later(self, lowered_s + motion.ENTER_FRAME_S, rise, key=(self, "rise")):
            rise()


class Rings(ft.Stack):
    def __init__(self, scale: float, color: str, *, x: float, y: float, radius: float) -> None:
        self.level = 2
        size = (2 * radius + _RING_WIDTH) * scale
        self._rings = [
            ft.Container(
                left=x - size / 2,
                top=y - size / 2,
                width=size,
                height=size,
                border_radius=size / 2,
                border=ft.Border.all(_RING_WIDTH * scale, color),
                opacity=0.0,
                scale=_RING_START,
                animate_opacity=motion.INSTANT,
                animate_scale=motion.INSTANT,
            )
            for _ in range(_LOUDEST)
        ]
        super().__init__(
            self._rings, left=0, top=0, right=0, bottom=0, clip_behavior=ft.ClipBehavior.NONE
        )

    def emit(self, scope: motion.MotionScope, *, reach: float | None = None) -> None:
        end = reach if reach is not None else 0.95 + self.level / _LOUDEST * 0.55
        for index in range(self.level):
            ring = self._rings[index]
            start = index * 0.17
            scope.later(ring, start, lambda ring=ring: self._rest(ring))
            scope.later(ring, start + 0.03, lambda ring=ring: self._grow(ring, end))
            scope.later(ring, start + 0.26, lambda ring=ring: self._fade(ring))

    @staticmethod
    def _rest(ring: ft.Container) -> None:
        ring.animate_scale = ring.animate_opacity = motion.INSTANT
        ring.scale, ring.opacity = _RING_START, 0.0
        update_control_if_mounted(ring)

    @staticmethod
    def _grow(ring: ft.Container, end: float) -> None:
        ring.animate_scale, ring.animate_opacity = _RING_GROW, _RING_APPEAR
        ring.scale, ring.opacity = end, _RING_OPACITY
        update_control_if_mounted(ring)

    @staticmethod
    def _fade(ring: ft.Container) -> None:
        ring.animate_opacity = _RING_FADE
        ring.opacity = 0.0
        update_control_if_mounted(ring)

    def rest(self) -> None:
        for ring in self._rings:
            ring.animate_scale = ring.animate_opacity = motion.INSTANT
            ring.scale, ring.opacity = _RING_START, 0.0


class HoldLoop:
    def __init__(
        self, pad: Pad, rings: Rings, scope: motion.MotionScope, *, reach: float | None = None
    ) -> None:
        self.pad = pad
        self.rings = rings
        self._reach = reach
        self.haptics = False
        self._scope = scope

    def start(self) -> None:
        later = self._scope.later
        pad = self.pad
        if not later(pad, _CYCLE_S, self.start, key=self):
            return
        later(pad, 0.45, lambda: pad.pull_trigger(True), key=(self, "pull"))
        later(pad, 0.65, lambda: pad.squeeze_grip(True), key=(self, "squeeze"))
        later(pad, 0.84, self._answer, key=(self, "answer"))
        later(pad, 2.4, lambda: pad.pull_trigger(False), key=(self, "let go"))
        later(pad, 2.55, lambda: pad.squeeze_grip(False), key=(self, "relax"))

    def _answer(self) -> None:
        self.rings.emit(self._scope, reach=self._reach)
        if self.haptics:
            motion.shake(self.pad, amplitude=0.05, scope=self._scope)

    def rest(self) -> None:
        self.pad.release()
        self.rings.rest()


class VoiceBars(ft.Row):
    def __init__(
        self,
        *,
        unit: float,
        color: str,
        shape: Sequence[float] = _BAR_SHAPE,
        levels: Sequence[float] = _BAR_LEVELS,
        gap: float = 2,
        **box: object,
    ) -> None:
        self._levels = levels
        self._heights = [height * unit for height in shape]
        self._step = 0
        self._bars = [
            ft.Container(
                width=2 * unit,
                height=height,
                border_radius=unit,
                bgcolor=color,
                animate=_BAR_MOVE,
            )
            for height in self._heights
        ]
        super().__init__(
            self._bars,
            spacing=gap * unit,
            height=max(self._heights),
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            **box,
        )

    def start(self, scope: motion.MotionScope) -> None:
        self._step += 1
        for index, (bar, height) in enumerate(zip(self._bars, self._heights, strict=True)):
            bar.height = height * self._levels[(self._step + index * 3) % len(self._levels)]
        update_control_if_mounted(self)
        scope.later(self, _BAR_STEP_S, lambda: self.start(scope), key=self)

    def rest(self, scope: motion.MotionScope) -> None:
        scope.cancel(self)
        for bar in self._bars:
            bar.height = bar.width
        update_control_if_mounted(self)


type Badge = Callable[[str, str, float], list[cv.Shape]]


def hand_badge(right: bool) -> Badge:
    def shapes(color: str, ground: str, unit: float) -> list[cv.Shape]:
        def drawn(path: str, scale: float, x: float, y: float) -> list[cv.Path.PathElement]:
            side = -x if right else x
            return trace(
                path,
                scale=scale * unit,
                x=(52 + side) * unit,
                y=(52 + y) * unit,
                mirror=right,
            )

        headset = drawn(_HEADSET, 0.2, 10, -4)
        handle = drawn(_HANDLE, 0.2, -28, -5)
        return [
            _fill(drawn(_SHOULDERS, 0.2, 10, -4), color),
            _fill(drawn(_HEAD, 0.2, 10, -4), color),
            _line(headset, ground, 3.6 * unit),
            _fill(headset, color),
            _fill(drawn(_GRIP, 0.2, -28, -5), color),
            _line(handle, ground, 3.6 * unit),
            _fill(handle, color),
            _fill(drawn(_TRIGGER, 0.148, -28, -18.2), ground),
        ]

    return shapes


def sound_badge(level: int) -> Badge:
    def shapes(color: str, ground: str, unit: float) -> list[cv.Shape]:
        def drawn(path: str) -> list[cv.Path.PathElement]:
            return trace(path, scale=unit, x=52 * unit, y=52 * unit)

        return [_fill(drawn(_SPEAKER), color)] + [
            _line(
                drawn(wave),
                color if index < level else ft.Colors.with_opacity(0.2, color),
                7 * unit,
            )
            for index, wave in enumerate(_WAVES)
        ]

    return shapes


def haptics_badge(color: str, ground: str, unit: float) -> list[cv.Shape]:
    def drawn(path: str, scale: float = 1.0, y: float = 0.0) -> list[cv.Path.PathElement]:
        return trace(path, scale=scale * unit, x=54 * unit, y=(52 + y) * unit)

    handle = drawn(_HANDLE, 0.31)
    return [
        _fill(drawn(_GRIP, 0.31), color),
        _line(handle, ground, 5.6 * unit),
        _fill(handle, color),
        _fill(drawn(_TRIGGER, 0.23, -20.5), ground),
        *(
            _line(trace(path, scale=unit, x=52 * unit, y=52 * unit), color, 7 * unit)
            for path in _BUZZ
        ),
    ]


def chat_off(size: float, color: str, **box: object) -> cv.Canvas:
    return cv.Canvas(
        [_line(trace(path, scale=size / 24), color, size / 12) for path in _CHAT_OFF],
        width=size,
        height=size,
        **box,
    )


__all__ = [
    "HAND",
    "ON_PRIMARY",
    "ON_SURFACE",
    "RING_RADIUS",
    "Badge",
    "HoldLoop",
    "Ink",
    "Pad",
    "Person",
    "Rings",
    "VoiceBars",
    "chat_off",
    "hand_badge",
    "haptics_badge",
    "sound_badge",
]
