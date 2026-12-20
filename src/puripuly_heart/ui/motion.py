from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import flet as ft

from puripuly_heart.ui.flet_runtime import (
    control_page,
    is_control_mounted,
    update_control_if_mounted,
)

INSTANT = ft.Animation(0, ft.AnimationCurve.LINEAR)
ENTER_FRAME_S = 0.03

MODAL_START_SCALE = 0.9
MODAL_OPEN = ft.Animation(320, ft.AnimationCurve.EASE_OUT_BACK)
MODAL_CLOSE = ft.Animation(150, ft.AnimationCurve.EASE_OUT)
MODAL_OPEN_DELAY_S = ENTER_FRAME_S

PRESS_SCALE = 0.97
PRESS = ft.Animation(100, ft.AnimationCurve.EASE_OUT)
PRESS_HOLD_S = 0.1

BOUNCE_SCALE = 0.96
BOUNCE_DIP = ft.Animation(85, ft.AnimationCurve.EASE_OUT)
BOUNCE_HOLD_S = 0.085
BOUNCE = ft.Animation(600, ft.AnimationCurve.ELASTIC_OUT)

HOVER_LIFT_SCALE = 1.015
HOVER_LIFT = ft.Animation(190, ft.AnimationCurve.EASE_OUT)

FOLLOW = ft.Animation(60, ft.AnimationCurve.LINEAR)

SHAKE_AMPLITUDE = 0.025
SHAKE_STEP = ft.Animation(56, ft.AnimationCurve.EASE_IN_OUT)
SHAKE_PATTERN = (1.0, -0.75, 0.5, -0.25, 0.0)

NUDGE_DISTANCE = 0.2
NUDGE_OUT = ft.Animation(70, ft.AnimationCurve.EASE_OUT)
NUDGE_HOLD_S = 0.07
NUDGE_RETURN = ft.Animation(210, ft.AnimationCurve.EASE_OUT_BACK)

TEXT_SWAP = ft.Animation(200, ft.AnimationCurve.EASE_OUT_CUBIC)
TEXT_SWAP_OFFSET = 0.35

POP_SCALE = 0.84
POP = ft.Animation(230, ft.AnimationCurve.EASE_OUT_BACK)

_SCALE = "scale"
_OFFSET = "offset"
_OPACITY = "opacity"
_PADDING = "padding"
_STATE_ATTR = "_puripuly_motion"

Step = tuple[float, Callable[[], None]]


class _Timer:
    __slots__ = ("_callback", "_cancelled", "_handle")

    def __init__(
        self, loop: asyncio.AbstractEventLoop, delay: float, callback: Callable[[], None]
    ) -> None:
        self._callback: Callable[[], None] | None = callback
        self._cancelled = False
        self._handle: asyncio.TimerHandle | None = None
        if _running_loop() is loop:
            self._handle = loop.call_later(delay, self._fire)
        else:
            loop.call_soon_threadsafe(self._arm, loop, delay)

    def _arm(self, loop: asyncio.AbstractEventLoop, delay: float) -> None:
        if not self._cancelled:
            self._handle = loop.call_later(delay, self._fire)

    def _fire(self) -> None:
        callback = self._callback
        self._callback = None
        self._handle = None
        if callback is not None and not self._cancelled:
            callback()

    def cancel(self) -> None:
        self._cancelled = True
        self._callback = None
        handle = self._handle
        self._handle = None
        if handle is not None:
            handle.cancel()


@dataclass(eq=False)
class _MotionState:
    runs: dict[str, _Run] = field(default_factory=dict)
    hovered: bool = False
    lift: float = 1.0
    rest_padding: ft.Padding | None = None


class _Run:
    __slots__ = ("active", "channels", "control", "normalize", "scope", "timers")

    def __init__(
        self,
        control: ft.Control,
        channels: tuple[str, ...],
        normalize: Callable[[], None],
        scope: MotionScope | None,
    ) -> None:
        self.control = control
        self.channels = channels
        self.normalize = normalize
        self.scope = scope
        self.timers: list[_Timer] = []
        self.active = True

    def _detach(self) -> None:
        self.active = False
        for timer in self.timers:
            timer.cancel()
        self.timers.clear()
        state = _state(self.control)
        for channel in self.channels:
            if state.runs.get(channel) is self:
                del state.runs[channel]
        if self.scope is not None:
            self.scope._runs.discard(self)

    def cancel(self, *, update: bool) -> None:
        if not self.active:
            return
        self._detach()
        self.normalize()
        if update:
            update_control_if_mounted(self.control)

    def step(self, apply: Callable[[], None], last: bool) -> None:
        if not self.active:
            return
        if apply is _release:
            self._detach()
            return
        if not is_control_mounted(self.control):
            self.cancel(update=False)
            return
        apply()
        if last:
            self._detach()
        update_control_if_mounted(self.control)


def _release() -> None:
    """Final step marker: keeps channel ownership until the native tween has finished."""


class MotionScope:
    """Owns the delayed visual work started during one view lifetime."""

    def __init__(self) -> None:
        self._epoch = 0
        self._runs: set[_Run] = set()
        self._timers: dict[object, _Timer] = {}

    @property
    def epoch(self) -> int:
        return self._epoch

    def later(
        self,
        target: object,
        delay: float,
        callback: Callable[[], None],
        *,
        key: object | None = None,
    ) -> bool:
        """Runs `callback` after `delay` unless superseded by `key`, `cancel`, or `reset`."""
        loop = _loop_for(target)
        if loop is None:
            return False
        slot = object() if key is None else key
        self.cancel(slot)
        epoch = self._epoch

        def fire() -> None:
            if self._timers.get(slot) is timer:
                del self._timers[slot]
            if epoch == self._epoch:
                callback()

        timer = _Timer(loop, max(0.0, delay), fire)
        self._timers[slot] = timer
        return True

    def cancel(self, key: object) -> None:
        timer = self._timers.pop(key, None)
        if timer is not None:
            timer.cancel()

    def pending(self, key: object) -> bool:
        return key in self._timers

    def reset(self, *, update: bool = True) -> None:
        """Invalidates all scheduled work and leaves animated controls at rest.

        Pass `update=False` from unmount hooks: the controls are leaving the page.
        """
        self._epoch += 1
        timers = list(self._timers.values())
        self._timers.clear()
        for timer in timers:
            timer.cancel()
        for run in list(self._runs):
            run.cancel(update=update)


_SCRIM_ATTR = "_puripuly_modal_scrim"
_SCRIM_DISMISS_ATTR = "_puripuly_scrim_dismiss"
SCRIM_COLOR = ft.Colors.with_opacity(0.54, ft.Colors.BLACK)
SCRIM_FADE = ft.Animation(150, ft.AnimationCurve.EASE_OUT)


class ModalScrim:
    def __init__(self, control: ft.Control) -> None:
        self.control = control
        self._open: list[object] = []

    def attach(self, page: object) -> None:
        setattr(page, _SCRIM_ATTR, self)

    def opened(self, dialog: ft.AlertDialog) -> None:
        if not any(item is dialog for item in self._open):
            self._open.append(dialog)
        self._wrap_dismiss(dialog)
        self._sync()

    def closed(self, dialog: object | None) -> None:
        self._open = [item for item in self._open if item is not dialog]
        self._sync()

    def _wrap_dismiss(self, dialog: ft.AlertDialog) -> None:
        original = dialog.on_dismiss
        if getattr(original, _SCRIM_DISMISS_ATTR, False):
            return
        if inspect.iscoroutinefunction(original):

            async def dismissed(event: object = None) -> None:
                self.closed(dialog)
                await original(event)

        else:

            def dismissed(event: object = None) -> None:
                self.closed(dialog)
                if original is not None:
                    original(event)

        setattr(dismissed, _SCRIM_DISMISS_ATTR, True)
        dialog.on_dismiss = dismissed

    def _sync(self) -> None:
        opacity = 1.0 if self._open else 0.0
        if self.control.opacity != opacity:
            self.control.opacity = opacity
            update_control_if_mounted(self.control)


def _modal_scrim(page: object) -> ModalScrim | None:
    scrim = getattr(page, _SCRIM_ATTR, None)
    return scrim if isinstance(scrim, ModalScrim) else None


def show_modal(page: object, dialog: ft.AlertDialog) -> None:
    """Opens a dialog whose card grows from 90% with a small overshoot."""
    scrim = _modal_scrim(page)
    if scrim is not None:
        scrim.opened(dialog)
    content = dialog.content
    animated = isinstance(content, ft.Control) and _loop(page) is not None
    if not animated:
        page.show_dialog(dialog)
        return

    def start() -> None:
        content.animate_scale = MODAL_OPEN
        content.scale = MODAL_START_SCALE

    def open_() -> None:
        content.animate_scale = MODAL_OPEN
        content.scale = 1.0

    def normalize() -> None:
        content.scale = 1.0

    start()
    page.show_dialog(dialog)
    _run(
        content,
        (_SCALE,),
        [(MODAL_OPEN_DELAY_S, open_)],
        normalize,
        page=page,
        require_mount=False,
    )


def close_modal(page: object, dialog: ft.AlertDialog | None) -> None:
    """Shrinks the dialog card while the dialog route fades out."""
    content = getattr(dialog, "content", None)
    if isinstance(content, ft.Control):
        cancel(content, update=False)
        if content.scale is not None:
            content.animate_scale = MODAL_CLOSE
            content.scale = MODAL_START_SCALE
            update_control_if_mounted(content)
    closed = page.pop_dialog()
    scrim = _modal_scrim(page)
    if scrim is not None:
        scrim.closed(closed)


def rest_scale(control: ft.Control) -> float:
    """Current rest scale: the hover lift while hovered and enabled, otherwise 1.0."""
    state = _existing_state(control)
    if state is None or not state.hovered or getattr(control, "disabled", False):
        return 1.0
    return state.lift


def hover_lift(
    control: ft.Control,
    hovered: bool,
    *,
    scale: float = HOVER_LIFT_SCALE,
    animation: ft.Animation = HOVER_LIFT,
    update: bool = True,
) -> None:
    """Records hover and eases to the hover rest scale unless another scale effect owns it."""
    state = _state(control)
    state.hovered = hovered
    state.lift = scale
    if _SCALE in state.runs:
        return
    target = rest_scale(control)
    if control.scale == target:
        return
    control.animate_scale = animation
    control.scale = target
    if update:
        update_control_if_mounted(control)


def press(
    control: ft.Control,
    *,
    depth: float = PRESS_SCALE,
    rest: Callable[[], float] | None = None,
    animation: ft.Animation = PRESS,
    scope: MotionScope | None = None,
) -> None:
    """Dips a pressed control and lets it settle back to its latest rest scale."""
    resolve = _rest_resolver(control, rest)

    def dip() -> None:
        control.animate_scale = PRESS
        control.scale = depth

    def settle() -> None:
        control.animate_scale = animation
        control.scale = resolve()

    _run(control, (_SCALE,), [(0.0, dip), (PRESS_HOLD_S, settle)], settle, scope=scope)


def press_event(event: object) -> None:
    control = getattr(event, "control", None)
    if isinstance(control, ft.Control):
        press(control)


def bounce(
    control: ft.Control,
    *,
    rest: Callable[[], float] | None = None,
    scope: MotionScope | None = None,
) -> None:
    """Compresses a card to 96% and springs it back to its latest rest scale."""
    resolve = _rest_resolver(control, rest)

    def dip() -> None:
        control.animate_scale = BOUNCE_DIP
        control.scale = BOUNCE_SCALE

    def spring() -> None:
        control.animate_scale = BOUNCE
        control.scale = resolve()

    def settled() -> None:
        target = resolve()
        if control.scale != target:
            control.animate_scale = HOVER_LIFT
            control.scale = target

    def normalize() -> None:
        control.animate_scale = HOVER_LIFT
        control.scale = resolve()

    _run(
        control,
        (_SCALE,),
        [(0.0, dip), (BOUNCE_HOLD_S, spring), (BOUNCE_HOLD_S + BOUNCE.duration / 1000, settled)],
        normalize,
        scope=scope,
    )


def shake(
    control: ft.Control,
    *,
    amplitude: float = SHAKE_AMPLITUDE,
    scope: MotionScope | None = None,
) -> None:
    """Refusal feedback: a damped horizontal shake that ends at rest and cancels scale effects."""
    if _loop_for(control) is None:
        return
    cancel(control, channels=(_SCALE,), update=False)
    step_s = SHAKE_STEP.duration / 1000

    def to(fraction: float) -> Callable[[], None]:
        def apply() -> None:
            control.animate_offset = SHAKE_STEP
            control.offset = _feedback_offset(amplitude * fraction, 0)

        return apply

    steps = [(index * step_s, to(fraction)) for index, fraction in enumerate(SHAKE_PATTERN)]
    _run(control, (_OFFSET,), steps, _offset_rest(control), scope=scope)


def nudge(
    control: ft.Control,
    dx: float,
    dy: float,
    *,
    scope: MotionScope | None = None,
) -> None:
    """Moves a glyph briefly by a fraction of its size and springs it back."""

    def out() -> None:
        control.animate_offset = NUDGE_OUT
        control.offset = _feedback_offset(dx, dy)

    def back_with(curve: ft.Animation) -> Callable[[], None]:
        def apply() -> None:
            control.animate_offset = curve
            control.offset = _feedback_offset(0, 0)

        return apply

    _run(
        control,
        (_OFFSET,),
        [
            (0.0, out),
            (NUDGE_HOLD_S, back_with(NUDGE_RETURN)),
            (NUDGE_HOLD_S + NUDGE_RETURN.duration / 1000, _release),
        ],
        back_with(INSTANT),
        scope=scope,
    )


def _feedback_offset(dx: float, dy: float) -> ft.Offset:
    if dx == 0 and dy == 0:
        return ft.Offset(0, 0)
    return ft.Offset(dx, dy, transform_hit_tests=False)


def slide_in(
    control: ft.Control,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    animation: ft.Animation = TEXT_SWAP,
    fade: bool = True,
    delay: float = 0.0,
    page: object | None = None,
    scope: MotionScope | None = None,
) -> None:
    """Enters from an offset expressed as a fraction of the control's own size."""
    channels = (_OFFSET, _OPACITY) if fade else (_OFFSET,)

    def start() -> None:
        control.animate_offset = INSTANT
        control.offset = ft.Offset(dx, dy)
        if fade:
            control.animate_opacity = INSTANT
            control.opacity = 0.0

    def rest_with(curve: ft.Animation) -> Callable[[], None]:
        def apply() -> None:
            control.animate_offset = curve
            control.offset = ft.Offset(0, 0)
            if fade:
                control.animate_opacity = curve
                control.opacity = 1.0

        return apply

    _run(
        control,
        channels,
        [
            (0.0, start),
            (ENTER_FRAME_S + delay, rest_with(animation)),
            (ENTER_FRAME_S + delay + animation.duration / 1000, _release),
        ],
        rest_with(INSTANT),
        page=page,
        scope=scope,
    )


def slide_out(
    control: ft.Control,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    animation: ft.Animation = MODAL_CLOSE,
    delay: float = 0.0,
    page: object | None = None,
    scope: MotionScope | None = None,
) -> None:
    def show() -> None:
        control.animate_offset = INSTANT
        control.offset = ft.Offset(0, 0)
        control.animate_opacity = INSTANT
        control.opacity = 1.0
        control.visible = True

    def leave() -> None:
        control.animate_offset = animation
        control.offset = ft.Offset(dx, dy)
        control.animate_opacity = animation
        control.opacity = 0.0

    def hide() -> None:
        control.visible = False
        control.animate_offset = INSTANT
        control.offset = ft.Offset(0, 0)
        control.animate_opacity = INSTANT
        control.opacity = 0.0

    _run(
        control,
        (_OFFSET, _OPACITY),
        [
            (0.0, show),
            (ENTER_FRAME_S + delay, leave),
            (ENTER_FRAME_S + delay + animation.duration / 1000, hide),
        ],
        hide,
        page=page,
        scope=scope,
    )


def shift_in(
    container: ft.Container,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    animation: ft.Animation,
    fade: bool = True,
    delay: float = 0.0,
    page: object | None = None,
    scope: MotionScope | None = None,
) -> None:
    """Enters from a logical-pixel displacement by trading the container's rest padding.

    The container keeps a constant size: its rest padding must reserve at least `|dx|`
    on the side the content moves toward (`right` for positive dx, `bottom` for positive dy).
    """
    state = _state(container)
    if state.rest_padding is None:
        state.rest_padding = _padding(container.padding)
    rest = state.rest_padding
    shift_x = max(-rest.left, min(rest.right, dx))
    shift_y = max(-rest.top, min(rest.bottom, dy))
    shifted = ft.Padding(
        left=rest.left + shift_x,
        top=rest.top + shift_y,
        right=rest.right - shift_x,
        bottom=rest.bottom - shift_y,
    )
    channels = (_PADDING, _OPACITY) if fade else (_PADDING,)

    def start() -> None:
        container.animate = INSTANT
        container.padding = shifted
        if fade:
            container.animate_opacity = INSTANT
            container.opacity = 0.0

    def rest_with(curve: ft.Animation) -> Callable[[], None]:
        def apply() -> None:
            container.animate = curve
            container.padding = rest
            if fade:
                container.animate_opacity = curve
                container.opacity = 1.0

        return apply

    _run(
        container,
        channels,
        [
            (0.0, start),
            (ENTER_FRAME_S + delay, rest_with(animation)),
            (ENTER_FRAME_S + delay + animation.duration / 1000, _release),
        ],
        rest_with(INSTANT),
        page=page,
        scope=scope,
    )


def pop(
    control: ft.Control,
    *,
    start: float = POP_SCALE,
    peak: float | None = None,
    animation: ft.Animation = POP,
    delay: float = 0.0,
    rest: Callable[[], float] | None = None,
    page: object | None = None,
    scope: MotionScope | None = None,
) -> None:
    """Pops from `start` to rest; an explicit `peak` adds a distinct overshoot phase."""
    resolve = _rest_resolver(control, rest)
    begin = ENTER_FRAME_S + delay

    def shrink() -> None:
        control.animate_scale = INSTANT
        control.scale = start

    def settle_with(curve: ft.Animation) -> Callable[[], None]:
        def apply() -> None:
            control.animate_scale = curve
            control.scale = resolve()

        return apply

    steps: list[Step] = [(0.0, shrink)]
    if peak is None:
        steps.append((begin, settle_with(animation)))
    else:
        half = max(1, animation.duration // 2)

        def rise() -> None:
            control.animate_scale = ft.Animation(half, ft.AnimationCurve.EASE_OUT)
            control.scale = peak

        steps.append((begin, rise))
        steps.append(
            (
                begin + half / 1000,
                settle_with(ft.Animation(animation.duration - half, ft.AnimationCurve.EASE_IN_OUT)),
            )
        )
    steps.append((begin + animation.duration / 1000, _release))
    _run(control, (_SCALE,), steps, settle_with(INSTANT), page=page, scope=scope)


def is_animating(control: ft.Control) -> bool:
    state = _existing_state(control)
    return bool(state and state.runs)


def cancel(
    control: ft.Control,
    *,
    channels: Sequence[str] | None = None,
    update: bool = True,
) -> None:
    """Stops effects on `control` and returns their properties to rest."""
    state = _existing_state(control)
    if state is None:
        return
    runs = {run for channel, run in state.runs.items() if channels is None or channel in channels}
    for run in runs:
        run.cancel(update=False)
    if runs and update:
        update_control_if_mounted(control)


def _offset_rest(control: ft.Control) -> Callable[[], None]:
    def normalize() -> None:
        control.animate_offset = SHAKE_STEP
        control.offset = _feedback_offset(0, 0)

    return normalize


def _rest_resolver(control: ft.Control, rest: Callable[[], float] | None) -> Callable[[], float]:
    if rest is not None:
        return rest
    return lambda: rest_scale(control)


def _run(
    control: ft.Control,
    channels: tuple[str, ...],
    steps: Sequence[Step],
    normalize: Callable[[], None],
    *,
    page: object | None = None,
    scope: MotionScope | None = None,
    require_mount: bool = True,
) -> None:
    loop = _loop(page) if page is not None else _loop_for(control)
    if loop is None:
        return
    state = _state(control)
    superseded = {state.runs[channel] for channel in channels if channel in state.runs}
    for previous in superseded:
        previous.cancel(update=False)
    run = _Run(control, channels, normalize, scope)
    for channel in channels:
        state.runs[channel] = run
    if scope is not None:
        scope._runs.add(run)
    last_index = len(steps) - 1
    for index, (delay, apply) in enumerate(steps):
        last = index == last_index
        if delay <= 0.0:
            apply()
            if last:
                run._detach()
            continue
        callback = _guarded_step(run, apply, last, require_mount)
        run.timers.append(_Timer(loop, delay, callback))
    update_control_if_mounted(control)


def _guarded_step(
    run: _Run, apply: Callable[[], None], last: bool, require_mount: bool
) -> Callable[[], None]:
    if require_mount:
        return lambda: run.step(apply, last)

    def step() -> None:
        if not run.active:
            return
        apply()
        if last:
            run._detach()
        update_control_if_mounted(run.control)

    return step


def _padding(value: object) -> ft.Padding:
    if isinstance(value, ft.Padding):
        return value
    if isinstance(value, int | float):
        return ft.Padding.all(value)
    return ft.Padding.all(0)


def _state(control: ft.Control) -> _MotionState:
    state = _existing_state(control)
    if state is None:
        state = _MotionState()
        object.__setattr__(control, _STATE_ATTR, state)
    return state


def _existing_state(control: ft.Control) -> _MotionState | None:
    return getattr(control, _STATE_ATTR, None)


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _loop_for(target: object) -> asyncio.AbstractEventLoop | None:
    if isinstance(target, ft.Control):
        return _loop(control_page(target))
    return _loop(target)


def _loop(page: object) -> asyncio.AbstractEventLoop | None:
    try:
        loop = getattr(page, "loop", None)
    except Exception:
        return None
    if not isinstance(loop, asyncio.AbstractEventLoop) or loop.is_closed():
        return None
    return loop


__all__ = [
    "BOUNCE",
    "BOUNCE_HOLD_S",
    "BOUNCE_SCALE",
    "ENTER_FRAME_S",
    "FOLLOW",
    "HOVER_LIFT",
    "HOVER_LIFT_SCALE",
    "INSTANT",
    "MODAL_CLOSE",
    "MODAL_OPEN",
    "MODAL_START_SCALE",
    "ModalScrim",
    "MotionScope",
    "NUDGE_DISTANCE",
    "NUDGE_RETURN",
    "POP",
    "POP_SCALE",
    "PRESS",
    "PRESS_SCALE",
    "SCRIM_COLOR",
    "SCRIM_FADE",
    "SHAKE_AMPLITUDE",
    "TEXT_SWAP",
    "TEXT_SWAP_OFFSET",
    "bounce",
    "cancel",
    "close_modal",
    "hover_lift",
    "is_animating",
    "nudge",
    "pop",
    "press",
    "press_event",
    "rest_scale",
    "shake",
    "shift_in",
    "show_modal",
    "slide_in",
    "slide_out",
]
