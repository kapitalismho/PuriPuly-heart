from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import flet as ft

from puripuly_heart.config.settings_vnext.preset_schema import PRESET_SLOTS
from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS
from puripuly_heart.ui.theme import (
    COLOR_ON_PRIMARY_CONTAINER,
    COLOR_PRIMARY,
    COLOR_PRIMARY_CONTAINER,
    COLOR_SECONDARY,
    COLOR_SURFACE,
)

DECK_WIDTH = 600
DECK_HEIGHT = 339
DRAG_DEADZONE_PX = 16.0
DRAG_COMMIT_X_PX = 52.0
DRAG_COMMIT_Y_PX = 44.0
DRAG_FLICK_MIN_PX = 24.0
DRAG_FLICK_VELOCITY = 360.0
DRAG_FOLLOW = 0.68
DRAG_CATCH_UP_PX = 24.0
DRAG_SOFT_KNEE = 0.6
DRAG_LIMIT_X_PX = 145.0
DRAG_LIMIT_Y_PX = 108.0
DRAG_TILT_X_DEG_PER_PX = 0.016
DRAG_TILT_Y_DEG_PER_PX = 0.014
SWITCH_OFFSET_X = 0.08
SWITCH_OFFSET_Y = 0.12
CARD_RADIUS = FOUNDATION_DESIGN_TOKENS.radius.card
EMPTY_PLUS_ICON_SIZE = 62
EMPTY_PLUS_HOVER_SCALE = 1.08
GRIP_DOT_SIZE = 5
GRIP_DOT_COLUMN_SPACING = 6
GRIP_DOT_ROW_SPACING = 4
GRIP_TOP_PADDING = 11
GRIP_REST_OFFSET = ft.Offset(0, -0.35)
GRIP_IDLE_COLOR = ft.Colors.with_opacity(0.58, COLOR_SECONDARY)
BOTTOM_NEAR_COLOR = ft.Colors.with_opacity(0.76, COLOR_PRIMARY_CONTAINER)
BOTTOM_FAR_COLOR = ft.Colors.with_opacity(0.44, COLOR_PRIMARY_CONTAINER)
BOTTOM_NEAR_INSET_X = 16
BOTTOM_FAR_INSET_X = 34
BOTTOM_NEAR_TOP = 18
BOTTOM_FAR_TOP = 32
BOTTOM_NEAR_REST_PEEK = 4
BOTTOM_FAR_REST_PEEK = 7
BOTTOM_NEAR_REVEAL_PEEK = 7
BOTTOM_FAR_REVEAL_PEEK = 13
BOTTOM_NEAR_REST_OPACITY = 0.45
BOTTOM_FAR_REST_OPACITY = 0.25
BOTTOM_NEAR_REVEAL_OPACITY = 1.0
BOTTOM_FAR_REVEAL_OPACITY = 0.9
BOTTOM_FAR_STAGGER_S = 0.03
STACK_STAGGER_KEY = "preset_deck_bottom_far"


@dataclass(frozen=True, slots=True)
class DeckSlot:
    slot: int
    state: str
    pair: str
    title: str
    notice: str | None = None


def _neighbor(position: int, step: int) -> int:
    return PRESET_SLOTS[(PRESET_SLOTS.index(position) + step) % len(PRESET_SLOTS)]


def _event_position(event: object) -> tuple[float, float] | None:
    position = getattr(event, "global_position", None) or getattr(event, "local_position", None)
    if position is None:
        return None
    return float(position.x), float(position.y)


def _axis_velocity(event: object, axis: str) -> float:
    velocity = getattr(event, "velocity", None)
    if velocity is None:
        return 0.0
    return float(velocity.y if axis == "y" else velocity.x)


def _drag_shift(primary: float, slack: float, limit: float) -> float:
    distance = abs(primary)
    if distance <= slack:
        return 0.0
    travel = distance - slack * math.exp((slack - distance) / DRAG_CATCH_UP_PX)
    shift = travel * DRAG_FOLLOW
    knee = limit * DRAG_SOFT_KNEE
    if shift > knee:
        shift = knee + (limit - knee) * math.tanh((shift - knee) / (limit - knee))
    return math.copysign(shift, primary)


class PresetDeck(ft.Container):
    def __init__(
        self,
        *,
        language_card: ft.Control,
        on_select: Callable[[int], None],
        on_create: Callable[[int], None],
        on_refuse: Callable[[str], None] | None = None,
        on_hover_change: Callable[[bool], None] | None = None,
        motion_scope: motion.MotionScope,
    ) -> None:
        self._language_card = language_card
        self._on_select = on_select
        self._on_create = on_create
        self._on_refuse = on_refuse
        self._on_hover_change = on_hover_change
        self._motion = motion_scope
        self._slots: dict[int, DeckSlot] = {}
        self._active: int | None = None
        self._position = 1
        self._browsing = False
        self._hovered = False
        self._dragging = False
        self._drag_start: tuple[float, float] | None = None
        self._drag_axis: str | None = None
        self._drag_delta = 0.0
        self._drag_slack = 0.0
        self._drag_engaged = False
        self._editor_open = False

        self._bottom_far = ft.Container(
            bgcolor=BOTTOM_FAR_COLOR,
            border_radius=CARD_RADIUS,
            left=BOTTOM_FAR_INSET_X,
            right=BOTTOM_FAR_INSET_X,
            top=BOTTOM_FAR_TOP,
            bottom=-BOTTOM_FAR_REST_PEEK,
            opacity=BOTTOM_FAR_REST_OPACITY,
            animate_position=motion.HOVER_LIFT,
            animate_opacity=motion.HOVER_LIFT,
            animate=motion.HOVER_LIFT,
            on_click=lambda _e: self._bottom_click(2),
            on_hover=lambda e: self._bottom_hover(self._bottom_far, BOTTOM_FAR_COLOR, e),
        )
        self._bottom_near = ft.Container(
            bgcolor=BOTTOM_NEAR_COLOR,
            border_radius=CARD_RADIUS,
            left=BOTTOM_NEAR_INSET_X,
            right=BOTTOM_NEAR_INSET_X,
            top=BOTTOM_NEAR_TOP,
            bottom=-BOTTOM_NEAR_REST_PEEK,
            opacity=BOTTOM_NEAR_REST_OPACITY,
            animate_position=motion.HOVER_LIFT,
            animate_opacity=motion.HOVER_LIFT,
            animate=motion.HOVER_LIFT,
            on_click=lambda _e: self._bottom_click(1),
            on_hover=lambda e: self._bottom_hover(self._bottom_near, BOTTOM_NEAR_COLOR, e),
        )

        self._preview_pair = ft.Text(
            "", size=38, weight=ft.FontWeight.W_800, color=COLOR_ON_PRIMARY_CONTAINER
        )
        self._preview_title = ft.Text(
            "",
            size=16,
            weight=ft.FontWeight.W_800,
            color=ft.Colors.with_opacity(0.78, COLOR_ON_PRIMARY_CONTAINER),
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._under = ft.Container(
            content=ft.Column(
                [self._preview_pair, self._preview_title],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=8,
            ),
            bgcolor=COLOR_PRIMARY_CONTAINER,
            border_radius=CARD_RADIUS,
            opacity=0.0,
            animate_opacity=motion.MODAL_CLOSE,
        )
        under_lane = ft.TransparentPointer(
            content=self._under,
            left=0,
            right=0,
            top=0,
            bottom=0,
        )
        self._empty_icon = ft.Icon(
            ft.Icons.ADD_ROUNDED, size=EMPTY_PLUS_ICON_SIZE, color=COLOR_SECONDARY
        )
        self._plus = ft.Container(
            content=self._empty_icon,
            alignment=ft.Alignment.CENTER,
            scale=1.0,
            animate_scale=motion.HOVER_LIFT,
        )
        self._empty_card = ft.Container(
            content=self._plus,
            bgcolor=COLOR_SURFACE,
            border_radius=CARD_RADIUS,
            expand=True,
            alignment=ft.Alignment.CENTER,
            on_click=self._create_click,
            on_hover=self._plus_hover,
            on_tap_down=lambda _e: motion.press(self._plus, scope=self._motion),
            visible=False,
        )
        self._grip_dots = [
            ft.Container(
                width=GRIP_DOT_SIZE,
                height=GRIP_DOT_SIZE,
                border_radius=999,
                bgcolor=GRIP_IDLE_COLOR,
                animate=motion.HOVER_LIFT,
            )
            for _ in range(6)
        ]
        self._grip = ft.Container(
            content=ft.Column(
                [
                    ft.Row(self._grip_dots[:3], spacing=GRIP_DOT_COLUMN_SPACING, tight=True),
                    ft.Row(self._grip_dots[3:], spacing=GRIP_DOT_COLUMN_SPACING, tight=True),
                ],
                spacing=GRIP_DOT_ROW_SPACING,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            padding=ft.Padding.only(top=GRIP_TOP_PADDING),
            opacity=0.0,
            offset=GRIP_REST_OFFSET,
            animate_opacity=motion.MODAL_CLOSE,
            animate_offset=motion.MODAL_CLOSE,
        )
        grip_lane = ft.TransparentPointer(
            content=ft.Container(
                content=self._grip,
                alignment=ft.Alignment.TOP_CENTER,
            ),
            left=0,
            right=0,
            top=0,
            bottom=0,
        )
        self._front_content = ft.Stack(
            [self._language_card, self._empty_card, grip_lane],
            expand=True,
            fit=ft.StackFit.EXPAND,
        )
        self._gesture = ft.GestureDetector(
            content=self._front_content,
            on_pan_start=self._drag_begin,
            on_pan_update=self._drag_update,
            on_pan_end=self._drag_end,
            on_pan_cancel=lambda _e: self._drag_end(None),
            drag_interval=16,
            mouse_cursor=ft.MouseCursor.GRAB,
        )
        self._front = ft.Container(
            content=self._gesture,
            left=0,
            right=0,
            top=0,
            bottom=0,
            scale=ft.Scale(1.0),
            offset=ft.Offset(0, 0),
            rotate=ft.Rotate(0),
            opacity=1.0,
            animate_scale=motion.HOVER_LIFT,
            animate_offset=motion.TEXT_SWAP,
            animate_rotation=motion.TEXT_SWAP,
            animate_opacity=motion.TEXT_SWAP,
        )
        stack = ft.Stack(
            [self._bottom_far, self._bottom_near, under_lane, self._front],
            expand=True,
            clip_behavior=ft.ClipBehavior.NONE,
        )
        super().__init__(content=stack, expand=True, on_hover=self._stage_hover)
        self._sync_visuals(animate=False)

    @property
    def position(self) -> int:
        return self._position

    def set_slots(self, slots: dict[int, DeckSlot], active: int | None) -> None:
        self._slots = dict(slots)
        previous = self._active
        self._active = active
        if not self._browsing and not self._dragging:
            target = active if active is not None else self._position
            if target != self._position or previous != active:
                self._position = target
        self._sync_front()

    def set_editor_open(self, open_: bool) -> None:
        self._editor_open = open_
        if not open_ and not self._hovered:
            self.return_to_active()

    def return_to_active(self) -> None:
        if not self._browsing:
            return
        self._browsing = False
        if self._active is not None:
            self._position = self._active
        self._sync_front()
        self._sync_visuals(animate=True)

    def refuse(self, message: str | None) -> None:
        if self._browsing:
            self.return_to_active()
        elif self._active is not None and self._position != self._active:
            self._position = self._active
            self._sync_front()
            self._sync_visuals(animate=True)
        motion.shake(self._front, scope=self._motion)
        if message and self._on_refuse is not None:
            self._on_refuse(message)

    def switched(self, slot: int, direction: int, *, axis: str = "x") -> None:
        self._browsing = False
        self._position = slot
        self._sync_front()
        self._sync_visuals(animate=True)
        self._slide_front(direction, axis)

    def _slide_front(self, direction: int, axis: str) -> None:
        if axis == "y":
            motion.slide_in(self._front, dy=SWITCH_OFFSET_Y * direction, scope=self._motion)
        else:
            motion.slide_in(self._front, dx=SWITCH_OFFSET_X * direction, scope=self._motion)

    def _sync_front(self) -> None:
        entry = self._slots.get(self._position)
        empty = self._browsing and entry is not None and entry.state == "empty"
        self._empty_card.visible = empty
        self._language_card.visible = not empty
        update_control_if_mounted(self._front_content)

    def _apply_bottom_far(self, *, revealed: bool, animate: bool) -> None:
        curve = (
            (motion.HOVER_LIFT if revealed else motion.MODAL_CLOSE) if animate else motion.INSTANT
        )
        self._bottom_far.animate_position = curve
        self._bottom_far.animate_opacity = curve
        self._bottom_far.bottom = -BOTTOM_FAR_REVEAL_PEEK if revealed else -BOTTOM_FAR_REST_PEEK
        self._bottom_far.opacity = (
            BOTTOM_FAR_REVEAL_OPACITY if revealed else BOTTOM_FAR_REST_OPACITY
        )
        if not revealed:
            self._bottom_far.bgcolor = BOTTOM_FAR_COLOR

    def _sync_visuals(self, *, animate: bool) -> None:
        revealed = self._hovered or self._dragging
        enter_opacity = motion.HOVER_LIFT if animate else motion.INSTANT
        enter_offset = motion.TEXT_SWAP if animate else motion.INSTANT
        exit_curve = motion.MODAL_CLOSE if animate else motion.INSTANT
        stack_curve = enter_opacity if revealed else exit_curve

        self._bottom_near.animate_position = stack_curve
        self._bottom_near.animate_opacity = stack_curve
        self._bottom_near.bottom = -BOTTOM_NEAR_REVEAL_PEEK if revealed else -BOTTOM_NEAR_REST_PEEK
        self._bottom_near.opacity = (
            BOTTOM_NEAR_REVEAL_OPACITY if revealed else BOTTOM_NEAR_REST_OPACITY
        )
        if not revealed:
            self._bottom_near.bgcolor = BOTTOM_NEAR_COLOR

        self._motion.cancel(STACK_STAGGER_KEY)
        if revealed and animate:

            def reveal_far() -> None:
                self._apply_bottom_far(revealed=True, animate=True)
                update_control_if_mounted(self._bottom_far)

            if not self._motion.later(
                self, BOTTOM_FAR_STAGGER_S, reveal_far, key=STACK_STAGGER_KEY
            ):
                self._apply_bottom_far(revealed=True, animate=True)
        else:
            self._apply_bottom_far(revealed=revealed, animate=animate)

        self._grip.animate_opacity = enter_opacity if revealed else exit_curve
        self._grip.animate_offset = enter_offset if revealed else exit_curve
        self._grip.opacity = 1.0 if revealed else 0.0
        self._grip.offset = ft.Offset(0, 0) if revealed else GRIP_REST_OFFSET
        dot_color = COLOR_SECONDARY if self._dragging else GRIP_IDLE_COLOR
        for dot in self._grip_dots:
            dot.bgcolor = dot_color
        self._front.animate_scale = motion.HOVER_LIFT if animate else motion.INSTANT
        self._front.scale = ft.Scale(motion.HOVER_LIFT_SCALE if self._dragging else 1.0)
        self._gesture.mouse_cursor = (
            ft.MouseCursor.GRABBING if self._dragging else ft.MouseCursor.GRAB
        )
        update_control_if_mounted(self)

    def _bottom_hover(self, card: ft.Container, rest_color: str, event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event) and (self._hovered or self._dragging)
        card.bgcolor = COLOR_PRIMARY_CONTAINER if hovered else rest_color
        update_control_if_mounted(card)

    def _bottom_click(self, step: int) -> None:
        if not (self._hovered or self._dragging):
            return
        self._choose(_neighbor(self._position, step), 1, axis="y")

    def _stage_hover(self, event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event)
        if hovered == self._hovered:
            return
        self._hovered = hovered
        if self._on_hover_change is not None:
            self._on_hover_change(hovered)
        if not hovered and not self._editor_open and not self._dragging:
            self.return_to_active()
        if not self._dragging:
            self._sync_visuals(animate=True)

    def _choose(self, slot: int, direction: int, *, axis: str = "x") -> None:
        entry = self._slots.get(slot)
        if entry is None:
            return
        if entry.state == "empty":
            self._browsing = True
            self._position = slot
            self._sync_front()
            self._sync_visuals(animate=True)
            self._slide_front(direction, axis)
            return
        if entry.state == "unavailable":
            self.refuse(entry.notice or entry.title)
            return
        self.switched(slot, direction, axis=axis)
        self._on_select(slot)

    def _create_click(self, _event: object) -> None:
        if self._browsing:
            self._on_create(self._position)

    def _plus_hover(self, event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event)
        self._empty_icon.color = COLOR_PRIMARY if hovered else COLOR_SECONDARY
        motion.hover_lift(
            self._plus,
            hovered,
            scale=EMPTY_PLUS_HOVER_SCALE,
            animation=motion.HOVER_LIFT,
            update=False,
        )
        update_control_if_mounted(self._plus)

    def _drag_begin(self, event: ft.DragStartEvent) -> None:
        self._drag_start = _event_position(event)
        self._drag_axis = None
        self._drag_delta = 0.0
        self._drag_slack = 0.0
        self._drag_engaged = False

    def _drag_update(self, event: ft.DragUpdateEvent) -> None:
        if self._drag_start is None:
            return
        position = _event_position(event)
        if position is None:
            return
        dx = position[0] - self._drag_start[0]
        dy = position[1] - self._drag_start[1]
        if not self._drag_engaged:
            distance = math.hypot(dx, dy)
            if distance < DRAG_DEADZONE_PX:
                return
            self._drag_axis = "x" if abs(dx) >= abs(dy) else "y"
            engaged = dy if self._drag_axis == "y" else dx
            self._drag_slack = DRAG_DEADZONE_PX * abs(engaged) / distance
            self._drag_engaged = True
            self._dragging = True
            motion.cancel(self._front, channels=("offset",), update=False)
            self._front.animate_offset = motion.FOLLOW
            self._front.animate_rotation = motion.FOLLOW
            self._under.animate_opacity = motion.FOLLOW
            self._sync_visuals(animate=True)
        if self._drag_axis == "y":
            primary = dy
            commit = DRAG_COMMIT_Y_PX
            shift = _drag_shift(dy, self._drag_slack, DRAG_LIMIT_Y_PX)
            self._front.offset = ft.Offset(0, shift / DECK_HEIGHT)
            self._front.rotate = ft.Rotate(math.radians(shift * DRAG_TILT_Y_DEG_PER_PX))
        else:
            primary = dx
            commit = DRAG_COMMIT_X_PX
            shift = _drag_shift(dx, self._drag_slack, DRAG_LIMIT_X_PX)
            self._front.offset = ft.Offset(shift / DECK_WIDTH, 0)
            self._front.rotate = ft.Rotate(math.radians(shift * DRAG_TILT_X_DEG_PER_PX))
        self._drag_delta = primary
        entry = self._slots.get(_neighbor(self._position, 1 if primary < 0 else -1))
        if entry is not None:
            self._preview_pair.value = entry.pair
            self._preview_title.value = entry.title
        self._under.opacity = min(1.0, abs(primary) / commit)
        update_control_if_mounted(self)

    def _drag_end(self, event: ft.DragEndEvent | None) -> None:
        engaged = self._drag_engaged
        start = self._drag_start
        delta = self._drag_delta
        axis = self._drag_axis or "x"
        if engaged and start is not None and event is not None:
            end_pos = _event_position(event)
            if end_pos is not None:
                delta = (end_pos[1] - start[1]) if axis == "y" else (end_pos[0] - start[0])
        self._drag_start = None
        self._drag_axis = None
        self._drag_engaged = False
        self._drag_delta = 0.0
        self._drag_slack = 0.0
        if not engaged:
            return
        self._dragging = False
        commit = DRAG_COMMIT_Y_PX if axis == "y" else DRAG_COMMIT_X_PX
        velocity = _axis_velocity(event, axis) if event is not None else 0.0
        flicked = (
            abs(delta) >= DRAG_FLICK_MIN_PX
            and abs(velocity) >= DRAG_FLICK_VELOCITY
            and delta * velocity > 0
        )
        committed = abs(delta) >= commit or flicked
        settle = motion.TEXT_SWAP if committed else motion.NUDGE_RETURN
        self._under.animate_opacity = motion.INSTANT if committed else motion.MODAL_CLOSE
        self._under.opacity = 0.0
        self._front.animate_offset = settle
        self._front.animate_rotation = settle
        self._front.offset = ft.Offset(0, 0)
        self._front.rotate = ft.Rotate(0)
        if committed:
            step = 1 if delta < 0 else -1
            self._choose(_neighbor(self._position, step), step, axis=axis)
        elif not self._hovered and not self._editor_open:
            self.return_to_active()
        self._sync_visuals(animate=True)


__all__ = ["DeckSlot", "PresetDeck"]
