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
    COLOR_ON_BACKGROUND,
    COLOR_ON_PRIMARY_CONTAINER,
    COLOR_PRIMARY,
    COLOR_PRIMARY_CONTAINER,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_SURFACE_DIM,
    COLOR_SURFACE_TONAL,
)

DECK_WIDTH = 600
DRAG_DEADZONE_PX = 16.0
DRAG_COMMIT_PX = 52.0
DRAG_DOMINANCE = 1.15
DRAG_FOLLOW = 0.68
DRAG_LIMIT_PX = 145.0
DRAG_TILT_DEG_PER_PX = 0.016
EDGE_RESISTANCE = 0.16
EDGE_SHAKE_PX = 34.0
FAR_STAGGER_S = 0.035
WHISPER_S = 1.25
SWITCH_OFFSET = 0.08
CARD_RADIUS = FOUNDATION_DESIGN_TOKENS.radius.card
EMPTY_PLUS_SIZE = 84
EMPTY_PLUS_RADIUS = 22
WHISPER_FADE = ft.Animation(180, ft.AnimationCurve.EASE_OUT)
UNDER_FADE = ft.Animation(120, ft.AnimationCurve.EASE_OUT)
SIDE_HOVER = ft.Animation(190, ft.AnimationCurve.EASE_OUT)


@dataclass(frozen=True, slots=True)
class DeckSlot:
    slot: int
    state: str
    pair: str
    title: str
    notice: str | None = None


@dataclass(frozen=True, slots=True)
class _SidePlacement:
    left: float
    right: float
    inset: float
    tucked: float


def _yield_for(slot: int) -> tuple[float, float]:
    if slot == 1:
        return 0.0, 20.0
    if slot == 3:
        return 20.0, 0.0
    return 12.0, 12.0


def _placements(slot: int) -> dict[str, _SidePlacement | None]:
    if slot == 1:
        return {
            "right_near": _SidePlacement(26, 10, 10, -16 / DECK_WIDTH),
            "right_far": _SidePlacement(38, 0, 20, -26 / DECK_WIDTH),
            "left_near": None,
            "left_far": None,
        }
    if slot == 3:
        return {
            "left_near": _SidePlacement(10, 26, 10, 16 / DECK_WIDTH),
            "left_far": _SidePlacement(0, 38, 20, 26 / DECK_WIDTH),
            "right_near": None,
            "right_far": None,
        }
    return {
        "left_near": _SidePlacement(0, 32, 12, 16 / DECK_WIDTH),
        "right_near": _SidePlacement(32, 0, 12, -16 / DECK_WIDTH),
        "left_far": None,
        "right_far": None,
    }


def _side_target(position: int, side: str) -> int:
    step = {"left_near": -1, "left_far": -2, "right_near": 1, "right_far": 2}[side]
    if position == 2:
        step = -1 if side == "left_near" else 1
    return position + step


class PresetDeck(ft.Container):
    def __init__(
        self,
        *,
        language_card: ft.Control,
        on_select: Callable[[int], None],
        on_create: Callable[[int], None],
        on_hover_change: Callable[[bool], None] | None = None,
        empty_label: str,
        motion_scope: motion.MotionScope,
    ) -> None:
        self._language_card = language_card
        self._on_select = on_select
        self._on_create = on_create
        self._on_hover_change = on_hover_change
        self._motion = motion_scope
        self._slots: dict[int, DeckSlot] = {}
        self._active: int | None = None
        self._position = 1
        self._browsing = False
        self._hovered = False
        self._dragging = False
        self._drag_start: tuple[float, float] | None = None
        self._drag_dx = 0.0
        self._drag_engaged = False
        self._editor_open = False
        self._whisper_epoch = 0

        self._sides = {
            name: ft.Container(
                bgcolor=COLOR_SURFACE_DIM if name.endswith("far") else COLOR_SURFACE_TONAL,
                border_radius=CARD_RADIUS,
                left=0,
                right=0,
                top=10,
                bottom=10,
                opacity=0.0,
                offset=ft.Offset(0, 0),
                animate_opacity=motion.MODAL_CLOSE,
                animate_offset=motion.MODAL_CLOSE,
                animate_position=motion.MODAL_CLOSE,
                animate=SIDE_HOVER,
                visible=False,
                on_click=lambda _e, side=name: self._side_click(side),
                on_hover=lambda e, side=name: self._side_hover(side, e),
            )
            for name in ("left_far", "right_far", "left_near", "right_near")
        }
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
            left=0,
            right=0,
            top=0,
            bottom=0,
            opacity=0.0,
            animate_opacity=UNDER_FADE,
            visible=False,
        )
        self._plus = ft.Container(
            content=ft.Icon(ft.Icons.ADD_ROUNDED, size=40, color=COLOR_SECONDARY),
            width=EMPTY_PLUS_SIZE,
            height=EMPTY_PLUS_SIZE,
            border_radius=EMPTY_PLUS_RADIUS,
            border=ft.Border.all(2.5, COLOR_SECONDARY),
            bgcolor=COLOR_SURFACE_TONAL,
            alignment=ft.Alignment.CENTER,
            scale=1.0,
            animate=ft.Animation(150, ft.AnimationCurve.EASE_OUT),
            animate_scale=motion.POP,
            on_click=self._create_click,
            on_hover=self._plus_hover,
            on_tap_down=lambda _e: motion.press(self._plus, scope=self._motion),
        )
        self._plus_label = ft.Text(
            empty_label, size=21, weight=ft.FontWeight.W_800, color=COLOR_SECONDARY
        )
        self._empty_card = ft.Container(
            content=ft.Column(
                [self._plus, self._plus_label],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=14,
            ),
            bgcolor=COLOR_SURFACE,
            border_radius=CARD_RADIUS,
            expand=True,
            alignment=ft.Alignment.CENTER,
            visible=False,
        )
        self._front_content = ft.Stack(
            [self._language_card, self._empty_card], expand=True, fit=ft.StackFit.EXPAND
        )
        self._gesture = ft.GestureDetector(
            content=self._front_content,
            on_pan_start=self._drag_begin,
            on_pan_update=self._drag_update,
            on_pan_end=self._drag_end,
            on_pan_cancel=lambda _e: self._drag_end(None),
            drag_interval=16,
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
            animate_scale=motion.MODAL_CLOSE,
            animate_offset=motion.TEXT_SWAP,
            animate_rotation=motion.TEXT_SWAP,
            animate_opacity=motion.TEXT_SWAP,
        )
        self._whisper_text = ft.Text(
            "", size=14, weight=ft.FontWeight.W_800, color=COLOR_SURFACE, no_wrap=True
        )
        self._whisper = ft.Container(
            content=self._whisper_text,
            bgcolor=COLOR_ON_BACKGROUND,
            border_radius=999,
            padding=ft.Padding.symmetric(horizontal=16, vertical=6),
            opacity=0.0,
            offset=ft.Offset(0, 0.35),
            animate_opacity=WHISPER_FADE,
            animate_offset=motion.TEXT_SWAP,
        )
        whisper_lane = ft.TransparentPointer(
            content=ft.Container(
                content=ft.Row([self._whisper], alignment=ft.MainAxisAlignment.CENTER),
                alignment=ft.Alignment.BOTTOM_CENTER,
                padding=ft.Padding.only(bottom=12),
            ),
            left=0,
            right=0,
            top=0,
            bottom=0,
        )
        stack = ft.Stack(
            [
                self._sides["left_far"],
                self._sides["right_far"],
                self._sides["left_near"],
                self._sides["right_near"],
                self._under,
                self._front,
                whisper_lane,
            ],
            expand=True,
            clip_behavior=ft.ClipBehavior.NONE,
        )
        super().__init__(content=stack, expand=True, on_hover=self._stage_hover)
        self._sync_geometry(animate=False)

    @property
    def position(self) -> int:
        return self._position

    def set_empty_label(self, label: str) -> None:
        self._plus_label.value = label
        update_control_if_mounted(self._plus_label)

    def set_slots(self, slots: dict[int, DeckSlot], active: int | None) -> None:
        self._slots = dict(slots)
        previous = self._active
        self._active = active
        if not self._browsing and not self._dragging:
            target = active if active is not None else self._position
            if target != self._position or previous != active:
                self._position = target
                self._sync_geometry(animate=self._hovered)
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
        self._sync_geometry(animate=True)

    def refuse(self, message: str | None) -> None:
        if self._browsing:
            self.return_to_active()
        elif self._active is not None and self._position != self._active:
            self._position = self._active
            self._sync_front()
            self._sync_geometry(animate=True)
        motion.shake(self._front, scope=self._motion)
        if message:
            self.whisper(message)

    def whisper(self, text: str, *, seconds: float = WHISPER_S) -> None:
        self._whisper_epoch += 1
        epoch = self._whisper_epoch
        self._whisper_text.value = text
        self._whisper.opacity = 1.0
        self._whisper.offset = ft.Offset(0, 0)
        update_control_if_mounted(self._whisper)

        def hide() -> None:
            if epoch != self._whisper_epoch:
                return
            self._whisper.opacity = 0.0
            self._whisper.offset = ft.Offset(0, 0.35)
            update_control_if_mounted(self._whisper)

        self._motion.later(self, seconds, hide, key=("deck-whisper",))

    def switched(self, slot: int, direction: int) -> None:
        self._browsing = False
        self._position = slot
        self._sync_front()
        self._sync_geometry(animate=True)
        motion.slide_in(self._front, dx=SWITCH_OFFSET * direction, scope=self._motion)
        entry = self._slots.get(slot)
        if entry is not None:
            self.whisper(entry.title)

    def _sync_front(self) -> None:
        entry = self._slots.get(self._position)
        empty = self._browsing and entry is not None and entry.state == "empty"
        self._empty_card.visible = empty
        self._language_card.visible = not empty
        update_control_if_mounted(self._front_content)

    def _revealed(self) -> bool:
        return self._hovered or self._dragging

    def _sync_geometry(self, *, animate: bool) -> None:
        revealed = self._revealed()
        curve = (motion.POP if revealed else motion.MODAL_CLOSE) if animate else motion.INSTANT
        left, right = _yield_for(self._position) if revealed else (0.0, 0.0)
        scale = (DECK_WIDTH - left - right) / DECK_WIDTH
        alignment = (
            ft.Alignment.CENTER_LEFT
            if right and not left
            else ft.Alignment.CENTER_RIGHT if left and not right else ft.Alignment.CENTER
        )
        self._front.animate_scale = curve
        self._front.scale = ft.Scale(scale, alignment=alignment)
        self._under.left = left
        self._under.right = right
        placements = _placements(self._position)
        delayed: list[Callable[[], None]] = []
        for name, side in self._sides.items():
            placement = placements[name]
            if placement is None:
                side.animate_opacity = motion.INSTANT
                side.opacity = 0.0
                side.visible = False
                continue
            side.visible = True
            side.left = placement.left
            side.right = placement.right
            side.top = side.bottom = placement.inset
            side.bgcolor = COLOR_SURFACE_DIM if name.endswith("far") else COLOR_SURFACE_TONAL

            def apply(side=side, placement=placement) -> None:
                side.animate_opacity = curve
                side.animate_offset = curve
                side.opacity = 1.0 if revealed else 0.0
                side.offset = ft.Offset(0 if revealed else placement.tucked, 0)

            if revealed and animate and name.endswith("far"):
                side.animate_opacity = motion.INSTANT
                side.animate_offset = motion.INSTANT
                side.opacity = 0.0
                side.offset = ft.Offset(placement.tucked, 0)
                delayed.append(apply)
            else:
                apply()
        update_control_if_mounted(self)
        for apply in delayed:

            def fire(apply=apply) -> None:
                apply()
                update_control_if_mounted(self)

            self._motion.later(self, FAR_STAGGER_S, fire, key=("deck-far",))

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
            self._sync_geometry(animate=True)
        if hovered:
            entry = self._slots.get(self._position)
            if entry is not None and entry.notice:
                self.whisper(entry.notice, seconds=WHISPER_S * 2)

    def _side_hover(self, side: str, event: ft.ControlEvent) -> None:
        container = self._sides[side]
        hovered = is_hover_active(event) and self._revealed()
        container.bgcolor = (
            COLOR_PRIMARY_CONTAINER
            if hovered
            else COLOR_SURFACE_DIM if side.endswith("far") else COLOR_SURFACE_TONAL
        )
        update_control_if_mounted(container)

    def _side_click(self, side: str) -> None:
        if not self._revealed():
            return
        target = _side_target(self._position, side)
        if target in PRESET_SLOTS and target != self._position:
            motion.press(self._sides[side], scope=self._motion)
            self._choose(target, 1 if target > self._position else -1)

    def _choose(self, slot: int, direction: int) -> None:
        entry = self._slots.get(slot)
        if entry is None:
            return
        if entry.state == "empty":
            self._browsing = True
            self._position = slot
            self._sync_front()
            self._sync_geometry(animate=True)
            motion.slide_in(self._front, dx=SWITCH_OFFSET * direction, scope=self._motion)
            self.whisper(entry.title)
            return
        if entry.state == "unavailable":
            self.refuse(entry.notice or entry.title)
            return
        self.switched(slot, direction)
        self._on_select(slot)

    def _create_click(self, _event: object) -> None:
        if self._browsing:
            self._on_create(self._position)

    def _plus_hover(self, event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event)
        self._plus.border = ft.Border.all(2.5, COLOR_PRIMARY if hovered else COLOR_SECONDARY)
        self._plus.bgcolor = COLOR_PRIMARY_CONTAINER if hovered else COLOR_SURFACE_TONAL
        self._plus.content.color = COLOR_PRIMARY if hovered else COLOR_SECONDARY
        self._plus.scale = 1.05 if hovered else 1.0
        update_control_if_mounted(self._plus)

    def _drag_begin(self, event: ft.DragStartEvent) -> None:
        position = event.local_position
        self._drag_start = (position.x, position.y)
        self._drag_dx = 0.0
        self._drag_engaged = False

    def _drag_update(self, event: ft.DragUpdateEvent) -> None:
        if self._drag_start is None:
            return
        position = event.local_position
        dx = position.x - self._drag_start[0]
        dy = position.y - self._drag_start[1]
        if not self._drag_engaged:
            if abs(dx) < DRAG_DEADZONE_PX or abs(dx) < abs(dy) * DRAG_DOMINANCE:
                return
            self._drag_engaged = True
            self._dragging = True
            self._front.animate_offset = motion.INSTANT
            self._front.animate_rotation = motion.INSTANT
            self._sync_geometry(animate=True)
        self._drag_dx = dx
        step = 1 if dx < 0 else -1
        candidate = self._position + step
        if candidate not in PRESET_SLOTS:
            self._front.offset = ft.Offset(dx * EDGE_RESISTANCE / DECK_WIDTH, 0)
            self._front.rotate = ft.Rotate(0)
            self._under.opacity = 0.0
            self._under.visible = False
        else:
            shift = max(-DRAG_LIMIT_PX, min(DRAG_LIMIT_PX, dx * DRAG_FOLLOW))
            self._front.offset = ft.Offset(shift / DECK_WIDTH, 0)
            self._front.rotate = ft.Rotate(math.radians(shift * DRAG_TILT_DEG_PER_PX))
            entry = self._slots.get(candidate)
            if entry is not None:
                self._preview_pair.value = entry.pair
                self._preview_title.value = entry.title
            self._under.visible = True
            self._under.opacity = min(1.0, abs(dx) / DRAG_COMMIT_PX)
        update_control_if_mounted(self)

    def _drag_end(self, _event: object) -> None:
        engaged = self._drag_engaged
        dx = self._drag_dx
        self._drag_start = None
        self._drag_engaged = False
        self._drag_dx = 0.0
        if not engaged:
            return
        self._dragging = False
        self._under.opacity = 0.0
        self._under.visible = False
        self._front.animate_offset = motion.TEXT_SWAP
        self._front.animate_rotation = motion.TEXT_SWAP
        self._front.offset = ft.Offset(0, 0)
        self._front.rotate = ft.Rotate(0)
        step = 1 if dx < 0 else -1
        candidate = self._position + step
        if abs(dx) >= DRAG_COMMIT_PX and candidate in PRESET_SLOTS:
            self._choose(candidate, step)
        elif candidate not in PRESET_SLOTS and abs(dx) >= EDGE_SHAKE_PX:
            motion.shake(self._front, scope=self._motion)
        if not self._hovered and not self._editor_open:
            self.return_to_active()
        self._sync_geometry(animate=True)


__all__ = ["DeckSlot", "PresetDeck"]
