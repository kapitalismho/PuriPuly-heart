from typing import Callable, Literal, Sequence

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.language_modal import DISABLED_LANGUAGE_TEXT
from puripuly_heart.ui.flet_runtime import is_hover_active, update_control_if_mounted
from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS
from puripuly_heart.ui.theme import (
    COLOR_DISPLAY_SOURCE,
    COLOR_NEUTRAL_DARK,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
)

# CJK (Chinese, Japanese, Korean) characters start at this Unicode point
_CJK_START = 0x3000
_CYRILLIC = range(0x0400, 0x0530)
_CYRILLIC_UNITS = 1.26

LANGUAGE_CARD_HORIZONTAL_PADDING = FOUNDATION_DESIGN_TOKENS.spacing.card
LANGUAGE_CARD_VERTICAL_PADDING = FOUNDATION_DESIGN_TOKENS.spacing.inline
LANGUAGE_ROW_GAP = 20
LANGUAGE_HOVER_ANIMATION_MS = 150
LANGUAGE_PLACEHOLDER_SCALE = ft.Animation(200, ft.AnimationCurve.EASE_OUT_BACK)
LANGUAGE_SWAP_DISTANCE = 12
LANGUAGE_ADD_DISTANCE = 7
LANGUAGE_REPLACE_DISTANCE = 6
LANGUAGE_ADD_POP_SCALE = 0.90
LANGUAGE_SELECT_DELAY_S = 0.06
LANGUAGE_ROLL_X = 0.7
LANGUAGE_ROLL_Y = 1.0
LANGUAGE_ROLL_STAGGER_S = 0.03
LANGUAGE_SLOT_PRESS_DEPTH = 0.96
LANGUAGE_SLOT_HORIZONTAL_PADDING = FOUNDATION_DESIGN_TOKENS.spacing.inline
LANGUAGE_SLOT_VERTICAL_PADDING = FOUNDATION_DESIGN_TOKENS.spacing.compact
LANGUAGE_SLOT_RADIUS = FOUNDATION_DESIGN_TOKENS.radius.control
LANGUAGE_ROW_ICON_GAP = FOUNDATION_DESIGN_TOKENS.spacing.compact
LANGUAGE_ROW_ICON_SIZE_DELTA = -6
LANGUAGE_SLOT_LINE_GAP = 2
LANGUAGE_ARROW_SIZE_DELTA = 4

LANGUAGE_ROW_WIDTH = 600 - 2 * LANGUAGE_CARD_HORIZONTAL_PADDING
LANGUAGE_ROW_SPACING = 10
LANGUAGE_ARROW_HORIZONTAL_PADDING = 6
LANGUAGE_CARD_HEIGHT = 338
LANGUAGE_LINE_HEIGHT_RATIO = 1.3
LANGUAGE_WEIGHTED_UNIT_WIDTH_RATIO = 0.5
LANGUAGE_SIZE_CANDIDATES: tuple[int, ...] = (40, 36, 32, 28, 24, 20, 16)

SELF_ROW_ICON = ft.Icons.MIC
PEER_ROW_ICON = ft.Icons.RECORD_VOICE_OVER


def weighted_len(text: str) -> float:
    """Calculate weighted length for script-aware font sizing."""
    return sum(
        2 if ord(c) >= _CJK_START else _CYRILLIC_UNITS if ord(c) in _CYRILLIC else 1 for c in text
    )


def _slot_line_height(size: int) -> int:
    return int(2 * LANGUAGE_SLOT_VERTICAL_PADDING + round(size * LANGUAGE_LINE_HEIGHT_RATIO))


def _row_icon_column_width(size: int) -> float:
    return size + LANGUAGE_ROW_ICON_SIZE_DELTA


def _arrow_column_width(size: int) -> float:
    return 2 * LANGUAGE_ARROW_HORIZONTAL_PADDING + (size + LANGUAGE_ARROW_SIZE_DELTA)


def _slot_width(size: int) -> float:
    remaining = (
        LANGUAGE_ROW_WIDTH
        - _row_icon_column_width(size)
        - _arrow_column_width(size)
        - 3 * LANGUAGE_ROW_SPACING
    )
    return remaining / 2


def _slot_text_width(size: int) -> float:
    return _slot_width(size) - 2 * LANGUAGE_SLOT_HORIZONTAL_PADDING


def _text_fits(text: str, size: int, available_width: float) -> bool:
    return weighted_len(text) * size * LANGUAGE_WEIGHTED_UNIT_WIDTH_RATIO <= available_width


def _card_height(size: int, *, target_lines: int) -> int:
    line = _slot_line_height(size)
    self_pair = target_lines * line + (target_lines - 1) * LANGUAGE_SLOT_LINE_GAP
    return 2 * LANGUAGE_CARD_VERTICAL_PADDING + self_pair + LANGUAGE_ROW_GAP + line


def _row_text_size(
    *,
    source_texts: Sequence[str],
    target_texts: Sequence[str],
    target_lines: int,
) -> int:
    for size in LANGUAGE_SIZE_CANDIDATES:
        if _card_height(size, target_lines=target_lines) > LANGUAGE_CARD_HEIGHT:
            continue
        slot_width = _slot_text_width(size)
        if all(_text_fits(text, size, slot_width) for text in source_texts) and all(
            _text_fits(text, size, slot_width) for text in target_texts
        ):
            return size
    return LANGUAGE_SIZE_CANDIDATES[-1]


class _LanguageSlot(ft.Container):
    """One tappable language value."""

    def __init__(
        self,
        *,
        on_click: Callable[[], None],
        motion_scope: motion.MotionScope,
    ) -> None:
        self._motion_scope = motion_scope
        self._on_click = on_click
        self._enabled = True
        self._placeholder_revealed = False
        self._base_color = COLOR_NEUTRAL_DARK
        self._placeholder_base_color = COLOR_DISPLAY_SOURCE
        self._text = ft.Text(
            "",
            size=LANGUAGE_SIZE_CANDIDATES[0],
            weight=ft.FontWeight.BOLD,
            color=self._base_color,
            text_align=ft.TextAlign.CENTER,
            no_wrap=True,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        self._placeholder_icon = ft.Icon(
            icon=ft.Icons.ADD,
            size=LANGUAGE_SIZE_CANDIDATES[0] + LANGUAGE_ROW_ICON_SIZE_DELTA,
            color=self._placeholder_base_color,
            scale=motion.POP_SCALE,
            animate_scale=LANGUAGE_PLACEHOLDER_SCALE,
            opacity=0.0,
            animate_opacity=ft.Animation(LANGUAGE_HOVER_ANIMATION_MS, ft.AnimationCurve.EASE_OUT),
        )

        self._slot_content = ft.Container(
            content=ft.Row(
                [self._text, self._placeholder_icon],
                spacing=LANGUAGE_ROW_ICON_GAP,
                alignment=ft.MainAxisAlignment.CENTER,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                tight=True,
            ),
            padding=ft.Padding.symmetric(
                horizontal=LANGUAGE_SLOT_HORIZONTAL_PADDING,
                vertical=LANGUAGE_SLOT_VERTICAL_PADDING,
            ),
            animate=motion.INSTANT,
            scale=1.0,
            animate_scale=motion.INSTANT,
            opacity=1.0,
            animate_opacity=motion.INSTANT,
        )
        self._roll_in = ft.Container(
            content=self._slot_content,
            alignment=ft.Alignment.CENTER,
            offset=ft.Offset(0, 0),
            animate_offset=motion.INSTANT,
            opacity=1.0,
            animate_opacity=motion.INSTANT,
        )
        self._roll_out_text = ft.Text(
            "",
            size=LANGUAGE_SIZE_CANDIDATES[0],
            weight=ft.FontWeight.BOLD,
            color=self._base_color,
            text_align=ft.TextAlign.CENTER,
            no_wrap=True,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._roll_out = ft.Container(
            content=self._roll_out_text,
            padding=ft.Padding.symmetric(
                horizontal=LANGUAGE_SLOT_HORIZONTAL_PADDING,
                vertical=LANGUAGE_SLOT_VERTICAL_PADDING,
            ),
            alignment=ft.Alignment.CENTER,
            offset=ft.Offset(0, 0),
            animate_offset=motion.INSTANT,
            opacity=0.0,
            animate_opacity=motion.INSTANT,
            visible=False,
        )

        super().__init__(
            content=ft.Stack([self._roll_in, self._roll_out], fit=ft.StackFit.EXPAND),
            scale=1.0,
            animate_scale=motion.INSTANT,
            border_radius=LANGUAGE_SLOT_RADIUS,
            bgcolor=ft.Colors.TRANSPARENT,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
            alignment=ft.Alignment.CENTER,
            height=_slot_line_height(LANGUAGE_SIZE_CANDIDATES[0]),
            on_click=self._handle_click,
            on_tap_down=self._on_tap_down,
            on_hover=self._on_hover,
        )

    @property
    def value(self) -> str:
        return self._text.value or ""

    def _handle_click(self, _event: ft.ControlEvent) -> None:
        self._on_click()

    def _on_tap_down(self, _event: ft.ControlEvent) -> None:
        motion.press(self, depth=LANGUAGE_SLOT_PRESS_DEPTH, scope=self._motion_scope)

    def set_enabled(self, enabled: bool) -> None:
        if self._enabled == enabled:
            return
        self._enabled = enabled
        self._placeholder_base_color = COLOR_DISPLAY_SOURCE if enabled else DISABLED_LANGUAGE_TEXT
        self.on_click = self._handle_click if enabled else None
        self.on_tap_down = self._on_tap_down if enabled else None
        self.on_hover = self._on_hover if enabled else None
        self._set_hover(False)
        update_control_if_mounted(self)

    def _on_hover(self, event: ft.ControlEvent) -> None:
        self._set_hover(is_hover_active(event))
        update_control_if_mounted(self._slot_content)

    def _set_hover(self, hovered: bool) -> None:
        self._text.color = COLOR_PRIMARY if hovered else self._base_color
        self._placeholder_icon.color = COLOR_PRIMARY if hovered else self._placeholder_base_color

    def clear_hover(self) -> None:
        self._set_hover(False)
        self._placeholder_revealed = False
        self._sync_placeholder()

    def set_value(
        self,
        value: str,
        *,
        size: int,
        enter_dx: float = 0,
        animate_change: bool = False,
        enter_delay: float = 0.0,
        roll: tuple[float, float] | None = None,
    ) -> None:
        previous_value = self._text.value
        previous_size = self._text.size
        value_changed = previous_value != value
        size_changed = previous_size != size
        if not value_changed and not size_changed and not enter_dx and roll is None:
            return
        if roll is None:
            motion.cancel(self._roll_in)
            motion.cancel(self._roll_out)
        if size_changed:
            self.height = _slot_line_height(size)
        self._text.size = size
        self._text.value = value
        self._text.visible = bool(value)
        self._placeholder_icon.size = size + LANGUAGE_ROW_ICON_SIZE_DELTA
        self._sync_placeholder()
        if roll is not None:
            self._roll(previous_value or "", previous_size, roll, enter_delay)
            if size_changed:
                update_control_if_mounted(self)
        elif enter_dx:
            motion.cancel(self._slot_content, channels=("scale",), update=False)
            motion.shift_in(
                self._slot_content,
                dx=enter_dx,
                animation=motion.TEXT_SWAP,
                scope=self._motion_scope,
            )
            if size_changed:
                update_control_if_mounted(self)
            elif not motion.is_animating(self._slot_content):
                update_control_if_mounted(self._slot_content)
        elif animate_change and value_changed and value:
            added = not previous_value
            dy = -LANGUAGE_ADD_DISTANCE if added else -LANGUAGE_REPLACE_DISTANCE
            if not added:
                motion.cancel(self._slot_content, channels=("scale",), update=False)
            motion.shift_in(
                self._slot_content,
                dy=dy,
                animation=motion.TEXT_SWAP,
                delay=enter_delay,
                scope=self._motion_scope,
            )
            if added:
                motion.pop(
                    self._slot_content,
                    start=LANGUAGE_ADD_POP_SCALE,
                    animation=motion.POP,
                    delay=enter_delay,
                    scope=self._motion_scope,
                )
            if size_changed:
                update_control_if_mounted(self)
            elif not motion.is_animating(self._slot_content):
                update_control_if_mounted(self._slot_content)
        else:
            motion.cancel(self._slot_content, update=False)
            update_control_if_mounted(self if size_changed else self._slot_content)

    def _roll(
        self,
        previous_value: str,
        previous_size: int | None,
        roll: tuple[float, float],
        delay: float,
    ) -> None:
        dx = roll[0] * LANGUAGE_ROLL_X
        dy = roll[1] * LANGUAGE_ROLL_Y
        motion.cancel(self._slot_content, update=False)
        if previous_value:
            self._roll_out_text.value = previous_value
            self._roll_out_text.size = previous_size
            self._roll_out_text.color = self._text.color
            motion.slide_out(
                self._roll_out,
                dx=dx,
                dy=dy,
                animation=motion.MODAL_CLOSE,
                delay=delay,
                scope=self._motion_scope,
            )
        else:
            motion.cancel(self._roll_out)
        if self._text.value:
            motion.slide_in(
                self._roll_in,
                dx=-dx,
                dy=-dy,
                animation=motion.TEXT_SWAP,
                delay=delay,
                scope=self._motion_scope,
            )
        else:
            motion.cancel(self._roll_in)
            update_control_if_mounted(self._slot_content)

    def _sync_placeholder(self) -> None:
        empty = not self._text.value
        revealed = empty and self._placeholder_revealed
        self._placeholder_icon.visible = empty
        self._placeholder_icon.opacity = float(revealed)
        self._placeholder_icon.scale = 1.0 if revealed else motion.POP_SCALE

    def reveal_placeholder(self, revealed: bool) -> None:
        if self._placeholder_revealed == revealed:
            return
        self._placeholder_revealed = revealed
        if not self._text.value:
            self._sync_placeholder()
            update_control_if_mounted(self._placeholder_icon)


def _slot_column(primary: _LanguageSlot, secondary: _LanguageSlot | None) -> ft.Column:
    return ft.Column(
        [primary] if secondary is None else [primary, secondary],
        spacing=LANGUAGE_SLOT_LINE_GAP,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        tight=True,
        expand=True,
    )


class _LanguageRow(ft.Container):
    def __init__(
        self,
        *,
        icon: str,
        on_source_click: Callable[[], None],
        on_target_click: Callable[[], None],
        motion_scope: motion.MotionScope,
        on_swap_click: Callable[[], None] | None = None,
        on_secondary_source_click: Callable[[], None] | None = None,
        on_secondary_target_click: Callable[[], None] | None = None,
    ):
        self._on_swap_click = on_swap_click

        self._row_icon = ft.Icon(
            icon=icon,
            size=LANGUAGE_SIZE_CANDIDATES[0] + LANGUAGE_ROW_ICON_SIZE_DELTA,
            color=COLOR_DISPLAY_SOURCE,
        )
        self._icon_holder = ft.Container(
            content=self._row_icon,
            height=_slot_line_height(LANGUAGE_SIZE_CANDIDATES[0]),
            alignment=ft.Alignment.CENTER_LEFT,
        )

        self._source_slot = _LanguageSlot(on_click=on_source_click, motion_scope=motion_scope)
        self._target_slot = _LanguageSlot(on_click=on_target_click, motion_scope=motion_scope)
        self._secondary_source_slot = (
            _LanguageSlot(on_click=on_secondary_source_click, motion_scope=motion_scope)
            if on_secondary_source_click is not None
            else None
        )
        self._secondary_target_slot = (
            _LanguageSlot(on_click=on_secondary_target_click, motion_scope=motion_scope)
            if on_secondary_target_click is not None
            else None
        )

        self._arrow_icon = ft.Icon(
            icon=ft.Icons.ARROW_RIGHT_ALT,
            size=LANGUAGE_SIZE_CANDIDATES[0] + LANGUAGE_ARROW_SIZE_DELTA,
            color=COLOR_SECONDARY,
        )
        self._arrow = ft.Container(
            content=self._arrow_icon,
            padding=ft.Padding.symmetric(
                horizontal=LANGUAGE_ARROW_HORIZONTAL_PADDING,
                vertical=LANGUAGE_SLOT_VERTICAL_PADDING,
            ),
            border_radius=LANGUAGE_SLOT_RADIUS,
            height=_slot_line_height(LANGUAGE_SIZE_CANDIDATES[0]),
            alignment=ft.Alignment.CENTER,
            on_click=lambda _: self._on_swap_click() if self._on_swap_click else None,
            on_hover=self._on_arrow_hover,
        )

        self._source_holder = ft.Container(
            content=(
                self._source_slot
                if self._secondary_source_slot is None
                else _slot_column(self._source_slot, self._secondary_source_slot)
            ),
            expand=True,
            on_hover=(
                self._on_source_area_hover if self._secondary_source_slot is not None else None
            ),
        )
        self._target_column = _slot_column(self._target_slot, self._secondary_target_slot)
        self._target_holder = ft.Container(
            content=self._target_column,
            expand=True,
            on_hover=self._on_target_area_hover,
        )

        super().__init__(
            content=ft.Row(
                [self._icon_holder, self._source_holder, self._arrow, self._target_holder],
                spacing=LANGUAGE_ROW_SPACING,
                alignment=ft.MainAxisAlignment.CENTER,
                vertical_alignment=ft.CrossAxisAlignment.START,
            ),
        )

    def _on_source_area_hover(self, event: ft.ControlEvent) -> None:
        if self._secondary_source_slot is not None:
            self._secondary_source_slot.reveal_placeholder(is_hover_active(event))

    def _on_target_area_hover(self, event: ft.ControlEvent) -> None:
        if self._secondary_target_slot is not None:
            self._secondary_target_slot.reveal_placeholder(is_hover_active(event))

    def _on_arrow_hover(self, e):
        self._arrow_icon.color = COLOR_PRIMARY if is_hover_active(e) else COLOR_SECONDARY
        update_control_if_mounted(self._arrow_icon)

    def clear_hover(self) -> None:
        self._source_slot.clear_hover()
        self._target_slot.clear_hover()
        if self._secondary_source_slot is not None:
            self._secondary_source_slot.clear_hover()
        if self._secondary_target_slot is not None:
            self._secondary_target_slot.clear_hover()
        self._arrow_icon.color = COLOR_SECONDARY

    def set_languages(
        self,
        source: str,
        target: str,
        *,
        size: int,
        secondary_source: str = "",
        secondary_target: str = "",
        swap: bool = False,
        animate_change: bool = False,
    ) -> None:
        pair_changed = (
            self._source_slot._text.value != source or self._target_slot._text.value != target
        )
        shift = LANGUAGE_SWAP_DISTANCE if swap and pair_changed else 0
        delay = LANGUAGE_SELECT_DELAY_S if animate_change else 0.0
        self._source_slot.set_value(
            source,
            size=size,
            enter_dx=shift,
            animate_change=animate_change,
            enter_delay=delay,
        )
        self._target_slot.set_value(
            target,
            size=size,
            enter_dx=-shift,
            animate_change=animate_change,
            enter_delay=delay,
        )
        if self._secondary_source_slot is not None:
            self._secondary_source_slot.set_value(
                secondary_source,
                size=size,
                animate_change=animate_change,
                enter_delay=delay,
            )
        if self._secondary_target_slot is not None:
            self._secondary_target_slot.set_value(
                secondary_target,
                size=size,
                animate_change=animate_change,
                enter_delay=delay,
            )
        self.sync_size(size)

    def sync_size(self, size: int) -> None:
        if self._arrow_icon.size == size + LANGUAGE_ARROW_SIZE_DELTA:
            return
        self._row_icon.size = size + LANGUAGE_ROW_ICON_SIZE_DELTA
        self._icon_holder.height = _slot_line_height(size)
        self._arrow_icon.size = size + LANGUAGE_ARROW_SIZE_DELTA
        self._arrow.height = _slot_line_height(size)
        update_control_if_mounted(self._icon_holder)
        update_control_if_mounted(self._arrow)

    def slot_values(
        self,
        source: str,
        target: str,
        *,
        secondary_source: str = "",
        secondary_target: str = "",
    ) -> list[tuple[_LanguageSlot, str]]:
        pairs = [(self._source_slot, source)]
        if self._secondary_source_slot is not None:
            pairs.append((self._secondary_source_slot, secondary_source))
        pairs.append((self._target_slot, target))
        if self._secondary_target_slot is not None:
            pairs.append((self._secondary_target_slot, secondary_target))
        return pairs


class LanguageCard(ft.Container):
    """Language card with secondary source and target slots for Self."""

    def __init__(
        self,
        on_self_source_click: Callable[[], None],
        on_self_target_click: Callable[[], None],
        on_self_swap_click: Callable[[], None] | None = None,
        on_peer_source_click: Callable[[], None] = lambda: None,
        on_peer_target_click: Callable[[], None] = lambda: None,
        on_peer_swap_click: Callable[[], None] | None = None,
        on_self_secondary_target_click: Callable[[], None] = lambda: None,
        *,
        on_self_secondary_source_click: Callable[[], None] = lambda: None,
        motion_scope: motion.MotionScope | None = None,
    ):
        self._motion_scope = motion_scope if motion_scope is not None else motion.MotionScope()
        self._owns_motion_scope = motion_scope is None
        self._self_row = _LanguageRow(
            icon=SELF_ROW_ICON,
            on_source_click=on_self_source_click,
            on_target_click=on_self_target_click,
            on_swap_click=on_self_swap_click,
            on_secondary_source_click=on_self_secondary_source_click,
            on_secondary_target_click=on_self_secondary_target_click,
            motion_scope=self._motion_scope,
        )
        self._peer_row = _LanguageRow(
            icon=PEER_ROW_ICON,
            on_source_click=on_peer_source_click,
            on_target_click=on_peer_target_click,
            on_swap_click=on_peer_swap_click,
            motion_scope=self._motion_scope,
        )

        content_container = ft.Container(
            content=ft.Column(
                [self._self_row, self._peer_row],
                spacing=LANGUAGE_ROW_GAP,
                alignment=ft.MainAxisAlignment.CENTER,
            ),
            expand=True,
            alignment=ft.Alignment.CENTER,
            padding=ft.Padding.symmetric(
                horizontal=LANGUAGE_CARD_HORIZONTAL_PADDING,
                vertical=LANGUAGE_CARD_VERTICAL_PADDING,
            ),
        )

        super().__init__(
            content=content_container,
            bgcolor=COLOR_SURFACE,
            border_radius=FOUNDATION_DESIGN_TOKENS.radius.card,
            expand=True,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )

    def will_unmount(self) -> None:
        if self._owns_motion_scope:
            self._motion_scope.reset(update=False)
        self._self_row.clear_hover()
        self._peer_row.clear_hover()

    def set_self_secondary_source_enabled(self, enabled: bool) -> None:
        if self._self_row._secondary_source_slot is not None:
            self._self_row._secondary_source_slot.set_enabled(enabled)

    def set_languages(
        self,
        self_source: str,
        self_target: str,
        peer_source: str,
        peer_target: str,
        self_secondary_target: str = "",
        *,
        self_secondary_source: str = "",
        swap: Literal["self", "peer"] | None = None,
        animate_change: bool = False,
        roll: tuple[float, float] | None = None,
        roll_unchanged: bool = False,
    ):
        size = _row_text_size(
            source_texts=(self_source, self_secondary_source, peer_source),
            target_texts=(self_target, self_secondary_target, peer_target),
            target_lines=2,
        )
        if roll is not None:
            pairs = [
                *self._self_row.slot_values(
                    self_source,
                    self_target,
                    secondary_source=self_secondary_source,
                    secondary_target=self_secondary_target,
                ),
                *self._peer_row.slot_values(peer_source, peer_target),
            ]
            rolling = [slot for slot, value in pairs if slot.value != value]
            if not rolling and roll_unchanged:
                rolling = [slot for slot, value in pairs if value]
            order = {slot: index for index, slot in enumerate(rolling)}
            for slot, value in pairs:
                index = order.get(slot)
                slot.set_value(
                    value,
                    size=size,
                    roll=None if index is None else roll,
                    enter_delay=0.0 if index is None else index * LANGUAGE_ROLL_STAGGER_S,
                )
            self._self_row.sync_size(size)
            self._peer_row.sync_size(size)
            return
        self._self_row.set_languages(
            self_source,
            self_target,
            size=size,
            secondary_source=self_secondary_source,
            secondary_target=self_secondary_target,
            swap=swap == "self",
            animate_change=animate_change,
        )
        self._peer_row.set_languages(
            peer_source,
            peer_target,
            size=size,
            swap=swap == "peer",
            animate_change=animate_change,
        )
