from __future__ import annotations

import re
from collections.abc import Callable

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.flet_runtime import (
    FILL_PARENT_WIDTH,
    control_page,
    is_hover_active,
    update_control_if_mounted,
)
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_DIVIDER,
    COLOR_NEUTRAL_DARK,
    COLOR_ON_ACTIVE_CONTROL,
    COLOR_ON_PRIMARY_CONTAINER,
    COLOR_PRIMARY,
    COLOR_PRIMARY_CONTAINER,
    text_field_outline_border,
)

_CHIP_TERM_WIDTH = 220
_CHIP_COMPACT_CHAR_LIMIT = 24
_CHIP_RADIUS = 999
_CHIP_TEXT_SIZE = 22
_CHIP_HORIZONTAL_PADDING = 20
_CHIP_VERTICAL_PADDING = 14
_INPUT_FIELD_RADIUS = 12
_TOKEN_SPLIT_RE = re.compile(r"\s+")
_CHIP_APPEARANCE = ft.Animation(150, ft.AnimationCurve.EASE_OUT)
_CHIP_POP = ft.Animation(220, ft.AnimationCurve.EASE_OUT_BACK)


class HintChip(ft.Container):
    def __init__(
        self,
        term: str,
        label: str,
        on_remove: Callable[[str], None],
        scope: motion.MotionScope,
        *,
        text_width: int | None = None,
    ) -> None:
        self._motion = scope
        self.label = ft.Text(
            label,
            size=_CHIP_TEXT_SIZE,
            color=COLOR_ON_PRIMARY_CONTAINER,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
            no_wrap=True,
            width=text_width,
            semantics_label=label,
        )
        self._hover_label = ft.Text(
            label,
            size=_CHIP_TEXT_SIZE,
            color=COLOR_ON_ACTIVE_CONTROL,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
            no_wrap=True,
            width=text_width,
        )
        padding = ft.Padding.symmetric(
            horizontal=_CHIP_HORIZONTAL_PADDING, vertical=_CHIP_VERTICAL_PADDING
        )
        self._hover_surface = ft.Container(
            left=0,
            top=0,
            right=0,
            bottom=0,
            opacity=0.0,
            animate_opacity=_CHIP_APPEARANCE,
            bgcolor=COLOR_ACTIVE_CONTROL,
            border=ft.Border.all(1, COLOR_PRIMARY),
            border_radius=_CHIP_RADIUS,
            padding=padding,
            content=ft.Semantics(content=self._hover_label, exclude_semantics=True),
        )
        super().__init__(
            data=term,
            content=ft.Stack(
                controls=[
                    ft.Container(
                        bgcolor=COLOR_PRIMARY_CONTAINER,
                        border=ft.Border.all(1, COLOR_DIVIDER),
                        border_radius=_CHIP_RADIUS,
                        padding=padding,
                        content=self.label,
                    ),
                    self._hover_surface,
                ],
            ),
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
            on_click=lambda _event: on_remove(term),
            on_hover=self._handle_hover,
            on_tap_down=self._handle_tap_down,
            animate_scale=motion.INSTANT,
            scale=1.0,
            animate_opacity=motion.INSTANT,
            opacity=1.0,
            animate_offset=motion.INSTANT,
            offset=ft.Offset(0, 0),
        )

    def set_label(self, label: str) -> None:
        self.label.value = label
        self.label.semantics_label = label
        self._hover_label.value = label

    def _handle_tap_down(self, _event: ft.ControlEvent) -> None:
        motion.press(self, scope=self._motion)

    def _handle_hover(self, event: ft.ControlEvent) -> None:
        self._hover_surface.opacity = 1.0 if is_hover_active(event) else 0.0
        update_control_if_mounted(self._hover_surface)

    def reset_hover(self, *, update: bool) -> None:
        if self._hover_surface.opacity != 0.0:
            self._hover_surface.opacity = 0.0
            if update:
                update_control_if_mounted(self._hover_surface)

    def will_unmount(self) -> None:
        motion.cancel(self, update=False)
        self.reset_hover(update=False)


class HintChipRow(ft.Row):
    def __init__(self) -> None:
        super().__init__(
            controls=[],
            spacing=6,
            run_spacing=8,
            wrap=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            visible=False,
        )
        self.motion = motion.MotionScope()

    def set_terms(
        self,
        terms: list[str],
        build_chip: Callable[[str], HintChip],
        *,
        page: object | None,
        animate_new: bool,
    ) -> None:
        if not animate_new:
            self.motion.reset(update=False)

        old = {chip.data: chip for chip in self.controls}
        chips = []
        for term in terms:
            chip = old.pop(term, None)
            if chip is None:
                chip = build_chip(term)
                if animate_new and page is not None:
                    motion.slide_in(chip, animation=_CHIP_APPEARANCE, page=page, scope=self.motion)
                    motion.pop(chip, start=0.82, animation=_CHIP_POP, page=page, scope=self.motion)
            chips.append(chip)

        for chip in old.values():
            motion.cancel(chip, update=False)

        self.controls = chips
        self.visible = bool(chips)

    def cancel_motion(self, *, update: bool = True) -> None:
        self.motion.reset(update=update)
        for chip in self.controls:
            chip.reset_hover(update=update)

    def will_unmount(self) -> None:
        self.motion.reset(update=False)


class CustomVocabularyTagEditor(ft.Column):
    """Presentation component for editing Speech Recognition Hint token chips."""

    def __init__(
        self,
        *,
        on_add_terms: Callable[[list[str]], None] | None = None,
        on_remove_term: Callable[[str], None] | None = None,
    ) -> None:
        self.on_add_terms = on_add_terms
        self.on_remove_term = on_remove_term
        self._terms: list[str] = []
        self._chips_wrap = HintChipRow()

        self._input_field = ft.TextField(
            hint_text="",
            multiline=False,
            max_lines=1,
            width=FILL_PARENT_WIDTH,
            border=text_field_outline_border(border_radius=_INPUT_FIELD_RADIUS),
            text_size=28,
            color=COLOR_NEUTRAL_DARK,
            on_change=self._handle_input_change,
            on_submit=self._handle_input_submit,
            on_blur=self._handle_input_blur,
        )

        super().__init__(
            controls=[self._input_field],
            spacing=10,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )

    def set_terms(self, terms: list[str], *, animate_new: bool = False) -> None:
        if terms == self._terms:
            return
        self._terms = list(terms)
        was_visible = self._chips_wrap.visible
        self._chips_wrap.set_terms(
            terms, self._build_chip, page=control_page(self), animate_new=animate_new
        )
        if self._chips_wrap.visible != was_visible:
            self.controls = [self._chips_wrap, self._input_field] if terms else [self._input_field]
            update_control_if_mounted(self)
        else:
            update_control_if_mounted(self._chips_wrap)

    def apply_locale(self) -> None:
        self.cancel_motion()

    def cancel_motion(self, *, update: bool = True) -> None:
        self._chips_wrap.cancel_motion(update=update)

    def clear_input(self) -> None:
        """Clear unsubmitted add-input text."""
        self._input_field.value = ""
        update_control_if_mounted(self._input_field)

    def _term_text_width(self, term: str) -> int | None:
        if len(term) <= _CHIP_COMPACT_CHAR_LIMIT:
            return None
        return _CHIP_TERM_WIDTH

    def _build_chip(self, term: str) -> HintChip:
        return HintChip(
            term,
            term,
            self._handle_remove,
            self._chips_wrap.motion,
            text_width=self._term_text_width(term),
        )

    def _handle_input_change(self, _event) -> None:
        raw_value = self._input_field.value or ""
        if not raw_value or not _TOKEN_SPLIT_RE.search(raw_value):
            return
        self._commit_input_value()

    def _handle_input_submit(self, _event) -> None:
        self._commit_input_value()

    def _handle_input_blur(self, _event) -> None:
        self._commit_input_value()

    def _commit_input_value(self) -> None:
        raw_value = self._input_field.value or ""
        if raw_value == "" or self.on_add_terms is None:
            return

        raw_terms = [part for part in _TOKEN_SPLIT_RE.split(raw_value.strip()) if part]
        self.clear_input()
        if raw_terms:
            self.on_add_terms(raw_terms)

    def _handle_remove(self, term: str) -> None:
        if self.on_remove_term is not None:
            self.on_remove_term(term)
