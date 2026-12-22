from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace

import flet as ft

from puripuly_heart.app.ports.ui_models import OptionItem
from puripuly_heart.app.services.preset_presentation import PresetEditorValues
from puripuly_heart.config.runtime_resolution import effective_secondary_source_language
from puripuly_heart.config.settings_vnext.preset_projection import PrivatePresetConfiguration
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
from puripuly_heart.core.language import get_all_language_options
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.language_card import weighted_len
from puripuly_heart.ui.components.language_modal import DISABLED_LANGUAGE_TEXT, LanguageModal
from puripuly_heart.ui.components.modal_kit import (
    CARD_RADIUS,
    CARD_SPACING,
    MODAL_COLUMN_SPACING,
    MODAL_HEIGHT,
    MODAL_PADDING,
    MODAL_RADIUS,
    MODAL_WIDE_WIDTH,
    SECTION_TEXT_SIZE,
    TITLE_TEXT_SIZE,
    ModalCard,
    build_modal_dialog,
    build_section_header,
)
from puripuly_heart.ui.components.settings.settings_modal import SettingsModal
from puripuly_heart.ui.flet_runtime import (
    is_hover_active,
    run_control_method,
    update_control_if_mounted,
)
from puripuly_heart.ui.i18n import language_name, provider_label, t
from puripuly_heart.ui.motion import close_modal, show_modal
from puripuly_heart.ui.presets import (
    PEER_SOURCE_AUTO,
    effective_peer_source,
    effective_peer_target,
    peer_source_label,
    result_message,
    result_problem,
)
from puripuly_heart.ui.theme import (
    COLOR_DISPLAY_SOURCE,
    COLOR_ERROR,
    COLOR_NEUTRAL_DARK,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_WINDOW_BACKGROUND,
    secondary_text_button_style,
    text_field_outline_border,
    text_style,
)

logger = logging.getLogger(__name__)

_LANGUAGES = get_all_language_options()
_SECONDARY_NONE = "none"

_HEADER_HEIGHT = 52
_PAD_HORIZONTAL_PADDING = 20
_PAD_VERTICAL_PADDING = 20
_PAD_ROW_GAP = 28
_PAD_ROW_SPACING = 8
_PAD_INNER_WIDTH = (
    MODAL_WIDE_WIDTH - 2 * MODAL_PADDING - MODAL_COLUMN_SPACING
) / 2 - 2 * _PAD_HORIZONTAL_PADDING
_PAD_SLOT_HORIZONTAL_PADDING = 10
_PAD_SLOT_VERTICAL_PADDING = 6
_PAD_SLOT_RADIUS = 12
_PAD_SLOT_LINE_GAP = 4
_PAD_PAIR_GAP = 8
_PAD_ARROW_PADDING = 4
_PAD_ICON_SIZE_DELTA = -4
_PAD_ARROW_SIZE_DELTA = 2
_PAD_LINE_HEIGHT_RATIO = 1.35
_PAD_SIZE_CANDIDATES: tuple[int, ...] = (34, 30, 26, 22, 18, 15)
_PAD_HOVER_MS = 150
_PAD_PLACEHOLDER_SCALE = ft.Animation(200, ft.AnimationCurve.EASE_OUT_BACK)
_PAD_SWAP_DISTANCE = _PAD_SLOT_VERTICAL_PADDING
_PAD_ADD_DISTANCE = 6
_PAD_REPLACE_DISTANCE = 5
_PAD_ADD_POP_SCALE = 0.90
_PAD_SLOT_PRESS_DEPTH = 0.96
_PAD_SELECT_DELAY_S = 0.06


def _slot_line_height(size: int) -> int:
    return int(2 * _PAD_SLOT_VERTICAL_PADDING + round(size * _PAD_LINE_HEIGHT_RATIO))


def _arrow_line_height(size: int) -> int:
    return 2 * _PAD_ARROW_PADDING + size + _PAD_ARROW_SIZE_DELTA


def _plus_width(size: int) -> int:
    return size + _PAD_ICON_SIZE_DELTA + 2 * _PAD_SLOT_HORIZONTAL_PADDING


def _slot_width(text: str, size: int) -> float:
    return weighted_len(text) * size * 0.52 + 2 * _PAD_SLOT_HORIZONTAL_PADDING


def _line_fits(flow: float, size: int, primary: str, secondary: str | None) -> bool:
    if secondary is None:
        return _slot_width(primary, size) <= flow
    if not secondary:
        return _slot_width(primary, size) <= flow - 2 * (_plus_width(size) + _PAD_PAIR_GAP)
    return _slot_width(primary, size) + _PAD_PAIR_GAP + _slot_width(secondary, size) <= flow


def _pad_text_size(lines: Sequence[tuple[str, str | None]]) -> int:
    for size in _PAD_SIZE_CANDIDATES:
        flow = _PAD_INNER_WIDTH - (size + _PAD_ICON_SIZE_DELTA) - _PAD_ROW_SPACING
        if all(_line_fits(flow, size, primary, secondary) for primary, secondary in lines):
            return size
    return _PAD_SIZE_CANDIDATES[-1]


class _PadLanguageSlot(ft.Container):
    def __init__(
        self,
        *,
        on_click: Callable[[], None],
        motion_scope: motion.MotionScope,
    ) -> None:
        self._on_click = on_click
        self._motion = motion_scope
        self._placeholder_revealed = False
        self._enabled = True
        self._placeholder_color = COLOR_DISPLAY_SOURCE
        self._text = ft.Text(
            "",
            size=_PAD_SIZE_CANDIDATES[0],
            weight=ft.FontWeight.BOLD,
            color=COLOR_NEUTRAL_DARK,
            text_align=ft.TextAlign.CENTER,
            no_wrap=True,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        self._placeholder = ft.Icon(
            icon=ft.Icons.ADD,
            size=_PAD_SIZE_CANDIDATES[0] + _PAD_ICON_SIZE_DELTA,
            color=COLOR_DISPLAY_SOURCE,
            scale=motion.POP_SCALE,
            animate_scale=_PAD_PLACEHOLDER_SCALE,
            opacity=0.0,
            animate_opacity=ft.Animation(_PAD_HOVER_MS, ft.AnimationCurve.EASE_OUT),
        )
        self._inner = ft.Container(
            content=ft.Row(
                [self._text, self._placeholder],
                spacing=6,
                alignment=ft.MainAxisAlignment.CENTER,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                tight=True,
            ),
            padding=ft.Padding.symmetric(
                horizontal=_PAD_SLOT_HORIZONTAL_PADDING,
                vertical=_PAD_SLOT_VERTICAL_PADDING,
            ),
            animate=motion.INSTANT,
            scale=1.0,
            animate_scale=motion.INSTANT,
            opacity=1.0,
            animate_opacity=motion.INSTANT,
        )
        super().__init__(
            content=self._inner,
            scale=1.0,
            animate_scale=motion.INSTANT,
            border_radius=_PAD_SLOT_RADIUS,
            alignment=ft.Alignment.CENTER,
            height=_slot_line_height(_PAD_SIZE_CANDIDATES[0]),
            on_click=self._click,
            on_tap_down=self._press,
            on_hover=self._on_hover,
        )

    @property
    def value(self) -> str:
        return self._text.value or ""

    def _click(self, _event: object) -> None:
        self._on_click()

    def _press(self, _event: object) -> None:
        motion.press(self, depth=_PAD_SLOT_PRESS_DEPTH, scope=self._motion)

    def set_enabled(self, enabled: bool) -> None:
        if self._enabled == enabled:
            return
        self._enabled = enabled
        self._placeholder_color = COLOR_DISPLAY_SOURCE if enabled else DISABLED_LANGUAGE_TEXT
        self._placeholder.color = self._placeholder_color
        self.on_click = self._click if enabled else None
        self.on_tap_down = self._press if enabled else None
        update_control_if_mounted(self)

    def _on_hover(self, event: ft.ControlEvent) -> None:
        hovered = is_hover_active(event) and self._enabled
        self._text.color = COLOR_PRIMARY if hovered else COLOR_NEUTRAL_DARK
        self._placeholder.color = COLOR_PRIMARY if hovered else self._placeholder_color
        update_control_if_mounted(self._inner)

    def _sync_placeholder(self) -> None:
        empty = not self._text.value
        revealed = empty and self._placeholder_revealed
        self._placeholder.visible = empty
        self._placeholder.opacity = float(revealed)
        self._placeholder.scale = 1.0 if revealed else motion.POP_SCALE

    def reveal_placeholder(self, revealed: bool) -> None:
        if self._placeholder_revealed == revealed:
            return
        self._placeholder_revealed = revealed
        if not self._text.value:
            self._sync_placeholder()
            update_control_if_mounted(self._placeholder)

    def set_value(
        self,
        value: str,
        *,
        size: int,
        enter_dy: float = 0,
        animate_change: bool = False,
        update: bool = True,
    ) -> None:
        previous = self._text.value
        value_changed = previous != value
        size_changed = self._text.size != size
        if not value_changed and not size_changed and not enter_dy:
            return
        if size_changed:
            self.height = _slot_line_height(size)
        self._text.size = size
        self._text.value = value
        self._text.visible = bool(value)
        self._placeholder.size = size + _PAD_ICON_SIZE_DELTA
        self._sync_placeholder()
        if not update:
            return
        if enter_dy:
            motion.cancel(self._inner, channels=("scale",), update=False)
            motion.shift_in(
                self._inner,
                dy=enter_dy,
                animation=motion.TEXT_SWAP,
                scope=self._motion,
            )
            if size_changed:
                update_control_if_mounted(self)
        elif animate_change and value_changed and value:
            added = not previous
            dy = -_PAD_ADD_DISTANCE if added else -_PAD_REPLACE_DISTANCE
            if not added:
                motion.cancel(self._inner, channels=("scale",), update=False)
            motion.shift_in(
                self._inner,
                dy=dy,
                animation=motion.TEXT_SWAP,
                delay=_PAD_SELECT_DELAY_S,
                scope=self._motion,
            )
            if added:
                motion.pop(
                    self._inner,
                    start=_PAD_ADD_POP_SCALE,
                    animation=motion.POP,
                    delay=_PAD_SELECT_DELAY_S,
                    scope=self._motion,
                )
            if size_changed:
                update_control_if_mounted(self)
        else:
            motion.cancel(self._inner, update=False)
            update_control_if_mounted(self if size_changed else self._inner)


class _PadLine:
    def __init__(self, primary: _PadLanguageSlot, secondary: _PadLanguageSlot | None) -> None:
        self.primary = primary
        self.secondary = secondary
        if secondary is None:
            self.control: ft.Control = primary
            self._spacer = None
            return
        self._spacer = ft.Container()
        self.control = ft.Container(
            content=ft.Row(
                [self._spacer, primary, secondary],
                spacing=_PAD_PAIR_GAP,
                alignment=ft.MainAxisAlignment.CENTER,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            on_hover=self._on_hover,
        )

    def _on_hover(self, event: ft.ControlEvent) -> None:
        if self.secondary is not None:
            self.secondary.reveal_placeholder(is_hover_active(event))

    def sync_layout(self, size: int) -> None:
        if self.secondary is None or self._spacer is None:
            return
        paired = bool(self.secondary.value)
        compact = _plus_width(size)
        self.primary.expand = not paired
        self.secondary.width = None if paired else compact
        self._spacer.visible = not paired
        self._spacer.width = compact


class _PadLanguageRow(ft.Container):
    def __init__(
        self,
        *,
        icon: ft.IconData,
        on_source: Callable[[], None],
        on_target: Callable[[], None],
        on_swap: Callable[[], None],
        motion_scope: motion.MotionScope,
        on_secondary_source: Callable[[], None] | None = None,
        on_secondary_target: Callable[[], None] | None = None,
    ) -> None:
        self._on_swap = on_swap
        self._icon = ft.Icon(
            icon=icon,
            size=_PAD_SIZE_CANDIDATES[0] + _PAD_ICON_SIZE_DELTA,
            color=COLOR_DISPLAY_SOURCE,
        )
        self._icon_holder = ft.Container(
            content=self._icon,
            height=_slot_line_height(_PAD_SIZE_CANDIDATES[0]),
            alignment=ft.Alignment.CENTER,
        )
        self._source = _PadLanguageSlot(on_click=on_source, motion_scope=motion_scope)
        self._target = _PadLanguageSlot(on_click=on_target, motion_scope=motion_scope)
        self._secondary_source = (
            _PadLanguageSlot(on_click=on_secondary_source, motion_scope=motion_scope)
            if on_secondary_source is not None
            else None
        )
        self._secondary_target = (
            _PadLanguageSlot(on_click=on_secondary_target, motion_scope=motion_scope)
            if on_secondary_target is not None
            else None
        )
        self._source_line = _PadLine(self._source, self._secondary_source)
        self._target_line = _PadLine(self._target, self._secondary_target)
        self._arrow_icon = ft.Icon(
            icon=ft.Icons.ARROW_RIGHT_ALT,
            size=_PAD_SIZE_CANDIDATES[0] + _PAD_ARROW_SIZE_DELTA,
            color=COLOR_SECONDARY,
            rotate=ft.Rotate(math.pi / 2),
        )
        self._arrow = ft.Container(
            content=self._arrow_icon,
            padding=ft.Padding.all(_PAD_ARROW_PADDING),
            border_radius=_PAD_SLOT_RADIUS,
            height=_arrow_line_height(_PAD_SIZE_CANDIDATES[0]),
            alignment=ft.Alignment.CENTER,
            on_click=lambda _e: self._on_swap(),
            on_hover=self._on_arrow_hover,
        )
        flow = ft.Column(
            [
                self._source_line.control,
                ft.Container(content=self._arrow, alignment=ft.Alignment.CENTER),
                self._target_line.control,
            ],
            spacing=_PAD_SLOT_LINE_GAP,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            tight=True,
            expand=True,
        )
        super().__init__(
            content=ft.Row(
                [self._icon_holder, flow],
                spacing=_PAD_ROW_SPACING,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
        )

    def _on_arrow_hover(self, event: ft.ControlEvent) -> None:
        self._arrow_icon.color = COLOR_PRIMARY if is_hover_active(event) else COLOR_SECONDARY
        update_control_if_mounted(self._arrow_icon)

    def set_secondary_source_enabled(self, enabled: bool) -> None:
        if self._secondary_source is not None:
            self._secondary_source.set_enabled(enabled)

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
        update: bool = True,
    ) -> None:
        pair_changed = self._source._text.value != source or self._target._text.value != target
        dy = _PAD_SWAP_DISTANCE if swap and pair_changed else 0
        self._source.set_value(
            source,
            size=size,
            enter_dy=dy,
            animate_change=animate_change,
            update=update,
        )
        self._target.set_value(
            target,
            size=size,
            enter_dy=-dy,
            animate_change=animate_change,
            update=update,
        )
        for slot, value in (
            (self._secondary_source, secondary_source),
            (self._secondary_target, secondary_target),
        ):
            if slot is not None:
                slot.set_value(value, size=size, animate_change=animate_change, update=update)
        for line in (self._source_line, self._target_line):
            line.sync_layout(size)
            if update:
                update_control_if_mounted(line.control)
        if self._arrow_icon.size != size + _PAD_ARROW_SIZE_DELTA:
            self._icon.size = size + _PAD_ICON_SIZE_DELTA
            self._icon_holder.height = _slot_line_height(size)
            self._arrow_icon.size = size + _PAD_ARROW_SIZE_DELTA
            self._arrow.height = _arrow_line_height(size)
            if update:
                update_control_if_mounted(self._icon_holder)
                update_control_if_mounted(self._arrow)


class PresetEditorModal:

    def __init__(
        self,
        page: ft.Page,
        *,
        stt_options: Sequence[OptionItem],
        translation_options: Sequence[OptionItem],
        on_save: Callable[[int, PresetEditorValues], Awaitable[dict]],
        on_rename: Callable[[int, str], Awaitable[dict]] | None = None,
        secondary_source_codes: Callable[[PresetEditorValues], frozenset[str]] | None = None,
        on_closed: Callable[[bool], None] | None = None,
        show_snackbar: Callable[[str, str], None] | None = None,
        recent_languages: Sequence[str] = (),
        run_task: Callable[..., object],
    ) -> None:
        self._page = page
        self._stt_options = tuple(stt_options)
        self._translation_options = tuple(translation_options)
        self._on_save = on_save
        self._on_rename = on_rename
        self._secondary_source_codes = secondary_source_codes
        self._secondary_codes: frozenset[str] = frozenset()
        self._on_closed = on_closed
        self._show_snackbar = show_snackbar
        self._recent_languages = list(recent_languages)
        self._run_task = run_task
        self._motion = motion.MotionScope()
        self._dialog: ft.AlertDialog | None = None
        self._slot = 1
        self._alias = ""
        self._is_empty = False
        self._dirty = False
        self._values: PresetEditorValues | None = None
        self._renaming = False
        self._rename_pending_value: str | None = None
        self._rename_done: asyncio.Event | None = None
        self._finalized = False
        self._saved = False

        self._header_title: ft.Text | None = None
        self._rename_button: ft.TextButton | None = None
        self._rename_field: ft.TextField | None = None
        self._header_view_row: ft.Row | None = None
        self._header_edit_row: ft.Container | None = None
        self._header_slot: ft.Container | None = None
        self._self_row: _PadLanguageRow | None = None
        self._peer_row: _PadLanguageRow | None = None
        self._model_cards: dict[str, ModalCard] = {}

    @property
    def is_open(self) -> bool:
        return self._dialog is not None

    @property
    def dialog(self) -> ft.AlertDialog | None:
        return self._dialog

    def open(
        self,
        slot: int,
        values: PresetEditorValues,
        *,
        alias: str = "",
        is_empty: bool = False,
    ) -> None:
        self._slot = slot
        self._alias = alias
        self._is_empty = bool(is_empty)
        self._dirty = False
        self._values = values
        self._renaming = False
        self._rename_pending_value = None
        self._rename_done = None
        self._finalized = False
        self._saved = False
        self._motion.reset(update=False)
        self._sync_secondary_codes()

        self._header_title = ft.Text(
            self._title_label(),
            size=TITLE_TEXT_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._rename_button = ft.TextButton(
            content=t("presets.editor.rename"),
            style=secondary_text_button_style(size=SECTION_TEXT_SIZE),
            on_click=self._start_inline_rename,
            visible=self._on_rename is not None,
        )
        self._header_view_row = ft.Row(
            controls=[
                ft.Container(content=self._header_title, expand=True),
                self._rename_button,
            ],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=12,
        )
        self._rename_field = ft.TextField(
            value=self._alias,
            max_length=32,
            counter=ft.Container(width=0, height=0),
            autofocus=False,
            text_size=TITLE_TEXT_SIZE,
            text_style=text_style(
                size=TITLE_TEXT_SIZE,
                weight=ft.FontWeight.BOLD,
                color=COLOR_ON_BACKGROUND,
            ),
            hint_text=t("presets.alias_hint"),
            hint_style=text_style(size=TITLE_TEXT_SIZE, color=COLOR_SECONDARY),
            border=text_field_outline_border(border_radius=12),
            content_padding=ft.Padding.symmetric(horizontal=16, vertical=8),
            on_submit=self._on_rename_submit,
            on_blur=self._on_rename_blur,
        )
        self._header_edit_row = ft.Container(
            content=self._rename_field,
            expand=True,
            visible=False,
        )
        self._header_slot = ft.Container(
            content=ft.Stack(
                [self._header_view_row, self._header_edit_row],
                alignment=ft.Alignment.CENTER_LEFT,
                fit=ft.StackFit.EXPAND,
            ),
            height=_HEADER_HEIGHT,
            offset=ft.Offset(0, 0),
            opacity=1.0,
            animate_offset=motion.INSTANT,
            animate_opacity=motion.INSTANT,
        )

        self._self_row = _PadLanguageRow(
            icon=ft.Icons.MIC,
            on_source=self._pick_source,
            on_target=self._pick_target,
            on_swap=self._swap_self_languages,
            on_secondary_source=self._pick_secondary_source,
            on_secondary_target=self._pick_secondary_target,
            motion_scope=self._motion,
        )
        self._peer_row = _PadLanguageRow(
            icon=ft.Icons.RECORD_VOICE_OVER,
            on_source=self._pick_peer_source,
            on_target=self._pick_peer_target,
            on_swap=self._swap_peer_languages,
            motion_scope=self._motion,
        )
        language_pad = ft.Container(
            content=ft.Column(
                [
                    self._self_row,
                    ft.Divider(height=1, color=ft.Colors.with_opacity(0.2, COLOR_SECONDARY)),
                    self._peer_row,
                ],
                spacing=_PAD_ROW_GAP,
                alignment=ft.MainAxisAlignment.CENTER,
            ),
            bgcolor=COLOR_WINDOW_BACKGROUND,
            border_radius=CARD_RADIUS,
            padding=ft.Padding.symmetric(
                horizontal=_PAD_HORIZONTAL_PADDING,
                vertical=_PAD_VERTICAL_PADDING,
            ),
            alignment=ft.Alignment.CENTER,
            expand=True,
        )

        model_specs = (
            ("self_stt", "settings.section.stt", lambda: self._pick_stt(peer=False)),
            ("peer_stt", "settings.section.peer_stt", lambda: self._pick_stt(peer=True)),
            ("translation", "settings.section.translation", self._pick_translation),
        )
        self._model_cards = {}
        for key, detail_key, handler in model_specs:
            card = ModalCard("", detail=t(detail_key), on_click=handler)
            if isinstance(card.content, ft.Column):
                card.content.controls = [card.detail_text, card.label_text]
            card.height = None
            card.expand = True
            self._model_cards[key] = card

        language_column = ft.Column(
            [
                build_section_header(t("presets.editor.languages")),
                language_pad,
            ],
            spacing=CARD_SPACING,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        model_column = ft.Column(
            [
                build_section_header(t("presets.editor.engines")),
                *(self._model_cards[key] for key in ("self_stt", "peer_stt", "translation")),
            ],
            spacing=CARD_SPACING,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )

        surface = ft.Container(
            content=ft.Column(
                [
                    self._header_slot,
                    ft.Container(height=8),
                    ft.Row(
                        [language_column, model_column],
                        spacing=MODAL_COLUMN_SPACING,
                        expand=True,
                        vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                    ),
                ],
                spacing=8,
                expand=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            width=MODAL_WIDE_WIDTH,
            height=MODAL_HEIGHT,
            padding=ft.Padding.all(MODAL_PADDING),
            bgcolor=COLOR_SURFACE,
            border_radius=MODAL_RADIUS,
        )
        self._render_languages(update=False)
        self._render_models(update=False)
        self._dialog = build_modal_dialog(surface, on_dismiss=self._dismissed)
        show_modal(self._page, self._dialog)

    def handle_escape(self) -> bool:
        if not self.is_open:
            return False
        if self._renaming:
            self._exit_inline_rename(animate=True)
            return True
        self.close()
        return True

    def close(self) -> None:
        dialog = self._dialog
        if dialog is not None:
            self._dialog = None
            close_modal(self._page, dialog)
            self._begin_finalize()

    def _dismissed(self, _event: object) -> None:
        self._dialog = None
        self._begin_finalize()

    def _begin_finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        pending_alias: str | None = None
        if self._renaming and self._rename_field is not None:
            candidate = (self._rename_field.value or "").strip()
            if candidate != self._alias and candidate != self._rename_pending_value:
                pending_alias = candidate
            self._renaming = False
        self._motion.reset(update=False)
        self._run_task(self._finalize_async, pending_alias)

    async def _finalize_async(self, pending_alias: str | None) -> None:
        try:
            rename_done = self._rename_done
            if rename_done is not None:
                await rename_done.wait()
            if (
                pending_alias is not None
                and pending_alias != self._alias
                and self._on_rename is not None
            ):
                await self._apply_rename(pending_alias, interactive=False)
            if (self._dirty or self._is_empty) and self._values is not None:
                await self._save_async(self._values)
        finally:
            if self._on_closed is not None:
                self._on_closed(self._saved)

    def _title_label(self) -> str:
        return self._alias if self._alias else t("presets.editor.title", slot=self._slot)

    def _start_inline_rename(self, _event: object = None) -> None:
        if (
            self._renaming
            or self._on_rename is None
            or self._header_view_row is None
            or self._header_edit_row is None
            or self._rename_field is None
            or self._header_slot is None
        ):
            return
        self._renaming = True
        self._rename_field.value = self._alias
        self._header_view_row.visible = False
        self._header_edit_row.visible = True
        motion.slide_in(
            self._header_slot,
            dy=-0.12,
            animation=motion.TEXT_SWAP,
            scope=self._motion,
        )
        update_control_if_mounted(self._header_slot)
        run_control_method(self._rename_field, "focus")

    def _exit_inline_rename(self, *, animate: bool) -> None:
        if (
            not self._renaming
            or self._header_view_row is None
            or self._header_edit_row is None
            or self._header_title is None
            or self._header_slot is None
        ):
            return
        self._renaming = False
        self._header_title.value = self._title_label()
        self._header_edit_row.visible = False
        self._header_view_row.visible = True
        if animate:
            motion.slide_in(
                self._header_slot,
                dy=0.12,
                animation=motion.TEXT_SWAP,
                scope=self._motion,
            )
        update_control_if_mounted(self._header_slot)

    def _on_rename_submit(self, _event: object = None) -> None:
        self._trigger_inline_rename_commit()

    def _on_rename_blur(self, _event: object = None) -> None:
        if self._dialog is not None:
            self._trigger_inline_rename_commit()

    def _trigger_inline_rename_commit(self) -> None:
        if not self._renaming or self._rename_field is None:
            return
        candidate = (self._rename_field.value or "").strip()
        if candidate == self._alias:
            self._exit_inline_rename(animate=True)
            return
        if self._rename_pending_value == candidate:
            return
        done = asyncio.Event()
        self._rename_done = done
        self._rename_pending_value = candidate
        self._run_task(self._apply_rename, candidate, True, done)

    async def _apply_rename(
        self,
        alias: str,
        interactive: bool = False,
        done: asyncio.Event | None = None,
    ) -> None:
        if self._on_rename is None:
            if done is not None:
                done.set()
            return
        try:
            result = await self._on_rename(self._slot, alias)
        except Exception as exc:
            logger.warning("Preset inline rename failed: %s", type(exc).__name__)
            result = {"status": "failed"}
        finally:
            if self._rename_pending_value == alias:
                self._rename_pending_value = None
            if done is not None:
                done.set()
            if self._rename_done is done:
                self._rename_done = None
        if result.get("saved"):
            self._alias = alias
            if interactive and self._dialog is not None:
                self._exit_inline_rename(animate=True)
            return
        message = result_message(result) or t("presets.error.default")
        if interactive and self._dialog is not None and self._header_slot is not None:
            motion.shake(self._header_slot, scope=self._motion)
        if self._show_snackbar is not None:
            self._show_snackbar(message, COLOR_ERROR)

    def _option_label(self, options: Sequence[OptionItem], value: str) -> str:
        option = next((option for option in options if option.value == value), None)
        return option.label if option is not None else provider_label(value).replace("\n", " ")

    def _render_languages(
        self,
        *,
        swap: str | None = None,
        animate_change: bool = False,
        update: bool = True,
    ) -> None:
        values = self._values
        if values is None or self._self_row is None or self._peer_row is None:
            return
        languages = values.languages
        codes = self._secondary_codes
        secondary_source = effective_secondary_source_language(
            languages.source, languages.secondary_source or "", codes
        )
        self_src = language_name(languages.source)
        self_src2 = language_name(secondary_source) if secondary_source else ""
        self_dst = language_name(languages.target)
        self_dst2 = language_name(languages.secondary_target) if languages.secondary_target else ""
        peer_src = peer_source_label(effective_peer_source(languages))
        peer_dst = language_name(effective_peer_target(languages))
        size = _pad_text_size(
            ((self_src, self_src2), (self_dst, self_dst2), (peer_src, None), (peer_dst, None))
        )
        self._self_row.set_secondary_source_enabled(languages.source in codes)
        self._self_row.set_languages(
            self_src,
            self_dst,
            size=size,
            secondary_source=self_src2,
            secondary_target=self_dst2,
            swap=swap == "self",
            animate_change=animate_change,
            update=update,
        )
        self._peer_row.set_languages(
            peer_src,
            peer_dst,
            size=size,
            swap=swap == "peer",
            animate_change=animate_change,
            update=update,
        )

    def _render_models(self, *, changed_key: str | None = None, update: bool = True) -> None:
        values = self._values
        if values is None:
            return
        labels = {
            "self_stt": self._option_label(self._stt_options, self._engine("self_stt")),
            "peer_stt": self._option_label(self._stt_options, self._engine("peer_stt")),
            "translation": self._option_label(
                self._translation_options, self._engine("translation")
            ),
        }
        for key, label in labels.items():
            card = self._model_cards[key]
            card.label_text.value = label
            if update:
                if key == changed_key:
                    motion.slide_in(
                        card.label_text,
                        dy=-0.12,
                        animation=motion.TEXT_SWAP,
                        scope=self._motion,
                    )
                update_control_if_mounted(card)

    def _set_languages(
        self,
        *,
        swap: str | None = None,
        animate_change: bool = True,
        **changes: str,
    ) -> None:
        if self._values is None:
            return
        languages = replace(self._values.languages, **changes)
        if languages.secondary_target == languages.target:
            languages = replace(languages, secondary_target="")
        if languages.secondary_source == languages.source:
            languages = replace(languages, secondary_source="")
        if languages == self._values.languages:
            return
        self._values = replace(self._values, languages=languages)
        self._dirty = True
        self._render_languages(swap=swap, animate_change=animate_change)

    def _swap_self_languages(self) -> None:
        if self._values is None:
            return
        languages = self._values.languages
        self._set_languages(
            source=languages.target,
            target=languages.source,
            swap="self",
            animate_change=False,
        )

    def _swap_peer_languages(self) -> None:
        if self._values is None:
            return
        languages = self._values.languages
        current_target = effective_peer_target(languages)
        if languages.peer_source_mode == PEER_SOURCE_AUTO:
            manual_source = languages.peer_source or languages.source
            self._set_languages(
                peer_source=current_target,
                peer_target=manual_source,
                swap="peer",
                animate_change=False,
            )
            return
        current_source = effective_peer_source(languages)
        self._set_languages(
            peer_source_mode="manual",
            peer_source=current_target,
            peer_target=current_source,
            swap="peer",
            animate_change=False,
        )

    def _language_modal(
        self,
        on_select: Callable[[str], None],
        *,
        languages: Sequence[tuple[str, str]] = _LANGUAGES,
        label_for_code: Callable[[str], str] | None = None,
        description_for_code: Callable[[str], str] | None = None,
        disabled: set[str] | None = None,
    ) -> LanguageModal:
        return LanguageModal(
            page=self._page,
            languages=languages,
            on_select=on_select,
            label_for_code=label_for_code,
            description_for_code=description_for_code,
            disabled_codes=disabled,
        )

    def _pick_source(self) -> None:
        values = self._values
        if values is None:
            return
        self._language_modal(lambda code: self._set_languages(source=code)).open(
            current=values.languages.source, recent=self._recent_languages
        )

    def _pick_target(self) -> None:
        values = self._values
        if values is None:
            return
        self._language_modal(lambda code: self._set_languages(target=code)).open(
            current=values.languages.target, recent=self._recent_languages
        )

    def _pick_secondary_source(self) -> None:
        values = self._values
        if values is None or values.languages.source not in self._secondary_codes:
            return
        languages = values.languages
        self._pick_secondary(
            "secondary_source",
            current=effective_secondary_source_language(
                languages.source, languages.secondary_source or "", self._secondary_codes
            ),
            disabled={languages.source}
            | {code for code, _ in _LANGUAGES if code not in self._secondary_codes},
        )

    def _pick_secondary_target(self) -> None:
        values = self._values
        if values is None:
            return
        self._pick_secondary(
            "secondary_target",
            current=values.languages.secondary_target,
            disabled={values.languages.target},
        )

    def _pick_secondary(self, field: str, *, current: str, disabled: set[str]) -> None:
        def select(code: str) -> None:
            cleared = code == _SECONDARY_NONE
            self._set_languages(animate_change=not cleared, **{field: "" if cleared else code})

        self._language_modal(
            select,
            languages=((_SECONDARY_NONE, ""), *_LANGUAGES),
            label_for_code=lambda code: (
                t("dashboard.language.secondary_target.none")
                if code == _SECONDARY_NONE
                else language_name(code)
            ),
            disabled=disabled,
        ).open(current=current or _SECONDARY_NONE, recent=self._recent_languages)

    def _sync_secondary_codes(self) -> None:
        values = self._values
        self._secondary_codes = (
            self._secondary_source_codes(values)
            if self._secondary_source_codes is not None and values is not None
            else frozenset()
        )

    def _pick_peer_source(self) -> None:
        values = self._values
        if values is None:
            return

        def select(code: str) -> None:
            if code == PEER_SOURCE_AUTO:
                self._set_languages(peer_source_mode=PEER_SOURCE_AUTO)
                return
            source = self._values.languages.source if self._values is not None else ""
            self._set_languages(
                peer_source_mode="manual", peer_source="" if code == source else code
            )

        self._language_modal(
            select,
            languages=((PEER_SOURCE_AUTO, ""), *_LANGUAGES),
            label_for_code=peer_source_label,
            description_for_code=lambda code: (
                t("dashboard.peer_source.automatic.description") if code == PEER_SOURCE_AUTO else ""
            ),
        ).open(current=effective_peer_source(values.languages), recent=self._recent_languages)

    def _pick_peer_target(self) -> None:
        values = self._values
        if values is None:
            return

        def select(code: str) -> None:
            target = self._values.languages.target if self._values is not None else ""
            self._set_languages(peer_target="" if code == target else code)

        self._language_modal(select).open(
            current=effective_peer_target(values.languages), recent=self._recent_languages
        )

    def _engine(self, key: str) -> str:
        values = self._values
        if values.peer_direct if key == "peer_stt" else values.self_direct:
            return GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
        return getattr(values, key)

    def _select_engine(self, key: str, value: str) -> None:
        if self._values is None or self._engine(key) == value:
            return
        direct = value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
        values = replace(self._values, self_direct=direct, peer_direct=direct)
        self._values = values if direct else replace(values, **{key: value})
        self._dirty = True
        self._render_models(changed_key=key)
        self._sync_secondary_codes()
        self._render_languages()

    def _pick_stt(self, *, peer: bool) -> None:
        if self._values is None:
            return
        key = "peer_stt" if peer else "self_stt"
        SettingsModal(
            self._page,
            t("settings.section.peer_stt" if peer else "settings.section.stt"),
            self._stt_options,
            lambda value: self._select_engine(key, value),
            show_description=True,
            two_column=True,
            left_column_sections=2,
        ).open(self._engine(key))

    def _pick_translation(self) -> None:
        if self._values is None:
            return
        SettingsModal(
            self._page,
            t("settings.section.translation"),
            self._translation_options,
            lambda value: self._select_engine("translation", value),
            show_description=True,
            two_column=True,
            left_column_sections=1,
        ).open(self._engine("translation"))

    async def _save_async(self, values: PresetEditorValues) -> None:
        try:
            result = await self._on_save(self._slot, values)
        except PrivatePresetConfiguration:
            result = {"status": "rejected", "error": {"code": "inline_credentials"}}
        except Exception as exc:
            logger.warning("Preset editor save failed: %s", type(exc).__name__)
            result = {"status": "failed"}
        if result.get("saved"):
            self._saved = True
            problem = result_problem(result)
            if problem is not None and self._show_snackbar is not None:
                self._show_snackbar(t("presets.saved_unavailable", reason=problem), COLOR_SECONDARY)
            return
        if self._show_snackbar is not None:
            self._show_snackbar(result_message(result) or t("presets.error.default"), COLOR_ERROR)


__all__ = ["PresetEditorModal"]
