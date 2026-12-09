from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    MAX_CHATBOX_SOURCE_FORMAT_CHARS,
    TWO_LINE_CHATBOX_SOURCE_FORMAT,
    format_chatbox_source,
    normalize_chatbox_source_format,
    valid_chatbox_source_format,
)
from puripuly_heart.ui.flet_runtime import (
    FILL_PARENT_WIDTH,
    is_hover_active,
    update_control_if_mounted,
)
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.motion import PRESS, close_modal, press_event, show_modal
from puripuly_heart.ui.theme import (
    COLOR_ACTIVE_CONTROL,
    COLOR_ON_ACTIVE_CONTROL,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_WINDOW_BACKGROUND,
    text_style,
)

_CARD_RADIUS = 16
_MODE_CARD_HEIGHT = 96
_PRESET_CARD_HEIGHT = 56
_MODES = (
    (True, "settings.chatbox_source.on"),
    (False, "settings.chatbox_source.off"),
)
_PRESETS = (
    (DEFAULT_CHATBOX_SOURCE_FORMAT, "settings.chatbox_source.preset_inline"),
    (TWO_LINE_CHATBOX_SOURCE_FORMAT, "settings.chatbox_source.preset_lines"),
)


class ChatboxFormatModal:
    def __init__(self, page: ft.Page, on_select: Callable[[bool, str], None]) -> None:
        self._page = page
        self._on_select = on_select
        self._dialog: ft.AlertDialog | None = None
        self._include_source = False
        self._format = DEFAULT_CHATBOX_SOURCE_FORMAT
        self._format_field: ft.TextField | None = None
        self._preview: ft.Text | None = None
        self._mode_cards: dict[bool, ft.Container] = {}
        self._last_committed: tuple[bool, str] | None = None

    @property
    def dialog(self) -> ft.AlertDialog | None:
        return self._dialog

    @property
    def format_field(self) -> ft.TextField | None:
        return self._format_field

    @property
    def preview(self) -> ft.Text | None:
        return self._preview

    @property
    def mode_cards(self) -> dict[bool, ft.Container]:
        return self._mode_cards

    def open(self, include_source: bool, source_format: str) -> None:
        self._include_source = bool(include_source)
        self._format = normalize_chatbox_source_format(source_format)
        self._last_committed = (self._include_source, self._format)
        self._mode_cards = {
            value: self._build_card(t(key), _MODE_CARD_HEIGHT, lambda e, v=value: self.select(v))
            for value, key in _MODES
        }
        self._format_field = ft.TextField(
            value=self._format,
            max_length=MAX_CHATBOX_SOURCE_FORMAT_CHARS,
            dense=True,
            width=FILL_PARENT_WIDTH,
            color=COLOR_PRIMARY,
            text_size=24,
            text_style=text_style(weight=ft.FontWeight.BOLD),
            border_radius=_CARD_RADIUS,
            border_color=COLOR_WINDOW_BACKGROUND,
            focused_border_color=COLOR_ACTIVE_CONTROL,
            bgcolor=COLOR_WINDOW_BACKGROUND,
            filled=True,
            content_padding=ft.Padding.symmetric(horizontal=20, vertical=16),
            on_change=self._on_format_change,
            on_blur=self._commit,
            on_submit=self._commit,
        )
        presets = [
            self._build_card(t(key), _PRESET_CARD_HEIGHT, lambda e, v=value: self.use_preset(v))
            for value, key in _PRESETS
        ]
        self._preview = ft.Text(size=22, weight=ft.FontWeight.BOLD, color=COLOR_ON_BACKGROUND)
        modal_content = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text(
                        t("settings.chatbox_include_source"),
                        size=24,
                        weight=ft.FontWeight.BOLD,
                        color=COLOR_SECONDARY,
                    ),
                    ft.Row(
                        controls=[
                            ft.Container(content=card, expand=True)
                            for card in self._mode_cards.values()
                        ],
                        spacing=12,
                    ),
                    _section_title(t("settings.chatbox_source.format")),
                    self._format_field,
                    ft.Row(
                        controls=[ft.Container(content=card, expand=True) for card in presets],
                        spacing=12,
                    ),
                    _section_title(t("settings.chatbox_source.preview")),
                    ft.Container(
                        content=self._preview,
                        bgcolor=COLOR_WINDOW_BACKGROUND,
                        border_radius=_CARD_RADIUS,
                        padding=ft.Padding.all(20),
                    ),
                ],
                spacing=12,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            width=880,
            height=700,
            padding=ft.Padding.symmetric(horizontal=32, vertical=32),
            bgcolor=COLOR_SURFACE,
            border_radius=28,
        )
        self._dialog = ft.AlertDialog(
            modal=False,
            content=modal_content,
            content_padding=0,
            bgcolor=ft.Colors.TRANSPARENT,
            on_dismiss=self._commit,
        )
        self._refresh()
        show_modal(self._page, self._dialog)

    def select(self, include_source: bool) -> None:
        self._include_source = bool(include_source)
        self._refresh()
        self._commit()

    def use_preset(self, source_format: str) -> None:
        if self._format_field is not None:
            self._format_field.value = source_format
        self._refresh()
        self._commit()

    def _build_card(
        self, label: str, height: int, on_click: Callable[[ft.ControlEvent], None]
    ) -> ft.Container:
        return ft.Container(
            content=ft.Text(
                label,
                size=20,
                weight=ft.FontWeight.BOLD,
                color=COLOR_ON_BACKGROUND,
                text_align=ft.TextAlign.CENTER,
            ),
            bgcolor=COLOR_WINDOW_BACKGROUND,
            border_radius=_CARD_RADIUS,
            alignment=ft.Alignment.CENTER,
            on_click=on_click,
            on_hover=self._on_card_hover,
            on_tap_down=press_event,
            animate=ft.Animation(150, ft.AnimationCurve.EASE_OUT),
            animate_scale=PRESS,
            scale=1.0,
            height=height,
        )

    def _on_card_hover(self, e: ft.ControlEvent) -> None:
        text = e.control.content
        if not isinstance(text, ft.Text) or text.color == COLOR_ON_ACTIVE_CONTROL:
            return
        text.color = COLOR_PRIMARY if is_hover_active(e) else COLOR_ON_BACKGROUND
        e.control.update()

    def _on_format_change(self, _event: ft.ControlEvent | None = None) -> None:
        self._refresh()

    def _field_value(self) -> str:
        if self._format_field is None:
            return self._format
        return self._format_field.value or ""

    def _refresh(self) -> None:
        value = self._field_value()
        valid = valid_chatbox_source_format(value)
        if valid:
            self._format = value
        if self._format_field is not None:
            self._format_field.error_text = (
                None if valid else t("settings.chatbox_source.format_invalid")
            )
        for include_source, card in self._mode_cards.items():
            selected = include_source == self._include_source
            card.bgcolor = COLOR_ACTIVE_CONTROL if selected else COLOR_WINDOW_BACKGROUND
            if isinstance(card.content, ft.Text):
                card.content.color = COLOR_ON_ACTIVE_CONTROL if selected else COLOR_ON_BACKGROUND
        if self._preview is not None:
            original = t("settings.chatbox_source.sample_original")
            translation = t("settings.chatbox_source.sample_translation")
            self._preview.value = (
                format_chatbox_source(self._format, original, translation)
                if self._include_source
                else translation
            )
        if self._dialog is not None:
            update_control_if_mounted(self._dialog)

    def _commit(self, _event: ft.ControlEvent | None = None) -> None:
        commit = (self._include_source, self._format)
        if commit == self._last_committed:
            return
        self._last_committed = commit
        self._on_select(*commit)

    def close(self) -> None:
        try:
            close_modal(self._page, self._dialog)
        except Exception:
            return


def _section_title(label: str) -> ft.Text:
    return ft.Text(label, size=18, weight=ft.FontWeight.BOLD, color=COLOR_SECONDARY)


__all__ = ["ChatboxFormatModal"]
