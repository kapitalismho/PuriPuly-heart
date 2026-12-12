from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    MAX_CHATBOX_SOURCE_FORMAT_CHARS,
    TRANSLATION_PLACEHOLDER,
    ChatboxOutputMode,
    chatbox_output_mode,
    format_chatbox_source,
    normalize_chatbox_source_format,
    valid_chatbox_source_format,
)
from puripuly_heart.ui.components.modal_kit import (
    CARD_DETAIL_SIZE,
    CARD_LABEL_SIZE,
    CARD_PADDING,
    CARD_RADIUS,
    CARD_SPACING,
    MODAL_COLUMN_SPACING,
    SECTION_TEXT_SIZE,
    ModalCard,
    build_modal_dialog,
    build_modal_surface,
    build_section_header,
)
from puripuly_heart.ui.flet_runtime import (
    FILL_PARENT_WIDTH,
    run_control_method,
    update_control_if_mounted,
)
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.motion import close_modal, show_modal
from puripuly_heart.ui.theme import (
    COLOR_ERROR,
    COLOR_NEUTRAL_DARK,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_WINDOW_BACKGROUND,
    secondary_text_button_style,
    text_style,
)

_MODES: tuple[ChatboxOutputMode, ...] = ("off", "on", "custom")
_HEADER_HEIGHT = 40
_FORMAT_ERROR_SIZE = 14


class ChatboxFormatModal:
    def __init__(self, page: ft.Page, on_commit: Callable[[bool | None, str, str], None]) -> None:
        self._page = page
        self._on_commit = on_commit
        self._dialog: ft.AlertDialog | None = None
        self._mode: ChatboxOutputMode = "on"
        self._source_format = DEFAULT_CHATBOX_SOURCE_FORMAT
        self._custom_format = DEFAULT_CHATBOX_CUSTOM_FORMAT
        self._format_field: ft.TextField | None = None
        self._format_error: ft.Text | None = None
        self._reset_button: ft.TextButton | None = None
        self._preview: ft.Text | None = None
        self._mode_cards: dict[ChatboxOutputMode, ModalCard] = {}
        self._last_committed_formats: tuple[str, str] | None = None

    @property
    def dialog(self) -> ft.AlertDialog | None:
        return self._dialog

    @property
    def mode(self) -> ChatboxOutputMode:
        return self._mode

    @property
    def format_field(self) -> ft.TextField | None:
        return self._format_field

    @property
    def format_error(self) -> ft.Text | None:
        return self._format_error

    @property
    def reset_button(self) -> ft.TextButton | None:
        return self._reset_button

    @property
    def preview(self) -> ft.Text | None:
        return self._preview

    @property
    def mode_cards(self) -> dict[ChatboxOutputMode, ModalCard]:
        return self._mode_cards

    def open(self, include_source: bool, source_format: str, custom_format: str) -> None:
        self._source_format = normalize_chatbox_source_format(source_format)
        self._mode = chatbox_output_mode(include_source, self._source_format)
        self._custom_format = (
            self._source_format
            if self._mode == "custom"
            else normalize_chatbox_source_format(custom_format, DEFAULT_CHATBOX_CUSTOM_FORMAT)
        )
        self._last_committed_formats = self._format_values()
        self._mode_cards = {
            mode: ModalCard(
                t(f"settings.chatbox_source.{mode}"),
                on_click=lambda mode=mode: self.select(mode),
            )
            for mode in _MODES
        }
        for card in self._mode_cards.values():
            card.height = None
            card.expand = True
        self._format_field = ft.TextField(
            dense=True,
            multiline=True,
            fit_parent_size=True,
            width=FILL_PARENT_WIDTH,
            text_size=CARD_DETAIL_SIZE,
            text_style=text_style(weight=ft.FontWeight.BOLD),
            border={
                state: ft.NoInputBorder()
                for state in (
                    ft.ControlState.DEFAULT,
                    ft.ControlState.FOCUSED,
                    ft.ControlState.ERROR,
                    ft.ControlState.DISABLED,
                )
            },
            filled=False,
            bgcolor=ft.Colors.TRANSPARENT,
            content_padding=ft.Padding.symmetric(horizontal=20, vertical=12),
            on_change=self._on_format_change,
            on_blur=self._commit,
            on_submit=self._commit,
        )
        self._format_error = ft.Text(
            "",
            size=_FORMAT_ERROR_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_ERROR,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        self._reset_button = ft.TextButton(
            content=t("settings.chatbox_source.reset"),
            icon=ft.Icons.REFRESH_ROUNDED,
            style=secondary_text_button_style(size=SECTION_TEXT_SIZE),
            on_click=lambda _event: self.reset_custom_format(),
        )
        self._preview = ft.Text(
            size=CARD_LABEL_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
        )
        format_column = ft.Column(
            controls=[
                _header_row(
                    build_section_header(t("settings.chatbox_source.format")),
                    self._format_error,
                    ft.Container(expand=True),
                    self._reset_button,
                ),
                ft.Container(
                    content=self._format_field,
                    bgcolor=COLOR_WINDOW_BACKGROUND,
                    border_radius=CARD_RADIUS,
                    expand=1,
                ),
                ft.Container(height=0),
                ft.Column(
                    controls=[
                        _header_row(build_section_header(t("settings.chatbox_source.preview"))),
                        ft.Container(
                            content=self._preview,
                            bgcolor=COLOR_WINDOW_BACKGROUND,
                            border_radius=CARD_RADIUS,
                            padding=ft.Padding.all(CARD_PADDING),
                            alignment=ft.Alignment.CENTER,
                            expand=True,
                        ),
                    ],
                    spacing=CARD_SPACING,
                    expand=2,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ],
            spacing=CARD_SPACING,
            expand=3,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        mode_column = ft.Column(
            controls=[
                _header_row(build_section_header(t("settings.chatbox_source.mode"))),
                *self._mode_cards.values(),
            ],
            spacing=CARD_SPACING,
            expand=2,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        self._dialog = build_modal_dialog(
            build_modal_surface(
                t("settings.chatbox_include_source"),
                ft.Row(
                    controls=[format_column, mode_column],
                    spacing=MODAL_COLUMN_SPACING,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                    expand=True,
                ),
            ),
            on_dismiss=self._commit,
        )
        self._show_mode()
        show_modal(self._page, self._dialog)

    def select(self, mode: ChatboxOutputMode) -> None:
        self._discard_invalid_draft()
        self._mode = mode
        self._show_mode()
        self._commit(include_source=mode != "off")
        if mode == "custom":
            if self._format_field is not None:
                run_control_method(self._format_field, "focus")
            return
        self.close()

    def reset_custom_format(self) -> None:
        if self._mode != "custom":
            return
        self._custom_format = DEFAULT_CHATBOX_CUSTOM_FORMAT
        self._show_mode()
        self._commit()

    def close(self) -> None:
        try:
            close_modal(self._page, self._dialog)
        except Exception:
            return

    def _show_mode(self) -> None:
        for mode, card in self._mode_cards.items():
            card.set_state(selected=mode == self._mode)
        custom = self._mode == "custom"
        if self._reset_button is not None:
            self._reset_button.visible = custom
        field = self._format_field
        if field is not None:
            field.read_only = not custom
            field.color = COLOR_NEUTRAL_DARK if self._mode == "off" else COLOR_PRIMARY
            field.value = _field_text(
                {
                    "off": TRANSLATION_PLACEHOLDER,
                    "on": DEFAULT_CHATBOX_SOURCE_FORMAT,
                    "custom": self._custom_format,
                }[self._mode]
            )
        self._show_format_error(None)
        self._refresh_preview()

    def _show_format_error(self, value: str | None) -> None:
        if self._format_error is None:
            return
        self._format_error.visible = value is not None
        if value is not None:
            self._format_error.value = t(
                "settings.chatbox_source.format_too_long"
                if len(value) > MAX_CHATBOX_SOURCE_FORMAT_CHARS
                else "settings.chatbox_source.format_invalid"
            )

    def _on_format_change(self, _event: ft.ControlEvent | None = None) -> None:
        field = self._format_field
        if field is None or self._mode != "custom":
            return
        value = _template_text(field.value or "")
        valid = valid_chatbox_source_format(value)
        if valid:
            self._custom_format = value
        self._show_format_error(None if valid else value)
        self._refresh_preview()

    def _discard_invalid_draft(self) -> None:
        field = self._format_field
        if (
            self._mode != "custom"
            or field is None
            or self._last_committed_formats is None
            or valid_chatbox_source_format(_template_text(field.value or ""))
        ):
            return
        self._custom_format = self._last_committed_formats[1]
        self._show_mode()

    def _refresh_preview(self) -> None:
        if self._preview is not None:
            original = t("settings.chatbox_source.sample_original")
            translation = t("settings.chatbox_source.sample_translation")
            previous = (
                t("settings.chatbox_source.sample_previous_original"),
                t("settings.chatbox_source.sample_previous_translation"),
            )
            source_format, _ = self._format_values()
            self._preview.value = (
                translation
                if self._mode == "off"
                else format_chatbox_source(source_format, original, translation, previous)
            )
        if self._dialog is not None:
            update_control_if_mounted(self._dialog)

    def _format_values(self) -> tuple[str, str]:
        if self._mode == "custom":
            return self._custom_format, self._custom_format
        source_format = DEFAULT_CHATBOX_SOURCE_FORMAT if self._mode == "on" else self._source_format
        return source_format, self._custom_format

    def _commit(
        self, _event: ft.ControlEvent | None = None, *, include_source: bool | None = None
    ) -> None:
        self._discard_invalid_draft()
        formats = self._format_values()
        if include_source is None and formats == self._last_committed_formats:
            return
        self._last_committed_formats = formats
        self._source_format = formats[0]
        self._on_commit(include_source, *formats)


def _field_text(template: str) -> str:
    return template.replace("\\n", "\n")


def _template_text(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\n", "\\n")


def _header_row(*controls: ft.Control) -> ft.Container:
    return ft.Container(
        content=ft.Row(
            controls=list(controls),
            spacing=CARD_SPACING,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        height=_HEADER_HEIGHT,
    )


__all__ = ["ChatboxFormatModal"]
