from __future__ import annotations

from collections.abc import Callable, Sequence

import flet as ft

from puripuly_heart.core.language import get_all_language_options
from puripuly_heart.ui.components.language_modal import LanguageModal
from puripuly_heart.ui.components.settings.custom_vocabulary_tag_editor import HintChip, HintChipRow
from puripuly_heart.ui.flet_runtime import control_page, update_control_if_mounted
from puripuly_heart.ui.i18n import language_name, t
from puripuly_heart.ui.theme import COLOR_PRIMARY, COLOR_SECONDARY, text_style


class LanguageHintEditor(ft.Column):
    """Editor for selecting language detection hints via a language modal.

    Displays selected languages as removable chips and provides a button
    that opens a :class:`LanguageModal` for adding new hints.
    """

    def __init__(
        self,
        *,
        on_add: Callable[[str], None] | None = None,
        on_remove: Callable[[str], None] | None = None,
    ) -> None:
        self._on_add = on_add
        self._on_remove = on_remove
        self._terms: list[str] = []
        self._recent_codes: Callable[[], Sequence[str]] | None = None
        self._remember_recent: Callable[[str], None] | None = None

        self._chips_wrap = HintChipRow()
        self._add_button = ft.TextButton(
            content=t("settings.peer_auto_languages.add"),
            on_click=self._open_modal,
            style=ft.ButtonStyle(
                color={
                    ft.ControlState.HOVERED: COLOR_PRIMARY,
                    ft.ControlState.DEFAULT: COLOR_SECONDARY,
                },
                text_style=text_style(size=20),
                overlay_color=ft.Colors.TRANSPARENT,
                animation_duration=0,
            ),
        )
        self._add_button_row = ft.Row(
            controls=[self._add_button],
            alignment=ft.MainAxisAlignment.END,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

        super().__init__(
            controls=[self._chips_wrap, self._add_button_row],
            spacing=10,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )

    def apply_locale(self) -> None:
        self._add_button.content = t("settings.peer_auto_languages.add")
        self._add_button.style = ft.ButtonStyle(
            color={
                ft.ControlState.HOVERED: COLOR_PRIMARY,
                ft.ControlState.DEFAULT: COLOR_SECONDARY,
            },
            text_style=text_style(size=20),
            overlay_color=ft.Colors.TRANSPARENT,
            animation_duration=0,
        )
        self.cancel_motion(update=False)
        for chip in self._chips_wrap.controls:
            chip.set_label(language_name(chip.data) or chip.data)
        update_control_if_mounted(self)

    def cancel_motion(self, *, update: bool = True) -> None:
        self._chips_wrap.cancel_motion(update=update)

    def bind_recent_languages(
        self,
        *,
        codes: Callable[[], Sequence[str]],
        remember: Callable[[str], None],
    ) -> None:
        """Use the same recent-language queue as the dashboard language modals."""
        self._recent_codes = codes
        self._remember_recent = remember

    def recent_language_codes(self) -> tuple[str, ...] | None:
        if self._recent_codes is None:
            return None
        return tuple(self._recent_codes())

    def set_terms(self, terms: list[str], *, animate_new: bool = False) -> None:
        if terms == self._terms:
            return
        self._terms = list(terms)
        self._chips_wrap.set_terms(
            terms, self._build_chip, page=control_page(self), animate_new=animate_new
        )
        update_control_if_mounted(self._chips_wrap)

    def _build_chip(self, code: str) -> HintChip:
        return HintChip(
            code, language_name(code) or code, self._handle_remove, self._chips_wrap.motion
        )

    def _open_modal(self, _event: ft.ControlEvent | None = None) -> None:
        page = control_page(self)
        if page is None:
            return
        languages = get_all_language_options()
        modal = LanguageModal(
            page=page,
            languages=languages,
            on_select=self._handle_select,
        )
        modal.open(current="", recent=self._recent_for_modal())

    def _recent_for_modal(self) -> list[str]:
        if self._recent_codes is None:
            return []
        known = {code for code, _name in get_all_language_options()}
        return [code for code in self._recent_codes() if code in known]

    def _handle_select(self, code: str) -> None:
        if self._remember_recent is not None:
            self._remember_recent(code)
        if self._on_add is not None:
            self._on_add(code)

    def _handle_remove(self, code: str) -> None:
        if self._on_remove is not None:
            self._on_remove(code)
