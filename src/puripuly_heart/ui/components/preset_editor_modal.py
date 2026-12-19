from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace

import flet as ft

from puripuly_heart.app.ports.ui_models import OptionItem
from puripuly_heart.app.services.preset_presentation import PresetEditorValues
from puripuly_heart.config.settings_vnext.preset_projection import PrivatePresetConfiguration
from puripuly_heart.core.language import get_all_language_options
from puripuly_heart.ui.components.language_modal import LanguageModal
from puripuly_heart.ui.components.modal_kit import (
    CARD_SPACING,
    MODAL_COLUMN_SPACING,
    ModalCard,
    build_modal_dialog,
    build_modal_surface,
    build_section_header,
)
from puripuly_heart.ui.components.settings.settings_modal import SettingsModal
from puripuly_heart.ui.flet_runtime import update_control_if_mounted
from puripuly_heart.ui.i18n import language_name, provider_label, t
from puripuly_heart.ui.motion import close_modal, show_modal
from puripuly_heart.ui.presets import (
    PEER_SOURCE_AUTO,
    effective_peer_source,
    effective_peer_target,
    peer_source_label,
    result_message,
)
from puripuly_heart.ui.theme import COLOR_ERROR, COLOR_SECONDARY

logger = logging.getLogger(__name__)

_LANGUAGES = get_all_language_options()
_SECONDARY_NONE = "none"
_FIELD_CARD_HEIGHT = 86
_ACTION_CARD_HEIGHT = 72
_MESSAGE_SIZE = 16


class PresetEditorModal:

    def __init__(
        self,
        page: ft.Page,
        *,
        stt_options: Sequence[OptionItem],
        translation_options: Sequence[OptionItem],
        on_save: Callable[[int, PresetEditorValues], Awaitable[dict]],
        on_closed: Callable[[bool], None] | None = None,
        show_snackbar: Callable[[str, str], None] | None = None,
        run_task: Callable[..., object],
    ) -> None:
        self._page = page
        self._stt_options = tuple(stt_options)
        self._translation_options = tuple(translation_options)
        self._on_save = on_save
        self._on_closed = on_closed
        self._show_snackbar = show_snackbar
        self._run_task = run_task
        self._dialog: ft.AlertDialog | None = None
        self._slot = 1
        self._values: PresetEditorValues | None = None
        self._cards: dict[str, ModalCard] = {}
        self._message: ft.Text | None = None
        self._save_card: ModalCard | None = None
        self._saving = False
        self._saved = False

    @property
    def is_open(self) -> bool:
        return self._dialog is not None

    def open(self, slot: int, values: PresetEditorValues) -> None:
        self._slot = slot
        self._values = values
        self._saving = False
        self._saved = False
        fields = {
            "source": ("presets.editor.self_source", self._pick_source),
            "target": ("presets.editor.self_target", self._pick_target),
            "secondary_target": ("presets.editor.self_secondary_target", self._pick_secondary),
            "peer_source": ("presets.editor.peer_source", self._pick_peer_source),
            "peer_target": ("presets.editor.peer_target", self._pick_peer_target),
            "self_stt": ("presets.editor.self_stt", lambda: self._pick_stt(peer=False)),
            "peer_stt": ("presets.editor.peer_stt", lambda: self._pick_stt(peer=True)),
            "translation": ("presets.editor.translation", self._pick_translation),
        }
        self._cards = {}
        for key, (title_key, handler) in fields.items():
            card = ModalCard("", detail=t(title_key), on_click=handler)
            card.height = _FIELD_CARD_HEIGHT
            self._cards[key] = card
        self._message = ft.Text(
            "",
            size=_MESSAGE_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_ERROR,
            max_lines=3,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        cancel = ModalCard(t("presets.editor.cancel"), on_click=self.close)
        cancel.height = _ACTION_CARD_HEIGHT
        cancel.expand = True
        self._save_card = ModalCard(t("presets.editor.save"), on_click=self._save, selected=True)
        self._save_card.height = _ACTION_CARD_HEIGHT
        self._save_card.expand = True
        language_column = ft.Column(
            [
                build_section_header(t("presets.editor.languages")),
                *(
                    self._cards[key]
                    for key in (
                        "source",
                        "target",
                        "secondary_target",
                        "peer_source",
                        "peer_target",
                    )
                ),
            ],
            spacing=CARD_SPACING,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        engine_column = ft.Column(
            [
                build_section_header(t("presets.editor.engines")),
                *(self._cards[key] for key in ("self_stt", "peer_stt", "translation")),
                ft.Container(
                    content=ft.Text(
                        t("presets.editor.note"),
                        size=_MESSAGE_SIZE,
                        color=COLOR_SECONDARY,
                    ),
                ),
                ft.Container(content=self._message),
                ft.Container(expand=True),
                ft.Row([cancel, self._save_card], spacing=CARD_SPACING),
            ],
            spacing=CARD_SPACING,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        surface = build_modal_surface(
            t("presets.editor.title", slot=slot),
            ft.Row(
                [language_column, engine_column],
                spacing=MODAL_COLUMN_SPACING,
                expand=True,
                vertical_alignment=ft.CrossAxisAlignment.START,
            ),
        )
        self._render(update=False)
        self._dialog = build_modal_dialog(surface, on_dismiss=self._dismissed)
        show_modal(self._page, self._dialog)

    def close(self) -> None:
        if self._dialog is not None:
            close_modal(self._page, self._dialog)

    def _dismissed(self, _event: object) -> None:
        self._dialog = None
        if self._on_closed is not None:
            self._on_closed(self._saved)

    def _option_label(self, options: Sequence[OptionItem], value: str) -> str:
        option = next((option for option in options if option.value == value), None)
        return option.label if option is not None else provider_label(value).replace("\n", " ")

    def _render(self, *, update: bool = True) -> None:
        values = self._values
        if values is None:
            return
        languages = values.languages
        labels = {
            "source": language_name(languages.source),
            "target": language_name(languages.target),
            "secondary_target": (
                language_name(languages.secondary_target)
                if languages.secondary_target
                else t("dashboard.language.secondary_target.none")
            ),
            "peer_source": peer_source_label(effective_peer_source(languages)),
            "peer_target": language_name(effective_peer_target(languages)),
            "self_stt": self._option_label(self._stt_options, values.self_stt),
            "peer_stt": self._option_label(self._stt_options, values.peer_stt),
            "translation": self._option_label(self._translation_options, values.translation),
        }
        for key, label in labels.items():
            card = self._cards[key]
            card.label_text.value = label
            if update:
                update_control_if_mounted(card)

    def _set_languages(self, **changes: str) -> None:
        if self._values is None:
            return
        languages = replace(self._values.languages, **changes)
        if languages.secondary_target == languages.target:
            languages = replace(languages, secondary_target="")
        if (
            languages.peer_source_mode != PEER_SOURCE_AUTO
            and languages.peer_source == languages.source
        ):
            languages = replace(languages, peer_source="")
        if languages.peer_target == languages.target:
            languages = replace(languages, peer_target="")
        self._values = replace(self._values, languages=languages)
        self._clear_message()
        self._render()

    def _language_modal(
        self,
        on_select: Callable[[str], None],
        *,
        languages: Sequence[tuple[str, str]] = _LANGUAGES,
        label_for_code: Callable[[str], str] | None = None,
        disabled: set[str] | None = None,
    ) -> LanguageModal:
        return LanguageModal(
            page=self._page,
            languages=languages,
            on_select=on_select,
            label_for_code=label_for_code,
            disabled_codes=disabled,
        )

    def _pick_source(self) -> None:
        values = self._values
        self._language_modal(lambda code: self._set_languages(source=code)).open(
            current=values.languages.source, recent=[]
        )

    def _pick_target(self) -> None:
        values = self._values
        self._language_modal(lambda code: self._set_languages(target=code)).open(
            current=values.languages.target, recent=[]
        )

    def _pick_secondary(self) -> None:
        values = self._values

        def select(code: str) -> None:
            self._set_languages(secondary_target="" if code == _SECONDARY_NONE else code)

        self._language_modal(
            select,
            languages=((_SECONDARY_NONE, ""), *_LANGUAGES),
            label_for_code=lambda code: (
                t("dashboard.language.secondary_target.none")
                if code == _SECONDARY_NONE
                else language_name(code)
            ),
            disabled={values.languages.target},
        ).open(current=values.languages.secondary_target or _SECONDARY_NONE, recent=[])

    def _pick_peer_source(self) -> None:
        values = self._values

        def select(code: str) -> None:
            if code == PEER_SOURCE_AUTO:
                self._set_languages(peer_source_mode=PEER_SOURCE_AUTO)
            else:
                self._set_languages(peer_source_mode="manual", peer_source=code)

        self._language_modal(
            select,
            languages=((PEER_SOURCE_AUTO, ""), *_LANGUAGES),
            label_for_code=peer_source_label,
        ).open(current=effective_peer_source(values.languages), recent=[])

    def _pick_peer_target(self) -> None:
        values = self._values
        self._language_modal(lambda code: self._set_languages(peer_target=code)).open(
            current=effective_peer_target(values.languages), recent=[]
        )

    def _pick_stt(self, *, peer: bool) -> None:
        values = self._values

        def select(value: str) -> None:
            self._values = replace(
                self._values, **({"peer_stt": value} if peer else {"self_stt": value})
            )
            self._clear_message()
            self._render()

        SettingsModal(
            self._page,
            t("presets.editor.peer_stt" if peer else "presets.editor.self_stt"),
            self._stt_options,
            select,
            show_description=True,
            two_column=True,
            left_column_sections=2,
        ).open(values.peer_stt if peer else values.self_stt)

    def _pick_translation(self) -> None:
        def select(value: str) -> None:
            self._values = replace(self._values, translation=value)
            self._clear_message()
            self._render()

        SettingsModal(
            self._page,
            t("presets.editor.translation"),
            self._translation_options,
            select,
            show_description=True,
            two_column=True,
            left_column_sections=1,
        ).open(self._values.translation)

    def _clear_message(self) -> None:
        if self._message is not None and self._message.visible:
            self._message.visible = False
            update_control_if_mounted(self._message)

    def _show_message(self, text: str) -> None:
        if self._message is None:
            return
        self._message.value = text
        self._message.visible = True
        update_control_if_mounted(self._message)

    def _save(self) -> None:
        if self._saving or self._values is None:
            return
        self._saving = True
        if self._save_card is not None:
            self._save_card.set_state(enabled=False)
            update_control_if_mounted(self._save_card)
        self._run_task(self._save_async, self._values)

    async def _save_async(self, values: PresetEditorValues) -> None:
        try:
            result = await self._on_save(self._slot, values)
        except PrivatePresetConfiguration:
            result = {"status": "rejected", "error": {"code": "inline_credentials"}}
        except Exception as exc:
            logger.warning("Preset editor save failed: %s", type(exc).__name__)
            result = {"status": "failed"}
        self._saving = False
        if self._save_card is not None:
            self._save_card.set_state(enabled=True)
            update_control_if_mounted(self._save_card)
        if result.get("saved"):
            self._saved = True
            reasons = result.get("reasons") or ()
            self.close()
            if reasons and self._show_snackbar is not None:
                self._show_snackbar(
                    t("presets.saved_unavailable", reason=reasons[0]), COLOR_SECONDARY
                )
            return
        self._show_message(result_message(result) or t("presets.error.default"))


__all__ = ["PresetEditorModal"]
