from __future__ import annotations

from collections.abc import Callable

import flet as ft

from puripuly_heart.app.services.preset_presentation import (
    PresetPresentation,
    PresetSlotPresentation,
)
from puripuly_heart.config.settings_vnext.preset_schema import PRESET_SLOTS
from puripuly_heart.ui.components.modal_kit import (
    CARD_SPACING,
    MODAL_PADDING,
    MODAL_RADIUS,
    ModalCard,
    build_modal_dialog,
)
from puripuly_heart.ui.components.settings.card_kit import SettingsCardKit
from puripuly_heart.ui.flet_runtime import update_control_if_mounted
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import get_locale, language_name, provider_label, t
from puripuly_heart.ui.motion import close_modal, shake, show_modal
from puripuly_heart.ui.presets import (
    PresetController,
    effective_peer_source,
    effective_peer_target,
    first_reason,
    pair_label,
    peer_source_label,
    result_message,
    state_label,
)
from puripuly_heart.ui.theme import (
    COLOR_ERROR,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SUCCESS,
    COLOR_SURFACE,
)

_DETAIL_SIZE = 16
_ACTION_CARD_HEIGHT = 72


class _PresetColumn:
    def __init__(self, slot: int, panel: PresetsPanel) -> None:
        kit = panel.kit
        self.slot = slot
        self.name_title = kit.title("")
        self.name_value = kit.clickable("", lambda _e: panel.rename(slot), size=26, max_lines=1)
        self.state_text = ft.Text(
            "",
            size=_DETAIL_SIZE,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
            max_lines=2,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self.name_card = kit.unit_card(
            title=self.name_title,
            value=self.name_value,
            extra_controls=(ft.Container(self.state_text, alignment=ft.Alignment.CENTER),),
        )
        self.summary_title = kit.title("")
        self.summary_value = kit.clickable("", lambda _e: panel.edit(slot), size=28, max_lines=1)
        self.summary_detail = ft.Text(
            "",
            size=_DETAIL_SIZE,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
            max_lines=3,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self.summary_card = kit.unit_card(
            title=self.summary_title,
            value=self.summary_value,
            extra_controls=(ft.Container(self.summary_detail, alignment=ft.Alignment.CENTER),),
        )
        self.action_title = kit.title("")
        self.action_value = kit.clickable("", lambda _e: panel.activate(slot), size=28)
        self.save_button = ft.TextButton(
            content="",
            icon=ft.Icons.SAVE_OUTLINED,
            on_click=lambda _e: panel.save_current(slot),
            style=ft.ButtonStyle(
                color={
                    ft.ControlState.HOVERED: COLOR_PRIMARY,
                    ft.ControlState.DEFAULT: COLOR_SECONDARY,
                },
                icon_color={
                    ft.ControlState.HOVERED: COLOR_PRIMARY,
                    ft.ControlState.DEFAULT: COLOR_SECONDARY,
                },
                overlay_color=ft.Colors.TRANSPARENT,
                animation_duration=0,
            ),
        )
        self.action_card = kit.unit_card(
            title=self.action_title,
            value=self.action_value,
            extra_controls=(ft.Container(self.save_button, alignment=ft.Alignment.CENTER),),
        )


class PresetsPanel:
    def __init__(
        self,
        kit: SettingsCardKit,
        *,
        open_editor: Callable[[int], None],
        run_task: Callable[..., object],
        translation_label: Callable[[str], str],
    ) -> None:
        self.kit = kit
        self._translation_label = translation_label
        self._open_editor = open_editor
        self._run_task = run_task
        self._controller: PresetController | None = None
        self._presentation: PresetPresentation | None = None
        self._columns = {slot: _PresetColumn(slot, self) for slot in PRESET_SLOTS}
        self._dialog: ft.AlertDialog | None = None
        self.rows: tuple[ft.Control, ...] = tuple(
            kit.triple_row(*(getattr(self._columns[slot], name) for slot in PRESET_SLOTS))
            for name in ("name_card", "summary_card", "action_card")
        )
        self.apply_locale()

    def bind(self, controller: PresetController) -> None:
        self._controller = controller
        controller.listen(self.render)

    def _entry(self, slot: int) -> PresetSlotPresentation | None:
        return self._presentation.slot(slot) if self._presentation is not None else None

    def render(self, presentation: PresetPresentation | None = None) -> None:
        if presentation is not None:
            self._presentation = presentation
        for slot, column in self._columns.items():
            entry = self._entry(slot)
            available = entry is not None
            empty = entry is None or entry.state == "empty"
            column.name_title.value = t("presets.slot", slot=slot)
            self.kit.set_value(
                column.name_value,
                entry.alias if entry is not None and entry.alias else t("presets.add_name"),
                size=26,
            )
            column.name_value.disabled = not available
            state = state_label(entry) if entry is not None else ""
            reason = first_reason(entry) if entry is not None else None
            column.state_text.value = f"{state} · {reason}" if reason else state
            column.state_text.color = (
                COLOR_SUCCESS
                if entry is not None and entry.state == "running"
                else (
                    COLOR_ERROR
                    if entry is not None and entry.state == "unavailable"
                    else COLOR_SECONDARY
                )
            )
            column.summary_title.value = t("presets.summary")
            if empty or entry.languages is None:
                self.kit.set_value(column.summary_value, "+", size=36)
                column.summary_detail.value = t("presets.empty_detail")
            else:
                languages = entry.languages
                self.kit.set_value(column.summary_value, pair_label(entry), size=28)
                peer = (
                    f"{peer_source_label(effective_peer_source(languages))} → "
                    f"{language_name(effective_peer_target(languages))}"
                )
                engines = " · ".join(
                    provider_label(value).replace("\n", " ")
                    for value in (entry.self_stt, entry.peer_stt)
                    if value
                )
                translation = (
                    self._translation_label(entry.translation_model)
                    if entry.translation_model
                    else ""
                )
                column.summary_detail.value = "\n".join(
                    part for part in (peer, engines, translation) if part
                )
            column.summary_value.disabled = not available
            column.action_title.value = t("presets.use")
            if empty:
                action = t("presets.create")
            elif entry.state == "running":
                action = t("presets.applied")
            else:
                action = t("presets.apply")
            self.kit.set_value(column.action_value, action, size=28)
            column.action_value.disabled = not available
            column.save_button.content = t("presets.save_current")
            column.save_button.disabled = not available
            for card in (column.name_card, column.summary_card, column.action_card):
                update_control_if_mounted(card)

    def apply_locale(self) -> None:
        font_family = font_for_language(get_locale())
        for column in self._columns.values():
            for control in (column.name_value, column.summary_value, column.action_value):
                control.content.font_family = font_family
        self.render()

    def edit(self, slot: int) -> None:
        if self._entry(slot) is not None:
            self._open_editor(slot)

    def activate(self, slot: int) -> None:
        entry = self._entry(slot)
        controller = self._controller
        if entry is None or controller is None:
            return
        column = self._columns[slot]
        if entry.state == "empty":
            self._open_editor(slot)
            return
        if entry.state == "unavailable":
            shake(column.action_card)
            if first_reason(entry):
                self.kit.show_snackbar(first_reason(entry), COLOR_ERROR)
            return
        self.kit.bounce(column.action_value)
        controller.apply(slot, self._applied)

    def _applied(self, slot: int, result: dict) -> None:
        message = result_message(result)
        if message is not None:
            shake(self._columns[slot].action_card)
            self.kit.show_snackbar(message, COLOR_ERROR)

    def save_current(self, slot: int) -> None:
        entry = self._entry(slot)
        if entry is None or self._controller is None:
            return
        if entry.state == "empty":
            self._run_task(self._save_current, slot)
            return
        self._confirm(
            t("presets.replace_title", slot=slot),
            t("presets.replace_body"),
            t("presets.replace"),
            lambda: self._run_task(self._save_current, slot),
        )

    async def _save_current(self, slot: int) -> None:
        result = await self._controller.save_current(slot)
        if not result.get("saved"):
            shake(self._columns[slot].action_card)
            self.kit.show_snackbar(
                result_message(result) or t("presets.error.default"), COLOR_ERROR
            )
            return
        reasons = result.get("reasons") or ()
        self.kit.show_snackbar(
            (
                t("presets.saved_unavailable", reason=reasons[0])
                if reasons
                else t("presets.saved", slot=slot)
            ),
            COLOR_SECONDARY,
        )

    def rename(self, slot: int) -> None:
        entry = self._entry(slot)
        page = self.kit.page()
        if entry is None or page is None or self._controller is None:
            return
        field = ft.TextField(
            value=entry.alias,
            max_length=32,
            autofocus=True,
            text_size=20,
            color=COLOR_ON_BACKGROUND,
            border_radius=16,
            hint_text=t("presets.alias_hint"),
        )
        error = ft.Text("", size=_DETAIL_SIZE, weight=ft.FontWeight.BOLD, color=COLOR_ERROR)

        async def submit() -> None:
            result = await self._controller.rename(slot, field.value or "")
            if result.get("saved"):
                self._close_dialog()
                return
            error.value = result_message(result) or t("presets.error.default")
            update_control_if_mounted(error)

        field.on_submit = lambda _e: self._run_task(submit)
        self._show_dialog(
            t("presets.rename_title", slot=slot),
            [field, error],
            t("presets.rename"),
            lambda: self._run_task(submit),
            close_on_confirm=False,
        )

    def _confirm(self, title: str, body: str, label: str, on_confirm: Callable[[], None]) -> None:
        self._show_dialog(
            title,
            [ft.Text(body, size=18, color=COLOR_ON_BACKGROUND)],
            label,
            on_confirm,
        )

    def _show_dialog(
        self,
        title: str,
        body: list[ft.Control],
        confirm_label: str,
        on_confirm: Callable[[], None],
        *,
        close_on_confirm: bool = True,
    ) -> None:
        page = self.kit.page()
        if page is None:
            return

        def confirm() -> None:
            if close_on_confirm:
                self._close_dialog()
            on_confirm()

        cancel = ModalCard(t("presets.editor.cancel"), on_click=self._close_dialog)
        accept = ModalCard(confirm_label, on_click=confirm, selected=True)
        for card in (cancel, accept):
            card.height = _ACTION_CARD_HEIGHT
            card.expand = True
        surface = ft.Container(
            content=ft.Column(
                [
                    ft.Text(title, size=24, weight=ft.FontWeight.BOLD, color=COLOR_SECONDARY),
                    *body,
                    ft.Row([cancel, accept], spacing=CARD_SPACING),
                ],
                spacing=16,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            width=600,
            padding=ft.Padding.all(MODAL_PADDING),
            bgcolor=COLOR_SURFACE,
            border_radius=MODAL_RADIUS,
        )
        self._dialog = build_modal_dialog(surface, on_dismiss=self._dismissed)
        show_modal(page, self._dialog)

    def _dismissed(self, _event: object) -> None:
        self._dialog = None

    def _close_dialog(self) -> None:
        page = self.kit.page()
        if self._dialog is not None and page is not None:
            close_modal(page, self._dialog)

    def will_hide(self) -> None:
        self._close_dialog()


__all__ = ["PresetsPanel"]
