import inspect
from collections.abc import Iterable
from dataclasses import replace
from typing import Callable, Literal
from uuid import UUID

import flet as ft

from puripuly_heart.app.language_selection import (
    LanguageSelectionChange,
    unify_recent_language_codes,
)
from puripuly_heart.app.ports.ui_models import (
    ManagedGemmaDashboardNotice,
    ManagedGemmaNoticeAction,
    OscControlPresentationState,
)
from puripuly_heart.app.services.preset_presentation import PresetLanguages, PresetPresentation
from puripuly_heart.config.runtime_resolution import (
    effective_secondary_source_language,
    stt_supports_auto_language_detection,
)
from puripuly_heart.core.language import get_all_language_options
from puripuly_heart.domain.events import SelfTurnPresentation, bound_direct_caption_text
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.display_card import DisplayCard, choose_input_hint_key
from puripuly_heart.ui.components.language_card import LanguageCard
from puripuly_heart.ui.components.language_modal import LanguageModal
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.components.preset_deck import DeckSlot, PresetDeck
from puripuly_heart.ui.dashboard.capture import (
    CaptureChannelPresentation,
    DashboardCaptureControls,
    capture_presentation_from_contract,
)
from puripuly_heart.ui.dashboard.capture_notices import (
    CaptureNotice,
    gpu_capture_action_label,
    gpu_capture_notice,
    local_asr_capture_notice,
    managed_gemma_capture_notice,
)
from puripuly_heart.ui.dashboard.contract import (
    DashboardCaptureIntents,
    DashboardSurfaceSlots,
    DashboardTranslationIntents,
    InputActivityEffect,
)
from puripuly_heart.ui.dashboard.renderer import (
    DASHBOARD_CONTROL_REGION_EXPAND,
    DASHBOARD_DISPLAY_CARD_EXPAND,
    DASHBOARD_INFO_REGION_EXPAND,
    DASHBOARD_LAYOUT_GAP,
    DASHBOARD_POWER_BUTTON_ICON_SIZE,
    DASHBOARD_POWER_BUTTON_LABEL_SIZE,
    DASHBOARD_SHELL_SPACING,
    compose_dashboard_surface,
)
from puripuly_heart.ui.flet_runtime import control_page
from puripuly_heart.ui.fonts import TypeFace, font_for_language, locale_body_letter_spacing
from puripuly_heart.ui.gpu_notice import GpuDashboardNotice, GpuNoticeAction
from puripuly_heart.ui.i18n import get_locale, language_name, t
from puripuly_heart.ui.overlay_peer_contract import OverlayPeerConsumerContract
from puripuly_heart.ui.presets import (
    effective_peer_source,
    effective_peer_target,
    first_reason,
    pair_label,
    result_message,
    slot_title,
    state_label,
)

OVERLAY_FAILURE_REASON_ONLY_NOTICE_REASONS = {"steamvr_not_running"}

__all__ = [
    "DASHBOARD_CONTROL_REGION_EXPAND",
    "DASHBOARD_DISPLAY_CARD_EXPAND",
    "DASHBOARD_INFO_REGION_EXPAND",
    "DASHBOARD_LAYOUT_GAP",
    "DASHBOARD_POWER_BUTTON_ICON_SIZE",
    "DASHBOARD_POWER_BUTTON_LABEL_SIZE",
    "DASHBOARD_SHELL_SPACING",
    "DashboardView",
]
OVERLAY_YIELDING_NOTICE_SOURCES = {"overlay_fallback", "overlay_failure"}
SOURCE_MODE_AUTO = "auto"
SECONDARY_LANGUAGE_NONE = "none"


def _source_language_label(code: str) -> str:
    return t("dashboard.peer_source.automatic") if code == SOURCE_MODE_AUTO else language_name(code)


class DashboardView(ft.Column):
    """Main dashboard tuned for the 4:3 VR-friendly shell layout."""

    _LANG_OPTIONS = get_all_language_options()

    def __init__(self):
        super().__init__(expand=True, spacing=DASHBOARD_SHELL_SPACING)

        self._motion_scope = motion.MotionScope()

        # State
        self.is_connected = False
        self._connection_status = "disconnected"
        self.is_power_on = False
        self.is_translation_on = False
        self.is_stt_on = False
        self._stt_is_starting = False
        self._translation_is_starting = False
        self.translation_needs_key = False
        self.stt_needs_key = False
        self.peer_needs_key = False
        self.last_sent_text = t("dashboard.ready")
        self.history_items = []

        # Warning state for UI feedback
        self._translation_showing_warning = False
        self._stt_showing_warning = False
        self._peer_showing_warning = False
        self._managed_auth_pending = False
        self._local_stt_notice_status: str | None = None
        self._local_stt_notice_percent: int | None = None
        self._local_stt_notice_model_id: str | None = None
        self._gpu_notice: GpuDashboardNotice | None = None
        self._managed_gemma_notice: ManagedGemmaDashboardNotice | None = None
        self._notice_sequence = 0
        self._notice_started: dict[str, int] = {}
        self._visible_notice_source: str | None = None
        self._vrchat_osc_notice_active = False
        self._overlay_session_fallback_notice_active = False
        self._overlay_peer_contract: OverlayPeerConsumerContract | None = None
        self._process_capture_warning_active = False
        self._process_capture_warning_reason: str | None = None
        self._process_capture_warning_locale: str | None = None
        self._process_capture_warning_text = ""
        self._current_display_text: str | None = None
        self._primary_display_revision = 0
        self._pending_submit_echo: str | None = None
        self._process_capture_warning_display_revision: int | None = None

        # Current language settings
        self._source_lang_code = "ko"
        self._secondary_source_lang_code = ""
        self._target_lang_code = "en"
        self._secondary_target_lang_code = ""
        self._peer_source_lang_code = "en"
        self._peer_target_lang_code = "ko"
        self._peer_source_mode = "manual"
        self._peer_auto_detect_available = True
        self._self_secondary_source_language_codes: frozenset[str] = frozenset()
        self._message_input_focused = False

        # One recent-language queue shared by every language modal.
        self._recent_langs: list[str] = []

        # Callbacks (assigned by App)
        self.on_send_message = None
        self.on_toggle_translation = None
        self.on_toggle_stt = None
        self.on_toggle_overlay = None
        self.on_toggle_peer_translation = None
        self.on_retry_peer_process_capture = None
        self.on_open_direct_link = None
        self.on_gpu_notice_action: Callable[[GpuNoticeAction], object] | None = None
        self.on_managed_gemma_notice_action: Callable[[ManagedGemmaNoticeAction], object] | None = (
            None
        )
        self.on_language_change: Callable[[LanguageSelectionChange], None] | None = None
        self.on_message_input_activity = None
        self.on_preset_select: Callable[[int], None] | None = None
        self.on_preset_create: Callable[[int], None] | None = None
        self.on_preset_refuse: Callable[[str], None] | None = None
        self._preset_languages: dict[int, PresetLanguages] = {}
        self._preset_roll: tuple[float, float] | None = None
        self._preset_pending = False

        self._build_ui()

    def _build_ui(self):
        # Left-side control grid
        self._capture_controls = DashboardCaptureControls(
            on_self_capture_click=self._toggle_stt,
            on_peer_capture_click=self._toggle_peer_translation,
            on_overlay_click=self._toggle_overlay,
            on_open_direct_link=self._open_direct_link,
        )
        self.trans_button = PowerButton(
            label=t("dashboard.trans_label"),
            icon=ft.Icons.TRANSLATE,
            on_click=self._toggle_translation,
            icon_size=DASHBOARD_POWER_BUTTON_ICON_SIZE,
            label_size=DASHBOARD_POWER_BUTTON_LABEL_SIZE,
        )
        self._sync_stt_button_state()
        self._sync_translation_button_state()
        self._sync_overlay_peer_buttons()

        # Right-side information stack
        self.display_card = DisplayCard(
            on_submit=self._on_submit,
            on_input_focus_change=self._set_message_input_focused,
            on_input_activity=self._on_message_input_activity,
            motion_scope=self._motion_scope,
        )
        self.language_card = LanguageCard(
            on_self_source_click=self._open_source_dialog,
            on_self_target_click=self._open_target_dialog,
            on_self_swap_click=self._swap_languages,
            on_peer_source_click=self._open_peer_source_dialog,
            on_peer_target_click=self._open_peer_target_dialog,
            on_peer_swap_click=self._swap_peer_languages,
            on_self_secondary_source_click=self._open_secondary_source_dialog,
            on_self_secondary_target_click=self._open_secondary_target_dialog,
            motion_scope=self._motion_scope,
        )
        self._refresh_language_card()
        self._update_input_font()
        self.preset_deck = PresetDeck(
            language_card=self.language_card,
            on_select=self._select_preset,
            on_create=self._create_preset,
            on_refuse=self._refuse_preset,
            motion_scope=self._motion_scope,
        )

        surface = compose_dashboard_surface(
            DashboardSurfaceSlots.from_capture_provider(
                self._capture_controls,
                translation=self.trans_button,
                display=self.display_card,
                language=self.preset_deck,
            )
        )
        self.top_controls = surface.top_controls
        self.bottom_controls = surface.bottom_controls
        self.control_grid = surface.control_grid
        self.display_card_slot = surface.display_card_slot
        self.language_card_slot = surface.language_card_slot
        self.info_stack = surface.info_stack
        self.control_region = surface.control_region
        self.info_region = surface.info_region
        self.main_surface = surface.main_surface
        self.shell_content = surface.shell_content
        self.controls = [surface.root]

    def will_unmount(self) -> None:
        self._message_input_focused = False
        self._motion_scope.reset(update=False)

    def set_preset_presentation(self, presentation: PresetPresentation) -> None:
        self._preset_languages = {
            entry.slot: entry.languages
            for entry in presentation.slots
            if entry.languages is not None
        }
        slots = {}
        for entry in presentation.slots:
            notice = (
                first_reason(entry) or state_label(entry) if entry.state == "unavailable" else None
            )
            slots[entry.slot] = DeckSlot(
                slot=entry.slot,
                state=entry.state,
                pair=pair_label(entry),
                title=slot_title(entry),
                notice=notice,
            )
        self.preset_deck.set_slots(slots, presentation.active_slot)

    def _select_preset(self, slot: int, direction: int, axis: str) -> None:
        languages = self._preset_languages.get(slot)
        if languages is not None:
            self._preset_roll = (
                (0.0, -float(direction)) if axis == "y" else (-float(direction), 0.0)
            )
            self._preset_pending = True
            self._show_preset_languages(languages, roll=self._preset_roll)
        if self.on_preset_select is not None:
            self.on_preset_select(slot)

    def _show_preset_languages(
        self, languages: PresetLanguages, *, roll: tuple[float, float]
    ) -> None:
        secondary_target = languages.secondary_target
        self._render_language_card(
            source=languages.source,
            target=languages.target,
            secondary_target="" if secondary_target == languages.target else secondary_target,
            secondary_source=languages.secondary_source,
            peer_source=effective_peer_source(languages),
            peer_target=effective_peer_target(languages),
            roll=roll,
            roll_unchanged=True,
            secondary_source_resolved=True,
        )

    def _create_preset(self, slot: int) -> None:
        if self.on_preset_create is not None:
            self.on_preset_create(slot)

    def _refuse_preset(self, message: str) -> None:
        if self.on_preset_refuse is not None:
            self.on_preset_refuse(message)

    def preset_apply_finished(self, slot: int, result: dict) -> None:
        message = result_message(result)
        if message is not None:
            self.preset_deck.refuse(message)
        if not self._preset_pending:
            return
        self._preset_pending = False
        roll = self._preset_roll if message is not None else None
        self._refresh_language_card(roll=None if roll is None else (-roll[0], -roll[1]))

    def set_preset_editor_open(self, open_: bool) -> None:
        self.preset_deck.set_editor_open(open_)

    @property
    def stt_button(self) -> ft.Control:
        return self._capture_controls.self_capture_control()

    @property
    def peer_button(self) -> ft.Control:
        return self._capture_controls.peer_capture_control()

    @property
    def overlay_button(self) -> ft.Control:
        return self._capture_controls.overlay_control()

    def self_capture_control(self) -> ft.Control:
        return self._capture_controls.self_capture_control()

    def peer_capture_control(self) -> ft.Control:
        return self._capture_controls.peer_capture_control()

    def overlay_control(self) -> ft.Control:
        return self._capture_controls.overlay_control()

    def bind_dashboard_intents(
        self,
        *,
        translation: DashboardTranslationIntents,
        capture: DashboardCaptureIntents,
    ) -> None:
        self.on_send_message = translation.submit_message
        self.on_toggle_translation = translation.toggle_translation
        self.on_language_change = translation.change_language
        self.on_message_input_activity = translation.report_input_activity
        self.on_toggle_stt = capture.toggle_self_capture
        self.on_toggle_peer_translation = capture.toggle_peer_capture
        self.on_toggle_overlay = capture.toggle_overlay
        self.on_retry_peer_process_capture = capture.retry_peer_process_capture
        self.on_gpu_notice_action = capture.run_gpu_notice_action
        self.on_managed_gemma_notice_action = capture.run_managed_gemma_notice_action

    def _toggle_overlay(self) -> None:
        enabled = True
        if self._overlay_peer_contract is not None:
            enabled = not self._overlay_peer_contract.overlay.intent_enabled
        if self.on_toggle_overlay:
            self.on_toggle_overlay(enabled)

    def set_direct_link(self, linked: bool) -> None:
        self._capture_controls.set_direct_link(linked)

    def _open_direct_link(self) -> None:
        if self.on_open_direct_link:
            self.on_open_direct_link()

    def _toggle_peer_translation(self) -> None:
        contract = self._overlay_peer_contract
        if self._peer_showing_warning:
            self._peer_showing_warning = False
            self._dismiss_api_key_warning_display()
            self._sync_overlay_peer_buttons()
            return
        if self.peer_needs_key and (contract is None or not contract.peer.intent_enabled):
            self._peer_showing_warning = True
            self.set_display_text(t("dashboard.warn_stt_key"), as_translation=True)
            self._sync_overlay_peer_buttons()
            return
        enabled = True
        if contract is not None:
            enabled = not contract.peer.intent_enabled
        if self.on_toggle_peer_translation:
            self.on_toggle_peer_translation(enabled)

    def _sync_stt_button_state(self) -> None:
        self._capture_controls.apply_self_capture_state(
            enabled=self.is_stt_on,
            starting=self._stt_is_starting,
            warning=self._stt_showing_warning,
        )

    def _sync_translation_button_state(self) -> None:
        self.trans_button.set_state(
            self.is_translation_on,
            needs_key=self._translation_showing_warning,
            is_starting=self._translation_is_starting,
        )

    def _sync_overlay_peer_buttons(self, *, animate: bool = True) -> None:
        presentation = capture_presentation_from_contract(self._overlay_peer_contract)
        if self._peer_showing_warning:
            presentation = replace(
                presentation,
                peer=CaptureChannelPresentation(enabled=False, warning=True),
            )
        self._capture_controls.apply_presentation(presentation)
        self._sync_notice(animate=animate)

    def _restore_status_display(self) -> None:
        status = getattr(self, "_connection_status", "disconnected") or "disconnected"
        if not hasattr(self, "display_card"):
            self._connection_status = status
            self.is_connected = status == "connected"
            self.set_display_text("")
            return
        self.set_status(status, replace_content=True)

    def _dismiss_api_key_warning_display(self) -> None:
        if self._stt_showing_warning:
            self.set_display_text(t("dashboard.warn_stt_key"), as_translation=True)
            return
        if self._peer_showing_warning:
            self.set_display_text(t("dashboard.warn_stt_key"), as_translation=True)
            return
        if self._translation_showing_warning:
            self.set_display_text(t("dashboard.warn_llm_key"), as_translation=True)
            return
        if self._process_capture_warning_active and self._process_capture_warning_text:
            self.set_display_text(self._process_capture_warning_text)
            return
        self._restore_status_display()

    def _toggle_stt(self):
        if self._stt_is_starting or self.is_stt_on:
            self.is_stt_on = False
            self._stt_is_starting = False
            self._stt_showing_warning = False
        elif self._stt_showing_warning:
            self._stt_showing_warning = False
            self._dismiss_api_key_warning_display()
        elif self.stt_needs_key:
            self._stt_showing_warning = True
            self.set_display_text(t("dashboard.warn_stt_key"), as_translation=True)
        else:
            self.is_stt_on = True
            self._stt_is_starting = True
            self._stt_showing_warning = False

        self._sync_stt_button_state()

        if self.on_toggle_stt:
            self.on_toggle_stt(self.is_stt_on)

    def _toggle_translation(self):
        if self._translation_is_starting or self.is_translation_on:
            self.is_translation_on = False
            self._translation_is_starting = False
            self._translation_showing_warning = False
        elif self._translation_showing_warning:
            self._translation_showing_warning = False
            self._dismiss_api_key_warning_display()
        elif self.translation_needs_key:
            self._translation_showing_warning = True
            self.set_display_text(t("dashboard.warn_llm_key"), as_translation=True)
        else:
            self.is_translation_on = True
            self._translation_showing_warning = False

        self._sync_translation_button_state()

        self.is_power_on = self.is_translation_on
        if self.on_toggle_translation:
            self.on_toggle_translation(self.is_translation_on)

    def _on_submit(self, text: str):
        self.set_display_text(text, language_code=self._source_lang_code)
        if self.on_send_message:
            self._pending_submit_echo = text
            self.on_send_message("You", text)

    def _set_message_input_focused(self, focused: bool) -> None:
        self._message_input_focused = bool(focused)

    def _on_message_input_activity(self, has_text: bool) -> InputActivityEffect | None:
        if self.on_message_input_activity:
            return self.on_message_input_activity(bool(has_text))
        return None

    def apply_launch_input_hint(self, *, first_launch: bool) -> None:
        self.display_card.set_input_hint_key(choose_input_hint_key(first_launch=first_launch))

    def handle_message_input_tab_key(self) -> bool:
        if not self._message_input_focused:
            return False

        self._swap_languages()
        self.display_card.focus_input()
        return True

    def _open_source_dialog(self):
        modal = LanguageModal(
            page=self.page,
            languages=self._LANG_OPTIONS,
            on_select=self._on_source_select,
        )
        modal.open(current=self._source_lang_code, recent=self._recent_langs)

    def _open_secondary_source_dialog(self) -> None:
        if self._source_lang_code not in self._self_secondary_source_language_codes:
            return
        self._open_secondary_language_dialog(
            primary_code=self._source_lang_code,
            secondary_code=self._effective_secondary_source_code(),
            on_select=self._on_secondary_source_select,
            supported_codes=self._self_secondary_source_language_codes,
        )

    def _open_target_dialog(self):
        modal = LanguageModal(
            page=self.page,
            languages=self._LANG_OPTIONS,
            on_select=self._on_target_select,
        )
        modal.open(current=self._target_lang_code, recent=self._recent_langs)

    def _open_secondary_target_dialog(self):
        self._open_secondary_language_dialog(
            primary_code=self._target_lang_code,
            secondary_code=self._secondary_target_lang_code,
            on_select=self._on_secondary_target_select,
        )

    def _open_secondary_language_dialog(
        self,
        *,
        primary_code: str,
        secondary_code: str,
        on_select: Callable[[str], None],
        supported_codes: frozenset[str] | None = None,
    ) -> None:
        disabled_codes = {primary_code}
        if supported_codes is not None:
            disabled_codes.update(
                code for code, _ in self._LANG_OPTIONS if code not in supported_codes
            )
        modal = LanguageModal(
            page=self.page,
            languages=((SECONDARY_LANGUAGE_NONE, ""), *self._LANG_OPTIONS),
            on_select=on_select,
            label_for_code=lambda code: (
                t("dashboard.language.secondary_target.none")
                if code == SECONDARY_LANGUAGE_NONE
                else language_name(code)
            ),
            disabled_codes=disabled_codes,
        )
        modal.open(
            current=secondary_code or SECONDARY_LANGUAGE_NONE,
            recent=self._recent_langs,
        )

    def _open_peer_source_dialog(self):
        modal = LanguageModal(
            page=self.page,
            languages=((SOURCE_MODE_AUTO, ""), *self._LANG_OPTIONS),
            on_select=self._on_peer_source_select,
            label_for_code=_source_language_label,
            description_for_code=lambda code: (
                t("dashboard.peer_source.automatic.description") if code == SOURCE_MODE_AUTO else ""
            ),
            disabled_codes=set() if self._peer_auto_detect_available else {SOURCE_MODE_AUTO},
        )
        modal.open(current=self._effective_peer_source_lang_code(), recent=self._recent_langs)

    def _open_peer_target_dialog(self):
        modal = LanguageModal(
            page=self.page,
            languages=self._LANG_OPTIONS,
            on_select=self._on_peer_target_select,
        )
        modal.open(current=self._effective_peer_target_lang_code(), recent=self._recent_langs)

    def _on_source_select(self, lang_code: str):
        """Handle source language selection."""
        self._source_lang_code = lang_code
        if self._secondary_source_lang_code == lang_code:
            self._secondary_source_lang_code = ""
        self._add_to_recent(lang_code)
        self._update_input_font()
        self._refresh_language_card(animate_change=True)
        self._notify_language_change()

    def _on_secondary_source_select(self, lang_code: str) -> None:
        codes = self._self_secondary_source_language_codes
        if self._source_lang_code not in codes or (
            lang_code != SECONDARY_LANGUAGE_NONE
            and (lang_code == self._source_lang_code or lang_code not in codes)
        ):
            return
        self._secondary_source_lang_code = "" if lang_code == SECONDARY_LANGUAGE_NONE else lang_code
        if self._secondary_source_lang_code:
            self._add_to_recent(lang_code)
        self._refresh_language_card(animate_change=bool(self._secondary_source_lang_code))
        self._notify_language_change()

    def _on_target_select(self, lang_code: str):
        """Handle primary target language selection."""
        self._target_lang_code = lang_code
        if self._secondary_target_lang_code == lang_code:
            self._secondary_target_lang_code = ""
        self._add_to_recent(lang_code)
        self._refresh_language_card(animate_change=True)
        self._notify_language_change()

    def _on_secondary_target_select(self, lang_code: str):
        """Handle secondary target language selection."""
        if lang_code == SECONDARY_LANGUAGE_NONE or lang_code == self._target_lang_code:
            self._secondary_target_lang_code = ""
            self._refresh_language_card()
            self._notify_language_change()
            return
        self._secondary_target_lang_code = lang_code
        self._add_to_recent(lang_code)
        self._refresh_language_card(animate_change=True)
        self._notify_language_change()

    def _on_peer_source_select(self, lang_code: str):
        if lang_code == SOURCE_MODE_AUTO:
            self._peer_source_mode = SOURCE_MODE_AUTO
            self._refresh_language_card(animate_change=True)
            self._notify_language_change()
            return
        self._peer_source_mode = "manual"
        self._peer_source_lang_code = "" if lang_code == self._source_lang_code else lang_code
        self._add_to_recent(lang_code)
        self._refresh_language_card(animate_change=True)
        self._notify_language_change()

    def _on_peer_target_select(self, lang_code: str):
        self._peer_target_lang_code = "" if lang_code == self._target_lang_code else lang_code
        self._add_to_recent(lang_code)
        self._refresh_language_card(animate_change=True)
        self._notify_language_change()

    def _swap_languages(self):
        """Swap the primary languages and clear any resulting duplicate."""
        self._source_lang_code, self._target_lang_code = (
            self._target_lang_code,
            self._source_lang_code,
        )
        if self._secondary_source_lang_code == self._source_lang_code:
            self._secondary_source_lang_code = ""
        if self._secondary_target_lang_code == self._target_lang_code:
            self._secondary_target_lang_code = ""
        self._update_input_font()
        self._refresh_language_card(swap="self")
        self._notify_language_change()

    def _swap_peer_languages(self):
        if self._peer_source_mode == SOURCE_MODE_AUTO:
            manual_peer_source = self._peer_source_lang_code or self._source_lang_code
            self._peer_source_lang_code = self._effective_peer_target_lang_code()
            self._peer_target_lang_code = manual_peer_source
            self._refresh_language_card(swap="peer")
            self._notify_language_change()
            return
        current_peer_source = self._effective_peer_source_lang_code()
        current_peer_target = self._effective_peer_target_lang_code()
        self._peer_source_lang_code = current_peer_target
        self._peer_target_lang_code = current_peer_source
        self._refresh_language_card(swap="peer")
        self._notify_language_change()

    def recent_language_codes(self) -> list[str]:
        """Return a copy of the shared recent-language queue."""
        return list(self._recent_langs)

    def remember_recent_language(self, lang_code: str) -> None:
        """Record a language in the shared queue."""
        self._add_to_recent(lang_code)

    def _add_to_recent(self, lang_code: str) -> None:
        """Add a language to the shared queue, keeping at most three entries."""
        self._recent_langs = unify_recent_language_codes([lang_code, *self._recent_langs])

    def _notify_language_change(self):
        if self.on_language_change:
            self.on_language_change(
                LanguageSelectionChange(
                    source_code=self._source_lang_code,
                    target_code=self._target_lang_code,
                    secondary_target_code=self._secondary_target_lang_code,
                    peer_source_code=self._peer_source_lang_code,
                    peer_target_code=self._peer_target_lang_code,
                    peer_source_mode=self._peer_source_mode,
                    recent_source_codes=tuple(self._recent_langs),
                    recent_target_codes=tuple(self._recent_langs),
                    secondary_source_code=self._secondary_source_lang_code,
                )
            )

    def _effective_peer_source_lang_code(self) -> str:
        if self._peer_source_mode == SOURCE_MODE_AUTO:
            return SOURCE_MODE_AUTO
        return self._peer_source_lang_code or self._source_lang_code

    def _effective_peer_target_lang_code(self) -> str:
        return self._peer_target_lang_code or self._target_lang_code

    def _effective_secondary_source_code(self) -> str:
        return effective_secondary_source_language(
            self._source_lang_code,
            self._secondary_source_lang_code,
            self._self_secondary_source_language_codes,
        )

    def _refresh_language_card(
        self,
        *,
        swap: Literal["self", "peer"] | None = None,
        animate_change: bool = False,
        roll: tuple[float, float] | None = None,
    ) -> None:
        self._render_language_card(
            source=self._source_lang_code,
            target=self._target_lang_code,
            secondary_target=self._secondary_target_lang_code,
            secondary_source=self._secondary_source_lang_code,
            peer_source=self._effective_peer_source_lang_code(),
            peer_target=self._effective_peer_target_lang_code(),
            swap=swap,
            animate_change=animate_change,
            roll=roll,
        )

    def _render_language_card(
        self,
        *,
        source: str,
        target: str,
        secondary_target: str,
        secondary_source: str,
        peer_source: str,
        peer_target: str,
        swap: Literal["self", "peer"] | None = None,
        animate_change: bool = False,
        roll: tuple[float, float] | None = None,
        roll_unchanged: bool = False,
        secondary_source_resolved: bool = False,
    ) -> None:
        codes = self._self_secondary_source_language_codes
        self.language_card.set_self_secondary_source_enabled(source in codes)
        effective_secondary = (
            secondary_source
            if secondary_source_resolved
            else effective_secondary_source_language(source, secondary_source, codes)
        )
        self.language_card.set_languages(
            language_name(source),
            language_name(target),
            _source_language_label(peer_source),
            language_name(peer_target),
            language_name(secondary_target) if secondary_target else "",
            self_secondary_source=(
                language_name(effective_secondary) if effective_secondary else ""
            ),
            swap=swap,
            animate_change=animate_change,
            roll=roll,
            roll_unchanged=roll_unchanged,
        )

    def set_status(self, status: str, *, replace_content: bool = False) -> None:
        self._connection_status = status
        self.is_connected = status == "connected"
        status_face = self._typeface(None)
        if self.display_card.set_status(
            status,
            font_family=status_face.font_family,
            letter_spacing=status_face.letter_spacing,
            replace_content=replace_content,
        ):
            self._pending_submit_echo = None
            self._primary_display_revision += 1
            self._current_display_text = None

    def set_languages_from_codes(
        self,
        source_code: str,
        target_code: str,
        peer_source_code: str = "",
        peer_target_code: str = "",
        peer_source_mode: str = "manual",
        secondary_target_code: str = "",
        *,
        secondary_source_language: str = "",
    ) -> None:
        self._source_lang_code = source_code
        self._secondary_source_lang_code = (
            "" if secondary_source_language == source_code else secondary_source_language
        )
        self._target_lang_code = target_code
        self._secondary_target_lang_code = (
            "" if secondary_target_code == target_code else secondary_target_code
        )
        self._peer_source_lang_code = peer_source_code
        self._peer_target_lang_code = peer_target_code
        self._peer_source_mode = peer_source_mode
        self._update_input_font()
        if not self._preset_pending:
            self._refresh_language_card()

    def project_osc_control_state(self, state: OscControlPresentationState) -> None:
        control = state.changed_control
        if control == "PuriPuly_Talk":
            if self._stt_is_starting:
                self._sync_stt_button_state()
            else:
                self.set_stt_enabled(state.self_capture)
        elif control == "PuriPuly_Trans":
            self.set_translation_enabled(state.translation)
        elif control in {
            "PuriPuly_PeerAuto",
            "PuriPuly_SelfSrcLang",
            "PuriPuly_SelfSrcLang2",
            "PuriPuly_SelfDstLang",
            "PuriPuly_SelfDstLang2",
            "PuriPuly_PeerSrcLang",
            "PuriPuly_PeerDstLang",
        }:
            self.set_languages_from_codes(
                state.self_source_language,
                state.self_target_language,
                state.peer_source_language,
                state.peer_target_language,
                state.peer_source_mode,
                state.self_secondary_target_language,
                secondary_source_language=state.self_secondary_source_language,
            )
            self.set_self_secondary_source_language_codes(
                state.self_secondary_source_language_codes
            )
        elif control == "PuriPuly_SelfASR":
            self.set_self_secondary_source_language_codes(
                state.self_secondary_source_language_codes
            )
        elif control == "PuriPuly_PeerASR":
            self.set_peer_auto_detect_available(
                stt_supports_auto_language_detection(state.peer_asr)
            )
        elif control in {"PuriPuly_Listen", "PuriPuly_Captions"}:
            capture = capture_presentation_from_contract(self._overlay_peer_contract)
            if control == "PuriPuly_Listen":
                if capture.peer.starting or capture.peer.warning or self._peer_showing_warning:
                    self._capture_controls.apply_peer_capture_state(
                        enabled=capture.peer.enabled and not self._peer_showing_warning,
                        starting=capture.peer.starting,
                        warning=capture.peer.warning or self._peer_showing_warning,
                    )
                else:
                    self._capture_controls.apply_peer_capture_state(enabled=state.peer_capture)
            elif capture.overlay.warning:
                self._capture_controls.apply_overlay_state(
                    enabled=capture.overlay.enabled,
                    warning=True,
                )
            elif capture.overlay.starting:
                self._capture_controls.apply_overlay_state(
                    enabled=capture.overlay.enabled,
                    starting=True,
                )
            else:
                self._capture_controls.apply_overlay_state(enabled=state.captions)

    def set_self_secondary_source_language_codes(self, language_codes: Iterable[str]) -> None:
        codes = frozenset(language_codes)
        if self._self_secondary_source_language_codes == codes:
            return
        self._self_secondary_source_language_codes = codes
        self._refresh_language_card()

    def set_peer_auto_detect_available(self, available: bool) -> None:
        self._peer_auto_detect_available = bool(available)

    def set_translation_enabled(self, enabled: bool) -> None:
        self.is_translation_on = bool(enabled)
        if self.is_translation_on:
            self._translation_showing_warning = False
        self._sync_translation_button_state()

    def set_stt_enabled(self, enabled: bool) -> None:
        self.is_stt_on = bool(enabled)
        self._stt_is_starting = False
        if self.is_stt_on:
            self._stt_showing_warning = False
        self._sync_stt_button_state()

    def set_stt_starting(self, starting: bool) -> None:
        self._stt_is_starting = bool(starting)
        self._sync_stt_button_state()

    def set_translation_starting(self, starting: bool) -> None:
        self._translation_is_starting = bool(starting)
        self._sync_translation_button_state()

    def set_overlay_peer_contract(self, contract: OverlayPeerConsumerContract) -> None:
        self._overlay_peer_contract = contract
        self._sync_overlay_peer_buttons()
        presentation = capture_presentation_from_contract(contract)
        if presentation.process_capture_warning_active:
            warning_changed = (
                not self._process_capture_warning_active
                or self._process_capture_warning_reason
                != presentation.process_capture_warning_reason
                or (
                    self._process_capture_warning_text != presentation.process_capture_warning_text
                    and self._process_capture_warning_locale == get_locale()
                )
            )
            self._process_capture_warning_active = True
            self._process_capture_warning_reason = presentation.process_capture_warning_reason
            if warning_changed:
                self._process_capture_warning_text = presentation.process_capture_warning_text
                self._process_capture_warning_locale = get_locale()
                self.set_display_text(presentation.process_capture_warning_text)
                self._process_capture_warning_display_revision = self._primary_display_revision
            return
        if self._process_capture_warning_active:
            warning_text = self._process_capture_warning_text
            self._process_capture_warning_active = False
            self._process_capture_warning_reason = None
            self._process_capture_warning_locale = None
            self._process_capture_warning_text = ""
            warning_display_revision = self._process_capture_warning_display_revision
            self._process_capture_warning_display_revision = None
            if (
                self._current_display_text == warning_text
                and self._primary_display_revision == warning_display_revision
            ):
                self._restore_status_display()

    def set_translation_needs_key(self, needs_key: bool, *, update_ui: bool = True) -> None:
        self.translation_needs_key = bool(needs_key)
        if update_ui and not self.is_translation_on:
            if not needs_key and self._translation_showing_warning:
                self._translation_showing_warning = False
                self._sync_translation_button_state()

    def set_stt_needs_key(self, needs_key: bool, *, update_ui: bool = True) -> None:
        self.stt_needs_key = bool(needs_key)
        if update_ui and not self.is_stt_on:
            if not needs_key and self._stt_showing_warning:
                self._stt_showing_warning = False
                self._sync_stt_button_state()

    def set_peer_needs_key(self, needs_key: bool, *, update_ui: bool = True) -> None:
        self.peer_needs_key = bool(needs_key)
        contract = self._overlay_peer_contract
        peer_on = bool(contract is not None and contract.peer.intent_enabled)
        if update_ui and not peer_on:
            if not needs_key and self._peer_showing_warning:
                self._peer_showing_warning = False
                self._sync_overlay_peer_buttons()

    def set_display_text(
        self,
        text: str,
        *,
        language_code: str | None = None,
        is_error: bool = False,
        debug_prefix: str | None = None,
        as_translation: bool = False,
        utterance_id: UUID | None = None,
        animate: bool = True,
    ) -> None:
        """Update the display card primary line with new text."""
        pending_echo = self._pending_submit_echo
        self._pending_submit_echo = None
        self._primary_display_revision += 1
        self._current_display_text = text
        echo = utterance_id is not None and pending_echo == text
        face = self._typeface(language_code)
        self.display_card.set_display(
            text,
            is_error=is_error,
            font_family=face.font_family,
            letter_spacing=face.letter_spacing,
            debug_prefix=debug_prefix,
            as_translation=as_translation,
            utterance_id=utterance_id,
            animate=animate,
            enter=not echo,
        )

    def set_display_translation_text(
        self,
        text: str | None,
        *,
        language_code: str | None = None,
        debug_prefix: str | None = None,
        utterance_id: UUID | None = None,
    ) -> None:
        """Update the display card translation line."""
        self._pending_submit_echo = None
        face = self._typeface(language_code)
        self.display_card.set_display_translation(
            text,
            font_family=face.font_family,
            letter_spacing=face.letter_spacing,
            debug_prefix=debug_prefix,
            utterance_id=utterance_id,
        )

    def set_self_turn(self, snapshot: SelfTurnPresentation) -> None:
        peer = snapshot.direct_voice_channel == "peer"
        previous = getattr(
            self, "_peer_direct_turn_snapshot" if peer else "_self_turn_snapshot", None
        )
        if previous is not None:
            order = (snapshot.turn_generation, snapshot.turn_order)
            previous_order = (previous.turn_generation, previous.turn_order)
            if order < previous_order or (
                snapshot.utterance_id == previous.utterance_id
                and snapshot.revision <= previous.revision
            ):
                return
        self._pending_submit_echo = None
        if peer:
            self._peer_direct_turn_snapshot = snapshot
        else:
            self._self_turn_snapshot = snapshot
        self._primary_display_revision += 1
        progressive = snapshot.direct_voice_channel is not None
        source_text = (
            bound_direct_caption_text(snapshot.source_text) if progressive else snapshot.source_text
        )
        self._current_display_text = source_text
        primary = snapshot.targets[0] if snapshot.targets else None
        translation = (
            primary.translation
            if primary is not None
            and primary.status == "ready"
            and primary.source_revision == snapshot.source_revision
            and snapshot.status not in ("cancelled", "expired")
            else None
        )
        translation_text = translation.text if translation is not None else None
        if progressive and translation_text is not None:
            translation_text = bound_direct_caption_text(translation_text)
        self.display_card.set_turn(
            source_text,
            translation_text,
            source_face=self._typeface(snapshot.source_language),
            translation_face=self._typeface(
                primary.target_language if translation is not None else snapshot.source_language
            ),
            utterance_id=snapshot.utterance_id,
            progressive=progressive,
        )

    def set_managed_auth_pending(self, pending: bool) -> None:
        self._managed_auth_pending = bool(pending)
        self._sync_notice()

    def set_local_stt_notice(self, status: str | None, percent: int | None = None) -> None:
        self._local_stt_notice_status = status
        self._local_stt_notice_percent = percent if status == "downloading" else None

        self._sync_notice()

    def set_local_stt_notice_model(self, model_id: str | None) -> None:
        self._local_stt_notice_model_id = model_id
        self._sync_notice()

    def set_gpu_notice(self, notice: GpuDashboardNotice | None) -> None:
        self._gpu_notice = notice
        self._sync_notice()

    def set_managed_gemma_notice(
        self,
        notice: ManagedGemmaDashboardNotice | None,
    ) -> None:
        self._managed_gemma_notice = notice
        self._sync_notice()

    def _run_gpu_notice_action(self, action: GpuNoticeAction) -> None:
        self._run_notice_action(self.on_gpu_notice_action, action)

    def _run_notice_action(
        self,
        callback: Callable[..., object] | None,
        action: str,
    ) -> None:
        page = control_page(self)
        run_task = getattr(page, "run_task", None)
        if callback is None or not callable(run_task):
            return

        async def invoke() -> None:
            result = callback(action)
            if inspect.isawaitable(result):
                await result

        run_task(invoke)

    def set_vrchat_osc_notice(self, active: bool) -> None:
        self._vrchat_osc_notice_active = bool(active)
        self._sync_notice()

    def set_overlay_session_fallback_notice(self, active: bool) -> None:
        self._overlay_session_fallback_notice_active = bool(active)
        self._sync_notice()

    def _current_overlay_failure_notice(self) -> CaptureNotice | None:
        contract = self._overlay_peer_contract
        if contract is None:
            return None

        overlay = contract.overlay
        if overlay.state != "warning" or not overlay.failure_reason:
            return None

        status_text = t("settings.overlay.status.failed", default="failed")
        reason_key = f"settings.overlay.failure.{overlay.failure_reason}"
        reason_text = t(reason_key, default=overlay.failure_reason)
        if overlay.failure_reason in OVERLAY_FAILURE_REASON_ONLY_NOTICE_REASONS:
            return CaptureNotice(reason_text, "error", (reason_key,))
        return CaptureNotice(
            t(
                "settings.overlay.status.failed_with_reason",
                status=status_text,
                reason=reason_text,
                default=f"{status_text}: {reason_text}",
            ),
            "error",
            (reason_key,),
        )

    def _notice_candidates(self) -> dict[str, CaptureNotice]:
        candidates: dict[str, CaptureNotice] = {}
        if self._managed_auth_pending:
            key = "dashboard.managed_auth_pending"
            candidates["managed_auth"] = CaptureNotice(t(key), "info", (key,))
        local_stt_notice = local_asr_capture_notice(
            status=self._local_stt_notice_status,
            percent=self._local_stt_notice_percent,
            model_id=self._local_stt_notice_model_id,
        )
        if local_stt_notice is not None:
            candidates["local_stt"] = local_stt_notice
        gpu_notice = gpu_capture_notice(self._gpu_notice)
        if gpu_notice is not None:
            candidates["gpu"] = gpu_notice
        managed_gemma_notice = managed_gemma_capture_notice(self._managed_gemma_notice)
        if managed_gemma_notice is not None:
            candidates["managed_gemma"] = managed_gemma_notice
        if self._overlay_session_fallback_notice_active:
            key = "dashboard.overlay_session_fallback_desktop"
            candidates["overlay_fallback"] = CaptureNotice(t(key), "info", (key,))
        if self._vrchat_osc_notice_active:
            key = "dashboard.vrchat_osc_disabled"
            candidates["vrchat_osc"] = CaptureNotice(t(key), "warning", (key,))
        overlay_notice = self._current_overlay_failure_notice()
        if overlay_notice is not None:
            candidates["overlay_failure"] = overlay_notice
        return candidates

    def _sync_notice(self, *, animate: bool = True) -> None:
        if not hasattr(self, "display_card"):
            return
        candidates = self._notice_candidates()
        for source in tuple(self._notice_started):
            if source not in candidates:
                self._notice_started.pop(source, None)
        for source in candidates:
            if source not in self._notice_started:
                self._notice_sequence += 1
                self._notice_started[source] = self._notice_sequence

        download_source = None
        if self._managed_gemma_notice is not None and self._managed_gemma_notice.status in {
            "checking",
            "downloading",
            "preparing",
        }:
            download_source = "managed_gemma"
        elif self._gpu_notice is not None and self._gpu_notice.status == "installing":
            download_source = "gpu"
        elif self._local_stt_notice_status == "downloading":
            download_source = "local_stt"
        if download_source is not None:
            selected = download_source
        elif self._visible_notice_source in candidates:
            selected = self._visible_notice_source
        else:
            selected = min(candidates, key=self._notice_started.__getitem__) if candidates else None
        self._visible_notice_source = selected
        if selected is None:
            self.display_card.set_notice(None, animate=animate)
            return
        notice = candidates[selected]
        action = notice.action
        yields_to_content = (
            selected in OVERLAY_YIELDING_NOTICE_SOURCES or selected == download_source
        )
        self.display_card.set_notice(
            notice.text,
            notice.tone,
            action_label=gpu_capture_action_label(action),
            on_action=(None if action is None else lambda: self._run_gpu_notice_action(action)),
            yields_to_content=yields_to_content,
            animate=animate,
            identity=notice.identity,
        )

    def apply_locale(self) -> None:
        self._motion_scope.reset()
        self._capture_controls.apply_locale()
        self.trans_button.set_label(t("dashboard.trans_label"))
        self._sync_stt_button_state()
        self._sync_translation_button_state()
        self._sync_overlay_peer_buttons(animate=False)
        ui_face = self._typeface(None)
        input_face = self._typeface(self._source_lang_code)
        self.display_card.apply_locale(
            display_font_family=ui_face.font_family,
            input_font_family=input_face.font_family,
            display_letter_spacing=ui_face.letter_spacing,
            input_letter_spacing=input_face.letter_spacing,
        )
        self._refresh_language_card()
        if not self._process_capture_warning_active and self._stt_showing_warning:
            self.set_display_text(t("dashboard.warn_stt_key"), as_translation=True, animate=False)
        elif not self._process_capture_warning_active and self._peer_showing_warning:
            self.set_display_text(t("dashboard.warn_stt_key"), as_translation=True, animate=False)
        elif not self._process_capture_warning_active and self._translation_showing_warning:
            self.set_display_text(t("dashboard.warn_llm_key"), as_translation=True, animate=False)

    def set_recent_languages(self, source: list[str], target: list[str]) -> None:
        """Load the shared recent queue from the stored source and target lists."""
        self._recent_langs = unify_recent_language_codes(source, target)

    def _update_input_font(self) -> None:
        face = self._typeface(self._source_lang_code)
        self.display_card.set_input_font(
            face.font_family,
            letter_spacing=face.letter_spacing,
        )

    def _ui_font(self) -> str | None:
        return font_for_language(get_locale())

    def _typeface(self, language_code: str | None) -> TypeFace:
        if language_code:
            return TypeFace(
                font_for_language(language_code),
                locale_body_letter_spacing(language_code),
            )
        return TypeFace(self._ui_font(), locale_body_letter_spacing(get_locale()))
