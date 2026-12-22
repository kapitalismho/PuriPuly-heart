import asyncio
import contextlib
import inspect
import json
import logging
import tempfile
import time
import webbrowser
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import flet as ft

from puripuly_heart.app.language_selection import LanguageSelectionChange
from puripuly_heart.app.ports.chatgpt_account import (
    CHATGPT_USAGE_SETTINGS_URL,
    ChatGptConnectResult,
)
from puripuly_heart.app.ports.peer_sharing import PeerSharingActions, PeerSharingPresentation
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.ports.settings_view import (
    ImmediateSettingsIntent,
    LoopbackCaptureSettingsIntent,
    OpenRouterPkceTarget,
    PhotoGeminiFallbackSettingsIntent,
    PhotoRouteSettingsIntent,
    PhotoServerSettingsIntent,
    PhotoStatusSnapshot,
    PromptApplyIntent,
    ProviderApplyIntent,
    TelemetrySettingsIntent,
)
from puripuly_heart.app.ports.ui_application import (
    UiApplicationFactoryPort,
    UiApplicationPort,
)
from puripuly_heart.app.services.agent_chat.provider_setup import (
    ACCOUNT_SETUP_ACTIONS,
    official_link_destination,
)
from puripuly_heart.app.services.agent_chat.secure_entry import AgentSecureEntryController
from puripuly_heart.app.services.application_shutdown import (
    ApplicationShutdownCallback,
    ApplicationShutdownCoordinator,
    application_shutdown_callback,
)
from puripuly_heart.app.services.telemetry_reporting import TelemetryReportingOwner
from puripuly_heart.config.provider_values import QwenRegion
from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.core.diagnostics import (
    diagnostic_operation,
    emit_failure,
    exception_diagnostics,
    safe_exception_fields,
)
from puripuly_heart.core.discord.discord_oauth_loopback import (
    render_discord_oauth_callback_completion_page,
)
from puripuly_heart.core.language import get_stt_compatibility_warning
from puripuly_heart.core.lifecycle import (
    SHUTDOWN_PHASE_FREEZE_INGRESS,
    SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import wait_for_owned_future
from puripuly_heart.core.qq_auth_diagnostics import exception_fields, log_qq_auth
from puripuly_heart.core.stt.recognition_units import gemini_publication_text
from puripuly_heart.domain.models import Transcript
from puripuly_heart.ui.agent_chat_preview import AgentChatPreview, PreviewFamily
from puripuly_heart.ui.components.audio_test_dialog import AudioTestDialog
from puripuly_heart.ui.components.bottom_nav import BottomNavBar
from puripuly_heart.ui.components.chatgpt_auth_dialog import ChatGptAuthDialog
from puripuly_heart.ui.components.debug_preview_panel import DebugPreviewPanel
from puripuly_heart.ui.components.discord_managed_auth_dialog import DiscordManagedAuthDialog
from puripuly_heart.ui.components.founder_letter_dialog import FounderLetterDialog
from puripuly_heart.ui.components.model_assets_dialog import ModelAssetsDialog
from puripuly_heart.ui.components.peer_translation_eula_dialog import PeerTranslationEulaDialog
from puripuly_heart.ui.components.preset_deck import DECK_PEEK_BAND
from puripuly_heart.ui.components.preset_editor_modal import PresetEditorModal
from puripuly_heart.ui.components.qq_managed_auth_dialog import QqManagedAuthDialog
from puripuly_heart.ui.components.settings.direct_link_modals import DirectLinkNotice
from puripuly_heart.ui.components.settings.direct_link_preview import DirectLinkPreview
from puripuly_heart.ui.components.settings.voice_control_notice import VoiceControlNotice
from puripuly_heart.ui.components.settings.voice_control_preview import VoiceControlPreview
from puripuly_heart.ui.components.title_bar import TitleBar
from puripuly_heart.ui.dashboard.contract import (
    DashboardCaptureIntents,
    DashboardTranslationIntents,
    InputActivityEffect,
)
from puripuly_heart.ui.fonts import (
    font_for_language,
    register_ui_fonts,
    typeface_for_language,
)
from puripuly_heart.ui.foundation.adapter import FletFoundationAdapter
from puripuly_heart.ui.foundation.preview import FoundationPreviewSurface
from puripuly_heart.ui.foundation.resources import DEFAULT_FOUNDATION_RESOURCES
from puripuly_heart.ui.foundation.runtime import FletFoundationRuntime
from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS
from puripuly_heart.ui.foundation.window_appearance import load_dark_mode, save_dark_mode
from puripuly_heart.ui.gpu_device import GpuDeviceOption
from puripuly_heart.ui.gpu_notice import GpuDashboardNotice
from puripuly_heart.ui.i18n import (
    get_locale,
    language_name,
    t,
)
from puripuly_heart.ui.log_folder import open_log_folder
from puripuly_heart.ui.motion import ModalScrim, close_modal
from puripuly_heart.ui.mouse_back import MouseBackButton, windows_key_state
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.presets import PresetController
from puripuly_heart.ui.settings.contract import (
    SettingsChatGptIntents,
    SettingsGeneralIntents,
    SettingsOverlayIntents,
    SettingsPromptIntents,
    SettingsProviderIntents,
    SettingsSurfaceIntents,
)
from puripuly_heart.ui.settings_queue import SettingsQueue
from puripuly_heart.ui.shell.contract import AppShellSlots
from puripuly_heart.ui.shell.renderer import compose_app_shell
from puripuly_heart.ui.theme import (
    COLOR_ERROR,
    COLOR_ON_ACCENT,
    COLOR_PRIMARY,
    COLOR_SUCCESS,
    COLOR_WARNING,
    COLOR_WINDOW_BACKGROUND,
    WINDOWS_THEME_SUPPORTED,
    get_app_theme,
    text_style,
)
from puripuly_heart.ui.views.about import AboutView
from puripuly_heart.ui.views.agent_chat import AgentChatHooks, AgentChatView
from puripuly_heart.ui.views.dashboard import DashboardView
from puripuly_heart.ui.views.settings import SettingsView

logger = logging.getLogger(__name__)


def _ui_failure(operation: str, error: Exception) -> ErrorDiagnostics:
    diagnostics = exception_diagnostics(
        error, component="ui_application", operation=operation, code="ui_boundary_failed"
    )
    emit_failure(logger, diagnostics, severity="warning", disposition="degraded", stage=operation)
    return diagnostics


DEFAULT_WINDOW_WIDTH = FOUNDATION_DESIGN_TOKENS.window.width
DEFAULT_WINDOW_HEIGHT = FOUNDATION_DESIGN_TOKENS.window.height
APP_CONTENT_PADDING = FOUNDATION_DESIGN_TOKENS.spacing.page
HOME_CONTENT_PADDING = ft.Padding.only(
    left=APP_CONTENT_PADDING,
    top=APP_CONTENT_PADDING,
    right=APP_CONTENT_PADDING,
    bottom=APP_CONTENT_PADDING - DECK_PEEK_BAND,
)
FOUNDER_README_BASE_URL = "https://github.com/kapitalismho/PuriPuly-heart/blob/dev"
FOUNDER_README_PATH_BY_LOCALE = {
    "ko": "docs/readme/README.ko.md",
    "zh-CN": "docs/readme/README.zh-CN.md",
    "ja": "docs/readme/README.ja.md",
    "ru": "docs/readme/README.ru.md",
}
FOUNDER_README_API_KEYS_ANCHOR_BY_LOCALE = {
    "ko": "자신의-api-키-사용하기",
    "zh-CN": "使用您自己的-api-密钥",
    "ja": "自分のapiキーを使う",
    "ru": "свои-api-ключи",
}
FOUNDER_README_DEFAULT_API_KEYS_ANCHOR = "using-your-own-api-keys"
GITHUB_STAR_REPOSITORY_URL = "https://github.com/kapitalismho/PuriPuly-heart"
GITHUB_STAR_PROMPT_DELAY_S = 2.5
GITHUB_STAR_PROMPT_DURATION_MS = 8000
TAB_KEYS = ("home", "agent", "settings", "about")
AGENT_ERROR_SNACKBAR_DURATION_MS = 8000
AGENT_ERROR_SNACKBAR_REPEAT_S = 30.0


class _AgentDictationSource:
    """Feeds the app's own self-recognition text into Agent Chat dictation."""

    def __init__(self, app: "TranslatorApp") -> None:
        self._app = app
        self._on_final: Callable[[Transcript], None] | None = None

    def publish_final(self, transcript: Transcript) -> None:
        if self._on_final is not None:
            self._on_final(transcript)

    def observe(self, callback):  # noqa: ANN001, ANN201
        started = time.monotonic()
        admitted: set[str] = set()

        def turn(snapshot, source: str) -> None:  # noqa: ANN001
            if source not in {"Mic", None}:
                return
            identity = str(snapshot.utterance_id)
            if identity not in admitted and snapshot.created_at >= started:
                callback(identity, snapshot.source_text, bool(snapshot.source_closed))

        def final(transcript: Transcript) -> None:
            text = transcript.text
            if transcript.created_at is None or transcript.created_at < started:
                offset = next(
                    (
                        origin.text_start
                        for origin in transcript.recognition_origins
                        if origin.observed_at is not None and origin.observed_at >= started
                    ),
                    None,
                )
                if offset is None:
                    return
                text = gemini_publication_text(text[offset:]).strip()
            if text:
                identity = str(transcript.utterance_id)
                admitted.add(identity)
                callback(identity, text, True)

        remove_turn = self._app.conversation_history.observe_self_turns(turn)
        self._on_final = final

        def unsubscribe() -> None:
            self._on_final = None
            remove_turn()

        return unsubscribe

    def ensure_capture(self):  # noqa: ANN201
        dashboard = self._app.view_dashboard
        if getattr(dashboard, "is_stt_on", False):
            return lambda: None
        self._app._on_stt_toggle(True)

        def restore() -> None:
            self._app._on_stt_toggle(False)

        return restore


async def _prepare_and_show_main_window(page: ft.Page) -> ErrorDiagnostics | None:
    diagnostics = None
    try:
        page.update()

        await page.window.wait_until_ready_to_show()
        await page.window.center()
    except Exception as exc:
        diagnostics = _ui_failure("window_center", exc)
    finally:
        page.window.visible = True
        page.update()
    return diagnostics


def founder_readme_url_for_locale(locale: str | None) -> str:
    readme_path = FOUNDER_README_PATH_BY_LOCALE.get(locale or "", "README.md")
    anchor = FOUNDER_README_API_KEYS_ANCHOR_BY_LOCALE.get(
        locale or "", FOUNDER_README_DEFAULT_API_KEYS_ANCHOR
    )
    return f"{FOUNDER_README_BASE_URL}/{readme_path}#{anchor}"


def _write_discord_callback_preview_page(locale: str | None) -> str:
    html = render_discord_oauth_callback_completion_page(locale)
    with tempfile.NamedTemporaryFile(
        "wb",
        prefix="puripuly-discord-callback-",
        suffix=".html",
        delete=False,
    ) as handle:
        handle.write(html)
        path = Path(handle.name)
    return path.as_uri()


class TranslatorApp:
    def __init__(
        self,
        page: ft.Page,
        *,
        config_path,
        application_factory: UiApplicationFactoryPort,
        debug_ui_preview: bool = False,
        runtime_logging_sinks=None,
        vrchat_osc_presence=None,
    ):
        self.page = page
        self._theme_config_path = Path(config_path)
        self._theme_preference_pending: bool | None = None
        self._theme_preference_write: asyncio.Task[None] | None = None
        self.dictation_source = _AgentDictationSource(self)
        self._presentation_adapter = FletUiPresentationAdapter(self)
        application = application_factory(
            presentation=self._presentation_adapter,
            config_path=config_path,
            runtime_logging_sinks=runtime_logging_sinks,
            vrchat_osc_presence=vrchat_osc_presence,
        )
        if application is None:
            raise RuntimeError("Application factory did not compose an application boundary")
        self._ui_application = application
        self.application.bind_presentation_close(self.close_presentation)
        self._shutdown_lock: asyncio.Lock | None = None
        self._shutdown_complete = False
        self._shutting_down = False
        self._window_close_requested = False
        self.overlay_state = "off"
        self.overlay_failure_reason: str | None = None
        self.overlay_peer_contract = None
        self.debug_ui_preview = bool(debug_ui_preview)
        self.debug_preview_panel: DebugPreviewPanel | None = None
        self._openrouter_pkce_request_active = False
        self._discord_managed_auth_generation = 0
        self._discord_managed_auth_cancelled = False
        self._discord_managed_auth_task_handle = None
        self._qq_managed_auth_generation = 0
        self._qq_managed_auth_cancelled = False
        self._qq_managed_auth_task_handle = None
        self._github_star_prompt_launch_pending = True
        self._after_launch_task_handle = None
        self._telemetry_reporting: TelemetryReportingOwner | None = None
        self._launch_high_priority_feedback_shown = False
        self._launch_high_priority_feedback_reason: str | None = None
        self._launch_high_priority_snackbar = None
        self._github_star_prompt_shown_this_launch = False
        self._audio_test_dialog: AudioTestDialog | None = None
        self._foundation_preview_dialog: ft.AlertDialog | None = None
        self._foundation_adapter = FletFoundationAdapter(
            self.application,
            self._presentation_adapter,
        )
        self._foundation_runtime = FletFoundationRuntime(
            self.page,
            self._foundation_adapter,
        )
        self._application_lifecycle = self._compose_application_lifecycle()
        self._setup_page()
        self._build_layout()

        # Link Dashboard callbacks
        self.view_dashboard.bind_dashboard_intents(
            translation=DashboardTranslationIntents(
                submit_message=self._on_manual_submit,
                toggle_translation=self._on_translation_toggle,
                change_language=self._on_language_change,
                report_input_activity=self._on_message_input_activity,
            ),
            capture=DashboardCaptureIntents(
                toggle_self_capture=self._on_stt_toggle,
                toggle_peer_capture=self._on_peer_translation_toggle,
                toggle_overlay=self._on_overlay_toggle,
                retry_peer_process_capture=self._on_retry_peer_process_capture,
                run_gpu_notice_action=self.application.handle_gpu_notice_action,
                run_managed_gemma_notice_action=self.application.handle_managed_gemma_notice_action,
            ),
        )

        runtime_log_basic = self.application.log_basic
        calibration_begin = self.application.begin_overlay_calibration
        calibration_change = self.application.set_overlay_calibration_field
        calibration_apply = self.application.apply_overlay_calibration
        calibration_cancel = self.application.cancel_overlay_calibration
        self.view_settings.bind_settings_intents(
            surface=SettingsSurfaceIntents(
                settings_changed=self._on_settings_changed,
                show_snackbar=self._show_snackbar,
                runtime_log_basic=(runtime_log_basic if callable(runtime_log_basic) else None),
                open_api_keys_guide=self._open_api_keys_guide,
            ),
            provider=SettingsProviderIntents(
                providers_changed=self._on_providers_changed,
                request_openrouter_pkce=self._on_request_openrouter_pkce,
                verify_api_key=self._on_verify_api_key,
                provider_secret_change=self._on_provider_secret_change,
                secret_cleared=self._on_secret_cleared,
                local_llm_secret_changed=self._on_local_llm_secret_changed,
                custom_stt_secret_changed=self._on_custom_stt_secret_changed,
                gpu_discovery_requested=self._on_gpu_discovery_requested,
                open_model_assets=self._open_model_assets,
                settings_secrets=self.application.settings_secrets(),
                chatgpt=SettingsChatGptIntents(
                    account_snapshot=self.application.chatgpt_account_snapshot,
                    connect=self._on_chatgpt_connect_from_settings,
                    sign_out=self._on_chatgpt_sign_out,
                    open_usage=lambda: webbrowser.open(CHATGPT_USAGE_SETTINGS_URL),
                ),
            ),
            general=SettingsGeneralIntents(
                start_audio_test=self._on_start_audio_test,
                telemetry_enabled_change=self._on_telemetry_enabled_change,
                list_loopback_capture_options=(
                    lambda: self.application.list_loopback_capture_options()
                ),
                list_loopback_process_options=(
                    lambda: self.application.list_loopback_process_options()
                ),
                list_loopback_device_options=(
                    lambda: self.application.list_loopback_device_options()
                ),
                current_loopback_capture_option=(
                    lambda: self.application.current_loopback_capture_option_value()
                ),
                apply_loopback_capture_option=self._on_apply_loopback_capture_option,
                loopback_capture_summary=(lambda: self.application.loopback_capture_summary()),
                osc_effective_ports=self._effective_osc_ports,
                photo_status=self._photo_status,
                test_photo_coordinates=self._test_photo_coordinates,
                save_photo_key=self._save_photo_key,
            ),
            prompt=SettingsPromptIntents(
                prompt_apply_settings=self._on_prompt_apply_settings,
                pending_prompt_changed=self._on_pending_prompt_changed,
            ),
            overlay=SettingsOverlayIntents(
                desktop_overlay_lock_change=self._on_desktop_overlay_lock_change,
                desktop_overlay_size_change=self._on_desktop_overlay_size_change,
                desktop_overlay_recovery_action=self._on_desktop_overlay_recovery_action,
                desktop_overlay_position_reset=self._on_desktop_overlay_position_reset,
                open_agent=self._open_agent_tab,
                calibration_begin=(calibration_begin if callable(calibration_begin) else None),
                calibration_change=(calibration_change if callable(calibration_change) else None),
                calibration_apply=(calibration_apply if callable(calibration_apply) else None),
                calibration_cancel=(calibration_cancel if callable(calibration_cancel) else None),
            ),
        )
        self._bind_agent_navigation()
        self._bind_presets_and_voice()

        set_overlay_calibration = getattr(self.view_settings, "set_overlay_calibration", None)
        overlay_calibration = self.application.overlay_calibration
        if callable(set_overlay_calibration) and overlay_calibration is not None:
            set_overlay_calibration(overlay_calibration)

    def _bind_presets_and_voice(self) -> None:
        self.preset_controller = PresetController(self.application, self._run_page_task)
        self._preset_editor: PresetEditorModal | None = None
        self.preset_controller.listen(self.view_dashboard.set_preset_presentation)
        self.view_settings.bind_presets(self.preset_controller)
        self.preset_controller.attach()
        self.view_dashboard.on_preset_select = lambda slot: self.preset_controller.apply(
            slot, self.view_dashboard.preset_apply_finished
        )
        self.view_dashboard.on_preset_create = lambda slot: self._open_preset_editor(
            slot, from_dashboard=True
        )
        self.view_dashboard.on_preset_refuse = lambda message: self._show_snackbar(
            message, COLOR_ERROR
        )
        self.view_settings.on_open_preset_editor = self._open_preset_editor
        self.view_settings.on_detail_change = self._on_settings_detail_change
        self._voice_control_preview: VoiceControlPreview | None = None
        self.view_dashboard.on_open_direct_link = self._open_direct_link
        self._direct_link_preview: DirectLinkPreview | None = None
        self._unobserve_direct_link: Callable[[], None] | None = None
        self._use_peer_sharing(self.application.peer_sharing())
        self.view_settings.on_voice_status_requested = lambda: self._run_page_task(
            self._refresh_voice_input_status
        )
        self.application.observe_voice_input_events(self._on_voice_input_event)

    def _use_peer_sharing(self, sharing: PeerSharingActions | None) -> None:
        if self._unobserve_direct_link is not None:
            self._unobserve_direct_link()
            self._unobserve_direct_link = None
        self.view_settings.use_peer_sharing(sharing)
        if sharing is not None:
            self._unobserve_direct_link = sharing.observe(self._show_direct_link)
            self._show_direct_link(sharing.presentation())

    def _show_direct_link(self, presentation: PeerSharingPresentation) -> None:
        self.view_dashboard.set_direct_link(presentation.receive_route == "direct")

    def _on_voice_input_event(self, event: dict) -> None:
        receipt = heard = None
        if event.get("kind") == "execution" and event.get("terminal"):
            receipt = self.application.latest_voice_receipt()
        session = event.get("session")
        if isinstance(session, str):
            heard = self.application.voice_transcript(
                session, int(event.get("epoch") or 0), int(event.get("turn") or 0)
            )
        self.view_settings.show_voice_input_event(event, receipt=receipt, heard=heard)
        if self.view_settings.detail_category == "voice":
            self._run_page_task(self._refresh_voice_input_status)

    async def _refresh_voice_input_status(self) -> None:
        try:
            status = await self.application.control().query("voice_input.status", {})
        except Exception as error:
            self._retain_ui_failure("voice_input_status", error)
            status = None
        self.view_settings.set_voice_input_status(status)

    def _open_preset_editor(self, slot: int, *, from_dashboard: bool = False) -> None:
        entry = self.preset_controller.slot(slot)
        if entry is None or (self._preset_editor is not None and self._preset_editor.is_open):
            return
        base_slot = None if entry.state == "empty" else slot
        try:
            values = self.preset_controller.editor_values(base_slot)
        except Exception as error:
            self._retain_ui_failure("preset_editor_values", error)
            return
        stt_options, translation_options = self.view_settings.preset_editor_options()

        def closed(_saved: bool) -> None:
            if from_dashboard:
                self.view_dashboard.set_preset_editor_open(False)

        self._preset_editor = PresetEditorModal(
            self.page,
            stt_options=stt_options,
            translation_options=translation_options,
            on_save=lambda target, edited: self.preset_controller.save_values(
                target, edited, base_slot=base_slot
            ),
            on_rename=self.preset_controller.rename,
            secondary_source_codes=lambda edited: (
                self.preset_controller.editor_secondary_source_codes(edited, base_slot=base_slot)
            ),
            on_closed=closed,
            show_snackbar=self._show_snackbar,
            recent_languages=self.view_dashboard.recent_language_codes(),
            run_task=self._run_page_task,
        )
        if from_dashboard:
            self.view_dashboard.set_preset_editor_open(True)
        self._preset_editor.open(
            slot,
            values,
            alias=entry.alias,
            is_empty=entry.state == "empty",
        )

    def _on_settings_detail_change(self, key: str | None) -> None:
        if self._tab_key(getattr(self, "_current_tab", 0)) == "settings":
            self._set_settings_back(key is not None)

    def _set_settings_back(self, active: bool) -> None:
        self.bottom_nav.set_settings_back(active)
        self._sync_mouse_back()

    def _sync_mouse_back(self) -> None:
        mouse_back = getattr(self, "_mouse_back", None)
        if mouse_back is not None:
            mouse_back.set_active(
                self._window_focused
                and self.bottom_nav.settings_back
                and not self._window_close_requested
            )

    def _on_settings_back(self) -> None:
        self.view_settings.return_to_hub()

    @property
    def application(self) -> UiApplicationPort:
        return self._ui_application

    @property
    def boundary_diagnostics(self) -> tuple[ErrorDiagnostics, ...]:
        return tuple(getattr(self, "_boundary_failures", {}).values())

    def _retain_ui_failure(self, operation: str, error: Exception) -> None:
        self._retain_ui_diagnostics(operation, _ui_failure(operation, error))

    def _retain_ui_diagnostics(self, operation: str, diagnostics: ErrorDiagnostics | None) -> None:
        if diagnostics is not None:
            if not hasattr(self, "_boundary_failures"):
                self._boundary_failures: dict[str, ErrorDiagnostics] = {}
            self._boundary_failures[operation] = diagnostics

    async def _photo_status(self) -> PhotoStatusSnapshot:
        return await self.application.photo_status()

    def _save_photo_key(self, key: str, value: str) -> None:
        async def save() -> bool:
            saved = await self.application.persist_provider_secret_change(key, value)
            if saved:
                self.view_settings.refresh_photo_status()
            return saved

        self._queue_settings_mutation_task(save)

    async def _test_photo_coordinates(self) -> str:
        ready = asyncio.Event()

        async def after_changes() -> None:
            ready.set()

        self._queue_settings_mutation_task(after_changes)
        await ready.wait()
        if self._ensure_settings_queue().has_pending:
            raise ValueError("photo settings not saved")
        return await self.application.test_photo_coordinates()

    def _effective_osc_ports(self) -> tuple[int | None, int | None]:
        try:
            value = self.application.effective_osc_ports()
        except Exception:
            return (None, None)
        if not isinstance(value, tuple) or len(value) != 2:
            return (None, None)
        return (
            value[0] if isinstance(value[0], int) and value[0] > 0 else None,
            value[1] if isinstance(value[1], int) and value[1] > 0 else None,
        )

    def _run_page_task(self, coroutine, *args):
        if getattr(self, "_shutting_down", False):
            close = getattr(coroutine, "close", None)
            if callable(close):
                close()
            return None
        runtime = self._ensure_foundation_runtime()
        if not runtime.snapshot.lifecycle_bound:
            runtime.bind_application_lifecycle(self._get_application_lifecycle())
        return runtime.run_page_task(coroutine, *args)

    def _ensure_foundation_runtime(self) -> FletFoundationRuntime:
        runtime = getattr(self, "_foundation_runtime", None)
        if runtime is not None:
            return runtime
        presentation = getattr(self, "_presentation_adapter", None)
        if presentation is None:
            presentation = FletUiPresentationAdapter(self)
            self._presentation_adapter = presentation
        adapter = FletFoundationAdapter(self.application, presentation)
        runtime = FletFoundationRuntime(self.page, adapter)
        self._foundation_adapter = adapter
        self._foundation_runtime = runtime
        return runtime

    async def shutdown(self) -> None:
        lifecycle = self._get_application_lifecycle()
        try:
            await lifecycle.shutdown()
        finally:
            self._shutdown_complete = lifecycle.is_terminal

    def _compose_application_lifecycle(self) -> ApplicationShutdownCoordinator:
        foundation_runtime = self._ensure_foundation_runtime()
        return TranslatorApp.compose_application_lifecycle(
            self,
            foundation_runtime,
            self._application_shutdown_callbacks(),
        )

    def _get_application_lifecycle(self) -> ApplicationShutdownCoordinator:
        lifecycle = getattr(self, "_application_lifecycle", None)
        if lifecycle is None:
            lifecycle = self._compose_application_lifecycle()
            self._application_lifecycle = lifecycle
        return lifecycle

    @staticmethod
    def compose_application_lifecycle(
        application: Any,
        foundation_runtime: Any,
        callbacks: tuple[ApplicationShutdownCallback, ...],
    ) -> ApplicationShutdownCoordinator:
        application.application.register_application_shutdown_callbacks(callbacks)
        lifecycle = application.application.application_lifecycle()
        foundation_runtime.bind_application_lifecycle(lifecycle)
        return lifecycle

    def _application_shutdown_callbacks(self) -> tuple[ApplicationShutdownCallback, ...]:
        foundation_runtime = self._ensure_foundation_runtime()
        return (
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="TranslatorApp",
                callback_name="freeze_ui_ingress",
                callback=self._freeze_ui_ingress,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="TranslatorApp",
                callback_name="settle_window_theme_write",
                callback=self._settle_window_theme_write,
                timeout_seconds=None,
            ),
            *foundation_runtime.application_shutdown_callbacks(),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="TranslatorApp",
                callback_name="close_after_launch_tasks",
                callback=self._close_after_launch_ui_tasks,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="TranslatorApp",
                callback_name="close_managed_auth_tasks",
                callback=self._close_managed_auth_ui_tasks,
            ),
        )

    def _freeze_ui_ingress(self) -> None:
        self._shutting_down = True
        self._settings_mutation_queue = []
        self._unbind_agent_navigation()
        settings_queue = getattr(self, "_settings_queue", None)
        if settings_queue is not None:
            settings_queue.stop()

    async def _on_page_lifecycle_end(self, _event=None) -> None:
        await self.shutdown()

    async def close_presentation(self) -> None:
        self._unbind_agent_navigation()
        self._window_close_requested = True
        try:
            await self._settle_window_theme_write()
        finally:
            result = self.page.window.destroy()
            if inspect.isawaitable(result):
                await result

    def _on_window_event(self, event) -> None:
        event_type = getattr(event, "type", getattr(event, "data", None))
        focus = {ft.WindowEventType.FOCUS, ft.WindowEventType.FOCUS.value}
        if event_type in focus or event_type in {
            ft.WindowEventType.BLUR,
            ft.WindowEventType.BLUR.value,
        }:
            self._window_focused = event_type in focus
            self._sync_mouse_back()
            return
        if event_type not in {ft.WindowEventType.CLOSE, ft.WindowEventType.CLOSE.value}:
            return
        self._request_window_close()

    def _request_window_close(self) -> None:
        if self._window_close_requested:
            return
        self._window_close_requested = True
        self._sync_mouse_back()
        self._unbind_agent_navigation()
        try:
            self.page.window.visible = False
            self.page.update()
        except Exception as exc:
            self._retain_ui_failure("window_hide", exc)
        self._ensure_foundation_runtime().run_application_shutdown_task(
            self._close_after_window_request
        )

    async def _close_after_window_request(self) -> None:
        try:
            try:
                await self.shutdown()
            except asyncio.CancelledError:
                await self.shutdown()
                raise
        finally:
            await self.close_presentation()

    def _setup_page(self):
        self.page.title = t("app.title")
        register_ui_fonts(self.page)
        self._configure_page_themes()
        if WINDOWS_THEME_SUPPORTED:
            self.page.theme_animation_style = ft.AnimationStyle(
                duration=220, curve=ft.AnimationCurve.EASE_OUT
            )
        self._set_window_theme(WINDOWS_THEME_SUPPORTED and load_dark_mode(self._theme_config_path))
        self.page.bgcolor = ft.Colors.TRANSPARENT
        self.page.padding = 0
        self.page.window.bgcolor = ft.Colors.TRANSPARENT
        self.page.window.frameless = FOUNDATION_DESIGN_TOKENS.window.frameless
        self.page.window.resizable = FOUNDATION_DESIGN_TOKENS.window.resizable
        self.page.window.maximizable = FOUNDATION_DESIGN_TOKENS.window.maximizable
        self.page.window.width = DEFAULT_WINDOW_WIDTH
        self.page.window.height = DEFAULT_WINDOW_HEIGHT
        self.page.window.min_width = DEFAULT_WINDOW_WIDTH
        self.page.window.max_width = DEFAULT_WINDOW_WIDTH
        self.page.window.min_height = DEFAULT_WINDOW_HEIGHT
        self.page.window.max_height = DEFAULT_WINDOW_HEIGHT
        self.page.window.prevent_close = True
        self.page.window.on_event = self._on_window_event
        self.page.window.icon = str(
            DEFAULT_FOUNDATION_RESOURCES.require_file(FOUNDATION_DESIGN_TOKENS.icon_asset)
        )
        self.page.on_keyboard_event = self._on_keyboard_event

    def _configure_page_themes(self) -> None:
        face = typeface_for_language(get_locale())
        self.page.theme = get_app_theme(face=face)
        if WINDOWS_THEME_SUPPORTED:
            self.page.dark_theme = get_app_theme(face=face, dark=True)

    def _set_window_theme(self, dark: bool) -> None:
        self.page.theme_mode = ft.ThemeMode.DARK if dark else ft.ThemeMode.LIGHT

    def _on_window_theme_toggle(self) -> None:
        if self._window_close_requested or self._shutting_down:
            return
        dark = self.page.theme_mode != ft.ThemeMode.DARK
        self._set_window_theme(dark)
        self.title_bar.apply_theme(self.page.theme_mode, animate=True)
        self.page.update()

        was_pending = self._theme_preference_pending is not None
        self._theme_preference_pending = dark
        write = self._theme_preference_write
        if not was_pending and (write is None or write.done()):
            self._run_page_task(self._settle_window_theme_write)

    async def _save_pending_window_themes(self) -> None:
        while (dark := self._theme_preference_pending) is not None:
            self._theme_preference_pending = None
            await self._save_window_theme(dark)

    async def _save_window_theme(self, dark: bool) -> None:
        try:
            await asyncio.to_thread(save_dark_mode, self._theme_config_path, dark)
        except OSError as error:
            self._retain_ui_failure("save_window_theme", error)
            if not (self._window_close_requested or self._shutting_down):
                self._show_snackbar(t("theme.save_failed"), COLOR_ERROR)

    async def _settle_window_theme_write(self) -> None:
        write = getattr(self, "_theme_preference_write", None)
        if write is None or write.done():
            if getattr(self, "_theme_preference_pending", None) is None:
                return
            write = asyncio.create_task(
                self._save_pending_window_themes(), name="window-theme-write"
            )
            self._theme_preference_write = write
        await wait_for_owned_future(write)

    def _build_layout(self):
        self.view_dashboard = DashboardView()
        self.view_settings = SettingsView(
            http_extension_registry=self.application.http_extension_registry()
        )
        self.view_settings.bind_recent_language_queue(self.view_dashboard)
        self.conversation_history = ConversationHistory()
        agent_chat = self.application.agent_chat()
        if agent_chat is None:
            raise RuntimeError("Agent Chat is not composed")
        self._agent_navigation_owner = agent_chat
        self.view_agent = AgentChatView(
            agent_chat,
            AgentChatHooks(
                open_folder=open_log_folder,
                show_snackbar=self._show_snackbar,
                conversation_history=self.conversation_history,
                dictation=self.dictation_source,
            ),
        )
        self.view_about = AboutView()
        self.view_settings.set_overlay_runtime_state(self.overlay_state)

        # Custom title bar
        self.title_bar = TitleBar(
            self.page,
            on_close=self._request_window_close,
            on_toggle_theme=self._on_window_theme_toggle if WINDOWS_THEME_SUPPORTED else None,
        )

        # Bottom navigation: Home, Agent Chat, Settings, About
        self.bottom_nav = BottomNavBar(
            on_change=self._on_nav_change, on_settings_back=self._on_settings_back
        )
        self._window_focused = True
        self._mouse_back = MouseBackButton(
            self._on_escape_key, run_task=self._run_page_task, key_state=windows_key_state()
        )

        self.debug_preview_panel = (
            self._build_debug_preview_panel() if self.debug_ui_preview else None
        )
        shell = compose_app_shell(
            AppShellSlots(
                title_bar=self.title_bar,
                content=self.view_dashboard,
                bottom_nav=self.bottom_nav,
                content_padding=HOME_CONTENT_PADDING,
                debug_panel=self.debug_preview_panel,
            )
        )
        self.content_area = shell.content_area
        self.layout = shell.layout
        ModalScrim(shell.scrim).attach(self.page)
        self.page.add(shell.root)

    def _open_model_assets(self, model_id: str | None = None) -> None:
        if getattr(self, "_model_assets_dialog", None) is None:
            self._model_assets_dialog = ModelAssetsDialog(
                self.page, self.application, self._run_page_task
            )
        self._model_assets_dialog.open(model_id)

    def _build_debug_preview_panel(self) -> DebugPreviewPanel:
        return DebugPreviewPanel(
            on_display_turn_cycle=self._cycle_debug_preview_display_turn,
            on_peer_translation_eula=self._preview_peer_translation_eula,
            on_direct_link_talk=lambda: self._preview_direct_link().play(),
            on_direct_link_states=lambda: self._preview_direct_link().cycle(),
            on_direct_link_notice=self._preview_direct_link_notice,
            on_voice_control_states=self._preview_voice_control_states,
            on_voice_control_notice=self._preview_voice_control_notice,
            on_voice_control_intro=self._preview_voice_control_intro,
            on_discord_auth=self._preview_discord_auth,
            on_qq_auth=self._preview_qq_auth,
            on_qq_auth_recoverable_error=self._preview_qq_auth_recoverable_error,
            on_qq_auth_translation_gated=self._preview_qq_auth_translation_gated,
            on_discord_callback_page=self._preview_discord_callback_page,
            on_founder_letter=self._preview_founder_letter,
            on_github_star_snackbar=self._preview_github_star_snackbar,
            on_foundation_primitives=self._preview_foundation_primitives,
            on_agent_report_cycle=lambda: self._cycle_debug_agent_card("report"),
            on_agent_change_cycle=lambda: self._cycle_debug_agent_card("change"),
            on_agent_key_cycle=lambda: self._cycle_debug_agent_card("key"),
            on_agent_account_cycle=lambda: self._cycle_debug_agent_card("account"),
            on_http_extension_form=self._preview_http_extension_form,
            on_brake_notice=self._preview_brake_notice,
            on_revoked_notice=self._preview_revoked_notice,
            on_pkce_failure=self._preview_pkce_failure,
            on_pkce_button_cycle=self._preview_pkce_button_cycle,
            on_capture_fault_cycle=self._preview_capture_fault_cycle,
            on_stt_fault_cycle=self._preview_stt_fault_cycle,
            on_audio_fault_clear=self._preview_audio_fault_clear,
            on_gpu_state_cycle=self._cycle_debug_preview_gpu_state,
            on_stt_loading_button_cycle=self._cycle_debug_preview_stt_loading_button,
            on_photo_limited_toggle=self._preview_photo_limited_toggle,
        )

    def _cycle_debug_agent_card(self, family: PreviewFamily) -> None:
        live = self._agent_navigation_owner
        preview = getattr(self, "_agent_chat_preview", None)
        if preview is None:
            preview = AgentChatPreview(live, on_finish=lambda: self.view_agent.use_owner(live))
            self._agent_chat_preview = preview
        self.view_agent.use_owner(preview)
        preview.cycle(family)
        self._open_agent_tab()

    def _cycle_debug_preview_display_turn(self) -> None:
        dashboard = getattr(self, "view_dashboard", None)
        if dashboard is None:
            return
        steps = (
            ("source", "ko", "오늘 같이 뭐 하고 놀까?"),
            ("translation", "en", "What should we do together today?"),
            (
                "source",
                "ko",
                "아까 말한 그 월드 이름이 뭐였지? 다시 가보고 싶은데 검색해도 안 나오더라.",
            ),
            (
                "translation",
                "en",
                "What was the name of that world you mentioned earlier? "
                "I want to visit again but searching turns up nothing.",
            ),
        )
        index = int(getattr(self, "_debug_preview_display_turn_index", -1)) + 1
        index %= len(steps)
        self._debug_preview_display_turn_index = index
        kind, language_code, text = steps[index]
        if kind == "source":
            dashboard.set_display_text(text, language_code=language_code)
            return
        dashboard.set_display_translation_text(text, language_code=language_code)

    def _mark_launch_high_priority_feedback_shown(
        self,
        reason: str,
        snackbar: object | None = None,
    ) -> None:
        if not getattr(self, "_github_star_prompt_launch_pending", True):
            return
        self._launch_high_priority_feedback_shown = True
        self._launch_high_priority_feedback_reason = reason
        if snackbar is not None:
            self._launch_high_priority_snackbar = snackbar

    def _launch_feedback_conflicts_with_github_star_prompt(self) -> bool:
        if getattr(self, "_launch_high_priority_feedback_shown", False):
            return True
        snackbar = getattr(self, "_launch_high_priority_snackbar", None)
        return bool(getattr(snackbar, "open", False))

    async def maybe_show_github_star_prompt_after_launch(
        self,
        *,
        delay_s: float = GITHUB_STAR_PROMPT_DELAY_S,
    ) -> bool:
        try:
            task = self.application.start_github_star_prompt(
                lambda generation: self._run_github_star_prompt_after_launch(
                    delay_s=delay_s,
                    generation=generation,
                )
            )
        except RuntimeError:
            return False
        return await task

    async def _run_github_star_prompt_after_launch(
        self,
        *,
        delay_s: float,
        generation: int,
    ) -> bool:
        try:
            launch_gate_satisfied = (
                await self.application.persist_github_star_prompt_eligible_launch()
            )
            if self._launch_feedback_conflicts_with_github_star_prompt():
                return False
            if not launch_gate_satisfied:
                return False
            if not self.application.should_show_github_star_prompt():
                return False
            if not self._is_current_github_star_prompt_generation(generation):
                return False

            await asyncio.sleep(delay_s)

            if not self._is_current_github_star_prompt_generation(generation):
                return False
            if self._launch_feedback_conflicts_with_github_star_prompt():
                return False
            if not self.application.should_show_github_star_prompt():
                return False
            return await self._open_github_star_prompt_snackbar(
                should_open=lambda: not self._launch_feedback_conflicts_with_github_star_prompt()
            )
        finally:
            self._github_star_prompt_launch_pending = False

    def _is_current_github_star_prompt_generation(self, generation: int) -> bool:
        return self.application.is_current_github_star_prompt_generation(generation)

    async def close_github_star_prompt_runtime(self) -> None:
        await self.application.close_github_star_prompt_runtime()
        self._github_star_prompt_launch_pending = False

    def schedule_after_launch_tasks(self) -> None:
        handle = getattr(self, "_after_launch_task_handle", None)
        if handle is not None and not handle.done():
            return
        self._schedule_app_active_day_report()
        self._after_launch_task_handle = self._run_page_task(self._run_after_launch_tasks)

    async def _run_after_launch_tasks(self) -> None:
        await asyncio.gather(
            self._run_launch_notification_flow(),
            self._run_after_launch_runtime_preparation(),
        )

    async def _run_launch_notification_flow(self) -> None:
        exhausted, _ = await asyncio.gather(
            self._refresh_openrouter_usage_after_launch(),
            self._check_for_update_after_launch(),
        )
        if exhausted:
            self._mark_launch_high_priority_feedback_shown("usage_exhaustion")

        try:
            await self.maybe_show_github_star_prompt_after_launch()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._retain_ui_failure("star_prompt", exc)

    async def _refresh_openrouter_usage_after_launch(self) -> bool:
        try:
            return await self.application.refresh_openrouter_usage_after_launch()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._retain_ui_failure("usage_refresh", exc)
            return False

    async def _check_for_update_after_launch(self) -> None:
        load_update_info = self.application.check_for_update
        try:
            diagnostics = await _check_and_notify_update(
                self.page,
                load_update_info=load_update_info,
                on_launch_snackbar_shown=lambda snackbar: (
                    self._mark_launch_high_priority_feedback_shown("update", snackbar)
                ),
            )
            self._retain_ui_diagnostics("update_check", diagnostics)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._retain_ui_failure("update_check", exc)

    async def _run_after_launch_runtime_preparation(self) -> None:
        try:
            await self.application.prepare_runtime_after_launch()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._retain_ui_failure("runtime_preparation", exc)

    async def _close_ui_task_handle(self, attribute_name: str) -> None:
        handle = getattr(self, attribute_name, None)
        if handle is None:
            return
        if not handle.done():
            handle.cancel()
        try:
            if isinstance(handle, asyncio.Future):
                results = await asyncio.gather(handle, return_exceptions=True)
                for result in results:
                    if isinstance(result, Exception):
                        self._retain_ui_failure("ui_task_cleanup", result)
            elif inspect.isawaitable(handle):
                await handle
            else:
                await asyncio.wrap_future(handle)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._retain_ui_failure("ui_task_cleanup", exc)
        finally:
            if getattr(self, attribute_name, None) is handle:
                setattr(self, attribute_name, None)

    async def _close_after_launch_ui_tasks(self) -> None:
        await self._close_ui_task_handle("_after_launch_task_handle")
        owner = getattr(self, "_telemetry_reporting", None)
        if owner is not None:
            await owner.cancel_retry()
        self._github_star_prompt_launch_pending = False

    async def close_after_launch_tasks(self) -> None:
        await self._close_after_launch_ui_tasks()
        await self.close_github_star_prompt_runtime()

    async def _open_github_star_prompt_snackbar(self, *, should_open=None) -> bool:  # noqa: ANN001
        if getattr(self, "_github_star_prompt_shown_this_launch", False):
            return False
        if not await self.application.persist_github_star_prompt_opened(should_open=should_open):
            return False

        snackbar = None

        def _open_repository(_event) -> None:  # noqa: ANN001
            async def _persist_click() -> None:
                await self.application.persist_github_star_prompt_clicked()

            self._queue_settings_mutation_task(_persist_click)
            webbrowser.open(GITHUB_STAR_REPOSITORY_URL)
            if snackbar is not None:
                self._close_github_star_prompt_snackbar(snackbar)

        snackbar = self._build_github_star_prompt_snackbar(_open_repository)
        self._github_star_prompt_shown_this_launch = True
        self.page.show_dialog(snackbar)
        return True

    def _build_github_star_prompt_snackbar(self, on_click) -> ft.SnackBar:  # noqa: ANN001
        return ft.SnackBar(
            content=ft.Row(
                controls=[
                    ft.Text(
                        t("github_star.snackbar.message"),
                        size=18,
                        color=COLOR_ON_ACCENT,
                        font_family=font_for_language(get_locale()),
                        expand=True,
                    ),
                    ft.TextButton(
                        content=t("github_star.snackbar.action"),
                        on_click=on_click,
                        style=ft.ButtonStyle(
                            color=COLOR_ON_ACCENT,
                            text_style=text_style(size=18),
                            overlay_color=COLOR_PRIMARY,
                        ),
                    ),
                ],
                alignment=ft.MainAxisAlignment.START,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=12,
            ),
            bgcolor=COLOR_SUCCESS,
            duration=GITHUB_STAR_PROMPT_DURATION_MS,
            behavior=ft.SnackBarBehavior.FLOATING,
            elevation=0,
            margin=ft.Margin.only(bottom=90),
            padding=20,
        )

    def _close_github_star_prompt_snackbar(self, snackbar: ft.SnackBar) -> None:
        _ = snackbar
        with contextlib.suppress(Exception):
            self.page.pop_dialog()

    def _preview_github_star_snackbar(self) -> None:
        snackbar = None

        def _open_repository(_event) -> None:  # noqa: ANN001
            webbrowser.open(GITHUB_STAR_REPOSITORY_URL)
            if snackbar is not None:
                self._close_github_star_prompt_snackbar(snackbar)

        snackbar = self._build_github_star_prompt_snackbar(_open_repository)
        self.page.show_dialog(snackbar)

    def _preview_brake_notice(self) -> None:
        self.view_dashboard.set_display_text(t("managed_release.brake"), is_error=True)

    def _preview_revoked_notice(self) -> None:
        self.view_dashboard.set_display_text(t("managed_release.revoked_contact"), is_error=True)

    def _debug_preview_noop(self) -> None:
        return None

    def _preview_founder_letter(self) -> None:
        dialog = FounderLetterDialog(self.page, on_readme=self._on_founder_letter_readme)
        self._founder_letter_dialog = dialog
        dialog.open()

    def _preview_pkce_failure(self) -> None:
        self.view_dashboard.set_display_text(t("openrouter.pkce.failed"), is_error=True)

    def _preview_pkce_button_cycle(self) -> None:
        preview = getattr(self.view_settings, "preview_openrouter_pkce_button_state", None)
        if not callable(preview):
            return
        index = int(getattr(self, "_debug_preview_pkce_button_index", -1)) + 1
        index %= 2
        self._debug_preview_pkce_button_index = index
        preview(index == 1)

    def _preview_discord_auth(self) -> None:
        self.show_discord_managed_auth_dialog(preview=True)

    def _open_qq_auth_preview_dialog(self) -> QqManagedAuthDialog:
        dialog = QqManagedAuthDialog(
            self.page,
            on_continue=self._close_qq_managed_auth_dialog,
            on_close=self._close_qq_managed_auth_dialog,
            on_cancel=self._close_qq_managed_auth_dialog,
        )
        self._qq_managed_auth_dialog = dialog
        dialog.open()
        return dialog

    def _preview_qq_auth(self) -> None:
        self._open_qq_auth_preview_dialog()

    def _preview_qq_auth_recoverable_error(self) -> None:
        dialog = self._open_qq_auth_preview_dialog()
        dialog.set_error("qq_auth.error.credential_mismatch")

    def _preview_qq_auth_translation_gated(self) -> None:
        dialog = self._open_qq_auth_preview_dialog()
        dialog.set_error("qq_auth.error.key_unavailable")

    def _preview_discord_callback_page(self) -> None:
        webbrowser.open(_write_discord_callback_preview_page(get_locale()))

    def _preview_peer_translation_eula(self) -> None:
        self._show_peer_translation_eula(self._debug_preview_noop)

    def _preview_direct_link(self) -> DirectLinkPreview:
        if self._direct_link_preview is None:
            self._direct_link_preview = DirectLinkPreview(
                run_task=self._run_page_task, on_finish=self._finish_direct_link_preview
            )
            self._use_peer_sharing(self._direct_link_preview)
        self._open_direct_link()
        return self._direct_link_preview

    def _finish_direct_link_preview(self) -> None:
        self._direct_link_preview = None
        self._use_peer_sharing(self.application.peer_sharing())

    def _preview_direct_link_notice(self) -> None:
        DirectLinkNotice(self.page, on_accept=self._debug_preview_noop).open()

    def _preview_voice_control_states(self) -> None:
        self._open_voice_control()
        if self._voice_control_preview is None:
            self._voice_control_preview = VoiceControlPreview(
                self.view_settings, on_finish=self._finish_voice_control_preview
            )
        self._voice_control_preview.advance()

    def _finish_voice_control_preview(self) -> None:
        self._voice_control_preview = None

    def _preview_voice_control_notice(self) -> None:
        notice = VoiceControlNotice(self.page, on_accept=lambda: notice.close())
        notice.open()

    def _preview_voice_control_intro(self) -> None:
        self._open_voice_control()
        self.view_settings.preview_voice_intro()

    def _preview_capture_fault_cycle(self) -> None:
        profile = self.application.cycle_debug_capture_fault_profile()
        self._show_snackbar(
            t("debug_preview.capture_fault_snackbar", profile=profile), COLOR_WARNING
        )

    def _preview_stt_fault_cycle(self) -> None:
        profile = self.application.cycle_debug_stt_fault_profile()
        self._show_snackbar(t("debug_preview.stt_fault_snackbar", profile=profile), COLOR_WARNING)

    def _preview_photo_limited_toggle(self) -> None:
        enabled = self.application.toggle_debug_photo_limited()
        self._show_snackbar(
            t("debug_preview.photo_limited_on" if enabled else "debug_preview.photo_limited_off"),
            COLOR_WARNING if enabled else COLOR_SUCCESS,
        )

    def _preview_audio_fault_clear(self) -> None:
        self.application.clear_debug_audio_fault_profiles()
        self._show_snackbar(t("debug_preview.audio_fault_clear"), COLOR_SUCCESS)

    def _preview_foundation_primitives(self) -> None:
        if not self._foundation_adapter.debug_preview_enabled:
            return
        dialog = ft.AlertDialog(
            modal=False,
            content=FoundationPreviewSurface(get_locale()),
            bgcolor=COLOR_WINDOW_BACKGROUND,
        )
        self._foundation_preview_dialog = dialog
        self.page.show_dialog(dialog)

    def _preview_http_extension_form(self) -> None:
        registry_service = self.application.http_extension_registry()
        if registry_service is None:
            return
        directory = registry_service.directory
        directory.mkdir(parents=True, exist_ok=True)
        demo_path = directory / "debug_demo.json"
        if not demo_path.exists():
            demo_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "debug_demo",
                        "name": "Debug Demo Translator",
                        "description": "Debug preview: HTTP extension credential form",
                        "url": "https://example.com/translate",
                        "request": {
                            "body": {
                                "type": "json",
                                "value": {
                                    "q": "{{text}}",
                                    "api_key": "{{secret:api_key}}",
                                },
                            }
                        },
                        "response": {"type": "text"},
                        "secrets": [{"id": "api_key", "label": "API Key"}],
                    }
                ),
                encoding="utf-8",
            )
        registry_service.reload()
        view = self.view_settings
        set_registry = getattr(view, "set_http_extension_registry", None)
        if callable(set_registry):
            set_registry(registry_service)
        select_llm = getattr(view, "_on_llm_selected", None)
        if callable(select_llm):
            select_llm("custom_http")
        select_extension = getattr(view, "_on_http_extension_selected", None)
        if callable(select_extension):
            select_extension("debug_demo")
        if self._tab_key(self._current_tab) != "settings":
            self._open_settings_tab()

    def _show_peer_translation_eula(self, on_accept) -> None:
        dialog = PeerTranslationEulaDialog(
            self.page,
            on_accept=on_accept,
            on_cancel=self._debug_preview_noop,
        )
        self._peer_translation_eula_dialog = dialog
        dialog.open()

    def _on_telemetry_enabled_change(self, enabled: bool) -> None:
        if isinstance(enabled, bool):
            self._queue_settings_apply(TelemetrySettingsIntent(enabled))

    def _open_api_keys_guide(self) -> None:
        webbrowser.open(founder_readme_url_for_locale(get_locale()))

    def _accept_peer_translation_eula_and_enable(self) -> None:
        async def _task():
            await self.application.accept_peer_translation_eula_and_enable()

        self._run_page_task(_task)

    def _close_open_dialog_for_navigation(self) -> None:
        audio_test_dialog = getattr(self, "_audio_test_dialog", None)
        if audio_test_dialog is not None and getattr(
            audio_test_dialog,
            "is_open",
            False,
        ):
            audio_test_dialog.close(notify=True)
            return

        top = self._top_open_dialog()
        preset_editor = getattr(self, "_preset_editor", None)
        if preset_editor is not None and top is preset_editor.dialog:
            preset_editor.close()
            return

        try:
            close_modal(self.page, top)
        except Exception:
            logger.exception("Failed to close dialog during navigation")

    def _top_open_dialog(self) -> object | None:
        dialogs = getattr(getattr(self.page, "_dialogs", None), "controls", ())
        return next(
            (dialog for dialog in reversed(dialogs) if getattr(dialog, "open", False)), None
        )

    def _queue_settings_mutation_task(self, task_factory) -> None:
        queue = getattr(self, "_settings_mutation_queue", None)
        if queue is None:
            queue = []
            self._settings_mutation_queue = queue
        queue.append(task_factory)
        if getattr(self, "_settings_mutation_worker_active", False):
            return
        self._settings_mutation_worker_active = True

        async def _worker():
            try:
                while self._settings_mutation_queue:
                    next_task = self._settings_mutation_queue.pop(0)
                    operation_id = uuid4().hex
                    try:
                        with diagnostic_operation(
                            self.application.diagnostic_instance_id, operation_id, operation_id
                        ):
                            result = await next_task()
                        if result is False:
                            self._show_snackbar(
                                t("settings.mutation.operation_failed"), COLOR_WARNING
                            )
                    except Exception as exc:
                        emit_failure(
                            logger,
                            ErrorDiagnostics(
                                component="gui_settings_queue",
                                operation="queued_mutation",
                                code="settings_background_task_failed",
                                category="transaction",
                                visibility="basic",
                                content_policy="metadata_only",
                                status_code=None,
                                retry_after_ms=None,
                                fields={"phase": "queued_mutation", **safe_exception_fields(exc)},
                                operation_id=operation_id,
                                request_id=operation_id,
                            ),
                            stage="queued_mutation",
                        )
                        try:
                            self._show_snackbar(
                                t("settings.mutation.operation_failed"), COLOR_WARNING
                            )
                        except Exception:
                            pass
            finally:
                self._settings_mutation_worker_active = False

        self._run_page_task(_worker)

    def _ensure_settings_queue(self) -> SettingsQueue:
        settings_queue = getattr(self, "_settings_queue", None)
        if settings_queue is None:
            settings_queue = SettingsQueue(
                self.application.apply_settings_change,
                self._on_settings_committed,
            )
            self._settings_queue = settings_queue
        return settings_queue

    def _queue_settings_apply(self, intent: object, *, resubmit: bool = True) -> None:
        if getattr(self, "_shutting_down", False):
            return
        settings_queue = self._ensure_settings_queue()
        if settings_queue.submit(intent, resubmit=resubmit):
            self._queue_settings_mutation_task(settings_queue.drain)

    def _on_settings_committed(self, intent: object) -> None:
        view = getattr(self, "view_settings", None)
        if isinstance(intent, ProviderApplyIntent) and view is not None:
            view.acknowledge_provider_apply_settings(intent)
            consume = getattr(view, "consume_alibaba_key_verification", None)
            verification = consume() if callable(consume) else None
            if verification is not None:
                self._run_page_task(verification)
        elif isinstance(intent, PromptApplyIntent) and view is not None:
            view.acknowledge_prompt_apply_settings(intent)
        self.application.refresh_settings_projection()
        if view is not None and (
            isinstance(intent, (PhotoServerSettingsIntent, PhotoGeminiFallbackSettingsIntent))
            or isinstance(intent, PhotoRouteSettingsIntent)
            and intent.route in {"custom", "gemini"}
        ):
            view.refresh_photo_status()
        self._sync_audio_test_dialog_if_stopped()

    def _tab_key(self, index: int) -> str:
        return TAB_KEYS[index] if 0 <= index < len(TAB_KEYS) else "home"

    def _tab_index(self, key: str) -> int:
        return TAB_KEYS.index(key) if key in TAB_KEYS else 0

    def _content_padding_for_index(self, index: int) -> int | ft.Padding:
        key = self._tab_key(index)
        if key == "settings":
            return 0
        if key == "home":
            return HOME_CONTENT_PADDING
        return APP_CONTENT_PADDING

    def _on_nav_change(self, index: int):
        # Track previous tab for Settings auto-apply
        previous_tab = getattr(self, "_current_tab", 0)
        if previous_tab != index:
            self._close_open_dialog_for_navigation()
        self._current_tab = index

        # Auto-apply Settings changes when leaving Settings
        if self._tab_key(previous_tab) == "settings" and self._tab_key(index) != "settings":
            if self.view_settings.has_provider_changes:
                pending_settings = self.view_settings.build_provider_apply_settings()
                if pending_settings is not None:
                    self._queue_settings_apply(pending_settings, resubmit=False)
            elif getattr(self.view_settings, "has_pending_prompt_changes", False):
                pending = PromptApplyIntent(self.view_settings._prompt_editor.value)

                self._queue_settings_apply(pending, resubmit=False)

        key = self._tab_key(index)
        if key == "home":
            self.content_area.content = self.view_dashboard
        elif key == "settings":
            self.content_area.content = self.view_settings
        elif key == "agent":
            self.content_area.content = self.view_agent
        elif key == "about":
            self.content_area.content = self.view_about

        self.content_area.padding = self._content_padding_for_index(index)
        self.content_area.update()
        self._set_settings_back(
            key == "settings" and self.view_settings.detail_category is not None
        )
        if key == "settings":
            self.view_settings.refresh_prompt_if_empty()

    def _open_agent_tab(self) -> None:
        index = self._tab_index("agent")
        self._on_nav_change(index)
        self._set_bottom_nav_selected(index)

    def _open_settings_tab(self) -> None:
        index = self._tab_index("settings")
        self._on_nav_change(index)
        self._set_bottom_nav_selected(index)

    def _open_direct_link(self) -> None:
        self._open_settings_tab()
        self.view_settings.open_direct_link()

    def _open_voice_control(self) -> None:
        self._open_settings_tab()
        self.view_settings.open_voice_control()

    def _open_agent_settings(self, section: str, provider: str | None) -> dict:
        if self._shutting_down:
            return {
                "opened": False,
                "field_visible": False,
                "completion_observable": False,
                "verification_available": False,
            }
        return self.view_settings.open_agent_section(
            section,
            provider,
            show_settings=self._open_settings_tab,
        )

    def _activate_agent_setup_action(self, action_id: str) -> dict:
        if self._shutting_down:
            return {"status": "unavailable"}
        destination = official_link_destination(action_id)
        if destination is not None:
            return {"status": "opened" if webbrowser.open(destination) else "failed"}
        action = ACCOUNT_SETUP_ACTIONS.get(action_id)
        if action is None or action.kind != "account_setup":
            return {"status": "unavailable"}
        if action.provider == "chatgpt":
            self.show_chatgpt_auth_dialog(enable_translation=False)
        elif action.provider == "qq":
            self.show_qq_managed_auth_dialog()
        elif action.provider == "discord":
            self.show_discord_managed_auth_dialog(preview=False)
        else:
            return {"status": "unavailable"}
        return {"status": "opened"}

    def _bind_agent_navigation(self) -> None:
        owner = self._agent_navigation_owner
        if owner is not None:
            providers = self.view_settings.bind_verification_completion(
                owner.key_verification_completed
            )
            owner.bind_verification_providers(providers)
            owner.bind_navigation(self._open_agent_settings)
            owner.bind_setup_actions(self._activate_agent_setup_action)
            owner.bind_secure_entry(
                AgentSecureEntryController(
                    save=self.application.persist_provider_secret_change,
                    verify=self.application.verify_api_key,
                    persist_verification=self.application.persist_api_key_verification,
                )
            )

    def _unbind_agent_navigation(self) -> None:
        owner = getattr(self, "_agent_navigation_owner", None)
        if owner is not None:
            self.view_settings.bind_verification_completion(None)
            owner.bind_verification_providers(frozenset())
            owner.bind_navigation(None)
            owner.bind_setup_actions(None)
            owner.bind_secure_entry(None)
            self._agent_navigation_owner = None

    def _set_bottom_nav_selected(self, index: int) -> None:
        self.bottom_nav.select(index)

    def apply_locale(self) -> None:
        self.page.title = t("app.title")
        self._configure_page_themes()
        self.title_bar.apply_theme(self.page.theme_mode)
        self.view_dashboard.apply_locale()
        self.view_settings.apply_locale()
        self.refresh_overlay_peer_contract()
        debug_preview_panel = getattr(self, "debug_preview_panel", None)
        apply_debug_locale = getattr(debug_preview_panel, "apply_locale", None)
        if callable(apply_debug_locale):
            apply_debug_locale()
        foundation_preview_dialog = getattr(self, "_foundation_preview_dialog", None)
        if foundation_preview_dialog is not None:
            foundation_preview_dialog.content = FoundationPreviewSurface(get_locale())
        self.page.update()

    def _cycle_debug_preview_stt_loading_button(self) -> None:
        states = ("off", "starting", "on")
        index = int(getattr(self, "_debug_preview_stt_loading_button_index", -1)) + 1
        index %= len(states)
        self._debug_preview_stt_loading_button_index = index
        state = states[index]
        self.view_dashboard.stt_button.set_state(
            state == "on",
            is_starting=state == "starting",
        )

    def _cycle_debug_preview_gpu_state(self) -> None:
        states = (
            "discovery_failed",
            "not_installed",
            "invalid",
            "installing",
            "install_failed",
            "unsupported",
            "unavailable_device",
            "activation_failed",
        )
        index = int(getattr(self, "_debug_preview_gpu_state_index", -1)) + 1
        index %= len(states)
        self._debug_preview_gpu_state_index = index
        devices = (
            GpuDeviceOption("vulkan-index-0", "Debug GPU 0", "Vulkan0"),
            GpuDeviceOption("vulkan-index-1", "Debug GPU 1", "Vulkan1"),
        )
        set_devices = getattr(self.view_settings, "set_gpu_devices", None)
        if callable(set_devices):
            set_devices(devices=devices)
        action_by_state = {
            "discovery_failed": "rediscover",
            "activation_failed": "restart",
        }
        notice = GpuDashboardNotice(
            status=states[index],
            progress_percent=42 if states[index] == "installing" else None,
            action=action_by_state.get(states[index]),
        )
        set_notice = getattr(getattr(self, "view_dashboard", None), "set_gpu_notice", None)
        if callable(set_notice):
            set_notice(notice)
        else:
            legacy_setter = getattr(self.view_settings, "set_gpu_runtime_state", None)
            if callable(legacy_setter):
                legacy_setter(
                    states[index],
                    devices=devices,
                    progress_percent=notice.progress_percent,
                )

    def refresh_overlay_peer_contract(self) -> None:
        presentation = getattr(self, "_presentation_adapter", None)
        if presentation is None:
            presentation = FletUiPresentationAdapter(self)
            self._presentation_adapter = presentation
        presentation.refresh_overlay_peer_contract(
            self.application.overlay_peer_presentation_state()
        )

    def _sync_settings_overlay_runtime_state(self) -> None:
        view_settings = getattr(self, "view_settings", None)
        set_state = getattr(view_settings, "set_overlay_runtime_state", None)
        if not callable(set_state):
            return
        state = self.application.state()
        set_state(
            self.overlay_state,
            failure_reason=self.overlay_failure_reason,
            overlay_target=state.overlay_target,
            desktop_captions_locked=state.desktop_overlay_captions_locked,
        )

    def _on_desktop_overlay_lock_change(self, locked: bool) -> None:
        async def _task():
            await self.application.set_desktop_overlay_captions_locked(bool(locked))
            self._refresh_settings_desktop_overlay_state()

        self._run_page_task(_task)

    def _on_desktop_overlay_size_change(self, size_preset: str) -> None:
        async def _task():
            await self.application.set_desktop_overlay_size_preset(size_preset)
            self._refresh_settings_desktop_overlay_state()

        self._run_page_task(_task)

    def _on_desktop_overlay_recovery_action(self, action: str) -> None:
        if action not in {"retry", "reopen"}:
            return

        async def _task():
            await self.application.set_overlay_enabled(True)

        self._run_page_task(_task)

    def _on_desktop_overlay_position_reset(
        self, on_complete: Callable[[bool], None] | None = None
    ) -> None:
        async def _task():
            was_locked = self.application.state().desktop_overlay_captions_locked
            await self.application.reset_desktop_overlay_position()
            self._refresh_settings_desktop_overlay_state()
            if on_complete is not None:
                on_complete(
                    was_locked and not self.application.state().desktop_overlay_captions_locked
                )

        self._run_page_task(_task)

    def _refresh_settings_desktop_overlay_state(self) -> None:
        settings = self.application.settings_overlay_snapshot()
        view_settings = getattr(self, "view_settings", None)
        sync_settings = getattr(view_settings, "sync_desktop_overlay_settings", None)
        if settings is not None and callable(sync_settings):
            sync_settings(settings)
        self._sync_settings_overlay_runtime_state()

    def on_desktop_overlay_state_changed(
        self,
        *,
        interaction_mode: str | None = None,
        captions_locked: bool | None = None,
    ) -> None:
        _ = (interaction_mode, captions_locked)
        self._sync_settings_overlay_runtime_state()

    def _on_manual_submit(self, _source: str, text: str) -> None:
        async def _task():
            await self.application.submit_text(text)

        self._run_page_task(_task)

    def _on_message_input_activity(self, has_text: bool) -> InputActivityEffect:
        async def _task():
            self.application.set_manual_input_activity(has_text)

        self._run_page_task(_task)
        return InputActivityEffect.NOTIFICATION_ONLY

    def _on_keyboard_event(self, event) -> None:
        if getattr(event, "key", None) == "Escape":
            self._on_escape_key()
            return
        if getattr(event, "key", None) != "Tab":
            return
        if any(
            bool(getattr(event, modifier, False)) for modifier in ("shift", "ctrl", "alt", "meta")
        ):
            return

        dashboard = getattr(self, "view_dashboard", None)
        content_area = getattr(self, "content_area", None)
        if dashboard is None or getattr(content_area, "content", None) is not dashboard:
            return

        handler = getattr(dashboard, "handle_message_input_tab_key", None)
        if callable(handler):
            handler()

    def _on_escape_key(self) -> None:
        top = self._top_open_dialog()
        if top is not None:
            preset_editor = getattr(self, "_preset_editor", None)
            if preset_editor is not None and top is preset_editor.dialog:
                preset_editor.handle_escape()
                return
            close_modal(self.page, top)
            return
        content_area = getattr(self, "content_area", None)
        if getattr(content_area, "content", None) is self.view_settings:
            self.view_settings.return_to_hub()

    def _log_basic(self, message: str, *, level: int = logging.INFO) -> None:
        self.application.log_basic(message, level=level)

    def _log_diagnostic(self, message: str, *, level: int = logging.INFO) -> None:
        self.application.log_diagnostic(message, level=level)

    def _revert_dashboard_translation_toggle(self) -> None:
        self._set_dashboard_translation_visual_state(False)

    def _set_dashboard_translation_visual_state(self, enabled: bool) -> None:
        dash = getattr(self, "view_dashboard", None)
        set_translation_enabled = getattr(dash, "set_translation_enabled", None)
        if callable(set_translation_enabled):
            try:
                set_translation_enabled(enabled)
            except Exception:
                logger.exception("Failed to update dashboard translation toggle")

    def _dashboard_managed_auth_action(self) -> str:
        try:
            return self.application.dashboard_managed_auth_action()
        except Exception:
            logger.exception("Failed to evaluate managed auth dashboard gate")
            return "prompt"

    def _dashboard_managed_auth_prompt_kind(self) -> str:
        try:
            resolved = self.application.dashboard_managed_auth_prompt_kind()
        except Exception:
            logger.warning("Failed to evaluate managed auth prompt kind")
            return "discord"
        return "qq" if resolved == "qq" else "discord"

    def _chatgpt_sign_in_required(self) -> bool:
        try:
            return bool(self.application.chatgpt_sign_in_required())
        except Exception:
            logger.exception("Failed to evaluate ChatGPT sign-in gate")
            return False

    def _on_translation_toggle(self, enabled: bool) -> bool:
        if enabled and self._chatgpt_sign_in_required():
            self._revert_dashboard_translation_toggle()
            self.show_chatgpt_auth_dialog()
            return False
        if enabled:
            managed_auth_action = self._dashboard_managed_auth_action()
            if managed_auth_action in {"prompt", "in_progress"}:
                self._revert_dashboard_translation_toggle()
                if managed_auth_action == "prompt":
                    if self._dashboard_managed_auth_prompt_kind() == "qq":
                        self.show_qq_managed_auth_dialog()
                    else:
                        self.show_discord_managed_auth_dialog(preview=False)
                return False

        async def _task():
            await self.application.set_translation_enabled(enabled)

        self._run_page_task(_task)
        return True

    def _on_stt_toggle(self, enabled: bool) -> None:

        async def _task():
            await self.application.set_stt_enabled(enabled)

        self._run_page_task(_task)

    def _on_overlay_toggle(self, enabled: bool) -> None:

        async def _task():
            await self.application.set_overlay_enabled(enabled)

        self._run_page_task(_task)

    def _on_peer_translation_toggle(self, enabled: bool) -> None:
        if enabled and self.application.state().peer_translation_eula_accepted is False:
            self._show_peer_translation_eula(self._accept_peer_translation_eula_and_enable)
            return

        async def _task():
            await self.application.set_peer_translation_enabled(enabled)

        self._run_page_task(_task)

    def _on_retry_peer_process_capture(self) -> None:

        async def _task():
            await self.application.retry_peer_process_capture()

        self._queue_settings_mutation_task(_task)

    def _on_apply_loopback_capture_option(self, value: str) -> None:
        self._queue_settings_apply(LoopbackCaptureSettingsIntent(value))

    def _on_gpu_discovery_requested(self) -> None:
        self._run_page_task(self.application.ensure_gpu_device_discovery)

    def _on_language_change(
        self,
        change: LanguageSelectionChange,
    ) -> None:
        settings = self.application.compatibility_settings()
        if settings is None:
            return
        languages = settings.intent.languages
        previous_source_code = languages.source_language

        # Check STT provider compatibility and show warning if needed
        warning = None
        if change.source_code != previous_source_code:
            stt_provider = settings.intent.stt.provider
            warning = get_stt_compatibility_warning(
                change.source_code,
                stt_provider,
            )
        if warning:
            snackbar = ft.SnackBar(
                ft.Text(t(warning.key, language=language_name(warning.language_code))),
                bgcolor=COLOR_WARNING,
                duration=4000,
                behavior=ft.SnackBarBehavior.FLOATING,
                elevation=0,
                margin=ft.Margin.only(bottom=90),
                padding=20,
            )
            self._mark_launch_high_priority_feedback_shown("stt_compatibility", snackbar)
            self.page.show_dialog(snackbar)

        self._queue_settings_apply(change)

    def _on_settings_changed(self, intent: ImmediateSettingsIntent) -> None:
        if getattr(self, "_shutting_down", False):
            return

        async def _task():
            await self._ensure_settings_queue().drain()
            self._sync_audio_test_dialog_if_stopped()

        self._ensure_settings_queue().submit(intent)
        self._queue_settings_mutation_task(_task)

    def _on_start_audio_test(self) -> None:
        admission_revision = self.application.audio_test_start_revision()

        async def _task():
            if admission_revision != self.application.audio_test_start_revision():
                return
            dialog = self._get_audio_test_dialog()
            if dialog.is_open:
                return
            thresholds = None
            view_settings = getattr(self, "view_settings", None)
            read_thresholds = getattr(view_settings, "vad_thresholds", None)
            if callable(read_thresholds):
                thresholds = read_thresholds()
            dialog.open(thresholds)
            started = await self.application.start_audio_test(
                observation_callback=dialog.add_samples,
                admission_revision=admission_revision,
            )
            if not started:
                dialog.show_failure()

        self._queue_settings_mutation_task(_task)

    def _on_stop_audio_test(self) -> None:
        async def _task() -> None:
            await self.application.stop_audio_test()
            self._close_audio_test_dialog()

        self._run_page_task(_task)

    def _get_audio_test_dialog(self) -> AudioTestDialog:
        dialog = getattr(self, "_audio_test_dialog", None)
        if dialog is None:
            dialog = AudioTestDialog(
                self.page,
                on_close=self._on_audio_test_dialog_dismiss,
                on_threshold_change=self._on_audio_test_threshold_change,
                snapshot_provider=self.application.audio_test_snapshot,
                run_task=self._run_page_task,
            )
            self._audio_test_dialog = dialog
        return dialog

    def _on_audio_test_threshold_change(self, channel: str, value: float) -> None:
        view_settings = getattr(self, "view_settings", None)
        apply_threshold = getattr(view_settings, "apply_vad_threshold", None)
        if callable(apply_threshold):
            apply_threshold(channel, value)

    def _close_audio_test_dialog(self) -> None:
        dialog = getattr(self, "_audio_test_dialog", None)
        if dialog is None:
            return
        dialog.close(notify=False)

    def _on_audio_test_dialog_dismiss(self) -> None:
        self._on_stop_audio_test()

    def _sync_audio_test_dialog_if_stopped(self) -> None:
        dialog = getattr(self, "_audio_test_dialog", None)
        if dialog is None or not dialog.is_open:
            return
        if self.application.audio_test_snapshot().get("state") != "off":
            return
        self._close_audio_test_dialog()

    def _on_prompt_apply_settings(self, intent: PromptApplyIntent) -> None:
        self._queue_settings_apply(intent)

    def _on_pending_prompt_changed(self, intent: PromptApplyIntent) -> None:
        settings_queue = getattr(self, "_settings_queue", None)
        if settings_queue is not None and settings_queue.replace_pending_prompt(intent):
            view = getattr(self, "view_settings", None)
            if view is not None:
                view.has_pending_prompt_changes = True
            self._queue_settings_mutation_task(settings_queue.drain)

    def _on_providers_changed(self) -> None:
        view_settings = getattr(self, "view_settings", None)
        consume_immediate = getattr(
            view_settings, "consume_immediate_provider_apply_settings", None
        )
        pending_intent = consume_immediate() if callable(consume_immediate) else None
        consume_http_extension_runtime_reload = getattr(
            view_settings,
            "consume_http_extension_runtime_reload",
            None,
        )
        runtime_reload = (
            consume_http_extension_runtime_reload()
            if callable(consume_http_extension_runtime_reload)
            else False
        )
        if pending_intent is None and runtime_reload:
            self._queue_settings_apply(None)
            return

        build_provider_apply_settings = getattr(
            view_settings, "build_provider_apply_settings", None
        )
        if (
            pending_intent is None
            and callable(build_provider_apply_settings)
            and getattr(view_settings, "has_provider_changes", False)
        ):
            pending_intent = build_provider_apply_settings()
        if pending_intent is not None:
            self._log_basic("[Settings] Applying staged provider intent")

        self._queue_settings_apply(pending_intent)

    def _on_local_llm_secret_changed(self) -> None:
        async def _task():
            if not self.application.local_llm_selected():
                return
            await self.application.apply_providers(force_rebuild_llm=True)

        self._queue_settings_mutation_task(_task)

    def _on_custom_stt_secret_changed(self) -> None:
        async def _task():
            await self.application.apply_providers(
                persist_settings=False,
                refresh_ui=False,
            )

        self._queue_settings_mutation_task(_task)

    def _on_request_openrouter_pkce(
        self,
        target: OpenRouterPkceTarget,
        *,
        launch_source: str = "settings",
    ) -> None:
        if getattr(self, "_openrouter_pkce_request_active", False):
            reopen_authorization_url = getattr(
                self.application,
                "reopen_openrouter_pkce_authorization_url",
                None,
            )
            if callable(reopen_authorization_url):
                reopen_authorization_url()
            return
        self._openrouter_pkce_request_active = True

        async def _task() -> None:
            try:
                ok = await self.application.connect_openrouter_via_pkce(
                    target=target,
                    launch_source=launch_source,
                )
                if ok:
                    self.application.refresh_settings_after_openrouter_pkce_success()
                    self._show_snackbar(t("openrouter.pkce.connected"), COLOR_SUCCESS)
            finally:
                self._openrouter_pkce_request_active = False

        self._queue_settings_mutation_task(_task)

    def show_chatgpt_auth_dialog(self, *, enable_translation: bool = True) -> None:
        dialog = getattr(self, "_chatgpt_auth_dialog", None)
        if dialog is not None and dialog.is_open:
            return
        self._mark_launch_high_priority_feedback_shown("auth_required")
        dialog = ChatGptAuthDialog(
            self.page,
            on_continue=lambda: self._start_chatgpt_auth_from_dialog(
                enable_translation=enable_translation
            ),
            on_close=lambda: None,
            on_cancel=self.application.cancel_chatgpt_sign_in,
        )
        self._chatgpt_auth_dialog = dialog
        dialog.open()

    def _start_chatgpt_auth_from_dialog(self, *, enable_translation: bool = True) -> None:
        dialog = getattr(self, "_chatgpt_auth_dialog", None)
        if dialog is not None:
            dialog.set_waiting()
        self._run_chatgpt_connect(enable_translation=enable_translation)

    def _on_chatgpt_connect_from_settings(self) -> None:
        if self.application.chatgpt_account_snapshot().in_progress:
            self.application.reopen_chatgpt_authorization_url()
            return
        self._run_chatgpt_connect(enable_translation=False)

    def _run_chatgpt_connect(
        self,
        *,
        enable_translation: bool,
        select_translation: bool = False,
    ) -> None:
        async def _task() -> None:
            self._refresh_chatgpt_account_card()
            dialog = getattr(self, "_chatgpt_auth_dialog", None)
            authorization_started = False

            def authorization_url(_url: str) -> None:
                nonlocal authorization_started
                if authorization_started:
                    if dialog is not None and dialog.is_open:
                        dialog.set_waiting(retrying=True)
                    else:
                        self._show_snackbar(t("chatgpt_auth.retrying"), COLOR_PRIMARY)
                authorization_started = True

            try:
                result = await self.application.connect_chatgpt(
                    authorization_url_sink=authorization_url
                )
            except Exception as exc:
                emit_failure(
                    logger,
                    ErrorDiagnostics(
                        component="chatgpt_account",
                        operation="sign_in",
                        code="chatgpt_sign_in_failed",
                        category="auth",
                        visibility="basic",
                        content_policy="metadata_only",
                        status_code=None,
                        retry_after_ms=None,
                        fields={"phase": "sign_in", **safe_exception_fields(exc)},
                    ),
                )
                result = ChatGptConnectResult(succeeded=False, failure_code="failed")
            if dialog is not None and result.failure_code != "in_progress":
                dialog.close()
            self._refresh_chatgpt_account_card()
            if not result.succeeded:
                if result.failure_code not in {"cancelled", "in_progress"}:
                    self._show_snackbar(
                        t(_chatgpt_failure_message_key(result.failure_code)),
                        COLOR_WARNING,
                    )
                return
            self._show_snackbar(t("chatgpt_auth.success"), COLOR_SUCCESS)
            await self._continue_with_chatgpt_translation(
                select_translation=select_translation,
                enable_translation=enable_translation,
            )

        self._run_page_task(_task)

    async def _continue_with_chatgpt_translation(
        self,
        *,
        select_translation: bool,
        enable_translation: bool,
    ) -> None:
        if select_translation:
            if not await self.application.select_chatgpt_translation():
                return
            self.application.refresh_settings_after_openrouter_pkce_success()
        if enable_translation:
            enable_result = await self.application.set_translation_enabled(True)
            if self.application.translation_enable_succeeded(enable_result):
                self._set_dashboard_translation_visual_state(True)

    def _on_chatgpt_sign_out(self) -> None:
        async def _task() -> None:
            result = await self.application.sign_out_chatgpt()
            self._refresh_chatgpt_account_card()
            self._show_snackbar(
                t(
                    "chatgpt_auth.signed_out"
                    if result.remote_revoked
                    else "chatgpt_auth.signed_out_local_only"
                ),
                COLOR_SUCCESS if result.remote_revoked else COLOR_WARNING,
            )

        self._queue_settings_mutation_task(_task)

    def _refresh_chatgpt_account_card(self) -> None:
        refresh = getattr(getattr(self, "view_settings", None), "refresh_chatgpt_account", None)
        if callable(refresh):
            try:
                refresh()
            except Exception:
                logger.exception("Failed to refresh ChatGPT account card")

    def _close_discord_managed_auth_dialog(self) -> None:
        dialog = getattr(self, "_discord_managed_auth_dialog", None)
        close = getattr(dialog, "close", None)
        if callable(close):
            close()

    def show_discord_managed_auth_dialog(self, preview: bool = False) -> None:
        existing = getattr(self, "_discord_managed_auth_dialog", None)
        if getattr(existing, "is_open", False):
            return
        if not preview:
            self._mark_launch_high_priority_feedback_shown("auth_required")
        if preview:
            on_continue = self._close_discord_managed_auth_dialog
            on_byok = self._close_discord_managed_auth_dialog
            on_close = self._close_discord_managed_auth_dialog
            on_cancel = self._close_discord_managed_auth_dialog
            on_chatgpt = None
        else:
            on_continue = self._start_discord_managed_auth
            on_byok = self._on_discord_managed_auth_byok
            on_close = self._close_discord_managed_auth_dialog
            on_cancel = self._cancel_discord_managed_auth
            on_chatgpt = self._start_chatgpt_translation_handoff

        dialog = DiscordManagedAuthDialog(
            self.page,
            on_continue=on_continue,
            on_byok=on_byok,
            on_close=on_close,
            on_cancel=on_cancel,
            on_chatgpt=on_chatgpt,
        )
        self._discord_managed_auth_dialog = dialog
        dialog.open()

    def show_qq_managed_auth_dialog(self) -> None:
        existing = getattr(self, "_qq_managed_auth_dialog", None)
        if getattr(existing, "is_open", False):
            return
        self._mark_launch_high_priority_feedback_shown("auth_required")
        dialog = QqManagedAuthDialog(
            self.page,
            on_continue=self._start_qq_managed_auth,
            on_close=self._close_qq_managed_auth_dialog,
            on_cancel=self._cancel_qq_managed_auth,
            on_chatgpt=self._start_chatgpt_translation_handoff,
        )
        self._qq_managed_auth_dialog = dialog
        dialog.open()

    def _close_qq_managed_auth_dialog(self) -> None:
        dialog = getattr(self, "_qq_managed_auth_dialog", None)
        if dialog is not None:
            close = getattr(dialog, "close", None)
            if callable(close):
                close()

    def _admit_managed_auth_ui_task(
        self,
        source: str,
        dialog: object,
        generation: int,
        task_factory: Callable[[], Awaitable[None]],
    ) -> None:
        if self.application.managed_auth_task_names() or (
            self.application.dashboard_managed_auth_action() == "in_progress"
        ):
            if not getattr(dialog, "is_waiting", False):
                set_error = getattr(dialog, "set_error", None)
                if callable(set_error):
                    set_error(f"{source}_auth.error.other_source_pending")
            return
        previous_generation = getattr(self, f"_{source}_managed_auth_generation", 0)
        previous_cancelled = getattr(self, f"_{source}_managed_auth_cancelled", False)

        def run_admitted(factory: Callable[[], Awaitable[None]]) -> object:
            setattr(self, f"_{source}_managed_auth_generation", generation)
            setattr(self, f"_{source}_managed_auth_cancelled", False)
            set_waiting = getattr(dialog, "set_waiting", None)
            if callable(set_waiting):
                set_waiting()
            return self._run_page_task(factory)

        try:
            handle = self.application.start_managed_auth_task(
                task_runner=run_admitted,
                task_factory=task_factory,
                task_name=f"{source}-managed-auth-dialog",
                generation=generation,
            )
        except Exception as exc:
            self._retain_ui_failure("managed_auth_admission", exc)
            setattr(self, f"_{source}_managed_auth_generation", previous_generation)
            setattr(self, f"_{source}_managed_auth_cancelled", previous_cancelled)
            set_error = getattr(dialog, "set_error", None)
            if callable(set_error):
                set_error(f"{source}_auth.error.retry")
            return
        setattr(self, f"_{source}_managed_auth_task_handle", handle)

    def _is_current_qq_managed_auth_generation(self, generation: int) -> bool:
        return bool(
            generation == getattr(self, "_qq_managed_auth_generation", None)
            and not getattr(self, "_qq_managed_auth_cancelled", False)
            and self.application.managed_auth_tasks_open()
        )

    def _start_qq_managed_auth(self) -> None:
        dialog = getattr(self, "_qq_managed_auth_dialog", None)
        qq_identity = getattr(dialog, "qq_identity", "")
        credential = getattr(dialog, "credential", "")
        generation = int(getattr(self, "_qq_managed_auth_generation", 0)) + 1
        prompt_kind = self.application.dashboard_managed_auth_prompt_kind()

        async def _task() -> None:
            application = self.application
            try:
                if not self._is_current_qq_managed_auth_generation(generation):
                    return
                try:
                    result = await application.start_qq_managed_auth_from_dialog(
                        qq_identity=qq_identity,
                        credential=credential,
                    )
                except Exception as exc:
                    log_qq_auth("authentication", "unknown_error", fields=exception_fields(exc))
                    result = None
                if (
                    not self._is_current_qq_managed_auth_generation(generation)
                    or dialog is not getattr(self, "_qq_managed_auth_dialog", None)
                    or prompt_kind != application.dashboard_managed_auth_prompt_kind()
                ):
                    return
                if result is True:
                    log_qq_auth("authentication", "authentication_succeeded", level=logging.INFO)
                    try:
                        enable_result = await application.set_translation_enabled(True)
                        translation_ready = application.translation_enable_succeeded(enable_result)
                    except Exception as exc:
                        log_qq_auth(
                            "translation_start",
                            "translation_init_failed",
                            fields=exception_fields(exc),
                        )
                        translation_ready = False
                    if not self._is_current_qq_managed_auth_generation(generation):
                        return
                    self._close_qq_managed_auth_dialog()
                    self._set_dashboard_translation_visual_state(translation_ready)
                    if not translation_ready:
                        log_qq_auth("translation_start", "translation_init_failed")
                    self._show_snackbar(
                        t(
                            "qq_auth.success"
                            if translation_ready
                            else "qq_auth.error.translation_start_failed"
                        ),
                        COLOR_SUCCESS if translation_ready else COLOR_WARNING,
                    )
                    return
                message_key = "qq_auth.error.retry"
                message_kwargs: dict[str, object] = {}
                if isinstance(result, tuple) and result:
                    message_key = str(result[0])
                    if len(result) > 1 and isinstance(result[1], dict):
                        message_kwargs = dict(result[1])
                set_error = getattr(dialog, "set_error", None)
                if callable(set_error):
                    log_qq_auth(
                        "authentication",
                        (
                            "unknown_error"
                            if message_key == "qq_auth.error.retry"
                            else message_key.rsplit(".", 1)[-1]
                        ),
                    )
                    set_error(message_key, **message_kwargs)
            except asyncio.CancelledError:
                if self._is_current_qq_managed_auth_generation(generation):
                    set_error = getattr(dialog, "set_error", None)
                    if callable(set_error):
                        set_error("qq_auth.error.retry")
            finally:
                if generation == getattr(self, "_qq_managed_auth_generation", None):
                    self._qq_managed_auth_task_handle = None
                    if self._is_current_qq_managed_auth_generation(generation) and getattr(
                        dialog, "is_waiting", False
                    ):
                        dialog.set_error("qq_auth.error.retry")

        self._admit_managed_auth_ui_task("qq", dialog, generation, _task)

    def _cancel_qq_managed_auth(self) -> None:
        self._qq_managed_auth_cancelled = True
        task_handle = getattr(self, "_qq_managed_auth_task_handle", None)
        self.application.cancel_managed_auth_task(
            task_handle,
            task_name="qq-managed-auth-dialog",
        )
        self._qq_managed_auth_task_handle = None
        self._close_qq_managed_auth_dialog()

    def _is_current_discord_managed_auth_generation(self, generation: int) -> bool:
        return bool(
            generation == getattr(self, "_discord_managed_auth_generation", None)
            and not getattr(self, "_discord_managed_auth_cancelled", False)
            and self.application.managed_auth_tasks_open()
        )

    def _start_discord_managed_auth(self) -> None:
        dialog = getattr(self, "_discord_managed_auth_dialog", None)
        generation = int(getattr(self, "_discord_managed_auth_generation", 0)) + 1
        prompt_kind = self.application.dashboard_managed_auth_prompt_kind()

        async def _task() -> None:
            application = self.application
            if not self._is_current_discord_managed_auth_generation(generation):
                return

            def _mark_callback_received() -> None:
                self.mark_discord_managed_auth_callback_received(generation)

            def _mark_recovery_started() -> None:
                self.mark_discord_managed_auth_recovery_started(generation)

            try:
                ok = await application.start_discord_managed_auth_from_dialog(
                    on_callback_received=_mark_callback_received,
                    on_recovery_started=_mark_recovery_started,
                )
                if not ok:
                    self.mark_discord_managed_auth_failed(generation)
                    return
                if (
                    not self._is_current_discord_managed_auth_generation(generation)
                    or dialog is not getattr(self, "_discord_managed_auth_dialog", None)
                    or prompt_kind != application.dashboard_managed_auth_prompt_kind()
                ):
                    return
                try:
                    enable_result = await application.set_translation_enabled(True)
                    translation_ready = application.translation_enable_succeeded(enable_result)
                except Exception as exc:
                    self._retain_ui_failure("discord_translation_start", exc)
                    translation_ready = False
                if not self._is_current_discord_managed_auth_generation(generation):
                    return
                self._close_discord_managed_auth_dialog()
                self._show_snackbar(
                    t(
                        "discord_auth.success"
                        if translation_ready
                        else "discord_auth.error.translation_start_failed"
                    ),
                    COLOR_SUCCESS if translation_ready else COLOR_WARNING,
                )
                self._set_dashboard_translation_visual_state(translation_ready)
            except asyncio.CancelledError:
                if self._is_current_discord_managed_auth_generation(generation):
                    self.mark_discord_managed_auth_failed(generation)
            except Exception as exc:
                self._retain_ui_failure("discord_auth", exc)
                self.mark_discord_managed_auth_failed(generation)
            finally:
                if generation == getattr(self, "_discord_managed_auth_generation", None):
                    self._discord_managed_auth_task_handle = None
                    if self._is_current_discord_managed_auth_generation(generation) and getattr(
                        dialog, "is_waiting", False
                    ):
                        self.mark_discord_managed_auth_failed(generation)

        self._admit_managed_auth_ui_task("discord", dialog, generation, _task)

    async def _close_managed_auth_ui_tasks(self) -> None:
        self._discord_managed_auth_cancelled = True
        self._qq_managed_auth_cancelled = True
        self._discord_managed_auth_generation = (
            int(getattr(self, "_discord_managed_auth_generation", 0)) + 1
        )
        self._qq_managed_auth_generation = int(getattr(self, "_qq_managed_auth_generation", 0)) + 1
        task_handle = getattr(self, "_discord_managed_auth_task_handle", None)
        qq_task_handle = getattr(self, "_qq_managed_auth_task_handle", None)
        self._discord_managed_auth_task_handle = None
        self._qq_managed_auth_task_handle = None
        self.application.cancel_managed_auth_task(
            qq_task_handle,
            task_name="qq-managed-auth-dialog",
        )
        self.application.cancel_managed_auth_task(
            task_handle,
            task_name="discord-managed-auth-dialog",
        )

    async def close_oauth_runtime(self) -> None:
        await self._close_managed_auth_ui_tasks()
        await self.application.close_managed_auth_tasks()

    def mark_discord_managed_auth_callback_received(self, generation: int | None = None) -> None:
        if generation is not None and not self._is_current_discord_managed_auth_generation(
            generation
        ):
            return
        dialog = getattr(self, "_discord_managed_auth_dialog", None)
        if getattr(dialog, "is_open", True) is False:
            return
        if getattr(dialog, "is_waiting", True) is False:
            return
        set_callback_received = getattr(dialog, "set_callback_received", None)
        if callable(set_callback_received):
            set_callback_received()

    def mark_discord_managed_auth_recovery_started(self, generation: int | None = None) -> None:
        if generation is not None and not self._is_current_discord_managed_auth_generation(
            generation
        ):
            return
        dialog = getattr(self, "_discord_managed_auth_dialog", None)
        if getattr(dialog, "is_open", True) is False:
            return
        if getattr(dialog, "is_waiting", True) is False:
            return
        set_recovering = getattr(dialog, "set_recovering", None)
        if callable(set_recovering):
            set_recovering()

    def mark_discord_managed_auth_failed(self, generation: int | None = None) -> None:
        if generation is not None and not self._is_current_discord_managed_auth_generation(
            generation
        ):
            return
        dialog = getattr(self, "_discord_managed_auth_dialog", None)
        if getattr(dialog, "is_open", True) is False:
            return
        if getattr(dialog, "is_waiting", True) is False:
            return
        failure_kind = "failed"
        try:
            observed = self.application.managed_auth_last_failure_kind()
        except Exception:
            observed = None
        if isinstance(observed, str) and observed:
            failure_kind = observed
        set_error = getattr(dialog, "set_error", None)
        if callable(set_error):
            resumable = failure_kind == "idle_resumable"
            message_key = self.application.managed_auth_last_message_key()
            set_error(
                message_key
                or (
                    "discord_auth.error.recovery_pending"
                    if resumable
                    else "discord_auth.error.retry"
                ),
                resume=resumable,
            )
        else:
            set_action_required = getattr(dialog, "set_action_required", None)
            if callable(set_action_required):
                set_action_required()

    def _cancel_discord_managed_auth(self) -> None:
        self._discord_managed_auth_cancelled = True
        task_handle = getattr(self, "_discord_managed_auth_task_handle", None)
        self.application.cancel_managed_auth_task(
            task_handle,
            task_name="discord-managed-auth-dialog",
        )
        self._discord_managed_auth_task_handle = None
        self._close_discord_managed_auth_dialog()

    def _build_managed_openrouter_byok_target(self) -> OpenRouterPkceTarget | None:
        return self.application.build_managed_openrouter_byok_target()

    def _on_discord_managed_auth_byok(self) -> None:
        target = self._build_managed_openrouter_byok_target()
        if target is None:
            self._show_snackbar(t("openrouter.pkce.failed"), COLOR_WARNING)
            return
        self._on_request_openrouter_pkce(target, launch_source="discord_auth")

    def _on_founder_letter_readme(self) -> None:
        webbrowser.open(founder_readme_url_for_locale(get_locale()))

    def _start_chatgpt_translation_handoff(self) -> None:
        snapshot = self.application.chatgpt_account_snapshot()
        if snapshot.in_progress:
            self.application.reopen_chatgpt_authorization_url()
            return
        if snapshot.signed_in:

            async def _task() -> None:
                await self._continue_with_chatgpt_translation(
                    select_translation=True,
                    enable_translation=True,
                )

            self._run_page_task(_task)
            return
        self.show_chatgpt_auth_dialog()
        dialog = getattr(self, "_chatgpt_auth_dialog", None)
        if dialog is not None:
            dialog.set_waiting()
        self._run_chatgpt_connect(enable_translation=True, select_translation=True)

    def show_founder_letter_dialog(self) -> None:
        self._mark_launch_high_priority_feedback_shown("usage_exhaustion")
        dialog = FounderLetterDialog(
            self.page,
            on_readme=self._on_founder_letter_readme,
            on_chatgpt=self._start_chatgpt_translation_handoff,
        )
        self._founder_letter_dialog = dialog
        dialog.open()

    def _api_key_verification_matches_current_field(self, provider: str, key: str) -> bool:
        field_by_provider = {
            "deepgram": "_deepgram_key",
            "gemini": "_gemini_key",
            "elevenlabs_scribe": "_elevenlabs_scribe_key",
            "soniox": "_soniox_key",
            "openrouter": "_openrouter_key",
            "deepseek": "_deepseek_key",
            "alibaba_beijing": "_alibaba_key_beijing",
            "alibaba_singapore": "_alibaba_key_singapore",
        }
        field_name = field_by_provider.get(provider)
        if field_name is None:
            return True

        field = getattr(getattr(self, "view_settings", None), field_name, None)
        if field is None:
            return True

        current_key = getattr(field, "value", None)
        if current_key is None:
            return True

        return current_key == key

    def _peer_api_key_provider_tag(self) -> str | None:
        """Return the verification provider tag required by the peer STT channel."""
        try:
            settings = self.application.compatibility_settings()
        except Exception:
            return None
        if settings is None:
            return None
        try:
            peer_provider = settings.intent.peer_stt.provider
        except Exception:
            return None
        if peer_provider == "qwen_audio":
            try:
                region = settings.intent.translation.qwen.region
            except Exception:
                return None
            return "alibaba_beijing" if region == QwenRegion.BEIJING.value else "alibaba_singapore"
        if peer_provider == "rolling_free":
            return "rolling_free"
        if peer_provider == "gemini_transcribe":
            return "gemini"
        if peer_provider in (
            "deepgram",
            "elevenlabs_scribe",
            "soniox",
        ):
            return peer_provider
        return None

    def _rolling_member_verified(self) -> bool:
        try:
            settings = self.application.compatibility_settings()
        except Exception:
            return False
        if settings is None:
            return False
        try:
            verification = settings.state.provider_verification
        except Exception:
            return False
        try:
            selected_members = tuple(settings.intent.stt.cloud_free_tier_providers)
        except Exception:
            selected_members = ("gemini_transcribe",)
        if not selected_members:
            selected_members = ("gemini_transcribe",)
        for member in selected_members:
            try:
                verification_provider = "gemini" if member == "gemini_transcribe" else member
                if (
                    getattr(getattr(verification, verification_provider, None), "status", None)
                    == "verified"
                ):
                    return True
            except Exception:
                continue
        return False

    def _is_self_rolling(self) -> bool:
        try:
            settings = self.application.compatibility_settings()
        except Exception:
            return False
        if settings is None:
            return False
        try:
            return settings.intent.stt.provider == "rolling_free"
        except Exception:
            return False

    async def _on_verify_api_key(
        self, provider: str, key: str
    ) -> ProviderCredentialVerificationOutcome:
        outcome = await self.application.verify_api_key(provider, key)
        success = outcome.status == "verified"

        if not self._api_key_verification_matches_current_field(provider, key):
            return outcome

        self.application.persist_api_key_verification(provider, key, success)

        # Sync verification result with dashboard needs_key flags (UI update on user click)
        if provider in (
            "deepgram",
            "gemini",
            "elevenlabs_scribe",
            "soniox",
            "alibaba_beijing",
            "alibaba_singapore",
        ):
            if provider in ("deepgram", "gemini", "elevenlabs_scribe"):
                if self._is_self_rolling():
                    self.view_dashboard.set_stt_needs_key(
                        not self._rolling_member_verified(), update_ui=False
                    )
                else:
                    self.view_dashboard.set_stt_needs_key(not success, update_ui=False)
            else:
                self.view_dashboard.set_stt_needs_key(not success, update_ui=False)
        if provider in (
            "openrouter",
            "openai",
            "deepseek",
            "alibaba_beijing",
            "alibaba_singapore",
        ):
            self.view_dashboard.set_translation_needs_key(not success, update_ui=False)
        peer_tag = self._peer_api_key_provider_tag()
        if provider == peer_tag or (
            peer_tag == "rolling_free" and provider in ("deepgram", "gemini", "elevenlabs_scribe")
        ):
            if peer_tag == "rolling_free":
                self.view_dashboard.set_peer_needs_key(
                    not self._rolling_member_verified(), update_ui=False
                )
            else:
                self.view_dashboard.set_peer_needs_key(not success, update_ui=False)

        return outcome

    async def _on_provider_secret_change(self, key: str, value: str) -> bool:
        succeeded = await self.application.persist_provider_secret_change(key, value)
        if not succeeded:
            return False
        provider = {
            "deepgram_api_key": "deepgram",
            "gemini_api_key": "gemini",
            "elevenlabs_scribe_api_key": "elevenlabs_scribe",
            "soniox_api_key": "soniox",
            "openrouter_api_key": "openrouter",
            "openai_api_key": "openai",
            "deepseek_api_key": "deepseek",
            "alibaba_api_key_beijing": "alibaba_beijing",
            "alibaba_api_key_singapore": "alibaba_singapore",
        }.get(key)
        if provider in {
            "deepgram",
            "gemini",
            "elevenlabs_scribe",
            "soniox",
            "alibaba_beijing",
            "alibaba_singapore",
        }:
            if provider in ("deepgram", "gemini", "elevenlabs_scribe"):
                if self._is_self_rolling():
                    self.view_dashboard.set_stt_needs_key(
                        not self._rolling_member_verified(), update_ui=False
                    )
                else:
                    self.view_dashboard.set_stt_needs_key(True, update_ui=False)
            else:
                self.view_dashboard.set_stt_needs_key(True, update_ui=False)
        if provider in {
            "openrouter",
            "openai",
            "deepseek",
            "alibaba_beijing",
            "alibaba_singapore",
        }:
            self.view_dashboard.set_translation_needs_key(True, update_ui=False)
        peer_tag = self._peer_api_key_provider_tag()
        if provider is not None and (
            provider == peer_tag
            or (
                peer_tag == "rolling_free"
                and provider in ("deepgram", "gemini", "elevenlabs_scribe")
            )
        ):
            if peer_tag == "rolling_free":
                self.view_dashboard.set_peer_needs_key(
                    not self._rolling_member_verified(), update_ui=False
                )
            else:
                self.view_dashboard.set_peer_needs_key(True, update_ui=False)
        return True

    def _on_secret_cleared(self, key: str) -> None:
        """Reset verification status when API key is cleared."""
        # Map secret key name to provider name
        key_to_provider = {
            "deepgram_api_key": "deepgram",
            "gemini_api_key": "gemini",
            "elevenlabs_scribe_api_key": "elevenlabs_scribe",
            "soniox_api_key": "soniox",
            "openrouter_api_key": "openrouter",
            "openai_api_key": "openai",
            "deepseek_api_key": "deepseek",
            "alibaba_api_key": "alibaba_beijing",  # Use beijing as default
            "alibaba_api_key_beijing": "alibaba_beijing",
            "alibaba_api_key_singapore": "alibaba_singapore",
        }
        provider = key_to_provider.get(key)
        if provider:
            self.application.clear_provider_verification(provider)

            # Update dashboard needs_key flag
            if provider in (
                "deepgram",
                "gemini",
                "elevenlabs_scribe",
                "soniox",
                "alibaba_beijing",
                "alibaba_singapore",
            ):
                if provider in ("deepgram", "gemini", "elevenlabs_scribe"):
                    if self._is_self_rolling():
                        self.view_dashboard.set_stt_needs_key(
                            not self._rolling_member_verified(), update_ui=False
                        )
                    else:
                        self.view_dashboard.set_stt_needs_key(True, update_ui=False)
                else:
                    self.view_dashboard.set_stt_needs_key(True, update_ui=False)
            if provider in (
                "openrouter",
                "openai",
                "deepseek",
                "alibaba_beijing",
                "alibaba_singapore",
            ):
                self.view_dashboard.set_translation_needs_key(True, update_ui=False)
            peer_tag = self._peer_api_key_provider_tag()
            if provider == peer_tag or (
                peer_tag == "rolling_free"
                and provider in ("deepgram", "gemini", "elevenlabs_scribe")
            ):
                if peer_tag == "rolling_free":
                    self.view_dashboard.set_peer_needs_key(
                        not self._rolling_member_verified(), update_ui=False
                    )
                else:
                    self.view_dashboard.set_peer_needs_key(True, update_ui=False)

    def _show_snackbar(self, message: str, bgcolor, duration: int = 4000) -> None:
        """Show a snackbar above the bottom nav."""
        snackbar = ft.SnackBar(
            ft.Text(message, size=18, color=COLOR_ON_ACCENT),
            bgcolor=bgcolor,
            duration=duration,
            behavior=ft.SnackBarBehavior.FLOATING,
            elevation=0,
            margin=ft.Margin.only(bottom=90),
            padding=20,
        )
        self._mark_launch_high_priority_feedback_shown("snackbar", snackbar)
        self.page.show_dialog(snackbar)

    def show_snackbar(self, message: str, bgcolor) -> None:
        self._show_snackbar(message, bgcolor)

    def on_error_presented(self, text: str, diagnostic_id: str) -> None:
        view = getattr(self, "view_agent", None)
        if view is None or getattr(self, "_shutting_down", False):
            return
        now = time.monotonic()
        last = getattr(self, "_last_agent_error_snackbar", None)
        if last is not None and last[0] == text and now - last[1] < AGENT_ERROR_SNACKBAR_REPEAT_S:
            return
        self._last_agent_error_snackbar = (text, now)

        def _ask(_event) -> None:  # noqa: ANN001
            with contextlib.suppress(Exception):
                self.page.pop_dialog()
            self._open_agent_tab()
            view.ask_about_error(text, diagnostic_id)

        snackbar = self._build_agent_error_snackbar(text, _ask)
        self._mark_launch_high_priority_feedback_shown("snackbar", snackbar)
        self.page.show_dialog(snackbar)

    def _build_agent_error_snackbar(self, text: str, on_click) -> ft.SnackBar:  # noqa: ANN001
        return ft.SnackBar(
            content=ft.Row(
                controls=[
                    ft.Text(
                        text,
                        size=18,
                        color=COLOR_ON_ACCENT,
                        font_family=font_for_language(get_locale()),
                        expand=True,
                    ),
                    ft.TextButton(
                        content=t("agent_chat.ask_puri"),
                        on_click=on_click,
                        style=ft.ButtonStyle(
                            color=COLOR_ON_ACCENT,
                            text_style=text_style(size=18),
                            overlay_color=COLOR_PRIMARY,
                        ),
                    ),
                ],
                alignment=ft.MainAxisAlignment.START,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=12,
            ),
            bgcolor=ft.Colors.RED_400,
            duration=AGENT_ERROR_SNACKBAR_DURATION_MS,
            behavior=ft.SnackBarBehavior.FLOATING,
            elevation=0,
            margin=ft.Margin.only(bottom=90),
            padding=ft.Padding.only(left=20, top=12, right=12, bottom=12),
        )

    def clear_managed_auth_pending_state(self) -> None:
        self.application.clear_managed_auth_pending_state()

    def get_event_language_codes(self) -> tuple[str | None, str | None]:
        return self.application.get_event_language_codes()

    def is_event_translation_enabled(self) -> bool:
        return self.application.state().translation_enabled

    def get_event_stt_state(self) -> object | None:
        return self.application.state().stt_state

    def on_github_star_translation_success(self) -> None:
        self.application.schedule_github_star_prompt_translation_success_observed()

    def _schedule_app_active_day_report(self) -> None:
        self._telemetry_reporting_owner().schedule_app_active_day_report()

    def _sync_telemetry_settings_view(self, settings) -> None:
        view_settings = getattr(self, "view_settings", None)
        sync_telemetry = (
            getattr(view_settings, "sync_telemetry_settings", None)
            if view_settings is not None
            else None
        )
        if callable(sync_telemetry):
            sync_telemetry(settings)

    def _telemetry_reporting_owner(self) -> TelemetryReportingOwner:
        owner = getattr(self, "_telemetry_reporting", None)
        if owner is None:
            owner = TelemetryReportingOwner(
                self.application,
                run_background=self._run_page_task,
                queue_settings_mutation=self._queue_settings_mutation_task,
                is_shutting_down=lambda: getattr(self, "_shutting_down", False),
                sync_telemetry=self._sync_telemetry_settings_view,
            )
            self._telemetry_reporting = owner
        return owner

    def on_overlay_state_changed(
        self,
        *,
        state: str,
        failure_reason: str | None = None,
    ) -> None:
        self.overlay_state = state
        self.overlay_failure_reason = failure_reason
        self._sync_settings_overlay_runtime_state()
        self.refresh_overlay_peer_contract()


async def main_gui(
    page: ft.Page,
    *,
    config_path,
    application_factory: UiApplicationFactoryPort,
    debug_ui_preview: bool = False,
    runtime_logging_sinks=None,
    vrchat_osc_presence=None,
):
    app = TranslatorApp(
        page,
        config_path=config_path,
        application_factory=application_factory,
        debug_ui_preview=debug_ui_preview,
        runtime_logging_sinks=runtime_logging_sinks,
        vrchat_osc_presence=vrchat_osc_presence,
    )
    page.on_disconnect = app._on_page_lifecycle_end
    page.on_close = app._on_page_lifecycle_end
    try:
        app._window_preparation_diagnostics = await _prepare_and_show_main_window(page)
        await app.application.start()
    except BaseException as primary:
        try:
            await app.shutdown()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            app._startup_cleanup_diagnostics = _ui_failure("startup_cleanup", exc)
            diagnostics = exception_diagnostics(
                primary,
                component="ui_application",
                operation="gui_startup",
                code="ui_boundary_failed",
            )
            primary.failure_diagnostics = replace(
                diagnostics,
                causes=(*diagnostics.causes, app._startup_cleanup_diagnostics),
            )
        raise
    app.schedule_after_launch_tasks()


async def _check_and_notify_update(
    page: ft.Page,
    *,
    load_update_info,
    on_launch_snackbar_shown: Callable[[ft.SnackBar], None],
) -> ErrorDiagnostics | None:
    """Check for updates and show notification as a toast."""
    try:
        update_info = await load_update_info()
        if update_info is None:
            return

        def _open_download(_e):
            webbrowser.open(update_info.download_url)
            snackbar.open = False
            page.update()

        snackbar = ft.SnackBar(
            content=ft.Row(
                controls=[
                    ft.Icon(
                        icon=ft.Icons.SYSTEM_UPDATE,
                        color=COLOR_ON_ACCENT,
                        size=28,
                    ),
                    ft.Text(
                        t("update.available", version=update_info.version),
                        color=COLOR_ON_ACCENT,
                        size=18,
                        font_family=font_for_language(get_locale()),
                        expand=True,
                    ),
                    ft.TextButton(
                        content=t("update.download"),
                        on_click=_open_download,
                        style=ft.ButtonStyle(
                            color=COLOR_ON_ACCENT,
                            text_style=text_style(size=18),
                            overlay_color=COLOR_PRIMARY,
                        ),
                    ),
                ],
                alignment=ft.MainAxisAlignment.START,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=12,
            ),
            bgcolor=COLOR_SUCCESS,
            behavior=ft.SnackBarBehavior.FLOATING,
            elevation=0,
            margin=ft.Margin.only(bottom=90),
            padding=20,
            duration=30000,  # 30초
            show_close_icon=True,
            close_icon_color=COLOR_ON_ACCENT,
        )
        page.show_dialog(snackbar)
        on_launch_snackbar_shown(snackbar)

    except Exception as exc:
        diagnostics = getattr(exc, "failure_diagnostics", None)
        if isinstance(diagnostics, ErrorDiagnostics):
            return diagnostics
        return _ui_failure("update_notification", exc)


def _chatgpt_failure_message_key(failure_code: str | None) -> str:
    if failure_code == "access_denied":
        return "chatgpt_auth.error.access_denied"
    if failure_code == "plan_scope_missing":
        return "chatgpt_auth.error.plan_not_enabled"
    if failure_code == "timeout":
        return "chatgpt_auth.error.timeout"
    if failure_code == "loopback_unavailable":
        return "chatgpt_auth.error.loopback_unavailable"
    if failure_code == "invalid_grant":
        return "chatgpt_auth.error.invalid_grant"
    return "chatgpt_auth.error.retry"
