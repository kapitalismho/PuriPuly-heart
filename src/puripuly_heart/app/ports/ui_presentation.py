from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from puripuly_heart.app.ports.settings_view import (
    GeneralSettingsSnapshot,
    OverlaySettingsSnapshot,
    PromptSettingsSnapshot,
    ProviderSettingsSnapshot,
)
from puripuly_heart.app.ports.ui_models import (
    ManagedGemmaDashboardNotice,
    OscControlPresentationState,
    OverlayPeerPresentationState,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.readings import ReadingService
from puripuly_heart.core.runtime.output import UIEventBridgePort as OutputEventBridgePort
from puripuly_heart.domain.models import Transcript


class UIEventBridgePort(OutputEventBridgePort, Protocol):
    def refresh_readings(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SettingsRenderResult:
    loaded: bool
    diagnostics: ErrorDiagnostics | None = None
    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = ()
    secondary_omitted_count: int = 0

    def __post_init__(self) -> None:
        excess = max(0, len(self.secondary_diagnostics) - 4)
        if excess:
            object.__setattr__(self, "secondary_diagnostics", self.secondary_diagnostics[:4])
            object.__setattr__(
                self, "secondary_omitted_count", self.secondary_omitted_count + excess
            )


class UiPresentationPort(Protocol):
    @property
    def mic_final_sink(self) -> Callable[[Transcript], None] | None: ...

    @property
    def debug_ui_preview(self) -> bool: ...

    def refresh_overlay_peer_contract(
        self,
        state: OverlayPeerPresentationState | None,
    ) -> None: ...

    def apply_locale(self) -> None: ...

    def set_locale(self, locale: str) -> None: ...

    def current_locale(self) -> str: ...

    def available_locales(self) -> tuple[str, ...]: ...

    def localize(self, message_key: str, **message_kwargs: object) -> str: ...

    def show_message(
        self, message_key: str, *, is_error: bool = False, **message_kwargs: object
    ) -> None: ...

    def bind_conversation_history(self, runtime_logging: object) -> None: ...

    def schedule_task(self, coroutine_factory: object, *args: object) -> bool: ...

    def create_ui_event_bridge(
        self,
        *,
        event_queue: object,
        runtime_logging: object,
        reading_service: ReadingService | None = None,
    ) -> UIEventBridgePort: ...

    def set_dashboard_translation_enabled(self, enabled: bool) -> None: ...

    def set_dashboard_stt_enabled(self, enabled: bool) -> None: ...

    def set_dashboard_capture_status(self, status: str) -> None: ...

    def set_dashboard_translation_needs_key(self, needs_key: bool) -> None: ...

    def set_dashboard_stt_needs_key(self, needs_key: bool) -> None: ...

    def set_dashboard_peer_needs_key(self, needs_key: bool) -> None: ...

    def set_dashboard_launch_input_hint(self, *, first_launch: bool) -> None: ...

    def dashboard_translation_enabled(self) -> bool: ...

    def set_dashboard_managed_auth_pending(self, pending: bool) -> None: ...

    def set_dashboard_gpu_state(
        self,
        *,
        devices: tuple[object, ...],
        state: str,
        progress_percent: int | None,
        notice: object | None,
        publish_notice: bool,
    ) -> None: ...

    def set_dashboard_llm_gpu_devices(self, *, devices: tuple[object, ...]) -> None: ...

    def set_dashboard_local_stt_notice(
        self,
        *,
        status: str | None,
        model_id: str | None,
        percent: int | None,
        starting: bool,
    ) -> None: ...

    def set_dashboard_managed_gemma_notice(
        self,
        notice: ManagedGemmaDashboardNotice | None,
    ) -> None: ...

    def set_dashboard_translation_starting(self, starting: bool) -> None: ...

    def set_dashboard_vrchat_osc_notice(self, active: bool) -> None: ...

    def set_dashboard_overlay_session_fallback_notice(self, active: bool) -> None: ...

    def set_dashboard_languages(
        self,
        *,
        source_language: str,
        target_language: str,
        peer_source_language: str,
        peer_target_language: str,
        peer_source_mode: str,
        recent_source_languages: list[str],
        recent_target_languages: list[str],
        peer_auto_detect_available: bool,
        self_secondary_source_language_codes: frozenset[str],
        secondary_target_language: str = "",
        secondary_source_language: str = "",
    ) -> None: ...

    def project_osc_control_state(self, state: OscControlPresentationState) -> None: ...

    def render_settings(
        self,
        *,
        provider: ProviderSettingsSnapshot,
        general: GeneralSettingsSnapshot,
        prompt: PromptSettingsSnapshot,
        overlay: OverlaySettingsSnapshot,
        config_path: Path,
        preserve_custom_vocab_draft: bool = False,
    ) -> SettingsRenderResult: ...

    def refresh_settings_after_openrouter_pkce_success(
        self,
        *,
        provider: ProviderSettingsSnapshot,
        prompt: PromptSettingsSnapshot,
        config_path: Path,
    ) -> SettingsRenderResult: ...

    def set_settings_overlay_calibration(self, calibration: object) -> None: ...

    def refresh_settings_loopback_capture_target(
        self, general: GeneralSettingsSnapshot
    ) -> None: ...

    def set_settings_managed_key_state(
        self,
        *,
        visible: bool,
        remaining_percent: int | None,
    ) -> None: ...

    def add_history_entry(self, *args: Any, **kwargs: Any) -> None: ...

    def get_event_language_codes(self) -> tuple[str | None, str | None]: ...

    def is_event_translation_enabled(self) -> bool: ...

    def get_event_stt_state(self) -> object | None: ...

    def clear_managed_auth_pending_state(self) -> None: ...

    def show_snackbar(self, *args: Any, **kwargs: Any) -> None: ...

    def on_github_star_translation_success(self) -> None: ...

    def on_overlay_state_changed(self, **kwargs: Any) -> None: ...

    def on_desktop_overlay_state_changed(self, *args: Any, **kwargs: Any) -> None: ...

    def show_qq_managed_auth_dialog(self) -> bool: ...

    def show_founder_letter_dialog(self) -> bool: ...

    async def close_after_launch_tasks(self) -> None: ...

    async def close_github_star_prompt_runtime(self) -> None: ...

    async def close_oauth_runtime(self) -> None: ...


__all__ = ["UIEventBridgePort", "UiPresentationPort"]
