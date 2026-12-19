from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import flet as ft

from puripuly_heart.app.ports.chatgpt_account import ChatGptAccountSnapshot
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.ports.settings_secrets import SettingsSecretsPort
from puripuly_heart.app.ports.settings_view import (
    GeneralSettingsSnapshot,
    ImmediateSettingsIntent,
    OpenRouterPkceTarget,
    OverlaySettingsSnapshot,
    PhotoStatusSnapshot,
    PromptApplyIntent,
    PromptSettingsSnapshot,
    ProviderApplyIntent,
    ProviderSettingsSnapshot,
)
from puripuly_heart.app.ports.ui_presentation import SettingsRenderResult
from puripuly_heart.ui.gpu_device import GpuDeviceOption


@dataclass(frozen=True, slots=True)
class SettingsSurfaceIntents:
    settings_changed: Callable[[ImmediateSettingsIntent], None]
    show_snackbar: Callable[[str, str], None]
    runtime_log_basic: Callable[..., None] | None = None
    open_api_keys_guide: Callable[[], None] | None = None


@dataclass(frozen=True, slots=True)
class SettingsChatGptIntents:
    account_snapshot: Callable[[], ChatGptAccountSnapshot]
    connect: Callable[[], None]
    sign_out: Callable[[], None]
    open_usage: Callable[[], None]


@dataclass(frozen=True, slots=True)
class SettingsProviderIntents:
    providers_changed: Callable[[], None]
    request_openrouter_pkce: Callable[[OpenRouterPkceTarget], None]
    verify_api_key: Callable[[str, str], Awaitable[ProviderCredentialVerificationOutcome]]
    provider_secret_change: Callable[[str, str], object]
    secret_cleared: Callable[[str], None]
    local_llm_secret_changed: Callable[[], None]
    gpu_discovery_requested: Callable[[], object]
    settings_secrets: SettingsSecretsPort
    custom_stt_secret_changed: Callable[[], None] | None = None
    chatgpt: SettingsChatGptIntents | None = None
    open_model_assets: Callable[[str | None], None] | None = None


@dataclass(frozen=True, slots=True)
class SettingsGeneralIntents:
    start_audio_test: Callable[[], None]
    telemetry_enabled_change: Callable[[bool], None]
    list_loopback_capture_options: Callable[[], object]
    list_loopback_process_options: Callable[[], object]
    list_loopback_device_options: Callable[[], object]
    current_loopback_capture_option: Callable[[], str]
    apply_loopback_capture_option: Callable[[str], None]
    loopback_capture_summary: Callable[[], str]
    osc_effective_ports: Callable[[], tuple[int | None, int | None]] | None = None
    photo_status: Callable[[], Awaitable[PhotoStatusSnapshot]] | None = None
    test_photo_coordinates: Callable[[], Awaitable[str]] | None = None
    save_photo_key: Callable[[str, str], None] | None = None


@dataclass(frozen=True, slots=True)
class SettingsPromptIntents:
    prompt_apply_settings: Callable[[PromptApplyIntent], None]
    pending_prompt_changed: Callable[[PromptApplyIntent], None] | None = None


@dataclass(frozen=True, slots=True)
class SettingsOverlayIntents:
    desktop_overlay_lock_change: Callable[[bool], None]
    desktop_overlay_size_change: Callable[[str], None]
    desktop_overlay_recovery_action: Callable[[str], None]
    desktop_overlay_position_reset: Callable[[Callable[[bool], None]], None]
    open_agent: Callable[[], None]
    calibration_begin: Callable[[], object] | None = None
    calibration_change: Callable[[str, object], object] | None = None
    calibration_apply: Callable[[], object] | None = None
    calibration_cancel: Callable[[], object] | None = None


class SettingsIntentConsumer(Protocol):
    def bind_settings_intents(
        self,
        *,
        surface: SettingsSurfaceIntents,
        provider: SettingsProviderIntents,
        general: SettingsGeneralIntents,
        prompt: SettingsPromptIntents,
        overlay: SettingsOverlayIntents,
    ) -> None: ...


class SettingsProviderStateSink(Protocol):
    has_provider_changes: bool

    def load_from_settings(
        self,
        *,
        provider: ProviderSettingsSnapshot,
        general: GeneralSettingsSnapshot,
        prompt: PromptSettingsSnapshot,
        overlay: OverlaySettingsSnapshot,
        config_path: Path,
        preserve_custom_vocab_draft: bool = False,
    ) -> SettingsRenderResult: ...

    def refresh_after_openrouter_pkce_success(
        self,
        *,
        provider: ProviderSettingsSnapshot,
        prompt: PromptSettingsSnapshot,
        config_path: Path,
    ) -> SettingsRenderResult: ...

    def set_managed_key_state(
        self,
        *,
        visible: bool,
        remaining_percent: int | None = None,
    ) -> None: ...

    def set_managed_trial_usage_state(
        self,
        *,
        visible: bool,
        remaining_percent: int | None = None,
    ) -> None: ...

    def set_gpu_devices(
        self,
        *,
        devices: tuple[GpuDeviceOption, ...] | None = None,
        llm_devices: tuple[GpuDeviceOption, ...] | None = None,
    ) -> None: ...

    def acknowledge_provider_apply_settings(self, intent: ProviderApplyIntent) -> None: ...

    def apply_locale(self) -> None: ...


class SettingsApiSlotProvider(Protocol):
    def self_stt_control(self) -> ft.Control: ...

    def peer_stt_control(self) -> ft.Control: ...

    def translation_provider_control(self) -> ft.Control: ...

    def translation_connection_control(self) -> ft.Control: ...

    def http_extension_control(self) -> ft.Control: ...

    def cloud_free_tier_control(self) -> ft.Control: ...

    def speaker_diarization_control(self) -> ft.Control: ...

    def gpu_device_control(self) -> ft.Control: ...

    def gpu_llm_control(self) -> ft.Control: ...

    def model_assets_control(self) -> ft.Control: ...

    def local_llm_connection_control(self) -> ft.Control: ...

    def custom_stt_connection_control(self) -> ft.Control: ...

    def managed_key_control(self) -> ft.Control: ...

    def api_keys_control(self) -> ft.Control: ...


@dataclass(frozen=True, slots=True)
class SettingsApiSurfaceSlots:
    self_stt: ft.Control
    peer_stt: ft.Control
    translation_provider: ft.Control
    translation_connection: ft.Control
    cloud_free_tier: ft.Control
    speaker_diarization: ft.Control
    gpu_device: ft.Control
    gpu_llm: ft.Control
    model_assets: ft.Control
    local_llm_connection: ft.Control
    custom_stt_connection: ft.Control
    managed_key: ft.Control
    api_keys: ft.Control
    http_extension: ft.Control | None = None
    chatgpt_account: ft.Control | None = None
    custom_vocabulary: ft.Control | None = None
    peer_expected_language: ft.Control | None = None
    system_prompt: ft.Control | None = None

    @classmethod
    def from_slot_provider(cls, provider: SettingsApiSlotProvider) -> SettingsApiSurfaceSlots:
        extension_factory = getattr(provider, "http_extension_control", None)
        chatgpt_factory = getattr(provider, "chatgpt_account_control", None)
        return cls(
            self_stt=provider.self_stt_control(),
            peer_stt=provider.peer_stt_control(),
            translation_provider=provider.translation_provider_control(),
            translation_connection=provider.translation_connection_control(),
            cloud_free_tier=provider.cloud_free_tier_control(),
            speaker_diarization=provider.speaker_diarization_control(),
            gpu_device=provider.gpu_device_control(),
            gpu_llm=provider.gpu_llm_control(),
            model_assets=provider.model_assets_control(),
            local_llm_connection=provider.local_llm_connection_control(),
            custom_stt_connection=provider.custom_stt_connection_control(),
            managed_key=provider.managed_key_control(),
            api_keys=provider.api_keys_control(),
            http_extension=(extension_factory() if callable(extension_factory) else None),
            chatgpt_account=(chatgpt_factory() if callable(chatgpt_factory) else None),
        )


@dataclass(frozen=True, slots=True)
class SettingsApiSurfaceRegions:
    rows: tuple[ft.Control, ...]
    provider_row: ft.Container
    provider_controls: ft.Row
    translation_connection_row: ft.Container
    translation_connection_controls: ft.Row
    gpu_device_row: ft.Container
    gpu_device_controls: ft.Row


@dataclass(frozen=True, slots=True)
class SettingsGeneralSurfaceSlots:
    ui: ft.Control
    chatbox_source: ft.Control
    audio_host_api: ft.Control
    microphone: ft.Control
    loopback: ft.Control
    audio_test: ft.Control
    self_vad: ft.Control
    peer_vad: ft.Control
    clipboard_auto_translate: ft.Control
    vrchat_mic_intercept: ft.Control
    telemetry_enabled: ft.Control
    activation_notice: ft.Control
    activation_notice_middle: ft.Control
    activation_notice_trailing: ft.Control


@dataclass(frozen=True, slots=True)
class SettingsPhotoSurfaceSlots:
    enabled: ft.Control
    model: ft.Control
    route: ft.Control
    remaining: ft.Control
    delete_translated: ft.Control
    gemini_fallback: ft.Control | None = None
    chatgpt_account: ft.Control | None = None
    openai_key: ft.Control | None = None
    gemini_key: ft.Control | None = None
    custom_server: ft.Control | None = None


@dataclass(frozen=True, slots=True)
class SettingsOverlaySurfaceSlots:
    overlay_target: ft.Control
    overlay_translation: ft.Control
    overlay_peer_original: ft.Control
    anchor: ft.Control
    distance: ft.Control
    offset_x: ft.Control
    offset_y: ft.Control
    text_scale: ft.Control
    vr_reset: ft.Control
    vr_readings: ft.Control
    desktop_size: ft.Control
    desktop_lock: ft.Control
    desktop_background_alpha: ft.Control
    desktop_swap_caption_languages: ft.Control
    desktop_readings: ft.Control
    desktop_reset: ft.Control
    desktop_status: ft.Control
    desktop_status_trailing: ft.Control


@dataclass(frozen=True, slots=True)
class SettingsGeneralSurfaceRegions:
    rows: tuple[ft.Control, ...]
    audio_rows: tuple[ft.Control, ...]
    primary_row: ft.Container
    audio_row: ft.Container
    vad_row: ft.Container
    clipboard_row: ft.Container
    activation_notice_row: ft.Container
    primary_row_placeholder: ft.Control


@dataclass(frozen=True, slots=True)
class SettingsPhotoSurfaceRegions:
    rows: tuple[ft.Control, ...]


@dataclass(frozen=True, slots=True)
class SettingsOverlaySurfaceRegions:
    rows: tuple[ft.Control, ...]
    target_row: ft.Container
    vr_rows: tuple[ft.Container, ...]
    desktop_rows: tuple[ft.Container, ...]
    desktop_controls_row: ft.Container
    recovery_row: ft.Container
    recovery_row_placeholder: ft.Control


__all__ = [
    "SettingsApiSlotProvider",
    "SettingsApiSurfaceRegions",
    "SettingsApiSurfaceSlots",
    "SettingsGeneralIntents",
    "SettingsGeneralSurfaceRegions",
    "SettingsGeneralSurfaceSlots",
    "SettingsIntentConsumer",
    "SettingsOverlayIntents",
    "SettingsOverlaySurfaceRegions",
    "SettingsOverlaySurfaceSlots",
    "SettingsPhotoSurfaceRegions",
    "SettingsPhotoSurfaceSlots",
    "SettingsPromptIntents",
    "SettingsChatGptIntents",
    "SettingsProviderIntents",
    "SettingsProviderStateSink",
    "SettingsSurfaceIntents",
]
