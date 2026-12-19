"""Settings view - Bento grid layout with SegmentedButton providers."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import logging
import math
import re
from dataclasses import dataclass, fields, replace
from pathlib import Path
from time import monotonic
from typing import Awaitable, Callable, Mapping

import flet as ft

from puripuly_heart.app.control_presentation import setting_value_text
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.ports.settings_secrets import (
    SettingsSecretKey,
    SettingsSecretLoadResult,
    SettingsSecretMutation,
    SettingsSecretSnapshot,
    SettingsSecretsPort,
)
from puripuly_heart.app.ports.settings_view import (
    READING_SETTINGS,
    ActivationNoticeSettingsIntent,
    AudioInputSettingsIntent,
    AudioSettingsIntent,
    ChatboxSourceFormatSettingsIntent,
    ChatboxSourceSettingsIntent,
    ClipboardSettingsIntent,
    CloudFreeTierProvidersEdit,
    CustomSttEndpointEdit,
    CustomSttExtraEdit,
    CustomSttModelEdit,
    CustomSttRealtimeProfileEdit,
    CustomVocabularySettingsIntent,
    DesktopAudioOutputSettingsIntent,
    DesktopOverlayBackgroundAlphaIntent,
    DesktopOverlayPositionResetIntent,
    DesktopOverlaySizeIntent,
    DesktopOverlaySwapCaptionLanguagesIntent,
    GeneralSettingsSnapshot,
    ImmediateSettingsIntent,
    LlmGpuDeviceEdit,
    LocaleSettingsIntent,
    LocalLlmBaseUrlEdit,
    LocalLlmExtraBodyEdit,
    LocalLlmModelEdit,
    OpenRouterPkceTarget,
    OscConnectionSettingsIntent,
    OverlayCalibrationSettingsIntent,
    OverlayCalibrationSnapshot,
    OverlayPeerOriginalSettingsIntent,
    OverlaySettingsSnapshot,
    OverlayTargetSettingsIntent,
    OverlayTranslationSettingsIntent,
    PeerExpectedLanguagesIntent,
    PeerSttProviderEdit,
    PeerVadSpeechThresholdIntent,
    PeerVoiceRouteEdit,
    PhotoDeleteTranslatedSettingsIntent,
    PhotoEnabledSettingsIntent,
    PhotoGeminiFallbackSettingsIntent,
    PhotoRouteSettingsIntent,
    PhotoServerSettingsIntent,
    PhotoStatusSnapshot,
    PromptApplyIntent,
    PromptSettingsSnapshot,
    ProviderApplyIntent,
    ProviderSettingsEdit,
    ProviderSettingsSnapshot,
    QwenBeijingApiHostEdit,
    QwenRegionEdit,
    QwenSingaporeApiHostEdit,
    ReadingSettingsIntent,
    ScribeSpeakerDiarizationEdit,
    SelfSttProviderEdit,
    SelfVadSettingsIntent,
    SelfVoiceRouteEdit,
    SonioxSpeakerDiarizationEdit,
    SttGpuDeviceEdit,
    SystemPromptEdit,
    TranslationHttpExtensionEdit,
    TranslationSelectionEdit,
    TranslationSelectionSnapshot,
    VoiceInputSettingsIntent,
    VrcMicInterceptSettingsIntent,
)
from puripuly_heart.app.ports.ui_models import OscControlPresentationState
from puripuly_heart.app.ports.ui_presentation import SettingsRenderResult
from puripuly_heart.app.services.http_extension_registry import (
    HttpExtensionRegistryService,
)
from puripuly_heart.app.services.local_asr.local_asr_selection import (
    local_asr_uses_kanaria_hotwords,
    resolve_local_asr_selection,
)
from puripuly_heart.config.alibaba_connection import workspace_api_host_region
from puripuly_heart.config.desktop_overlay_values import (
    DESKTOP_FLET_DEFAULT_BACKGROUND_ALPHA,
    DESKTOP_FLET_SIZE_PRESET_DISPLAY_ORDER,
    DESKTOP_FLET_SIZE_PRESET_ORDER,
)
from puripuly_heart.config.llm_profiles import (
    profile_for_alias,
)
from puripuly_heart.config.overlay_calibration import (
    OVERLAY_CALIBRATION_ANCHORS,
    OverlayCalibration,
)
from puripuly_heart.config.photo_server import (
    PHOTO_COORDINATES,
    parse_photo_extra_body,
    photo_endpoint,
)
from puripuly_heart.config.prompts import load_prompt_for_provider
from puripuly_heart.config.provider_values import (
    CLOUD_FREE_TIER_STT_PROVIDERS,
    CUSTOM_STT_REALTIME_PROFILES,
    LOCAL_GPU_PROVIDERS,
    LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS,
    LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS,
    MAX_CUSTOM_VOCAB_TERMS,
    LLMProviderName,
    OpenRouterCredentialSource,
    OpenRouterLLMModel,
    OpenRouterSelectionAlias,
    QwenRegion,
    STTProviderName,
    display_stt_provider,
    is_custom_stt_provider,
    is_qwen_cloud_stt_provider,
    normalize_cloud_free_tier_providers,
    normalize_local_llm_base_url,
    parse_openrouter_llm_model,
)
from puripuly_heart.config.resolved import (
    OVERLAY_TARGET_DESKTOP,
    OVERLAY_TARGET_STEAMVR,
    VAD_ONSET_MAX,
    VAD_ONSET_MIN,
)
from puripuly_heart.config.settings_vnext.schema import PHOTO_GEMINI_FALLBACKS, PHOTO_ROUTES
from puripuly_heart.config.translation_values import (
    ASR_LLM_VOICE_ROUTE,
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    MANAGED_GEMMA_MODELS,
    TranslationConnection,
    TranslationModel,
    default_translation_connection,
    provider_llm_for_translation,
    supported_translation_connections,
)
from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    chatbox_output_mode,
)
from puripuly_heart.core.diagnostics import exception_diagnostics
from puripuly_heart.core.http_extensions import http_extension_secret_key
from puripuly_heart.core.language import get_stt_compatibility_warning
from puripuly_heart.core.photo.coordinates import inferred_coordinates
from puripuly_heart.core.photo.protocol import GEMINI_PHOTO_DAILY_LIMIT
from puripuly_heart.core.stt.custom import (
    CustomSTTConfigurationError,
    normalize_custom_stt_extra,
)
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.managed_trial_usage_bar import ManagedTrialUsageBar
from puripuly_heart.ui.components.settings import (
    ApiKeyField,
    AudioSettings,
    ChatboxFormatModal,
    CustomVocabularyTagEditor,
    LanguageHintEditor,
    OptionItem,
    OscConnectionModal,
    PromptEditor,
    SettingsModal,
    SettingsUnitCard,
)
from puripuly_heart.ui.components.settings.api_key_field import (
    PasswordRevealButton,
    set_credential_visibility,
)
from puripuly_heart.ui.components.settings.api_key_verification_controller import (
    CompletionHandler,
)
from puripuly_heart.ui.components.settings.card_kit import SettingsCardKit
from puripuly_heart.ui.components.settings.presets_panel import PresetsPanel
from puripuly_heart.ui.components.settings.source_sharing_panel import SourceSharingPanel
from puripuly_heart.ui.components.settings.voice_control_panel import VoiceControlPanel
from puripuly_heart.ui.components.settings_hub import SettingsCategory, SettingsHubShell
from puripuly_heart.ui.components.shared_card_wrapper import SharedCardWrapper
from puripuly_heart.ui.flet_runtime import (
    is_control_mounted,
    is_hover_active,
    update_control_if_mounted,
)
from puripuly_heart.ui.fonts import TypeFace, font_for_language, locale_body_letter_spacing
from puripuly_heart.ui.gpu_device import GpuDeviceOption
from puripuly_heart.ui.i18n import (
    available_locales,
    get_locale,
    language_name,
    locale_label,
    provider_label,
    t,
)
from puripuly_heart.ui.overlay_peer_contract import OverlayPeerConsumerContract
from puripuly_heart.ui.presets import PresetController
from puripuly_heart.ui.settings.contract import (
    SettingsApiSurfaceSlots,
    SettingsChatGptIntents,
    SettingsGeneralIntents,
    SettingsGeneralSurfaceSlots,
    SettingsOverlayIntents,
    SettingsOverlaySurfaceSlots,
    SettingsPhotoSurfaceSlots,
    SettingsPromptIntents,
    SettingsProviderIntents,
    SettingsSurfaceIntents,
)
from puripuly_heart.ui.settings.renderer import (
    SETTINGS_ROW_SPACING,
    compose_settings_api_surface,
    compose_settings_general_surface,
    compose_settings_overlay_surface,
    compose_settings_photo_surface,
    compose_settings_triple_row,
)
from puripuly_heart.ui.theme import (
    COLOR_DIVIDER,
    COLOR_ERROR,
    COLOR_NEUTRAL_DARK,
    COLOR_ON_ACCENT,
    COLOR_ON_BACKGROUND,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_WARNING,
    secondary_text_button_style,
    text_field_outline_border,
    text_style,
)

logger = logging.getLogger(__name__)
_DRAFT_PROVIDER_FIELDS: dict[type, str] = {
    SelfSttProviderEdit: "stt_provider",
    PeerSttProviderEdit: "peer_stt_provider",
    SelfVoiceRouteEdit: "self_voice_route",
    PeerVoiceRouteEdit: "peer_voice_route",
    CloudFreeTierProvidersEdit: "cloud_free_tier_providers",
    SonioxSpeakerDiarizationEdit: "soniox_speaker_diarization_enabled",
    ScribeSpeakerDiarizationEdit: "scribe_speaker_diarization_enabled",
    SttGpuDeviceEdit: "stt_gpu_device_id",
    QwenRegionEdit: "qwen_region",
    QwenBeijingApiHostEdit: "qwen_api_host_beijing",
    QwenSingaporeApiHostEdit: "qwen_api_host_singapore",
    LocalLlmBaseUrlEdit: "local_llm_base_url",
    LocalLlmModelEdit: "local_llm_model",
    LocalLlmExtraBodyEdit: "local_llm_extra_body_json",
    CustomSttEndpointEdit: "custom_stt_endpoint",
    CustomSttModelEdit: "custom_stt_model",
    CustomSttExtraEdit: "custom_stt_extra_json",
    CustomSttRealtimeProfileEdit: "custom_stt_realtime_profile",
    TranslationSelectionEdit: "translation",
}
_DRAFT_TRANSLATION_FIELDS: dict[type, str] = {
    LlmGpuDeviceEdit: "gpu_device_id",
    TranslationHttpExtensionEdit: "http_extension_id",
}
_SPEAKER_DIARIZATION_EDITS: dict[STTProviderName, type] = {
    STTProviderName.SONIOX: SonioxSpeakerDiarizationEdit,
    STTProviderName.ELEVENLABS_SCRIBE: ScribeSpeakerDiarizationEdit,
}


_CENTER_ALIGNMENT = ft.Alignment(0, 0)
_SETTINGS_CATEGORIES = (
    ("models", ft.Icons.TRANSLATE_ROUNDED),
    ("audio", ft.Icons.MIC_ROUNDED),
    ("overlay", ft.Icons.SUBTITLES_OUTLINED),
    ("voice", ft.Icons.GRAPHIC_EQ_ROUNDED),
    ("presets", ft.Icons.LAYERS_OUTLINED),
    ("sharing", ft.Icons.SHARE_OUTLINED),
    ("photo", ft.Icons.IMAGE_OUTLINED),
    ("general", ft.Icons.TUNE_ROUNDED),
)
_PHOTO_MODEL_ROUTES = {
    "luna": ("managed", "chatgpt", "openai"),
    "gemini": ("gemini",),
    "custom": ("custom",),
}


def _chatbox_source_label(include_source: bool, settings: GeneralSettingsSnapshot | None) -> str:
    source_format = (
        settings.chatbox_source_format if settings is not None else DEFAULT_CHATBOX_SOURCE_FORMAT
    )
    return t(f"settings.chatbox_source.{chatbox_output_mode(include_source, source_format)}")


def _photo_model_for_route(route: str) -> str:
    return route if route in {"gemini", "custom"} else "luna"


_OVERLAY_MODE_STEAMVR_COMPATIBILITY = "steamvr_compatibility"
_OVERLAY_DISTANCE_MIN = 0.5
_OVERLAY_DISTANCE_MAX = 2.0
_OVERLAY_OFFSET_STEP = 0.05
_DESKTOP_OVERLAY_BACKGROUND_ALPHA_STEP = 0.1
_OVERLAY_RESET_STAGGER_S = 0.067
_OVERLAY_RESET_CASCADE = "overlay_reset"
_OVERLAY_TEXT_SCALE_PRESETS = (
    ("large", 1.05),
    ("normal", 1.0),
    ("small", 0.95),
)
_DESKTOP_OVERLAY_REOPEN_FAILURE_REASONS = frozenset(
    {
        "window_configuration_failed",
        "window_reveal_lost",
        "window_visibility_unstable",
    }
)
_STT_UI_PROVIDERS = (
    STTProviderName.DEEPGRAM,
    STTProviderName.LOCAL_CPU_AUTO,
    STTProviderName.LOCAL_COHERE_NANO,
    STTProviderName.LOCAL_GIGAAM,
    STTProviderName.LOCAL_FUN_ASR_NANO,
    STTProviderName.LOCAL_KANARIA_JAPANESE,
    STTProviderName.LOCAL_COHERE_GPU,
    STTProviderName.LOCAL_QWEN_GPU,
    STTProviderName.ROLLING_FREE,
    STTProviderName.ELEVENLABS_SCRIBE,
    STTProviderName.GEMINI_TRANSCRIBE,
    STTProviderName.SONIOX,
    STTProviderName.QWEN_AUDIO,
    STTProviderName.CUSTOM_OFFLINE,
    STTProviderName.CUSTOM_REALTIME,
)
_STT_SECTION_ORDER = (
    "settings.stt.section.recommended_cloud",
    "settings.stt.section.recommended_local",
    "settings.stt.section.cloud",
    "settings.stt.section.gpu_inference",
    "settings.stt.section.all_in_one",
    "settings.stt.section.cpu_inference",
    "settings.stt.section.custom",
)
_ROLLING_MEMBER_STT_PROVIDERS = frozenset(
    {
        STTProviderName.DEEPGRAM,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.ELEVENLABS_SCRIBE,
    }
)
_CUSTOM_VOCABULARY_STT_PROVIDERS = frozenset(
    {
        STTProviderName.ROLLING_FREE,
        STTProviderName.DEEPGRAM,
        STTProviderName.SONIOX,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.QWEN_AUDIO,
        STTProviderName.ELEVENLABS_SCRIBE,
    }
)
_PEER_LANGUAGE_HINT_STT_PROVIDERS = frozenset(
    {
        STTProviderName.ROLLING_FREE,
        STTProviderName.SONIOX,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.QWEN_AUDIO,
    }
)
_STT_SECTION_BY_PROVIDER: dict[STTProviderName, str] = {
    STTProviderName.ROLLING_FREE: "settings.stt.section.recommended_cloud",
    STTProviderName.QWEN_AUDIO: "settings.stt.section.recommended_cloud",
    STTProviderName.DEEPGRAM: "settings.stt.section.cloud",
    STTProviderName.GEMINI_TRANSCRIBE: "settings.stt.section.cloud",
    STTProviderName.ELEVENLABS_SCRIBE: "settings.stt.section.cloud",
    STTProviderName.SONIOX: "settings.stt.section.recommended_cloud",
    STTProviderName.LOCAL_CPU_AUTO: "settings.stt.section.recommended_local",
    STTProviderName.CUSTOM: "settings.stt.section.custom",
    STTProviderName.CUSTOM_OFFLINE: "settings.stt.section.custom",
    STTProviderName.CUSTOM_REALTIME: "settings.stt.section.custom",
    STTProviderName.LOCAL_QWEN_GPU: "settings.stt.section.gpu_inference",
    STTProviderName.LOCAL_COHERE_GPU: "settings.stt.section.gpu_inference",
    STTProviderName.LOCAL_COHERE_NANO: "settings.stt.section.cpu_inference",
    STTProviderName.LOCAL_GIGAAM: "settings.stt.section.cpu_inference",
    STTProviderName.LOCAL_FUN_ASR_NANO: "settings.stt.section.cpu_inference",
    STTProviderName.LOCAL_KANARIA_JAPANESE: "settings.stt.section.cpu_inference",
}
_TRANSLATION_MODEL_LABEL_KEYS = {
    TranslationModel.INDEX_TRANSLATE_35B: "provider.index_translate_35b",
    TranslationModel.MANAGED_GEMMA: "provider.managed_gemma",
    TranslationModel.MANAGED_GEMMA_26B: "provider.managed_gemma_26b",
    TranslationModel.GEMMA4_26B_31B: "provider.gemma4_26b_31b",
    TranslationModel.DEEPSEEK_V4_FLASH_41: "provider.deepseek_v4_flash_41",
    TranslationModel.GPT_6_LUNA: "provider.gpt_6_luna",
    TranslationModel.QWEN_38_FLASH: "provider.qwen38_flash",
    TranslationModel.LOCAL_LLM: "provider.local_llms",
    TranslationModel.CUSTOM_HTTP: "provider.custom_http",
}
_LOCAL_STT_PROVIDERS = frozenset(
    {
        STTProviderName.LOCAL_CPU_AUTO,
        STTProviderName.LOCAL_COHERE_NANO,
        STTProviderName.LOCAL_GIGAAM,
        STTProviderName.LOCAL_FUN_ASR_NANO,
        STTProviderName.LOCAL_KANARIA_JAPANESE,
        STTProviderName.LOCAL_QWEN_GPU,
        STTProviderName.LOCAL_COHERE_GPU,
    }
)
_TRANSLATION_CONNECTION_LABEL_KEYS = {
    TranslationConnection.PUBLIC_API: "settings.translation_connection.public_api",
    TranslationConnection.CPU: "settings.translation_connection.cpu",
    TranslationConnection.GPU: "settings.translation_connection.gpu",
    TranslationConnection.MANAGED: "settings.translation_connection.managed",
    TranslationConnection.MANAGED_CHINA: "settings.translation_connection.managed_china",
    TranslationConnection.CHATGPT: "settings.translation_connection.chatgpt",
    TranslationConnection.OPENROUTER: "settings.translation_connection.openrouter",
    TranslationConnection.OPENROUTER_KOREA: "settings.translation_connection.openrouter_korea",
    TranslationConnection.OLLAMA: "settings.translation_connection.ollama",
    TranslationConnection.CUSTOM_HTTP: "settings.translation_connection.custom_http",
}
_OFFICIAL_CONNECTION_LABEL_KEYS = {
    TranslationModel.DEEPSEEK_V4_FLASH_41: "settings.translation_connection.deepseek_api",
    TranslationModel.QWEN_38_FLASH: "settings.translation_connection.alibaba_model_studio",
    TranslationModel.GPT_6_LUNA: "settings.translation_connection.openai_api",
}
_TRANSLATION_CONNECTION_DESCRIPTION_KEYS = {
    TranslationConnection.CHATGPT: "settings.translation_connection.chatgpt.description",
    TranslationConnection.OPENROUTER_KOREA: (
        "settings.translation_connection.openrouter_korea.description"
    ),
}
_TRANSLATION_MODELS = (
    TranslationModel.INDEX_TRANSLATE_35B,
    TranslationModel.MANAGED_GEMMA,
    TranslationModel.MANAGED_GEMMA_26B,
    TranslationModel.GEMMA4_26B_31B,
    TranslationModel.DEEPSEEK_V4_FLASH_41,
    TranslationModel.GPT_6_LUNA,
    TranslationModel.LOCAL_LLM,
    TranslationModel.CUSTOM_HTTP,
    TranslationModel.QWEN_38_FLASH,
)
_TRANSLATION_MODEL_SECTION_ORDER = (
    "settings.translation_model.section.recommended_cloud",
    "settings.translation_model.section.local",
    "settings.translation_model.section.all_in_one",
    "settings.translation_model.section.user_settings",
    "settings.translation_model.section.others",
)
_TRANSLATION_MODEL_SECTION_BY_MODEL: dict[TranslationModel, str] = {
    TranslationModel.INDEX_TRANSLATE_35B: "settings.translation_model.section.recommended_cloud",
    TranslationModel.MANAGED_GEMMA: "settings.translation_model.section.local",
    TranslationModel.MANAGED_GEMMA_26B: "settings.translation_model.section.local",
    TranslationModel.GEMMA4_26B_31B: "settings.translation_model.section.recommended_cloud",
    TranslationModel.DEEPSEEK_V4_FLASH_41: "settings.translation_model.section.recommended_cloud",
    TranslationModel.GPT_6_LUNA: "settings.translation_model.section.recommended_cloud",
    TranslationModel.LOCAL_LLM: "settings.translation_model.section.user_settings",
    TranslationModel.CUSTOM_HTTP: "settings.translation_model.section.user_settings",
    TranslationModel.QWEN_38_FLASH: "settings.translation_model.section.others",
}


def _make_text_button(label: str, **kwargs) -> ft.TextButton:
    return ft.TextButton(content=label, **kwargs)


def _set_text_button_label(button: ft.TextButton, label: str) -> None:
    button.content = label


def _reject_json_constant(value: str) -> None:
    raise json.JSONDecodeError(f"invalid JSON constant: {value}", value, 0)


def _custom_stt_extra_to_text(extra: Mapping[str, object]) -> str:
    if not extra:
        return "{}"
    return json.dumps(extra, ensure_ascii=False, indent=2)


def _update_control_if_mounted(control: ft.Control) -> None:
    update_control_if_mounted(control)


def _derive_openrouter_selection_alias(
    llm_model: OpenRouterLLMModel,
    selected_source: OpenRouterCredentialSource,
) -> OpenRouterSelectionAlias:
    if llm_model == OpenRouterLLMModel.GPT_6_LUNA:
        return OpenRouterSelectionAlias.GPT_6_LUNA_BYOK
    if llm_model == OpenRouterLLMModel.QWEN_35_FLASH_02_23:
        if selected_source == OpenRouterCredentialSource.MANAGED:
            return OpenRouterSelectionAlias.QWEN35_FLASH_MANAGED
        return OpenRouterSelectionAlias.QWEN35_FLASH_BYOK
    if llm_model == OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41:
        if selected_source == OpenRouterCredentialSource.MANAGED:
            return OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_MANAGED
        return OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_BYOK
    if selected_source == OpenRouterCredentialSource.MANAGED:
        return OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED
    return OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK


@dataclass(frozen=True, slots=True)
class _ChatGptAccountView:
    card: ft.Control
    title: ft.Text
    status: ft.Text
    email: ft.Text
    connect: ft.Control
    usage: ft.Control
    sign_out: ft.Control


class SettingsView(ft.Column):
    """Settings view with Bento grid layout."""

    def __init__(
        self,
        http_extension_registry: HttpExtensionRegistryService | None = None,
    ):
        super().__init__(expand=True, spacing=16)
        self._card_motion = motion.MotionScope()
        self._cards_by_action: dict[ft.Container, SharedCardWrapper] = {}
        self._hovered_cards: set[SharedCardWrapper] = set()
        self._hovered_card_labels: set[ft.Control] = set()
        self._overlay_motion_revision = 0
        self._overlay_cascade_controls: set[ft.Control] = set()

        # Callbacks (assigned by App)
        self.on_settings_changed: Callable[[ImmediateSettingsIntent], None] | None = None
        self.on_prompt_apply_settings: Callable[[PromptApplyIntent], None] | None = None
        self.on_pending_prompt_changed: Callable[[PromptApplyIntent], None] | None = None
        self.on_providers_changed: Callable[[], None] | None = None
        self.on_local_llm_secret_changed: Callable[[], None] | None = None
        self.on_custom_stt_secret_changed: Callable[[], None] | None = None
        self.on_request_openrouter_pkce: Callable[[OpenRouterPkceTarget], None] | None = None
        self.on_verify_api_key: (
            Callable[[str, str], Awaitable[ProviderCredentialVerificationOutcome]] | None
        ) = None
        self.on_provider_secret_change: Callable[[str, str], object] | None = None
        self._verification_providers: frozenset[str] = frozenset()
        self._agent_settings_provider: str | None = None
        self.on_secret_cleared: Callable[[str], None] | None = None  # key name
        self.on_overlay_calibration_begin: Callable[[], OverlayCalibration] | None = None
        self.on_overlay_calibration_change: Callable[[str, object], OverlayCalibration] | None = (
            None
        )
        self.on_overlay_calibration_apply: Callable[[], OverlayCalibration] | None = None
        self.on_overlay_calibration_cancel: Callable[[], OverlayCalibration] | None = None
        self.on_desktop_overlay_lock_change: Callable[[bool], None] | None = None
        self.on_desktop_overlay_size_change: Callable[[str], None] | None = None
        self.on_desktop_overlay_recovery_action: Callable[[str], None] | None = None
        self.on_desktop_overlay_position_reset: Callable[[Callable[[bool], None]], None] | None = (
            None
        )
        self.on_open_agent: Callable[[], None] | None = None
        self.on_start_audio_test: Callable[[], None] | None = None
        self.on_gpu_discovery_requested: Callable[[], object] | None = None
        self.on_open_model_assets: Callable[[str | None], None] | None = None
        self.on_telemetry_enabled_change: Callable[[bool], None] | None = None
        self.on_list_loopback_capture_options: Callable[[], object] | None = None
        self.on_list_loopback_process_options: Callable[[], object] | None = None
        self.on_list_loopback_device_options: Callable[[], object] | None = None
        self.on_current_loopback_capture_option: Callable[[], str] | None = None
        self.on_apply_loopback_capture_option: Callable[[str], None] | None = None
        self.on_loopback_capture_summary: Callable[[], str] | None = None
        self.on_osc_effective_ports: Callable[[], tuple[int | None, int | None]] | None = None
        self.on_open_api_keys_guide: Callable[[], None] | None = None
        self.show_snackbar: Callable[[str, str], None] | None = None
        self.runtime_log_basic: Callable[..., None] | None = None
        self._settings_secrets: SettingsSecretsPort | None = None

        self._http_extensions = (
            http_extension_registry
            if http_extension_registry is not None
            else HttpExtensionRegistryService.from_default_directory()
        )
        self._http_extension_secret_fields: dict[str, ft.TextField] = {}
        self._http_extension_reveal_motion = motion.MotionScope()
        self._http_extension_secret_dirty: set[str] = set()
        self._http_extension_selected_id: str | None = None
        self._http_extension_snapshot = self._http_extensions.snapshot
        self._http_extension_runtime_reload_pending = False
        self._pending_alibaba_key_verification: QwenRegion | None = None
        self._immediate_provider_apply_intent: ProviderApplyIntent | None = None

        # State
        self._provider_snapshot: ProviderSettingsSnapshot | None = None
        self._provider_draft: ProviderSettingsSnapshot | None = None
        self._provider_edits: dict[type, ProviderSettingsEdit] = {}
        self._general_snapshot: GeneralSettingsSnapshot | None = None
        self._peer_auto_languages_pending: tuple[str, ...] | None = None
        self._prompt_snapshot: PromptSettingsSnapshot | None = None
        self._overlay_snapshot: OverlaySettingsSnapshot | None = None
        self._config_path: Path | None = None
        self.has_provider_changes: bool = False
        self.has_pending_prompt_changes: bool = False
        self._overlay_state: str = "off"
        self._overlay_failure_reason: str | None = None
        self._overlay_runtime_target: str = OVERLAY_TARGET_STEAMVR
        self._desktop_overlay_captions_locked = False
        self._desktop_overlay_pending_locked: bool | None = None
        self._desktop_overlay_primary_action_kind: str | None = None
        self._desktop_overlay_pending_size_preset: str | None = None
        self._desktop_overlay_reset_revision: int | None = None
        self._overlay_calibration = OverlayCalibration()
        self._overlay_calibration_draft = self._overlay_calibration.copy()
        self._overlay_calibration_session_active = False
        self._managed_trial_usage_visible = False
        self._managed_trial_usage_remaining_percent: int | None = None
        self._overlay_peer_contract: OverlayPeerConsumerContract | None = None
        self._gpu_devices: tuple[GpuDeviceOption, ...] = ()
        self._llm_gpu_devices: tuple[GpuDeviceOption, ...] = ()
        self._asr_gpu_modal: SettingsModal | None = None
        self._llm_gpu_modal: SettingsModal | None = None
        self._active_category: str | None = None
        self.on_detail_change: Callable[[str | None], None] | None = None
        self.on_voice_preferences_change: Callable[[VoiceInputSettingsIntent], None] | None = None
        self.voice_latest_receipt: Callable[[], dict | None] = lambda: None
        self.peer_sharing: Callable[[], object | None] = lambda: None
        self.on_open_preset_editor: Callable[[int], None] | None = None
        self.on_voice_status_requested: Callable[[], None] | None = None

        # Build UI components
        self._build_ui()

    def self_stt_control(self) -> ft.Control:
        return self._self_stt_card

    def peer_stt_control(self) -> ft.Control:
        return self._peer_stt_card

    def translation_provider_control(self) -> ft.Control:
        return self._translation_provider_card

    def translation_connection_control(self) -> ft.Control:
        return self._translation_connection_card

    def http_extension_control(self) -> ft.Control:
        return self._http_extension_host

    def set_http_extension_registry(
        self,
        registry: HttpExtensionRegistryService | None,
    ) -> None:
        if registry is None:
            return
        self._http_extensions = registry
        self._http_extension_snapshot = registry.snapshot
        self._sync_http_extension_card(force_credentials=True)

    def cloud_free_tier_control(self) -> ft.Control:
        return self._cloud_free_tier_card

    def speaker_diarization_control(self) -> ft.Control:
        return self._speaker_diarization_card

    def gpu_device_control(self) -> ft.Control:
        return self._gpu_device_card

    def gpu_llm_control(self) -> ft.Control:
        return self._gpu_llm_card

    def model_assets_control(self) -> ft.Control:
        return self._model_assets_card

    def local_llm_connection_control(self) -> ft.Control:
        return self._local_llm_connection_card

    def custom_stt_connection_control(self) -> ft.Control:
        return self._custom_stt_connection_card

    def managed_key_control(self) -> ft.Control:
        return self._managed_key_card

    def chatgpt_account_control(self) -> ft.Control:
        return self._chatgpt_account_card

    def api_keys_control(self) -> ft.Control:
        return self._api_keys_card

    def bind_verification_completion(self, callback: CompletionHandler | None) -> frozenset[str]:
        self._verification_providers = frozenset(
            field._provider
            for field in self._api_keys_column.controls
            if isinstance(field, ApiKeyField)
            and field.bind_verification_completion(
                callback if callback is not None and callable(self.on_verify_api_key) else None
            )
        )
        return self._verification_providers

    def open_agent_section(
        self,
        section: str,
        provider: str | None,
        *,
        show_settings: Callable[[], None],
    ) -> dict:
        tab_key = {
            "api": "models",
            "general": "general",
            "overlay": "overlay",
            "photo": "photo",
            "prompts": "models",
        }.get(section)
        key_fields = {
            field._provider: field
            for field in self._api_keys_column.controls
            if isinstance(field, ApiKeyField)
        }
        if tab_key is None or (
            provider is not None and (section != "api" or provider not in key_fields)
        ):
            return {
                "opened": False,
                "field_visible": False,
                "completion_observable": False,
                "verification_available": False,
            }
        show_settings()
        self._settings_hub.open_category(tab_key)
        self._agent_settings_provider = provider
        self._update_api_visibility()
        field = key_fields.get(provider)
        field_visible = field is not None and self._agent_control_visible(self, field._text_field)
        verification_available = (
            field_visible
            and callable(field.controller._on_verify)
            and callable(self.on_verify_api_key)
        )
        completion_observable = provider in self._verification_providers
        _update_control_if_mounted(self)
        return {
            "opened": True,
            "field_visible": field_visible,
            "completion_observable": completion_observable,
            "verification_available": verification_available,
        }

    @staticmethod
    def _agent_control_visible(control: ft.Control, target: ft.Control) -> bool:
        if control.visible is False:
            return False
        if control is target:
            return True
        content = getattr(control, "content", None)
        if isinstance(content, ft.Control) and SettingsView._agent_control_visible(content, target):
            return True
        return any(
            SettingsView._agent_control_visible(child, target)
            for child in getattr(control, "controls", ())
            if isinstance(child, ft.Control)
        )

    def bind_settings_intents(
        self,
        *,
        surface: SettingsSurfaceIntents,
        provider: SettingsProviderIntents,
        general: SettingsGeneralIntents,
        prompt: SettingsPromptIntents,
        overlay: SettingsOverlayIntents,
    ) -> None:
        self.on_settings_changed = surface.settings_changed
        self.show_snackbar = surface.show_snackbar
        if surface.runtime_log_basic is not None:
            self.runtime_log_basic = surface.runtime_log_basic
        if surface.open_api_keys_guide is not None:
            self.on_open_api_keys_guide = surface.open_api_keys_guide
        self.on_providers_changed = provider.providers_changed
        self.on_request_openrouter_pkce = provider.request_openrouter_pkce
        self.on_verify_api_key = provider.verify_api_key
        self.on_provider_secret_change = provider.provider_secret_change
        self.on_secret_cleared = provider.secret_cleared
        self.on_local_llm_secret_changed = provider.local_llm_secret_changed
        self.on_custom_stt_secret_changed = provider.custom_stt_secret_changed
        self.on_gpu_discovery_requested = provider.gpu_discovery_requested
        self.on_open_model_assets = provider.open_model_assets
        self._settings_secrets = provider.settings_secrets
        self._chatgpt_intents = provider.chatgpt
        self.on_start_audio_test = general.start_audio_test
        self.on_telemetry_enabled_change = general.telemetry_enabled_change
        self.on_list_loopback_capture_options = general.list_loopback_capture_options
        self.on_list_loopback_process_options = general.list_loopback_process_options
        self.on_list_loopback_device_options = general.list_loopback_device_options
        self.on_current_loopback_capture_option = general.current_loopback_capture_option
        self.on_apply_loopback_capture_option = general.apply_loopback_capture_option
        self.on_loopback_capture_summary = general.loopback_capture_summary
        self.on_osc_effective_ports = general.osc_effective_ports
        self.photo_status = general.photo_status
        self.test_photo_coordinates = general.test_photo_coordinates
        self.save_photo_key = general.save_photo_key
        self.on_prompt_apply_settings = prompt.prompt_apply_settings
        self.on_pending_prompt_changed = prompt.pending_prompt_changed
        self.on_desktop_overlay_lock_change = overlay.desktop_overlay_lock_change
        self.on_desktop_overlay_size_change = overlay.desktop_overlay_size_change
        self.on_desktop_overlay_recovery_action = overlay.desktop_overlay_recovery_action
        self.on_desktop_overlay_position_reset = overlay.desktop_overlay_position_reset
        self.on_open_agent = overlay.open_agent
        if overlay.calibration_begin is not None:
            self.on_overlay_calibration_begin = overlay.calibration_begin
        if overlay.calibration_change is not None:
            self.on_overlay_calibration_change = overlay.calibration_change
        if overlay.calibration_apply is not None:
            self.on_overlay_calibration_apply = overlay.calibration_apply
        if overlay.calibration_cancel is not None:
            self.on_overlay_calibration_cancel = overlay.calibration_cancel

    # --- Card Wrapper (About page pattern) ---
    def _wrap_card(
        self,
        content: ft.Control,
        *,
        expand: bool | None = None,
        height: float | int | None = SharedCardWrapper.DEFAULT_HEIGHT,
    ) -> SharedCardWrapper:
        """Wrap content in the shared card shell used across settings/about."""
        return SharedCardWrapper(
            content,
            expand=expand,
            height=height,
        )

    def _wrap_unit_card(
        self,
        *,
        title: ft.Control,
        value: ft.Control,
        extra_controls: tuple[ft.Control, ...] = (),
        height: float | int | None = SettingsUnitCard.DEFAULT_HEIGHT,
        actions: tuple[ft.Container, ...] = (),
    ) -> SettingsUnitCard:
        if not actions and isinstance(value, ft.Container) and value.on_click is not None:
            actions = (value,)
        card = SettingsUnitCard(
            title=title,
            value=value,
            extra_controls=extra_controls,
            height=height,
            interactive=bool(actions),
        )
        if actions:
            self._bind_card_motion(card, actions)
        return card

    def _bind_card_motion(self, card: SharedCardWrapper, actions: tuple[ft.Container, ...]) -> None:
        for action in actions:
            self._cards_by_action[action] = card

        def hover(event: ft.ControlEvent) -> None:
            hovered = is_hover_active(event) and any(
                action.visible and not action.disabled and action.on_click is not None
                for action in actions
            )
            if hovered:
                self._hovered_cards.add(card)
            else:
                self._hovered_cards.discard(card)
            motion.hover_lift(card, hovered)

        card.on_hover = hover

    def _clear_card_hover(self) -> None:
        for card in self._hovered_cards:
            motion.hover_lift(card, False, animation=motion.INSTANT, update=False)
        for label in self._hovered_card_labels:
            label.color = COLOR_ON_BACKGROUND
        self._hovered_cards.clear()
        self._hovered_card_labels.clear()

    def _reset_card_motion(self, *, update: bool = True) -> None:
        self._overlay_motion_revision += 1
        self._desktop_overlay_reset_revision = None
        self._overlay_cascade_controls.clear()
        self._card_motion.reset(update=update)

    def will_unmount(self) -> None:
        self._reset_card_motion(update=False)
        self._clear_card_hover()
        self._http_extension_reveal_motion.reset(update=False)

    def _disable_card_hover(self, action: ft.Container) -> None:
        card = self._cards_by_action[action]
        motion.hover_lift(card, False, animation=motion.INSTANT, update=False)
        motion.cancel(card, update=False)
        self._hovered_cards.discard(card)
        if isinstance(action.content, (ft.Text, ft.Icon)):
            self._hovered_card_labels.discard(action.content)
            action.content.color = COLOR_ON_BACKGROUND
            motion.cancel(action.content, update=False)

    def _invalidate_overlay_cascade(self) -> None:
        self._overlay_motion_revision += 1
        self._desktop_overlay_reset_revision = None
        self._card_motion.cancel(_OVERLAY_RESET_CASCADE)
        for control in self._overlay_cascade_controls:
            motion.cancel(control)
        self._overlay_cascade_controls.clear()

    def _bounce_card(self, action: ft.Container) -> None:
        if not action.disabled:
            motion.bounce(self._cards_by_action[action], scope=self._card_motion)

    def _animate_toggle(self, action: ft.Container, enabled: bool, *, bounce: bool = True) -> None:
        if bounce:
            self._bounce_card(action)
        self._slide_card_label(
            action.content, dy=motion.TEXT_SWAP_OFFSET if enabled else -motion.TEXT_SWAP_OFFSET
        )

    def _slide_card_label(self, label: ft.Text, *, dx: float = 0, dy: float = 0) -> None:
        motion.slide_in(label, dx=dx, dy=dy, scope=self._card_motion)
        if not motion.is_animating(label):
            _update_control_if_mounted(label)

    def _wrap_empty_unit_card(
        self,
        *,
        height: float | int | None = SettingsUnitCard.DEFAULT_HEIGHT,
    ) -> SharedCardWrapper:
        card = self._wrap_card(ft.Container(expand=True), expand=True, height=height)
        card.ignore_interactions = True
        return card

    # --- Clickable Text Builders ---
    def _build_clickable_text(
        self,
        text: str,
        on_click,
        *,
        size: int = 28,
        text_align: ft.TextAlign = ft.TextAlign.CENTER,
        alignment=_CENTER_ALIGNMENT,
        no_wrap: bool = False,
        max_lines: int | None = None,
        overflow: ft.TextOverflow | None = None,
        width: float | int | None = None,
        height: float | int | None = None,
        expand: bool | int | None = True,
        toggle: bool = False,
    ) -> ft.Container:
        """Build a clickable centered text with hover effect."""
        text_control = ft.Text(
            text,
            size=size,
            font_family=font_for_language(get_locale()),
            color=COLOR_ON_BACKGROUND,
            text_align=text_align,
            no_wrap=no_wrap,
            max_lines=max_lines,
            overflow=overflow,
            offset=ft.Offset(0, 0) if toggle else None,
            opacity=1.0,
            animate_offset=motion.INSTANT if toggle else None,
            animate_opacity=motion.INSTANT if toggle else None,
        )
        return ft.Container(
            content=text_control,
            alignment=alignment,
            width=width,
            height=height,
            expand=expand,
            on_click=on_click,
            on_hover=self._on_text_hover,
        )

    def _set_unit_card_value_text(
        self, control: ft.Container, text: str, *, size: int = 28
    ) -> None:
        text_control = control.content
        text_control.value = text
        text_control.size = size

    def _iter_locale_sensitive_clickable_text_controls(self) -> tuple[ft.Container, ...]:
        return (
            self._stt_text,
            self._peer_stt_text,
            self._gpu_device_text,
            self._gpu_llm_text,
            self._llm_text,
            self._ui_text,
            self._chatbox_source_text,
            self._osc_connection_text,
            self._clipboard_auto_translate_text,
            *(button for _, button in self._readings_views),
            *(button for _, button in self._model_assets_labels),
            self._activation_notice_button,
            self._audio_test_text,
            self._vrc_mic_text,
            self._mic_audio_text,
            self._audio_host_api_text,
            self._loopback_audio_text,
            self._overlay_translation_button,
            self._overlay_peer_original_button,
            self._overlay_target_button,
            self._overlay_anchor_button,
            self._overlay_text_scale_text,
            self._desktop_overlay_size_button,
            self._desktop_overlay_lock_button,
            self._desktop_overlay_swap_caption_languages_button,
            self._overlay_vr_reset_button,
            self._overlay_desktop_reset_button,
            self._desktop_overlay_primary_action,
            self._desktop_overlay_open_agent_action,
            self._translation_connection_text,
            self._cloud_free_tier_text,
            self._speaker_diarization_text,
            self._telemetry_enabled_text,
            self._http_extension_text,
            self._http_extension_path_text,
        )

    def _sync_clickable_text_control_fonts(self, font_family: str | None) -> None:
        for control in self._iter_locale_sensitive_clickable_text_controls():
            if control:
                control.content.font_family = font_family

    def _sync_general_audio_card_texts(self) -> None:
        default_label = t("settings.default_option")
        self._set_unit_card_value_text(
            self._mic_audio_text,
            self._audio_settings.microphone or default_label,
        )
        self._set_unit_card_value_text(
            self._audio_host_api_text,
            self._audio_settings.host_api_display_label,
        )
        loopback_summary = (
            self.on_loopback_capture_summary()
            if callable(getattr(self, "on_loopback_capture_summary", None))
            else (self._audio_settings.desktop_output_device or default_label)
        )
        self._set_unit_card_value_text(
            self._loopback_audio_text,
            loopback_summary or default_label,
        )

    def _sync_osc_connection_card(self, settings: GeneralSettingsSnapshot) -> None:
        mode = settings.osc_connection_mode
        if mode not in {"automatic", "manual", "off"}:
            mode = "automatic"
        self._set_unit_card_value_text(
            self._osc_connection_text,
            t(f"settings.osc.mode.{mode}"),
        )

    def refresh_loopback_capture_target(self, settings: GeneralSettingsSnapshot) -> None:
        self._general_snapshot = settings
        self._audio_settings.desktop_output_device = settings.output_device
        summary = (
            self.on_loopback_capture_summary()
            if callable(getattr(self, "on_loopback_capture_summary", None))
            else (self._audio_settings.desktop_output_device or t("settings.default_option"))
        )
        self._set_unit_card_value_text(
            self._loopback_audio_text,
            summary or t("settings.default_option"),
        )
        if is_control_mounted(self._loopback_audio_text):
            self._loopback_audio_text.update()

    def _on_text_hover(self, e: ft.ControlEvent) -> None:
        """Handle hover effect on clickable text."""
        if not e.control.disabled:
            self._set_card_hover_color(e.control.content, is_hover_active(e))

    def _set_card_hover_color(self, label: ft.Control, hovered: bool) -> None:
        if hovered:
            self._hovered_card_labels.add(label)
        else:
            self._hovered_card_labels.discard(label)
        next_color = COLOR_PRIMARY if hovered else COLOR_ON_BACKGROUND
        if label.color != next_color:
            label.color = next_color
            _update_control_if_mounted(label)

    def _make_overlay_step_hover_handler(self, text_control: ft.Text):
        def _on_hover(e: ft.ControlEvent) -> None:
            if not e.control.disabled:
                self._set_card_hover_color(text_control, is_hover_active(e))

        return _on_hover

    def _build_overlay_step_hit_lane(self, glyph: ft.Text) -> ft.Container:
        return ft.Container(
            content=ft.Container(expand=True),
            expand=1,
            on_hover=self._make_overlay_step_hover_handler(glyph),
        )

    def _build_overlay_step_visual_lane(
        self, text: str, *, alignment
    ) -> tuple[ft.Container, ft.Text]:
        text_control = ft.Text(
            text,
            size=22,
            font_family=font_for_language(get_locale()),
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
            offset=ft.Offset(0, 0),
            animate_offset=motion.INSTANT,
        )
        return (
            ft.Container(
                content=text_control,
                expand=1,
                alignment=alignment,
            ),
            text_control,
        )

    def _build_overlay_step_card(
        self,
        *,
        title: ft.Text,
        value_text: ft.Text,
        decrease_text: str,
        increase_text: str,
        field: str,
        step: float,
    ) -> tuple[SharedCardWrapper, ft.Container, ft.Container, ft.Text, ft.Text]:
        value_text.offset = ft.Offset(0, 0)
        value_text.opacity = 1.0
        value_text.animate_offset = motion.INSTANT
        value_text.animate_opacity = motion.INSTANT
        decrease_visual, decrease_glyph = self._build_overlay_step_visual_lane(
            decrease_text,
            alignment=ft.Alignment.CENTER_RIGHT,
        )
        increase_visual, increase_glyph = self._build_overlay_step_visual_lane(
            increase_text,
            alignment=ft.Alignment.CENTER_LEFT,
        )
        decrease_lane = self._build_overlay_step_hit_lane(decrease_glyph)
        increase_lane = self._build_overlay_step_hit_lane(increase_glyph)
        visual_row = ft.Row(
            controls=[
                decrease_visual,
                ft.Container(
                    content=value_text,
                    width=84,
                    alignment=ft.Alignment.CENTER,
                ),
                increase_visual,
            ],
            spacing=4,
            expand=1,
            alignment=ft.MainAxisAlignment.CENTER,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        visual_column = ft.Column(
            controls=[
                title,
                ft.Container(
                    content=visual_row,
                    expand=True,
                    alignment=ft.Alignment.CENTER,
                ),
            ],
            spacing=0,
            expand=True,
        )
        stack = ft.Stack(
            controls=[
                ft.Row(
                    controls=[decrease_lane, increase_lane],
                    spacing=0,
                    expand=1,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                ft.TransparentPointer(content=visual_column),
            ],
            fit=ft.StackFit.EXPAND,
            expand=True,
            alignment=ft.Alignment.CENTER,
        )
        card = SharedCardWrapper(
            stack,
            expand=True,
            height=SettingsUnitCard.DEFAULT_HEIGHT,
            interactive=True,
            stepper=True,
        )

        def bind(lane: ft.Container, glyph: ft.Text, delta: float) -> None:
            def tap_down(_event) -> None:
                if lane.disabled or self._overlay_snapshot is None:
                    return
                self._invalidate_overlay_cascade()
                current, target = self._overlay_step_values(field, delta)
                if current == target:
                    self._shake_overlay_step(card, glyph, value_text)
                else:
                    motion.cancel(card, channels=("offset",), update=False)
                    motion.bounce(card, scope=self._card_motion)

            def click(_event) -> None:
                if not lane.disabled and self._overlay_snapshot is not None:
                    self._on_overlay_step(field, delta, card, glyph, value_text)

            lane.on_tap_down = tap_down
            lane.on_click = click

        bind(decrease_lane, decrease_glyph, -step)
        bind(increase_lane, increase_glyph, step)
        self._bind_card_motion(card, (decrease_lane, increase_lane))
        return card, decrease_lane, increase_lane, decrease_glyph, increase_glyph

    def _get_button_style(
        self,
        font_family: str | None,
        *,
        size: int = 20,
        default_color: str = COLOR_SECONDARY,
        disabled_color: str | None = None,
    ) -> ft.ButtonStyle:
        """Create a complete ButtonStyle with the specified font."""
        color = {
            ft.ControlState.HOVERED: COLOR_PRIMARY,
            ft.ControlState.DEFAULT: default_color,
        }
        if disabled_color is not None:
            color[ft.ControlState.DISABLED] = disabled_color
        return ft.ButtonStyle(
            color=color,
            icon_color=color,
            text_style=text_style(
                TypeFace(font_family, locale_body_letter_spacing(get_locale())),
                size=size,
            ),
            overlay_color=ft.Colors.TRANSPARENT,
            animation_duration=0,
        )

    def _settings_category_label(self, key: str) -> str:
        return t(f"settings.subtab.{'api' if key == 'models' else key}")

    def _build_settings_hub(self, rows_by_key: dict[str, list[ft.Control]]) -> SettingsHubShell:
        return SettingsHubShell(
            categories=[
                SettingsCategory(
                    key, self._settings_category_label(key), icon, tuple(rows_by_key[key])
                )
                for key, icon in _SETTINGS_CATEGORIES
            ],
            font_family=font_for_language(get_locale()),
            on_detail_change=self._on_settings_detail_change,
        )

    @property
    def detail_category(self) -> str | None:
        return self._settings_hub.active_key

    def return_to_hub(self) -> bool:
        return self._settings_hub.return_to_hub()

    def _on_settings_detail_change(self, key: str | None) -> None:
        previous = self._active_category
        self._active_category = key
        self._reset_card_motion(update=False)
        self._clear_card_hover()
        if key != "models":
            self._custom_vocab_tag_editor.cancel_motion(update=False)
            self._peer_auto_languages_editor.cancel_motion(update=False)
            self._http_extension_reveal_motion.reset(update=False)
        for category, key_fields in self._credential_fields_by_category.items():
            if category != key:
                for field in key_fields:
                    field.cancel_motion(update=False)
        if previous != key:
            self._category_hidden(previous)
        if key == "photo":
            self.refresh_photo_status()
        self._category_visible(key)
        if self.on_detail_change is not None:
            self.on_detail_change(key)

    def _card_kit(self) -> SettingsCardKit:
        return SettingsCardKit(
            title=self._unit_card_title,
            clickable=self._build_clickable_text,
            unit_card=self._wrap_unit_card,
            empty_card=self._wrap_empty_unit_card,
            triple_row=compose_settings_triple_row,
            animate_toggle=self._animate_toggle,
            bounce=self._bounce_card,
            slide_label=self._slide_card_label,
            set_value=self._set_unit_card_value_text,
            page=lambda: self.page if is_control_mounted(self) else None,
            show_snackbar=self._show_panel_snackbar,
        )

    def _show_panel_snackbar(self, message: str, color: str) -> None:
        if self.show_snackbar is not None:
            self.show_snackbar(message, color)

    def _build_category_panels(self) -> None:
        kit = self._card_kit()
        self._voice_panel = VoiceControlPanel(
            kit,
            on_preferences_change=self._on_voice_preferences_change,
            latest_receipt=lambda: self.voice_latest_receipt(),
        )
        self._presets_panel = PresetsPanel(
            kit,
            open_editor=lambda slot: (
                self.on_open_preset_editor(slot) if self.on_open_preset_editor else None
            ),
            run_task=self._schedule_page_task,
            translation_label=self._translation_value_label,
        )
        self._sharing_panel = SourceSharingPanel(
            kit,
            sharing=lambda: self.peer_sharing(),
            run_task=self._schedule_page_task,
        )

    def _on_voice_preferences_change(self, intent: VoiceInputSettingsIntent) -> None:
        self._emit_settings_changed(intent)

    def _category_visible(self, key: str | None) -> None:
        if key == "sharing":
            self._sharing_panel.on_visible()
        elif key == "voice":
            self._voice_panel.refresh_latest_result()
            if self.on_voice_status_requested is not None:
                self.on_voice_status_requested()

    def _category_hidden(self, key: str | None) -> None:
        if key == "sharing":
            self._sharing_panel.on_hidden()
        elif key == "voice":
            self._voice_panel.will_hide()
        elif key == "presets":
            self._presets_panel.will_hide()

    def bind_presets(self, controller: PresetController) -> None:
        self._presets_panel.bind(controller)

    def set_voice_input_status(self, status: dict | None) -> None:
        self._voice_panel.set_availability(status)

    def refresh_voice_latest_result(self) -> None:
        self._voice_panel.refresh_latest_result()

    def _translation_value_label(self, value: str) -> str:
        if value in ("managed_gemma_cpu", "managed_gemma_gpu"):
            return t(f"provider.{value}")
        try:
            return self._translation_model_display_label(TranslationModel(value))
        except ValueError:
            return provider_label(value).replace("\n", " ")

    def preset_editor_options(self) -> tuple[tuple[OptionItem, ...], tuple[OptionItem, ...]]:
        stt_options = tuple(
            self._stt_option_item(provider)
            for section in _STT_SECTION_ORDER
            if section != "settings.stt.section.all_in_one"
            for provider in _STT_UI_PROVIDERS
            if _STT_SECTION_BY_PROVIDER[provider] == section
        )
        translation_options: list[OptionItem] = []
        for section_key in _TRANSLATION_MODEL_SECTION_ORDER:
            if section_key == "settings.translation_model.section.all_in_one":
                continue
            for model in _TRANSLATION_MODELS:
                if model == TranslationModel.MANAGED_GEMMA:
                    if section_key == "settings.translation_model.section.local":
                        translation_options.extend(
                            OptionItem(
                                value=value,
                                label=t(f"provider.{value}"),
                                description=t(
                                    f"settings.translation_model.{value}.description", default=""
                                ),
                                section=t(section_key),
                            )
                            for value in ("managed_gemma_cpu", "managed_gemma_gpu")
                        )
                    continue
                if _TRANSLATION_MODEL_SECTION_BY_MODEL.get(model) != section_key:
                    continue
                translation_options.append(
                    OptionItem(
                        value=model.value,
                        label=self._translation_model_display_label(model),
                        description=t(
                            f"settings.translation_model.{model.value}.description", default=""
                        ),
                        section=t(section_key),
                    )
                )
        return stt_options, tuple(translation_options)

    def _emit_runtime_basic(self, message: str, *, level: int = logging.INFO) -> None:
        runtime_log_basic = getattr(self, "runtime_log_basic", None)
        if runtime_log_basic is not None:
            runtime_log_basic(message, level=level)
            return
        logger.log(level, message)

    def _build_action_button(
        self,
        text: str,
        on_click,
        *,
        size: int = 20,
        default_color: str = COLOR_SECONDARY,
        disabled_color: str | None = None,
        width: float | int | None = None,
        height: float | int | None = None,
    ) -> ft.TextButton:
        return _make_text_button(
            text,
            style=self._get_button_style(
                font_for_language(get_locale()),
                size=size,
                default_color=default_color,
                disabled_color=disabled_color,
            ),
            on_click=on_click,
            width=width,
            height=height,
        )

    def _format_overlay_calibration_number(self, value: float) -> str:
        return f"{value:.2f}"

    def _overlay_anchor_label_for(self, anchor: str) -> str:
        return t(f"settings.overlay.calibration.anchor.{anchor}")

    def _overlay_text_scale_label_for(self, value: float) -> str:
        return t(
            f"settings.overlay.calibration.text_scale.{self._overlay_text_scale_preset_key_for(value)}"
        )

    def _overlay_text_scale_preset_key_for(self, value: float) -> str:
        return min(
            _OVERLAY_TEXT_SCALE_PRESETS,
            key=lambda preset: abs(preset[1] - value),
        )[0]

    def _overlay_text_scale_value_for(self, preset_key: str) -> float:
        for key, scale in _OVERLAY_TEXT_SCALE_PRESETS:
            if key == preset_key:
                return scale
        try:
            return float(preset_key)
        except TypeError, ValueError:
            return 1.0

    def _build_ui(self) -> None:
        """Build the settings UI with Bento grid layout."""
        # === API provider surfaces: Self STT + Peer STT + Shared Translation ===
        self._stt_text = self._build_clickable_text(
            provider_label(STTProviderName.LOCAL_CPU_AUTO.value),
            lambda _: self._open_voice_picker(peer=False),
        )
        self._stt_title = ft.Text(
            t("settings.section.stt"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._self_stt_card = self._wrap_unit_card(
            title=self._stt_title,
            value=self._stt_text,
        )

        self._llm_text = self._build_clickable_text(
            t("provider.gemma4_26b_31b"),
            self._on_llm_click,
        )
        self._trans_title = ft.Text(
            t("settings.section.translation"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._translation_provider_card = self._wrap_unit_card(
            title=self._trans_title,
            value=self._llm_text,
        )

        # === Row 2: API Keys (2x1) ===
        # Qwen region selection button (in header)
        self._qwen_region_btn = _make_text_button(
            f"{t('settings.qwen_region')} {t('region.beijing')}",
            style=ft.ButtonStyle(
                color={
                    ft.ControlState.HOVERED: COLOR_PRIMARY,
                    ft.ControlState.DEFAULT: COLOR_SECONDARY,
                },
                text_style=text_style(size=20),
                overlay_color=ft.Colors.TRANSPARENT,
                animation_duration=0,
            ),
            on_click=self._on_qwen_region_click,
            visible=False,  # Hidden by default, updated by visibility logic
        )

        # API Key fields
        self._deepgram_key = ApiKeyField(
            "settings.deepgram_api_key",
            "deepgram_api_key",
            "deepgram",
            on_verify=self._verify_key,
            on_save=self._on_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._gemini_key = self._build_gemini_key_field()
        self._photo_gemini_key = self._build_gemini_key_field()
        self._photo_openai_key = self._build_openai_key_field()
        self._elevenlabs_scribe_key = ApiKeyField(
            "settings.elevenlabs_scribe_api_key",
            "elevenlabs_scribe_api_key",
            "elevenlabs_scribe",
            on_verify=self._verify_key,
            on_save=self._on_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._soniox_key = ApiKeyField(
            "settings.soniox_api_key",
            "soniox_api_key",
            "soniox",
            on_verify=self._verify_key,
            on_save=self._on_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._peer_auto_languages_title = ft.Text(
            t("settings.peer_auto_languages.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._peer_auto_languages_editor = LanguageHintEditor(
            on_add=self._on_peer_auto_languages_add,
            on_remove=self._on_peer_auto_languages_remove,
        )
        self._peer_auto_languages_card = self._wrap_card(
            ft.Column(
                [
                    self._peer_auto_languages_title,
                    self._peer_auto_languages_editor,
                ],
                spacing=12,
            ),
            height=None,
            expand=False,
        )
        self._openrouter_key = ApiKeyField(
            "settings.openrouter_api_key",
            "openrouter_api_key",
            "openrouter",
            on_verify=self._verify_key,
            on_save=self._on_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._deepseek_key = ApiKeyField(
            "settings.deepseek_api_key",
            "deepseek_api_key",
            "deepseek",
            on_verify=self._verify_key,
            on_save=self._on_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._openai_key = self._build_openai_key_field()
        self._openrouter_pkce_button = self._build_action_button(
            t("settings.openrouter_authenticate"),
            self._on_openrouter_pkce_click,
            size=20,
            default_color=COLOR_NEUTRAL_DARK,
            disabled_color=COLOR_NEUTRAL_DARK,
        )
        self._openrouter_pkce_button.disabled = False
        self._openrouter_pkce_button_row = ft.Row(
            controls=[self._openrouter_pkce_button],
            alignment=ft.MainAxisAlignment.END,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self._managed_trial_usage_bar = ManagedTrialUsageBar()
        self._managed_key_title = ft.Text(
            t("settings.managed_key.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._managed_key_card = self._wrap_card(
            ft.Column(
                [
                    self._managed_key_title,
                    ft.Container(height=4),
                    self._managed_trial_usage_bar,
                ],
                spacing=0,
            ),
            height=None,
            expand=False,
        )
        self._managed_key_card.visible = False
        self._chatgpt_intents: SettingsChatGptIntents | None = None
        chatgpt_view = self._build_chatgpt_account_view()
        self._chatgpt_account_views = [chatgpt_view]
        self._chatgpt_account_title = chatgpt_view.title
        self._chatgpt_account_status = chatgpt_view.status
        self._chatgpt_account_email = chatgpt_view.email
        self._chatgpt_connect_button = chatgpt_view.connect
        self._chatgpt_usage_button = chatgpt_view.usage
        self._chatgpt_sign_out_button = chatgpt_view.sign_out
        self._chatgpt_account_card = chatgpt_view.card
        self._chatgpt_account_card.visible = False
        self._alibaba_key_beijing = ApiKeyField(
            "settings.alibaba_api_key_beijing",
            "alibaba_api_key_beijing",
            "alibaba_beijing",
            on_verify=self._verify_key,
            on_save=self._on_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._alibaba_key_singapore = ApiKeyField(
            "settings.alibaba_api_key_singapore",
            "alibaba_api_key_singapore",
            "alibaba_singapore",
            on_verify=self._verify_key,
            on_save=self._on_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._qwen_api_host = ft.TextField(
            label=t("settings.qwen_api_host"),
            border=text_field_outline_border(border_radius=12),
            expand=True,
            text_size=24,
            color=COLOR_NEUTRAL_DARK,
            label_style=ft.TextStyle(size=20, weight=ft.FontWeight.BOLD, color=COLOR_NEUTRAL_DARK),
            on_change=self._on_qwen_api_host_change,
            on_blur=self._on_qwen_api_host_change_end,
            on_submit=self._on_qwen_api_host_change_end,
        )
        self._qwen_api_host_status = "idle"
        self._qwen_api_host_rejected_value: str | None = None
        self._qwen_api_host_status_icon = ft.Icon(ft.Icons.HELP_OUTLINE_ROUNDED, size=36)
        self._set_qwen_api_host_status("idle")
        self._qwen_api_host_row = ft.Row(
            controls=[self._qwen_api_host, self._qwen_api_host_status_icon],
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            visible=False,
        )

        self._api_keys_column = ft.Column(
            [
                # self._qwen_region_row removed
                self._deepgram_key,
                self._elevenlabs_scribe_key,
                self._gemini_key,
                self._soniox_key,
                self._deepseek_key,
                self._openai_key,
                self._qwen_api_host_row,
                self._alibaba_key_beijing,
                self._alibaba_key_singapore,
                self._openrouter_key,
                self._openrouter_pkce_button_row,
            ],
            spacing=12,
        )

        self._api_title = ft.Text(
            t("settings.section.api_keys"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._api_guide_btn = _make_text_button(
            t("settings.api_keys_guide"),
            style=ft.ButtonStyle(
                color={
                    ft.ControlState.HOVERED: COLOR_PRIMARY,
                    ft.ControlState.DEFAULT: COLOR_SECONDARY,
                },
                text_style=text_style(size=20),
                overlay_color=ft.Colors.TRANSPARENT,
                animation_duration=0,
            ),
            on_click=self._on_api_guide_click,
        )
        # Header row with title and region button
        api_header = ft.Row(
            controls=[
                self._api_title,
                ft.Container(expand=True),
                self._api_guide_btn,
                self._qwen_region_btn,
            ],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=8,
        )

        self._api_keys_card = self._wrap_card(
            ft.Column(
                [
                    api_header,
                    ft.Container(height=16),
                    self._api_keys_column,
                ],
                spacing=0,
            ),
            height=None,
        )

        # === General Tab Row 1 ===
        self._ui_text = self._build_clickable_text(
            locale_label(get_locale()),
            self._on_ui_click,
        )
        self._ui_title = ft.Text(
            t("settings.section.ui"), size=24, weight=ft.FontWeight.BOLD, color=COLOR_SECONDARY
        )
        ui_card = self._wrap_unit_card(
            title=self._ui_title,
            value=self._ui_text,
        )

        self._audio_settings = AudioSettings()
        self._chatbox_source_text = self._build_clickable_text(
            t("settings.chatbox_source.on"),
            self._on_chatbox_source_click,
            toggle=True,
        )
        self._chatbox_source_title = ft.Text(
            t("settings.chatbox_include_source"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        chatbox_source_card = self._wrap_unit_card(
            title=self._chatbox_source_title,
            value=self._chatbox_source_text,
        )

        self._osc_connection_text = self._build_clickable_text(
            t("settings.osc.mode.automatic"),
            self._on_osc_connection_click,
        )
        self._osc_connection_title = ft.Text(
            t("settings.osc.connection.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._vrchat_osc_card = self._wrap_unit_card(
            title=self._osc_connection_title,
            value=self._osc_connection_text,
        )

        self._clipboard_auto_translate_text = self._build_clickable_text(
            t("settings.clipboard_auto_translate.off"),
            self._on_clipboard_auto_translate_click,
            toggle=True,
        )
        self._clipboard_auto_translate_title = ft.Text(
            t("settings.clipboard_auto_translate"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        clipboard_auto_translate_card = self._wrap_unit_card(
            title=self._clipboard_auto_translate_title,
            value=self._clipboard_auto_translate_text,
        )

        self._model_assets_labels: list[tuple[ft.Text, ft.Container]] = []
        self._readings_views: list[tuple[ft.Text, ft.Container]] = []

        self._telemetry_enabled_text = self._build_clickable_text(
            t("settings.telemetry.state.off"),
            self._on_telemetry_enabled_click,
            toggle=True,
        )
        self._telemetry_enabled_title = ft.Text(
            t("settings.telemetry.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._telemetry_enabled_card = self._wrap_unit_card(
            title=self._telemetry_enabled_title,
            value=self._telemetry_enabled_text,
        )

        self._activation_notice_title = ft.Text(
            t("settings.activation_notice.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._activation_notice_button = self._build_clickable_text(
            t("settings.option.on"),
            self._on_activation_notice_click,
            toggle=True,
        )
        self._activation_notice_button.disabled = True
        self._activation_notice_card = self._wrap_unit_card(
            title=self._activation_notice_title,
            value=self._activation_notice_button,
        )

        self._vrc_mic_text = self._build_clickable_text(
            t("settings.vrc_mic.on"),
            self._on_vrc_mic_click,
            toggle=True,
        )
        self._vrc_mic_title = ft.Text(
            t("settings.vrc_mic_intercept"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        vrc_mic_card = self._wrap_unit_card(
            title=self._vrc_mic_title,
            value=self._vrc_mic_text,
        )

        self._audio_test_text = self._build_clickable_text(
            t("settings.audio_test.action"),
            self._on_audio_test_click,
        )
        self._audio_test_title = ft.Text(
            t("settings.audio_test"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        audio_test_card = self._wrap_unit_card(
            title=self._audio_test_title,
            value=self._audio_test_text,
        )

        self._general_ui_card = ui_card
        self._general_chatbox_source_card = chatbox_source_card

        # === General Tab Row 2: Host API / Microphone Audio / Loopback Audio ===
        self._mic_audio_text = self._build_clickable_text(
            t("settings.default_option"),
            self._on_mic_audio_click,
        )
        self._audio_host_api_title = ft.Text(
            t("settings.audio_host_api"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._audio_host_api_text = self._build_clickable_text(
            t("settings.default_option"),
            self._on_mic_host_api_click,
        )
        host_api_card = self._wrap_unit_card(
            title=self._audio_host_api_title,
            value=self._audio_host_api_text,
        )
        self._mic_audio_title = ft.Text(
            t("settings.section.microphone_audio"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        mic_audio_card = self._wrap_unit_card(
            title=self._mic_audio_title,
            value=self._mic_audio_text,
        )

        self._loopback_audio_text = self._build_clickable_text(
            t("settings.default_option"),
            self._on_loopback_audio_click,
        )
        self._loopback_audio_title = ft.Text(
            t("settings.section.loopback_audio"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        loopback_audio_card = self._wrap_unit_card(
            title=self._loopback_audio_title,
            value=self._loopback_audio_text,
        )
        self._general_host_api_card = host_api_card
        self._general_mic_audio_card = mic_audio_card
        self._general_loopback_audio_card = loopback_audio_card

        # === General Tab Row 3: VRChat Mute Sync / Self VAD / Peer VAD ===
        self._self_vad_title = ft.Text(
            t("settings.section.self_vad_sensitivity"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._vad_slider = ft.Slider(
            min=VAD_ONSET_MIN,
            max=VAD_ONSET_MAX,
            divisions=18,
            value=0.4,
            label="0.40",
            active_color=COLOR_PRIMARY,
            on_change=self._handle_vad_visual_change,
            on_change_end=self._handle_vad_change,
        )
        self._self_vad_card = self._wrap_unit_card(
            title=self._self_vad_title,
            value=ft.Container(content=self._vad_slider, alignment=_CENTER_ALIGNMENT, expand=True),
        )

        self._peer_vad_title = ft.Text(
            t("settings.section.peer_vad_sensitivity"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._peer_vad_slider = ft.Slider(
            min=VAD_ONSET_MIN,
            max=VAD_ONSET_MAX,
            divisions=18,
            value=0.5,
            label="0.50",
            active_color=COLOR_PRIMARY,
            on_change=self._handle_peer_vad_visual_change,
            on_change_end=self._handle_peer_vad_change,
        )
        self._peer_vad_card = self._wrap_unit_card(
            title=self._peer_vad_title,
            value=ft.Container(
                content=self._peer_vad_slider,
                alignment=_CENTER_ALIGNMENT,
                expand=True,
            ),
        )
        # === Row 8: Persona (2x2) - Licenses style ===
        self._prompt_editor = PromptEditor(
            on_change=self._on_prompt_change,
            on_commit=self._on_prompt_commit,
        )
        self._persona_title = ft.Text(
            t("settings.section.persona"), size=24, weight=ft.FontWeight.BOLD, color=COLOR_SECONDARY
        )

        # Reset button (matches Persona title color, hover -> primary)
        self._reset_prompt_btn = _make_text_button(
            t("settings.reset_prompt"),
            icon=ft.Icons.REFRESH_ROUNDED,
            style=secondary_text_button_style(),
            on_click=self._on_reset_prompt,
        )

        # Header row with title and reset button
        persona_header = ft.Row(
            controls=[self._persona_title, ft.Container(expand=True), self._reset_prompt_btn],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

        # Simple container like Licenses (no border, no internal scroll)
        prompt_container = ft.Container(
            content=self._prompt_editor,
            width=float("inf"),
        )

        self._persona_card = SharedCardWrapper(
            ft.Column(
                [
                    persona_header,
                    ft.Container(height=16),
                    prompt_container,
                ],
                spacing=0,
            ),
            height=None,
            expand=False,
        )
        self._general_surface = compose_settings_general_surface(
            SettingsGeneralSurfaceSlots(
                ui=self._general_ui_card,
                chatbox_source=self._general_chatbox_source_card,
                audio_host_api=self._general_host_api_card,
                microphone=self._general_mic_audio_card,
                loopback=self._general_loopback_audio_card,
                audio_test=audio_test_card,
                self_vad=self._self_vad_card,
                peer_vad=self._peer_vad_card,
                clipboard_auto_translate=clipboard_auto_translate_card,
                vrchat_mic_intercept=vrc_mic_card,
                telemetry_enabled=self._telemetry_enabled_card,
                activation_notice=self._activation_notice_card,
                activation_notice_middle=self._wrap_empty_unit_card(),
                activation_notice_trailing=self._wrap_empty_unit_card(),
            ),
            placeholder_factory=lambda: self._vrchat_osc_card,
        )

        # === Peer STT card ===
        self._peer_provider_title = ft.Text(
            t("settings.section.peer_stt"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._peer_stt_text = self._build_clickable_text(
            provider_label(STTProviderName.LOCAL_CPU_AUTO.value),
            lambda _: self._open_voice_picker(peer=True),
        )
        self._peer_stt_card = self._wrap_unit_card(
            title=self._peer_provider_title,
            value=self._peer_stt_text,
        )

        self._gpu_device_title = ft.Text(
            t("settings.gpu_device.asr"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._gpu_device_text = self._build_clickable_text(
            t("settings.gpu_device.auto"),
            self._on_gpu_device_click,
            no_wrap=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._gpu_device_card = self._wrap_unit_card(
            title=self._gpu_device_title,
            value=self._gpu_device_text,
        )
        self._gpu_llm_title = ft.Text(
            t("settings.gpu_device.llm"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._gpu_llm_text = self._build_clickable_text(
            t("settings.gpu_device.auto"),
            self._on_llm_gpu_device_click,
            no_wrap=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._gpu_llm_card = self._wrap_unit_card(
            title=self._gpu_llm_title,
            value=self._gpu_llm_text,
        )
        self._model_assets_card = self._build_model_assets_card()

        self._overlay_translation_title = ft.Text(
            t("settings.overlay.show_translation"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_translation_button = self._build_clickable_text(
            t("settings.option.on"),
            self._on_overlay_translation_click,
            toggle=True,
        )
        self._overlay_translation_card = self._wrap_unit_card(
            title=self._overlay_translation_title,
            value=self._overlay_translation_button,
        )

        self._overlay_peer_original_title = ft.Text(
            t("settings.overlay.show_peer_original"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_peer_original_button = self._build_clickable_text(
            t("settings.option.on"),
            self._on_overlay_peer_original_click,
            toggle=True,
        )
        self._overlay_peer_original_card = self._wrap_unit_card(
            title=self._overlay_peer_original_title,
            value=self._overlay_peer_original_button,
        )

        self._overlay_target_title = ft.Text(
            t("settings.overlay.caption_location"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_target_button = self._build_clickable_text(
            self._overlay_target_label_for(OVERLAY_TARGET_STEAMVR),
            self._on_overlay_target_click,
            size=28,
            max_lines=2,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._overlay_target_card = self._wrap_unit_card(
            title=self._overlay_target_title,
            value=self._overlay_target_button,
        )

        self._overlay_anchor_title = ft.Text(
            t("settings.overlay.calibration.anchor"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_anchor_button = self._build_clickable_text(
            self._overlay_anchor_label_for(self._overlay_calibration.anchor),
            self._on_overlay_anchor_click,
        )
        self._overlay_anchor_card = self._wrap_unit_card(
            title=self._overlay_anchor_title,
            value=self._overlay_anchor_button,
        )

        self._overlay_distance_title = ft.Text(
            t("settings.overlay.calibration.distance"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_distance_value_text = ft.Text(
            self._format_overlay_calibration_number(self._overlay_calibration.distance),
            size=28,
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
        )
        (
            self._overlay_distance_card,
            self._overlay_distance_decrease_button,
            self._overlay_distance_increase_button,
            self._overlay_distance_decrease_glyph,
            self._overlay_distance_increase_glyph,
        ) = self._build_overlay_step_card(
            title=self._overlay_distance_title,
            value_text=self._overlay_distance_value_text,
            decrease_text="－",
            increase_text="＋",
            field="distance",
            step=_OVERLAY_OFFSET_STEP,
        )

        self._overlay_offset_x_title = ft.Text(
            t("settings.overlay.calibration.offset_x"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_offset_x_value_text = ft.Text(
            self._format_overlay_calibration_number(self._overlay_calibration.offset_x),
            size=28,
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
        )
        (
            self._overlay_offset_x_card,
            self._overlay_offset_x_decrease_button,
            self._overlay_offset_x_increase_button,
            self._overlay_offset_x_decrease_glyph,
            self._overlay_offset_x_increase_glyph,
        ) = self._build_overlay_step_card(
            title=self._overlay_offset_x_title,
            value_text=self._overlay_offset_x_value_text,
            decrease_text="◀",
            increase_text="▶",
            field="offset_x",
            step=_OVERLAY_OFFSET_STEP,
        )

        self._overlay_offset_y_title = ft.Text(
            t("settings.overlay.calibration.offset_y"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_offset_y_value_text = ft.Text(
            self._format_overlay_calibration_number(self._overlay_calibration.offset_y),
            size=28,
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
        )
        (
            self._overlay_offset_y_card,
            self._overlay_offset_y_decrease_button,
            self._overlay_offset_y_increase_button,
            self._overlay_offset_y_decrease_glyph,
            self._overlay_offset_y_increase_glyph,
        ) = self._build_overlay_step_card(
            title=self._overlay_offset_y_title,
            value_text=self._overlay_offset_y_value_text,
            decrease_text="▲",
            increase_text="▼",
            field="offset_y",
            step=_OVERLAY_OFFSET_STEP,
        )

        self._overlay_text_scale_title = ft.Text(
            t("settings.overlay.calibration.text_scale"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_text_scale_text = self._build_clickable_text(
            self._overlay_text_scale_label_for(self._overlay_calibration.text_scale),
            self._on_overlay_text_scale_click,
        )
        self._overlay_text_scale_card = self._wrap_unit_card(
            title=self._overlay_text_scale_title,
            value=self._overlay_text_scale_text,
        )

        self._overlay_vr_reset_title = ft.Text(
            t("settings.overlay.position_reset.vr.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_vr_reset_button = self._build_clickable_text(
            t("settings.overlay.position_reset.action.vr"),
            self._on_overlay_position_reset,
            height=72,
            expand=False,
        )
        self._overlay_vr_reset_card = self._wrap_unit_card(
            title=self._overlay_vr_reset_title,
            value=self._overlay_vr_reset_button,
        )

        self._overlay_desktop_reset_title = ft.Text(
            t("settings.overlay.position_reset.desktop.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._overlay_desktop_reset_button = self._build_clickable_text(
            t("settings.overlay.position_reset.action.desktop"),
            self._on_desktop_overlay_position_reset,
            height=72,
            expand=False,
        )
        self._overlay_desktop_reset_card = self._wrap_unit_card(
            title=self._overlay_desktop_reset_title,
            value=self._overlay_desktop_reset_button,
        )
        self._overlay_reset_title = self._overlay_vr_reset_title

        self._desktop_overlay_size_title = ft.Text(
            t("settings.overlay.desktop.size.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._desktop_overlay_size_button = self._build_clickable_text(
            self._desktop_overlay_size_label_for("medium"),
            self._on_desktop_overlay_size_click,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._desktop_overlay_size_card = self._wrap_unit_card(
            title=self._desktop_overlay_size_title,
            value=self._desktop_overlay_size_button,
        )

        self._desktop_overlay_background_alpha_title = ft.Text(
            t("settings.overlay.desktop.background_alpha.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._desktop_overlay_background_alpha_value_text = ft.Text(
            "40%",
            size=28,
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
        )
        (
            self._desktop_overlay_background_alpha_card,
            self._desktop_overlay_background_alpha_decrease_button,
            self._desktop_overlay_background_alpha_increase_button,
            self._desktop_overlay_background_alpha_decrease_glyph,
            self._desktop_overlay_background_alpha_increase_glyph,
        ) = self._build_overlay_step_card(
            title=self._desktop_overlay_background_alpha_title,
            value_text=self._desktop_overlay_background_alpha_value_text,
            decrease_text="－",
            increase_text="＋",
            field="background_alpha",
            step=_DESKTOP_OVERLAY_BACKGROUND_ALPHA_STEP,
        )

        self._desktop_overlay_lock_title = ft.Text(
            t("settings.overlay.desktop.lock.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._desktop_overlay_lock_button = self._build_clickable_text(
            self._desktop_overlay_lock_label_for(False),
            self._on_desktop_overlay_lock_click,
            toggle=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._desktop_overlay_lock_card = self._wrap_unit_card(
            title=self._desktop_overlay_lock_title,
            value=self._desktop_overlay_lock_button,
        )

        self._desktop_overlay_swap_caption_languages_title = ft.Text(
            t("settings.overlay.desktop.swap_caption_languages.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._desktop_overlay_swap_caption_languages_button = self._build_clickable_text(
            t("settings.option.off"),
            self._on_desktop_overlay_swap_caption_languages_click,
            toggle=True,
        )
        self._desktop_overlay_swap_caption_languages_card = self._wrap_unit_card(
            title=self._desktop_overlay_swap_caption_languages_title,
            value=self._desktop_overlay_swap_caption_languages_button,
        )

        self._desktop_overlay_status_title = ft.Text(
            "",
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._desktop_overlay_reason_text = ft.Text(
            "",
            size=15,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
            max_lines=2,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        self._desktop_overlay_helper_text = ft.Text(
            "",
            size=14,
            color=COLOR_SECONDARY,
            text_align=ft.TextAlign.CENTER,
            max_lines=2,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        self._desktop_overlay_primary_action = self._build_clickable_text(
            "",
            self._on_desktop_overlay_primary_action,
            size=20,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._desktop_overlay_primary_action.visible = False
        self._desktop_overlay_open_agent_action = self._build_clickable_text(
            t("settings.overlay.desktop.recovery.action.view_details"),
            self._on_desktop_overlay_open_agent,
            size=16,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._desktop_overlay_open_agent_action.visible = False
        self._desktop_overlay_status_body = ft.Column(
            [
                self._desktop_overlay_reason_text,
                self._desktop_overlay_primary_action,
                self._desktop_overlay_open_agent_action,
                self._desktop_overlay_helper_text,
            ],
            spacing=6,
            expand=True,
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self._desktop_overlay_status_card = self._wrap_unit_card(
            title=self._desktop_overlay_status_title,
            value=self._desktop_overlay_status_body,
            actions=(self._desktop_overlay_primary_action, self._desktop_overlay_open_agent_action),
        )
        self._overlay_empty_card = self._wrap_empty_unit_card()
        self._overlay_vr_readings_card, self._overlay_vr_readings_text = self._build_readings_card()
        self._overlay_desktop_readings_card, self._overlay_desktop_readings_text = (
            self._build_readings_card()
        )

        self._overlay_surface = compose_settings_overlay_surface(
            SettingsOverlaySurfaceSlots(
                overlay_target=self._overlay_target_card,
                overlay_translation=self._overlay_translation_card,
                overlay_peer_original=self._overlay_peer_original_card,
                anchor=self._overlay_anchor_card,
                distance=self._overlay_distance_card,
                offset_x=self._overlay_offset_x_card,
                offset_y=self._overlay_offset_y_card,
                text_scale=self._overlay_text_scale_card,
                vr_reset=self._overlay_vr_reset_card,
                vr_readings=self._overlay_vr_readings_card,
                desktop_size=self._desktop_overlay_size_card,
                desktop_lock=self._desktop_overlay_lock_card,
                desktop_background_alpha=self._desktop_overlay_background_alpha_card,
                desktop_swap_caption_languages=self._desktop_overlay_swap_caption_languages_card,
                desktop_readings=self._overlay_desktop_readings_card,
                desktop_reset=self._overlay_desktop_reset_card,
                desktop_status=self._desktop_overlay_status_card,
                desktop_status_trailing=self._overlay_empty_card,
            ),
            placeholder_factory=self._wrap_empty_unit_card,
        )
        self._overlay_vr_rows = self._overlay_surface.vr_rows
        self._overlay_desktop_rows = self._overlay_surface.desktop_rows
        self._desktop_overlay_controls_row = self._overlay_surface.desktop_controls_row
        self._desktop_overlay_recovery_row = self._overlay_surface.recovery_row
        self._sync_overlay_target_specific_visibility()

        self._translation_connection_title = ft.Text(
            t("settings.translation_connection"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._translation_connection_text = self._build_clickable_text(
            t("settings.translation_connection.managed"),
            self._on_translation_connection_click,
        )
        self._translation_connection_card = self._wrap_unit_card(
            title=self._translation_connection_title,
            value=self._translation_connection_text,
        )
        self._speaker_diarization_title = ft.Text(
            t("settings.speaker_diarization"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._speaker_diarization_text = self._build_clickable_text(
            t("settings.speaker_diarization.inactive"),
            self._on_speaker_diarization_click,
            toggle=True,
        )
        self._speaker_diarization_card = self._wrap_unit_card(
            title=self._speaker_diarization_title,
            value=self._speaker_diarization_text,
        )
        self._speaker_diarization_text.on_click = None
        self._speaker_diarization_text.on_hover = None
        self._speaker_diarization_card.ignore_interactions = True
        self._cloud_free_tier_title = ft.Text(
            t("settings.cloud_free_tier"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._cloud_free_tier_text = self._build_clickable_text(
            t("settings.cloud_free_tier.inactive"),
            self._on_cloud_free_tier_click,
        )
        self._cloud_free_tier_card = self._wrap_unit_card(
            title=self._cloud_free_tier_title,
            value=self._cloud_free_tier_text,
        )
        self._cloud_free_tier_text.on_click = None
        self._cloud_free_tier_text.on_hover = None
        self._cloud_free_tier_card.ignore_interactions = True

        self._local_llm_connection_title = ft.Text(
            t("settings.local_llm.connection"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._local_llm_base_url = ft.TextField(
            label=t("settings.local_llm.base_url"),
            value="http://127.0.0.1:11434/v1",
            border_radius=12,
            border_color=COLOR_DIVIDER,
            focused_border_color=COLOR_PRIMARY,
            expand=True,
            text_size=24,
            color=COLOR_NEUTRAL_DARK,
            label_style=ft.TextStyle(size=18, weight=ft.FontWeight.BOLD, color=COLOR_NEUTRAL_DARK),
            on_change=self._on_local_llm_field_change,
            on_blur=self._on_local_llm_base_url_change_end,
            on_submit=self._on_local_llm_base_url_change_end,
        )
        self._local_llm_model = ft.TextField(
            label=t("settings.local_llm.model"),
            value="llama3.1:8b",
            border_radius=12,
            border_color=COLOR_DIVIDER,
            focused_border_color=COLOR_PRIMARY,
            expand=True,
            text_size=24,
            color=COLOR_NEUTRAL_DARK,
            label_style=ft.TextStyle(size=18, weight=ft.FontWeight.BOLD, color=COLOR_NEUTRAL_DARK),
            on_change=self._on_local_llm_field_change,
            on_blur=self._on_local_llm_model_change_end,
            on_submit=self._on_local_llm_model_change_end,
        )
        self._local_llm_api_key = ApiKeyField(
            "settings.local_llm.api_key",
            "local_llm_api_key",
            "local_llm",
            on_verify=None,
            on_save=self._on_local_llm_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
            show_status=False,
        )
        self._local_llm_extra_body = ft.TextField(
            label=t("settings.local_llm.extra_body"),
            value=json.dumps(
                {"reasoning_effort": "none", "temperature": 0.6},
                ensure_ascii=False,
                indent=2,
            ),
            multiline=True,
            min_lines=3,
            max_lines=6,
            border_radius=12,
            border_color=COLOR_DIVIDER,
            focused_border_color=COLOR_PRIMARY,
            expand=True,
            text_size=24,
            color=COLOR_NEUTRAL_DARK,
            label_style=ft.TextStyle(size=18, weight=ft.FontWeight.BOLD, color=COLOR_NEUTRAL_DARK),
            on_change=self._on_local_llm_field_change,
            on_blur=self._on_local_llm_extra_body_change_end,
            on_submit=self._on_local_llm_extra_body_change_end,
        )
        self._local_llm_extra_body_helper = ft.Text(
            t("settings.local_llm.extra_body.description"),
            size=15,
            color=COLOR_SECONDARY,
        )
        self._local_llm_extra_body_error = ft.Text(
            "",
            size=13,
            color=COLOR_ERROR,
            visible=False,
        )
        self._local_llm_extra_body_error_key = ""
        self._local_llm_extra_body_error_kwargs: dict[str, object] = {}
        self._local_llm_connection_card = self._wrap_card(
            ft.Column(
                [
                    self._local_llm_connection_title,
                    ft.Container(height=4),
                    self._local_llm_extra_body_helper,
                    self._local_llm_base_url,
                    self._local_llm_model,
                    self._local_llm_api_key,
                    self._local_llm_extra_body,
                    self._local_llm_extra_body_error,
                ],
                spacing=8,
            ),
            height=None,
        )
        self._local_llm_connection_card.visible = False

        self._custom_stt_connection_title = ft.Text(
            t("settings.custom_stt.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._custom_stt_profile_btn = _make_text_button(
            t("settings.custom_stt.realtime_profile"),
            on_click=self._on_custom_stt_profile_click,
            visible=False,
        )
        self._custom_stt_endpoint = ft.TextField(
            label=t("settings.custom_stt.endpoint"),
            value="",
            border_radius=12,
            border_color=COLOR_DIVIDER,
            focused_border_color=COLOR_PRIMARY,
            expand=True,
            text_size=24,
            color=COLOR_NEUTRAL_DARK,
            label_style=ft.TextStyle(size=18, weight=ft.FontWeight.BOLD, color=COLOR_NEUTRAL_DARK),
            on_change=self._on_custom_stt_field_change,
            on_blur=self._on_custom_stt_endpoint_change_end,
            on_submit=self._on_custom_stt_endpoint_change_end,
        )
        self._custom_stt_model = ft.TextField(
            label=t("settings.custom_stt.model"),
            value="",
            border_radius=12,
            border_color=COLOR_DIVIDER,
            focused_border_color=COLOR_PRIMARY,
            expand=True,
            text_size=24,
            color=COLOR_NEUTRAL_DARK,
            label_style=ft.TextStyle(size=18, weight=ft.FontWeight.BOLD, color=COLOR_NEUTRAL_DARK),
            on_change=self._on_custom_stt_field_change,
            on_blur=self._on_custom_stt_model_change_end,
            on_submit=self._on_custom_stt_model_change_end,
        )
        self._custom_stt_api_key = ApiKeyField(
            "settings.custom_stt.api_key",
            "custom_stt_api_key",
            "custom",
            on_verify=None,
            on_save=self._on_custom_stt_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
            show_status=False,
        )
        self._custom_stt_extra = ft.TextField(
            label=t("settings.custom_stt.extra"),
            value="{}",
            multiline=True,
            min_lines=1,
            max_lines=12,
            border_radius=12,
            border_color=COLOR_DIVIDER,
            focused_border_color=COLOR_PRIMARY,
            expand=True,
            text_size=24,
            color=COLOR_NEUTRAL_DARK,
            label_style=ft.TextStyle(size=18, weight=ft.FontWeight.BOLD, color=COLOR_NEUTRAL_DARK),
            on_change=self._on_custom_stt_field_change,
            on_blur=self._on_custom_stt_extra_change_end,
            on_submit=self._on_custom_stt_extra_change_end,
        )
        self._custom_stt_extra_error = ft.Text(
            "",
            size=13,
            color=COLOR_ERROR,
            visible=False,
        )
        self._custom_stt_extra_error_key = ""
        self._custom_stt_extra_error_kwargs: dict[str, object] = {}
        self._custom_stt_connection_card = self._wrap_card(
            ft.Column(
                [
                    self._custom_stt_connection_title,
                    ft.Container(height=4),
                    self._custom_stt_profile_btn,
                    self._custom_stt_endpoint,
                    self._custom_stt_model,
                    self._custom_stt_extra,
                    self._custom_stt_extra_error,
                    self._custom_stt_api_key,
                ],
                spacing=8,
            ),
            height=None,
        )
        self._custom_stt_connection_card.visible = False

        self._http_extension_title = ft.Text(
            t("settings.http_extension.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._http_extension_text = self._build_clickable_text(
            t("settings.http_extension.none"),
            self._on_http_extension_click,
            no_wrap=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._http_extension_selection_card = self._wrap_unit_card(
            title=self._http_extension_title,
            value=self._http_extension_text,
        )

        self._http_extension_path_title = ft.Text(
            t("settings.http_extension.path"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._http_extension_path_text = self._build_clickable_text(
            t("settings.http_extension.open"),
            self._on_http_extension_open_folder,
            no_wrap=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._http_extension_path_card = self._wrap_unit_card(
            title=self._http_extension_path_title,
            value=self._http_extension_path_text,
        )

        self._http_extension_refresh_title = ft.Text(
            t("settings.http_extension.refresh"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._http_extension_refresh_icon = ft.Container(
            content=ft.Icon(
                ft.Icons.REFRESH_ROUNDED,
                size=44,
                color=COLOR_ON_BACKGROUND,
            ),
            alignment=_CENTER_ALIGNMENT,
            expand=True,
            on_click=self._on_http_extension_reload,
            on_hover=self._on_text_hover,
        )
        self._http_extension_refresh_card = self._wrap_unit_card(
            title=self._http_extension_refresh_title,
            value=self._http_extension_refresh_icon,
        )

        self._http_extension_credentials = ft.Column([], spacing=12, visible=False)
        self._api_keys_column.controls.append(self._http_extension_credentials)

        self._http_extension_row = ft.Row(
            [
                self._http_extension_selection_card,
                self._http_extension_path_card,
                self._http_extension_refresh_card,
            ],
            spacing=SETTINGS_ROW_SPACING,
            expand=True,
        )
        self._http_extension_host = ft.Container(
            content=self._http_extension_row,
            visible=False,
        )

        # === Row 9: Custom Vocabulary (2x1) ===
        self._custom_vocab_title = ft.Text(
            t("settings.section.custom_vocabulary"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        self._custom_vocab_tag_editor = CustomVocabularyTagEditor(
            on_add_terms=self._on_custom_vocabulary_add_terms,
            on_remove_term=self._on_custom_vocabulary_remove_term,
        )
        self._custom_vocab_card = SharedCardWrapper(
            ft.Column(
                [
                    self._custom_vocab_title,
                    ft.Container(height=12),
                    self._custom_vocab_tag_editor,
                ],
                spacing=0,
            ),
            height=None,
            expand=False,
        )

        self._api_surface = compose_settings_api_surface(
            replace(
                SettingsApiSurfaceSlots.from_slot_provider(self),
                custom_vocabulary=self._custom_vocab_card,
                peer_expected_language=self._peer_auto_languages_card,
                system_prompt=self._persona_card,
            ),
        )
        self._translation_connection_row = self._api_surface.translation_connection_row
        self._openrouter_routing_row = self._translation_connection_row
        self._gpu_device_row = self._api_surface.gpu_device_row

        self._photo_surface = compose_settings_photo_surface(
            self._build_photo_surface_slots(),
            placeholder_factory=self._wrap_empty_unit_card,
        )
        self._credential_fields_by_category = {
            "models": (
                self._deepgram_key,
                self._gemini_key,
                self._elevenlabs_scribe_key,
                self._soniox_key,
                self._openrouter_key,
                self._openai_key,
                self._deepseek_key,
                self._alibaba_key_beijing,
                self._alibaba_key_singapore,
                self._custom_stt_api_key,
                self._local_llm_api_key,
            ),
            "photo": (self._photo_gemini_key, self._photo_openai_key, self._photo_server_key),
        }

        self._build_category_panels()
        self._settings_hub = self._build_settings_hub(
            {
                "models": list(self._api_surface.rows),
                "audio": list(self._general_surface.audio_rows),
                "overlay": list(self._overlay_surface.rows),
                "voice": list(self._voice_panel.rows),
                "presets": list(self._presets_panel.rows),
                "sharing": list(self._sharing_panel.rows),
                "photo": list(self._photo_surface.rows),
                "general": list(self._general_surface.rows),
            }
        )
        self.controls = [self._settings_hub]

    def _build_gemini_key_field(self) -> ApiKeyField:
        return ApiKeyField(
            "settings.gemini_api_key",
            "gemini_api_key",
            "gemini",
            on_verify=self._verify_key,
            on_save=self._on_gemini_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )

    def _on_gemini_secret_change(self, key: str, value: str) -> object:
        return self._share_secret_change((self._gemini_key, self._photo_gemini_key), key, value)

    def _build_openai_key_field(self) -> ApiKeyField:
        return ApiKeyField(
            "settings.openai_api_key",
            "openai_api_key",
            "openai",
            on_verify=self._verify_key,
            on_save=self._on_openai_secret_change,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )

    def _on_openai_secret_change(self, key: str, value: str) -> object:
        return self._share_secret_change((self._openai_key, self._photo_openai_key), key, value)

    def _share_secret_change(self, fields: tuple[ApiKeyField, ...], key: str, value: str) -> object:
        for field in fields:
            if field.value != value:
                field.value = value
                _update_control_if_mounted(field)
        return self._on_secret_change(key, value)

    def _build_photo_server(self) -> ft.Control:
        self._photo_testing = False
        self._photo_fields = {
            name: ft.TextField(
                label=t(f"settings.local_llm.{name}"),
                border_radius=12,
                border_color=COLOR_DIVIDER,
                focused_border_color=COLOR_PRIMARY,
                text_size=20,
                color=COLOR_NEUTRAL_DARK,
                multiline=name == "extra_body",
                min_lines=2 if name == "extra_body" else 1,
                max_lines=5 if name == "extra_body" else 1,
                on_blur=self._save_photo_server,
                on_submit=self._save_photo_server,
            )
            for name in ("base_url", "model", "extra_body")
        }
        self._photo_server_key = ApiKeyField(
            "settings.local_llm.api_key",
            "photo_api_key",
            "photo",
            on_verify=None,
            on_save=self._save_photo_key,
            show_status=False,
            show_snackbar=lambda msg, bg: (
                self.show_snackbar(msg, bg) if self.show_snackbar else None
            ),
        )
        self._photo_coordinates = self._build_action_button("", self._choose_photo_coordinates)
        self._photo_test = self._build_action_button(
            "", self._test_photo_server, default_color=COLOR_PRIMARY
        )
        self._photo_hint = ft.Text(size=16, color=COLOR_SECONDARY)
        return self._wrap_card(
            ft.Column(
                [
                    self._photo_fields["base_url"],
                    self._photo_fields["model"],
                    self._photo_server_key,
                    ft.Row([self._photo_coordinates, self._photo_test], wrap=True),
                    self._photo_hint,
                    self._photo_fields["extra_body"],
                ],
                spacing=10,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            height=None,
            expand=False,
        )

    def _save_photo_key(self, key: str, value: str) -> None:
        self._photo_status = None
        self._sync_photo_status_cards()
        if self.save_photo_key is not None:
            self.save_photo_key(key, value.strip())

    def _save_photo_server(self, _event=None, *, coordinates: str | None = None) -> bool:
        general = self._general_snapshot
        if general is None or general.photo_route != "custom":
            return False
        url, model, body = self._photo_fields.values()
        url.error = model.error = body.error = None
        try:
            photo_endpoint(url.value or "")
        except ValueError:
            url.error = t("settings.local_llm.base_url.invalid")
        try:
            parsed = parse_photo_extra_body(body.value or "")
        except ValueError:
            body.error = t("settings.photo.invalid_body")
        if body.error and not url.error:
            _update_control_if_mounted(self._photo_server)
            return False
        valid = not url.error
        updated = replace(
            general,
            photo_base_url=url.value.strip() if valid else "",
            photo_model=(model.value or "").strip(),
            photo_extra_body_json=(
                json.dumps(parsed, ensure_ascii=False, indent=2)
                if valid
                else general.photo_extra_body_json
            ),
            photo_coordinates=coordinates or general.photo_coordinates,
        )
        if updated != general:
            self._general_snapshot = updated
            self._photo_status = None
            self._emit_settings_changed(
                PhotoServerSettingsIntent(
                    updated.photo_base_url,
                    updated.photo_model,
                    updated.photo_extra_body_json,
                    updated.photo_coordinates,
                )
            )
        if not updated.photo_model:
            model.error = t("settings.local_llm.model.required")
        self._sync_photo_status_cards()
        return valid and bool(updated.photo_model)

    def _choose_photo_coordinates(self, _event) -> None:
        SettingsModal(
            self.page,
            t("settings.photo.coordinates.title"),
            [
                OptionItem(value=mode, label=t(f"settings.photo.coordinates.{mode}"))
                for mode in PHOTO_COORDINATES
            ],
            lambda value: self._save_photo_server(coordinates=value),
        ).open(self._general_snapshot.photo_coordinates)

    async def _test_photo_server(self, _event) -> None:
        if (
            self._photo_testing
            or not self._save_photo_server()
            or self.test_photo_coordinates is None
        ):
            return
        general = self._general_snapshot
        self._photo_testing = True
        self._sync_photo_status_cards()
        try:
            mode = await self.test_photo_coordinates()
            if general == self._general_snapshot:
                self._photo_status = PhotoStatusSnapshot("custom", coordinates=mode)
        except ValueError:
            if self.show_snackbar:
                self.show_snackbar(t("settings.photo.test_failed"), COLOR_ERROR)
        finally:
            self._photo_testing = False
            self._sync_photo_status_cards()

    def _build_photo_surface_slots(self) -> SettingsPhotoSurfaceSlots:
        self._photo_status: PhotoStatusSnapshot | None = None
        self._photo_status_pending = False
        self._photo_server = self._build_photo_server()
        self._photo_enabled_title = self._unit_card_title(t("settings.photo.enabled.title"))
        self._photo_enabled_text = self._build_clickable_text(
            t("settings.photo.state.on"),
            self._on_photo_enabled_click,
            toggle=True,
        )
        self._photo_model_title = self._unit_card_title(t("settings.photo.model.title"))
        self._photo_model_text = self._build_clickable_text(
            t("settings.photo.model.luna"),
            self._on_photo_model_click,
        )
        self._photo_route_title = self._unit_card_title(t("settings.photo.route.title"))
        self._photo_route_text = self._build_clickable_text(
            t("settings.photo.route.managed"),
            self._on_photo_route_click,
        )
        self._photo_fallback_title = self._unit_card_title(
            t("settings.photo.gemini_fallback.title")
        )
        self._photo_fallback_text = self._build_clickable_text(
            t("settings.photo.gemini_fallback.managed"),
            self._on_photo_fallback_click,
        )
        self._photo_fallback_card = self._wrap_unit_card(
            title=self._photo_fallback_title,
            value=self._photo_fallback_text,
        )
        self._photo_remaining_title = self._unit_card_title(t("settings.photo.remaining.title"))
        self._photo_helium_remaining_label = ft.Text(
            t("settings.photo.model.gemini"),
            size=16,
            color=COLOR_SECONDARY,
        )
        self._photo_helium_remaining_bar = ManagedTrialUsageBar()
        self._photo_helium_section = ft.Column(
            [self._photo_helium_remaining_label, self._photo_helium_remaining_bar],
            spacing=6,
        )
        self._photo_remaining_bar = ManagedTrialUsageBar()
        self._photo_managed_remaining_label = ft.Text(
            t("settings.photo.gemini_fallback.managed"),
            size=16,
            color=COLOR_SECONDARY,
        )
        self._photo_managed_section = ft.Column(
            [self._photo_managed_remaining_label, self._photo_remaining_bar],
            spacing=6,
        )
        self._photo_delete_title = self._unit_card_title(
            t("settings.photo.delete_translated.title")
        )
        self._photo_delete_text = self._build_clickable_text(
            t("settings.photo.state.off"),
            self._on_photo_delete_translated_click,
            toggle=True,
        )
        self._photo_chatgpt_view = self._build_chatgpt_account_view()
        self._chatgpt_account_views.append(self._photo_chatgpt_view)
        self._photo_gemini_disclosure = ft.Text("", size=16, color=COLOR_SECONDARY)
        self._photo_gemini_card = self._wrap_card(
            ft.Column(
                [self._photo_gemini_key, self._photo_gemini_disclosure],
                spacing=12,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            height=None,
            expand=False,
        )
        self._photo_openai_card = self._wrap_card(
            self._photo_openai_key,
            height=None,
            expand=False,
        )
        self._photo_remaining_promotion = ft.Text(
            t("settings.photo.remaining.promotion"),
            size=20,
            weight=ft.FontWeight.BOLD,
            color=COLOR_PRIMARY,
        )
        self._photo_remaining_card = self._wrap_card(
            ft.Column(
                [
                    ft.Row(
                        [self._photo_remaining_title, self._photo_remaining_promotion],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    ),
                    ft.Container(height=4),
                    self._photo_helium_section,
                    self._photo_managed_section,
                ],
                spacing=8,
            ),
            height=None,
            expand=False,
        )
        self._sync_photo_setting_cards()
        return SettingsPhotoSurfaceSlots(
            chatgpt_account=self._photo_chatgpt_view.card,
            openai_key=self._photo_openai_card,
            gemini_key=self._photo_gemini_card,
            custom_server=self._photo_server,
            enabled=self._wrap_unit_card(
                title=self._photo_enabled_title,
                value=self._photo_enabled_text,
            ),
            model=self._wrap_unit_card(title=self._photo_model_title, value=self._photo_model_text),
            route=self._wrap_unit_card(title=self._photo_route_title, value=self._photo_route_text),
            gemini_fallback=self._photo_fallback_card,
            remaining=self._photo_remaining_card,
            delete_translated=self._wrap_unit_card(
                title=self._photo_delete_title,
                value=self._photo_delete_text,
            ),
        )

    @staticmethod
    def _unit_card_title(text: str) -> ft.Text:
        return ft.Text(text, size=24, weight=ft.FontWeight.BOLD, color=COLOR_SECONDARY)

    def _sync_photo_setting_cards(self) -> None:
        general = self._general_snapshot
        enabled = general is None or general.photo_enabled
        delete_translated = general is not None and general.photo_delete_translated
        route = self._photo_route()
        fallback = self._photo_gemini_fallback()
        self._photo_enabled_text.content.value = t(
            "settings.photo.state.on" if enabled else "settings.photo.state.off"
        )
        self._photo_model_text.content.value = t(f"settings.photo.model.{self._photo_model()}")
        self._photo_route_text.content.value = t(f"settings.photo.route.{route}")
        self._photo_fallback_text.content.value = t(f"settings.photo.gemini_fallback.{fallback}")
        self._photo_gemini_disclosure.value = t(
            f"settings.photo.gemini_fallback.{fallback}.description"
        )
        self._photo_delete_text.content.value = t(
            "settings.photo.state.on" if delete_translated else "settings.photo.state.off"
        )
        value_controls = (
            self._photo_enabled_text,
            self._photo_model_text,
            self._photo_route_text,
            self._photo_fallback_text,
            self._photo_delete_text,
        )
        for control in value_controls:
            control.disabled = general is None
        self._photo_fallback_card.visible = general is not None and route == "gemini"
        self._photo_chatgpt_view.card.visible = general is not None and route == "chatgpt"
        self._photo_server_key.set_visible(route == "custom", surface=self._photo_server)
        if general is not None and route == "custom":
            for name, value in zip(
                self._photo_fields,
                (general.photo_base_url, general.photo_model, general.photo_extra_body_json),
                strict=True,
            ):
                control = self._photo_fields[name]
                control.label = t(f"settings.local_llm.{name}")
                if not general.photo_base_url and (
                    self._photo_fields["base_url"].error or self._photo_fields["extra_body"].error
                ):
                    continue
                control.value = value
                control.error = (
                    t("settings.local_llm.model.required")
                    if name == "model" and not value
                    else None
                )
        _update_control_if_mounted(self._photo_server)
        self._photo_openai_key.set_visible(
            general is not None and route == "openai", surface=self._photo_openai_card
        )
        self._photo_gemini_key.set_visible(
            general is not None and route == "gemini", surface=self._photo_gemini_card
        )
        if route == "chatgpt":
            self._sync_chatgpt_account_card()
        for card in (
            self._photo_chatgpt_view.card,
            self._photo_openai_card,
            self._photo_gemini_card,
            self._photo_fallback_card,
        ):
            _update_control_if_mounted(card)
        _update_control_if_mounted(self._photo_gemini_disclosure)
        if is_control_mounted(self):
            for control in value_controls:
                with contextlib.suppress(Exception):
                    control.update()
        self._sync_photo_status_cards()

    def _photo_route(self) -> str:
        general = self._general_snapshot
        return "managed" if general is None else general.photo_route

    def _photo_gemini_fallback(self) -> str:
        general = self._general_snapshot
        if general is None or general.photo_gemini_fallback not in PHOTO_GEMINI_FALLBACKS:
            return "managed"
        return general.photo_gemini_fallback

    def _photo_model(self) -> str:
        return _photo_model_for_route(self._photo_route())

    def _sync_photo_status_cards(self) -> None:
        status = self._photo_status
        route = self._photo_route()
        fallback = self._photo_gemini_fallback()
        managed = route == "managed"
        gemini = route == "gemini"
        if route == "custom":
            general = self._general_snapshot
            mode = general.photo_coordinates
            inferred = inferred_coordinates(general.photo_model)
            auto = mode == "auto"
            effective = inferred or (
                status.coordinates if status and status.route == "custom" else None
            )
            label = t(f"settings.photo.coordinates.{mode}")
            if auto and effective:
                label += f" · {t(f'settings.photo.coordinates.{effective}')}"
            _set_text_button_label(
                self._photo_coordinates, f"{t('settings.photo.coordinates.title')}: {label}"
            )
            self._photo_test.visible = auto and inferred is None
            self._photo_test.disabled = self._photo_testing
            _set_text_button_label(
                self._photo_test,
                t("settings.photo.testing" if self._photo_testing else "settings.photo.test"),
            )
            self._photo_hint.visible = self._photo_test.visible
            self._photo_hint.value = t(
                "settings.photo.tested" if effective else "settings.photo.test_hint"
            )
            _update_control_if_mounted(self._photo_server)
        self._photo_remaining_card.visible = managed or gemini
        self._photo_remaining_promotion.visible = managed
        self._photo_helium_section.visible = gemini
        self._photo_managed_section.visible = managed or (gemini and fallback == "managed")
        self._photo_managed_remaining_label.visible = gemini
        self._photo_helium_remaining_label.value = t("settings.photo.model.gemini")
        self._photo_managed_remaining_label.value = t("settings.photo.gemini_fallback.managed")
        if status is None:
            self._photo_remaining_bar.set_percent(None)
            self._photo_helium_remaining_bar.set_percent(None)
        else:
            self._photo_remaining_bar.set_count(status.remaining, status.allowance)
            self._photo_helium_remaining_bar.set_count(
                status.helium_remaining, GEMINI_PHOTO_DAILY_LIMIT
            )
        for control in (
            self._photo_remaining_card,
            self._photo_remaining_promotion,
            self._photo_helium_section,
            self._photo_managed_section,
            self._photo_helium_remaining_label,
            self._photo_managed_remaining_label,
            self._photo_remaining_bar,
            self._photo_helium_remaining_bar,
        ):
            _update_control_if_mounted(control)

    def set_photo_status(self, status: PhotoStatusSnapshot | None) -> None:
        self._photo_status = status
        self._sync_photo_status_cards()

    def refresh_photo_status(self) -> None:
        if (
            getattr(self, "photo_status", None) is None
            or self._photo_status_pending
            or self._photo_testing
            or self._photo_route() not in {"managed", "custom", "gemini"}
        ):
            return
        self._photo_status_pending = True
        self._schedule_page_task(self._refresh_photo_status)
        if getattr(self, "page", None) is None:
            self._photo_status_pending = False

    async def _refresh_photo_status(self) -> None:
        general = self._general_snapshot
        try:
            status = await self.photo_status()
        except Exception:
            status = PhotoStatusSnapshot(None)
        finally:
            self._photo_status_pending = False
        if general == self._general_snapshot:
            self.set_photo_status(status)
        elif is_control_mounted(self):
            self.refresh_photo_status()

    def _on_photo_enabled_click(self, e) -> None:
        if self._general_snapshot is None:
            return
        enabled = not self._general_snapshot.photo_enabled
        self._emit_runtime_basic(f"[Settings] Photo translation toggled: {enabled}")
        self._general_snapshot = replace(self._general_snapshot, photo_enabled=enabled)
        self._photo_enabled_text.content.value = t(
            "settings.photo.state.on" if enabled else "settings.photo.state.off"
        )
        self._animate_toggle(self._photo_enabled_text, enabled)
        self._emit_settings_changed(PhotoEnabledSettingsIntent(enabled))

    def _on_photo_model_click(self, e) -> None:
        _ = e
        if not is_control_mounted(self) or self._general_snapshot is None:
            return
        modal = SettingsModal(
            self.page,
            t("settings.photo.model.title"),
            [
                OptionItem(value=model, label=t(f"settings.photo.model.{model}"))
                for model in _PHOTO_MODEL_ROUTES
            ],
            self._on_photo_model_selected,
        )
        modal.open(self._photo_model())

    def _on_photo_model_selected(self, value: str) -> None:
        routes = _PHOTO_MODEL_ROUTES.get(value)
        if routes is None or value == self._photo_model():
            return
        self._on_photo_route_selected(routes[0])

    def _on_photo_route_click(self, e) -> None:
        _ = e
        if not is_control_mounted(self) or self._general_snapshot is None:
            return
        modal = SettingsModal(
            self.page,
            t("settings.photo.route.title"),
            [
                OptionItem(
                    value=route,
                    label=t(f"settings.photo.route.{route}"),
                    description=(
                        t("settings.photo.route.managed.description")
                        if route == "managed"
                        else None
                    ),
                )
                for route in _PHOTO_MODEL_ROUTES[self._photo_model()]
            ],
            self._on_photo_route_selected,
            show_description=True,
        )
        modal.open(self._photo_route())

    def _on_photo_route_selected(self, value: str) -> None:
        if (
            self._general_snapshot is None
            or value not in PHOTO_ROUTES
            or value == self._general_snapshot.photo_route
        ):
            return
        self._emit_runtime_basic(f"[Settings] Photo route selected: {value}")
        self._general_snapshot = replace(self._general_snapshot, photo_route=value)
        self._photo_status = None
        self._sync_photo_setting_cards()
        self._emit_settings_changed(PhotoRouteSettingsIntent(value))
        if value in {"managed", "gemini"}:
            self.refresh_photo_status()

    def _on_photo_fallback_click(self, e) -> None:
        _ = e
        if not is_control_mounted(self) or self._general_snapshot is None:
            return
        modal = SettingsModal(
            self.page,
            t("settings.photo.gemini_fallback.title"),
            [
                OptionItem(
                    value=fallback,
                    label=t(f"settings.photo.gemini_fallback.{fallback}"),
                    description=t(f"settings.photo.gemini_fallback.{fallback}.description"),
                )
                for fallback in PHOTO_GEMINI_FALLBACKS
            ],
            self._on_photo_fallback_selected,
            show_description=True,
        )
        modal.open(self._photo_gemini_fallback())

    def _on_photo_fallback_selected(self, value: str) -> None:
        if (
            self._general_snapshot is None
            or value not in PHOTO_GEMINI_FALLBACKS
            or value == self._general_snapshot.photo_gemini_fallback
        ):
            return
        self._emit_runtime_basic(f"[Settings] Photo Gemini fallback selected: {value}")
        self._general_snapshot = replace(self._general_snapshot, photo_gemini_fallback=value)
        self._sync_photo_setting_cards()
        self._emit_settings_changed(PhotoGeminiFallbackSettingsIntent(value))
        if self._general_snapshot.photo_route == "gemini" and value == "managed":
            self.refresh_photo_status()

    def _on_photo_delete_translated_click(self, e) -> None:
        if self._general_snapshot is None:
            return
        enabled = not self._general_snapshot.photo_delete_translated
        self._emit_runtime_basic(f"[Settings] Delete translated photos toggled: {enabled}")
        self._general_snapshot = replace(self._general_snapshot, photo_delete_translated=enabled)
        self._photo_delete_text.content.value = t(
            "settings.photo.state.on" if enabled else "settings.photo.state.off"
        )
        self._animate_toggle(self._photo_delete_text, enabled)
        self._emit_settings_changed(PhotoDeleteTranslatedSettingsIntent(enabled))

    def _gpu_llm_selected(self, settings: ProviderSettingsSnapshot) -> bool:
        model = settings.translation.model
        return (
            model in MANAGED_GEMMA_MODELS
            and settings.translation.connection == TranslationConnection.GPU
        )

    def _local_model_selected(self, settings: ProviderSettingsSnapshot | None = None) -> bool:
        current = settings or self._build_settings_with_provider_draft()
        return bool(
            current is not None
            and (
                self._active_stt_provider(current) in _LOCAL_STT_PROVIDERS
                or self._active_stt_provider(current, peer=True) in _LOCAL_STT_PROVIDERS
                or current.translation.model in MANAGED_GEMMA_MODELS
            )
        )

    @staticmethod
    def _physical_gpu_id(selected: str, devices: tuple[GpuDeviceOption, ...]) -> str:
        if any(device.device_id == selected for device in devices):
            return selected
        physical = selected.removeprefix("vulkan:")
        for device in devices:
            if device.device_id.startswith("gpu:") and device.backend_name == physical:
                return device.device_id
        return physical

    def _gpu_column_label(
        self,
        selected: str,
        devices: tuple[GpuDeviceOption, ...],
    ) -> str:
        if selected == "auto":
            return t("settings.gpu_device.auto")
        physical_id = self._physical_gpu_id(selected, devices)
        selected_device = next(
            (device for device in devices if device.device_id == physical_id), None
        )
        if selected_device is not None:
            prefix = (
                "Vulkan · " if selected.startswith("vulkan:") and selected != physical_id else ""
            )
            return prefix + selected_device.display_name
        return t("settings.gpu_device.unavailable", device=selected)

    def _sync_gpu_device_card(self) -> None:
        if not hasattr(self, "_gpu_device_text"):
            return
        settings = self._build_settings_with_provider_draft()
        asr_selected = settings.stt_gpu_device_id if settings is not None else "auto"
        llm_selected = settings.translation.gpu_device_id if settings is not None else "auto"
        asr_label = self._gpu_column_label(asr_selected, getattr(self, "_gpu_devices", ()))
        llm_label = self._gpu_column_label(llm_selected, getattr(self, "_llm_gpu_devices", ()))
        self._set_unit_card_value_text(self._gpu_device_text, asr_label)
        self._set_unit_card_value_text(self._gpu_llm_text, llm_label)
        visible = self._local_model_selected(settings)
        self._gpu_device_row.visible = visible
        _update_control_if_mounted(self._gpu_device_row)

    def set_gpu_devices(
        self,
        *,
        devices: tuple[GpuDeviceOption, ...] | None = None,
        llm_devices: tuple[GpuDeviceOption, ...] | None = None,
    ) -> None:
        if devices is not None:
            self._gpu_devices = devices
            modal = self._asr_gpu_modal
            if modal is not None and devices:
                self._asr_gpu_modal = None
                settings = self._build_settings_with_provider_draft()
                selected = settings.stt_gpu_device_id if settings else "auto"
                modal.replace_options(self._gpu_column_options(selected, devices))
        if llm_devices is not None:
            self._llm_gpu_devices = llm_devices
            modal = self._llm_gpu_modal
            self._llm_gpu_modal = None
            if modal is not None:
                settings = self._build_settings_with_provider_draft()
                selected = settings.translation.gpu_device_id if settings else "auto"
                modal.replace_options(self._gpu_column_options(selected, llm_devices))
        self._sync_gpu_device_card()

    @staticmethod
    def _gpu_backend_label(name: str) -> str:
        match = re.fullmatch(r"Vulkan\s*(\d+)", name.strip(), flags=re.IGNORECASE)
        if match is not None:
            return f"Vulkan {match.group(1)}"
        return name.strip()

    def _gpu_column_options(
        self,
        selected: str,
        devices: tuple[GpuDeviceOption, ...],
    ) -> list[OptionItem]:
        options = [
            OptionItem(
                value="auto",
                label=t("settings.gpu_device.auto"),
            )
        ]
        options.extend(
            OptionItem(
                value=device.device_id,
                label=device.display_name,
                description=(
                    self._gpu_backend_label(device.backend_name)
                    if sum(d.display_name == device.display_name for d in devices) > 1
                    else None
                ),
            )
            for device in devices
        )
        selected = self._physical_gpu_id(selected, devices)
        if selected != "auto" and all(device.device_id != selected for device in devices):
            options.append(
                OptionItem(
                    value=selected,
                    label=t("settings.gpu_device.unavailable", device=selected),
                )
            )
        return options

    def _open_gpu_column_modal(
        self,
        *,
        title: str,
        selected: str,
        devices: tuple[GpuDeviceOption, ...],
        on_select,
    ) -> SettingsModal:
        modal = SettingsModal(
            self.page,
            title,
            self._gpu_column_options(selected, devices),
            on_select,
            show_description=True,
        )
        modal.open(self._physical_gpu_id(selected, devices))
        if self.on_gpu_discovery_requested is not None:
            self.on_gpu_discovery_requested()
        return modal

    def _on_gpu_device_click(self, _event) -> None:
        if not is_control_mounted(self):
            return
        settings = self._build_settings_with_provider_draft()
        selected = settings.stt_gpu_device_id if settings is not None else "auto"
        self._asr_gpu_modal = self._open_gpu_column_modal(
            title=t("settings.gpu_device.asr"),
            selected=selected,
            devices=self._gpu_devices,
            on_select=self._on_gpu_device_selected,
        )

    def _on_llm_gpu_device_click(self, _event) -> None:
        if not is_control_mounted(self):
            return
        settings = self._build_settings_with_provider_draft()
        selected = settings.translation.gpu_device_id if settings is not None else "auto"
        self._llm_gpu_modal = self._open_gpu_column_modal(
            title=t("settings.gpu_device.llm"),
            selected=selected,
            devices=self._llm_gpu_devices,
            on_select=self._on_llm_gpu_device_selected,
        )

    def _build_model_assets_card(self, model_id: str | None = None) -> SettingsUnitCard:
        title = ft.Text(
            t("settings.model_assets"), size=24, weight=ft.FontWeight.BOLD, color=COLOR_SECONDARY
        )
        button = self._build_clickable_text(
            t("settings.model_assets.action"), lambda e: self._on_model_assets_click(e, model_id)
        )
        self._model_assets_labels.append((title, button))
        return self._wrap_unit_card(title=title, value=button)

    def _on_model_assets_click(self, _event, model_id: str | None = None) -> None:
        if self.on_open_model_assets is not None:
            self.on_open_model_assets(model_id)

    def _on_gpu_device_selected(self, value: str) -> None:
        if self._provider_snapshot is None:
            return
        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(draft, stt_gpu_device_id=value or "auto")
        self._record_provider_edit(SttGpuDeviceEdit(self._provider_draft.stt_gpu_device_id))
        self.has_provider_changes = True
        self._sync_gpu_device_card()

    def _on_llm_gpu_device_selected(self, value: str) -> None:
        if self._provider_snapshot is None:
            return
        draft = self._ensure_provider_settings_draft()
        translation = replace(draft.translation, gpu_device_id=value or "auto")
        self._provider_draft = replace(draft, translation=translation)
        self._record_provider_edit(LlmGpuDeviceEdit(translation.gpu_device_id))
        self.has_provider_changes = True
        self._sync_gpu_device_card()

    def _http_extension_modal_options(self) -> list[OptionItem]:
        options = [OptionItem(value="", label=t("settings.http_extension.none"))]
        options.extend(
            OptionItem(
                value=loaded.definition.id,
                label=loaded.definition.name,
                description=loaded.definition.description or None,
            )
            for loaded in self._http_extension_snapshot.extensions
        )
        return options

    def _sync_http_extension_credentials(self, extension) -> None:
        self._http_extension_reveal_motion.reset(update=False)
        self._http_extension_secret_fields = {}
        self._http_extension_secret_dirty.clear()
        secret_values: dict[str, str] = {}
        if extension is not None and self._settings_secrets is not None:
            keys = tuple(
                http_extension_secret_key(extension.id, secret.id) for secret in extension.secrets
            )
            result = self._settings_secrets.load_values(keys)
            if result.error_message is not None:
                self._emit_runtime_basic(result.error_message, level=logging.WARNING)
            if result.snapshot is not None:
                secret_values = {
                    secret.id: result.snapshot.get(
                        http_extension_secret_key(extension.id, secret.id)
                    )
                    or ""
                    for secret in extension.secrets
                }
        controls: list[ft.Control] = []
        if extension is not None:
            for secret in extension.secrets:
                field = ft.TextField(
                    label=t("settings.http_extension.api_key"),
                    value=secret_values.get(secret.id, ""),
                    password=True,
                    can_reveal_password=False,
                    border_radius=12,
                    border_color=COLOR_DIVIDER,
                    focused_border_color=COLOR_PRIMARY,
                    expand=True,
                    text_size=24,
                    color=COLOR_NEUTRAL_DARK,
                    label_style=ft.TextStyle(
                        size=18,
                        weight=ft.FontWeight.BOLD,
                        color=COLOR_NEUTRAL_DARK,
                    ),
                    on_change=lambda _event, secret_id=secret.id: (
                        self._http_extension_secret_dirty.add(secret_id)
                    ),
                    on_blur=lambda _event, secret_id=secret.id: self._on_http_extension_secret_blur(
                        secret_id
                    ),
                )
                field.suffix = PasswordRevealButton(field, scope=self._http_extension_reveal_motion)
                self._http_extension_secret_fields[secret.id] = field
                controls.append(field)
        self._http_extension_credentials.controls = controls
        _update_control_if_mounted(self._http_extension_credentials)

    def _sync_http_extension_card(
        self,
        settings: ProviderSettingsSnapshot | None = None,
        *,
        force_credentials: bool = False,
    ) -> None:
        if not hasattr(self, "_http_extension_row"):
            return
        if settings is None:
            settings = self._build_settings_with_provider_draft()
        if settings is None:
            return
        is_custom = settings.translation.model == TranslationModel.CUSTOM_HTTP
        self._http_extension_row.visible = is_custom
        self._http_extension_host.visible = is_custom
        set_credential_visibility(
            self._http_extension_credentials, is_custom, scope=self._http_extension_reveal_motion
        )
        if not is_custom:
            _update_control_if_mounted(self._http_extension_host)
            _update_control_if_mounted(self._http_extension_credentials)
            return
        selected_id = settings.translation.http_extension_id
        loaded = self._http_extension_snapshot.get(selected_id)
        selected_changed = selected_id != self._http_extension_selected_id
        self._set_unit_card_value_text(
            self._http_extension_text,
            loaded.definition.name if loaded else t("settings.http_extension.none"),
        )
        if selected_changed or force_credentials:
            self._sync_http_extension_credentials(loaded.definition if loaded else None)
            self._http_extension_selected_id = selected_id
        _update_control_if_mounted(self._http_extension_host)
        _update_control_if_mounted(self._http_extension_credentials)

    def _on_http_extension_click(self, _event) -> None:
        if not is_control_mounted(self):
            return
        settings = self._build_settings_with_provider_draft()
        selected = settings.translation.http_extension_id if settings is not None else ""
        SettingsModal(
            self.page,
            t("settings.http_extension.title"),
            self._http_extension_modal_options(),
            self._on_http_extension_selected,
            show_description=True,
        ).open(selected)

    def _on_http_extension_selected(self, value: str) -> None:
        if self._provider_snapshot is None:
            return
        draft = self._ensure_provider_settings_draft()
        translation = replace(draft.translation, http_extension_id=value or "")
        self._provider_draft = replace(draft, translation=translation)
        self._record_provider_edit(TranslationHttpExtensionEdit(translation.http_extension_id))
        self.has_provider_changes = True
        self._sync_http_extension_card(self._provider_draft, force_credentials=True)

    def _on_http_extension_secret_blur(self, secret_id: str) -> None:
        http_extension_id = self._http_extension_selected_id
        field = self._http_extension_secret_fields.get(secret_id)
        if (
            not http_extension_id
            or field is None
            or secret_id not in self._http_extension_secret_dirty
        ):
            return
        value = (field.value or "").strip()
        self._http_extension_secret_dirty.discard(secret_id)
        result = self._on_secret_change(
            http_extension_secret_key(http_extension_id, secret_id),
            value,
        )
        if inspect.isawaitable(result):
            self._schedule_page_task(self._finish_http_extension_secret_save, result)

    async def _finish_http_extension_secret_save(self, result) -> None:
        succeeded = await result
        if succeeded is False and self.show_snackbar is not None:
            self.show_snackbar(
                t("settings.http_extension.credential_save_failed"),
                COLOR_ERROR,
            )

    def _schedule_page_task(self, callback: Callable[..., object], *args: object) -> None:
        page = getattr(self, "page", None)
        if page is not None:
            page.run_task(callback, *args)

    def _on_http_extension_open_folder(self, _event) -> None:
        self._bounce_card(self._http_extension_path_text)
        try:
            self._http_extensions.open_directory()
        except Exception:
            if self.show_snackbar is not None:
                self.show_snackbar(
                    t("settings.http_extension.open_folder_failed"),
                    COLOR_ERROR,
                )

    def _on_http_extension_reload(self, _event) -> None:
        self._bounce_card(self._http_extension_refresh_icon)
        settings = self._build_settings_with_provider_draft()
        previous_snapshot = self._http_extension_snapshot
        active_settings = self._provider_snapshot
        selected_id = (
            active_settings.translation.http_extension_id
            if active_settings is not None
            and active_settings.translation.model == TranslationModel.CUSTOM_HTTP
            else None
        )
        previous_selected = previous_snapshot.get(selected_id) if selected_id else None
        self._http_extension_snapshot = self._http_extensions.reload()
        current_selected = self._http_extension_snapshot.get(selected_id) if selected_id else None
        self._sync_http_extension_card(settings, force_credentials=True)
        if self._http_extension_snapshot.errors and self.show_snackbar is not None:
            self.show_snackbar(
                t(
                    "settings.http_extension.reload_errors",
                    count=len(self._http_extension_snapshot.errors),
                ),
                COLOR_WARNING,
            )
        if (
            active_settings is not None
            and active_settings.translation.model == TranslationModel.CUSTOM_HTTP
            and (
                previous_selected is None
                and current_selected is not None
                or previous_selected is not None
                and current_selected is None
                or previous_selected is not None
                and current_selected is not None
                and previous_selected.fingerprint != current_selected.fingerprint
            )
            and self.on_providers_changed is not None
        ):
            self._http_extension_runtime_reload_pending = True
            self.on_providers_changed()

    def consume_http_extension_runtime_reload(self) -> bool:
        pending = self._http_extension_runtime_reload_pending
        self._http_extension_runtime_reload_pending = False
        return pending

    def _get_llm_modal_value(self, settings: ProviderSettingsSnapshot) -> str:
        if settings.self_voice_route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            return GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
        model = settings.translation.model
        if model == TranslationModel.MANAGED_GEMMA:
            connection = settings.translation.connection
            if connection == TranslationConnection.GPU:
                return "managed_gemma_gpu"
            return "managed_gemma_cpu"
        return model.value

    def _translation_model_display_label(self, model: TranslationModel) -> str:
        return t(_TRANSLATION_MODEL_LABEL_KEYS[model])

    def _translation_connection_display_label(
        self, connection: TranslationConnection, model: TranslationModel
    ) -> str:
        if connection == TranslationConnection.OFFICIAL_BYOK:
            return t(_OFFICIAL_CONNECTION_LABEL_KEYS[model])
        return t(_TRANSLATION_CONNECTION_LABEL_KEYS[connection])

    def _translation_connection_display_description(self, connection: TranslationConnection) -> str:
        key = _TRANSLATION_CONNECTION_DESCRIPTION_KEYS.get(connection)
        return t(key) if key else ""

    def _set_translation_connection_text(self, text: str) -> None:
        text_control = self._translation_connection_text.content
        text_control.value = text
        text_control.size = 28

    def _sync_translation_connection_title(self, settings: ProviderSettingsSnapshot) -> None:
        title = getattr(self, "_translation_connection_title", None)
        if title is None:
            return
        title.value = t("settings.translation_connection")

    def _stored_openrouter_selection_alias(
        self, settings: ProviderSettingsSnapshot
    ) -> OpenRouterSelectionAlias | None:
        if settings.openrouter_selection_alias is None:
            if settings.openrouter_selected_source == OpenRouterCredentialSource.NONE:
                return None
            return _derive_openrouter_selection_alias(
                settings.openrouter_llm_model,
                settings.openrouter_selected_source,
            )
        try:
            profile_for_alias(settings.openrouter_selection_alias.value)
            return settings.openrouter_selection_alias
        except KeyError:
            if settings.openrouter_selected_source == OpenRouterCredentialSource.NONE:
                return None
            return _derive_openrouter_selection_alias(
                settings.openrouter_llm_model,
                settings.openrouter_selected_source,
            )

    def _display_openrouter_selection_alias(
        self, settings: ProviderSettingsSnapshot
    ) -> OpenRouterSelectionAlias:
        stored_alias = self._stored_openrouter_selection_alias(settings)
        if stored_alias is not None:
            return stored_alias
        if settings.openrouter_llm_model == OpenRouterLLMModel.GPT_6_LUNA:
            return OpenRouterSelectionAlias.GPT_6_LUNA_BYOK
        if settings.openrouter_llm_model == OpenRouterLLMModel.QWEN_35_FLASH_02_23:
            return OpenRouterSelectionAlias.QWEN35_FLASH_MANAGED
        if settings.openrouter_llm_model == OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41:
            return OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_MANAGED
        return OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED

    def _openrouter_selection_profile(self, settings: ProviderSettingsSnapshot | None):
        if settings is None:
            return None
        try:
            return profile_for_alias(self._display_openrouter_selection_alias(settings).value)
        except KeyError:
            return None

    def _get_llm_display_label(self, settings: ProviderSettingsSnapshot) -> str:
        if settings.self_voice_route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            return t("settings.voice_translation.gemini-4-live-translate")
        model = settings.translation.model
        if model == TranslationModel.MANAGED_GEMMA:
            if settings.translation.connection == TranslationConnection.GPU:
                return t("provider.managed_gemma_gpu")
            return t("provider.managed_gemma_cpu")
        return self._translation_model_display_label(model)

    def _get_translation_connection_display_label(
        self,
        settings: ProviderSettingsSnapshot | None,
    ) -> str:
        if settings is None:
            return self._translation_connection_display_label(
                TranslationConnection.MANAGED, TranslationModel.GEMMA4_26B_31B
            )
        if settings.self_voice_route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            return t("settings.translation_connection.google_ai_studio")
        return self._translation_connection_display_label(
            settings.translation.connection, settings.translation.model
        )

    def _telemetry_enabled_display_label(
        self,
        settings: GeneralSettingsSnapshot | None,
    ) -> str:
        enabled = settings.telemetry_enabled if settings is not None else True
        return t("settings.telemetry.state.on" if enabled else "settings.telemetry.state.off")

    def _sync_telemetry_enabled_card(
        self,
        settings: GeneralSettingsSnapshot | None = None,
    ) -> None:
        if settings is None:
            settings = self._general_snapshot
        self._set_unit_card_value_text(
            self._telemetry_enabled_text,
            self._telemetry_enabled_display_label(settings),
        )

    def _sync_activation_notice_card(self) -> None:
        settings = self._general_snapshot
        enabled = settings.activation_notice_enabled if settings is not None else True
        self._set_unit_card_value_text(
            self._activation_notice_button,
            t("settings.option.on" if enabled else "settings.option.off"),
        )
        self._activation_notice_button.disabled = settings is None
        _update_control_if_mounted(self._activation_notice_button)

    def _active_prompt_key_for_settings(
        self,
        settings: ProviderSettingsSnapshot | None,
    ) -> str:
        if settings is None:
            return "openrouter"
        if settings.llm_provider == LLMProviderName.INDEX_TRANSLATE:
            return "index_translate"
        if settings.llm_provider == LLMProviderName.OPENROUTER:
            return "openrouter"
        if settings.llm_provider in (LLMProviderName.OPENAI, LLMProviderName.CHATGPT):
            return "openai"
        if settings.llm_provider == LLMProviderName.DEEPSEEK:
            return "deepseek"
        if settings.llm_provider == LLMProviderName.LOCAL_LLM:
            return "local_llm"
        if settings.llm_provider == LLMProviderName.MANAGED_GEMMA:
            return "managed_gemma"
        return "qwen"

    def _active_prompt_key(self) -> str:
        return self._active_prompt_key_for_settings(self._build_settings_with_provider_draft())

    def _ensure_provider_prompt_value(
        self,
        settings: ProviderSettingsSnapshot,
        provider_name: str,
    ) -> str:
        prompt = self._prompt_editor.value
        if prompt.strip():
            return prompt
        prompt = load_prompt_for_provider(provider_name)
        return prompt

    def _current_source_language(self) -> str:
        if self._prompt_snapshot is None:
            return "en"
        return self._prompt_snapshot.source_language

    def _sync_prompt_tab_copy(self) -> None:
        peer_auto_languages_title = getattr(self, "_peer_auto_languages_title", None)
        if peer_auto_languages_title is not None:
            peer_auto_languages_title.value = t("settings.peer_auto_languages.title")
        if is_control_mounted(self):
            if peer_auto_languages_title is not None:
                with contextlib.suppress(Exception):
                    peer_auto_languages_title.update()

    def _sync_custom_vocabulary_editor_from_settings(self, *, preserve_input: bool = False) -> None:
        if self._prompt_snapshot is None:
            self._custom_vocab_tag_editor.set_terms([])
            self._custom_vocab_tag_editor.clear_input()
            return

        self._custom_vocab_tag_editor.set_terms(list(self._prompt_snapshot.custom_vocabulary_terms))
        if not preserve_input:
            self._custom_vocab_tag_editor.clear_input()

    def bind_recent_language_queue(self, dashboard: object) -> None:
        """Point the hint editor at the dashboard's shared recent-language queue."""
        codes = getattr(dashboard, "recent_language_codes", None)
        remember = getattr(dashboard, "remember_recent_language", None)
        editor = getattr(self, "_peer_auto_languages_editor", None)
        if editor is None or not callable(codes) or not callable(remember):
            return
        editor.bind_recent_languages(codes=codes, remember=remember)

    def _sync_peer_auto_languages_editor(
        self,
        settings: GeneralSettingsSnapshot | None = None,
    ) -> None:
        if not hasattr(self, "_peer_auto_languages_editor"):
            return
        settings = settings or self._general_snapshot
        languages = () if settings is None else tuple(settings.peer_expected_languages)
        pending = self._peer_auto_languages_pending
        if pending is not None and languages != pending:
            if (
                self._general_snapshot is not None
                and self._general_snapshot.peer_expected_languages != pending
            ):
                self._general_snapshot = replace(
                    self._general_snapshot,
                    peer_expected_languages=pending,
                )
            self._peer_auto_languages_editor.set_terms(list(pending))
            return
        self._peer_auto_languages_pending = None
        self._peer_auto_languages_editor.set_terms(list(languages))

    def _set_peer_auto_languages(self, languages: list[str]) -> None:
        if self._general_snapshot is None:
            return
        normalized = tuple(
            dict.fromkeys(language.strip() for language in languages if language.strip())
        )
        if self._general_snapshot.peer_expected_languages == normalized:
            return
        self._peer_auto_languages_pending = normalized
        self._general_snapshot = replace(
            self._general_snapshot,
            peer_expected_languages=normalized,
        )
        self._peer_auto_languages_editor.set_terms(
            list(normalized), animate_new=self._settings_hub.active_key == "models"
        )
        recent_languages = self._peer_auto_languages_editor.recent_language_codes()
        self._emit_settings_changed(PeerExpectedLanguagesIntent(normalized, recent_languages))

    def _on_peer_auto_languages_add(self, language: str) -> None:
        if self._general_snapshot is None:
            return
        self._set_peer_auto_languages([*self._general_snapshot.peer_expected_languages, language])

    def _on_peer_auto_languages_remove(self, language: str) -> None:
        if self._general_snapshot is None:
            return
        self._set_peer_auto_languages(
            [
                current
                for current in self._general_snapshot.peer_expected_languages
                if current != language
            ]
        )

    @property
    def managed_trial_usage_state(self) -> dict[str, object]:
        return {
            "visible": self._managed_trial_usage_visible,
            "remaining_percent": self._managed_trial_usage_remaining_percent,
        }

    def _is_managed_translation_connection_selected(
        self,
        settings: ProviderSettingsSnapshot | None,
    ) -> bool:
        if settings is None:
            return False
        return settings.translation.connection in (
            TranslationConnection.MANAGED,
            TranslationConnection.MANAGED_CHINA,
        )

    def _managed_key_card_visible_for(
        self,
        settings: ProviderSettingsSnapshot | None,
    ) -> bool:
        return self._is_managed_translation_connection_selected(settings)

    def _sync_managed_key_card(
        self,
        settings: ProviderSettingsSnapshot | None = None,
    ) -> None:
        if settings is None:
            settings = self._build_settings_with_provider_draft()
        visible = self._managed_key_card_visible_for(settings)
        self._managed_key_card.visible = visible
        self._sync_managed_trial_usage_bar(settings)

    def _repaint_managed_key_card(self) -> None:
        self._repaint_managed_key_dynamic_controls()
        _update_control_if_mounted(self._managed_key_card)
        _update_control_if_mounted(self._api_keys_column)
        if hasattr(self, "_settings_hub"):
            _update_control_if_mounted(self._settings_hub.body_by_key["models"])

    def _repaint_managed_key_dynamic_controls(self) -> None:
        usage_repaint = getattr(self._managed_trial_usage_bar, "repaint_dynamic_controls", None)
        if callable(usage_repaint):
            usage_repaint()
        else:
            for control_name in ("_fill_segments", "_remaining_text"):
                control = getattr(self._managed_trial_usage_bar, control_name, None)
                if control is not None:
                    _update_control_if_mounted(control)
        _update_control_if_mounted(self._managed_trial_usage_bar)

    def set_managed_trial_usage_state(
        self, *, visible: bool, remaining_percent: int | None = None
    ) -> None:
        self._managed_trial_usage_visible = bool(visible)
        if self._managed_trial_usage_visible and remaining_percent is not None:
            self._managed_trial_usage_remaining_percent = max(0, min(100, int(remaining_percent)))
        else:
            self._managed_trial_usage_remaining_percent = None
        self._sync_managed_key_card()
        if is_control_mounted(self):
            with contextlib.suppress(Exception):
                self._repaint_managed_key_card()

    def set_managed_key_state(
        self,
        *,
        visible: bool,
        remaining_percent: int | None = None,
    ) -> None:
        usage_visible = bool(visible)
        card_visible = self._managed_key_card_visible_for(
            self._build_settings_with_provider_draft()
        )
        self._managed_trial_usage_visible = usage_visible
        if usage_visible and remaining_percent is not None:
            self._managed_trial_usage_remaining_percent = max(0, min(100, int(remaining_percent)))
        else:
            self._managed_trial_usage_remaining_percent = None

        self._managed_key_card.visible = card_visible
        self._managed_trial_usage_bar.visible = card_visible
        self._managed_trial_usage_bar.set_percent(
            self._managed_trial_usage_remaining_percent if card_visible else None
        )
        self._repaint_managed_key_card()

    def _build_settings_with_provider_draft(self) -> ProviderSettingsSnapshot | None:
        return self._provider_draft or self._provider_snapshot

    def _ensure_provider_settings_draft(self) -> ProviderSettingsSnapshot:
        assert self._provider_snapshot is not None
        if self._provider_draft is None:
            self._provider_draft = self._provider_snapshot
        return self._provider_draft

    def _record_provider_edit(self, edit: ProviderSettingsEdit) -> None:
        self._provider_edits[type(edit)] = edit

    def _translation_selection_edit(
        self,
        selection: TranslationSelectionSnapshot,
    ) -> TranslationSelectionEdit:
        committed_history = (
            {}
            if self._provider_snapshot is None
            else dict(self._provider_snapshot.translation.connection_history)
        )
        return TranslationSelectionEdit(
            selection,
            tuple(
                (model, connection)
                for model, connection in selection.connection_history
                if committed_history.get(model) != connection
            ),
        )

    def _active_stt_provider(
        self, settings: ProviderSettingsSnapshot, *, peer: bool = False
    ) -> STTProviderName | None:
        route = settings.peer_voice_route if peer else settings.self_voice_route
        if route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            return None
        return display_stt_provider(
            settings.peer_stt_provider if peer else settings.stt_provider,
            custom_mode=settings.custom_stt_mode,
        )

    def _stt_option_item(self, provider: STTProviderName) -> OptionItem:
        return OptionItem(
            value=provider.value,
            label=provider_label(provider.value).replace("\n", " "),
            description=t(f"provider.{provider.value}.description", default=""),
            section=t(_STT_SECTION_BY_PROVIDER[provider]),
        )

    def _local_llm_extra_body_error_message(
        self,
        message_key: str,
        **kwargs: object,
    ) -> str:
        if "key" not in kwargs:
            return t(message_key, **kwargs)
        template = t(message_key)
        with contextlib.suppress(Exception):
            return template.format(**kwargs)
        return template

    def _show_local_llm_extra_body_error(self, message_key: str, **kwargs: object) -> None:
        message = self._local_llm_extra_body_error_message(message_key, **kwargs)
        self._local_llm_extra_body_error_key = message_key
        self._local_llm_extra_body_error_kwargs = dict(kwargs)
        self._local_llm_extra_body_error.value = message
        self._local_llm_extra_body_error.visible = True
        self._local_llm_extra_body.error = message
        _update_control_if_mounted(self._local_llm_extra_body)
        _update_control_if_mounted(self._local_llm_extra_body_error)

    def _on_local_llm_field_change(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        current = self._provider_draft or self._provider_snapshot
        if current.llm_provider != LLMProviderName.LOCAL_LLM:
            return
        self._ensure_provider_settings_draft()
        self.has_provider_changes = True

    def _clear_local_llm_extra_body_error(self) -> None:
        self._local_llm_extra_body_error_key = ""
        self._local_llm_extra_body_error_kwargs = {}
        self._local_llm_extra_body_error.value = ""
        self._local_llm_extra_body_error.visible = False
        self._local_llm_extra_body.error = None
        _update_control_if_mounted(self._local_llm_extra_body)
        _update_control_if_mounted(self._local_llm_extra_body_error)

    def _on_local_llm_base_url_change_end(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        raw_value = self._local_llm_base_url.value or ""
        try:
            normalized = normalize_local_llm_base_url(raw_value)
        except ValueError:
            self._local_llm_base_url.error = t("settings.local_llm.base_url.invalid")
            _update_control_if_mounted(self._local_llm_base_url)
            return

        self._local_llm_base_url.error = None
        self._local_llm_base_url.value = normalized
        current = self._provider_draft or self._provider_snapshot
        if current.local_llm_base_url != normalized:
            draft = self._ensure_provider_settings_draft()
            self._provider_draft = replace(draft, local_llm_base_url=normalized)
            self._record_provider_edit(LocalLlmBaseUrlEdit(self._provider_draft.local_llm_base_url))
            self.has_provider_changes = True
        _update_control_if_mounted(self._local_llm_base_url)

    def _on_local_llm_model_change_end(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        model = (self._local_llm_model.value or "").strip()
        if not model:
            self._local_llm_model.error = t("settings.local_llm.model.required")
            _update_control_if_mounted(self._local_llm_model)
            return

        self._local_llm_model.error = None
        self._local_llm_model.value = model
        current = self._provider_draft or self._provider_snapshot
        if current.local_llm_model != model:
            draft = self._ensure_provider_settings_draft()
            self._provider_draft = replace(draft, local_llm_model=model)
            self._record_provider_edit(LocalLlmModelEdit(self._provider_draft.local_llm_model))
            self.has_provider_changes = True
        _update_control_if_mounted(self._local_llm_model)

    def _on_local_llm_extra_body_change_end(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        raw = (self._local_llm_extra_body.value or "").strip()
        try:
            parsed = (
                {"reasoning_effort": "none", "temperature": 0.6}
                if not raw
                else json.loads(raw, parse_constant=_reject_json_constant)
            )
        except json.JSONDecodeError:
            self._show_local_llm_extra_body_error("settings.local_llm.extra_body.invalid_json")
            return

        if not isinstance(parsed, dict):
            self._show_local_llm_extra_body_error("settings.local_llm.extra_body.must_be_object")
            return

        lowered = {str(key).lower() for key in parsed}
        reserved = LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS.intersection(lowered)
        if reserved:
            self._show_local_llm_extra_body_error(
                "settings.local_llm.extra_body.reserved_key",
                key=sorted(reserved)[0],
            )
            return

        sensitive = LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS.intersection(lowered)
        if sensitive:
            self._show_local_llm_extra_body_error(
                "settings.local_llm.extra_body.sensitive_key",
                key=sorted(sensitive)[0],
            )
            return

        try:
            json.dumps(parsed, allow_nan=False)
        except TypeError, ValueError:
            self._show_local_llm_extra_body_error("settings.local_llm.extra_body.not_serializable")
            return

        normalized = copy.deepcopy(parsed)
        normalized_text = json.dumps(
            normalized,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        current = self._provider_draft or self._provider_snapshot
        if current.local_llm_extra_body_json != normalized_text:
            draft = self._ensure_provider_settings_draft()
            self._provider_draft = replace(draft, local_llm_extra_body_json=normalized_text)
            self._record_provider_edit(
                LocalLlmExtraBodyEdit(self._provider_draft.local_llm_extra_body_json)
            )
            self.has_provider_changes = True
        self._local_llm_extra_body.value = normalized_text
        self._clear_local_llm_extra_body_error()
        _update_control_if_mounted(self._local_llm_extra_body)

    def _commit_local_llm_fields_from_controls(self) -> None:
        if self._provider_snapshot is None:
            return
        current = self._provider_draft or self._provider_snapshot
        if current.llm_provider != LLMProviderName.LOCAL_LLM:
            return
        self._on_local_llm_base_url_change_end(None)
        self._on_local_llm_model_change_end(None)
        self._on_local_llm_extra_body_change_end(None)

    def _stage_prompt_draft(self, value: str) -> None:
        if self._prompt_snapshot is None:
            return
        committed_prompt = self._committed_prompt_value()
        self.has_pending_prompt_changes = value != committed_prompt
        if self.has_pending_prompt_changes:
            self._record_provider_edit(SystemPromptEdit(value))
        else:
            self._provider_edits.pop(SystemPromptEdit, None)

    def _committed_prompt_value(self) -> str:
        if self._prompt_snapshot is None:
            return ""
        return self._prompt_snapshot.system_prompt

    def _build_provider_apply_intent(self) -> ProviderApplyIntent | None:
        self._commit_local_llm_fields_from_controls()
        if self._provider_snapshot is None:
            return None
        return ProviderApplyIntent(tuple(self._provider_edits.values()))

    def consume_immediate_provider_apply_settings(self) -> ProviderApplyIntent | None:
        intent = self._immediate_provider_apply_intent
        self._immediate_provider_apply_intent = None
        return intent

    def build_provider_apply_settings(self) -> ProviderApplyIntent | None:
        return self._build_provider_apply_intent()

    def acknowledge_provider_apply_settings(self, intent: ProviderApplyIntent) -> None:
        snapshot = self._provider_snapshot
        if snapshot is None:
            return
        for edit in intent.edits:
            edit_type = type(edit)
            field_name = _DRAFT_PROVIDER_FIELDS.get(edit_type)
            translation_field = _DRAFT_TRANSLATION_FIELDS.get(edit_type)
            if edit_type is TranslationSelectionEdit:
                selection = edit.selection
                history = dict(snapshot.translation.connection_history)
                history.update(edit.history_updates)
                translation = replace(
                    snapshot.translation,
                    model=selection.model,
                    connection=selection.connection,
                    connection_history=tuple(history.items()),
                    previous_llm_model=selection.previous_llm_model,
                )
                snapshot = self._provider_snapshot_with_translation(snapshot, translation)
            elif field_name is not None:
                value = getattr(edit, fields(edit)[0].name)
                snapshot = replace(snapshot, **{field_name: value})
            elif translation_field is not None:
                value = getattr(edit, fields(edit)[0].name)
                snapshot = replace(
                    snapshot,
                    translation=replace(snapshot.translation, **{translation_field: value}),
                )
            elif edit_type is SystemPromptEdit and self._prompt_snapshot is not None:
                self._prompt_snapshot = replace(self._prompt_snapshot, system_prompt=edit.value)
            if self._provider_edits.get(edit_type) == edit:
                del self._provider_edits[edit_type]
        self._provider_snapshot = snapshot
        self.has_provider_changes = any(
            edit_type is not SystemPromptEdit for edit_type in self._provider_edits
        )
        self.has_pending_prompt_changes = (
            self._prompt_snapshot is not None
            and self._prompt_editor.value != self._prompt_snapshot.system_prompt
        )
        if not self.has_provider_changes:
            self._provider_draft = None

    def acknowledge_prompt_apply_settings(self, intent: PromptApplyIntent) -> None:
        if self._prompt_snapshot is None:
            return
        self._prompt_snapshot = replace(self._prompt_snapshot, system_prompt=intent.value)
        self._stage_prompt_draft(self._prompt_editor.value)

    def _rebase_provider_draft(self, provider: ProviderSettingsSnapshot) -> None:
        if self._provider_draft is None:
            return
        updates: dict[str, object] = {}
        translation_updates: dict[str, object] = {}
        for edit_type, edit in self._provider_edits.items():
            field_name = _DRAFT_PROVIDER_FIELDS.get(edit_type)
            if edit_type is TranslationSelectionEdit:
                selection = edit.selection
                history = dict(provider.translation.connection_history)
                history.update(edit.history_updates)
                translation_updates.update(
                    model=selection.model,
                    connection=selection.connection,
                    connection_history=tuple(history.items()),
                    previous_llm_model=selection.previous_llm_model,
                )
            elif field_name is not None:
                updates[field_name] = getattr(edit, fields(edit)[0].name)
            translation_field = _DRAFT_TRANSLATION_FIELDS.get(edit_type)
            if translation_field is not None:
                translation_updates[translation_field] = getattr(edit, fields(edit)[0].name)
        if translation_updates:
            updates["translation"] = replace(provider.translation, **translation_updates)
        self._provider_draft = replace(provider, **updates)
        if TranslationSelectionEdit in self._provider_edits:
            self._provider_draft = self._provider_snapshot_with_translation(
                self._provider_draft, self._provider_draft.translation
            )

    # --- Load Settings ---
    def load_from_settings(
        self,
        *,
        provider: ProviderSettingsSnapshot,
        general: GeneralSettingsSnapshot,
        prompt: PromptSettingsSnapshot,
        overlay: OverlaySettingsSnapshot,
        config_path: Path,
        preserve_custom_vocab_draft: bool = False,
    ) -> SettingsRenderResult:
        """Load current settings into the UI."""
        if (
            provider != self._provider_snapshot
            or general != self._general_snapshot
            or overlay != self._overlay_snapshot
        ):
            self._reset_card_motion()
        previous = self._build_settings_with_provider_draft()
        selection_changed = (
            self._provider_snapshot is not None
            and self._provider_snapshot.translation != provider.translation
        )
        raw_drafts = []
        if selection_changed and previous is not None:
            for control, field_name in (
                (self._local_llm_base_url, "local_llm_base_url"),
                (self._local_llm_model, "local_llm_model"),
                (self._local_llm_extra_body, "local_llm_extra_body_json"),
                (self._custom_stt_endpoint, "custom_stt_endpoint"),
                (self._custom_stt_model, "custom_stt_model"),
                (self._custom_stt_extra, "custom_stt_extra_json"),
            ):
                if control.value != getattr(previous, field_name):
                    raw_drafts.append((control, control.value, control.error))
        preserve_vocabulary_input = (
            selection_changed
            and self._prompt_snapshot is not None
            and self._prompt_snapshot.source_language == prompt.source_language
        )
        self._rebase_provider_draft(provider)
        draft = self._provider_draft
        prompt_draft = self._prompt_editor.value if self.has_pending_prompt_changes else None
        self._provider_snapshot = provider
        self._general_snapshot = general
        self._voice_panel.sync(general)
        self._prompt_snapshot = prompt
        self._overlay_snapshot = overlay
        self._config_path = config_path
        self._http_extension_runtime_reload_pending = False
        display_provider = draft or provider
        self._desktop_overlay_pending_size_preset = None
        if not self._desktop_overlay_runtime_lock_applies():
            self._desktop_overlay_pending_locked = None
            self._desktop_overlay_captions_locked = False
        if self._overlay_state == "off":
            self._overlay_runtime_target = self._current_overlay_target()
        self._sync_clickable_text_control_fonts(font_for_language(general.locale))

        # UI Language
        self._ui_text.content.value = locale_label(general.locale)

        self._sync_stt_provider_labels(display_provider)
        self._update_api_visibility()
        self._sync_gpu_device_card()

        # LLM Provider
        self._set_unit_card_value_text(
            self._llm_text,
            self._get_llm_display_label(display_provider),
        )
        self._set_translation_connection_text(
            self._get_translation_connection_display_label(display_provider),
        )
        self._sync_translation_connection_title(display_provider)
        self._local_llm_base_url.value = display_provider.local_llm_base_url
        self._local_llm_base_url.error = None
        self._local_llm_model.value = display_provider.local_llm_model
        self._local_llm_model.error = None
        self._local_llm_extra_body.value = display_provider.local_llm_extra_body_json
        self._clear_local_llm_extra_body_error()
        self._sync_custom_stt_card(display_provider)

        self._sync_qwen_connection_controls(display_provider)

        # Audio Settings
        self._audio_settings.host_api = general.input_host_api
        self._audio_settings.microphone = general.input_device
        self._audio_settings.desktop_output_device = general.output_device
        self._sync_general_audio_card_texts()

        # VAD
        self._vad_slider.value = general.self_vad_speech_threshold
        self._vad_slider.label = setting_value_text(
            "self_vad.speech_threshold", general.self_vad_speech_threshold, t
        )
        self._peer_vad_slider.value = general.peer_vad_speech_threshold
        self._peer_vad_slider.label = setting_value_text(
            "peer_vad.speech_threshold", general.peer_vad_speech_threshold, t
        )
        self._vrc_mic_text.content.value = t(
            "settings.vrc_mic.on" if general.vrc_mic_intercept else "settings.vrc_mic.off"
        )
        self._sync_osc_connection_card(general)
        self._chatbox_source_text.content.value = _chatbox_source_label(
            general.chatbox_include_source, general
        )
        self._clipboard_auto_translate_text.content.value = t(
            "settings.clipboard_auto_translate.on"
            if general.clipboard_auto_translate_enabled
            else "settings.clipboard_auto_translate.off"
        )
        self._sync_readings_card()
        self._sync_telemetry_enabled_card(general)
        self._sync_activation_notice_card()
        self._sync_photo_setting_cards()
        # Prompt
        provider_name = self._active_prompt_key()
        self._prompt_editor.set_provider(provider_name)
        if prompt_draft is not None:
            self._prompt_editor.value = prompt_draft
        elif prompt.system_prompt.strip():
            self._prompt_editor.value = prompt.system_prompt
        else:
            self._prompt_editor.load_default_prompt(emit_change=False)
            self._prompt_snapshot = replace(prompt, system_prompt=self._prompt_editor.value)

        _ = preserve_custom_vocab_draft
        self._sync_custom_vocabulary_editor_from_settings(preserve_input=preserve_vocabulary_input)
        self._sync_peer_auto_languages_editor()
        self._sync_prompt_tab_copy()
        self._overlay_peer_contract = None
        self._sync_overlay_controls()
        self.set_overlay_calibration(
            OverlayCalibration(
                anchor=overlay.calibration.anchor,
                distance=overlay.calibration.distance,
                offset_x=overlay.calibration.offset_x,
                offset_y=overlay.calibration.offset_y,
                text_scale=overlay.calibration.text_scale,
            ),
            preserve_draft=self._overlay_calibration_session_active,
        )

        # Load secrets
        secret_result = self._load_secrets(provider, config_path)
        for control, value, error in raw_drafts:
            control.value = value
            control.error = error

        if is_control_mounted(self):
            self.update()
        return self._secret_render_result(secret_result)

    def refresh_after_openrouter_pkce_success(
        self,
        *,
        provider: ProviderSettingsSnapshot,
        prompt: PromptSettingsSnapshot,
        config_path: Path,
    ) -> SettingsRenderResult:
        if provider != self._provider_snapshot:
            self._reset_card_motion()
        self._provider_snapshot = provider
        self._provider_draft = None
        self._provider_edits.clear()
        self._prompt_snapshot = prompt
        self._config_path = config_path
        self.has_provider_changes = False
        self.has_pending_prompt_changes = False
        self._desktop_overlay_pending_size_preset = None
        self._desktop_overlay_pending_locked = None
        self._desktop_overlay_captions_locked = False

        self._sync_stt_provider_labels(provider)
        self._sync_translation_selection_controls(provider)
        self._update_api_visibility()

        provider_name = self._active_prompt_key()
        self._prompt_editor.set_provider(provider_name)
        if prompt.system_prompt.strip():
            self._prompt_editor.value = prompt.system_prompt
        else:
            self._prompt_editor.load_default_prompt(emit_change=False)
            self._prompt_snapshot = replace(prompt, system_prompt=self._prompt_editor.value)
        self._sync_custom_vocabulary_editor_from_settings()
        self._sync_peer_auto_languages_editor()
        self._sync_prompt_tab_copy()

        result = (
            self._settings_secrets.load_openrouter_pkce()
            if self._settings_secrets is not None
            else None
        )
        result = self._report_secret_load(
            result, operation="refresh_settings_after_openrouter_pkce_success"
        )
        if result is not None:
            snapshot = result.snapshot
            if snapshot is not None:
                if snapshot.openrouter_api_key is not None:
                    self._openrouter_key.value = snapshot.openrouter_api_key
                if snapshot.deepseek_api_key is not None:
                    self._deepseek_key.value = snapshot.deepseek_api_key
            if snapshot is not None:
                self._restore_api_key_icons(provider)

        if is_control_mounted(self):
            self.update()
        return self._secret_render_result(result)

    def sync_telemetry_settings(self, settings: GeneralSettingsSnapshot) -> None:
        if settings != self._general_snapshot:
            self._reset_card_motion()
        self._general_snapshot = settings
        self._sync_telemetry_enabled_card(settings)
        if is_control_mounted(self):
            _update_control_if_mounted(self._telemetry_enabled_card)

    def project_osc_control_state(self, state: OscControlPresentationState) -> None:
        control = state.changed_control
        if control in {"PuriPuly_Talk", "PuriPuly_Trans"}:
            return

        if control == "PuriPuly_SelfSrcLang" and self._prompt_snapshot is not None:
            self._prompt_snapshot = replace(
                self._prompt_snapshot,
                source_language=state.self_source_language,
                custom_vocabulary_enabled=state.custom_vocabulary_enabled,
                custom_vocabulary_terms=state.custom_vocabulary_terms,
                custom_vocabulary_other_languages_have_terms=(
                    state.custom_vocabulary_other_languages_have_terms
                ),
            )
            self._custom_vocab_tag_editor.set_terms(list(state.custom_vocabulary_terms))
            self._update_api_visibility()
        if control in {
            "PuriPuly_SelfASR",
            "PuriPuly_PeerASR",
            "PuriPuly_Translator",
            "PuriPuly_MuteSync",
            "PuriPuly_ChatboxSource",
            "PuriPuly_Listen",
            "PuriPuly_Captions",
        }:
            self._reset_card_motion()
        if control in {"PuriPuly_PeerAuto", "PuriPuly_PeerSrcLang"}:
            if self._general_snapshot is not None:
                self._general_snapshot = replace(
                    self._general_snapshot,
                    effective_peer_source_language=state.peer_source_language,
                )
        if control in {
            "PuriPuly_PeerAuto",
            "PuriPuly_SelfSrcLang",
            "PuriPuly_SelfSrcLang2",
            "PuriPuly_SelfDstLang",
            "PuriPuly_SelfDstLang2",
            "PuriPuly_PeerSrcLang",
            "PuriPuly_PeerDstLang",
        }:
            return

        if self._provider_snapshot is not None:
            self._provider_snapshot = self._project_osc_provider_snapshot(
                self._provider_snapshot,
                state,
            )
        if self._provider_draft is not None:
            self._provider_draft = self._project_osc_provider_snapshot(
                self._provider_draft,
                state,
            )
            self._rebase_provider_edits_after_osc(control)
        if self._general_snapshot is not None:
            if control == "PuriPuly_MuteSync":
                self._general_snapshot = replace(
                    self._general_snapshot,
                    vrc_mic_intercept=state.mute_sync,
                )
            elif control == "PuriPuly_ChatboxSource":
                self._general_snapshot = replace(
                    self._general_snapshot,
                    chatbox_include_source=state.chatbox_source,
                )

        display_settings = self._build_settings_with_provider_draft()
        if display_settings is None:
            return
        if control in {"PuriPuly_SelfASR", "PuriPuly_PeerASR"}:
            self._sync_stt_provider_labels(display_settings)
            self._sync_custom_stt_card(display_settings)
            self._update_api_visibility()
            _update_control_if_mounted(self._stt_text)
            _update_control_if_mounted(self._peer_stt_text)
            _update_control_if_mounted(self._api_keys_column)
        elif control == "PuriPuly_Translator":
            self._set_unit_card_value_text(
                self._llm_text,
                self._get_llm_display_label(display_settings),
            )
            self._set_translation_connection_text(
                self._get_translation_connection_display_label(display_settings)
            )
            self._sync_translation_connection_title(display_settings)
            self._update_api_visibility()
            _update_control_if_mounted(self._llm_text)
            _update_control_if_mounted(self._translation_connection_row)
            _update_control_if_mounted(self._api_keys_column)
        elif control == "PuriPuly_MuteSync":
            self._vrc_mic_text.content.value = t(
                "settings.vrc_mic.on" if state.mute_sync else "settings.vrc_mic.off"
            )
            _update_control_if_mounted(self._vrc_mic_text)
        elif control == "PuriPuly_ChatboxSource":
            self._chatbox_source_text.content.value = _chatbox_source_label(
                state.chatbox_source, self._general_snapshot
            )
            _update_control_if_mounted(self._chatbox_source_text)
        elif control in {"PuriPuly_Listen", "PuriPuly_Captions"}:
            self._sync_overlay_controls()

    @staticmethod
    def _project_osc_provider_snapshot(
        snapshot: ProviderSettingsSnapshot,
        state: OscControlPresentationState,
    ) -> ProviderSettingsSnapshot:
        control = state.changed_control
        if control in {"PuriPuly_SelfASR", "PuriPuly_PeerASR"}:
            if control == "PuriPuly_SelfASR":
                return replace(
                    snapshot,
                    stt_provider=STTProviderName(state.self_asr_setting),
                    custom_stt_mode=state.custom_stt_mode,
                    custom_stt_compatibility=state.custom_stt_compatibility,
                )
            return replace(
                snapshot,
                peer_stt_provider=STTProviderName(state.peer_asr_setting),
                custom_stt_mode=state.custom_stt_mode,
                custom_stt_compatibility=state.custom_stt_compatibility,
            )
        if control == "PuriPuly_Translator":
            translation = replace(
                snapshot.translation,
                model=TranslationModel(state.translation_model),
                connection=TranslationConnection(state.translation_connection),
                connection_history=tuple(
                    (TranslationModel(model), TranslationConnection(connection))
                    for model, connection in state.translation_connection_history
                ),
                http_extension_id=state.translation_http_extension_id,
                previous_llm_model=(
                    None
                    if state.translation_previous_model is None
                    else TranslationModel(state.translation_previous_model)
                ),
            )
            return replace(
                snapshot,
                llm_provider=LLMProviderName(state.llm_provider),
                translation=translation,
                openrouter_llm_model=parse_openrouter_llm_model(state.openrouter_llm_model),
                openrouter_selected_source=OpenRouterCredentialSource(
                    state.openrouter_selected_source
                ),
                openrouter_selection_alias=(
                    None
                    if state.openrouter_selection_alias is None
                    else OpenRouterSelectionAlias(state.openrouter_selection_alias)
                ),
            )
        return snapshot

    def _rebase_provider_edits_after_osc(self, control: str) -> None:
        draft = self._provider_draft
        if draft is None:
            return
        if control == "PuriPuly_SelfASR" and SelfSttProviderEdit in self._provider_edits:
            self._record_provider_edit(SelfSttProviderEdit(draft.stt_provider))
        if control == "PuriPuly_PeerASR" and PeerSttProviderEdit in self._provider_edits:
            self._record_provider_edit(PeerSttProviderEdit(draft.peer_stt_provider))
        if control == "PuriPuly_Translator" and (TranslationSelectionEdit in self._provider_edits):
            self._record_provider_edit(self._translation_selection_edit(draft.translation))

    def _load_secrets(
        self, settings: ProviderSettingsSnapshot, config_path: Path
    ) -> SettingsSecretLoadResult[SettingsSecretSnapshot] | None:
        """Load secret values into fields."""
        _ = config_path
        result = self._load_secret_snapshot()
        if result is None or result.snapshot is None:
            return result
        snapshot = result.snapshot

        if snapshot.openrouter_api_key is not None:
            self._openrouter_key.value = snapshot.openrouter_api_key
        if snapshot.openai_api_key is not None:
            for openai_key in (self._openai_key, getattr(self, "_photo_openai_key", None)):
                if openai_key is not None:
                    openai_key.value = snapshot.openai_api_key
        if snapshot.deepseek_api_key is not None:
            self._deepseek_key.value = snapshot.deepseek_api_key
        if snapshot.deepgram_api_key is not None:
            self._deepgram_key.value = snapshot.deepgram_api_key
        if snapshot.gemini_api_key is not None:
            for gemini_key in (
                getattr(self, "_gemini_key", None),
                getattr(self, "_photo_gemini_key", None),
            ):
                if gemini_key is not None:
                    gemini_key.value = snapshot.gemini_api_key
        if snapshot.elevenlabs_scribe_api_key is not None:
            elevenlabs_scribe_key = getattr(self, "_elevenlabs_scribe_key", None)
            if elevenlabs_scribe_key is not None:
                elevenlabs_scribe_key.value = snapshot.elevenlabs_scribe_api_key
        if snapshot.soniox_api_key is not None:
            self._soniox_key.value = snapshot.soniox_api_key
        if snapshot.photo_api_key is not None:
            self._photo_server_key.value = snapshot.photo_api_key
        if snapshot.local_llm_api_key is not None:
            self._local_llm_api_key.value = snapshot.local_llm_api_key
        if snapshot.custom_stt_api_key is not None:
            self._custom_stt_api_key.value = snapshot.custom_stt_api_key
        if (
            snapshot.alibaba_api_key_beijing is not None
            and snapshot.alibaba_api_key_singapore is not None
        ):
            self._alibaba_key_beijing.value = snapshot.alibaba_api_key_beijing
            self._alibaba_key_singapore.value = snapshot.alibaba_api_key_singapore

        # Restore verification status icons from saved settings
        self._restore_api_key_icons(settings)
        return result

    def _load_secret_snapshot(
        self,
    ) -> SettingsSecretLoadResult[SettingsSecretSnapshot] | None:
        if self._settings_secrets is None:
            return None
        result = self._settings_secrets.load()
        return self._report_secret_load(result, operation="render_settings")

    def _report_secret_load[SnapshotT](
        self,
        result: SettingsSecretLoadResult[SnapshotT] | None,
        *,
        operation: str,
    ) -> SettingsSecretLoadResult[SnapshotT] | None:
        if result is None or result.error_message is None:
            return result
        try:
            self._emit_runtime_basic(result.error_message, level=logging.WARNING)
        except Exception as exc:
            diagnostics = exception_diagnostics(
                exc,
                component="settings_projection",
                operation=operation,
                code="settings_failure_notification_failed",
                fields={"notification_delivered": False},
            )
            if result.diagnostics is not None:
                diagnostics = replace(diagnostics, cause_id=result.diagnostics.diagnostic_id)
            return replace(
                result, secondary_diagnostics=(*result.secondary_diagnostics, diagnostics)
            )
        return result

    @staticmethod
    def _secret_render_result[SnapshotT](
        result: SettingsSecretLoadResult[SnapshotT] | None,
    ) -> SettingsRenderResult:
        return SettingsRenderResult(
            True,
            secondary_diagnostics=(
                (
                    *((result.diagnostics,) if result.diagnostics is not None else ()),
                    *result.secondary_diagnostics,
                )
                if result is not None
                else ()
            ),
            secondary_omitted_count=result.secondary_omitted_count if result is not None else 0,
        )

    def _restore_api_key_icons(self, settings: ProviderSettingsSnapshot) -> None:
        """Restore API key field icons based on saved verification status."""
        verified = settings.verified

        # Map field -> (has_key, is_verified)
        gemini_key = getattr(self, "_gemini_key", None)
        photo_gemini_key = getattr(self, "_photo_gemini_key", None)
        photo_openai_key = getattr(self, "_photo_openai_key", None)
        elevenlabs_scribe_key = getattr(self, "_elevenlabs_scribe_key", None)
        field_map = [
            (self._deepgram_key, self._deepgram_key.value, verified.deepgram),
            (
                gemini_key,
                gemini_key.value if gemini_key else None,
                verified.gemini,
            ),
            (
                photo_gemini_key,
                photo_gemini_key.value if photo_gemini_key else None,
                verified.gemini,
            ),
            (
                elevenlabs_scribe_key,
                elevenlabs_scribe_key.value if elevenlabs_scribe_key else None,
                verified.elevenlabs_scribe,
            ),
            (self._soniox_key, self._soniox_key.value, verified.soniox),
            (self._openrouter_key, self._openrouter_key.value, verified.openrouter),
            (self._openai_key, self._openai_key.value, verified.openai),
            (
                photo_openai_key,
                photo_openai_key.value if photo_openai_key else None,
                verified.openai,
            ),
            (self._deepseek_key, self._deepseek_key.value, verified.deepseek),
            (self._alibaba_key_beijing, self._alibaba_key_beijing.value, verified.alibaba_beijing),
            (
                self._alibaba_key_singapore,
                self._alibaba_key_singapore.value,
                verified.alibaba_singapore,
            ),
        ]
        field_map = [
            (field, has_key, is_verified)
            for field, has_key, is_verified in field_map
            if field is not None
        ]

        for field, has_key, is_verified in field_map:
            if not has_key:
                field._set_status("idle")
                field._last_verified_hash = ""
            elif is_verified:
                field._set_status("success")
                # Restore hash to prevent re-verification on blur
                field._last_verified_hash = field._get_key_hash(has_key)
            else:
                field._set_status("error")
                field._last_verified_hash = ""
        self._sync_openrouter_pkce_button_state(settings)

    def _sync_openrouter_pkce_button_state(
        self,
        settings: ProviderSettingsSnapshot | None = None,
    ) -> None:
        if settings is None:
            settings = self._build_settings_with_provider_draft()
        authenticated = bool(
            settings is not None and settings.verified.openrouter and self._openrouter_key.value
        )
        self._render_openrouter_pkce_button(authenticated)

    def _render_openrouter_pkce_button(self, authenticated: bool) -> None:
        _set_text_button_label(
            self._openrouter_pkce_button,
            t(
                "settings.openrouter_authenticated"
                if authenticated
                else "settings.openrouter_authenticate"
            ),
        )
        self._openrouter_pkce_button.disabled = authenticated
        if authenticated:
            default_color, disabled_color = COLOR_SECONDARY, COLOR_SECONDARY
        else:
            default_color, disabled_color = COLOR_NEUTRAL_DARK, COLOR_NEUTRAL_DARK
        self._openrouter_pkce_button.style = self._get_button_style(
            font_for_language(get_locale()),
            default_color=default_color,
            disabled_color=disabled_color,
        )
        if is_control_mounted(self._openrouter_pkce_button):
            self._openrouter_pkce_button.update()

    def preview_openrouter_pkce_button_state(self, authenticated: bool) -> None:
        """Render the PKCE button for the debug preview without side effects.

        Display-only: never reads or writes settings, secrets, or intents.
        """
        self._render_openrouter_pkce_button(bool(authenticated))

    # --- Visibility Updates ---
    def _sync_managed_trial_usage_bar(
        self,
        settings: ProviderSettingsSnapshot | None = None,
    ) -> None:
        if settings is None:
            settings = self._build_settings_with_provider_draft()
        managed_key_visible = self._managed_key_card_visible_for(settings)
        self._managed_trial_usage_bar.visible = managed_key_visible
        self._managed_trial_usage_bar.set_percent(
            self._managed_trial_usage_remaining_percent
            if managed_key_visible and self._managed_trial_usage_visible
            else None
        )

    def _sync_speech_hint_cards(
        self,
        stt: STTProviderName | None,
        peer_stt: STTProviderName | None,
    ) -> None:
        self._custom_vocab_card.visible = stt in _CUSTOM_VOCABULARY_STT_PROVIDERS or (
            stt is not None
            and local_asr_uses_kanaria_hotwords(stt.value, self._current_source_language())
        )
        self._peer_auto_languages_card.visible = peer_stt in _PEER_LANGUAGE_HINT_STT_PROVIDERS
        _update_control_if_mounted(self._custom_vocab_card)
        _update_control_if_mounted(self._peer_auto_languages_card)

    def _update_api_visibility(self) -> None:
        """Update API key field visibility based on selected providers."""
        settings = self._build_settings_with_provider_draft()
        if settings is None:
            return

        def show_key(field: ApiKeyField, visible: bool) -> None:
            field.set_visible(visible or field._provider == self._agent_settings_provider)

        stt = self._active_stt_provider(settings)
        llm = settings.llm_provider
        is_custom_http = settings.translation.model == TranslationModel.CUSTOM_HTTP
        peer_stt = self._active_stt_provider(settings, peer=True)
        active_stt_providers = {stt, peer_stt}
        visible_cloud_free_tier: set[STTProviderName] = set()
        if self._uses_cloud_free_tier_auto_select(settings):
            visible_cloud_free_tier.update(
                normalize_cloud_free_tier_providers(settings.cloud_free_tier_providers)
            )
        for provider in (stt, peer_stt):
            if provider in _ROLLING_MEMBER_STT_PROVIDERS:
                visible_cloud_free_tier.add(provider)
        show_key(self._deepgram_key, STTProviderName.DEEPGRAM in visible_cloud_free_tier)
        gemini_key = getattr(self, "_gemini_key", None)
        if gemini_key is not None:
            direct_voice = None in active_stt_providers
            gemini_key.set_label_key(
                "settings.voice_translation.api_key" if direct_voice else "settings.gemini_api_key"
            )
            show_key(
                gemini_key,
                direct_voice or STTProviderName.GEMINI_TRANSCRIBE in visible_cloud_free_tier,
            )
        elevenlabs_scribe_key = getattr(self, "_elevenlabs_scribe_key", None)
        if elevenlabs_scribe_key is not None:
            show_key(
                elevenlabs_scribe_key, STTProviderName.ELEVENLABS_SCRIBE in visible_cloud_free_tier
            )
        show_key(self._soniox_key, STTProviderName.SONIOX in active_stt_providers)
        self._sync_managed_key_card(settings)
        if is_custom_http:
            self._managed_key_card.visible = False
            self._managed_trial_usage_bar.visible = False
        openrouter_byok_selected = bool(
            not is_custom_http
            and llm == LLMProviderName.OPENROUTER
            and settings.openrouter_selected_source == OpenRouterCredentialSource.BYOK
        )
        show_key(self._openrouter_key, openrouter_byok_selected)
        self._openrouter_pkce_button_row.visible = openrouter_byok_selected
        show_key(self._openai_key, not is_custom_http and llm == LLMProviderName.OPENAI)
        chatgpt_account_card = getattr(self, "_chatgpt_account_card", None)
        if chatgpt_account_card is not None:
            chatgpt_account_card.visible = bool(
                not is_custom_http and llm == LLMProviderName.CHATGPT
            )
            self._sync_chatgpt_account_card()
        show_key(self._deepseek_key, not is_custom_http and llm == LLMProviderName.DEEPSEEK)
        self._sync_openrouter_pkce_button_state(settings)
        self._translation_connection_row.visible = not is_custom_http
        self._local_llm_api_key.set_visible(
            not is_custom_http and llm == LLMProviderName.LOCAL_LLM,
            surface=self._local_llm_connection_card,
        )
        custom_stt_card = getattr(self, "_custom_stt_connection_card", None)
        if custom_stt_card is not None:
            custom_stt_visible = any(
                is_custom_stt_provider(provider) for provider in active_stt_providers
            )
            self._custom_stt_api_key.set_visible(custom_stt_visible, surface=custom_stt_card)
            if custom_stt_card.visible:
                self._sync_custom_stt_card(settings)
        self._sync_http_extension_card(settings)
        self._sync_speech_hint_cards(stt, peer_stt)

        qwen_regions: set[QwenRegion] = set()
        if (
            is_qwen_cloud_stt_provider(stt)
            or (not is_custom_http and llm == LLMProviderName.QWEN)
            or is_qwen_cloud_stt_provider(peer_stt)
        ):
            qwen_regions.add(settings.qwen_region)

        qwen_stt_selected = is_qwen_cloud_stt_provider(stt) or is_qwen_cloud_stt_provider(peer_stt)
        self._qwen_region_btn.visible = qwen_stt_selected or (
            not is_custom_http and llm == LLMProviderName.QWEN
        )
        show_key(self._alibaba_key_beijing, QwenRegion.BEIJING in qwen_regions)
        show_key(self._alibaba_key_singapore, QwenRegion.SINGAPORE in qwen_regions)
        qwen_api_host_row = getattr(self, "_qwen_api_host_row", None)
        if qwen_api_host_row is not None:
            qwen_api_host_row.visible = self._qwen_region_btn.visible
        api_keys_card = getattr(self, "_api_keys_card", None)
        if api_keys_card is not None:
            api_keys_card.visible = any(
                getattr(control, "visible", False)
                for control in (
                    self._deepgram_key,
                    getattr(self, "_elevenlabs_scribe_key", None),
                    getattr(self, "_gemini_key", None),
                    self._soniox_key,
                    self._openrouter_key,
                    self._deepseek_key,
                    self._openai_key,
                    self._alibaba_key_beijing,
                    self._alibaba_key_singapore,
                    self._openrouter_pkce_button_row,
                    self._qwen_region_btn,
                    qwen_api_host_row,
                    getattr(self, "_http_extension_credentials", None),
                )
                if control is not None
            )
            _update_control_if_mounted(api_keys_card)
        self._sync_cloud_free_tier_card(settings)
        self._sync_speaker_diarization_card(settings)

    def _live_translate_option(self, section: str) -> OptionItem:
        return OptionItem(
            value=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            label=t("settings.voice_translation.gemini-4-live-translate"),
            section=t(section),
        )

    def _open_voice_picker(self, *, peer: bool) -> None:
        settings = self._build_settings_with_provider_draft()
        if settings is None or not is_control_mounted(self):
            return
        options = []
        for section in _STT_SECTION_ORDER:
            if section == "settings.stt.section.all_in_one":
                options.append(self._live_translate_option(section))
                continue
            options.extend(
                self._stt_option_item(provider)
                for provider in _STT_UI_PROVIDERS
                if _STT_SECTION_BY_PROVIDER[provider] == section
            )
        provider = self._active_stt_provider(settings, peer=peer)
        SettingsModal(
            self.page,
            t("settings.section.peer_stt" if peer else "settings.section.stt"),
            options,
            self._on_peer_stt_selected if peer else self._on_stt_selected,
            show_description=True,
            two_column=True,
            left_column_sections=2,
        ).open(provider.value if provider is not None else GEMINI_LIVE_TRANSLATE_VOICE_ROUTE)

    def _set_voice_route(self, route: str) -> None:
        settings = self._build_settings_with_provider_draft()
        if settings is None or settings.self_voice_route == settings.peer_voice_route == route:
            return
        if settings.self_voice_route != route:
            self._record_provider_edit(SelfVoiceRouteEdit(route))
        if settings.peer_voice_route != route:
            self._record_provider_edit(PeerVoiceRouteEdit(route))
        draft = replace(settings, self_voice_route=route, peer_voice_route=route)
        translation = settings.translation
        keyboard = TranslationModel.INDEX_TRANSLATE_35B
        direct = GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
        if (
            route == direct
            and settings.self_voice_route != direct
            and translation.model != keyboard
        ):
            draft = self._provider_snapshot_with_translation(
                draft,
                replace(
                    translation,
                    model=keyboard,
                    connection=TranslationConnection.PUBLIC_API,
                    previous_llm_model=translation.model,
                    connection_history=(
                        *(
                            entry
                            for entry in translation.connection_history
                            if entry[0] != translation.model
                        ),
                        (translation.model, translation.connection),
                    ),
                ),
            )
        elif (
            route != direct
            and settings.self_voice_route == direct
            and translation.model == keyboard
            and translation.previous_llm_model is not None
        ):
            previous = translation.previous_llm_model
            draft = self._provider_snapshot_with_translation(
                draft,
                replace(
                    translation,
                    model=previous,
                    connection=self._restore_translation_connection_for_model(
                        previous, translation.connection_history
                    ),
                    previous_llm_model=None,
                ),
            )
        self._provider_draft = draft
        self.has_provider_changes = True
        self._sync_stt_provider_labels(self._provider_draft)
        self._sync_translation_selection_controls(self._provider_draft)
        self._update_api_visibility()
        self._sync_gpu_device_card()
        _update_control_if_mounted(self._stt_text)
        _update_control_if_mounted(self._peer_stt_text)
        _update_control_if_mounted(self._llm_text)
        _update_control_if_mounted(self._translation_connection_row)

    def _on_stt_selected(self, value: str) -> None:
        """Handle STT provider selection from modal."""
        if self._provider_snapshot is None:
            return
        if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            self._set_voice_route(value)
            return
        selected = STTProviderName(value)
        self._set_voice_route(ASR_LLM_VOICE_ROUTE)
        current_settings = self._build_settings_with_provider_draft()
        assert current_settings is not None
        if self._active_stt_provider(current_settings) == selected:
            return
        old_provider = current_settings.stt_provider.value
        self._emit_runtime_basic(
            f"[Settings] STT provider draft changed: {old_provider} -> {selected.value}"
        )
        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(
            draft,
            stt_provider=selected,
        )
        if selected != current_settings.stt_provider:
            self._record_provider_edit(SelfSttProviderEdit(selected))
        if selected in LOCAL_GPU_PROVIDERS and self.on_gpu_discovery_requested is not None:
            self.on_gpu_discovery_requested()
        self._update_api_visibility()
        self._sync_gpu_device_card()
        self.has_provider_changes = True

        self._sync_stt_provider_labels(self._provider_draft)

        source_lang = self._current_source_language()
        selection = resolve_local_asr_selection(selected.value, source_lang)
        if not selection.supported:
            self._show_stt_selection_notice(t("local_stt.language_unsupported"))
        warning = (
            None
            if not selection.supported
            else get_stt_compatibility_warning(
                source_lang,
                selected.value,
            )
        )
        if warning:
            message = t(warning.key, language=language_name(warning.language_code))
            self._show_stt_selection_notice(message)

        if is_control_mounted(self):
            self._qwen_region_btn.update()
            self._api_keys_column.update()
            self._stt_text.update()
            self._peer_stt_text.update()

    def _on_peer_stt_selected(self, value: str) -> None:
        if self._provider_snapshot is None:
            return
        if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            self._set_voice_route(value)
            return
        selected = STTProviderName(value)
        self._set_voice_route(ASR_LLM_VOICE_ROUTE)
        current_settings = self._build_settings_with_provider_draft()
        assert current_settings is not None
        if self._active_stt_provider(current_settings, peer=True) == selected:
            return
        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(
            draft,
            peer_stt_provider=selected,
        )
        if selected != current_settings.peer_stt_provider:
            self._record_provider_edit(PeerSttProviderEdit(selected))
        if selected in LOCAL_GPU_PROVIDERS and self.on_gpu_discovery_requested is not None:
            self.on_gpu_discovery_requested()
        selection = resolve_local_asr_selection(
            selected.value,
            (
                self._general_snapshot.effective_peer_source_language
                if self._general_snapshot is not None
                else "en"
            ),
        )
        if not selection.supported:
            self._show_stt_selection_notice(t("local_stt.language_unsupported"))
        self._sync_stt_provider_labels(self._provider_draft)
        self._update_api_visibility()
        self._sync_gpu_device_card()
        if is_control_mounted(self):
            self._peer_stt_text.update()
            self._stt_text.update()
            self._qwen_region_btn.update()
            self._api_keys_column.update()
        self.has_provider_changes = True

    def _uses_cloud_free_tier_auto_select(
        self,
        settings: ProviderSettingsSnapshot | None,
    ) -> bool:
        if settings is None:
            return False
        return (
            self._active_stt_provider(settings) == STTProviderName.ROLLING_FREE
            or self._active_stt_provider(settings, peer=True) == STTProviderName.ROLLING_FREE
        )

    def _cloud_free_tier_display_label(
        self,
        settings: ProviderSettingsSnapshot | None,
    ) -> str:
        if not self._uses_cloud_free_tier_auto_select(settings):
            return t("settings.cloud_free_tier.inactive")
        assert settings is not None
        selected = normalize_cloud_free_tier_providers(settings.cloud_free_tier_providers)
        return t("settings.cloud_free_tier.count", count=len(selected))

    def _sync_cloud_free_tier_card(
        self,
        settings: ProviderSettingsSnapshot | None = None,
    ) -> None:
        if settings is None:
            settings = self._build_settings_with_provider_draft()
        active = self._uses_cloud_free_tier_auto_select(settings)
        self._set_unit_card_value_text(
            self._cloud_free_tier_text,
            self._cloud_free_tier_display_label(settings),
        )
        self._cloud_free_tier_text.on_click = self._on_cloud_free_tier_click if active else None
        self._cloud_free_tier_text.on_hover = self._on_text_hover if active else None
        self._cloud_free_tier_card.ignore_interactions = not active
        if not active:
            self._disable_card_hover(self._cloud_free_tier_text)
        if is_control_mounted(self._cloud_free_tier_text):
            self._cloud_free_tier_text.update()
        if is_control_mounted(self._cloud_free_tier_card):
            self._cloud_free_tier_card.update()

    def _speaker_diarization_provider(
        self,
        settings: ProviderSettingsSnapshot | None,
    ) -> STTProviderName | None:
        if settings is None:
            return None
        provider = self._active_stt_provider(settings, peer=True)
        return provider if provider in _SPEAKER_DIARIZATION_EDITS else None

    def _sync_speaker_diarization_card(
        self,
        settings: ProviderSettingsSnapshot | None = None,
    ) -> None:
        if settings is None:
            settings = self._build_settings_with_provider_draft()
        provider = self._speaker_diarization_provider(settings)
        if provider is None:
            label = t("settings.speaker_diarization.inactive")
        else:
            edit_type = _SPEAKER_DIARIZATION_EDITS[provider]
            enabled = getattr(settings, _DRAFT_PROVIDER_FIELDS[edit_type])
            label = t("settings.option.on" if enabled else "settings.option.off")
        active = provider is not None
        self._set_unit_card_value_text(self._speaker_diarization_text, label)
        self._speaker_diarization_text.on_click = (
            self._on_speaker_diarization_click if active else None
        )
        self._speaker_diarization_text.on_hover = self._on_text_hover if active else None
        self._speaker_diarization_card.ignore_interactions = not active
        if not active:
            self._disable_card_hover(self._speaker_diarization_text)
        _update_control_if_mounted(self._speaker_diarization_text)
        _update_control_if_mounted(self._speaker_diarization_card)

    def _on_speaker_diarization_click(self, _event) -> None:
        settings = self._build_settings_with_provider_draft()
        provider = self._speaker_diarization_provider(settings)
        if provider is None:
            return
        enabled = not getattr(
            settings, _DRAFT_PROVIDER_FIELDS[_SPEAKER_DIARIZATION_EDITS[provider]]
        )
        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(
            draft,
            **{
                _DRAFT_PROVIDER_FIELDS[edit_type]: enabled
                for edit_type in _SPEAKER_DIARIZATION_EDITS.values()
            },
        )
        for edit_type in _SPEAKER_DIARIZATION_EDITS.values():
            self._record_provider_edit(edit_type(enabled))
        self.has_provider_changes = True
        self._set_unit_card_value_text(
            self._speaker_diarization_text,
            t("settings.option.on" if enabled else "settings.option.off"),
        )
        self._animate_toggle(self._speaker_diarization_text, enabled)
        if self.on_providers_changed is not None:
            self.on_providers_changed()

    def _on_cloud_free_tier_click(self, e) -> None:
        if not is_control_mounted(self):
            return
        if not self._uses_cloud_free_tier_auto_select(self._build_settings_with_provider_draft()):
            return
        options = [
            OptionItem(
                value=provider.value,
                label=provider_label(provider.value).replace("\n", " "),
            )
            for provider in CLOUD_FREE_TIER_STT_PROVIDERS
        ]
        display_settings = self._build_settings_with_provider_draft()
        current = (
            tuple(
                provider.value
                for provider in normalize_cloud_free_tier_providers(
                    display_settings.cloud_free_tier_providers
                )
            )
            if display_settings is not None
            else tuple(provider.value for provider in CLOUD_FREE_TIER_STT_PROVIDERS[:1])
        )
        SettingsModal(
            self.page,
            t("settings.cloud_free_tier.modal_title"),
            options,
            lambda _value: None,
            show_description=False,
            multi_select=True,
            on_selection_change=self._on_cloud_free_tier_changed,
        ).open(current)

    def _on_cloud_free_tier_changed(self, values: tuple[str, ...]) -> None:
        if self._provider_snapshot is None:
            return
        selected = normalize_cloud_free_tier_providers(values)
        current_settings = self._build_settings_with_provider_draft()
        assert current_settings is not None
        if selected == normalize_cloud_free_tier_providers(
            current_settings.cloud_free_tier_providers
        ):
            return
        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(draft, cloud_free_tier_providers=selected)
        self._record_provider_edit(CloudFreeTierProvidersEdit(selected))
        self.has_provider_changes = True
        self._sync_cloud_free_tier_card(self._provider_draft)
        self._update_api_visibility()
        if is_control_mounted(self):
            self._api_keys_column.update()
        if self.on_providers_changed is not None:
            self.on_providers_changed()

    def _sync_stt_provider_labels(self, settings: ProviderSettingsSnapshot) -> None:
        for peer, control in ((False, self._stt_text), (True, self._peer_stt_text)):
            provider = self._active_stt_provider(settings, peer=peer)
            label = (
                provider_label(provider.value)
                if provider is not None
                else t("settings.voice_translation.gemini-4-live-translate")
            )
            self._set_unit_card_value_text(control, label)

    def _show_stt_selection_notice(self, message: str) -> None:
        if self.show_snackbar:
            self.show_snackbar(message, COLOR_WARNING)
        elif is_control_mounted(self):
            self.page.show_dialog(
                ft.SnackBar(
                    ft.Text(message, color=COLOR_ON_ACCENT),
                    bgcolor=COLOR_WARNING,
                    duration=4000,
                    behavior=ft.SnackBarBehavior.FLOATING,
                    elevation=0,
                    margin=ft.Margin.only(bottom=90),
                    padding=20,
                )
            )

    def _on_llm_click(self, e) -> None:
        """Open LLM provider selection modal."""
        if not is_control_mounted(self):
            return
        options: list[OptionItem] = []
        for section_key in _TRANSLATION_MODEL_SECTION_ORDER:
            if section_key == "settings.translation_model.section.all_in_one":
                options.append(self._live_translate_option(section_key))
                continue
            for model in _TRANSLATION_MODELS:
                if model == TranslationModel.MANAGED_GEMMA:
                    if section_key == "settings.translation_model.section.local":
                        options.extend(
                            [
                                OptionItem(
                                    value="managed_gemma_cpu",
                                    label=t("provider.managed_gemma_cpu"),
                                    description=t(
                                        "settings.translation_model.managed_gemma_cpu.description",
                                        default="",
                                    ),
                                    section=t(section_key),
                                ),
                                OptionItem(
                                    value="managed_gemma_gpu",
                                    label=t("provider.managed_gemma_gpu"),
                                    description=t(
                                        "settings.translation_model.managed_gemma_gpu.description",
                                        default="",
                                    ),
                                    section=t(section_key),
                                ),
                            ]
                        )
                    continue
                if _TRANSLATION_MODEL_SECTION_BY_MODEL.get(model) != section_key:
                    continue
                options.append(
                    OptionItem(
                        value=model.value,
                        label=self._translation_model_display_label(model),
                        description=t(
                            f"settings.translation_model.{model.value}.description",
                            default="",
                        ),
                        section=t(section_key),
                    )
                )
        display_settings = self._build_settings_with_provider_draft()
        current = (
            self._get_llm_modal_value(display_settings)
            if display_settings is not None
            else TranslationModel.GEMMA4_26B_31B.value
        )
        modal = SettingsModal(
            self.page,
            t("settings.section.translation"),
            options,
            self._on_llm_selected,
            show_description=True,
            two_column=True,
            left_column_sections=1,
        )
        modal.open(current)

    def _restore_translation_connection_for_model(
        self,
        model: TranslationModel,
        history: tuple[tuple[TranslationModel, TranslationConnection], ...],
    ) -> TranslationConnection:
        connection = dict(history).get(model)
        if connection in supported_translation_connections(model):
            return connection
        return default_translation_connection(model)

    def _sync_translation_selection_controls(self, settings: ProviderSettingsSnapshot) -> None:
        self._set_unit_card_value_text(
            self._llm_text,
            self._get_llm_display_label(settings),
        )
        self._set_translation_connection_text(
            self._get_translation_connection_display_label(settings),
        )
        self._sync_translation_connection_title(settings)

    def _provider_snapshot_with_translation(
        self,
        settings: ProviderSettingsSnapshot,
        selection: TranslationSelectionSnapshot,
    ) -> ProviderSettingsSnapshot:
        model = selection.model
        connection = selection.connection
        llm_provider = settings.llm_provider
        openrouter_model = settings.openrouter_llm_model
        openrouter_source = settings.openrouter_selected_source
        openrouter_alias = settings.openrouter_selection_alias
        if model == TranslationModel.INDEX_TRANSLATE_35B:
            llm_provider = LLMProviderName.INDEX_TRANSLATE
            openrouter_source = OpenRouterCredentialSource.NONE
            openrouter_alias = None
        elif model == TranslationModel.GPT_6_LUNA:
            llm_provider = LLMProviderName(provider_llm_for_translation(model, connection))
            if llm_provider == LLMProviderName.OPENROUTER:
                openrouter_model = OpenRouterLLMModel.GPT_6_LUNA
                openrouter_source = OpenRouterCredentialSource.BYOK
                openrouter_alias = OpenRouterSelectionAlias.GPT_6_LUNA_BYOK
            else:
                openrouter_source = OpenRouterCredentialSource.NONE
                openrouter_alias = None
        elif model == TranslationModel.GEMMA4_26B_31B:
            llm_provider = LLMProviderName.OPENROUTER
            openrouter_model = (
                OpenRouterLLMModel.GEMMA_4_31B_IT
                if connection == TranslationConnection.OPENROUTER_KOREA
                else OpenRouterLLMModel.GEMMA_4_26B_A4B_IT
            )
            openrouter_source = (
                OpenRouterCredentialSource.MANAGED
                if connection == TranslationConnection.MANAGED
                else OpenRouterCredentialSource.BYOK
            )
            openrouter_alias = (
                OpenRouterSelectionAlias.GEMMA4_26B_31B_MANAGED
                if openrouter_source == OpenRouterCredentialSource.MANAGED
                else OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK
            )
        elif model == TranslationModel.DEEPSEEK_V4_FLASH_41:
            llm_provider = LLMProviderName(provider_llm_for_translation(model, connection))
            if llm_provider == LLMProviderName.OPENROUTER:
                openrouter_model = OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41
                openrouter_source = (
                    OpenRouterCredentialSource.MANAGED
                    if connection
                    in {TranslationConnection.MANAGED, TranslationConnection.MANAGED_CHINA}
                    else OpenRouterCredentialSource.BYOK
                )
                openrouter_alias = (
                    OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_MANAGED
                    if openrouter_source == OpenRouterCredentialSource.MANAGED
                    else OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_BYOK
                )
        elif model == TranslationModel.QWEN_38_FLASH:
            llm_provider = LLMProviderName.QWEN
        elif model in MANAGED_GEMMA_MODELS:
            llm_provider = LLMProviderName.MANAGED_GEMMA
        elif model == TranslationModel.LOCAL_LLM:
            llm_provider = LLMProviderName.LOCAL_LLM
        return replace(
            settings,
            llm_provider=llm_provider,
            translation=selection,
            openrouter_llm_model=openrouter_model,
            openrouter_selected_source=openrouter_source,
            openrouter_selection_alias=openrouter_alias,
        )

    def _apply_translation_selection(
        self,
        model: TranslationModel,
        connection: TranslationConnection,
    ) -> None:
        if self._provider_snapshot is None:
            return
        if connection not in supported_translation_connections(model):
            return

        current_settings = self._build_settings_with_provider_draft()
        assert current_settings is not None
        old_model = current_settings.translation.model
        old_connection = current_settings.translation.connection
        old_provider = current_settings.llm_provider
        if old_model == model and old_connection == connection:
            return

        draft = self._ensure_provider_settings_draft()
        history = dict(current_settings.translation.connection_history)
        history[model] = connection
        previous_llm_model = current_settings.translation.previous_llm_model
        if model == TranslationModel.CUSTOM_HTTP and old_model != TranslationModel.CUSTOM_HTTP:
            previous_llm_model = old_model
        elif model != TranslationModel.CUSTOM_HTTP:
            previous_llm_model = None
        selection = replace(
            current_settings.translation,
            model=model,
            connection=connection,
            connection_history=tuple(
                (candidate, history[candidate])
                for candidate in TranslationModel
                if candidate in history
            ),
            previous_llm_model=previous_llm_model,
        )
        self._provider_draft = self._provider_snapshot_with_translation(draft, selection)
        self._record_provider_edit(self._translation_selection_edit(selection))
        new_provider = self._provider_draft.llm_provider

        if old_provider != new_provider:
            self._emit_runtime_basic(
                f"[Settings] LLM provider changed: {old_provider.value} -> {new_provider.value}"
            )

        self.has_provider_changes = True
        self._update_api_visibility()
        if (
            self._gpu_llm_selected(self._provider_draft)
            and not self._gpu_llm_selected(current_settings)
            and self.on_gpu_discovery_requested is not None
        ):
            self.on_gpu_discovery_requested()
        self._sync_gpu_device_card()

        if (
            model == TranslationModel.INDEX_TRANSLATE_35B
            or old_model == TranslationModel.INDEX_TRANSLATE_35B
            or connection in (TranslationConnection.MANAGED, TranslationConnection.MANAGED_CHINA)
            or model in MANAGED_GEMMA_MODELS
            or old_model in MANAGED_GEMMA_MODELS
        ) and getattr(self, "on_providers_changed", None) is not None:
            if (
                model == TranslationModel.INDEX_TRANSLATE_35B
                or old_model == TranslationModel.INDEX_TRANSLATE_35B
            ):
                edits: tuple[ProviderSettingsEdit, ...] = (
                    self._translation_selection_edit(selection),
                )
                if self._provider_snapshot.self_voice_route != current_settings.self_voice_route:
                    edits += (SelfVoiceRouteEdit(current_settings.self_voice_route),)
                if self._provider_snapshot.peer_voice_route != current_settings.peer_voice_route:
                    edits += (PeerVoiceRouteEdit(current_settings.peer_voice_route),)
                self._immediate_provider_apply_intent = ProviderApplyIntent(edits)
            self.on_providers_changed()

        display_settings = self._build_settings_with_provider_draft()
        assert display_settings is not None
        self._sync_translation_selection_controls(display_settings)

        if old_provider != display_settings.llm_provider:
            provider_name = self._active_prompt_key()
            self._prompt_editor.set_provider(provider_name)
            next_prompt = self._ensure_provider_prompt_value(self._provider_draft, provider_name)
            self._prompt_editor.value = next_prompt
            self._stage_prompt_draft(next_prompt)
        self._sync_prompt_tab_copy()

        if is_control_mounted(self):
            self._qwen_region_btn.update()
            self._repaint_managed_key_card()
            self._llm_text.update()
            self._translation_connection_row.update()
            self._local_llm_connection_card.update()
            http_extension_host = getattr(self, "_http_extension_host", None)
            if http_extension_host is not None:
                http_extension_host.update()

    def _on_llm_selected(self, value: str) -> None:
        """Handle LLM provider selection from modal."""
        if self._provider_snapshot is None:
            return
        if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            self._set_voice_route(value)
            return
        if value in ("managed_gemma_cpu", "managed_gemma_gpu"):
            model = TranslationModel.MANAGED_GEMMA
            connection = (
                TranslationConnection.GPU
                if value == "managed_gemma_gpu"
                else TranslationConnection.CPU
            )
        else:
            try:
                model = TranslationModel(value)
            except TypeError, ValueError:
                if value == LLMProviderName.OPENROUTER.value:
                    model = TranslationModel.GEMMA4_26B_31B
                else:
                    return
            connection = None

        self._set_voice_route(ASR_LLM_VOICE_ROUTE)
        current_settings = self._build_settings_with_provider_draft()
        assert current_settings is not None
        if current_settings.translation.model == model:
            if connection is not None:
                if current_settings.translation.connection == connection:
                    return
            else:
                return
        history = current_settings.translation.connection_history
        if connection is None:
            connection = self._restore_translation_connection_for_model(model, history)
        self._apply_translation_selection(model, connection)

    def _on_translation_connection_click(self, e) -> None:
        if not is_control_mounted(self):
            return
        display_settings = self._build_settings_with_provider_draft()
        model = (
            display_settings.translation.model
            if display_settings is not None
            else TranslationModel.GEMMA4_26B_31B
        )
        if model in MANAGED_GEMMA_MODELS or (
            display_settings is not None
            and display_settings.self_voice_route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
        ):
            return
        connections = supported_translation_connections(model)
        options = [
            OptionItem(
                value=connection.value,
                label=self._translation_connection_display_label(connection, model),
                description=self._translation_connection_display_description(connection),
            )
            for connection in connections
        ]
        current = (
            display_settings.translation.connection.value
            if display_settings is not None
            else default_translation_connection(model).value
        )
        modal = SettingsModal(
            self.page,
            t("settings.translation_connection"),
            options,
            self._on_translation_connection_selected,
            show_description=True,
        )
        modal.open(current)

    def _on_translation_connection_selected(self, value: str) -> None:
        if self._provider_snapshot is None:
            return
        current_settings = self._build_settings_with_provider_draft()
        assert current_settings is not None
        model = current_settings.translation.model
        try:
            connection = TranslationConnection(value)
        except TypeError, ValueError:
            return
        if connection not in supported_translation_connections(model):
            return
        self._apply_translation_selection(model, connection)

    def _on_ui_click(self, e) -> None:
        """Open UI language selection modal."""
        if not is_control_mounted(self):
            return
        options = [OptionItem(value=code, label=locale_label(code)) for code in available_locales()]
        current = self._general_snapshot.locale if self._general_snapshot else "en"
        modal = SettingsModal(
            self.page,
            t("settings.section.ui"),
            options,
            self._on_ui_selected,
            show_description=False,
        )
        modal.open(current)

    def _on_ui_selected(self, value: str) -> None:
        """Handle UI language selection from modal."""
        if self._general_snapshot is None:
            return
        old_locale = self._general_snapshot.locale
        self._emit_runtime_basic(f"[Settings] Language changed: {old_locale} -> {value}")
        self._general_snapshot = replace(self._general_snapshot, locale=value)

        # Update text
        self._ui_text.content.value = locale_label(value)
        if is_control_mounted(self):
            self._ui_text.update()
        self._emit_settings_changed(LocaleSettingsIntent(value))

    def _build_chatgpt_account_view(self) -> _ChatGptAccountView:
        title = ft.Text(
            t("settings.chatgpt_account.title"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        status = ft.Text(
            "",
            size=18,
            color=COLOR_ON_BACKGROUND,
            visible=False,
        )
        email = ft.Text(
            "",
            size=20,
            color=COLOR_ON_BACKGROUND,
            no_wrap=True,
            overflow=ft.TextOverflow.ELLIPSIS,
            visible=False,
        )
        connect = self._build_action_button(
            t("settings.chatgpt_account.connect"),
            self._on_chatgpt_connect_click,
            size=20,
            default_color=COLOR_NEUTRAL_DARK,
            disabled_color=COLOR_NEUTRAL_DARK,
        )
        usage = self._build_action_button(
            t("settings.chatgpt_account.manage_usage"),
            self._on_chatgpt_usage_click,
            size=20,
        )
        sign_out = self._build_action_button(
            t("settings.chatgpt_account.sign_out"),
            self._on_chatgpt_sign_out_click,
            size=20,
        )
        card = self._wrap_card(
            ft.Column(
                [
                    title,
                    ft.Container(height=4),
                    status,
                    email,
                    ft.Row(
                        [
                            usage,
                            sign_out,
                            connect,
                        ],
                        alignment=ft.MainAxisAlignment.END,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                ],
                spacing=8,
            ),
            height=None,
            expand=False,
        )
        return _ChatGptAccountView(card, title, status, email, connect, usage, sign_out)

    def refresh_chatgpt_account(self) -> None:
        self._sync_chatgpt_account_card()
        for view in self._chatgpt_account_views:
            _update_control_if_mounted(view.card)

    def _sync_chatgpt_account_card(self) -> None:
        intents = getattr(self, "_chatgpt_intents", None)
        snapshot = intents.account_snapshot() if intents is not None else None
        signed_in = bool(snapshot is not None and snapshot.signed_in)
        in_progress = bool(snapshot is not None and snapshot.in_progress)
        email = snapshot.email if snapshot is not None else None
        for view in self._chatgpt_account_views:
            view.title.value = t("settings.chatgpt_account.title")
            view.status.value = t("settings.chatgpt_account.in_progress") if in_progress else ""
            view.status.visible = in_progress
            view.email.value = (
                t("settings.chatgpt_account.account_email", email=email)
                if email
                else t("settings.chatgpt_account.connected")
            )
            view.email.visible = signed_in
            _set_text_button_label(view.usage, t("settings.chatgpt_account.manage_usage"))
            _set_text_button_label(view.sign_out, t("settings.chatgpt_account.sign_out"))
            _set_text_button_label(
                view.connect,
                t(
                    "settings.chatgpt_account.reopen"
                    if in_progress
                    else "settings.chatgpt_account.connect"
                ),
            )
            view.connect.visible = not signed_in
            view.usage.visible = signed_in
            view.sign_out.visible = signed_in

    def _on_chatgpt_connect_click(self, _e) -> None:
        intents = getattr(self, "_chatgpt_intents", None)
        if intents is not None:
            intents.connect()

    def _on_chatgpt_usage_click(self, _e) -> None:
        intents = getattr(self, "_chatgpt_intents", None)
        if intents is not None:
            intents.open_usage()

    def _on_chatgpt_sign_out_click(self, _e) -> None:
        intents = getattr(self, "_chatgpt_intents", None)
        if intents is not None:
            intents.sign_out()

    def _on_api_guide_click(self, _e) -> None:
        if self.on_open_api_keys_guide is not None:
            self.on_open_api_keys_guide()

    def _on_qwen_region_click(self, e) -> None:
        """Open Qwen region selection modal."""
        if not is_control_mounted(self):
            return
        options = [OptionItem(value=r.value, label=t(f"region.{r.value}")) for r in QwenRegion]
        display_settings = self._build_settings_with_provider_draft()
        current = (
            display_settings.qwen_region.value
            if display_settings is not None
            else QwenRegion.BEIJING.value
        )
        modal = SettingsModal(
            self.page,
            t("settings.qwen_region"),
            options,
            self._on_qwen_region_selected,
            show_description=False,
        )
        modal.open(current)

    def _on_qwen_region_selected(self, value: str) -> None:
        if self._provider_snapshot is None:
            return

        current_settings = self._build_settings_with_provider_draft()
        assert current_settings is not None
        old_region = current_settings.qwen_region.value
        if old_region == value:
            return
        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(draft, qwen_region=QwenRegion(value))
        self._record_provider_edit(QwenRegionEdit(self._provider_draft.qwen_region))
        self.has_provider_changes = True

        self._sync_qwen_connection_controls(self._provider_draft)
        if is_control_mounted(self):
            self._qwen_region_btn.update()
            self._qwen_api_host.update()

        self._update_api_visibility()
        if is_control_mounted(self):
            self._api_keys_column.update()

    def _qwen_api_host_for(self, settings: ProviderSettingsSnapshot, region: QwenRegion) -> str:
        return getattr(settings, f"qwen_api_host_{region.value}", "")

    def _sync_qwen_connection_controls(
        self,
        settings: ProviderSettingsSnapshot,
        *,
        reset_host: bool = True,
    ) -> None:
        region = settings.qwen_region
        host = self._qwen_api_host_for(settings, region)
        _set_text_button_label(
            self._qwen_region_btn,
            f"{t('settings.qwen_region')} {t(f'region.{region.value}')}",
        )
        self._qwen_region_btn.disabled = bool(host)
        host_field = getattr(self, "_qwen_api_host", None)
        if host_field is not None and reset_host:
            host_field.value = host
            self._qwen_api_host_rejected_value = None
            self._set_qwen_api_host_status("success" if host else "idle")

    def _set_qwen_api_host_status(self, status: str) -> None:
        self._qwen_api_host_status = status
        icon, color, tooltip_key = {
            "idle": (
                ft.Icons.HELP_OUTLINE_ROUNDED,
                COLOR_SECONDARY,
                "settings.qwen_api_host.status.idle",
            ),
            "success": (
                ft.Icons.CHECK_CIRCLE_ROUNDED,
                COLOR_PRIMARY,
                "settings.qwen_api_host.status.success",
            ),
            "error": (
                ft.Icons.WARNING_ROUNDED,
                COLOR_WARNING,
                "settings.qwen_api_host.status.error",
            ),
        }[status]
        self._qwen_api_host_status_icon.icon = icon
        self._qwen_api_host_status_icon.color = color
        self._qwen_api_host_status_icon.tooltip = t(tooltip_key)
        _update_control_if_mounted(self._qwen_api_host_status_icon)

    def _on_qwen_api_host_change(self, e) -> None:
        _ = e
        self._qwen_api_host_rejected_value = None

    def _on_qwen_api_host_change_end(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        current = self._build_settings_with_provider_draft()
        assert current is not None
        raw_value = (self._qwen_api_host.value or "").strip()
        if raw_value:
            parsed = workspace_api_host_region(raw_value)
            if parsed is None:
                self._set_qwen_api_host_status("error")
                if self._qwen_api_host_rejected_value != raw_value:
                    self._qwen_api_host_rejected_value = raw_value
                    if self.show_snackbar is not None:
                        self.show_snackbar(t("settings.qwen_api_host.invalid"), ft.Colors.RED_400)
                return
            region, host = QwenRegion(parsed[0]), parsed[1]
        else:
            region, host = current.qwen_region, ""
        self._qwen_api_host_rejected_value = None
        self._qwen_api_host.value = host
        self._set_qwen_api_host_status("success" if host else "idle")
        if region == current.qwen_region and self._qwen_api_host_for(current, region) == host:
            _update_control_if_mounted(self._qwen_api_host)
            return

        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(
            draft,
            qwen_region=region,
            **{f"qwen_api_host_{region.value}": host},
        )
        if region != current.qwen_region:
            self._record_provider_edit(QwenRegionEdit(region))
        host_edit = (
            QwenBeijingApiHostEdit if region == QwenRegion.BEIJING else QwenSingaporeApiHostEdit
        )
        self._record_provider_edit(host_edit(host))
        self.has_provider_changes = True

        key_field = self._alibaba_key_field(region)
        key_field.controller.last_verified_hash = ""
        key_field.controller.force_status("idle")
        self._pending_alibaba_key_verification = region

        self._sync_qwen_connection_controls(self._provider_draft)
        self._update_api_visibility()
        if is_control_mounted(self):
            self._qwen_region_btn.update()
            self._qwen_api_host.update()
            self._api_keys_column.update()
        if self.on_providers_changed is not None:
            self.on_providers_changed()

    def _alibaba_key_field(self, region: QwenRegion) -> ApiKeyField:
        if region == QwenRegion.BEIJING:
            return self._alibaba_key_beijing
        return self._alibaba_key_singapore

    def consume_alibaba_key_verification(self) -> Callable[[], Awaitable[None]] | None:
        region = self._pending_alibaba_key_verification
        self._pending_alibaba_key_verification = None
        if region is None:
            return None
        key_field = self._alibaba_key_field(region)
        key = key_field.value
        if not key:
            return None

        async def verify_alibaba_key() -> None:
            await key_field.controller.verify_direct(key)

        return verify_alibaba_key

    def _on_openrouter_pkce_click(self, _e) -> None:
        settings = self._build_settings_with_provider_draft()
        if settings is None or self.on_request_openrouter_pkce is None:
            return
        if settings.verified.openrouter and self._openrouter_key.value:
            return
        if settings.llm_provider != LLMProviderName.OPENROUTER:
            return
        if settings.openrouter_selected_source != OpenRouterCredentialSource.BYOK:
            return
        profile = self._openrouter_selection_profile(settings)
        if profile is None or profile.openrouter_source != OpenRouterCredentialSource.BYOK.value:
            return
        provider_intent = self._build_provider_apply_intent()
        if provider_intent is None:
            return

        self.on_request_openrouter_pkce(
            OpenRouterPkceTarget(
                OpenRouterSelectionAlias(profile.alias),
                provider_intent=provider_intent,
                system_prompt=self._ensure_provider_prompt_value(settings, "openrouter"),
            )
        )

    def _write_secret_value(self, key: str, value: str) -> bool:
        if (
            self._provider_snapshot is None
            or not self._config_path
            or self._settings_secrets is None
        ):
            return False

        try:
            secret_key = SettingsSecretKey(key)
        except ValueError:
            return False
        result = self._settings_secrets.mutate(SettingsSecretMutation(key=secret_key, value=value))
        if not result.succeeded:
            self._emit_runtime_basic(
                f"Failed to update secret {key}: {result.error_type or 'unknown'}",
                level=logging.WARNING,
            )
            return False
        return True

    def _sync_custom_stt_card(
        self,
        settings: ProviderSettingsSnapshot | None = None,
    ) -> None:
        if getattr(self, "_custom_stt_connection_card", None) is None:
            return
        current = settings or self._build_settings_with_provider_draft()
        if current is None:
            return
        self._custom_stt_profile_btn.visible = any(
            self._active_stt_provider(current, peer=peer) is STTProviderName.CUSTOM_REALTIME
            for peer in (False, True)
        )
        self._sync_custom_stt_profile_label(current.custom_stt_realtime_profile)
        self._custom_stt_endpoint.value = current.custom_stt_endpoint
        self._custom_stt_endpoint.error = None
        self._custom_stt_model.value = current.custom_stt_model
        self._custom_stt_extra.value = current.custom_stt_extra_json
        self._clear_custom_stt_extra_error()
        if is_control_mounted(self):
            _update_control_if_mounted(self._custom_stt_connection_card)

    def _sync_custom_stt_profile_label(self, profile: str) -> None:
        title = t("settings.custom_stt.realtime_profile")
        label = t(f"settings.custom_stt.realtime_profile.{profile}")
        _set_text_button_label(self._custom_stt_profile_btn, f"{title}: {label}")

    def _on_custom_stt_profile_click(self, _e) -> None:
        if not is_control_mounted(self):
            return
        current = self._build_settings_with_provider_draft()
        if current is None:
            return
        title = "settings.custom_stt.realtime_profile"
        SettingsModal(
            self.page,
            t(title),
            [
                OptionItem(value=profile, label=t(f"{title}.{profile}"))
                for profile in CUSTOM_STT_REALTIME_PROFILES
            ],
            self._on_custom_stt_profile_selected,
            show_description=False,
        ).open(current.custom_stt_realtime_profile)

    def _on_custom_stt_profile_selected(self, profile: str) -> None:
        current = self._build_settings_with_provider_draft()
        if current is None or current.custom_stt_realtime_profile == profile:
            return
        draft = self._ensure_provider_settings_draft()
        self._provider_draft = replace(draft, custom_stt_realtime_profile=profile)
        self._record_provider_edit(CustomSttRealtimeProfileEdit(profile))
        self.has_provider_changes = True
        self._sync_custom_stt_profile_label(profile)
        _update_control_if_mounted(self._custom_stt_profile_btn)

    def _on_custom_stt_field_change(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        current = self._build_settings_with_provider_draft()
        if current is None or not (
            is_custom_stt_provider(current.stt_provider)
            or is_custom_stt_provider(current.peer_stt_provider)
        ):
            return
        self._ensure_provider_settings_draft()
        self.has_provider_changes = True

    def _on_custom_stt_endpoint_change_end(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        endpoint = (self._custom_stt_endpoint.value or "").strip()
        current = self._provider_draft or self._provider_snapshot
        if current.custom_stt_endpoint != endpoint:
            draft = self._ensure_provider_settings_draft()
            self._provider_draft = replace(draft, custom_stt_endpoint=endpoint)
            self._record_provider_edit(
                CustomSttEndpointEdit(self._provider_draft.custom_stt_endpoint)
            )
            self.has_provider_changes = True
        self._custom_stt_endpoint.value = endpoint
        _update_control_if_mounted(self._custom_stt_endpoint)

    def _on_custom_stt_model_change_end(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        model = (self._custom_stt_model.value or "").strip()
        current = self._provider_draft or self._provider_snapshot
        if current.custom_stt_model != model:
            draft = self._ensure_provider_settings_draft()
            self._provider_draft = replace(draft, custom_stt_model=model)
            self._record_provider_edit(CustomSttModelEdit(self._provider_draft.custom_stt_model))
            self.has_provider_changes = True
        self._custom_stt_model.value = model
        _update_control_if_mounted(self._custom_stt_model)

    def _custom_stt_extra_error_message(self, message_key: str, **kwargs: object) -> str:
        if not kwargs:
            return t(message_key)
        template = t(message_key)
        with contextlib.suppress(Exception):
            return template.format(**kwargs)
        return template

    def _show_custom_stt_extra_error(self, message_key: str, **kwargs: object) -> None:
        message = self._custom_stt_extra_error_message(message_key, **kwargs)
        self._custom_stt_extra_error_key = message_key
        self._custom_stt_extra_error_kwargs = dict(kwargs)
        self._custom_stt_extra_error.value = message
        self._custom_stt_extra_error.visible = True
        self._custom_stt_extra.error = message
        _update_control_if_mounted(self._custom_stt_extra)
        _update_control_if_mounted(self._custom_stt_extra_error)

    def _clear_custom_stt_extra_error(self) -> None:
        self._custom_stt_extra_error_key = ""
        self._custom_stt_extra_error_kwargs = {}
        self._custom_stt_extra_error.value = ""
        self._custom_stt_extra_error.visible = False
        self._custom_stt_extra.error = None
        _update_control_if_mounted(self._custom_stt_extra)
        _update_control_if_mounted(self._custom_stt_extra_error)

    def _on_custom_stt_extra_change_end(self, e) -> None:
        _ = e
        if self._provider_snapshot is None:
            return
        raw = (self._custom_stt_extra.value or "").strip()
        try:
            parsed = {} if not raw else json.loads(raw, parse_constant=_reject_json_constant)
        except json.JSONDecodeError:
            self._show_custom_stt_extra_error("settings.custom_stt.extra.invalid_json")
            return
        if not isinstance(parsed, dict):
            self._show_custom_stt_extra_error("settings.custom_stt.extra.must_be_object")
            return
        try:
            normalized = normalize_custom_stt_extra(
                parsed,
                preserve_turn_detection=True,
            )
        except CustomSTTConfigurationError as exc:
            self._show_custom_stt_extra_error(
                "settings.custom_stt.extra.rejected_key",
                key=str(exc),
            )
            return
        normalized_text = _custom_stt_extra_to_text(normalized)
        current = self._provider_draft or self._provider_snapshot
        if current.custom_stt_extra_json != normalized_text:
            draft = self._ensure_provider_settings_draft()
            self._provider_draft = replace(draft, custom_stt_extra_json=normalized_text)
            self._record_provider_edit(
                CustomSttExtraEdit(self._provider_draft.custom_stt_extra_json)
            )
            self.has_provider_changes = True
        self._custom_stt_extra.value = normalized_text
        self._clear_custom_stt_extra_error()
        _update_control_if_mounted(self._custom_stt_extra)

    def _on_custom_stt_secret_change(self, key: str, value: str) -> None:
        if key != "custom_stt_api_key":
            return
        stripped = value.strip()
        if not self._write_secret_value(key, stripped):
            if self.show_snackbar:
                self.show_snackbar(t("settings.custom_stt.api_key.save_failed"), COLOR_ERROR)
            return
        self._custom_stt_api_key.value = stripped
        from puripuly_heart.core.stt.custom import bump_custom_stt_secret_generation

        bump_custom_stt_secret_generation()
        if self.on_custom_stt_secret_changed:
            self.on_custom_stt_secret_changed()

    def _on_local_llm_secret_change(self, key: str, value: str) -> None:
        if key != "local_llm_api_key":
            return
        stripped = value.strip()
        if not self._write_secret_value(key, stripped):
            if self.show_snackbar:
                self.show_snackbar(t("settings.local_llm.api_key.save_failed"), COLOR_ERROR)
            return
        self._local_llm_api_key.value = stripped
        if self.on_local_llm_secret_changed:
            self.on_local_llm_secret_changed()

    def _on_secret_change(self, key: str, value: str) -> object:
        if self._provider_snapshot is None or not self._config_path:
            return False
        if self.on_provider_secret_change is not None:
            return self.on_provider_secret_change(key, value)

        if not self._write_secret_value(key, value):
            return False
        if not value and self.on_secret_cleared:
            with contextlib.suppress(Exception):
                self.on_secret_cleared(key)
        if key == "openrouter_api_key":
            self._sync_openrouter_pkce_button_state()
        return True

    def _on_audio_change(self) -> None:
        if self._general_snapshot is None:
            return

        new_host = self._audio_settings.host_api
        new_device = self._audio_settings.microphone
        new_desktop_output = self._audio_settings.desktop_output_device
        old_host = self._general_snapshot.input_host_api
        old_device = self._general_snapshot.input_device
        old_desktop_output = self._general_snapshot.output_device

        if old_host != new_host:
            self._emit_runtime_basic(f"[Settings] Audio Host changed: {old_host} -> {new_host}")
        if old_device != new_device:
            self._emit_runtime_basic(f"[Settings] Microphone changed: {old_device} -> {new_device}")
        if old_desktop_output != new_desktop_output:
            self._emit_runtime_basic(
                f"[Settings] Desktop loopback output changed: {old_desktop_output} -> {new_desktop_output}"
            )

        self._general_snapshot = replace(
            self._general_snapshot,
            input_host_api=new_host,
            input_device=new_device,
            output_device=new_desktop_output,
        )
        changes = []
        if old_host != new_host or old_device != new_device:
            changes.append(AudioInputSettingsIntent(new_host, new_device))
        if old_desktop_output != new_desktop_output:
            changes.append(DesktopAudioOutputSettingsIntent(new_desktop_output))
        if changes:
            self._emit_settings_changed(AudioSettingsIntent(tuple(changes)))

    def _on_mic_host_api_click(self, e) -> None:
        if not is_control_mounted(self):
            return
        options = self._audio_settings._get_host_api_options()
        modal = SettingsModal(
            self.page,
            t("settings.audio_host_api"),
            options,
            self._on_mic_host_api_selected,
            show_description=False,
        )
        modal.open(self._audio_settings.host_api)

    def _on_mic_host_api_selected(self, value: str) -> None:
        self._audio_settings.host_api = value
        self._audio_settings.microphone = ""
        self._sync_general_audio_card_texts()
        if is_control_mounted(self):
            self._mic_audio_text.update()
            self._audio_host_api_text.update()
        self._on_audio_change()

    def _on_mic_audio_click(self, e) -> None:
        if not is_control_mounted(self):
            return
        options = self._audio_settings._get_microphone_options()
        modal = SettingsModal(
            self.page,
            t("settings.section.microphone_audio"),
            options,
            self._on_mic_audio_selected,
            show_description=False,
        )
        modal.open(self._audio_settings.microphone)

    def _on_mic_audio_selected(self, value: str) -> None:
        self._audio_settings.microphone = value
        self._sync_general_audio_card_texts()
        if is_control_mounted(self):
            self._mic_audio_text.update()
        self._on_audio_change()

    def _on_loopback_audio_click(self, e) -> None:
        if not is_control_mounted(self):
            return
        list_process_options = getattr(self, "on_list_loopback_process_options", None)
        list_device_options = getattr(self, "on_list_loopback_device_options", None)
        list_options = getattr(self, "on_list_loopback_capture_options", None)
        if callable(list_options):
            current = (
                self.on_current_loopback_capture_option()
                if callable(getattr(self, "on_current_loopback_capture_option", None))
                else "device:"
            )
            if callable(list_device_options) and callable(list_process_options):
                device_options = list_device_options()
                process_section = t("settings.desktop_audio.section.process")
                initial_options: list[OptionItem] = [
                    OptionItem(value="", label="", section=process_section),
                    *device_options,
                ]
                modal = SettingsModal(
                    self.page,
                    t("settings.section.loopback_audio"),
                    initial_options,
                    self._on_loopback_audio_selected,
                    show_description=False,
                    two_column=True,
                )
                modal.open(current, loading_section=process_section)
                self._schedule_page_task(self._load_process_capture_options, modal, current)
            else:
                options = list_options()
                modal = SettingsModal(
                    self.page,
                    t("settings.section.loopback_audio"),
                    options,
                    self._on_loopback_audio_selected,
                    show_description=False,
                    two_column=True,
                )
                modal.open(current)
        else:
            options = self._audio_settings._get_desktop_output_options()
            current = self._audio_settings.desktop_output_device
            modal = SettingsModal(
                self.page,
                t("settings.section.loopback_audio"),
                options,
                self._on_loopback_audio_selected,
                show_description=False,
            )
            modal.open(current)

    async def _load_process_capture_options(self, modal: SettingsModal, current: str) -> None:
        list_process_options = getattr(self, "on_list_loopback_process_options", None)
        list_device_options = getattr(self, "on_list_loopback_device_options", None)
        if not callable(list_process_options) or not callable(list_device_options):
            return
        process_options = await asyncio.to_thread(list_process_options)
        device_options = await asyncio.to_thread(list_device_options)
        full_options: list[OptionItem] = [*process_options, *device_options]
        modal.replace_options(full_options)

    def _on_loopback_audio_selected(self, value: str) -> None:
        apply_option = getattr(self, "on_apply_loopback_capture_option", None)
        if callable(apply_option):
            apply_option(value)
            summary = (
                self.on_loopback_capture_summary()
                if callable(getattr(self, "on_loopback_capture_summary", None))
                else value
            )
            if value.startswith("device:"):
                self._audio_settings.desktop_output_device = value[len("device:") :]
            self._set_unit_card_value_text(
                self._loopback_audio_text,
                summary or t("settings.default_option"),
            )
            if is_control_mounted(self):
                self._loopback_audio_text.update()
            return
        self._audio_settings.desktop_output_device = value
        self._sync_general_audio_card_texts()
        if is_control_mounted(self):
            self._loopback_audio_text.update()
        self._on_audio_change()

    def _normalized_overlay_target(self, value: object) -> str:
        return OVERLAY_TARGET_DESKTOP if value == OVERLAY_TARGET_DESKTOP else OVERLAY_TARGET_STEAMVR

    def _current_overlay_target(self) -> str:
        if self._overlay_snapshot is None:
            return OVERLAY_TARGET_STEAMVR
        return self._normalized_overlay_target(self._overlay_snapshot.target)

    def _current_overlay_mode(self) -> str:
        if self._current_overlay_target() == OVERLAY_TARGET_DESKTOP:
            return OVERLAY_TARGET_DESKTOP
        if self._overlay_snapshot is not None and self._overlay_snapshot.vr_compatibility_mode:
            return _OVERLAY_MODE_STEAMVR_COMPATIBILITY
        return OVERLAY_TARGET_STEAMVR

    def _overlay_target_label_for(self, target: object) -> str:
        if target == _OVERLAY_MODE_STEAMVR_COMPATIBILITY:
            return t("settings.overlay.target.steamvr_compatibility")
        normalized_target = self._normalized_overlay_target(target)
        return t(f"settings.overlay.target.{normalized_target}")

    def _sync_overlay_target_control(self) -> None:
        self._set_unit_card_value_text(
            self._overlay_target_button,
            self._overlay_target_label_for(self._current_overlay_mode()),
            size=28,
        )
        self._overlay_target_button.disabled = self._overlay_snapshot is None

    def _sync_overlay_target_specific_visibility(self) -> None:
        desktop_selected = self._current_overlay_target() == OVERLAY_TARGET_DESKTOP
        for row in getattr(self, "_overlay_vr_rows", ()):
            row.visible = not desktop_selected
        for row in getattr(self, "_overlay_desktop_rows", ()):
            row.visible = desktop_selected

    @staticmethod
    def _normalize_desktop_overlay_size_preset(value: object) -> str:
        if isinstance(value, str) and value in DESKTOP_FLET_SIZE_PRESET_ORDER:
            return value
        return "medium"

    @staticmethod
    def _normalize_desktop_overlay_background_alpha(value: object) -> float:
        if isinstance(value, bool):
            return DESKTOP_FLET_DEFAULT_BACKGROUND_ALPHA
        try:
            alpha = float(value)
        except TypeError, ValueError:
            return DESKTOP_FLET_DEFAULT_BACKGROUND_ALPHA
        if not math.isfinite(alpha):
            return DESKTOP_FLET_DEFAULT_BACKGROUND_ALPHA
        return max(0.0, min(1.0, alpha))

    def _desktop_overlay_background_alpha_label_for(self, value: object) -> str:
        alpha = self._normalize_desktop_overlay_background_alpha(value)
        return setting_value_text("overlay.background_alpha", alpha, t)

    def _desktop_overlay_size_label_for(self, size_preset: object) -> str:
        normalized = self._normalize_desktop_overlay_size_preset(size_preset)
        return t(f"settings.overlay.desktop.size.option.{normalized}")

    def _current_desktop_overlay_size_preset(self) -> str:
        pending_size_preset = getattr(self, "_desktop_overlay_pending_size_preset", None)
        if pending_size_preset is not None:
            return pending_size_preset
        if self._overlay_snapshot is None:
            return "medium"
        return self._normalize_desktop_overlay_size_preset(
            self._overlay_snapshot.desktop_size_preset
        )

    def _current_desktop_overlay_background_alpha(self) -> float:
        if self._overlay_snapshot is None:
            return DESKTOP_FLET_DEFAULT_BACKGROUND_ALPHA
        return self._normalize_desktop_overlay_background_alpha(
            self._overlay_snapshot.desktop_background_alpha
        )

    def _desktop_overlay_lock_label_for(self, locked: bool) -> str:
        return t(
            "settings.overlay.desktop.lock.value.locked"
            if locked
            else "settings.overlay.desktop.lock.value.move"
        )

    def _current_desktop_overlay_locked(self) -> bool:
        if self._overlay_snapshot is None:
            return False
        if not self._desktop_overlay_runtime_lock_applies():
            return False
        pending_locked = getattr(self, "_desktop_overlay_pending_locked", None)
        if pending_locked is not None:
            return bool(pending_locked)
        return bool(getattr(self, "_desktop_overlay_captions_locked", False))

    def _desktop_overlay_runtime_lock_applies(self) -> bool:
        if getattr(self, "_overlay_state", "off") not in {"connected", "running"}:
            return False
        return (
            self._normalized_overlay_target(
                getattr(self, "_overlay_runtime_target", OVERLAY_TARGET_STEAMVR)
            )
            == OVERLAY_TARGET_DESKTOP
        )

    def _sync_desktop_overlay_main_controls(self) -> None:
        self._set_unit_card_value_text(
            self._desktop_overlay_size_button,
            self._desktop_overlay_size_label_for(self._current_desktop_overlay_size_preset()),
        )
        self._set_unit_card_value_text(
            self._desktop_overlay_lock_button,
            self._desktop_overlay_lock_label_for(self._current_desktop_overlay_locked()),
        )
        self._set_unit_card_value_text(
            self._desktop_overlay_swap_caption_languages_button,
            t(
                "settings.option.on"
                if self._current_desktop_overlay_swap_caption_languages()
                else "settings.option.off"
            ),
        )
        self._desktop_overlay_background_alpha_value_text.value = (
            self._desktop_overlay_background_alpha_label_for(
                self._current_desktop_overlay_background_alpha()
            )
        )
        disabled = self._overlay_snapshot is None
        self._desktop_overlay_size_button.disabled = disabled
        self._desktop_overlay_background_alpha_decrease_button.disabled = disabled
        self._desktop_overlay_background_alpha_increase_button.disabled = disabled
        self._desktop_overlay_lock_button.disabled = disabled
        self._desktop_overlay_swap_caption_languages_button.disabled = disabled
        self._overlay_vr_reset_button.disabled = disabled
        self._overlay_desktop_reset_button.disabled = disabled

    def _desktop_overlay_status_is_visible(self) -> bool:
        return bool(
            self._current_overlay_target() == OVERLAY_TARGET_DESKTOP
            or self._normalized_overlay_target(self._overlay_runtime_target)
            == OVERLAY_TARGET_DESKTOP
        )

    def _desktop_overlay_failure_action_kind(self) -> str:
        if self._overlay_failure_reason in _DESKTOP_OVERLAY_REOPEN_FAILURE_REASONS:
            return "reopen"
        return "retry"

    def _set_desktop_overlay_primary_action(
        self,
        *,
        label_key: str | None,
        action_kind: str | None,
        visible: bool,
    ) -> None:
        self._set_unit_card_value_text(
            self._desktop_overlay_primary_action,
            t(label_key) if label_key else "",
            size=20,
        )
        self._desktop_overlay_primary_action_kind = action_kind
        self._desktop_overlay_primary_action.visible = visible

    def _sync_desktop_overlay_status_control(self) -> None:
        state = self._overlay_state
        desktop_status_visible = self._desktop_overlay_status_is_visible() and state == "failed"
        self._desktop_overlay_status_card.visible = desktop_status_visible
        self._desktop_overlay_recovery_row.visible = desktop_status_visible
        self._desktop_overlay_reason_text.visible = False
        self._desktop_overlay_reason_text.value = ""
        self._desktop_overlay_helper_text.visible = False
        self._desktop_overlay_helper_text.value = ""
        self._desktop_overlay_open_agent_action.visible = False
        self._desktop_overlay_open_agent_action.disabled = False
        if not desktop_status_visible:
            self._disable_card_hover(self._desktop_overlay_primary_action)
            self._disable_card_hover(self._desktop_overlay_open_agent_action)

        if state == "failed":
            self._desktop_overlay_status_title.value = t("settings.overlay.desktop.status.failed")
            action_kind = self._desktop_overlay_failure_action_kind()
            self._desktop_overlay_reason_text.value = t(
                f"settings.overlay.desktop.recovery.message.{action_kind}",
                default=t("settings.overlay.desktop.recovery.message.retry"),
            )
            self._desktop_overlay_reason_text.visible = True
            action_key = (
                "settings.overlay.desktop.recovery.action.reopen"
                if action_kind == "reopen"
                else "settings.overlay.desktop.recovery.action.retry"
            )
            self._set_desktop_overlay_primary_action(
                label_key=action_key,
                action_kind=action_kind,
                visible=True,
            )
            self._desktop_overlay_open_agent_action.visible = True
        else:
            self._set_desktop_overlay_primary_action(
                label_key=None,
                action_kind=None,
                visible=False,
            )

    def _on_overlay_target_click(self, e) -> None:
        _ = e
        if not is_control_mounted(self) or self._overlay_snapshot is None:
            return
        options = [
            OptionItem(
                value=OVERLAY_TARGET_STEAMVR,
                label=self._overlay_target_label_for(OVERLAY_TARGET_STEAMVR),
            ),
            OptionItem(
                value=_OVERLAY_MODE_STEAMVR_COMPATIBILITY,
                label=self._overlay_target_label_for(_OVERLAY_MODE_STEAMVR_COMPATIBILITY),
            ),
            OptionItem(
                value=OVERLAY_TARGET_DESKTOP,
                label=self._overlay_target_label_for(OVERLAY_TARGET_DESKTOP),
            ),
        ]
        modal = SettingsModal(
            self.page,
            t("settings.overlay.caption_location"),
            options,
            self._on_overlay_target_selected,
            show_description=True,
        )
        modal.open(self._current_overlay_mode())

    def _on_overlay_target_selected(self, value: str) -> None:
        if self._overlay_snapshot is None:
            return
        if value == OVERLAY_TARGET_DESKTOP:
            target = OVERLAY_TARGET_DESKTOP
            vr_compatibility_mode = False
        elif value == _OVERLAY_MODE_STEAMVR_COMPATIBILITY:
            target = OVERLAY_TARGET_STEAMVR
            vr_compatibility_mode = True
        else:
            target = OVERLAY_TARGET_STEAMVR
            vr_compatibility_mode = False
        if (
            self._overlay_snapshot.target == target
            and self._overlay_snapshot.vr_compatibility_mode == vr_compatibility_mode
        ):
            return
        self._reset_card_motion(update=False)
        self._clear_card_hover()
        self._overlay_snapshot = replace(
            self._overlay_snapshot,
            target=target,
            vr_compatibility_mode=vr_compatibility_mode,
        )
        if self._overlay_state == "off":
            self._overlay_runtime_target = target
        self._sync_overlay_controls()
        self._emit_settings_changed(
            OverlayTargetSettingsIntent(
                self._overlay_snapshot.target,
                vr_compatibility_mode=self._overlay_snapshot.vr_compatibility_mode,
            )
        )

    def _on_desktop_overlay_size_click(self, e) -> None:
        _ = e
        if (
            not is_control_mounted(self)
            or self._overlay_snapshot is None
            or self._desktop_overlay_size_button.disabled
        ):
            return
        options = [
            OptionItem(
                value=preset,
                label=self._desktop_overlay_size_label_for(preset),
            )
            for preset in DESKTOP_FLET_SIZE_PRESET_DISPLAY_ORDER
        ]
        modal = SettingsModal(
            self.page,
            t("settings.overlay.desktop.size.title"),
            options,
            self._on_desktop_overlay_size_selected,
            show_description=False,
        )
        modal.open(self._current_desktop_overlay_size_preset())

    def _on_desktop_overlay_size_selected(self, value: str) -> None:
        if self._overlay_snapshot is None:
            return
        size_preset = self._normalize_desktop_overlay_size_preset(value)
        if self._current_desktop_overlay_size_preset() == size_preset:
            return
        self._invalidate_overlay_cascade()
        if self.on_desktop_overlay_size_change:
            self._desktop_overlay_pending_size_preset = size_preset
            self._sync_desktop_overlay_main_controls()
            self.on_desktop_overlay_size_change(size_preset)
            return
        self._overlay_snapshot = replace(
            self._overlay_snapshot,
            desktop_size_preset=size_preset,
        )
        self._desktop_overlay_pending_size_preset = None
        self._sync_desktop_overlay_main_controls()
        self._emit_settings_changed(DesktopOverlaySizeIntent(size_preset))

    def _current_desktop_overlay_swap_caption_languages(self) -> bool:
        if self._overlay_snapshot is None:
            return False
        return self._overlay_snapshot.desktop_swap_caption_languages

    def _on_desktop_overlay_swap_caption_languages_click(self, e) -> None:
        if (
            self._overlay_snapshot is None
            or self._desktop_overlay_swap_caption_languages_button.disabled
        ):
            return
        next_value = "off" if self._current_desktop_overlay_swap_caption_languages() else "on"
        self._on_desktop_overlay_swap_caption_languages_selected(next_value)

    def _on_desktop_overlay_swap_caption_languages_selected(self, value: str) -> None:
        if self._overlay_snapshot is None:
            return
        enabled = value == "on"
        if self._current_desktop_overlay_swap_caption_languages() == enabled:
            return
        self._overlay_snapshot = replace(
            self._overlay_snapshot,
            desktop_swap_caption_languages=enabled,
        )
        self._invalidate_overlay_cascade()
        self._desktop_overlay_swap_caption_languages_button.content.value = t(
            "settings.option.on" if enabled else "settings.option.off"
        )
        self._animate_toggle(self._desktop_overlay_swap_caption_languages_button, enabled)
        self._emit_settings_changed(DesktopOverlaySwapCaptionLanguagesIntent(enabled))

    def _on_desktop_overlay_lock_click(self, e) -> None:
        _ = e
        if self._overlay_snapshot is None or self._desktop_overlay_lock_button.disabled:
            return
        next_value = "move" if self._current_desktop_overlay_locked() else "locked"
        self._on_desktop_overlay_lock_selected(next_value)

    def _on_desktop_overlay_lock_selected(self, value: str) -> None:
        if self._overlay_snapshot is None:
            return
        locked = value == "locked"
        if self._current_desktop_overlay_locked() == locked:
            return
        if not self._desktop_overlay_runtime_lock_applies():
            return
        self._invalidate_overlay_cascade()
        self._desktop_overlay_pending_locked = locked
        self._desktop_overlay_captions_locked = locked
        self._desktop_overlay_lock_button.content.value = self._desktop_overlay_lock_label_for(
            locked
        )
        self._animate_toggle(self._desktop_overlay_lock_button, locked)
        if self.on_desktop_overlay_lock_change:
            self.on_desktop_overlay_lock_change(locked)

    def _overlay_step_values(self, field: str, delta: float) -> tuple[float, float]:
        if field == "background_alpha":
            alpha = self._current_desktop_overlay_background_alpha()
            transparency = max(0.0, min(1.0, round(1.0 - alpha + delta, 2)))
            return alpha, round(1.0 - transparency, 2)
        current = getattr(self._overlay_calibration, field)
        target = current + delta
        if field == "distance":
            target = round(max(_OVERLAY_DISTANCE_MIN, min(_OVERLAY_DISTANCE_MAX, target)), 2)
        return current, target

    @staticmethod
    def _step_displacement(field: str, amount: float) -> tuple[float, float]:
        return (0.0, amount) if field == "offset_y" else (amount, 0.0)

    def _shake_overlay_step(self, card: SharedCardWrapper, glyph: ft.Text, label: ft.Text) -> None:
        motion.cancel(glyph)
        motion.cancel(label)
        motion.shake(card, scope=self._card_motion)

    def _on_overlay_step(
        self,
        field: str,
        delta: float,
        card: SharedCardWrapper,
        glyph: ft.Text,
        label: ft.Text,
    ) -> None:
        self._invalidate_overlay_cascade()
        current, next_value = self._overlay_step_values(field, delta)
        if current == next_value:
            if not card.offset.x:
                self._shake_overlay_step(card, glyph, label)
            return

        motion.cancel(card, channels=("offset",), update=False)
        if card.scale != motion.BOUNCE_SCALE:
            motion.bounce(card, scope=self._card_motion)
        dx, dy = self._step_displacement(field, math.copysign(motion.NUDGE_DISTANCE, delta))
        motion.nudge(glyph, dx, dy, scope=self._card_motion)

        if field == "background_alpha":
            self._overlay_snapshot = replace(
                self._overlay_snapshot, desktop_background_alpha=next_value
            )
            value = self._desktop_overlay_background_alpha_label_for(next_value)
            if label.value != value:
                label.value = value
                self._slide_card_label(label, dx=-math.copysign(motion.TEXT_SWAP_OFFSET, delta))
            self._emit_settings_changed(DesktopOverlayBackgroundAlphaIntent(next_value))
        else:
            self._apply_overlay_calibration_field_immediately(field, next_value, roll_from=current)

    def _on_desktop_overlay_primary_action(self, e) -> None:
        _ = e
        action_kind = self._desktop_overlay_primary_action_kind
        if action_kind == "lock" and self.on_desktop_overlay_lock_change:
            self._bounce_card(self._desktop_overlay_primary_action)
            self.on_desktop_overlay_lock_change(True)
        elif action_kind == "edit" and self.on_desktop_overlay_lock_change:
            self._bounce_card(self._desktop_overlay_primary_action)
            self.on_desktop_overlay_lock_change(False)
        elif action_kind in {"retry", "reopen"} and self.on_desktop_overlay_recovery_action:
            self._bounce_card(self._desktop_overlay_primary_action)
            self.on_desktop_overlay_recovery_action(action_kind)

    def _on_desktop_overlay_open_agent(self, e) -> None:
        _ = e
        if self.on_open_agent:
            self.on_open_agent()

    def set_overlay_calibration(
        self,
        calibration: OverlayCalibration,
        *,
        preserve_draft: bool = False,
    ) -> None:
        calibration.validate()
        if calibration != self._overlay_calibration or (
            self._overlay_calibration_session_active and not preserve_draft
        ):
            self._reset_card_motion()
        self._overlay_calibration = calibration.copy()
        if self._overlay_snapshot is not None:
            self._overlay_snapshot = replace(
                self._overlay_snapshot,
                calibration=OverlayCalibrationSnapshot(
                    anchor=calibration.anchor,
                    distance=calibration.distance,
                    offset_x=calibration.offset_x,
                    offset_y=calibration.offset_y,
                    text_scale=calibration.text_scale,
                ),
            )

        if preserve_draft and self._overlay_calibration_session_active:
            self._sync_overlay_calibration_controls(self._overlay_calibration_draft)
            return

        self._overlay_calibration_draft = calibration.copy()
        self._overlay_calibration_session_active = False
        self._sync_overlay_calibration_controls(self._overlay_calibration)

    def _sync_overlay_calibration_controls(
        self,
        calibration: OverlayCalibration | None = None,
        *,
        roll: tuple[str, float] | None = None,
    ) -> None:
        current = calibration or self._overlay_calibration
        for label, value in (
            (self._overlay_anchor_button.content, self._overlay_anchor_label_for(current.anchor)),
            (
                self._overlay_text_scale_text.content,
                self._overlay_text_scale_label_for(current.text_scale),
            ),
        ):
            if label.value != value:
                label.value = value
                _update_control_if_mounted(label)
        for field, _, label in self._vr_position_controls():
            position = getattr(current, field)
            value = self._format_overlay_calibration_number(position)
            if label.value == value:
                continue
            label.value = value
            if roll and roll[0] == field:
                dx, dy = self._step_displacement(
                    field, -math.copysign(motion.TEXT_SWAP_OFFSET, position - roll[1])
                )
                self._slide_card_label(label, dx=dx, dy=dy)
            else:
                _update_control_if_mounted(label)

    def _vr_position_controls(self) -> tuple[tuple[str, SharedCardWrapper, ft.Text], ...]:
        return (
            ("distance", self._overlay_distance_card, self._overlay_distance_value_text),
            ("offset_x", self._overlay_offset_x_card, self._overlay_offset_x_value_text),
            ("offset_y", self._overlay_offset_y_card, self._overlay_offset_y_value_text),
        )

    def _begin_overlay_calibration_session(self) -> OverlayCalibration:
        if self._overlay_calibration_session_active:
            return self._overlay_calibration_draft.copy()

        if self.on_overlay_calibration_begin:
            calibration = self.on_overlay_calibration_begin()
        else:
            calibration = self._overlay_calibration.copy()

        calibration.validate()
        self._overlay_calibration_draft = calibration.copy()
        self._overlay_calibration_session_active = True
        return self._overlay_calibration_draft.copy()

    def _update_overlay_calibration_draft(
        self,
        field_name: str,
        value: object,
    ) -> OverlayCalibration:
        self._begin_overlay_calibration_session()

        if self.on_overlay_calibration_change:
            calibration = self.on_overlay_calibration_change(field_name, value)
            calibration.validate()
            self._overlay_calibration_draft = calibration.copy()
        else:
            if field_name == "anchor":
                setattr(self._overlay_calibration_draft, field_name, str(value))
            else:
                setattr(self._overlay_calibration_draft, field_name, float(value))
            self._overlay_calibration_draft.validate()

        return self._overlay_calibration_draft.copy()

    def _commit_overlay_calibration_draft(
        self, *, roll: tuple[str, float] | None = None
    ) -> OverlayCalibration:
        if self.on_overlay_calibration_apply:
            calibration = self.on_overlay_calibration_apply()
            calibration.validate()
        else:
            if not self._overlay_calibration_session_active:
                self._begin_overlay_calibration_session()
            calibration = self._overlay_calibration_draft.copy()

        self._overlay_calibration = calibration.copy()
        self._overlay_calibration_draft = calibration.copy()
        self._overlay_calibration_session_active = False
        calibration_snapshot = OverlayCalibrationSnapshot(
            anchor=calibration.anchor,
            distance=calibration.distance,
            offset_x=calibration.offset_x,
            offset_y=calibration.offset_y,
            text_scale=calibration.text_scale,
        )
        if self._overlay_snapshot is not None:
            self._overlay_snapshot = replace(
                self._overlay_snapshot,
                calibration=calibration_snapshot,
            )
        self._sync_overlay_calibration_controls(self._overlay_calibration, roll=roll)

        if self.on_overlay_calibration_apply is None:
            self._emit_settings_changed(OverlayCalibrationSettingsIntent(calibration_snapshot))

        return calibration.copy()

    def _apply_overlay_calibration_field_immediately(
        self,
        field_name: str,
        value: object,
        *,
        roll_from: float | None = None,
    ) -> OverlayCalibration | None:
        try:
            self._update_overlay_calibration_draft(field_name, value)
        except ValueError:
            self._sync_overlay_calibration_controls(self._overlay_calibration)
            return None

        return self._commit_overlay_calibration_draft(
            roll=(field_name, roll_from) if roll_from is not None else None
        )

    def _on_overlay_anchor_click(self, e) -> None:
        if not is_control_mounted(self) or self._overlay_snapshot is None:
            return
        options = [
            OptionItem(
                value=anchor,
                label=t(f"settings.overlay.calibration.anchor.{anchor}"),
                description=t(
                    f"settings.overlay.calibration.anchor.{anchor}.description",
                    default="",
                ),
            )
            for anchor in OVERLAY_CALIBRATION_ANCHORS
        ]
        modal = SettingsModal(
            self.page,
            t("settings.overlay.calibration.anchor"),
            options,
            self._on_overlay_anchor_selected,
            show_description=True,
        )
        modal.open(self._overlay_calibration.anchor)

    def _on_overlay_anchor_selected(self, value: str) -> None:
        self._invalidate_overlay_cascade()
        self._apply_overlay_calibration_field_immediately("anchor", value)

    def _on_overlay_text_scale_click(self, e) -> None:
        if not is_control_mounted(self) or self._overlay_snapshot is None:
            return
        options = [
            OptionItem(
                value=key,
                label=t(f"settings.overlay.calibration.text_scale.{key}"),
            )
            for key, _scale in _OVERLAY_TEXT_SCALE_PRESETS
        ]
        modal = SettingsModal(
            self.page,
            t("settings.overlay.calibration.text_scale"),
            options,
            self._on_overlay_text_scale_selected,
            show_description=False,
        )
        modal.open(self._overlay_text_scale_preset_key_for(self._overlay_calibration.text_scale))

    def _on_overlay_text_scale_selected(self, value: str) -> None:
        self._invalidate_overlay_cascade()
        self._apply_overlay_calibration_field_immediately(
            "text_scale", self._overlay_text_scale_value_for(value)
        )

    def _on_overlay_position_reset(self, e) -> None:
        _ = e
        if self._overlay_vr_reset_button.disabled:
            return
        self._invalidate_overlay_cascade()
        position_controls = self._vr_position_controls()
        for _, card, label in position_controls:
            motion.cancel(card)
            motion.cancel(label)
        for glyph in (
            self._overlay_distance_decrease_glyph,
            self._overlay_distance_increase_glyph,
            self._overlay_offset_x_decrease_glyph,
            self._overlay_offset_x_increase_glyph,
            self._overlay_offset_y_decrease_glyph,
            self._overlay_offset_y_increase_glyph,
        ):
            motion.cancel(glyph)
        revision = self._overlay_motion_revision
        before = self._overlay_calibration
        self._bounce_card(self._overlay_vr_reset_button)
        defaults = OverlayCalibration()
        for field_name in OverlayCalibration.__dataclass_fields__:
            self._update_overlay_calibration_draft(field_name, getattr(defaults, field_name))
        result = self._commit_overlay_calibration_draft()
        entries = []
        for field, card, label in position_controls:
            old_position = getattr(before, field)
            new_position = getattr(result, field)
            if self._format_overlay_calibration_number(old_position) != label.value:
                dx, dy = self._step_displacement(
                    field, -math.copysign(motion.TEXT_SWAP_OFFSET, new_position - old_position)
                )
                entries.append((card, label, dx, dy))
        self._schedule_overlay_cascade(entries, revision)

    def _on_desktop_overlay_position_reset(self, e) -> None:
        _ = e
        if self._overlay_snapshot is None or self._overlay_desktop_reset_button.disabled:
            return
        self._invalidate_overlay_cascade()
        reset = self.on_desktop_overlay_position_reset
        self._bounce_card(self._overlay_desktop_reset_button)
        if reset is None:
            self._emit_settings_changed(DesktopOverlayPositionResetIntent())
            return

        revision = self._overlay_motion_revision
        if self._current_desktop_overlay_locked():
            self._desktop_overlay_reset_revision = revision
        started_at = monotonic()

        def complete(unlocked: bool) -> None:
            if self._desktop_overlay_reset_revision != revision:
                return
            self._desktop_overlay_reset_revision = None
            if (
                not unlocked
                or not self._desktop_overlay_runtime_lock_applies()
                or self._current_desktop_overlay_locked()
            ):
                return
            self._schedule_overlay_cascade(
                [
                    (
                        self._desktop_overlay_lock_card,
                        self._desktop_overlay_lock_button.content,
                        0.0,
                        -motion.TEXT_SWAP_OFFSET,
                    )
                ],
                revision,
                delay=motion.BOUNCE_HOLD_S - (monotonic() - started_at),
            )

        reset(complete)

    def _schedule_overlay_cascade(
        self,
        entries: list[tuple[SharedCardWrapper, ft.Text, float, float]],
        revision: int,
        *,
        delay: float = motion.BOUNCE_HOLD_S,
    ) -> None:
        if not entries or revision != self._overlay_motion_revision:
            return

        def play(index: int) -> None:
            card, label, dx, dy = entries[index]
            if (
                revision != self._overlay_motion_revision
                or not is_control_mounted(self)
                or not is_control_mounted(card)
                or not is_control_mounted(label)
            ):
                return
            self._overlay_cascade_controls.update((card, label))
            motion.bounce(card, scope=self._card_motion)
            self._slide_card_label(label, dx=dx, dy=dy)
            if index + 1 < len(entries):
                self._card_motion.later(
                    card,
                    _OVERLAY_RESET_STAGGER_S,
                    lambda: play(index + 1),
                    key=_OVERLAY_RESET_CASCADE,
                )

        self._card_motion.later(self, delay, lambda: play(0), key=_OVERLAY_RESET_CASCADE)

    def sync_desktop_overlay_settings(self, settings: OverlaySettingsSnapshot) -> None:
        changed = settings != self._overlay_snapshot
        if changed:
            self._reset_card_motion(update=False)
        pending_size = self._desktop_overlay_pending_size_preset is not None
        self._overlay_snapshot = settings
        self._desktop_overlay_pending_size_preset = None
        if self._overlay_state == "off":
            self._overlay_runtime_target = self._current_overlay_target()
        if not changed and not pending_size:
            return
        calibration = settings.calibration
        self.set_overlay_calibration(
            replace(
                self._overlay_calibration,
                anchor=calibration.anchor,
                distance=calibration.distance,
                offset_x=calibration.offset_x,
                offset_y=calibration.offset_y,
                text_scale=calibration.text_scale,
            )
        )
        self._sync_overlay_controls()

    def set_overlay_peer_contract(self, contract: OverlayPeerConsumerContract) -> None:
        self._overlay_peer_contract = contract
        if self._provider_snapshot is not None:
            self._update_api_visibility()
            if is_control_mounted(self):
                self._api_keys_column.update()
        self._sync_overlay_controls()

    def _sync_overlay_controls(self) -> None:
        overlay_translation_enabled = bool(
            self._overlay_snapshot and self._overlay_snapshot.show_translation
        )
        overlay_peer_original_enabled = bool(
            self._overlay_snapshot and self._overlay_snapshot.show_peer_original
        )
        self._set_unit_card_value_text(
            self._overlay_translation_button,
            t("settings.option.on" if overlay_translation_enabled else "settings.option.off"),
        )
        self._set_unit_card_value_text(
            self._overlay_peer_original_button,
            t("settings.option.on" if overlay_peer_original_enabled else "settings.option.off"),
        )
        self._sync_overlay_target_control()
        self._sync_overlay_target_specific_visibility()
        self._sync_desktop_overlay_main_controls()
        self._sync_desktop_overlay_status_control()

        disabled = self._overlay_snapshot is None
        for action in (
            self._overlay_translation_button,
            self._overlay_peer_original_button,
            self._overlay_target_button,
            self._overlay_anchor_button,
            self._overlay_text_scale_text,
            self._overlay_distance_decrease_button,
            self._overlay_distance_increase_button,
            self._overlay_offset_x_decrease_button,
            self._overlay_offset_x_increase_button,
            self._overlay_offset_y_decrease_button,
            self._overlay_offset_y_increase_button,
        ):
            action.disabled = disabled
            if disabled:
                self._disable_card_hover(action)
        if is_control_mounted(self):
            self.update()

    def set_overlay_runtime_state(
        self,
        state: str,
        *,
        failure_reason: str | None = None,
        overlay_target: str | None = None,
        desktop_captions_locked: bool | None = None,
    ) -> None:
        before = (
            self._overlay_state,
            self._overlay_failure_reason,
            self._overlay_runtime_target,
            self._current_desktop_overlay_locked(),
        )
        self._overlay_state = state
        self._overlay_failure_reason = failure_reason
        if overlay_target is not None:
            self._overlay_runtime_target = self._normalized_overlay_target(overlay_target)
        elif state == "off":
            self._overlay_runtime_target = self._current_overlay_target()
        if desktop_captions_locked is not None:
            if self._desktop_overlay_runtime_lock_applies():
                self._desktop_overlay_pending_locked = None
                self._desktop_overlay_captions_locked = bool(desktop_captions_locked)
            else:
                self._desktop_overlay_pending_locked = None
                self._desktop_overlay_captions_locked = False
        after = (
            self._overlay_state,
            self._overlay_failure_reason,
            self._overlay_runtime_target,
            self._current_desktop_overlay_locked(),
        )
        if after == before:
            return
        reset_unlock = (
            self._desktop_overlay_reset_revision is not None
            and before[:3] == after[:3]
            and before[3]
            and not after[3]
        )
        if not reset_unlock:
            self._reset_card_motion(update=False)
        self._sync_overlay_controls()

    def _on_overlay_translation_click(self, e) -> None:
        if self._overlay_snapshot is None or self._overlay_translation_button.disabled:
            return
        next_value = "off" if self._overlay_snapshot.show_translation else "on"
        self._on_overlay_translation_selected(next_value)

    def _on_overlay_translation_selected(self, value: str) -> None:
        enabled = value == "on"
        if self._overlay_snapshot is None or self._overlay_snapshot.show_translation == enabled:
            return
        self._invalidate_overlay_cascade()
        self._overlay_snapshot = replace(self._overlay_snapshot, show_translation=enabled)
        self._overlay_translation_button.content.value = t(
            "settings.option.on" if enabled else "settings.option.off"
        )
        self._animate_toggle(self._overlay_translation_button, enabled)
        self._emit_settings_changed(OverlayTranslationSettingsIntent(enabled))

    def _on_overlay_peer_original_click(self, e) -> None:
        if self._overlay_snapshot is None or self._overlay_peer_original_button.disabled:
            return
        next_value = "off" if self._overlay_snapshot.show_peer_original else "on"
        self._on_overlay_peer_original_selected(next_value)

    def _on_overlay_peer_original_selected(self, value: str) -> None:
        enabled = value == "on"
        if self._overlay_snapshot is None or self._overlay_snapshot.show_peer_original == enabled:
            return
        self._invalidate_overlay_cascade()
        self._overlay_snapshot = replace(self._overlay_snapshot, show_peer_original=enabled)
        self._overlay_peer_original_button.content.value = t(
            "settings.option.on" if enabled else "settings.option.off"
        )
        self._animate_toggle(self._overlay_peer_original_button, enabled)
        self._emit_settings_changed(OverlayPeerOriginalSettingsIntent(enabled))

    def _handle_vad_visual_change(self, e) -> None:
        self._vad_slider.label = f"{float(e.control.value):.2f}"
        _update_control_if_mounted(self._vad_slider)

    def _handle_vad_change(self, e) -> None:
        self.apply_vad_threshold("self", float(e.control.value))

    def _handle_peer_vad_visual_change(self, e) -> None:
        self._peer_vad_slider.label = f"{float(e.control.value):.2f}"
        _update_control_if_mounted(self._peer_vad_slider)

    def _handle_peer_vad_change(self, e) -> None:
        self.apply_vad_threshold("peer", float(e.control.value))

    def vad_thresholds(self) -> dict[str, float] | None:
        if self._general_snapshot is None:
            return None
        return {
            "self": self._general_snapshot.self_vad_speech_threshold,
            "peer": self._general_snapshot.peer_vad_speech_threshold,
        }

    def apply_vad_threshold(self, channel: str, value: float) -> None:
        if self._general_snapshot is None:
            return
        new_vad = float(value)
        if channel == "peer":
            self._general_snapshot = replace(
                self._general_snapshot,
                peer_vad_speech_threshold=new_vad,
            )
            slider = self._peer_vad_slider
            intent = PeerVadSpeechThresholdIntent(new_vad)
        else:
            self._general_snapshot = replace(
                self._general_snapshot,
                self_vad_speech_threshold=new_vad,
            )
            slider = self._vad_slider
            intent = SelfVadSettingsIntent(new_vad)
        slider.value = new_vad
        slider.label = f"{new_vad:.2f}"
        _update_control_if_mounted(slider)
        self._emit_settings_changed(intent)

    def _on_vrc_mic_click(self, e) -> None:
        """Toggle VRC mic intercept immediately from the unit card."""
        if self._general_snapshot is None:
            return
        next_value = "off" if self._general_snapshot.vrc_mic_intercept else "on"
        self._on_vrc_mic_selected(next_value)

    def _on_audio_test_click(self, e) -> None:
        """Request the app/controller-owned audio-test lifecycle."""
        _ = e
        if self.on_start_audio_test is not None:
            self.on_start_audio_test()

    def _on_vrc_mic_selected(self, value: str) -> None:
        """处理选项卡的选择结果

        Handle VRC mic intercept selection result.
        """
        if self._general_snapshot is None:
            return
        new_value = value == "on"
        if self._general_snapshot.vrc_mic_intercept == new_value:
            return
        self._emit_runtime_basic(f"[Settings] VRC mic intercept toggled: {new_value}")
        self._general_snapshot = replace(
            self._general_snapshot,
            vrc_mic_intercept=new_value,
        )

        self._vrc_mic_text.content.value = t(
            "settings.vrc_mic.on" if new_value else "settings.vrc_mic.off"
        )
        self._animate_toggle(self._vrc_mic_text, new_value)
        self._emit_settings_changed(VrcMicInterceptSettingsIntent(new_value))

    def _on_chatbox_source_click(self, e) -> None:
        """Open chatbox output format modal."""
        if not is_control_mounted(self) or self._general_snapshot is None:
            return
        modal = ChatboxFormatModal(self.page, self._on_chatbox_format_committed)
        modal.open(
            self._general_snapshot.chatbox_include_source,
            self._general_snapshot.chatbox_source_format,
            self._general_snapshot.chatbox_custom_format,
        )

    def _on_chatbox_format_committed(
        self, include_source: bool | None, source_format: str, custom_format: str
    ) -> None:
        snapshot = self._general_snapshot
        if snapshot is None:
            return
        previous_label = _chatbox_source_label(snapshot.chatbox_include_source, snapshot)
        if (snapshot.chatbox_source_format, snapshot.chatbox_custom_format) != (
            source_format,
            custom_format,
        ):
            self._emit_runtime_basic("[Settings] Chatbox source format changed")
            snapshot = replace(
                snapshot,
                chatbox_source_format=source_format,
                chatbox_custom_format=custom_format,
            )
            self._general_snapshot = snapshot
            self._emit_settings_changed(
                ChatboxSourceFormatSettingsIntent(source_format, custom_format)
            )
        if include_source is not None and snapshot.chatbox_include_source != include_source:
            self._emit_runtime_basic(f"[Settings] Chatbox include source toggled: {include_source}")
            snapshot = replace(snapshot, chatbox_include_source=include_source)
            self._general_snapshot = snapshot
            self._emit_settings_changed(ChatboxSourceSettingsIntent(include_source))
        label = _chatbox_source_label(snapshot.chatbox_include_source, snapshot)
        if label != previous_label:
            self._chatbox_source_text.content.value = label
            self._animate_toggle(
                self._chatbox_source_text, snapshot.chatbox_include_source, bounce=False
            )

    def _on_osc_connection_click(self, e) -> None:
        _ = e
        if self._general_snapshot is None or not is_control_mounted(self):
            return
        self._osc_connection_modal = OscConnectionModal(
            self.page,
            self._on_osc_connection_selected,
            effective_ports_provider=self.on_osc_effective_ports,
        )
        self._osc_connection_modal.open(
            self._general_snapshot.osc_connection_mode,
            int(self._general_snapshot.osc_send_port or self._general_snapshot.osc_port),
            int(self._general_snapshot.osc_receive_port),
        )

    def _on_osc_connection_selected(self, mode: str, send_port: int, receive_port: int) -> None:
        if self._general_snapshot is None:
            return
        if mode not in {"automatic", "manual", "off"}:
            return
        try:
            send_port = int(send_port)
            receive_port = int(receive_port)
        except TypeError, ValueError:
            return
        if not 1 <= send_port <= 65535 or not 1 <= receive_port <= 65535:
            return
        self._general_snapshot = replace(
            self._general_snapshot,
            osc_connection_mode=mode,
            osc_send_port=send_port,
            osc_receive_port=receive_port,
        )
        self._sync_osc_connection_card(self._general_snapshot)
        if is_control_mounted(self):
            self._osc_connection_text.update()
        self._emit_settings_changed(
            OscConnectionSettingsIntent(
                connection_mode=self._general_snapshot.osc_connection_mode,
                send_port=self._general_snapshot.osc_send_port,
                receive_port=self._general_snapshot.osc_receive_port,
            )
        )

    def _build_readings_card(self) -> tuple[SettingsUnitCard, ft.Container]:
        title = ft.Text(
            t("settings.readings"),
            size=24,
            weight=ft.FontWeight.BOLD,
            color=COLOR_SECONDARY,
        )
        button = self._build_clickable_text(
            t("settings.option.off"),
            self._on_readings_click,
            max_lines=2,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        button.disabled = True
        self._readings_views.append((title, button))
        return self._wrap_unit_card(title=title, value=button), button

    def _selected_reading_settings(self) -> tuple[str, ...]:
        if self._general_snapshot is None:
            return ()
        return tuple(
            setting for setting in READING_SETTINGS if getattr(self._general_snapshot, setting)
        )

    def _readings_display_label(self) -> str:
        selected = self._selected_reading_settings()
        if not selected:
            return t("settings.option.off")
        if len(selected) == 1:
            return t(f"settings.readings.{selected[0]}")
        return t("settings.readings.count", count=len(selected))

    def _on_readings_click(self, e) -> None:
        if (
            not is_control_mounted(self)
            or self._general_snapshot is None
            or (e is not None and getattr(getattr(e, "control", None), "disabled", False))
            or all(button.disabled for _, button in self._readings_views)
        ):
            return
        options = [
            OptionItem(
                value=setting,
                label=t(f"settings.readings.{setting}"),
            )
            for setting in READING_SETTINGS
        ]
        SettingsModal(
            self.page,
            t("settings.readings.modal_title"),
            options,
            lambda _value: None,
            show_description=False,
            multi_select=True,
            min_selected=0,
            on_selection_change=self._on_readings_changed,
        ).open(self._selected_reading_settings())

    def _on_readings_changed(self, values: tuple[str, ...]) -> None:
        if self._general_snapshot is None:
            return
        selected = set(values)
        changes = [
            (setting, setting in selected)
            for setting in READING_SETTINGS
            if getattr(self._general_snapshot, setting) != (setting in selected)
        ]
        if not changes:
            return
        self._invalidate_overlay_cascade()
        self._general_snapshot = replace(
            self._general_snapshot,
            **{setting: enabled for setting, enabled in changes},
        )
        self._sync_readings_card()
        for setting, enabled in changes:
            self._emit_settings_changed(ReadingSettingsIntent(setting, enabled))

    def _sync_readings_card(self) -> None:
        title_text = t("settings.readings")
        value_text = self._readings_display_label()
        disabled = self._general_snapshot is None
        for title, button in self._readings_views:
            title.value = title_text
            self._set_unit_card_value_text(button, value_text)
            button.disabled = disabled
            if disabled:
                self._disable_card_hover(button)
            _update_control_if_mounted(button)

    def _on_clipboard_auto_translate_click(self, e) -> None:
        """Toggle clipboard auto-translate immediately from the unit card."""
        if self._general_snapshot is None:
            return
        next_value = "off" if self._general_snapshot.clipboard_auto_translate_enabled else "on"
        self._on_clipboard_auto_translate_selected(next_value)

    def _on_clipboard_auto_translate_selected(self, value: str) -> None:
        """Handle clipboard auto-translate selection result."""
        if self._general_snapshot is None:
            return
        new_value = value == "on"
        if self._general_snapshot.clipboard_auto_translate_enabled == new_value:
            return
        self._emit_runtime_basic(f"[Settings] Clipboard auto translate toggled: {new_value}")
        self._general_snapshot = replace(
            self._general_snapshot,
            clipboard_auto_translate_enabled=new_value,
        )
        self._clipboard_auto_translate_text.content.value = t(
            "settings.clipboard_auto_translate.on"
            if new_value
            else "settings.clipboard_auto_translate.off"
        )
        self._animate_toggle(self._clipboard_auto_translate_text, new_value)
        self._emit_settings_changed(ClipboardSettingsIntent(new_value))

    def _on_activation_notice_click(self, e) -> None:
        if self._general_snapshot is None or self._activation_notice_button.disabled:
            return
        enabled = not self._general_snapshot.activation_notice_enabled
        self._general_snapshot = replace(
            self._general_snapshot,
            activation_notice_enabled=enabled,
        )
        self._activation_notice_button.content.value = t(
            "settings.option.on" if enabled else "settings.option.off"
        )
        self._animate_toggle(self._activation_notice_button, enabled)
        self._emit_settings_changed(ActivationNoticeSettingsIntent(enabled))

    def _on_telemetry_enabled_click(self, e) -> None:
        _ = e
        if not is_control_mounted(self) or self._general_snapshot is None:
            return

        enabled = not self._general_snapshot.telemetry_enabled
        self._general_snapshot = replace(
            self._general_snapshot,
            telemetry_enabled=enabled,
        )
        self._sync_telemetry_enabled_card(self._general_snapshot)
        self._animate_toggle(self._telemetry_enabled_text, enabled)
        if self.on_telemetry_enabled_change is not None:
            self.on_telemetry_enabled_change(enabled)

    def _on_prompt_change(self, value: str) -> None:
        self._prompt_editor.value = value
        self._stage_prompt_draft(value)

    def _on_prompt_commit(self, value: str) -> None:
        self._stage_prompt_draft(value)
        if self.on_pending_prompt_changed is not None:
            self.on_pending_prompt_changed(PromptApplyIntent(value))
        if not self.has_pending_prompt_changes and value == self._committed_prompt_value():
            return
        if self.has_provider_changes:
            return
        if self.has_pending_prompt_changes:
            self._emit_prompt_apply_settings(PromptApplyIntent(value))

    def _on_reset_prompt(self, e) -> None:
        """Reset prompt to default for current provider."""
        self._prompt_editor.load_default_prompt()
        self._on_prompt_commit(self._prompt_editor.value)

    def _show_custom_vocabulary_limit_snackbar(self) -> None:
        if self.show_snackbar:
            self.show_snackbar(
                t(
                    "snackbar.custom_vocabulary_limit",
                    max_terms=MAX_CUSTOM_VOCAB_TERMS,
                ),
                COLOR_WARNING,
            )

    def _set_custom_vocabulary_terms_for_current_language(self, next_terms: list[str]) -> None:
        if self._prompt_snapshot is None:
            return

        source_language = self._current_source_language()
        current_terms = list(self._prompt_snapshot.custom_vocabulary_terms)
        applied_terms = list(next_terms)
        next_enabled = bool(applied_terms) or (
            self._prompt_snapshot.custom_vocabulary_other_languages_have_terms
        )

        if (
            current_terms == applied_terms
            and self._prompt_snapshot.custom_vocabulary_enabled == next_enabled
        ):
            return

        self._prompt_snapshot = replace(
            self._prompt_snapshot,
            custom_vocabulary_enabled=next_enabled,
            custom_vocabulary_terms=tuple(applied_terms),
        )
        self._custom_vocab_tag_editor.set_terms(
            applied_terms, animate_new=self._settings_hub.active_key == "models"
        )
        self._emit_settings_changed(
            CustomVocabularySettingsIntent(
                source_language=source_language,
                terms=tuple(applied_terms),
            )
        )

    def _on_custom_vocabulary_add_terms(self, submitted_terms: list[str]) -> None:
        if self._prompt_snapshot is None:
            return

        current_terms = list(self._prompt_snapshot.custom_vocabulary_terms)
        next_terms = list(current_terms)
        seen_terms = set(current_terms)
        cap_exceeded = False

        for term in submitted_terms:
            if term in seen_terms:
                continue
            seen_terms.add(term)
            if len(next_terms) >= MAX_CUSTOM_VOCAB_TERMS:
                cap_exceeded = True
                continue
            next_terms.append(term)

        if cap_exceeded:
            self._show_custom_vocabulary_limit_snackbar()

        self._set_custom_vocabulary_terms_for_current_language(next_terms)

    def _on_custom_vocabulary_remove_term(self, term: str) -> None:
        if self._prompt_snapshot is None:
            return

        current_terms = list(self._prompt_snapshot.custom_vocabulary_terms)
        try:
            current_terms.remove(term)
        except ValueError:
            return
        self._set_custom_vocabulary_terms_for_current_language(current_terms)

    async def _verify_key(self, provider: str, key: str) -> ProviderCredentialVerificationOutcome:
        """Verify API key."""
        if self.on_verify_api_key:
            result = await self.on_verify_api_key(provider, key)
            if (
                provider == "openrouter"
                and self._provider_snapshot is not None
                and self._openrouter_key.value == key
            ):
                current = self._provider_draft or self._provider_snapshot
                updated = replace(
                    current,
                    verified=replace(current.verified, openrouter=result.status == "verified"),
                )
                if self._provider_draft is None:
                    self._provider_snapshot = updated
                else:
                    self._provider_draft = updated
                self._sync_openrouter_pkce_button_state()
            return result
        return ProviderCredentialVerificationOutcome(
            status="unknown", provider=provider, error_text="Verification not available"
        )

    def _emit_settings_changed(self, intent: ImmediateSettingsIntent) -> None:
        if self.on_settings_changed:
            self.on_settings_changed(intent)

    def _emit_prompt_apply_settings(self, intent: PromptApplyIntent) -> None:
        if self.on_prompt_apply_settings:
            self.on_prompt_apply_settings(intent)

    # --- Locale ---
    def apply_locale(self) -> None:
        """Update all labels when locale changes."""
        self._reset_card_motion()
        self._custom_vocab_tag_editor.apply_locale()
        self._peer_auto_languages_editor.apply_locale()
        font_family = font_for_language(get_locale())
        for key, _icon in _SETTINGS_CATEGORIES:
            self._settings_hub.set_category_label(
                key, self._settings_category_label(key), font_family
            )
        self._voice_panel.apply_locale()
        self._presets_panel.apply_locale()
        self._sharing_panel.apply_locale()

        # Section titles
        self._stt_title.value = t("settings.section.stt")
        self._trans_title.value = t("settings.section.translation")
        self._api_title.value = t("settings.section.api_keys")
        self._managed_key_title.value = t("settings.managed_key.title")
        self._ui_title.value = t("settings.section.ui")
        self._audio_host_api_title.value = t("settings.audio_host_api")
        self._mic_audio_title.value = t("settings.section.microphone_audio")
        self._loopback_audio_title.value = t("settings.section.loopback_audio")
        self._self_vad_title.value = t("settings.section.self_vad_sensitivity")
        self._peer_vad_title.value = t("settings.section.peer_vad_sensitivity")
        self._audio_test_title.value = t("settings.audio_test")
        self._translation_connection_title.value = t("settings.translation_connection")
        self._cloud_free_tier_title.value = t("settings.cloud_free_tier")
        self._speaker_diarization_title.value = t("settings.speaker_diarization")
        self._sync_speaker_diarization_card()
        self._sync_cloud_free_tier_card()
        self._local_llm_connection_title.value = t("settings.local_llm.connection")
        self._custom_stt_connection_title.value = t("settings.custom_stt.title")
        self._custom_stt_endpoint.label = t("settings.custom_stt.endpoint")
        self._custom_stt_model.label = t("settings.custom_stt.model")
        self._sync_custom_stt_card()
        self._http_extension_title.value = t("settings.http_extension.title")
        self._http_extension_path_title.value = t("settings.http_extension.path")
        self._http_extension_refresh_title.value = t("settings.http_extension.refresh")
        self._set_unit_card_value_text(
            self._http_extension_path_text,
            t("settings.http_extension.open"),
        )
        self._sync_http_extension_card()
        self._local_llm_base_url.label = t("settings.local_llm.base_url")
        self._local_llm_model.label = t("settings.local_llm.model")
        self._local_llm_extra_body.label = t("settings.local_llm.extra_body")
        self._local_llm_extra_body_helper.value = t("settings.local_llm.extra_body.description")
        if self._local_llm_base_url.error:
            self._local_llm_base_url.error = t("settings.local_llm.base_url.invalid")
        if self._local_llm_model.error:
            self._local_llm_model.error = t("settings.local_llm.model.required")
        if self._local_llm_extra_body_error.visible:
            error_key = self._local_llm_extra_body_error_key
            error_kwargs = self._local_llm_extra_body_error_kwargs
            if error_key:
                message = self._local_llm_extra_body_error_message(error_key, **error_kwargs)
                self._local_llm_extra_body_error.value = message
                self._local_llm_extra_body.error = message
        self._persona_title.value = t("settings.section.persona")
        self._custom_vocab_title.value = t("settings.section.custom_vocabulary")
        self._vrc_mic_title.value = t("settings.vrc_mic_intercept")
        self._osc_connection_title.value = t("settings.osc.connection.title")
        self._chatbox_source_title.value = t("settings.chatbox_include_source")
        self._clipboard_auto_translate_title.value = t("settings.clipboard_auto_translate")
        self._sync_readings_card()
        self._photo_enabled_title.value = t("settings.photo.enabled.title")
        self._photo_model_title.value = t("settings.photo.model.title")
        self._photo_route_title.value = t("settings.photo.route.title")
        self._photo_fallback_title.value = t("settings.photo.gemini_fallback.title")
        self._photo_remaining_title.value = t("settings.photo.remaining.title")
        self._photo_remaining_promotion.value = t("settings.photo.remaining.promotion")
        self._photo_helium_remaining_label.value = t("settings.photo.model.gemini")
        self._photo_managed_remaining_label.value = t("settings.photo.gemini_fallback.managed")
        self._photo_delete_title.value = t("settings.photo.delete_translated.title")
        self._telemetry_enabled_title.value = t("settings.telemetry.title")
        self._activation_notice_title.value = t("settings.activation_notice.title")
        self._sync_activation_notice_card()
        self._peer_provider_title.value = t("settings.section.peer_stt")
        self._gpu_device_title.value = t("settings.gpu_device.asr")
        self._gpu_llm_title.value = t("settings.gpu_device.llm")
        for title, button in self._model_assets_labels:
            title.value = t("settings.model_assets")
            self._set_unit_card_value_text(button, t("settings.model_assets.action"))
        self._overlay_target_title.value = t("settings.overlay.caption_location")
        self._overlay_translation_title.value = t("settings.overlay.show_translation")
        self._overlay_peer_original_title.value = t("settings.overlay.show_peer_original")
        self._audio_settings.apply_locale()
        self._sync_general_audio_card_texts()
        self._overlay_anchor_title.value = t("settings.overlay.calibration.anchor")
        self._overlay_distance_title.value = t("settings.overlay.calibration.distance")
        self._overlay_offset_x_title.value = t("settings.overlay.calibration.offset_x")
        self._overlay_offset_y_title.value = t("settings.overlay.calibration.offset_y")
        self._overlay_text_scale_title.value = t("settings.overlay.calibration.text_scale")
        self._overlay_vr_reset_title.value = t("settings.overlay.position_reset.vr.title")
        self._overlay_desktop_reset_title.value = t("settings.overlay.position_reset.desktop.title")
        self._desktop_overlay_size_title.value = t("settings.overlay.desktop.size.title")
        self._desktop_overlay_background_alpha_title.value = t(
            "settings.overlay.desktop.background_alpha.title"
        )
        self._desktop_overlay_lock_title.value = t("settings.overlay.desktop.lock.title")
        self._desktop_overlay_swap_caption_languages_title.value = t(
            "settings.overlay.desktop.swap_caption_languages.title"
        )
        self._set_unit_card_value_text(
            self._overlay_vr_reset_button, t("settings.overlay.position_reset.action.vr")
        )
        self._set_unit_card_value_text(
            self._overlay_desktop_reset_button,
            t("settings.overlay.position_reset.action.desktop"),
        )
        _set_text_button_label(self._reset_prompt_btn, t("settings.reset_prompt"))
        self._sync_prompt_tab_copy()

        # Update dynamic buttons by replacing the entire style object
        ui_font = font_for_language(get_locale())
        display_settings = self._build_settings_with_provider_draft()

        if self._reset_prompt_btn:
            self._reset_prompt_btn.style = self._get_button_style(ui_font)

        if self._qwen_region_btn:
            self._qwen_region_btn.style = self._get_button_style(ui_font)
        if getattr(self, "_api_guide_btn", None) is not None:
            _set_text_button_label(self._api_guide_btn, t("settings.api_keys_guide"))
            self._api_guide_btn.style = self._get_button_style(ui_font)
        if self._openrouter_pkce_button:
            self._sync_openrouter_pkce_button_state(display_settings)
        self._chatgpt_connect_button.style = self._get_button_style(
            ui_font,
            size=20,
            default_color=COLOR_NEUTRAL_DARK,
            disabled_color=COLOR_NEUTRAL_DARK,
        )
        self._chatgpt_usage_button.style = self._get_button_style(ui_font, size=20)
        self._chatgpt_sign_out_button.style = self._get_button_style(ui_font, size=20)
        self._sync_chatgpt_account_card()
        self._sync_clickable_text_control_fonts(ui_font)
        for glyph_text in (
            getattr(self, "_overlay_distance_decrease_glyph", None),
            getattr(self, "_overlay_distance_increase_glyph", None),
            getattr(self, "_overlay_offset_x_decrease_glyph", None),
            getattr(self, "_overlay_offset_x_increase_glyph", None),
            getattr(self, "_overlay_offset_y_decrease_glyph", None),
            getattr(self, "_overlay_offset_y_increase_glyph", None),
            getattr(self, "_desktop_overlay_background_alpha_decrease_glyph", None),
            getattr(self, "_desktop_overlay_background_alpha_increase_glyph", None),
        ):
            if glyph_text:
                glyph_text.font_family = ui_font
                glyph_text.size = 22
        # Update text controls with current selection labels
        if display_settings:
            self._sync_stt_provider_labels(display_settings)
            self._set_unit_card_value_text(
                self._llm_text,
                self._get_llm_display_label(display_settings),
            )
            self._set_translation_connection_text(
                self._get_translation_connection_display_label(display_settings),
            )
            self._sync_translation_connection_title(display_settings)
            self._sync_http_extension_card(display_settings, force_credentials=True)
            self._sync_managed_key_card(display_settings)
            if self._general_snapshot is not None:
                self._ui_text.content.value = locale_label(self._general_snapshot.locale)
            self._vrc_mic_text.content.value = t(
                "settings.vrc_mic.on"
                if self._general_snapshot is not None and self._general_snapshot.vrc_mic_intercept
                else "settings.vrc_mic.off"
            )
            if self._general_snapshot is not None:
                self._sync_osc_connection_card(self._general_snapshot)
            self._chatbox_source_text.content.value = _chatbox_source_label(
                self._general_snapshot is not None
                and self._general_snapshot.chatbox_include_source,
                self._general_snapshot,
            )
            self._clipboard_auto_translate_text.content.value = t(
                "settings.clipboard_auto_translate.on"
                if self._general_snapshot is not None
                and self._general_snapshot.clipboard_auto_translate_enabled
                else "settings.clipboard_auto_translate.off"
            )
            if self._general_snapshot is not None:
                self._sync_telemetry_enabled_card(self._general_snapshot)
            self._sync_photo_setting_cards()
            self._sync_photo_status_cards()
            self._set_unit_card_value_text(
                self._audio_test_text,
                t("settings.audio_test.action"),
            )
            self._sync_overlay_controls()
            self._sync_overlay_calibration_controls()

        # Qwen Region label
        if display_settings:
            self._sync_qwen_connection_controls(display_settings, reset_host=False)
        self._qwen_api_host.label = t("settings.qwen_api_host")
        self._set_qwen_api_host_status(self._qwen_api_host_status)

        # Components
        for key_fields in self._credential_fields_by_category.values():
            for field in key_fields:
                field.apply_locale()
        self._managed_trial_usage_bar.apply_locale()
        self._photo_remaining_bar.apply_locale()
        self._photo_helium_remaining_bar.apply_locale()
        self._audio_settings.apply_locale()
        self._prompt_editor.apply_locale()
        self._sync_gpu_device_card()

        if is_control_mounted(self):
            self.update()

    def refresh_prompt_if_empty(self) -> None:
        """Load default prompt if current is empty."""
        self._prompt_editor.load_default_if_empty()
