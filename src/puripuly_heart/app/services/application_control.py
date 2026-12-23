from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from puripuly_heart.app.control_presentation import SETTINGS_PRESENTATION
from puripuly_heart.app.language_selection import LanguageSelectionChange
from puripuly_heart.app.ports.client_messages import Message, UnavailableReason, reason_fields
from puripuly_heart.app.ports.managed_gemma_translation import ManagedGemmaTranslationSelection
from puripuly_heart.app.ports.settings_secrets import SettingsSecretValuesSnapshot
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
    DesktopOverlaySizeIntent,
    DesktopOverlaySwapCaptionLanguagesIntent,
    LlmGpuDeviceEdit,
    LocaleSettingsIntent,
    LocalLlmBaseUrlEdit,
    LocalLlmExtraBodyEdit,
    LocalLlmModelEdit,
    OscConnectionSettingsIntent,
    OverlayPeerOriginalSettingsIntent,
    OverlayTargetSettingsIntent,
    OverlayTranslationSettingsIntent,
    OverlayVrCompatibilitySettingsIntent,
    PeerExpectedLanguagesIntent,
    PeerSttProviderEdit,
    PeerVadHangoverIntent,
    PeerVadPreRollIntent,
    PeerVadSpeechThresholdIntent,
    PeerVoiceRouteEdit,
    PhotoDeleteTranslatedSettingsIntent,
    PhotoEnabledSettingsIntent,
    PhotoRouteSettingsIntent,
    PhotoServerSettingsIntent,
    PhotoStatusSnapshot,
    PromptApplyIntent,
    ProviderApplyIntent,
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
    VrcMicInterceptSettingsIntent,
)
from puripuly_heart.app.services.application_control_events import ControlEvents
from puripuly_heart.app.services.audio_diagnosis import audio_diagnosis_receipt
from puripuly_heart.app.services.canonical_settings_persistence import canonical_snapshot_values
from puripuly_heart.app.services.capture.peer_capture_target_application import (
    PeerCaptureTargetUnavailable,
)
from puripuly_heart.app.services.managed.managed_auth import MANAGED_TRIAL_STATES
from puripuly_heart.app.services.preset_presentation import PresetPresentationOwner
from puripuly_heart.app.services.provider.provider_runtime_apply import PresetHttpExtensionChanged
from puripuly_heart.app.services.recognition_probe import (
    RECOGNITION_PROBE_METADATA,
    run_recognition_probe,
)
from puripuly_heart.app.services.translation_probe import (
    TRANSLATION_PROBE_METADATA,
    run_translation_probe,
    translation_probe_direction,
)
from puripuly_heart.app.services.voice_command_execution import (
    VoiceCommandExecution,
    captions_state,
    capture_ready,
)
from puripuly_heart.config.photo_server import (
    PHOTO_COORDINATES,
    parse_photo_extra_body,
    photo_endpoint,
)
from puripuly_heart.config.provider_values import (
    CUSTOM_STT_REALTIME_PROFILES,
    QwenRegion,
    STTProviderName,
    normalize_stt_provider,
)
from puripuly_heart.config.runtime_resolution import effective_secondary_source_language
from puripuly_heart.config.settings_vnext.preset_projection import (
    PrivatePresetConfiguration,
    contains_private_provider_options,
    contains_private_transport_value,
    materialize_preset,
    preset_configuration_equal,
    preset_matches,
    read_preset_configuration,
    snapshot_preset,
)
from puripuly_heart.config.settings_vnext.preset_schema import (
    PRESET_SLOTS,
    PresetSettings,
    PresetSlot,
    validate_preset_alias,
)
from puripuly_heart.config.settings_vnext.schema import PHOTO_ROUTES, AppSettingsVNext, PhotoIntent
from puripuly_heart.config.translation_values import (
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    VOICE_TRANSLATION_ROUTES,
    TranslationConnection,
    TranslationModel,
    provider_llm_for_translation,
    supported_translation_connections,
)
from puripuly_heart.config.voice_routing import (
    self_secondary_source_language_codes,
    uses_direct_voice,
)
from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    valid_chatbox_source_format,
)
from puripuly_heart.core.diagnostics import (
    deserialize_diagnostics,
    diagnostic_operation,
    exception_diagnostics,
    normalize_diagnostic,
    project_diagnostic_record,
    sanitize_diagnostic_fields,
    serialize_diagnostics,
)
from puripuly_heart.core.http_extensions import HttpExtensionRegistrySnapshot, LoadedHttpExtension
from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeBuildRequest
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.local_translation.devices import gemma_device_choices
from puripuly_heart.core.local_translation.provisioning import (
    GemmaProvisioningCancelled,
    GemmaProvisioningError,
)
from puripuly_heart.core.messages import (
    CONTENT_POLICY_METADATA_ONLY,
    DIAGNOSTIC_VISIBILITY_BASIC,
    TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_INTERRUPTED,
    ErrorDiagnostics,
    TransactionResult,
)
from puripuly_heart.core.storage.secrets import forget_observed_secrets
from puripuly_heart.core.voice_input import VoiceInputRuntime
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.decision import (
    MAX_TRANSCRIPT,
    DecisionResult,
    DecisionStatus,
    valid_transcript,
)
from puripuly_heart.core.voice_input.decision_owner import DecisionOwner

if TYPE_CHECKING:
    from puripuly_heart.app.services.preset_readiness import PresetReadiness
    from puripuly_heart.app.services.ui_application import UiApplicationBoundary
    from puripuly_heart.core.peer_capture import PeerCaptureSessionConfig


_PRESET_UNREADABLE = UnavailableReason(
    Message("presets.error.invalid_snapshot_resave"), "invalid_snapshot_resave"
)
TERMINAL = frozenset(
    {
        "applied",
        "noop",
        "partial",
        "degraded",
        "rejected",
        "persistence_failed",
        "failed",
        "action_required",
        "cancelled",
        "interrupted",
    }
)
COMMANDS = {
    "app.stop": "Request ordered host shutdown",
    "capture.set": "Set self or peer capture explicitly",
    "voice_input.set": "Start or stop SteamVR gesture input for this instance",
    "translation.set": "Set translation explicitly",
    "translation.probe": "Probe the attached translation backend without publishing output",
    "recognition.probe": "Probe Self or Peer recognition with bundled speech without capture or output",
    "text.submit": "Submit manual text through the self pipeline",
    "audio.test": "Start or stop the microphone and loopback audio test",
    "audio.diagnose": "Diagnose actual microphone routes using bounded local capture and VAD",
    "audio.target.set": "Set peer loopback target",
    "audio.retry": "Retry lost peer process target",
    "settings.apply": "Apply focused typed settings changes",
    "presets.save": "Save or replace a preset with the current or an edited configuration",
    "presets.rename": "Rename a stable preset slot",
    "presets.apply": "Preflight and apply a saved configuration",
    "provider.apply": "Apply self and peer STT changes together",
    "models.install": "Install or repair selected CPU/GPU ASR assets",
    "models.prepare": "Inspect CPU or GPU model readiness and integrity",
    "models.cancel": "Cancel an active CPU/GPU model installation or one model download",
    "models.download": "Download or repair an ASR model, translation model, or reading dictionary",
    "models.import": "Import one Gemma model from a folder with the pinned files",
    "models.delete": "Delete one installed local model",
    "gemma.prepare": "Prepare managed local Gemma model assets",
    "gemma.cancel": "Cancel managed local Gemma preparation",
    "models.retry": "Retry GPU activation after installation",
    "gpu.discover": "Discover available GPU devices",
    "secrets.set": "Store provider credential (value never returned)",
    "secrets.delete": "Delete provider credential",
    "secrets.verify": "Verify provider credential separately from storage",
    "auth.login": "Authorize a QQ, Discord, OpenRouter, or ChatGPT account with explicit browser consent",
    "auth.logout": "Remove locally stored account authorization (ChatGPT also requests remote revocation)",
    "overlay.set": "Set overlay enabled state",
    "overlay.lock": "Lock/unlock desktop caption positioning",
    "overlay.size": "Select desktop overlay size",
    "overlay.position.reset": "Reset desktop overlay position",
    "photo.test_coordinates": "Calibrate automatic coordinates on the custom photo server using synthetic text",
    "overlay.calibrate": "Begin, change, apply or cancel overlay calibration",
    "osc.discovery.retry": "Refresh or recover automatic OSC discovery without changing settings",
    "accounts.managed.refresh": "Re-read the managed credential's allowance without a translation request",
}
QUERIES = {
    "app.status",
    "settings.current",
    "settings.choices",
    "presets.inspect",
    "capture.channels",
    "voice_input.status",
    "voice_input.interpret",
    "audio.devices",
    "audio.processes",
    "audio.target",
    "providers.status",
    "gpu.status",
    "models.status",
    "secrets.presence",
    "accounts.status",
    "auth.status",
    "overlay.status",
    "osc.status",
    "photo.status",
    "consent.peer_translation",
    "diagnostics.history",
    "diagnostics.health",
}
logger = logging.getLogger(__name__)

_EVENT_TOPICS = (
    "operation",
    "voice_input",
    "settings",
    "auth",
    "capture",
    "transcript",
    "translation",
    "session_state_changed",
    "error",
    "logs",
    "gap",
)
MODEL_BACKENDS = ("cpu", "gpu")
COMMAND_ARGUMENTS = {
    "app.stop": {},
    "capture.set": {
        "channel": ["self", "peer"],
        "enabled": "boolean",
        "accept_terms": "optional boolean (true only for peer enabled; defaults false)",
    },
    "voice_input.set": {
        "enabled": "boolean",
        "hand": "optional left or right (default: saved hand)",
    },
    "translation.set": {"enabled": "boolean"},
    "translation.probe": {"channel": ["self", "peer"]},
    "recognition.probe": {"channel": ["self", "peer"]},
    "text.submit": {"text": "non-empty string (protected content)"},
    "audio.test": {"enabled": "boolean"},
    "audio.diagnose": {},
    "audio.target.set": {"value": "available audio.target option value"},
    "audio.retry": {},
    "settings.apply": {
        "changes": "object of settings_fields to typed values (or direct typed fields)"
    },
    "presets.save": {
        "slot": "integer slot 1..3",
        "configuration": "optional complete preset configuration; default is the current one",
        "slot_revision": "optional nonnegative revision from presets.inspect",
    },
    "presets.rename": {
        "slot": "integer slot 1..3",
        "alias": "short unique alias",
        "slot_revision": "optional nonnegative revision from presets.inspect",
    },
    "presets.apply": {
        "selector": "integer slot 1..3 or exact normalized alias",
        "slot_revision": "optional nonnegative revision from presets.inspect",
    },
    "provider.apply": {
        "channel": ["self", "peer", "both"],
        "provider": "settings.choices stt_providers",
        "self": "optional settings.choices stt_providers",
        "peer": "optional settings.choices stt_providers",
    },
    "models.install": {
        "backend": "cpu or gpu (default gpu)",
        "model_ids": "optional list of backend-compatible models.status IDs; empty means backend default",
    },
    "models.prepare": {
        "backend": "cpu or gpu (default cpu)",
        "verify_checksums": "optional boolean (default false)",
    },
    "models.retry": {"backend": "gpu (optional; default gpu)"},
    "gpu.discover": {},
    "secrets.set": {
        "name": "declared secrets.presence key",
        "value": "non-empty secret (stdin/hidden input only)",
    },
    "secrets.delete": {"name": "declared secrets.presence key"},
    "secrets.verify": {"name": "secret key", "value": "non-empty secret (stdin/hidden input only)"},
    "overlay.set": {"enabled": "boolean"},
    "overlay.lock": {"locked": "boolean"},
    "overlay.size": {"preset": "settings.choices overlay size"},
    "auth.login": {
        "provider": ["qq", "discord", "openrouter", "chatgpt"],
        "qq_identity": "required non-empty string for QQ",
        "credential": "required non-empty secret for QQ (stdin/hidden input only)",
        "open_browser": "optional boolean, default false (OAuth only)",
        "key_only": "optional boolean, default false; keep the translation connection (OpenRouter only)",
    },
    "auth.logout": {"provider": ["qq", "discord", "openrouter", "chatgpt"]},
    "models.cancel": {
        "backend": "cpu or gpu (optional; default gpu)",
        "model_id": "optional models.status assets ID; cancels that model's download instead",
    },
    "models.download": {
        "model_id": "models.status assets ID",
        "source": "auto (default); ASR and translation models also accept huggingface, modelscope or hf-mirror",
    },
    "models.import": {
        "model_id": "importable models.status assets ID",
        "directory": "folder that contains the model's required_files",
    },
    "models.delete": {"model_id": "models.status assets ID"},
    "gemma.prepare": {},
    "gemma.cancel": {},
    "overlay.position.reset": {},
    "photo.test_coordinates": {},
    "osc.discovery.retry": {},
    "accounts.managed.refresh": {},
    "overlay.calibrate": {
        "action": ["begin", "change", "apply", "cancel"],
        "field": "required for change: anchor, offset_x, offset_y, distance, text_scale, background_alpha",
        "value": "required for change; type/range depends on field",
    },
}

IMMEDIATE = {
    "locale": lambda v: LocaleSettingsIntent(v),
    "clipboard.enabled": lambda v: ClipboardSettingsIntent(v),
    **{f"readings.{key}": lambda v, k=key: ReadingSettingsIntent(k, v) for key in READING_SETTINGS},
    "photo.enabled": lambda v: PhotoEnabledSettingsIntent(v),
    "photo.route": lambda v: PhotoRouteSettingsIntent(v),
    "photo.base_url": lambda v: PhotoServerSettingsIntent(base_url=v),
    "photo.model": lambda v: PhotoServerSettingsIntent(model=v),
    "photo.extra_body_json": lambda v: PhotoServerSettingsIntent(extra_body_json=v),
    "photo.coordinates": lambda v: PhotoServerSettingsIntent(coordinates=v),
    "photo.delete_translated": lambda v: PhotoDeleteTranslatedSettingsIntent(v),
    "chatbox.source.enabled": lambda v: ChatboxSourceSettingsIntent(v),
    "chatbox.activation_notice.enabled": lambda v: ActivationNoticeSettingsIntent(v),
    "vrc_mic_intercept.enabled": lambda v: VrcMicInterceptSettingsIntent(v),
    "overlay.target": lambda v: OverlayTargetSettingsIntent(v),
    "overlay.translation.enabled": lambda v: OverlayTranslationSettingsIntent(v),
    "overlay.peer_original.enabled": lambda v: OverlayPeerOriginalSettingsIntent(v),
    "overlay.vr_compatibility_mode": lambda v: OverlayVrCompatibilitySettingsIntent(v),
    "overlay.background_alpha": lambda v: DesktopOverlayBackgroundAlphaIntent(v),
    "overlay.swap_caption_languages": lambda v: DesktopOverlaySwapCaptionLanguagesIntent(v),
    "overlay.desktop_size": lambda v: DesktopOverlaySizeIntent(v),
    "self_vad.speech_threshold": lambda v: SelfVadSettingsIntent(v),
    "peer_vad.speech_threshold": lambda v: PeerVadSpeechThresholdIntent(v),
    "peer_vad.hangover_ms": lambda v: PeerVadHangoverIntent(v),
    "peer_vad.pre_roll_ms": lambda v: PeerVadPreRollIntent(v),
    "peer_expected_languages": lambda v: PeerExpectedLanguagesIntent(tuple(v)),
}
PROVIDER_EDITS = {
    "stt.gpu_device_id": SttGpuDeviceEdit,
    "translation.gpu_device_id": LlmGpuDeviceEdit,
    "translation.qwen.region": QwenRegionEdit,
    "translation.qwen.beijing.api_host": QwenBeijingApiHostEdit,
    "translation.qwen.singapore.api_host": QwenSingaporeApiHostEdit,
    "translation.http_extension_id": TranslationHttpExtensionEdit,
    "translation.self_voice_route": SelfVoiceRouteEdit,
    "translation.peer_voice_route": PeerVoiceRouteEdit,
    "local_llm.base_url": LocalLlmBaseUrlEdit,
    "local_llm.model": LocalLlmModelEdit,
    "local_llm.extra_body_json": LocalLlmExtraBodyEdit,
    "stt.custom.endpoint": CustomSttEndpointEdit,
    "stt.custom.model": CustomSttModelEdit,
    "stt.custom.extra_json": CustomSttExtraEdit,
    "stt.custom.realtime_profile": CustomSttRealtimeProfileEdit,
    "stt.elevenlabs_scribe.enable_speaker_diarization": ScribeSpeakerDiarizationEdit,
    "stt.soniox.enable_speaker_diarization": SonioxSpeakerDiarizationEdit,
    "prompts.system_prompt_override": SystemPromptEdit,
}
SETTINGS_FIELDS = (
    frozenset(IMMEDIATE)
    | frozenset(PROVIDER_EDITS)
    | frozenset(
        {
            "stt.provider",
            "peer_stt.provider",
            "stt.cloud_free_tier_providers",
            "audio.input_host_api",
            "audio.input_device",
            "audio.output_device",
            "translation.model",
            "translation.connection",
            "translation.connection_history",
            "translation.previous_llm_model",
            "prompts.value",
            "osc.connection",
            "chatbox.source.format",
            "custom_vocabulary",
            "languages",
            "telemetry.enabled",
        }
    )
)
BOOLEAN_FIELDS = frozenset(
    {
        "clipboard.enabled",
        *(f"readings.{key}" for key in READING_SETTINGS),
        "photo.enabled",
        "photo.delete_translated",
        "chatbox.source.enabled",
        "chatbox.activation_notice.enabled",
        "vrc_mic_intercept.enabled",
        "overlay.translation.enabled",
        "overlay.peer_original.enabled",
        "overlay.vr_compatibility_mode",
        "overlay.swap_caption_languages",
        "stt.elevenlabs_scribe.enable_speaker_diarization",
        "stt.soniox.enable_speaker_diarization",
        "telemetry.enabled",
    }
)
NUMBER_FIELDS = frozenset(
    {
        "overlay.background_alpha",
        "self_vad.speech_threshold",
        "peer_vad.speech_threshold",
    }
)
INTEGER_FIELDS = frozenset({"peer_vad.hangover_ms", "peer_vad.pre_roll_ms"})
OBJECT_FIELDS = frozenset(
    {
        "languages",
        "osc.connection",
        "custom_vocabulary",
        "translation.connection_history",
    }
)
LIST_FIELDS = frozenset({"peer_expected_languages", "stt.cloud_free_tier_providers"})
OPTIONAL_STRING_FIELDS = frozenset({"translation.previous_llm_model"})

FREE_FORM_SETTINGS_FIELDS = frozenset(
    {
        "prompts.value",
        "local_llm.base_url",
        "local_llm.model",
        "local_llm.extra_body_json",
        "photo.base_url",
        "photo.model",
        "photo.extra_body_json",
        "stt.custom.endpoint",
        "stt.custom.model",
        "stt.custom.extra_json",
    }
)


def _extension_ids(application: UiApplicationBoundary) -> tuple[str, ...]:
    registry = application.http_extension_registry()
    if registry is None:
        return ()
    return tuple(sorted(loaded.definition.id for loaded in registry.snapshot.extensions))


_VERIFIABLE_SECRET_PROVIDERS = {
    "openrouter_api_key": "openrouter",
    "openai_api_key": "openai",
    "deepseek_api_key": "deepseek",
    "deepgram_api_key": "deepgram",
    "gemini_api_key": "gemini",
    "elevenlabs_scribe_api_key": "elevenlabs_scribe",
    "soniox_api_key": "soniox",
    "alibaba_api_key_beijing": "alibaba_beijing",
    "alibaba_api_key_singapore": "alibaba_singapore",
}


def secret_keys(application: UiApplicationBoundary) -> tuple[str, ...]:
    from puripuly_heart.app.ports.settings_secrets import SettingsSecretKey
    from puripuly_heart.core.http_extensions import http_extension_secret_key

    keys = [item.value for item in SettingsSecretKey]
    registry = application.http_extension_registry()
    if registry is not None:
        for loaded in registry.snapshot.extensions:
            keys.extend(
                http_extension_secret_key(loaded.definition.id, secret.id)
                for secret in loaded.definition.secrets
            )
    return tuple(keys)


def effective_secret_presence(
    keys: tuple[str, ...], snapshot: SettingsSecretValuesSnapshot
) -> dict[str, bool]:
    from puripuly_heart.config.alibaba_connection import alibaba_credential_sources

    env_vars = {
        "openrouter_api_key": "OPENROUTER_API_KEY",
        "openai_api_key": "OPENAI_API_KEY",
        "deepseek_api_key": "DEEPSEEK_API_KEY",
        "deepgram_api_key": "DEEPGRAM_API_KEY",
        "gemini_api_key": "GEMINI_API_KEY",
        "elevenlabs_scribe_api_key": "ELEVENLABS_API_KEY",
        "soniox_api_key": "SONIOX_API_KEY",
    }
    presence = {}
    for key in keys:
        value = snapshot.get(key)
        if key in {"alibaba_api_key_beijing", "alibaba_api_key_singapore"}:
            region = "beijing" if key.endswith("_beijing") else "singapore"
            _, legacy_keys, sources = alibaba_credential_sources(region)
            value = value or next(
                (snapshot.get(name) for name in legacy_keys if snapshot.get(name)), None
            )
            value = value or next((os.getenv(name) for name in sources if os.getenv(name)), None)
        elif key in env_vars:
            value = value or os.getenv(env_vars[key])
        presence[key] = bool(value.strip()) if type(value) is str else False
    return presence


def photo_availability(photo: PhotoIntent | None, status: PhotoStatusSnapshot) -> dict:
    if photo is None:
        return {"availability": "unknown"}
    connected = status.route
    remaining = status.remaining
    allowance = status.allowance
    if not photo.enabled:
        availability = "off"
    elif connected is None:
        availability = "not_connected"
    elif connected != "managed" and not (
        connected == "gemini"
        and status.helium_remaining == 0
        and photo.gemini_fallback == "managed"
    ):
        availability = "ready"
    elif remaining is None:
        availability = "allowance_unknown"
    else:
        availability = "allowance_exhausted" if remaining == 0 else "ready"
    result = {"enabled": photo.enabled, "route": photo.route, "availability": availability}
    if connected == "custom":
        result["coordinates"] = status.coordinates
    if photo.route == "gemini":
        result["helium_remaining"] = status.helium_remaining
        result["gemini_fallback"] = photo.gemini_fallback
    if connected in ("managed", "gemini") and remaining is not None:
        result["remaining"] = remaining
        result["allowance"] = allowance
    return result


def _accounts_status(application: object, retain: Callable[..., dict]) -> dict:
    chatgpt = {"available": False, "signed_in": None, "in_progress": None, "sign_in_required": None}
    account = getattr(application, "chatgpt_account_snapshot", None)
    if callable(account):
        try:
            snapshot = account()
            required = getattr(application, "chatgpt_sign_in_required", None)
            chatgpt.update(
                available=True,
                signed_in=snapshot.signed_in if type(snapshot.signed_in) is bool else None,
                in_progress=snapshot.in_progress if type(snapshot.in_progress) is bool else None,
                sign_in_required=(
                    required(snapshot=snapshot)
                    if callable(required) and type(snapshot.signed_in) is bool
                    else None
                ),
            )
            if isinstance(getattr(snapshot, "diagnostics", None), ErrorDiagnostics):
                chatgpt["diagnostics"] = retain(
                    snapshot.diagnostics, disposition="degraded", severity="warning"
                )
                chatgpt["diagnostic_id"] = chatgpt["diagnostics"]["diagnostic_id"]
            if type(chatgpt["sign_in_required"]) is not bool:
                chatgpt["sign_in_required"] = None
        except Exception as exc:
            chatgpt["available"] = None
            chatgpt["diagnostics"] = retain(
                exception_diagnostics(
                    exc,
                    component="application_control",
                    operation="accounts.status",
                    code="application_operation_failed",
                ),
                disposition="unknown",
            )
    managed = {}
    accessor = getattr(application, "managed_account_snapshot", None)
    if callable(accessor):
        try:
            source = accessor()
            source = source if isinstance(source, Mapping) else {}
            managed = {
                key: source[key] if type(source.get(key)) is bool else None
                for key in ("available", "selected", "credential_present", "in_progress")
            }
            provider = source.get("provider")
            managed["provider"] = provider if provider in ("qq", "discord") else None
            trial = source.get("trial")
            managed["trial"] = trial if trial in MANAGED_TRIAL_STATES else "unknown"
            budget = source.get("budget")
            budget = budget if isinstance(budget, Mapping) else {}
            availability = budget.get("availability")
            availability = (
                availability if availability in ("cached", "unknown", "stale") else "unknown"
            )
            remaining = budget.get("remaining_percent")
            if type(remaining) is not int or not 0 <= remaining <= 100:
                remaining = None
                if availability == "cached":
                    availability = "unknown"
            managed["budget"] = {
                "unit": "percent",
                "availability": availability,
                "remaining_percent": remaining if availability == "cached" else None,
                "freshness": "unknown",
            }
            diagnostics = source.get("diagnostics")
            if isinstance(diagnostics, ErrorDiagnostics):
                managed["diagnostics"] = retain(
                    diagnostics, disposition="degraded", severity="warning"
                )
            elif isinstance(diagnostics, Mapping):
                managed["diagnostics"] = project_diagnostic_record(diagnostics)
            secondary = tuple(
                item
                for item in source.get("secondary_diagnostics", ())
                if isinstance(item, ErrorDiagnostics)
            )
            if secondary:
                managed["secondary_diagnostics"] = [
                    retain(item, disposition="degraded", severity="warning")
                    for item in secondary[:4]
                ]
                managed["secondary_omitted_count"] = source.get("secondary_omitted_count", 0) + max(
                    0, len(secondary) - 4
                )
                managed["secondary_truncated"] = managed["secondary_omitted_count"] > 0
        except Exception as exc:
            managed = {
                "availability": "unknown",
                "diagnostics": retain(
                    exception_diagnostics(
                        exc,
                        component="application_control",
                        operation="accounts.status",
                        code="application_operation_failed",
                    ),
                    disposition="unknown",
                ),
            }
    return {"chatgpt": chatgpt, "managed": managed}


def _known_secret(application: UiApplicationBoundary, name: str) -> str:
    if name not in secret_keys(application):
        raise InvalidArgumentsError("unknown or undeclared secret")
    return name


_DIAGNOSTIC_COLLECTION_DISPOSITIONS = {
    "secondary_diagnostics": "degraded",
    "recovered_diagnostics": "recovered",
    "recovery_diagnostics": "recovered",
}


def _json(
    value: object,
    *,
    diagnostic_projector: Callable[[ErrorDiagnostics, str], dict] | None = None,
    diagnostic_disposition: str = "unknown",
) -> object:
    from dataclasses import fields, is_dataclass
    from enum import Enum

    if isinstance(value, ErrorDiagnostics):
        if diagnostic_projector is not None:
            return diagnostic_projector(value, diagnostic_disposition)
        return serialize_diagnostics(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {
            item.name: _json(
                getattr(value, item.name),
                diagnostic_projector=diagnostic_projector,
                diagnostic_disposition=_DIAGNOSTIC_COLLECTION_DISPOSITIONS.get(
                    item.name, diagnostic_disposition
                ),
            )
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(k): _json(
                v,
                diagnostic_projector=diagnostic_projector,
                diagnostic_disposition=_DIAGNOSTIC_COLLECTION_DISPOSITIONS.get(
                    str(k), diagnostic_disposition
                ),
            )
            for k, v in value.items()
        }
    if isinstance(value, (tuple, list, set, frozenset)):
        return [
            _json(
                v,
                diagnostic_projector=diagnostic_projector,
                diagnostic_disposition=diagnostic_disposition,
            )
            for v in value
        ]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    return str(value)


def _private_settings_presence(snapshot: dict | None) -> dict[str, bool]:
    if snapshot is None:
        return {}
    intent = snapshot["intent"]
    result = {}
    for name, descriptor in SETTINGS_PRESENTATION.items():
        if not descriptor.local_only:
            continue
        if name == "custom_vocabulary":
            result[name] = any(bool(terms) for terms in intent["stt"]["custom_terms"].values())
            continue
        path = (
            "prompts.system_prompt_override"
            if name == "prompts.value"
            else descriptor.canonical_path
        )
        if path is None:
            continue
        value = intent
        for part in path.split("."):
            value = value[part]
        result[name] = bool(value)
    return result


def _redact(value: object, *, provider_options: bool = False) -> object:
    if isinstance(value, dict):
        markers = ("prompt", "vocabulary")
        if not provider_options:
            markers += ("secret", "api_key", "token", "password", "credential", "referral")
        projected = {}
        for key, item in value.items():
            lowered = key.lower()
            options = lowered in {"extra", "extra_body"}
            private = (
                lowered == "custom_terms"
                or any(marker in lowered for marker in markers)
                or (options and contains_private_provider_options(item))
            )
            projected[key] = (
                "<redacted>"
                if private
                else _redact(item, provider_options=provider_options or options)
            )
        return projected
    if isinstance(value, list):
        return [_redact(item, provider_options=provider_options) for item in value]
    if isinstance(value, str) and contains_private_transport_value(value):
        return "<redacted>"
    return value


@dataclass(frozen=True, slots=True)
class _RuntimeToggleIntent:
    resource: str
    enabled: bool
    sequence: int


@dataclass(slots=True)
class _StartingRuntimeToggle:
    resource: str
    task: asyncio.Task
    stops: list[asyncio.Event] = field(default_factory=list)
    stop_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cancel_requested: bool = False


@dataclass(slots=True)
class _Operation:
    receipt: dict
    request_signature: str = ""
    task: asyncio.Task | None = None
    backend: str | None = None
    install_started: bool = False
    interrupt_requested: bool = False
    audio_test_revision: int | None = None
    runtime_toggle: _RuntimeToggleIntent | None = None
    work: Callable[[], Awaitable[object]] | None = None
    is_current: Callable[[], bool] | None = None
    message: Message | None = None


class InvalidArgumentsError(ValueError):
    """Only deliberate validation of caller input uses this exception."""


class UnknownOperationError(ValueError):
    pass


@dataclass(slots=True)
class ApplicationControlOwner:
    application: UiApplicationBoundary
    settings: object
    pipeline: object
    results: object
    events: ControlEvents
    provisioning: Callable[[], object | None]
    gpu: Callable[[], object | None]
    peer: Callable[[], object | None]
    calibration: Callable[[], object | None]
    gemma: Callable[[], object | None]
    sync_ui: Callable[[], None]
    locale_choices: tuple[str, ...]
    localize: Callable[[str], str]
    gemma_selection: Callable[[AppSettingsVNext], ManagedGemmaTranslationSelection]
    instance_id: str | None = None
    recognition_probe_request: (
        Callable[[AppSettingsVNext, str], ProviderRuntimeBuildRequest] | None
    ) = None
    osc_discovery_retry: Callable[[], Awaitable[dict[str, object]]] | None = None
    preset_readiness: PresetReadiness | None = None
    voice_input: VoiceInputRuntime = field(default_factory=VoiceInputRuntime)
    decisions: DecisionOwner | None = None
    translation_control_state: Callable[[], tuple[bool, bool, bool]] | None = None
    voice_peer_config: Callable[[AppSettingsVNext], PeerCaptureSessionConfig] | None = None
    voice_execution: VoiceCommandExecution = field(init=False)
    preset_presentation: PresetPresentationOwner = field(init=False)
    committed_observer: Callable[[AppSettingsVNext], None] | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _resource_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _stop_requested: asyncio.Event = field(default_factory=asyncio.Event)
    _operations: OrderedDict[str, _Operation] = field(default_factory=OrderedDict)
    _requests: OrderedDict[str, str] = field(default_factory=OrderedDict)
    _revision: int = 0
    _fingerprint: str | None = None
    _open: bool = True
    _lock_owner: asyncio.Task | None = None
    _auth_challenge: dict | None = None
    _runtime_toggle_sequence: int = 0
    _runtime_toggle_stops: dict[str, int] = field(default_factory=dict)
    _operation_runtime_toggles: dict[asyncio.Task, _RuntimeToggleIntent] = field(
        default_factory=dict
    )
    _starting_runtime_toggle: _StartingRuntimeToggle | None = None
    _runtime_toggle_changed: asyncio.Event = field(default_factory=asyncio.Event)
    _preempting_runtime_stops: set[asyncio.Task] = field(default_factory=set)
    _voice_preferences_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _voice_preferences_task: asyncio.Task | None = None
    _voice_preferences_pending: bool = False
    _voice_transcript: tuple[VoiceInputIdentity, str] | None = None

    def __post_init__(self) -> None:
        self.voice_execution = VoiceCommandExecution(self)
        self.preset_presentation = PresetPresentationOwner(
            lambda: self._inspect_presets(include_configuration=True)
        )

    def operation_receipt(self, operation_id: str | None) -> dict | None:
        operation = self._operations.get(operation_id) if operation_id else None
        return deepcopy(operation.receipt) if operation is not None else None

    def hear_voice_command(self, identity: VoiceInputIdentity, text: str) -> None:
        self._voice_transcript = (identity, text)

    def voice_transcript(self, session: str, epoch: int, turn: int) -> str | None:
        heard = self._voice_transcript
        if heard is None or heard[0] != VoiceInputIdentity(session, epoch, turn):
            return None
        return heard[1]

    def latest_voice_receipt(self) -> dict | None:
        last = self.voice_execution.last
        return self.operation_receipt(last.get("operation_id")) if last else None

    async def start_preferences(self) -> None:
        try:
            await self.seed_presets()
        except Exception as exc:
            logger.warning("Preset seed skipped: %s", type(exc).__name__)
        self.preset_presentation.invalidate()
        await self._apply_voice_input_preferences()

    def _voice_input_matches_preferences(self) -> bool:
        preferences = self.settings.require_committed().intent.voice_input
        status = self.voice_input.status()
        return status["enabled"] == preferences.enabled and (
            not preferences.enabled or status["hand"] == preferences.hand
        )

    def sync_voice_input_preferences(self) -> None:
        task = self._voice_preferences_task
        if task is not None and not task.done():
            self._voice_preferences_pending = True
            return
        if not self._open or self._voice_input_matches_preferences():
            return
        self._voice_preferences_task = asyncio.get_running_loop().create_task(
            self._sync_voice_input_preferences(), name="voice-input-preferences"
        )

    async def _sync_voice_input_preferences(self) -> None:
        while True:
            self._voice_preferences_pending = False
            await self._apply_voice_input_preferences()
            if not self._voice_preferences_pending:
                return

    async def _apply_voice_input_preferences(self) -> None:
        if not self._open:
            return
        async with self._voice_preferences_lock:
            if self._voice_input_matches_preferences():
                return
            preferences = self.settings.require_committed().intent.voice_input
            try:
                await self.voice_input.configure(enabled=preferences.enabled, hand=preferences.hand)
            except Exception as exc:
                logger.warning("Voice input preference apply failed: %s", type(exc).__name__)

    @asynccontextmanager
    async def voice_mutation_lock(self):
        async with self._resource_lock, self._lock:
            self._lock_owner = asyncio.current_task()
            try:
                yield
            finally:
                self._lock_owner = None

    def new_voice_receipt(
        self, identity: VoiceInputIdentity, rows: list[dict], omissions: list[str]
    ) -> dict:
        receipt = self._new_receipt(uuid4().hex)
        receipt.update(
            session=identity.session,
            epoch=identity.epoch,
            turn=identity.turn,
            status="pending",
            goals=rows,
            omissions=omissions,
        )
        if not self._admit_operation():
            receipt.update(
                operation_id=None,
                status="rejected",
                terminal=True,
                reason="operation_capacity_reached",
            )
            return receipt
        self._operations[receipt["operation_id"]] = _Operation(receipt)
        self._requests[receipt["request_id"]] = receipt["operation_id"]
        return receipt

    def _new_receipt(self, request_id: str) -> dict:
        return {
            "instance_id": self.instance_id,
            "operation_id": uuid4().hex,
            "request_id": request_id,
            "status": "accepted",
            "terminal": False,
            "revision": self._current_revision(),
        }

    def _start_operation(self, receipt: dict, command: str, work: Coroutine) -> asyncio.Task:
        operation_id = receipt["operation_id"]
        task = asyncio.create_task(work, name=f"control:{command}:{operation_id}")
        self._operations[operation_id].task = task
        return task

    async def dispatch_voice_toggle(self, name: str, enabled: bool, operation_id: str) -> dict:
        if name in {"talk", "listen"}:
            command = "capture.set"
            args = {"channel": "self" if name == "talk" else "peer", "enabled": enabled}
        else:
            command = "translation.set" if name == "translation" else "overlay.set"
            args = {"enabled": enabled}
        return await self._dispatch(command, args, operation_id=operation_id, scoped_voice=True)

    def _lock_owned_by_current_task(self) -> bool:
        task = asyncio.current_task()
        return self._lock_owner is task or task in self._preempting_runtime_stops

    async def run_ordered_ui_mutation[T](self, apply: Callable[[], Awaitable[T]]) -> T:
        if self._lock_owned_by_current_task():
            return await apply()
        self.voice_execution.competing_mutation()
        async with self._resource_lock, self._lock:
            return await apply()

    def admit_runtime_toggle(self, resource: str, enabled: bool) -> _RuntimeToggleIntent:
        self.voice_execution.competing_mutation()
        self._runtime_toggle_sequence += 1
        return _RuntimeToggleIntent(resource, enabled, self._runtime_toggle_sequence)

    def runtime_toggle_intent(self, resource: str, enabled: bool) -> _RuntimeToggleIntent:
        intent = self._operation_runtime_toggles.get(asyncio.current_task())
        if intent is not None and intent.resource == resource and intent.enabled == enabled:
            return intent
        return self.admit_runtime_toggle(resource, enabled)

    def starting_toggles(self) -> frozenset[str]:
        starting = {
            operation.runtime_toggle.resource
            for operation in self._operations.values()
            if operation.runtime_toggle is not None
            and operation.runtime_toggle.enabled
            and not operation.receipt["terminal"]
            and self.runtime_toggle_is_current(operation.runtime_toggle)
        }
        current = self._starting_runtime_toggle
        if current is not None and not current.cancel_requested:
            starting.add(current.resource)
        return frozenset(starting)

    def runtime_toggle_is_current(self, intent: _RuntimeToggleIntent) -> bool:
        return not intent.enabled or intent.sequence > self._runtime_toggle_stops.get(
            intent.resource, 0
        )

    def _notify_runtime_toggle_changed(self) -> None:
        self._runtime_toggle_changed.set()
        self._runtime_toggle_changed = asyncio.Event()

    @asynccontextmanager
    async def runtime_toggle_lock(self, intent: _RuntimeToggleIntent):
        if self._lock_owned_by_current_task():
            yield
            return
        task = asyncio.current_task()
        acquired_resource = False
        acquired_mutation = False
        preempted = None
        stop_finished = None
        acquired_stop = False

        async def acquire() -> None:
            nonlocal acquired_resource, acquired_mutation
            try:
                if intent.enabled or intent.resource == "translation":
                    await self._resource_lock.acquire()
                    acquired_resource = True
                await self._lock.acquire()
                acquired_mutation = True
            except BaseException:
                if acquired_resource:
                    self._resource_lock.release()
                    acquired_resource = False
                raise

        acquisition = asyncio.create_task(
            acquire(), name=f"control:{intent.resource}:toggle-acquire"
        )
        changed = None
        try:
            while not acquisition.done():
                starting = self._starting_runtime_toggle
                if (
                    not intent.enabled
                    and starting is not None
                    and starting.resource == intent.resource
                ):
                    preempted = starting
                    stop_finished = asyncio.Event()
                    starting.stops.append(stop_finished)
                    self._preempting_runtime_stops.add(task)
                    acquisition.cancel()
                    await asyncio.gather(acquisition, return_exceptions=True)
                    break
                changed = asyncio.create_task(
                    self._runtime_toggle_changed.wait(),
                    name=f"control:{intent.resource}:toggle-changed",
                )
                await asyncio.wait((acquisition, changed), return_when=asyncio.FIRST_COMPLETED)
                changed.cancel()
                await asyncio.gather(changed, return_exceptions=True)
                changed = None
            if preempted is None:
                await acquisition
                self._lock_owner = task
            else:
                await preempted.stop_lock.acquire()
                acquired_stop = True
            yield
        finally:
            if changed is not None:
                changed.cancel()
                await asyncio.gather(changed, return_exceptions=True)
            if not acquisition.done():
                acquisition.cancel()
                await asyncio.gather(acquisition, return_exceptions=True)
            if stop_finished is not None:
                stop_finished.set()
                preempted.stops.remove(stop_finished)
                self._preempting_runtime_stops.discard(task)
                if acquired_stop:
                    preempted.stop_lock.release()
                if preempted.cancel_requested and not preempted.stops:
                    preempted.task.cancel()
            if self._lock_owner is task:
                self._lock_owner = None
            if acquired_mutation:
                self._lock.release()
            if acquired_resource:
                self._resource_lock.release()

    async def run_runtime_toggle(
        self, intent: _RuntimeToggleIntent, apply: Callable[[], Awaitable[object]]
    ) -> object:
        async with self.runtime_toggle_lock(intent):
            if not self.runtime_toggle_is_current(intent):
                return False
            if not intent.enabled:
                self._runtime_toggle_stops[intent.resource] = max(
                    intent.sequence, self._runtime_toggle_stops.get(intent.resource, 0)
                )
                starting = self._starting_runtime_toggle
                if starting is not None and starting.resource == intent.resource:
                    starting.cancel_requested = True
                return await apply()
            starting = self._starting_runtime_toggle
            if starting is not None and starting.task is asyncio.current_task():
                return await apply()
            starting = _StartingRuntimeToggle(intent.resource, asyncio.current_task())
            self._starting_runtime_toggle = starting
            self._notify_runtime_toggle_changed()
            try:
                return await apply()
            finally:
                try:
                    while starting.stops:
                        await asyncio.gather(*(stop.wait() for stop in starting.stops))
                finally:
                    self._starting_runtime_toggle = None
                    self._notify_runtime_toggle_changed()

    def bind_instance(self, instance_id: str) -> None:
        if not instance_id or (self.instance_id is not None and self.instance_id != instance_id):
            raise InvalidArgumentsError("instance identity cannot change within a host")
        self.instance_id = instance_id
        self.events.instance_id = instance_id
        runtime_logging = getattr(self.application, "_runtime_logging", None)
        if runtime_logging is not None:
            runtime_logging.bind_instance(instance_id)
        self.settings.observe_commits(self.committed_observer or self._publish_committed)

    async def wait_for_stop_request(self) -> None:
        await self._stop_requested.wait()

    def freeze_ingress(self) -> None:
        if not self._open:
            return
        self._open = False
        self.preset_presentation.close()
        self.voice_execution.retire("host_stopping")
        if self.decisions is not None:
            self.decisions.freeze()
        for operation_id, operation in self._operations.items():
            if "goals" in operation.receipt:
                continue
            if operation.task is not None and not operation.task.done():
                operation.interrupt_requested = True
                if operation.receipt["status"] == "accepted":
                    operation.receipt.update(status="interrupted", terminal=True)
                    self.events.publish(
                        {
                            "topic": "operation",
                            "operation_id": operation_id,
                            "status": "interrupted",
                            "terminal": True,
                            "revision": self._revision,
                        }
                    )
                operation.task.cancel()

    async def drain_operations(self) -> None:
        tasks = tuple(
            operation.task for operation in self._operations.values() if operation.task is not None
        )
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.voice_execution.drain()
        if not self._open and self.decisions is not None:
            await self.decisions.close()

    def _publish_committed(self, canonical: object) -> None:
        fingerprint = hashlib.sha256(
            json.dumps(canonical_snapshot_values(canonical), sort_keys=True, default=str).encode()
        ).hexdigest()
        if fingerprint == self._fingerprint:
            return
        initial = self._fingerprint is None
        self._fingerprint = fingerprint
        self._revision += 1
        self.preset_presentation.invalidate()
        if not initial:
            self.voice_execution.competing_mutation()
            self.events.publish({"topic": "settings", "revision": self._revision})

    def notify_secret_change(self) -> None:
        self._revision += 1
        self.events.publish({"topic": "settings", "revision": self._revision})

    def _current_revision(self) -> int:
        return self._revision

    async def apply_mutation(
        self,
        mutator: Callable[[object], object],
        is_current: Callable[[], bool] = lambda: True,
    ) -> tuple[object, object, object]:
        """OSC focused edit: obtain canonical under the shared mutation lock."""
        import copy

        self.voice_execution.competing_mutation()

        async with self._resource_lock:
            async with self._lock:
                previous = self.application.compatibility_settings()
                if previous is None:
                    raise RuntimeError("settings not loaded")
                if not is_current():
                    return False, previous, previous
                updated = mutator(copy.deepcopy(previous))
                result = await self.application._settings.apply_settings(updated)
                return result, previous, updated

    def capabilities(self) -> dict:
        return {
            "version": 1,
            "instance_id": self.instance_id,
            "commands": {
                key: {
                    "description": value,
                    "arguments": COMMAND_ARGUMENTS[key],
                    "cancellable": key
                    in {
                        "models.install",
                        "gemma.prepare",
                        "translation.probe",
                        "recognition.probe",
                        "audio.diagnose",
                    },
                }
                for key, value in COMMANDS.items()
            },
            "queries": sorted(QUERIES),
            "query_arguments": {
                "voice_input.interpret": {
                    "transcript": f"private finalized transcript, 1..{MAX_TRANSCRIPT} characters"
                },
                "presets.inspect": {
                    "include_configuration": "optional boolean; include local configuration",
                },
                "diagnostics.history": {
                    "operation_id": "optional operation identity",
                    "diagnostic_id": "optional failure identity",
                    "instance_id": "optional originating host identity",
                    "after": "optional nonnegative diagnostic sequence",
                    "limit": "integer 1..100, default 50",
                },
                "diagnostics.health": {},
                "photo.status": {
                    "refresh": "optional boolean; true re-reads today's managed photo allowance"
                },
            },
            "settings_fields": sorted(SETTINGS_FIELDS),
            "secret_keys": list(secret_keys(self.application)),
            "topics": list(_EVENT_TOPICS),
        }

    def _snapshot_json(self, value: object) -> object:
        return _json(
            value,
            diagnostic_projector=lambda diagnostic, disposition: self._retain_diagnostic(
                diagnostic, disposition=disposition
            ),
        )

    def capture_channels(self, *, details: bool = True) -> dict:
        canonical = self.settings.canonical
        runtime = getattr(self.pipeline, "local_asr_runtime", None)
        snapshot = runtime.snapshot if runtime is not None else None
        runtime_channels = (
            {item.channel: item for item in snapshot.channels} if snapshot is not None else {}
        )
        components = getattr(self.pipeline, "current", None)
        peer_capture = components.peer_capture if components is not None else None
        captures = {"self": getattr(self.pipeline, "self_capture", None), "peer": peer_capture}
        channels = {}
        for channel, capture in captures.items():
            state = capture.snapshot if capture is not None else None
            provider = runtime_channels.get(channel)
            direct = uses_direct_voice(canonical, channel)
            selected = (
                (
                    canonical.intent.stt.provider
                    if channel == "self"
                    else canonical.intent.peer_stt.provider
                )
                if canonical is not None
                else None
            )
            voice = getattr(self.pipeline, "direct_voice", None) if direct else None
            runtime_provider = provider.provider_id if provider is not None else None
            if direct and state is not None and state.effective_active:
                runtime_provider = state.provider_id
            channels[channel] = {
                "selected_provider": GEMINI_LIVE_TRANSLATE_VOICE_ROUTE if direct else selected,
                "runtime_provider": runtime_provider,
                "capture_attached_provider": (
                    state.provider_id if state is not None and state.has_source else None
                ),
                "desired_active": state.desired_active if state is not None else False,
                "effective_active": state.effective_active if state is not None else False,
                "pending_handoff": provider.pending_handoff if provider is not None else False,
                "failure_reason": _json(state.failure_reason) if state is not None else None,
                "provider_status": _json(state.provider_status) if state is not None else None,
                "capture": self._snapshot_json(state) if details and state is not None else None,
                "provider": (
                    self._snapshot_json(provider) if details and provider is not None else None
                ),
            }
            if direct:
                credential = voice.credential_status() if voice is not None else "unknown"
                channels[channel]["credential_status"] = credential
                channels[channel]["credential_available"] = (
                    None if credential == "unknown" else credential == "available"
                )
                channels[channel]["voice_channel_active"] = voice is not None and voice.active(
                    channel
                )
                channels[channel]["voice_target_failures"] = (
                    _json(voice.target_failures(channel)) if voice is not None else []
                )
        return channels

    async def _settings_choice_catalog(self, base: dict, canonical: object | None) -> dict:
        from puripuly_heart.app.ports.osc_control import OSC_CONNECTION_MODES
        from puripuly_heart.app.services.application_audio_devices import (
            enumerate_audio_devices,
        )
        from puripuly_heart.config.audio_host_api import (
            WINDOWS_WASAPI_COMPATIBILITY_HOST_API,
            WINDOWS_WASAPI_HOST_API,
            normalize_input_host_api,
        )
        from puripuly_heart.config.desktop_overlay_values import (
            DESKTOP_FLET_SIZE_PRESET_ORDER,
        )
        from puripuly_heart.config.overlay_calibration import (
            OVERLAY_CALIBRATION_ANCHORS,
        )
        from puripuly_heart.config.provider_values import (
            CLOUD_FREE_TIER_STT_PROVIDERS,
            GEMINI_TRANSCRIBE_STT_MODEL,
            MAX_CUSTOM_VOCAB_TERMS,
            DeepSeekLLMModel,
            LLMProviderName,
            LocalLLMBackend,
            OpenRouterCredentialSource,
            OpenRouterLLMModel,
            OpenRouterSelectionAlias,
            QwenLLMModel,
        )
        from puripuly_heart.config.resolved import OVERLAY_TARGETS
        from puripuly_heart.config.runtime_resolution import (
            DEEPGRAM_STT_MODEL_NOVA_3,
            ELEVENLABS_SCRIBE_STT_MODEL,
            QWEN_AUDIO_STT_MODEL,
            SONIOX_STT_MODEL_RT_V6,
        )
        from puripuly_heart.core.language import get_all_language_options

        settings = getattr(canonical, "intent", None)
        language_codes = [code for code, _name in get_all_language_options()]
        primary_source = getattr(getattr(settings, "languages", None), "source_language", "")
        audio = await asyncio.to_thread(enumerate_audio_devices, canonical)
        host_api_values = ["", *audio["host_apis"]]
        if WINDOWS_WASAPI_HOST_API in audio["host_apis"]:
            host_api_values.append(WINDOWS_WASAPI_COMPATIBILITY_HOST_API)
        selected_host_api = getattr(getattr(settings, "audio", None), "input_host_api", "")
        if selected_host_api and selected_host_api not in host_api_values:
            host_api_values.append(selected_host_api)
        input_hosts = [
            {
                "value": value,
                "available": value == ""
                or value in audio["host_apis"]
                or (
                    value == WINDOWS_WASAPI_COMPATIBILITY_HOST_API
                    and WINDOWS_WASAPI_HOST_API in audio["host_apis"]
                ),
            }
            for value in host_api_values
        ]
        selected_input_device = getattr(getattr(settings, "audio", None), "input_device", "")
        selected_profile = normalize_input_host_api(selected_host_api)
        input_devices = [
            {
                "value": item["name"],
                "host_api": item["host_api"],
                "available": (
                    not selected_profile.actual_host_api
                    or item["host_api"] == selected_profile.actual_host_api
                ),
            }
            for item in audio["microphones"]
        ]
        if selected_input_device and not any(
            item["value"] == selected_input_device for item in input_devices
        ):
            input_devices.append(
                {
                    "value": selected_input_device,
                    "host_api": selected_host_api,
                    "available": False,
                }
            )
        selected_output_device = getattr(
            getattr(settings, "desktop_audio", None), "output_device", ""
        )
        output_devices = [
            {"value": "", "available": True},
            *({"value": name, "available": True} for name in audio["loopback_outputs"]),
        ]
        if selected_output_device and not any(
            item["value"] == selected_output_device for item in output_devices
        ):
            output_devices.append(
                {
                    "value": selected_output_device,
                    "available": False,
                }
            )
        target_options = await asyncio.to_thread(self.application.list_loopback_capture_options)
        capture_targets = [
            {
                "value": str(getattr(option, "value", "")),
                "available": not bool(getattr(option, "disabled", False)),
            }
            for option in target_options
        ]
        selected_capture_target = self.application.current_loopback_capture_option_value()
        if selected_capture_target and not any(
            item["value"] == selected_capture_target for item in capture_targets
        ):
            capture_targets.append(
                {
                    "value": str(selected_capture_target),
                    "available": False,
                }
            )
        gpu_owner = self.gpu()
        gpu_snapshot = getattr(gpu_owner, "snapshot", None)
        gpu_devices = [
            {
                "value": str(device.device_id),
                "display_name": device.description.strip() or device.name,
                "available": True,
            }
            for device in getattr(gpu_snapshot, "devices", ())
        ]

        def device_choices(section, devices, native_ids=()):
            choices = [{"value": "auto", "available": True}, *devices]
            selected = getattr(section, "gpu_device_id", "auto")
            if not any(item["value"] == selected for item in choices):
                physical = selected.removeprefix("vulkan:")
                available = physical in native_ids or any(
                    item["value"] == physical for item in devices
                )
                choices.append({"value": selected, "available": available})
            return choices

        adapters = await asyncio.to_thread(gemma_device_choices)
        translation_devices = [
            {"value": device.device_id, "display_name": device.display_name, "available": True}
            for device in adapters
        ]
        provisioning_owner = self.provisioning()
        model_snapshot = getattr(provisioning_owner, "snapshot", None)
        local_models = [
            {
                "id": model.model_id,
                "backend": model.backend,
                "status": model.status,
                "available": model.available,
            }
            for model in getattr(model_snapshot, "models", ())
        ]
        registry = self.application.http_extension_registry()
        extension_ids = _extension_ids(self.application)
        extension_errors = len(registry.snapshot.errors) if registry is not None else 0
        finite_choices = {
            "locale": list(self.locale_choices),
            "languages": {
                "codes": language_codes,
                "secondary_source_codes": [
                    code for code in language_codes if code != primary_source
                ],
                "secondary_source_unset": "",
                "secondary_target_unset": "",
                "peer_source_modes": ["manual", "auto"],
            },
            "peer_expected_languages": language_codes,
            "stt.provider": [item.value for item in STTProviderName],
            "peer_stt.provider": [item.value for item in STTProviderName],
            "stt.cloud_free_tier_providers": [item.value for item in CLOUD_FREE_TIER_STT_PROVIDERS],
            "stt.custom.realtime_profile": list(CUSTOM_STT_REALTIME_PROFILES),
            "translation.model": [item.value for item in TranslationModel],
            "translation.self_voice_route": list(VOICE_TRANSLATION_ROUTES),
            "translation.peer_voice_route": list(VOICE_TRANSLATION_ROUTES),
            "translation.connection": {
                model.value: [
                    connection.value for connection in supported_translation_connections(model)
                ]
                for model in TranslationModel
            },
            "translation.previous_llm_model": [item.value for item in TranslationModel],
            "translation.connection_history": {
                model.value: [
                    connection.value for connection in supported_translation_connections(model)
                ]
                for model in TranslationModel
            },
            "translation.qwen.region": [item.value for item in QwenRegion],
            "translation.http_extension_id": ["", *extension_ids],
            "stt.gpu_device_id": device_choices(getattr(settings, "stt", None), gpu_devices),
            "translation.gpu_device_id": device_choices(
                getattr(settings, "translation", None),
                translation_devices,
                (d.native_id for d in adapters),
            ),
            "audio.input_host_api": input_hosts,
            "audio.input_device": input_devices,
            "audio.output_device": output_devices,
            "overlay.target": list(OVERLAY_TARGETS),
            "photo.route": list(PHOTO_ROUTES),
            "photo.coordinates": list(PHOTO_COORDINATES),
            "overlay.desktop_size": list(DESKTOP_FLET_SIZE_PRESET_ORDER),
            "osc.connection.mode": list(OSC_CONNECTION_MODES),
        }
        field_types = {
            name: (
                "boolean"
                if name in BOOLEAN_FIELDS
                else (
                    "number"
                    if name in NUMBER_FIELDS
                    else (
                        "integer"
                        if name in INTEGER_FIELDS
                        else (
                            "object"
                            if name in OBJECT_FIELDS
                            else (
                                "array<string>"
                                if name in LIST_FIELDS
                                else (
                                    "optional-string"
                                    if name in OPTIONAL_STRING_FIELDS
                                    else "string"
                                )
                            )
                        )
                    )
                )
            )
            for name in sorted(SETTINGS_FIELDS)
        }
        field_schemas = {
            name: {
                "type": field_types[name],
                "free_form": name in FREE_FORM_SETTINGS_FIELDS,
                **({"choices": f"/choices/{name}"} if name in finite_choices else {}),
                **({"nullable": True} if name in OPTIONAL_STRING_FIELDS else {}),
            }
            for name in sorted(SETTINGS_FIELDS)
        }
        field_schemas.update(
            {
                "peer_expected_languages": {
                    "type": "array<string>",
                    "items": "/choices/peer_expected_languages",
                    "empty_allowed": True,
                },
                "stt.cloud_free_tier_providers": {
                    "type": "array<string>",
                    "items": "/choices/stt.cloud_free_tier_providers",
                    "min_items": 1,
                    "unique": True,
                },
                "languages": {
                    "type": "object",
                    "required": [],
                    "properties": {
                        "source": {"type": "string", "choices": "/choices/languages/codes"},
                        "secondary_source": {
                            "type": "string",
                            "choices": "/choices/languages/codes",
                            "empty_allowed": True,
                        },
                        "target": {"type": "string", "choices": "/choices/languages/codes"},
                        "secondary_target": {
                            "type": "string",
                            "choices": "/choices/languages/codes",
                            "empty_allowed": True,
                        },
                        "peer_source": {
                            "type": "string",
                            "choices": "/choices/languages/codes",
                            "empty_allowed": True,
                        },
                        "peer_target": {
                            "type": "string",
                            "choices": "/choices/languages/codes",
                            "empty_allowed": True,
                        },
                        "peer_source_mode": {
                            "type": "string",
                            "choices": "/choices/languages/peer_source_modes",
                        },
                    },
                },
                "custom_vocabulary": {
                    "type": "object",
                    "required": ["source_language", "terms"],
                    "properties": {
                        "source_language": {
                            "type": "string",
                            "choices": "/choices/languages/codes",
                        },
                        "terms": {
                            "type": "array<string>",
                            "free_form": True,
                            "max_items": MAX_CUSTOM_VOCAB_TERMS,
                        },
                    },
                },
                "translation.connection_history": {
                    "type": "object",
                    "key_choices": "/choices/translation.model",
                    "value_choices_by_key": "/choices/translation.connection",
                },
                "osc.connection": {
                    "type": "object",
                    "required": ["mode", "receive_port"],
                    "properties": {
                        "mode": {"type": "string", "choices": "/choices/osc.connection.mode"},
                        "send_port": {"type": "integer", "minimum": 1, "maximum": 65535},
                        "receive_port": {"type": "integer", "minimum": 1, "maximum": 65535},
                    },
                },
                "overlay.background_alpha": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
                "self_vad.speech_threshold": {
                    "type": "number",
                    "minimum": 0.1,
                    "maximum": 1,
                },
                "peer_vad.speech_threshold": {
                    "type": "number",
                    "minimum": 0.1,
                    "maximum": 1,
                },
                "peer_vad.hangover_ms": {
                    "type": "integer",
                    "minimum": 0,
                },
                "peer_vad.pre_roll_ms": {
                    "type": "integer",
                    "minimum": 0,
                },
                "overlay.calibration": {
                    "type": "object",
                    "required": [
                        "anchor",
                        "offset_x",
                        "offset_y",
                        "distance",
                        "text_scale",
                        "background_alpha",
                    ],
                    "properties": {
                        "anchor": {
                            "type": "string",
                            "choices": "/overlay/calibration_fields/anchor",
                        },
                        "offset_x": {"type": "number"},
                        "offset_y": {"type": "number"},
                        "distance": {"type": "number", "exclusiveMinimum": 0},
                        "text_scale": {"type": "number", "exclusiveMinimum": 0},
                        "background_alpha": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                    },
                },
            }
        )
        return {
            **base,
            "fields": sorted(SETTINGS_FIELDS),
            "field_types": field_types,
            "field_schemas": field_schemas,
            "command_choices": {
                "capture.set.channel": ["self", "peer"],
                "provider.apply.channel": ["self", "peer", "both"],
                "models.backend": list(MODEL_BACKENDS),
                "auth.provider": COMMAND_ARGUMENTS["auth.login"]["provider"],
                "overlay.calibration.action": COMMAND_ARGUMENTS["overlay.calibrate"]["action"],
                "overlay.calibration.fields": {
                    "anchor": list(OVERLAY_CALIBRATION_ANCHORS),
                    "numeric": [
                        "offset_x",
                        "offset_y",
                        "distance",
                        "text_scale",
                        "background_alpha",
                    ],
                },
                "secrets.names": secret_keys(self.application),
                "audio.target.options": _json(capture_targets),
                "models.install.ids": local_models,
            },
            "free_form_fields": sorted(FREE_FORM_SETTINGS_FIELDS),
            "choices": finite_choices,
            "providers": {
                "stt": [item.value for item in STTProviderName],
                "llm": [item.value for item in LLMProviderName],
                "translation_models": finite_choices["translation.connection"],
                "qwen_llm_models": [item.value for item in QwenLLMModel],
                "openrouter_models": [item.value for item in OpenRouterLLMModel],
                "openrouter_selection_aliases": [item.value for item in OpenRouterSelectionAlias],
                "openrouter_credential_sources": [
                    item.value for item in OpenRouterCredentialSource
                ],
                "deepseek_llm_models": [item.value for item in DeepSeekLLMModel],
                "local_llm_backends": [item.value for item in LocalLLMBackend],
            },
            "audio": {
                **audio,
                "input_host_apis": input_hosts,
                "input_devices": input_devices,
                "output_devices": output_devices,
                "capture_targets": capture_targets,
                "selected_capture_target": selected_capture_target,
            },
            "gpu": {
                "backends": list(MODEL_BACKENDS),
                "devices": finite_choices["stt.gpu_device_id"],
                "discovery": {
                    "attempted": getattr(gpu_snapshot, "discovery_attempted", False),
                    "failed": getattr(gpu_snapshot, "discovery_failed", False),
                    "state": getattr(gpu_snapshot, "ui_state", None),
                },
            },
            "models": {
                "local_asr": local_models,
                "local_asr_owner_available": provisioning_owner is not None,
                "stt": {
                    "deepgram": [DEEPGRAM_STT_MODEL_NOVA_3],
                    "gemini_transcribe": [GEMINI_TRANSCRIBE_STT_MODEL],
                    "elevenlabs_scribe": [ELEVENLABS_SCRIBE_STT_MODEL],
                    "qwen_audio": [QWEN_AUDIO_STT_MODEL],
                    "soniox": [SONIOX_STT_MODEL_RT_V6],
                },
            },
            "extensions": {
                "translation_http_ids": list(extension_ids),
                "load_error_count": extension_errors,
            },
            "overlay": {
                "targets": list(OVERLAY_TARGETS),
                "desktop_sizes": list(DESKTOP_FLET_SIZE_PRESET_ORDER),
                "calibration_fields": {
                    "anchor": list(OVERLAY_CALIBRATION_ANCHORS),
                    "offset_x": {"type": "number"},
                    "offset_y": {"type": "number"},
                    "distance": {"type": "number", "exclusiveMinimum": 0},
                    "text_scale": {"type": "number", "exclusiveMinimum": 0},
                    "background_alpha": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                },
            },
            "osc_modes": list(OSC_CONNECTION_MODES),
            "hardware_status": {
                "audio_errors": audio["errors"],
                "gpu_discovery_attempted": getattr(gpu_snapshot, "discovery_attempted", False),
                "gpu_discovery_failed": getattr(gpu_snapshot, "discovery_failed", False),
                "extension_load_error_count": extension_errors,
            },
        }

    def _gpu_runtime_snapshot(self) -> dict | None:
        runtime = self.pipeline.local_asr_runtime
        if runtime is None:
            return None
        snapshot = runtime.snapshot.gpu
        data = _json(snapshot)
        cleanup = snapshot.startup_cleanup
        if not isinstance(cleanup, Mapping):
            data["startup_cleanup"] = {
                "availability": "unavailable",
                "pending_startups": None,
                "close_complete": None,
                "cleanup_failures": [],
                "pending_temporary_directories": None,
                "temporary_cleanup_diagnostic_id": None,
            }
            return data
        pending = cleanup.get("pending_startups")
        complete = cleanup.get("close_complete")
        failures = cleanup.get("cleanup_failures", [])
        rejected = 0
        safe_failures = []
        if isinstance(failures, (list, tuple)):
            for failure in failures[:4]:
                if isinstance(failure, Mapping):
                    fields, removed = sanitize_diagnostic_fields(failure)
                    safe_failures.append(fields)
                    rejected += removed
                else:
                    rejected += 1
        else:
            rejected += 1
        temporary, removed = sanitize_diagnostic_fields(
            {
                "pending_temporary_directories": cleanup.get("pending_temporary_directories"),
                "temporary_cleanup_diagnostic_id": cleanup.get("temporary_cleanup_diagnostic_id"),
            }
        )
        rejected += removed
        data["startup_cleanup"] = {
            "availability": "observed",
            "pending_startups": pending if type(pending) is int and 0 <= pending < 2**31 else None,
            "close_complete": complete if type(complete) is bool else None,
            "cleanup_failures": safe_failures,
            **temporary,
            "detail_rejected": rejected,
            "truncated": isinstance(failures, (list, tuple)) and len(failures) > 4,
        }
        return data

    def _output_diagnostic_health(self) -> dict:
        owner = self.pipeline.output_runtime
        if owner is None:
            return {"availability": "unavailable"}
        source = owner.diagnostic_delivery_health
        result = {
            "availability": "observed",
            "owner_history": source["owner_history"],
            "owner_history_capacity": source["owner_history_capacity"],
            "owner_history_evictions": source["owner_history_evictions"],
            "observer": source["observer"],
            "observer_failure_count": source["observer_failure_count"],
            "observer_failure_diagnostic_id": source["observer_failure_diagnostic_id"],
            "last_observer_failure_type": source["last_observer_failure_type"],
        }
        if result["last_observer_failure_type"] is not None:
            fields, rejected = sanitize_diagnostic_fields(
                {"exception_class": result["last_observer_failure_type"]}
            )
            result["last_observer_failure_type"] = fields.get("exception_class", "unclassified")
            result["detail_rejected"] = rejected
        return result

    async def interpret_voice(self, transcript: str) -> DecisionResult:
        if self.decisions is None:
            return DecisionResult(DecisionStatus.UNAVAILABLE, reason="classifier_not_attached")
        return await self.decisions.interpret(transcript)

    async def query(self, name: str, arguments: dict) -> dict:
        if name not in QUERIES:
            raise InvalidArgumentsError("unknown application query")
        if not isinstance(arguments, dict):
            raise InvalidArgumentsError("query arguments must be an object")
        if name == "voice_input.interpret":
            if arguments.keys() != {"transcript"} or not valid_transcript(
                arguments.get("transcript")
            ):
                raise InvalidArgumentsError("expected one short finalized transcript")
            revision = self._current_revision()
            result = await self.interpret_voice(arguments["transcript"])
            return {"instance_id": self.instance_id, "revision": revision, **_json(result)}
        if name in {"diagnostics.history", "diagnostics.health"}:
            runtime_logging = getattr(self.application, "_runtime_logging", None)
            if runtime_logging is None:
                return {"instance_id": self.instance_id, "availability": "unavailable"}
            if name == "diagnostics.history":
                return runtime_logging.diagnostic_history(arguments)
            if arguments:
                raise InvalidArgumentsError("diagnostic health does not accept arguments")
            return {
                **runtime_logging.diagnostic_health(),
                "events": self.events.delivery_health(),
                "output": self._output_diagnostic_health(),
            }
        if name == "presets.inspect":
            if (
                arguments.keys() - {"include_configuration"}
                or type(arguments.get("include_configuration", False)) is not bool
            ):
                raise InvalidArgumentsError("preset inspection accepts only include_configuration")
            return await self._inspect_presets(
                include_configuration=arguments.get("include_configuration", False)
            )
        if name == "photo.status":
            if arguments.keys() - {"refresh"} or type(arguments.get("refresh", False)) is not bool:
                raise InvalidArgumentsError("photo status accepts only a boolean refresh")
        elif arguments:
            raise InvalidArgumentsError("query does not accept arguments")
        revision = self._current_revision()
        canonical = self.settings.committed_settings
        base = {"instance_id": self.instance_id, "revision": revision}
        if name == "settings.current":
            snapshot = canonical_snapshot_values(canonical) if canonical is not None else None
            if snapshot is not None:
                snapshot["intent"].pop("presets", None)
            return {
                **base,
                "private_presence": _private_settings_presence(snapshot),
                "settings": _redact(snapshot),
            }
        if name == "settings.choices":
            return await self._settings_choice_catalog(base, canonical)
        if name == "voice_input.status":
            return {
                **base,
                **self.voice_input.status(),
                "last_execution": self.voice_execution.last,
            }
        if name in {"capture.channels", "providers.status"}:
            return {**base, "channels": self.capture_channels()}
        if name == "app.status":
            text_runtime = getattr(self.pipeline, "llm_runtime", None)
            return {
                **base,
                "host_pid": os.getpid(),
                "channels": self.capture_channels(),
                "audio_test": self.application.audio_test_snapshot(),
                "translation_enabled": self.application.state().translation_enabled,
                "translation_runtime_ready": self.application.state().translation_runtime_ready,
                "text_translation_runtime_ready": (
                    text_runtime.provider is not None if text_runtime is not None else None
                ),
                "overlay_target": self.application.state().overlay_target,
                "stopping": self._stop_requested.is_set(),
                "scene_observation": self.application.scene_observation(),
            }
        if name in {"audio.target", "audio.processes"}:
            options = await asyncio.to_thread(
                self.application.list_loopback_process_options
                if name == "audio.processes"
                else self.application.list_loopback_capture_options
            )
            return {
                **base,
                "options": _json(options),
                "selected": _json(self.application.current_loopback_capture_option_value()),
                "effective": _json(self.application.loopback_capture_summary()),
            }
        if name == "audio.devices":
            from puripuly_heart.app.services.application_audio_devices import (
                enumerate_audio_devices,
            )

            return {**base, **await asyncio.to_thread(enumerate_audio_devices, canonical)}
        if name == "gpu.status":
            owner = self.gpu()
            return {
                **base,
                "state": _json(owner.snapshot) if owner is not None else None,
                "runtime": self._gpu_runtime_snapshot(),
            }
        if name == "models.status":
            owner = self.provisioning()
            gemma = self.gemma()
            assets = await self.application.refresh_model_assets()
            return {
                **base,
                "state": (
                    self._snapshot_json(getattr(owner, "snapshot", None))
                    if owner is not None
                    else None
                ),
                "gemma": self._snapshot_json(gemma.snapshot) if gemma is not None else None,
                "assets": [self._snapshot_json(entry.to_dict()) for entry in assets],
            }
        if name == "overlay.status":
            output = self.application.output_status()
            return {
                **base,
                "target": self.application.state().overlay_target,
                "locked": self.application.state().desktop_overlay_captions_locked,
                "settings": _json(self.application.settings_overlay_snapshot()),
                "output": _json(output["overlay"]),
            }
        if name == "osc.status":
            output = self.application.output_status()
            return {
                **base,
                "ports": self.application.effective_osc_ports(),
                "output": _json(output["osc"]),
            }
        if name == "photo.status":
            status = await self.application.photo_status(refresh=arguments.get("refresh", False))
            return {
                **base,
                **photo_availability(
                    canonical.intent.photo if canonical is not None else None, status
                ),
            }
        if name == "accounts.status":
            return {**base, **_accounts_status(self.application, self._retain_diagnostic)}
        if name == "auth.status":
            forget_observed_secrets()
            return {
                **base,
                "action": self.application.dashboard_managed_auth_action(),
                "prompt_kind": self.application.dashboard_managed_auth_prompt_kind(),
                "failure_kind": self.application.managed_auth_last_failure_kind(),
                "consent_accepted": self.application.state().peer_translation_eula_accepted,
                "challenge": (
                    dict(self._auth_challenge) if self._auth_challenge is not None else None
                ),
                "chatgpt": _chatgpt_status(self.application, self._retain_diagnostic),
            }
        if name == "consent.peer_translation":
            return {
                **base,
                "accepted": self.application.state().peer_translation_eula_accepted,
                "terms": self.localize("peer_translation_eula.body"),
            }
        if name == "secrets.presence":
            keys = secret_keys(self.application)
            result = self.application.settings_secrets().load_values((*keys, "alibaba_api_key"))
            if result.snapshot is None or result.diagnostics is not None:
                diagnostic = (
                    self._retain_diagnostic(result.diagnostics, disposition="failed")
                    if result.diagnostics is not None
                    else None
                )
                return {
                    **base,
                    "status": "failed",
                    "error": {
                        "code": diagnostic["code"] if diagnostic else "secret_store_unavailable"
                    },
                    "diagnostics": diagnostic,
                }
            return {
                **base,
                "status": "applied",
                "presence": {key: bool(result.snapshot.get(key)) for key in keys},
                "effective_presence": effective_secret_presence(keys, result.snapshot),
            }
        raise AssertionError(name)

    async def submit(
        self,
        command: str,
        arguments: dict,
        *,
        request_id: str,
        expected_revision: int | None = None,
        work: Callable[[], Awaitable[object]] | None = None,
        is_current: Callable[[], bool] | None = None,
    ) -> dict:
        if self.instance_id is None:
            raise RuntimeError("host must bind instance before accepting control")
        if not self._open:
            raise RuntimeError("application ingress is closing")
        if (
            command not in COMMANDS
            or not isinstance(arguments, dict)
            or not request_id
            or len(request_id) > 128
        ):
            raise InvalidArgumentsError("invalid application command or request identity")
        signature = hashlib.sha256(
            json.dumps(
                [command, arguments, expected_revision], sort_keys=True, ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()
        previous = self._requests.get(request_id)
        if previous is not None:
            prior = self._operations[previous]
            if prior.request_signature != signature:
                raise InvalidArgumentsError("request identity reused with different mutation")
            return dict(prior.receipt)
        if not self._admit_operation():
            raise RuntimeError("application operation capacity reached")
        receipt = self._new_receipt(request_id)
        operation_id = receipt["operation_id"]
        if command in {
            "settings.apply",
            "provider.apply",
            "presets.save",
            "presets.rename",
            "presets.apply",
            "overlay.set",
            "secrets.set",
            "secrets.delete",
            "audio.target.set",
            "audio.test",
            "audio.diagnose",
            "voice_input.set",
            "auth.login",
            "auth.logout",
            "app.stop",
        }:
            self.voice_execution.competing_mutation()
        if command == "translation.probe":
            receipt.update(
                TRANSLATION_PROBE_METADATA,
                channel=(
                    arguments.get("channel", "self")
                    if arguments.get("channel", "self") in ("self", "peer")
                    else None
                ),
            )
        if command == "recognition.probe":
            receipt.update(
                RECOGNITION_PROBE_METADATA,
                channel=(
                    arguments.get("channel")
                    if arguments.get("channel") in ("self", "peer")
                    else None
                ),
            )
        runtime_toggle = None
        if command in {"translation.set", "capture.set"}:
            try:
                _validate_command_args(command, arguments, locale_choices=self.locale_choices)
            except InvalidArgumentsError:
                pass
            else:
                runtime_toggle = self.admit_runtime_toggle(
                    "translation" if command == "translation.set" else arguments["channel"],
                    arguments["enabled"],
                )
        self._operations[operation_id] = _Operation(
            receipt,
            backend=arguments.get("backend", "gpu") if command == "models.install" else None,
            request_signature=signature,
            runtime_toggle=runtime_toggle,
            work=work,
            is_current=is_current,
            audio_test_revision=(
                self.application.audio_test_start_revision()
                if command == "audio.diagnose"
                or (command == "audio.test" and arguments.get("enabled") is True)
                else None
            ),
        )
        self._requests[request_id] = operation_id
        self._start_operation(
            receipt, command, self._execute(command, arguments, expected_revision, operation_id)
        )
        return dict(receipt)

    def _admit_operation(self) -> bool:
        return len(self._operations) < 256 or self._evict_terminal()

    def _evict_terminal(self) -> bool:
        for key, operation in self._operations.items():
            if operation.receipt["terminal"] and (operation.task is None or operation.task.done()):
                self._operations.pop(key)
                self._requests.pop(operation.receipt["request_id"], None)
                return True
        return False

    def _trim(self) -> None:
        while len(self._operations) > 256 and self._evict_terminal():
            pass

    async def _execute(
        self, command: str, arguments: dict, expected_revision: int | None, operation_id: str
    ) -> None:
        operation = self._operations[operation_id]
        task = asyncio.current_task()
        if operation.runtime_toggle is not None:
            self._operation_runtime_toggles[task] = operation.runtime_toggle
        try:
            with diagnostic_operation(
                self.instance_id, operation_id, operation.receipt["request_id"]
            ):
                await self._execute_owned(command, arguments, expected_revision, operation_id)
        finally:
            self._operation_runtime_toggles.pop(task, None)

    @staticmethod
    def _text_admission_data(admission) -> dict:
        from puripuly_heart.core.orchestrator.self_translation_channel import (
            TextSubmissionAdmission,
        )

        if admission is None:
            return {
                "status": "rejected",
                "error": {"code": "text_admission_unavailable"},
                "admission": "unavailable",
                "turn_id": None,
                "child_turn_ids": [],
                "output_delivery": "unobserved",
            }
        if not isinstance(admission, TextSubmissionAdmission):
            raise TypeError("text admission requires an owned typed result")
        if admission.status not in {"admitted", "rejected"} or not isinstance(
            admission.turn_id, UUID
        ):
            raise TypeError("text admission identity is invalid")
        if not all(isinstance(turn_id, UUID) for turn_id in admission.child_turn_ids):
            raise TypeError("text admission child identity is invalid")
        result = {
            "status": "applied" if admission.status == "admitted" else "rejected",
            "admission": admission.status,
            "turn_id": str(admission.turn_id),
            "child_turn_ids": [str(turn_id) for turn_id in admission.child_turn_ids],
            "output_delivery": "unobserved",
        }
        if admission.status != "admitted":
            result["error"] = {"code": "text_not_admitted"}
        return result

    def _retain_diagnostic(
        self,
        diagnostics: ErrorDiagnostics,
        *,
        disposition: str,
        stage: str | None = None,
        exception: BaseException | None = None,
        severity: str = "error",
    ) -> dict:
        diagnostic = normalize_diagnostic(
            diagnostics,
            instance_id=self.instance_id,
            severity=severity,
            disposition=disposition,
            stage=stage,
            exception=exception,
            file_evidence="unavailable",
        )
        runtime_logging = getattr(self.application, "_runtime_logging", None)
        if runtime_logging is not None:
            try:
                return runtime_logging.emit_failure(
                    diagnostics,
                    disposition=disposition,
                    stage=stage,
                    exception=exception,
                    severity=severity,
                )
            except Exception:
                pass
        return diagnostic

    def _retain_audio_diagnosis(self, result: dict, operation_id: str, request_id: str) -> None:
        diagnosis = result["diagnosis"]

        def retain_evidence(value: dict) -> None:
            def retain(source: Mapping, disposition: str) -> dict:
                diagnostic = deserialize_diagnostics(source)
                return self._retain_diagnostic(
                    replace(
                        diagnostic,
                        operation_id=diagnostic.operation_id or operation_id,
                        request_id=diagnostic.request_id or request_id,
                    ),
                    disposition=disposition,
                )

            if isinstance(value.get("diagnostics"), Mapping):
                value["diagnostics"] = retain(value["diagnostics"], "failed")
                value["diagnostic_id"] = value["diagnostics"]["diagnostic_id"]
            for key, disposition in (
                ("secondary_diagnostics", "degraded"),
                ("recovery_diagnostics", "recovered"),
            ):
                if isinstance(value.get(key), list):
                    value[key] = [
                        retain(item, disposition)
                        for item in value[key]
                        if isinstance(item, Mapping)
                    ]

        retain_evidence(diagnosis)
        summaries = []
        for candidate in diagnosis["candidates"]:
            retain_evidence(candidate)
            route_id = hashlib.sha256(
                json.dumps(
                    [
                        candidate["input_host_api"],
                        candidate["input_device"],
                        candidate["device_index"],
                    ],
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()[:16]
            fields = {
                "target_index": candidate["device_index"],
                "route_id": route_id,
                "candidate_current_route": candidate["current_route"],
                "opened": candidate["opened"],
                "frames_received": candidate["frames_received"],
                "frame_count": candidate["frame_count"],
                "vad_sample_count": candidate["vad_sample_count"],
                "silence_observed": candidate["silence_observed"],
                "speech_detected": candidate["speech_detected"],
                "level_ppm": int(candidate["peak_level"] * 1_000_000),
                "speech_probability_ppm": int(
                    (candidate["speech_probability_max"] or 0.0) * 1_000_000
                ),
                "speech_probability_min": candidate["speech_probability_min"],
                "speech_probability_max": candidate["speech_probability_max"],
                "speech_threshold": candidate["speech_threshold"],
                "elapsed_ms": candidate["elapsed_ms"],
                "audio_failure_code": candidate["failure_code"] or "none",
                "cleanup_complete": candidate["cleanup_complete"],
            }
            summaries.append(("audio_diagnose_candidate", fields))
        summaries.append(
            (
                "audio_diagnose_completed",
                {
                    "count": len(diagnosis["candidates"]),
                    "cleanup_complete": diagnosis["cleanup_complete"],
                    "audio_restore_self": diagnosis["restoration"]["self"],
                    "audio_restore_peer": diagnosis["restoration"]["peer"],
                    "audio_failure_code": diagnosis["failure_code"] or "none",
                    "outcome": ("cancelled" if diagnosis["state"] == "cancelled" else "completed"),
                },
            )
        )
        for code, fields in summaries:
            failed = fields["audio_failure_code"] != "none"
            diagnostic = ErrorDiagnostics(
                component="audio_diagnosis",
                operation="audio.diagnose",
                code=code,
                category="lifecycle",
                visibility="diagnostic_only",
                content_policy=CONTENT_POLICY_METADATA_ONLY,
                status_code=None,
                retry_after_ms=None,
                fields=fields,
            )
            self._retain_diagnostic(
                diagnostic,
                disposition=(
                    "cancelled"
                    if diagnosis["state"] == "cancelled"
                    else "failed" if failed else "recovered"
                ),
                stage="audio_diagnosis",
                severity="warning" if failed else "info",
            )
            runtime_logging = getattr(self.application, "_runtime_logging", None)
            if runtime_logging is not None:
                tokens = " ".join(
                    f"{key}={str(value).lower() if isinstance(value, bool) else value}"
                    for key, value in fields.items()
                    if key
                    not in {
                        "speech_probability_min",
                        "speech_probability_max",
                        "speech_threshold",
                    }
                )
                try:
                    runtime_logging.emit_diagnostic(f"[Capture] {code} {tokens}")
                except Exception:
                    pass

    def _notify_presentation(self, receipt: dict, primary: dict | None = None) -> None:
        try:
            self.sync_ui()
        except Exception as exc:
            diagnostics = ErrorDiagnostics(
                component="application_notification",
                operation="snapshot_notification",
                code="presentation_sync_failed",
                category="lifecycle",
                visibility=DIAGNOSTIC_VISIBILITY_BASIC,
                content_policy=CONTENT_POLICY_METADATA_ONLY,
                status_code=None,
                retry_after_ms=None,
                fields={"notification_delivered": False},
                cause_id=primary["diagnostic_id"] if primary is not None else None,
            )
            evidence = self._retain_diagnostic(
                diagnostics,
                disposition="degraded",
                severity="warning",
                stage="dashboard_notification",
                exception=exc,
            )
            secondary = receipt.setdefault("secondary_diagnostics", [])
            if len(secondary) < 4:
                secondary.append(evidence)
            else:
                receipt["secondary_truncated"] = True
                receipt["secondary_omitted_count"] = receipt.get("secondary_omitted_count", 0) + 1
            self.events.publish(
                {
                    "topic": "error",
                    "operation_id": evidence["operation_id"],
                    "code": evidence["code"],
                    "diagnostic_id": evidence["diagnostic_id"],
                }
            )

    def _transaction_receipt(self, transaction: TransactionResult, status: str) -> dict:
        def retain(diagnostic: ErrorDiagnostics, *, disposition: str) -> dict:
            record = self._retain_diagnostic(diagnostic, disposition=disposition)
            if diagnostic.cause_id is not None:
                cause_id = normalize_diagnostic(
                    diagnostic,
                    instance_id=self.instance_id,
                    severity="error",
                    disposition=disposition,
                )["cause_id"]
                if cause_id is not None:
                    return {**record, "cause_id": cause_id}
            return record

        data = {
            "status": transaction.status,
            "message": transaction.message.key if transaction.message is not None else None,
            "diagnostics": None,
        }
        if transaction.diagnostics is not None:
            data["diagnostics"] = retain(
                transaction.diagnostics,
                disposition="degraded" if status == "degraded" else "failed",
            )
        data["secondary_diagnostics"] = [
            retain(diagnostic, disposition="degraded")
            for diagnostic in transaction.secondary_diagnostics[:4]
        ]
        data["secondary_omitted_count"] = transaction.secondary_omitted_count + max(
            0, len(transaction.secondary_diagnostics) - 4
        )
        data["secondary_truncated"] = data["secondary_omitted_count"] > 0
        return data

    async def _execute_owned(
        self, command: str, arguments: dict, expected_revision: int | None, operation_id: str
    ) -> None:
        operation = self._operations[operation_id]
        captured = None
        completed = False
        acquired = False
        try:
            if operation.interrupt_requested:
                raise asyncio.CancelledError
            operation.receipt["status"] = "running"
            changes = (
                arguments.get("changes", arguments)
                if command == "settings.apply" and operation.work is None
                else None
            )
            safe_capture_off = command == "capture.set" and arguments.get("enabled") is False
            safe_locale = (
                command == "settings.apply"
                and isinstance(changes, dict)
                and len(changes) == 1
                and "locale" in changes
            )
            independent_stop = command in {
                "app.stop",
                "models.cancel",
                "gemma.cancel",
                "models.download",
                "models.import",
                "models.delete",
            } or (command == "audio.test" and arguments.get("enabled") is False)
            resource_lock = (
                None
                if independent_stop
                or operation.runtime_toggle is not None
                or safe_capture_off
                or safe_locale
                or command
                in {
                    "secrets.verify",
                    "translation.probe",
                    "recognition.probe",
                    "photo.test_coordinates",
                }
                else self._resource_lock
            )
            if resource_lock is not None:
                await resource_lock.acquire()
                acquired = True
            with self.results.capture(revision=self._current_revision) as captured:
                deferred = None
                mutation_lock = (
                    self.runtime_toggle_lock(operation.runtime_toggle)
                    if operation.runtime_toggle is not None
                    else asyncio.Lock() if independent_stop else self._lock
                )
                async with mutation_lock:
                    if not self._open and command != "app.stop":
                        raise asyncio.CancelledError
                    if not independent_stop and operation.runtime_toggle is None:
                        self._lock_owner = asyncio.current_task()
                    revision = self._current_revision()
                    if (expected_revision is not None and expected_revision != revision) or (
                        operation.is_current is not None and not operation.is_current()
                    ):
                        operation.receipt.update(
                            status="rejected",
                            error={"code": "revision_conflict", "current_revision": revision},
                        )
                    elif operation.runtime_toggle is not None and (
                        not self.runtime_toggle_is_current(operation.runtime_toggle)
                    ):
                        raise asyncio.CancelledError
                    elif command == "models.install":
                        _validate_command_args(
                            command, arguments, locale_choices=self.locale_choices
                        )
                        if self.provisioning() is None:
                            result = {
                                "status": "failed",
                                "error": {"code": "model_owner_unavailable"},
                            }
                        else:
                            deferred = (
                                "install",
                                self._start_model_install(arguments, operation_id),
                            )
                    elif command == "audio.diagnose":
                        _validate_command_args(
                            command, arguments, locale_choices=self.locale_choices
                        )
                        deferred = ("audio_diagnose", None)
                    elif command == "translation.probe":
                        _validate_command_args(
                            command, arguments, locale_choices=self.locale_choices
                        )
                        channel = arguments.get("channel", "self")
                        configuration = getattr(
                            self.pipeline, "translation_runtime_configuration", None
                        )
                        if configuration is not None:
                            languages = configuration.snapshot().value
                            if channel == "peer":
                                source_language = (
                                    languages.peer_source_language or languages.source_language
                                )
                                target_languages = (
                                    languages.peer_target_language or languages.target_language,
                                )
                            else:
                                source_language = languages.source_language
                                target_languages = languages.self_target_languages
                        else:
                            canonical = self.application.compatibility_settings()
                            languages = canonical.intent.languages if canonical else None
                            if channel == "peer":
                                source_language = (
                                    languages.effective_peer_source if languages else None
                                )
                                target_languages = (
                                    (languages.effective_peer_target,) if languages else ()
                                )
                            else:
                                source_language = languages.source_language if languages else None
                                target_languages = (
                                    tuple(
                                        language
                                        for language in (
                                            languages.target_language,
                                            languages.secondary_target_language,
                                        )
                                        if language
                                    )
                                    if languages
                                    else ()
                                )
                        operation.receipt.update(
                            translation_probe_direction(source_language, target_languages)
                        )
                        deferred = ("probe", (source_language, target_languages, channel))
                    elif command == "recognition.probe":
                        _validate_command_args(
                            command, arguments, locale_choices=self.locale_choices
                        )
                        deferred = ("recognition_probe", arguments["channel"])
                    elif command == "photo.test_coordinates":
                        _validate_command_args(
                            command, arguments, locale_choices=self.locale_choices
                        )
                        deferred = ("photo_probe", None)
                    elif command == "text.submit":
                        _validate_command_args(
                            command, arguments, locale_choices=self.locale_choices
                        )
                        if not isinstance(arguments["text"], str) or not arguments["text"].strip():
                            raise InvalidArgumentsError("text must be non-empty")
                        deferred = ("text", arguments["text"])
                    elif operation.runtime_toggle is not None:
                        result = await self.run_runtime_toggle(
                            operation.runtime_toggle,
                            lambda: self._dispatch(command, arguments, operation_id=operation_id),
                        )
                    elif operation.work is not None:
                        result = await operation.work()
                    else:
                        result = await self._dispatch(command, arguments, operation_id=operation_id)
                    if self._lock_owner is asyncio.current_task():
                        self._lock_owner = None
                if operation.receipt["status"] != "rejected":
                    if deferred is not None:
                        if not self._open:
                            raise asyncio.CancelledError
                        if deferred[0] == "install":
                            result = await self._install_result(deferred[1])
                        elif deferred[0] == "audio_diagnose":
                            result = await self.application.diagnose_audio(
                                admission_revision=operation.audio_test_revision
                            )
                            self._retain_audio_diagnosis(
                                result, operation_id, operation.receipt["request_id"]
                            )
                        elif deferred[0] == "probe":
                            result = await run_translation_probe(
                                lambda: getattr(self.pipeline, "llm_runtime", None),
                                source_language=deferred[1][0],
                                target_languages=deferred[1][1],
                                channel=deferred[1][2],
                            )
                        elif deferred[0] == "photo_probe":
                            try:
                                mode = await self.application.test_photo_coordinates()
                            except ValueError:
                                result = {
                                    "status": "failed",
                                    "error": {"code": "photo_calibration_failed"},
                                }
                            else:
                                result = {"status": "applied", "coordinates": mode}
                        elif deferred[0] == "recognition_probe":
                            result = await run_recognition_probe(
                                lambda: getattr(self.pipeline, "local_asr_runtime", None),
                                deferred[1],
                                (
                                    (
                                        lambda: self.recognition_probe_request(
                                            self.application.compatibility_settings(), deferred[1]
                                        )
                                    )
                                    if self.recognition_probe_request is not None
                                    else None
                                ),
                                self._current_revision,
                            )
                        else:
                            result = self._text_admission_data(
                                await self.application.submit_text(deferred[1])
                            )
                    transaction = captured.current
                    status = "applied"
                    if transaction is not None and command in {
                        "settings.apply",
                        "provider.apply",
                        "presets.save",
                        "presets.rename",
                        "presets.apply",
                        "secrets.set",
                        "secrets.delete",
                        "audio.target.set",
                        "overlay.lock",
                        "overlay.size",
                        "overlay.position.reset",
                    }:
                        status = _transaction_status(transaction)
                        operation.receipt["transaction"] = self._transaction_receipt(
                            transaction, status
                        )
                    elif result is False:
                        status = "failed"
                    elif isinstance(result, dict) and "status" in result:
                        status = result["status"]
                    if status == "applied" and command in {"provider.apply", "settings.apply"}:
                        mismatch = {
                            channel: state
                            for channel, state in self.capture_channels().items()
                            if state["selected_provider"] != state["runtime_provider"]
                            and state["failure_reason"] is not None
                            and not state["pending_handoff"]
                        }
                        if mismatch:
                            status = "degraded"
                            operation.receipt["runtime_observation"] = {
                                "status": "degraded",
                                "reason": "selected_provider_not_effective",
                                "channels": mismatch,
                            }
                    operation.receipt.update(status=status, revision=self._current_revision())
                    if isinstance(result, dict):
                        result = _json(
                            result,
                            diagnostic_projector=lambda diagnostic, disposition: (
                                self._retain_diagnostic(
                                    replace(
                                        diagnostic,
                                        operation_id=diagnostic.operation_id or operation_id,
                                        request_id=diagnostic.request_id
                                        or operation.receipt["request_id"],
                                    ),
                                    disposition=disposition,
                                )
                            ),
                            diagnostic_disposition=(
                                status
                                if status in {"failed", "degraded", "cancelled"}
                                else "unknown"
                            ),
                        )
                        operation.receipt.update({k: v for k, v in result.items() if k != "status"})
                        if "status" in result and result["status"] != "applied":
                            operation.receipt["status"] = result["status"]
                    if command in {"settings.apply", "provider.apply"} and operation.receipt[
                        "status"
                    ] in {"applied", "degraded"}:
                        self._notify_presentation(
                            operation.receipt,
                            (operation.receipt.get("transaction") or {}).get("diagnostics"),
                        )
                    completed = True
        except asyncio.CancelledError, GemmaProvisioningCancelled:
            operation.receipt["status"] = "interrupted" if not self._open else "cancelled"
            if command == "audio.diagnose":
                audio = self.application.compatibility_settings().intent.audio
                result = audio_diagnosis_receipt(
                    input_host_api=audio.input_host_api,
                    input_device=audio.input_device,
                    failure_code="cancelled",
                )
                result["diagnosis"]["state"] = "cancelled"
                operation.receipt.update(
                    {key: value for key, value in result.items() if key != "status"}
                )
                self._retain_audio_diagnosis(result, operation_id, operation.receipt["request_id"])
        except PeerCaptureTargetUnavailable:
            operation.receipt.update(
                status="action_required", error={"code": "capture_target_unavailable"}
            )
        except InvalidArgumentsError:
            operation.receipt.update(
                status="rejected",
                error={"code": "invalid_arguments", "type": "InvalidArgumentsError"},
            )
        except (Exception, BaseExceptionGroup) as exc:
            source = vars(exc).get("failure_diagnostics")
            if not isinstance(source, ErrorDiagnostics):
                source = vars(exc).get("diagnostics")
            owning_cause = (
                self._retain_diagnostic(source, disposition="failed")
                if isinstance(source, ErrorDiagnostics)
                else None
            )
            if owning_cause is not None:
                operation.receipt["cause_diagnostics"] = owning_cause
            secondaries = tuple(
                item
                for item in getattr(exc, "secondary_diagnostics", ())
                if isinstance(item, ErrorDiagnostics)
            )
            if secondaries:
                operation.receipt["secondary_diagnostics"] = [
                    self._retain_diagnostic(item, disposition="degraded")
                    for item in secondaries[:4]
                ]
                operation.receipt["secondary_omitted_count"] = max(0, len(secondaries) - 4)
                operation.receipt["secondary_truncated"] = len(secondaries) > 4
            diagnostics = replace(
                exception_diagnostics(
                    exc,
                    component="application_control",
                    operation=command,
                    code="application_operation_failed",
                    category="unknown",
                ),
                visibility=(
                    "diagnostic_only" if owning_cause is not None else DIAGNOSTIC_VISIBILITY_BASIC
                ),
                operation_id=operation_id,
                request_id=operation.receipt["request_id"],
                cause_id=owning_cause["diagnostic_id"] if owning_cause is not None else None,
            )
            diagnostic = self._retain_diagnostic(
                diagnostics,
                disposition="failed",
                stage="dispatch",
                exception=exc,
            )
            operation.receipt.update(
                status="failed",
                error={
                    "code": "application_operation_failed",
                    "type": diagnostic["fields"].get("exception_class", "unclassified"),
                },
                diagnostics=diagnostic,
                diagnostic_id=diagnostic["diagnostic_id"],
            )
        finally:
            if (
                operation.interrupt_requested
                and command != "app.stop"
                and operation.receipt["status"] in {"applied", "degraded"}
            ):
                operation.receipt["status"] = "interrupted"
            elif (
                not self._open
                and command != "app.stop"
                and not completed
                and operation.receipt["status"]
                not in {"interrupted", "cancelled", "rejected", "persistence_failed"}
            ):
                operation.receipt["status"] = "interrupted"
            if (
                operation.receipt["status"] in {"interrupted", "cancelled"}
                and captured is not None
                and captured.committed_revision is not None
            ):
                if "transaction" not in operation.receipt:
                    transaction = captured.current
                    if transaction is None or transaction.status not in {
                        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
                        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
                    }:
                        transaction = TransactionResult(
                            TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_INTERRUPTED,
                            None,
                            None,
                        )
                    operation.receipt["transaction"] = self._transaction_receipt(
                        transaction, operation.receipt["status"]
                    )
                operation.receipt["revision"] = captured.committed_revision
            if captured is not None and (
                captured.secondary_diagnostics or captured.secondary_omitted_count
            ):
                if "transaction" in operation.receipt and captured.current is not None:
                    operation.receipt["transaction"] = self._transaction_receipt(
                        captured.current, operation.receipt["status"]
                    )
                else:
                    retained = list(operation.receipt.get("secondary_diagnostics", ()))
                    known_ids = {item["diagnostic_id"] for item in retained}
                    retained.extend(
                        self._retain_diagnostic(item, disposition="degraded")
                        for item in captured.secondary_diagnostics
                        if item.diagnostic_id not in known_ids
                    )
                    omitted = (
                        operation.receipt.get("secondary_omitted_count", 0)
                        + captured.secondary_omitted_count
                        + max(0, len(retained) - 4)
                    )
                    operation.receipt["secondary_diagnostics"] = retained[:4]
                    operation.receipt["secondary_omitted_count"] = omitted
                    operation.receipt["secondary_truncated"] = omitted > 0
            if (
                command in {"translation.probe", "recognition.probe", "audio.diagnose"}
                and not self._open
                and operation.receipt["status"] == "cancelled"
            ):
                operation.receipt["status"] = "interrupted"
            if command == "translation.probe" and operation.receipt["status"] in {
                "interrupted",
                "cancelled",
            }:
                operation.receipt.update(
                    translation_result=operation.receipt["status"],
                    output_delivery="not_exercised",
                    display="not_exercised",
                )
            if command == "recognition.probe" and operation.receipt["status"] in {
                "interrupted",
                "cancelled",
            }:
                operation.receipt["recognition_result"] = operation.receipt["status"]
            operation.receipt["terminal"] = operation.receipt["status"] in TERMINAL
            if self._lock_owner is asyncio.current_task():
                self._lock_owner = None
            if (
                self._auth_challenge is not None
                and self._auth_challenge.get("operation_id") == operation_id
            ):
                self._auth_challenge = None
                self.events.publish(
                    {"topic": "auth", "operation_id": operation_id, "phase": "finished"}
                )
            self.events.publish(
                {
                    "topic": "operation",
                    "operation_id": operation_id,
                    "status": operation.receipt["status"],
                    "terminal": operation.receipt["terminal"],
                    "revision": self._current_revision(),
                    "diagnostic_id": operation.receipt.get("diagnostic_id")
                    or (operation.receipt.get("transaction", {}).get("diagnostics") or {}).get(
                        "diagnostic_id"
                    ),
                    "turn_id": operation.receipt.get("turn_id"),
                    "child_turn_ids": operation.receipt.get("child_turn_ids", []),
                }
            )
            self._trim()
            if acquired:
                resource_lock.release()

    async def _model_asset_command(self, command: str, args: dict) -> dict:
        from puripuly_heart.app.services.model_assets import ModelAssetsError

        app = self.application
        model_id = args["model_id"]
        try:
            if command == "models.download":
                source = args.get("source", "auto")
                entry = await app.download_model_asset(
                    model_id,
                    source=None if source == "auto" else source.replace("-", "_"),
                )
            elif command == "models.import":
                entry = await app.import_model_asset(model_id, Path(args["directory"]))
            else:
                entry = await app.delete_model_asset(model_id)
        except ModelAssetsError as error:
            current = next(
                (item for item in app.model_asset_entries() if item.model_id == model_id), None
            )
            return {
                "status": "cancelled" if error.failure_code == "cancelled" else "failed",
                "error": {"code": error.failure_code},
                "asset": current.to_dict() if current is not None else None,
                "diagnostics": error.failure_diagnostics,
                "diagnostic_id": error.failure_diagnostics.diagnostic_id,
                "secondary_diagnostics": list(error.secondary_diagnostics),
            }
        return {"status": "applied", "asset": entry.to_dict()}

    def _start_model_install(self, args: dict, operation_id: str) -> asyncio.Task:
        from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRInstallRequest

        owner = self.provisioning()
        if owner is None:
            raise RuntimeError("model owner is unavailable")
        backend = args.get("backend", "gpu")
        snapshot = owner.snapshot
        settings = self.application.compatibility_settings()
        requested_model_ids = args.get("model_ids")
        if requested_model_ids:
            model_ids = tuple(requested_model_ids)
        elif backend == "cpu":
            model_ids = snapshot.required_cpu_model_ids
        else:
            providers = (
                (settings.intent.stt.provider, settings.intent.peer_stt.provider)
                if settings is not None
                else ()
            )
            model_ids = tuple(
                dict.fromkeys(
                    LOCAL_GPU_MODEL_BY_PROVIDER[item]
                    for item in providers
                    if item in LOCAL_GPU_MODEL_BY_PROVIDER
                )
            ) or (snapshot.gpu_model_id,)
        model_backends = {item.model_id: item.backend for item in snapshot.models}
        if not model_ids or any(model_backends.get(model_id) != backend for model_id in model_ids):
            raise InvalidArgumentsError("unsupported model ids")
        request = LocalASRInstallRequest(
            backend=backend,
            model_ids=model_ids,
            locale=settings.intent.ui.locale if settings is not None else None,
            origin="application_control",
            explicit_gpu_intent=backend == "gpu",
        )
        install_task = owner.start_install(request)
        self._operations[operation_id].install_started = True
        return install_task

    @staticmethod
    async def _install_result(install_task: asyncio.Task) -> dict:
        result = await install_task
        return {
            "status": (
                "cancelled"
                if result.cancelled
                else "degraded" if result.failed_model_ids else "applied"
            ),
            "models": result.snapshot,
            **{
                item.name: getattr(result, item.name)
                for item in fields(result)
                if item.name not in {"request", "snapshot", "cancelled"}
            },
        }

    async def _dispatch(
        self,
        command: str,
        args: dict,
        *,
        operation_id: str,
        scoped_voice: bool = False,
    ) -> object:
        app = self.application
        _validate_command_args(command, args, locale_choices=self.locale_choices)
        if command == "app.stop":
            self._stop_requested.set()
            return {"status": "applied", "cleanup_outcome": "unobserved"}
        if command == "voice_input.set":
            enabled = args["enabled"]
            current = self.settings.require_committed()
            preferences = replace(
                current.intent.voice_input,
                enabled=enabled,
                hand=args.get("hand", current.intent.voice_input.hand),
            )
            if preferences != current.intent.voice_input:
                self.settings.commit_delta(
                    current,
                    replace(current, intent=replace(current.intent, voice_input=preferences)),
                )
                self.results.mark_settings_committed()
            async with self._voice_preferences_lock:
                await self.voice_input.configure(enabled=enabled, hand=preferences.hand)
            snapshot = self.voice_input.status()
            return {
                "status": "applied" if snapshot["worker_running"] == enabled else "failed",
                "voice_input": snapshot,
            }
        if command == "capture.set":
            enabled = _boolean(args, "enabled")
            channel = args["channel"]
            accept_terms = args.get("accept_terms", False)
            consent_transaction = None
            consent_status = "applied"
            if channel == "peer" and enabled:
                if accept_terms:
                    before = getattr(self.results, "current", None)
                    await app.accept_peer_translation_eula_and_enable()
                    current = getattr(self.results, "current", None)
                    if current is not None and current is not before:
                        consent_transaction = self._transaction_receipt(
                            current, _transaction_status(current)
                        )
                        consent_status = _transaction_status(current)
                        if consent_status in {"persistence_failed", "failed"}:
                            return {
                                "status": consent_status,
                                "consent_accepted": app.state().peer_translation_eula_accepted,
                                "transaction": consent_transaction,
                            }
                elif app.state().peer_translation_eula_accepted is not True:
                    return {"status": "action_required", "action": "accept_peer_translation_terms"}
                elif scoped_voice:
                    await app.set_peer_translation_enabled(True, enable_captions=False)
                else:
                    await app.set_peer_translation_enabled(True)
            elif channel == "self":
                await app.set_stt_enabled(enabled)
            else:
                await app.set_peer_translation_enabled(False)
            cursor = self.events.sequence
            self.events.publish({"topic": "capture", "channel": channel})
            async for event in self.events.subscribe(
                topics=["capture"],
                channel=channel,
                include_transcripts=False,
                include_translations=False,
                after=cursor,
            ):
                state = self.capture_channels()[channel]
                capture = state["capture"]
                transaction_data = (
                    {"transaction": consent_transaction} if consent_transaction is not None else {}
                )
                credential = state.get("credential_status")
                if enabled and channel == "peer" and credential in {"missing", "unknown"}:
                    return {
                        "status": "action_required",
                        "action": (
                            "retry_gemini_credential_read"
                            if credential == "unknown"
                            else "set_gemini_api_key"
                        ),
                        "channel": state,
                        **transaction_data,
                    }
                if not enabled:
                    if not state["desired_active"] and not state["effective_active"]:
                        return {"status": "applied", "channel": state, **transaction_data}
                elif capture_ready(state):
                    return {
                        "status": "degraded" if consent_status == "degraded" else "applied",
                        "channel": state,
                        **transaction_data,
                    }
                elif capture is not None and (
                    state["failure_reason"] is not None
                    or capture.get("state") in {"faulted", "failed"}
                ):
                    if capture.get("target_reason") is not None:
                        return {
                            "status": "action_required",
                            "action": "select_available_capture_target",
                            "channel": state,
                            **transaction_data,
                        }
                    return {
                        "status": "degraded",
                        "channel": state,
                        **transaction_data,
                    }
                elif (
                    scoped_voice
                    and enabled
                    and not state["desired_active"]
                    and not state["pending_handoff"]
                ):
                    return {"status": "degraded", "reason": "capture_not_requested"}
                if event["sequence"] <= cursor:
                    continue
        if command == "translation.set":
            enabled = _boolean(args, "enabled")
            await app.set_translation_enabled(enabled, allow_authorization=False)
            state = app.state()
            matched = state.translation_enabled == enabled and (
                not enabled or state.translation_runtime_ready is True
            )
            if matched:
                return {"status": "applied", "translation_enabled": state.translation_enabled}
            if enabled and uses_direct_voice(app.compatibility_settings(), "self"):
                if state.translation_runtime_ready is False:
                    return {"status": "action_required", "action": "set_gemini_api_key"}
                voice = getattr(self.pipeline, "direct_voice", None)
                if voice is not None and voice.credential_status() == "unknown":
                    return {"status": "action_required", "action": "retry_gemini_credential_read"}
                return {
                    "status": "degraded",
                    "translation_enabled": state.translation_enabled,
                    "runtime_ready": state.translation_runtime_ready,
                }
            effective = {
                "translation_enabled": state.translation_enabled,
                "runtime_ready": state.translation_runtime_ready,
            }
            failure = app.translation_start_failure()
            if failure is None:
                return {"status": "degraded", **effective}
            forget_observed_secrets()
            if app.dashboard_managed_auth_action() == "prompt":
                return {
                    "status": "action_required",
                    "action": app.dashboard_managed_auth_prompt_kind(),
                }
            if failure != "translation_unavailable":
                return {"status": "degraded", "reason": failure, **effective}
            reasons = (
                await self.preset_readiness.inspect(
                    (self.settings.require_committed(),), resources=frozenset({"Translation"})
                )
            )[0]
            return {
                "status": "action_required" if reasons else "failed",
                "error": {"code": failure, **reason_fields(reasons)},
                **effective,
            }
        if command == "text.submit":
            text = args["text"]
            if not isinstance(text, str) or not text.strip():
                raise InvalidArgumentsError("text must be non-empty")
            return self._text_admission_data(await app.submit_text(text))
        if command == "audio.test":
            if not _boolean(args, "enabled"):
                await app.stop_audio_test()
                snapshot = app.audio_test_snapshot()
                return {
                    "status": (
                        "applied"
                        if snapshot["state"] == "off" and not snapshot["effective_active"]
                        else "failed"
                    ),
                    "audio_test": snapshot,
                }
            admission_revision = self._operations[operation_id].audio_test_revision
            started = await app.start_audio_test(admission_revision=admission_revision)
            ready = await app.wait_audio_test_ready() if started else False
            snapshot = app.audio_test_snapshot()
            if admission_revision != app.audio_test_start_revision():
                return {"status": "cancelled", "audio_test": snapshot}
            if ready and snapshot["state"] == "ready":
                return {"status": "applied", "audio_test": snapshot}
            if started and snapshot["state"] in {"off", "stopping"}:
                return {"status": "cancelled", "audio_test": snapshot}
            if snapshot["state"] in {"pending", "ready", "degraded"}:
                return {"status": "degraded", "audio_test": snapshot}
            return {
                "status": "action_required",
                "action": "select_available_audio_devices",
                "audio_test": snapshot,
            }
        if command == "audio.target.set":
            value = args["value"]
            options = await asyncio.to_thread(app.list_loopback_capture_options)
            selected = next(
                (item for item in options if item.value == value),
                None,
            )
            if selected is None:
                raise InvalidArgumentsError("unknown audio target option")
            if selected.disabled:
                raise PeerCaptureTargetUnavailable("audio target is unavailable")
            return await app.apply_loopback_capture_option(value)
        if command == "audio.retry":
            components = getattr(self.pipeline, "current", None)
            peer_capture = components.peer_capture if components is not None else None
            if peer_capture is None or peer_capture.snapshot.retry_available is not True:
                return {"status": "rejected", "reason": "no_faulted_process_capture"}
            return await app.retry_peer_process_capture()
        if command == "accounts.managed.refresh":
            refresh = getattr(app, "refresh_managed_account_usage", None)
            if not callable(refresh):
                return {"status": "failed", "error": {"code": "managed_account_unavailable"}}
            return await refresh()
        if command == "settings.apply":
            return await self._apply_fields(args)
        if command in {"presets.save", "presets.rename", "presets.apply"}:
            return await self._mutate_preset(command, args, operation_id=operation_id)
        if command == "provider.apply":
            return await self._apply_provider(args)
        if command == "models.prepare":
            owner = self.provisioning()
            if owner is None:
                return {"status": "failed", "error": {"code": "model_owner_unavailable"}}
            backend = args.get("backend", "cpu")
            verify = args.get("verify_checksums", False)
            if not isinstance(verify, bool):
                raise InvalidArgumentsError("verify_checksums must be boolean")
            if backend == "cpu":
                snapshot = await owner.inspect_cpu(verify_checksums=verify)
            elif backend == "gpu":
                snapshot = await owner.inspect_gpu(explicit_intent=True, verify_checksums=verify)
            else:
                raise InvalidArgumentsError("unsupported model backend")
            return {"status": "applied", "models": _json(snapshot)}
        if command in {"models.download", "models.import", "models.delete"}:
            return await self._model_asset_command(command, args)
        if command == "models.cancel" and "model_id" in args:
            cancelled = await app.cancel_model_asset(args["model_id"])
            return {
                "status": "cancelled" if cancelled else "rejected",
                "model_id": args["model_id"],
                "reason": None if cancelled else "no_active_download",
            }
        if command == "models.cancel":
            owner = self.provisioning()
            if owner is None:
                return {"status": "failed", "error": {"code": "model_owner_unavailable"}}
            backend = args.get("backend", "gpu")
            if backend not in ("cpu", "gpu"):
                raise InvalidArgumentsError("unsupported model backend")
            active = owner.snapshot.activity_for(backend) is not None
            if active:
                await owner.cancel_install(backend)
            return {
                "status": "cancelled" if active else "rejected",
                "backend": backend,
                "reason": None if active else "no_active_install",
            }
        if command == "gemma.prepare":
            owner = self.gemma()
            settings = app.compatibility_settings()
            if owner is None or settings is None:
                return {"status": "failed", "error": {"code": "gemma_owner_unavailable"}}
            try:
                activation = await owner.prepare(self.gemma_selection(settings))
            except GemmaProvisioningError as error:
                if error.failure_code != "task_busy":
                    raise
                return {"status": "failed", "error": {"code": "task_busy"}}
            await activation.release()
            return {"status": "applied", "gemma": _json(owner.snapshot)}
        if command == "gemma.cancel":
            owner = self.gemma()
            if owner is None:
                return {"status": "failed", "error": {"code": "gemma_owner_unavailable"}}
            cancelled = owner.cancel()
            return {
                "status": "cancelled" if cancelled else "rejected",
                "reason": None if cancelled else "no_active_preparation",
            }
        if command == "models.retry":
            if args.get("backend", "gpu") != "gpu":
                raise InvalidArgumentsError("only GPU activation retry is supported")
            owner = self.gpu()
            if owner is None:
                return {"status": "failed", "error": {"code": "gpu_owner_unavailable"}}
            await owner.retry_activation()
            return {
                "status": "applied" if not owner.snapshot.discovery_failed else "degraded",
                "gpu": _json(owner.snapshot),
            }
        if command == "gpu.discover":
            owner = self.gpu()
            if owner is None:
                return {"status": "action_required", "reason": "gpu_owner_unavailable"}
            await app.ensure_gpu_device_discovery()
            snapshot = owner.snapshot
            if snapshot.discovery_failure_state == "unsupported" or (
                snapshot.discovery_attempted
                and not snapshot.devices
                and not snapshot.discovery_failed
            ):
                status = "action_required"
            elif snapshot.discovery_failed:
                status = "failed"
            else:
                status = "applied"
            return {"status": status, "gpu": _json(snapshot)}
        if command == "auth.login":
            return await self._login(args, operation_id)
        if command == "auth.logout":
            return await self._logout(args)
        if command in {"secrets.set", "secrets.delete"}:
            key = _known_secret(app, _string(args, "name"))
            value = _string(args, "value") if command == "secrets.set" else ""
            return await app.persist_provider_secret_change(key, value)
        if command == "secrets.verify":
            key = _string(args, "value")
            name = _known_secret(app, _string(args, "name"))
            provider = _VERIFIABLE_SECRET_PROVIDERS.get(name)
            if provider is None:
                return {
                    "status": "action_required",
                    "verification": "unavailable",
                    "reason": "secret_has_no_verification_protocol",
                }
            outcome = await app.verify_api_key(provider, key)
            verified = outcome.status == "verified"
            return {
                "status": "applied" if verified else "rejected",
                "verification": "verified" if verified else "failed",
                "reason": "Verification successful" if verified else "verification_failed",
            }
        if command == "osc.discovery.retry":
            if self.osc_discovery_retry is None:
                raise RuntimeError("OSC discovery owner is unavailable")
            return await self.osc_discovery_retry()
        if command == "overlay.set":
            enabled = _boolean(args, "enabled")
            await app.set_overlay_enabled(enabled)
            output = (
                await app.wait_overlay_transition() if enabled else app.output_status()["overlay"]
            )
            status = "degraded"
            reason = "overlay_runtime_not_ready"
            if not enabled:
                if captions_state(output).matches(False):
                    status = "applied"
                    reason = None
            elif output.get("ingress_stopped") is True:
                status = "cancelled"
                reason = "overlay_ingress_stopped"
            elif output.get("settings_available") is not True:
                status = "action_required"
                reason = "overlay_settings_unavailable"
            elif output.get("desired_enabled") is not True:
                status = "degraded"
                reason = "overlay_enable_not_requested"
            elif captions_state(output).matches(True):
                status = "applied"
                reason = None
            elif output.get("failure_reason") == "output_unavailable":
                status = "action_required"
                reason = "output_unavailable"
            transaction = self.results.current
            result = {
                "status": status,
                "intent": {
                    "requested_enabled": enabled,
                    "desired_enabled": output.get("desired_enabled"),
                },
                "output": _json(output),
            }
            if reason is not None:
                result["reason"] = reason
            if transaction is not None:
                result["transaction"] = {
                    **self._transaction_receipt(transaction, _transaction_status(transaction)),
                    "effect": "overlay_intent_only",
                }
                transaction_status = _transaction_status(transaction)
                if transaction_status != "applied":
                    result["status"] = transaction_status
            return result
        if command == "overlay.lock":
            return await app.set_desktop_overlay_captions_locked(_boolean(args, "locked"))
        if command == "overlay.size":
            return await app.set_desktop_overlay_size_preset(_string(args, "preset"))
        if command == "overlay.position.reset":
            return await app.reset_desktop_overlay_position()
        if command == "overlay.calibrate":
            action = args["action"]
            if action == "begin":
                return _json(app.begin_overlay_calibration())
            if action == "change":
                return _json(
                    app.set_overlay_calibration_field(_string(args, "field"), args["value"])
                )
            if action == "apply":
                before = getattr(self.results, "current", None)
                value = app.apply_overlay_calibration()
                calibration = self.calibration()
                if calibration is None:
                    raise RuntimeError("calibration owner is unavailable")
                await calibration.wait_pending()
                result = getattr(self.results, "current", None)
                if result is not None and result is not before:
                    return {
                        "status": _transaction_status(result),
                        "calibration": _json(value),
                        "transaction": self._transaction_receipt(
                            result, _transaction_status(result)
                        ),
                    }
                return {"status": "applied", "calibration": _json(value)}
            if action == "cancel":
                return _json(app.cancel_overlay_calibration())
            raise InvalidArgumentsError("unknown calibration action")
        raise InvalidArgumentsError("unsupported command")

    async def _login(self, args: dict, operation_id: str) -> dict:
        provider = _string(args, "provider")
        if provider not in {"qq", "discord", "openrouter", "chatgpt"}:
            raise InvalidArgumentsError("unsupported account provider")
        app = self.application
        before = getattr(self.results, "current", None)
        if provider == "qq":
            identity = _string(args, "qq_identity")
            credential = _string(args, "credential")
            if not identity or not credential:
                raise InvalidArgumentsError("QQ account and credential are required")
            result = await app.start_qq_managed_auth_from_dialog(
                qq_identity=identity, credential=credential
            )
        else:
            open_browser = args.get("open_browser", False)
            if not isinstance(open_browser, bool):
                raise InvalidArgumentsError("open_browser must be boolean")

            def authorization_url(url: str) -> None:
                self._auth_challenge = {
                    "operation_id": operation_id,
                    "provider": provider,
                    "authorization_url": url,
                }
                self.events.publish(
                    {
                        "topic": "auth",
                        "operation_id": operation_id,
                        "phase": "authorization_required",
                        "provider": provider,
                        "authorization_url": url,
                    }
                )

            if provider == "chatgpt":
                connect = await app.connect_chatgpt(
                    open_browser=open_browser,
                    authorization_url_sink=authorization_url,
                )
                primary = (
                    self._retain_diagnostic(connect.diagnostics, disposition="failed")
                    if connect.diagnostics is not None
                    else None
                )
                evidence = {
                    "diagnostics": primary,
                    "diagnostic_id": primary["diagnostic_id"] if primary is not None else None,
                    "secondary_diagnostics": [
                        self._retain_diagnostic(item, disposition="degraded")
                        for item in connect.secondary_diagnostics[:4]
                    ],
                    "secondary_omitted_count": connect.secondary_omitted_count
                    + max(0, len(connect.secondary_diagnostics) - 4),
                    "secondary_truncated": connect.secondary_omitted_count > 0
                    or len(connect.secondary_diagnostics) > 4,
                }
                self._notify_presentation(evidence, primary)
                if connect.succeeded:
                    return {
                        "status": "applied",
                        "provider": provider,
                        "authorization": "complete",
                        "first_sign_in": connect.first_sign_in,
                        **evidence,
                    }
                return {
                    "status": (
                        "rejected"
                        if connect.failure_code in {"access_denied", "plan_scope_missing"}
                        else "failed"
                    ),
                    "provider": provider,
                    "reason": connect.failure_code or "authorization_failed",
                    **evidence,
                }
            if provider == "discord":
                result = await app.start_discord_managed_auth_from_dialog(
                    open_browser=open_browser,
                    authorization_url_sink=authorization_url,
                    on_callback_received=lambda: self.events.publish(
                        {
                            "topic": "auth",
                            "operation_id": operation_id,
                            "phase": "callback_received",
                            "provider": provider,
                        }
                    ),
                    on_recovery_started=lambda: self.events.publish(
                        {
                            "topic": "auth",
                            "operation_id": operation_id,
                            "phase": "recovery_started",
                            "provider": provider,
                        }
                    ),
                )
            else:
                target = (
                    None if args.get("key_only") else app.build_managed_openrouter_byok_target()
                )
                result = await app.connect_openrouter_via_pkce(
                    target=target,
                    launch_source="cli",
                    open_browser=open_browser,
                    authorization_url_sink=authorization_url,
                )
        transaction = getattr(self.results, "current", None)
        transaction_data = (
            {
                "transaction": self._transaction_receipt(
                    transaction, _transaction_status(transaction)
                )
            }
            if transaction is not None and transaction is not before
            else {}
        )
        if result is True:
            status = _transaction_status(transaction) if transaction_data else "applied"
            if (
                provider in {"qq", "discord"}
                and app.managed_auth_last_failure_kind() == "runtime_degraded"
            ):
                status = "degraded"
            return {
                "status": status,
                "provider": provider,
                "authorization": "complete",
                **transaction_data,
            }
        if transaction_data:
            status = _transaction_status(transaction)
            if status in {"degraded", "persistence_failed"}:
                return {"status": status, "provider": provider, **transaction_data}
        if isinstance(result, tuple) and result:
            reason = result[0]
            operation = self._operations.get(operation_id)
            if operation is not None and isinstance(reason, str):
                operation.message = Message(reason, dict(result[1]) if len(result) > 1 else {})
            action = (
                provider == "qq"
                and bool(transaction_data)
                and transaction.status == TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
            ) or (
                isinstance(reason, str)
                and reason.endswith((".action_required", ".recovery_pending"))
            )
            return {
                "status": "action_required" if action else "rejected",
                "provider": provider,
                "reason": "resolve_pending_authorization" if action else "authorization_failed",
                **transaction_data,
            }
        kind = app.managed_auth_last_failure_kind() if provider == "discord" else None
        return {
            "status": (
                "action_required" if kind in {"action_required", "idle_resumable"} else "failed"
            ),
            "provider": provider,
            "reason": "authorization_failed",
            **transaction_data,
        }

    async def _logout(self, args: dict) -> dict:
        provider = _string(args, "provider")
        if provider not in {"qq", "discord", "openrouter", "chatgpt"}:
            raise InvalidArgumentsError("unsupported account provider")
        app = self.application
        if provider == "chatgpt":
            signed_out = await app.sign_out_chatgpt()
            diagnostics = signed_out.diagnostics
            status = "applied" if signed_out.local_credentials_removed is True else "failed"
            diagnostic = (
                self._retain_diagnostic(
                    diagnostics, disposition="failed" if status == "failed" else "degraded"
                )
                if diagnostics is not None
                else None
            )
            result = {
                "status": status,
                "provider": provider,
                "local_credentials_removed": signed_out.local_credentials_removed,
                "remote_revoked": signed_out.remote_revoked,
                "scope": (
                    "remote_revoked"
                    if signed_out.remote_revoked
                    else "local_only" if signed_out.local_credentials_removed is True else "unknown"
                ),
                "diagnostics": diagnostic,
                "diagnostic_id": diagnostic["diagnostic_id"] if diagnostic is not None else None,
                "secondary_diagnostics": [
                    self._retain_diagnostic(item, disposition="degraded")
                    for item in signed_out.secondary_diagnostics[:4]
                ],
                "secondary_omitted_count": signed_out.secondary_omitted_count
                + max(0, len(signed_out.secondary_diagnostics) - 4),
                "secondary_truncated": signed_out.secondary_omitted_count > 0
                or len(signed_out.secondary_diagnostics) > 4,
            }
            self._notify_presentation(result, diagnostic)
            return result
        current = app.compatibility_settings()
        managed = current.state.managed_connection
        if provider in {"qq", "discord"} and (
            managed.pending_delivery_ack_source or managed.pending_managed_operation_id
        ):
            return {"status": "action_required", "action": "resolve_pending_managed_authorization"}
        translation = current.intent.translation
        connection = translation.connection
        active_route = provider_llm_for_translation(
            translation.model, connection
        ) == "openrouter" and (
            (
                provider == "qq"
                and connection == "managed_china"
                and translation.openrouter_selected_source == "managed"
            )
            or (
                provider == "discord"
                and connection == "managed"
                and translation.openrouter_selected_source == "managed"
            )
            or (
                provider == "openrouter"
                and connection in {"openrouter", "openrouter_korea"}
                and translation.openrouter_selected_source == "byok"
            )
        )
        stopped = (
            active_route
            and not uses_direct_voice(current, "self")
            and app.state().translation_enabled
        )
        if stopped:
            await app.set_translation_enabled(False)
            if app.state().translation_enabled:
                return {"status": "degraded", "reason": "translation_stop_failed"}
        if provider == "openrouter":
            before = getattr(self.results, "current", None)
            succeeded = await app.persist_provider_secret_change("openrouter_api_key", "")
            transaction = getattr(self.results, "current", None)
            if transaction is not None and transaction is not before:
                status = _transaction_status(transaction)
                result = {
                    "status": status,
                    "transaction": self._transaction_receipt(
                        transaction, _transaction_status(transaction)
                    ),
                }
            else:
                result = {"status": "applied" if succeeded else "failed"}
            result.update(provider=provider, scope="local_only")
        else:
            result = await app.logout_local_managed(provider)
        if result["status"] != "applied":
            if stopped:
                await app.set_translation_enabled(True)
                if not app.state().translation_enabled:
                    result["reason"] = "translation_restore_failed"
                    result["status"] = "degraded"
            return result
        if active_route:
            runtime = await app.apply_providers(force_rebuild_llm=True, persist_settings=False)
            if runtime is False:
                result["status"] = "degraded"
                result["reason"] = "runtime_rebuild_failed"
        self._notify_presentation(result, (result.get("transaction") or {}).get("diagnostics"))
        return result

    async def _apply_provider(self, args: dict) -> object:
        edits = []
        if "channel" in args:
            provider = STTProviderName(normalize_stt_provider(args["provider"]))
            channel = args["channel"]
            if channel not in ("self", "peer", "both"):
                raise InvalidArgumentsError("invalid provider channel")
            edits.extend(
                (SelfSttProviderEdit if target == "self" else PeerSttProviderEdit)(provider)
                for target in ("self", "peer")
                if channel in (target, "both")
            )
        else:
            for channel in ("self", "peer"):
                if channel in args:
                    provider = STTProviderName(normalize_stt_provider(args[channel]))
                    edits.append(
                        (SelfSttProviderEdit if channel == "self" else PeerSttProviderEdit)(
                            provider
                        )
                    )
        if not edits:
            raise InvalidArgumentsError("provider.apply requires self or peer")
        return await self.application.apply_provider_intent(ProviderApplyIntent(tuple(edits)))

    async def validate_preset_candidate(
        self, candidate: AppSettingsVNext
    ) -> tuple[UnavailableReason, ...]:
        return (await self._validate_preset_candidates((candidate,)))[0]

    async def _validate_preset_candidates(
        self, candidates: tuple[AppSettingsVNext, ...]
    ) -> list[tuple[UnavailableReason, ...]]:
        if self.preset_readiness is None:
            return [
                (
                    UnavailableReason(
                        Message("availability.unchecked"),
                        "Preset readiness is unavailable in this application.",
                    ),
                )
            ] * len(candidates)
        return await self.preset_readiness.inspect(candidates)

    def _selected_http_extension(self, settings: AppSettingsVNext) -> LoadedHttpExtension | None:
        translation = settings.intent.translation
        extension_id = translation.http_extension_id
        if translation.model != TranslationModel.CUSTOM_HTTP.value or not extension_id:
            return None
        registry = self.application.http_extension_registry()
        snapshot = getattr(registry, "snapshot", None)
        if not isinstance(snapshot, HttpExtensionRegistrySnapshot):
            return None
        return snapshot.get(extension_id)

    def _preset_extension_problem(
        self,
        slot: PresetSlot,
        candidate: AppSettingsVNext,
        extension: LoadedHttpExtension | None,
    ) -> UnavailableReason | None:
        if candidate.intent.translation.model != TranslationModel.CUSTOM_HTTP.value:
            return None
        if slot.http_extension_fingerprint is None:
            return UnavailableReason(
                Message("availability.preset_extension_unbound"),
                "Translation: save this preset again with the selected HTTP extension installed.",
            )
        if extension is None:
            return UnavailableReason(
                Message("availability.preset_extension_missing"),
                "Translation: restore the HTTP extension saved in this preset.",
            )
        if extension.fingerprint != slot.http_extension_fingerprint:
            return PresetHttpExtensionChanged.reason
        return None

    async def _inspect_presets(self, *, include_configuration: bool) -> dict:
        revision = self._current_revision()
        current = self.settings.require_committed()
        entries = current.intent.presets.slots
        candidates = []
        slots = []
        for entry in entries:
            slot = {
                "slot": entry.slot,
                "alias": entry.alias,
                "slot_revision": entry.revision,
                "active": entry.slot == current.intent.presets.active_slot,
                "runtime_converged": None,
                "reasons": [],
            }
            if include_configuration:
                slot["configuration"] = _redact(entry.configuration)
            if entry.invalid_configuration:
                slot.update(state="unavailable", **reason_fields((_PRESET_UNREADABLE,)))
            elif entry.configuration is None:
                slot["state"] = "empty"
            else:
                candidate = materialize_preset(current, entry.configuration)
                if include_configuration:
                    languages = candidate.intent.languages
                    slot["effective_secondary_source_language"] = (
                        effective_secondary_source_language(
                            languages.source_language,
                            languages.secondary_source_language,
                            self_secondary_source_language_codes(candidate),
                        )
                    )
                problem = self._preset_extension_problem(
                    entry, candidate, self._selected_http_extension(candidate)
                )
                if problem:
                    slot.update(state="unavailable", **reason_fields((problem,)))
                else:
                    candidates.append(
                        (slot, entry, candidate, preset_matches(current, entry.configuration))
                    )
            slots.append(slot)
        if candidates:
            readiness = await self._validate_preset_candidates(
                tuple(candidate for _, _, candidate, _ in candidates)
            )
            for (slot, entry, candidate, matching), reasons in zip(
                candidates, readiness, strict=True
            ):
                problem = self._preset_extension_problem(
                    entry, candidate, self._selected_http_extension(candidate)
                )
                if problem or reasons:
                    slot.update(
                        state="unavailable",
                        **reason_fields((problem,) if problem else reasons),
                    )
                elif matching:
                    slot["state"] = "matching"
                    if revision == self._current_revision():
                        slot["runtime_converged"] = self.application.preset_runtime_converged(
                            candidate
                        )
                else:
                    slot["state"] = "modified"
        return {
            "instance_id": self.instance_id,
            "revision": revision,
            "version": current.intent.presets.version,
            "active_slot": current.intent.presets.active_slot,
            "slots": slots,
        }

    async def seed_presets(self) -> bool:
        async with self._resource_lock, self._lock:
            current = self.settings.require_committed()
            presets = current.intent.presets
            if presets.seeded or any(
                entry.configuration is not None or entry.invalid_configuration
                for entry in presets.slots
            ):
                return False
            seeded = replace(presets, seeded=True)
            try:
                configuration = snapshot_preset(current)
            except PrivatePresetConfiguration:
                configuration = None
            if configuration is not None:
                extension = self._selected_http_extension(current)
                seeded = seeded.update(
                    replace(
                        presets.slot(1),
                        configuration=configuration,
                        http_extension_fingerprint=(
                            extension.fingerprint if extension is not None else None
                        ),
                    ),
                    activate=True,
                )
            updated = replace(current, intent=replace(current.intent, presets=seeded))
            try:
                self.settings.commit_delta(current, updated)
            except Exception:
                self.results.set(
                    TransactionResult("settings_commit_failed", None, self.settings.last_failure)
                )
                return False
            self.results.mark_settings_committed()
            return configuration is not None

    async def activate_preset(self, slot: int | None) -> dict:
        async with self._resource_lock, self._lock:
            try:
                self._commit_active_slot(slot)
            except Exception:
                return {"status": "persistence_failed", "saved": False}
            return {"status": "applied", "saved": True}

    async def clear_preset(self, slot: int, revision: int) -> dict:
        async with self._resource_lock, self._lock:
            current = self.settings.require_committed()
            presets = current.intent.presets
            if presets.slot(slot).revision != revision:
                return {"status": "rejected", "error": {"code": "slot_revision_conflict"}}
            cleared = presets.update(PresetSlot(slot))
            if cleared.active_slot == slot:
                cleared = cleared.activate(None)
            return self._save_presets(current, cleared, slot)

    def _commit_active_slot(self, slot: int | None) -> None:
        current = self.settings.require_committed()
        presets = current.intent.presets.activate(slot)
        if presets is current.intent.presets:
            return
        self.settings.commit_delta(
            current, replace(current, intent=replace(current.intent, presets=presets))
        )
        self.results.mark_settings_committed()

    async def _mutate_preset(self, command: str, args: dict, *, operation_id: str) -> dict:
        revision = self._current_revision()
        current = self.settings.require_committed()
        presets = current.intent.presets
        slot = presets.resolve(args["selector"] if command == "presets.apply" else args["slot"])
        if slot is None:
            return {"status": "rejected", "error": {"code": "unknown_preset"}}
        self._operations[operation_id].receipt.update(slot=slot.slot, slot_revision=slot.revision)
        if args.get("slot_revision", slot.revision) != slot.revision:
            return {"status": "rejected", "error": {"code": "slot_revision_conflict"}}
        if command == "presets.apply":
            if slot.invalid_configuration or slot.configuration is None:
                code = "invalid_snapshot_resave" if slot.invalid_configuration else "empty_preset"
                return {"status": "rejected", "error": {"code": code}}
            candidate = materialize_preset(current, slot.configuration)
            return await self._apply_validated_candidate(current, candidate, revision, slot=slot)
        availability = {}
        activate = False
        if command == "presets.rename":
            try:
                alias = validate_preset_alias(args["alias"]) if args["alias"].strip() else ""
            except ValueError:
                return {"status": "rejected", "error": {"code": "invalid_or_reserved_alias"}}
            duplicate = presets.resolve(alias)
            if duplicate is not None and duplicate.slot != slot.slot:
                return {"status": "rejected", "error": {"code": "duplicate_alias"}}
            updated = replace(slot, alias=alias)
        else:
            edited = "configuration" in args
            try:
                if edited:
                    requested = read_preset_configuration(args["configuration"])
                    source = materialize_preset(current, requested)
                    if not preset_matches(source, requested):
                        raise ValueError("preset configuration is not canonical")
                else:
                    source = current
                configuration = snapshot_preset(source)
            except PrivatePresetConfiguration:
                return {
                    "status": "rejected",
                    "error": {"code": "inline_credentials", "action": "use_credential_storage"},
                }
            except KeyError, TypeError, ValueError, AttributeError:
                return {"status": "rejected", "error": {"code": "invalid_configuration"}}
            extension = self._selected_http_extension(source)
            updated = replace(
                slot,
                configuration=configuration,
                invalid_configuration=False,
                http_extension_fingerprint=extension.fingerprint if extension is not None else None,
            )
            activate = not edited
            problem = self._preset_extension_problem(updated, source, extension)
            reasons = [problem] if problem else []
            if edited and not reasons:
                reasons = list(await self.validate_preset_candidate(source))
            if reasons:
                availability = {"configuration_state": "unavailable", **reason_fields(reasons)}
        receipt = (
            {"status": "noop", "saved": True}
            if updated == slot and (not activate or current.intent.presets.active_slot == slot.slot)
            else self._save_preset_metadata(current, updated, activate=activate)
        )
        return {**receipt, **availability} if receipt["saved"] else receipt

    def _save_preset_metadata(
        self, current: AppSettingsVNext, slot: PresetSlot, *, activate: bool = False
    ) -> dict:
        return self._save_presets(
            current, current.intent.presets.update(slot, activate=activate), slot.slot
        )

    def _save_presets(self, current: AppSettingsVNext, presets: PresetSettings, slot: int) -> dict:
        updated = replace(current, intent=replace(current.intent, presets=presets))
        try:
            self.settings.commit_delta(current, updated)
        except Exception:
            self.results.set(
                TransactionResult("settings_commit_failed", None, self.settings.last_failure)
            )
            return {"status": "persistence_failed", "saved": False}
        self.results.mark_settings_committed()
        return {
            "status": "applied",
            "saved": True,
            "slot_revision": presets.slot(slot).revision,
        }

    async def _apply_validated_candidate(
        self,
        current: AppSettingsVNext,
        candidate: AppSettingsVNext,
        revision: int,
        *,
        slot: PresetSlot | None = None,
    ) -> dict:
        evidence = await self._inspect_candidate(candidate, slot)
        return await self._apply_checked_candidate(
            current, candidate, revision, *evidence, slot=slot
        )

    async def _inspect_candidate(
        self, candidate: AppSettingsVNext, slot: PresetSlot | None
    ) -> tuple[LoadedHttpExtension | None, tuple[UnavailableReason, ...]]:
        extension = self._selected_http_extension(candidate)
        problem = (
            self._preset_extension_problem(slot, candidate, extension) if slot is not None else None
        )
        reasons = (problem,) if problem else await self.validate_preset_candidate(candidate)
        return extension, reasons

    async def _apply_checked_candidate(
        self,
        current: AppSettingsVNext,
        candidate: AppSettingsVNext,
        revision: int,
        extension: LoadedHttpExtension | None,
        reasons: tuple[UnavailableReason, ...],
        *,
        slot: PresetSlot | None = None,
    ) -> dict:
        if slot is not None:
            presets = candidate.intent.presets.activate(slot.slot)
            candidate = replace(candidate, intent=replace(candidate.intent, presets=presets))
        receipt = await self._apply_candidate_once(current, candidate, revision, extension, reasons)
        if slot is None or not receipt.get("saved") or receipt["status"] == "rejected":
            return receipt
        if receipt["status"] == "noop":
            try:
                self._commit_active_slot(slot.slot)
            except Exception:
                self.results.set(
                    TransactionResult("settings_commit_failed", None, self.settings.last_failure)
                )
                return {"status": "persistence_failed", "saved": False}
        receipt["active_slot"] = slot.slot
        return receipt

    async def _apply_candidate_once(
        self,
        current: AppSettingsVNext,
        candidate: AppSettingsVNext,
        revision: int,
        extension: LoadedHttpExtension | None,
        reasons: tuple[UnavailableReason, ...],
    ) -> dict:
        actual_revision = self._current_revision()
        if revision != actual_revision:
            return {
                "status": "rejected",
                "error": {"code": "revision_conflict", "current_revision": actual_revision},
            }
        if not reasons and candidate.intent.translation.model == TranslationModel.CUSTOM_HTTP.value:
            latest = self._selected_http_extension(candidate)
            if extension is None or latest is None or latest.fingerprint != extension.fingerprint:
                reasons = (PresetHttpExtensionChanged.reason,)
        if reasons:
            return {
                "status": "rejected",
                "error": {"code": "configuration_unavailable", **reason_fields(reasons)},
            }
        if preset_configuration_equal(
            current, candidate
        ) and self.application.preset_runtime_converged(candidate):
            return {"status": "noop", "saved": True, "runtime_converged": True}
        outcome = await self.application.apply_preset_candidate(candidate, http_extension=extension)
        transaction = outcome.transaction
        status = (
            _transaction_status(transaction)
            if transaction is not None
            else "applied" if outcome.applied else "degraded" if outcome.saved else "failed"
        )
        receipt = {"status": status, "saved": outcome.saved, "runtime_converged": outcome.applied}
        if (
            transaction is not None
            and transaction.diagnostics is not None
            and transaction.diagnostics.code == PresetHttpExtensionChanged.code
        ):
            receipt["error"] = {
                "code": "configuration_unavailable",
                **reason_fields((PresetHttpExtensionChanged.reason,)),
            }
        return receipt

    async def apply_language_candidate(
        self, change: LanguageSelectionChange, *, expected_revision: int
    ) -> dict:
        self.voice_execution.competing_mutation()
        async with self._resource_lock, self._lock:
            if not self._open:
                return {"status": "interrupted", "revision": self._current_revision()}
            revision = self._current_revision()
            if expected_revision != revision:
                return {
                    "status": "rejected",
                    "revision": revision,
                    "error": {"code": "revision_conflict", "current_revision": revision},
                }
            if change.peer_source_mode not in {"manual", "auto"} or not change.target_code.strip():
                return {
                    "status": "rejected",
                    "revision": revision,
                    "error": {"code": "invalid_languages"},
                }
            current = self.settings.require_committed()
            languages = replace(
                current.intent.languages,
                source_language=change.source_code,
                target_language=change.target_code,
                secondary_target_language=change.secondary_target_code,
                peer_source_language=change.peer_source_code,
                peer_target_language=change.peer_target_code,
                peer_source_mode=change.peer_source_mode,
            )
            candidate = replace(current, intent=replace(current.intent, languages=languages))
            self._lock_owner = asyncio.current_task()
            try:
                with self.results.capture(revision=self._current_revision) as captured:
                    result = await self._apply_validated_candidate(current, candidate, revision)
                    if captured.current is not None:
                        result["transaction"] = self._transaction_receipt(
                            captured.current, result["status"]
                        )
            finally:
                self._lock_owner = None
            return {**result, "revision": self._current_revision()}

    async def _validate_settings_changes(
        self,
        changes: dict,
        canonical: object,
    ) -> None:
        dynamic_choices: dict[str, set[str]] = {}
        audio_fields = {
            "audio.input_host_api",
            "audio.input_device",
            "audio.output_device",
        }
        if changes.keys() & audio_fields:
            from puripuly_heart.app.services.application_audio_devices import (
                enumerate_audio_devices,
            )
            from puripuly_heart.config.audio_host_api import (
                WINDOWS_WASAPI_COMPATIBILITY_HOST_API,
                WINDOWS_WASAPI_HOST_API,
                normalize_input_host_api,
            )

            devices = await asyncio.to_thread(enumerate_audio_devices, canonical)
            host_apis = set(devices["host_apis"])
            dynamic_choices["audio.input_host_api"] = {""} | host_apis
            if WINDOWS_WASAPI_HOST_API in host_apis:
                dynamic_choices["audio.input_host_api"].add(WINDOWS_WASAPI_COMPATIBILITY_HOST_API)
            host_api = changes.get("audio.input_host_api", canonical.intent.audio.input_host_api)
            actual_host_api = normalize_input_host_api(host_api).actual_host_api
            dynamic_choices["audio.input_device"] = {""} | {
                item["name"]
                for item in devices["microphones"]
                if not actual_host_api or item["host_api"] == actual_host_api
            }
            dynamic_choices["audio.output_device"] = {""} | set(devices["loopback_outputs"])
        if "stt.gpu_device_id" in changes:
            snapshot = getattr(self.gpu(), "snapshot", None)
            dynamic_choices["stt.gpu_device_id"] = {
                str(device.device_id) for device in getattr(snapshot, "devices", ())
            }
        if changes.get("translation.gpu_device_id", "auto") != "auto":
            dynamic_choices["translation.gpu_device_id"] = {
                device.device_id for device in await asyncio.to_thread(gemma_device_choices)
            }
        if "translation.http_extension_id" in changes:
            dynamic_choices["translation.http_extension_id"] = set(_extension_ids(self.application))

        for name, value in changes.items():
            _validate_settings_field(
                name, value, locale_choices=self.locale_choices, choices=dynamic_choices
            )
        if "translation.connection" in changes:
            from puripuly_heart.config.translation_values import (
                TranslationModel,
                supported_translation_connections,
            )

            model = TranslationModel(
                changes.get("translation.model", canonical.intent.translation.model)
            )
            connection = changes["translation.connection"]
            if connection not in {item.value for item in supported_translation_connections(model)}:
                raise InvalidArgumentsError(
                    "unsupported translation model and connection combination"
                )

    async def _apply_fields(self, args: dict) -> object:
        changes = args.get("changes", args)
        if type(changes) is not dict or not changes:
            raise InvalidArgumentsError("settings.apply requires nonempty changes object")
        unsupported = changes.keys() - SETTINGS_FIELDS
        if unsupported:
            raise InvalidArgumentsError("unknown settings fields")
        canonical = self.application.compatibility_settings()
        if canonical is None:
            raise RuntimeError("settings not loaded")
        await self._validate_settings_changes(changes, canonical)
        from puripuly_heart.app.services.settings.settings_application import (
            materialize_immediate_settings_intent,
            materialize_language_selection,
            materialize_prompt_apply_intent,
            materialize_provider_apply_intent,
            translation_selection_snapshot,
        )

        updated = canonical
        translation_order = {
            "translation.model": 0,
            "translation.connection": 1,
            "translation.connection_history": 2,
            "translation.previous_llm_model": 3,
        }
        for key, value in sorted(
            changes.items(),
            key=lambda item: translation_order.get(item[0], -1),
        ):
            if key in IMMEDIATE:
                updated = materialize_immediate_settings_intent(updated, IMMEDIATE[key](value))
            elif key == "audio.output_device":
                updated = materialize_immediate_settings_intent(
                    updated, AudioSettingsIntent((DesktopAudioOutputSettingsIntent(value),))
                )
            elif key in {"audio.input_host_api", "audio.input_device"}:
                updated = materialize_immediate_settings_intent(
                    updated,
                    AudioSettingsIntent(
                        (
                            AudioInputSettingsIntent(
                                changes.get(
                                    "audio.input_host_api", updated.intent.audio.input_host_api
                                ),
                                changes.get(
                                    "audio.input_device", updated.intent.audio.input_device
                                ),
                            ),
                        )
                    ),
                )
            elif key in {
                "translation.model",
                "translation.connection",
                "translation.connection_history",
                "translation.previous_llm_model",
            }:
                selection = translation_selection_snapshot(updated)
                model = TranslationModel(value) if key == "translation.model" else selection.model
                if key == "translation.connection":
                    connection = TranslationConnection(value)
                elif key == "translation.model" and model != selection.model:
                    from puripuly_heart.config.translation_values import (
                        default_translation_connection,
                    )

                    saved = dict(selection.connection_history).get(model)
                    connection = (
                        saved
                        if saved in supported_translation_connections(model)
                        else default_translation_connection(model)
                    )
                else:
                    connection = selection.connection
                if connection not in supported_translation_connections(model):
                    raise InvalidArgumentsError(
                        "unsupported translation model and connection combination"
                    )
                history = dict(selection.connection_history)
                updates = ()
                if key == "translation.connection_history":
                    updates = tuple(
                        (TranslationModel(k), TranslationConnection(v)) for k, v in value.items()
                    )
                    for historic_model, historic_connection in updates:
                        if historic_connection not in supported_translation_connections(
                            historic_model
                        ):
                            raise InvalidArgumentsError(
                                "unsupported translation connection history"
                            )
                    history.update(updates)
                elif key in {"translation.model", "translation.connection"}:
                    updates = ((model, connection),)
                    history[model] = connection
                previous = (
                    (TranslationModel(value) if value is not None else None)
                    if key == "translation.previous_llm_model"
                    else selection.previous_llm_model
                )
                edit = TranslationSelectionEdit(
                    replace(
                        selection,
                        model=model,
                        connection=connection,
                        connection_history=tuple(history.items()),
                        previous_llm_model=previous,
                    ),
                    updates,
                )
                updated = materialize_provider_apply_intent(
                    updated,
                    ProviderApplyIntent((edit,)),
                    materialize_translation=self.settings.materialize_translation,
                )
            elif key == "prompts.value":
                updated = materialize_prompt_apply_intent(updated, PromptApplyIntent(value))
            elif key == "custom_vocabulary":
                updated = materialize_immediate_settings_intent(
                    updated,
                    CustomVocabularySettingsIntent(value["source_language"], tuple(value["terms"])),
                )
            elif key == "osc.connection":
                updated = materialize_immediate_settings_intent(
                    updated,
                    OscConnectionSettingsIntent(
                        value["mode"],
                        value.get("send_port", updated.intent.osc.send_port),
                        value["receive_port"],
                    ),
                )
            elif key == "languages":
                languages = updated.intent.languages
                updated = materialize_language_selection(
                    updated,
                    LanguageSelectionChange(
                        source_code=value.get("source", languages.source_language),
                        secondary_source_code=value.get(
                            "secondary_source", languages.secondary_source_language
                        ),
                        target_code=value.get("target", languages.target_language),
                        secondary_target_code=value.get(
                            "secondary_target", languages.secondary_target_language
                        ),
                        peer_source_code=value.get("peer_source", languages.peer_source_language),
                        peer_target_code=value.get("peer_target", languages.peer_target_language),
                        peer_source_mode=value.get("peer_source_mode", languages.peer_source_mode),
                        recent_source_codes=tuple(languages.recent_source_languages),
                        recent_target_codes=tuple(languages.recent_target_languages),
                    ),
                )
            elif key == "chatbox.source.format":
                updated = materialize_immediate_settings_intent(
                    updated,
                    ChatboxSourceFormatSettingsIntent(
                        value,
                        (
                            updated.intent.osc.chatbox_custom_format
                            if value == DEFAULT_CHATBOX_SOURCE_FORMAT
                            else value
                        ),
                    ),
                )
            elif key == "telemetry.enabled":
                if not isinstance(value, bool):
                    raise InvalidArgumentsError("telemetry.enabled must be boolean")
                updated = self.settings.with_telemetry_enabled(updated, value)
            else:
                if key in {"stt.provider", "peer_stt.provider"}:
                    edit = (SelfSttProviderEdit if key == "stt.provider" else PeerSttProviderEdit)(
                        STTProviderName(normalize_stt_provider(value))
                    )
                elif key == "stt.cloud_free_tier_providers":
                    edit = CloudFreeTierProvidersEdit(
                        tuple(STTProviderName(item) for item in value)
                    )
                else:
                    edit = PROVIDER_EDITS[key](value)
                updated = materialize_provider_apply_intent(
                    updated,
                    ProviderApplyIntent((edit,)),
                    materialize_translation=self.settings.materialize_translation,
                )
        provider_fields = set(PROVIDER_EDITS) | {
            "stt.provider",
            "peer_stt.provider",
            "stt.cloud_free_tier_providers",
            "translation.model",
            "translation.connection",
            "translation.connection_history",
            "translation.previous_llm_model",
        }
        if changes.keys() <= provider_fields:
            return await self.application.apply_providers(updated)
        return await self.application.apply_settings(
            updated,
            provider_requested=bool(changes.keys() & provider_fields),
        )

    async def operation(self, operation_id: str) -> dict:
        return dict(self._get(operation_id).receipt)

    def _get(self, operation_id: str) -> _Operation:
        try:
            return self._operations[operation_id]
        except KeyError:
            raise UnknownOperationError("unknown or expired operation identity") from None

    async def wait(self, operation_id: str, timeout: float | None = None) -> dict:
        operation = self._get(operation_id)
        if operation.task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(operation.task), timeout=timeout)
            except TimeoutError:
                pass
        return dict(operation.receipt)

    def operation_message(self, operation_id: str) -> Message | None:
        return self._get(operation_id).message

    async def abandon(self, operation_id: str) -> None:
        operation = self._get(operation_id)
        if operation.task is not None and not operation.task.done():
            operation.interrupt_requested = True
            operation.task.cancel()
            await asyncio.wait({operation.task})

    async def cancel(self, operation_id: str) -> dict:
        operation = self._get(operation_id)
        if operation.task is None or operation.task.done():
            return dict(operation.receipt)
        if "goals" in operation.receipt:
            run = self.voice_execution.current
            if run is not None and run.task is operation.task:
                self.voice_execution.retire("cancelled")
            return dict(operation.receipt)
        if operation.task.get_name().startswith("control:models.install:"):
            owner = self.provisioning()
            if (
                owner is not None
                and operation.install_started
                and operation.backend in ("cpu", "gpu")
            ):
                await owner.cancel_install(operation.backend)
        elif operation.task.get_name().startswith("control:gemma.prepare:"):
            owner = self.gemma()
            if owner is not None:
                owner.cancel()
        elif operation.task.get_name().startswith(
            ("control:translation.probe:", "control:recognition.probe:", "control:audio.diagnose:")
        ):
            operation.interrupt_requested = True
            if operation.receipt["status"] == "accepted":
                await operation.task
                return dict(operation.receipt)
        else:
            return {**operation.receipt, "cancellation": "unsupported"}
        operation.task.cancel()
        await operation.task
        return dict(operation.receipt)

    def subscribe(
        self,
        *,
        topics: list[str],
        channel: str | None = None,
        include_transcripts: bool = False,
        include_translations: bool = False,
        after: int | None = None,
        cursor_instance_id: str | None = None,
    ) -> AsyncIterator[dict]:
        if channel not in (None, "self", "peer"):
            raise InvalidArgumentsError("unsupported channel")
        for topic in topics:
            if topic not in _EVENT_TOPICS:
                raise InvalidArgumentsError("unsupported event topic")
        return self.events.subscribe(
            topics=topics,
            channel=channel,
            include_transcripts=include_transcripts,
            include_translations=include_translations,
            after=after,
            cursor_instance_id=cursor_instance_id,
        )


def _validate_command_args(command: str, args: dict, *, locale_choices: tuple[str, ...]) -> None:
    if type(args) is not dict:
        raise InvalidArgumentsError("command arguments must be an object")
    if command not in COMMAND_ARGUMENTS:
        raise InvalidArgumentsError("unknown application command")
    if command == "presets.save":
        revision = args.get("slot_revision", 0)
        if (
            "slot" not in args
            or args.keys() - {"slot", "configuration", "slot_revision"}
            or type(args["slot"]) is not int
            or args["slot"] not in PRESET_SLOTS
            or type(args.get("configuration", {})) is not dict
            or type(revision) is not int
            or revision < 0
        ):
            raise InvalidArgumentsError("preset save requires a slot number")
        return
    if command == "presets.rename":
        revision = args.get("slot_revision", 0)
        if (
            args.keys() - {"slot_revision"} != {"slot", "alias"}
            or type(args["slot"]) is not int
            or args["slot"] not in PRESET_SLOTS
            or type(args["alias"]) is not str
            or type(revision) is not int
            or revision < 0
        ):
            raise InvalidArgumentsError("preset rename requires a slot number and alias")
        return
    if command == "presets.apply":
        selector = args.get("selector")
        revision = args.get("slot_revision", 0)
        if (
            args.keys() - {"selector", "slot_revision"}
            or not (
                (type(selector) is int and selector in PRESET_SLOTS)
                or (type(selector) is str and 1 <= len(selector) <= 128)
            )
            or type(revision) is not int
            or revision < 0
        ):
            raise InvalidArgumentsError("preset apply requires a slot number or exact alias")
        return
    if command == "settings.apply":
        if "changes" in args:
            if args.keys() != {"changes"}:
                raise InvalidArgumentsError("settings changes cannot be mixed with direct fields")
            changes = args["changes"]
            if type(changes) is not dict or not changes:
                raise InvalidArgumentsError("settings.apply requires a nonempty changes object")
        else:
            changes = args
            if not changes:
                raise InvalidArgumentsError("settings.apply requires changes")
        if changes.keys() - SETTINGS_FIELDS:
            raise InvalidArgumentsError("unknown settings field")
        for name, value in changes.items():
            _validate_settings_field(name, value, locale_choices=locale_choices)
        return
    if command == "provider.apply":
        if "channel" in args:
            if args.keys() != {"channel", "provider"}:
                raise InvalidArgumentsError(
                    "channel provider selection requires channel and provider only"
                )
            if type(args["channel"]) is not str or args["channel"] not in {
                "self",
                "peer",
                "both",
            }:
                raise InvalidArgumentsError("invalid provider channel")
            _validate_stt_provider(args["provider"])
            return
        if not args or args.keys() - {"self", "peer"}:
            raise InvalidArgumentsError("provider.apply requires self and/or peer provider values")
        for provider in args.values():
            _validate_stt_provider(provider)
        return

    allowed = COMMAND_ARGUMENTS[command].keys()
    if args.keys() - allowed:
        raise InvalidArgumentsError("unknown command arguments")
    required = {
        "capture.set": {"channel", "enabled"},
        "voice_input.set": {"enabled"},
        "translation.set": {"enabled"},
        "recognition.probe": {"channel"},
        "text.submit": {"text"},
        "audio.test": {"enabled"},
        "audio.target.set": {"value"},
        "secrets.set": {"name", "value"},
        "secrets.delete": {"name"},
        "secrets.verify": {"name", "value"},
        "overlay.set": {"enabled"},
        "overlay.lock": {"locked"},
        "overlay.size": {"preset"},
        "overlay.calibrate": {"action"},
        "auth.login": {"provider"},
        "auth.logout": {"provider"},
        "models.download": {"model_id"},
        "models.import": {"model_id", "directory"},
        "models.delete": {"model_id"},
    }.get(command, set())
    if required - args.keys():
        raise InvalidArgumentsError("missing command arguments")
    if command in {"models.download", "models.import", "models.delete", "models.cancel"}:
        if "model_id" in args and (type(args["model_id"]) is not str or not args["model_id"]):
            raise InvalidArgumentsError("model_id must be a non-empty string")
    if command == "models.download" and args.get("source", "auto") not in {
        "auto",
        "huggingface",
        "modelscope",
        "hf-mirror",
    }:
        raise InvalidArgumentsError("unsupported model source")
    if command == "models.import" and (
        type(args["directory"]) is not str or not args["directory"].strip()
    ):
        raise InvalidArgumentsError("directory must be a non-empty string")

    if command == "translation.probe" and "channel" in args:
        if type(args["channel"]) is not str or args["channel"] not in {"self", "peer"}:
            raise InvalidArgumentsError("channel must be self or peer")
    if command == "recognition.probe":
        if type(args["channel"]) is not str or args["channel"] not in {"self", "peer"}:
            raise InvalidArgumentsError("channel must be self or peer")
    if command == "capture.set":
        if type(args["channel"]) is not str or args["channel"] not in {"self", "peer"}:
            raise InvalidArgumentsError("channel must be self or peer")
        if type(args["enabled"]) is not bool:
            raise InvalidArgumentsError("enabled must be a boolean")
        accept_terms = args.get("accept_terms", False)
        if type(accept_terms) is not bool:
            raise InvalidArgumentsError("accept_terms must be a boolean")
        if accept_terms and (args["channel"] != "peer" or not args["enabled"]):
            raise InvalidArgumentsError("accept_terms is only valid when enabling peer capture")
    elif command in {"translation.set", "audio.test", "overlay.set", "voice_input.set"}:
        if type(args["enabled"]) is not bool:
            raise InvalidArgumentsError("enabled must be a boolean")
        if command == "voice_input.set" and args.get("hand", "left") not in ("left", "right"):
            raise InvalidArgumentsError("hand must be left or right")
    elif command == "overlay.lock":
        if type(args["locked"]) is not bool:
            raise InvalidArgumentsError("locked must be a boolean")
    elif command == "text.submit":
        if type(args["text"]) is not str or not args["text"].strip():
            raise InvalidArgumentsError("text must be a non-empty string")
    elif command == "audio.target.set":
        if type(args["value"]) is not str or not args["value"]:
            raise InvalidArgumentsError("audio target value must be a non-empty string")
    elif command in {"secrets.set", "secrets.verify"}:
        if type(args["name"]) is not str or not args["name"]:
            raise InvalidArgumentsError("secret name must be a non-empty string")
        if type(args["value"]) is not str or not args["value"]:
            raise InvalidArgumentsError("secret value must be a non-empty string")
    elif command == "secrets.delete":
        if type(args["name"]) is not str or not args["name"]:
            raise InvalidArgumentsError("secret name must be a non-empty string")
    elif command == "overlay.size":
        from puripuly_heart.config.desktop_overlay_values import (
            DESKTOP_FLET_SIZE_PRESET_ORDER,
        )

        if type(args["preset"]) is not str or args["preset"] not in DESKTOP_FLET_SIZE_PRESET_ORDER:
            raise InvalidArgumentsError("unsupported overlay size preset")
    elif command in {"models.install", "models.prepare", "models.cancel", "models.retry"}:
        backend = args.get("backend", "cpu" if command == "models.prepare" else "gpu")
        if type(backend) is not str or backend not in MODEL_BACKENDS:
            raise InvalidArgumentsError("unsupported model backend")
        if command == "models.retry" and backend != "gpu":
            raise InvalidArgumentsError("only GPU activation retry is supported")
        if command == "models.install" and "model_ids" in args:
            model_ids = args["model_ids"]
            if (
                type(model_ids) is not list
                or any(type(model_id) is not str or not model_id for model_id in model_ids)
                or len(set(model_ids)) != len(model_ids)
            ):
                raise InvalidArgumentsError("model_ids must be a list of unique non-empty strings")
        if command == "models.prepare" and (
            "verify_checksums" in args and type(args["verify_checksums"]) is not bool
        ):
            raise InvalidArgumentsError("verify_checksums must be a boolean")
    elif command in {"auth.login", "auth.logout"}:
        provider = args["provider"]
        if type(provider) is not str or provider not in {"qq", "discord", "openrouter", "chatgpt"}:
            raise InvalidArgumentsError("unsupported account provider")
        if command == "auth.login":
            _validate_auth_login_args(args, provider)
    elif command == "overlay.calibrate":
        _validate_calibration_args(args)


def _validate_auth_login_args(args: dict, provider: str) -> None:
    open_browser = args.get("open_browser", False)
    if type(open_browser) is not bool:
        raise InvalidArgumentsError("open_browser must be a boolean")
    if provider == "qq":
        if args.keys() - {
            "provider",
            "qq_identity",
            "credential",
            "open_browser",
        }:
            raise InvalidArgumentsError("QQ login has unsupported arguments")
        if (
            type(args.get("qq_identity")) is not str
            or not args["qq_identity"]
            or type(args.get("credential")) is not str
            or not args["credential"]
        ):
            raise InvalidArgumentsError("QQ identity and credential are required")
        if open_browser:
            raise InvalidArgumentsError("QQ login does not support browser opening")
        return
    if type(args.get("key_only", False)) is not bool:
        raise InvalidArgumentsError("key_only must be a boolean")
    if args.keys() - {
        "provider",
        "open_browser",
        *(("key_only",) if provider == "openrouter" else ()),
    }:
        raise InvalidArgumentsError("OAuth login has unsupported arguments")


def _chatgpt_status(application: object, retain: Callable[..., dict]) -> dict:
    snapshot_provider = getattr(application, "chatgpt_account_snapshot", None)
    if not callable(snapshot_provider):
        return {
            "signed_in": None,
            "in_progress": None,
            "sign_in_required": None,
            "availability": "unavailable",
        }
    snapshot = snapshot_provider()
    required = getattr(application, "chatgpt_sign_in_required", None)
    diagnostics = snapshot.diagnostics
    evidence = (
        retain(diagnostics, disposition="degraded", severity="warning")
        if diagnostics is not None
        else None
    )
    return {
        "signed_in": snapshot.signed_in,
        "in_progress": snapshot.in_progress,
        "sign_in_required": required(snapshot=snapshot) if callable(required) else None,
        "diagnostics": evidence,
        "diagnostic_id": evidence["diagnostic_id"] if evidence is not None else None,
    }


def _validate_calibration_args(args: dict) -> None:
    from puripuly_heart.config.overlay_calibration import (
        OVERLAY_CALIBRATION_ANCHORS,
    )

    action = args["action"]
    if type(action) is not str or action not in {"begin", "change", "apply", "cancel"}:
        raise InvalidArgumentsError("unsupported overlay calibration action")
    if action != "change":
        if args.keys() != {"action"}:
            raise InvalidArgumentsError("calibration field and value only apply to change")
        return
    if args.keys() != {"action", "field", "value"}:
        raise InvalidArgumentsError("calibration change requires field and value only")
    field = args["field"]
    value = args["value"]
    if type(field) is not str:
        raise InvalidArgumentsError("calibration field must be a string")
    if field == "anchor":
        if type(value) is not str or value not in OVERLAY_CALIBRATION_ANCHORS:
            raise InvalidArgumentsError("unsupported calibration anchor")
        return
    if field not in {"offset_x", "offset_y", "distance", "text_scale", "background_alpha"}:
        raise InvalidArgumentsError("unsupported calibration field")
    if type(value) not in (int, float) or not math.isfinite(value):
        raise InvalidArgumentsError("calibration value must be a finite number")
    if field in {"distance", "text_scale"} and value <= 0:
        raise InvalidArgumentsError(f"{field} must be greater than zero")
    if field == "background_alpha" and not 0 <= value <= 1:
        raise InvalidArgumentsError("background_alpha must be between zero and one")


def _validate_stt_provider(value: object) -> None:
    if type(value) is not str or normalize_stt_provider(value) not in {
        item.value for item in STTProviderName
    }:
        raise InvalidArgumentsError("unsupported STT provider")


def _supported_language_codes() -> frozenset[str]:
    from puripuly_heart.core.language import SUPPORTED_LANGUAGES

    return frozenset(SUPPORTED_LANGUAGES)


def _valid_json_value(value: object) -> bool:
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_valid_json_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _valid_json_value(item) for key, item in value.items())
    return False


def _validate_settings_field(
    name: str,
    value: object,
    *,
    locale_choices: tuple[str, ...],
    choices: dict[str, set[str]] | None = None,
) -> None:
    if name not in SETTINGS_FIELDS:
        raise InvalidArgumentsError("unknown settings field")
    if name in BOOLEAN_FIELDS:
        valid = type(value) is bool
    elif name in NUMBER_FIELDS:
        valid = type(value) in (int, float) and math.isfinite(value)
    elif name in INTEGER_FIELDS:
        valid = type(value) is int and value >= 0
    elif name in OBJECT_FIELDS:
        valid = type(value) is dict
    elif name in LIST_FIELDS:
        valid = type(value) is list and all(type(item) is str for item in value)
    elif name in OPTIONAL_STRING_FIELDS:
        valid = value is None or type(value) is str
    else:
        valid = type(value) is str
    if not valid:
        raise InvalidArgumentsError("settings field has an invalid value type")

    from puripuly_heart.config.desktop_overlay_values import (
        DESKTOP_FLET_SIZE_PRESET_ORDER,
    )
    from puripuly_heart.config.provider_values import (
        CLOUD_FREE_TIER_STT_PROVIDERS,
        QwenRegion,
        normalize_local_llm_base_url,
    )
    from puripuly_heart.config.resolved import (
        OVERLAY_TARGETS,
        is_valid_vad_onset_threshold,
    )
    from puripuly_heart.config.translation_values import (
        TranslationConnection,
        TranslationModel,
        supported_translation_connections,
    )

    language_codes = _supported_language_codes()
    if name == "locale":
        valid = value in locale_choices
    elif name in {"stt.provider", "peer_stt.provider"}:
        valid = normalize_stt_provider(value) in {item.value for item in STTProviderName}
    elif name == "stt.cloud_free_tier_providers":
        allowed = {item.value for item in CLOUD_FREE_TIER_STT_PROVIDERS}
        valid = bool(value) and len(value) == len(set(value)) and set(value) <= allowed
    elif name == "stt.custom.realtime_profile":
        valid = value in CUSTOM_STT_REALTIME_PROFILES
    elif name in {"translation.self_voice_route", "translation.peer_voice_route"}:
        valid = value in VOICE_TRANSLATION_ROUTES
    elif name == "translation.model":
        valid = value in {item.value for item in TranslationModel}
    elif name == "translation.connection":
        valid = value in {item.value for item in TranslationConnection}
    elif name == "translation.previous_llm_model":
        valid = value is None or value in {item.value for item in TranslationModel}
    elif name == "translation.connection_history":
        valid = all(
            type(model) is str
            and type(connection) is str
            and model in {item.value for item in TranslationModel}
            and connection
            in {item.value for item in supported_translation_connections(TranslationModel(model))}
            for model, connection in value.items()
        )
    elif name == "translation.qwen.region":
        valid = value in {item.value for item in QwenRegion}
    elif name in {"translation.qwen.beijing.api_host", "translation.qwen.singapore.api_host"}:
        from puripuly_heart.config.alibaba_connection import workspace_api_host_region

        parsed = workspace_api_host_region(value)
        valid = value == "" or (parsed is not None and parsed[0] == name.split(".")[2])
    elif name == "overlay.target":
        valid = value in OVERLAY_TARGETS
    elif name == "photo.route":
        valid = value in PHOTO_ROUTES
    elif name == "photo.coordinates":
        valid = value in PHOTO_COORDINATES
    elif name in {"photo.base_url", "photo.extra_body_json"}:
        try:
            if name == "photo.base_url":
                photo_endpoint(value)
            else:
                parse_photo_extra_body(value)
        except ValueError:
            valid = False
    elif name == "overlay.desktop_size":
        valid = value in DESKTOP_FLET_SIZE_PRESET_ORDER
    elif name == "overlay.background_alpha":
        valid = 0 <= value <= 1
    elif name in {"self_vad.speech_threshold", "peer_vad.speech_threshold"}:
        valid = is_valid_vad_onset_threshold(value)
    elif name == "peer_expected_languages":
        valid = all(item in language_codes for item in value)
    elif name == "languages":
        language_fields = {
            "source",
            "secondary_source",
            "target",
            "secondary_target",
            "peer_source",
            "peer_target",
            "peer_source_mode",
        }
        valid = bool(value) and not value.keys() - language_fields
        if valid:
            for field, code in value.items():
                if type(code) is not str:
                    valid = False
                    break
                if field == "peer_source_mode":
                    if code not in {"manual", "auto"}:
                        valid = False
                        break
                elif field in {
                    "secondary_source",
                    "secondary_target",
                    "peer_source",
                    "peer_target",
                }:
                    if code != "" and code not in language_codes:
                        valid = False
                        break
                elif code not in language_codes:
                    valid = False
                    break
    elif name == "custom_vocabulary":
        from puripuly_heart.config.provider_values import MAX_CUSTOM_VOCAB_TERMS

        valid = (
            value.keys() == {"source_language", "terms"}
            and type(value.get("source_language")) is str
            and value["source_language"] in language_codes
            and type(value.get("terms")) is list
            and len(value["terms"]) <= MAX_CUSTOM_VOCAB_TERMS
            and all(type(term) is str for term in value["terms"])
        )
    elif name == "chatbox.source.format":
        valid = valid_chatbox_source_format(value)
    elif name == "osc.connection":
        from puripuly_heart.app.ports.osc_control import OSC_CONNECTION_MODES

        valid = (
            value.keys()
            in (
                {"mode", "receive_port"},
                {"mode", "send_port", "receive_port"},
            )
            and type(value.get("mode")) is str
            and value["mode"] in OSC_CONNECTION_MODES
            and type(value.get("receive_port")) is int
            and 1 <= value["receive_port"] <= 65535
            and (
                "send_port" not in value
                or (type(value["send_port"]) is int and 1 <= value["send_port"] <= 65535)
            )
        )
    elif name == "local_llm.base_url":
        valid = bool(value)
        if valid:
            try:
                normalize_local_llm_base_url(value)
            except ValueError as exc:
                raise InvalidArgumentsError("unsupported local LLM URL") from exc
    elif name == "local_llm.model":
        valid = bool(value)
    elif name in {"local_llm.extra_body_json", "stt.custom.extra_json"}:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            valid = False
        else:
            valid = type(parsed) is dict and _valid_json_value(parsed)
    elif name == "translation.http_extension_id":
        valid = value == "" or choices is None or value in choices.get(name, set())
    elif name in {"stt.gpu_device_id", "translation.gpu_device_id"}:
        valid = (
            value == "auto"
            or choices is None
            or value in choices.get(name, set())
            or value.removeprefix("vulkan:") in choices.get(name, set())
        )
    elif name in {"audio.input_host_api", "audio.input_device", "audio.output_device"}:
        valid = choices is None or value in choices.get(name, set())
    if not valid:
        raise InvalidArgumentsError("unsupported settings field value")


def _string(args: dict, key: str) -> str:
    value = args[key]
    if not isinstance(value, str):
        raise InvalidArgumentsError(f"{key} must be a string")
    return value


def _boolean(args: dict, key: str) -> bool:
    value = args[key]
    if not isinstance(value, bool):
        raise InvalidArgumentsError(f"{key} must be a boolean")
    return value


def _transaction_status(result: TransactionResult) -> str:
    status = result.status
    if status == "settings_commit_success_runtime_applied":
        return "applied"
    if status == "settings_commit_success_runtime_degraded":
        return "degraded"
    if status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_INTERRUPTED:
        return "interrupted"
    if status.startswith("settings_commit_failed") or status == "secret_write_failed":
        return "persistence_failed"
    return "failed"
