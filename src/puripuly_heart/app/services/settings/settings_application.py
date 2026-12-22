from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace

from puripuly_heart.app.language_selection import (
    LanguageSelectionChange,
    unify_recent_language_codes,
)
from puripuly_heart.app.ports.runtime_apply import RuntimeApplyPort, RuntimeApplyRequest
from puripuly_heart.app.ports.settings_runtime_effects import SettingsRuntimeEffectsPort
from puripuly_heart.app.ports.settings_view import (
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
    OscConnectionSettingsIntent,
    OverlayCalibrationSettingsIntent,
    OverlayCalibrationSnapshot,
    OverlayPeerOriginalSettingsIntent,
    OverlaySettingsSnapshot,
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
    PhotoGeminiFallbackSettingsIntent,
    PhotoRouteSettingsIntent,
    PhotoServerSettingsIntent,
    PromptApplyIntent,
    PromptSettingsSnapshot,
    ProviderApplyIntent,
    ProviderSettingsSnapshot,
    ProviderVerificationSnapshot,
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
from puripuly_heart.app.ports.ui_models import (
    OscControlPresentationName,
    OscControlPresentationState,
)
from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.services.osc.state_publisher import OscCanonicalState
from puripuly_heart.app.services.provider.provider_runtime_apply import (
    NoopRuntimeApply,
    OverlayOscOutputRuntimeApplyAdapter,
    ProviderRuntimeApplyAdapter,
    ProviderRuntimeApplyPlan,
    ProviderRuntimeOwner,
    SttLanguageAudioRuntimeApplyAdapter,
    UiPromptClipboardStateRuntimeApplyAdapter,
    _exception_code,
    _overlay_osc_output_runtime_degraded_transaction_result,
    _overlay_osc_output_save_failed_transaction_result,
    _runtime_apply_result_as_degraded_transaction,
    _settings_mutation_diagnostics,
    _stt_language_audio_runtime_degraded_transaction_result,
    _stt_language_audio_runtime_unavailable_result,
    _stt_language_audio_save_failed_transaction_result,
    _ui_prompt_clipboard_state_runtime_degraded_transaction_result,
    _ui_prompt_clipboard_state_save_failed_transaction_result,
)
from puripuly_heart.config.alibaba_connection import normalize_api_host
from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.config.prompts import (
    normalize_system_prompt_override,
    resolve_system_prompt,
)
from puripuly_heart.config.provider_values import (
    LLMProviderName,
    OpenRouterCredentialSource,
    OpenRouterSelectionAlias,
    QwenRegion,
    STTProviderName,
    normalize_cloud_free_tier_providers,
    parse_openrouter_llm_model,
)
from puripuly_heart.config.resolved import (
    VAD_ONSET_MAX,
    VAD_ONSET_MIN,
    is_valid_vad_onset_threshold,
)
from puripuly_heart.config.settings_vnext.preset_projection import preset_configuration_equal
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    DesktopFletOverlayPositionIntent,
    ProviderVerificationEntry,
    TranslationIntent,
)
from puripuly_heart.config.translation_values import (
    TranslationConnection,
    TranslationModel,
    provider_llm_for_translation,
)
from puripuly_heart.config.voice_routing import (
    self_secondary_source_language_codes,
    with_self_voice_route,
)
from puripuly_heart.core.http_extensions import LoadedHttpExtension
from puripuly_heart.core.messages import (
    RUNTIME_APPLY_STATUS_APPLIED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_FAILED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_INTERRUPTED,
    ErrorDiagnostics,
    TransactionResult,
)

from .settings_mutation import (
    OverlayOscOutputSettingsMutation,
    SettingsMutationCommand,
    SettingsMutationInterrupted,
    SettingsMutationService,
    SttLanguageAudioSettingsMutation,
    UiPromptClipboardStateSettingsMutation,
)
from .settings_mutation_legacy import (
    apply_settings_path_patch,
    build_overlay_osc_output_settings_path_patch,
    settings_path_mutation_validator_for_command,
)
from .settings_projection import SettingsProjectionOwner
from .settings_transaction_result import (
    SettingsTransactionResultOwner,
)


class StrictSettingsSaveFailed(Exception):
    def __init__(self, diagnostics: ErrorDiagnostics) -> None:
        self.diagnostics = diagnostics
        super().__init__("Settings persistence failed")


SettingsMutationServiceProvider = Callable[[], SettingsMutationService | None]
SettingsPredicate = Callable[[AppSettingsVNext, AppSettingsVNext], bool]


def _settings_mutation_committed(result: TransactionResult) -> bool:
    return result.status in {
        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
        TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_INTERRUPTED,
    }


def _copy_runtime_only_ui_state(source: object, target: object) -> object:
    return target


def _active_prompt_key(settings: AppSettingsVNext) -> str:
    provider = provider_llm_for_translation(
        settings.intent.translation.model,
        settings.intent.translation.connection,
    )
    if provider == "chatgpt":
        return "openai"
    if provider in {
        "openrouter",
        "openai",
        "deepseek",
        "local_llm",
        "managed_gemma",
        "index_translate",
    }:
        return provider
    return "qwen"


def _translation_model(value: object) -> TranslationModel:
    return value if isinstance(value, TranslationModel) else TranslationModel(str(value))


def _translation_connection(value: object) -> TranslationConnection:
    return value if isinstance(value, TranslationConnection) else TranslationConnection(str(value))


def _optional_translation_model(value: object) -> TranslationModel | None:
    if value is None or value == "":
        return None
    return _translation_model(value)


def _openrouter_selection_alias(value: object) -> OpenRouterSelectionAlias | None:
    if value is None or value == "":
        return None
    return (
        value
        if isinstance(value, OpenRouterSelectionAlias)
        else OpenRouterSelectionAlias(str(value))
    )


def _verified(entry: object) -> bool:
    return getattr(entry, "status", None) == "verified"


def _dedicated_api_host(regional: object) -> str:
    if getattr(regional, "endpoint_mode", None) != "workspace_dedicated":
        return ""
    return str(getattr(regional, "api_host", ""))


def _snapshot_settings(settings: object) -> AppSettingsVNext:
    if not isinstance(settings, AppSettingsVNext):
        raise TypeError("settings snapshots require AppSettingsVNext")
    return settings


def _translation_selection_snapshot(translation: TranslationIntent) -> TranslationSelectionSnapshot:
    return TranslationSelectionSnapshot(
        model=_translation_model(translation.model),
        connection=_translation_connection(translation.connection),
        connection_history=tuple(
            (_translation_model(model), _translation_connection(connection))
            for model, connection in translation.connection_history.items()
        ),
        http_extension_id=translation.http_extension_id,
        previous_llm_model=_optional_translation_model(translation.previous_llm_model),
        gpu_device_id=translation.gpu_device_id,
    )


def translation_selection_snapshot(settings: object) -> TranslationSelectionSnapshot:
    return _translation_selection_snapshot(_snapshot_settings(settings).intent.translation)


def provider_settings_snapshot(settings: object) -> ProviderSettingsSnapshot:
    settings = _snapshot_settings(settings)
    intent = settings.intent
    translation = intent.translation
    verification = settings.state.provider_verification
    return ProviderSettingsSnapshot(
        stt_provider=STTProviderName(intent.stt.provider),
        peer_stt_provider=STTProviderName(intent.peer_stt.provider),
        self_voice_route=translation.self_voice_route,
        peer_voice_route=translation.peer_voice_route,
        cloud_free_tier_providers=normalize_cloud_free_tier_providers(
            intent.stt.cloud_free_tier_providers
        ),
        soniox_speaker_diarization_enabled=intent.stt.soniox.enable_speaker_diarization,
        scribe_speaker_diarization_enabled=(
            intent.stt.elevenlabs_scribe.enable_speaker_diarization
        ),
        llm_provider=LLMProviderName(
            provider_llm_for_translation(translation.model, translation.connection)
        ),
        translation=_translation_selection_snapshot(translation),
        stt_gpu_device_id=intent.stt.gpu_device_id,
        qwen_region=QwenRegion(intent.translation.qwen.region),
        local_llm_base_url=intent.local_llm.base_url,
        local_llm_model=intent.local_llm.model,
        local_llm_extra_body_json=json.dumps(
            intent.local_llm.extra_body,
            ensure_ascii=False,
            indent=2,
        ),
        custom_stt_mode=intent.stt.custom.mode,
        custom_stt_compatibility=intent.stt.custom.compatibility,
        custom_stt_realtime_profile=intent.stt.custom.realtime_profile,
        custom_stt_endpoint=intent.stt.custom.endpoint,
        custom_stt_model=intent.stt.custom.model,
        custom_stt_extra_json=json.dumps(
            intent.stt.custom.extra,
            ensure_ascii=False,
            indent=2,
        ),
        openrouter_llm_model=parse_openrouter_llm_model(translation.openrouter_model),
        openrouter_selected_source=OpenRouterCredentialSource(
            translation.openrouter_selected_source
        ),
        openrouter_selection_alias=_openrouter_selection_alias(
            translation.openrouter_selection_alias
        ),
        verified=ProviderVerificationSnapshot(
            deepgram=_verified(verification.deepgram),
            gemini=_verified(verification.gemini),
            elevenlabs_scribe=_verified(verification.elevenlabs_scribe),
            soniox=_verified(verification.soniox),
            openrouter=_verified(verification.openrouter),
            openai=(
                _verified(verification.openai)
                and verification.openai.provider == "openai"
                and verification.openai.secret_key == "openai_api_key"
                and verification.openai.verifier_context.get("model") == "gpt-6-luna"
            ),
            deepseek=_verified(verification.deepseek),
            alibaba_beijing=_verified(verification.alibaba_beijing),
            alibaba_singapore=_verified(verification.alibaba_singapore),
        ),
        qwen_api_host_beijing=_dedicated_api_host(translation.qwen.beijing),
        qwen_api_host_singapore=_dedicated_api_host(translation.qwen.singapore),
    )


def general_settings_snapshot(settings: object) -> GeneralSettingsSnapshot:
    intent = _snapshot_settings(settings).intent
    return GeneralSettingsSnapshot(
        locale=intent.ui.locale,
        effective_peer_source_language=intent.languages.effective_peer_source,
        input_host_api=intent.audio.input_host_api,
        input_device=intent.audio.input_device,
        output_device=intent.desktop_audio.output_device,
        self_vad_speech_threshold=intent.stt.vad_speech_threshold,
        peer_vad_speech_threshold=intent.desktop_audio.vad_speech_threshold,
        peer_vad_hangover_ms=intent.desktop_audio.vad_hangover_ms,
        peer_vad_pre_roll_ms=intent.desktop_audio.vad_pre_roll_ms,
        osc_connection_mode=intent.osc.connection_mode,
        osc_port=intent.osc.port,
        osc_send_port=intent.osc.send_port,
        osc_receive_port=intent.osc.receive_port,
        vrc_mic_intercept=intent.osc.vrc_mic_intercept,
        chatbox_include_source=intent.osc.chatbox_include_source,
        activation_notice_enabled=intent.osc.activation_notice_enabled,
        clipboard_auto_translate_enabled=intent.clipboard.auto_translate_enabled,
        telemetry_enabled=intent.telemetry.enabled,
        peer_expected_languages=tuple(intent.languages.peer_expected_languages),
        photo_enabled=intent.photo.enabled,
        photo_route=intent.photo.route,
        photo_gemini_fallback=intent.photo.gemini_fallback,
        photo_delete_translated=intent.photo.delete_translated,
        photo_base_url=intent.photo.base_url,
        photo_model=intent.photo.model,
        photo_extra_body_json=json.dumps(intent.photo.extra_body, ensure_ascii=False, indent=2),
        photo_coordinates=intent.photo.coordinates,
        chatbox_source_format=intent.osc.chatbox_source_format,
        chatbox_custom_format=intent.osc.chatbox_custom_format,
        japanese_furigana=intent.readings.japanese_furigana,
        korean_romanization=intent.readings.korean_romanization,
        mandarin_pinyin=intent.readings.mandarin_pinyin,
        voice_input_enabled=intent.voice_input.enabled,
        voice_input_hand=intent.voice_input.hand,
        voice_input_sound_volume=intent.voice_input.sound_volume,
        voice_input_sound_muted=intent.voice_input.sound_muted,
        voice_input_haptics=intent.voice_input.haptics,
        voice_input_guide_seen=intent.voice_input.guide_seen,
    )


def prompt_settings_snapshot(settings: object) -> PromptSettingsSnapshot:
    settings = _snapshot_settings(settings)
    intent = settings.intent
    source_language = intent.languages.source_language
    return PromptSettingsSnapshot(
        active_provider_key=_active_prompt_key(settings),
        source_language=source_language,
        system_prompt=resolve_system_prompt(intent.prompts.system_prompt_override),
        custom_vocabulary_enabled=intent.stt.custom_vocabulary_enabled,
        custom_vocabulary_terms=tuple(intent.stt.custom_terms.get(source_language, ())),
        custom_vocabulary_other_languages_have_terms=any(
            bool(terms)
            for language, terms in intent.stt.custom_terms.items()
            if language != source_language
        ),
    )


def overlay_settings_snapshot(settings: object) -> OverlaySettingsSnapshot:
    intent = _snapshot_settings(settings).intent
    calibration = intent.overlay.calibration
    return OverlaySettingsSnapshot(
        target=intent.overlay.target,
        show_translation=intent.overlay.show_translation,
        show_peer_original=intent.overlay.show_peer_original,
        vr_compatibility_mode=intent.overlay.vr_compatibility_mode,
        desktop_size_preset=intent.overlay.desktop_flet.size_preset,
        desktop_background_alpha=intent.overlay.desktop_flet.visual.background_alpha,
        desktop_swap_caption_languages=intent.overlay.desktop_flet.swap_caption_languages,
        calibration=OverlayCalibrationSnapshot(
            anchor=calibration.anchor,
            distance=calibration.distance,
            offset_x=calibration.offset_x,
            offset_y=calibration.offset_y,
            text_scale=calibration.text_scale,
        ),
    )


def settings_view_surface_snapshots(
    settings: object,
) -> tuple[
    ProviderSettingsSnapshot,
    GeneralSettingsSnapshot,
    PromptSettingsSnapshot,
    OverlaySettingsSnapshot,
]:
    return (
        provider_settings_snapshot(settings),
        general_settings_snapshot(settings),
        prompt_settings_snapshot(settings),
        overlay_settings_snapshot(settings),
    )


def osc_control_presentation_state(
    settings: object,
    *,
    canonical_state: OscCanonicalState,
    changed_control: OscControlPresentationName,
    self_capture_effective: bool | None = None,
) -> OscControlPresentationState:
    if not isinstance(settings, AppSettingsVNext):
        raise TypeError("OSC presentation requires AppSettingsVNext")
    intent = settings.intent
    translation = intent.translation
    source_language = intent.languages.source_language
    return OscControlPresentationState(
        changed_control=changed_control,
        self_capture=(
            canonical_state.self_capture
            if self_capture_effective is None
            else bool(self_capture_effective)
        ),
        peer_capture=canonical_state.peer_capture,
        translation=canonical_state.translation,
        captions=canonical_state.captions,
        peer_source_mode=intent.languages.peer_source_mode,
        self_secondary_source_language=intent.languages.secondary_source_language,
        self_secondary_source_language_codes=tuple(
            sorted(self_secondary_source_language_codes(settings))
        ),
        mute_sync=canonical_state.mute_sync,
        chatbox_source=canonical_state.chatbox_source,
        self_source_language=canonical_state.self_source_language,
        self_target_language=canonical_state.self_target_language,
        self_secondary_target_language=canonical_state.self_secondary_target_language,
        peer_source_language=intent.languages.peer_source_language,
        peer_target_language=intent.languages.peer_target_language,
        self_asr=canonical_state.self_asr,
        peer_asr=canonical_state.peer_asr,
        self_asr_setting=intent.stt.provider,
        peer_asr_setting=intent.peer_stt.provider,
        custom_stt_mode=intent.stt.custom.mode,
        custom_stt_compatibility=intent.stt.custom.compatibility,
        custom_vocabulary_enabled=bool(intent.stt.custom_vocabulary_enabled),
        custom_vocabulary_terms=tuple(intent.stt.custom_terms.get(source_language, ())),
        custom_vocabulary_other_languages_have_terms=any(
            bool(terms)
            for language, terms in intent.stt.custom_terms.items()
            if language != source_language
        ),
        llm_provider=provider_llm_for_translation(translation.model, translation.connection),
        openrouter_llm_model=translation.openrouter_model,
        openrouter_selected_source=translation.openrouter_selected_source,
        openrouter_selection_alias=translation.openrouter_selection_alias,
        translation_model=translation.model,
        translation_connection=translation.connection,
        translation_connection_history=tuple(
            sorted(
                (str(model), str(connection))
                for model, connection in translation.connection_history.items()
            )
        ),
        translation_http_extension_id=translation.http_extension_id,
        translation_previous_model=translation.previous_llm_model,
    )


def _with_intent(settings: AppSettingsVNext, **changes: object) -> AppSettingsVNext:
    return replace(settings, intent=replace(settings.intent, **changes))


def _with_qwen_api_host(
    settings: AppSettingsVNext,
    region: str,
    api_host: str,
) -> AppSettingsVNext:
    qwen = settings.intent.translation.qwen
    regional = getattr(qwen, region)
    host = normalize_api_host(api_host, region)
    mode = "workspace_dedicated" if host else "legacy_shared"
    if mode == regional.endpoint_mode and (mode == "legacy_shared" or host == regional.api_host):
        return settings
    updated = _with_intent(
        settings,
        translation=replace(
            settings.intent.translation,
            qwen=replace(
                qwen,
                **{
                    region: replace(
                        regional,
                        endpoint_mode=mode,
                        api_host=host,
                        revision=regional.revision + 1,
                    )
                },
            ),
        ),
    )
    return replace(
        updated,
        state=replace(
            updated.state,
            provider_verification=replace(
                updated.state.provider_verification,
                **{f"alibaba_{region}": ProviderVerificationEntry(status="unknown")},
            ),
        ),
    )


def materialize_immediate_settings_intent(
    current: object,
    intent: ImmediateSettingsIntent,
) -> object:
    if not isinstance(current, AppSettingsVNext):
        raise TypeError("immediate settings intents require AppSettingsVNext")
    updated = current
    if isinstance(intent, LocaleSettingsIntent):
        updated = _with_intent(updated, ui=replace(updated.intent.ui, locale=intent.locale))
    elif isinstance(intent, AudioSettingsIntent):
        for change in intent.changes:
            if isinstance(change, AudioInputSettingsIntent):
                updated = _with_intent(
                    updated,
                    audio=replace(
                        updated.intent.audio,
                        input_host_api=change.input_host_api,
                        input_device=change.input_device,
                    ),
                )
            elif isinstance(change, DesktopAudioOutputSettingsIntent):
                updated = _with_intent(
                    updated,
                    desktop_audio=replace(
                        updated.intent.desktop_audio,
                        output_device=change.output_device,
                    ),
                )
    elif isinstance(intent, SelfVadSettingsIntent):
        if not is_valid_vad_onset_threshold(intent.speech_threshold):
            raise ValueError(
                f"self VAD speech threshold must be in {VAD_ONSET_MIN:.2f}..{VAD_ONSET_MAX:.2f}"
            )
        updated = _with_intent(
            updated,
            stt=replace(updated.intent.stt, vad_speech_threshold=intent.speech_threshold),
        )
    elif isinstance(intent, PeerVadSpeechThresholdIntent):
        if not is_valid_vad_onset_threshold(intent.speech_threshold):
            raise ValueError(
                f"peer VAD speech threshold must be in {VAD_ONSET_MIN:.2f}..{VAD_ONSET_MAX:.2f}"
            )
        updated = _with_intent(
            updated,
            desktop_audio=replace(
                updated.intent.desktop_audio,
                vad_speech_threshold=intent.speech_threshold,
            ),
        )
    elif isinstance(intent, PeerVadHangoverIntent):
        updated = _with_intent(
            updated,
            desktop_audio=replace(
                updated.intent.desktop_audio,
                vad_hangover_ms=intent.hangover_ms,
            ),
        )
    elif isinstance(intent, PeerVadPreRollIntent):
        updated = _with_intent(
            updated,
            desktop_audio=replace(
                updated.intent.desktop_audio,
                vad_pre_roll_ms=intent.pre_roll_ms,
            ),
        )
    elif isinstance(intent, OscConnectionSettingsIntent):
        updated = _with_intent(
            updated,
            osc=replace(
                updated.intent.osc,
                connection_mode=intent.connection_mode,
                port=intent.send_port,
                send_port=intent.send_port,
                receive_port=intent.receive_port,
            ),
        )
    elif isinstance(intent, VrcMicInterceptSettingsIntent):
        updated = _with_intent(
            updated,
            osc=replace(updated.intent.osc, vrc_mic_intercept=intent.enabled),
        )
    elif isinstance(intent, ChatboxSourceSettingsIntent):
        updated = _with_intent(
            updated,
            osc=replace(updated.intent.osc, chatbox_include_source=intent.enabled),
        )
    elif isinstance(intent, ChatboxSourceFormatSettingsIntent):
        updated = _with_intent(
            updated,
            osc=replace(
                updated.intent.osc,
                chatbox_source_format=intent.format,
                chatbox_custom_format=intent.custom_format,
            ),
        )
    elif isinstance(intent, ActivationNoticeSettingsIntent):
        updated = _with_intent(
            updated,
            osc=replace(updated.intent.osc, activation_notice_enabled=intent.enabled),
        )
    elif isinstance(intent, ClipboardSettingsIntent):
        updated = _with_intent(
            updated,
            clipboard=replace(updated.intent.clipboard, auto_translate_enabled=intent.enabled),
        )
    elif isinstance(intent, ReadingSettingsIntent):
        updated = _with_intent(
            updated, readings=replace(updated.intent.readings, **{intent.setting: intent.enabled})
        )
    elif isinstance(intent, PhotoEnabledSettingsIntent):
        updated = _with_intent(updated, photo=replace(updated.intent.photo, enabled=intent.enabled))
    elif isinstance(intent, VoiceInputSettingsIntent):
        updated = _with_intent(
            updated,
            voice_input=replace(
                updated.intent.voice_input,
                enabled=intent.enabled,
                hand=intent.hand,
                sound_volume=intent.sound_volume,
                sound_muted=intent.sound_muted,
                haptics=intent.haptics,
                guide_seen=intent.guide_seen,
            ),
        )
    elif isinstance(intent, PhotoRouteSettingsIntent):
        updated = _with_intent(updated, photo=replace(updated.intent.photo, route=intent.route))
    elif isinstance(intent, PhotoGeminiFallbackSettingsIntent):
        updated = _with_intent(
            updated,
            photo=replace(updated.intent.photo, gemini_fallback=intent.fallback),
        )
    elif isinstance(intent, PhotoServerSettingsIntent):
        from puripuly_heart.config.photo_server import (
            PHOTO_COORDINATES,
            parse_photo_extra_body,
            photo_endpoint,
        )

        photo = updated.intent.photo
        if intent.base_url is not None:
            if intent.base_url:
                photo_endpoint(intent.base_url)
            photo = replace(photo, base_url=intent.base_url.strip())
        if intent.model is not None:
            photo = replace(photo, model=intent.model.strip())
        if intent.extra_body_json is not None:
            photo = replace(photo, extra_body=parse_photo_extra_body(intent.extra_body_json))
        if intent.coordinates is not None:
            if intent.coordinates not in PHOTO_COORDINATES:
                raise ValueError("invalid photo coordinates")
            photo = replace(photo, coordinates=intent.coordinates)
        updated = _with_intent(updated, photo=photo)
    elif isinstance(intent, PhotoDeleteTranslatedSettingsIntent):
        updated = _with_intent(
            updated,
            photo=replace(updated.intent.photo, delete_translated=intent.enabled),
        )
    elif isinstance(intent, PeerExpectedLanguagesIntent):
        languages = replace(
            updated.intent.languages,
            peer_expected_languages=list(intent.languages),
        )
        if intent.recent_languages:
            recent_languages = unify_recent_language_codes(intent.recent_languages)
            languages = replace(
                languages,
                recent_source_languages=list(recent_languages),
                recent_target_languages=list(recent_languages),
            )
        updated = _with_intent(updated, languages=languages)
    elif isinstance(intent, CustomVocabularySettingsIntent):
        custom_terms = dict(updated.intent.stt.custom_terms)
        custom_terms[intent.source_language] = list(intent.terms)
        updated = _with_intent(
            updated,
            stt=replace(
                updated.intent.stt,
                custom_terms=custom_terms,
                custom_vocabulary_enabled=any(custom_terms.values()),
            ),
        )
    elif isinstance(intent, OverlayTargetSettingsIntent):
        overlay_updates: dict[str, object] = {"target": intent.target}
        if intent.vr_compatibility_mode is not None:
            overlay_updates["vr_compatibility_mode"] = intent.vr_compatibility_mode
        updated = _with_intent(
            updated,
            overlay=replace(updated.intent.overlay, **overlay_updates),
        )
    elif isinstance(intent, OverlayTranslationSettingsIntent):
        updated = _with_intent(
            updated,
            overlay=replace(updated.intent.overlay, show_translation=intent.enabled),
        )
    elif isinstance(intent, OverlayPeerOriginalSettingsIntent):
        updated = _with_intent(
            updated,
            overlay=replace(updated.intent.overlay, show_peer_original=intent.enabled),
        )
    elif isinstance(intent, OverlayVrCompatibilitySettingsIntent):
        updated = _with_intent(
            updated,
            overlay=replace(updated.intent.overlay, vr_compatibility_mode=intent.enabled),
        )
    elif isinstance(intent, DesktopOverlayBackgroundAlphaIntent):
        desktop = updated.intent.overlay.desktop_flet
        updated = _with_intent(
            updated,
            overlay=replace(
                updated.intent.overlay,
                desktop_flet=replace(
                    desktop,
                    visual=replace(desktop.visual, background_alpha=intent.background_alpha),
                ),
            ),
        )
    elif isinstance(intent, DesktopOverlaySwapCaptionLanguagesIntent):
        updated = _with_intent(
            updated,
            overlay=replace(
                updated.intent.overlay,
                desktop_flet=replace(
                    updated.intent.overlay.desktop_flet,
                    swap_caption_languages=intent.enabled,
                ),
            ),
        )
    elif isinstance(intent, DesktopOverlaySizeIntent):
        updated = _with_intent(
            updated,
            overlay=replace(
                updated.intent.overlay,
                desktop_flet=replace(
                    updated.intent.overlay.desktop_flet,
                    size_preset=intent.size_preset,
                ),
            ),
        )
    elif isinstance(intent, DesktopOverlayPositionResetIntent):
        updated = _with_intent(
            updated,
            overlay=replace(
                updated.intent.overlay,
                desktop_flet=replace(
                    updated.intent.overlay.desktop_flet,
                    position=DesktopFletOverlayPositionIntent(x=None, y=None),
                ),
            ),
        )
    elif isinstance(intent, OverlayCalibrationSettingsIntent):
        calibration = intent.calibration
        updated = _with_intent(
            updated,
            overlay=replace(
                updated.intent.overlay,
                calibration=OverlayCalibration(
                    anchor=calibration.anchor,
                    distance=calibration.distance,
                    offset_x=calibration.offset_x,
                    offset_y=calibration.offset_y,
                    text_scale=calibration.text_scale,
                    background_alpha=updated.intent.overlay.calibration.background_alpha,
                ),
            ),
        )
    return updated


def materialize_prompt_apply_intent(
    current: object,
    intent: PromptApplyIntent,
) -> object:
    if not isinstance(current, AppSettingsVNext):
        raise TypeError("prompt apply intents require AppSettingsVNext")
    return _with_intent(
        current,
        prompts=replace(
            current.intent.prompts,
            system_prompt_override=normalize_system_prompt_override(intent.value),
        ),
    )


def materialize_provider_apply_intent(
    current: object,
    intent: ProviderApplyIntent,
    *,
    materialize_translation: Callable[[object], object],
) -> object:
    if not isinstance(current, AppSettingsVNext):
        raise TypeError("provider apply intents require AppSettingsVNext")
    updated = current
    for edit in intent.edits:
        if isinstance(edit, SelfSttProviderEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    provider=str(getattr(edit.provider, "value", edit.provider)),
                ),
            )
        elif isinstance(edit, CloudFreeTierProvidersEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    cloud_free_tier_providers=[
                        provider.value
                        for provider in normalize_cloud_free_tier_providers(edit.providers)
                    ],
                ),
            )
        elif isinstance(edit, ScribeSpeakerDiarizationEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    elevenlabs_scribe=replace(
                        updated.intent.stt.elevenlabs_scribe,
                        enable_speaker_diarization=edit.enabled,
                    ),
                ),
            )
        elif isinstance(edit, SonioxSpeakerDiarizationEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    soniox=replace(
                        updated.intent.stt.soniox,
                        enable_speaker_diarization=edit.enabled,
                    ),
                ),
            )
        elif isinstance(edit, PeerSttProviderEdit):
            updated = _with_intent(
                updated,
                peer_stt=replace(
                    updated.intent.peer_stt,
                    provider=str(getattr(edit.provider, "value", edit.provider)),
                ),
            )
        elif isinstance(edit, SelfVoiceRouteEdit):
            updated = _with_intent(
                updated,
                translation=with_self_voice_route(updated.intent.translation, edit.route),
            )
            materialized = materialize_translation(updated)
            if isinstance(materialized, AppSettingsVNext):
                updated = materialized
        elif isinstance(edit, PeerVoiceRouteEdit):
            updated = _with_intent(
                updated,
                translation=replace(updated.intent.translation, peer_voice_route=edit.route),
            )
        elif isinstance(edit, SttGpuDeviceEdit):
            updated = _with_intent(
                updated,
                stt=replace(updated.intent.stt, gpu_device_id=edit.device_id),
            )
        elif isinstance(edit, LlmGpuDeviceEdit):
            updated = _with_intent(
                updated,
                translation=replace(updated.intent.translation, gpu_device_id=edit.device_id),
            )
        elif isinstance(edit, TranslationSelectionEdit):
            selection = edit.selection
            history = dict(updated.intent.translation.connection_history)
            for model, connection in edit.history_updates:
                history[str(getattr(model, "value", model))] = str(
                    getattr(connection, "value", connection)
                )
            previous = selection.previous_llm_model
            updated = _with_intent(
                updated,
                translation=replace(
                    updated.intent.translation,
                    model=str(getattr(selection.model, "value", selection.model)),
                    connection=str(getattr(selection.connection, "value", selection.connection)),
                    connection_history=history,
                    previous_llm_model=(
                        None if previous is None else str(getattr(previous, "value", previous))
                    ),
                ),
            )
            materialized = materialize_translation(updated)
            if isinstance(materialized, AppSettingsVNext):
                updated = materialized
        elif isinstance(edit, TranslationHttpExtensionEdit):
            updated = _with_intent(
                updated,
                translation=replace(
                    updated.intent.translation,
                    http_extension_id=edit.extension_id,
                ),
            )
        elif isinstance(edit, QwenRegionEdit):
            updated = _with_intent(
                updated,
                translation=replace(
                    updated.intent.translation,
                    qwen=replace(
                        updated.intent.translation.qwen,
                        region=str(getattr(edit.region, "value", edit.region)),
                    ),
                ),
            )
        elif isinstance(edit, QwenBeijingApiHostEdit):
            updated = _with_qwen_api_host(updated, "beijing", edit.api_host)
        elif isinstance(edit, QwenSingaporeApiHostEdit):
            updated = _with_qwen_api_host(updated, "singapore", edit.api_host)
        elif isinstance(edit, LocalLlmBaseUrlEdit):
            updated = _with_intent(
                updated,
                local_llm=replace(updated.intent.local_llm, base_url=edit.base_url),
            )
        elif isinstance(edit, LocalLlmModelEdit):
            updated = _with_intent(
                updated,
                local_llm=replace(updated.intent.local_llm, model=edit.model),
            )
        elif isinstance(edit, LocalLlmExtraBodyEdit):
            updated = _with_intent(
                updated,
                local_llm=replace(
                    updated.intent.local_llm,
                    extra_body=json.loads(edit.extra_body_json),
                ),
            )
        elif isinstance(edit, CustomSttEndpointEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    custom=replace(updated.intent.stt.custom, endpoint=edit.endpoint),
                ),
            )
        elif isinstance(edit, CustomSttModelEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    custom=replace(updated.intent.stt.custom, model=edit.model),
                ),
            )
        elif isinstance(edit, CustomSttExtraEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    custom=replace(
                        updated.intent.stt.custom,
                        extra=json.loads(edit.extra_json),
                    ),
                ),
            )
        elif isinstance(edit, CustomSttRealtimeProfileEdit):
            updated = _with_intent(
                updated,
                stt=replace(
                    updated.intent.stt,
                    custom=replace(updated.intent.stt.custom, realtime_profile=edit.profile),
                ),
            )
        elif isinstance(edit, SystemPromptEdit):
            updated = _with_intent(
                updated,
                prompts=replace(
                    updated.intent.prompts,
                    system_prompt_override=normalize_system_prompt_override(edit.value),
                ),
            )
    return updated


def language_selection_reloads_settings_view(
    current: AppSettingsVNext,
    change: LanguageSelectionChange,
) -> bool:
    languages = current.intent.languages
    return (
        change.source_code != languages.source_language
        or change.secondary_source_code != languages.secondary_source_language
        or change.target_code != languages.target_language
        or change.secondary_target_code != languages.secondary_target_language
        or change.peer_source_code != languages.peer_source_language
        or change.peer_target_code != languages.peer_target_language
        or change.peer_source_mode != languages.peer_source_mode
    )


def materialize_language_selection(
    current: AppSettingsVNext,
    change: LanguageSelectionChange,
) -> AppSettingsVNext:
    recent_languages = unify_recent_language_codes(
        change.recent_source_codes,
        change.recent_target_codes,
    )
    return _with_intent(
        current,
        languages=replace(
            current.intent.languages,
            source_language=change.source_code,
            secondary_source_language=change.secondary_source_code,
            target_language=change.target_code,
            secondary_target_language=change.secondary_target_code,
            peer_source_mode=change.peer_source_mode,
            peer_source_language=change.peer_source_code,
            peer_target_language=change.peer_target_code,
            recent_source_languages=list(recent_languages),
            recent_target_languages=list(recent_languages),
        ),
    )


@dataclass(slots=True)
class SettingsApplicationOwner:
    settings: SettingsOwner
    projection: SettingsProjectionOwner
    runtime_effects: SettingsRuntimeEffectsPort[AppSettingsVNext]
    sync_ui: Callable[[], None]
    mutation_service_provider: SettingsMutationServiceProvider
    consume_superseded_settings: Callable[[AppSettingsVNext], bool]
    active_local_asr_change: SettingsPredicate
    results: SettingsTransactionResultOwner = field(default_factory=SettingsTransactionResultOwner)
    success_sink: Callable[[str], object] = lambda _message: None
    provider_runtime: ProviderRuntimeOwner | None = None

    def __post_init__(self) -> None:
        self.projection.failure_sink = self.results.add_presentation_result

    async def apply(
        self,
        next_settings: AppSettingsVNext,
        *,
        reload_settings_view: bool = True,
        provider_requested: bool = False,
    ) -> bool:
        current = self.settings.canonical
        if current is not None:
            self.settings.normalize_compatibility(current)
        self.settings.normalize_compatibility(next_settings)
        provider_plan = None
        if (
            self.provider_runtime is not None
            and current is not None
            and (
                provider_requested
                or provider_settings_snapshot(current) != provider_settings_snapshot(next_settings)
                or self.provider_runtime.llm_signature_builder(current)
                != self.provider_runtime.llm_signature_builder(next_settings)
            )
        ):
            provider_plan = self.provider_runtime.build_plan(
                next_settings,
                force_rebuild_llm=False,
                canonical_settings=self.settings.project_canonical_delta(current, next_settings),
            )
        if provider_plan is None and next_settings is not self.settings.canonical:
            if await self._route(
                next_settings,
                reload_settings_view=reload_settings_view,
            ):
                self._emit_apply_result()
                return (
                    self.results.current is not None
                    and self.results.current.status
                    == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
                )
        applied = await self.apply_direct(
            next_settings,
            reload_settings_view=reload_settings_view,
            provider_plan=provider_plan,
        )
        if applied:
            self._emit_apply_result()
        return (
            applied
            and self.results.current is not None
            and self.results.current.status
            == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
        )

    def preset_runtime_converged(self, candidate: AppSettingsVNext) -> bool:
        runtime = self.provider_runtime
        return (
            runtime is not None
            and self.runtime_effects.preset_configuration_converged(candidate)
            and runtime.preset_runtime_converged(candidate)
        )

    async def apply_preset_candidate(
        self,
        candidate: AppSettingsVNext,
        *,
        http_extension: LoadedHttpExtension | None = None,
        publish_runtime_state: Callable[[], Awaitable[None]] | None = None,
    ) -> TransactionResult:
        previous = self.settings.require_committed()
        try:
            if not preset_configuration_equal(previous, candidate):
                self.settings.commit_delta(previous, candidate)
                self.results.mark_settings_committed()
        except Exception as exc:
            result = TransactionResult(
                status=TRANSACTION_STATUS_SETTINGS_COMMIT_FAILED,
                message=None,
                diagnostics=(
                    self.settings.last_failure
                    or _settings_mutation_diagnostics(
                        component="settings_repository",
                        operation="apply_preset_candidate",
                        code="settings_save_failed",
                        exception=exc,
                    )
                ),
            )
            self._set_result(result)
            return result

        try:
            current = self.settings.require_committed()
            runtime = self.provider_runtime
            if runtime is None or runtime.retire_preset_translation is None:
                raise RuntimeError("Preset runtime is unavailable")
            if not preset_configuration_equal(current, candidate):
                raise asyncio.CancelledError
            runtime.require_preset_extension_current(http_extension)
            await runtime.retire_preset_translation(current)
            current = self.settings.require_committed()
            if not preset_configuration_equal(current, candidate):
                raise asyncio.CancelledError
            runtime.require_preset_extension_current(http_extension)
            await self.runtime_effects.apply_preset_configuration(current)
            current = self.settings.require_committed()
            if not preset_configuration_equal(current, candidate):
                raise asyncio.CancelledError
            runtime.require_preset_extension_current(http_extension)
            plan = runtime.build_preset_plan(current, http_extension=http_extension)
            runtime_result = await ProviderRuntimeApplyAdapter(
                owner=runtime,
                settings_provider=lambda: current,
                plan=plan,
                surface="configuration_preset",
                operation="apply_preset_runtime",
            ).apply_runtime(
                RuntimeApplyRequest(
                    settings_values={},
                    reason="configuration_preset",
                    correlation_id=None,
                )
            )
            if publish_runtime_state is not None:
                await publish_runtime_state()
            effective_settings = self.settings.require_committed()
            if runtime_result.status != RUNTIME_APPLY_STATUS_APPLIED:
                result = _runtime_apply_result_as_degraded_transaction(runtime_result)
            else:
                runtime.require_preset_extension_current(http_extension)
                if not (
                    preset_configuration_equal(effective_settings, candidate)
                    and self.preset_runtime_converged(effective_settings)
                ):
                    raise RuntimeError("Preset runtime did not converge to the saved selection")
                result = TransactionResult(
                    status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
                    message=None,
                    diagnostics=None,
                )
        except asyncio.CancelledError:
            result = TransactionResult(
                status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_INTERRUPTED,
                message=None,
                diagnostics=_settings_mutation_diagnostics(
                    component="settings_application",
                    operation="apply_preset_runtime",
                    code="runtime_apply_interrupted",
                ),
            )
        except Exception as exc:
            result = _stt_language_audio_runtime_degraded_transaction_result(
                code=_exception_code(exc, "preset_runtime_apply_exception"),
                exception=exc,
            )
        self._set_result(result)
        try:
            self.projection.remember_all(self.settings.canonical)
            self.sync_ui()
        except Exception as exc:
            self.results.add_secondary(
                _settings_mutation_diagnostics(
                    component="settings_application",
                    operation="preset_presentation",
                    code="settings_commit_notification_failed",
                    exception=exc,
                )
            )
        return result

    async def _route(
        self,
        next_settings: AppSettingsVNext,
        *,
        reload_settings_view: bool,
    ) -> bool:
        if await self._apply_combined(
            next_settings,
            reload_settings_view=reload_settings_view,
        ):
            return True
        if await self._apply_stt_language_audio(
            next_settings,
            reload_settings_view=reload_settings_view,
        ):
            return True
        if await self._apply_overlay_osc_output(next_settings):
            return True
        return await self._apply_ui_prompt_clipboard_state(next_settings)

    def _emit_apply_result(self) -> None:
        result = self.results.current
        if result is None:
            self._set_result(
                TransactionResult(
                    status="settings_commit_failed",
                    message=None,
                    diagnostics=_settings_mutation_diagnostics(
                        component="settings_application",
                        operation="runtime_apply",
                        code="settings_apply_result_missing",
                    ),
                )
            )
            return
        if result.status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED:
            try:
                self.success_sink("[Settings] apply_result outcome=committed effective=current")
            except Exception as exc:
                self._set_result(
                    replace(
                        result,
                        secondary_diagnostics=(
                            *result.secondary_diagnostics,
                            _settings_mutation_diagnostics(
                                component="settings_application",
                                operation="commit_notification",
                                code="settings_commit_notification_failed",
                                exception=exc,
                            ),
                        ),
                    )
                )

    async def apply_direct(
        self,
        next_settings: AppSettingsVNext,
        *,
        persist: bool = True,
        strict_runtime_errors: bool = False,
        strict_persistence_errors: bool = False,
        reload_settings_view: bool = True,
        provider_plan: ProviderRuntimeApplyPlan | None = None,
        desktop_base: AppSettingsVNext | None = None,
    ) -> bool:
        baseline = self.settings.projection_snapshot or self.settings.canonical
        runtime_flags = (
            self.settings.overlay_enabled(),
            self.settings.peer_translation_enabled(),
            self.settings.overlay_desktop_locked(),
        )
        committed = not persist
        try:
            next_settings = await self.runtime_effects.preserve_before_replace(next_settings)
            if persist:
                self.runtime_effects.capture_runtime_signatures()
            transition = await self.runtime_effects.prepare(
                self.settings.canonical,
                next_settings,
                desktop_base=desktop_base,
            )
            self.runtime_effects.activate_before_persist(transition)
            if persist:
                try:
                    committed_settings = self.settings.commit_delta(baseline, transition.settings)
                except Exception as exc:
                    if strict_persistence_errors:
                        raise StrictSettingsSaveFailed(
                            self.settings.last_failure
                            or _settings_mutation_diagnostics(
                                component="settings_repository",
                                operation="save",
                                code="settings_save_failed",
                                exception=exc,
                            )
                        ) from exc
                    self._set_result(
                        TransactionResult(
                            status="settings_commit_failed",
                            message=None,
                            diagnostics=self.settings.last_failure,
                        )
                    )
                    return False
                transition = replace(transition, settings=committed_settings)
                self.results.mark_settings_committed()
                committed = True
            runtime_failure = None
            try:
                await self.runtime_effects.apply_after_persist(
                    transition,
                    strict_runtime_errors=strict_runtime_errors,
                    reload_settings_view=reload_settings_view,
                    rebuild_managed_gemma=not (
                        provider_plan is not None and provider_plan.should_rebuild_llm
                    ),
                )
            except Exception as exc:
                if strict_runtime_errors:
                    raise
                runtime_failure = _stt_language_audio_runtime_degraded_transaction_result(
                    code=_exception_code(exc, "settings_runtime_apply_exception"),
                    exception=exc,
                )
                self._set_result(runtime_failure)
            if provider_plan is not None and self.provider_runtime is not None:
                runtime_result = await ProviderRuntimeApplyAdapter(
                    owner=self.provider_runtime,
                    settings_provider=(
                        self.settings.require_committed if persist else lambda: transition.settings
                    ),
                    plan=provider_plan,
                ).apply_runtime(
                    RuntimeApplyRequest(
                        settings_values=self.settings.snapshot_values(transition.settings),
                        reason="settings_provider_apply",
                        correlation_id=None,
                    )
                )
                if runtime_result.status != RUNTIME_APPLY_STATUS_APPLIED:
                    provider_failure = _runtime_apply_result_as_degraded_transaction(runtime_result)
                    if runtime_failure is not None:
                        primary = runtime_failure.diagnostics
                        secondary = provider_failure.secondary_diagnostics
                        if provider_failure.diagnostics is not None:
                            secondary = (
                                replace(
                                    provider_failure.diagnostics,
                                    cause_id=primary.diagnostic_id if primary else None,
                                ),
                                *secondary,
                            )
                        runtime_failure = replace(
                            runtime_failure,
                            secondary_diagnostics=(
                                *runtime_failure.secondary_diagnostics,
                                *secondary,
                            ),
                        )
                    else:
                        runtime_failure = provider_failure
                    self._set_result(runtime_failure)
            if persist and runtime_failure is None:
                self._set_result(
                    TransactionResult(
                        status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
                        message=None,
                        diagnostics=None,
                    )
                )
            self.projection.remember_all(self.settings.canonical)
            return True
        finally:
            if not committed:
                self.settings.set_overlay_enabled(runtime_flags[0])
                self.settings.set_peer_translation_enabled(runtime_flags[1])
                self.settings.set_overlay_desktop_locked(runtime_flags[2])

    async def _apply_runtime_effect(
        self,
        settings: object,
        reload_settings_view: bool,
    ) -> None:
        await self.apply_direct(
            settings,
            persist=False,
            strict_runtime_errors=True,
            reload_settings_view=reload_settings_view,
        )

    async def apply_ui_prompt_clipboard_state(
        self,
        next_settings: AppSettingsVNext,
    ) -> bool:
        return await self._apply_ui_prompt_clipboard_state(next_settings)

    async def apply_overlay_osc_output(
        self,
        next_settings: AppSettingsVNext,
    ) -> bool:
        return await self._apply_overlay_osc_output(next_settings)

    async def apply_language_selection(
        self,
        change: LanguageSelectionChange,
    ) -> None:
        current = self.settings.canonical
        if current is None:
            return
        updated = materialize_language_selection(current, change)
        reload_settings_view = language_selection_reloads_settings_view(current, change)
        await self.apply(updated)
        if reload_settings_view and self.settings.canonical is not None:
            self.projection.render(
                self.settings.canonical,
                preserve_custom_vocab_draft=True,
            )

    async def compensate_failed_local_asr_settings_apply(
        self,
        *,
        base_settings: AppSettingsVNext,
        committed_settings: AppSettingsVNext,
        reload_settings_view: bool = True,
    ) -> None:
        device = committed_settings.intent.stt.gpu_device_id
        if device != base_settings.intent.stt.gpu_device_id:
            base_settings = replace(
                base_settings,
                intent=replace(
                    base_settings.intent,
                    stt=replace(base_settings.intent.stt, gpu_device_id=device),
                ),
            )
            if base_settings == committed_settings:
                return
        restored = await self.settings.commit_delta_async(committed_settings, base_settings)
        self.results.mark_settings_reverted()
        await self.apply_direct(
            restored,
            persist=False,
            strict_runtime_errors=False,
            reload_settings_view=reload_settings_view,
        )
        if reload_settings_view:
            self.projection.render(
                self.settings.canonical,
                preserve_custom_vocab_draft=True,
            )

    async def _apply_combined(
        self,
        next_settings: AppSettingsVNext,
        *,
        reload_settings_view: bool,
    ) -> bool:
        order22 = self.projection.order22_patch_base_and_values(next_settings)
        order23 = self.projection.order23_patch_base_and_values(next_settings)
        order24 = self.projection.order24_patch_base_and_values(next_settings)
        if order22 is None or order23 is None or order24 is None:
            return False
        patches = (order22[1], order23[1], order24[1])
        if sum(bool(values) for values in patches) < 2:
            return False
        committed_results: list[TransactionResult] = []

        async def route(
            values: dict[str, object],
            apply_patch: Callable[[object], Awaitable[bool]],
            *,
            runtime_source: object | None = None,
        ) -> bool:
            current = self.settings.canonical
            if current is None:
                return False
            patch_settings = apply_settings_path_patch(current, values)
            if runtime_source is not None:
                _copy_runtime_only_ui_state(runtime_source, patch_settings)
            if not await apply_patch(patch_settings):
                return False
            if self.results.current is not None and _settings_mutation_committed(
                self.results.current
            ):
                committed_results.append(self.results.current)
            return True

        if patches[0]:
            if not await route(
                patches[0],
                lambda settings: self._apply_stt_language_audio(
                    settings,
                    reload_settings_view=False,
                ),
            ):
                return False
            if not self._last_result_committed():
                return True
        if patches[1]:
            if not await route(patches[1], self._apply_overlay_osc_output):
                return False
            if not self._last_result_committed():
                return True
        if patches[2]:
            if not await route(
                patches[2],
                self._apply_ui_prompt_clipboard_state,
                runtime_source=next_settings,
            ):
                return False
            if not self._last_result_committed():
                return True

        committed_before_full_draft = (
            copy.deepcopy(self.settings.canonical) if self.settings.canonical is not None else None
        )
        if self.settings.canonical is not None and self.settings.snapshot_values(
            self.settings.canonical
        ) != self.settings.snapshot_values(next_settings):
            try:
                await self.apply_direct(
                    next_settings,
                    strict_runtime_errors=True,
                    strict_persistence_errors=True,
                    reload_settings_view=reload_settings_view,
                )
            except StrictSettingsSaveFailed as exc:
                failure_result = _ui_prompt_clipboard_state_save_failed_transaction_result(
                    operation="apply_order22_order23_order24_full_draft_save",
                    exception=exc,
                )
                if committed_before_full_draft is not None:
                    await self._resync_committed_runtime(
                        base_settings=committed_before_full_draft,
                        committed_settings=committed_before_full_draft,
                        failure_result=failure_result,
                    )
                else:
                    self._set_result(failure_result)
            except Exception as exc:
                self._set_result(
                    _ui_prompt_clipboard_state_runtime_degraded_transaction_result(
                        code=_exception_code(
                            exc,
                            "ui_prompt_clipboard_state_runtime_apply_exception",
                        ),
                        exception=exc,
                    )
                )

        if reload_settings_view and self.settings.canonical is not None:
            self.projection.render(
                self.settings.canonical,
                preserve_custom_vocab_draft=True,
            )
        if (
            self.results.current is not None
            and self.results.current.status
            == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
        ):
            degraded = next(
                (
                    result
                    for result in committed_results
                    if result.status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED
                ),
                None,
            )
            if degraded is not None:
                self._set_result(degraded)
        return True

    async def _apply_stt_language_audio(
        self,
        next_settings: AppSettingsVNext,
        *,
        reload_settings_view: bool = True,
    ) -> bool:
        base_and_patch = self.projection.order22_patch_base_and_values(next_settings)
        if base_and_patch is None:
            return False
        base_settings, patch_values = base_and_patch
        if not patch_values:
            return False
        committed_settings = apply_settings_path_patch(base_settings, patch_values)
        has_out_of_scope_draft = self.settings.snapshot_values(
            committed_settings
        ) != self.settings.snapshot_values(next_settings)
        runtime_apply = (
            NoopRuntimeApply()
            if has_out_of_scope_draft
            else SttLanguageAudioRuntimeApplyAdapter(
                apply_settings=self._apply_runtime_effect,
                state_provider=self.runtime_effects.state,
                settings=committed_settings,
                reload_settings_view=reload_settings_view,
            )
        )
        result = await self._mutate(
            command=SttLanguageAudioSettingsMutation(values=patch_values),
            base_settings=base_settings,
            committed_settings=committed_settings,
            surface="stt_language_audio",
            runtime_apply=runtime_apply,
        )
        if not _settings_mutation_committed(result):
            self.projection.remember_order22(self.settings.canonical)
            return True
        if self.consume_superseded_settings(committed_settings):
            self.projection.remember_order22(self.settings.canonical)
            return True
        if (
            not has_out_of_scope_draft
            and result.status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED
            and self.active_local_asr_change(
                self.settings.project(base_settings, authoritative=True),
                self.settings.project(committed_settings, authoritative=True),
            )
        ):
            try:
                await self.compensate_failed_local_asr_settings_apply(
                    base_settings=base_settings,
                    committed_settings=committed_settings,
                    reload_settings_view=reload_settings_view,
                )
            except Exception as exc:
                secondary = _settings_mutation_diagnostics(
                    component="settings_application",
                    operation="compensate_local_asr",
                    code="settings_compensation_failed",
                    surface="stt_language_audio",
                    exception=exc,
                )
                self._set_result(
                    replace(
                        result,
                        secondary_diagnostics=(
                            *result.secondary_diagnostics,
                            replace(
                                secondary,
                                cause_id=(
                                    result.diagnostics.diagnostic_id if result.diagnostics else None
                                ),
                            ),
                        ),
                    )
                )
            self.projection.remember_order22(self.settings.canonical)
            return True
        if has_out_of_scope_draft:
            try:
                await self.apply_direct(
                    next_settings,
                    strict_runtime_errors=True,
                    strict_persistence_errors=True,
                    reload_settings_view=reload_settings_view,
                )
            except StrictSettingsSaveFailed as exc:
                await self._resync_committed_runtime(
                    base_settings=base_settings,
                    committed_settings=committed_settings,
                    failure_result=_stt_language_audio_save_failed_transaction_result(
                        operation="apply_stt_language_audio_full_draft_save",
                        exception=exc,
                    ),
                )
            except Exception as exc:
                self._set_result(
                    _stt_language_audio_runtime_degraded_transaction_result(
                        code=_exception_code(
                            exc,
                            "stt_language_audio_runtime_apply_exception",
                        ),
                        exception=exc,
                    )
                )
            else:
                unavailable = _stt_language_audio_runtime_unavailable_result(
                    state=self.runtime_effects.state(next_settings),
                    settings=next_settings,
                )
                if unavailable is not None:
                    self._set_result(_runtime_apply_result_as_degraded_transaction(unavailable))
        else:
            if result.status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED:
                self.runtime_effects.sync_stt_signatures(self.settings.require_committed())
        self.projection.remember_order22(self.settings.canonical)
        return True

    async def _apply_overlay_osc_output(self, next_settings: AppSettingsVNext) -> bool:
        base_and_patch = self.projection.order23_patch_base_and_values(next_settings)
        if base_and_patch is None:
            return False
        base_settings, patch_values = base_and_patch
        if not patch_values:
            return False
        notice_only = set(patch_values) == {"intent.osc.activation_notice_enabled"}
        next_settings = copy.deepcopy(next_settings)
        if not notice_only:
            next_settings = await self.runtime_effects.prepare_overlay_persistence(
                base_settings,
                next_settings,
            )
            patch_values = build_overlay_osc_output_settings_path_patch(
                base_settings,
                next_settings,
            )
        committed_settings = apply_settings_path_patch(base_settings, patch_values)
        has_out_of_scope_draft = self.settings.snapshot_values(
            committed_settings
        ) != self.settings.snapshot_values(next_settings)

        async def apply_notice(_settings: object, reload_settings_view: bool) -> None:
            current = self.settings.require_committed()
            self.runtime_effects.apply_activation_notice(current)
            if reload_settings_view:
                self.projection.render(current, preserve_custom_vocab_draft=True)
            self.sync_ui()

        async def apply_overlay(settings: AppSettingsVNext, reload_settings_view: bool) -> None:
            await self.apply_direct(
                settings,
                persist=False,
                strict_runtime_errors=True,
                reload_settings_view=reload_settings_view,
                desktop_base=base_settings,
            )

        runtime_apply = (
            NoopRuntimeApply()
            if has_out_of_scope_draft
            else OverlayOscOutputRuntimeApplyAdapter(
                apply_settings=apply_notice if notice_only else apply_overlay,
                settings=committed_settings,
            )
        )
        result = await self._mutate(
            command=OverlayOscOutputSettingsMutation(values=patch_values),
            base_settings=base_settings,
            committed_settings=committed_settings,
            surface="overlay_osc_output",
            runtime_apply=runtime_apply,
        )
        if not _settings_mutation_committed(result):
            self.projection.remember_order23(self.settings.canonical)
            if notice_only:
                self.projection.render(
                    self.settings.canonical,
                    preserve_custom_vocab_draft=True,
                )
                self.sync_ui()
            return True
        if has_out_of_scope_draft:
            try:
                await self.apply_direct(
                    next_settings,
                    strict_runtime_errors=True,
                    strict_persistence_errors=True,
                )
            except StrictSettingsSaveFailed as exc:
                await self._resync_committed_runtime(
                    base_settings=base_settings,
                    committed_settings=committed_settings,
                    failure_result=_overlay_osc_output_save_failed_transaction_result(
                        operation="apply_overlay_osc_output_full_draft_save",
                        exception=exc,
                    ),
                )
            except Exception as exc:
                self._set_result(
                    _overlay_osc_output_runtime_degraded_transaction_result(
                        code=_exception_code(
                            exc,
                            "overlay_osc_output_runtime_apply_exception",
                        ),
                        exception=exc,
                    )
                )
        self.projection.remember_order23(self.settings.canonical)
        return True

    async def _apply_ui_prompt_clipboard_state(
        self,
        next_settings: AppSettingsVNext,
    ) -> bool:
        base_and_patch = self.projection.order24_patch_base_and_values(next_settings)
        if base_and_patch is None:
            return False
        base_settings, patch_values = base_and_patch
        if not patch_values:
            return False
        committed_settings = apply_settings_path_patch(base_settings, patch_values)
        has_out_of_scope_draft = self.settings.snapshot_values(
            committed_settings
        ) != self.settings.snapshot_values(next_settings)
        runtime_settings = copy.deepcopy(next_settings)
        runtime_apply = (
            NoopRuntimeApply()
            if has_out_of_scope_draft
            else UiPromptClipboardStateRuntimeApplyAdapter(
                apply_settings=self._apply_runtime_effect,
                settings=runtime_settings,
            )
        )
        result = await self._mutate(
            command=UiPromptClipboardStateSettingsMutation(values=patch_values),
            base_settings=base_settings,
            committed_settings=committed_settings,
            surface="ui_prompt_clipboard_state",
            runtime_apply=runtime_apply,
        )
        if not _settings_mutation_committed(result):
            self.projection.remember_order24(self.settings.canonical)
            return True
        if has_out_of_scope_draft:
            try:
                await self.apply_direct(
                    next_settings,
                    strict_runtime_errors=True,
                    strict_persistence_errors=True,
                )
            except StrictSettingsSaveFailed as exc:
                await self._resync_committed_runtime(
                    base_settings=base_settings,
                    committed_settings=committed_settings,
                    failure_result=_ui_prompt_clipboard_state_save_failed_transaction_result(
                        operation="apply_ui_prompt_clipboard_state_full_draft_save",
                        exception=exc,
                    ),
                )
            except Exception as exc:
                self._set_result(
                    _ui_prompt_clipboard_state_runtime_degraded_transaction_result(
                        code=_exception_code(
                            exc,
                            "ui_prompt_clipboard_state_runtime_apply_exception",
                        ),
                        exception=exc,
                    )
                )
        else:
            if result.status == TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED:
                self.runtime_effects.sync_stt_signatures(self.settings.require_committed())
        self.projection.remember_order24(self.settings.canonical)
        return True

    async def _mutate(
        self,
        *,
        command: SettingsMutationCommand,
        base_settings: AppSettingsVNext,
        committed_settings: AppSettingsVNext,
        surface: str,
        runtime_apply: RuntimeApplyPort,
    ) -> TransactionResult:
        repository = self.settings.create_canonical_patch_repository(
            base_settings=base_settings,
            committed_settings=committed_settings,
            surface=surface,
            commit_sink=self.results.mark_settings_committed,
        )
        service = self.mutation_service_provider() or SettingsMutationService(
            settings_repository=repository,
            runtime_apply=runtime_apply,
            validator=settings_path_mutation_validator_for_command(command),
        )
        result: TransactionResult | None = None
        try:
            result = await service.mutate(
                command.to_mutation_request(
                    expected_revision=None,
                    correlation_id=None,
                )
            )
        except SettingsMutationInterrupted as exc:
            result = exc.transaction_result
            self._set_result(result)
            raise
        if result is None:
            raise RuntimeError("settings mutation completed without a result")
        self._set_result(result)
        return result

    async def _resync_committed_runtime(
        self,
        *,
        base_settings: AppSettingsVNext,
        committed_settings: AppSettingsVNext,
        failure_result: TransactionResult,
    ) -> None:
        phase = "restore_memory"
        try:
            current = self.settings.require_committed()
            self.runtime_effects.restore_memory(current)
            phase = "resync_committed_runtime"
            await self.apply_direct(
                copy.deepcopy(current),
                persist=False,
                strict_runtime_errors=True,
            )
        except Exception as exc:
            secondary = _settings_mutation_diagnostics(
                component="settings_application",
                operation=phase,
                code="settings_runtime_resync_failed",
                exception=exc,
            )
            restoration_failure = None
            try:
                self.runtime_effects.restore_memory(self.settings.require_committed())
            except Exception as restore_exc:
                restoration_failure = replace(
                    _settings_mutation_diagnostics(
                        component="settings_application",
                        operation="restore_memory",
                        code="settings_memory_restore_failed",
                        exception=restore_exc,
                    ),
                    cause_id=secondary.diagnostic_id,
                )
            failure_result = replace(
                failure_result,
                secondary_diagnostics=(
                    *failure_result.secondary_diagnostics,
                    replace(
                        secondary,
                        cause_id=(
                            failure_result.diagnostics.diagnostic_id
                            if failure_result.diagnostics is not None
                            else None
                        ),
                    ),
                    *((restoration_failure,) if restoration_failure is not None else ()),
                ),
            )
        self._set_result(failure_result)

    def _set_result(self, result: TransactionResult) -> None:
        self.results.set(result)

    def _last_result_committed(self) -> bool:
        return self.results.committed()


__all__ = [
    "SettingsApplicationOwner",
    "StrictSettingsSaveFailed",
]
