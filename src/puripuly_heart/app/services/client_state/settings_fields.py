from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import NoReturn

from puripuly_heart.app.language_selection import (
    LanguageSelectionChange,
    unify_recent_language_codes,
)
from puripuly_heart.app.ports.client_messages import Message, message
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
    DesktopOverlayBackgroundAlphaIntent,
    DesktopOverlaySizeIntent,
    DesktopOverlaySwapCaptionLanguagesIntent,
    LlmGpuDeviceEdit,
    LocaleSettingsIntent,
    LocalLlmBaseUrlEdit,
    LocalLlmExtraBodyEdit,
    LocalLlmModelEdit,
    OscConnectionSettingsIntent,
    OverlayCalibrationSettingsIntent,
    OverlayCalibrationSnapshot,
    OverlayPeerOriginalSettingsIntent,
    OverlayTargetSettingsIntent,
    OverlayTranslationSettingsIntent,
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
    TranslationHttpExtensionEdit,
    TranslationSelectionEdit,
    VoiceInputSettingsIntent,
    VrcMicInterceptSettingsIntent,
)
from puripuly_heart.app.services.settings.settings_application import (
    general_settings_snapshot,
    materialize_immediate_settings_intent,
    materialize_language_selection,
    materialize_prompt_apply_intent,
    materialize_provider_apply_intent,
    overlay_settings_snapshot,
    prompt_settings_snapshot,
    provider_settings_snapshot,
    translation_selection_snapshot,
)
from puripuly_heart.app.settings_catalog import (
    OVERLAY_MODE_STEAMVR_COMPATIBILITY,
    PHOTO_MODEL_ROUTES,
    photo_model_for_route,
)
from puripuly_heart.config.alibaba_connection import workspace_api_host_region
from puripuly_heart.config.overlay_calibration import OVERLAY_CALIBRATION_ANCHORS
from puripuly_heart.config.photo_server import parse_photo_extra_body, photo_endpoint
from puripuly_heart.config.provider_values import (
    LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS,
    LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS,
    MAX_CUSTOM_VOCAB_TERMS,
    QwenRegion,
    STTProviderName,
    display_stt_provider,
    normalize_local_llm_base_url,
    normalize_stt_provider,
)
from puripuly_heart.config.resolved import OVERLAY_TARGET_DESKTOP, OVERLAY_TARGET_STEAMVR
from puripuly_heart.config.runtime_resolution import effective_secondary_source_language
from puripuly_heart.config.settings_vnext.preset_projection import (
    contains_private_provider_options,
    contains_private_transport_value,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    ASR_LLM_VOICE_ROUTE,
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    TRANSLATION_CONNECTION_PRIORITY,
    TranslationConnection,
    TranslationModel,
    default_translation_connection,
    supported_translation_connections,
)
from puripuly_heart.config.voice_routing import (
    self_secondary_source_language_codes,
    uses_direct_voice,
)
from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    MAX_CHATBOX_SOURCE_FORMAT_CHARS,
    chatbox_output_mode,
    normalize_chatbox_source_format,
    valid_chatbox_source_format,
)
from puripuly_heart.core.language import get_language_info
from puripuly_heart.core.stt.custom import CustomSTTConfigurationError, normalize_custom_stt_extra

AUTOMATIC = "auto"
LOOPBACK_TARGET = "audio.loopback_target"
_GEMMA_CHOICES = {
    "managed_gemma_cpu": TranslationConnection.CPU,
    "managed_gemma_gpu": TranslationConnection.GPU,
}
_DEFAULT_LOCAL_LLM_BODY = {"reasoning_effort": "none", "temperature": 0.6}
_LANGUAGES = {
    "languages.source": "source",
    "languages.secondary_source": "secondary_source",
    "languages.target": "target",
    "languages.secondary_target": "secondary_target",
    "languages.peer_source": "peer_source",
    "languages.peer_target": "peer_target",
}
_PROVIDER_FIELDS = frozenset(
    {
        "recognition.self",
        "recognition.peer",
        "stt.cloud_free_tier_providers",
        "stt.speaker_diarization",
        "stt.gpu_device_id",
        "stt.custom.endpoint",
        "stt.custom.model",
        "stt.custom.extra_json",
        "stt.custom.realtime_profile",
        "translation.selection",
        "translation.connection",
        "translation.gpu_device_id",
        "translation.http_extension_id",
        "translation.qwen.region",
        "translation.qwen.api_host",
        "local_llm.base_url",
        "local_llm.model",
        "local_llm.extra_body_json",
    }
)


class FieldRejected(ValueError):
    def __init__(self, field: str, reason: Message) -> None:
        self.field = field
        self.reason = reason
        super().__init__(field)


@dataclass(frozen=True, slots=True)
class SettingsProjection:
    values: dict[str, object]
    withheld: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SettingsPlan:
    candidate: AppSettingsVNext
    loopback_target: str | None
    provider_changed: bool
    provider_only: bool
    changed: bool


def recognition_choice(settings: AppSettingsVNext, channel: str) -> str:
    if uses_direct_voice(settings, channel):
        return GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
    stt = settings.intent.stt
    provider = stt.provider if channel == "self" else settings.intent.peer_stt.provider
    return display_stt_provider(STTProviderName(provider), custom_mode=stt.custom.mode).value


def translation_choice(settings: AppSettingsVNext) -> str:
    if uses_direct_voice(settings, "self"):
        return GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
    translation = settings.intent.translation
    if translation.model == TranslationModel.MANAGED_GEMMA.value:
        return (
            "managed_gemma_gpu"
            if translation.connection == TranslationConnection.GPU.value
            else "managed_gemma_cpu"
        )
    return translation.model


def overlay_mode(target: str, compatibility: bool) -> str:
    if target == OVERLAY_TARGET_DESKTOP:
        return OVERLAY_TARGET_DESKTOP
    return OVERLAY_MODE_STEAMVR_COMPATIBILITY if compatibility else OVERLAY_TARGET_STEAMVR


def language_values(settings: AppSettingsVNext) -> dict[str, str]:
    languages = settings.intent.languages
    return {
        "source": languages.source_language,
        "secondary_source": effective_secondary_source_language(
            languages.source_language,
            languages.secondary_source_language,
            self_secondary_source_language_codes(settings),
        ),
        "target": languages.target_language,
        "secondary_target": languages.secondary_target_language,
        "peer_source": (
            AUTOMATIC
            if languages.peer_source_mode == AUTOMATIC
            else languages.effective_peer_source
        ),
        "peer_target": languages.effective_peer_target,
    }


def project_settings(settings: AppSettingsVNext, *, loopback_target: str) -> SettingsProjection:
    general = general_settings_snapshot(settings)
    provider = provider_settings_snapshot(settings)
    prompt = prompt_settings_snapshot(settings)
    overlay = overlay_settings_snapshot(settings)
    intent = settings.intent
    region = provider.qwen_region
    languages = language_values(settings)
    values: dict[str, object] = {
        "locale": general.locale,
        **{field: languages[name] for field, name in _LANGUAGES.items()},
        "recognition.self": recognition_choice(settings, "self"),
        "recognition.peer": recognition_choice(settings, "peer"),
        "stt.cloud_free_tier_providers": [
            item.value for item in provider.cloud_free_tier_providers
        ],
        "stt.speaker_diarization": (
            provider.scribe_speaker_diarization_enabled
            if provider.peer_stt_provider == STTProviderName.ELEVENLABS_SCRIBE
            else provider.soniox_speaker_diarization_enabled
        ),
        "stt.gpu_device_id": provider.stt_gpu_device_id,
        "stt.custom.endpoint": provider.custom_stt_endpoint,
        "stt.custom.model": provider.custom_stt_model,
        "stt.custom.extra_json": provider.custom_stt_extra_json,
        "stt.custom.realtime_profile": provider.custom_stt_realtime_profile,
        "vocabulary.terms": list(prompt.custom_vocabulary_terms),
        "peer_expected_languages": list(general.peer_expected_languages),
        "translation.selection": translation_choice(settings),
        "translation.connection": provider.translation.connection.value,
        "translation.gpu_device_id": provider.translation.gpu_device_id,
        "translation.http_extension_id": provider.translation.http_extension_id or "",
        "translation.qwen.region": region.value,
        "translation.qwen.api_host": getattr(provider, f"qwen_api_host_{region.value}"),
        "prompt.text": prompt.system_prompt,
        "local_llm.base_url": provider.local_llm_base_url,
        "local_llm.model": provider.local_llm_model,
        "local_llm.extra_body_json": provider.local_llm_extra_body_json,
        "photo.enabled": general.photo_enabled,
        "photo.selection": photo_model_for_route(general.photo_route),
        "photo.route": general.photo_route,
        "photo.gemini_fallback": general.photo_gemini_fallback,
        "photo.base_url": general.photo_base_url,
        "photo.model": general.photo_model,
        "photo.extra_body_json": general.photo_extra_body_json,
        "photo.coordinates": general.photo_coordinates,
        "photo.delete_translated": general.photo_delete_translated,
        "chatbox.source": chatbox_output_mode(
            general.chatbox_include_source, general.chatbox_source_format
        ),
        "chatbox.custom_format": normalize_chatbox_source_format(
            general.chatbox_custom_format, DEFAULT_CHATBOX_CUSTOM_FORMAT
        ),
        "chatbox.activation_notice.enabled": general.activation_notice_enabled,
        "vrc_mic_intercept.enabled": general.vrc_mic_intercept,
        "clipboard.enabled": general.clipboard_auto_translate_enabled,
        "telemetry.enabled": general.telemetry_enabled,
        "osc.connection": {
            "mode": general.osc_connection_mode,
            "send_port": general.osc_send_port,
            "receive_port": general.osc_receive_port,
        },
        **{f"readings.{name}": getattr(general, name) for name in READING_SETTINGS},
        "overlay.mode": overlay_mode(overlay.target, overlay.vr_compatibility_mode),
        "overlay.translation.enabled": overlay.show_translation,
        "overlay.peer_original.enabled": overlay.show_peer_original,
        "overlay.background_alpha": overlay.desktop_background_alpha,
        "overlay.swap_caption_languages": overlay.desktop_swap_caption_languages,
        "overlay.desktop_size": overlay.desktop_size_preset,
        "overlay.calibration": {
            "anchor": overlay.calibration.anchor,
            "distance": overlay.calibration.distance,
            "offset_x": overlay.calibration.offset_x,
            "offset_y": overlay.calibration.offset_y,
            "text_scale": overlay.calibration.text_scale,
        },
        "audio.input_host_api": general.input_host_api,
        "audio.input_device": general.input_device,
        LOOPBACK_TARGET: loopback_target,
        "self_vad.speech_threshold": general.self_vad_speech_threshold,
        "peer_vad.speech_threshold": general.peer_vad_speech_threshold,
        "peer_vad.hangover_ms": general.peer_vad_hangover_ms,
        "peer_vad.pre_roll_ms": general.peer_vad_pre_roll_ms,
        "voice_input.enabled": general.voice_input_enabled,
        "voice_input.hand": general.voice_input_hand,
        "voice_input.sound_volume": general.voice_input_sound_volume,
        "voice_input.sound_muted": general.voice_input_sound_muted,
        "voice_input.haptics": general.voice_input_haptics,
        "voice_input.guide_seen": general.voice_input_guide_seen,
    }
    private = {
        "local_llm.base_url": contains_private_transport_value(intent.local_llm.base_url),
        "local_llm.extra_body_json": contains_private_provider_options(intent.local_llm.extra_body),
        "photo.base_url": contains_private_transport_value(intent.photo.base_url),
        "photo.extra_body_json": contains_private_provider_options(intent.photo.extra_body),
        "stt.custom.endpoint": contains_private_transport_value(intent.stt.custom.endpoint),
        "stt.custom.extra_json": contains_private_provider_options(intent.stt.custom.extra),
    }
    withheld = tuple(name for name, found in private.items() if found)
    for name in withheld:
        values[name] = ""
    return SettingsProjection(values, withheld)


def _reject(field: str, identifier: str, **values: object) -> NoReturn:
    raise FieldRejected(field, message(identifier, **values))


def _json_object(field: str, text: str, prefix: str) -> dict:
    def constant(_value: str) -> NoReturn:
        raise ValueError

    try:
        parsed = json.loads(text, parse_constant=constant)
    except ValueError:
        _reject(field, f"{prefix}.invalid_json")
    if not isinstance(parsed, dict):
        _reject(field, f"{prefix}.must_be_object")
    return parsed


def _local_llm_body(text: str) -> str:
    field = "local_llm.extra_body_json"
    prefix = "settings.local_llm.extra_body"
    parsed = _json_object(field, text, prefix) if text.strip() else dict(_DEFAULT_LOCAL_LLM_BODY)
    names = {str(key).lower() for key in parsed}
    for kind, keys in (
        ("reserved_key", LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS),
        ("sensitive_key", LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS),
    ):
        if found := sorted(keys & names):
            _reject(field, f"{prefix}.{kind}", key=found[0])
    return json.dumps(parsed, ensure_ascii=False)


def _custom_stt_extra(text: str) -> str:
    field = "stt.custom.extra_json"
    prefix = "settings.custom_stt.extra"
    parsed = _json_object(field, text, prefix) if text.strip() else {}
    try:
        normalized = normalize_custom_stt_extra(parsed, preserve_turn_detection=True)
    except CustomSTTConfigurationError as exc:
        _reject(field, f"{prefix}.rejected_key", key=str(exc))
    return json.dumps(normalized, ensure_ascii=False)


def _language(field: str, code: object) -> str:
    if not isinstance(code, str) or get_language_info(code) is None:
        _reject(field, "settings.rejected.language")
    return code


Connected = Callable[[TranslationModel, TranslationConnection], bool]


class _Draft:
    def __init__(
        self,
        settings: AppSettingsVNext,
        *,
        materialize_translation: Callable[[object], object],
        with_telemetry: Callable[[AppSettingsVNext, bool], AppSettingsVNext],
        connected: Connected,
    ) -> None:
        self.settings = settings
        self.loopback_target: str | None = None
        self._connected = connected
        self._materialize_translation = materialize_translation
        self._with_telemetry = with_telemetry

    def immediate(self, intent: object) -> None:
        self.settings = materialize_immediate_settings_intent(self.settings, intent)

    def provider(self, *edits: object) -> None:
        self.settings = materialize_provider_apply_intent(
            self.settings,
            ProviderApplyIntent(edits),
            materialize_translation=self._materialize_translation,
        )

    def languages(self, changes: Mapping[str, object]) -> None:
        codes = self_secondary_source_language_codes(self.settings)
        current = self.settings.intent.languages
        source = current.source_language
        secondary_source = current.secondary_source_language
        target = current.target_language
        secondary_target = current.secondary_target_language
        peer_source = current.peer_source_language
        peer_target = current.peer_target_language
        mode = current.peer_source_mode
        chosen = []
        if "languages.source" in changes:
            source = _language("languages.source", changes["languages.source"])
            chosen.append(source)
            if secondary_source == source:
                secondary_source = ""
        if "languages.target" in changes:
            target = _language("languages.target", changes["languages.target"])
            chosen.append(target)
            if secondary_target == target:
                secondary_target = ""
        if "languages.secondary_source" in changes:
            field = "languages.secondary_source"
            value = changes[field]
            if value:
                value = _language(field, value)
                if source not in codes or value not in codes or value == source:
                    _reject(field, "settings.rejected.secondary_source")
                chosen.append(value)
            secondary_source = value
        if "languages.secondary_target" in changes:
            field = "languages.secondary_target"
            value = changes[field]
            if value:
                value = _language(field, value)
                chosen.append(value)
            secondary_target = "" if value == target else value
        if "languages.peer_source" in changes:
            field = "languages.peer_source"
            value = changes[field]
            if value == AUTOMATIC:
                mode = AUTOMATIC
            else:
                value = _language(field, value)
                chosen.append(value)
                mode = "manual"
                peer_source = "" if value == source else value
        if "languages.peer_target" in changes:
            value = _language("languages.peer_target", changes["languages.peer_target"])
            chosen.append(value)
            peer_target = "" if value == target else value
        recent = unify_recent_language_codes(
            [*chosen, *current.recent_source_languages, *current.recent_target_languages]
        )
        self._select_languages(
            source,
            secondary_source,
            target,
            secondary_target,
            peer_source,
            peer_target,
            mode,
            recent,
        )

    def swap_languages(self, channel: str) -> None:
        current = self.settings.intent.languages
        source, target = current.source_language, current.target_language
        secondary_source = current.secondary_source_language
        secondary_target = current.secondary_target_language
        peer_source, peer_target = current.peer_source_language, current.peer_target_language
        if channel == "self":
            source, target = target, source
            secondary_source = "" if secondary_source == source else secondary_source
            secondary_target = "" if secondary_target == target else secondary_target
        else:
            peer_source, peer_target = peer_target or target, peer_source or source
        self._select_languages(
            source,
            secondary_source,
            target,
            secondary_target,
            peer_source,
            peer_target,
            current.peer_source_mode,
            unify_recent_language_codes(
                current.recent_source_languages, current.recent_target_languages
            ),
        )

    def _select_languages(
        self,
        source: str,
        secondary_source: str,
        target: str,
        secondary_target: str,
        peer_source: str,
        peer_target: str,
        mode: str,
        recent: list[str],
    ) -> None:
        self.settings = materialize_language_selection(
            self.settings,
            LanguageSelectionChange(
                source_code=source,
                secondary_source_code=secondary_source,
                target_code=target,
                secondary_target_code=secondary_target,
                peer_source_code=peer_source,
                peer_target_code=peer_target,
                peer_source_mode=mode,
                recent_source_codes=tuple(recent),
                recent_target_codes=tuple(recent),
            ),
        )

    def _voice_route(self, route: str) -> None:
        translation = self.settings.intent.translation
        if translation.self_voice_route != route:
            self.provider(SelfVoiceRouteEdit(route))
        if translation.peer_voice_route != route:
            self.provider(PeerVoiceRouteEdit(route))

    def recognition(self, channel: str, value: str) -> None:
        if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            self._voice_route(value)
            return
        try:
            provider = STTProviderName(normalize_stt_provider(value))
        except ValueError:
            _reject(f"recognition.{channel}", "settings.rejected.choice")
        self._voice_route(ASR_LLM_VOICE_ROUTE)
        edit = SelfSttProviderEdit if channel == "self" else PeerSttProviderEdit
        self.provider(edit(provider))

    def translation_selection(self, value: str) -> None:
        if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            self._voice_route(value)
            return
        try:
            model = (
                TranslationModel.MANAGED_GEMMA
                if value in _GEMMA_CHOICES
                else TranslationModel(value)
            )
        except ValueError:
            _reject("translation.selection", "settings.rejected.choice")
        self._voice_route(ASR_LLM_VOICE_ROUTE)
        selection = translation_selection_snapshot(self.settings)
        connection = _GEMMA_CHOICES.get(value)
        if connection is None:
            if model == selection.model:
                return
            saved = dict(selection.connection_history).get(model)
            supported = supported_translation_connections(model)
            wanted = saved if saved in supported else default_translation_connection(model)
            connection = next(
                (
                    candidate
                    for candidate in (wanted, *TRANSLATION_CONNECTION_PRIORITY, *supported)
                    if candidate in supported and self._connected(model, candidate)
                ),
                wanted,
            )
        self._translate_with(model, connection)

    def translation_connection(self, value: str) -> None:
        model = translation_selection_snapshot(self.settings).model
        try:
            connection = TranslationConnection(value)
        except ValueError:
            _reject("translation.connection", "settings.rejected.choice")
        if connection not in supported_translation_connections(model):
            _reject("translation.connection", "settings.rejected.choice")
        self._translate_with(model, connection)

    def _translate_with(self, model: TranslationModel, connection: TranslationConnection) -> None:
        selection = translation_selection_snapshot(self.settings)
        if model == selection.model and connection == selection.connection:
            return
        previous = None
        if model == TranslationModel.CUSTOM_HTTP:
            previous = (
                selection.model
                if selection.model != TranslationModel.CUSTOM_HTTP
                else selection.previous_llm_model
            )
        history = dict(selection.connection_history)
        history[model] = connection
        self.provider(
            TranslationSelectionEdit(
                replace(
                    selection,
                    model=model,
                    connection=connection,
                    connection_history=tuple(history.items()),
                    previous_llm_model=previous,
                ),
                ((model, connection),),
            )
        )

    def speaker_diarization(self, enabled: bool) -> None:
        self.provider(SonioxSpeakerDiarizationEdit(enabled), ScribeSpeakerDiarizationEdit(enabled))

    def qwen_api_host(self, value: str) -> None:
        region = QwenRegion(self.settings.intent.translation.qwen.region)
        host = ""
        if value.strip():
            parsed = workspace_api_host_region(value.strip())
            if parsed is None:
                _reject("translation.qwen.api_host", "settings.qwen_api_host.invalid")
            region, host = QwenRegion(parsed[0]), parsed[1]
        edit = QwenBeijingApiHostEdit if region == QwenRegion.BEIJING else QwenSingaporeApiHostEdit
        self.provider(QwenRegionEdit(region), edit(host))

    def local_llm_base_url(self, value: str) -> None:
        try:
            normalized = normalize_local_llm_base_url(value)
        except ValueError:
            _reject("local_llm.base_url", "settings.local_llm.base_url.invalid")
        self.provider(LocalLlmBaseUrlEdit(normalized))

    def local_llm_model(self, value: str) -> None:
        if not value.strip():
            _reject("local_llm.model", "settings.local_llm.model.required")
        self.provider(LocalLlmModelEdit(value.strip()))

    def photo_base_url(self, value: str) -> None:
        if value.strip():
            try:
                photo_endpoint(value)
            except ValueError:
                _reject("photo.base_url", "settings.local_llm.base_url.invalid")
        self.immediate(PhotoServerSettingsIntent(base_url=value.strip()))

    def photo_body(self, value: str) -> None:
        try:
            parse_photo_extra_body(value)
        except ValueError:
            _reject("photo.extra_body_json", "settings.photo.invalid_body")
        self.immediate(PhotoServerSettingsIntent(extra_body_json=value))

    def photo_selection(self, value: str) -> None:
        if photo_model_for_route(self.settings.intent.photo.route) != value:
            self.immediate(PhotoRouteSettingsIntent(PHOTO_MODEL_ROUTES[value][0]))

    def vocabulary(self, terms: Iterable[str]) -> None:
        cleaned = list(dict.fromkeys(term.strip() for term in terms if term.strip()))
        if len(cleaned) > MAX_CUSTOM_VOCAB_TERMS:
            _reject(
                "vocabulary.terms",
                "settings.rejected.vocabulary_limit",
                max_terms=MAX_CUSTOM_VOCAB_TERMS,
            )
        self.immediate(
            CustomVocabularySettingsIntent(
                self.settings.intent.languages.source_language, tuple(cleaned)
            )
        )

    def expected_languages(self, codes: Iterable[str]) -> None:
        field = "peer_expected_languages"
        chosen = list(dict.fromkeys(_language(field, code) for code in codes))
        current = self.settings.intent.languages
        added = [code for code in chosen if code not in current.peer_expected_languages]
        recent = unify_recent_language_codes(
            [*added, *current.recent_source_languages, *current.recent_target_languages]
        )
        self.immediate(PeerExpectedLanguagesIntent(tuple(chosen), tuple(recent)))

    def chatbox_source(self, mode: str) -> None:
        if mode != "off":
            osc = self.settings.intent.osc
            custom = normalize_chatbox_source_format(
                osc.chatbox_custom_format, DEFAULT_CHATBOX_CUSTOM_FORMAT
            )
            self.immediate(
                ChatboxSourceFormatSettingsIntent(
                    custom if mode == "custom" else DEFAULT_CHATBOX_SOURCE_FORMAT, custom
                )
            )
        self.immediate(ChatboxSourceSettingsIntent(mode != "off"))

    def chatbox_format(self, value: str) -> None:
        if len(value) > MAX_CHATBOX_SOURCE_FORMAT_CHARS:
            _reject("chatbox.custom_format", "settings.chatbox_source.format_too_long")
        if not valid_chatbox_source_format(value):
            _reject("chatbox.custom_format", "settings.chatbox_source.format_invalid")
        osc = self.settings.intent.osc
        shown = (
            value
            if chatbox_output_mode(osc.chatbox_include_source, osc.chatbox_source_format)
            == "custom"
            else osc.chatbox_source_format
        )
        self.immediate(ChatboxSourceFormatSettingsIntent(shown, value))

    def osc_connection(self, value: Mapping[str, object]) -> None:
        self.immediate(
            OscConnectionSettingsIntent(value["mode"], value["send_port"], value["receive_port"])
        )

    def overlay_mode(self, value: str) -> None:
        desktop = value == OVERLAY_TARGET_DESKTOP
        self.immediate(
            OverlayTargetSettingsIntent(
                OVERLAY_TARGET_DESKTOP if desktop else OVERLAY_TARGET_STEAMVR,
                vr_compatibility_mode=value == OVERLAY_MODE_STEAMVR_COMPATIBILITY,
            )
        )

    def calibration(self, value: Mapping[str, object]) -> None:
        if value["anchor"] not in OVERLAY_CALIBRATION_ANCHORS:
            _reject("overlay.calibration", "settings.rejected.choice")
        self.immediate(OverlayCalibrationSettingsIntent(OverlayCalibrationSnapshot(**value)))

    def audio_input(self, changes: Mapping[str, object]) -> None:
        audio = self.settings.intent.audio
        self.immediate(
            AudioSettingsIntent(
                (
                    AudioInputSettingsIntent(
                        changes.get("audio.input_host_api", audio.input_host_api),
                        changes.get("audio.input_device", audio.input_device),
                    ),
                )
            )
        )

    def voice_input(self, changes: Mapping[str, object]) -> None:
        current = self.settings.intent.voice_input
        values = {
            name: changes.get(f"voice_input.{name}", getattr(current, name))
            for name in ("enabled", "hand", "sound_volume", "sound_muted", "haptics", "guide_seen")
        }
        if values["enabled"] and not values["guide_seen"]:
            _reject("voice_input.enabled", "settings.rejected.voice_guide")
        self.immediate(VoiceInputSettingsIntent(**values))

    def telemetry(self, enabled: bool) -> None:
        self.settings = self._with_telemetry(self.settings, enabled)


def _immediate(factory: Callable[[object], object]) -> Callable[[_Draft, object], None]:
    return lambda draft, value: draft.immediate(factory(value))


def _provider(factory: Callable[[object], object]) -> Callable[[_Draft, object], None]:
    return lambda draft, value: draft.provider(factory(value))


_FIELDS: dict[str, Callable[[_Draft, object], None]] = {
    "locale": _immediate(LocaleSettingsIntent),
    "recognition.self": lambda draft, value: draft.recognition("self", value),
    "recognition.peer": lambda draft, value: draft.recognition("peer", value),
    "translation.selection": _Draft.translation_selection,
    "translation.connection": _Draft.translation_connection,
    "stt.cloud_free_tier_providers": _provider(
        lambda value: CloudFreeTierProvidersEdit(tuple(STTProviderName(item) for item in value))
    ),
    "stt.speaker_diarization": _Draft.speaker_diarization,
    "stt.gpu_device_id": _provider(SttGpuDeviceEdit),
    "stt.custom.endpoint": _provider(lambda value: CustomSttEndpointEdit(value.strip())),
    "stt.custom.model": _provider(lambda value: CustomSttModelEdit(value.strip())),
    "stt.custom.extra_json": _provider(lambda value: CustomSttExtraEdit(_custom_stt_extra(value))),
    "stt.custom.realtime_profile": _provider(CustomSttRealtimeProfileEdit),
    "vocabulary.terms": _Draft.vocabulary,
    "peer_expected_languages": _Draft.expected_languages,
    "translation.gpu_device_id": _provider(LlmGpuDeviceEdit),
    "translation.http_extension_id": _provider(TranslationHttpExtensionEdit),
    "translation.qwen.region": _provider(lambda value: QwenRegionEdit(QwenRegion(value))),
    "translation.qwen.api_host": _Draft.qwen_api_host,
    "prompt.text": lambda draft, value: setattr(
        draft, "settings", materialize_prompt_apply_intent(draft.settings, PromptApplyIntent(value))
    ),
    "local_llm.base_url": _Draft.local_llm_base_url,
    "local_llm.model": _Draft.local_llm_model,
    "local_llm.extra_body_json": _provider(
        lambda value: LocalLlmExtraBodyEdit(_local_llm_body(value))
    ),
    "photo.enabled": _immediate(PhotoEnabledSettingsIntent),
    "photo.selection": _Draft.photo_selection,
    "photo.route": _immediate(PhotoRouteSettingsIntent),
    "photo.gemini_fallback": _immediate(PhotoGeminiFallbackSettingsIntent),
    "photo.base_url": _Draft.photo_base_url,
    "photo.model": _immediate(lambda value: PhotoServerSettingsIntent(model=value)),
    "photo.extra_body_json": _Draft.photo_body,
    "photo.coordinates": _immediate(lambda value: PhotoServerSettingsIntent(coordinates=value)),
    "photo.delete_translated": _immediate(PhotoDeleteTranslatedSettingsIntent),
    "chatbox.custom_format": _Draft.chatbox_format,
    "chatbox.source": _Draft.chatbox_source,
    "chatbox.activation_notice.enabled": _immediate(ActivationNoticeSettingsIntent),
    "vrc_mic_intercept.enabled": _immediate(VrcMicInterceptSettingsIntent),
    "clipboard.enabled": _immediate(ClipboardSettingsIntent),
    "telemetry.enabled": _Draft.telemetry,
    "osc.connection": _Draft.osc_connection,
    **{
        f"readings.{name}": _immediate(lambda value, name=name: ReadingSettingsIntent(name, value))
        for name in READING_SETTINGS
    },
    "overlay.mode": _Draft.overlay_mode,
    "overlay.translation.enabled": _immediate(OverlayTranslationSettingsIntent),
    "overlay.peer_original.enabled": _immediate(OverlayPeerOriginalSettingsIntent),
    "overlay.background_alpha": _immediate(DesktopOverlayBackgroundAlphaIntent),
    "overlay.swap_caption_languages": _immediate(DesktopOverlaySwapCaptionLanguagesIntent),
    "overlay.desktop_size": _immediate(DesktopOverlaySizeIntent),
    "overlay.calibration": _Draft.calibration,
    LOOPBACK_TARGET: lambda draft, value: setattr(draft, "loopback_target", value),
    "self_vad.speech_threshold": _immediate(SelfVadSettingsIntent),
    "peer_vad.speech_threshold": _immediate(PeerVadSpeechThresholdIntent),
    "peer_vad.hangover_ms": _immediate(PeerVadHangoverIntent),
    "peer_vad.pre_roll_ms": _immediate(PeerVadPreRollIntent),
}
_GROUPS: tuple[tuple[frozenset[str], Callable[[_Draft, Mapping[str, object]], None]], ...] = (
    (frozenset({"audio.input_host_api", "audio.input_device"}), _Draft.audio_input),
    (
        frozenset(
            f"voice_input.{name}"
            for name in ("enabled", "hand", "sound_volume", "sound_muted", "haptics", "guide_seen")
        ),
        _Draft.voice_input,
    ),
    (frozenset(_LANGUAGES), _Draft.languages),
)
FIELD_IDS = frozenset(_FIELDS).union(*(names for names, _ in _GROUPS))


def plan_settings(
    settings: AppSettingsVNext,
    changes: Mapping[str, object],
    *,
    materialize_translation: Callable[[object], object],
    with_telemetry: Callable[[AppSettingsVNext, bool], AppSettingsVNext],
    connected: Connected,
    swap: str | None = None,
) -> SettingsPlan:
    draft = _Draft(
        settings,
        materialize_translation=materialize_translation,
        with_telemetry=with_telemetry,
        connected=connected,
    )
    for name, apply in _FIELDS.items():
        if name not in changes:
            continue
        try:
            apply(draft, changes[name])
        except FieldRejected:
            raise
        except ValueError:
            _reject(name, "settings.rejected.choice")
    for names, apply_group in _GROUPS:
        if names & changes.keys():
            apply_group(draft, changes)
    if swap is not None:
        draft.swap_languages(swap)
    return SettingsPlan(
        candidate=draft.settings,
        loopback_target=draft.loopback_target,
        provider_changed=bool(changes.keys() & _PROVIDER_FIELDS),
        provider_only=bool(changes) and changes.keys() <= _PROVIDER_FIELDS,
        changed=draft.settings != settings,
    )


__all__ = [
    "AUTOMATIC",
    "FIELD_IDS",
    "LOOPBACK_TARGET",
    "FieldRejected",
    "SettingsPlan",
    "SettingsProjection",
    "language_values",
    "overlay_mode",
    "plan_settings",
    "project_settings",
    "recognition_choice",
    "translation_choice",
]
