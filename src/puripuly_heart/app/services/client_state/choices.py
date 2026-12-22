from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.client_messages import Message, Need, UnavailableReason, message
from puripuly_heart.app.ports.osc_control import OSC_CONNECTION_MODES
from puripuly_heart.app.ports.settings_view import READING_SETTINGS
from puripuly_heart.app.ports.ui_models import GpuDeviceOption, OptionItem, physical_gpu_id
from puripuly_heart.app.services.client_state.settings_fields import (
    AUTOMATIC,
    LOOPBACK_TARGET,
    FieldRejected,
    recognition_choice,
    translation_choice,
)
from puripuly_heart.app.services.local_asr.local_asr_selection import (
    local_asr_uses_kanaria_hotwords,
)
from puripuly_heart.app.settings_catalog import (
    DESKTOP_OVERLAY_BACKGROUND_ALPHA_STEP,
    OVERLAY_DISTANCE_MAX,
    OVERLAY_DISTANCE_MIN,
    OVERLAY_MODE_STEAMVR_COMPATIBILITY,
    OVERLAY_OFFSET_STEP,
    OVERLAY_TEXT_SCALE_PRESETS,
    PEER_LANGUAGE_HINT_PROVIDERS,
    PHOTO_MODEL_ROUTES,
    RECOGNITION_PROVIDERS,
    RECOGNITION_SECTION_BY_PROVIDER,
    RECOGNITION_SECTIONS,
    TRANSLATION_CONNECTION_DESCRIPTION_KEYS,
    TRANSLATION_MODEL_LABEL_KEYS,
    TRANSLATION_MODELS,
    TRANSLATION_SECTION_BY_MODEL,
    TRANSLATION_SECTIONS,
    VOCABULARY_PROVIDERS,
    photo_model_for_route,
    translation_connection_label_key,
)
from puripuly_heart.config.audio_host_api import (
    WINDOWS_DIRECTSOUND_HOST_API,
    WINDOWS_MME_HOST_API,
    WINDOWS_WASAPI_COMPATIBILITY_HOST_API,
    WINDOWS_WASAPI_HOST_API,
    normalize_input_host_api,
)
from puripuly_heart.config.desktop_overlay_values import DESKTOP_FLET_SIZE_PRESET_DISPLAY_ORDER
from puripuly_heart.config.overlay_calibration import OVERLAY_CALIBRATION_ANCHORS
from puripuly_heart.config.photo_server import PHOTO_COORDINATES
from puripuly_heart.config.provider_values import (
    CLOUD_FREE_TIER_STT_PROVIDERS,
    CUSTOM_STT_REALTIME_PROFILES,
    LOCAL_GPU_PROVIDERS,
    MAX_CUSTOM_VOCAB_TERMS,
    LLMProviderName,
    QwenRegion,
    STTProviderName,
    is_custom_stt_provider,
    is_qwen_cloud_stt_provider,
)
from puripuly_heart.config.resolved import (
    OVERLAY_TARGET_DESKTOP,
    OVERLAY_TARGET_STEAMVR,
    VAD_ONSET_MAX,
    VAD_ONSET_MIN,
)
from puripuly_heart.config.runtime_resolution import stt_supports_auto_language_detection
from puripuly_heart.config.settings_vnext.schema import (
    PHOTO_GEMINI_FALLBACKS,
    AppSettingsVNext,
)
from puripuly_heart.config.translation_values import (
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    MANAGED_GEMMA_MODELS,
    TranslationModel,
    provider_llm_for_translation,
    supported_translation_connections,
)
from puripuly_heart.config.voice_routing import (
    self_secondary_source_language_codes,
    uses_direct_voice,
)
from puripuly_heart.core.chatbox_format import MAX_CHATBOX_SOURCE_FORMAT_CHARS
from puripuly_heart.core.language import get_all_language_options
from puripuly_heart.core.readings.assets import READING_DICTIONARY_ID

_HOST_API_LABELS = {
    WINDOWS_MME_HOST_API: "settings.audio_host_api.option.windows_mme",
    WINDOWS_WASAPI_HOST_API: "settings.audio_host_api.option.windows_wasapi",
    WINDOWS_WASAPI_COMPATIBILITY_HOST_API: (
        "settings.audio_host_api.option.windows_wasapi_compatibility"
    ),
    WINDOWS_DIRECTSOUND_HOST_API: "settings.audio_host_api.option.windows_directsound",
}
_FREE_TIER_SECRETS = {
    STTProviderName.DEEPGRAM: "deepgram_api_key",
    STTProviderName.GEMINI_TRANSCRIBE: "gemini_api_key",
    STTProviderName.ELEVENLABS_SCRIBE: "elevenlabs_scribe_api_key",
}
_PHOTO_NEEDS = {
    "openai": Need("credential", "openai_api_key"),
    "gemini": Need("credential", "gemini_api_key"),
    "chatgpt": Need("account", "chatgpt"),
    "managed": Need("account", "managed"),
}
_SOUND_VOLUMES = (0, 30, 70, 100)
_RECOGNITION_UNUSED = "availability.not_used.recognition"
_TRANSLATION_UNUSED = "availability.not_used.translation"
_PHOTO_UNUSED = "availability.not_used.photo"
_DESKTOP_CAPTIONS_ONLY = "availability.not_used.desktop_captions"
_VR_CAPTIONS_ONLY = "availability.not_used.vr_captions"
_MISSING_DEVICE = message("availability.device_missing")
DIRECT_VOICE_LABEL = f"settings.voice_translation.{GEMINI_LIVE_TRANSLATE_VOICE_ROUTE}"

Candidate = Callable[[Mapping[str, object]], AppSettingsVNext]
Scope = tuple[AppSettingsVNext, frozenset[str] | None]


@dataclass(frozen=True, slots=True)
class Devices:
    host_apis: tuple[str, ...] = ()
    microphones: tuple[tuple[str, str], ...] = ()
    loopback: tuple[OptionItem, ...] = ()
    recognition_gpus: tuple[GpuDeviceOption, ...] | None = None
    translation_gpus: tuple[GpuDeviceOption, ...] | None = None


@dataclass(frozen=True, slots=True)
class ChoiceEvidence:
    settings: AppSettingsVNext
    locales: tuple[str, ...]
    devices: Devices
    credentials: Mapping[str, bool]
    accounts: frozenset[str]
    extensions: tuple[tuple[str, str, str | None], ...]
    installed_models: frozenset[str]


@dataclass(slots=True)
class Availability:
    recognition: dict[tuple[str, str], tuple[UnavailableReason, ...]] = field(default_factory=dict)
    translation: dict[str, tuple[UnavailableReason, ...]] = field(default_factory=dict)
    connection: dict[str, tuple[UnavailableReason, ...]] = field(default_factory=dict)
    extension: dict[str, tuple[UnavailableReason, ...]] = field(default_factory=dict)

    def trusting(self, credentials: frozenset[str]) -> Availability:
        def rest(reasons: tuple[UnavailableReason, ...]) -> tuple[UnavailableReason, ...]:
            return tuple(
                reason
                for reason in reasons
                if reason.needs is None
                or reason.needs.kind != "credential"
                or reason.needs.id not in credentials
            )

        return replace(
            self,
            recognition={key: rest(reasons) for key, reasons in self.recognition.items()},
            translation={key: rest(reasons) for key, reasons in self.translation.items()},
        )


def option(
    value: str | int,
    *,
    label: str | Message | None = None,
    name: str | None = None,
    description: str | None = None,
    note: str | None = None,
    section: str | None = None,
    selectable: bool = True,
    reasons: Sequence[UnavailableReason] = (),
    reason: Message | None = None,
    needs: Need | None = None,
    count: int | None = None,
) -> dict[str, object]:
    if reasons:
        reason = reasons[0].message
        needs = next((item.needs for item in reasons if item.needs is not None), None)
    if isinstance(label, str):
        label = message(label)
    entry: dict[str, object] = {"value": value, "selectable": selectable}
    entry["available"] = selectable and reason is None
    if label is not None:
        entry["label"] = label.to_json()
    if name is not None:
        entry["name"] = name
    if description is not None and known_message(description):
        entry["description"] = message(description).to_json()
    elif note:
        entry["description"] = note
    if section is not None:
        entry["section"] = message(section).to_json()
    if reason is not None:
        entry["reason"] = reason.to_json()
    if needs is not None:
        entry["needs"] = needs.to_json()
    if count is not None:
        entry["count"] = count
    return entry


def _rule(
    options: Iterable[dict[str, object]] | None = None,
    *,
    applies: bool = True,
    reason: str | None = None,
    needs: Need | None = None,
    **limits: int | float,
) -> dict[str, object]:
    entry: dict[str, object] = {"applies": applies, **limits}
    if options is not None:
        entry["options"] = list(options)
    if not applies and reason is not None:
        entry["reason"] = message(reason).to_json()
    if needs is not None:
        entry["needs"] = needs.to_json()
    return entry


def recognition_values() -> tuple[str, ...]:
    return (*(item.value for item in RECOGNITION_PROVIDERS), GEMINI_LIVE_TRANSLATE_VOICE_ROUTE)


def translation_values() -> tuple[str, ...]:
    values: list[str] = []
    for section in TRANSLATION_SECTIONS:
        if section == "settings.translation_model.section.all_in_one":
            values.append(GEMINI_LIVE_TRANSLATE_VOICE_ROUTE)
            continue
        for model in TRANSLATION_MODELS:
            if model == TranslationModel.MANAGED_GEMMA:
                if section == "settings.translation_model.section.local":
                    values.extend(("managed_gemma_cpu", "managed_gemma_gpu"))
            elif TRANSLATION_SECTION_BY_MODEL.get(model) == section:
                values.append(model.value)
    return tuple(values)


def translation_label(value: str) -> str:
    if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
        return DIRECT_VOICE_LABEL
    if value in ("managed_gemma_cpu", "managed_gemma_gpu"):
        return f"provider.{value}"
    return TRANSLATION_MODEL_LABEL_KEYS[TranslationModel(value)]


def recognition_label(value: str) -> str:
    return DIRECT_VOICE_LABEL if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE else f"provider.{value}"


def availability_scopes(
    evidence: ChoiceEvidence, candidate: Candidate
) -> tuple[list[Scope], Callable[[Sequence[tuple[UnavailableReason, ...]]], Availability]]:
    scopes: list[Scope] = []
    targets: list[tuple[str, object]] = []

    def add(kind: str, key: object, changes: Mapping[str, object], scope: frozenset[str]) -> None:
        try:
            scopes.append((candidate(changes), scope))
        except FieldRejected, ValueError:
            return
        targets.append((kind, key))

    for channel, label in (("self", "Self"), ("peer", "Peer")):
        for value in recognition_values():
            add(
                "recognition",
                (channel, value),
                {f"recognition.{channel}": value},
                frozenset({label}),
            )
    translation = frozenset({"Translation"})
    for value in translation_values():
        scope = frozenset({"Self"}) if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE else translation
        add("translation", value, {"translation.selection": value}, scope)
    current = evidence.settings.intent.translation
    if not uses_direct_voice(evidence.settings, "self"):
        for connection in supported_translation_connections(TranslationModel(current.model)):
            add(
                "connection",
                connection.value,
                {"translation.connection": connection.value},
                translation,
            )
        if current.model == TranslationModel.CUSTOM_HTTP.value:
            for identifier, _name, _description in evidence.extensions:
                add(
                    "extension",
                    identifier,
                    {"translation.http_extension_id": identifier},
                    translation,
                )

    def collect(results: Sequence[tuple[UnavailableReason, ...]]) -> Availability:
        availability = Availability()
        for (kind, key), reasons in zip(targets, results, strict=True):
            getattr(availability, kind)[key] = reasons
        return availability

    return scopes, collect


def _languages(
    *,
    taken: str | None = None,
    supported: frozenset[str] | None = None,
    leading: Iterable[dict[str, object]] = (),
) -> list[dict[str, object]]:
    def reason(code: str) -> Message | None:
        if code == taken:
            return message("availability.language_in_use")
        if supported is not None and code not in supported:
            return message("settings.rejected.secondary_source")
        return None

    return [
        *leading,
        *(
            option(
                code,
                label=f"language.{code}",
                selectable=reason(code) is None,
                reason=reason(code),
            )
            for code, _name in get_all_language_options()
        ),
    ]


def _recognition_options(channel: str, availability: Availability) -> list[dict[str, object]]:
    ordered = []
    for section in RECOGNITION_SECTIONS:
        if section == "settings.stt.section.all_in_one":
            ordered.append((GEMINI_LIVE_TRANSLATE_VOICE_ROUTE, section))
        ordered.extend(
            (provider.value, section)
            for provider in RECOGNITION_PROVIDERS
            if RECOGNITION_SECTION_BY_PROVIDER[provider] == section
        )
    return [
        option(
            value,
            label=recognition_label(value),
            description=(
                f"{DIRECT_VOICE_LABEL}.description"
                if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
                else f"provider.{value}.description"
            ),
            section=section,
            reasons=availability.recognition.get((channel, value), ()),
        )
        for value, section in ordered
    ]


def _translation_options(availability: Availability) -> list[dict[str, object]]:
    sections = {
        GEMINI_LIVE_TRANSLATE_VOICE_ROUTE: "settings.translation_model.section.all_in_one",
        "managed_gemma_cpu": "settings.translation_model.section.local",
        "managed_gemma_gpu": "settings.translation_model.section.local",
        **{model.value: section for model, section in TRANSLATION_SECTION_BY_MODEL.items()},
    }
    return [
        option(
            value,
            label=translation_label(value),
            description=(
                f"{DIRECT_VOICE_LABEL}.description"
                if value == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
                else f"settings.translation_model.{value}.description"
            ),
            section=sections[value],
            reasons=availability.translation.get(value, ()),
        )
        for value in translation_values()
    ]


def _gpu_options(
    selected: str, found: tuple[GpuDeviceOption, ...] | None
) -> list[dict[str, object]]:
    devices = found or ()
    names = [device.display_name for device in devices]
    options = [
        option(AUTOMATIC, label="settings.gpu_device.auto"),
        *(
            option(
                device.device_id,
                name=device.display_name,
                note=device.backend_label if names.count(device.display_name) > 1 else None,
            )
            for device in devices
        ),
    ]
    if selected in {entry["value"] for entry in options}:
        return options
    if found is None:
        return [*options, option(selected, name=selected)]
    physical = physical_gpu_id(selected, devices)
    device = next((item for item in devices if item.device_id == physical), None)
    options.append(
        option(selected, name=f"Vulkan · {device.display_name}")
        if device is not None
        else option(
            selected,
            label=message("settings.gpu_device.unavailable", device=selected),
            selectable=False,
            reason=_MISSING_DEVICE,
        )
    )
    return options


def loopback_option(item: OptionItem) -> dict[str, object]:
    return option(
        item.value,
        label=item.message,
        name=None if item.message is not None else item.label,
        section=(
            "settings.desktop_audio.section.process"
            if item.value.startswith("process:")
            else "settings.desktop_audio.section.device"
        ),
        selectable=not item.disabled,
        reason=message("settings.rejected.choice") if item.disabled else None,
        count=item.count,
    )


def build_choices(evidence: ChoiceEvidence, availability: Availability) -> dict[str, object]:
    settings = evidence.settings
    intent = settings.intent
    devices = evidence.devices
    recognizers = {recognition_choice(settings, channel) for channel in ("self", "peer")}
    own, peer = recognition_choice(settings, "self"), recognition_choice(settings, "peer")
    selection = translation_choice(settings)
    translation = intent.translation
    model = TranslationModel(translation.model)
    direct = uses_direct_voice(settings, "self")
    llm = provider_llm_for_translation(translation.model, translation.connection)
    photo = photo_model_for_route(intent.photo.route)
    custom_http = model == TranslationModel.CUSTOM_HTTP and not direct
    qwen = any(is_qwen_cloud_stt_provider(item) for item in recognizers) or (
        not direct and llm == LLMProviderName.QWEN.value
    )
    custom_stt = any(is_custom_stt_provider(item) for item in recognizers)
    desktop = intent.overlay.target == OVERLAY_TARGET_DESKTOP
    secondary_codes = self_secondary_source_language_codes(settings)
    source = intent.languages.source_language
    own_provider = None if direct else STTProviderName(own)
    peer_provider = None if peer == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE else STTProviderName(peer)
    none_option = option("", label="dashboard.language.secondary_target.none")
    actual_host = normalize_input_host_api(intent.audio.input_host_api).actual_host_api
    host_values = [""]
    for host in (
        WINDOWS_MME_HOST_API,
        WINDOWS_WASAPI_HOST_API,
        WINDOWS_DIRECTSOUND_HOST_API,
    ):
        if host in devices.host_apis:
            host_values.append(host)
            if host == WINDOWS_WASAPI_HOST_API:
                host_values.append(WINDOWS_WASAPI_COMPATIBILITY_HOST_API)
    microphones = list(
        dict.fromkeys(
            name
            for name, host in devices.microphones
            if name and (not actual_host or host == actual_host)
        )
    )

    fields: dict[str, dict[str, object]] = {
        "locale": _rule(option(code, name=code) for code in evidence.locales),
        "languages.source": _rule(_languages()),
        "languages.secondary_source": _rule(
            _languages(leading=[none_option], taken=source, supported=secondary_codes),
            applies=source in secondary_codes,
            reason="settings.rejected.secondary_source",
        ),
        "languages.target": _rule(_languages()),
        "languages.secondary_target": _rule(
            _languages(leading=[none_option], taken=intent.languages.target_language)
        ),
        "languages.peer_source": _rule(
            _languages(
                leading=[
                    option(
                        AUTOMATIC,
                        label="dashboard.peer_source.automatic",
                        description="dashboard.peer_source.automatic.description",
                        selectable=peer_provider is None
                        or stt_supports_auto_language_detection(
                            peer_provider.value,
                            rolling_members=intent.stt.cloud_free_tier_providers,
                        ),
                        reason=(
                            None
                            if peer_provider is None
                            or stt_supports_auto_language_detection(
                                peer_provider.value,
                                rolling_members=intent.stt.cloud_free_tier_providers,
                            )
                            else message("availability.peer_auto_unsupported")
                        ),
                    )
                ]
            )
        ),
        "languages.peer_target": _rule(_languages()),
        "recognition.self": _rule(_recognition_options("self", availability)),
        "recognition.peer": _rule(_recognition_options("peer", availability)),
        "stt.cloud_free_tier_providers": _rule(
            (
                option(
                    provider.value,
                    label=f"provider.{provider.value}",
                    reason=(
                        None
                        if evidence.credentials.get(_FREE_TIER_SECRETS[provider])
                        else message(
                            "availability.credential_missing",
                            scope=message("availability.scope.self"),
                            provider=message(f"provider.{provider.value}"),
                        )
                    ),
                    needs=(
                        None
                        if evidence.credentials.get(_FREE_TIER_SECRETS[provider])
                        else Need("credential", _FREE_TIER_SECRETS[provider])
                    ),
                )
                for provider in CLOUD_FREE_TIER_STT_PROVIDERS
            ),
            applies=STTProviderName.ROLLING_FREE.value in recognizers,
            reason="settings.cloud_free_tier.inactive",
        ),
        "stt.speaker_diarization": _rule(
            applies=peer_provider in (STTProviderName.SONIOX, STTProviderName.ELEVENLABS_SCRIBE),
            reason="settings.speaker_diarization.inactive",
        ),
        "stt.gpu_device_id": _rule(
            _gpu_options(intent.stt.gpu_device_id, devices.recognition_gpus),
            applies=bool(recognizers & LOCAL_GPU_PROVIDERS),
            reason=_RECOGNITION_UNUSED,
        ),
        **{
            name: _rule(applies=custom_stt, reason=_RECOGNITION_UNUSED)
            for name in ("stt.custom.endpoint", "stt.custom.model", "stt.custom.extra_json")
        },
        "stt.custom.realtime_profile": _rule(
            (
                option(profile, label=f"settings.custom_stt.realtime_profile.{profile}")
                for profile in CUSTOM_STT_REALTIME_PROFILES
            ),
            applies=STTProviderName.CUSTOM_REALTIME.value in recognizers,
            reason=_RECOGNITION_UNUSED,
        ),
        "vocabulary.terms": _rule(
            applies=own_provider in VOCABULARY_PROVIDERS
            or (
                own_provider is not None
                and local_asr_uses_kanaria_hotwords(own_provider.value, source)
            ),
            reason=_RECOGNITION_UNUSED,
            max_items=MAX_CUSTOM_VOCAB_TERMS,
        ),
        "peer_expected_languages": _rule(
            _languages(),
            applies=peer_provider in PEER_LANGUAGE_HINT_PROVIDERS,
            reason=_RECOGNITION_UNUSED,
        ),
        "translation.selection": _rule(_translation_options(availability)),
        "translation.connection": _rule(
            (
                option(
                    connection.value,
                    label=translation_connection_label_key(connection, model),
                    description=TRANSLATION_CONNECTION_DESCRIPTION_KEYS.get(connection),
                    reasons=availability.connection.get(connection.value, ()),
                )
                for connection in supported_translation_connections(model)
            ),
            applies=not direct and not custom_http and model not in MANAGED_GEMMA_MODELS,
            reason=_TRANSLATION_UNUSED,
        ),
        "translation.gpu_device_id": _rule(
            _gpu_options(translation.gpu_device_id, devices.translation_gpus),
            applies=not direct
            and (selection == "managed_gemma_gpu" or model == TranslationModel.MANAGED_GEMMA_26B),
            reason=_TRANSLATION_UNUSED,
        ),
        "translation.http_extension_id": _rule(
            [
                option("", label="settings.http_extension.none"),
                *(
                    option(
                        identifier,
                        name=name,
                        note=description,
                        reasons=availability.extension.get(identifier, ()),
                    )
                    for identifier, name, description in evidence.extensions
                ),
            ],
            applies=custom_http,
            reason=_TRANSLATION_UNUSED,
        ),
        "translation.qwen.region": _rule(
            (option(region.value, label=f"region.{region.value}") for region in QwenRegion),
            applies=qwen,
            reason=_TRANSLATION_UNUSED,
        ),
        "translation.qwen.api_host": _rule(applies=qwen, reason=_TRANSLATION_UNUSED),
        "prompt.text": _rule(),
        **{
            name: _rule(
                applies=not direct and model == TranslationModel.LOCAL_LLM,
                reason=_TRANSLATION_UNUSED,
            )
            for name in ("local_llm.base_url", "local_llm.model", "local_llm.extra_body_json")
        },
        "photo.enabled": _rule(),
        "photo.selection": _rule(
            option(name, label=f"settings.photo.model.{name}") for name in PHOTO_MODEL_ROUTES
        ),
        "photo.route": _rule(
            (
                option(
                    route,
                    label=f"settings.photo.route.{route}",
                    description=(
                        "settings.photo.route.managed.description" if route == "managed" else None
                    ),
                    reason=(
                        None
                        if _photo_ready(route, evidence)
                        else message(
                            (
                                "availability.chatgpt_sign_in"
                                if route == "chatgpt"
                                else (
                                    "availability.managed_account_missing"
                                    if route == "managed"
                                    else "availability.credential_missing"
                                )
                            ),
                            **(
                                {}
                                if route == "chatgpt"
                                else {
                                    "scope": message("settings.photo.enabled.title"),
                                    **(
                                        {}
                                        if route == "managed"
                                        else {"provider": message(f"settings.photo.route.{route}")}
                                    ),
                                }
                            ),
                        )
                    ),
                    needs=None if _photo_ready(route, evidence) else _PHOTO_NEEDS[route],
                )
                for route in PHOTO_MODEL_ROUTES[photo]
            ),
            applies=len(PHOTO_MODEL_ROUTES[photo]) > 1,
            reason=_PHOTO_UNUSED,
        ),
        "photo.gemini_fallback": _rule(
            (
                option(value, label=f"settings.photo.gemini_fallback.{value}")
                for value in PHOTO_GEMINI_FALLBACKS
            ),
            applies=photo == "gemini",
            reason=_PHOTO_UNUSED,
        ),
        **{
            name: _rule(applies=photo == "custom", reason=_PHOTO_UNUSED)
            for name in ("photo.base_url", "photo.model", "photo.extra_body_json")
        },
        "photo.coordinates": _rule(
            (
                option(value, label=f"settings.photo.coordinates.{value}")
                for value in PHOTO_COORDINATES
            ),
            applies=photo == "custom",
            reason=_PHOTO_UNUSED,
        ),
        "photo.delete_translated": _rule(),
        "chatbox.source": _rule(
            option(mode, label=f"settings.chatbox_source.{mode}")
            for mode in ("on", "off", "custom")
        ),
        "chatbox.custom_format": _rule(max_length=MAX_CHATBOX_SOURCE_FORMAT_CHARS),
        "chatbox.activation_notice.enabled": _rule(),
        "vrc_mic_intercept.enabled": _rule(),
        "clipboard.enabled": _rule(),
        "telemetry.enabled": _rule(),
        "osc.connection": _rule(
            option(mode, label=f"settings.osc.mode.{mode}") for mode in OSC_CONNECTION_MODES
        ),
        **{
            f"readings.{name}": _rule(
                needs=(
                    Need("model", READING_DICTIONARY_ID)
                    if name == "japanese_furigana"
                    and READING_DICTIONARY_ID not in evidence.installed_models
                    else None
                )
            )
            for name in READING_SETTINGS
        },
        "overlay.mode": _rule(
            option(
                mode,
                label=f"settings.overlay.target.{mode}",
                description=f"settings.overlay.target.{mode}.description",
            )
            for mode in (
                OVERLAY_TARGET_STEAMVR,
                OVERLAY_MODE_STEAMVR_COMPATIBILITY,
                OVERLAY_TARGET_DESKTOP,
            )
        ),
        "overlay.translation.enabled": _rule(),
        "overlay.peer_original.enabled": _rule(),
        "overlay.background_alpha": _rule(
            applies=desktop,
            reason=_DESKTOP_CAPTIONS_ONLY,
            minimum=0.0,
            maximum=1.0,
            step=DESKTOP_OVERLAY_BACKGROUND_ALPHA_STEP,
        ),
        "overlay.swap_caption_languages": _rule(applies=desktop, reason=_DESKTOP_CAPTIONS_ONLY),
        "overlay.desktop_size": _rule(
            (
                option(size, label=f"settings.overlay.desktop.size.option.{size}")
                for size in DESKTOP_FLET_SIZE_PRESET_DISPLAY_ORDER
            ),
            applies=desktop,
            reason=_DESKTOP_CAPTIONS_ONLY,
        ),
        "overlay.calibration": _rule(applies=not desktop, reason=_VR_CAPTIONS_ONLY),
        "audio.input_host_api": _rule(
            [
                option(host, label=_HOST_API_LABELS.get(host, "settings.default_option"))
                for host in host_values
            ]
            + (
                [
                    option(
                        intent.audio.input_host_api,
                        name=intent.audio.input_host_api,
                        selectable=False,
                        reason=_MISSING_DEVICE,
                    )
                ]
                if intent.audio.input_host_api not in host_values
                else []
            )
        ),
        "audio.input_device": _rule(
            [
                option("", label="settings.default_option"),
                *(option(name, name=name) for name in microphones),
            ]
            + (
                [
                    option(
                        intent.audio.input_device,
                        name=intent.audio.input_device,
                        selectable=False,
                        reason=_MISSING_DEVICE,
                    )
                ]
                if intent.audio.input_device not in {"", *microphones}
                else []
            )
        ),
        LOOPBACK_TARGET: _rule(loopback_option(item) for item in devices.loopback),
        "self_vad.speech_threshold": _rule(minimum=VAD_ONSET_MIN, maximum=VAD_ONSET_MAX, step=0.05),
        "peer_vad.speech_threshold": _rule(minimum=VAD_ONSET_MIN, maximum=VAD_ONSET_MAX, step=0.05),
        "peer_vad.hangover_ms": _rule(minimum=0),
        "peer_vad.pre_roll_ms": _rule(minimum=0),
        "voice_input.enabled": _rule(
            applies=intent.voice_input.guide_seen, reason="settings.rejected.voice_guide"
        ),
        "voice_input.hand": _rule(
            option(hand, label=f"settings.voice.hand.{hand}") for hand in ("left", "right")
        ),
        "voice_input.sound_volume": _rule(
            (option(volume, name=f"{volume}%") for volume in _SOUND_VOLUMES),
            minimum=0,
            maximum=100,
        ),
        "voice_input.sound_muted": _rule(),
        "voice_input.haptics": _rule(),
        "voice_input.guide_seen": _rule(),
    }
    return {
        "fields": fields,
        "calibration": {
            "anchors": [
                option(anchor, label=f"settings.overlay.calibration.anchor.{anchor}")
                for anchor in OVERLAY_CALIBRATION_ANCHORS
            ],
            "distance": {"minimum": OVERLAY_DISTANCE_MIN, "maximum": OVERLAY_DISTANCE_MAX},
            "offset_step": OVERLAY_OFFSET_STEP,
            "text_scales": [
                {
                    "value": scale,
                    "label": message(f"settings.overlay.calibration.text_scale.{name}").to_json(),
                }
                for name, scale in OVERLAY_TEXT_SCALE_PRESETS
            ],
        },
        "gpu_discovered": None not in (devices.recognition_gpus, devices.translation_gpus),
        "recent_languages": list(
            dict.fromkeys(
                [
                    *intent.languages.recent_source_languages,
                    *intent.languages.recent_target_languages,
                ]
            )
        )[:3],
    }


def _photo_ready(route: str, evidence: ChoiceEvidence) -> bool:
    need = _PHOTO_NEEDS.get(route)
    if need is None:
        return True
    if need.kind == "credential":
        return bool(evidence.credentials.get(need.id))
    return need.id in evidence.accounts


__all__ = [
    "DIRECT_VOICE_LABEL",
    "Availability",
    "ChoiceEvidence",
    "Devices",
    "availability_scopes",
    "build_choices",
    "loopback_option",
    "option",
    "recognition_label",
    "translation_label",
]
