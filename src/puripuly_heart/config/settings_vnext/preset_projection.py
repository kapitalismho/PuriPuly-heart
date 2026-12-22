from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from urllib.parse import parse_qsl, urlsplit

from puripuly_heart.config.provider_values import CUSTOM_STT_REALTIME_LEGACY
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, UserIntentSettings
from puripuly_heart.config.translation_values import ASR_LLM_VOICE_ROUTE

_FIELDS = {
    "languages": {
        "source_language": None,
        "target_language": None,
        "secondary_target_language": None,
        "secondary_source_language": None,
        "peer_source_language": None,
        "peer_target_language": None,
        "peer_source_mode": None,
        "peer_expected_languages": None,
    },
    "stt": {
        "provider": None,
        "drain_timeout_s": None,
        "vad_speech_threshold": None,
        "low_latency_vad_hangover_ms": None,
        "low_latency_merge_gap_ms": None,
        "low_latency_spec_retry_max": None,
        "custom_vocabulary_enabled": None,
        "custom_terms": None,
        "gpu_device_id": None,
        "cloud_free_tier_providers": None,
        "deepgram": {"model": None},
        "gemini_transcribe": {"model": None},
        "elevenlabs_scribe": {"model": None, "enable_speaker_diarization": None},
        "soniox": {
            "model": None,
            "endpoint": None,
            "keepalive_interval_s": None,
            "trailing_silence_ms": None,
            "enable_speaker_diarization": None,
        },
        "custom": {
            "mode": None,
            "compatibility": None,
            "endpoint": None,
            "model": None,
            "extra": None,
            "realtime_profile": None,
        },
    },
    "peer_stt": {"provider": None},
    "audio": {"ring_buffer_ms": None},
    "desktop_audio": {
        "vad_speech_threshold": None,
        "vad_hangover_ms": None,
        "vad_pre_roll_ms": None,
    },
    "translation": {
        "model": None,
        "connection": None,
        "http_extension_id": None,
        "concurrency_limit": None,
        "openrouter_routing_mode": None,
        "openrouter_model": None,
        "openrouter_selected_source": None,
        "openrouter_selection_alias": None,
        "openrouter_provider_routing": None,
        "deepseek": {"llm_model": None},
        "qwen": {
            "region": None,
            "llm_model": None,
            "beijing": {"endpoint_mode": None, "api_host": None},
            "singapore": {"endpoint_mode": None, "api_host": None},
        },
        "gpu_device_id": None,
        "self_voice_route": None,
        "peer_voice_route": None,
    },
    "local_llm": {"backend": None, "base_url": None, "model": None, "extra_body": None},
}
_LATER_FIELD_DEFAULTS = {
    "realtime_profile": CUSTOM_STT_REALTIME_LEGACY,
    "self_voice_route": ASR_LLM_VOICE_ROUTE,
    "peer_voice_route": ASR_LLM_VOICE_ROUTE,
}
_OPTION_FIELDS = {"extra", "extra_body"}
_LEGACY_OPTIONAL_FIELDS = {"secondary_source_language"}
_URL_FIELDS = {"endpoint", "base_url"}
_SECRET_MARKERS = (
    "apikey",
    "credential",
    "authorization",
    "authentication",
    "password",
    "passwd",
    "secret",
    "privkey",
    "privatekey",
    "cookie",
    "session",
    "bearer",
    "refresh",
    "signature",
    "headers",
)
_PRIVATE_PARAMETER_SUFFIXES = (
    "token",
    "accesskey",
    "accountkey",
    "authkey",
    "clientkey",
    "consumerkey",
    "licensekey",
    "servicekey",
    "signingkey",
    "subscriptionkey",
)
_AUTH_SCHEME = re.compile(r"(?i)^(?:bearer|digest|negotiate|aws4-hmac-sha256)\s+\S")
_BASIC_AUTH = re.compile(r"(?i)^basic\s+([a-z0-9+/]+={0,2})$")
_KNOWN_API_KEY = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{35})\b")
_PARAMETER_ASSIGNMENT = re.compile(r"(?i)^([a-z0-9_.%-]+)\s*[:=]\s*\S")


class PrivatePresetConfiguration(ValueError):
    pass


def _secret_option(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.casefold())
    return (
        compact in {"auth", "key", "sig", "jwt"}
        or compact.endswith(_PRIVATE_PARAMETER_SUFFIXES)
        or any(marker in compact for marker in _SECRET_MARKERS)
    )


def _contains_auth_literal(value: str) -> bool:
    text = value.strip()
    assignment = _PARAMETER_ASSIGNMENT.match(text)
    if (
        _AUTH_SCHEME.match(text)
        or _KNOWN_API_KEY.search(text)
        or (assignment and _secret_option(assignment[1]))
    ):
        return True
    basic = _BASIC_AUTH.fullmatch(text)
    if basic is None:
        return False
    try:
        payload = basic[1]
        return b":" in base64.b64decode(payload + "=" * (-len(payload) % 4), validate=True)
    except binascii.Error:
        return False


def _contains_private_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        if parsed.username is not None or parsed.password is not None:
            return True
        return any(
            _secret_option(key) or contains_private_transport_value(item)
            for fields in (parsed.query, parsed.fragment)
            if fields
            for key, item in parse_qsl(fields.replace(";", "&"), keep_blank_values=True)
        )
    except ValueError:
        return True


def contains_private_transport_value(value: str) -> bool:
    return _contains_auth_literal(value) or ("://" in value and _contains_private_url(value))


def contains_private_provider_options(value: object) -> bool:
    if isinstance(value, Mapping):
        if "value" in value and any(
            isinstance(name, str) and _secret_option(name)
            for name in (value.get("name"), value.get("parameter"))
        ):
            return True
        return any(
            _secret_option(key) or contains_private_provider_options(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and isinstance(value[0], str) and _secret_option(value[0]):
            return True
        return any(contains_private_provider_options(item) for item in value)
    return isinstance(value, str) and contains_private_transport_value(value)


def _absent(snapshot, key: str) -> bool:
    return isinstance(snapshot, Mapping) and key in _LEGACY_OPTIONAL_FIELDS and key not in snapshot


def _project(value, fields) -> dict[str, object]:
    projected = {}
    for key, nested in fields.items():
        if _absent(value, key):
            continue
        if not isinstance(value, Mapping):
            item = getattr(value, key)
        elif key in _LATER_FIELD_DEFAULTS:
            item = value.get(key, _LATER_FIELD_DEFAULTS[key])
        else:
            item = value[key]
        if nested is not None:
            projected[key] = _project(item, nested)
        else:
            if (
                (key in _OPTION_FIELDS and contains_private_provider_options(item))
                or (key in _URL_FIELDS and isinstance(item, str) and _contains_private_url(item))
                or (isinstance(item, str) and _contains_auth_literal(item))
            ):
                raise PrivatePresetConfiguration(
                    "Move inline credentials to a connection before saving"
                )
            projected[key] = deepcopy(item)
    return projected


def snapshot_preset(settings: AppSettingsVNext) -> dict[str, object]:
    return _project(settings.intent, _FIELDS)


def read_preset_configuration(raw: Mapping[str, object]) -> dict[str, object]:
    return _project(raw, _FIELDS)


def preset_matches(settings: AppSettingsVNext, configuration: Mapping[str, object]) -> bool:
    return _matches(settings.intent, configuration, _FIELDS)


def preset_configuration_equal(left: AppSettingsVNext, right: AppSettingsVNext) -> bool:
    return _matches(left.intent, right.intent, _FIELDS)


def _matches(current, snapshot, fields) -> bool:
    if current is snapshot:
        return True
    for key, nested in fields.items():
        if _absent(snapshot, key):
            continue
        old = getattr(current, key)
        saved = snapshot[key] if isinstance(snapshot, Mapping) else getattr(snapshot, key)
        if old != saved if nested is None else not _matches(old, saved, nested):
            return False
    return True


def _replace(current, snapshot, fields):
    changed = {}
    for key, nested in fields.items():
        if _absent(snapshot, key):
            continue
        old, saved = getattr(current, key), snapshot[key]
        if nested is not None:
            candidate = _replace(old, saved, nested)
        else:
            candidate = old if old == saved else deepcopy(saved)
        if candidate is not old:
            changed[key] = candidate
    if "endpoint_mode" in fields and changed:
        changed["revision"] = current.revision + 1
    return replace(current, **changed) if changed else current


def validate_preset_projection(
    default: UserIntentSettings, configuration: Mapping[str, object]
) -> None:
    if not _matches(_replace(default, configuration, _FIELDS), configuration, _FIELDS):
        raise ValueError("Preset snapshot is not in canonical form")


def materialize_preset(
    settings: AppSettingsVNext, configuration: Mapping[str, object]
) -> AppSettingsVNext:
    current = settings.intent
    intent = _replace(current, configuration, _FIELDS)
    if intent is current:
        return settings
    translation = intent.translation
    if translation.self_voice_route != current.translation.self_voice_route:
        intent = replace(intent, translation=replace(translation, previous_llm_model=None))
    return replace(settings, intent=intent)
