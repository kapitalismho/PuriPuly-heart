from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_peer_stt_provider_signature_from_vnext,
    build_self_stt_provider_signature_from_vnext,
)
from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.config.settings_vnext import serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, CustomSTTIntent
from puripuly_heart.core.stt.custom import CustomSTTConfigurationError


def _with_custom_stt(
    *,
    provider: str = "custom",
    peer_provider: str = "custom",
    mode: str = "offline",
    compatibility: str = "openai_transcription",
    endpoint: str = "",
    model: str = "",
    extra: dict[str, object] | None = None,
    realtime_profile: str = "legacy",
) -> AppSettingsVNext:
    current = AppSettingsVNext()
    return replace(
        current,
        intent=replace(
            current.intent,
            stt=replace(
                current.intent.stt,
                provider=provider,
                custom=CustomSTTIntent(
                    mode=mode,
                    compatibility=compatibility,
                    endpoint=endpoint,
                    model=model,
                    extra={} if extra is None else extra,
                    realtime_profile=realtime_profile,
                ),
            ),
            peer_stt=replace(current.intent.peer_stt, provider=peer_provider),
        ),
    )


def test_custom_stt_can_be_selected_for_self_and_peer() -> None:
    settings = _with_custom_stt(
        endpoint="http://127.0.0.1:8000/v1",
        model="whisper-1",
    )
    persisted = serialization.to_dict(settings)
    loaded = serialization.from_dict(persisted)

    assert loaded.intent.stt.provider == STTProviderName.CUSTOM.value
    assert loaded.intent.peer_stt.provider == STTProviderName.CUSTOM.value
    assert loaded.intent.stt.custom.mode == "offline"
    assert loaded.intent.stt.custom.compatibility == "openai_transcription"
    assert loaded.intent.stt.custom.endpoint == "http://127.0.0.1:8000/v1"
    assert loaded.intent.stt.custom.model == "whisper-1"
    assert "api_key" not in persisted["intent"]["stt"]["custom"]
    assert "authorization" not in persisted["intent"]["stt"]["custom"]


def test_custom_offline_and_realtime_providers_persist() -> None:
    settings = _with_custom_stt(
        provider=STTProviderName.CUSTOM_OFFLINE.value,
        peer_provider=STTProviderName.CUSTOM_REALTIME.value,
        endpoint="http://127.0.0.1:8000/v1",
        model="whisper-1",
    )
    loaded = serialization.from_dict(serialization.to_dict(settings))
    assert loaded.intent.stt.provider == STTProviderName.CUSTOM_OFFLINE.value
    assert loaded.intent.peer_stt.provider == STTProviderName.CUSTOM_REALTIME.value
    assert loaded.intent.stt.custom.endpoint == "http://127.0.0.1:8000/v1"
    assert loaded.intent.stt.custom.model == "whisper-1"


def test_saved_custom_profiles_preserve_existing_endpoint_and_drive_both_realtime_routes() -> None:
    settings = _with_custom_stt(
        provider="custom_realtime",
        peer_provider="custom_realtime",
        endpoint="http://127.0.0.1:8000/v1",
        model="synthetic-model",
        extra={"model": "legacy-url-model"},
        realtime_profile="official",
    )
    saved = serialization.to_persisted_dict(settings)
    official = serialization.from_dict(saved)
    saved["intent"]["stt"]["custom"].pop("realtime_profile")
    legacy = serialization.from_dict(saved)
    assert official == settings
    assert legacy.intent.stt.custom == replace(
        official.intent.stt.custom, realtime_profile="legacy"
    )
    for signature in (
        build_self_stt_provider_signature_from_vnext,
        build_peer_stt_provider_signature_from_vnext,
    ):
        assert signature(legacy) != signature(official)
        offline_legacy = _with_custom_stt(provider="custom_offline", peer_provider="custom_offline")
        offline_official = _with_custom_stt(
            provider="custom_offline", peer_provider="custom_offline", realtime_profile="official"
        )
        assert signature(offline_legacy) == signature(offline_official)


def test_custom_stt_extra_round_trips() -> None:
    extra = {
        "model": "my-model",
        "max_tokens": 32,
        "nested": {"a": [1, 2]},
    }
    settings = _with_custom_stt(extra=extra)
    loaded = serialization.from_dict(serialization.to_dict(settings))
    assert loaded.intent.stt.custom.extra == extra


def test_custom_turn_detection_request_round_trips_for_peer_validation() -> None:
    turn_detection = {"type": "server_vad", "threshold": 0.4}
    settings = _with_custom_stt(
        peer_provider=STTProviderName.CUSTOM_REALTIME.value,
        mode="realtime",
        compatibility="openai_realtime",
        extra={"turn_detection": turn_detection},
    )

    loaded = serialization.from_dict(serialization.to_dict(settings))

    assert loaded.intent.stt.custom.extra["turn_detection"] == turn_detection


def test_turn_detection_is_peer_validation_metadata_not_self_runtime_behavior() -> None:
    explicit = _with_custom_stt(
        provider=STTProviderName.CUSTOM_REALTIME.value,
        peer_provider=STTProviderName.DEEPGRAM.value,
        mode="realtime",
        compatibility="openai_realtime",
        extra={"turn_detection": {"type": "server_vad"}},
    )
    omitted = _with_custom_stt(
        provider=STTProviderName.CUSTOM_REALTIME.value,
        peer_provider=STTProviderName.DEEPGRAM.value,
        mode="realtime",
        compatibility="openai_realtime",
    )

    assert build_self_stt_provider_signature_from_vnext(explicit) == (
        build_self_stt_provider_signature_from_vnext(omitted)
    )


def test_peer_custom_realtime_signature_rejects_server_turn_detection() -> None:
    settings = _with_custom_stt(
        provider=STTProviderName.DEEPGRAM.value,
        peer_provider=STTProviderName.CUSTOM_REALTIME.value,
        mode="realtime",
        compatibility="openai_realtime",
        extra={"turn_detection": {"type": "server_vad"}},
    )

    with pytest.raises(CustomSTTConfigurationError, match="turn_detection=null"):
        build_peer_stt_provider_signature_from_vnext(settings)


def test_peer_custom_extra_changes_provider_signature() -> None:
    first = _with_custom_stt(
        provider=STTProviderName.DEEPGRAM.value,
        peer_provider=STTProviderName.CUSTOM_REALTIME.value,
        mode="realtime",
        compatibility="openai_realtime",
        extra={"prompt": "first"},
    )
    second = _with_custom_stt(
        provider=STTProviderName.DEEPGRAM.value,
        peer_provider=STTProviderName.CUSTOM_REALTIME.value,
        mode="realtime",
        compatibility="openai_realtime",
        extra={"prompt": "second"},
    )

    assert build_peer_stt_provider_signature_from_vnext(first) != (
        build_peer_stt_provider_signature_from_vnext(second)
    )
