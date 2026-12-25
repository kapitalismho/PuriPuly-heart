from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_capture_session_config_from_vnext,
    build_self_stt_provider_request_from_config,
)
from puripuly_heart.app.wiring.wiring_voice_command_hints import build_voice_command_stt_request
from puripuly_heart.config.settings_vnext.preset_schema import PresetSettings, PresetSlot
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext


def _settings(provider: str, *, source: str = "ko", vocabulary: bool = False) -> AppSettingsVNext:
    settings = AppSettingsVNext()
    intent = settings.intent
    return replace(
        settings,
        intent=replace(
            intent,
            languages=replace(
                intent.languages,
                source_language=source,
                target_language="zh-CN",
                secondary_target_language="",
                peer_source_language="ja",
            ),
            stt=replace(
                intent.stt,
                provider=provider,
                custom_vocabulary_enabled=vocabulary,
                custom_terms={source: ["VRChat"]},
            ),
            presets=PresetSettings(
                slots=(
                    PresetSlot(1, "친구방", 1, {"languages": {"target_language": "ja"}}),
                    PresetSlot(2, "", 1, {"languages": {"target_language": "th"}}),
                    PresetSlot(3),
                )
            ),
        ),
    )


def _terms(settings: AppSettingsVNext) -> tuple[str, ...]:
    config = build_self_capture_session_config_from_vnext(settings)
    resolved = build_voice_command_stt_request(config, settings).config
    if not resolved.custom_vocabulary_enabled:
        return ()
    return resolved.custom_terms.get(resolved.source_language, ())


@pytest.mark.parametrize(
    "provider",
    ["soniox", "deepgram", "gemini_transcribe", "elevenlabs_scribe", "qwen_audio", "rolling_free"],
)
def test_cloud_command_recognition_gets_names_app_words_and_languages_in_use(provider: str) -> None:
    assert _terms(_settings(provider)) == (
        "친구방",
        "프리셋",
        "번역",
        "자막",
        "말하기",
        "듣기",
        "마이크",
        "상태",
        "중국어",
        "일본어",
    )


def test_ordinary_self_recognition_does_not_get_command_hints() -> None:
    settings = _settings("soniox")
    config = build_self_capture_session_config_from_vnext(settings)
    build_voice_command_stt_request(config, settings)

    ordinary = build_self_stt_provider_request_from_config(config).config

    assert not ordinary.custom_vocabulary_enabled
    assert not ordinary.custom_terms.get("ko")


def test_the_users_own_words_stay_after_the_command_hints() -> None:
    assert _terms(_settings("soniox", vocabulary=True))[-1] == "VRChat"


def test_a_language_without_app_words_still_gets_the_preset_name() -> None:
    assert _terms(_settings("soniox", source="th")) == ("친구방",)


@pytest.mark.parametrize("provider", ["local_cpu_auto", "local_qwen_gpu"])
def test_local_command_recognition_keeps_the_attached_configuration(provider: str) -> None:
    settings = _settings(provider)
    config = build_self_capture_session_config_from_vnext(settings)

    assert build_voice_command_stt_request(config, settings).same_backend(
        build_self_stt_provider_request_from_config(config)
    )


@pytest.mark.parametrize("provider", ["local_kanaria_ja", "local_cpu_auto"])
def test_kanaria_gets_command_words_without_changing_the_shared_worker(provider: str) -> None:
    settings = _settings(provider, source="ja", vocabulary=True)
    config = build_self_capture_session_config_from_vnext(settings)
    ordinary = build_self_stt_provider_request_from_config(config)

    command = build_voice_command_stt_request(config, settings)

    assert command.same_backend(ordinary)
    assert command.command_terms[:2] == ("친구방", "プリセット")
    assert command.command_terms[-2:] == ("中国語", "VRChat")
