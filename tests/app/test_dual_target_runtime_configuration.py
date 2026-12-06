from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.app.wiring.wiring_provider_runtime import (
    project_translation_runtime_settings,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_capture_session_config_from_vnext,
    resolve_self_stt_runtime_config_from_vnext,
)
from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import (
    build_translation_runtime_config,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigCategory,
    TranslationRuntimeConfigurationOwner,
)


def test_settings_projection_resolves_one_or_two_unique_targets_in_configured_order() -> None:
    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            languages=replace(
                baseline.intent.languages,
                target_language="zh-CN",
                secondary_target_language="ja",
            ),
        ),
    )

    values = project_translation_runtime_settings(settings)
    configuration = build_translation_runtime_config(values)

    assert values.self_target_languages == ("zh-CN", "ja")
    assert configuration.target_language == "zh-CN"
    assert configuration.self_target_languages == ("zh-CN", "ja")


@pytest.mark.parametrize(
    ("provider", "rolling_members", "primary", "secondary", "effective_mode"),
    [
        ("soniox", [], "ko", "en", "auto"),
        ("gemini_transcribe", [], "ko", "tr", "auto"),
        ("gemini_transcribe", [], "bg", "en", "manual"),
        ("gemini_transcribe", [], "ko", "bg", "manual"),
        ("qwen_audio", [], "ko", "bg", "auto"),
        ("qwen_audio", [], "tr", "en", "manual"),
        ("qwen_audio", [], "ko", "tr", "manual"),
        ("rolling_free", ["gemini_transcribe"], "ko", "en", "auto"),
        ("rolling_free", ["gemini_transcribe"], "ko", "bg", "manual"),
        ("rolling_free", [], "ko", "en", "auto"),
        ("rolling_free", ["elevenlabs_scribe", "gemini_transcribe"], "ko", "en", "auto"),
        ("rolling_free", ["elevenlabs_scribe"], "ko", "en", "manual"),
        ("rolling_free", ["gemini_transcribe", "deepgram"], "ko", "en", "manual"),
        ("rolling_free", ["deepgram"], "ko", "en", "manual"),
        ("deepgram", [], "ko", "en", "manual"),
        ("elevenlabs_scribe", [], "ko", "en", "manual"),
        ("local_qwen_gpu", [], "ko", "en", "manual"),
    ],
)
def test_stored_secondary_source_is_effective_only_when_stt_supports_both_languages(
    provider: str, rolling_members: list[str], primary: str, secondary: str, effective_mode: str
) -> None:
    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            languages=replace(
                baseline.intent.languages,
                source_language=primary,
                secondary_source_language=secondary,
            ),
            stt=replace(
                baseline.intent.stt, provider=provider, cloud_free_tier_providers=rolling_members
            ),
        ),
    )

    configuration = build_translation_runtime_config(project_translation_runtime_settings(settings))
    capture = build_self_capture_session_config_from_vnext(settings)

    assert resolve_self_stt_runtime_config_from_vnext(settings).source_mode == effective_mode
    assert configuration.self_source_mode == effective_mode
    assert capture.expected_languages == (
        (primary, secondary) if effective_mode == "auto" else (primary,)
    )
    assert settings.intent.languages.secondary_source_language == secondary


def test_secondary_target_change_is_a_self_language_runtime_change() -> None:
    initial = TranslationRuntimeConfig(
        target_language="en",
        self_target_languages=("en", "ja"),
    )
    owner = TranslationRuntimeConfigurationOwner(initial)

    change = owner.replace(replace(initial, self_target_languages=("en", "fr")))

    assert change.self_language_changed is True
    assert change.changed_fields == {"self_target_languages"}
    assert change.categories == {TranslationRuntimeConfigCategory.LANGUAGES}


def test_runtime_configuration_rejects_more_than_two_targets() -> None:
    with pytest.raises(ValueError, match="at most two targets"):
        TranslationRuntimeConfig(
            target_language="en",
            self_target_languages=("en", "ja", "fr"),
        )
