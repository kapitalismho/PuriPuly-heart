from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.config.settings_vnext import migration, serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, LanguageIntent


def test_existing_settings_without_secondary_target_load_as_single_target() -> None:
    raw = serialization.to_dict(AppSettingsVNext())
    raw["intent"]["languages"].pop("secondary_target_language")

    loaded = serialization.from_dict(raw)

    assert loaded.intent.languages.target_language == "en"
    assert loaded.intent.languages.secondary_target_language == ""


def test_secondary_target_roundtrips_through_canonical_settings() -> None:
    baseline = AppSettingsVNext()
    canonical = replace(
        baseline,
        intent=replace(
            baseline.intent,
            languages=LanguageIntent(
                source_language=baseline.intent.languages.source_language,
                target_language=" zh-CN ",
                secondary_target_language=" ja ",
            ),
        ),
    )
    persisted = serialization.to_dict(canonical)
    restored = migration.from_dict(persisted)

    assert canonical.intent.languages.target_language == "zh-CN"
    assert canonical.intent.languages.secondary_target_language == "ja"
    assert persisted["intent"]["languages"]["secondary_target_language"] == "ja"
    assert restored.intent.languages.secondary_target_language == "ja"


@pytest.mark.parametrize(
    ("supplied_code", "normalized_code"),
    [("en-GB", ""), (" ko ", ""), (" zh-TW ", "zh-TW")],
)
def test_persisted_secondary_source_uses_supported_language_codes(
    supplied_code: str, normalized_code: str
) -> None:
    raw = serialization.to_dict(AppSettingsVNext())
    raw["intent"]["languages"]["secondary_source_language"] = supplied_code

    restored = migration.from_dict(raw)

    assert restored.intent.languages.secondary_source_language == normalized_code


def test_duplicate_secondary_target_normalizes_to_single_target() -> None:
    canonical = LanguageIntent(
        target_language=" ja ",
        secondary_target_language="ja",
    )

    assert canonical.target_language == "ja"
    assert canonical.secondary_target_language == ""


def test_canonical_settings_reject_empty_primary_target() -> None:
    with pytest.raises(ValueError, match="target_language must be non-empty"):
        LanguageIntent(target_language="   ", secondary_target_language="ja")


def test_materialize_language_selection_stores_one_recent_queue() -> None:
    from puripuly_heart.app.language_selection import LanguageSelectionChange
    from puripuly_heart.app.services.settings.settings_application import (
        materialize_language_selection,
    )

    updated = materialize_language_selection(
        AppSettingsVNext(),
        LanguageSelectionChange(
            source_code="ko",
            target_code="en",
            peer_source_code="",
            peer_target_code="",
            peer_source_mode="manual",
            recent_source_codes=("ja", "ko", "en", "fr"),
            recent_target_codes=("de", "ja", "es"),
        ),
    )

    languages = updated.intent.languages
    assert languages.recent_source_languages == ["ja", "ko", "en"]
    assert languages.recent_target_languages == ["ja", "ko", "en"]


def test_language_selection_writes_the_secondary_languages() -> None:
    from puripuly_heart.app.language_selection import LanguageSelectionChange
    from puripuly_heart.app.services.settings.settings_application import (
        materialize_language_selection,
    )

    updated = materialize_language_selection(
        AppSettingsVNext(),
        LanguageSelectionChange(
            source_code="ko",
            target_code="en",
            peer_source_code="",
            peer_target_code="",
            peer_source_mode="manual",
            recent_source_codes=(),
            recent_target_codes=(),
            secondary_target_code="ja",
            secondary_source_code="en",
        ),
    )

    assert updated.intent.languages.secondary_target_language == "ja"
    assert updated.intent.languages.target_language == "en"
    assert updated.intent.languages.secondary_source_language == "en"


def test_language_selection_clears_the_secondary_target() -> None:
    from puripuly_heart.app.language_selection import LanguageSelectionChange
    from puripuly_heart.app.services.settings.settings_application import (
        materialize_language_selection,
    )

    baseline = AppSettingsVNext()
    current = replace(
        baseline,
        intent=replace(
            baseline.intent,
            languages=replace(baseline.intent.languages, secondary_target_language="ja"),
        ),
    )

    updated = materialize_language_selection(
        current,
        LanguageSelectionChange(
            source_code="ko",
            target_code="en",
            peer_source_code="",
            peer_target_code="",
            peer_source_mode="manual",
            recent_source_codes=(),
            recent_target_codes=(),
        ),
    )

    assert updated.intent.languages.secondary_target_language == ""


def test_peer_expected_languages_intent_stores_the_shared_recent_queue() -> None:
    from puripuly_heart.app.ports.settings_view import PeerExpectedLanguagesIntent
    from puripuly_heart.app.services.settings.settings_application import (
        materialize_immediate_settings_intent,
    )

    with_recent = materialize_immediate_settings_intent(
        AppSettingsVNext(),
        PeerExpectedLanguagesIntent(("ja", "ar", "en"), ("en", "ar", "ja", "fr")),
    )
    without_recent = materialize_immediate_settings_intent(
        AppSettingsVNext(),
        PeerExpectedLanguagesIntent(("ja",)),
    )

    assert with_recent.intent.languages.peer_expected_languages == ["ja", "ar", "en"]
    assert with_recent.intent.languages.recent_source_languages == ["en", "ar", "ja"]
    assert with_recent.intent.languages.recent_target_languages == ["en", "ar", "ja"]
    assert without_recent.intent.languages.peer_expected_languages == ["ja"]
    assert without_recent.intent.languages.recent_source_languages == ["en", "zh-CN", "ja"]
