from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.app.ports.settings_view import ChatboxSourceFormatSettingsIntent
from puripuly_heart.app.services.settings.settings_application import (
    materialize_immediate_settings_intent,
)
from puripuly_heart.app.wiring.wiring_provider_runtime import (
    project_translation_runtime_settings,
)
from puripuly_heart.config.settings_vnext import serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, OscIntent
from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    MAX_CHATBOX_SOURCE_FORMAT_CHARS,
    chatbox_output_mode,
    format_chatbox_source,
    normalize_chatbox_source_format,
    valid_chatbox_source_format,
)


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (DEFAULT_CHATBOX_SOURCE_FORMAT, "안녕 (Hello)"),
        ("{original}\\n{translation}", "안녕\nHello"),
        ("{original}\n{translation}", "안녕\nHello"),
        ("[{translation}] {original}", "[Hello] 안녕"),
        ("{translation}", "Hello"),
        ("{original}", "안녕 (Hello)"),
        ("", "안녕 (Hello)"),
    ],
)
def test_format_chatbox_source(template: str, expected: str) -> None:
    assert format_chatbox_source(template, "안녕", "Hello") == expected


def test_format_does_not_expand_placeholders_inside_spoken_text() -> None:
    assert (
        format_chatbox_source("{original} / {translation}", "{translation}", "{original}")
        == "{translation} / {original}"
    )


def test_format_validation() -> None:
    assert valid_chatbox_source_format("{original} - {translation}")
    assert not valid_chatbox_source_format("{original}")
    assert not valid_chatbox_source_format(None)
    assert not valid_chatbox_source_format("{translation}" + "x" * MAX_CHATBOX_SOURCE_FORMAT_CHARS)
    assert normalize_chatbox_source_format("nope") == DEFAULT_CHATBOX_SOURCE_FORMAT


def test_osc_settings_default_and_normalize_format() -> None:
    assert OscIntent().chatbox_source_format == DEFAULT_CHATBOX_SOURCE_FORMAT
    assert OscIntent().chatbox_custom_format == DEFAULT_CHATBOX_CUSTOM_FORMAT
    osc = OscIntent(chatbox_source_format="{original}", chatbox_custom_format="{original}")
    assert osc.chatbox_source_format == DEFAULT_CHATBOX_SOURCE_FORMAT
    assert osc.chatbox_custom_format == DEFAULT_CHATBOX_CUSTOM_FORMAT


@pytest.mark.parametrize(
    ("include_source", "source_format", "expected"),
    [
        (False, "[{translation}] {original}", "off"),
        (True, DEFAULT_CHATBOX_SOURCE_FORMAT, "on"),
        (True, "{original}", "on"),
        (True, "[{translation}] {original}", "custom"),
    ],
)
def test_chatbox_output_mode(include_source: bool, source_format: str, expected: str) -> None:
    assert chatbox_output_mode(include_source, source_format) == expected


def test_custom_format_survives_preset_selection_and_reload() -> None:
    settings = materialize_immediate_settings_intent(
        AppSettingsVNext(),
        ChatboxSourceFormatSettingsIntent(
            DEFAULT_CHATBOX_SOURCE_FORMAT, "[{translation}] {original}"
        ),
    )

    restored = serialization.from_dict(serialization.to_dict(settings))

    assert restored.intent.osc.chatbox_source_format == DEFAULT_CHATBOX_SOURCE_FORMAT
    assert restored.intent.osc.chatbox_custom_format == "[{translation}] {original}"


def test_format_setting_round_trips_and_reaches_runtime() -> None:
    settings = materialize_immediate_settings_intent(
        AppSettingsVNext(),
        ChatboxSourceFormatSettingsIntent(
            "{original}\\n{translation}", "{original}\\n{translation}"
        ),
    )

    assert settings.intent.osc.chatbox_source_format == "{original}\\n{translation}"
    restored = serialization.from_dict(serialization.to_dict(settings))
    assert restored.intent.osc.chatbox_source_format == "{original}\\n{translation}"
    projected = project_translation_runtime_settings(restored)
    assert projected.chatbox_source_format == "{original}\\n{translation}"


def test_settings_without_format_use_default() -> None:
    data = serialization.to_dict(AppSettingsVNext())
    del data["intent"]["osc"]["chatbox_source_format"]
    del data["intent"]["osc"]["chatbox_custom_format"]

    restored = serialization.from_dict(data)

    assert restored.intent.osc.chatbox_source_format == DEFAULT_CHATBOX_SOURCE_FORMAT
    assert restored.intent.osc.chatbox_custom_format == DEFAULT_CHATBOX_CUSTOM_FORMAT
    assert replace(restored.intent.osc, chatbox_source_format="x").chatbox_source_format == (
        DEFAULT_CHATBOX_SOURCE_FORMAT
    )
