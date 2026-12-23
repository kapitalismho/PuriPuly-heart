from __future__ import annotations

import json
from dataclasses import replace

import pytest

from puripuly_heart.config.alibaba_connection import AlibabaRegionalSettings
from puripuly_heart.config.settings_vnext.compat import load_vnext_settings
from puripuly_heart.config.settings_vnext.migration import from_dict
from puripuly_heart.config.settings_vnext.preset_projection import (
    PrivatePresetConfiguration,
    materialize_preset,
    preset_configuration_equal,
    preset_matches,
    snapshot_preset,
)
from puripuly_heart.config.settings_vnext.preset_schema import PresetSlot
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    CustomSTTIntent,
    LocalLLMIntent,
    SecretsIntent,
    SonioxSTTIntent,
)
from puripuly_heart.config.settings_vnext.serialization import to_dict, to_json_text
from puripuly_heart.config.translation_values import (
    ASR_LLM_VOICE_ROUTE,
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
)
from puripuly_heart.config.voice_routing import with_self_voice_route


def test_preset_carries_second_self_source_and_legacy_slot_keeps_the_current_one() -> None:
    base = AppSettingsVNext()
    with_second = replace(
        base,
        intent=replace(
            base.intent,
            languages=replace(base.intent.languages, secondary_source_language="ja"),
        ),
    )
    configured = snapshot_preset(with_second)
    legacy = snapshot_preset(base)
    del legacy["languages"]["secondary_source_language"]
    raw = to_dict(base)
    slots = raw["intent"]["presets"]["slots"]
    slots[0].update(configuration=configured, revision=1)
    slots[1].update(configuration=legacy, revision=1)
    first, second, _ = from_dict(raw).intent.presets.slots

    assert not first.invalid_configuration and not second.invalid_configuration
    assert materialize_preset(base, first.configuration).intent.languages == (
        with_second.intent.languages
    )
    assert preset_matches(with_second, first.configuration)
    assert not preset_matches(base, first.configuration)
    kept = materialize_preset(with_second, second.configuration)
    assert kept.intent.languages.secondary_source_language == "ja"
    assert preset_matches(with_second, second.configuration)


@pytest.mark.parametrize(("version", "hangover"), [(60, 400), (61, 500)])
def test_previous_settings_migrate_to_empty_stable_slots_once(tmp_path, version, hangover) -> None:
    path = tmp_path / "settings.json"
    data = to_dict(AppSettingsVNext())
    data["settings_version"] = version
    data["intent"]["stt"]["low_latency_vad_hangover_ms"] = 500
    data["intent"].pop("presets")
    data["intent"]["languages"]["target_language"] = "ja"
    data["intent"]["translation"]["connection"] = "openrouter_korea"
    original = json.dumps(data).encode()
    path.write_bytes(original)

    loaded = load_vnext_settings(path)
    assert loaded.ok and loaded.migrated
    assert loaded.backup_path.read_bytes() == original
    assert loaded.settings.intent.languages.target_language == "ja"
    assert loaded.settings.intent.translation.connection == "openrouter_korea"
    persisted = json.loads(path.read_bytes())["intent"]["presets"]
    assert [(item["slot"], item["configuration"]) for item in persisted["slots"]] == [
        (1, None),
        (2, None),
        (3, None),
    ]
    reopened = load_vnext_settings(path)
    assert reopened.ok and not reopened.migrated
    assert reopened.settings.intent.stt.low_latency_vad_hangover_ms == hangover


def test_complete_preset_replaces_scoped_options_without_overwriting_live_preferences(
    tmp_path,
) -> None:
    base = AppSettingsVNext()
    saved_intent = replace(
        base.intent,
        languages=replace(
            base.intent.languages,
            source_language="ja",
            target_language="en",
            secondary_target_language="pt",
            peer_source_mode="auto",
            peer_target_language="ja",
            peer_expected_languages=["en", "fr"],
        ),
        stt=replace(
            base.intent.stt,
            provider="custom_offline",
            low_latency_vad_hangover_ms=500,
            cloud_free_tier_providers=["gemini_transcribe", "deepgram"],
            custom=CustomSTTIntent(
                endpoint="http://127.0.0.1:22050/v1",
                model="local-asr",
                extra={"temperature": 0.2},
            ),
            soniox=SonioxSTTIntent(model="stt-rt-v6", trailing_silence_ms=350),
            custom_terms={"en": ["Sample"]},
        ),
        peer_stt=replace(base.intent.peer_stt, provider="soniox"),
        audio=replace(base.intent.audio, ring_buffer_ms=750),
        desktop_audio=replace(base.intent.desktop_audio, vad_hangover_ms=800),
        translation=replace(
            base.intent.translation,
            model="local_llm",
            connection="ollama",
            concurrency_limit=3,
            qwen=replace(
                base.intent.translation.qwen,
                beijing=AlibabaRegionalSettings(
                    endpoint_mode="workspace_dedicated",
                    api_host="saved.cn-beijing.maas.aliyuncs.com",
                    revision=19,
                ),
            ),
        ),
        local_llm=LocalLLMIntent(
            model="local-translator", extra_body={"max_completion_tokens": 120}
        ),
    )
    saved = replace(base, intent=saved_intent)
    preset = PresetSlot(2, "Studio B", 1, snapshot_preset(saved))
    saved = replace(
        saved, intent=replace(saved.intent, presets=saved.intent.presets.update(preset))
    )
    path = tmp_path / "settings.json"
    raw = to_dict(saved)
    raw["settings_version"] = 61
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_vnext_settings(path)
    assert loaded.ok
    persisted = loaded.settings
    entry = persisted.intent.presets.resolve("  Ｓｔｕｄｉｏ  b ")
    assert entry is not None and entry.slot == 2
    assert entry.revision == preset.revision and entry.configuration == preset.configuration
    assert persisted.intent.stt.low_latency_vad_hangover_ms == 500
    assert entry.configuration["stt"]["gpu_device_id"] == "auto"
    assert entry.configuration["translation"]["gpu_device_id"] == "auto"
    assert "revision" not in entry.configuration["translation"]["qwen"]["beijing"]

    live_intent = replace(
        base.intent,
        stt=replace(base.intent.stt, custom=CustomSTTIntent(extra={"stale": True})),
        desktop_audio=replace(base.intent.desktop_audio, output_device="current speakers"),
        audio=replace(base.intent.audio, input_device="current microphone"),
        languages=replace(base.intent.languages, recent_source_languages=["ko"]),
        local_llm=LocalLLMIntent(extra_body={"stale": True}),
        secrets=SecretsIntent(backend="encrypted_file", encrypted_file_path="my-secrets.json"),
    )
    live = replace(
        base,
        intent=live_intent,
        state=replace(
            base.state, peer_translation=replace(base.state.peer_translation, eula_accepted=True)
        ),
    )
    applied = materialize_preset(live, entry.configuration)
    assert preset_configuration_equal(applied, saved)
    assert preset_matches(applied, entry.configuration)
    assert applied.intent.stt.custom.extra == {"temperature": 0.2}
    assert applied.intent.local_llm.extra_body == {"max_completion_tokens": 120}
    assert applied.intent.languages.peer_expected_languages == ["en", "fr"]
    assert applied.intent.translation.qwen.beijing.revision == 1
    assert applied.intent.desktop_audio.output_device == "current speakers"
    assert applied.intent.desktop_audio.vad_hangover_ms == 800
    assert applied.intent.audio.input_device == "current microphone"
    assert applied.intent.audio.ring_buffer_ms == 750
    assert applied.intent.secrets is live.intent.secrets
    assert applied.intent.languages.recent_source_languages == ["ko"]
    assert applied.state == live.state


@pytest.mark.parametrize(
    "endpoint,extra",
    [
        ("https://fixture:synthetic-secret@localhost/v1", {}),
        ("https://localhost/v1?api%5Fkey=synthetic-secret", {}),
        ("https://localhost/v1", {"options": [{"refreshToken": "synthetic-secret"}]}),
        ("wss://localhost/v1", {"subscription-key": "synthetic-secret"}),
        (
            "wss://localhost/v1",
            {"options": [{"Ocp-Apim-Subscription-Key": "synthetic-secret"}]},
        ),
        ("wss://localhost/v1", {"options": [{"x-access-key": "synthetic-secret"}]}),
        (
            "wss://localhost/v1",
            {"options": [{"name": "subscriptionKey", "value": "synthetic-secret"}]},
        ),
        ("wss://localhost/v1", {"options": [["Access-Key", "synthetic-secret"]]}),
        ("wss://localhost/v1", {"options": [{"auth_header": "Basic Zml4dHVyZTpzZWNyZXQ="}]}),
        (
            "wss://localhost/v1",
            {"options": ["https://localhost/?ocp-apim-subscription%2Dkey=synthetic-secret"]},
        ),
    ],
)
def test_credentials_in_endpoints_or_options_never_become_preset_payload(endpoint, extra) -> None:
    base = AppSettingsVNext()
    stt = replace(base.intent.stt, custom=CustomSTTIntent(endpoint=endpoint, extra=extra))
    changed = replace(base, intent=replace(base.intent, stt=stt))
    with pytest.raises(PrivatePresetConfiguration):
        snapshot_preset(changed)

    configured = snapshot_preset(base)
    configured["stt"]["custom"].update(endpoint=endpoint, extra=extra)
    raw = to_dict(base)
    raw["intent"]["presets"]["slots"][0].update(configuration=configured, revision=1)
    sanitized = from_dict(raw)
    assert sanitized.intent.presets.slots[0].invalid_configuration
    assert not sanitized.intent.presets.slots[1].invalid_configuration
    assert "synthetic-secret" not in to_json_text(sanitized)


@pytest.mark.parametrize(
    ("channel", "retired", "replacement"),
    [
        ("stt", "local_granite", "local_cpu_auto"),
        ("peer_stt", "local_fun_asr_mlt_nano", "local_cpu_auto"),
        ("stt", "local_parakeet_ja", "local_kanaria_ja"),
        ("peer_stt", "local_parakeet_ja", "local_kanaria_ja"),
    ],
)
def test_retired_asr_choice_migrates_in_saved_preset_without_losing_other_options(
    tmp_path, channel, retired, replacement
) -> None:
    base = AppSettingsVNext()
    raw = to_dict(base)
    slots = raw["intent"]["presets"]["slots"]
    configuration = snapshot_preset(base)
    configuration["languages"]["target_language"] = "ja"
    configuration["stt"].update(provider="local_cohere_gpu", gpu_device_id="vulkan-index-1")
    configuration["peer_stt"]["provider"] = "local_qwen_gpu"
    configuration[channel]["provider"] = retired
    slots[0].update(alias="Studio", revision=4, configuration=configuration)
    malformed = snapshot_preset(base)
    malformed[channel]["provider"] = retired
    del malformed["languages"]["target_language"]
    slots[1].update(revision=2, configuration=malformed)
    original = json.dumps(raw).encode()
    path = tmp_path / "settings.json"
    path.write_bytes(original)

    loaded = load_vnext_settings(path)
    assert loaded.ok and loaded.migrated and loaded.backup_path.read_bytes() == original
    configuration[channel]["provider"] = replacement
    reopened = load_vnext_settings(path)
    assert reopened.ok and not reopened.migrated
    first, second, _ = reopened.settings.intent.presets.slots
    assert first == PresetSlot(1, "Studio", 4, configuration)
    assert second.invalid_configuration and second.configuration is None


@pytest.mark.parametrize("version", [1, 2])
def test_preset_saved_before_voice_routes_loads_with_the_original_behavior(version) -> None:
    base = AppSettingsVNext()
    configuration = snapshot_preset(base)
    del configuration["translation"]["self_voice_route"]
    del configuration["translation"]["peer_voice_route"]
    del configuration["stt"]["custom"]["realtime_profile"]
    raw = to_dict(base)
    raw["intent"]["presets"]["version"] = version
    raw["intent"]["presets"]["slots"][0].update(configuration=configuration, revision=1)
    slot = from_dict(raw).intent.presets.slots[0]
    assert not slot.invalid_configuration
    assert slot.configuration == snapshot_preset(base)

    configuration["translation"]["self_voice_route"] = "unsupported"
    assert from_dict(raw).intent.presets.slots[0].invalid_configuration


def test_leaving_direct_voice_by_preset_forgets_the_model_it_replaced() -> None:
    base = AppSettingsVNext()
    keyboard = replace(
        base.intent.translation, model="index_translate_35b", connection="public_api"
    )
    configuration = snapshot_preset(
        replace(base, intent=replace(base.intent, translation=keyboard))
    )
    direct = with_self_voice_route(base.intent.translation, GEMINI_LIVE_TRANSLATE_VOICE_ROUTE)
    assert direct.previous_llm_model == base.intent.translation.model
    live = replace(base, intent=replace(base.intent, translation=direct))
    assert not preset_matches(live, configuration)

    applied = materialize_preset(live, configuration).intent.translation
    toggled = with_self_voice_route(
        with_self_voice_route(applied, GEMINI_LIVE_TRANSLATE_VOICE_ROUTE), ASR_LLM_VOICE_ROUTE
    )
    assert (toggled.model, toggled.self_voice_route) == (keyboard.model, ASR_LLM_VOICE_ROUTE)


def test_entering_direct_voice_by_preset_ignores_an_older_restore_model() -> None:
    base = AppSettingsVNext()
    direct = replace(
        base.intent.translation,
        model="index_translate_35b",
        connection="public_api",
        self_voice_route=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    )
    configuration = snapshot_preset(replace(base, intent=replace(base.intent, translation=direct)))
    custom_http = replace(
        base.intent.translation,
        model="custom_http",
        connection="custom_http",
        previous_llm_model="deepseek_v4_flash_41",
    )
    live = replace(base, intent=replace(base.intent, translation=custom_http))

    applied = materialize_preset(live, configuration).intent.translation
    assert with_self_voice_route(applied, ASR_LLM_VOICE_ROUTE).model == direct.model


def test_invalid_snapshot_is_unavailable_without_dropping_another_slot() -> None:
    base = AppSettingsVNext()
    raw = to_dict(base)
    presets = raw["intent"]["presets"]
    configured = snapshot_preset(base)
    configured["languages"]["target_language"] = ""
    presets["slots"][0].update(configuration=configured, revision=1)
    presets["slots"][1].update(configuration=snapshot_preset(base), revision=2)
    presets["retired_configurations"] = [{"headers": {"Authorization": "synthetic-secret"}}]
    loaded = from_dict(raw)
    first, second, third = loaded.intent.presets.slots
    assert first.invalid_configuration and first.configuration is None
    assert second.configuration["languages"]["target_language"] == "en"
    assert third.configuration is None and not third.invalid_configuration
    assert "synthetic-secret" not in to_json_text(loaded)


def test_legacy_slot_does_not_bind_an_http_definition_or_restore_global_broker() -> None:
    base = AppSettingsVNext()
    translation = replace(
        base.intent.translation,
        model="custom_http",
        connection="custom_http",
        http_extension_id="synthetic",
        openrouter_broker_base_url="https://current-broker.invalid",
    )
    live = replace(base, intent=replace(base.intent, translation=translation))
    raw = to_dict(live)
    presets = raw["intent"]["presets"]
    presets["version"] = 1
    configuration = snapshot_preset(live)
    configuration["translation"]["openrouter_broker_base_url"] = "https://previous-broker.invalid"
    presets["slots"][0].update(
        configuration=configuration,
        http_extension_fingerprint="0" * 64,
        revision=1,
    )

    migrated = from_dict(raw)
    first = migrated.intent.presets.slots[0]
    assert first.configuration is not None and first.http_extension_fingerprint is None
    assert not first.invalid_configuration
    assert "openrouter_broker_base_url" not in first.configuration["translation"]
    assert preset_matches(migrated, first.configuration)
    assert materialize_preset(migrated, first.configuration) is migrated
    assert (
        migrated.intent.translation.openrouter_broker_base_url == "https://current-broker.invalid"
    )
    assert "https://previous-broker.invalid" not in to_json_text(migrated)
