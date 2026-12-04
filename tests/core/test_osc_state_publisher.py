from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.app.ports.osc_control import OSC_PARAMETER_DEFINITIONS
from puripuly_heart.app.services.osc.state_publisher import (
    OscCanonicalState,
    OscStatePublisher,
    state_from_settings,
)
from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.config.settings_vnext import migration, serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import TranslationConnection, TranslationModel


class FakeSender:
    def __init__(self) -> None:
        self.messages: list[tuple[str, object]] = []

    def send_message(self, address: str, *values: object) -> None:
        self.messages.append((address, values[0] if len(values) == 1 else tuple(values)))

    def send_chatbox(self, text: str) -> None:
        raise AssertionError(text)

    def send_typing(self, is_typing: bool) -> None:
        raise AssertionError(is_typing)


def test_state_publisher_sends_full_snapshot_then_only_deltas() -> None:
    sender = FakeSender()
    publisher = OscStatePublisher(sender)
    state = OscCanonicalState()

    full = publisher.start(state)
    assert len(full) == len(OSC_PARAMETER_DEFINITIONS)
    assert len(sender.messages) == len(OSC_PARAMETER_DEFINITIONS)
    assert (
        "/avatar/parameters/PuriPuly_SelfDstLang2",
        255,
    ) in sender.messages
    assert ("/avatar/parameters/PuriPuly_SelfSrcLang2", 255) in sender.messages
    assert (
        "/avatar/parameters/PuriPuly_ChatboxSource",
        False,
    ) in sender.messages
    assert publisher.is_echo("PuriPuly_Trans", False) is True
    assert publisher.is_echo("PuriPuly_Trans", True) is False

    changed = publisher.publish_delta(OscCanonicalState(translation=True, mute_sync=True))
    assert {item.parameter for item in changed} == {"PuriPuly_Trans", "PuriPuly_MuteSync"}


def test_osc_snapshot_reports_off_for_an_invalid_persisted_secondary_source() -> None:
    raw = serialization.to_dict(AppSettingsVNext())
    raw["intent"]["stt"]["provider"] = "soniox"
    raw["intent"]["languages"]["secondary_source_language"] = "en-GB"
    settings = migration.from_dict(raw)
    sender = FakeSender()

    OscStatePublisher(sender).start(state_from_settings(settings))

    assert ("/avatar/parameters/PuriPuly_SelfSrcLang2", 255) in sender.messages


@pytest.mark.parametrize(
    ("state_field", "parameter"),
    [
        ("self_capture", "PuriPuly_Talk"),
        ("peer_capture", "PuriPuly_Listen"),
        ("translation", "PuriPuly_Trans"),
        ("captions", "PuriPuly_Captions"),
        ("peer_source_auto", "PuriPuly_PeerAuto"),
        ("mute_sync", "PuriPuly_MuteSync"),
        ("chatbox_source", "PuriPuly_ChatboxSource"),
    ],
)
def test_state_projection_preserves_abi_order_and_boolean_fields(
    state_field: str, parameter: str
) -> None:
    state = replace(OscCanonicalState(), **{state_field: True})
    values = OscStatePublisher.values_for_state(state)

    assert tuple(values) == tuple(OSC_PARAMETER_DEFINITIONS)
    assert [name for name, value in values.items() if value is True] == [parameter]


def test_state_publisher_full_snapshot_republishes_after_discovery() -> None:
    sender = FakeSender()
    publisher = OscStatePublisher(sender)
    state = OscCanonicalState()

    publisher.start(state)
    publisher.on_discovery(state)

    assert len(sender.messages) == 2 * len(OSC_PARAMETER_DEFINITIONS)


@pytest.mark.parametrize(
    ("model", "connection", "expected_id"),
    [
        (TranslationModel.GEMMA4_26B_31B, TranslationConnection.MANAGED, 0),
        (TranslationModel.GEMMA4_26B_31B, TranslationConnection.OPENROUTER, 0),
        (TranslationModel.GPT_6_LUNA, TranslationConnection.OPENROUTER, 14),
        (TranslationModel.CUSTOM_HTTP, TranslationConnection.CUSTOM_HTTP, 9),
        (TranslationModel.MANAGED_GEMMA, TranslationConnection.CPU, 10),
        (TranslationModel.MANAGED_GEMMA, TranslationConnection.GPU, 11),
        (TranslationModel.DEEPSEEK_V4_FLASH_41, TranslationConnection.OPENROUTER, 13),
        (TranslationModel.DEEPSEEK_V4_FLASH_41, TranslationConnection.OFFICIAL_BYOK, 13),
    ],
)
def test_state_publisher_uses_translation_selection_ids(
    model: TranslationModel,
    connection: TranslationConnection,
    expected_id: int,
) -> None:
    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            translation=replace(
                baseline.intent.translation,
                model=model.value,
                connection=connection.value,
            ),
        ),
    )
    state = state_from_settings(settings)
    sender = FakeSender()

    OscStatePublisher(sender).start(state)

    assert ("/avatar/parameters/PuriPuly_Translator", expected_id) in sender.messages


@pytest.mark.parametrize(
    ("provider", "expected_id"),
    [
        (STTProviderName.LOCAL_CPU_AUTO, 0),
        (STTProviderName.LOCAL_GRANITE, 16),
        (STTProviderName.LOCAL_GIGAAM, 17),
        (STTProviderName.LOCAL_PARAKEET_JAPANESE, 2),
        (STTProviderName.LOCAL_QWEN_GPU, 4),
        (STTProviderName.LOCAL_FUN_ASR_NANO, 14),
        (STTProviderName.LOCAL_FUN_ASR_MLT_NANO, 15),
        (STTProviderName.CUSTOM_OFFLINE, 8),
        (STTProviderName.CUSTOM_REALTIME, 9),
        (STTProviderName.CUSTOM, 8),
        (STTProviderName.QWEN_AUDIO, 12),
        (STTProviderName.GEMINI_TRANSCRIBE, 10),
        (STTProviderName.ELEVENLABS_SCRIBE, 11),
        (STTProviderName.ROLLING_FREE, 13),
    ],
)
def test_state_publisher_publishes_custom_asr_ids(
    provider: STTProviderName,
    expected_id: int,
) -> None:
    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            stt=replace(baseline.intent.stt, provider=provider.value),
        ),
    )
    sender = FakeSender()

    OscStatePublisher(sender).start(state_from_settings(settings))

    assert ("/avatar/parameters/PuriPuly_SelfASR", expected_id) in sender.messages


@pytest.mark.parametrize(
    ("provider", "expected_id"),
    [
        (STTProviderName.LOCAL_CPU_AUTO, 0),
        (STTProviderName.LOCAL_GRANITE, 16),
        (STTProviderName.LOCAL_GIGAAM, 17),
        (STTProviderName.LOCAL_PARAKEET_JAPANESE, 2),
        (STTProviderName.LOCAL_QWEN_GPU, 4),
        (STTProviderName.LOCAL_FUN_ASR_NANO, 14),
        (STTProviderName.LOCAL_FUN_ASR_MLT_NANO, 15),
        (STTProviderName.GEMINI_TRANSCRIBE, 10),
        (STTProviderName.ELEVENLABS_SCRIBE, 11),
        (STTProviderName.QWEN_AUDIO, 12),
        (STTProviderName.ROLLING_FREE, 13),
    ],
)
def test_state_publisher_publishes_peer_asr_ids_for_new_providers(
    provider: STTProviderName,
    expected_id: int,
) -> None:
    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            peer_stt=replace(baseline.intent.peer_stt, provider=provider.value),
        ),
    )
    sender = FakeSender()

    OscStatePublisher(sender).start(state_from_settings(settings))

    assert ("/avatar/parameters/PuriPuly_PeerASR", expected_id) in sender.messages


@pytest.mark.parametrize("provider", ["local_orukeet", "local_parakeet_v3", "local_qwen"])
def test_retired_cpu_settings_publish_only_the_canonical_auto_slot(provider: str) -> None:
    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            stt=replace(baseline.intent.stt, provider=provider),
            peer_stt=replace(baseline.intent.peer_stt, provider=provider),
        ),
    )
    sender = FakeSender()

    OscStatePublisher(sender).start(state_from_settings(settings))

    assert ("/avatar/parameters/PuriPuly_SelfASR", 0) in sender.messages
    assert ("/avatar/parameters/PuriPuly_PeerASR", 0) in sender.messages


def test_partial_local_state_send_preserves_prefix_cache_and_failed_parameter() -> None:
    from puripuly_heart.app.services.osc.state_publisher import OscStatePublicationError

    class PartialSender(FakeSender):
        fail = True

        def send_message(self, address: str, *values: object) -> None:
            if self.fail and len(self.messages) == 2:
                raise OSError(5, "forbidden-udp-body")
            super().send_message(address, *values)

    sender = PartialSender()
    publisher = OscStatePublisher(sender)
    with pytest.raises(OscStatePublicationError) as caught:
        publisher.start(OscCanonicalState())
    failure = caught.value
    assert failure.completed == 2
    assert failure.requested == len(OSC_PARAMETER_DEFINITIONS)
    assert len(publisher.last_published) == 2
    assert failure.parameter not in publisher.last_published
    assert isinstance(failure.__cause__, OSError)
    assert failure.__cause__.errno == 5
    assert "forbidden-udp-body" not in str(failure)
    sender.fail = False
    remaining = publisher.publish_delta(OscCanonicalState())
    assert len(remaining) == len(OSC_PARAMETER_DEFINITIONS) - failure.completed
    assert len(publisher.last_published) == len(OSC_PARAMETER_DEFINITIONS)
