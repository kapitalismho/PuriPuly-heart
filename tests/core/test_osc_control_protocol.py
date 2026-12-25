from __future__ import annotations

import pytest

from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.osc.control_codec import (
    OscControlCodecError,
    UnknownOscControlValueError,
    decode_control_message,
    encode_control_message,
)
from puripuly_heart.core.osc.control_schema import (
    ASR_IDS,
    BOOLEAN_CONTROLS,
    INTEGER_CONTROLS,
    LANGUAGE_IDS,
    OSC_BOOLEAN_PARAMETER_NAMES,
    OSC_INTEGER_PARAMETER_NAMES,
    OSC_PARAMETER_DEFINITIONS,
    PRESET_IDS,
    SECONDARY_LANGUAGE_IDS,
    TRANSLATION_CONNECTION_BY_MODEL_ID,
    TRANSLATION_MODEL_ID_BY_SELECTION,
    TRANSLATION_MODEL_ID_BY_VALUE,
    TRANSLATION_MODEL_IDS,
    translation_model_id_for_selection,
)


@pytest.mark.parametrize("identifier", [3, 5, 6])
def test_retired_translation_ids_are_rejected(identifier: int) -> None:
    assert identifier not in TRANSLATION_MODEL_IDS
    with pytest.raises(UnknownOscControlValueError):
        decode_control_message("/avatar/parameters/PuriPuly_Translator", identifier)
    assert set(LANGUAGE_IDS.values()) == set(SUPPORTED_LANGUAGES)
    assert len(LANGUAGE_IDS) == len(set(LANGUAGE_IDS.values()))


def test_translation_model_publish_ids_cover_every_product_model() -> None:
    from puripuly_heart.app.ports.osc_control import TRANSLATION_MODEL_ID_BY_VALUE
    from puripuly_heart.config.translation_values import TranslationModel

    assert {model.value for model in TranslationModel} <= set(TRANSLATION_MODEL_ID_BY_VALUE)


def test_luna_osc_selection_has_new_id_and_keeps_both_connections() -> None:
    message = decode_control_message("/avatar/parameters/PuriPuly_Translator", 14)
    assert message.value == 14
    assert TRANSLATION_MODEL_IDS[message.value] == "gpt_6_luna"
    assert translation_model_id_for_selection("gpt_6_luna", "openrouter") == 14
    assert translation_model_id_for_selection("gpt_6_luna", "official_byok") == 14
    assert TRANSLATION_CONNECTION_BY_MODEL_ID.get(14) is None


def test_gemma_26b_osc_selection_is_additive_gpu_only_and_preserves_e4b() -> None:
    message = decode_control_message("/avatar/parameters/PuriPuly_Translator", 15)
    assert TRANSLATION_MODEL_IDS[message.value] == "managed_gemma_26b"
    assert TRANSLATION_CONNECTION_BY_MODEL_ID[message.value] == "gpu"
    assert translation_model_id_for_selection("managed_gemma_26b", "gpu") == 15
    assert translation_model_id_for_selection("managed_gemma", "cpu") == 10
    assert translation_model_id_for_selection("managed_gemma", "gpu") == 11
    with pytest.raises(KeyError):
        translation_model_id_for_selection("managed_gemma_26b", "cpu")


@pytest.mark.parametrize(
    ("identifier", "model"), [(16, "index_translate_35b"), (17, "index_translate_9b")]
)
def test_index_osc_selection_uses_append_only_public_api_id(identifier: int, model: str) -> None:
    message = decode_control_message("/avatar/parameters/PuriPuly_Translator", identifier)
    assert TRANSLATION_MODEL_IDS[message.value] == model
    assert TRANSLATION_CONNECTION_BY_MODEL_ID[message.value] == "public_api"
    assert TRANSLATION_MODEL_ID_BY_VALUE[model] == identifier
    assert translation_model_id_for_selection(model, "public_api") == identifier
    assert encode_control_message(message.name, message.value) == (
        "/avatar/parameters/PuriPuly_Translator",
        identifier,
    )


@pytest.mark.parametrize("parameter", ["PuriPuly_SelfSrcLang2", "PuriPuly_SelfDstLang2"])
def test_codec_validates_absolute_boolean_and_integer_controls(parameter: str) -> None:
    bool_message = decode_control_message("/avatar/parameters/PuriPuly_Talk", True)
    integer_message = decode_control_message("/avatar/parameters/PuriPuly_SelfASR", 5)
    secondary_off = decode_control_message(
        f"/avatar/parameters/{parameter}",
        255,
    )

    assert bool_message.name == "PuriPuly_Talk"
    assert bool_message.value is True
    assert integer_message.value == 5
    assert secondary_off.value == 255
    assert encode_control_message("PuriPuly_Translator", 2) == (
        "/avatar/parameters/PuriPuly_Translator",
        2,
    )


def test_codec_rejects_wrong_types_unknown_ids_and_unknown_parameters() -> None:
    with pytest.raises(OscControlCodecError):
        decode_control_message("/avatar/parameters/PuriPuly_Talk", 1)
    with pytest.raises(UnknownOscControlValueError):
        decode_control_message("/avatar/parameters/PuriPuly_SelfASR", 99)
    for identifier in (6, 15, 16):
        for channel in ("Self", "Peer"):
            with pytest.raises(UnknownOscControlValueError):
                decode_control_message(f"/avatar/parameters/PuriPuly_{channel}ASR", identifier)
    with pytest.raises(UnknownOscControlValueError):
        decode_control_message("/avatar/parameters/PuriPuly_Translator", 12)
    with pytest.raises(OscControlCodecError):
        decode_control_message("/avatar/parameters/PuriPuly_Unknown", True)


@pytest.mark.parametrize(
    ("asr_id", "provider"),
    [
        (0, "local_cpu_auto"),
        (1, "local_cpu_auto"),
        (2, "local_kanaria_ja"),
        (3, "local_cpu_auto"),
        (10, "gemini_transcribe"),
        (11, "elevenlabs_scribe"),
        (12, "qwen_audio"),
        (13, "rolling_free"),
        (14, "local_fun_asr_nano"),
        (18, "local_cohere_gpu"),
        (19, "local_cohere_nano"),
        (17, "local_gigaam"),
    ],
)
def test_codec_round_trips_new_asr_ids(asr_id: int, provider: str) -> None:
    for parameter in ("PuriPuly_SelfASR", "PuriPuly_PeerASR"):
        message = decode_control_message(f"/avatar/parameters/{parameter}", asr_id)
        assert message.value == asr_id
        assert ASR_IDS[message.value] == provider


def test_osc_public_abi_snapshot_is_append_only_and_exact() -> None:
    assert OSC_BOOLEAN_PARAMETER_NAMES == (
        "PuriPuly_Talk",
        "PuriPuly_Listen",
        "PuriPuly_Trans",
        "PuriPuly_Captions",
        "PuriPuly_PeerAuto",
        "PuriPuly_MuteSync",
        "PuriPuly_ChatboxSource",
    )
    assert OSC_INTEGER_PARAMETER_NAMES == (
        "PuriPuly_SelfSrcLang",
        "PuriPuly_SelfDstLang",
        "PuriPuly_SelfDstLang2",
        "PuriPuly_PeerSrcLang",
        "PuriPuly_PeerDstLang",
        "PuriPuly_SelfASR",
        "PuriPuly_PeerASR",
        "PuriPuly_Translator",
        "PuriPuly_SelfSrcLang2",
        "PuriPuly_Preset",
    )
    assert dict(BOOLEAN_CONTROLS) == {
        "PuriPuly_Talk": "self_capture",
        "PuriPuly_Listen": "peer_capture",
        "PuriPuly_Trans": "translation",
        "PuriPuly_Captions": "captions",
        "PuriPuly_PeerAuto": "peer_source_mode",
        "PuriPuly_MuteSync": "vrc_mic_intercept",
        "PuriPuly_ChatboxSource": "chatbox_include_source",
    }
    assert dict(INTEGER_CONTROLS) == {
        "PuriPuly_SelfSrcLang": "languages.source_language",
        "PuriPuly_SelfDstLang": "languages.target_language",
        "PuriPuly_SelfDstLang2": "languages.secondary_target_language",
        "PuriPuly_PeerSrcLang": "languages.peer_source_language",
        "PuriPuly_PeerDstLang": "languages.peer_target_language",
        "PuriPuly_SelfASR": "stt.provider",
        "PuriPuly_PeerASR": "peer_stt.provider",
        "PuriPuly_Translator": "translation.selection",
        "PuriPuly_SelfSrcLang2": "languages.secondary_source_language",
        "PuriPuly_Preset": "presets.active_slot",
    }
    assert tuple(
        (name, definition.value_type, definition.target)
        for name, definition in OSC_PARAMETER_DEFINITIONS.items()
    ) == (
        ("PuriPuly_Talk", "bool", "self_capture"),
        ("PuriPuly_Listen", "bool", "peer_capture"),
        ("PuriPuly_Trans", "bool", "translation"),
        ("PuriPuly_Captions", "bool", "captions"),
        ("PuriPuly_PeerAuto", "bool", "peer_source_mode"),
        ("PuriPuly_MuteSync", "bool", "vrc_mic_intercept"),
        ("PuriPuly_ChatboxSource", "bool", "chatbox_include_source"),
        ("PuriPuly_SelfSrcLang", "int", "languages.source_language"),
        ("PuriPuly_SelfDstLang", "int", "languages.target_language"),
        (
            "PuriPuly_SelfDstLang2",
            "int",
            "languages.secondary_target_language",
        ),
        ("PuriPuly_PeerSrcLang", "int", "languages.peer_source_language"),
        ("PuriPuly_PeerDstLang", "int", "languages.peer_target_language"),
        ("PuriPuly_SelfASR", "int", "stt.provider"),
        ("PuriPuly_PeerASR", "int", "peer_stt.provider"),
        ("PuriPuly_Translator", "int", "translation.selection"),
        ("PuriPuly_SelfSrcLang2", "int", "languages.secondary_source_language"),
        ("PuriPuly_Preset", "int", "presets.active_slot"),
    )
    assert dict(ASR_IDS) == {
        0: "local_cpu_auto",
        1: "local_cpu_auto",
        2: "local_kanaria_ja",
        3: "local_cpu_auto",
        4: "local_qwen_gpu",
        5: "deepgram",
        7: "soniox",
        8: "custom_offline",
        9: "custom_realtime",
        10: "gemini_transcribe",
        11: "elevenlabs_scribe",
        12: "qwen_audio",
        13: "rolling_free",
        14: "local_fun_asr_nano",
        18: "local_cohere_gpu",
        19: "local_cohere_nano",
        17: "local_gigaam",
    }
    assert dict(TRANSLATION_MODEL_IDS) == {
        0: "gemma4_26b_31b",
        1: "gemma4_26b_31b",
        2: "gemma4_26b_31b",
        7: "qwen38_flash",
        8: "local_llm",
        9: "custom_http",
        10: "managed_gemma",
        11: "managed_gemma",
        13: "deepseek_v4_flash_41",
        14: "gpt_6_luna",
        15: "managed_gemma_26b",
        16: "index_translate_35b",
        17: "index_translate_9b",
    }
    assert dict(TRANSLATION_CONNECTION_BY_MODEL_ID) == {
        10: "cpu",
        11: "gpu",
        15: "gpu",
        16: "public_api",
        17: "public_api",
    }
    assert dict(TRANSLATION_MODEL_ID_BY_SELECTION) == {
        ("managed_gemma", "cpu"): 10,
        ("managed_gemma", "gpu"): 11,
        ("managed_gemma_26b", "gpu"): 15,
        ("index_translate_35b", "public_api"): 16,
        ("index_translate_9b", "public_api"): 17,
    }
    assert dict(LANGUAGE_IDS) == {
        0: "ar",
        1: "bg",
        2: "ca",
        3: "cs",
        4: "da",
        5: "de",
        6: "el",
        7: "en",
        8: "es",
        9: "et",
        10: "fi",
        11: "fr",
        12: "hi",
        13: "hu",
        14: "id",
        15: "it",
        16: "ja",
        17: "ko",
        18: "lt",
        19: "lv",
        20: "ms",
        21: "nl",
        22: "no",
        23: "pl",
        24: "pt",
        25: "ro",
        26: "ru",
        27: "sk",
        28: "sv",
        29: "th",
        30: "tr",
        31: "uk",
        32: "vi",
        33: "zh-CN",
        34: "zh-TW",
    }
    assert dict(SECONDARY_LANGUAGE_IDS) == {
        **dict(LANGUAGE_IDS),
        255: "",
    }
    assert dict(PRESET_IDS) == {0: "", 1: "1", 2: "2", 3: "3"}


def test_preset_selector_accepts_only_registered_integer_ids() -> None:
    for value in range(4):
        message = decode_control_message("/avatar/parameters/PuriPuly_Preset", value)
        assert message.name == "PuriPuly_Preset"
        assert message.value == value
        assert encode_control_message("PuriPuly_Preset", value) == (
            "/avatar/parameters/PuriPuly_Preset",
            value,
        )
    for value in (-1, 4, 99, True):
        with pytest.raises(OscControlCodecError):
            decode_control_message("/avatar/parameters/PuriPuly_Preset", value)
