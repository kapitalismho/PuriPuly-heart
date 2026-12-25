from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from puripuly_heart.core.language import SUPPORTED_LANGUAGES

OscParameterType = Literal["bool", "int"]

OSC_PARAMETER_PREFIX: Final = "PuriPuly_"
OSC_PARAMETER_ADDRESS_PREFIX: Final = "/avatar/parameters/"
OSC_AVATAR_CHANGE_ADDRESS: Final = "/avatar/change"
OSC_MUTE_SELF_ADDRESS: Final = f"{OSC_PARAMETER_ADDRESS_PREFIX}MuteSelf"


@dataclass(frozen=True, slots=True)
class OscParameterDefinition:
    name: str
    value_type: OscParameterType
    target: str

    @property
    def address(self) -> str:
        return f"{OSC_PARAMETER_ADDRESS_PREFIX}{self.name}"


BOOLEAN_CONTROLS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "PuriPuly_Talk": "self_capture",
        "PuriPuly_Listen": "peer_capture",
        "PuriPuly_Trans": "translation",
        "PuriPuly_Captions": "captions",
        "PuriPuly_PeerAuto": "peer_source_mode",
        "PuriPuly_MuteSync": "vrc_mic_intercept",
        "PuriPuly_ChatboxSource": "chatbox_include_source",
    }
)

INTEGER_CONTROLS: Final[Mapping[str, str]] = MappingProxyType(
    {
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
)

OSC_PARAMETER_DEFINITIONS: Final[Mapping[str, OscParameterDefinition]] = MappingProxyType(
    {
        **{
            name: OscParameterDefinition(name, "bool", target)
            for name, target in BOOLEAN_CONTROLS.items()
        },
        **{
            name: OscParameterDefinition(name, "int", target)
            for name, target in INTEGER_CONTROLS.items()
        },
    }
)

OSC_BOOLEAN_PARAMETER_NAMES: Final = tuple(BOOLEAN_CONTROLS)
OSC_INTEGER_PARAMETER_NAMES: Final = tuple(INTEGER_CONTROLS)

ASR_IDS: Final[Mapping[int, str]] = MappingProxyType(
    {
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
        17: "local_gigaam",
        18: "local_cohere_gpu",
        19: "local_cohere_nano",
    }
)

TRANSLATION_MODEL_IDS: Final[Mapping[int, str]] = MappingProxyType(
    {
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
)

TRANSLATION_CONNECTION_BY_MODEL_ID: Final[Mapping[int, str]] = MappingProxyType(
    {
        10: "cpu",
        11: "gpu",
        15: "gpu",
        16: "public_api",
        17: "public_api",
    }
)


_LANGUAGE_ABI_ENTRIES: Final[tuple[tuple[int, str], ...]] = (
    (0, "ar"),
    (1, "bg"),
    (2, "ca"),
    (3, "cs"),
    (4, "da"),
    (5, "de"),
    (6, "el"),
    (7, "en"),
    (8, "es"),
    (9, "et"),
    (10, "fi"),
    (11, "fr"),
    (12, "hi"),
    (13, "hu"),
    (14, "id"),
    (15, "it"),
    (16, "ja"),
    (17, "ko"),
    (18, "lt"),
    (19, "lv"),
    (20, "ms"),
    (21, "nl"),
    (22, "no"),
    (23, "pl"),
    (24, "pt"),
    (25, "ro"),
    (26, "ru"),
    (27, "sk"),
    (28, "sv"),
    (29, "th"),
    (30, "tr"),
    (31, "uk"),
    (32, "vi"),
    (33, "zh-CN"),
    (34, "zh-TW"),
)

if {code for _identifier, code in _LANGUAGE_ABI_ENTRIES} != set(SUPPORTED_LANGUAGES):
    raise RuntimeError("OSC language ABI must cover SUPPORTED_LANGUAGES exactly")

LANGUAGE_IDS: Final[Mapping[int, str]] = MappingProxyType(dict(_LANGUAGE_ABI_ENTRIES))
SECONDARY_LANGUAGE_NONE_ID: Final = 255
SECONDARY_LANGUAGE_IDS: Final[Mapping[int, str]] = MappingProxyType(
    {**LANGUAGE_IDS, SECONDARY_LANGUAGE_NONE_ID: ""}
)
PRESET_IDS: Final[Mapping[int, str]] = MappingProxyType({0: "", 1: "1", 2: "2", 3: "3"})
ASR_ID_BY_PROVIDER: Final[Mapping[str, int]] = MappingProxyType(
    {
        **{value: identifier for identifier, value in ASR_IDS.items()},
        "local_cpu_auto": 0,
        "custom": 8,
    }
)
TRANSLATION_MODEL_ID_BY_VALUE: Final[Mapping[str, int]] = MappingProxyType(
    {
        **{value: identifier for identifier, value in TRANSLATION_MODEL_IDS.items()},
        "gemma4_26b_31b": 0,
        "managed_gemma": 10,
    }
)
TRANSLATION_MODEL_ID_BY_SELECTION: Final[Mapping[tuple[str, str], int]] = MappingProxyType(
    {
        ("managed_gemma", "cpu"): 10,
        ("managed_gemma", "gpu"): 11,
        ("managed_gemma_26b", "gpu"): 15,
        ("index_translate_35b", "public_api"): 16,
        ("index_translate_9b", "public_api"): 17,
    }
)
LANGUAGE_ID_BY_CODE: Final[Mapping[str, int]] = MappingProxyType(
    {value: identifier for identifier, value in LANGUAGE_IDS.items()}
)
SECONDARY_LANGUAGE_ID_BY_CODE: Final[Mapping[str, int]] = MappingProxyType(
    {value: identifier for identifier, value in SECONDARY_LANGUAGE_IDS.items()}
)
OSC_INTEGER_REGISTRIES: Final[Mapping[str, Mapping[int, str]]] = MappingProxyType(
    {
        "PuriPuly_SelfSrcLang": LANGUAGE_IDS,
        "PuriPuly_SelfDstLang": LANGUAGE_IDS,
        "PuriPuly_SelfDstLang2": SECONDARY_LANGUAGE_IDS,
        "PuriPuly_PeerSrcLang": LANGUAGE_IDS,
        "PuriPuly_PeerDstLang": LANGUAGE_IDS,
        "PuriPuly_SelfASR": ASR_IDS,
        "PuriPuly_PeerASR": ASR_IDS,
        "PuriPuly_Translator": TRANSLATION_MODEL_IDS,
        "PuriPuly_SelfSrcLang2": SECONDARY_LANGUAGE_IDS,
        "PuriPuly_Preset": PRESET_IDS,
    }
)


def parameter_definition(name: str) -> OscParameterDefinition:
    try:
        return OSC_PARAMETER_DEFINITIONS[name]
    except KeyError as exc:
        raise ValueError(f"unknown PuriPuly OSC parameter: {name}") from exc


def parameter_definition_for_address(address: str) -> OscParameterDefinition:
    if not isinstance(address, str) or not address.startswith(OSC_PARAMETER_ADDRESS_PREFIX):
        raise ValueError(f"unsupported OSC control address: {address!r}")
    return parameter_definition(address[len(OSC_PARAMETER_ADDRESS_PREFIX) :])


def registry_for_parameter(name: str) -> Mapping[int, str] | None:
    return OSC_INTEGER_REGISTRIES.get(name)


def translation_model_id_for_selection(model: str, connection: str) -> int:
    if model in {"managed_gemma", "managed_gemma_26b"}:
        return TRANSLATION_MODEL_ID_BY_SELECTION[(model, connection)]
    return TRANSLATION_MODEL_ID_BY_VALUE[model]


def is_puripuly_parameter_address(address: str) -> bool:
    return (
        isinstance(address, str)
        and address.startswith(f"{OSC_PARAMETER_ADDRESS_PREFIX}{OSC_PARAMETER_PREFIX}")
        and address[len(OSC_PARAMETER_ADDRESS_PREFIX) :] in OSC_PARAMETER_DEFINITIONS
    )


__all__ = [
    "ASR_IDS",
    "ASR_ID_BY_PROVIDER",
    "BOOLEAN_CONTROLS",
    "INTEGER_CONTROLS",
    "LANGUAGE_IDS",
    "LANGUAGE_ID_BY_CODE",
    "OSC_AVATAR_CHANGE_ADDRESS",
    "OSC_BOOLEAN_PARAMETER_NAMES",
    "OSC_INTEGER_PARAMETER_NAMES",
    "OSC_INTEGER_REGISTRIES",
    "OSC_MUTE_SELF_ADDRESS",
    "OSC_PARAMETER_ADDRESS_PREFIX",
    "OSC_PARAMETER_DEFINITIONS",
    "OSC_PARAMETER_PREFIX",
    "PRESET_IDS",
    "SECONDARY_LANGUAGE_IDS",
    "SECONDARY_LANGUAGE_ID_BY_CODE",
    "SECONDARY_LANGUAGE_NONE_ID",
    "OscParameterDefinition",
    "OscParameterType",
    "TRANSLATION_MODEL_IDS",
    "TRANSLATION_CONNECTION_BY_MODEL_ID",
    "TRANSLATION_MODEL_ID_BY_VALUE",
    "TRANSLATION_MODEL_ID_BY_SELECTION",
    "is_puripuly_parameter_address",
    "parameter_definition",
    "parameter_definition_for_address",
    "registry_for_parameter",
    "translation_model_id_for_selection",
]
