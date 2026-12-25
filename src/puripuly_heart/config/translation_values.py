from __future__ import annotations

from enum import Enum

ASR_LLM_VOICE_ROUTE = "asr_llm"
GEMINI_LIVE_TRANSLATE_VOICE_ROUTE = "gemini-4-live-translate"
VOICE_TRANSLATION_ROUTES = (ASR_LLM_VOICE_ROUTE, GEMINI_LIVE_TRANSLATE_VOICE_ROUTE)


class TranslationModel(str, Enum):
    INDEX_TRANSLATE_35B = "index_translate_35b"
    INDEX_TRANSLATE_9B = "index_translate_9b"
    GEMMA4_26B_31B = "gemma4_26b_31b"
    DEEPSEEK_V4_FLASH_41 = "deepseek_v4_flash_41"
    GPT_6_LUNA = "gpt_6_luna"
    QWEN_38_FLASH = "qwen38_flash"
    MANAGED_GEMMA = "managed_gemma"
    MANAGED_GEMMA_26B = "managed_gemma_26b"
    LOCAL_LLM = "local_llm"
    CUSTOM_HTTP = "custom_http"


INDEX_TRANSLATE_MODELS = (
    TranslationModel.INDEX_TRANSLATE_35B,
    TranslationModel.INDEX_TRANSLATE_9B,
)
MANAGED_GEMMA_MODELS = (TranslationModel.MANAGED_GEMMA, TranslationModel.MANAGED_GEMMA_26B)


class TranslationConnection(str, Enum):
    PUBLIC_API = "public_api"
    MANAGED = "managed"
    MANAGED_CHINA = "managed_china"
    CHATGPT = "chatgpt"
    OPENROUTER = "openrouter"
    OPENROUTER_KOREA = "openrouter_korea"
    OFFICIAL_BYOK = "official_byok"
    OLLAMA = "ollama"
    CPU = "cpu"
    GPU = "gpu"
    CUSTOM_HTTP = "custom_http"


TRANSLATION_CONNECTIONS_BY_MODEL: dict[
    TranslationModel,
    tuple[TranslationConnection, ...],
] = {
    TranslationModel.INDEX_TRANSLATE_35B: (TranslationConnection.PUBLIC_API,),
    TranslationModel.INDEX_TRANSLATE_9B: (TranslationConnection.PUBLIC_API,),
    TranslationModel.GEMMA4_26B_31B: (
        TranslationConnection.MANAGED,
        TranslationConnection.OPENROUTER,
        TranslationConnection.OPENROUTER_KOREA,
    ),
    TranslationModel.DEEPSEEK_V4_FLASH_41: (
        TranslationConnection.MANAGED,
        TranslationConnection.MANAGED_CHINA,
        TranslationConnection.OPENROUTER,
        TranslationConnection.OFFICIAL_BYOK,
    ),
    TranslationModel.QWEN_38_FLASH: (TranslationConnection.OFFICIAL_BYOK,),
    TranslationModel.GPT_6_LUNA: (
        TranslationConnection.CHATGPT,
        TranslationConnection.OPENROUTER,
        TranslationConnection.OFFICIAL_BYOK,
    ),
    TranslationModel.MANAGED_GEMMA: (
        TranslationConnection.CPU,
        TranslationConnection.GPU,
    ),
    TranslationModel.MANAGED_GEMMA_26B: (TranslationConnection.GPU,),
    TranslationModel.LOCAL_LLM: (TranslationConnection.OLLAMA,),
    TranslationModel.CUSTOM_HTTP: (TranslationConnection.CUSTOM_HTTP,),
}

TRANSLATION_CONNECTION_PRIORITY: tuple[TranslationConnection, ...] = (
    TranslationConnection.MANAGED,
    TranslationConnection.CHATGPT,
    TranslationConnection.OPENROUTER,
    TranslationConnection.OFFICIAL_BYOK,
)


def supported_translation_connections(
    model: TranslationModel,
) -> tuple[TranslationConnection, ...]:
    return TRANSLATION_CONNECTIONS_BY_MODEL[model]


def default_translation_connection(model: TranslationModel) -> TranslationConnection:
    if model == TranslationModel.CUSTOM_HTTP:
        return TranslationConnection.CUSTOM_HTTP
    supported_connections = supported_translation_connections(model)
    for connection in TRANSLATION_CONNECTION_PRIORITY:
        if connection in supported_connections:
            return connection
    return supported_connections[0]


def provider_llm_for_translation(model: str, connection: str) -> str:
    if model == "gpt_6_luna":
        if connection == "official_byok":
            return "openai"
        if connection == "chatgpt":
            return "chatgpt"
        return "openrouter"
    if model == "deepseek_v4_flash_41":
        return "deepseek" if connection == "official_byok" else "openrouter"
    if model in INDEX_TRANSLATE_MODELS:
        return "index_translate"
    if model in MANAGED_GEMMA_MODELS:
        return "managed_gemma"
    if model == "local_llm":
        return "local_llm"
    if model == "qwen38_flash":
        return "qwen"
    if model != "openrouter_qwen35_flash":
        TranslationModel(model)
    return "openrouter"


__all__ = [
    "ASR_LLM_VOICE_ROUTE",
    "GEMINI_LIVE_TRANSLATE_VOICE_ROUTE",
    "INDEX_TRANSLATE_MODELS",
    "MANAGED_GEMMA_MODELS",
    "TRANSLATION_CONNECTIONS_BY_MODEL",
    "TRANSLATION_CONNECTION_PRIORITY",
    "VOICE_TRANSLATION_ROUTES",
    "TranslationConnection",
    "TranslationModel",
    "default_translation_connection",
    "provider_llm_for_translation",
    "supported_translation_connections",
]
