from __future__ import annotations

from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.config.translation_values import TranslationConnection, TranslationModel

PHOTO_MODEL_ROUTES = {
    "luna": ("managed", "chatgpt", "openai"),
    "gemini": ("gemini",),
    "custom": ("custom",),
}


def photo_model_for_route(route: str) -> str:
    return route if route in {"gemini", "custom"} else "luna"


OVERLAY_MODE_STEAMVR_COMPATIBILITY = "steamvr_compatibility"
OVERLAY_DISTANCE_MIN = 0.5
OVERLAY_DISTANCE_MAX = 2.0
OVERLAY_OFFSET_STEP = 0.05
DESKTOP_OVERLAY_BACKGROUND_ALPHA_STEP = 0.1
OVERLAY_TEXT_SCALE_PRESETS = (
    ("large", 1.05),
    ("normal", 1.0),
    ("small", 0.95),
)
DESKTOP_OVERLAY_REOPEN_FAILURE_REASONS = frozenset(
    {
        "window_configuration_failed",
        "window_reveal_lost",
        "window_visibility_unstable",
    }
)
RECOGNITION_PROVIDERS = (
    STTProviderName.DEEPGRAM,
    STTProviderName.LOCAL_CPU_AUTO,
    STTProviderName.LOCAL_COHERE_NANO,
    STTProviderName.LOCAL_GIGAAM,
    STTProviderName.LOCAL_FUN_ASR_NANO,
    STTProviderName.LOCAL_KANARIA_JAPANESE,
    STTProviderName.LOCAL_COHERE_GPU,
    STTProviderName.LOCAL_QWEN_GPU,
    STTProviderName.ROLLING_FREE,
    STTProviderName.ELEVENLABS_SCRIBE,
    STTProviderName.GEMINI_TRANSCRIBE,
    STTProviderName.SONIOX,
    STTProviderName.QWEN_AUDIO,
    STTProviderName.CUSTOM_OFFLINE,
    STTProviderName.CUSTOM_REALTIME,
)
RECOGNITION_SECTIONS = (
    "settings.stt.section.recommended_cloud",
    "settings.stt.section.recommended_local",
    "settings.stt.section.cloud",
    "settings.stt.section.gpu_inference",
    "settings.stt.section.all_in_one",
    "settings.stt.section.cpu_inference",
    "settings.stt.section.custom",
)
ROLLING_MEMBER_PROVIDERS = frozenset(
    {
        STTProviderName.DEEPGRAM,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.ELEVENLABS_SCRIBE,
    }
)
VOCABULARY_PROVIDERS = frozenset(
    {
        STTProviderName.ROLLING_FREE,
        STTProviderName.DEEPGRAM,
        STTProviderName.SONIOX,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.QWEN_AUDIO,
        STTProviderName.ELEVENLABS_SCRIBE,
    }
)
PEER_LANGUAGE_HINT_PROVIDERS = frozenset(
    {
        STTProviderName.ROLLING_FREE,
        STTProviderName.SONIOX,
        STTProviderName.GEMINI_TRANSCRIBE,
        STTProviderName.QWEN_AUDIO,
    }
)
RECOGNITION_SECTION_BY_PROVIDER: dict[STTProviderName, str] = {
    STTProviderName.ROLLING_FREE: "settings.stt.section.recommended_cloud",
    STTProviderName.QWEN_AUDIO: "settings.stt.section.recommended_cloud",
    STTProviderName.DEEPGRAM: "settings.stt.section.cloud",
    STTProviderName.GEMINI_TRANSCRIBE: "settings.stt.section.cloud",
    STTProviderName.ELEVENLABS_SCRIBE: "settings.stt.section.cloud",
    STTProviderName.SONIOX: "settings.stt.section.recommended_cloud",
    STTProviderName.LOCAL_CPU_AUTO: "settings.stt.section.recommended_local",
    STTProviderName.CUSTOM: "settings.stt.section.custom",
    STTProviderName.CUSTOM_OFFLINE: "settings.stt.section.custom",
    STTProviderName.CUSTOM_REALTIME: "settings.stt.section.custom",
    STTProviderName.LOCAL_QWEN_GPU: "settings.stt.section.gpu_inference",
    STTProviderName.LOCAL_COHERE_GPU: "settings.stt.section.gpu_inference",
    STTProviderName.LOCAL_COHERE_NANO: "settings.stt.section.cpu_inference",
    STTProviderName.LOCAL_GIGAAM: "settings.stt.section.cpu_inference",
    STTProviderName.LOCAL_FUN_ASR_NANO: "settings.stt.section.cpu_inference",
    STTProviderName.LOCAL_KANARIA_JAPANESE: "settings.stt.section.cpu_inference",
}
TRANSLATION_MODEL_LABEL_KEYS = {
    TranslationModel.INDEX_TRANSLATE_35B: "provider.index_translate_35b",
    TranslationModel.MANAGED_GEMMA: "provider.managed_gemma",
    TranslationModel.MANAGED_GEMMA_26B: "provider.managed_gemma_26b",
    TranslationModel.GEMMA4_26B_31B: "provider.gemma4_26b_31b",
    TranslationModel.DEEPSEEK_V4_FLASH_41: "provider.deepseek_v4_flash_41",
    TranslationModel.GPT_6_LUNA: "provider.gpt_6_luna",
    TranslationModel.QWEN_38_FLASH: "provider.qwen38_flash",
    TranslationModel.LOCAL_LLM: "provider.local_llms",
    TranslationModel.CUSTOM_HTTP: "provider.custom_http",
}
LOCAL_RECOGNITION_PROVIDERS = frozenset(
    {
        STTProviderName.LOCAL_CPU_AUTO,
        STTProviderName.LOCAL_COHERE_NANO,
        STTProviderName.LOCAL_GIGAAM,
        STTProviderName.LOCAL_FUN_ASR_NANO,
        STTProviderName.LOCAL_KANARIA_JAPANESE,
        STTProviderName.LOCAL_QWEN_GPU,
        STTProviderName.LOCAL_COHERE_GPU,
    }
)
TRANSLATION_CONNECTION_LABEL_KEYS = {
    TranslationConnection.PUBLIC_API: "settings.translation_connection.public_api",
    TranslationConnection.CPU: "settings.translation_connection.cpu",
    TranslationConnection.GPU: "settings.translation_connection.gpu",
    TranslationConnection.MANAGED: "settings.translation_connection.managed",
    TranslationConnection.MANAGED_CHINA: "settings.translation_connection.managed_china",
    TranslationConnection.CHATGPT: "settings.translation_connection.chatgpt",
    TranslationConnection.OPENROUTER: "settings.translation_connection.openrouter",
    TranslationConnection.OPENROUTER_KOREA: "settings.translation_connection.openrouter_korea",
    TranslationConnection.OLLAMA: "settings.translation_connection.ollama",
    TranslationConnection.CUSTOM_HTTP: "settings.translation_connection.custom_http",
}
OFFICIAL_CONNECTION_LABEL_KEYS = {
    TranslationModel.DEEPSEEK_V4_FLASH_41: "settings.translation_connection.deepseek_api",
    TranslationModel.QWEN_38_FLASH: "settings.translation_connection.alibaba_model_studio",
    TranslationModel.GPT_6_LUNA: "settings.translation_connection.openai_api",
}
TRANSLATION_CONNECTION_DESCRIPTION_KEYS = {
    TranslationConnection.CHATGPT: "settings.translation_connection.chatgpt.description",
    TranslationConnection.OPENROUTER_KOREA: (
        "settings.translation_connection.openrouter_korea.description"
    ),
}
TRANSLATION_MODELS = (
    TranslationModel.INDEX_TRANSLATE_35B,
    TranslationModel.MANAGED_GEMMA,
    TranslationModel.MANAGED_GEMMA_26B,
    TranslationModel.GEMMA4_26B_31B,
    TranslationModel.DEEPSEEK_V4_FLASH_41,
    TranslationModel.GPT_6_LUNA,
    TranslationModel.LOCAL_LLM,
    TranslationModel.CUSTOM_HTTP,
    TranslationModel.QWEN_38_FLASH,
)
TRANSLATION_SECTIONS = (
    "settings.translation_model.section.recommended_cloud",
    "settings.translation_model.section.local",
    "settings.translation_model.section.all_in_one",
    "settings.translation_model.section.user_settings",
    "settings.translation_model.section.others",
)
TRANSLATION_SECTION_BY_MODEL: dict[TranslationModel, str] = {
    TranslationModel.INDEX_TRANSLATE_35B: "settings.translation_model.section.recommended_cloud",
    TranslationModel.MANAGED_GEMMA: "settings.translation_model.section.local",
    TranslationModel.MANAGED_GEMMA_26B: "settings.translation_model.section.local",
    TranslationModel.GEMMA4_26B_31B: "settings.translation_model.section.recommended_cloud",
    TranslationModel.DEEPSEEK_V4_FLASH_41: "settings.translation_model.section.recommended_cloud",
    TranslationModel.GPT_6_LUNA: "settings.translation_model.section.recommended_cloud",
    TranslationModel.LOCAL_LLM: "settings.translation_model.section.user_settings",
    TranslationModel.CUSTOM_HTTP: "settings.translation_model.section.user_settings",
    TranslationModel.QWEN_38_FLASH: "settings.translation_model.section.others",
}


def translation_connection_label_key(
    connection: TranslationConnection, model: TranslationModel
) -> str:
    if connection == TranslationConnection.OFFICIAL_BYOK:
        return OFFICIAL_CONNECTION_LABEL_KEYS[model]
    return TRANSLATION_CONNECTION_LABEL_KEYS[connection]
