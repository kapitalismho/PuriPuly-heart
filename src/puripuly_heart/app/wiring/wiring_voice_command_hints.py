from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace

from puripuly_heart.app.services.local_asr.local_asr_selection import (
    local_asr_uses_kanaria_hotwords,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_stt_provider_request_from_config,
)
from puripuly_heart.config.provider_values import is_cloud_final_stt_provider
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeBuildRequest
from puripuly_heart.core.self_capture import SelfCaptureSessionConfig

_APP_WORDS = {
    "ko": ("프리셋", "번역", "자막", "말하기", "듣기", "마이크", "상태"),
    "en": ("preset", "translation", "captions", "talk", "listen", "microphone", "status"),
    "ja": ("プリセット", "翻訳", "字幕", "トーク", "リッスン", "マイク", "状態"),
    "zh-CN": ("预设", "翻译", "字幕", "收听", "麦克风", "状态"),
    "zh-TW": ("預設", "翻譯", "字幕", "收聽", "麥克風", "狀態"),
    "ru": ("пресет", "перевод", "субтитры", "прослушивание", "микрофон", "статус"),
}
_LANGUAGE_NAMES = {
    "ko": {"ko": "한국어", "en": "영어", "ja": "일본어", "zh": "중국어", "ru": "러시아어"},
    "en": {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese", "ru": "Russian"},
    "ja": {"ko": "韓国語", "en": "英語", "ja": "日本語", "zh": "中国語", "ru": "ロシア語"},
    "zh-CN": {"ko": "韩语", "en": "英语", "ja": "日语", "zh": "中文", "ru": "俄语"},
    "zh-TW": {"ko": "韓語", "en": "英語", "ja": "日語", "zh": "中文", "ru": "俄語"},
    "ru": {
        "ko": "корейский",
        "en": "английский",
        "ja": "японский",
        "zh": "китайский",
        "ru": "русский",
    },
}


def _languages_in_use(settings: AppSettingsVNext) -> Iterator[str]:
    languages = settings.intent.languages
    yield languages.target_language
    yield languages.secondary_target_language
    yield languages.peer_source_language
    for slot in settings.intent.presets.slots:
        saved = (slot.configuration or {}).get("languages")
        if isinstance(saved, Mapping):
            for key in ("target_language", "secondary_target_language", "peer_source_language"):
                yield str(saved.get(key) or "")


def voice_command_hints(settings: AppSettingsVNext, spoken_language: str) -> tuple[str, ...]:
    aliases = [slot.alias.strip() for slot in settings.intent.presets.slots]
    names = _LANGUAGE_NAMES.get(spoken_language, {})
    spoken = spoken_language.split("-")[0]
    used = (code.split("-")[0] for code in _languages_in_use(settings))
    languages = [names[code] for code in used if code != spoken and code in names]
    hints = (*aliases, *_APP_WORDS.get(spoken_language, ()), *languages)
    return tuple(dict.fromkeys(hint for hint in hints if hint))


def build_voice_command_stt_request(
    config: SelfCaptureSessionConfig, settings: AppSettingsVNext, *, warmup: bool = False
) -> ProviderRuntimeBuildRequest:
    request = build_self_stt_provider_request_from_config(config, warmup=warmup)
    resolved = request.config
    language = resolved.source_language
    cloud = is_cloud_final_stt_provider(resolved.provider)
    if not cloud and not local_asr_uses_kanaria_hotwords(resolved.provider, language):
        return request
    own = resolved.custom_terms.get(language, ()) if resolved.custom_vocabulary_enabled else ()
    terms = tuple(dict.fromkeys((*voice_command_hints(settings, language), *own)))
    if not terms:
        return request
    if not cloud:
        return replace(request, command_terms=terms)
    return replace(
        request,
        config=replace(resolved, custom_vocabulary_enabled=True, custom_terms={language: terms}),
    )
