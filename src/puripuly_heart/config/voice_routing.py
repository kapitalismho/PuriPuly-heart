from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .runtime_resolution import stt_secondary_source_language_codes
from .settings_vnext.schema import AppSettingsVNext
from .translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE

DirectVoiceCredentialStatus = Literal["available", "missing", "unknown"]


def uses_direct_voice(settings: AppSettingsVNext | None, channel: Literal["self", "peer"]) -> bool:
    if settings is None:
        return False
    translation = settings.intent.translation
    route = translation.self_voice_route if channel == "self" else translation.peer_voice_route
    return route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE


def self_secondary_source_language_codes(settings: AppSettingsVNext) -> frozenset[str]:
    if uses_direct_voice(settings, "self"):
        return frozenset()
    stt = settings.intent.stt
    return stt_secondary_source_language_codes(
        stt.provider, rolling_members=stt.cloud_free_tier_providers
    )


@dataclass(frozen=True, slots=True)
class DirectVoiceLanguages:
    source: str
    targets: tuple[str, ...]


def direct_voice_languages(
    settings: AppSettingsVNext, channel: Literal["self", "peer"]
) -> DirectVoiceLanguages:
    languages = settings.intent.languages
    if channel == "peer":
        return DirectVoiceLanguages(
            languages.effective_peer_source, (languages.effective_peer_target,)
        )
    targets = (languages.target_language,)
    if languages.secondary_target_language and languages.secondary_target_language != targets[0]:
        targets += (languages.secondary_target_language,)
    return DirectVoiceLanguages(languages.source_language, targets)
