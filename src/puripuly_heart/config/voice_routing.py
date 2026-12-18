from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from .runtime_resolution import stt_secondary_source_language_codes
from .settings_vnext.schema import AppSettingsVNext, TranslationIntent
from .translation_values import (
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    TranslationConnection,
    TranslationModel,
    default_translation_connection,
    supported_translation_connections,
)

DirectVoiceCredentialStatus = Literal["available", "missing", "unknown"]


def uses_direct_voice(settings: AppSettingsVNext | None, channel: Literal["self", "peer"]) -> bool:
    if settings is None:
        return False
    translation = settings.intent.translation
    route = translation.self_voice_route if channel == "self" else translation.peer_voice_route
    return route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE


def with_self_voice_route(translation: TranslationIntent, route: str) -> TranslationIntent:
    keyboard = TranslationModel.INDEX_TRANSLATE_35B.value
    direct = GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
    if route == direct and translation.self_voice_route != direct:
        if translation.model == keyboard:
            return replace(translation, self_voice_route=route)
        return replace(
            translation,
            self_voice_route=route,
            model=keyboard,
            connection=TranslationConnection.PUBLIC_API.value,
            previous_llm_model=translation.model,
            connection_history={
                **translation.connection_history,
                translation.model: translation.connection,
            },
        )
    previous = translation.previous_llm_model
    if (
        route != direct
        and translation.self_voice_route == direct
        and translation.model == keyboard
        and previous is not None
    ):
        model = TranslationModel(previous)
        supported = {connection.value for connection in supported_translation_connections(model)}
        connection = translation.connection_history.get(previous)
        return replace(
            translation,
            self_voice_route=route,
            model=previous,
            connection=(
                connection
                if connection in supported
                else default_translation_connection(model).value
            ),
            previous_llm_model=None,
        )
    return replace(translation, self_voice_route=route)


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
