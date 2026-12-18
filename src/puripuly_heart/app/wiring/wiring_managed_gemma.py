from __future__ import annotations

from collections.abc import Callable

from puripuly_heart.app.ports.managed_gemma_translation import (
    ManagedGemmaTranslationSelection,
)
from puripuly_heart.app.services.managed_gemma_translation import (
    ManagedGemmaTranslationOwner,
)
from puripuly_heart.config.prompts import resolve_system_prompt
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import MANAGED_GEMMA_MODELS, TranslationModel
from puripuly_heart.config.voice_routing import uses_direct_voice
from puripuly_heart.core.local_translation.assets import GEMMA_26B_MODEL_ID, GEMMA_MODEL_ID
from puripuly_heart.core.local_translation.prefix_cache import (
    GemmaPrefixCache,
    default_gemma_prefix_cache_dir,
)
from puripuly_heart.core.local_translation.runtime import ManagedGemmaRuntimeOwner
from puripuly_heart.core.orchestrator.translation_request import (
    render_translation_system_prompt,
)
from puripuly_heart.providers.llm.managed_gemma import HttpxManagedGemmaTransport


def _managed_gemma_selection(
    settings: AppSettingsVNext,
    *,
    source_language: str,
    target_language: str,
    system_prompt: str,
) -> ManagedGemmaTranslationSelection:
    translation = settings.intent.translation
    if translation.model not in MANAGED_GEMMA_MODELS:
        raise ValueError("managed Gemma selection requires the managed Gemma model")
    backend = translation.connection
    if backend not in {"cpu", "gpu"}:
        raise ValueError("managed Gemma connection must be CPU or GPU")
    model_id = (
        GEMMA_26B_MODEL_ID
        if translation.model == TranslationModel.MANAGED_GEMMA_26B
        else GEMMA_MODEL_ID
    )
    return ManagedGemmaTranslationSelection(
        backend=backend,
        source_language=source_language,
        target_language=target_language,
        system_prompt=system_prompt,
        locale=settings.intent.ui.locale,
        model_id=model_id,
        gpu_device=translation.gpu_device_id,
    )


def managed_gemma_selection(
    settings: AppSettingsVNext,
) -> ManagedGemmaTranslationSelection:
    languages = settings.intent.languages
    source_language = languages.source_language
    target_language = languages.target_language
    system_prompt = render_translation_system_prompt(
        resolve_system_prompt(settings.intent.prompts.system_prompt_override),
        source_language=source_language,
        target_language=target_language,
    )
    return _managed_gemma_selection(
        settings,
        source_language=source_language,
        target_language=target_language,
        system_prompt=system_prompt,
    )


def _peer_final_managed_gemma_selection(
    settings: AppSettingsVNext,
) -> ManagedGemmaTranslationSelection | None:
    languages = settings.intent.languages
    if languages.peer_source_mode != "manual":
        return None
    source_language = languages.effective_peer_source.strip()
    target_language = languages.effective_peer_target.strip()
    if not source_language or not target_language:
        return None
    system_prompt = render_translation_system_prompt(
        resolve_system_prompt(settings.intent.prompts.system_prompt_override),
        source_language=source_language,
        target_language=target_language,
        input_channel="peer",
        peer_request_kind="final",
        has_peer_turn_reference=False,
    )
    return _managed_gemma_selection(
        settings,
        source_language=source_language,
        target_language=target_language,
        system_prompt=system_prompt,
    )


def managed_gemma_selection_for_demand(
    settings: AppSettingsVNext,
    *,
    translation_enabled: bool,
    peer_translation_requested: bool,
    self_capture_active: bool,
) -> ManagedGemmaTranslationSelection:
    if (
        translation_enabled
        and peer_translation_requested
        and not uses_direct_voice(settings, "peer")
        and not self_capture_active
    ):
        peer = _peer_final_managed_gemma_selection(settings)
        if peer is not None:
            return peer
    return managed_gemma_selection(settings)


def managed_gemma_translation_desired(
    *,
    translation_enabled: bool,
    peer_translation_enabled: bool,
) -> bool:
    return bool(translation_enabled or peer_translation_enabled)


async def sync_managed_gemma_demand(
    *,
    managed_gemma: ManagedGemmaTranslationOwner | None,
    settings: AppSettingsVNext | None,
    desired: bool,
    selection: ManagedGemmaTranslationSelection | None = None,
) -> None:
    if managed_gemma is None:
        return
    if not desired:
        await managed_gemma.deactivate(linger=True)
        return
    if settings is None:
        return
    model = settings.intent.translation.model
    if model not in MANAGED_GEMMA_MODELS:
        return
    if selection is None:
        selection = managed_gemma_selection(settings)
    await managed_gemma.prepare(selection)


async def noop_managed_gemma_release() -> None:
    return None


def create_managed_gemma_runtime(
    *,
    log_sink: Callable[[str, int], None] | None = None,
) -> ManagedGemmaRuntimeOwner:
    return ManagedGemmaRuntimeOwner(
        transport_factory=lambda base_url: HttpxManagedGemmaTransport(base_url),
        log_sink=log_sink,
        prefix_cache=GemmaPrefixCache(default_gemma_prefix_cache_dir()),
    )


__all__ = [
    "create_managed_gemma_runtime",
    "managed_gemma_selection",
    "managed_gemma_selection_for_demand",
    "managed_gemma_translation_desired",
    "noop_managed_gemma_release",
    "sync_managed_gemma_demand",
]
