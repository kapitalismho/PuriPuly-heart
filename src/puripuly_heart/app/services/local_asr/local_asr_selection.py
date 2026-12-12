from __future__ import annotations

from dataclasses import dataclass

from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRProvisioningSnapshot
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    KANARIA_JAPANESE_MODEL_ID,
    REQUIRED_CPU_LOCAL_STT_MODEL_IDS,
)
from puripuly_heart.core.local_asr.local_stt_catalog import (
    COHERE_SUPPORTED_LANGUAGE_CODES,
    LOCAL_CPU_DIRECT_MODEL_BY_PROVIDER,
    LOCAL_GPU_MODEL_BY_PROVIDER,
    LocalSTTUnsupportedLanguageError,
    canonical_local_stt_language_code,
    local_cpu_model_supports_language,
    resolve_cpu_auto_model,
)

LOCAL_CPU_AUTO_PROVIDER = "local_cpu_auto"
LOCAL_CPU_PROVIDERS = frozenset({LOCAL_CPU_AUTO_PROVIDER, *LOCAL_CPU_DIRECT_MODEL_BY_PROVIDER})


@dataclass(frozen=True, slots=True)
class LocalASRSelectionDecision:
    requested_provider: str
    effective_provider: str
    source_language: str
    model_id: str | None
    supported: bool


def required_local_asr_model_ids(provider: str) -> tuple[str, ...]:
    if provider == LOCAL_CPU_AUTO_PROVIDER:
        return REQUIRED_CPU_LOCAL_STT_MODEL_IDS
    model_id = LOCAL_CPU_DIRECT_MODEL_BY_PROVIDER.get(provider)
    return (model_id,) if model_id is not None else ()


def local_asr_status_for_provider(
    snapshot: LocalASRProvisioningSnapshot,
    provider: str,
) -> str:
    model_ids = required_local_asr_model_ids(provider)
    return snapshot.status_for(model_ids) if model_ids else "ready"


def resolve_local_asr_selection(
    provider: str,
    source_language: str,
) -> LocalASRSelectionDecision:
    if provider == LOCAL_CPU_AUTO_PROVIDER:
        try:
            model_id = resolve_cpu_auto_model(source_language)
        except LocalSTTUnsupportedLanguageError:
            model_id = None
        return LocalASRSelectionDecision(
            requested_provider=provider,
            effective_provider=provider,
            source_language=source_language,
            model_id=model_id,
            supported=model_id is not None,
        )
    if provider in LOCAL_GPU_MODEL_BY_PROVIDER:
        model_id = LOCAL_GPU_MODEL_BY_PROVIDER[provider]
        return LocalASRSelectionDecision(
            provider,
            provider,
            source_language,
            model_id,
            model_id != COHERE_GPU_MODEL_ID
            or canonical_local_stt_language_code(source_language)
            in COHERE_SUPPORTED_LANGUAGE_CODES,
        )
    model_id = LOCAL_CPU_DIRECT_MODEL_BY_PROVIDER.get(provider)
    if model_id is None:
        return LocalASRSelectionDecision(
            requested_provider=provider,
            effective_provider=provider,
            source_language=source_language,
            model_id=None,
            supported=True,
        )
    return LocalASRSelectionDecision(
        requested_provider=provider,
        effective_provider=provider,
        source_language=source_language,
        model_id=model_id,
        supported=local_cpu_model_supports_language(model_id, source_language),
    )


def local_asr_uses_kanaria_hotwords(provider: str, source_language: str) -> bool:
    selection = resolve_local_asr_selection(provider, source_language)
    return selection.supported and selection.model_id == KANARIA_JAPANESE_MODEL_ID
