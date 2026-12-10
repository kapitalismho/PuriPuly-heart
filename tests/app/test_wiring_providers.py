from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from puripuly_heart.app import wiring as wiring_module
from puripuly_heart.app.services.canonical_settings_persistence import (
    materialize_canonical_translation_settings,
)
from puripuly_heart.app.wiring import (
    ResolvedPeerSTTConfig,
    _LazyFactoryLLMProvider,
    build_peer_stt_provider_signature,
    build_peer_stt_provider_signature_from_vnext,
    build_self_stt_runtime_signature,
    create_llm_provider_from_resolved_config,
    resolve_peer_stt_config,
    resolve_peer_stt_runtime_config_from_vnext,
)
from puripuly_heart.app.wiring import wiring_llm_factory as wiring_llm_factory_module
from puripuly_heart.app.wiring.wiring_llm_factory import (
    create_llm_provider as create_llm_provider_from_runtime_input,
)
from puripuly_heart.app.wiring.wiring_llm_factory import (
    llm_factory_extras_from_vnext,
    runtime_resolution_input_from_vnext,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_capture_session_config_from_vnext,
    build_self_stt_provider_signature_from_vnext,
    create_peer_stt_backend_from_resolved_config,
    create_stt_backend_from_resolved_config,
    peer_stt_runtime_intent_from_vnext,
    resolve_peer_stt_runtime_config,
    resolve_self_stt_runtime_config_from_vnext,
    self_stt_runtime_intent_from_vnext,
)
from puripuly_heart.config.provider_values import (
    OpenRouterCredentialSource,
    OpenRouterLLMModel,
    OpenRouterSelectionAlias,
    QwenLLMModel,
    QwenRegion,
    STTProviderName,
)
from puripuly_heart.config.resolved import (
    CREDENTIAL_SOURCE_NONE,
    CREDENTIAL_SOURCE_SECRET_STORE,
    ResolvedCredentialRequirement,
    ResolvedLLMConfig,
    ResolvedLLMFallbackPlan,
    ResolvedLLMTarget,
    ResolvedSTTConfig,
)
from puripuly_heart.config.runtime_resolution import resolve_llm_config, resolve_stt_config
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    DesktopFletOverlayIntent,
    DesktopFletOverlayPositionIntent,
    DesktopFletOverlayVisualIntent,
)
from puripuly_heart.core import network_clients
from puripuly_heart.core.language import get_deepgram_language
from puripuly_heart.core.llm import FallbackRacingLLMProvider
from puripuly_heart.core.llm.provider import LLMProvider, SemaphoreLLMProvider
from puripuly_heart.core.openrouter_routing import (
    OpenRouterProviderRouting,
    OpenRouterRoutingMode,
)


class _ConcurrencyProbeProvider(LLMProvider):
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0

    async def translate(self, **_kwargs: object) -> object:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.active -= 1
        return object()

    async def close(self) -> None:
        return None


def assert_bounded_concurrency(provider: SemaphoreLLMProvider, limit: int) -> None:
    probe = _ConcurrencyProbeProvider()

    async def run() -> None:
        wrapped = SemaphoreLLMProvider(inner=probe, semaphore=provider.semaphore)
        await asyncio.gather(
            *(
                wrapped.translate(
                    utterance_id=uuid.uuid4(),
                    text="t",
                    system_prompt="s",
                    source_language="en",
                    target_language="ko",
                )
                for _ in range(limit * 2 + 1)
            ),
        )

    asyncio.run(run())
    assert probe.max_active == limit


from puripuly_heart.core.openrouter.managed_openrouter_release import (
    ManagedOpenRouterLLMProvider,
    ManagedOpenRouterReleaseService,
)
from puripuly_heart.core.storage.secrets import InMemorySecretStore, SecretStore
from puripuly_heart.core.stt.backend import STTBackend
from puripuly_heart.providers.llm.deepseek import DeepSeekLLMProvider
from puripuly_heart.providers.llm.local_openai import LocalOpenAICompatibleLLMProvider
from puripuly_heart.providers.llm.openrouter import OpenRouterLLMProvider
from puripuly_heart.providers.llm.qwen_async import AsyncQwenLLMProvider
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from puripuly_heart.providers.stt.qwen_audio import QwenAudioStreamingSTTBackend
from puripuly_heart.providers.stt.soniox import SonioxRealtimeSTTBackend

_LLM_DEFAULTS: dict[str, tuple[str, str]] = {
    "qwen": ("qwen38_flash", "official_byok"),
    "deepseek": ("deepseek_v4_flash_41", "official_byok"),
    "local_llm": ("local_llm", "ollama"),
    "openrouter": ("gemma4_26b_31b", "openrouter"),
    "managed_gemma": ("managed_gemma", "cpu"),
}


def _vnext(
    *,
    llm: str | None = None,
    model: str | None = None,
    connection: str | None = None,
    concurrency_limit: int | None = None,
    openrouter_model: str | None = None,
    openrouter_source: str | None = None,
    openrouter_alias: str | None = None,
    openrouter_routing: str | None = None,
    openrouter_routing_mode: str | None = None,
    qwen_model: str | None = None,
    qwen_region: str | None = None,
    stt_provider: str | None = None,
    peer_stt_provider: str | None = None,
    local_base_url: str | None = None,
    local_model: str | None = None,
    local_extra_body: dict[str, object] | None = None,
    http_extension_id: str | None = None,
    managed_credential_ref: str | None = None,
    deepgram_model: str | None = None,
    source_language: str | None = None,
    peer_source_language: str | None = None,
    peer_source_mode: str | None = None,
    peer_expected_languages: list[str] | None = None,
    custom_vocabulary_enabled: bool | None = None,
    custom_terms: dict[str, list[str]] | None = None,
    soniox_model: str | None = None,
    soniox_endpoint: str | None = None,
    soniox_keepalive_interval_s: float | None = None,
    soniox_trailing_silence_ms: int | None = None,
    **stt_fields: object,
) -> AppSettingsVNext:
    settings = AppSettingsVNext()
    translation = settings.intent.translation
    if llm is not None:
        default_model, default_connection = _LLM_DEFAULTS[llm]
        translation = replace(
            translation,
            model=model or default_model,
            connection=connection or default_connection,
        )
    elif model is not None or connection is not None:
        translation = replace(
            translation,
            model=model or translation.model,
            connection=connection or translation.connection,
        )
    if concurrency_limit is not None:
        translation = replace(translation, concurrency_limit=concurrency_limit)
    if openrouter_routing_mode is not None:
        translation = replace(translation, openrouter_routing_mode=openrouter_routing_mode)
    if qwen_model is not None or qwen_region is not None:
        translation = replace(
            translation,
            qwen=replace(
                translation.qwen,
                llm_model=qwen_model or translation.qwen.llm_model,
                region=qwen_region or translation.qwen.region,
            ),
        )
    if http_extension_id is not None:
        translation = replace(translation, http_extension_id=http_extension_id)
    stt = settings.intent.stt
    if stt_provider is not None:
        stt = replace(stt, provider=stt_provider)
    if custom_vocabulary_enabled is not None:
        stt = replace(stt, custom_vocabulary_enabled=custom_vocabulary_enabled)
    if custom_terms is not None:
        stt = replace(stt, custom_terms=custom_terms)
    if deepgram_model is not None:
        stt = replace(stt, deepgram=replace(stt.deepgram, model=deepgram_model))
    if (
        soniox_model is not None
        or soniox_endpoint is not None
        or soniox_keepalive_interval_s is not None
        or soniox_trailing_silence_ms is not None
    ):
        stt = replace(
            stt,
            soniox=replace(
                stt.soniox,
                model=soniox_model or stt.soniox.model,
                endpoint=soniox_endpoint or stt.soniox.endpoint,
                keepalive_interval_s=(
                    stt.soniox.keepalive_interval_s
                    if soniox_keepalive_interval_s is None
                    else soniox_keepalive_interval_s
                ),
                trailing_silence_ms=(
                    stt.soniox.trailing_silence_ms
                    if soniox_trailing_silence_ms is None
                    else soniox_trailing_silence_ms
                ),
            ),
        )
    if stt_fields:
        stt = replace(stt, **stt_fields)
    peer_stt = settings.intent.peer_stt
    if peer_stt_provider is not None:
        peer_stt = replace(peer_stt, provider=peer_stt_provider)
    languages = settings.intent.languages
    if source_language is not None:
        languages = replace(languages, source_language=source_language)
    if peer_source_language is not None:
        languages = replace(languages, peer_source_language=peer_source_language)
    if peer_source_mode is not None or peer_expected_languages is not None:
        languages = replace(
            languages,
            peer_source_mode=peer_source_mode or languages.peer_source_mode,
            peer_expected_languages=(
                languages.peer_expected_languages
                if peer_expected_languages is None
                else peer_expected_languages
            ),
        )
    local_llm = settings.intent.local_llm
    if local_base_url is not None or local_model is not None or local_extra_body is not None:
        local_llm = replace(
            local_llm,
            base_url=local_base_url or local_llm.base_url,
            model=local_model or local_llm.model,
            extra_body=local_extra_body if local_extra_body is not None else local_llm.extra_body,
        )
    state = settings.state
    if managed_credential_ref is not None:
        state = replace(
            state,
            managed_connection=replace(
                state.managed_connection,
                active_managed_credential_ref=managed_credential_ref,
            ),
        )
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            translation=translation,
            stt=stt,
            peer_stt=peer_stt,
            languages=languages,
            local_llm=local_llm,
        ),
        state=state,
    )
    settings = materialize_canonical_translation_settings(settings)
    translation = settings.intent.translation
    overlay: dict[str, object] = {}
    if openrouter_model is not None:
        overlay["openrouter_model"] = openrouter_model
    if openrouter_alias is not None:
        overlay["openrouter_selection_alias"] = openrouter_alias
    if openrouter_source is not None:
        overlay["openrouter_selected_source"] = openrouter_source
    if openrouter_routing is not None:
        overlay["openrouter_provider_routing"] = openrouter_routing
    if qwen_model is not None or qwen_region is not None:
        overlay["qwen"] = replace(
            translation.qwen,
            llm_model=qwen_model or translation.qwen.llm_model,
            region=qwen_region or translation.qwen.region,
        )
    if overlay:
        settings = replace(
            settings,
            intent=replace(
                settings.intent,
                translation=replace(translation, **overlay),
            ),
        )
    return settings


def create_llm_provider(
    settings: AppSettingsVNext,
    *,
    secrets: SecretStore,
    **kwargs: object,
) -> LLMProvider:
    extras = kwargs.pop("extras", None)
    runtime_input = runtime_resolution_input_from_vnext(settings)
    return create_llm_provider_from_runtime_input(
        runtime_input,
        secrets=secrets,
        extras=extras if extras is not None else llm_factory_extras_from_vnext(settings),
        **kwargs,
    )


def create_stt_backend(
    settings: AppSettingsVNext,
    *,
    secrets: SecretStore,
    **kwargs: object,
) -> STTBackend:
    return create_stt_backend_from_resolved_config(
        resolve_self_stt_runtime_config_from_vnext(settings),
        secrets=secrets,
        gpu_device_id=settings.intent.stt.gpu_device_id,
        **kwargs,
    )


def create_peer_stt_backend(
    settings: AppSettingsVNext,
    *,
    secrets: SecretStore,
    **kwargs: object,
) -> STTBackend:
    return create_peer_stt_backend_from_resolved_config(
        resolve_peer_stt_runtime_config_from_vnext(settings),
        secrets=secrets,
        gpu_device_id=settings.intent.stt.gpu_device_id,
        **kwargs,
    )


def _unwrap_release_service(release_service: object) -> object:
    while hasattr(release_service, "release_service") and not isinstance(
        release_service,
        ManagedOpenRouterReleaseService,
    ):
        release_service = getattr(release_service, "release_service")
    return release_service


def _resolved_stt_config(
    *,
    channel: str = "self",
    provider: str = "deepgram",
    source_language: str = "ko-KR",
    model: str | None = "nova-3",
    endpoint: str | None = None,
    region: str | None = None,
    credential_reference: str | None = "deepgram:stt",
    input_host_api: str | None = "Windows WASAPI",
    input_device: str | None = "Microphone Array",
    output_device: str | None = None,
    sample_rate_hz: int = 16000,
    custom_vocabulary_enabled: bool = False,
    custom_terms: dict[str, tuple[str, ...]] | None = None,
    provider_options: dict[str, object] | None = None,
) -> ResolvedSTTConfig:
    credential = (
        ResolvedCredentialRequirement(
            source=CREDENTIAL_SOURCE_SECRET_STORE,
            required=True,
            reference=credential_reference,
        )
        if credential_reference is not None
        else ResolvedCredentialRequirement(
            source=CREDENTIAL_SOURCE_NONE,
            required=False,
            reference=None,
        )
    )
    return ResolvedSTTConfig(
        channel=channel,
        source_language=source_language,
        provider=provider,
        model=model,
        endpoint=endpoint,
        region=region,
        credential=credential,
        input_host_api=input_host_api,
        input_device=input_device,
        output_device=output_device,
        sample_rate_hz=sample_rate_hz,
        channels=1,
        ring_buffer_ms=500,
        drain_timeout_s=2.0,
        vad_speech_threshold=0.5,
        vad_hangover_ms=600,
        vad_pre_roll_ms=500,
        low_latency_enabled=True,
        low_latency_merge_gap_ms=600,
        low_latency_spec_retry_max=10,
        custom_vocabulary_enabled=custom_vocabulary_enabled,
        custom_terms={} if custom_terms is None else custom_terms,
        provider_options={} if provider_options is None else provider_options,
    )


def test_create_llm_provider_qwen_uses_secret() -> None:
    settings = _vnext(llm="qwen")
    secrets = InMemorySecretStore()
    # Default region is Beijing, so we need alibaba_api_key_beijing
    secrets.set("alibaba_api_key_beijing", "k2")
    runtime_logging = object()

    provider = create_llm_provider(settings, secrets=secrets, runtime_logging=runtime_logging)
    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, AsyncQwenLLMProvider)
    assert provider.inner.primary.api_key == "k2"
    assert provider.inner.primary.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert provider.inner.primary.model == "qwen3.8-flash"
    assert provider.inner.primary.runtime_logging is runtime_logging


def test_create_llm_provider_qwen_uses_singapore_region() -> None:
    settings = _vnext(
        llm="qwen",
        qwen_region=QwenRegion.SINGAPORE.value,
        qwen_model=QwenLLMModel.QWEN_38_FLASH.value,
    )
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_singapore", "k3")

    provider = create_llm_provider(settings, secrets=secrets)
    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, AsyncQwenLLMProvider)
    assert provider.inner.primary.api_key == "k3"
    assert (
        provider.inner.primary.base_url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )
    assert provider.inner.primary.model == "qwen3.8-flash"


def test_create_llm_provider_qwen_uses_legacy_alibaba_secret_key() -> None:
    settings = _vnext(llm="qwen")
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key", "legacy-k2")

    provider = create_llm_provider(settings, secrets=secrets)
    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, AsyncQwenLLMProvider)
    assert provider.inner.primary.api_key == "legacy-k2"
    # Legacy key should be backfilled to region-specific key for future runs.
    assert secrets.get("alibaba_api_key_beijing") == "legacy-k2"


def test_create_llm_provider_deepseek_uses_secret_and_model() -> None:
    settings = _vnext(llm="deepseek", concurrency_limit=4)
    secrets = InMemorySecretStore()
    secrets.set("deepseek_api_key", "ds-key")
    runtime_logging = object()

    provider = create_llm_provider(settings, secrets=secrets, runtime_logging=runtime_logging)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, DeepSeekLLMProvider)
    assert provider.inner.primary.api_key == "ds-key"
    assert provider.inner.primary.model == "deepseek-flash"
    assert provider.inner.primary.base_url == "https://api.deepseek.com"
    assert provider.inner.primary.runtime_logging is runtime_logging
    assert_bounded_concurrency(provider, 4)


def test_create_llm_provider_local_llm_uses_settings_without_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _vnext(
        llm="local_llm",
        local_base_url="http://127.0.0.1:11434/v1",
        local_model="llama3.1:8b",
        local_extra_body={"think": False},
        concurrency_limit=2,
    )
    secrets = InMemorySecretStore()
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)

    provider = create_llm_provider(settings, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, LocalOpenAICompatibleLLMProvider)
    assert provider.inner.base_url == "http://127.0.0.1:11434/v1"
    assert provider.inner.model == "llama3.1:8b"
    assert provider.inner.api_key == ""
    assert provider.inner.extra_body == {"think": False}
    assert_bounded_concurrency(provider, 2)


def test_create_llm_provider_local_llm_ignores_optional_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _vnext(llm="local_llm")
    secrets = InMemorySecretStore()
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "local-secret")

    provider = create_llm_provider(settings, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, LocalOpenAICompatibleLLMProvider)
    assert provider.inner.api_key == ""


def test_create_llm_provider_local_llm_uses_secret_store_key_even_when_env_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _vnext(llm="local_llm")
    secrets = InMemorySecretStore()
    secrets.set("local_llm_api_key", "store-secret")
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "env-secret")

    provider = create_llm_provider(settings, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, LocalOpenAICompatibleLLMProvider)
    assert provider.inner.api_key == "store-secret"


def test_create_llm_provider_from_resolved_local_llm_uses_dto_values_and_optional_secret() -> None:
    legacy_settings = _vnext(
        llm="local_llm",
        local_base_url="http://legacy.local/v1",
        local_model="legacy-model",
        local_extra_body={"legacy": True},
        concurrency_limit=1,
    )
    resolved = ResolvedLLMConfig(
        primary=ResolvedLLMTarget(
            provider="local_llm",
            model="dto-model",
            credential=ResolvedCredentialRequirement(
                source=CREDENTIAL_SOURCE_NONE,
                required=False,
                reference=None,
            ),
            base_url="http://dto.local/v1",
            provider_options={"extra_body": {"think": False}},
        ),
        concurrency_limit=7,
    )
    secrets = InMemorySecretStore()
    secrets.set("local_llm_api_key", "dto-local-secret")

    provider = create_llm_provider_from_resolved_config(
        resolved,
        secrets=secrets,
        extras=llm_factory_extras_from_vnext(legacy_settings),
    )

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, LocalOpenAICompatibleLLMProvider)
    assert provider.inner.base_url == "http://dto.local/v1"
    assert provider.inner.model == "dto-model"
    assert provider.inner.api_key == "dto-local-secret"
    assert provider.inner.extra_body == {"think": False}
    assert_bounded_concurrency(provider, 7)


def test_create_llm_provider_openrouter_uses_secret_and_model() -> None:
    settings = _vnext(
        llm="openrouter",
        concurrency_limit=4,
        openrouter_model=OpenRouterLLMModel.GEMMA_4_26B_A4B_IT.value,
        openrouter_routing_mode=OpenRouterRoutingMode.LATENCY.value,
        openrouter_source="byok",
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "or-key")
    runtime_logging = object()

    provider = create_llm_provider(settings, secrets=secrets, runtime_logging=runtime_logging)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.api_key == "or-key"
    assert provider.inner.primary.model == "google/gemma-4-26b-a4b-it"
    assert provider.inner.primary.base_url == "https://openrouter.ai/api/v1"
    assert provider.inner.primary.routing_mode == OpenRouterRoutingMode.LATENCY
    assert provider.inner.primary.runtime_logging is runtime_logging
    assert_bounded_concurrency(provider, 4)


@pytest.mark.parametrize(
    "model",
    [
        "google/gemini-3.8-flash",
        "google/gemini-3.1-flash-lite",
        "deepseek/deepseek-v4-flash-0731",
        "unknown",
    ],
)
@pytest.mark.parametrize("pooled", [False, True], ids=["primary", "pool-member"])
def test_resolved_openrouter_target_rejects_retired_or_unknown_models(
    model: str, pooled: bool
) -> None:
    primary_model = "google/gemma-4-26b-a4b-it" if pooled else model
    resolved = ResolvedLLMConfig(
        primary=ResolvedLLMTarget(
            provider="openrouter",
            model=primary_model,
            models=(primary_model, model) if pooled else (),
            credential=ResolvedCredentialRequirement(
                source=CREDENTIAL_SOURCE_SECRET_STORE,
                required=True,
                reference="openrouter:byok",
            ),
            routing_mode="latency",
        ),
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "synthetic-byok-key")

    with pytest.raises(ValueError):
        create_llm_provider_from_resolved_config(resolved, secrets=secrets)


def test_create_llm_provider_canonical_qwen_byok_uses_selected_model() -> None:
    settings = _vnext(
        llm="openrouter",
        model="openrouter_qwen35_flash",
        connection="openrouter",
        openrouter_model="qwen/qwen3.5-flash-02-23",
        openrouter_source="byok",
        openrouter_alias=OpenRouterSelectionAlias.QWEN35_FLASH_BYOK.value,
        openrouter_routing_mode="latency",
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "qwen-byok-key")

    provider = create_llm_provider(settings, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.api_key == "qwen-byok-key"
    assert provider.inner.primary.model == OpenRouterLLMModel.QWEN_35_FLASH_02_23.value
    assert provider.inner.primary.routing_mode == OpenRouterRoutingMode.LATENCY
    assert provider.inner.primary.provider_routing == OpenRouterProviderRouting.DEFAULT


@pytest.mark.parametrize(
    "route", ["deepseek_only", "deepseek_v4_flash_latency", "deepseek_v4_flash_china"]
)
def test_resolved_openrouter_target_rejects_retired_deepseek_routes(route: str) -> None:
    resolved = ResolvedLLMConfig(
        primary=ResolvedLLMTarget(
            provider="openrouter",
            model=OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value,
            credential=ResolvedCredentialRequirement(
                source=CREDENTIAL_SOURCE_SECRET_STORE,
                required=True,
                reference="openrouter:byok",
            ),
            provider_routing=route,
        )
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "synthetic-byok-key")

    with pytest.raises(ValueError, match="OpenRouterProviderRouting"):
        create_llm_provider_from_resolved_config(resolved, secrets=secrets)


def test_create_llm_provider_openrouter_uses_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-or-key")
    settings = _vnext(
        llm="openrouter",
        openrouter_source="byok",
    )
    secrets = InMemorySecretStore()

    provider = create_llm_provider(settings, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.api_key == "env-or-key"


def test_create_llm_provider_openrouter_uses_selected_managed_key() -> None:
    settings = _vnext(llm="openrouter", connection="managed", openrouter_source="managed")
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "byok-key")
    secrets.set("openrouter_managed_api_key", "managed-key")
    managed_release_service = object()

    provider = create_llm_provider(
        settings,
        secrets=secrets,
        managed_release_service=managed_release_service,
    )

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.api_key == "managed-key"


def test_create_llm_provider_openrouter_deepseek_41_managed_china_keeps_strict_route() -> None:
    settings = _vnext(
        llm="openrouter",
        model="deepseek_v4_flash_41",
        connection="managed_china",
        openrouter_model=OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value,
        openrouter_source="managed",
        openrouter_alias=OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_MANAGED.value,
        openrouter_routing=OpenRouterProviderRouting.DEEPSEEK_V4_FLASH_41_STRICT.value,
        managed_credential_ref="managed-ref-qq",
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_managed_qq_api_key", "managed-qq-key")

    provider = create_llm_provider(
        settings,
        secrets=secrets,
        managed_release_service=object(),
    )

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, FallbackRacingLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.model == OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value
    assert (
        provider.inner.primary.provider_routing
        == OpenRouterProviderRouting.DEEPSEEK_V4_FLASH_41_STRICT
    )


def test_create_llm_provider_openrouter_deepseek_41_byok_keeps_strict_route() -> None:
    settings = _vnext(
        llm="openrouter",
        model="deepseek_v4_flash_41",
        connection="openrouter",
        openrouter_model=OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value,
        openrouter_source="byok",
        openrouter_alias=OpenRouterSelectionAlias.DEEPSEEK_V4_FLASH_41_BYOK.value,
        openrouter_routing=OpenRouterProviderRouting.DEEPSEEK_V4_FLASH_41_STRICT.value,
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "byok-key")

    provider = create_llm_provider(settings, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, FallbackRacingLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.api_key == "byok-key"
    assert provider.inner.primary.model == OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value
    assert (
        provider.inner.primary.provider_routing
        == OpenRouterProviderRouting.DEEPSEEK_V4_FLASH_41_STRICT
    )


def test_create_llm_provider_from_resolved_openrouter_fallback_uses_resolved_routing() -> None:
    resolved = ResolvedLLMConfig(
        primary=ResolvedLLMTarget(
            provider="openrouter",
            model=OpenRouterLLMModel.GEMMA_4_26B_A4B_IT.value,
            credential=ResolvedCredentialRequirement(
                source=CREDENTIAL_SOURCE_SECRET_STORE,
                required=True,
                reference="openrouter:byok",
            ),
            routing_mode=OpenRouterRoutingMode.LATENCY.value,
            provider_routing=OpenRouterProviderRouting.DEFAULT.value,
        ),
        fallback=ResolvedLLMFallbackPlan(
            target=ResolvedLLMTarget(
                provider="openrouter",
                model=OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value,
                credential=ResolvedCredentialRequirement(
                    source=CREDENTIAL_SOURCE_SECRET_STORE,
                    required=True,
                    reference="openrouter:byok",
                ),
                routing_mode=OpenRouterRoutingMode.LATENCY.value,
                provider_routing="deepseek_v4_flash_41_strict",
            )
        ),
        concurrency_limit=3,
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "or-key")
    runtime_logging = object()

    provider = create_llm_provider_from_resolved_config(
        resolved,
        secrets=secrets,
        runtime_logging=runtime_logging,
    )

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, FallbackRacingLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.model == OpenRouterLLMModel.GEMMA_4_26B_A4B_IT.value
    assert provider.inner.primary.routing_mode == OpenRouterRoutingMode.LATENCY
    assert provider.inner.primary.provider_routing == OpenRouterProviderRouting.DEFAULT
    assert isinstance(provider.inner.fallback, _LazyFactoryLLMProvider)
    assert provider.inner.runtime_logging is runtime_logging
    assert provider.inner.attempts[1].log_summary == (
        "provider=openrouter, model=deepseek/deepseek-v4.1-flash-1017, mode=latency, "
        "route=deepseek_v4_flash_41_strict, delay=1300ms"
    )

    fallback_provider = provider.inner.fallback.factory()

    assert isinstance(fallback_provider, OpenRouterLLMProvider)
    assert fallback_provider.model == OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41.value
    assert fallback_provider.routing_mode == OpenRouterRoutingMode.LATENCY
    assert (
        fallback_provider.provider_routing == OpenRouterProviderRouting.DEEPSEEK_V4_FLASH_41_STRICT
    )
    assert_bounded_concurrency(provider, 3)


@pytest.mark.parametrize("resolved", [False, True], ids=["runtime-input", "resolved-export"])
def test_create_llm_provider_openrouter_direct_managed_reuse_forwards_cached_user_identifier(
    monkeypatch: pytest.MonkeyPatch,
    resolved: bool,
) -> None:
    settings = _vnext(llm="openrouter", connection="managed", openrouter_source="managed")
    secrets = InMemorySecretStore()
    secrets.set("openrouter_managed_api_key", "managed-key")
    calls: list[OpenRouterCredentialSource] = []

    def fake_load_managed_openrouter_user_identifier(
        loaded_config: object,
        *,
        secrets: InMemorySecretStore,
    ) -> str:
        _ = secrets
        calls.append(loaded_config.selected_source)
        return "managed-user-123"

    monkeypatch.setattr(
        wiring_llm_factory_module,
        "load_managed_openrouter_user_identifier",
        fake_load_managed_openrouter_user_identifier,
        raising=False,
    )

    if resolved:
        provider = create_llm_provider_from_resolved_config(
            resolve_llm_config(runtime_resolution_input_from_vnext(settings)),
            secrets=secrets,
            managed_release_service=object(),
            extras=llm_factory_extras_from_vnext(settings),
        )
    else:
        provider = create_llm_provider(
            settings,
            secrets=secrets,
            managed_release_service=object(),
        )

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.api_key == "managed-key"
    assert provider.inner.primary.user_identifier == "managed-user-123"
    assert calls == [OpenRouterCredentialSource.MANAGED]


def test_create_llm_provider_openrouter_requires_release_service_for_managed_mode() -> None:
    settings = _vnext(llm="openrouter", connection="managed", openrouter_source="managed")
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "byok-key")
    secrets.set("openrouter_managed_api_key", "managed-key")

    with pytest.raises(ValueError, match="managed release service"):
        create_llm_provider(settings, secrets=secrets)


def test_create_llm_provider_openrouter_uses_managed_wrapper_when_release_service_is_available() -> (
    None
):
    settings = _vnext(llm="openrouter", connection="managed", openrouter_source="managed")
    secrets = InMemorySecretStore()
    managed_release_service = object()
    runtime_logging = object()

    provider = create_llm_provider(
        settings,
        secrets=secrets,
        managed_release_service=managed_release_service,
        runtime_logging=runtime_logging,
    )

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, ManagedOpenRouterLLMProvider)
    assert (
        _unwrap_release_service(provider.inner.primary.release_service) is managed_release_service
    )
    delegate = provider.inner.primary.delegate_factory("delegate-key")
    assert isinstance(delegate, OpenRouterLLMProvider)
    assert delegate.runtime_logging is runtime_logging


def test_create_llm_provider_openrouter_managed_delegate_factory_loads_user_identifier_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _vnext(llm="openrouter", connection="managed", openrouter_source="managed")
    secrets = InMemorySecretStore()
    current_user_identifier: str | None = None
    load_calls = 0

    def fake_load_managed_openrouter_user_identifier(
        loaded_settings: AppSettingsVNext,
        *,
        secrets: InMemorySecretStore,
    ) -> str | None:
        nonlocal load_calls
        _ = loaded_settings, secrets
        load_calls += 1
        return current_user_identifier

    monkeypatch.setattr(
        wiring_llm_factory_module,
        "load_managed_openrouter_user_identifier",
        fake_load_managed_openrouter_user_identifier,
        raising=False,
    )

    provider = create_llm_provider(
        settings,
        secrets=secrets,
        managed_release_service=object(),
    )

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner.primary, ManagedOpenRouterLLMProvider)
    assert load_calls == 0

    current_user_identifier = "managed-user-123"
    delegate = provider.inner.primary.delegate_factory("delegate-key")

    assert isinstance(delegate, OpenRouterLLMProvider)
    assert delegate.user_identifier == "managed-user-123"
    assert load_calls == 1


def test_create_llm_provider_openrouter_byok_paths_omit_managed_user_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _vnext(
        llm="openrouter",
        openrouter_model=OpenRouterLLMModel.GEMMA_4_26B_A4B_IT.value,
        openrouter_source="byok",
        openrouter_routing_mode="latency",
        openrouter_alias=OpenRouterSelectionAlias.GEMMA4_26B_31B_BYOK.value,
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "or-key")

    def unexpected_load_managed_openrouter_user_identifier(
        loaded_settings: AppSettingsVNext,
        *,
        secrets: InMemorySecretStore,
    ) -> str:
        _ = loaded_settings, secrets
        raise AssertionError("managed user identifier should not be loaded for BYOK paths")

    monkeypatch.setattr(
        wiring_llm_factory_module,
        "load_managed_openrouter_user_identifier",
        unexpected_load_managed_openrouter_user_identifier,
        raising=False,
    )

    provider = create_llm_provider(settings, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, FallbackRacingLLMProvider)
    assert isinstance(provider.inner.primary, OpenRouterLLMProvider)
    assert provider.inner.primary.user_identifier is None
    assert isinstance(provider.inner.fallback, _LazyFactoryLLMProvider)

    hedge_delegate = provider.inner.fallback.factory()

    assert isinstance(hedge_delegate, OpenRouterLLMProvider)
    assert hedge_delegate.user_identifier is None


@pytest.mark.asyncio
@pytest.mark.parametrize("has_byok", [True, False], ids=["byok-progress", "no-managed-fallback"])
async def test_canonical_openrouter_connection_owns_credential_despite_stale_source_hint(
    monkeypatch: pytest.MonkeyPatch, has_byok: bool
) -> None:
    settings = _vnext(
        model="gpt_6_luna",
        connection="openrouter",
        openrouter_source="none",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    secrets = InMemorySecretStore()
    if has_byok:
        secrets.set("openrouter_api_key", "synthetic-byok-key")
    secrets.set("openrouter_managed_api_key", "synthetic-managed-key")
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(
            (
                request.method,
                str(request.url),
                request.headers["authorization"],
                json.loads(request.content),
            )
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "synthetic translated result"}}]}
        )

    monkeypatch.setattr(
        network_clients,
        "external_async_client",
        lambda **kwargs: httpx.AsyncClient(
            **kwargs, transport=httpx.MockTransport(respond), trust_env=False
        ),
    )
    if not has_byok:
        with pytest.raises(ValueError, match="openrouter_api_key"):
            create_llm_provider(settings, secrets=secrets)
        assert requests == []
        return

    provider = create_llm_provider(settings, secrets=secrets)
    try:
        result = await provider.translate(
            utterance_id=uuid.uuid4(),
            text="synthetic source",
            system_prompt="Translate {source_language} to {target_language}",
            source_language="en",
            target_language="ja",
        )
        assert result.text == "synthetic translated result"
        assert len(requests) == 1
        method, url, authorization, body = requests[0]
        assert (method, url) == ("POST", "https://openrouter.ai/api/v1/chat/completions")
        assert authorization == "Bearer synthetic-byok-key"
        assert body["model"] == "openai/gpt-6-luna"
        assert "user" not in body
    finally:
        await provider.close()


def test_create_llm_provider_requires_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALIBABA_API_KEY_BEIJING", raising=False)
    settings = _vnext(llm="qwen")
    secrets = InMemorySecretStore()
    with pytest.raises(ValueError):
        create_llm_provider(settings, secrets=secrets)


async def test_create_stt_backend_from_resolved_deepgram_uses_dto_values_and_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from puripuly_heart.providers.stt.deepgram import _DeepgramSDKSession

    resolved = _resolved_stt_config(
        provider="deepgram",
        source_language="ko-KR",
        model="nova-3-general",
        custom_vocabulary_enabled=True,
        custom_terms={"ko-KR": ("Puripuly", "VRChat")},
    )
    secrets = InMemorySecretStore()
    secrets.set("deepgram_api_key", "dto-deepgram-key")

    backend = wiring_module.create_stt_backend_from_resolved_config(resolved, secrets=secrets)

    assert isinstance(backend, DeepgramRealtimeSTTBackend)

    connected = []

    async def start(session):
        connected.append(session)

    monkeypatch.setattr(_DeepgramSDKSession, "start", start)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "fallback")
    first = await backend.open_session()
    secrets.set("deepgram_api_key", "replacement")
    second = await backend.open_session()
    assert first.api_key == "dto-deepgram-key" and second.api_key == "replacement"
    secrets.delete("deepgram_api_key")
    assert (await backend.open_session()).api_key == "fallback"
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    with pytest.raises(ValueError, match="Missing secret"):
        await backend.open_session()
    assert len(connected) == 3
    secrets.set("deepgram_api_key", "restored")
    assert (await backend.open_session()).api_key == "restored"
    assert backend.model == "nova-3-general"
    assert backend.language == get_deepgram_language("ko-KR")
    assert backend.sample_rate_hz == 16000
    assert list(backend.keyterms) == ["Puripuly", "VRChat"]
    assert backend.stream_label == "self"


def test_create_stt_backend_from_resolved_qwen_audio_uses_endpoint_region_and_secret_ref() -> None:
    resolved = _resolved_stt_config(
        provider="qwen_audio",
        source_language="ja",
        model="qwen-audio-3.1-asr-flash-streaming",
        endpoint="wss://dto-qwen.example/inference",
        region="singapore",
        credential_reference="qwen:singapore",
    )
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_singapore", "dto-qwen-key")

    backend = wiring_module.create_stt_backend_from_resolved_config(resolved, secrets=secrets)

    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.api_key == "dto-qwen-key"
    assert backend.endpoint == "wss://dto-qwen.example/inference"
    assert backend.language_hints == ("ja",)


def test_create_stt_backend_from_resolved_qwen_audio_requires_resolved_endpoint() -> None:
    resolved = _resolved_stt_config(
        provider="qwen_audio",
        source_language="ja",
        model="qwen-audio-3.1-asr-flash-streaming",
        endpoint=None,
        region="singapore",
        credential_reference="qwen:singapore",
    )
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_singapore", "dto-qwen-key")
    with pytest.raises(ValueError, match="resolved WebSocket endpoint"):
        wiring_module.create_stt_backend_from_resolved_config(resolved, secrets=secrets)


def test_create_stt_backend_from_resolved_soniox_uses_options_and_custom_terms() -> None:
    resolved = _resolved_stt_config(
        provider="soniox",
        source_language="zh-CN",
        model="stt-rt-v4-dto",
        endpoint="wss://dto-soniox.example/realtime",
        credential_reference="soniox:stt",
        custom_vocabulary_enabled=True,
        custom_terms={"zh-CN": ("Airi", "Shinano")},
        provider_options={"keepalive_interval_s": 12.5, "trailing_silence_ms": 450},
    )
    secrets = InMemorySecretStore()
    secrets.set("soniox_api_key", "dto-soniox-key")

    backend = wiring_module.create_stt_backend_from_resolved_config(resolved, secrets=secrets)

    assert isinstance(backend, SonioxRealtimeSTTBackend)
    assert backend.api_key == "dto-soniox-key"
    assert backend.model == "stt-rt-v4-dto"
    assert backend.endpoint == "wss://dto-soniox.example/realtime"
    assert backend.sample_rate_hz == 16000
    assert backend.keepalive_interval_s == 12.5
    assert backend.trailing_silence_ms == 450
    assert list(backend.context_terms) == ["Airi", "Shinano"]


def test_create_stt_backend_from_resolved_gpu_provider_fails_without_cpu_fallback() -> None:
    resolved = _resolved_stt_config(
        provider="local_qwen_gpu",
        source_language="ja",
        model=None,
        credential_reference=None,
    )

    with pytest.raises(RuntimeError, match="Vulkan ASR worker is not available"):
        wiring_module.create_stt_backend_from_resolved_config(
            resolved,
            secrets=InMemorySecretStore(),
        )


def test_peer_qwen_gpu_auto_omits_hint_while_manual_uses_qwen_code(tmp_path: Path) -> None:
    runtime = object()

    automatic = _resolved_stt_config(
        channel="peer",
        provider="local_qwen_gpu",
        source_language="ja",
        model=None,
        credential_reference=None,
    )
    automatic = replace(automatic, source_mode="auto")
    manual = replace(automatic, source_mode="manual")

    automatic_backend = wiring_module.create_stt_backend_from_resolved_config(
        automatic,
        secrets=InMemorySecretStore(),
        gpu_runtime=runtime,
        gpu_model_path=tmp_path / "model.gguf",
    )
    manual_backend = wiring_module.create_stt_backend_from_resolved_config(
        manual,
        secrets=InMemorySecretStore(),
        gpu_runtime=runtime,
        gpu_model_path=tmp_path / "model.gguf",
    )

    assert automatic_backend.source_mode == "auto"
    assert automatic_backend.language_hint is None
    assert manual_backend.source_mode == "manual"
    assert manual_backend.language_hint == "ja"


async def test_peer_deepgram_backend_uses_resolved_peer_configuration() -> None:
    resolved = _resolved_stt_config(
        channel="peer",
        provider="deepgram",
        source_language="zh-CN",
        model="dto-peer-model",
        input_host_api=None,
        input_device=None,
        output_device="Steam Streaming Speakers",
    )
    secrets = InMemorySecretStore()
    secrets.set("deepgram_api_key", "peer-key")

    backend = wiring_module.create_peer_stt_backend_from_resolved_config(
        resolved,
        secrets=secrets,
    )

    assert isinstance(backend, DeepgramRealtimeSTTBackend)
    assert await backend.resolve_api_key() == "peer-key"
    assert backend.model == "dto-peer-model"
    assert backend.language == get_deepgram_language("zh-CN")
    assert backend.stream_label == "peer"


def test_resolve_overlay_config_maps_desktop_flet_to_resolved_desktop_options() -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            overlay=replace(
                settings.intent.overlay,
                target="desktop",
                show_translation=False,
                show_peer_original=True,
                calibration=replace(settings.intent.overlay.calibration, distance=2.5),
                desktop_flet=DesktopFletOverlayIntent(
                    size_preset="large",
                    position=DesktopFletOverlayPositionIntent(x=111, y=222),
                    visual=DesktopFletOverlayVisualIntent(background_alpha=0.44),
                ),
            ),
        ),
    )

    resolved = wiring_module.resolve_overlay_config_from_vnext(
        settings,
        enabled=True,
        locked=True,
    )

    assert resolved.enabled is True
    assert resolved.target == "desktop"
    assert resolved.show_translation is False
    assert resolved.show_peer_original is True
    assert resolved.calibration["distance"] == 2.5
    assert resolved.desktop_overlay_options == {
        "size_preset": "large",
        "position": {"x": 111, "y": 222},
        "locked": True,
        "swap_caption_languages": False,
        "visual": {
            "text_scale": 1.0,
            "background_alpha": 0.44,
            "outline_width": None,
        },
    }
    assert "desktop_flet" not in resolved.desktop_overlay_options


def test_create_stt_backend_deepgram_passes_effective_custom_terms() -> None:
    settings = _vnext(
        stt_provider="deepgram",
        deepgram_model="nova-3",
        custom_vocabulary_enabled=True,
        custom_terms={"ko": [" Puripuly ", "", "VRChat", "Puripuly"]},
    )
    secrets = InMemorySecretStore()
    secrets.set("deepgram_api_key", "k3")

    backend = create_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, DeepgramRealtimeSTTBackend)
    assert list(backend.keyterms) == ["Puripuly", "VRChat"]


def test_create_stt_backend_rejects_invalid_compatibility_provider() -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(settings.intent.stt, provider="corrupt-self-stt-provider"),
        ),
    )

    with pytest.raises(ValueError, match="Unsupported STT provider"):
        resolve_self_stt_runtime_config_from_vnext(settings)


async def test_peer_deepgram_uses_dedicated_configuration_without_hint_terms() -> None:
    settings = _vnext(
        stt_provider="soniox",
        peer_stt_provider="deepgram",
        deepgram_model="nova-3",
        source_language="ko",
        peer_source_language="zh-CN",
    )
    secrets = InMemorySecretStore()
    secrets.set("deepgram_api_key", "peer-k")

    backend = create_peer_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, DeepgramRealtimeSTTBackend)
    assert await backend.resolve_api_key() == "peer-k"
    assert backend.model == "nova-3"
    assert backend.sample_rate_hz == 16000
    assert backend.language == get_deepgram_language(
        settings.intent.languages.effective_peer_source
    )
    assert list(backend.keyterms) == []
    assert backend.stream_label == "peer"


def test_resolve_peer_stt_config_always_uses_self_deepgram_model() -> None:
    settings = _vnext(peer_stt_provider="deepgram", deepgram_model="nova-3-general")

    resolved = resolve_peer_stt_config(settings)

    assert resolved.provider == STTProviderName.DEEPGRAM
    assert resolved.model == "nova-3-general"


def test_resolve_peer_stt_config_exposes_legacy_provider_specific_fields() -> None:
    settings = _vnext(
        peer_stt_provider="soniox",
        peer_source_language="zh-CN",
        soniox_model="stt-rt-v4-peer",
        soniox_endpoint="wss://peer-soniox.example/realtime",
        soniox_keepalive_interval_s=12.5,
        soniox_trailing_silence_ms=700,
    )

    resolved = resolve_peer_stt_config(settings)

    assert isinstance(resolved, ResolvedPeerSTTConfig)
    assert resolved.provider is STTProviderName.SONIOX
    assert resolved.source_language == "zh-CN"
    assert resolved.sample_rate_hz == 16000
    assert resolved.keyterms == ()
    assert resolved.deepgram_model is None
    assert resolved.qwen_region is None
    assert resolved.soniox_model == "stt-rt-v4-peer"
    assert resolved.soniox_endpoint == "wss://peer-soniox.example/realtime"
    assert resolved.soniox_keepalive_interval_s == 12.5
    assert resolved.soniox_trailing_silence_ms == 700


def test_resolve_peer_stt_config_rejects_invalid_compatibility_provider() -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            peer_stt=replace(settings.intent.peer_stt, provider="corrupt-peer-stt-provider"),
        ),
    )

    with pytest.raises(ValueError, match="Unsupported peer STT provider"):
        resolve_peer_stt_config(settings)


def test_create_peer_stt_backend_uses_peer_selected_soniox_provider() -> None:
    settings = _vnext(
        peer_stt_provider="soniox",
        peer_source_language="ko",
        soniox_model="stt-rt-v4",
    )
    secrets = InMemorySecretStore()
    secrets.set("soniox_api_key", "peer-soniox")

    backend = create_peer_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, SonioxRealtimeSTTBackend)
    assert backend.api_key == "peer-soniox"
    assert backend.model == "stt-rt-v4"


def test_create_peer_stt_backend_uses_shared_qwen_region_for_endpoint_and_secret() -> None:
    settings = _vnext(peer_stt_provider="qwen_audio", qwen_region="singapore")
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_singapore", "peer-qwen")

    backend = create_peer_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.api_key == "peer-qwen"
    assert backend.endpoint == "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference"


def test_build_peer_stt_provider_signature_includes_backend_affecting_values() -> None:
    settings = _vnext(
        peer_stt_provider="soniox",
        peer_source_language="zh-CN",
        soniox_model="stt-rt-v4",
        soniox_trailing_silence_ms=350,
    )

    signature = build_peer_stt_provider_signature(settings)

    assert STTProviderName.SONIOX in signature
    assert "zh-CN" in signature
    assert "stt-rt-v4" in signature
    assert 350 in signature


def test_peer_auto_detection_keeps_self_language_restriction_separate() -> None:
    settings = _vnext(
        stt_provider="soniox",
        peer_stt_provider="soniox",
        peer_source_mode="auto",
        peer_expected_languages=["ja", "zh-TW"],
    )

    peer = resolve_peer_stt_runtime_config(settings)
    self_config = resolve_stt_config(self_stt_runtime_intent_from_vnext(settings))

    assert peer.provider_options["enable_language_identification"] is True
    assert peer.provider_options["language_hints"] == ("ja", "zh")
    assert "enable_language_identification" not in self_config.provider_options
    assert self_config.provider_options["language_hints"] == ("ko",)
    assert self_config.provider_options["language_hints_strict"] is True
    assert "language_hints_strict" not in peer.provider_options


@pytest.mark.parametrize(
    ("provider", "expected_options"),
    [
        (
            "soniox",
            {
                "enable_language_identification": True,
                "language_hints": ("zh", "ko"),
                "language_hints_strict": True,
            },
        ),
        (
            "gemini_transcribe",
            {"auto_language": True, "language_codes": ("zh-TW", "ko-KR")},
        ),
        ("rolling_free", {"language_codes": ("zh-TW", "ko-KR")}),
        ("qwen_audio", {"language_hints": ("zh", "ko")}),
    ],
)
def test_self_secondary_source_sets_only_the_two_source_language_hints(
    provider: str, expected_options: dict[str, object]
) -> None:
    settings = _vnext(stt_provider=provider)
    languages = replace(
        settings.intent.languages,
        secondary_source_language="ko",
        source_language="zh-TW",
        target_language="ja",
        secondary_target_language="en",
        peer_expected_languages=["fr"],
    )
    settings = replace(settings, intent=replace(settings.intent, languages=languages))

    capture = build_self_capture_session_config_from_vnext(settings)
    config = resolve_self_stt_runtime_config_from_vnext(settings)

    assert capture.expected_languages == ("zh-TW", "ko")
    assert config.source_mode == "auto"
    assert config.source_language == "zh-TW"
    assert {key: config.provider_options[key] for key in expected_options} == expected_options


@pytest.mark.parametrize(
    "build_signature",
    [build_self_stt_runtime_signature, build_self_stt_provider_signature_from_vnext],
)
def test_self_stt_signature_changes_only_for_effective_hint_updates(build_signature) -> None:
    manual = _vnext(stt_provider="soniox")
    automatic_languages = replace(manual.intent.languages, secondary_source_language="en")
    automatic = replace(manual, intent=replace(manual.intent, languages=automatic_languages))
    automatic_with_new_target = replace(
        automatic,
        intent=replace(
            automatic.intent, languages=replace(automatic_languages, target_language="ja")
        ),
    )
    automatic_with_new_source = replace(
        automatic,
        intent=replace(
            automatic.intent, languages=replace(automatic_languages, secondary_source_language="ja")
        ),
    )
    unsupported = replace(
        automatic,
        intent=replace(automatic.intent, stt=replace(automatic.intent.stt, provider="deepgram")),
    )
    unsupported_with_new_source = replace(
        unsupported,
        intent=replace(unsupported.intent, languages=automatic_with_new_source.intent.languages),
    )

    assert build_signature(manual) != build_signature(automatic)
    assert build_signature(automatic) == build_signature(automatic_with_new_target)
    assert build_signature(automatic) != build_signature(automatic_with_new_source)
    assert build_signature(unsupported) == build_signature(unsupported_with_new_source)


def test_self_secondary_source_combines_custom_vocabulary_only_for_supporting_provider() -> None:
    baseline = _vnext(
        stt_provider="soniox",
        custom_vocabulary_enabled=True,
        custom_terms={
            "ko": ["Seoul", "PuriPuly"],
            "en": [" PuriPuly ", "Monday"],
            "ja": ["Tokyo"],
        },
    )
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            languages=replace(baseline.intent.languages, secondary_source_language="en"),
        ),
    )
    switched = replace(
        settings,
        intent=replace(
            settings.intent, stt=replace(settings.intent.stt, provider="elevenlabs_scribe")
        ),
    )

    soniox = resolve_self_stt_runtime_config_from_vnext(settings)
    scribe = resolve_self_stt_runtime_config_from_vnext(switched)
    assert soniox.custom_terms["ko"] == ("Seoul", "PuriPuly", "Monday")
    assert scribe.custom_terms["ko"] == ("Seoul", "PuriPuly")
    assert scribe.provider_options["auto_language"] is False
    assert scribe.provider_options["language_code"] == "ko"


def test_local_qwen_ignores_the_stored_secondary_source() -> None:
    baseline = _vnext(stt_provider="local_qwen_gpu")
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            languages=replace(baseline.intent.languages, secondary_source_language="en"),
        ),
    )

    capture = build_self_capture_session_config_from_vnext(settings)

    assert capture.expected_languages == ("ko",)
    assert capture.session_options is not None
    assert capture.session_options.source_mode == "manual"
    assert capture.session_options.language_hint == "ko"


def test_peer_auto_detection_falls_back_to_manual_configuration_for_other_providers() -> None:
    settings = _vnext(
        peer_stt_provider="deepgram",
        peer_source_mode="auto",
        peer_expected_languages=["ja"],
    )

    peer = resolve_peer_stt_runtime_config(settings)

    assert peer.source_language == settings.intent.languages.effective_peer_source
    assert peer.provider_options == {}


def test_vnext_peer_runtime_resolution_and_signature_use_canonical_auto_intent() -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            peer_stt=replace(settings.intent.peer_stt, provider="soniox"),
            languages=replace(
                settings.intent.languages,
                peer_source_mode="auto",
                peer_expected_languages=["ja", "zh-TW"],
            ),
        ),
    )

    automatic = resolve_peer_stt_runtime_config_from_vnext(settings)
    automatic_signature = build_peer_stt_provider_signature_from_vnext(settings)
    manual_settings = replace(
        settings,
        intent=replace(
            settings.intent,
            languages=replace(settings.intent.languages, peer_source_mode="manual"),
        ),
    )

    manual = resolve_peer_stt_runtime_config_from_vnext(manual_settings)

    assert automatic.provider_options["enable_language_identification"] is True
    assert automatic.provider_options["language_hints"] == ("ja", "zh")
    assert automatic_signature != build_peer_stt_provider_signature_from_vnext(manual_settings)
    assert "enable_language_identification" not in manual.provider_options
    assert manual.provider_options["language_hints"] == ("en",)
    assert "language_hints_strict" not in manual.provider_options
    assert "language_hints_strict" not in automatic.provider_options


def test_vnext_peer_auto_without_expected_languages_omits_hints() -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            peer_stt=replace(settings.intent.peer_stt, provider="soniox"),
            languages=replace(
                settings.intent.languages,
                peer_source_mode="auto",
                peer_expected_languages=[],
            ),
        ),
    )

    automatic = resolve_peer_stt_runtime_config_from_vnext(settings)

    assert automatic.provider_options["enable_language_identification"] is True
    assert "language_hints" not in automatic.provider_options
    assert "language_hints_strict" not in automatic.provider_options


def test_vnext_peer_runtime_keeps_self_and_non_soniox_paths_manual() -> None:
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(settings.intent.stt, provider="soniox"),
            peer_stt=replace(settings.intent.peer_stt, provider="deepgram"),
            languages=replace(
                settings.intent.languages,
                peer_source_mode="auto",
                peer_expected_languages=["ja"],
            ),
        ),
    )

    peer = resolve_peer_stt_runtime_config_from_vnext(settings)
    self_config = resolve_stt_config(self_stt_runtime_intent_from_vnext(AppSettingsVNext()))

    assert peer.provider == "deepgram"
    assert peer.provider_options == {}
    assert self_config.provider_options.get("enable_language_identification") is None


def test_self_soniox_is_strict_while_manual_peer_uses_a_soft_hint() -> None:
    settings = _vnext(stt_provider="soniox", peer_stt_provider="soniox")
    secrets = InMemorySecretStore()
    secrets.set("soniox_api_key", "soniox-key")

    self_backend = create_stt_backend(settings, secrets=secrets)
    peer_backend = create_peer_stt_backend(settings, secrets=secrets)

    assert isinstance(self_backend, SonioxRealtimeSTTBackend)
    assert isinstance(peer_backend, SonioxRealtimeSTTBackend)
    assert self_backend.language_hints == ["ko"]
    assert self_backend.language_hints_strict is True
    assert peer_backend.language_hints == ["en"]
    assert peer_backend.language_hints_strict is False
    assert self_backend.enable_speaker_diarization is False
    assert peer_backend.enable_speaker_diarization is False


def test_soniox_speaker_diarization_setting_rebuilds_and_configures_both_channels() -> None:
    settings = _vnext(stt_provider="soniox", peer_stt_provider="soniox")
    enabled_settings = replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(
                settings.intent.stt,
                soniox=replace(
                    settings.intent.stt.soniox,
                    enable_speaker_diarization=True,
                ),
            ),
        ),
    )
    secrets = InMemorySecretStore()
    secrets.set("soniox_api_key", "soniox-key")

    self_backend = create_stt_backend(settings, secrets=secrets)
    peer_backend = create_peer_stt_backend(settings, secrets=secrets)

    assert build_self_stt_runtime_signature(settings) != build_self_stt_runtime_signature(
        enabled_settings
    )
    assert build_peer_stt_provider_signature(settings) != build_peer_stt_provider_signature(
        enabled_settings
    )
    assert self_backend.enable_speaker_diarization is False
    assert peer_backend.enable_speaker_diarization is False


def test_scribe_diarization_only_changes_direct_peer_runtime() -> None:
    from puripuly_heart.core.stt.rolling import RollingSTTBackend
    from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend

    default = AppSettingsVNext().intent.stt.elevenlabs_scribe
    enabled = replace(default, enable_speaker_diarization=True)
    secrets = InMemorySecretStore()
    secrets.set("elevenlabs_scribe_api_key", "scribe-key")
    secrets.set("soniox_api_key", "soniox-key")
    off = _vnext(stt_provider="elevenlabs_scribe", peer_stt_provider="elevenlabs_scribe")
    on = _vnext(
        stt_provider="elevenlabs_scribe",
        peer_stt_provider="elevenlabs_scribe",
        elevenlabs_scribe=enabled,
    )
    peer_off = create_peer_stt_backend(off, secrets=secrets)
    peer_on = create_peer_stt_backend(on, secrets=secrets)
    self_on = create_stt_backend(on, secrets=secrets)
    assert isinstance(peer_off, ElevenLabsScribeSTTBackend) and not peer_off.diarize
    assert isinstance(peer_on, ElevenLabsScribeSTTBackend) and peer_on.diarize
    assert isinstance(self_on, ElevenLabsScribeSTTBackend) and not self_on.diarize
    assert build_peer_stt_provider_signature(on) != build_peer_stt_provider_signature(off)
    assert build_self_stt_runtime_signature(on) == build_self_stt_runtime_signature(off)

    for provider in ("rolling_free", "soniox"):
        options = {
            "peer_stt_provider": provider,
            "cloud_free_tier_providers": ["elevenlabs_scribe"],
        }
        alternate = _vnext(**options, elevenlabs_scribe=enabled)
        assert build_peer_stt_provider_signature(alternate) == build_peer_stt_provider_signature(
            _vnext(**options)
        )
        backend = create_peer_stt_backend(alternate, secrets=secrets)
        if isinstance(backend, RollingSTTBackend):
            (definition,) = backend.providers
            member = definition.build_backend()
            assert isinstance(member, ElevenLabsScribeSTTBackend) and not member.diarize
        else:
            assert isinstance(backend, SonioxRealtimeSTTBackend)
            assert backend.enable_speaker_diarization is False


def test_build_peer_stt_provider_signature_uses_fixed_16khz_runtime_contract() -> None:
    settings = _vnext(peer_stt_provider="qwen_audio")

    signature = build_peer_stt_provider_signature(settings)

    assert signature[2] == 16000


def test_resolve_peer_stt_config_uses_fixed_qwen_audio_model() -> None:
    settings = _vnext(peer_stt_provider="qwen_audio")

    resolved = resolve_peer_stt_config(settings)

    assert resolved.model == "qwen-audio-3.1-asr-flash-streaming"


def test_qwen_audio_auto_mode_survives_peer_runtime_normalization() -> None:
    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=["ja", "zh-TW"],
    )

    intent = peer_stt_runtime_intent_from_vnext(settings)

    assert intent.provider == "qwen_audio"
    assert intent.source_mode == "auto"
    assert intent.qwen_audio_language_hints == ("ja", "zh")


def test_qwen_audio_manual_mode_keeps_single_hint_contract() -> None:
    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="manual",
        peer_source_language="ja",
        peer_expected_languages=["ko", "ja"],
    )

    resolved = resolve_peer_stt_runtime_config(settings)

    assert resolved.source_mode == "manual"
    assert resolved.provider_options == {}


def test_qwen_audio_auto_without_expected_languages_omits_hints() -> None:
    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=[],
    )

    resolved = resolve_peer_stt_runtime_config(settings)

    assert resolved.source_mode == "auto"
    assert resolved.provider_options["language_hints"] == ()


def test_qwen_audio_auto_sends_ordered_mapped_deduped_hints() -> None:
    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=["ko", "ja", "zh-CN", "zh-TW", "en"],
    )

    resolved = resolve_peer_stt_runtime_config(settings)

    assert resolved.source_mode == "auto"
    assert resolved.provider_options["language_hints"] == ("ko", "ja", "zh", "en")


def test_gemini_transcribe_auto_sends_expected_language_codes_up_to_32() -> None:
    settings = _vnext(
        peer_stt_provider="gemini_transcribe",
        peer_source_mode="auto",
        peer_expected_languages=["ko", "ja", "zh-TW", "en", "xx"],
    )

    resolved = resolve_peer_stt_runtime_config(settings)

    assert resolved.model == "gemini-transcribe-live-1"
    assert resolved.source_mode == "auto"
    assert resolved.provider_options["language_codes"] == ("ko-KR", "ja-JP", "zh-TW", "en-US")
    assert resolved.provider_options["auto_language"] is True


def test_gemini_transcribe_auto_without_expected_languages_omits_codes() -> None:
    settings = _vnext(
        peer_stt_provider="gemini_transcribe",
        peer_source_mode="auto",
        peer_expected_languages=[],
    )

    resolved = resolve_peer_stt_runtime_config(settings)

    assert resolved.source_mode == "auto"
    assert resolved.provider_options["language_codes"] == ()
    assert resolved.provider_options["auto_language"] is True


def test_qwen_audio_auto_drops_unsupported_expected_languages() -> None:
    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=["ko", "xx", "et", "ja"],
    )

    resolved = resolve_peer_stt_runtime_config(settings)

    assert resolved.provider_options["language_hints"] == ("ko", "ja")


def test_qwen_audio_provider_handoff_caps_hints_at_four() -> None:
    from puripuly_heart.providers.stt.qwen_audio import QwenAudioStreamingSTTBackend

    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=["ko", "ja", "zh-CN", "zh-TW", "en", "fr"],
    )
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_beijing", "k-audio")

    backend = create_peer_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.language_hints == ("ko", "ja", "zh", "en")


def test_qwen_audio_manual_handoff_sends_single_mapped_hint() -> None:
    from puripuly_heart.providers.stt.qwen_audio import QwenAudioStreamingSTTBackend

    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="manual",
        peer_source_language="ja",
    )
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_beijing", "k-audio")

    backend = create_peer_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.language_hints == ("ja",)


def test_peer_expected_languages_remain_untruncated_for_qwen_audio() -> None:
    settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=["ko", "ja", "zh-CN", "zh-TW", "en", "fr"],
    )

    _ = resolve_peer_stt_runtime_config(settings)

    assert settings.intent.languages.peer_expected_languages == [
        "ko",
        "ja",
        "zh-CN",
        "zh-TW",
        "en",
        "fr",
    ]


def test_peer_stt_provider_signature_tracks_qwen_audio_language_hints() -> None:
    auto_settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=["ko", "ja"],
    )
    other_hints = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="auto",
        peer_expected_languages=["ko", "en"],
    )
    manual_settings = _vnext(
        peer_stt_provider="qwen_audio",
        peer_source_mode="manual",
        peer_source_language="ja",
    )

    assert build_peer_stt_provider_signature_from_vnext(
        auto_settings
    ) != build_peer_stt_provider_signature_from_vnext(other_hints)
    assert build_peer_stt_provider_signature_from_vnext(
        auto_settings
    ) != build_peer_stt_provider_signature_from_vnext(manual_settings)


def test_resolve_peer_stt_config_uses_shared_soniox_endpoint_keepalive_and_trailing_silence() -> (
    None
):
    settings = _vnext(
        peer_stt_provider="soniox",
        soniox_model="self-soniox",
        soniox_endpoint="wss://self-soniox.example/realtime",
        soniox_keepalive_interval_s=12.5,
        soniox_trailing_silence_ms=900,
    )

    resolved = resolve_peer_stt_config(settings)

    assert resolved.model == "self-soniox"
    assert resolved.endpoint == "wss://self-soniox.example/realtime"
    assert resolved.provider_options["keepalive_interval_s"] == 12.5
    assert resolved.provider_options["trailing_silence_ms"] == 900


def test_create_stt_backend_qwen_audio_uses_settings_and_secret() -> None:
    settings = _vnext(stt_provider="qwen_audio")
    secrets = InMemorySecretStore()
    # Default region is Beijing, so we need alibaba_api_key_beijing
    secrets.set("alibaba_api_key_beijing", "k4")

    backend = create_stt_backend(settings, secrets=secrets)
    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.api_key == "k4"
    assert backend.model == "qwen-audio-3.1-asr-flash-streaming"
    # Endpoint is derived from region (Beijing default)
    assert backend.endpoint == "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
    assert backend.sample_rate_hz == 16000
    assert backend.language_hints == ("ko",)


def test_create_stt_backend_qwen_audio_uses_custom_terms() -> None:
    settings = _vnext(
        stt_provider="qwen_audio",
        custom_vocabulary_enabled=True,
        custom_terms={"ko": ["Puripuly", "VRChat"]},
    )
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_beijing", "k4")

    backend = create_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.api_key == "k4"
    assert backend.language_hints == ("ko",)
    assert backend.hotwords == ("Puripuly", "VRChat")


def test_create_stt_backend_qwen_audio_uses_singapore_region() -> None:
    settings = _vnext(stt_provider="qwen_audio", qwen_region="singapore")
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key_singapore", "k5")

    backend = create_stt_backend(settings, secrets=secrets)
    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.endpoint == "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference"


def test_create_stt_backend_qwen_audio_uses_legacy_alibaba_secret_key() -> None:
    settings = _vnext(stt_provider="qwen_audio")
    secrets = InMemorySecretStore()
    secrets.set("alibaba_api_key", "legacy-k4")

    backend = create_stt_backend(settings, secrets=secrets)
    assert isinstance(backend, QwenAudioStreamingSTTBackend)
    assert backend.api_key == "legacy-k4"
    # Legacy key should be backfilled to region-specific key for future runs.
    assert secrets.get("alibaba_api_key_beijing") == "legacy-k4"


def test_rolling_free_provider_resolves_directly_without_toggle() -> None:
    settings = _vnext(stt_provider="rolling_free")

    intent = self_stt_runtime_intent_from_vnext(settings)
    assert intent.provider == "rolling_free"

    resolved = resolve_self_stt_runtime_config_from_vnext(settings)
    assert resolved.provider == "rolling_free"
    assert resolved.provider_options.get("mode") == "rolling_free"
    assert resolved.provider_options.get("gemini_model") == "gemini-transcribe-live-1"
    assert resolved.provider_options.get("members") == ("gemini_transcribe",)

    peer_settings = _vnext(peer_stt_provider="rolling_free")
    peer_intent = peer_stt_runtime_intent_from_vnext(peer_settings)
    assert peer_intent.provider == "rolling_free"


def test_resolve_peer_stt_config_supports_rolling_free() -> None:
    settings = _vnext(peer_stt_provider="rolling_free")

    resolved = resolve_peer_stt_config(settings)

    assert resolved.provider is STTProviderName.ROLLING_FREE
    assert resolved.deepgram_model == settings.intent.stt.deepgram.model
    assert resolved.gemini_transcribe_model == settings.intent.stt.gemini_transcribe.model
    assert resolved.elevenlabs_scribe_model == settings.intent.stt.elevenlabs_scribe.model


def test_peer_rolling_auto_keeps_source_mode_and_omits_deepgram() -> None:
    from puripuly_heart.core.storage.secrets import InMemorySecretStore

    settings = _vnext(
        peer_stt_provider="rolling_free",
        peer_source_mode="auto",
        cloud_free_tier_providers=["gemini_transcribe", "elevenlabs_scribe", "deepgram"],
    )

    resolved = resolve_peer_stt_runtime_config_from_vnext(settings)
    backend = create_stt_backend_from_resolved_config(
        resolved,
        secrets=InMemorySecretStore(),
    )

    assert resolved.source_mode == "auto"
    assert [definition.name.value for definition in backend.providers] == [
        "elevenlabs_scribe",
        "gemini_transcribe",
    ]


def test_peer_rolling_manual_keeps_deepgram_as_last_resort() -> None:
    from puripuly_heart.core.storage.secrets import InMemorySecretStore

    settings = _vnext(
        peer_stt_provider="rolling_free",
        peer_source_mode="manual",
        cloud_free_tier_providers=["gemini_transcribe", "deepgram"],
    )

    resolved = resolve_peer_stt_runtime_config_from_vnext(settings)
    backend = create_stt_backend_from_resolved_config(
        resolved,
        secrets=InMemorySecretStore(),
    )

    assert resolved.source_mode == "manual"
    assert [definition.name.value for definition in backend.providers] == [
        "gemini_transcribe",
        "deepgram",
    ]


def test_peer_rolling_deepgram_only_rejects_auto_language() -> None:
    from puripuly_heart.core.storage.secrets import InMemorySecretStore

    settings = _vnext(
        peer_stt_provider="rolling_free",
        peer_source_mode="auto",
        cloud_free_tier_providers=["deepgram"],
    )

    resolved = resolve_peer_stt_runtime_config_from_vnext(settings)
    backend = create_stt_backend_from_resolved_config(
        resolved,
        secrets=InMemorySecretStore(),
    )

    assert resolved.source_mode == "manual"
    assert [definition.name.value for definition in backend.providers] == ["deepgram"]


def test_self_rolling_does_not_use_peer_auto_language() -> None:
    from puripuly_heart.core.storage.secrets import InMemorySecretStore

    settings = _vnext(
        stt_provider="rolling_free",
        peer_stt_provider="rolling_free",
        peer_source_mode="auto",
        cloud_free_tier_providers=["gemini_transcribe", "deepgram"],
    )

    resolved = resolve_self_stt_runtime_config_from_vnext(settings)
    backend = create_stt_backend_from_resolved_config(
        resolved,
        secrets=InMemorySecretStore(),
    )

    assert resolved.source_mode == "manual"
    assert [definition.name.value for definition in backend.providers] == [
        "gemini_transcribe",
        "deepgram",
    ]


def test_peer_rolling_auto_uses_expected_languages_for_gemini_hints() -> None:
    from puripuly_heart.core.language import (
        GEMINI_TRANSCRIBE_MAX_LANGUAGE_HINTS,
    )
    from puripuly_heart.core.language import (
        gemini_transcribe_language_hints as build_gemini_hints,
    )

    expected_languages = ["en", "ja"]
    settings = _vnext(
        peer_stt_provider="rolling_free",
        peer_source_mode="auto",
        peer_expected_languages=expected_languages,
    )

    hints = build_gemini_hints(
        expected_languages,
        limit=GEMINI_TRANSCRIBE_MAX_LANGUAGE_HINTS,
    )
    assert hints

    intent = peer_stt_runtime_intent_from_vnext(settings)
    assert intent.provider == "rolling_free"
    assert intent.gemini_transcribe_language_codes == tuple(hints)

    resolved = resolve_peer_stt_runtime_config_from_vnext(settings)
    assert resolved.provider == "rolling_free"
    assert resolved.provider_options.get("language_codes") == tuple(hints)


def test_peer_rolling_manual_uses_source_language_for_gemini_hints() -> None:
    from puripuly_heart.providers.stt.gemini_transcribe import gemini_transcribe_language_codes

    settings = _vnext(
        peer_stt_provider="rolling_free",
        peer_source_language="ko",
        peer_source_mode="manual",
    )

    intent = peer_stt_runtime_intent_from_vnext(settings)

    assert intent.provider == "rolling_free"
    assert intent.gemini_transcribe_language_codes == tuple(gemini_transcribe_language_codes("ko"))


def test_rolling_backend_includes_only_selected_cloud_free_tier_members() -> None:
    from puripuly_heart.core.storage.secrets import InMemorySecretStore

    settings = _vnext(
        stt_provider="rolling_free",
        cloud_free_tier_providers=["deepgram", "gemini_transcribe"],
    )
    resolved = resolve_self_stt_runtime_config_from_vnext(settings)
    assert resolved.provider_options.get("members") == (
        "gemini_transcribe",
        "deepgram",
    )
    backend = create_stt_backend_from_resolved_config(
        resolved,
        secrets=InMemorySecretStore(),
    )
    assert [definition.name.value for definition in backend.providers] == [
        "gemini_transcribe",
        "deepgram",
    ]


def test_rolling_backend_accepts_list_members_in_provider_options() -> None:
    from puripuly_heart.core.storage.secrets import InMemorySecretStore

    resolved = _resolved_stt_config(
        provider="rolling_free",
        credential_reference=None,
        provider_options={
            "mode": "rolling_free",
            "members": ["deepgram", "elevenlabs_scribe"],
        },
    )
    backend = create_stt_backend_from_resolved_config(
        resolved,
        secrets=InMemorySecretStore(),
    )
    assert [definition.name.value for definition in backend.providers] == [
        "elevenlabs_scribe",
        "deepgram",
    ]


def test_rolling_auto_with_deepgram_only_falls_back_to_first_priority() -> None:
    from puripuly_heart.core.storage.secrets import InMemorySecretStore

    resolved = replace(
        _resolved_stt_config(
            provider="rolling_free",
            credential_reference=None,
            provider_options={
                "mode": "rolling_free",
                "members": ["deepgram"],
            },
        ),
        source_mode="auto",
    )
    backend = create_stt_backend_from_resolved_config(
        resolved,
        secrets=InMemorySecretStore(),
    )
    assert [definition.name.value for definition in backend.providers] == [
        "elevenlabs_scribe",
    ]


class _CountingSecretStore(InMemorySecretStore):
    def __init__(self) -> None:
        super().__init__()
        self.gets: list[str] = []

    def get(self, key: str) -> str | None:
        self.gets.append(key)
        return super().get(key)


def test_rolling_backend_prepares_configured_members_once() -> None:
    from puripuly_heart.providers.stt.gemini_transcribe import GeminiTranscribeSTTBackend

    secrets = _CountingSecretStore()
    secrets.set("gemini_api_key", "gemini-key")
    secrets.set("deepgram_api_key", "deepgram-key")
    settings = _vnext(
        stt_provider="rolling_free",
        cloud_free_tier_providers=["gemini_transcribe", "deepgram"],
    )

    backend = create_stt_backend(settings, secrets=secrets)
    gets_after_prepare = list(secrets.gets)

    assert gets_after_prepare.count("gemini_api_key") == 1
    assert gets_after_prepare.count("deepgram_api_key") == 1
    by_name = {definition.name.value: definition for definition in backend.providers}
    gemini = by_name["gemini_transcribe"]
    deepgram = by_name["deepgram"]
    assert gemini.is_configured() is True
    assert deepgram.is_configured() is True
    gemini_backend = gemini.build_backend()
    deepgram_backend = deepgram.build_backend()
    assert isinstance(gemini_backend, GeminiTranscribeSTTBackend)
    assert gemini_backend.api_key == "gemini-key"
    assert isinstance(deepgram_backend, DeepgramRealtimeSTTBackend)
    assert deepgram_backend.api_key == "deepgram-key"
    assert gemini.build_backend() is gemini_backend
    assert deepgram.build_backend() is deepgram_backend
    assert secrets.gets == gets_after_prepare


def test_rolling_backend_skips_prepare_for_members_without_keys() -> None:
    secrets = _CountingSecretStore()
    secrets.set("gemini_api_key", "gemini-key")
    settings = _vnext(
        stt_provider="rolling_free",
        cloud_free_tier_providers=["gemini_transcribe", "elevenlabs_scribe"],
    )

    backend = create_stt_backend(settings, secrets=secrets)
    gets_after_prepare = list(secrets.gets)
    by_name = {definition.name.value: definition for definition in backend.providers}

    assert by_name["gemini_transcribe"].is_configured() is True
    assert by_name["elevenlabs_scribe"].is_configured() is False
    with pytest.raises(RuntimeError, match="was not prepared"):
        by_name["elevenlabs_scribe"].build_backend()
    assert by_name["gemini_transcribe"].is_configured() is True
    assert by_name["elevenlabs_scribe"].is_configured() is False
    assert secrets.gets == gets_after_prepare


async def test_rolling_backend_rebinds_only_the_changed_member(monkeypatch) -> None:
    from puripuly_heart.app.wiring import wiring_local_asr_provider_runtime as wiring
    from puripuly_heart.app.wiring.wiring_stt_factory import STTCredentials
    from puripuly_heart.core.clock import FakeClock
    from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeBuildRequest
    from puripuly_heart.core.stt.rolling import RollingSTTBackend
    from puripuly_heart.providers.stt.gemini_transcribe import GeminiTranscribeSTTBackend

    secrets = _CountingSecretStore()
    secrets.set("gemini_api_key", "gemini-key")
    secrets.set("deepgram_api_key", "deepgram-key")
    settings = _vnext(
        stt_provider="rolling_free",
        cloud_free_tier_providers=["gemini_transcribe", "deepgram"],
    )

    credentials = STTCredentials()
    backend = create_stt_backend(settings, secrets=secrets, stt_credentials=credentials)
    assert isinstance(backend, RollingSTTBackend)
    monkeypatch.setattr(
        wiring, "create_stt_backend_from_resolved_config", lambda *args, **kwargs: backend
    )
    engine = await wiring.SharedSTTProviderFactory(secrets, FakeClock(), 300, None).create(
        ProviderRuntimeBuildRequest(
            config=resolve_self_stt_runtime_config_from_vnext(settings),
            recognition_projection="scoped",
            provider_signature=("rolling_free",),
            runtime_signature=("self",),
        ),
        gpu_runtime=object(),
    )
    gets_after_prepare = list(secrets.gets)
    by_name = {definition.name.value: definition for definition in backend.providers}
    gemini_backend = by_name["gemini_transcribe"].build_backend()
    deepgram_backend = by_name["deepgram"].build_backend()

    credentials.rebind("gemini_api_key", "gemini-rotated")
    await engine.validate_configuration()
    rebound_gemini = by_name["gemini_transcribe"].build_backend()
    assert isinstance(rebound_gemini, GeminiTranscribeSTTBackend)
    assert rebound_gemini.api_key == "gemini-rotated"
    assert rebound_gemini is not gemini_backend
    assert by_name["deepgram"].build_backend() is deepgram_backend
    assert deepgram_backend.api_key == "deepgram-key"
    assert secrets.gets == gets_after_prepare
    credentials.rebind("elevenlabs_scribe_api_key", "scribe-key")
    with pytest.raises(KeyError):
        backend.status(STTProviderName.ELEVENLABS_SCRIBE)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env")
    credentials.rebind("gemini_api_key", "")
    await engine.validate_configuration()
    assert by_name["gemini_transcribe"].build_backend().api_key == "gemini-env"
    fallback = by_name["gemini_transcribe"].build_backend()
    credentials.rebind("gemini_api_key", "gemini-env")
    await engine.validate_configuration()
    assert by_name["gemini_transcribe"].build_backend() is fallback
    monkeypatch.delenv("GEMINI_API_KEY")
    credentials.rebind("gemini_api_key", "")
    await engine.validate_configuration()
    assert by_name["gemini_transcribe"].is_configured() is False
    with pytest.raises(RuntimeError, match="was not prepared"):
        by_name["gemini_transcribe"].build_backend()
    assert by_name["deepgram"].build_backend() is deepgram_backend
    await engine.close_backend_and_wait()


def test_create_stt_backend_soniox_passes_effective_custom_terms() -> None:
    settings = _vnext(
        stt_provider="soniox",
        custom_vocabulary_enabled=True,
        custom_terms={"ko": [" Puripuly ", "VRChat", "Puripuly", " "]},
    )
    secrets = InMemorySecretStore()
    secrets.set("soniox_api_key", "k6")

    backend = create_stt_backend(settings, secrets=secrets)

    assert isinstance(backend, SonioxRealtimeSTTBackend)
    assert list(backend.context_terms) == ["Puripuly", "VRChat"]


def test_chatgpt_plan_requires_sign_in_secret() -> None:
    from puripuly_heart.config.runtime_resolution import (
        RuntimeResolutionInput,
        normalize_translation_runtime_intent,
        resolve_llm_config,
    )

    config = resolve_llm_config(
        RuntimeResolutionInput(
            translation=normalize_translation_runtime_intent(
                model="gpt_6_luna", connection="chatgpt"
            )
        )
    )
    with pytest.raises(ValueError, match="chatgpt_refresh_token"):
        wiring_llm_factory_module.create_llm_provider_from_resolved_config(
            config,
            secrets=InMemorySecretStore(),
            chatgpt_session=SimpleNamespace(token_generation=0),
        )
