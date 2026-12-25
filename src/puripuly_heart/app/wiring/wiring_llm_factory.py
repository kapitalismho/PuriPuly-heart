from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace

from puripuly_heart.app.ports.secret_store import SecretReadResult
from puripuly_heart.app.services.managed.managed_auth_claims import (
    MANAGED_AUTH_CLAIM_SOURCE_DISCORD,
    MANAGED_AUTH_CLAIM_SOURCE_QQ,
    ManagedAuthClaimGuard,
    local_managed_auth_blocking_source,
)
from puripuly_heart.config.alibaba_connection import (
    alibaba_credential_sources,
    resolve_alibaba_connection,
)
from puripuly_heart.config.llm_profiles import openrouter_alias_for_fields
from puripuly_heart.config.provider_values import (
    OpenRouterCredentialSource,
    OpenRouterLLMModel,
    OpenRouterSelectionAlias,
    parse_openrouter_llm_model,
)
from puripuly_heart.config.resolved import (
    CREDENTIAL_SOURCE_MANAGED,
    CREDENTIAL_SOURCE_NONE,
    CREDENTIAL_SOURCE_SECRET_STORE,
    ResolvedCredentialRequirement,
    ResolvedLLMAttemptPlan,
    ResolvedLLMConfig,
    ResolvedLLMTarget,
)
from puripuly_heart.config.runtime_resolution import (
    CREDENTIAL_REF_CHATGPT_OAUTH,
    CREDENTIAL_REF_OPENAI_BYOK,
    CREDENTIAL_REF_OPENROUTER_BYOK,
    CREDENTIAL_REF_OPENROUTER_MANAGED,
    CREDENTIAL_REF_OPENROUTER_MANAGED_QQ,
    CREDENTIAL_REF_QWEN_BEIJING,
    CREDENTIAL_REF_QWEN_SINGAPORE,
    MANAGED_GEMMA_26B_MODEL,
    MANAGED_GEMMA_MODEL,
    OPENAI_MODEL_GPT_6_LUNA,
    PROVIDER_CHATGPT,
    PROVIDER_DEEPSEEK,
    PROVIDER_INDEX_TRANSLATE,
    PROVIDER_LOCAL_LLM,
    PROVIDER_MANAGED_GEMMA,
    PROVIDER_OPENAI,
    PROVIDER_OPENROUTER,
    PROVIDER_QWEN,
    DirectProviderRuntimeIntent,
    RuntimeResolutionInput,
    normalize_openrouter_runtime_intent,
    normalize_translation_runtime_intent,
    resolve_llm_config,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.chatgpt.session import (
    CHATGPT_REFRESH_TOKEN_SECRET,
    ChatGptAccessTokenPort,
)
from puripuly_heart.core.llm import FallbackRacingLLMProvider
from puripuly_heart.core.llm.fallback_racing import (
    LLMProviderAttempt,
    LLMProviderRoutePlan,
    LLMProviderRouteState,
)
from puripuly_heart.core.llm.provider import LLMProvider, SemaphoreLLMProvider
from puripuly_heart.core.local_translation.assets import (
    GEMMA_26B_MODEL_ID,
    GEMMA_MODEL_ID,
    resolve_gemma_spec,
)
from puripuly_heart.core.local_translation.runtime import ManagedGemmaRuntimeOwner
from puripuly_heart.core.observability import ProviderObservationPort
from puripuly_heart.core.openrouter.managed_openrouter_release import OpenRouterReleaseRuntimeConfig
from puripuly_heart.core.openrouter.openrouter_credentials import (
    OPENROUTER_BYOK_API_KEY_ENV,
    OPENROUTER_BYOK_API_KEY_SECRET,
    OpenRouterCredentialResolution,
    OpenRouterCredentialRuntimeConfig,
    load_managed_openrouter_user_identifier,
    resolve_openrouter_credentials,
)
from puripuly_heart.core.openrouter_routing import (
    OpenRouterProviderRouting,
    OpenRouterRoutingMode,
)
from puripuly_heart.core.storage.secrets import SecretReader, SecretStore
from puripuly_heart.core.translation_policy import FIXED_TRANSLATION_POLICY
from puripuly_heart.domain.models import Translation
from puripuly_heart.providers.llm.chatgpt_plan import ChatGptPlanLLMProvider
from puripuly_heart.providers.llm.deepseek import DeepSeekLLMProvider
from puripuly_heart.providers.llm.index_translate import IndexTranslateProvider
from puripuly_heart.providers.llm.local_openai import LocalOpenAICompatibleLLMProvider
from puripuly_heart.providers.llm.managed_gemma import ManagedGemmaLLMProvider
from puripuly_heart.providers.llm.openai import OpenAILLMProvider
from puripuly_heart.providers.llm.openrouter import OpenRouterLLMProvider
from puripuly_heart.providers.llm.qwen_async import AsyncQwenLLMProvider

from .wiring_managed_auth_factory import (
    managed_release_service_for_openrouter_config,
)
from .wiring_secrets_factory import require_secret, require_secret_any

MANAGED_OPENROUTER_RELEASE_SERVICE_REQUIRED_ERROR = (
    "OpenRouter managed mode requires a managed release service; "
    "non-GUI paths are not wired for managed OpenRouter mode yet"
)


@dataclass(frozen=True, slots=True)
class LlmFactoryManagedIdentity:
    installation_id: str | None = None
    active_managed_credential_ref: str | None = None
    active_managed_expires_at: str | None = None
    local_managed_claim_sources: tuple[str, ...] = ()
    pending_managed_operation_id: str | None = None
    pending_managed_operation_source: str | None = None
    pending_delivery_ack_source: str | None = None


@dataclass(frozen=True, slots=True)
class _PreparedOpenRouterCredentials:
    config: OpenRouterCredentialRuntimeConfig
    secrets: SecretStore = field(repr=False)
    resolution: OpenRouterCredentialResolution = field(repr=False)
    user_identifier: str | None = field(repr=False)


@dataclass(frozen=True, slots=True)
class LlmFactoryResolvedExtras:
    managed_identity: LlmFactoryManagedIdentity | None = None
    gpu_device_id: str = "auto"
    openrouter_credentials: _PreparedOpenRouterCredentials | None = field(default=None, repr=False)


def llm_factory_extras_from_vnext(settings: AppSettingsVNext) -> LlmFactoryResolvedExtras:
    identity = settings.state.managed_connection
    installation_id = identity.installation_id or None
    return LlmFactoryResolvedExtras(
        managed_identity=LlmFactoryManagedIdentity(
            installation_id=installation_id,
            active_managed_credential_ref=identity.active_managed_credential_ref,
            active_managed_expires_at=identity.active_managed_expires_at,
            local_managed_claim_sources=tuple(identity.local_managed_claim_sources),
            pending_managed_operation_id=identity.pending_managed_operation_id,
            pending_managed_operation_source=identity.pending_managed_operation_source,
            pending_delivery_ack_source=identity.pending_delivery_ack_source,
        ),
        gpu_device_id=settings.intent.translation.gpu_device_id,
    )


def prepare_llm_factory_extras(
    runtime_input: RuntimeResolutionInput,
    *,
    secrets: SecretStore,
    extras: LlmFactoryResolvedExtras | None,
) -> LlmFactoryResolvedExtras:
    current = extras or LlmFactoryResolvedExtras()
    target = resolve_llm_config(runtime_input).primary
    if target.provider != PROVIDER_OPENROUTER:
        return current
    source = _openrouter_source_for_resolved_credential(target.credential)
    if source != OpenRouterCredentialSource.MANAGED:
        return current
    config, resolution = _resolve_managed_openrouter_credential(
        target.credential, secrets=secrets, extras=current
    )
    user_identifier = (
        load_managed_openrouter_user_identifier(config, secrets=secrets)
        if resolution.api_key is not None
        else None
    )
    return replace(
        current,
        openrouter_credentials=_PreparedOpenRouterCredentials(
            config=config, secrets=secrets, resolution=resolution, user_identifier=user_identifier
        ),
    )


def managed_openrouter_local_credential_available(
    settings: AppSettingsVNext,
    credential: ResolvedCredentialRequirement,
    *,
    secrets: SecretReader,
) -> bool:
    _, resolution = _resolve_managed_openrouter_credential(
        credential, secrets=secrets, extras=llm_factory_extras_from_vnext(settings)
    )
    return resolution.api_key is not None


def _resolve_managed_openrouter_credential(
    credential: ResolvedCredentialRequirement,
    *,
    secrets: SecretReader,
    extras: LlmFactoryResolvedExtras,
) -> tuple[OpenRouterCredentialRuntimeConfig, OpenRouterCredentialResolution]:
    if _extras_have_opposite_managed_claim_source(extras, credential):
        raise ValueError("OpenRouter managed local claim conflict")
    config = _openrouter_credential_config_from_resolved_fields(
        credential=credential, selected_source=OpenRouterCredentialSource.MANAGED, extras=extras
    )
    return config, resolve_openrouter_credentials(config, secrets=secrets)


def runtime_resolution_input_from_vnext(settings: AppSettingsVNext) -> RuntimeResolutionInput:
    translation = settings.intent.translation
    local_llm = settings.intent.local_llm
    openrouter_intent = normalize_openrouter_runtime_intent(
        model=translation.openrouter_model,
        selected_source=translation.openrouter_selected_source,
        selection_alias=translation.openrouter_selection_alias,
        routing_mode=translation.openrouter_routing_mode,
        provider_routing=translation.openrouter_provider_routing,
        managed_credential_kind=("qq" if translation.connection == "managed_china" else "standard"),
        broker_base_url=translation.openrouter_broker_base_url,
    )
    return RuntimeResolutionInput(
        translation=normalize_translation_runtime_intent(
            model=translation.model,
            connection=translation.connection,
            concurrency_limit=translation.concurrency_limit,
        ),
        openrouter=openrouter_intent,
        direct=DirectProviderRuntimeIntent(
            deepseek_flash_model=translation.deepseek.llm_model,
            qwen_38_flash_model=translation.qwen.llm_model,
            qwen_region=translation.qwen.region,
            qwen_connection=(
                resolve_alibaba_connection(
                    translation.qwen.region, getattr(translation.qwen, translation.qwen.region)
                )
                if translation.model == "qwen38_flash"
                else None
            ),
            local_llm_backend=local_llm.backend,
            local_llm_base_url=local_llm.base_url,
            local_llm_model=local_llm.model,
            local_llm_extra_body=local_llm.extra_body,
        ),
    )


@dataclass(slots=True)
class _LazyFactoryLLMProvider(LLMProvider):
    factory: Callable[[], LLMProvider]
    _delegate: LLMProvider | None = field(init=False, default=None, repr=False)
    _delegate_lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock, repr=False)

    async def _ensure_delegate(self) -> LLMProvider:
        if self._delegate is not None:
            return self._delegate

        async with self._delegate_lock:
            if self._delegate is None:
                self._delegate = self.factory()
            return self._delegate

    async def translate(
        self,
        *,
        utterance_id,
        text: str,
        system_prompt: str,
        source_language: str,
        target_language: str,
        context: str = "",
        scene_participant_count: int | None = None,
        max_output_tokens: int | None = None,
    ) -> Translation:
        delegate = await self._ensure_delegate()
        kwargs = {
            "utterance_id": utterance_id,
            "text": text,
            "system_prompt": system_prompt,
            "source_language": source_language,
            "target_language": target_language,
            "context": context,
            "scene_participant_count": scene_participant_count,
        }
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        return await delegate.translate(**kwargs)  # type: ignore[arg-type]

    async def close(self) -> None:
        if self._delegate is not None:
            await self._delegate.close()


@dataclass(slots=True)
class _SyncSecretStoreReadPort:
    secrets: SecretStore

    async def get_secret(self, key: str) -> SecretReadResult:
        return SecretReadResult(
            key=key,
            value=self.secrets.get(key),
            revision=None,
            message=None,
            diagnostics=None,
        )


@dataclass(slots=True)
class _ClaimGuardedManagedReleaseService:
    release_service: object
    claim_guard: ManagedAuthClaimGuard
    claim_source: str

    def __getattr__(self, name: str) -> object:
        return getattr(self.release_service, name)

    async def ensure_key_for_llm_start(self) -> object:
        claim_result = await self.claim_guard.preflight(self.claim_source)
        if claim_result is not None:
            return _managed_release_result_from_claim_result(claim_result)
        ensure_key = getattr(self.release_service, "ensure_key_for_llm_start")
        result = await ensure_key()
        if _managed_release_result_is_ready_with_local_key(result):
            with contextlib.suppress(Exception):
                self.claim_guard.record_success(self.claim_source)
                self.claim_guard.managed_state.persist()
        return result


def _shared_managed_release_service_for_fallback(
    primary: LLMProvider,
    managed_release_service: object | None,
) -> object | None:
    from puripuly_heart.core.openrouter.managed_openrouter_release import (
        ManagedOpenRouterLLMProvider,
    )

    if isinstance(primary, ManagedOpenRouterLLMProvider):
        return _unwrap_claim_guarded_managed_release_service(primary.release_service)
    return _unwrap_claim_guarded_managed_release_service(managed_release_service)


def _unwrap_claim_guarded_managed_release_service(release_service: object | None) -> object | None:
    while isinstance(release_service, _ClaimGuardedManagedReleaseService):
        release_service = release_service.release_service
    return release_service


def _plain_resolved_option_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain_resolved_option_value(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_plain_resolved_option_value(child) for child in value]
    return value


def _resolved_option_mapping(
    values: Mapping[str, object],
    key: str,
) -> dict[str, object]:
    value = values.get(key)
    if not isinstance(value, Mapping):
        return {}
    return {
        str(option_key): _plain_resolved_option_value(option_value)
        for option_key, option_value in value.items()
    }


def _normalize_secret_value(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _require_openrouter_byok_api_key(secrets: SecretStore) -> str:
    value = _normalize_secret_value(secrets.get(OPENROUTER_BYOK_API_KEY_SECRET))
    if value is not None:
        return value
    value = _normalize_secret_value(os.getenv(OPENROUTER_BYOK_API_KEY_ENV))
    if value is not None:
        return value
    raise ValueError(
        f"Missing secret `{OPENROUTER_BYOK_API_KEY_SECRET}` "
        f"(or env var {OPENROUTER_BYOK_API_KEY_ENV})"
    )


def _managed_claim_source_for_resolved_credential(
    credential: ResolvedCredentialRequirement,
) -> str:
    if credential.reference == CREDENTIAL_REF_OPENROUTER_MANAGED_QQ:
        return MANAGED_AUTH_CLAIM_SOURCE_QQ
    return MANAGED_AUTH_CLAIM_SOURCE_DISCORD


def _extras_have_opposite_managed_claim_source(
    extras: LlmFactoryResolvedExtras | None,
    credential: ResolvedCredentialRequirement,
) -> bool:
    if extras is None or extras.managed_identity is None:
        return False
    return (
        local_managed_auth_blocking_source(
            extras.managed_identity.local_managed_claim_sources,
            _managed_claim_source_for_resolved_credential(credential),
        )
        is not None
    )


def _guarded_managed_release_service_for_claim(
    release_service: object,
    *,
    secrets: SecretStore,
    credential: ResolvedCredentialRequirement,
) -> object:
    managed_state = getattr(release_service, "managed_state", None)
    if managed_state is None:
        return release_service
    return _ClaimGuardedManagedReleaseService(
        release_service=release_service,
        claim_guard=ManagedAuthClaimGuard(
            managed_state=managed_state,
            secret_store=_SyncSecretStoreReadPort(secrets),
        ),
        claim_source=_managed_claim_source_for_resolved_credential(credential),
    )


def _managed_release_result_from_claim_result(result: object) -> object:
    from puripuly_heart.core.openrouter.managed_openrouter_release import (
        ManagedOpenRouterReleaseBehavior,
        ManagedOpenRouterReleaseDiagnostics,
        ManagedOpenRouterReleaseResult,
    )

    message = getattr(result, "message", None)
    diagnostics = getattr(result, "diagnostics", None)
    return ManagedOpenRouterReleaseResult(
        behavior=ManagedOpenRouterReleaseBehavior.STOP,
        message_key=getattr(message, "key", None) or "managed_auth.error.claim_conflict",
        message_kwargs=dict(getattr(message, "params", {}) or {}),
        diagnostics=ManagedOpenRouterReleaseDiagnostics(
            operation=getattr(diagnostics, "operation", None),
            code=getattr(diagnostics, "code", None) or "managed_auth_claim_source_blocked",
            error_class="terminal",
        ),
    )


def _managed_release_result_is_ready_with_local_key(result: object) -> bool:
    return getattr(result, "behavior", None) == "ready" and bool(
        getattr(result, "local_key_available", False)
    )


def _openrouter_source_for_resolved_credential(
    credential: ResolvedCredentialRequirement,
) -> OpenRouterCredentialSource:
    if (
        credential.source == CREDENTIAL_SOURCE_MANAGED
        or credential.reference == CREDENTIAL_REF_OPENROUTER_MANAGED
        or credential.reference == CREDENTIAL_REF_OPENROUTER_MANAGED_QQ
    ):
        return OpenRouterCredentialSource.MANAGED
    if (
        credential.source == CREDENTIAL_SOURCE_SECRET_STORE
        and credential.reference == CREDENTIAL_REF_OPENROUTER_BYOK
    ):
        return OpenRouterCredentialSource.BYOK
    if credential.source == CREDENTIAL_SOURCE_NONE:
        return OpenRouterCredentialSource.NONE
    raise ValueError("Unsupported OpenRouter resolved credential reference")


def _openrouter_selection_alias(
    *,
    model: str,
    models: tuple[str, ...],
    selected_source: OpenRouterCredentialSource,
    include_selection_alias: bool,
) -> OpenRouterSelectionAlias | None:
    if not include_selection_alias:
        return None
    alias_value = openrouter_alias_for_fields(
        model=model,
        source=selected_source.value,
        models=models,
    )
    if alias_value is None:
        return None
    return OpenRouterSelectionAlias(alias_value)


def _openrouter_release_config_from_resolved_fields(
    *,
    model: str | OpenRouterLLMModel,
    models: tuple[str, ...] = (),
    credential: ResolvedCredentialRequirement,
    selected_source: OpenRouterCredentialSource,
    include_selection_alias: bool,
) -> OpenRouterReleaseRuntimeConfig:
    managed_credential_kind = (
        "qq" if credential.reference == CREDENTIAL_REF_OPENROUTER_MANAGED_QQ else "standard"
    )
    llm_model = (
        model if isinstance(model, OpenRouterLLMModel) else parse_openrouter_llm_model(model)
    )
    return OpenRouterReleaseRuntimeConfig(
        llm_model=llm_model,
        selected_source=selected_source,
        selection_alias=_openrouter_selection_alias(
            model=llm_model.value,
            models=models,
            selected_source=selected_source,
            include_selection_alias=include_selection_alias,
        ),
        managed_credential_kind=managed_credential_kind,
    )


def _openrouter_credential_config_from_resolved_fields(
    *,
    credential: ResolvedCredentialRequirement,
    selected_source: OpenRouterCredentialSource,
    extras: LlmFactoryResolvedExtras | None,
) -> OpenRouterCredentialRuntimeConfig:
    identity = None if extras is None else extras.managed_identity
    managed_credential_kind = (
        "qq" if credential.reference == CREDENTIAL_REF_OPENROUTER_MANAGED_QQ else "standard"
    )
    return OpenRouterCredentialRuntimeConfig(
        selected_source=selected_source,
        installation_id=None if identity is None else identity.installation_id,
        managed_credential_kind=managed_credential_kind,
        active_managed_credential_ref=(
            None if identity is None else identity.active_managed_credential_ref
        ),
        active_managed_expires_at=(
            None if identity is None else identity.active_managed_expires_at
        ),
        pending_managed_operation_id=(
            None if identity is None else identity.pending_managed_operation_id
        ),
        pending_managed_operation_source=(
            None if identity is None else identity.pending_managed_operation_source
        ),
        pending_delivery_ack_source=(
            None if identity is None else identity.pending_delivery_ack_source
        ),
    )


def _openrouter_routing_mode(value: str | None) -> OpenRouterRoutingMode:
    if value is None:
        return OpenRouterRoutingMode.LATENCY
    return OpenRouterRoutingMode(value)


def _openrouter_provider_routing(value: str | None) -> OpenRouterProviderRouting:
    if value is None:
        return OpenRouterProviderRouting.DEFAULT
    return OpenRouterProviderRouting(value)


def _qwen_api_key_for_resolved_credential(
    credential: ResolvedCredentialRequirement,
    *,
    secrets: SecretStore,
) -> str:
    if credential.reference == CREDENTIAL_REF_QWEN_SINGAPORE:
        region = "singapore"
    elif credential.reference in (CREDENTIAL_REF_QWEN_BEIJING, None):
        region = "beijing"
    else:
        raise ValueError("Unsupported Qwen resolved credential reference")
    key, legacy_keys, env_vars = alibaba_credential_sources(region)
    return require_secret_any(secrets, key=key, legacy_keys=legacy_keys, env_vars=env_vars)


def _qwen_async_base_url(target: ResolvedLLMTarget) -> str:
    native_url = target.service_endpoint
    if native_url is None or not native_url.endswith("/api/v1"):
        raise ValueError("Qwen target requires a resolved native endpoint")
    return native_url[: -len("/api/v1")] + "/compatible-mode/v1"


def _openrouter_provider_from_resolved_config(
    config: ResolvedLLMConfig,
    *,
    secrets: SecretStore,
    managed_release_service: object | None,
    managed_delegate_ready: Callable[[], object] | None,
    runtime_logging: ProviderObservationPort | None,
    extras: LlmFactoryResolvedExtras | None,
    force_managed_wrapper: bool = False,
    include_selection_alias: bool = True,
) -> LLMProvider:
    return _openrouter_provider_from_resolved_target(
        config.primary,
        secrets=secrets,
        managed_release_service=managed_release_service,
        managed_delegate_ready=managed_delegate_ready,
        runtime_logging=runtime_logging,
        extras=extras,
        force_managed_wrapper=force_managed_wrapper,
        include_selection_alias=include_selection_alias,
    )


def _openrouter_provider_from_resolved_target(
    target: ResolvedLLMTarget,
    *,
    secrets: SecretStore,
    managed_release_service: object | None,
    managed_delegate_ready: Callable[[], object] | None,
    runtime_logging: ProviderObservationPort | None,
    extras: LlmFactoryResolvedExtras | None,
    force_managed_wrapper: bool = False,
    include_selection_alias: bool = True,
) -> LLMProvider:
    return _openrouter_provider_from_resolved_fields(
        model=target.model,
        models=target.models,
        credential=target.credential,
        service_endpoint=target.service_endpoint,
        routing_mode_value=target.routing_mode,
        provider_routing_value=target.provider_routing,
        secrets=secrets,
        managed_release_service=managed_release_service,
        managed_delegate_ready=managed_delegate_ready,
        runtime_logging=runtime_logging,
        extras=extras,
        force_managed_wrapper=force_managed_wrapper,
        include_selection_alias=include_selection_alias,
    )


def _openrouter_provider_from_resolved_fields(
    *,
    model: str,
    models: tuple[str, ...] = (),
    credential: ResolvedCredentialRequirement,
    service_endpoint: str | None,
    routing_mode_value: str | None,
    provider_routing_value: str | None,
    secrets: SecretStore,
    managed_release_service: object | None,
    managed_delegate_ready: Callable[[], object] | None,
    runtime_logging: ProviderObservationPort | None,
    extras: LlmFactoryResolvedExtras | None,
    force_managed_wrapper: bool = False,
    include_selection_alias: bool = True,
) -> LLMProvider:
    parse_openrouter_llm_model(model)
    for candidate in models:
        if candidate != model:
            parse_openrouter_llm_model(candidate)
    selected_source = _openrouter_source_for_resolved_credential(credential)
    if selected_source == OpenRouterCredentialSource.NONE:
        raise ValueError("OpenRouter selected source must not be `none` for execution")

    routing_mode = _openrouter_routing_mode(routing_mode_value)
    provider_routing = _openrouter_provider_routing(provider_routing_value)
    credential_config = _openrouter_credential_config_from_resolved_fields(
        credential=credential,
        selected_source=selected_source,
        extras=extras,
    )

    if selected_source == OpenRouterCredentialSource.MANAGED:
        if managed_release_service is None:
            raise ValueError(MANAGED_OPENROUTER_RELEASE_SERVICE_REQUIRED_ERROR)
        if _extras_have_opposite_managed_claim_source(extras, credential):
            raise ValueError("OpenRouter managed local claim conflict")
        unwrapped_release_service = _unwrap_claim_guarded_managed_release_service(
            managed_release_service
        )
        alias_managed_release_service = managed_release_service_for_openrouter_config(
            unwrapped_release_service,
            openrouter_config=_openrouter_release_config_from_resolved_fields(
                model=model,
                models=models,
                credential=credential,
                selected_source=selected_source,
                include_selection_alias=include_selection_alias,
            ),
        )
        guarded_managed_release_service = _guarded_managed_release_service_for_claim(
            alias_managed_release_service,
            secrets=secrets,
            credential=credential,
        )
        observed = extras.openrouter_credentials if extras is not None else None
        if (
            observed is not None
            and observed.config == credential_config
            and observed.secrets is secrets
        ):
            managed_api_key = observed.resolution.api_key
            user_identifier = observed.user_identifier
        else:
            managed_api_key = resolve_openrouter_credentials(
                credential_config, secrets=secrets
            ).api_key
            user_identifier = (
                load_managed_openrouter_user_identifier(credential_config, secrets=secrets)
                if managed_api_key is not None and not force_managed_wrapper
                else None
            )
        if force_managed_wrapper or managed_api_key is None:
            from puripuly_heart.core.openrouter.managed_openrouter_release import (
                ManagedOpenRouterLLMProvider,
            )

            return ManagedOpenRouterLLMProvider(
                release_service=guarded_managed_release_service,
                delegate_factory=lambda api_key: OpenRouterLLMProvider(
                    api_key=api_key,
                    user_identifier=load_managed_openrouter_user_identifier(
                        credential_config,
                        secrets=secrets,
                    ),
                    model=model,
                    models=models,
                    routing_mode=routing_mode,
                    provider_routing=provider_routing,
                    runtime_logging=runtime_logging,
                ),
                on_delegate_ready=managed_delegate_ready,
            )
        return OpenRouterLLMProvider(
            api_key=managed_api_key,
            user_identifier=user_identifier,
            model=model,
            models=models,
            routing_mode=routing_mode,
            provider_routing=provider_routing,
            runtime_logging=runtime_logging,
        )

    api_key = _require_openrouter_byok_api_key(secrets)
    return OpenRouterLLMProvider(
        api_key=api_key,
        model=model,
        models=models,
        routing_mode=routing_mode,
        provider_routing=provider_routing,
        runtime_logging=runtime_logging,
    )


def _provider_from_resolved_target(
    target: ResolvedLLMTarget,
    *,
    secrets: SecretStore,
    managed_release_service: object | None,
    managed_delegate_ready: Callable[[], object] | None,
    runtime_logging: ProviderObservationPort | None,
    extras: LlmFactoryResolvedExtras | None,
    managed_gemma_runtime: ManagedGemmaRuntimeOwner | None,
    managed_gemma_release: Callable[[], Awaitable[None]] | None,
    qwen_low_latency_mode: bool,
    force_managed_wrapper: bool = False,
    include_selection_alias: bool = True,
    chatgpt_session: ChatGptAccessTokenPort | None = None,
) -> LLMProvider:
    if target.provider == PROVIDER_INDEX_TRANSLATE:
        return IndexTranslateProvider(model=target.model, runtime_logging=runtime_logging)

    if target.provider == PROVIDER_CHATGPT:
        if target.credential.reference != CREDENTIAL_REF_CHATGPT_OAUTH:
            raise ValueError("ChatGPT plan requires its OAuth credential")
        if chatgpt_session is None:
            raise RuntimeError("ChatGPT session is unavailable")
        if not (secrets.get(CHATGPT_REFRESH_TOKEN_SECRET) or "").strip():
            raise ValueError(f"Missing secret `{CHATGPT_REFRESH_TOKEN_SECRET}`")
        return ChatGptPlanLLMProvider(
            session=chatgpt_session,
            model=target.model,
            runtime_logging=runtime_logging,
        )

    if target.provider == PROVIDER_MANAGED_GEMMA:
        if managed_gemma_runtime is None:
            raise RuntimeError("managed Gemma runtime is unavailable")
        backend = target.provider_options.get("backend")
        if backend not in {"cpu", "gpu"}:
            raise ValueError("managed Gemma backend must be cpu or gpu")
        return ManagedGemmaLLMProvider(
            runtime=managed_gemma_runtime,
            backend=backend,
            spec=resolve_gemma_spec(
                {
                    MANAGED_GEMMA_MODEL: GEMMA_MODEL_ID,
                    MANAGED_GEMMA_26B_MODEL: GEMMA_26B_MODEL_ID,
                }[target.model]
            ),
            gpu_device=extras.gpu_device_id if extras else "auto",
            release_runtime=managed_gemma_release,
            runtime_logging=runtime_logging,
        )

    if target.provider == PROVIDER_OPENROUTER:
        return _openrouter_provider_from_resolved_target(
            target,
            secrets=secrets,
            managed_release_service=managed_release_service,
            managed_delegate_ready=managed_delegate_ready,
            runtime_logging=runtime_logging,
            extras=extras,
            force_managed_wrapper=force_managed_wrapper,
            include_selection_alias=include_selection_alias,
        )

    if target.provider == PROVIDER_QWEN:
        api_key = _qwen_api_key_for_resolved_credential(target.credential, secrets=secrets)
        _ = qwen_low_latency_mode
        return AsyncQwenLLMProvider(
            api_key=api_key,
            base_url=_qwen_async_base_url(target),
            model=target.model,
            runtime_logging=runtime_logging,
        )

    if target.provider == PROVIDER_DEEPSEEK:
        api_key = require_secret(
            secrets,
            key="deepseek_api_key",
            env_var="DEEPSEEK_API_KEY",
        )
        return DeepSeekLLMProvider(
            api_key=api_key,
            model=target.model,
            runtime_logging=runtime_logging,
        )

    if target.provider == PROVIDER_OPENAI:
        if target.model != OPENAI_MODEL_GPT_6_LUNA:
            raise ValueError("OpenAI supports only GPT-6 luna")
        if (
            target.credential.source != CREDENTIAL_SOURCE_SECRET_STORE
            or target.credential.reference != CREDENTIAL_REF_OPENAI_BYOK
        ):
            raise ValueError("OpenAI requires its official BYOK credential")
        api_key = require_secret(
            secrets,
            key="openai_api_key",
            env_var="OPENAI_API_KEY",
        )
        return OpenAILLMProvider(
            api_key=api_key,
            model=target.model,
            runtime_logging=runtime_logging,
        )

    if target.provider == PROVIDER_LOCAL_LLM:
        api_key = (secrets.get("local_llm_api_key") or "").strip()
        return LocalOpenAICompatibleLLMProvider(
            base_url=target.base_url or "http://127.0.0.1:11434/v1",
            model=target.model,
            extra_body=_resolved_option_mapping(target.provider_options, "extra_body"),
            api_key=api_key,
        )

    raise ValueError(f"Unsupported LLM provider: {target.provider}")


def _base_llm_provider_from_resolved_config(
    config: ResolvedLLMConfig,
    *,
    secrets: SecretStore,
    managed_release_service: object | None,
    managed_delegate_ready: Callable[[], object] | None,
    runtime_logging: ProviderObservationPort | None,
    extras: LlmFactoryResolvedExtras | None,
    managed_gemma_runtime: ManagedGemmaRuntimeOwner | None,
    managed_gemma_release: Callable[[], Awaitable[None]] | None,
    qwen_low_latency_mode: bool,
    chatgpt_session: ChatGptAccessTokenPort | None = None,
) -> LLMProvider:
    return _provider_from_resolved_target(
        config.primary,
        secrets=secrets,
        managed_release_service=managed_release_service,
        managed_delegate_ready=managed_delegate_ready,
        runtime_logging=runtime_logging,
        extras=extras,
        managed_gemma_runtime=managed_gemma_runtime,
        managed_gemma_release=managed_gemma_release,
        qwen_low_latency_mode=qwen_low_latency_mode,
        chatgpt_session=chatgpt_session,
    )


def _fallback_attempt_log_summary(
    target: ResolvedLLMTarget,
    *,
    start_after_ms: int,
) -> str:
    fields = [f"provider={target.provider}"]
    if len(target.models) == 1:
        fields.append(f"model={target.models[0]}")
    else:
        fields.append(f"models=[{','.join(target.models)}]")
    if target.routing_mode:
        fields.append(f"mode={target.routing_mode}")
    if target.provider_routing:
        fields.append(f"route={target.provider_routing}")
    fields.append(f"delay={start_after_ms}ms")
    return ", ".join(fields)


def _route_attempt_log_summary(
    target: ResolvedLLMTarget,
    attempt: ResolvedLLMAttemptPlan,
) -> str:
    fields = [f"provider={target.provider}"]
    if len(target.models) == 1:
        fields.append(f"model={target.models[0]}")
    else:
        fields.append(f"models=[{','.join(target.models)}]")
    if target.routing_mode:
        fields.append(f"mode={target.routing_mode}")
    if target.provider_routing:
        fields.append(f"route={target.provider_routing}")
    if attempt.start_after_attempt_index is not None:
        fields.append(
            f"after_attempt={attempt.start_after_attempt_index}+{attempt.start_after_attempt_ms}ms"
        )
    else:
        fields.append(f"delay={attempt.start_after_ms}ms")
    if attempt.promote_route is not None:
        fields.append(f"promote={attempt.promote_route}")
    return ", ".join(fields)


def _runtime_route_plan_from_resolved_config(
    config: ResolvedLLMConfig,
    *,
    primary_provider: LLMProvider,
    secrets: SecretStore,
    managed_release_service: object | None,
    managed_delegate_ready: Callable[[], object] | None,
    runtime_logging: ProviderObservationPort | None,
    extras: LlmFactoryResolvedExtras | None,
    managed_gemma_runtime: ManagedGemmaRuntimeOwner | None,
    managed_gemma_release: Callable[[], Awaitable[None]] | None,
    qwen_low_latency_mode: bool,
    chatgpt_session: ChatGptAccessTokenPort | None,
) -> LLMProviderRoutePlan:
    if config.route_plan is None:
        raise ValueError("route plan is required")
    fallback_release = _shared_managed_release_service_for_fallback(
        primary_provider,
        managed_release_service,
    )
    states: list[LLMProviderRouteState] = []
    for state_index, state in enumerate(config.route_plan.states):
        attempts: list[LLMProviderAttempt] = []
        for attempt_index, attempt_plan in enumerate(state.attempts):
            target = attempt_plan.target
            if state_index == 0 and attempt_index == 0:
                provider = primary_provider
            else:
                force_managed_wrapper = (
                    target.provider == PROVIDER_OPENROUTER
                    and target.credential.source == CREDENTIAL_SOURCE_MANAGED
                )
                provider = _LazyFactoryLLMProvider(
                    factory=lambda target=target, force_managed_wrapper=force_managed_wrapper: (
                        _provider_from_resolved_target(
                            target,
                            secrets=secrets,
                            managed_release_service=fallback_release,
                            managed_delegate_ready=managed_delegate_ready,
                            runtime_logging=runtime_logging,
                            extras=extras,
                            managed_gemma_runtime=managed_gemma_runtime,
                            managed_gemma_release=managed_gemma_release,
                            qwen_low_latency_mode=qwen_low_latency_mode,
                            force_managed_wrapper=force_managed_wrapper,
                            include_selection_alias=False,
                            chatgpt_session=chatgpt_session,
                        )
                    )
                )
            attempts.append(
                LLMProviderAttempt(
                    provider=provider,
                    start_after_ms=attempt_plan.start_after_ms,
                    start_on_primary_error=attempt_plan.start_on_primary_error,
                    log_summary=_route_attempt_log_summary(target, attempt_plan),
                    provider_name=target.provider,
                    model=target.model,
                    credential_source=target.credential.source,
                    start_after_attempt_index=attempt_plan.start_after_attempt_index,
                    start_after_attempt_ms=attempt_plan.start_after_attempt_ms,
                    start_on_retryable_errors_from=attempt_plan.start_on_retryable_errors_from,
                    promote_route=attempt_plan.promote_route,
                    primary_retry=attempt_plan.primary_retry,
                )
            )
        states.append(LLMProviderRouteState(name=state.name, attempts=tuple(attempts)))
    return LLMProviderRoutePlan(
        states=tuple(states),
        cooldown_ms=config.route_plan.cooldown_ms,
        probe_window_ms=config.route_plan.probe_window_ms,
        verify_first=config.route_plan.verify_first,
        prefer_window_ms=config.route_plan.prefer_window_ms,
        failures_to_switch=config.route_plan.failures_to_switch,
    )


def create_llm_provider_from_resolved_config(
    config: ResolvedLLMConfig,
    *,
    secrets: SecretStore,
    managed_release_service: object | None = None,
    managed_delegate_ready: Callable[[], object] | None = None,
    runtime_logging: ProviderObservationPort | None = None,
    extras: LlmFactoryResolvedExtras | None = None,
    managed_gemma_runtime: ManagedGemmaRuntimeOwner | None = None,
    managed_gemma_release: Callable[[], Awaitable[None]] | None = None,
    qwen_low_latency_mode: bool = True,
    chatgpt_session: ChatGptAccessTokenPort | None = None,
) -> LLMProvider:
    base = _base_llm_provider_from_resolved_config(
        config,
        secrets=secrets,
        managed_release_service=managed_release_service,
        managed_delegate_ready=managed_delegate_ready,
        runtime_logging=runtime_logging,
        extras=extras,
        managed_gemma_runtime=managed_gemma_runtime,
        managed_gemma_release=managed_gemma_release,
        qwen_low_latency_mode=qwen_low_latency_mode,
        chatgpt_session=chatgpt_session,
    )
    if extras is not None and extras.openrouter_credentials is not None:
        extras = replace(extras, openrouter_credentials=None)
    if config.route_plan is not None:
        runtime_route_plan = _runtime_route_plan_from_resolved_config(
            config,
            primary_provider=base,
            secrets=secrets,
            managed_release_service=managed_release_service,
            managed_delegate_ready=managed_delegate_ready,
            runtime_logging=runtime_logging,
            extras=extras,
            managed_gemma_runtime=managed_gemma_runtime,
            managed_gemma_release=managed_gemma_release,
            qwen_low_latency_mode=qwen_low_latency_mode,
            chatgpt_session=chatgpt_session,
        )
        base = FallbackRacingLLMProvider(
            primary=base,
            route_plan=runtime_route_plan,
            loser_grace_ms=config.loser_grace_ms,
            runtime_logging=runtime_logging,
        )
    elif len(config.attempts) > 1:
        fallback_managed_release_service = _shared_managed_release_service_for_fallback(
            base,
            managed_release_service,
        )
        attempt_providers: list[LLMProviderAttempt] = [
            LLMProviderAttempt(
                provider=base,
                start_after_ms=config.attempts[0].start_after_ms,
                provider_name=config.primary.provider,
                model=config.primary.model,
                credential_source=config.primary.credential.source,
            )
        ]
        for index, attempt_plan in enumerate(config.attempts[1:], start=1):
            force_managed_wrapper = (
                attempt_plan.target.provider == PROVIDER_OPENROUTER
                and attempt_plan.target.credential.source == CREDENTIAL_SOURCE_MANAGED
            )
            if index == 1 and config.fallback is not None:
                force_managed_wrapper = config.fallback.force_managed_wrapper
            if (
                attempt_plan.target.provider == PROVIDER_CHATGPT
                and config.primary.provider == PROVIDER_CHATGPT
            ):
                attempt_providers.append(
                    LLMProviderAttempt(
                        provider=base,
                        provider_name=attempt_plan.target.provider,
                        model=attempt_plan.target.model,
                        credential_source=attempt_plan.target.credential.source,
                        start_after_ms=attempt_plan.start_after_ms,
                        start_on_primary_error=attempt_plan.start_on_primary_error,
                        log_summary=_fallback_attempt_log_summary(
                            attempt_plan.target,
                            start_after_ms=attempt_plan.start_after_ms,
                        ),
                    )
                )
                continue
            attempt_providers.append(
                LLMProviderAttempt(
                    provider=_LazyFactoryLLMProvider(
                        factory=lambda attempt_plan=attempt_plan, force_managed_wrapper=force_managed_wrapper: (
                            _provider_from_resolved_target(
                                attempt_plan.target,
                                secrets=secrets,
                                managed_release_service=fallback_managed_release_service,
                                managed_delegate_ready=managed_delegate_ready,
                                runtime_logging=runtime_logging,
                                extras=extras,
                                managed_gemma_runtime=managed_gemma_runtime,
                                managed_gemma_release=managed_gemma_release,
                                qwen_low_latency_mode=qwen_low_latency_mode,
                                force_managed_wrapper=force_managed_wrapper,
                                include_selection_alias=False,
                                chatgpt_session=chatgpt_session,
                            )
                        )
                    ),
                    provider_name=attempt_plan.target.provider,
                    model=attempt_plan.target.model,
                    credential_source=attempt_plan.target.credential.source,
                    start_after_ms=attempt_plan.start_after_ms,
                    start_on_primary_error=attempt_plan.start_on_primary_error,
                    log_summary=_fallback_attempt_log_summary(
                        attempt_plan.target,
                        start_after_ms=attempt_plan.start_after_ms,
                    ),
                )
            )
        base = FallbackRacingLLMProvider(
            primary=base,
            fallback=attempt_providers[1].provider,
            attempts=tuple(attempt_providers),
            fallback_timeout_ms=config.attempts[1].start_after_ms,
            loser_grace_ms=config.loser_grace_ms,
            runtime_logging=runtime_logging,
            request_admission=base if isinstance(base, ChatGptPlanLLMProvider) else None,
        )
    if config.primary.provider == PROVIDER_MANAGED_GEMMA:
        return base
    return SemaphoreLLMProvider(
        inner=base,
        semaphore=asyncio.Semaphore(config.concurrency_limit),
        provider_name=config.primary.provider,
        model=config.primary.model,
    )


def create_llm_provider(
    runtime_input: RuntimeResolutionInput,
    *,
    secrets: SecretStore,
    extras: LlmFactoryResolvedExtras | None = None,
    managed_release_service: object | None = None,
    managed_delegate_ready: Callable[[], object] | None = None,
    runtime_logging: ProviderObservationPort | None = None,
    managed_gemma_runtime: ManagedGemmaRuntimeOwner | None = None,
    managed_gemma_release: Callable[[], Awaitable[None]] | None = None,
    chatgpt_session: ChatGptAccessTokenPort | None = None,
) -> LLMProvider:
    return create_llm_provider_from_resolved_config(
        resolve_llm_config(runtime_input),
        secrets=secrets,
        extras=extras,
        managed_release_service=managed_release_service,
        managed_delegate_ready=managed_delegate_ready,
        runtime_logging=runtime_logging,
        managed_gemma_runtime=managed_gemma_runtime,
        managed_gemma_release=managed_gemma_release,
        qwen_low_latency_mode=FIXED_TRANSLATION_POLICY.fast_translation_enabled,
        chatgpt_session=chatgpt_session,
    )
