from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from puripuly_heart.app.services.managed.managed_auth_claims import (
    local_managed_auth_blocking_source,
)
from puripuly_heart.app.wiring.wiring_llm_factory import runtime_resolution_input_from_vnext
from puripuly_heart.app.wiring.wiring_secrets_factory import read_secret_snapshot
from puripuly_heart.config.provider_values import OpenRouterCredentialSource as Source
from puripuly_heart.config.runtime_resolution import (
    CREDENTIAL_REF_OPENROUTER_BYOK,
    CREDENTIAL_REF_OPENROUTER_MANAGED,
    CREDENTIAL_REF_OPENROUTER_MANAGED_QQ,
    PROVIDER_OPENROUTER,
    resolve_llm_config,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, ProviderVerificationEntry
from puripuly_heart.core.llm.fallback_racing import FallbackRacingLLMProvider
from puripuly_heart.core.llm.provider import SemaphoreLLMProvider
from puripuly_heart.core.managed_credential import delivery_expired
from puripuly_heart.core.openrouter.openrouter_credentials import (
    OPENROUTER_MANAGED_API_KEY_SECRET,
    OPENROUTER_MANAGED_QQ_API_KEY_SECRET,
    OpenRouterCredentialRuntimeConfig,
    load_managed_openrouter_user_identifier,
    resolve_openrouter_credentials,
)
from puripuly_heart.core.openrouter_routing import OpenRouterProviderRouting
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.runtime.provider_handle import ProviderRuntimeHandle
from puripuly_heart.core.translation_backend import LlmTranslationBackend
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.decision import (
    CatalogSlot,
    CommandPlan,
    DecisionContext,
    DecisionUnavailable,
    VoiceDecisionOutcome,
)
from puripuly_heart.core.voice_input.decision_owner import Classifier, DecisionOwner, DecisionRoute
from puripuly_heart.providers.decision import KT_MODEL, DeciderDecisions, StructuredPlanClassifier
from puripuly_heart.providers.llm.openrouter import OpenRouterLLMProvider


@dataclass(frozen=True, slots=True, repr=False)
class _Reader:
    get: Callable[[str], str | None]


def _kt_provider(wrapper: SemaphoreLLMProvider) -> OpenRouterLLMProvider | None:
    provider = wrapper.inner
    if isinstance(provider, FallbackRacingLLMProvider):
        provider = provider.primary
    if (
        isinstance(provider, OpenRouterLLMProvider)
        and provider.model == KT_MODEL
        and provider.models == (KT_MODEL,)
        and provider.provider_routing == OpenRouterProviderRouting.GEMMA4_31B_KOREA
        and provider.base_url == "https://openrouter.ai/api/v1"
        and provider.client is None
    ):
        return provider
    return None


@dataclass(frozen=True, slots=True, repr=False)
class _ActiveKT:
    runtime: ProviderRuntimeHandle
    backend: LlmTranslationBackend
    wrapper: SemaphoreLLMProvider
    generation: int
    classifier: StructuredPlanClassifier

    async def classify(
        self,
        transcript: str,
        context: DecisionContext,
        checkpoint: Callable[[], float],
        resources: AsyncExitStack,
    ) -> CommandPlan:
        backend, generation = resources.enter_context(self.runtime.retain_current_provider())
        if (
            backend is not self.backend
            or generation != self.generation
            or not self.classifier.is_current()
        ):
            raise DecisionUnavailable("active_backend_changed")
        if self.wrapper.semaphore.locked():
            raise DecisionUnavailable("active_backend_busy")
        await resources.enter_async_context(self.wrapper.semaphore)
        return await self.classifier.classify(transcript, context, checkpoint, resources)


def _verified(entry: ProviderVerificationEntry, provider: str, value: str | None) -> bool:
    return bool(
        value
        and entry.status == "verified"
        and entry.provider == provider
        and entry.secret_key == provider + "_api_key"
        and entry.secret_fingerprint
        == "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()
    )


def _gemini(settings: AppSettingsVNext, reader: _Reader) -> StructuredPlanClassifier | None:
    key = (
        reader.get("gemini_api_key")
        or reader.get("gemini_transcribe_api_key")
        or os.getenv("GEMINI_API_KEY")
    )
    if key and _verified(settings.state.provider_verification.gemini, "gemini", key):
        return StructuredPlanClassifier(key)
    return None


def _managed(
    settings: AppSettingsVNext, reader: _Reader, reference: str | None
) -> DeciderDecisions | None:
    state = settings.state.managed_connection
    if delivery_expired(state.active_managed_expires_at):
        return None
    if reference is None:
        standard = bool(reader.get(OPENROUTER_MANAGED_API_KEY_SECRET))
        qq = bool(reader.get(OPENROUTER_MANAGED_QQ_API_KEY_SECRET))
        if standard == qq:
            return None
    else:
        qq = reference == CREDENTIAL_REF_OPENROUTER_MANAGED_QQ
    source = "qq" if qq else "discord"
    if local_managed_auth_blocking_source(state.local_managed_claim_sources, source):
        return None
    config = OpenRouterCredentialRuntimeConfig(
        selected_source=Source.MANAGED,
        installation_id=state.installation_id,
        managed_credential_kind="qq" if qq else "standard",
        active_managed_credential_ref=state.active_managed_credential_ref,
        active_managed_expires_at=state.active_managed_expires_at,
        pending_managed_operation_id=state.pending_managed_operation_id,
        pending_managed_operation_source=state.pending_managed_operation_source,
        pending_delivery_ack_source=state.pending_delivery_ack_source,
    )
    if config.pending_for(source):
        return None
    try:
        key = resolve_openrouter_credentials(config, secrets=reader).api_key
    except ValueError:
        return None
    if key:
        return DeciderDecisions(
            key, load_managed_openrouter_user_identifier(config, secrets=reader)
        )
    return None


def _openrouter(settings: AppSettingsVNext, reader: _Reader) -> DeciderDecisions | None:
    target = resolve_llm_config(runtime_resolution_input_from_vnext(settings)).primary
    explicit = target.provider == PROVIDER_OPENROUTER
    reference = target.credential.reference if explicit else None
    byok = None
    if (
        not explicit or reference == CREDENTIAL_REF_OPENROUTER_BYOK
    ) and settings.state.provider_verification.openrouter.status == "verified":
        key = resolve_openrouter_credentials(
            OpenRouterCredentialRuntimeConfig(Source.BYOK, None), secrets=reader
        ).api_key
        if key and _verified(settings.state.provider_verification.openrouter, "openrouter", key):
            byok = DeciderDecisions(key)
    if explicit and reference == CREDENTIAL_REF_OPENROUTER_BYOK:
        return byok
    if explicit and reference not in (
        CREDENTIAL_REF_OPENROUTER_MANAGED,
        CREDENTIAL_REF_OPENROUTER_MANAGED_QQ,
    ):
        return None
    managed = _managed(settings, reader, reference)
    if managed and byok:
        raise DecisionUnavailable("ambiguous_openrouter_account")
    return managed or byok


def compose_decisions(
    *,
    settings: Callable[[], AppSettingsVNext | None],
    config_path: Path,
    active_runtime: Callable[[AppSettingsVNext], ProviderRuntimeHandle | None],
    observe: Callable[[VoiceDecisionOutcome], None],
    native_authority: Callable[[VoiceInputIdentity | None], None] | None = None,
) -> DecisionOwner:
    def current_settings() -> AppSettingsVNext:
        current = settings()
        if current is None:
            raise DecisionUnavailable("settings_not_loaded")
        return current

    def context():
        return DecisionContext(
            tuple(
                CatalogSlot(s.slot, s.alias, s.revision)
                for s in current_settings().intent.presets.slots
            )
        )

    async def prepare[C: Classifier](
        resolve: Callable[[AppSettingsVNext, _Reader], C | None],
    ) -> C | None:
        current = current_settings()

        def read():
            try:
                return resolve(
                    current,
                    _Reader(read_secret_snapshot(current.intent.secrets, config_path=config_path)),
                )
            except DecisionUnavailable:
                raise
            except Exception:
                raise DecisionUnavailable("check_credential_storage") from None

        result = await run_owned_thread_call(read)
        if settings() is not current:
            raise DecisionUnavailable("settings_changed")
        return result

    async def gemini():
        if current_settings().state.provider_verification.gemini.status != "verified":
            return None
        return await prepare(_gemini)

    async def active_kt(current: AppSettingsVNext, pinned: DeciderDecisions | None):
        if settings() is not current:
            raise DecisionUnavailable("settings_changed")
        if pinned is None:
            return None
        translation = current.intent.translation
        if translation.model != "gemma4_26b_31b" or translation.connection != "openrouter_korea":
            return None
        runtime = active_runtime(current)
        if runtime is None:
            return None
        backend, generation = runtime.current_provider_generation()
        if not isinstance(backend, LlmTranslationBackend):
            return None
        wrapper = backend.provider
        if not isinstance(wrapper, SemaphoreLLMProvider):
            return None
        provider = _kt_provider(wrapper)
        if provider is None:
            return None
        credentials = await prepare(_openrouter)
        if credentials != pinned or pinned.api_key != provider.api_key:
            return None

        def is_current():
            return (
                settings() is current
                and active_runtime(current) is runtime
                and runtime.is_current_provider_generation(provider=backend, generation=generation)
                and backend.provider is wrapper
                and _kt_provider(wrapper) is provider
                and provider.api_key == pinned.api_key
            )

        if not is_current():
            return None
        return _ActiveKT(
            runtime,
            backend,
            wrapper,
            generation,
            StructuredPlanClassifier(pinned.api_key, active_kt=True, is_current=is_current),
        )

    def routes():
        current = current_settings()
        pinned = None

        async def decider():
            nonlocal pinned
            if settings() is not current:
                raise DecisionUnavailable("settings_changed")
            pinned = await prepare(_openrouter)
            return pinned

        return (
            DecisionRoute("gemini", gemini, 1.9),
            DecisionRoute("openrouter_decider", decider, 3.25),
            DecisionRoute("active_kt_gemma", lambda: active_kt(current, pinned)),
        )

    return DecisionOwner(context, routes, observe=observe, native_authority=native_authority)
