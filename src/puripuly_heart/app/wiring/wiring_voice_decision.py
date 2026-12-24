from __future__ import annotations

import hashlib
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cache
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
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.managed_credential import credential_binding_secret, delivery_expired
from puripuly_heart.core.openrouter.openrouter_credentials import (
    OPENROUTER_MANAGED_API_KEY_SECRET,
    OPENROUTER_MANAGED_QQ_API_KEY_SECRET,
    OpenRouterCredentialRuntimeConfig,
    load_managed_openrouter_user_identifier,
    resolve_openrouter_credentials,
)
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.decision import (
    CatalogSlot,
    DecisionContext,
    DecisionUnavailable,
    VoiceDecisionOutcome,
)
from puripuly_heart.core.voice_input.decision_owner import (
    Classifier,
    DecisionOwner,
    DecisionRoute,
)
from puripuly_heart.providers.decision import DeciderDecisions, GeminiDecisions

_DECIDER_LIMIT_BEFORE_GEMINI = 2.2


@dataclass(frozen=True, slots=True, repr=False)
class _Reader:
    get: Callable[[str], str | None]


@dataclass(frozen=True, slots=True, repr=False)
class _Connection:
    source: str
    api_key: str
    user: str | None = None
    receipt: str | None = None


def _fingerprint(key: str) -> str:
    return "sha256:" + hashlib.sha256(key.encode()).hexdigest()


def _managed(
    settings: AppSettingsVNext, reader: _Reader, reference: str | None
) -> _Connection | None:
    state = settings.state.managed_connection
    if delivery_expired(state.active_managed_expires_at):
        return None
    reader = _Reader(cache(reader.get))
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
        return _Connection(
            source,
            key,
            load_managed_openrouter_user_identifier(config, secrets=reader),
            reader.get(credential_binding_secret(source)),
        )
    return None


def _openrouter(settings: AppSettingsVNext, reader: _Reader) -> _Connection | None:
    target = resolve_llm_config(runtime_resolution_input_from_vnext(settings)).primary
    explicit = target.provider == PROVIDER_OPENROUTER
    reference = target.credential.reference if explicit else None
    byok = None
    entry = settings.state.provider_verification.openrouter
    if (
        (not explicit or reference == CREDENTIAL_REF_OPENROUTER_BYOK)
        and entry.status == "verified"
        and entry.provider == "openrouter"
        and entry.secret_key == "openrouter_api_key"
    ):
        key = resolve_openrouter_credentials(
            OpenRouterCredentialRuntimeConfig(Source.BYOK, None), secrets=reader
        ).api_key
        if key and entry.secret_fingerprint == _fingerprint(key):
            byok = _Connection("byok", key)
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


def _gemini_verified(settings: AppSettingsVNext) -> bool:
    entry = settings.state.provider_verification.gemini
    return entry.status == "verified" and entry.secret_key == "gemini_api_key"


def _gemini(settings: AppSettingsVNext, reader: _Reader) -> _Connection | None:
    if not _gemini_verified(settings):
        return None
    key = reader.get("gemini_api_key") or os.getenv("GEMINI_API_KEY")
    if key and settings.state.provider_verification.gemini.secret_fingerprint == _fingerprint(key):
        return _Connection("gemini", key)
    return None


def compose_decisions(
    *,
    settings: Callable[[], AppSettingsVNext | None],
    config_path: Path,
    observe: Callable[[VoiceDecisionOutcome], None],
    native_authority: Callable[[VoiceInputIdentity | None, str], None] | None = None,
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

    def route(
        name: str,
        current: AppSettingsVNext,
        find: Callable[[AppSettingsVNext, _Reader], _Connection | None],
        adapter: Callable[[_Connection, Callable[[], Awaitable[None]]], Classifier],
        step_limit: float | None = None,
    ) -> DecisionRoute:
        def read():
            try:
                reader = read_secret_snapshot(current.intent.secrets, config_path=config_path)
                return find(current, _Reader(reader))
            except DecisionUnavailable:
                raise
            except Exception:
                raise DecisionUnavailable("check_credential_storage") from None

        async def connection():
            if settings() is not current:
                raise DecisionUnavailable("settings_changed")
            result = await run_owned_thread_call(read)
            if settings() is not current:
                raise DecisionUnavailable("settings_changed")
            return result

        async def prepare():
            pinned = await connection()
            if pinned is None:
                return None

            async def ensure_current():
                if await connection() != pinned:
                    raise DecisionUnavailable("credential_changed")

            return adapter(pinned, ensure_current)

        return DecisionRoute(name, prepare, step_limit)

    def routes():
        current = current_settings()
        gemini = _gemini_verified(current)
        decider = route(
            "openrouter_decider",
            current,
            _openrouter,
            lambda pinned, ensure: DeciderDecisions(pinned.api_key, pinned.user, ensure),
            _DECIDER_LIMIT_BEFORE_GEMINI if gemini else None,
        )
        if not gemini:
            return (decider,)
        return (
            decider,
            route(
                "gemini_decision",
                current,
                _gemini,
                lambda pinned, ensure: GeminiDecisions(pinned.api_key, ensure),
            ),
        )

    return DecisionOwner(context, routes, observe=observe, native_authority=native_authority)
