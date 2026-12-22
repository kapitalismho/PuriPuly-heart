from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from puripuly_heart.app.ports.provider_verifier import ProviderVerifierPort
from puripuly_heart.app.ports.runtime_apply import RuntimeApplyRequest
from puripuly_heart.app.ports.secret_store import SecretStorePort
from puripuly_heart.app.ports.settings_view import OpenRouterPkceTarget
from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.services.provider.provider_runtime_apply import (
    ProviderRuntimeApplyAdapter,
    ProviderRuntimeOwner,
    _runtime_apply_result_as_degraded_transaction,
)
from puripuly_heart.app.services.provider.provider_settings import ProviderSettingsOwner
from puripuly_heart.app.services.secret_settings_transaction import (
    SecretSetRequest,
    SecretSettingsTransaction,
)
from puripuly_heart.app.services.settings.settings_application import (
    materialize_provider_apply_intent,
)
from puripuly_heart.app.services.settings.settings_transaction_result import (
    SettingsTransactionResultOwner,
)
from puripuly_heart.config.llm_profiles import profile_for_alias
from puripuly_heart.config.prompts import normalize_system_prompt_override
from puripuly_heart.config.provider_values import (
    OpenRouterCredentialSource,
)
from puripuly_heart.core.diagnostics import emit_failure, safe_exception_fields
from puripuly_heart.core.error_messages import (
    openrouter_auth_failure_report,
)
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.messages import (
    RUNTIME_APPLY_STATUS_APPLIED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
    ErrorDiagnostics,
    TransactionResult,
)
from puripuly_heart.core.openrouter.authentication import (
    OpenRouterAuthenticationError,
    OpenRouterAuthStage,
)
from puripuly_heart.core.openrouter.openrouter_credentials import OPENROUTER_BYOK_API_KEY_SECRET
from puripuly_heart.core.openrouter.openrouter_pkce import OpenRouterPKCEExchangeResult
from puripuly_heart.core.runtime.oauth import OAuthRuntime


@dataclass(slots=True)
class OpenRouterPkceFlowOwner:
    client_factory: Callable[[], object]
    runtime_factory: Callable[[], OAuthRuntime] = OAuthRuntime
    _runtime: OAuthRuntime | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _active_client: object | None = field(
        init=False,
        default=None,
        repr=False,
    )

    @property
    def runtime(self) -> OAuthRuntime | None:
        return self._runtime

    @runtime.setter
    def runtime(self, runtime: OAuthRuntime | None) -> None:
        self._runtime = runtime

    @property
    def active_client(self) -> object | None:
        return self._active_client

    @active_client.setter
    def active_client(self, client: object | None) -> None:
        self._active_client = client

    def get_runtime(self) -> OAuthRuntime:
        if self._runtime is None:
            self._runtime = self.runtime_factory()
        return self._runtime

    async def run_flow(
        self,
        *,
        open_browser: bool = True,
        authorization_url_sink: Callable[[str], None] | None = None,
    ) -> OpenRouterPKCEExchangeResult:
        client = self.client_factory()
        client.open_browser = open_browser
        client.authorization_url_sink = authorization_url_sink
        self._active_client = client
        try:
            return await self.get_runtime().run_openrouter_pkce_flow(client)
        finally:
            if self._active_client is client:
                self._active_client = None

    def reopen_authorization_url(self) -> bool:
        runtime = self._runtime
        if runtime is not None and runtime.reopen_openrouter_pkce_authorization_url():
            return True
        client = self._active_client
        if client is None:
            return False
        reopen = getattr(client, "reopen_authorization_url", None)
        return bool(reopen()) if callable(reopen) else False

    async def close(self) -> None:
        runtime = self._runtime
        try:
            if runtime is not None:
                await runtime.close()
        finally:
            self._active_client = None


@dataclass(slots=True)
class OpenRouterPkceApplicationOwner:
    flow: OpenRouterPkceFlowOwner
    verifier: ProviderVerifierPort
    settings: SettingsOwner
    provider_settings: ProviderSettingsOwner
    provider_runtime: ProviderRuntimeOwner
    secret_store_factory: Callable[[object], SecretStorePort]
    failure_message_sink: Callable[[str], None]
    failure_diagnostics_sink: Callable[[str], None]
    failure_route: Callable[[str], None]
    results: SettingsTransactionResultOwner

    async def connect(
        self,
        *,
        target: OpenRouterPkceTarget | None,
        launch_source: str,
        open_browser: bool = True,
        authorization_url_sink: Callable[[str], None] | None = None,
    ) -> bool:
        current = self.settings.canonical
        if current is None:
            return False
        if target is not None:
            profile = profile_for_alias(target.selection_alias.value)
            if profile.openrouter_source != OpenRouterCredentialSource.BYOK.value:
                raise ValueError("PKCE connection requires a BYOK OpenRouter alias")
            if profile.openrouter_model is None:
                raise ValueError("PKCE connection requires a BYOK OpenRouter model")

        try:
            if authorization_url_sink is None and open_browser:
                result = await self.flow.run_flow()
            else:
                result = await self.flow.run_flow(
                    open_browser=open_browser,
                    authorization_url_sink=authorization_url_sink,
                )
        except Exception as exc:
            self._fail(launch_source, exc, stage="flow")
            return False

        try:
            verified = await self.verifier.verify_api_key("openrouter", result.api_key)
        except Exception as exc:
            self._fail(launch_source, exc, stage="key_verification")
            return False
        if not verified:
            self._fail(
                launch_source,
                OpenRouterAuthenticationError.from_status(401, stage="key_verification"),
                stage="key_verification",
            )
            return False

        current = self.settings.canonical
        if current is None:
            return False
        updated = current
        if target is not None:
            updated = materialize_provider_apply_intent(
                current,
                target.provider_intent,
                materialize_translation=self.settings.materialize_translation,
            )
            next_prompts = updated.intent.prompts
            if target.system_prompt is not None:
                next_prompts = replace(
                    next_prompts,
                    system_prompt_override=normalize_system_prompt_override(target.system_prompt),
                )
            translation = updated.intent.translation
            updated = replace(
                updated,
                intent=replace(
                    updated.intent,
                    translation=replace(
                        translation,
                        openrouter_selection_alias=profile.alias,
                        openrouter_selected_source="byok",
                        openrouter_model=(
                            translation.openrouter_model
                            if translation.connection == "openrouter_korea"
                            else profile.openrouter_model
                        ),
                    ),
                    prompts=next_prompts,
                ),
            )
        translation = updated.intent.translation
        in_use = (
            translation.connection in {"openrouter", "openrouter_korea"}
            and translation.openrouter_selected_source == "byok"
        )
        plan = self.provider_runtime.build_plan(
            updated,
            force_rebuild_llm=in_use,
        )
        settings_repository = self.settings.create_canonical_patch_repository(
            base_settings=current,
            committed_settings=updated,
            surface="openrouter_pkce",
            provider_verification_binding=self.provider_settings.verification_binding(
                "openrouter",
                result.api_key,
                flow="openrouter_pkce",
                context_values={"launch_source": launch_source},
            ),
        )
        transaction = SecretSettingsTransaction(
            secret_store=self.secret_store_factory(current),
            settings_repository=settings_repository,
        )
        runtime_apply = ProviderRuntimeApplyAdapter(
            owner=self.provider_runtime,
            settings_provider=self.settings.require_committed,
            plan=plan,
            surface="openrouter_pkce",
            operation="openrouter_pkce_runtime_apply",
        )
        scope = LifecycleScope("openrouter-pkce-commit")

        async def commit_and_apply() -> bool:
            commit_result = await transaction.set_provider_secret(
                SecretSetRequest(
                    secret_key=OPENROUTER_BYOK_API_KEY_SECRET,
                    secret_value=result.api_key,
                    settings_values={},
                    expected_settings_revision=None,
                    reason="openrouter_pkce",
                    correlation_id=None,
                )
            )
            if commit_result.status != TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED:
                self.results.set(commit_result)
                self._fail(
                    launch_source,
                    OpenRouterAuthenticationError(stage="settings_commit", reason="setup"),
                    stage="settings_commit",
                )
                return False
            if not in_use:
                self.results.set(commit_result)
                return True

            runtime_result = await runtime_apply.apply_runtime(
                RuntimeApplyRequest(
                    settings_values=self.settings.snapshot_values(
                        self.settings.require_committed()
                    ),
                    reason="openrouter_pkce",
                    correlation_id=None,
                )
            )
            if runtime_result.status == RUNTIME_APPLY_STATUS_APPLIED:
                result_value = TransactionResult(
                    status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
                    message=runtime_result.message,
                    diagnostics=runtime_result.diagnostics,
                )
            else:
                result_value = _runtime_apply_result_as_degraded_transaction(runtime_result)
            self.results.set(result_value)
            return True

        operation = start_lifecycle_task(
            scope,
            commit_and_apply(),
            name="transaction",
        )
        cancelled = False
        try:
            try:
                succeeded = await asyncio.shield(operation)
            except asyncio.CancelledError:
                cancelled = True
                succeeded = await operation
        finally:
            await scope.close()
        if cancelled:
            raise asyncio.CancelledError
        return succeeded

    def _fail(
        self, launch_source: str, exception: Exception, *, stage: OpenRouterAuthStage
    ) -> None:
        report = openrouter_auth_failure_report(exception, stage=stage)
        emit_failure(logging.getLogger(__name__), report.diagnostics, stage=stage)
        for callback, argument in (
            (self.failure_message_sink, report.message.key),
            (self.failure_route, launch_source),
        ):
            try:
                callback(argument)
            except Exception as exc:
                emit_failure(
                    logging.getLogger(__name__),
                    ErrorDiagnostics(
                        component="application_notification",
                        operation="auth_notification",
                        code="application_state_notification_failed",
                        category="lifecycle",
                        visibility="basic",
                        content_policy="metadata_only",
                        status_code=None,
                        retry_after_ms=None,
                        fields={"phase": "auth_notification", **safe_exception_fields(exc)},
                        cause_id=report.diagnostics.diagnostic_id,
                    ),
                    severity="warning",
                    disposition="degraded",
                    stage="auth_notification",
                )


__all__ = [
    "OpenRouterPkceApplicationOwner",
    "OpenRouterPkceFlowOwner",
]
