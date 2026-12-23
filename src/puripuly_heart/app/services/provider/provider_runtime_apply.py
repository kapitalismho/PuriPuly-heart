"""Application-owned provider and settings runtime orchestration."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field

from puripuly_heart.app.ports.client_messages import Message, UnavailableReason
from puripuly_heart.app.ports.runtime_apply import RuntimeApplyRequest
from puripuly_heart.app.ports.settings_runtime_effects import SettingsRuntimeState
from puripuly_heart.core.diagnostics import safe_exception_fields
from puripuly_heart.core.http_extensions import LoadedHttpExtension
from puripuly_heart.core.messages import (
    CONTENT_POLICY_METADATA_ONLY,
    DIAGNOSTIC_CATEGORY_LIFECYCLE,
    DIAGNOSTIC_CATEGORY_TRANSACTION,
    DIAGNOSTIC_VISIBILITY_BASIC,
    RUNTIME_APPLY_STATUS_APPLIED,
    RUNTIME_APPLY_STATUS_FAILED,
    SEVERITY_WARNING,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
    ErrorDiagnostics,
    RuntimeApplyResult,
    TransactionResult,
    UserMessageRef,
)
from puripuly_heart.core.runtime.logging import (
    LIVE_AUDIENCE_BASIC,
    LIVE_AUDIENCE_RECORD_ATTRIBUTE,
)
from puripuly_heart.core.runtime.provider_rebuild import ProviderRuntimeRebuildService

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProviderRuntimeApplyPlan:
    should_rebuild_llm: bool
    should_refresh_peer: bool
    should_refresh_self_stt: bool
    coordinated_gpu_restart: bool = False
    preset: bool = False
    http_extension: LoadedHttpExtension | None = None


@dataclass(frozen=True, slots=True)
class ProviderRuntimeState:
    runtime_available: bool
    llm_available: bool
    self_stt_available: bool
    peer_stt_available: bool
    self_stt_desired: bool
    peer_stt_desired: bool
    self_failure_diagnostics: ErrorDiagnostics | None = None
    peer_failure_diagnostics: ErrorDiagnostics | None = None


ProviderRuntimeStateProvider = Callable[[object], ProviderRuntimeState]
ProviderRuntimeCommonEffect = Callable[[object], None]
ProviderRuntimeAsyncEffect = Callable[[], Awaitable[None]]
ProviderRuntimeSettingsEffect = Callable[[object], Awaitable[None]]
PresetTranslationEffect = Callable[[object, LoadedHttpExtension | None], Awaitable[None]]
ProviderRuntimeGpuEffect = Callable[
    [object, ProviderRuntimeApplyPlan],
    Awaitable[None],
]
ProviderRuntimeSignatureSink = Callable[[object], None]
ProviderRuntimeRetrySink = Callable[[], None]
ProviderRuntimeSettingsProvider = Callable[[], object | None]
ProviderRuntimeSignatureCacheProvider = Callable[
    [],
    tuple[object | None, object | None, object | None],
]
ProviderRuntimeSignatureBuilder = Callable[[object], object]
ProviderRuntimePeerSignatureBuilder = Callable[[object, object | None], object]
ProviderRuntimeGpuRestartDecision = Callable[[object, object], bool]
ProviderRuntimeSelfConvergenceProvider = Callable[[object], bool | None]
ProviderRuntimePeerConvergenceProvider = Callable[[object], bool | None]
LlmProviderReplace = Callable[[object | None], Awaitable[object | None]]
LlmProviderFactory = Callable[[object], object | Awaitable[object | None] | None]
LlmProviderRebuildContextProvider = Callable[[], "LlmProviderRebuildContext | None"]
LlmProviderAvailabilitySink = Callable[[bool], None]
LlmProviderMessageSink = Callable[[str], None]


def _unknown_self_runtime_convergence(_settings: object) -> bool | None:
    return None


def _unknown_peer_runtime_convergence(_settings: object) -> bool | None:
    return None


class ProviderRuntimeConvergenceError(RuntimeError):
    code = "stt_runtime_apply_not_converged"

    def __init__(
        self,
        message: str,
        *,
        failure_diagnostics: ErrorDiagnostics | None = None,
        code: str = "stt_runtime_apply_not_converged",
        causes: tuple[ErrorDiagnostics, ...] = (),
    ) -> None:
        self.code = code
        self.failure_diagnostics = failure_diagnostics
        self.causes = causes
        super().__init__(message)


class PresetHttpExtensionChanged(ProviderRuntimeConvergenceError):
    code = "preset_http_extension_changed"
    reason = UnavailableReason(
        Message("availability.preset_extension_changed"),
        "Translation: the saved HTTP extension changed; restore it or replace this preset.",
    )

    def __init__(self) -> None:
        super().__init__(self.reason.text, code=self.code)


class _ProviderRuntimeApplyFailures(RuntimeError):
    def __init__(self, primary: Exception, secondary: Exception) -> None:
        self.primary = primary
        self.secondary = secondary
        super().__init__("Independent provider runtime applications failed")


@dataclass(frozen=True, slots=True)
class LlmProviderRebuildContext:
    settings: object
    replace_provider: LlmProviderReplace
    requires_secret: bool
    resource_label: str = "LLM provider"
    selection: tuple[str, str, str] | None = None
    previous_selection: tuple[str, str, str] | None = None


@dataclass(slots=True)
class LlmProviderRebuildOwner:
    context_provider: LlmProviderRebuildContextProvider
    provider_factory: LlmProviderFactory
    availability_sink: LlmProviderAvailabilitySink
    usage_refresh: ProviderRuntimeAsyncEffect
    failure_sink: LlmProviderMessageSink
    success_sink: LlmProviderMessageSink
    signature_sink: ProviderRuntimeSignatureSink
    retry_sink: ProviderRuntimeRetrySink
    runtime: ProviderRuntimeRebuildService = dataclass_field(
        default_factory=ProviderRuntimeRebuildService,
    )

    async def rebuild(self, *, propagate_failure: bool = False) -> bool:
        return await self.rebuild_with_context(
            self.context_provider(), propagate_failure=propagate_failure
        )

    async def rebuild_with_context(
        self,
        context: LlmProviderRebuildContext | None,
        *,
        propagate_failure: bool = False,
        refresh_usage: bool = True,
        provider_factory: LlmProviderFactory | None = None,
    ) -> bool:
        if context is None:
            return False
        factory = provider_factory or self.provider_factory
        try:
            outcome = await self.runtime.rebuild_llm_provider(
                replace_provider=context.replace_provider,
                create_provider=lambda: factory(context.settings),
            )
        except BaseException:
            self.retry_sink()
            raise
        provider = outcome.provider
        if provider is None:
            self.retry_sink()
        else:
            self.signature_sink(context.settings)
        self.availability_sink(provider is None and context.requires_secret)
        if provider is not None and (
            context.selection is None or context.selection != context.previous_selection
        ):
            provider_id, model_id, connection_id = context.selection or (
                "unknown",
                "unknown",
                "unknown",
            )
            previous_provider, previous_model, previous_connection = context.previous_selection or (
                "none",
                "none",
                "none",
            )
            self.success_sink(
                "[Translation] provider_transition channel=self,peer "
                f"previous_provider={previous_provider} provider={provider_id} "
                f"previous_model={previous_model} model={model_id} "
                f"previous_connection={previous_connection} connection={connection_id} "
                "outcome=applied"
            )
        try:
            if refresh_usage:
                await self.usage_refresh()
        except Exception:
            if propagate_failure and outcome.error is not None:
                raise outcome.error
            raise
        if propagate_failure and outcome.error is not None:
            raise outcome.error
        if provider is None:
            self.failure_sink(f"{context.resource_label} not available")
            return False
        return True


@dataclass(slots=True)
class ProviderRuntimeOwner:
    state_provider: ProviderRuntimeStateProvider
    common_effect: ProviderRuntimeCommonEffect
    rebuild_llm: ProviderRuntimeSettingsEffect
    recover_gpu: ProviderRuntimeGpuEffect
    refresh_peer: ProviderRuntimeSettingsEffect
    refresh_self_stt: ProviderRuntimeSettingsEffect
    signature_sink: ProviderRuntimeSignatureSink
    current_settings_provider: ProviderRuntimeSettingsProvider
    signature_cache_provider: ProviderRuntimeSignatureCacheProvider
    self_signature_builder: ProviderRuntimeSignatureBuilder
    peer_signature_builder: ProviderRuntimePeerSignatureBuilder
    llm_signature_builder: ProviderRuntimeSignatureBuilder
    gpu_restart_decision: ProviderRuntimeGpuRestartDecision
    self_runtime_convergence: ProviderRuntimeSelfConvergenceProvider = (
        _unknown_self_runtime_convergence
    )
    peer_runtime_convergence: ProviderRuntimePeerConvergenceProvider = (
        _unknown_peer_runtime_convergence
    )
    retry_missing_llm: Callable[[object], bool] = lambda _settings: True
    preset_translation_converged: Callable[[object], bool] = lambda _settings: False
    retire_preset_translation: ProviderRuntimeSettingsEffect | None = None
    apply_preset_translation: PresetTranslationEffect | None = None
    preset_selection_current: Callable[[object], bool] = lambda _settings: True
    preset_gpu_restart_required: Callable[[object], bool] = lambda _settings: False
    preset_extension_current: Callable[[LoadedHttpExtension], bool] = lambda _extension: False

    def require_preset_extension_current(self, extension: LoadedHttpExtension | None) -> None:
        if extension is not None and not self.preset_extension_current(extension):
            raise PresetHttpExtensionChanged

    def build_plan(
        self,
        next_settings: object,
        *,
        force_rebuild_llm: bool,
        canonical_settings: object | None = None,
    ) -> ProviderRuntimeApplyPlan:
        current_settings = self.current_settings_provider()
        self_signature, peer_signature, llm_signature = self.signature_cache_provider()
        if current_settings is not None:
            if self_signature is None:
                self_signature = self.self_signature_builder(current_settings)
            if peer_signature is None:
                peer_signature = self.peer_signature_builder(current_settings, None)
            if llm_signature is None or (
                llm_signature == () and not self.retry_missing_llm(next_settings)
            ):
                llm_signature = self.llm_signature_builder(current_settings)
        next_self_signature = self.self_signature_builder(next_settings)
        next_peer_signature = self.peer_signature_builder(
            next_settings,
            canonical_settings,
        )
        next_llm_signature = self.llm_signature_builder(next_settings)
        return ProviderRuntimeApplyPlan(
            should_rebuild_llm=(
                force_rebuild_llm or llm_signature is None or next_llm_signature != llm_signature
            ),
            should_refresh_peer=(
                self.state_provider(next_settings).peer_stt_desired
                and (
                    peer_signature is None
                    or next_peer_signature != peer_signature
                    or self.peer_runtime_convergence(next_settings) is False
                )
            ),
            should_refresh_self_stt=(
                self_signature is None
                or next_self_signature != self_signature
                or self.self_runtime_convergence(next_settings) is False
            ),
            coordinated_gpu_restart=(
                current_settings is not None
                and self.gpu_restart_decision(current_settings, next_settings)
            ),
        )

    def build_preset_plan(
        self, settings: object, *, http_extension: LoadedHttpExtension | None = None
    ) -> ProviderRuntimeApplyPlan:
        refresh_self = (
            self.state_provider(settings).self_stt_desired
            and self.self_runtime_convergence(settings) is not True
        )
        refresh_peer = self.peer_runtime_convergence(settings) is False
        return ProviderRuntimeApplyPlan(
            should_rebuild_llm=False,
            should_refresh_peer=refresh_peer,
            should_refresh_self_stt=refresh_self,
            coordinated_gpu_restart=self.preset_gpu_restart_required(settings),
            preset=True,
            http_extension=http_extension,
        )

    def preset_runtime_converged(self, settings: object) -> bool:
        return (
            (
                not self.state_provider(settings).self_stt_desired
                or self.self_runtime_convergence(settings) is True
            )
            and not self.preset_gpu_restart_required(settings)
            and self.peer_runtime_convergence(settings) is not False
            and self.preset_translation_converged(settings)
        )

    async def apply(
        self,
        settings: object,
        plan: ProviderRuntimeApplyPlan,
    ) -> object:
        if not plan.preset:
            self.common_effect(settings)
        llm_error: Exception | None = None
        self._require_current_preset(settings, plan)
        try:
            if plan.preset and self.apply_preset_translation is not None:
                await self.apply_preset_translation(settings, plan.http_extension)
            elif plan.should_rebuild_llm:
                await self.rebuild_llm(settings)
        except Exception as exc:
            llm_error = exc
        try:
            self._require_current_preset(settings, plan)
            if plan.coordinated_gpu_restart:
                await self.recover_gpu(settings, plan)
            else:
                if plan.should_refresh_peer:
                    await self.refresh_peer(settings)
                self._require_current_preset(settings, plan)
                if plan.should_refresh_self_stt and (
                    not plan.preset or self.state_provider(settings).self_stt_desired
                ):
                    await self.refresh_self_stt(settings)
            self._require_current_preset(settings, plan)
            self._require_stt_runtime_convergence(settings, preset=plan.preset)
            self.signature_sink(settings)
        except Exception as exc:
            if llm_error is not None:
                raise _ProviderRuntimeApplyFailures(llm_error, exc) from llm_error
            raise
        if llm_error is not None:
            raise llm_error
        return settings

    def _require_current_preset(self, settings: object, plan: ProviderRuntimeApplyPlan) -> None:
        if plan.preset and not self.preset_selection_current(settings):
            raise asyncio.CancelledError

    def _require_stt_runtime_convergence(self, settings: object, *, preset: bool = False) -> None:
        state = self.state_provider(settings)
        if (not preset or state.self_stt_desired) and self.self_runtime_convergence(
            settings
        ) is False:
            raise ProviderRuntimeConvergenceError(
                "Self STT runtime did not converge to requested settings",
                failure_diagnostics=state.self_failure_diagnostics,
            )
        if self.peer_runtime_convergence(settings) is False:
            raise ProviderRuntimeConvergenceError(
                "Peer STT runtime did not converge to requested settings",
                failure_diagnostics=state.peer_failure_diagnostics,
            )

    def unavailable_result(
        self,
        settings: object,
        plan: ProviderRuntimeApplyPlan,
        *,
        operation: str,
        surface: str,
    ) -> RuntimeApplyResult | None:
        if plan.preset:
            return None
        state = self.state_provider(settings)
        if not state.runtime_available:
            return None
        if plan.should_rebuild_llm and not state.llm_available:
            return _runtime_apply_failed_result(
                operation=operation,
                code="provider_runtime_apply_unavailable",
                surface=surface,
            )
        if plan.should_refresh_self_stt and state.self_stt_desired and not state.self_stt_available:
            return _runtime_apply_failed_result(
                operation=operation,
                code="stt_runtime_apply_unavailable",
                surface=surface,
            )
        if plan.should_refresh_peer and state.peer_stt_desired and not state.peer_stt_available:
            return _runtime_apply_failed_result(
                operation=operation,
                code="peer_stt_runtime_apply_unavailable",
                surface=surface,
            )
        return None


SettingsRuntimeApplyEffect = Callable[[object, bool], Awaitable[None]]
SettingsRuntimeStateProvider = Callable[[object], SettingsRuntimeState]


def _settings_mutation_diagnostics(
    *,
    component: str,
    operation: str,
    code: str,
    category=DIAGNOSTIC_CATEGORY_TRANSACTION,
    surface: str = "translation_provider",
    exception: BaseException | None = None,
) -> ErrorDiagnostics:
    if isinstance(exception, _ProviderRuntimeApplyFailures):
        exception = exception.primary
    current = exception
    for _ in range(4):
        if current is None:
            break
        diagnostics = getattr(current, "failure_diagnostics", None)
        if not isinstance(diagnostics, ErrorDiagnostics):
            diagnostics = getattr(current, "diagnostics", None)
        if isinstance(diagnostics, ErrorDiagnostics):
            return replace(diagnostics, fields={**diagnostics.fields, "surface": surface})
        current = current.__cause__
    return ErrorDiagnostics(
        component=component,
        operation=operation,
        code=code,
        category=category,
        visibility=DIAGNOSTIC_VISIBILITY_BASIC,
        content_policy=CONTENT_POLICY_METADATA_ONLY,
        status_code=None,
        retry_after_ms=None,
        causes=(exception.causes if isinstance(exception, ProviderRuntimeConvergenceError) else ()),
        fields={
            "surface": surface,
            "phase": (
                "settings_save"
                if code == "settings_save_failed"
                else (
                    operation
                    if operation
                    in {
                        "rollback",
                        "commit_notification",
                        "failure_notification",
                        "compensate_local_asr",
                        "resync_committed_runtime",
                        "restore_memory",
                    }
                    else "runtime_apply"
                )
            ),
            **(safe_exception_fields(exception) if exception is not None else {}),
        },
    )


def _exception_code(exc: BaseException, fallback: str) -> str:
    from puripuly_heart.app.services.capture.self_capture_application import (
        SelfCaptureRuntimeApplyError,
    )

    if isinstance(exc, ProviderRuntimeConvergenceError):
        return exc.code
    if isinstance(exc, SelfCaptureRuntimeApplyError):
        return SelfCaptureRuntimeApplyError.code
    return fallback


def _settings_mutation_secondary_diagnostics(
    *,
    primary: ErrorDiagnostics,
    component: str,
    operation: str,
    code: str,
    category=DIAGNOSTIC_CATEGORY_TRANSACTION,
    surface: str = "translation_provider",
    exception: BaseException | None = None,
) -> tuple[ErrorDiagnostics, ...]:
    if not isinstance(exception, _ProviderRuntimeApplyFailures):
        return ()
    return (
        replace(
            _settings_mutation_diagnostics(
                component=component,
                operation=operation,
                code=_exception_code(exception.secondary, code),
                category=category,
                surface=surface,
                exception=exception.secondary,
            ),
            cause_id=primary.diagnostic_id,
        ),
    )


def _runtime_apply_failed_result(
    *,
    operation: str,
    code: str,
    surface: str,
    exception: BaseException | None = None,
) -> RuntimeApplyResult:
    return RuntimeApplyResult(
        status=RUNTIME_APPLY_STATUS_FAILED,
        message=UserMessageRef(
            key="settings.mutation.runtime_apply_failed",
            params={"phase": "runtime_apply"},
            severity=SEVERITY_WARNING,
        ),
        diagnostics=_settings_mutation_diagnostics(
            component="settings_application",
            operation=operation,
            code=code,
            category=DIAGNOSTIC_CATEGORY_LIFECYCLE,
            surface=surface,
            exception=exception,
        ),
    )


def _runtime_apply_result_as_degraded_transaction(
    runtime_result: RuntimeApplyResult,
) -> TransactionResult:
    return TransactionResult(
        status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
        message=runtime_result.message,
        diagnostics=runtime_result.diagnostics,
        secondary_diagnostics=runtime_result.secondary_diagnostics,
        secondary_omitted_count=runtime_result.secondary_omitted_count,
    )


def _provider_runtime_apply_unavailable_result(
    *,
    owner: ProviderRuntimeOwner,
    settings: object,
    plan: ProviderRuntimeApplyPlan,
    operation: str,
    surface: str,
) -> RuntimeApplyResult | None:
    return owner.unavailable_result(
        settings,
        plan,
        operation=operation,
        surface=surface,
    )


def _stt_language_audio_runtime_unavailable_result(
    *,
    state: SettingsRuntimeState,
    settings: object,
) -> RuntimeApplyResult | None:
    _ = settings
    if not state.runtime_available:
        return None
    if state.self_stt_desired and not state.self_stt_available:
        return _runtime_apply_failed_result(
            operation="apply_stt_language_audio_runtime",
            code="stt_language_audio_runtime_unavailable",
            surface="stt_language_audio",
        )
    if state.peer_stt_desired and not state.peer_stt_available:
        return _runtime_apply_failed_result(
            operation="apply_stt_language_audio_runtime",
            code="peer_stt_language_audio_runtime_unavailable",
            surface="stt_language_audio",
        )
    if state.qwen_llm_desired and not state.llm_available:
        return _runtime_apply_failed_result(
            operation="apply_stt_language_audio_runtime",
            code="llm_stt_language_audio_runtime_unavailable",
            surface="stt_language_audio",
        )
    return None


def _stt_language_audio_runtime_degraded_transaction_result(
    *, code: str | None = None, exception: BaseException | None = None
) -> TransactionResult:
    return _runtime_apply_result_as_degraded_transaction(
        _runtime_apply_failed_result(
            operation="apply_stt_language_audio_runtime",
            code=code or "stt_language_audio_runtime_apply_exception",
            surface="stt_language_audio",
            exception=exception,
        )
    )


def _translation_provider_save_failed_transaction_result(
    *, operation: str, exception: BaseException | None = None
) -> TransactionResult:
    return TransactionResult(
        status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
        message=UserMessageRef(
            key="settings.mutation.runtime_apply_failed",
            params={"phase": "settings_save"},
            severity=SEVERITY_WARNING,
        ),
        diagnostics=_settings_mutation_diagnostics(
            component="settings_application",
            operation=operation,
            code="settings_save_failed",
            category=DIAGNOSTIC_CATEGORY_TRANSACTION,
            surface="translation_provider",
            exception=exception,
        ),
    )


def _stt_language_audio_save_failed_transaction_result(
    *, operation: str, exception: BaseException | None = None
) -> TransactionResult:
    return TransactionResult(
        status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
        message=UserMessageRef(
            key="settings.mutation.runtime_apply_failed",
            params={"phase": "settings_save"},
            severity=SEVERITY_WARNING,
        ),
        diagnostics=_settings_mutation_diagnostics(
            component="settings_application",
            operation=operation,
            code="settings_save_failed",
            category=DIAGNOSTIC_CATEGORY_TRANSACTION,
            surface="stt_language_audio",
            exception=exception,
        ),
    )


def _overlay_osc_output_runtime_degraded_transaction_result(
    *, code: str | None = None, exception: BaseException | None = None
) -> TransactionResult:
    return _runtime_apply_result_as_degraded_transaction(
        _runtime_apply_failed_result(
            operation="apply_overlay_osc_output_runtime",
            code=code or "overlay_osc_output_runtime_apply_exception",
            surface="overlay_osc_output",
            exception=exception,
        )
    )


def _overlay_osc_output_save_failed_transaction_result(
    *, operation: str, exception: BaseException | None = None
) -> TransactionResult:
    return TransactionResult(
        status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
        message=UserMessageRef(
            key="settings.mutation.runtime_apply_failed",
            params={"phase": "settings_save"},
            severity=SEVERITY_WARNING,
        ),
        diagnostics=_settings_mutation_diagnostics(
            component="settings_application",
            operation=operation,
            code="settings_save_failed",
            category=DIAGNOSTIC_CATEGORY_TRANSACTION,
            surface="overlay_osc_output",
            exception=exception,
        ),
    )


def _ui_prompt_clipboard_state_runtime_degraded_transaction_result(
    *, code: str | None = None, exception: BaseException | None = None
) -> TransactionResult:
    return _runtime_apply_result_as_degraded_transaction(
        _runtime_apply_failed_result(
            operation="apply_ui_prompt_clipboard_state_runtime",
            code=code or "ui_prompt_clipboard_state_runtime_apply_exception",
            surface="ui_prompt_clipboard_state",
            exception=exception,
        )
    )


def _ui_prompt_clipboard_state_save_failed_transaction_result(
    *, operation: str, exception: BaseException | None = None
) -> TransactionResult:
    return TransactionResult(
        status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
        message=UserMessageRef(
            key="settings.mutation.runtime_apply_failed",
            params={"phase": "settings_save"},
            severity=SEVERITY_WARNING,
        ),
        diagnostics=_settings_mutation_diagnostics(
            component="settings_application",
            operation=operation,
            code="settings_save_failed",
            category=DIAGNOSTIC_CATEGORY_TRANSACTION,
            surface="ui_prompt_clipboard_state",
            exception=exception,
        ),
    )


@dataclass(slots=True)
class ProviderRuntimeApplyAdapter:
    owner: ProviderRuntimeOwner
    settings_provider: ProviderRuntimeSettingsProvider
    plan: ProviderRuntimeApplyPlan
    surface: str = "translation_provider"
    operation: str = "apply_provider_runtime"

    async def apply_runtime(self, request: RuntimeApplyRequest) -> RuntimeApplyResult:
        _ = request
        try:
            current = self.settings_provider()
            if current is None:
                raise RuntimeError("provider runtime has no admitted settings")
            settings = await self.owner.apply(current, self.plan)
        except Exception as exc:
            primary = exc.primary if isinstance(exc, _ProviderRuntimeApplyFailures) else exc
            diagnostics = _settings_mutation_diagnostics(
                component="provider_application",
                operation=self.operation,
                code=_exception_code(primary, "provider_runtime_apply_exception"),
                category=DIAGNOSTIC_CATEGORY_LIFECYCLE,
                surface=self.surface,
                exception=primary,
            )
            secondary = _settings_mutation_secondary_diagnostics(
                primary=diagnostics,
                component="provider_application",
                operation=self.operation,
                code="provider_runtime_apply_exception",
                category=DIAGNOSTIC_CATEGORY_LIFECYCLE,
                surface=self.surface,
                exception=exc,
            )
            return RuntimeApplyResult(
                status=RUNTIME_APPLY_STATUS_FAILED,
                message=UserMessageRef(
                    key="settings.mutation.runtime_apply_failed",
                    params={"phase": "runtime_apply"},
                    severity=SEVERITY_WARNING,
                ),
                diagnostics=diagnostics,
                secondary_diagnostics=secondary,
            )
        unavailable_result = _provider_runtime_apply_unavailable_result(
            owner=self.owner,
            settings=settings,
            plan=self.plan,
            operation=self.operation,
            surface=self.surface,
        )
        if unavailable_result is not None:
            return unavailable_result
        logger.log(
            logging.INFO,
            "[Settings] provider_apply_completed operation=%s refresh_self=%s refresh_peer=%s",
            self.operation,
            self.plan.should_refresh_self_stt,
            self.plan.should_refresh_peer,
            extra={LIVE_AUDIENCE_RECORD_ATTRIBUTE: LIVE_AUDIENCE_BASIC},
        )
        return RuntimeApplyResult(
            status=RUNTIME_APPLY_STATUS_APPLIED,
            message=None,
            diagnostics=None,
        )


@dataclass(slots=True)
class SttLanguageAudioRuntimeApplyAdapter:
    apply_settings: SettingsRuntimeApplyEffect
    state_provider: SettingsRuntimeStateProvider
    settings: object
    reload_settings_view: bool = True

    async def apply_runtime(self, request: RuntimeApplyRequest) -> RuntimeApplyResult:
        _ = request
        try:
            await self.apply_settings(
                self.settings,
                self.reload_settings_view,
            )
        except Exception as exc:
            return RuntimeApplyResult(
                status=RUNTIME_APPLY_STATUS_FAILED,
                message=UserMessageRef(
                    key="settings.mutation.runtime_apply_failed",
                    params={"phase": "runtime_apply"},
                    severity=SEVERITY_WARNING,
                ),
                diagnostics=_settings_mutation_diagnostics(
                    component="settings_application",
                    operation="apply_stt_language_audio_runtime",
                    code=_exception_code(
                        exc,
                        "stt_language_audio_runtime_apply_exception",
                    ),
                    category=DIAGNOSTIC_CATEGORY_LIFECYCLE,
                    surface="stt_language_audio",
                    exception=exc,
                ),
            )
        unavailable_result = _stt_language_audio_runtime_unavailable_result(
            state=self.state_provider(self.settings),
            settings=self.settings,
        )
        if unavailable_result is not None:
            return unavailable_result
        return RuntimeApplyResult(
            status=RUNTIME_APPLY_STATUS_APPLIED,
            message=None,
            diagnostics=None,
        )


@dataclass(slots=True)
class OverlayOscOutputRuntimeApplyAdapter:
    apply_settings: SettingsRuntimeApplyEffect
    settings: object

    async def apply_runtime(self, request: RuntimeApplyRequest) -> RuntimeApplyResult:
        _ = request
        try:
            await self.apply_settings(
                self.settings,
                True,
            )
        except Exception as exc:
            return _runtime_apply_failed_result(
                operation="apply_overlay_osc_output_runtime",
                code=_exception_code(exc, "overlay_osc_output_runtime_apply_exception"),
                surface="overlay_osc_output",
                exception=exc,
            )
        return RuntimeApplyResult(
            status=RUNTIME_APPLY_STATUS_APPLIED,
            message=None,
            diagnostics=None,
        )


@dataclass(slots=True)
class UiPromptClipboardStateRuntimeApplyAdapter:
    apply_settings: SettingsRuntimeApplyEffect
    settings: object

    async def apply_runtime(self, request: RuntimeApplyRequest) -> RuntimeApplyResult:
        _ = request
        try:
            await self.apply_settings(
                self.settings,
                True,
            )
        except Exception as exc:
            return _runtime_apply_failed_result(
                operation="apply_ui_prompt_clipboard_state_runtime",
                code=_exception_code(
                    exc,
                    "ui_prompt_clipboard_state_runtime_apply_exception",
                ),
                surface="ui_prompt_clipboard_state",
                exception=exc,
            )
        return RuntimeApplyResult(
            status=RUNTIME_APPLY_STATUS_APPLIED,
            message=None,
            diagnostics=None,
        )


@dataclass(slots=True)
class NoopRuntimeApply:
    async def apply_runtime(self, request: RuntimeApplyRequest) -> RuntimeApplyResult:
        _ = request
        return RuntimeApplyResult(
            status=RUNTIME_APPLY_STATUS_APPLIED,
            message=None,
            diagnostics=None,
        )


__all__ = [
    "LlmProviderRebuildContext",
    "LlmProviderRebuildOwner",
    "NoopRuntimeApply",
    "OverlayOscOutputRuntimeApplyAdapter",
    "ProviderRuntimeApplyAdapter",
    "ProviderRuntimeApplyPlan",
    "ProviderRuntimeConvergenceError",
    "ProviderRuntimeOwner",
    "ProviderRuntimePeerConvergenceProvider",
    "ProviderRuntimeSelfConvergenceProvider",
    "ProviderRuntimeState",
    "SettingsRuntimeState",
    "SttLanguageAudioRuntimeApplyAdapter",
    "UiPromptClipboardStateRuntimeApplyAdapter",
]
