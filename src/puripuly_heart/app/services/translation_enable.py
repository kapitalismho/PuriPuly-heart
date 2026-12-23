from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from puripuly_heart.config.voice_routing import DirectVoiceCredentialStatus
from puripuly_heart.core.messages import TransactionResult


@dataclass(frozen=True, slots=True)
class TranslationEnableState:
    runtime_available: bool
    translation_enabled: bool
    llm_available: bool
    settings_available: bool
    provider_name: str | None
    qwen_region: str | None
    managed_selected: bool
    managed_china: bool
    managed_local_key_available: bool
    managed_release_service_available: bool
    ingress_frozen: bool
    direct_voice_selected: bool = False
    direct_voice_ready: bool = False


@dataclass(frozen=True, slots=True)
class ManagedTranslationPreparation:
    ready: bool
    transaction_result: TransactionResult | None = None
    message_key: str | None = None
    message_kwargs: Mapping[str, object] = field(default_factory=dict)
    diagnostics_text: str | None = None


TranslationEnableStateProvider = Callable[[], TranslationEnableState]
ManagedTranslationPrepare = Callable[[bool], Awaitable[ManagedTranslationPreparation]]
TranslationEnableFounderRoute = Callable[[], Awaitable[bool]]
TranslationEnablePendingSink = Callable[[bool], None]
TranslationEnableRuntimeEnsurer = Callable[[str], Awaitable[bool]]
TranslationEnableUsageRefreshSink = Callable[[], None]
TranslationEnableUsageRefreshNow = Callable[[], Awaitable[None]]
TranslationEnableRuntimeSink = Callable[[bool], None]
TranslationEnableDashboardSink = Callable[[bool], None]
TranslationEnableClearContext = Callable[[], None]
TranslationEnableWarmup = Callable[[], Awaitable[None]]
TranslationEnableTeardown = Callable[[], Awaitable[None]]
TranslationEnableMessageSink = Callable[[str, Mapping[str, object]], None]
TranslationEnableResultSink = Callable[[TransactionResult], None]
TranslationEnableLogSink = Callable[[str], None]
TranslationEnableFounderLetterSink = Callable[[], None]
TranslationEnableStartingSink = Callable[[bool], None]


@dataclass(slots=True)
class TranslationEnableOwner:
    state_provider: TranslationEnableStateProvider
    managed_prepare: ManagedTranslationPrepare
    founder_route: TranslationEnableFounderRoute
    pending_sink: TranslationEnablePendingSink
    runtime_ensurer: TranslationEnableRuntimeEnsurer
    usage_refresh_sink: TranslationEnableUsageRefreshSink
    usage_refresh_now: TranslationEnableUsageRefreshNow
    runtime_sink: TranslationEnableRuntimeSink
    dashboard_sink: TranslationEnableDashboardSink
    clear_context: TranslationEnableClearContext
    warmup: TranslationEnableWarmup
    message_sink: TranslationEnableMessageSink
    result_sink: TranslationEnableResultSink
    log_basic: TranslationEnableLogSink
    log_diagnostic: TranslationEnableLogSink
    log_error: TranslationEnableLogSink
    founder_letter_sink: TranslationEnableFounderLetterSink
    teardown: TranslationEnableTeardown | None = None
    starting_sink: TranslationEnableStartingSink | None = None
    mutation_settled: Callable[[], None] | None = None
    intent_recorded: Callable[[], None] | None = None
    sync_direct_voice: TranslationEnableTeardown | None = None
    retry_direct_voice_credential: Callable[[], DirectVoiceCredentialStatus] | None = None
    direct_voice_selected_provider: Callable[[], bool] | None = None
    intent_enabled: bool = False
    generation: int = 0
    start_failure: str | None = field(init=False, default=None)
    ensure_selected_runtime: Callable[[], Awaitable[bool]] | None = None
    _ingress_stopped: bool = field(init=False, default=False, repr=False)
    _active_requests: dict[asyncio.Task | None, int] = field(
        init=False, default_factory=dict, repr=False
    )

    def record_intent(self, enabled: bool) -> int:
        self.intent_enabled = bool(enabled)
        self.generation += 1
        if self.intent_recorded is not None:
            self.intent_recorded()
        return self.generation

    def intent_matches(self, *, enabled: bool, generation: int) -> bool:
        return generation == self.generation and self.intent_enabled == bool(enabled)

    def reconcile_prepared_runtime(self) -> bool:
        if not self.intent_enabled:
            return True
        state = self.state_provider()
        if (
            self._ingress_stopped
            or state.ingress_frozen
            or not state.runtime_available
            or not state.llm_available
            or (state.managed_selected and not state.managed_local_key_available)
        ):
            return False
        if not state.translation_enabled:
            self.clear_context()
            self.runtime_sink(True)
            self.dashboard_sink(True)
            self.log_basic("[Translation] Enabled")
        return True

    def _publish_starting(self, starting: bool) -> None:
        if self.starting_sink is not None:
            self.starting_sink(bool(starting))

    async def set_enabled(self, enabled: bool, *, allow_authorization: bool = True) -> bool:
        request_generation = self.record_intent(enabled)
        self.start_failure = None
        task = asyncio.current_task()
        self._active_requests[task] = request_generation
        try:
            return await self._apply_enabled(
                enabled, request_generation, allow_authorization=allow_authorization
            )
        finally:
            self._active_requests.pop(task, None)
            if self.mutation_settled is not None:
                self.mutation_settled()

    def mutation_authority(self, task: asyncio.Task | None) -> bool | None:
        generation = self._active_requests.get(task)
        return generation == self.generation if generation is not None else None

    def pending_mutations(self) -> tuple[bool, ...]:
        return tuple(
            self.intent_enabled
            for generation in self._active_requests.values()
            if generation == self.generation
        )

    async def _apply_enabled(
        self, enabled: bool, request_generation: int, *, allow_authorization: bool
    ) -> bool:
        if not enabled:
            self.pending_sink(False)
            self._publish_starting(False)
        state = self.state_provider()
        previous_enabled = state.translation_enabled
        if self._ingress_stopped or state.ingress_frozen or not state.runtime_available:
            if not enabled:
                await self._teardown()
            self._publish_starting(False)
            return False
        if enabled:
            self._publish_starting(True)
        try:
            if (
                enabled
                and not state.direct_voice_selected
                and self.ensure_selected_runtime is not None
            ):
                selected_ready = await self.ensure_selected_runtime()
                if not self.intent_matches(enabled=True, generation=request_generation):
                    return False
                state = self.state_provider()
                if not selected_ready and not state.managed_selected:
                    self.runtime_sink(False)
                    self.dashboard_sink(False)
                    self.log_error("Translation is ON but LLM provider is not configured.")
                    self.start_failure = "translation_unavailable"
                    return False
            if enabled and state.managed_selected and not state.direct_voice_selected:
                if not await self._prepare_managed(
                    request_generation, state, allow_authorization=allow_authorization
                ):
                    return False
            if enabled and not self.intent_matches(
                enabled=True,
                generation=request_generation,
            ):
                return False
            state = self.state_provider()
            if enabled and state.direct_voice_selected and not state.direct_voice_ready:
                credential = (
                    self.retry_direct_voice_credential()
                    if self.retry_direct_voice_credential is not None
                    else "missing"
                )
                if credential != "available":
                    if not previous_enabled:
                        self.dashboard_sink(False)
                    self.log_error(
                        "Cannot read the Gemini API key. Check the credential store and retry."
                        if credential == "unknown"
                        else "Gemini Live Translate requires a Gemini API key."
                    )
                    return False
            if enabled and not state.direct_voice_selected and not state.llm_available:
                self.runtime_sink(False)
                self.dashboard_sink(False)
                self.log_error("Translation is ON but LLM provider is not configured.")
                self.start_failure = "translation_unavailable"
                return False
            if not state.direct_voice_selected:
                self.clear_context()
            self.runtime_sink(enabled)
            if enabled:
                try:
                    if state.direct_voice_selected:
                        if self.sync_direct_voice is not None:
                            await self.sync_direct_voice()
                    else:
                        await self.warmup()
                except BaseException:
                    if self.intent_matches(enabled=True, generation=request_generation):
                        self.runtime_sink(False)
                        self.dashboard_sink(False)
                    raise
                if not self.intent_matches(enabled=True, generation=request_generation):
                    return False
            else:
                if state.direct_voice_selected and self.sync_direct_voice is not None:
                    await self.sync_direct_voice()
                if not state.direct_voice_selected:
                    await self._teardown()
            applied = self.state_provider().translation_enabled
            if applied != previous_enabled:
                self.log_basic("[Translation] Enabled" if applied else "[Translation] Disabled")
            return applied == bool(enabled)
        finally:
            if self.generation == request_generation:
                self._publish_starting(False)

    async def _prepare_managed(
        self,
        request_generation: int,
        state: TranslationEnableState,
        *,
        allow_authorization: bool,
    ) -> bool:
        if await self.founder_route():
            self.start_failure = "managed_trial_exhausted"
            return False
        if not state.managed_release_service_available:
            return True
        self.pending_sink(not state.managed_local_key_available)
        try:
            result = await self.managed_prepare(allow_authorization)
        except Exception:
            self.pending_sink(False)
            raise
        self.pending_sink(False)
        if not self.intent_matches(enabled=True, generation=request_generation):
            return False
        if result.transaction_result is not None:
            self.result_sink(result.transaction_result)
        if result.ready:
            if self.ensure_selected_runtime is not None:
                selected = await self.ensure_selected_runtime()
                if not self.intent_matches(enabled=True, generation=request_generation):
                    return False
                if not selected:
                    self.runtime_sink(False)
                    self.dashboard_sink(False)
                    self.start_failure = "translation_unavailable"
                    return False
                self.usage_refresh_sink()
                return True
            current = self.state_provider()
            if not current.llm_available:
                await self.runtime_ensurer("if_missing")
            else:
                self.usage_refresh_sink()
            return True
        if result.diagnostics_text:
            self.log_error(f"[ManagedAuth] {result.diagnostics_text}")
        if allow_authorization:
            await self.usage_refresh_now()
        self.runtime_sink(False)
        self.dashboard_sink(False)
        self.start_failure = result.message_key or "translation_unavailable"
        if result.message_key is not None:
            self.message_sink(result.message_key, result.message_kwargs)
        return False

    async def _teardown(self) -> None:
        if self.teardown is None:
            return
        await self.teardown()

    def disable_for_managed_exhaustion(self, *, reopen_founder_letter: bool) -> None:
        direct_voice_selected = (
            self.direct_voice_selected_provider()
            if self.direct_voice_selected_provider is not None
            else self.state_provider().direct_voice_selected
        )
        if direct_voice_selected:
            return
        self.record_intent(False)
        self.pending_sink(False)
        self._publish_starting(False)
        if reopen_founder_letter:
            self.founder_letter_sink()
        self.runtime_sink(False)
        self.dashboard_sink(False)

    def stop_ingress(self) -> None:
        self._ingress_stopped = True
        self.record_intent(False)
        self.pending_sink(False)
        self._publish_starting(False)

    async def close(self) -> None:
        self.stop_ingress()


__all__ = [
    "ManagedTranslationPreparation",
    "TranslationEnableOwner",
    "TranslationEnableState",
]
