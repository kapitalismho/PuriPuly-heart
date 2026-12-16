from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from uuid import UUID, uuid4

import pytest

from puripuly_heart.app.wiring.wiring_llm_factory import (
    create_llm_provider_from_resolved_config,
)
from puripuly_heart.config.runtime_resolution import (
    OpenRouterRuntimeIntent,
    RuntimeResolutionInput,
    TranslationRuntimeIntent,
    resolve_llm_config,
)
from puripuly_heart.core.llm import FallbackRacingLLMProvider
from puripuly_heart.core.llm.fallback_racing import (
    LLMProviderAttempt,
    LLMProviderRaceError,
    LLMProviderRoutePlan,
    LLMProviderRouteState,
)
from puripuly_heart.core.llm.provider import LLMProvider, SemaphoreLLMProvider
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.domain.models import Translation
from puripuly_heart.providers.llm.openrouter import OpenRouterResponseError


def _kwargs() -> dict[str, object]:
    return {
        "utterance_id": uuid4(),
        "text": "안녕",
        "system_prompt": "PROMPT",
        "source_language": "ko",
        "target_language": "en",
    }


@dataclass(slots=True)
class RouteFakeProvider(LLMProvider):
    name: str
    result_text: str = "result"
    error: Exception | None = None
    delay_s: float = 0.0
    gate: asyncio.Event | None = None
    calls: int = 0
    started: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    cancelled: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    async def translate(
        self,
        *,
        utterance_id: UUID,
        text: str,
        system_prompt: str,
        source_language: str,
        target_language: str,
        context: str = "",
        scene_participant_count: int | None = None,
    ) -> Translation:
        self.calls += 1
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            if self.error is not None:
                raise self.error
            return Translation(
                utterance_id=utterance_id,
                text=self.result_text,
                source_text=text,
                source_language=source_language,
                target_language=target_language,
            )
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    async def close(self) -> None:
        pass


def _build_plan(
    *,
    primary: RouteFakeProvider,
    primary_retry: RouteFakeProvider,
    alternate: RouteFakeProvider,
    alternate_retry: RouteFakeProvider,
    official: RouteFakeProvider,
    official_retry: RouteFakeProvider,
    primary_retry_ms: int = 20,
    alternate_ms: int = 30,
    official_after_alternate_ms: int = 20,
    alternate_official_ms: int = 30,
    cooldown_ms: int = 3_600_000,
    probe_window_ms: int = 60,
) -> LLMProviderRoutePlan:
    return LLMProviderRoutePlan(
        states=(
            LLMProviderRouteState(
                name="primary",
                attempts=(
                    LLMProviderAttempt(primary, provider_name="openrouter", model="primary"),
                    LLMProviderAttempt(
                        primary_retry,
                        start_after_ms=primary_retry_ms,
                        start_on_primary_error=True,
                        provider_name="openrouter",
                        model="primary",
                    ),
                    LLMProviderAttempt(
                        alternate,
                        start_after_ms=alternate_ms,
                        start_on_retryable_errors_from=(0, 1),
                        promote_route="alternate",
                        provider_name="openrouter",
                        model="alternate",
                    ),
                    LLMProviderAttempt(
                        official,
                        start_after_attempt_index=2,
                        start_after_attempt_ms=official_after_alternate_ms,
                        start_on_retryable_errors_from=(2,),
                        promote_route="official",
                        provider_name="openrouter",
                        model="official",
                    ),
                ),
            ),
            LLMProviderRouteState(
                name="alternate",
                attempts=(
                    LLMProviderAttempt(alternate, provider_name="openrouter", model="alternate"),
                    LLMProviderAttempt(
                        alternate_retry,
                        start_after_ms=primary_retry_ms,
                        start_on_primary_error=True,
                        provider_name="openrouter",
                        model="alternate",
                    ),
                    LLMProviderAttempt(
                        official,
                        start_after_ms=alternate_official_ms,
                        start_on_retryable_errors_from=(0, 1),
                        promote_route="official",
                        provider_name="openrouter",
                        model="official",
                    ),
                ),
            ),
            LLMProviderRouteState(
                name="official",
                attempts=(
                    LLMProviderAttempt(official, provider_name="openrouter", model="official"),
                    LLMProviderAttempt(
                        official_retry,
                        start_after_ms=primary_retry_ms,
                        start_on_primary_error=True,
                        provider_name="openrouter",
                        model="official",
                    ),
                ),
            ),
        ),
        cooldown_ms=cooldown_ms,
        probe_window_ms=probe_window_ms,
    )


def _providers() -> tuple[
    RouteFakeProvider,
    RouteFakeProvider,
    RouteFakeProvider,
    RouteFakeProvider,
    RouteFakeProvider,
    RouteFakeProvider,
]:
    return (
        RouteFakeProvider("primary"),
        RouteFakeProvider("primary-retry"),
        RouteFakeProvider("alternate"),
        RouteFakeProvider("alternate-retry"),
        RouteFakeProvider("official"),
        RouteFakeProvider("official-retry"),
    )


async def _wait_until(predicate, *, timeout: float = 0.5) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("condition was not met before timeout")
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_route_promotes_alternate_on_retryable_error_and_sticks() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    primary.error = OpenRouterResponseError(500)
    primary_retry.error = OpenRouterResponseError(500)
    alternate.result_text = "alt"
    now = [100.0]
    plan = _build_plan(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        alternate_ms=500,
    )
    provider = FallbackRacingLLMProvider(route_plan=plan, clock=lambda: now[0])

    result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert result.text == "alt"
    assert provider.active_route_name == "alternate"
    assert provider.route_next_probe_at == 3700.0
    assert provider.route_last_switch_reason == "retryable_error"
    assert primary.calls == 1
    assert alternate.calls == 1

    second = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert second.text == "alt"
    assert alternate.calls == 2
    assert primary.calls == 1

    reset_provider = FallbackRacingLLMProvider(route_plan=plan, clock=lambda: now[0])
    assert reset_provider.active_route_name == "primary"
    await provider.close()
    await reset_provider.close()


@pytest.mark.asyncio
async def test_nonretryable_error_does_not_switch_or_wait_for_fallback_delay() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    primary.error = OpenRouterResponseError(401)
    primary_retry.error = OpenRouterResponseError(401)
    alternate.result_text = "alt"
    plan = _build_plan(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        primary_retry_ms=10,
        alternate_ms=300,
    )
    provider = FallbackRacingLLMProvider(route_plan=plan)

    with pytest.raises(LLMProviderRaceError):
        await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.12)

    assert provider.active_route_name == "primary"
    assert alternate.calls == 0
    await provider.close()


@pytest.mark.asyncio
async def test_timeout_starts_alternate_at_secondary_trigger_and_promotes() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    primary.gate = asyncio.Event()
    primary_retry.gate = asyncio.Event()
    alternate.result_text = "alt"
    plan = _build_plan(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        primary_retry_ms=1000,
        alternate_ms=30,
        official_after_alternate_ms=1000,
    )
    provider = FallbackRacingLLMProvider(route_plan=plan)

    result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert result.text == "alt"
    assert provider.active_route_name == "alternate"
    assert provider.route_last_switch_reason == "timeout_4s"
    assert alternate.calls == 1
    await provider.close()
    assert primary.cancelled.is_set()


@pytest.mark.asyncio
async def test_alternate_retryable_error_promotes_official_provider() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    primary.error = OpenRouterResponseError(500)
    primary_retry.error = OpenRouterResponseError(500)
    alternate.error = OpenRouterResponseError(502)
    alternate_retry.error = OpenRouterResponseError(502)
    official.result_text = "official"
    now = [100.0]
    plan = _build_plan(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        alternate_ms=20,
        official_after_alternate_ms=10,
        alternate_official_ms=20,
    )
    provider = FallbackRacingLLMProvider(route_plan=plan, clock=lambda: now[0])

    result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert result.text == "official"
    assert provider.active_route_name == "official"
    assert provider.route_next_probe_at == 3700.0
    assert official.calls == 1
    await provider.close()


async def _promote_to_alternate(
    *,
    primary: RouteFakeProvider,
    primary_retry: RouteFakeProvider,
    alternate: RouteFakeProvider,
    alternate_retry: RouteFakeProvider,
    official: RouteFakeProvider,
    official_retry: RouteFakeProvider,
    now: list[float],
    probe_window_ms: int = 60,
) -> tuple[FallbackRacingLLMProvider, LLMProviderRoutePlan]:
    primary.error = OpenRouterResponseError(500)
    primary_retry.error = OpenRouterResponseError(500)
    alternate.result_text = "alt"
    plan = _build_plan(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        alternate_ms=10,
        probe_window_ms=probe_window_ms,
    )
    provider = FallbackRacingLLMProvider(route_plan=plan, clock=lambda: now[0])
    result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)
    assert result.text == "alt"
    assert provider.active_route_name == "alternate"
    return provider, plan


@pytest.mark.asyncio
async def test_probe_restores_primary_when_candidate_succeeds_within_window_after_active_wins() -> (
    None
):
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    now = [100.0]
    provider, _plan = await _promote_to_alternate(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        now=now,
        probe_window_ms=120,
    )

    primary.error = None
    primary.result_text = "primary-restored"
    primary.delay_s = 0.005
    now[0] = 3700.0

    probe_result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert probe_result.text == "alt"
    assert provider.active_route_name == "alternate"
    assert primary.calls == 2
    assert alternate.calls == 2
    await _wait_until(lambda: provider.active_route_name == "primary")
    assert provider.route_next_probe_at is None

    restored = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert restored.text == "primary-restored"
    assert primary.calls == 3
    assert alternate.calls == 2
    await provider.close()


@pytest.mark.asyncio
async def test_probe_timeout_keeps_active_route_and_reschedules_after_cooldown() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    now = [100.0]
    provider, _plan = await _promote_to_alternate(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        now=now,
        probe_window_ms=50,
    )

    primary.error = None
    primary.gate = asyncio.Event()
    now[0] = 3700.0

    probe_result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert probe_result.text == "alt"
    assert primary.calls == 2
    assert alternate.calls == 2
    await _wait_until(lambda: primary.cancelled.is_set())
    assert provider.active_route_name == "alternate"
    assert provider.route_next_probe_at == 7300.0

    during_cooldown = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert during_cooldown.text == "alt"
    assert primary.calls == 2
    assert alternate.calls == 3

    now[0] = 7300.0
    second_probe = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)
    assert second_probe.text == "alt"
    assert primary.calls == 3
    await provider.close()


@pytest.mark.asyncio
async def test_probe_candidate_error_keeps_active_route() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    now = [100.0]
    provider, _plan = await _promote_to_alternate(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        now=now,
    )

    primary.error = OpenRouterResponseError(500)
    primary.delay_s = 0.01
    now[0] = 3700.0

    probe_result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert probe_result.text == "alt"
    await _wait_until(
        lambda: provider.route_next_probe_at is not None
        and provider.route_next_probe_at > 3700.0
    )
    assert provider.active_route_name == "alternate"
    assert primary.calls == 2
    await provider.close()


@pytest.mark.asyncio
async def test_probe_restores_one_tier_at_a_time_from_official() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    primary.error = OpenRouterResponseError(500)
    primary_retry.error = OpenRouterResponseError(500)
    alternate.error = OpenRouterResponseError(502)
    alternate_retry.error = OpenRouterResponseError(502)
    official.result_text = "official"
    now = [100.0]
    plan = _build_plan(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        alternate_ms=10,
        official_after_alternate_ms=10,
        probe_window_ms=100,
    )
    provider = FallbackRacingLLMProvider(route_plan=plan, clock=lambda: now[0])
    first = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)
    assert first.text == "official"
    assert provider.active_route_name == "official"

    alternate.error = None
    alternate.result_text = "alt-restored"
    alternate.delay_s = 0.005
    now[0] = 3700.0
    probe_wafer = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)
    assert probe_wafer.text == "official"
    await _wait_until(lambda: provider.active_route_name == "alternate")
    assert provider.route_next_probe_at == 7300.0

    primary.error = None
    primary.result_text = "primary-restored"
    primary.delay_s = 0.005
    now[0] = 7300.0
    probe_primary = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)
    assert probe_primary.text == "primary-restored"
    assert provider.active_route_name == "primary"
    assert provider.route_next_probe_at is None
    await provider.close()


@pytest.mark.asyncio
async def test_probe_is_single_flight_during_observation_window() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    now = [100.0]
    provider, _plan = await _promote_to_alternate(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        now=now,
        probe_window_ms=150,
    )

    primary.error = None
    primary.delay_s = 0.2
    alternate.delay_s = 0.005
    now[0] = 3700.0

    first = asyncio.create_task(provider.translate(**_kwargs()))
    await asyncio.wait_for(primary.started.wait(), timeout=0.2)
    second = asyncio.create_task(provider.translate(**_kwargs()))

    first_result, second_result = await asyncio.wait_for(
        asyncio.gather(first, second),
        timeout=0.2,
    )

    assert first_result.text == "alt"
    assert second_result.text == "alt"
    assert primary.calls == 2
    assert alternate.calls == 3
    await provider.close()


@pytest.mark.asyncio
async def test_nonretryable_primary_error_blocks_fallback_while_retry_hangs() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    primary.error = OpenRouterResponseError(401)
    primary_retry.gate = asyncio.Event()
    alternate.result_text = "alt"
    plan = _build_plan(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        primary_retry_ms=10,
        alternate_ms=30,
    )
    provider = FallbackRacingLLMProvider(route_plan=plan)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.12)

    await provider.close()
    assert primary_retry.started.is_set()
    assert alternate.calls == 0
    assert official.calls == 0
    assert provider.active_route_name == "primary"


@pytest.mark.asyncio
async def test_probe_observer_releases_semaphore_permit_when_active_wins() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    now = [100.0]
    provider, _plan = await _promote_to_alternate(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        now=now,
        probe_window_ms=100,
    )
    primary.error = None
    primary.result_text = "primary-restored"
    primary.delay_s = 0.03
    now[0] = 3700.0
    wrapped = SemaphoreLLMProvider(
        inner=provider,
        semaphore=asyncio.Semaphore(1),
        provider_name="openrouter",
    )

    first = await asyncio.wait_for(wrapped.translate(**_kwargs()), timeout=0.2)

    assert first.text == "alt"
    await _wait_until(lambda: provider.active_route_name == "primary")
    primary.delay_s = 0.0
    second = await asyncio.wait_for(wrapped.translate(**_kwargs()), timeout=0.2)

    assert second.text == "primary-restored"
    await wrapped.close()


@pytest.mark.asyncio
async def test_stale_probe_success_does_not_skip_route_after_concurrent_promotion() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    now = [100.0]
    provider, _plan = await _promote_to_alternate(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        now=now,
        probe_window_ms=500,
    )
    primary.error = None
    primary.result_text = "primary-restored"
    primary.gate = asyncio.Event()
    now[0] = 3700.0
    probe_request = asyncio.create_task(provider.translate(**_kwargs()))
    await _wait_until(lambda: primary.calls == 2)

    probe_result = await asyncio.wait_for(probe_request, timeout=0.2)

    assert probe_result.text == "alt"
    alternate.error = OpenRouterResponseError(502)
    alternate_retry.error = OpenRouterResponseError(502)
    official.result_text = "official"
    concurrent = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert concurrent.text == "official"
    assert provider.active_route_name == "official"
    primary.gate.set()
    await asyncio.sleep(0.05)
    assert provider.active_route_name == "official"
    await provider.close()


@pytest.mark.asyncio
async def test_probe_active_fallback_runs_when_current_tier_errors() -> None:
    primary, primary_retry, alternate, alternate_retry, official, official_retry = _providers()
    now = [100.0]
    provider, _plan = await _promote_to_alternate(
        primary=primary,
        primary_retry=primary_retry,
        alternate=alternate,
        alternate_retry=alternate_retry,
        official=official,
        official_retry=official_retry,
        now=now,
        probe_window_ms=200,
    )
    primary.error = None
    primary.result_text = "primary-restored"
    primary.gate = asyncio.Event()
    alternate.error = OpenRouterResponseError(502)
    alternate_retry.error = OpenRouterResponseError(502)
    official.result_text = "official"
    now[0] = 3700.0

    result = await asyncio.wait_for(provider.translate(**_kwargs()), timeout=0.2)

    assert result.text == "official"
    assert provider.active_route_name == "official"
    assert official.calls == 1
    primary.gate.set()
    await asyncio.sleep(0.02)
    assert provider.active_route_name == "official"
    await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["deepseek_v4_flash_41", "gemma4_26b_31b"])
async def test_wiring_builds_stateful_route_provider_reset_to_primary(model: str) -> None:
    resolved = resolve_llm_config(
        RuntimeResolutionInput(
            translation=TranslationRuntimeIntent(model=model, connection="openrouter"),
            openrouter=OpenRouterRuntimeIntent(selected_source="byok"),
        )
    )
    secrets = InMemorySecretStore()
    secrets.set("openrouter_api_key", "test-key")

    provider = create_llm_provider_from_resolved_config(resolved, secrets=secrets)

    assert isinstance(provider, SemaphoreLLMProvider)
    assert isinstance(provider.inner, FallbackRacingLLMProvider)
    racing = provider.inner
    assert racing.active_route_name == "primary"
    assert racing.route_plan is not None
    assert tuple(state.name for state in racing.route_plan.states) == (
        ("primary", "alternate", "official")
        if model == "deepseek_v4_flash_41"
        else ("primary", "alternate")
    )
    await provider.close()
