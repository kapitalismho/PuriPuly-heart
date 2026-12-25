from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from puripuly_heart.core.diagnostics import (
    current_diagnostic_operation,
    emit_failure,
    exception_diagnostics,
    serialize_diagnostics,
)
from puripuly_heart.core.llm.failure_policy import is_retryable_provider_error
from puripuly_heart.core.llm.latency import current_request, observe_attempt
from puripuly_heart.core.llm.provider import (
    LLMProvider,
    LLMRequestAdmissionPort,
    LLMRequestExecution,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.observability import ProviderObservationPort
from puripuly_heart.core.translation_policy import FIXED_TRANSLATION_POLICY

if TYPE_CHECKING:
    from puripuly_heart.domain.models import Translation

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LLMProviderAttempt:
    provider: LLMProvider
    start_after_ms: int = 0
    start_on_primary_error: bool = False
    log_summary: str | None = None
    provider_name: str = "unknown"
    model: str | None = None
    credential_source: str | None = None
    start_after_attempt_index: int | None = None
    start_after_attempt_ms: int = 0
    start_on_retryable_errors_from: tuple[int, ...] = ()
    promote_route: str | None = None
    primary_retry: bool = False

    def __post_init__(self) -> None:
        if self.start_after_ms < 0:
            raise ValueError("start_after_ms must be >= 0")
        if self.start_after_attempt_index is not None and self.start_after_attempt_index < 0:
            raise ValueError("start_after_attempt_index must be >= 0")
        if self.start_after_attempt_ms < 0:
            raise ValueError("start_after_attempt_ms must be >= 0")
        triggers = tuple(self.start_on_retryable_errors_from)
        if any(
            not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in triggers
        ):
            raise ValueError("start_on_retryable_errors_from must contain non-negative indices")
        object.__setattr__(self, "start_on_retryable_errors_from", triggers)


@dataclass(frozen=True, slots=True)
class LLMProviderRouteState:
    name: str
    attempts: tuple[LLMProviderAttempt, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("route state name must be non-empty")
        attempts = tuple(self.attempts)
        if not attempts:
            raise ValueError("route state must contain at least one attempt")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "attempts", attempts)


@dataclass(frozen=True, slots=True)
class LLMProviderRoutePlan:
    states: tuple[LLMProviderRouteState, ...] = ()
    cooldown_ms: int = 3_600_000
    probe_window_ms: int = 1_300
    verify_first: bool = False
    prefer_window_ms: int = 0
    failures_to_switch: int = 1

    def __post_init__(self) -> None:
        states = tuple(self.states)
        if not states:
            raise ValueError("route plan must contain at least one state")
        if self.verify_first and len(states) < 2:
            raise ValueError("verify_first requires a second route state")
        names = [state.name for state in states]
        if len(set(names)) != len(names):
            raise ValueError("route state names must be unique")
        if self.cooldown_ms < 0:
            raise ValueError("cooldown_ms must be >= 0")
        if self.probe_window_ms < 0:
            raise ValueError("probe_window_ms must be >= 0")
        known = set(names)
        for state in states:
            attempt_count = len(state.attempts)
            for index, attempt in enumerate(state.attempts):
                if attempt.start_after_attempt_index is not None:
                    anchor = attempt.start_after_attempt_index
                    if anchor >= attempt_count or anchor >= index:
                        raise ValueError("route attempt delay anchor must be an earlier attempt")
                if any(
                    trigger >= attempt_count for trigger in attempt.start_on_retryable_errors_from
                ):
                    raise ValueError("route error trigger index is out of range")
                if attempt.promote_route is not None and attempt.promote_route not in known:
                    raise ValueError("route promotion target is unknown")
        object.__setattr__(self, "states", states)

    @property
    def retries_primary(self) -> bool:
        return any(attempt.primary_retry for state in self.states for attempt in state.attempts)


@dataclass(slots=True)
class _RouteRuntimeState:
    active_index: int = 0
    verified_at: float | None = None
    failures: int = 0
    backup_answered: bool = False
    checking: bool = False
    next_probe_at: float | None = None
    probe_in_flight: bool = False
    probe_ticket: int = 0
    last_switch_reason: str | None = None


class LLMProviderRaceError(RuntimeError):
    def __init__(self, errors: tuple[Exception, ...]) -> None:
        self.errors = errors
        super().__init__("all LLM attempts failed")


@dataclass(slots=True)
class _BranchOutcome:
    result: Translation | None = None
    error: Exception | None = None
    elapsed_ms: int | None = None
    failure: ErrorDiagnostics | None = None
    recorded: bool = False

    @property
    def resolved(self) -> bool:
        return self.result is not None or self.error is not None


@dataclass(slots=True)
class FallbackRacingLLMProvider(LLMProvider):
    primary: LLMProvider | None = None
    fallback: LLMProvider | None = None
    fallback_timeout_ms: int = FIXED_TRANSLATION_POLICY.first_hedge_delay_ms
    loser_grace_ms: int = FIXED_TRANSLATION_POLICY.loser_grace_ms
    attempts: tuple[LLMProviderAttempt, ...] = ()
    route_plan: LLMProviderRoutePlan | None = None
    clock: Callable[[], float] = time.monotonic
    sleeper: Callable[[float], Awaitable[None]] | None = None
    runtime_logging: ProviderObservationPort | None = None
    request_admission: LLMRequestAdmissionPort | None = None
    _inflight_tasks: set[asyncio.Task[object]] = field(init=False, default_factory=set, repr=False)
    _operation_tasks: set[asyncio.Task[object]] = field(init=False, default_factory=set, repr=False)
    _cleanup_tasks: set[asyncio.Task[object]] = field(init=False, default_factory=set, repr=False)
    _state_lock: asyncio.Lock = field(init=False, default_factory=asyncio.Lock, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)
    _shutdown_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _winner_selected: Callable[[], None] | None = field(init=False, default=None, repr=False)
    _route_state: _RouteRuntimeState | None = field(init=False, default=None, repr=False)
    set_connection_mode: Callable[[str], Awaitable[None]] | None = field(
        init=False, default=None, repr=False
    )

    def __post_init__(self) -> None:
        self.fallback_timeout_ms = max(0, int(self.fallback_timeout_ms))
        self.loser_grace_ms = max(0, int(self.loser_grace_ms))
        if self.route_plan is not None:
            if not isinstance(self.route_plan, LLMProviderRoutePlan):
                raise TypeError("route_plan must be an LLMProviderRoutePlan")
            attempts = tuple(self.route_plan.states[0].attempts)
            if self.primary is not None and attempts[0].provider is not self.primary:
                raise ValueError("the first LLM attempt must be the primary provider")
            self.primary = attempts[0].provider
            if len(attempts) > 1 and self.fallback is None:
                self.fallback = attempts[1].provider
            self.attempts = attempts
            self._route_state = _RouteRuntimeState()
            if self.route_plan.verify_first:
                self.set_connection_mode = self._check_primary_when_active
            return
        attempts = tuple(self.attempts)
        if not attempts:
            if self.primary is None:
                raise ValueError("at least one LLM provider attempt is required")
            attempts = (LLMProviderAttempt(provider=self.primary),)
            if self.fallback is not None:
                attempts += (
                    LLMProviderAttempt(
                        provider=self.fallback,
                        start_after_ms=self.fallback_timeout_ms,
                        start_on_primary_error=True,
                    ),
                )
        if not attempts:
            raise ValueError("at least one LLM provider attempt is required")
        if self.primary is not None and attempts[0].provider is not self.primary:
            raise ValueError("the first LLM attempt must be the primary provider")
        self.primary = attempts[0].provider
        if self.fallback is None and len(attempts) > 1:
            self.fallback = attempts[1].provider
        self.attempts = attempts

    @property
    def active_route_name(self) -> str | None:
        if self.route_plan is None or self._route_state is None:
            return None
        return self.route_plan.states[self._route_state.active_index].name

    @property
    def route_next_probe_at(self) -> float | None:
        if self._route_state is None:
            return None
        return self._route_state.next_probe_at

    @property
    def route_last_switch_reason(self) -> str | None:
        if self._route_state is None:
            return None
        return self._route_state.last_switch_reason

    def _promote_route(self, route_name: str | None, reason: str | None = None) -> None:
        if route_name is None or self.route_plan is None or self._route_state is None:
            return
        target_index = next(
            (
                index
                for index, state in enumerate(self.route_plan.states)
                if state.name == route_name
            ),
            None,
        )
        if target_index is None or target_index <= self._route_state.active_index:
            return
        previous = self.route_plan.states[self._route_state.active_index].name
        switch_reason = "timeout" if reason in {None, "timeout", "primary_error"} else reason
        self._route_state.active_index = target_index
        self._record_failure(self._route_state)
        self._route_state.last_switch_reason = switch_reason
        logger.info(
            "[LLM] route switched active=%s->%s reason=%s",
            previous,
            route_name,
            switch_reason,
        )

    def _record_failure(self, state: _RouteRuntimeState) -> None:
        assert self.route_plan is not None
        state.failures += 1
        state.next_probe_at = self.clock()
        if state.failures >= self.route_plan.failures_to_switch:
            state.next_probe_at += self.route_plan.cooldown_ms / 1000.0

    def _probe_due(self, state: _RouteRuntimeState, now: float) -> bool:
        assert self.route_plan is not None
        return (
            state.next_probe_at is None
            or now >= state.next_probe_at
            or (self.route_plan.retries_primary and not state.backup_answered)
        )

    def _primary_verified(self, state: _RouteRuntimeState, now: float) -> bool:
        assert self.route_plan is not None
        return (
            state.verified_at is not None
            and now - state.verified_at < self.route_plan.cooldown_ms / 1000.0
        )

    async def _check_primary_when_active(self, mode: str) -> None:
        state = self._route_state
        assert state is not None
        if mode != "active" or state.checking or state.probe_in_flight:
            return
        now = self.clock()
        if state.active_index == 0:
            if self._primary_verified(state, now):
                return
        elif not self._probe_due(state, now):
            return
        state.checking = True
        try:
            await self._create_tracked_task(self._check_primary(state))
        except BaseException:
            state.checking = False
            raise

    async def _check_primary(self, state: _RouteRuntimeState) -> None:
        assert self.primary is not None and self.route_plan is not None
        ticket = state.probe_ticket
        tasks: list[asyncio.Task[object]] = []
        try:
            answer = await self._create_tracked_task(
                self.primary.translate(
                    utterance_id=uuid4(),
                    text="Hello",
                    system_prompt="Translate English into Korean. Output only the translation.",
                    source_language="en",
                    target_language="ko",
                    max_output_tokens=32,
                )
            )
            tasks.append(answer)
            timer = await self._create_tracked_task(
                self._sleep(self.route_plan.probe_window_ms / 1000.0)
            )
            tasks.append(timer)
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            answered = answer.done() and not answer.cancelled() and answer.exception() is None
            if state.probe_ticket != ticket:
                return
            if answered:
                state.active_index = 0
                state.failures = 0
                state.verified_at = self.clock()
                state.next_probe_at = None
            else:
                state.active_index = max(1, state.active_index)
                self._record_failure(state)
        finally:
            state.checking = False
            for task in tasks:
                await self._cancel_task(task)

    def _claim_probe_if_due(self) -> tuple[int, int, int] | None:
        if self.route_plan is None or self._route_state is None:
            return None
        state = self._route_state
        if state.probe_in_flight:
            return None
        now = self.clock()
        if state.active_index == 0:
            if not self.route_plan.verify_first or self._primary_verified(state, now):
                return None
            state.active_index = 1
        elif not self._probe_due(state, now):
            return None
        state.probe_in_flight = True
        state.probe_ticket += 1
        state.next_probe_at = now + self.route_plan.cooldown_ms / 1000.0
        return state.active_index, state.active_index - 1, state.probe_ticket

    def _finish_probe(self, *, ticket: int, candidate_index: int, success: bool | None) -> None:
        if self.route_plan is None or self._route_state is None:
            return
        state = self._route_state
        if state.probe_ticket != ticket or not state.probe_in_flight:
            return
        state.probe_in_flight = False
        now = self.clock()
        if success is None:
            state.next_probe_at = now
            return
        if success and candidate_index + 1 == state.active_index:
            previous = self.route_plan.states[state.active_index].name
            state.active_index = candidate_index
            state.failures = 0
            state.verified_at = now
            restored = self.route_plan.states[candidate_index].name
            logger.info("[LLM] route probe restored active=%s->%s", previous, restored)
        if not success:
            self._record_failure(state)
        elif state.active_index > 0:
            state.next_probe_at = now + self.route_plan.cooldown_ms / 1000.0
        else:
            state.next_probe_at = None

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
        max_output_tokens: int | None = None,
    ) -> Translation:
        return await self._translate(
            utterance_id=utterance_id,
            text=text,
            system_prompt=system_prompt,
            source_language=source_language,
            target_language=target_language,
            context=context,
            scene_participant_count=scene_participant_count,
            max_output_tokens=max_output_tokens,
        )

    async def _translate(
        self,
        *,
        utterance_id: UUID,
        text: str,
        system_prompt: str,
        source_language: str,
        target_language: str,
        context: str = "",
        scene_participant_count: int | None = None,
        max_output_tokens: int | None = None,
        release_permit: Callable[[], None] | None = None,
    ) -> Translation:
        params = {
            "utterance_id": utterance_id,
            "text": text,
            "system_prompt": system_prompt,
            "source_language": source_language,
            "target_language": target_language,
            "context": context,
            "scene_participant_count": scene_participant_count,
        }
        if max_output_tokens is not None:
            params["max_output_tokens"] = max_output_tokens
        route_mode = self.route_plan is not None
        probe_claim = self._claim_probe_if_due() if route_mode else None
        probe_mode = probe_claim is not None
        primary_route = (
            not probe_mode and self._route_state is not None and self._route_state.active_index == 0
        )
        probe_candidate_index = -1
        probe_ticket = 0
        probe_finalized = False
        probe_observer_transferred = False
        probe_timer_task: asyncio.Task[object] | None = None

        def finish_probe(success: bool | None) -> None:
            nonlocal probe_finalized
            if not probe_mode or probe_finalized:
                return
            probe_finalized = True
            self._finish_probe(
                ticket=probe_ticket,
                candidate_index=probe_candidate_index,
                success=success,
            )

        if probe_claim is not None:
            assert self.route_plan is not None
            active_index, probe_candidate_index, probe_ticket = probe_claim
            candidate_attempt = replace(
                self.route_plan.states[probe_candidate_index].attempts[0],
                start_after_ms=0,
                start_after_attempt_index=None,
                start_after_attempt_ms=0,
                start_on_primary_error=False,
                start_on_retryable_errors_from=(),
                promote_route=None,
            )
            active_attempts = tuple(
                replace(
                    attempt,
                    start_after_attempt_index=(
                        attempt.start_after_attempt_index + 1
                        if attempt.start_after_attempt_index is not None
                        else None
                    ),
                    start_on_retryable_errors_from=tuple(
                        trigger + 1 for trigger in attempt.start_on_retryable_errors_from
                    ),
                )
                for attempt in self.route_plan.states[active_index].attempts
            )
            attempts = (candidate_attempt, *active_attempts)
            promote_route: Callable[[str | None, str | None], None] | None = self._promote_route
            active_start_index = 1
        elif route_mode:
            assert self.route_plan is not None and self._route_state is not None
            attempts = self.route_plan.states[self._route_state.active_index].attempts
            promote_route = self._promote_route
            active_start_index = 0
        else:
            attempts = self.attempts
            promote_route = None
            active_start_index = 0
        started_at = self.clock()
        outcomes = [_BranchOutcome() for _ in attempts]
        provider_tasks: dict[int, asyncio.Task[object]] = {}
        schedule_tasks: dict[asyncio.Task[object], int] = {}
        detached_tasks: list[asyncio.Task[object]] = []
        schedule_errors: list[Exception] = []
        executions: list[LLMRequestExecution] = []
        recovery_pending = False
        error_events = [asyncio.Event() for _ in attempts]
        retryable_error_events = [asyncio.Event() for _ in attempts]
        started_events = [asyncio.Event() for _ in attempts]
        abort_event = asyncio.Event()
        primary_error = error_events[active_start_index]
        abort_exempt_index = active_start_index + 1
        winner_event = asyncio.Event()
        winner_index: int | None = None
        winner_result: Translation | None = None
        held_index: int | None = None
        prefer_timer_task: asyncio.Task[object] | None = None

        def is_primary(index: int) -> bool:
            return (
                attempts[index].primary_retry
                or (probe_mode and index == 0)
                or (primary_route and attempts[index].promote_route is None)
            )

        def select_winner(index: int) -> None:
            nonlocal winner_index, winner_result
            winner_index = index
            winner_result = outcomes[index].result
            state = self._route_state
            if state is not None and state.active_index > 0 and is_primary(index):
                state.backup_answered = False
            request = current_request()
            if request is not None:
                request.winner_attempt = index
            winner_event.set()
            if self._winner_selected is not None:
                with contextlib.suppress(Exception):
                    self._winner_selected()

        async def admit(max_attempts: int) -> LLMRequestExecution:
            assert self.request_admission is not None
            execution = await self.request_admission.admit_request(
                **params, max_attempts=max_attempts
            )
            executions.append(execution)
            if operation.cancelling():
                raise asyncio.CancelledError
            return execution

        async def run_attempt(
            index: int, execution: LLMRequestExecution | None, local_index: int
        ) -> Translation:
            attempt = attempts[index]
            with observe_attempt(
                provider=attempt.provider_name,
                model=attempt.model,
                attempt_index=index,
            ):
                if execution is not None:
                    return await execution.translate_attempt(local_index)
                return await attempt.provider.translate(**params)

        async def start_attempt(
            index: int,
            *,
            execution: LLMRequestExecution | None = None,
            local_index: int = 0,
            trigger_reason: str | None = None,
        ) -> None:
            if winner_event.is_set() or index in provider_tasks:
                return
            task = await self._create_tracked_task(run_attempt(index, execution, local_index))
            provider_tasks[index] = task
            started_events[index].set()
            if promote_route is not None:
                promote_route(attempts[index].promote_route, trigger_reason)

        operation = asyncio.current_task()
        assert operation is not None
        try:
            async with self._state_lock:
                if self._closed:
                    raise asyncio.CancelledError
                self._operation_tasks.add(operation)
        except BaseException:
            finish_probe(False)
            if release_permit is not None:
                release_permit()
            raise
        try:
            if self.request_admission is not None and not probe_mode:
                execution = await admit(2)
                recovery_pending = (
                    execution.attempt_count == 1
                    and len(attempts) > 1
                    and attempts[1].start_on_primary_error
                )
                for index in range(execution.attempt_count):
                    await start_attempt(index, execution=execution, local_index=index)
            else:
                await start_attempt(0)
                if probe_mode:
                    await start_attempt(1)
                    assert self.route_plan is not None
                    probe_timer_task = await self._create_tracked_task(
                        self._sleep(self.route_plan.probe_window_ms / 1000.0)
                    )
                    if self.route_plan.prefer_window_ms > 0:
                        prefer_timer_task = await self._create_tracked_task(
                            self._sleep(self.route_plan.prefer_window_ms / 1000.0)
                        )
                        detached_tasks.append(prefer_timer_task)
                schedule_offset = 2 if probe_mode else 1
                for index, attempt in enumerate(attempts[schedule_offset:], start=schedule_offset):
                    if probe_mode and attempt.primary_retry:
                        schedule_task = await self._create_tracked_task(
                            self._wait_for_failed_probe(attempt, retryable_error_events[0])
                        )
                        schedule_tasks[schedule_task] = index
                        continue
                    schedule_task = await self._create_tracked_task(
                        self._wait_for_attempt_start(
                            attempt,
                            primary_error=primary_error,
                            winner_event=winner_event,
                            retryable_error_events=retryable_error_events,
                            started_events=started_events,
                            abort_event=(
                                abort_event
                                if route_mode
                                and index != abort_exempt_index
                                and not attempt.primary_retry
                                else None
                            ),
                        )
                    )
                    schedule_tasks[schedule_task] = index

            while winner_index is None:
                active_tasks = set(provider_tasks.values()) | set(schedule_tasks)
                if (
                    probe_mode
                    and probe_timer_task is not None
                    and not probe_timer_task.done()
                    and not outcomes[0].resolved
                ):
                    active_tasks.add(probe_timer_task)
                if held_index is not None and prefer_timer_task is not None:
                    active_tasks.add(prefer_timer_task)
                if not active_tasks:
                    break
                done, _ = await asyncio.wait(
                    active_tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                completed_provider_indices = sorted(
                    index for index, task in provider_tasks.items() if task in done
                )
                for index in completed_provider_indices:
                    task = provider_tasks.pop(index)
                    await self._capture_outcome(
                        task=task,
                        outcome=outcomes[index],
                        started_at=started_at,
                        attempt=attempts[index],
                        turn_id=str(utterance_id),
                    )
                    if self._route_state is not None and not is_primary(index):
                        self._route_state.backup_answered = outcomes[index].result is not None
                    if probe_mode and index == 0:
                        finish_probe(outcomes[0].result is not None)
                        candidate_error = outcomes[0].error
                        if candidate_error is not None and is_retryable_provider_error(
                            candidate_error
                        ):
                            retryable_error_events[0].set()
                    else:
                        error = outcomes[index].error
                        if error is not None:
                            error_events[index].set()
                            retryable = is_retryable_provider_error(error)
                            if retryable:
                                retryable_error_events[index].set()
                            elif route_mode:
                                abort_event.set()
                    if outcomes[index].result is not None and winner_index is None:
                        if primary_route and attempts[index].promote_route is None:
                            assert self._route_state is not None
                            self._route_state.verified_at = self.clock()
                        if (
                            index != 0
                            and prefer_timer_task is not None
                            and not prefer_timer_task.done()
                            and not outcomes[0].resolved
                        ):
                            if held_index is None:
                                held_index = index
                        else:
                            select_winner(index)

                if (
                    probe_mode
                    and probe_timer_task is not None
                    and probe_timer_task in done
                    and not outcomes[0].resolved
                    and 0 in provider_tasks
                ):
                    assert self.route_plan is not None and self._route_state is not None
                    if self.route_plan.retries_primary:
                        if held_index is None:
                            self._route_state.backup_answered = False
                    else:
                        candidate_task = provider_tasks.pop(0)
                        candidate_task.cancel()
                        detached_tasks.append(candidate_task)
                        outcomes[0].error = TimeoutError("route probe timed out")
                    finish_probe(False)
                if (
                    winner_index is None
                    and held_index is not None
                    and prefer_timer_task is not None
                    and (prefer_timer_task.done() or outcomes[0].resolved)
                ):
                    select_winner(held_index)

                if winner_index is not None:
                    break

                if recovery_pending and outcomes[0].error is not None:
                    recovery_pending = False
                    try:
                        recovery = await admit(1)
                    except Exception as exc:
                        schedule_errors.append(exc)
                    else:
                        await start_attempt(1, execution=recovery)

                completed_schedule_tasks = [task for task in done if task in schedule_tasks]
                for task in completed_schedule_tasks:
                    index = schedule_tasks.pop(task)
                    try:
                        trigger_reason = task.result()
                    except asyncio.CancelledError:
                        continue
                    except Exception as exc:
                        schedule_errors.append(exc)
                        continue
                    if (
                        trigger_reason is None
                        or winner_event.is_set()
                        or (
                            abort_event.is_set()
                            and index != abort_exempt_index
                            and not attempts[index].primary_retry
                        )
                    ):
                        continue
                    await start_attempt(index, trigger_reason=str(trigger_reason))

            if (
                probe_mode
                and winner_index is not None
                and winner_index != 0
                and not outcomes[0].resolved
                and 0 in provider_tasks
                and probe_timer_task is not None
                and not probe_timer_task.done()
            ):
                candidate_task = provider_tasks[0]
                observer_task = await self._create_tracked_task(
                    self._observe_probe_candidate(
                        candidate_task=candidate_task,
                        timer_task=probe_timer_task,
                        outcome=outcomes[0],
                        attempt=attempts[0],
                        started_at=started_at,
                        ticket=probe_ticket,
                        candidate_index=probe_candidate_index,
                        turn_id=str(utterance_id),
                    )
                )
                provider_tasks.pop(0, None)
                if release_permit is not None:
                    permit_release: Callable[[], None] = release_permit
                    observer_task.add_done_callback(lambda _task: permit_release())
                    release_permit = None
                probe_timer_task = None
                probe_observer_transferred = True
            if winner_index is not None and winner_result is not None:
                if probe_mode and winner_index == 0:
                    finish_probe(True)
                recovered = []
                for outcome in outcomes:
                    if outcome.failure is not None:
                        self._record_recovered(outcome)
                        recovered.append(serialize_diagnostics(outcome.failure))
                for error in schedule_errors:
                    failure = exception_diagnostics(
                        error,
                        component="provider.llm",
                        operation="translate",
                        code="provider.schedule_failed",
                    )
                    emit_failure(logger, failure, severity="warning", disposition="recovered")
                    recovered.append(serialize_diagnostics(failure))
                return replace(
                    winner_result,
                    recovered_failures=(*winner_result.recovered_failures, *recovered),
                )

            errors = tuple(
                [outcome.error for outcome in outcomes if outcome.error is not None]
                + schedule_errors
            )
            raise LLMProviderRaceError(errors)
        finally:
            if probe_mode and not probe_finalized and not probe_observer_transferred:
                finish_probe(None)
            # Registration is synchronous: close cannot pass the operation handoff
            # without seeing its cleanup task, even when the caller is cancelled.
            cleanup = asyncio.create_task(
                self._finish_race(
                    started_at=started_at,
                    provider_tasks=provider_tasks,
                    schedule_tasks=schedule_tasks,
                    detached_tasks=detached_tasks,
                    timer_task=probe_timer_task,
                    outcomes=outcomes,
                    attempts=attempts,
                    winner=winner_index is not None,
                    turn_id=str(utterance_id),
                    interrupted=winner_index is None and operation.cancelling() > 0,
                    executions=executions,
                )
            )
            self._cleanup_tasks.add(cleanup)
            cleanup.add_done_callback(self._cleanup_tasks.discard)
            cleanup.add_done_callback(self._consume_task_result)
            if release_permit is not None:
                cleanup.add_done_callback(lambda _task: release_permit())
            self._operation_tasks.discard(operation)

    async def _finish_race(
        self,
        *,
        started_at: float,
        provider_tasks: dict[int, asyncio.Task[object]],
        schedule_tasks: dict[asyncio.Task[object], int],
        detached_tasks: list[asyncio.Task[object]],
        timer_task: asyncio.Task[object] | None,
        outcomes: list[_BranchOutcome],
        attempts: tuple[LLMProviderAttempt, ...],
        winner: bool,
        turn_id: str,
        interrupted: bool,
        executions: list[LLMRequestExecution],
    ) -> None:
        for task in schedule_tasks:
            task.cancel()
        try:
            if winner:
                await self._allow_loser_grace(
                    started_at=started_at,
                    provider_tasks=provider_tasks,
                    outcomes=outcomes,
                    attempts=attempts,
                    turn_id=turn_id,
                )
        finally:
            try:
                for task in schedule_tasks:
                    await self._cancel_task(task)
                for index, task in provider_tasks.items():
                    await self._cancel_task(task)
                    if not task.cancelled() and not outcomes[index].resolved:
                        await self._capture_outcome(
                            task=task,
                            outcome=outcomes[index],
                            started_at=started_at,
                            attempt=attempts[index],
                            turn_id=turn_id,
                        )
                for task in detached_tasks:
                    await self._cancel_task(task)
                if timer_task is not None:
                    await self._cancel_task(timer_task)
            finally:
                for execution in executions:
                    try:
                        await execution.close()
                    except Exception as exc:
                        self._record_cleanup_failure(exc)
                if winner:
                    for outcome in outcomes:
                        self._record_recovered(outcome)
                elif interrupted:
                    for outcome in outcomes:
                        if outcome.failure is not None:
                            emit_failure(
                                logger,
                                outcome.failure,
                                severity="warning",
                                disposition="degraded",
                                stage="translate",
                            )

    async def _observe_probe_candidate(
        self,
        *,
        candidate_task: asyncio.Task[object],
        timer_task: asyncio.Task[object] | None,
        outcome: _BranchOutcome,
        attempt: LLMProviderAttempt,
        started_at: float,
        ticket: int,
        candidate_index: int,
        turn_id: str,
    ) -> None:
        success = False
        try:
            waiters: set[asyncio.Task[object]] = {candidate_task}
            if timer_task is not None:
                waiters.add(timer_task)
            done, _ = await asyncio.wait(
                waiters,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if candidate_task in done and not candidate_task.cancelled():
                await self._capture_outcome(
                    task=candidate_task,
                    outcome=outcome,
                    started_at=started_at,
                    attempt=attempt,
                    turn_id=turn_id,
                )
                success = outcome.result is not None
            elif not outcome.resolved:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._cancel_task(candidate_task)
        finally:
            self._finish_probe(
                ticket=ticket,
                candidate_index=candidate_index,
                success=success and outcome.result is not None,
            )
            if timer_task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._cancel_task(timer_task)
            if not candidate_task.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._cancel_task(candidate_task)
            if outcome.failure is not None:
                self._record_recovered(outcome)

    async def close(self) -> None:
        if self._shutdown_task is None:
            self._closed = True
            self._shutdown_task = asyncio.create_task(self._close_owned_work())
            self._shutdown_task.add_done_callback(self._consume_task_result)
        await asyncio.shield(self._shutdown_task)

    async def _close_owned_work(self) -> None:
        async with self._state_lock:
            operations = tuple(self._operation_tasks)
            inflight = tuple(self._inflight_tasks)
        for task in (*operations, *inflight):
            task.cancel()
        if operations:
            await asyncio.gather(*operations, return_exceptions=True)
        # Each operation installs cleanup before retiring; do not cancel
        # cleanup itself or close provider sessions under running losers.
        if self._cleanup_tasks:
            await asyncio.gather(*self._cleanup_tasks, return_exceptions=True)
        if self._inflight_tasks:
            await asyncio.gather(*self._inflight_tasks, return_exceptions=True)
        closed_ids: set[int] = set()
        attempts = self.attempts
        if self.route_plan is not None:
            attempts = tuple(
                attempt for state in self.route_plan.states for attempt in state.attempts
            )
        for attempt in attempts:
            provider = attempt.provider
            if id(provider) in closed_ids:
                continue
            closed_ids.add(id(provider))
            try:
                await provider.close()
            except Exception as exc:
                self._record_cleanup_failure(exc)

    async def _relative_delay(self, started_event: asyncio.Event, delay_ms: int) -> None:
        await started_event.wait()
        await self._sleep(delay_ms / 1000.0)

    async def _wait_for_failed_probe(
        self, attempt: LLMProviderAttempt, retryable_error: asyncio.Event
    ) -> str | None:
        await self._sleep(attempt.start_after_ms / 1000.0)
        return "retryable_error" if retryable_error.is_set() else None

    async def _wait_for_attempt_start(
        self,
        attempt: LLMProviderAttempt,
        *,
        primary_error: asyncio.Event,
        winner_event: asyncio.Event,
        retryable_error_events: tuple[asyncio.Event, ...] | list[asyncio.Event] = (),
        started_events: tuple[asyncio.Event, ...] | list[asyncio.Event] = (),
        abort_event: asyncio.Event | None = None,
    ) -> str | None:
        if attempt.start_after_attempt_index is not None:
            delay_task = await self._create_tracked_task(
                self._relative_delay(
                    started_events[attempt.start_after_attempt_index],
                    attempt.start_after_attempt_ms,
                )
            )
        else:
            delay_task = await self._create_tracked_task(
                self._sleep(attempt.start_after_ms / 1000.0)
            )
        waiters: set[asyncio.Task[object]] = {delay_task}
        trigger_reasons: dict[asyncio.Task[object], str] = {}
        if attempt.start_on_primary_error:
            error_task = await self._create_tracked_task(primary_error.wait())
            waiters.add(error_task)
            trigger_reasons[error_task] = "primary_error"
        for trigger_index in attempt.start_on_retryable_errors_from:
            if trigger_index >= len(retryable_error_events):
                continue
            trigger_task = await self._create_tracked_task(
                retryable_error_events[trigger_index].wait()
            )
            waiters.add(trigger_task)
            trigger_reasons[trigger_task] = "retryable_error"
        if abort_event is not None:
            abort_task = await self._create_tracked_task(abort_event.wait())
            waiters.add(abort_task)
            trigger_reasons[abort_task] = "abort"
        try:
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            if winner_event.is_set() or abort_event is not None and abort_event.is_set():
                return None
            for task in waiters - {delay_task}:
                if task in done:
                    reason = trigger_reasons.get(task)
                    if reason == "abort":
                        return None
                    if reason is not None:
                        return reason
            if delay_task in done:
                return "timeout"
            return None
        finally:
            for task in waiters:
                if not task.done():
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def _sleep(self, delay_s: float) -> None:
        if self.sleeper is None:
            await asyncio.sleep(delay_s)
            return
        await self.sleeper(delay_s)

    async def _allow_loser_grace(
        self,
        *,
        started_at: float,
        provider_tasks: dict[int, asyncio.Task[object]],
        outcomes: list[_BranchOutcome],
        attempts: tuple[LLMProviderAttempt, ...],
        turn_id: str,
    ) -> None:
        pending = set(provider_tasks.values())
        if pending and self.loser_grace_ms > 0:
            done, _ = await asyncio.wait(
                pending,
                timeout=self.loser_grace_ms / 1000.0,
            )
            for index, task in tuple(provider_tasks.items()):
                if task in done and not outcomes[index].resolved:
                    await self._capture_outcome(
                        task=task,
                        outcome=outcomes[index],
                        started_at=started_at,
                        attempt=attempts[index],
                        turn_id=turn_id,
                    )
        for index, task in tuple(provider_tasks.items()):
            if outcomes[index].resolved:
                continue
            await self._cancel_task(task)
            if not task.cancelled():
                await self._capture_outcome(
                    task=task,
                    outcome=outcomes[index],
                    started_at=started_at,
                    attempt=attempts[index],
                    turn_id=turn_id,
                )

    async def _capture_outcome(
        self,
        *,
        task: asyncio.Task[object],
        outcome: _BranchOutcome,
        started_at: float,
        attempt: LLMProviderAttempt,
        turn_id: str,
    ) -> None:
        if outcome.resolved:
            return
        if task.cancelled():
            raise asyncio.CancelledError
        outcome.elapsed_ms = self._elapsed_ms(started_at)
        try:
            outcome.result = task.result()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            outcome.error = exc
            from puripuly_heart.core.error_messages import provider_failure_report

            failure = provider_failure_report(
                exc, provider=attempt.provider_name, operation="translate"
            ).diagnostics
            if attempt.credential_source is not None:
                failure = replace(
                    failure,
                    fields={**failure.fields, "credential_source": attempt.credential_source},
                )
            outcome.failure = replace(
                failure,
                **current_diagnostic_operation(),
                turn_id=turn_id,
            )
            exc.failure_diagnostics = outcome.failure

    @staticmethod
    def _record_recovered(outcome: _BranchOutcome) -> None:
        if outcome.failure is not None and not outcome.recorded:
            emit_failure(
                logger,
                outcome.failure,
                severity="warning",
                disposition="recovered",
                stage="translate",
            )
            outcome.recorded = True

    @staticmethod
    def _record_cleanup_failure(exception: BaseException) -> None:
        emit_failure(
            logger,
            exception_diagnostics(
                exception,
                component="provider.llm",
                operation="cleanup",
                code="provider.cleanup_failed",
                fields={"cleanup_confirmed": False},
            ),
            severity="warning",
            disposition="degraded",
            stage="cleanup",
        )

    async def _create_tracked_task(self, awaitable: Awaitable[object]) -> asyncio.Task[object]:
        task = asyncio.create_task(awaitable)
        try:
            async with self._state_lock:
                closed = self._closed
                self._inflight_tasks.add(task)
        except BaseException:
            await self._cancel_task(task)
            raise
        task.add_done_callback(self._inflight_tasks.discard)
        task.add_done_callback(self._consume_task_result)
        if closed:
            # Do not hold the state lock while a provider acknowledges cancellation.
            await self._cancel_task(task)
            raise asyncio.CancelledError
        return task

    async def _cancel_task(self, task: asyncio.Task[object] | None) -> None:
        if task is None:
            return
        if task.done():
            self._consume_task_result(task)
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    def _elapsed_ms(self, started_at: float) -> int:
        return max(0, int(round((self.clock() - started_at) * 1000)))

    @staticmethod
    def _consume_task_result(task: asyncio.Task[object]) -> None:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            task.result()
