from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Protocol

from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.voice_input.authority import VoiceInputEvent, VoiceInputIdentity
from puripuly_heart.core.voice_input.capture import VoiceCommandOutcome
from puripuly_heart.core.voice_input.decision import (
    DecisionContext,
    DecisionResult,
    DecisionStatus,
    DecisionTransient,
    DecisionUnavailable,
    DesiredSettings,
    RejectedDecision,
    RouteTrial,
    VoiceDecisionOutcome,
    valid_transcript,
)
from puripuly_heart.core.voice_input.local_decision import interpret_local


class Classifier(Protocol):
    async def classify(
        self,
        transcript: str,
        context: DecisionContext,
        checkpoint: Callable[[], float],
        resources: AsyncExitStack,
    ) -> DesiredSettings: ...


@dataclass(frozen=True, slots=True)
class DecisionRoute:
    name: str
    prepare: Callable[[], Awaitable[Classifier | None]]
    step_limit: float | None = None


@dataclass(slots=True)
class _Attempt:
    result: asyncio.Future[DecisionResult]
    identity: VoiceInputIdentity | None
    end: float
    step: object | None = None
    driver: asyncio.Task | None = None
    trials: list[RouteTrial] = field(default_factory=list)

    def tried(self, route: str, result: DecisionResult | None, started: float) -> None:
        outcome = "no_key" if result is None else result.reason or result.status.value
        elapsed = asyncio.get_running_loop().time() - started
        self.trials.append(RouteTrial(route, outcome, round(elapsed * 1000)))


class DecisionOwner:
    def __init__(
        self,
        context: Callable[[], DecisionContext],
        routes: Callable[[], Sequence[DecisionRoute]],
        *,
        native_authority: Callable[[VoiceInputIdentity | None, str], None] | None = None,
        observe: Callable[[VoiceDecisionOutcome], None] | None = None,
        budget: float = 3.5,
    ):
        self._context = context
        self._routes = routes
        self._observe = observe
        self._native_authority = native_authority
        self._native: VoiceInputIdentity | None = None
        self._budget = budget
        self._scope = LifecycleScope("voice-decision")
        self._tasks: set[asyncio.Task] = set()
        self._transports: dict[str, set[asyncio.Task]] = {}
        self._sequence = 0
        self._current: _Attempt | None = None
        self._admitted: VoiceInputIdentity | None = None
        self._ended_capture: VoiceInputIdentity | None = None
        self._closed = False
        self.last: dict[str, object] | None = None

    def _task(self, work: Coroutine, name: str) -> asyncio.Task:
        self._sequence += 1
        task = start_lifecycle_task(self._scope, work, name=f"{name}-{self._sequence}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _finish(self, attempt: _Attempt, result: DecisionResult) -> None:
        if attempt is not self._current:
            return
        self._current = None
        attempt.step = None
        attempt.result.set_result(result)
        if attempt.identity is not None:
            outcome = VoiceDecisionOutcome(attempt.identity, result, tuple(attempt.trials))
            self.last = outcome.metadata()
            if self._observe is not None:
                self._observe(outcome)

    def _retire(self, reason: str) -> None:
        attempt = self._current
        if attempt is not None:
            self._finish(attempt, DecisionResult(DecisionStatus.CANCELLED, reason=reason))
            if attempt.driver is not None:
                attempt.driver.cancel()

    def _authorize(
        self, identity: VoiceInputIdentity | None, reason: str = "input_retired"
    ) -> None:
        if identity != self._native:
            self._native = identity
            if self._native_authority is not None:
                self._native_authority(identity, reason)

    def input_event(self, event: VoiceInputEvent) -> None:
        if self._closed:
            return
        if event.kind == "admitted":
            self._admitted = None if self._ended_capture == event.identity else event.identity
            self._authorize(self._admitted)
            self._retire("superseded")
        elif event.kind in {"cancelled", "lost"}:
            unexpected = event.kind == "lost" and event.reason not in {"disabled", "hand_changed"}
            reason = "input_lost" if unexpected else "input_retired"

            def matches(identity):
                return identity is not None and (
                    identity == event.identity
                    or event.kind == "lost"
                    and identity.session == event.identity.session
                    and identity.epoch == event.identity.epoch
                )

            if matches(self._admitted):
                self._admitted = None
            if matches(self._native):
                self._authorize(None, reason)
            if self._current and matches(self._current.identity):
                self._retire(reason)

    def session_ended(self, session: str) -> None:
        if self._native and self._native.session == session:
            self._authorize(None)
        if self._admitted and self._admitted.session == session:
            self._admitted = None
        if self._current and self._current.identity and self._current.identity.session == session:
            self._retire("session_ended")

    def capture_outcome(self, outcome: VoiceCommandOutcome) -> None:
        if outcome.kind in {"failed", "cancelled"}:
            self._ended_capture = outcome.identity
            if outcome.identity == self._native:
                self._authorize(None)
        if outcome.identity != self._admitted or outcome.kind not in {
            "transcript_ready",
            "failed",
            "cancelled",
        }:
            return
        self._admitted = None
        if outcome.kind == "transcript_ready":
            self._begin(outcome.text, outcome.identity)

    def _begin(self, text: str | None, identity: VoiceInputIdentity | None) -> _Attempt:
        loop = asyncio.get_running_loop()
        attempt = _Attempt(loop.create_future(), identity, loop.time() + self._budget)
        self._retire("superseded")
        self._current = attempt
        if self._closed:
            self._finish(
                attempt, DecisionResult(DecisionStatus.UNAVAILABLE, reason="host_stopping")
            )
        elif not valid_transcript(text):
            self._finish(
                attempt, DecisionResult(DecisionStatus.REJECTED, reason="invalid_transcript")
            )
        else:
            attempt.driver = self._task(self._drive(attempt, text), "interpret")
        return attempt

    async def interpret(self, transcript: str) -> DecisionResult:
        if self._admitted is not None or (
            self._current is not None and self._current.identity is not None
        ):
            return DecisionResult(DecisionStatus.UNAVAILABLE, reason="native_command_busy")
        attempt = self._begin(transcript, None)
        try:
            return await asyncio.shield(attempt.result)
        finally:
            if self._current is attempt:
                self._retire("cancelled")

    async def _drive(self, attempt: _Attempt, text: str) -> None:
        try:
            result = await self._route(attempt, text, self._context())
            if asyncio.get_running_loop().time() >= attempt.end:
                result = DecisionResult(DecisionStatus.UNAVAILABLE, result.route, "deadline")
            self._finish(attempt, result)
        except DecisionUnavailable as exc:
            self._finish(attempt, DecisionResult(DecisionStatus.UNAVAILABLE, reason=str(exc)))
        finally:
            if self._current is attempt:
                self._finish(
                    attempt, DecisionResult(DecisionStatus.UNAVAILABLE, reason="classifier_failed")
                )

    async def _route(
        self, attempt: _Attempt, text: str, context: DecisionContext
    ) -> DecisionResult:
        try:
            settings = interpret_local(text, context)
        except RejectedDecision as exc:
            return DecisionResult(DecisionStatus.REJECTED, "local", str(exc))
        if settings is not None:
            return DecisionResult(DecisionStatus.ACCEPTED, "local", settings=settings)

        clock = asyncio.get_running_loop().time
        last = DecisionResult(DecisionStatus.UNAVAILABLE, reason="connect_voice_classifier")
        for route in self._routes():
            now = clock()
            if now >= attempt.end:
                break
            retained = self._transports.setdefault(route.name, set())
            if len(retained) >= 2:
                last = DecisionResult(
                    DecisionStatus.UNAVAILABLE, route.name, "transport_cleanup_busy"
                )
                continue
            step = attempt.step = object()
            end = (
                attempt.end
                if route.step_limit is None
                else min(attempt.end, now + route.step_limit)
            )

            def checkpoint(step=step, end=end) -> float:
                if self._current is not attempt or step is not attempt.step:
                    raise asyncio.CancelledError
                remaining = end - clock()
                if remaining <= 0:
                    raise DecisionTransient
                return remaining

            ready = asyncio.get_running_loop().create_future()
            task = self._task(
                self._run_step(attempt, route, text, context, checkpoint, ready), route.name
            )
            retained.add(task)
            task.add_done_callback(retained.discard)
            try:
                done, _ = await asyncio.wait(
                    (ready, task),
                    timeout=max(0, end - clock()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not ready.done():
                    if task in done:
                        task.result()
                    last = DecisionResult(DecisionStatus.UNAVAILABLE, route.name, "route_timeout")
                    attempt.tried(route.name, last, now)
                    continue
                result = ready.result()
                if result is None:
                    continue
                if result.status is not DecisionStatus.UNAVAILABLE:
                    return result
                last = result
            finally:
                attempt.step = None
                if not ready.done() and not task.done():
                    task.cancel()
        return last

    async def _run_step(self, attempt, route, text, context, checkpoint, ready) -> None:
        started = asyncio.get_running_loop().time()
        async with AsyncExitStack() as resources:
            try:
                result = await self._classify(route, text, context, checkpoint, resources)
                checkpoint()
            except DecisionTransient:
                result = DecisionResult(
                    DecisionStatus.UNAVAILABLE, route.name, "temporary_provider_failure"
                )
            except Exception:
                checkpoint()
                result = DecisionResult(DecisionStatus.UNAVAILABLE, route.name, "classifier_failed")
                attempt.tried(route.name, result, started)
                ready.set_result(result)
                self._finish(attempt, result)
                raise
            attempt.tried(route.name, result, started)
            ready.set_result(result)
            if result is not None and result.status is not DecisionStatus.UNAVAILABLE:
                self._finish(attempt, result)

    @staticmethod
    async def _classify(route, text, context, checkpoint, resources) -> DecisionResult | None:
        try:
            checkpoint()
            provider = await route.prepare()
            checkpoint()
            if provider is None:
                return None
            settings = await provider.classify(text, context, checkpoint, resources)
            checkpoint()
            return DecisionResult(DecisionStatus.ACCEPTED, route.name, settings=settings)
        except RejectedDecision as exc:
            return DecisionResult(DecisionStatus.REJECTED, route.name, str(exc))
        except DecisionUnavailable as exc:
            return DecisionResult(DecisionStatus.UNAVAILABLE, route.name, str(exc))
        except DecisionTransient:
            return DecisionResult(
                DecisionStatus.UNAVAILABLE, route.name, "temporary_provider_failure"
            )

    def freeze(self) -> None:
        self._closed = True
        self._authorize(None)
        self._admitted = None
        self._retire("host_stopping")

    async def close(self) -> None:
        self.freeze()
        if self._tasks:
            _, pending = await asyncio.wait(tuple(self._tasks), timeout=1)
            if pending:
                raise RuntimeError("voice decision cleanup incomplete")
        await self._scope.close()
