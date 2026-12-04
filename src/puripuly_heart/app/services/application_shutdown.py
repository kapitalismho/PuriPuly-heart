from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Final, Literal, TypeAlias

from puripuly_heart.core.diagnostics import (
    emit_failure,
    exception_diagnostics,
    safe_exception_fields,
)
from puripuly_heart.core.lifecycle import (
    LIFECYCLE_SHUTDOWN_PHASE_ORDER,
    LifecycleShutdownPhase,
)
from puripuly_heart.core.messages import ErrorDiagnostics

logger = logging.getLogger(__name__)

ApplicationLifecycleState: TypeAlias = Literal[
    "running",
    "shutting_down",
    "completed",
    "completed_with_failures",
]
ApplicationShutdownCallbackFn: TypeAlias = Callable[
    ["ApplicationShutdownContext"],
    Awaitable[None] | None,
]
ApplicationShutdownDiagnosticsSink: TypeAlias = Callable[
    ["ApplicationShutdownDiagnostic"],
    Awaitable[None] | None,
]

DEFAULT_APPLICATION_SHUTDOWN_CALLBACK_TIMEOUT_SECONDS: Final = 30.0
DEFAULT_APPLICATION_SHUTDOWN_DIAGNOSTIC_TIMEOUT_SECONDS: Final = 1.0
DEFAULT_APPLICATION_SHUTDOWN_TASK_SETTLE_TIMEOUT_SECONDS: Final = 0.05


class ApplicationIntentRejectedError(RuntimeError):
    def __init__(self, intent_name: str, state: ApplicationLifecycleState) -> None:
        self.intent_name = intent_name
        self.state = state
        super().__init__(f"Application intent {intent_name!r} rejected while lifecycle is {state}")


class ApplicationShutdownRegistrationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ApplicationShutdownFailure:
    phase: LifecycleShutdownPhase
    owner_name: str
    callback_name: str
    exception_class: str
    timed_out: bool
    diagnostics: ErrorDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class ApplicationShutdownDiagnostic:
    phase: LifecycleShutdownPhase
    owner_name: str
    callback_name: str
    exception_class: str
    timed_out: bool
    stall_diagnostic: ApplicationShutdownStallDiagnostic | None = None
    diagnostics: ErrorDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class ApplicationShutdownRuntimeState:
    owner_name: str
    generation: int | None = None
    active_native_operations: tuple[str, ...] = ()
    child_states: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ApplicationShutdownStallDiagnostic:
    phase: LifecycleShutdownPhase | None
    active_owner_name: str | None
    active_callback_name: str | None
    runtime_states: tuple[ApplicationShutdownRuntimeState, ...]
    task_await_graphs: Mapping[str, str]
    native_stack_available: bool = False
    coordinator_state: ApplicationLifecycleState = "running"
    coordinator_terminal: bool = False
    coordinator_failure_count: int = 0


@dataclass(frozen=True, slots=True)
class ApplicationLifecycleSnapshot:
    state: ApplicationLifecycleState
    accepting_intents: bool
    phase: LifecycleShutdownPhase | None
    terminal: bool
    failure_count: int
    failures: tuple[ApplicationShutdownFailure, ...]
    phase_history: tuple[LifecycleShutdownPhase, ...]
    outstanding_task_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ApplicationShutdownContext:
    phase: LifecycleShutdownPhase
    failures: tuple[ApplicationShutdownFailure, ...]
    cleanup_exceptions: tuple[BaseException, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class ApplicationShutdownCallback:
    phase: LifecycleShutdownPhase
    owner_name: str
    callback_name: str
    callback: ApplicationShutdownCallbackFn
    timeout_seconds: float | None = DEFAULT_APPLICATION_SHUTDOWN_CALLBACK_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.phase not in LIFECYCLE_SHUTDOWN_PHASE_ORDER:
            raise ValueError(f"Unknown application shutdown phase: {self.phase!r}")
        if not self.owner_name.strip():
            raise ValueError("Application shutdown owner_name must not be empty")
        if not self.callback_name.strip():
            raise ValueError("Application shutdown callback_name must not be empty")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("Application shutdown timeout_seconds must be positive")


@dataclass(frozen=True, slots=True)
class _RecordedFailure:
    summary: ApplicationShutdownFailure
    exception: BaseException = field(repr=False)


class ApplicationShutdownCoordinator:
    owner_name: Final = "ApplicationShutdownCoordinator"

    def __init__(
        self,
        callbacks: Sequence[ApplicationShutdownCallback] = (),
        *,
        diagnostics_sink: ApplicationShutdownDiagnosticsSink | None = None,
        diagnostics_timeout_seconds: float = DEFAULT_APPLICATION_SHUTDOWN_DIAGNOSTIC_TIMEOUT_SECONDS,
        task_settle_timeout_seconds: float = DEFAULT_APPLICATION_SHUTDOWN_TASK_SETTLE_TIMEOUT_SECONDS,
        runtime_state_supplier: (
            Callable[[], Sequence[ApplicationShutdownRuntimeState]] | None
        ) = None,
    ) -> None:
        if diagnostics_timeout_seconds <= 0:
            raise ValueError("Application shutdown diagnostics_timeout_seconds must be positive")
        if task_settle_timeout_seconds <= 0:
            raise ValueError("Application shutdown task_settle_timeout_seconds must be positive")
        self._callbacks = list(callbacks)
        self._diagnostics_sink = diagnostics_sink
        self._diagnostics_timeout_seconds = diagnostics_timeout_seconds
        self._task_settle_timeout_seconds = task_settle_timeout_seconds
        self._runtime_state_supplier = runtime_state_supplier
        self._state: ApplicationLifecycleState = "running"
        self._phase: LifecycleShutdownPhase | None = None
        self._phase_history: list[LifecycleShutdownPhase] = []
        self._failures: list[_RecordedFailure] = []
        self._shutdown_task: asyncio.Task[ApplicationLifecycleSnapshot] | None = None
        self._terminal_exception: BaseException | None = None
        self._timed_out_callback_tasks: set[asyncio.Task[None]] = set()
        self._timed_out_task_owners: dict[
            asyncio.Task[None], ApplicationShutdownCallback | ApplicationShutdownFailure
        ] = {}
        self._shutdown_phases_completed = False
        self._active_callback: ApplicationShutdownCallback | None = None
        self._primary_failure_id: str | None = None
        self._cleanup_settlement_required = False

    @property
    def accepting_intents(self) -> bool:
        return self._state == "running"

    @property
    def is_terminal(self) -> bool:
        return self._state in {"completed", "completed_with_failures"}

    @property
    def snapshot(self) -> ApplicationLifecycleSnapshot:
        return ApplicationLifecycleSnapshot(
            state=self._state,
            accepting_intents=self.accepting_intents,
            phase=self._phase,
            terminal=self.is_terminal,
            failure_count=len(self._failures),
            failures=tuple(failure.summary for failure in self._failures),
            phase_history=tuple(self._phase_history),
            outstanding_task_names=tuple(
                sorted(task.get_name() for task in self._timed_out_callback_tasks)
            ),
        )

    def set_primary_failure(self, diagnostic_id: str) -> None:
        if self._primary_failure_id is None:
            self._primary_failure_id = diagnostic_id

    def admit_intent(self, intent_name: str) -> None:
        if not self.accepting_intents:
            raise ApplicationIntentRejectedError(intent_name, self._state)

    def register_callback(self, callback: ApplicationShutdownCallback) -> None:
        self.register_callbacks((callback,))

    def register_callbacks(
        self,
        callbacks: Sequence[ApplicationShutdownCallback],
        *,
        before_existing: bool = False,
    ) -> None:
        if self._state != "running" or self._shutdown_task is not None:
            raise ApplicationShutdownRegistrationError(
                "Application shutdown callbacks cannot be registered after shutdown begins"
            )
        if before_existing:
            self._callbacks[0:0] = callbacks
        else:
            self._callbacks.extend(callbacks)

    def set_cleanup_settlement_required(self, required: bool) -> None:
        self._cleanup_settlement_required = required

    async def shutdown(self) -> ApplicationLifecycleSnapshot:
        task = self._shutdown_task
        if task is None:
            task = asyncio.create_task(
                self._run_shutdown(),
                name="application-shutdown-coordinator",
            )
            self._shutdown_task = task
        try:
            snapshot = await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        if self._cleanup_settlement_required and self._timed_out_callback_tasks:
            await asyncio.wait(self._timed_out_callback_tasks)
            snapshot = self.snapshot
        if self._terminal_exception is not None:
            raise self._terminal_exception
        return snapshot

    def capture_stall_diagnostic(self) -> ApplicationShutdownStallDiagnostic:
        active = self._active_callback
        task_graphs: dict[str, str] = {}
        try:
            tasks = tuple(asyncio.all_tasks())
        except RuntimeError:
            tasks = ()
        for task in sorted(tasks, key=lambda item: item.get_name()):
            if task.done():
                continue
            try:
                task_graphs[task.get_name()] = asyncio.format_call_graph(task, depth=8)
            except Exception as exc:
                task_graphs[task.get_name()] = f"call_graph_unavailable:{type(exc).__name__}"
        try:
            states = (
                tuple(self._runtime_state_supplier())
                if self._runtime_state_supplier is not None
                else ()
            )
        except Exception as exc:
            states = (
                ApplicationShutdownRuntimeState(
                    owner_name=self.owner_name,
                    active_native_operations=(f"runtime-state-unavailable:{type(exc).__name__}",),
                ),
            )
        return ApplicationShutdownStallDiagnostic(
            phase=self._phase,
            active_owner_name=active.owner_name if active is not None else None,
            active_callback_name=active.callback_name if active is not None else None,
            runtime_states=states,
            task_await_graphs=task_graphs,
            coordinator_state=self._state,
            coordinator_terminal=self.is_terminal,
            coordinator_failure_count=len(self._failures),
        )

    async def _run_shutdown(self) -> ApplicationLifecycleSnapshot:
        self._state = "shutting_down"
        for phase in LIFECYCLE_SHUTDOWN_PHASE_ORDER:
            self._phase = phase
            self._phase_history.append(phase)
            callbacks = tuple(callback for callback in self._callbacks if callback.phase == phase)
            for callback in callbacks:
                await self._run_callback(callback)

        self._phase = None
        self._shutdown_phases_completed = True
        if self._failures:
            self._terminal_exception = _terminal_exception(self._failures)
        self._finalize_if_settled()
        return self.snapshot

    async def _run_callback(self, callback: ApplicationShutdownCallback) -> None:
        context = ApplicationShutdownContext(
            phase=callback.phase,
            failures=tuple(failure.summary for failure in self._failures),
            cleanup_exceptions=tuple(failure.exception for failure in self._failures),
        )
        self._active_callback = callback
        stall_diagnostic: ApplicationShutdownStallDiagnostic | None = None
        try:
            try:
                result = callback.callback(context)
                if not inspect.isawaitable(result):
                    return
                if callback.timeout_seconds is None:
                    await result
                    return
                task = asyncio.create_task(
                    self._await_callback(result),
                    name=(
                        "application-shutdown:"
                        f"{callback.phase}:{callback.owner_name}:{callback.callback_name}"
                    ),
                )
                done, _pending = await asyncio.wait(
                    {task},
                    timeout=callback.timeout_seconds,
                    return_when=asyncio.ALL_COMPLETED,
                )
                if task not in done:
                    stall_diagnostic = self.capture_stall_diagnostic()
                    if self._cleanup_settlement_required:
                        await asyncio.wait({task})
                        settled_failure = self._task_exception(task)
                    else:
                        settled_failure = await self._cancel_and_settle_timed_out_task(
                            task,
                            timeout_seconds=callback.timeout_seconds,
                            owner=callback,
                        )
                    raise TimeoutError(
                        "Application shutdown callback exceeded its coordinator deadline"
                    ) from settled_failure
                await task
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                diagnostics = exception_diagnostics(
                    exc,
                    component="application_shutdown",
                    operation=callback.phase,
                    code=(
                        "application_shutdown_timeout"
                        if isinstance(exc, TimeoutError)
                        else "application_shutdown_failed"
                    ),
                    fields={
                        "phase": callback.phase,
                        "owner_name": callback.owner_name,
                        "callback_name": callback.callback_name,
                        "timed_out": isinstance(exc, TimeoutError),
                        "abandoned": bool(self._timed_out_callback_tasks),
                        "cleanup_confirmed": False,
                    },
                )
                diagnostics = replace(
                    diagnostics,
                    cause_id=self._primary_failure_id
                    or (
                        self._failures[0].summary.diagnostics.diagnostic_id
                        if self._failures and self._failures[0].summary.diagnostics is not None
                        else None
                    ),
                )
                failure = _RecordedFailure(
                    summary=ApplicationShutdownFailure(
                        phase=callback.phase,
                        owner_name=callback.owner_name,
                        callback_name=callback.callback_name,
                        exception_class=type(exc).__name__,
                        timed_out=isinstance(exc, TimeoutError),
                        diagnostics=diagnostics,
                    ),
                    exception=exc,
                )
                self._failures.append(failure)
                if stall_diagnostic is not None:
                    stall_diagnostic = replace(
                        stall_diagnostic,
                        coordinator_state=self._state,
                        coordinator_terminal=self.is_terminal,
                        coordinator_failure_count=len(self._failures),
                    )
                await self._emit_diagnostic(
                    failure.summary,
                    stall_diagnostic=stall_diagnostic,
                )
        finally:
            self._active_callback = None

    async def _await_callback(self, result: Awaitable[None]) -> None:
        await result

    async def _cancel_and_settle_timed_out_task(
        self,
        task: asyncio.Task[None],
        *,
        timeout_seconds: float,
        owner: ApplicationShutdownCallback | ApplicationShutdownFailure,
    ) -> BaseException | None:
        settle_timeout = min(self._task_settle_timeout_seconds, timeout_seconds)
        for _attempt in range(2):
            task.cancel()
            done, _pending = await asyncio.wait(
                {task},
                timeout=settle_timeout,
                return_when=asyncio.ALL_COMPLETED,
            )
            if task in done:
                return self._task_exception(task)
        self._timed_out_callback_tasks.add(task)
        self._timed_out_task_owners[task] = owner
        task.add_done_callback(self._on_timed_out_callback_done)

    def _on_timed_out_callback_done(self, task: asyncio.Task[None]) -> None:
        self._timed_out_callback_tasks.discard(task)
        owner = self._timed_out_task_owners.pop(task)
        exception = self._task_exception(task)
        if exception is not None:
            diagnostics = exception_diagnostics(
                exception,
                component="application_shutdown",
                operation=owner.phase,
                code=(
                    "application_shutdown_diagnostic_delivery_failed"
                    if owner.callback_name == "emit_diagnostic"
                    else "application_shutdown_failed"
                ),
                fields={"phase": owner.phase, "cleanup_confirmed": False},
            )
            primary = next(
                (
                    failure.summary.diagnostics
                    for failure in self._failures
                    if failure.summary.phase == owner.phase
                    and failure.summary.owner_name == owner.owner_name
                    and failure.summary.callback_name == owner.callback_name
                    and failure.summary.timed_out
                ),
                None,
            )
            diagnostics = replace(
                diagnostics, cause_id=primary.diagnostic_id if primary is not None else None
            )
            self._failures.append(
                _RecordedFailure(
                    ApplicationShutdownFailure(
                        owner.phase,
                        owner.owner_name,
                        owner.callback_name,
                        type(exception).__name__,
                        False,
                        diagnostics,
                    ),
                    exception,
                )
            )
            self._terminal_exception = _terminal_exception(self._failures)
            emit_failure(logger, diagnostics, severity="warning", disposition="degraded")
        self._finalize_if_settled()

    @staticmethod
    def _task_exception(task: asyncio.Task[None]) -> BaseException | None:
        return None if task.cancelled() else task.exception()

    def _finalize_if_settled(self) -> None:
        if not self._shutdown_phases_completed or self._timed_out_callback_tasks:
            return
        self._state = "completed_with_failures" if self._failures else "completed"

    async def _emit_diagnostic(
        self,
        failure: ApplicationShutdownFailure,
        *,
        stall_diagnostic: ApplicationShutdownStallDiagnostic | None = None,
    ) -> None:
        if failure.diagnostics is not None:
            emit_failure(logger, failure.diagnostics, stage=failure.phase)
        if self._diagnostics_sink is None:
            return
        diagnostic = ApplicationShutdownDiagnostic(
            phase=failure.phase,
            owner_name=failure.owner_name,
            callback_name=failure.callback_name,
            exception_class=failure.exception_class,
            timed_out=failure.timed_out,
            stall_diagnostic=stall_diagnostic,
            diagnostics=failure.diagnostics,
        )
        try:
            result = self._diagnostics_sink(diagnostic)
            if inspect.isawaitable(result):
                task = asyncio.create_task(
                    self._await_callback(result),
                    name="application-shutdown:emit-diagnostic",
                )
                done, _pending = await asyncio.wait(
                    {task},
                    timeout=self._diagnostics_timeout_seconds,
                    return_when=asyncio.ALL_COMPLETED,
                )
                if task not in done:
                    settled_failure = await self._cancel_and_settle_timed_out_task(
                        task,
                        timeout_seconds=self._diagnostics_timeout_seconds,
                        owner=replace(
                            failure, owner_name=self.owner_name, callback_name="emit_diagnostic"
                        ),
                    )
                    raise TimeoutError(
                        "Application shutdown diagnostic delivery exceeded its coordinator deadline"
                    ) from settled_failure
                await task
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            secondary = ErrorDiagnostics(
                component="application_shutdown",
                operation=failure.phase,
                code="application_shutdown_diagnostic_delivery_failed",
                category="lifecycle",
                visibility="basic",
                content_policy="metadata_only",
                status_code=None,
                retry_after_ms=None,
                fields={
                    "phase": failure.phase,
                    "notification_delivered": False,
                    "timed_out": isinstance(exc, TimeoutError),
                    **safe_exception_fields(exc),
                },
                cause_id=failure.diagnostics.diagnostic_id if failure.diagnostics else None,
            )
            self._failures.append(
                _RecordedFailure(
                    summary=ApplicationShutdownFailure(
                        phase=failure.phase,
                        owner_name=self.owner_name,
                        callback_name="emit_diagnostic",
                        exception_class=type(exc).__name__,
                        timed_out=isinstance(exc, TimeoutError),
                        diagnostics=secondary,
                    ),
                    exception=exc,
                )
            )
            emit_failure(logger, secondary, severity="warning", disposition="degraded")


def application_shutdown_callback(
    *,
    phase: LifecycleShutdownPhase,
    owner_name: str,
    callback_name: str,
    callback: Callable[[], Awaitable[None] | None],
    timeout_seconds: float | None = DEFAULT_APPLICATION_SHUTDOWN_CALLBACK_TIMEOUT_SECONDS,
) -> ApplicationShutdownCallback:
    def invoke(_context: ApplicationShutdownContext) -> Awaitable[None] | None:
        return callback()

    return ApplicationShutdownCallback(
        phase=phase,
        owner_name=owner_name,
        callback_name=callback_name,
        callback=invoke,
        timeout_seconds=timeout_seconds,
    )


def _terminal_exception(failures: Sequence[_RecordedFailure]) -> BaseException:
    exceptions = [failure.exception for failure in failures]
    if len(exceptions) == 1:
        return exceptions[0]
    message = "Application shutdown completed with cleanup failures"
    if all(isinstance(exception, Exception) for exception in exceptions):
        return ExceptionGroup(
            message, [exception for exception in exceptions if isinstance(exception, Exception)]
        )
    return BaseExceptionGroup(message, exceptions)


__all__ = [
    "ApplicationIntentRejectedError",
    "ApplicationLifecycleSnapshot",
    "ApplicationLifecycleState",
    "ApplicationShutdownCallback",
    "ApplicationShutdownContext",
    "ApplicationShutdownCoordinator",
    "ApplicationShutdownDiagnostic",
    "ApplicationShutdownRuntimeState",
    "ApplicationShutdownStallDiagnostic",
    "ApplicationShutdownFailure",
    "ApplicationShutdownRegistrationError",
    "DEFAULT_APPLICATION_SHUTDOWN_CALLBACK_TIMEOUT_SECONDS",
    "DEFAULT_APPLICATION_SHUTDOWN_DIAGNOSTIC_TIMEOUT_SECONDS",
    "DEFAULT_APPLICATION_SHUTDOWN_TASK_SETTLE_TIMEOUT_SECONDS",
    "application_shutdown_callback",
]
