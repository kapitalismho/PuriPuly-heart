from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

from puripuly_heart.core.stt.backend import scoped_event_for_delivery

ProviderEventHandler = Callable[[object], Awaitable[None]]
ProviderExceptionHandler = Callable[[Exception], Awaitable[None] | None]
ProviderStateChanged = Callable[["ProviderRuntimeHandle"], None]
logger = logging.getLogger(__name__)


class ProviderResourceQuarantinedError(RuntimeError):
    code = "provider_resource_quarantined"

    def __init__(self, owners: list[object]) -> None:
        super().__init__(self.code)
        self.cleanup_debt = sum(int(getattr(owner, "cleanup_debt", 0)) for owner in owners)
        self.owner_count = len(owners)


class ProviderRuntimeHandle:
    """Owns one provider resource and its optional provider event loop task."""

    resource_fields = (
        "provider",
        "event_task",
        "idle_release_task",
        "retained_scoped_providers",
        "generation",
        "provider_uses",
    )
    max_retained_scoped_providers = 9
    toggle_off_policy = (
        "STT toggle-off drains final transcript by awaiting provider.close() before "
        "keeping provider event ingress active for later toggle-on; configured idle release, "
        "app shutdown, and replacement use backend close."
    )
    shutdown_policy = (
        "stop ingress, cancel the provider event task, await provider.close(), then close "
        "backend-level resources when the provider exposes them"
    )
    late_callback_rule = "provider event generation rejects stale STT callbacks"

    def __init__(
        self,
        *,
        name: str,
        provider: object | None = None,
        event_handler: ProviderEventHandler | None = None,
        retired_event_handler: ProviderEventHandler | None = None,
        exception_handler: ProviderExceptionHandler | None = None,
        state_changed: ProviderStateChanged | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._name = name
        self._provider = provider
        self._event_handler = event_handler
        self._retired_event_handler = retired_event_handler
        self._exception_handler = exception_handler
        self._state_changed = state_changed
        self._sleep = sleep
        self._event_task: asyncio.Task[None] | None = None
        self._idle_release_task: asyncio.Task[None] | None = None
        self._generation = 0
        self._running = False
        self._closed = False
        self._retired_providers: list[object] = []
        self._draining_event_tasks: list[tuple[object, asyncio.Task[None]]] = []
        self._retained_scoped_providers: list[object] = []
        self._retirement_tasks: set[asyncio.Task[None]] = set()
        self._pending_handoff: tuple[object, bool, asyncio.Future[object | None]] | None = None
        self._provider_uses: dict[int, tuple[int, asyncio.Event]] = {}
        self._lock = asyncio.Lock()

    @property
    def owner_name(self) -> str:
        return f"ProviderRuntimeHandle:{self._name}"

    @property
    def provider(self) -> object | None:
        return self._provider

    @property
    def event_task(self) -> asyncio.Task[None] | None:
        return self._event_task

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def has_resources(self) -> bool:
        return (
            self._provider is not None
            or self._event_task is not None
            or self._idle_release_task is not None
            or bool(self._retired_providers)
            or bool(self._draining_event_tasks)
            or bool(self._retirement_tasks)
            or bool(self._retained_scoped_providers)
            or self._pending_handoff is not None
            or bool(self._provider_uses)
        )

    @property
    def retained_scoped_providers(self) -> tuple[object, ...]:
        return tuple(self._retained_scoped_providers)

    def current_provider_generation(self) -> tuple[object | None, int]:
        """Capture the current provider identity and generation for an in-flight call."""

        return self._provider, self._generation

    def is_current_provider_generation(self, *, provider: object, generation: int) -> bool:
        """Return whether a captured provider/generation is still current."""

        return generation == self._generation and provider is self._provider and not self._closed

    @contextmanager
    def retain_current_provider(self) -> Iterator[tuple[object | None, int]]:
        provider, generation = self.current_provider_generation()
        if provider is None or self._closed:
            yield None, generation
            return
        key = id(provider)
        use = self._provider_uses.get(key)
        count, settled = use if use is not None else (0, asyncio.Event())
        self._provider_uses[key] = count + 1, settled
        try:
            yield provider, generation
        finally:
            count, settled = self._provider_uses[key]
            if count == 1:
                self._provider_uses.pop(key)
                settled.set()
            else:
                self._provider_uses[key] = count - 1, settled

    def lifecycle_owner_snapshot(self) -> dict[str, object]:
        return {
            "owner": self.owner_name,
            "resource_fields": self.resource_fields,
            "stop_ingress": "detach from channel owner/runtime coordinator",
            "toggle_off_policy": self.toggle_off_policy,
            "shutdown_policy": self.shutdown_policy,
            "late_callback_rule": self.late_callback_rule,
            "pending_handoff": self._pending_handoff is not None,
            "retained_scoped_provider_count": len(self._retained_scoped_providers),
            "retiring_provider_count": len(self._retirement_tasks),
        }

    def attach_provider_reference(self, provider: object | None) -> None:
        """Synchronize a compatibility field assignment without closing resources."""

        if self._is_qwen_provider(provider):
            owners = self._qwen_cleanup_owners(
                include_current=provider is not self._provider,
                settings_scope=getattr(provider, "scoped_settings_scope", None),
            )
            if owners:
                raise ProviderResourceQuarantinedError(owners)
        self._provider = provider
        self._closed = False
        self._notify_state_changed()

    async def start(self) -> None:
        async with self._lock:
            if self._is_qwen_provider(self._provider):
                await self._reclaim_qwen_resources_locked(
                    include_current=False,
                    settings_scope=getattr(self._provider, "scoped_settings_scope", None),
                )
            await self._cancel_idle_release_task()
            self._running = True
            self._closed = False
            self._bind_scoped_event_sink(self._provider, self._generation)
            self._start_event_loop_if_needed()

    async def start_if_provider(self, expected_provider: object) -> bool:
        async with self._lock:
            if self._provider is not expected_provider:
                return False
            if self._is_qwen_provider(expected_provider):
                await self._reclaim_qwen_resources_locked(
                    include_current=False,
                    settings_scope=getattr(expected_provider, "scoped_settings_scope", None),
                )
            await self._cancel_idle_release_task()
            self._running = True
            self._closed = False
            self._bind_scoped_event_sink(self._provider, self._generation)
            self._start_event_loop_if_needed()
            return True

    async def replace_provider(
        self,
        provider: object | None,
        *,
        start: bool,
        authorize_publication: Callable[[], None] | None = None,
    ) -> object | None:
        """Replace the provider; authorize the caller-owned candidate immediately before assignment."""

        async with self._lock:
            if self._is_qwen_provider(provider):
                await self._reclaim_qwen_resources_locked(
                    include_current=provider is not self._provider,
                    settings_scope=getattr(provider, "scoped_settings_scope", None),
                )
            await self._cancel_idle_release_task()
            old_provider = self._provider
            if authorize_publication is None:
                self._generation += 1
            await self._cancel_event_task()
            if authorize_publication is not None:
                authorize_publication()
                self._generation += 1
            self._provider = provider
            self._closed = False
            self._bind_scoped_event_sink(provider, self._generation)
            self._notify_state_changed()
            if start:
                self._running = True
                self._start_event_loop_if_needed()
            if old_provider is not None and old_provider is not provider:
                if self._should_retain_for_scoped_dispatch(old_provider):
                    self._retain_scoped_provider(old_provider)
                else:
                    try:
                        await self._close_provider_for_shutdown(old_provider)
                    except Exception, asyncio.CancelledError:
                        self._retain_retired_provider(old_provider)
                        raise
            return old_provider

    async def handoff_provider_at_boundary(
        self,
        provider: object,
        *,
        start: bool,
    ) -> object | None:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[object | None] = loop.create_future()
        superseded: object | None = None
        async with self._lock:
            if self._is_qwen_provider(provider):
                await self._reclaim_qwen_resources_locked(
                    settings_scope=getattr(provider, "scoped_settings_scope", None)
                )
            await self._cancel_idle_release_task()
            pending = self._pending_handoff
            if pending is not None:
                superseded, _pending_start, pending_future = pending
                if not pending_future.done():
                    pending_future.set_exception(RuntimeError("provider handoff superseded"))
            self._pending_handoff = (provider, start, future)
            current = self._provider
            boundary_open = current is None or bool(
                getattr(current, "is_at_utterance_boundary", True)
            )
            if boundary_open:
                self._commit_pending_handoff_locked()
        if superseded is not None and superseded is not provider:
            self._schedule_provider_retirement(superseded, event_task=None)
        return await asyncio.shield(future)

    async def commit_pending_handoff(self) -> object | None:
        async with self._lock:
            return self._commit_pending_handoff_locked()

    async def cancel_pending_handoff(self, provider: object) -> bool:
        async with self._lock:
            pending = self._pending_handoff
            if pending is None or pending[0] is not provider:
                return False
            _pending_provider, _start, future = pending
            self._pending_handoff = None
            if not future.done():
                future.cancel()
            return True

    def _commit_pending_handoff_locked(self) -> object | None:
        pending = self._pending_handoff
        if pending is None:
            return None
        provider, start, future = pending
        if self._is_qwen_provider(provider):
            owners = self._qwen_cleanup_owners(
                include_current=True,
                settings_scope=getattr(provider, "scoped_settings_scope", None),
            )
            if owners:
                self._pending_handoff = None
                if not future.done():
                    future.set_exception(ProviderResourceQuarantinedError(owners))
                return None
        old_provider = self._provider
        old_event_task = self._event_task
        retain_scoped = (
            old_provider is not None
            and old_provider is not provider
            and self._should_retain_for_scoped_dispatch(old_provider)
        )
        self._pending_handoff = None
        self._generation += 1
        self._event_task = None
        if (
            old_provider is not None
            and old_provider is not provider
            and old_event_task is not None
            and not retain_scoped
        ):
            self._draining_event_tasks.append((old_provider, old_event_task))
        if retain_scoped and old_provider is not None:
            self._retain_scoped_provider(old_provider)
        self._provider = provider
        self._closed = False
        self._running = bool(start)
        self._bind_scoped_event_sink(provider, self._generation)
        self._notify_state_changed()
        if start:
            self._start_event_loop_if_needed()
        if old_provider is not None and old_provider is not provider and not retain_scoped:
            self._schedule_provider_retirement(old_provider, event_task=old_event_task)
        if not future.done():
            future.set_result(old_provider)
        return old_provider

    async def drain_for_toggle_off(self, *, release_backend_after: float | None = None) -> None:
        async with self._lock:
            if release_backend_after is None:
                await self._cancel_idle_release_task()
            provider = self._provider
            if provider is not None:
                await _call_async_method(provider, "close")
            self._start_event_loop_if_needed()
            if (
                provider is not None
                and release_backend_after is not None
                and self._idle_release_task is None
            ):
                self._schedule_idle_release_locked(provider, release_backend_after)

    async def schedule_idle_release(self, *, release_backend_after: float) -> None:
        async with self._lock:
            provider = self._provider
            if provider is not None and self._idle_release_task is None:
                self._schedule_idle_release_locked(provider, release_backend_after)

    async def retire_retained_scoped_provider(self, provider: object) -> bool:
        async with self._lock:
            if not any(candidate is provider for candidate in self._retained_scoped_providers):
                return False
        wait_for_ingress = getattr(provider, "wait_for_event_ingress_drain", None)
        if callable(wait_for_ingress):
            result = wait_for_ingress()
            if inspect.isawaitable(result):
                await result
        await self._close_provider_for_shutdown(provider)
        if bool(getattr(provider, "cleanup_debt", 0)):
            return False
        async with self._lock:
            if not any(candidate is provider for candidate in self._retained_scoped_providers):
                return False
            self._retained_scoped_providers = [
                candidate
                for candidate in self._retained_scoped_providers
                if candidate is not provider
            ]
        return True

    async def retire_for_dormant_reuse(self, provider: object) -> None:
        async with self._lock:
            if self._provider is not provider:
                return
            self._running = False
            self._generation += 1
            await self._cancel_event_task()
            abort = getattr(provider, "abort_for_toggle_off", None)
            if callable(abort):
                result = abort()
                if inspect.isawaitable(result):
                    await result
            else:
                await _call_async_method(provider, "close")
            await _call_async_method(provider, "discard_pending_events")

    async def stop_ingress(self) -> None:
        async with self._lock:
            self._running = False
            self._generation += 1
            await self._cancel_event_task()

    async def abort_and_release(self) -> None:
        async with self._lock:
            self._running = False
            self._generation += 1
            await self._cancel_idle_release_task()
            await self._cancel_event_task()
            failures: list[Exception] = []
            pending = self._pending_handoff
            self._pending_handoff = None
            if pending is not None:
                pending_provider, _pending_start, pending_future = pending
                if not pending_future.done():
                    pending_future.set_result(None)
                try:
                    await self._close_provider_for_shutdown(pending_provider)
                except Exception as exc:
                    failures.append(exc)
                    self._retain_retired_provider(pending_provider)

            provider = self._provider
            if provider is not None:
                provider_failed = False
                abort = getattr(provider, "abort_for_toggle_off", None)
                if callable(abort):
                    try:
                        result = abort()
                        if inspect.isawaitable(result):
                            await result
                    except Exception as exc:
                        failures.append(exc)
                        provider_failed = True
                try:
                    await self._close_provider_for_shutdown(provider)
                except Exception as exc:
                    failures.append(exc)
                    provider_failed = True
                self._provider = None
                if provider_failed:
                    self._retain_retired_provider(provider)
                self._notify_state_changed()
                logger.info(
                    "%s toggle-off release provider=%s backend_released=%s failures=%s",
                    self.owner_name,
                    type(provider).__name__,
                    not provider_failed,
                    len(failures),
                )
            failures.extend(await self._close_retained_scoped_providers())
            _raise_close_failures(failures, f"{self.owner_name} toggle-off release failed")

    async def close(self) -> None:
        async with self._lock:
            if self._closed and not self.has_resources:
                return
            self._closed = True
            self._running = False
            self._generation += 1
            await self._cancel_idle_release_task()
            await self._cancel_event_task()
            failures: list[Exception] = []
            pending = self._pending_handoff
            self._pending_handoff = None
            if pending is not None:
                pending_provider, _pending_start, pending_future = pending
                if not pending_future.done():
                    pending_future.set_result(None)
                try:
                    await self._close_provider_for_shutdown(pending_provider)
                except Exception as exc:
                    failures.append(exc)
            provider = self._provider
            if provider is not None:
                try:
                    await self._close_provider_for_shutdown(provider)
                except Exception as exc:
                    failures.append(exc)
                else:
                    if self._provider is provider:
                        self._provider = None
                        self._notify_state_changed()
            failures.extend(await self._close_retained_scoped_providers())
            failures.extend(await self._close_retired_providers())
            retirement_tasks = tuple(self._retirement_tasks)
        if retirement_tasks:
            results = await asyncio.gather(*retirement_tasks, return_exceptions=True)
            failures.extend(result for result in results if isinstance(result, Exception))
        async with self._lock:
            draining_tasks = tuple(task for _provider, task in self._draining_event_tasks)
            self._draining_event_tasks.clear()
        for task in draining_tasks:
            if not task.done():
                task.cancel()
        if draining_tasks:
            await asyncio.gather(*draining_tasks, return_exceptions=True)
        async with self._lock:
            _raise_close_failures(failures, f"{self.owner_name} provider close failed")

    def _bind_scoped_event_sink(self, provider: object | None, generation: int) -> None:
        if provider is None:
            return
        bind = getattr(provider, "bind_event_sink", None)
        if not callable(bind):
            return

        async def dispatch(event: object) -> None:
            event = scoped_event_for_delivery(event)
            if event is None:
                return
            handler = self._event_handler_for(provider=provider, generation=generation)
            if handler is not None:
                await handler(event)

        bind(dispatch)

    def _start_event_loop_if_needed(self) -> None:
        if not self._running or self._event_handler is None or self._provider is None:
            self._notify_state_changed()
            return
        if not callable(getattr(self._provider, "events", None)):
            self._notify_state_changed()
            return
        if self._event_task is not None and not self._event_task.done():
            self._notify_state_changed()
            return
        generation = self._generation
        provider = self._provider
        self._event_task = self._create_task(
            self._run_event_loop(provider=provider, generation=generation),
            task_name="events",
        )
        self._event_task.add_done_callback(self._on_event_task_done)
        self._notify_state_changed()

    async def _run_event_loop(self, *, provider: object, generation: int) -> None:
        try:
            async for event in provider.events():
                handler = self._event_handler_for(provider=provider, generation=generation)
                if handler is None:
                    continue
                await handler(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._exception_handler is not None:
                result = self._exception_handler(exc)
                if inspect.isawaitable(result):
                    await result
            raise

    def _event_handler_for(
        self,
        *,
        provider: object,
        generation: int,
    ) -> ProviderEventHandler | None:
        if not self._running:
            return None
        if self.is_current_provider_generation(provider=provider, generation=generation):
            return self._event_handler
        if any(candidate is provider for candidate in self._retained_scoped_providers):
            return self._event_handler
        if self._is_draining_provider(provider):
            return self._retired_event_handler
        return None

    def _is_draining_provider(self, provider: object) -> bool:
        return any(candidate is provider for candidate, _task in self._draining_event_tasks)

    async def _cancel_event_task(self) -> None:
        task = self._event_task
        if task is None:
            self._notify_state_changed()
            return
        self._event_task = None
        self._notify_state_changed()
        if task is asyncio.current_task():
            return
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _release_dormant_provider_after(
        self,
        *,
        provider: object,
        generation: int,
        delay_seconds: float,
    ) -> None:
        await self._sleep(delay_seconds)
        async with self._lock:
            if provider is not self._provider or generation != self._generation or self._closed:
                return
            self._running = False
            self._generation += 1
            await self._cancel_event_task()
            try:
                await self._close_provider_for_shutdown(provider)
            except Exception as exc:
                if self._provider is provider:
                    self._provider = None
                    self._retain_retired_provider(provider)
                    self._notify_state_changed()
                if self._exception_handler is not None:
                    result = self._exception_handler(exc)
                    if inspect.isawaitable(result):
                        await result
                return
            if self._provider is provider:
                self._provider = None
                self._notify_state_changed()

    def _schedule_idle_release_locked(self, provider: object, delay_seconds: float) -> None:
        self._idle_release_task = self._create_task(
            self._release_dormant_provider_after(
                provider=provider,
                generation=self._generation,
                delay_seconds=delay_seconds,
            ),
            task_name="idle-release",
        )
        self._idle_release_task.add_done_callback(self._on_idle_release_task_done)

    async def _cancel_idle_release_task(self) -> None:
        task = self._idle_release_task
        if task is None:
            return
        self._idle_release_task = None
        if task is asyncio.current_task():
            return
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def _on_idle_release_task_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()
        if self._idle_release_task is task:
            self._idle_release_task = None
        self._notify_state_changed()

    def _create_task(self, coroutine: Awaitable[None], *, task_name: str) -> asyncio.Task[None]:
        return asyncio.create_task(coroutine, name=f"{self.owner_name}:{task_name}")

    def _on_event_task_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            try:
                task.exception()
            except asyncio.CancelledError:
                pass
        if self._event_task is task:
            self._event_task = None
            self._notify_state_changed()

    async def _close_provider_for_shutdown(self, provider: object | None) -> None:
        if provider is None:
            return
        use = self._provider_uses.get(id(provider))
        if use is not None:
            await use[1].wait()
        close_backend = getattr(provider, "close_backend", None)
        if callable(close_backend):
            result = close_backend()
            if inspect.isawaitable(result):
                await result
            return
        await _call_async_method(provider, "close")

    def _schedule_provider_retirement(
        self,
        provider: object,
        *,
        event_task: asyncio.Task[None] | None,
    ) -> None:
        if self._is_qwen_provider(provider):
            self._retain_retired_provider(provider)
        task = self._create_task(
            self._retire_handed_off_provider(provider, event_task=event_task),
            task_name="retire-provider",
        )
        self._retirement_tasks.add(task)
        task.add_done_callback(self._on_retirement_task_done)

    async def _retire_handed_off_provider(
        self,
        provider: object,
        *,
        event_task: asyncio.Task[None] | None,
    ) -> None:
        try:
            await _call_async_method(provider, "close")
            wait_for_ingress = getattr(provider, "wait_for_event_ingress_drain", None)
            if callable(wait_for_ingress) and event_task is not None and not event_task.done():
                result = wait_for_ingress()
                if inspect.isawaitable(result):
                    await result
        except Exception:
            if self._is_qwen_provider(provider):
                self._retain_retired_provider(provider)
            raise
        finally:
            if event_task is not None and not event_task.done():
                event_task.cancel()
                await asyncio.gather(event_task, return_exceptions=True)
            self._draining_event_tasks = [
                entry for entry in self._draining_event_tasks if entry[0] is not provider
            ]
        try:
            await self._close_provider_for_shutdown(provider)
        except Exception:
            if self._is_qwen_provider(provider):
                self._retain_retired_provider(provider)
            raise
        if self._is_qwen_provider(provider) and not bool(getattr(provider, "cleanup_debt", 0)):
            self._retired_providers = [
                candidate for candidate in self._retired_providers if candidate is not provider
            ]

    @staticmethod
    def _should_retain_for_scoped_dispatch(provider: object) -> bool:
        return bool(getattr(provider, "retain_for_scoped_dispatch", False))

    def _retain_scoped_provider(self, provider: object) -> None:
        if any(candidate is provider for candidate in self._retained_scoped_providers):
            return
        self._retained_scoped_providers.append(provider)
        while len(self._retained_scoped_providers) > self.max_retained_scoped_providers:
            expired = self._retained_scoped_providers.pop(0)
            self._schedule_provider_retirement(expired, event_task=None)

    async def _close_retained_scoped_providers(self) -> list[Exception]:
        failures: list[Exception] = []
        retained = tuple(self._retained_scoped_providers)
        self._retained_scoped_providers.clear()
        for provider in retained:
            try:
                await self._close_provider_for_shutdown(provider)
            except Exception as exc:
                failures.append(exc)
                self._retain_retired_provider(provider)
        return failures

    def _on_retirement_task_done(self, task: asyncio.Task[None]) -> None:
        self._retirement_tasks.discard(task)
        if task.cancelled():
            return
        try:
            task.result()
        except Exception:
            pass
        self._notify_state_changed()

    def _retain_retired_provider(self, provider: object) -> None:
        if provider is self._provider:
            return
        if any(retired_provider is provider for retired_provider in self._retired_providers):
            return
        self._retired_providers.append(provider)

    @staticmethod
    def _is_qwen_provider(provider: object | None) -> bool:
        scope = getattr(provider, "scoped_settings_scope", None)
        return bool(scope and scope[0] == "qwen_audio")

    def _qwen_cleanup_owners(
        self,
        *,
        include_current: bool,
        settings_scope: tuple[object, ...] | None = None,
        admitted_provider: object | None = None,
    ) -> list[object]:
        owners = [
            provider for provider in self._retired_providers if self._is_qwen_provider(provider)
        ]
        candidates = list(self._retained_scoped_providers)
        if include_current and self._provider is not None:
            candidates.append(self._provider)
        for provider in candidates:
            if (
                self._is_qwen_provider(provider)
                and provider is not admitted_provider
                and (
                    bool(getattr(provider, "cleanup_debt", 0))
                    or getattr(provider, "scoped_settings_scope", None) != settings_scope
                )
                and not any(owner is provider for owner in owners)
            ):
                owners.append(provider)
        return owners

    async def reclaim_qwen_resources(
        self,
        *,
        settings_scope: tuple[object, ...] | None = None,
        admitted_provider: object | None = None,
    ) -> None:
        async with self._lock:
            await self._reclaim_qwen_resources_locked(
                settings_scope=settings_scope, admitted_provider=admitted_provider
            )

    async def _reclaim_qwen_resources_locked(
        self,
        *,
        include_current: bool = True,
        settings_scope: tuple[object, ...] | None = None,
        admitted_provider: object | None = None,
    ) -> None:
        owners = self._qwen_cleanup_owners(
            include_current=include_current,
            settings_scope=settings_scope,
            admitted_provider=admitted_provider,
        )
        for provider in owners:
            try:
                await self._close_provider_for_shutdown(provider)
            except Exception as exc:
                raise ProviderResourceQuarantinedError(
                    self._qwen_cleanup_owners(
                        include_current=include_current,
                        settings_scope=settings_scope,
                        admitted_provider=admitted_provider,
                    )
                ) from exc
            if bool(getattr(provider, "cleanup_debt", 0)):
                raise ProviderResourceQuarantinedError(
                    self._qwen_cleanup_owners(
                        include_current=include_current,
                        settings_scope=settings_scope,
                        admitted_provider=admitted_provider,
                    )
                )
            self._retired_providers = [
                candidate for candidate in self._retired_providers if candidate is not provider
            ]
            self._retained_scoped_providers = [
                candidate
                for candidate in self._retained_scoped_providers
                if candidate is not provider
            ]
        if owners:
            self._notify_state_changed()

    async def _close_retired_providers(self) -> list[Exception]:
        failures: list[Exception] = []
        still_retired: list[object] = []
        for provider in self._retired_providers:
            try:
                await self._close_provider_for_shutdown(provider)
            except Exception as exc:
                failures.append(exc)
                still_retired.append(provider)
        self._retired_providers = still_retired
        return failures

    def _notify_state_changed(self) -> None:
        if self._state_changed is not None:
            self._state_changed(self)


async def _call_async_method(resource: object, method_name: str) -> None:
    method = getattr(resource, method_name, None)
    if not callable(method):
        return
    result: Any = method()
    if inspect.isawaitable(result):
        await result


def _raise_close_failures(failures: list[Exception], message: str) -> None:
    if not failures:
        return
    if len(failures) == 1:
        raise failures[0]
    raise ExceptionGroup(message, failures)


__all__ = ["ProviderRuntimeHandle"]
