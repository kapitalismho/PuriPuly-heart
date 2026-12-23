"""UI-independent app-active-day reporting flow."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

APP_ACTIVE_DAY_RETRY_DELAY_S = 60.0


class TelemetryReportingOwner:
    """Owns app-active-day reporting semantics.

    Ports are injected callables so the flows are testable without a UI:
    - ``application``: record_app_active_day
    - ``run_background``: schedules a coroutine factory as a page-owned task
    - ``queue_settings_mutation``: enqueues a task factory onto the ordered
      settings-mutation queue (single worker, no reentrancy)
    - ``is_shutting_down``: returns True once shutdown ingress froze
    - ``clock``/``sleep``: time control (defaults: UTC now / asyncio.sleep)
    """

    def __init__(
        self,
        application: Any,
        *,
        run_background: Callable[..., object],
        queue_settings_mutation: Callable[[Callable[[], Awaitable[None]]], None],
        is_shutting_down: Callable[[], bool] | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._application = application
        self._run_background = run_background
        self._queue_settings_mutation = queue_settings_mutation
        self._is_shutting_down = is_shutting_down or (lambda: False)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep or asyncio.sleep
        self._retry_task_handle: object | None = None

    def schedule_app_active_day_report(self) -> None:
        active_date_utc = self._clock().date().isoformat()

        async def _send() -> None:
            result = await self._application.record_app_active_day(active_date_utc)
            if getattr(result, "status", None) == "send_failed":
                self._schedule_app_active_day_retry(active_date_utc)

        self._queue_settings_mutation(_send)

    def _schedule_app_active_day_retry(self, active_date_utc: str) -> None:
        existing = self._retry_task_handle
        still_running = getattr(existing, "done", None)
        if existing is not None and callable(still_running) and not still_running():
            return
        if self._is_shutting_down():
            return

        handle = None

        async def _retry_after_delay() -> None:
            try:
                await self._sleep(APP_ACTIVE_DAY_RETRY_DELAY_S)
                if self._is_shutting_down():
                    return
                if self._clock().date().isoformat() != active_date_utc:
                    return

                async def _retry() -> None:
                    if self._is_shutting_down():
                        return
                    if self._clock().date().isoformat() != active_date_utc:
                        return
                    await self._application.record_app_active_day(active_date_utc)

                self._queue_settings_mutation(_retry)
            finally:
                if self._retry_task_handle is handle:
                    self._retry_task_handle = None

        handle = self._run_background(_retry_after_delay)
        self._retry_task_handle = handle
