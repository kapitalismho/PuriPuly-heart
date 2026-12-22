from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import TypeVar

import numpy as np

from puripuly_heart.core.diagnostics import emit_failure
from puripuly_heart.core.error_messages import stt_failure_report
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import run_owned_thread_call as _run_owned_thread_call
from puripuly_heart.providers.stt.local_continuation import LocalJoinedAudio

DEFAULT_LOCAL_DECODE_BACKLOG_WARN_SIZE = 8
logger = logging.getLogger(__name__)
_ThreadResultT = TypeVar("_ThreadResultT")


async def run_owned_thread_call(
    operation: Callable[[], _ThreadResultT],
) -> _ThreadResultT:
    return await _run_owned_thread_call(operation)


@dataclass(frozen=True, slots=True)
class LocalDecodeJob:
    sequence: int
    samples_f32: np.ndarray
    audio_ms: float
    speech_end_at: float
    joined: LocalJoinedAudio | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class LocalDecodeCompletion:
    job: LocalDecodeJob
    text: str
    inference_ms: float
    queue_wait_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class LocalDecodeBacklog:
    pending_jobs: int
    buffered_audio_ms: float
    warning_threshold: int


@dataclass(frozen=True, slots=True)
class LocalDecodeFailure:
    job: LocalDecodeJob
    error: Exception
    discarded_jobs: tuple[LocalDecodeJob, ...]
    inference_ms: float = 0.0
    queue_wait_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class LocalDecodeExpired:
    job: LocalDecodeJob
    queue_wait_ms: float
    reason: str = "pending_ttl_exceeded"


@dataclass(slots=True)
class LocalDecodeCoordinator:
    owner_name: str
    sample_rate_hz: int
    decode: Callable[[np.ndarray], Awaitable[str]]
    on_completion: Callable[[LocalDecodeCompletion], Awaitable[None]]
    on_failure: Callable[[LocalDecodeFailure], Awaitable[None]]
    on_backlog_warning: Callable[[LocalDecodeBacklog], object] | None = None
    on_expired: Callable[[LocalDecodeExpired], Awaitable[None]] | None = None
    preserve_queued_after_failure: Callable[[LocalDecodeJob], bool] | None = None
    start_after: asyncio.Event | None = None
    backlog_warn_size: int = DEFAULT_LOCAL_DECODE_BACKLOG_WARN_SIZE
    pending_ttl_s: float | None = None
    clock: Callable[[], float] = time.perf_counter
    queue_clock: Callable[[], float] = time.monotonic
    _queue: deque[LocalDecodeJob] = field(init=False, repr=False)
    _scope: LifecycleScope = field(init=False, repr=False)
    _worker_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _reaper_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _pending_work: asyncio.Event = field(init=False, default_factory=asyncio.Event, repr=False)
    _active_job: LocalDecodeJob | None = field(init=False, default=None, repr=False)
    _next_sequence: int = field(init=False, default=1, repr=False)
    _worker_generation: int = field(init=False, default=0, repr=False)
    _queued_audio_ms: float = field(init=False, default=0.0, repr=False)
    _backlog_warning_active: bool = field(init=False, default=False, repr=False)
    _accepting: bool = field(init=False, default=True, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)
    _failed: bool = field(init=False, default=False, repr=False)
    _close_complete: asyncio.Event = field(init=False, repr=False)
    failure_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    delivery_failure_diagnostics: ErrorDiagnostics | None = field(
        init=False, default=None, repr=False
    )

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be > 0")
        if self.backlog_warn_size <= 0:
            raise ValueError("backlog_warn_size must be > 0")
        if self.pending_ttl_s is not None and self.pending_ttl_s <= 0:
            raise ValueError("pending_ttl_s must be > 0")
        self._queue = deque()
        self._scope = LifecycleScope(f"{self.owner_name}-{id(self):x}")
        self._close_complete = asyncio.Event()

    @property
    def accepting(self) -> bool:
        return self._accepting and not self._closed and not self._failed

    @property
    def pending_jobs(self) -> int:
        return len(self._queue) + (1 if self._active_job is not None else 0)

    @property
    def buffered_audio_ms(self) -> float:
        active_audio_ms = self._active_job.audio_ms if self._active_job is not None else 0.0
        return self._queued_audio_ms + active_audio_ms

    def enqueue(
        self,
        samples_f32: np.ndarray,
        *,
        speech_end_at: float | None = None,
    ) -> bool:
        return self.enqueue_job(samples_f32, speech_end_at=speech_end_at) is not None

    def enqueue_job(
        self,
        samples_f32: np.ndarray,
        *,
        speech_end_at: float | None = None,
        copy_samples: bool = True,
        joined: LocalJoinedAudio | None = None,
    ) -> LocalDecodeJob | None:
        if not self.accepting:
            return None
        source = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
        samples = source.copy() if copy_samples else source
        audio_ms = samples.size * 1000.0 / float(self.sample_rate_hz)
        job = LocalDecodeJob(
            sequence=self._next_sequence,
            samples_f32=samples,
            audio_ms=audio_ms,
            speech_end_at=self.queue_clock() if speech_end_at is None else speech_end_at,
            joined=joined,
        )
        self._next_sequence += 1
        self._queue.append(job)
        self._queued_audio_ms += audio_ms
        self._update_backlog_warning()
        if self.pending_ttl_s is not None and len(self._queue) == 1:
            self._pending_work.set()
        self._ensure_worker()
        self._ensure_reaper()
        return job

    def discard_pending(self, sequence: int) -> bool:
        for job in self._queue:
            if job.sequence == sequence:
                self._queue.remove(job)
                self._queued_audio_ms = max(0.0, self._queued_audio_ms - job.audio_ms)
                self._update_backlog_warning()
                return True
        return False

    async def stop(self) -> None:
        self._accepting = False
        if self._closed:
            await asyncio.shield(self._close_complete.wait())
            return
        worker_task = self._worker_task
        if worker_task is not None:
            try:
                await asyncio.shield(worker_task)
            except asyncio.CancelledError:
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    raise
                if not self._closed:
                    raise
                await asyncio.shield(self._close_complete.wait())

    async def close(self) -> None:
        if self._closed:
            await asyncio.shield(self._close_complete.wait())
            return
        self._accepting = False
        self._closed = True
        self._queue.clear()
        self._queued_audio_ms = 0.0
        try:
            try:
                await self._scope.close()
            except asyncio.CancelledError:
                await self._scope.close()
                raise
        finally:
            self._active_job = None
            self._backlog_warning_active = False
            self._close_complete.set()

    def _ensure_worker(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._worker_generation += 1
        self._worker_task = start_lifecycle_task(
            self._scope,
            self._run_worker(),
            name=f"decode-worker-{self._worker_generation}",
        )

    def _ensure_reaper(self) -> None:
        if self.pending_ttl_s is None:
            return
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        self._reaper_task = start_lifecycle_task(
            self._scope,
            self._run_reaper(),
            name="pending-ttl-reaper",
        )

    async def _run_reaper(self) -> None:
        assert self.pending_ttl_s is not None
        interval_s = min(0.25, max(0.01, self.pending_ttl_s / 2.0))
        while not self._closed:
            if not self._queue:
                self._pending_work.clear()
                await self._pending_work.wait()
                continue
            await asyncio.sleep(interval_s)
            now = self.queue_clock()
            expired: list[LocalDecodeExpired] = []
            retained: deque[LocalDecodeJob] = deque()
            while self._queue:
                job = self._queue.popleft()
                queue_wait_ms = max(0.0, (now - job.speech_end_at) * 1000.0)
                if queue_wait_ms >= self.pending_ttl_s * 1000.0:
                    self._queued_audio_ms = max(0.0, self._queued_audio_ms - job.audio_ms)
                    expired.append(LocalDecodeExpired(job=job, queue_wait_ms=queue_wait_ms))
                else:
                    retained.append(job)
            self._queue = retained
            self._update_backlog_warning()
            if self.on_expired is not None:
                for item in expired:
                    await self.on_expired(item)

    async def _run_worker(self) -> None:
        try:
            if self.start_after is not None:
                await self.start_after.wait()
            while self._queue:
                job = self._queue.popleft()
                self._queued_audio_ms = max(0.0, self._queued_audio_ms - job.audio_ms)
                self._active_job = job
                queue_wait_ms = 0.0
                decode_started_at: float | None = None
                decode_finished = False
                inference_ms = 0.0
                try:
                    queue_wait_ms = max(0.0, (self.queue_clock() - job.speech_end_at) * 1000.0)
                    if (
                        self.pending_ttl_s is not None
                        and queue_wait_ms >= self.pending_ttl_s * 1000.0
                    ):
                        if self.on_expired is not None:
                            await self.on_expired(
                                LocalDecodeExpired(
                                    job=job,
                                    queue_wait_ms=queue_wait_ms,
                                )
                            )
                        continue
                    if job.samples_f32.size == 0:
                        text = ""
                        inference_ms = 0.0
                    else:
                        decode_started_at = self.clock()
                        text = await self.decode(job.samples_f32)
                        inference_ms = (self.clock() - decode_started_at) * 1000.0
                        decode_finished = True
                    await self.on_completion(
                        LocalDecodeCompletion(
                            job=job,
                            text=str(text),
                            inference_ms=inference_ms,
                            queue_wait_ms=queue_wait_ms,
                        )
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    inference_ms = (
                        (self.clock() - decode_started_at) * 1000.0
                        if decode_started_at is not None and not decode_finished
                        else inference_ms
                    )
                    preserve_queued = bool(
                        self._queue
                        and self.preserve_queued_after_failure is not None
                        and self.preserve_queued_after_failure(job)
                    )
                    discarded_jobs = () if preserve_queued else tuple(self._queue)
                    failure = LocalDecodeFailure(
                        job=job,
                        error=exc,
                        discarded_jobs=discarded_jobs,
                        inference_ms=inference_ms,
                        queue_wait_ms=queue_wait_ms,
                    )
                    if not preserve_queued:
                        self._failed = True
                        self._accepting = False
                        self._queue.clear()
                        self._queued_audio_ms = 0.0
                    await self._notify_failure(failure)
                    if not preserve_queued:
                        return
                finally:
                    self._active_job = None
                    self._update_backlog_warning()
        finally:
            self._active_job = None

    async def _notify_failure(self, failure: LocalDecodeFailure) -> None:
        self.failure_diagnostics = stt_failure_report(
            failure.error, provider="local_asr", channel="unknown", operation="decode"
        ).diagnostics
        try:
            await self.on_failure(failure)
        except asyncio.CancelledError:
            raise
        except Exception as callback_exc:
            primary = stt_failure_report(
                failure.error, provider="local_asr", channel="unknown", operation="decode"
            ).diagnostics
            emit_failure(logger, primary, stage="decode")
            secondary = stt_failure_report(
                callback_exc, provider="local_asr", channel="unknown", operation="decode"
            ).diagnostics
            secondary = replace(
                secondary,
                code="stt.decode_callback_failed",
                cause_id=primary.diagnostic_id,
                causes=(*secondary.causes, primary),
            )
            self.delivery_failure_diagnostics = secondary
            emit_failure(
                logger,
                secondary,
                severity="warning",
                disposition="degraded",
                stage="decode",
            )

    def _update_backlog_warning(self) -> None:
        pending_jobs = self.pending_jobs
        if pending_jobs <= self.backlog_warn_size:
            self._backlog_warning_active = False
            return
        if self._backlog_warning_active:
            return
        self._backlog_warning_active = True
        if self.on_backlog_warning is None:
            return
        try:
            self.on_backlog_warning(
                LocalDecodeBacklog(
                    pending_jobs=pending_jobs,
                    buffered_audio_ms=self.buffered_audio_ms,
                    warning_threshold=self.backlog_warn_size,
                )
            )
        except Exception as exc:
            emit_failure(
                logger,
                stt_failure_report(
                    exc, provider="local_asr", channel="unknown", operation="decode"
                ).diagnostics,
                severity="warning",
                disposition="degraded",
                stage="decode",
            )
