from __future__ import annotations

import importlib
import logging
import queue
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from typing import Protocol

import janus
import numpy as np

from puripuly_heart.config.process_capture_platform import (
    ProcessCapturePlatformAvailability,
    get_process_capture_platform_availability,
)
from puripuly_heart.config.process_capture_resolution import ResolvedProcessCaptureIdentity
from puripuly_heart.core.audio.format import AudioFrameF32
from puripuly_heart.core.audio.source import (
    AudioSourceOpenFailure,
    CaptureProgressionSnapshot,
    PhysicalCaptureProgression,
)
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.error_messages import stt_failure_report
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import run_owned_thread_call

logger = logging.getLogger(__name__)

PROCESS_CAPTURE_SAMPLE_RATE_HZ = 48000
PROCESS_CAPTURE_CHANNELS = 2
_PROCTAP_WORKER_OWNERSHIP_UNVERIFIED = "ProcTap 1.1.1 worker ownership could not be verified"


class ProcessAudioCaptureSetupError(RuntimeError):
    pass


class ProcessAudioCaptureUnavailableError(RuntimeError):
    pass


class ProcessAudioCapturePort(Protocol):
    def start(self) -> None: ...
    def close(self) -> None: ...


class ProcessAudioCaptureFactory(Protocol):
    def create(
        self,
        *,
        pid: int,
        on_data: Callable[[bytes, int], None],
    ) -> ProcessAudioCapturePort: ...


class ProcessIdentityWatchPort(Protocol):
    @property
    def identity_verified(self) -> bool: ...

    def close(self) -> None: ...


class ProcessIdentityWatcher(Protocol):
    def watch(
        self,
        identity: ResolvedProcessCaptureIdentity,
        on_terminal: Callable[[str, ErrorDiagnostics | None], None],
    ) -> ProcessIdentityWatchPort: ...


@dataclass(slots=True)
class _ProcTapProcessAudioCapture:
    _capture: ProcessAudioCapturePort
    _worker: threading.Thread | None = field(init=False, default=None, repr=False)
    _worker_unobservable: bool = field(init=False, default=False)
    _close_returned: bool = field(init=False, default=False)
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock, repr=False)

    def _remember_worker(self, *, required: bool) -> None:
        worker = getattr(self._capture, "_thread", False)
        if isinstance(worker, threading.Thread):
            self._worker = worker
        elif worker is not None or required:
            self._worker_unobservable = True

    def _verify_worker_contract(self) -> None:
        self._remember_worker(required=False)
        if self._worker_unobservable or self._worker is not None:
            raise ProcessAudioCaptureSetupError(_PROCTAP_WORKER_OWNERSHIP_UNVERIFIED)

    def start(self) -> None:
        with self._lock:
            if self._close_returned and (self._worker is not None or self._worker_unobservable):
                raise ProcessAudioCaptureSetupError("ProcTap worker cleanup is incomplete")
            self._close_returned = False
            started = False
            try:
                self._capture.start()
                started = True
            finally:
                self._remember_worker(required=started)
            if self._worker_unobservable:
                raise ProcessAudioCaptureSetupError(_PROCTAP_WORKER_OWNERSHIP_UNVERIFIED)

    def close(self) -> None:
        with self._lock:
            if not self._close_returned:
                self._capture.close()
                self._close_returned = True
            if self._worker_unobservable:
                raise RuntimeError("ProcTap worker settlement could not be verified")
            if self._worker is not None and self._worker.is_alive():
                raise TimeoutError("ProcTap worker did not stop")
            self._worker = None


@dataclass(frozen=True, slots=True)
class ProcTapProcessAudioCaptureFactory:
    platform_availability: Callable[[], ProcessCapturePlatformAvailability] = (
        get_process_capture_platform_availability
    )

    def create(
        self,
        *,
        pid: int,
        on_data: Callable[[bytes, int], None],
    ) -> ProcessAudioCapturePort:
        if not self.platform_availability().available:
            raise ProcessAudioCaptureUnavailableError("process capture platform is unavailable")
        from puripuly_heart.core.audio import proctap_converter

        sys.modules.setdefault("proctap.backends.converter", proctap_converter)
        module = importlib.import_module("proctap")
        capture_type = getattr(module, "ProcessAudioCapture")
        capture = _ProcTapProcessAudioCapture(capture_type(pid, on_data=on_data))
        try:
            capture._verify_worker_contract()
            verify_proctap_process_specific(capture)
        except Exception as exc:
            try:
                capture.close()
            except Exception as cleanup_exc:
                failure = ExceptionGroup(
                    "process capture verification and cleanup failed", [exc, cleanup_exc]
                )
                failure.failure_diagnostics = exception_diagnostics(
                    failure,
                    component="capture.peer",
                    operation="source_open",
                    code="capture.peer.source_open_failed",
                    fields={"cleanup_confirmed": False},
                )
                raise AudioSourceOpenFailure(capture, failure) from None
            if isinstance(exc, ProcessAudioCaptureSetupError):
                raise
            raise ProcessAudioCaptureSetupError(
                "process capture mode could not be verified"
            ) from exc
        return capture


def verify_proctap_process_specific(capture: object) -> bool:
    if isinstance(capture, _ProcTapProcessAudioCapture):
        capture = capture._capture
    backend = getattr(capture, "_backend", None)
    native = getattr(backend, "_native", None)
    verifier = getattr(native, "is_process_specific", None)
    if not callable(verifier):
        raise ProcessAudioCaptureSetupError("process capture mode could not be verified")
    try:
        verified = verifier()
    except Exception as exc:
        raise ProcessAudioCaptureSetupError("process capture mode could not be verified") from exc
    if verified is not True:
        raise ProcessAudioCaptureSetupError("process capture mode could not be verified")
    return True


@dataclass(slots=True)
class ProcessAudioCaptureSource:
    identity: ResolvedProcessCaptureIdentity
    watcher: ProcessIdentityWatcher
    max_queue_frames: int = 64
    capture_factory: ProcessAudioCaptureFactory = field(
        default_factory=ProcTapProcessAudioCaptureFactory
    )
    platform_availability: Callable[[], ProcessCapturePlatformAvailability] = (
        get_process_capture_platform_availability
    )

    _queue: janus.Queue[AudioFrameF32 | None] = field(init=False, repr=False)
    _capture: ProcessAudioCapturePort | None = field(init=False, default=None, repr=False)
    _watch: ProcessIdentityWatchPort | None = field(init=False, default=None, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)
    _terminal_reason: str | None = field(init=False, default=None, repr=False)
    _terminal_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    _queue_drop_count: int = field(init=False, default=0, repr=False)
    _lock: threading.RLock = field(init=False, default_factory=threading.RLock, repr=False)
    _progression: PhysicalCaptureProgression = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_queue_frames <= 0:
            raise ValueError("max_queue_frames must be > 0")
        self._queue = janus.Queue(maxsize=self.max_queue_frames)
        self._progression = PhysicalCaptureProgression(
            sample_rate_hz=PROCESS_CAPTURE_SAMPLE_RATE_HZ
        )
        if not self.platform_availability().available:
            self._queue.close()
            raise ProcessAudioCaptureUnavailableError("process capture platform is unavailable")
        try:
            capture = self.capture_factory.create(pid=self.identity.pid, on_data=self._on_data)
            self._capture = capture
            watch = self.watcher.watch(self.identity, self._on_process_terminal)
            self._watch = watch
            with self._lock:
                if self._terminal_reason is None and watch.identity_verified:
                    capture.start()
                    if self._terminal_reason is not None:
                        self._release_native_resources()
                else:
                    if self._terminal_reason is None:
                        self._terminal_reason = "target_identity_mismatch"
                        self._signal_terminal()
                        failure = ProcessAudioCaptureSetupError(
                            "resolved process identity could not be verified"
                        )
                        failure.failure_diagnostics = getattr(watch, "failure_diagnostics", None)
                        raise failure
                    self._release_native_resources()
        except Exception as exc:
            if isinstance(exc, AudioSourceOpenFailure):
                self._capture = exc.source
            try:
                self._release_native_resources()
            except Exception as cleanup_exc:
                failure = ExceptionGroup(
                    "process capture setup and cleanup failed", [exc, cleanup_exc]
                )
                failure.failure_diagnostics = exception_diagnostics(
                    failure,
                    component="capture.peer",
                    operation="source_open",
                    code="capture.peer.source_open_failed",
                    fields={"cleanup_confirmed": False},
                )
                raise AudioSourceOpenFailure(self, failure) from None
            self._queue.close()
            if isinstance(exc, ProcessAudioCaptureUnavailableError):
                raise
            failure = ProcessAudioCaptureSetupError("process audio capture setup failed")
            failure.failure_diagnostics = exception_diagnostics(
                exc,
                component="capture.peer",
                operation="source_open",
                code="capture.peer.source_open_failed",
            )
            raise failure from exc

    @property
    def terminal_reason(self) -> str | None:
        return self._terminal_reason

    @property
    def terminal_diagnostics(self) -> ErrorDiagnostics | None:
        return self._terminal_diagnostics

    @property
    def queue_drop_count(self) -> int:
        return self._queue_drop_count

    @property
    def capture_progression_snapshot(self) -> CaptureProgressionSnapshot:
        return self._progression.snapshot

    async def frames(self) -> AsyncIterator[AudioFrameF32]:
        while True:
            if self._terminal_reason is not None and self._queue.async_q.empty():
                break
            frame = await self._queue.async_q.get()
            if frame is None:
                break
            yield frame
        await self._close(raise_on_failure=self._terminal_reason in {None, "closed"})

    async def close(self) -> None:
        await self._close(raise_on_failure=True)

    async def _close(self, *, raise_on_failure: bool) -> None:
        with self._lock:
            if self._closed and self._watch is None and self._capture is None:
                return
            self._closed = True
            if self._terminal_reason is None:
                self._terminal_reason = "closed"
        try:
            await run_owned_thread_call(
                lambda: self._release_native_resources(raise_on_failure=raise_on_failure)
            )
        finally:
            self._signal_terminal()
            self._queue.close()
            await self._queue.wait_closed()

    def _on_data(self, data: bytes, frames: int) -> None:
        if self._closed or self._terminal_reason is not None:
            return
        samples = _decode_process_capture_frame(data, frames)
        if samples is None:
            self._progression.observe_unknown_discontinuity(
                observed_at_monotonic_s=time.monotonic()
            )
            self._signal_terminal_failure("source_failure")
            return
        capture = self._progression.observe_frame(
            sample_count=int(samples.shape[0]),
            observed_at_monotonic_s=time.monotonic(),
        )
        frame = AudioFrameF32(
            samples=samples,
            sample_rate_hz=PROCESS_CAPTURE_SAMPLE_RATE_HZ,
            channels=PROCESS_CAPTURE_CHANNELS,
            capture=capture,
        )
        try:
            self._queue.sync_q.put_nowait(frame)
            self._progression.mark_admitted(capture)
        except queue.Full:
            self._queue_drop_count += 1
        except Exception as exc:
            self._progression.observe_unknown_discontinuity(
                observed_at_monotonic_s=time.monotonic()
            )
            self._signal_terminal_failure("source_failure", exc)

    def _on_process_terminal(
        self, reason: str, diagnostics: ErrorDiagnostics | None = None
    ) -> None:
        self._signal_terminal_failure(reason, diagnostics=diagnostics)

    def _signal_terminal_failure(
        self,
        reason: str,
        exception: BaseException | None = None,
        *,
        diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        with self._lock:
            if self._terminal_reason is not None:
                return
            self._terminal_reason = reason
            self._terminal_diagnostics = diagnostics or replace(
                stt_failure_report(
                    exception, provider="stt", channel="peer", operation="source_read"
                ).diagnostics,
                component="capture.peer",
                code=f"capture.peer.{reason}",
            )
            self._signal_terminal()

    def _release_native_resources(self, *, raise_on_failure: bool = True) -> None:
        failures: list[Exception] = []
        for attribute in ("_watch", "_capture"):
            resource = getattr(self, attribute)
            if resource is None:
                continue
            try:
                resource.close()
            except Exception as exc:
                failures.append(exc)
            else:
                setattr(self, attribute, None)
        if failures:
            failure = ExceptionGroup("process capture cleanup failed", failures)
            diagnostics = exception_diagnostics(
                failure,
                component="capture.peer",
                operation="cleanup",
                code="capture.peer.cleanup_failed",
                fields={"cleanup_confirmed": False},
            )
            failure.failure_diagnostics = diagnostics
            if self._terminal_diagnostics is None:
                self._terminal_diagnostics = diagnostics
            else:
                self._terminal_diagnostics = replace(
                    self._terminal_diagnostics,
                    causes=(*self._terminal_diagnostics.causes, diagnostics),
                )
            emit_failure(
                logger, diagnostics, severity="warning", disposition="degraded", stage="cleanup"
            )
            if raise_on_failure:
                raise failure

    def _signal_terminal(self) -> None:
        try:
            self._queue.sync_q.put_nowait(None)
        except Exception:
            return


def _decode_process_capture_frame(data: bytes, frames: int) -> np.ndarray | None:
    if isinstance(frames, bool) or not isinstance(frames, int) or frames == 0 or frames < -1:
        return None
    if not isinstance(data, bytes) or len(data) % (PROCESS_CAPTURE_CHANNELS * 4) != 0:
        return None
    derived_frames = len(data) // (PROCESS_CAPTURE_CHANNELS * 4)
    if derived_frames <= 0 or (frames != -1 and frames != derived_frames):
        return None
    return np.ndarray((derived_frames, PROCESS_CAPTURE_CHANNELS), dtype="<f4", buffer=data)
