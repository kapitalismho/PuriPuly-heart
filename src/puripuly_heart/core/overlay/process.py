from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import secrets
import tempfile
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from puripuly_heart import __version__
from puripuly_heart.core.diagnostic_validation import validate_desktop_renderer_event
from puripuly_heart.core.diagnostics import (
    deserialize_diagnostics,
    emit_failure,
    exception_diagnostics,
    safe_exception_fields,
    sanitize_diagnostics,
    serialize_diagnostics,
)
from puripuly_heart.core.messages import ErrorDiagnostics

from .child_diagnostics import (
    CHILD_PHASES,
    project_child_failure,
    project_child_owner_status,
    safe_failure_reason,
)
from .diagnostics import OverlayDiagnosticsRecorder, default_overlay_diagnostics_dir
from .manifest import (
    OVERLAY_CONTRACT_VERSION,
    OVERLAY_EXECUTION_CONTRACT,
    OVERLAY_NATIVE_RETRY_CONTRACT,
    OVERLAY_SPEAKER_IDENTITY_CONTRACT,
    OverlayLaunchManifest,
)
from .process_adapter import (
    OverlayManagedProcess as OverlayManagedProcess,
)
from .process_adapter import OverlayProcessEvent as _OverlayProcessEvent
from .process_runners import (
    HANDOFF_EXPERIMENT_CACHED_FRAME_REHANDOFF as HANDOFF_EXPERIMENT_CACHED_FRAME_REHANDOFF,
)
from .process_runners import (
    HANDOFF_EXPERIMENT_ENV as HANDOFF_EXPERIMENT_ENV,
)
from .process_runners import (
    HANDOFF_EXPERIMENT_OFF as HANDOFF_EXPERIMENT_OFF,
)
from .process_runners import (
    OPENVR_RUNTIME_DLL_NAME as OPENVR_RUNTIME_DLL_NAME,
)
from .process_runners import (
    OVERLAY_EXECUTABLE_NAME as OVERLAY_EXECUTABLE_NAME,
)
from .process_runners import (
    QUIET_TAIL_PROFILE_ENV as QUIET_TAIL_PROFILE_ENV,
)
from .process_runners import (
    DefaultOverlayProcessRunner as DefaultOverlayProcessRunner,
)
from .process_runners import (
    DesktopFletOverlayRunner as DesktopFletOverlayRunner,
)
from .process_runners import (
    OverlayPreparationError as OverlayPreparationError,
)
from .process_runners import (
    OverlayProcessRunner as OverlayProcessRunner,
)
from .process_runners import (
    normalize_handoff_experiment as normalize_handoff_experiment,
)
from .protocol import RuntimeStopReason

logger = logging.getLogger(__name__)

_EXIT_CODE_TO_FAILURE_REASON = {
    10: "contract_mismatch",
    12: "bridge_auth_failed",
    20: "openvr_init_failed",
    21: "renderer_init_failed",
}
_WINDOW_BOUNDS_EVENT_PERSIST_RULES = {
    "user": True,
    "reset": True,
    "programmatic": False,
    "launch_repair": False,
}
_WINDOW_BOUNDS_EVENT_KEYS = {"event", "source", "persist", "x", "y", "width", "height"}
_WINDOW_BOUNDS_EVENT_OPTIONAL_KEYS = {"bounds_epoch", "generation"}
_MIN_DESKTOP_WINDOW_WIDTH = 480
_MIN_DESKTOP_WINDOW_HEIGHT = 160
_INTERACTION_MODE_EVENT_MODES = {"edit", "pass_through"}
_INTERACTION_MODE_EVENT_KEYS = {"event", "mode"}
_RESET_TO_BOTTOM_CENTER_EVENT_KEYS = {"event"}
_SHUTDOWN_EVIDENCE_LIMIT = 16
_SHUTDOWN_STDERR_EVIDENCE_LIMIT = 8
_DESKTOP_STARTUP_TARGET = "desktop"
_DESKTOP_STARTUP_BOUNDS_CONFIRMED_PHASE = "bounds_confirmed"
_DESKTOP_STARTUP_RECOVERABLE_REASONS = frozenset(
    {
        "window_reveal_lost",
        "window_visibility_unstable",
        "window_observation_failed",
        "window_bounds_failed",
        "window_native_ready_failed",
        "window_identity_failed",
    }
)
_DESKTOP_STARTUP_VISIBILITY_RETAINED_REASON = "visible_bounds_not_retained"
_DESKTOP_STARTUP_OBSERVATION_ELIGIBLE_PORT_REASONS = frozenset(
    {"enum_windows_failed", "port_error"}
)
_DESKTOP_STARTUP_IDENTITY_ELIGIBLE_PORT_REASONS = frozenset(
    {"window_not_found", "ambiguous_window", "window_changed", "pid_file_mismatch"}
)
_DESKTOP_STARTUP_IDENTITY_INELIGIBLE_PORT_REASONS = frozenset(
    {"binding_changed", "closed", "process_unbound"}
)
_DESKTOP_STARTUP_BOUNDS_ELIGIBLE_PORT_REASON = "bounds_not_retained"
_DESKTOP_STARTUP_NATIVE_READY_ELIGIBLE_PORT_REASON = "native_ready_timeout"
_DESKTOP_STARTUP_FIRST_VISIBLE_EVENT = "desktop_first_visible"


@dataclass(slots=True)
class OverlayProcessManager:
    process_runner: OverlayProcessRunner = field(default_factory=DefaultOverlayProcessRunner)
    startup_timeout_ms: int = 3000
    bridge_url: str = "ws://127.0.0.1:0"
    bridge_messages: asyncio.Queue[dict[str, object]] | None = None
    bridge_messages_authenticated: bool = False
    session_token: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    locale: str = "en"
    log_dir: str = "logs"
    log_level: str = "INFO"
    quiet_tail_profile: str | None = None
    handoff_experiment: str = HANDOFF_EXPERIMENT_OFF
    vr_compatibility_mode: bool = False
    renderer_events: asyncio.Queue[dict[str, object]] | None = None
    overlay_instance_id: str = field(default_factory=lambda: f"overlay-{uuid4()}")
    diagnostics_dir: Path = field(default_factory=default_overlay_diagnostics_dir)
    diagnostics: OverlayDiagnosticsRecorder | None = None
    task_factory: Any | None = None
    graceful_shutdown_request: Callable[[], Awaitable[None]] | None = None
    graceful_shutdown_timeout_s: float = 3.0
    defer_startup_cleanup: bool = False
    selected_target: str | None = None
    fallback_reason: str | None = None
    geometry_authority: str | None = None
    first_visible_callback: Callable[[], None] | None = None
    operation_id: str | None = None
    request_id: str | None = None

    state: str = field(init=False, default="off")
    failure_reason: str | None = field(init=False, default=None)
    startup_failure_evidence: dict[str, object] | None = field(init=False, default=None)
    native_primary_failure_reason: str | None = field(init=False, default=None)
    native_cleanup_failure_reason: str | None = field(init=False, default=None)
    native_evidence_state: str = field(init=False, default="unknown")
    native_diagnostic_dropped: int | None = field(init=False, default=None)
    native_reliable_delivery_failures: int | None = field(init=False, default=None)
    _primary_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    _native_cleanup_diagnostics: ErrorDiagnostics | None = field(
        init=False, default=None, repr=False
    )
    _last_native_loss: tuple[object, ...] | None = field(init=False, default=None, repr=False)
    failures: tuple[ErrorDiagnostics, ...] = field(init=False, default=(), repr=False)
    _last_native_status: tuple[object, ...] | None = field(init=False, default=None, repr=False)
    restart_scheduled: bool = field(init=False, default=False)
    _manifest_path: Path | None = field(init=False, default=None)
    _process: OverlayManagedProcess | None = field(init=False, default=None)
    _monitor_task: asyncio.Task[None] | None = field(init=False, default=None)
    _pending_failure_cleanup: tuple[bool, bool] | None = field(init=False, default=None)
    _current_phase: str = field(init=False, default="off")
    _last_transition: str | None = field(init=False, default=None)
    _last_exit_code: int | None = field(init=False, default=None)
    _executable_path: Path | None = field(init=False, default=None)
    _executable_mtime: float | None = field(init=False, default=None)
    _failure_dumped: bool = field(init=False, default=False)
    _shutdown_requested: bool = field(init=False, default=False)
    _shutdown_request_sent: bool = field(init=False, default=False)
    _shutdown_acknowledged: bool = field(init=False, default=False)
    _shutdown_complete_acknowledged: bool = field(init=False, default=False)
    runtime_stop_reason: RuntimeStopReason | None = field(init=False, default=None)
    runtime_stop_completed: bool = field(init=False, default=False)
    _runtime_stop_terminal_received: bool = field(init=False, default=False, repr=False)
    _runtime_stop_deadline: float | None = field(init=False, default=None, repr=False)
    restart_refill_ready: bool = field(init=False, default=False)
    _qualified_health_started_at: float | None = field(init=False, default=None, repr=False)
    _last_qualified_health_challenge_id: int | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _desktop_cleanup_complete: bool = field(init=False, default=False)
    desktop_first_visible: bool = field(init=False, default=False)
    _accepted_ready_generation: int | None = field(init=False, default=None, repr=False)
    _accepted_first_visible_generation: int | None = field(init=False, default=None, repr=False)
    _trace_generation: int = field(init=False, default=0, repr=False)
    _last_trace_phase: str | None = field(init=False, default=None, repr=False)
    _active_process_event_task: asyncio.Task[Any] | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _active_process_exit_task: asyncio.Task[int | None] | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _late_spawn_reaper: asyncio.Task[None] | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _diagnostic_dump_task: asyncio.Task[dict[str, Any]] | None = field(
        init=False,
        default=None,
        repr=False,
    )
    stop_failure_reason: str | None = field(init=False, default=None)
    _shutdown_graceful_request: str = field(init=False, default="not_attempted", repr=False)
    _shutdown_terminate_requested: bool = field(init=False, default=False, repr=False)
    _shutdown_kill_requested: bool = field(init=False, default=False, repr=False)
    _shutdown_exit_confirmed: bool = field(init=False, default=False, repr=False)
    _shutdown_forced: bool = field(init=False, default=False, repr=False)
    _shutdown_reader_cleanup: str = field(init=False, default="not_observed", repr=False)
    _shutdown_cleanup_succeeded: bool = field(init=False, default=False, repr=False)
    _shutdown_graceful_completed: bool = field(init=False, default=False, repr=False)
    _shutdown_terminal_cause: str | None = field(init=False, default=None, repr=False)
    _last_owner_status_projection: tuple[object, ...] | None = field(
        init=False,
        default=None,
        repr=False,
    )
    _shutdown_evidence: deque[dict[str, object]] = field(
        init=False,
        default_factory=lambda: deque(maxlen=_SHUTDOWN_EVIDENCE_LIMIT),
        repr=False,
    )

    @property
    def desktop_cleanup_complete(self) -> bool:
        return self._desktop_cleanup_complete

    @property
    def startup_recovery_eligible(self) -> bool:
        return self._startup_recovery_eligible(self.startup_failure_evidence)

    def _startup_recovery_eligible(self, evidence: dict[str, object] | None) -> bool:
        if not isinstance(evidence, dict):
            return False
        if evidence.get("overlay_instance_id") != self.overlay_instance_id:
            return False
        if self.selected_target != _DESKTOP_STARTUP_TARGET:
            return False
        if evidence.get("desktop_target") is not True:
            return False
        failure_reason = evidence.get("failure_reason")
        if not isinstance(failure_reason, str) or not failure_reason:
            return False
        if failure_reason not in _DESKTOP_STARTUP_RECOVERABLE_REASONS:
            return False
        port_reason = evidence.get("port_reason")
        if failure_reason in {"window_reveal_lost", "window_visibility_unstable"}:
            return True
        if failure_reason == "window_observation_failed":
            if evidence.get("win32_error") is not None:
                return True
            return (
                isinstance(port_reason, str)
                and port_reason in _DESKTOP_STARTUP_OBSERVATION_ELIGIBLE_PORT_REASONS
            )
        if failure_reason == "window_bounds_failed":
            if not isinstance(port_reason, str):
                return False
            if port_reason != _DESKTOP_STARTUP_BOUNDS_ELIGIBLE_PORT_REASON:
                return False
            return self._is_positive_canonical_bounds(evidence.get("canonical_bounds"))
        if failure_reason == "window_native_ready_failed":
            return port_reason == _DESKTOP_STARTUP_NATIVE_READY_ELIGIBLE_PORT_REASON
        if failure_reason == "window_identity_failed":
            if not isinstance(port_reason, str) or not port_reason:
                return False
            if port_reason in _DESKTOP_STARTUP_IDENTITY_INELIGIBLE_PORT_REASONS:
                return False
            if port_reason in _DESKTOP_STARTUP_IDENTITY_ELIGIBLE_PORT_REASONS:
                return True
            if port_reason == _DESKTOP_STARTUP_VISIBILITY_RETAINED_REASON:
                return evidence.get("title_confirmed") is False
            return False
        return False

    @classmethod
    def _is_positive_canonical_bounds(cls, value: object) -> bool:
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            return False
        if not all(cls._is_finite_non_bool_number(item) for item in value):
            return False
        try:
            width = float(value[2])
            height = float(value[3])
        except TypeError, ValueError:
            return False
        return width > 0 and height > 0

    def __post_init__(self) -> None:
        self.handoff_experiment = normalize_handoff_experiment(self.handoff_experiment)
        if self.diagnostics is None:
            self.diagnostics = OverlayDiagnosticsRecorder(
                overlay_instance_id=self.overlay_instance_id,
                diagnostics_dir=self.diagnostics_dir,
            )

    @property
    def failure_diagnostics(self) -> ErrorDiagnostics | None:
        return self._primary_diagnostics

    def _set_shutdown_failure(
        self,
        cause: str,
        *,
        fields: dict[str, object] | None = None,
        diagnostics: ErrorDiagnostics | None = None,
        exception: BaseException | None = None,
    ) -> None:
        if self._current_phase == "stopping" and self.stop_failure_reason is None:
            self.stop_failure_reason = cause
        if self._shutdown_terminal_cause is None:
            self._shutdown_terminal_cause = cause
        if self.failure_reason is None:
            self.failure_reason = cause
        if self._primary_diagnostics is None:
            self._primary_diagnostics = diagnostics or self._emit_failure(
                cause,
                stage=(
                    "cleanup"
                    if self._shutdown_requested
                    else "startup" if self._current_phase == "startup" else "connected"
                ),
                fields={
                    "exit_code": self._last_exit_code,
                    "evidence_state": self.native_evidence_state,
                    **(fields or {}),
                },
                exception=exception,
            )
        elif (
            diagnostics is None
            and cause != self._primary_diagnostics.code
            and cause
            in {
                "shutdown_cleanup_failed",
                "termination_unconfirmed",
                "shutdown_terminal_unavailable",
                "shutdown_forced",
                "shutdown_not_acknowledged",
                "runtime_exit_nonzero",
            }
        ):
            self._emit_failure(
                cause,
                stage="cleanup",
                fields={
                    "exit_code": self._last_exit_code,
                    "evidence_state": "incomplete",
                    **(fields or {}),
                },
                cause=self._primary_diagnostics,
                exception=exception,
            )

    def shutdown_receipt(self) -> dict[str, object]:
        stderr_evidence: list[dict[str, object]] = []
        if self.diagnostics is not None:
            for record in tuple(self.diagnostics.child_stderr_lines)[
                -_SHUTDOWN_STDERR_EVIDENCE_LIMIT:
            ]:
                line = record.get("line")
                if not isinstance(line, str):
                    continue
                encoded = line.encode("utf-8", errors="replace")
                stderr_evidence.append(
                    {
                        "byte_length": len(encoded),
                        "sha256": hashlib.sha256(encoded).hexdigest(),
                    }
                )
        return {
            "graceful_request": self._shutdown_graceful_request,
            "acknowledged": self._shutdown_acknowledged,
            "terminal_status_received": self._shutdown_terminal_received(),
            "stop_origin": "openvr" if self.runtime_stop_reason is not None else "parent",
            "stop_reason": (
                self.runtime_stop_reason.value if self.runtime_stop_reason is not None else None
            ),
            "terminate_requested": self._shutdown_terminate_requested,
            "kill_requested": self._shutdown_kill_requested,
            "forced": self._shutdown_forced,
            "exit_confirmed": self._shutdown_exit_confirmed,
            "exit_code": self._last_exit_code,
            "reader_cleanup": self._shutdown_reader_cleanup,
            "graceful_completed": self._shutdown_graceful_completed,
            "cleanup_succeeded": self._shutdown_cleanup_succeeded,
            "terminal_cause": self._shutdown_terminal_cause,
            "primary_diagnostic_id": (
                self._primary_diagnostics.diagnostic_id if self._primary_diagnostics else None
            ),
            "failure_diagnostics": (
                serialize_diagnostics(self._primary_diagnostics)
                if self._primary_diagnostics
                else None
            ),
            "native_primary_failure_reason": self.native_primary_failure_reason,
            "native_cleanup_failure_reason": self.native_cleanup_failure_reason,
            "native_cleanup_diagnostic_id": (
                self._native_cleanup_diagnostics.diagnostic_id
                if self._native_cleanup_diagnostics
                else None
            ),
            "cleanup_diagnostics": (
                serialize_diagnostics(self._native_cleanup_diagnostics)
                if self._native_cleanup_diagnostics
                else None
            ),
            "native_evidence_state": self.native_evidence_state,
            "failures": [serialize_diagnostics(failure) for failure in self.failures],
            "native_diagnostic_dropped": self.native_diagnostic_dropped,
            "native_reliable_delivery_failures": self.native_reliable_delivery_failures,
            "stdout_events": [dict(event) for event in self._shutdown_evidence],
            "stderr_diagnostics": stderr_evidence,
        }

    def _shutdown_ack_received(self) -> bool:
        if self.runtime_stop_reason is not None:
            return self._runtime_stop_terminal_received
        return self._shutdown_acknowledged

    def _shutdown_terminal_received(self) -> bool:
        if self.runtime_stop_reason is not None:
            return self._runtime_stop_terminal_received
        return self._shutdown_complete_acknowledged

    async def start(self) -> None:
        if self.state in {"starting", "connected"}:
            return
        if not self._late_spawn_settled():
            self.state = "failed"
            self.failure_reason = "termination_unconfirmed"
            return
        if (
            self._pending_failure_cleanup is not None
            or self._process is not None
            or self._manifest_path is not None
        ) and await self.stop() is not None:
            return

        self.state = "starting"
        self._current_phase = "startup"
        self._last_transition = "spawn"
        self._last_exit_code = None
        self.stop_failure_reason = None
        self._failure_dumped = False
        self._shutdown_requested = False
        self._shutdown_request_sent = False
        self._shutdown_acknowledged = False
        self._shutdown_complete_acknowledged = False
        self.runtime_stop_reason = None
        self.runtime_stop_completed = False
        self._runtime_stop_terminal_received = False
        self._runtime_stop_deadline = None
        self._shutdown_graceful_request = "not_attempted"
        self._shutdown_terminate_requested = False
        self._shutdown_kill_requested = False
        self._shutdown_exit_confirmed = False
        self._shutdown_forced = False
        self._shutdown_reader_cleanup = "not_observed"
        self._shutdown_graceful_completed = False
        self._shutdown_cleanup_succeeded = False
        self._shutdown_terminal_cause = None
        self._shutdown_evidence.clear()
        self._desktop_cleanup_complete = False
        self.desktop_first_visible = False
        self.restart_scheduled = False
        self.failure_reason = None
        self.startup_failure_evidence = None
        self._accepted_ready_generation = None
        self._qualified_health_started_at = None
        self._last_qualified_health_challenge_id = None
        self._accepted_first_visible_generation = None
        self._trace_generation += 1
        self._last_trace_phase = None
        self._last_owner_status_projection = None
        self._primary_diagnostics = None
        self._native_cleanup_diagnostics = None
        self.native_primary_failure_reason = None
        self.native_cleanup_failure_reason = None
        self.native_evidence_state = "unknown"
        self.native_diagnostic_dropped = None
        self.native_reliable_delivery_failures = None
        self._last_native_loss = None
        self._last_native_status = None

        manifest = self._build_manifest()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout_ms / 1000.0
        spawn_task = asyncio.create_task(
            self._prepare_and_spawn(manifest),
            name="OverlayProcessManager:prepare-and-spawn",
        )
        try:
            remaining = max(0.0, deadline - loop.time())
            executable_path, manifest_path, process = await asyncio.wait_for(
                asyncio.shield(spawn_task),
                timeout=remaining,
            )
            self._executable_path = executable_path
            self._manifest_path = manifest_path
            self._process = process
            self._record_process(
                "process_started",
                pid=getattr(process, "pid", None),
                manifest_path=manifest_path,
            )
            await self._wait_for_startup(deadline)
        except TimeoutError:
            if not spawn_task.done() or self._process is None:
                self._late_spawn_reaper = asyncio.create_task(
                    self._reap_late_spawn(spawn_task),
                    name="OverlayProcessManager:late-spawn-reaper",
                )
                await self._fail("startup_timeout", terminate_process=False, cleanup_manifest=False)
            else:
                await self._fail("startup_timeout")
        except asyncio.CancelledError:
            if not spawn_task.done() or self._process is None:
                self._late_spawn_reaper = asyncio.create_task(
                    self._reap_late_spawn(spawn_task),
                    name="OverlayProcessManager:cancelled-spawn-reaper",
                )
            raise
        except OverlayPreparationError as error:
            await self._fail(error.failure_reason, exception=error)
        except FileNotFoundError as error:
            await self._fail("missing_executable", exception=error)
        except ValueError as error:
            await self._fail("manifest_invalid", exception=error)
        except OSError as error:
            await self._fail("spawn_failed", exception=error)

    async def _prepare_and_spawn(
        self,
        manifest: OverlayLaunchManifest,
    ) -> tuple[Path, Path, OverlayManagedProcess]:
        executable_path = await asyncio.to_thread(self.process_runner.prepare, manifest)
        self._executable_mtime = (
            executable_path.stat().st_mtime if executable_path.exists() else None
        )
        self._record_process(
            "spawn_requested",
            executable_path=executable_path,
            executable_mtime=self._executable_mtime,
        )
        self.process_runner.configure_runtime(
            quiet_tail_profile=self.quiet_tail_profile,
            handoff_experiment=self.handoff_experiment,
        )
        self._record_process(
            "runtime_configuration",
            quiet_tail_profile=(
                ("p05" if self.vr_compatibility_mode else "no_retry")
                if self.handoff_experiment == HANDOFF_EXPERIMENT_OFF
                else self.quiet_tail_profile
            ),
            handoff_experiment=self.handoff_experiment,
            experiment_only=self.handoff_experiment != HANDOFF_EXPERIMENT_OFF,
        )
        manifest_path = await asyncio.to_thread(self._write_manifest, manifest)
        self._manifest_path = manifest_path
        self._record_process("manifest_written", manifest_path=manifest_path)
        process = await self.process_runner.spawn(executable_path, manifest_path)
        self._attach_process_diagnostics(process)
        return executable_path, manifest_path, process

    def _late_spawn_settled(self) -> bool:
        reaper = self._late_spawn_reaper
        if reaper is None:
            return True
        if not reaper.done() or reaper.cancelled():
            return False
        reaper.result()
        self._late_spawn_reaper = None
        return True

    async def _reap_late_spawn(
        self,
        spawn_task: asyncio.Task[tuple[Path, Path, OverlayManagedProcess]],
    ) -> None:
        try:
            executable_path, manifest_path, process = await spawn_task
        except Exception as exc:
            self._emit_failure(
                "spawn_failed",
                stage="cleanup",
                fields={},
                exception=exc,
                cause=self._primary_diagnostics,
            )
            return
        self._executable_path = executable_path
        self._manifest_path = manifest_path
        self._process = process
        try:
            graceful_shutdown_complete = False
            if self.graceful_shutdown_request is not None:
                graceful_shutdown_complete = await self._request_graceful_shutdown_before_terminate(
                    process
                )
            if not graceful_shutdown_complete:
                await process.terminate()
            returncode = getattr(process, "returncode", None)
            if not isinstance(returncode, int) and self._last_exit_code is None:
                self._set_shutdown_failure("termination_unconfirmed")
                self.state = "failed"
                return
            if isinstance(returncode, int):
                self._last_exit_code = returncode
            self._shutdown_exit_confirmed = True
            await self._finish_process_readers(process)
            await self._drain_process_events(process)
            self._detach_process_lifecycle_sink(process)
            self._process = None
            self._cleanup_manifest()
        except Exception as exc:
            reason = (
                "shutdown_cleanup_failed"
                if self._shutdown_exit_confirmed or self._shutdown_reader_cleanup == "failed"
                else "termination_unconfirmed"
            )
            self._set_shutdown_failure(
                reason,
                fields={"cleanup_stage": "cleanup"},
                exception=exc,
            )
            self.state = "failed"

    async def _settle_diagnostic_dump(self) -> None:
        task = self._diagnostic_dump_task
        if task is None:
            return
        try:
            receipt = await asyncio.shield(task)
            self._emit_artifact_receipt(receipt)
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
            results = await asyncio.gather(task, return_exceptions=True)
            receipt = results[0] if results and isinstance(results[0], dict) else None
            if receipt is not None:
                self._emit_artifact_receipt(receipt)
            raise
        finally:
            if task.done() and self._diagnostic_dump_task is task:
                self._diagnostic_dump_task = None

    def _emit_artifact_receipt(self, receipt: dict[str, object]) -> None:
        logger.log(
            logging.INFO if receipt.get("outcome") == "written" else logging.WARNING,
            "[OverlayProcess] Artifact: overlay_instance_id=%s outcome=%s file=%s "
            "retained=%s omitted=%s truncated=%s retained_capture_complete=%s "
            "native_terminal_delivery=%s",
            self.overlay_instance_id,
            receipt.get("outcome"),
            receipt.get("file_name"),
            receipt.get("records_retained"),
            receipt.get("records_omitted"),
            receipt.get("records_truncated"),
            receipt.get("retained_capture_complete"),
            receipt.get("native_terminal_delivery_completeness"),
        )

    async def stop(self) -> str | None:
        retrying = self.stop_failure_reason is not None
        self.stop_failure_reason = None
        self.restart_scheduled = False
        try:
            if not self._late_spawn_settled():
                self._current_phase = "stopping"
                self._set_shutdown_failure("termination_unconfirmed")
                self.state = self._current_phase = "failed"
                return self.stop_failure_reason
            pending = self._pending_failure_cleanup
            if pending is not None:
                await self._complete_failure(
                    terminate_process=pending[0],
                    cleanup_manifest=pending[1],
                )
                self._pending_failure_cleanup = None
            await self._stop_owned_process(retrying=retrying)
            return self.stop_failure_reason
        except Exception:
            self.stop_failure_reason = self.stop_failure_reason or "shutdown_cleanup_failed"
            self.state = self._current_phase = "failed"
            raise
        finally:
            await self._settle_diagnostic_dump()
            receipt = self.shutdown_receipt()
            logger.log(
                logging.INFO if receipt["cleanup_succeeded"] else logging.WARNING,
                "[OverlayProcess] Shutdown: overlay_instance_id=%s target=%s "
                "graceful=%s forced=%s exit_confirmed=%s exit_code=%s "
                "reader_cleanup=%s cleanup_succeeded=%s terminal_cause=%s",
                self.overlay_instance_id,
                self.selected_target or "unknown",
                receipt["graceful_completed"],
                receipt["forced"],
                receipt["exit_confirmed"],
                receipt["exit_code"],
                receipt["reader_cleanup"],
                receipt["cleanup_succeeded"],
                receipt["terminal_cause"],
            )

    async def _stop_owned_process(self, *, retrying: bool) -> None:
        self.state = "stopping"
        self._current_phase = "stopping"
        self._shutdown_requested = True
        self._shutdown_cleanup_succeeded = False
        self._record_process("stop_requested")

        monitor_task = self._monitor_task
        self._monitor_task = None
        if monitor_task is not None:
            monitor_task.cancel()
            await asyncio.gather(monitor_task, return_exceptions=True)

        process = self._process
        if process is not None:
            settling_previous_exit = retrying and (
                self._last_exit_code is not None
                or isinstance(getattr(process, "returncode", None), int)
            )
            forced_this_attempt = False
            graceful_shutdown_complete = False
            if not settling_previous_exit and (
                self.graceful_shutdown_request is not None or self.runtime_stop_reason is not None
            ):
                graceful_shutdown_complete = await self._request_graceful_shutdown_before_terminate(
                    process,
                    request_already_sent=self._shutdown_request_sent,
                )
            elif not settling_previous_exit:
                self._shutdown_graceful_request = "unavailable"
            if (
                not graceful_shutdown_complete
                and getattr(process, "returncode", None) is None
                and self._last_exit_code is None
            ):
                self._shutdown_terminate_requested = True
                self._shutdown_forced = True
                forced_this_attempt = True
                self._record_process("terminate_requested", pid=getattr(process, "pid", None))
                try:
                    await process.terminate()
                except Exception as exc:
                    returncode = getattr(process, "returncode", None)
                    if isinstance(returncode, int):
                        self._last_exit_code = returncode
                        self._shutdown_exit_confirmed = True
                        self._shutdown_reader_cleanup = "failed"
                        cause = "shutdown_cleanup_failed"
                    else:
                        cause = "termination_unconfirmed"
                    self._set_shutdown_failure(
                        cause,
                        fields={"cleanup_stage": "process_terminate"},
                        exception=exc,
                    )
                    self.restart_scheduled = False
                    self._record_process(
                        cause,
                        pid=getattr(process, "pid", None),
                        accepted=False,
                        **safe_exception_fields(exc),
                    )
                    raise
            returncode = getattr(process, "returncode", None)
            if isinstance(returncode, int):
                self._last_exit_code = returncode
            if self._last_exit_code is None:
                self._set_shutdown_failure("termination_unconfirmed")
                self.state = self._current_phase = "failed"
                return
            self._shutdown_exit_confirmed = True
            try:
                await self._finish_process_readers(process)
            except Exception:
                self.state = "failed"
                self._current_phase = "failed"
                self.restart_scheduled = False
                raise
            await self._drain_process_events(process)
            self._record_process(
                "process_exited",
                pid=getattr(process, "pid", None),
                returncode=returncode,
            )
            if forced_this_attempt:
                self._set_shutdown_failure("shutdown_forced")
            elif not settling_previous_exit and self._last_exit_code != 0:
                self._set_shutdown_failure("runtime_exit_nonzero")
            elif (
                not settling_previous_exit
                and (
                    self.graceful_shutdown_request is not None
                    or self.runtime_stop_reason is not None
                )
                and not self._shutdown_terminal_received()
            ):
                self.native_evidence_state = "incomplete"
                self._set_shutdown_failure(
                    "shutdown_terminal_unavailable"
                    if self._shutdown_acknowledged or self.runtime_stop_reason is not None
                    else "shutdown_not_acknowledged"
                )
            self._note_outer_exit_for_cleanup(process)
            self._detach_process_lifecycle_sink(process)
            if self._process is process:
                self._process = None

        try:
            self._cleanup_manifest()
        except Exception as exc:
            self._set_shutdown_failure(
                "shutdown_cleanup_failed",
                fields={"cleanup_stage": "cleanup"},
                exception=exc,
            )
            self.state = "failed"
            self._current_phase = "failed"
            self.restart_scheduled = False
            raise
        if self._shutdown_terminal_cause is None and self.failure_reason is None:
            self.state = "off"
            self._current_phase = "off"
            self._shutdown_cleanup_succeeded = True
            if self.runtime_stop_reason is not None:
                self.runtime_stop_completed = self._shutdown_graceful_completed
        else:
            self.state = "failed"
            self._current_phase = "failed"
            self.restart_scheduled = False
        self._shutdown_requested = False
        self._shutdown_request_sent = False

    def mark_shutdown_requested(self, *, request_sent: bool = True) -> None:
        self._shutdown_requested = True
        self._shutdown_request_sent = request_sent
        self._record_process(
            "shutdown_requested",
            phase=self._current_phase,
            request_sent=request_sent,
        )

    def _build_manifest(self) -> OverlayLaunchManifest:
        return OverlayLaunchManifest(
            contract_version=OVERLAY_CONTRACT_VERSION,
            app_version=__version__,
            overlay_instance_id=self.overlay_instance_id,
            bridge_url=self.bridge_url,
            session_token=self.session_token,
            parent_pid=os.getpid(),
            startup_deadline_ms=self.startup_timeout_ms,
            log_dir=self.log_dir,
            log_level=self.log_level,
            locale=self.locale,
            vr_compatibility_mode=self.vr_compatibility_mode,
        )

    def _write_manifest(self, manifest: OverlayLaunchManifest) -> Path:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            suffix=".json",
            prefix="puripuly-overlay-",
            delete=False,
        ) as handle:
            json.dump(manifest.to_dict(), handle)
        return Path(handle.name)

    async def _wait_for_startup(self, deadline: float | None = None) -> None:
        if self._process is None:
            await self._fail("unknown")
            return

        event_task = self._create_task(
            self._process.next_event(),
            task_name="startup-next-event",
        )
        bridge_task = self._create_bridge_event_task()
        exit_task = self._create_task(
            self._process.wait_for_exit(),
            task_name="startup-process-wait",
        )
        self._active_process_event_task = event_task
        self._active_process_exit_task = exit_task
        remaining = (
            self.startup_timeout_ms / 1000.0
            if deadline is None
            else max(0.0, deadline - asyncio.get_running_loop().time())
        )
        timeout_task = self._create_task(
            asyncio.sleep(remaining),
            task_name="startup-timeout",
        )

        try:
            while True:
                pending_tasks: set[asyncio.Task[object]] = {exit_task, timeout_task}
                pending_tasks.add(event_task)
                if bridge_task is not None:
                    pending_tasks.add(bridge_task)
                done, _pending = await asyncio.wait(
                    pending_tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if event_task in done:
                    outcome = await self._handle_lifecycle_event(
                        event_task.result(), allow_ready=True
                    )
                    if outcome == "ready":
                        self._current_phase = "connected"
                        self._last_transition = "overlay_ready"
                        handoff_exit_task = exit_task
                        exit_task = None
                        self._monitor_task = self._create_task(
                            self._monitor_connected_process(exit_task=handoff_exit_task),
                            task_name="connected-process-monitor",
                        )
                        await asyncio.sleep(0)
                        if handoff_exit_task.done() and self._monitor_task is not None:
                            await asyncio.shield(self._monitor_task)
                        return
                    if outcome == "failed":
                        return
                    event_task = self._create_task(
                        self._process.next_event(),
                        task_name="startup-next-event",
                    )
                    self._active_process_event_task = event_task

                if bridge_task is not None and bridge_task in done:
                    outcome = await self._handle_lifecycle_event(
                        self._bridge_process_event(bridge_task.result()),
                        allow_ready=True,
                    )
                    if outcome == "ready":
                        self._current_phase = "connected"
                        self._last_transition = "bridge_ready"
                        handoff_exit_task = exit_task
                        exit_task = None
                        self._monitor_task = self._create_task(
                            self._monitor_connected_process(exit_task=handoff_exit_task),
                            task_name="connected-process-monitor",
                        )
                        await asyncio.sleep(0)
                        if handoff_exit_task.done() and self._monitor_task is not None:
                            await asyncio.shield(self._monitor_task)
                        return
                    if outcome == "failed":
                        return
                    bridge_task = self._create_bridge_event_task()

                if exit_task in done:
                    exit_code = exit_task.result()
                    self._last_exit_code = exit_code
                    self._record_process("process_exited", phase="startup", exit_code=exit_code)
                    if await self._settle_runtime_stop_exit(self._process, event_task, exit_code):
                        return
                    await self._fail(
                        self._map_exit_code_to_failure_reason(exit_code),
                        terminate_process=False,
                    )
                    return

                if timeout_task in done:
                    await self._fail(
                        "shutdown_terminal_unavailable"
                        if self.runtime_stop_reason is not None
                        else "startup_timeout"
                    )
                    return
        finally:
            for task in (event_task, bridge_task, exit_task, timeout_task):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(
                *[
                    task
                    for task in (event_task, bridge_task, exit_task, timeout_task)
                    if task is not None
                ],
                return_exceptions=True,
            )
            if self._active_process_event_task is event_task:
                self._active_process_event_task = None
            if self._active_process_exit_task is exit_task:
                self._active_process_exit_task = None

    async def _monitor_connected_process(
        self,
        exit_task: asyncio.Task[int | None] | None = None,
    ) -> None:
        process = self._process
        if process is None:
            return
        event_task = self._create_task(
            process.next_event(),
            task_name="connected-next-event",
        )
        bridge_task = self._create_bridge_event_task()
        if exit_task is None:
            exit_task = self._create_task(
                process.wait_for_exit(),
                task_name="connected-process-wait",
            )
        self._active_process_event_task = event_task
        self._active_process_exit_task = exit_task
        try:
            while True:
                pending_tasks: set[asyncio.Task[object]] = {exit_task}
                pending_tasks.add(event_task)
                if bridge_task is not None:
                    pending_tasks.add(bridge_task)
                done, _pending = await asyncio.wait(
                    pending_tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=(
                        max(0.0, self._runtime_stop_deadline - asyncio.get_running_loop().time())
                        if self._runtime_stop_deadline is not None
                        else None
                    ),
                )
                if not done:
                    await self._fail("shutdown_terminal_unavailable")
                    return

                if event_task in done:
                    if (
                        await self._handle_lifecycle_event(
                            event_task.result(),
                            allow_ready=False,
                        )
                        == "failed"
                    ):
                        return
                    event_task = self._create_task(
                        process.next_event(),
                        task_name="connected-next-event",
                    )
                    self._active_process_event_task = event_task

                if bridge_task is not None and bridge_task in done:
                    if (
                        await self._handle_lifecycle_event(
                            self._bridge_process_event(bridge_task.result()),
                            allow_ready=False,
                        )
                        == "failed"
                    ):
                        return
                    bridge_task = self._create_bridge_event_task()

                if exit_task in done:
                    exit_code = exit_task.result()
                    self._last_exit_code = exit_code
                    self._record_process("process_exited", phase="connected", exit_code=exit_code)
                    await self._reconcile_terminal_process_events(process, event_task)
                    if await self._settle_runtime_stop_exit(process, event_task, exit_code):
                        return
                    if self.state == "connected" and exit_code is not None:
                        if self._shutdown_requested and exit_code == 0:
                            try:
                                await self._finish_process_readers(process)
                            except Exception:
                                self.restart_scheduled = False
                                self.state = "failed"
                                self._current_phase = "failed"
                                return
                            await self._drain_process_events(process)
                            self._detach_process_lifecycle_sink(process)
                            self._process = None
                            self._cleanup_manifest()
                            self.state = "stopping"
                            self._current_phase = "expected_shutdown"
                        else:
                            await self._fail("runtime_crashed", terminate_process=False)
                    return
        finally:
            if self._active_process_event_task is event_task:
                await self._reconcile_terminal_process_events(process, event_task)
                self._active_process_event_task = None
            for task in (bridge_task, exit_task):
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(
                *[task for task in (bridge_task, exit_task) if task is not None],
                return_exceptions=True,
            )
            if self._active_process_exit_task is exit_task:
                self._active_process_exit_task = None

    def _create_bridge_event_task(self) -> asyncio.Task[dict[str, object]] | None:
        if self.bridge_messages is None:
            return None
        return self._create_task(
            self.bridge_messages.get(),
            task_name="bridge-message",
        )

    def _bridge_process_event(self, payload: dict[str, object]) -> _OverlayProcessEvent:
        return _OverlayProcessEvent(
            payload=payload,
            trust_origin=(
                "authenticated_bridge_reverse"
                if self.bridge_messages_authenticated
                else "bridge_reverse"
            ),
        )

    def _create_task(
        self,
        coroutine: Coroutine[Any, Any, Any],
        *,
        task_name: str,
    ) -> asyncio.Task[Any]:
        if self.task_factory is not None:
            return self.task_factory(coroutine, task_name=task_name)
        return asyncio.create_task(coroutine, name=f"OverlayProcessManager:{task_name}")

    async def _settle_runtime_stop_exit(
        self,
        process: OverlayManagedProcess,
        event_task: asyncio.Task[Any],
        exit_code: int | None,
    ) -> bool:
        if self.selected_target != "steamvr":
            return False
        readers_settled = False
        reader_failure: Exception | None = None
        try:
            await process.finish_readers()
            readers_settled = True
            self._shutdown_reader_cleanup = "complete"
        except Exception as exc:
            reader_failure = exc
        await self._reconcile_terminal_process_events(process, event_task)
        if self.runtime_stop_reason is None:
            return False
        if reader_failure is not None:
            self._shutdown_reader_cleanup = "failed"
            self._set_shutdown_failure(
                "shutdown_cleanup_failed",
                fields={"cleanup_stage": "reader_cleanup", **safe_exception_fields(reader_failure)},
            )
        self.restart_scheduled = False
        self._shutdown_exit_confirmed = type(exit_code) is int
        if exit_code != 0:
            self._set_shutdown_failure("runtime_exit_nonzero")
        elif not self._runtime_stop_terminal_received:
            self._set_shutdown_failure("shutdown_terminal_unavailable")
        if readers_settled:
            self._detach_process_lifecycle_sink(process)
            if self._process is process:
                self._process = None
            try:
                self._cleanup_manifest()
            except Exception as exc:
                self._set_shutdown_failure(
                    "shutdown_cleanup_failed",
                    fields={"cleanup_stage": "cleanup"},
                    exception=exc,
                )
        self.runtime_stop_completed = (
            readers_settled
            and self._shutdown_exit_confirmed
            and exit_code == 0
            and self._runtime_stop_terminal_received
            and self.failure_reason is None
            and self._shutdown_terminal_cause is None
        )
        self._shutdown_cleanup_succeeded = self.runtime_stop_completed
        self._shutdown_graceful_completed = self.runtime_stop_completed
        self.state = "off" if self.runtime_stop_completed else "failed"
        self._current_phase = self.state
        return True

    @staticmethod
    def _create_cleanup_task(
        coroutine: Coroutine[Any, Any, Any],
        *,
        task_name: str,
    ) -> asyncio.Task[Any]:
        return asyncio.create_task(coroutine, name=f"OverlayProcessManager:{task_name}")

    async def _handle_lifecycle_event(
        self,
        event: object,
        *,
        allow_ready: bool,
        trusted_process_event: bool = True,
    ) -> str:
        trusted_runtime_event = (
            isinstance(event, _OverlayProcessEvent)
            and event.trusted_process_event
            and self._process is not None
        )
        if isinstance(event, _OverlayProcessEvent):
            trusted_process_event = event.trusted_process_event
            event = event.payload
        if not isinstance(event, dict):
            self._record_process(
                "renderer_message_ignored",
                reason="malformed_message",
                accepted=False,
            )
            logger.warning(
                "[OverlayProcess] Ignoring malformed renderer message with type: %s",
                type(event).__name__,
            )
            return "ignored"

        event_type = str(event.get("type", ""))
        if event_type in {"startup_error", "runtime_error"}:
            event = project_child_failure(event)
        if event_type == "desktop_renderer_diagnostic":
            self._handle_desktop_renderer_diagnostic(event, trusted_process_event)
            return "ignored"
        self._record_process(
            "lifecycle_event",
            phase=self._current_phase,
            event_type=event_type,
            failure_reason=(
                safe_failure_reason(event.get("failure_reason"))
                if event.get("failure_reason") is not None
                else None
            ),
            startup_phase=None,
        )
        if event_type == "overlay_trace":
            component = event.get("component")
            trace_event = event.get("event")
            generation = event.get("generation")
            monotonic_ms = event.get("monotonic_ms")
            if (
                isinstance(component, str)
                and isinstance(trace_event, str)
                and (generation is None or self._is_non_negative_int(generation))
                and (monotonic_ms is None or self._is_finite_non_bool_number(monotonic_ms))
            ):
                phase = event.get("phase")
                if isinstance(phase, str):
                    self._last_trace_phase = phase
                self.record_lifecycle_trace(
                    component,
                    trace_event,
                    generation=generation,
                    monotonic_ms=monotonic_ms,
                    phase=phase,
                    accepted=event.get("accepted"),
                    event_generation=event.get("event_generation"),
                    geometry_authority=event.get("geometry_authority"),
                    canonical_bounds=event.get("canonical_bounds"),
                    observed_bounds=event.get("observed_bounds"),
                    pid=event.get("pid"),
                    parent_pid=event.get("parent_pid"),
                    endpoint_identity=event.get("endpoint_identity"),
                    returncode=event.get("returncode"),
                    kill_on_job_close=event.get("kill_on_job_close"),
                    job_failure_reason=event.get("job_failure_reason", event.get("reason")),
                    failure_phase=event.get("failure_phase", event.get("startup_phase")),
                    timeout_phase=event.get("timeout_phase"),
                )
            else:
                self._record_process(
                    "renderer_message_ignored",
                    reason="invalid_overlay_trace",
                    accepted=False,
                )
            return "ignored"
        if event_type == "runtime_stop_requested" or (
            event_type == "shutdown_complete" and event.get("stop_origin") == "openvr"
        ):
            if (
                not trusted_runtime_event
                or self.selected_target != "steamvr"
                or self.state not in {"starting", "connected", "stopping"}
                or event.get("overlay_instance_id") != self.overlay_instance_id
                or type(event.get("runtime_generation")) is not int
                or event.get("runtime_generation") != 1
                or event.get("stop_origin") != "openvr"
            ):
                return "ignored"
            try:
                reason = RuntimeStopReason(event.get("stop_reason"))
            except ValueError, TypeError:
                return "ignored"
            if event_type == "runtime_stop_requested":
                if self.runtime_stop_reason is None:
                    self.runtime_stop_reason = reason
                    self._runtime_stop_deadline = (
                        asyncio.get_running_loop().time() + self.graceful_shutdown_timeout_s
                    )
                    self.restart_scheduled = False
                    self._record_process("runtime_stop_admitted", stop_reason=reason.value)
            elif self.runtime_stop_reason == reason and event.get("cleanup_succeeded") is True:
                self._runtime_stop_terminal_received = True
                self._shutdown_complete_acknowledged = True
            return "ignored"
        if event_type in {"shutdown_ack", "shutdown_complete"}:
            if self.runtime_stop_reason is not None:
                return "ignored"
            if not trusted_process_event:
                self._record_process(
                    "renderer_message_ignored",
                    reason=f"untrusted_{event_type}",
                    accepted=False,
                )
                return "ignored"
            event_instance_id = event.get("overlay_instance_id")
            if event_instance_id != self.overlay_instance_id:
                self._record_process(
                    "renderer_message_ignored",
                    reason="stale_overlay_instance",
                    event_overlay_instance_id=event_instance_id,
                    accepted=False,
                )
                return "ignored"
            if not self._shutdown_acknowledged:
                self._shutdown_acknowledged = True
                self._record_process(
                    "graceful_shutdown_acknowledged",
                    acknowledgement_type=event_type,
                )
            if event_type == "shutdown_complete":
                self._shutdown_complete_acknowledged = True
            self._maybe_mark_desktop_cleanup_complete()
            return "ignored"
        if event_type == _DESKTOP_STARTUP_FIRST_VISIBLE_EVENT:
            self._handle_desktop_first_visible(event, trusted_process_event)
            return "ignored"
        if allow_ready and trusted_process_event and event_type == "overlay_ready":
            if self.runtime_stop_reason is not None:
                return "ignored"
            event_instance_id = event.get("overlay_instance_id")
            if event_instance_id != self.overlay_instance_id:
                self._record_process(
                    "renderer_message_ignored",
                    reason="stale_overlay_instance",
                    event_overlay_instance_id=event_instance_id,
                    generation=event.get("generation"),
                    accepted=False,
                )
                return "ignored"
            if event.get("runtime_generation") != 1:
                await self._fail("unsupported_binary")
                return "failed"
            capabilities = event.get("capabilities")
            if (
                not isinstance(capabilities, dict)
                or capabilities.get("execution_contract") != OVERLAY_EXECUTION_CONTRACT
                or capabilities.get("speaker_identity_presentation")
                != OVERLAY_SPEAKER_IDENTITY_CONTRACT
                or (
                    self.selected_target != "desktop"
                    and not self._supports_native_retry_ownership(event)
                )
            ):
                await self._fail("unsupported_binary")
                return "failed"
            ready_generation = event.get("generation")
            if ready_generation is not None and not self._is_positive_int(ready_generation):
                self._record_process(
                    "renderer_message_ignored",
                    reason="invalid_ready_generation",
                    accepted=False,
                )
                return "ignored"
            if ready_generation is not None and self._accepted_ready_generation is not None:
                self._record_process(
                    "renderer_message_ignored",
                    reason="duplicate_ready_generation",
                    generation=ready_generation,
                    accepted=False,
                )
                return "ignored"
            if isinstance(ready_generation, int):
                self._accepted_ready_generation = ready_generation
            self.state = "connected"
            self.failure_reason = None
            self.startup_failure_evidence = None
            return "ready"
        if event_type == "owner_status":
            if (
                event.get("overlay_instance_id") != self.overlay_instance_id
                or event.get("runtime_generation") != 1
            ):
                return "ignored"
            if not trusted_process_event:
                return "ignored"
            event = project_child_owner_status(event)
            self._record_native_status(event)
            if event.get("classification") == "terminal_failed":
                return "ignored"
            challenge_id = event.get("health_challenge_id")
            validated = event.get("health_challenge_validated") is True
            if (
                not validated
                or not isinstance(challenge_id, int)
                or isinstance(challenge_id, bool)
                or (
                    self._last_qualified_health_challenge_id is not None
                    and challenge_id <= self._last_qualified_health_challenge_id
                )
            ):
                return "ignored"
            self._last_qualified_health_challenge_id = challenge_id
            status_projection = (
                event.get("classification"),
                event.get("latest_handoff_revision"),
                event.get("desired_visible"),
                event.get("observed_runtime_visible"),
                event.get("primary_failure_reason"),
                event.get("cleanup_failure_reason"),
                event.get("steamvr_scene_app"),
                event.get("steamvr_version"),
            )
            if status_projection != self._last_owner_status_projection:
                self._last_owner_status_projection = status_projection
                logger.log(
                    (
                        logging.WARNING
                        if event.get("classification") in {"terminal_failed", "pose_unavailable"}
                        else logging.INFO
                    ),
                    "[Overlay] runtime_state overlay_instance_id=%s "
                    "presentation_classification=%s applied_revision=%s "
                    "primary_failure_reason=%s cleanup_failure_reason=%s steamvr_scene_app=%s "
                    "steamvr_version=%s",
                    self.overlay_instance_id,
                    event.get("classification"),
                    *(
                        "none" if event.get(key) is None else event.get(key)
                        for key in (
                            "latest_applied_revision",
                            "primary_failure_reason",
                            "cleanup_failure_reason",
                        )
                    ),
                    event.get("steamvr_scene_app") or "unknown",
                    event.get("steamvr_version") or "unknown",
                )
            current_covered = event.get("current_covered_handoff") is True
            observed_requested_hide = (
                event.get("confirmed_hide") is True
                and event.get("desired_visible") is False
                and event.get("observed_runtime_visible") is False
            )
            due_elapsed = event.get("due_elapsed_ms")
            healthy = (
                self.handoff_experiment == HANDOFF_EXPERIMENT_OFF
                and event.get("classification")
                in {"healthy_idle", "intentional_hidden", "no_drawable_content"}
                and isinstance(due_elapsed, (int, float))
                and not isinstance(due_elapsed, bool)
                and due_elapsed == 0
                and (current_covered or observed_requested_hide)
            )
            now = asyncio.get_running_loop().time()
            if healthy:
                if self._qualified_health_started_at is None:
                    self._qualified_health_started_at = now
                elif now - self._qualified_health_started_at >= 60.0:
                    self.restart_refill_ready = True
            else:
                self._qualified_health_started_at = None
            return "ignored"
        if event_type in {"startup_error", "runtime_error"}:
            wire_instance = event.get("overlay_instance_id")
            if wire_instance is not None and wire_instance != self.overlay_instance_id:
                return "ignored"
            wire_generation = event.get("runtime_generation")
            if wire_generation is not None and (
                type(wire_generation) is not int or wire_generation != 1
            ):
                return "ignored"
            if not trusted_process_event:
                return "ignored"
            self._record_native_status(event)
            startup_phase = event.get("startup_phase")
            if isinstance(startup_phase, str) and startup_phase in CHILD_PHASES:
                self._last_trace_phase = startup_phase
            startup_evidence = (
                self._extract_failure_evidence(event) if event_type == "startup_error" else None
            )
            await self._fail(
                self._extract_failure_reason(event),
                startup_evidence=startup_evidence,
            )
            return "failed"
        if event_type == "overlay_event":
            self._handle_renderer_event(event)
        return "ignored"

    def _supports_native_retry_ownership(self, event: dict[str, object]) -> bool:
        capabilities = event.get("capabilities")
        if not isinstance(capabilities, dict):
            return False
        capability = capabilities.get("native_presentation_retry")
        if not isinstance(capability, dict) or set(capability) != {"version", "ownership"}:
            return False
        return (
            type(capability.get("version")) is int and capability == OVERLAY_NATIVE_RETRY_CONTRACT
        )

    def _handle_desktop_first_visible(
        self, event: dict[str, object], trusted_process_event: bool
    ) -> None:
        if not trusted_process_event:
            self._record_process(
                "renderer_message_ignored",
                reason="untrusted_first_visible",
                accepted=False,
            )
            return
        event_instance_id = event.get("overlay_instance_id")
        if not isinstance(event_instance_id, str) or event_instance_id != self.overlay_instance_id:
            self._record_process(
                "renderer_message_ignored",
                reason="stale_overlay_instance",
                event_overlay_instance_id=event_instance_id,
                accepted=False,
            )
            return
        generation = event.get("generation")
        if not self._is_positive_int(generation):
            self._record_process(
                "renderer_message_ignored",
                reason="invalid_first_visible_generation",
                accepted=False,
            )
            return
        if self.selected_target != _DESKTOP_STARTUP_TARGET:
            self._record_process(
                "renderer_message_ignored",
                reason="non_desktop_first_visible",
                accepted=False,
            )
            return
        if self.state != "starting" or self._current_phase != "startup":
            self._record_process(
                "renderer_message_ignored",
                reason="post_terminal_first_visible",
                accepted=False,
            )
            return
        if self.desktop_first_visible or self._accepted_first_visible_generation is not None:
            self._record_process(
                "renderer_message_ignored",
                reason="duplicate_first_visible",
                generation=generation,
                accepted=False,
            )
            return
        if self._accepted_ready_generation is not None:
            self._record_process(
                "renderer_message_ignored",
                reason="post_terminal_first_visible",
                generation=generation,
                accepted=False,
            )
            return
        self._accepted_first_visible_generation = int(generation)
        self.desktop_first_visible = True
        self._record_process(
            "desktop_first_visible",
            generation=generation,
        )
        callback = self.first_visible_callback
        if callback is not None:
            try:
                callback()
            except Exception as exc:
                logger.warning(
                    "[OverlayProcess] First visible callback failed: exception_type=%s",
                    safe_exception_fields(exc)["exception_class"],
                )

    def _handle_desktop_renderer_diagnostic(
        self,
        event: dict[str, object],
        trusted_process_event: bool,
    ) -> None:
        if not trusted_process_event:
            return
        if event.get("overlay_instance_id") != self.overlay_instance_id:
            if self.diagnostics is not None:
                self.diagnostics.note_input_rejected("desktop_diagnostic_stale_instance")
            return
        if type(event.get("runtime_generation")) is not int or event.get("runtime_generation") != 1:
            if self.diagnostics is not None:
                self.diagnostics.note_input_rejected("desktop_diagnostic_stale_generation")
            return
        record = event.get("record")
        validated = validate_desktop_renderer_event(record) if isinstance(record, dict) else None
        if validated is None:
            if self.diagnostics is not None:
                self.diagnostics.note_input_rejected("desktop_diagnostic_invalid")
            return
        if self.diagnostics is not None:
            self.diagnostics.record_process(
                "desktop_renderer",
                **validated,
            )

    def _maybe_mark_desktop_cleanup_complete(self) -> None:
        if self._desktop_cleanup_complete or not self._shutdown_acknowledged:
            return
        if self._outer_renderer_exit_confirmed():
            self._desktop_cleanup_complete = True
            self._record_process("desktop_cleanup_complete")

    def _outer_renderer_exit_confirmed(self) -> bool:
        if self._last_exit_code is not None:
            return True
        process = self._process
        if process is not None and getattr(process, "returncode", None) is not None:
            return True
        exit_task = self._active_process_exit_task
        if exit_task is not None and exit_task.done() and not exit_task.cancelled():
            try:
                if exit_task.exception() is None and exit_task.result() is not None:
                    return True
            except asyncio.CancelledError, Exception:
                return False
        return False

    def _note_outer_exit_for_cleanup(self, process: OverlayManagedProcess | None) -> None:
        if self._desktop_cleanup_complete or not self._shutdown_acknowledged:
            return
        exit_confirmed = self._last_exit_code is not None
        if not exit_confirmed and process is not None:
            exit_confirmed = getattr(process, "returncode", None) is not None
        if not exit_confirmed:
            exit_confirmed = self._outer_renderer_exit_confirmed()
        if exit_confirmed:
            self._desktop_cleanup_complete = True
            self._record_process("desktop_cleanup_complete")

    def _handle_renderer_event(self, event: dict[str, object]) -> None:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            self._record_process(
                "renderer_message_ignored",
                event_type="overlay_event",
                reason="invalid_payload",
                accepted=False,
            )
            logger.warning("[OverlayProcess] Ignoring overlay_event without object payload")
            return

        renderer_event_type = payload.get("event")
        if renderer_event_type == "window_bounds_changed" and "generation" in payload:
            event_generation = payload.get("generation")
            if (
                self._accepted_ready_generation is None
                or event_generation != self._accepted_ready_generation
            ):
                self._record_process(
                    "renderer_event_dropped",
                    renderer_event=renderer_event_type,
                    reason="stale_generation",
                    generation=event_generation,
                    accepted=False,
                )
                return
        if not self._is_valid_renderer_event_payload(payload):
            self._record_process(
                "renderer_message_ignored",
                event_type="overlay_event",
                renderer_event=renderer_event_type,
                reason="invalid_payload",
                accepted=False,
            )
            logger.warning(
                "[OverlayProcess] Ignoring invalid renderer event: %r",
                renderer_event_type,
            )
            return

        if self.renderer_events is None:
            self._record_process(
                "renderer_event_diagnostic_only",
                renderer_event=renderer_event_type,
            )
            return

        if renderer_event_type == "window_bounds_changed" and "bounds_epoch" in payload:
            payload = dict(payload)
            payload.pop("bounds_epoch", None)
            event = {**event, "payload": payload}

        try:
            self.renderer_events.put_nowait(event)
        except asyncio.QueueFull:
            self._record_process(
                "renderer_event_dropped",
                renderer_event=renderer_event_type,
                accepted=False,
            )
            logger.warning(
                "[OverlayProcess] Dropping renderer event because controller queue is full: %s",
                renderer_event_type,
            )

    def _is_valid_renderer_event_payload(self, payload: dict[object, object]) -> bool:
        renderer_event_type = payload.get("event")
        if renderer_event_type == "window_bounds_changed":
            return self._is_valid_window_bounds_changed_payload(payload)
        if renderer_event_type == "interaction_mode_changed":
            return self._is_valid_interaction_mode_changed_payload(payload)
        if renderer_event_type == "reset_to_bottom_center_requested":
            return self._is_valid_reset_to_bottom_center_requested_payload(payload)
        return False

    def _is_valid_window_bounds_changed_payload(self, payload: dict[object, object]) -> bool:
        keys = set(payload)
        if not _WINDOW_BOUNDS_EVENT_KEYS.issubset(keys):
            return False
        if keys - _WINDOW_BOUNDS_EVENT_KEYS - _WINDOW_BOUNDS_EVENT_OPTIONAL_KEYS:
            return False
        source = payload.get("source")
        persist = payload.get("persist")
        if not isinstance(source, str) or source not in _WINDOW_BOUNDS_EVENT_PERSIST_RULES:
            return False
        if not isinstance(persist, bool):
            return False
        if persist is not _WINDOW_BOUNDS_EVENT_PERSIST_RULES[source]:
            return False
        if "bounds_epoch" in payload and not self._is_non_negative_int(payload.get("bounds_epoch")):
            return False
        if "generation" in payload and not self._is_positive_int(payload.get("generation")):
            return False
        return (
            self._is_finite_non_bool_number(payload.get("x"))
            and self._is_finite_non_bool_number(payload.get("y"))
            and self._is_number_at_least(payload.get("width"), _MIN_DESKTOP_WINDOW_WIDTH)
            and self._is_number_at_least(payload.get("height"), _MIN_DESKTOP_WINDOW_HEIGHT)
        )

    def _is_valid_interaction_mode_changed_payload(self, payload: dict[object, object]) -> bool:
        mode = payload.get("mode")
        return (
            set(payload) == _INTERACTION_MODE_EVENT_KEYS
            and isinstance(mode, str)
            and mode in _INTERACTION_MODE_EVENT_MODES
        )

    def _is_valid_reset_to_bottom_center_requested_payload(
        self,
        payload: dict[object, object],
    ) -> bool:
        return (
            set(payload) == _RESET_TO_BOTTOM_CENTER_EVENT_KEYS
            and payload.get("event") == "reset_to_bottom_center_requested"
        )

    @staticmethod
    def _is_finite_non_bool_number(value: object) -> bool:
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        )

    @staticmethod
    def _is_non_negative_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    @staticmethod
    def _is_positive_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    @classmethod
    def _is_number_at_least(cls, value: object, minimum: int) -> bool:
        return cls._is_finite_non_bool_number(value) and value >= minimum

    def _extract_failure_reason(self, event: dict[str, object]) -> str:
        failure_reason = event.get("failure_reason")
        return safe_failure_reason(failure_reason)

    def _extract_failure_evidence(self, event: dict[str, object]) -> dict[str, object] | None:
        evidence = event.get("evidence")
        if not isinstance(evidence, dict):
            return None
        wire_instance_id = event.get("overlay_instance_id")
        if not isinstance(wire_instance_id, str) or not wire_instance_id:
            return None
        stored = dict(evidence)
        nested_instance_id = stored.get("overlay_instance_id")
        if nested_instance_id is None:
            stored["overlay_instance_id"] = wire_instance_id
        elif nested_instance_id != wire_instance_id:
            return None
        return stored

    def _map_exit_code_to_failure_reason(self, exit_code: int | None) -> str:
        if exit_code is None:
            return "unknown"
        return _EXIT_CODE_TO_FAILURE_REASON.get(exit_code, "unknown")

    async def _next_shutdown_lifecycle_event(
        self,
        process: OverlayManagedProcess,
    ) -> tuple[object, ...]:
        if not self.bridge_messages_authenticated or self.bridge_messages is None:
            return (await process.next_event(),)
        process_task = asyncio.create_task(process.next_event())
        bridge_task = asyncio.create_task(self.bridge_messages.get())
        tasks = {process_task, bridge_task}
        try:
            done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            events: list[object] = []
            if process_task in done:
                events.append(process_task.result())
            if bridge_task in done:
                events.append(self._bridge_process_event(bridge_task.result()))
            return tuple(events)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _request_graceful_shutdown_before_terminate(
        self,
        process: OverlayManagedProcess,
        *,
        request_already_sent: bool = False,
    ) -> bool:
        request = self.graceful_shutdown_request
        if request is None and self.runtime_stop_reason is None:
            self._shutdown_graceful_request = "unavailable"
            self._record_process("graceful_shutdown_unavailable")
            return False

        timeout_s = max(0.0, float(self.graceful_shutdown_timeout_s))
        if timeout_s <= 0.0:
            self._shutdown_graceful_request = (
                "already_sent" if request_already_sent else "not_attempted"
            )
            self._record_process("graceful_shutdown_timeout", acknowledged=False)
            return False

        active_event_task = self._active_process_event_task
        if active_event_task is not None:
            await self._reconcile_terminal_process_events(process, active_event_task)
        if self._active_process_event_task is active_event_task:
            self._active_process_event_task = None

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        request_failed = False
        if self.runtime_stop_reason is not None:
            self._shutdown_graceful_request = "runtime_requested"
        elif request_already_sent:
            self._shutdown_graceful_request = "already_sent"
        else:
            try:
                await asyncio.wait_for(request(), timeout=timeout_s)
                self._shutdown_request_sent = True
                self._shutdown_graceful_request = "sent"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                request_failed = True
                self._shutdown_graceful_request = "failed"
                self._emit_failure(
                    "shutdown_cleanup_failed",
                    stage="cleanup",
                    fields={"cleanup_stage": "cleanup"},
                    exception=exc,
                    cause=self._primary_diagnostics,
                )
                self._record_process(
                    "graceful_shutdown_request_failed",
                    cleanup_stage="cleanup",
                    **safe_exception_fields(exc),
                )

        self._record_process(
            "graceful_close_requested",
            request_already_sent=request_already_sent,
            request_failed=request_failed,
        )
        ack_task: asyncio.Task[Any] | None = None
        if not self._shutdown_ack_received():
            ack_task = self._create_cleanup_task(
                self._next_shutdown_lifecycle_event(process),
                task_name="graceful-shutdown-ack",
            )
        exit_task = self._active_process_exit_task
        owns_exit_task = exit_task is None
        if exit_task is None:
            exit_task = self._create_cleanup_task(
                process.wait_for_exit(),
                task_name="graceful-shutdown-process-wait",
            )
            self._active_process_exit_task = exit_task
        acknowledged = self._shutdown_ack_received()
        failed_native_startup = (
            self.selected_target == "steamvr"
            and self.failure_reason is not None
            and self._last_transition not in {"overlay_ready", "bridge_ready"}
        )
        process_exited = self._process_exit_confirmed(process, exit_task)
        try:
            while True:
                if process_exited:
                    await self._finish_process_readers(process)
                    if ack_task is not None:
                        if (
                            self.bridge_messages_authenticated
                            and not ack_task.done()
                            and not failed_native_startup
                        ):
                            await asyncio.wait(
                                {ack_task},
                                timeout=max(0.0, deadline - loop.time()),
                            )
                        await self._reconcile_terminal_process_events(process, ack_task)
                        ack_task = None
                    else:
                        await self._drain_process_events(process)
                    acknowledged = self._shutdown_ack_received()
                    if not acknowledged:
                        break
                    self._last_exit_code = self._process_exit_code(process, exit_task)
                    self._record_process(
                        "graceful_shutdown_process_exit",
                        exit_code=self._last_exit_code,
                    )
                    self._shutdown_graceful_completed = (
                        self._shutdown_terminal_received()
                        and self._last_exit_code == 0
                        and self._shutdown_terminal_cause is None
                    )
                    self._maybe_mark_desktop_cleanup_complete()
                    return True
                remaining_s = deadline - loop.time()
                if remaining_s <= 0.0:
                    break
                wait_tasks: set[asyncio.Task[object]] = set()
                if not process_exited:
                    wait_tasks.add(exit_task)
                if ack_task is not None:
                    wait_tasks.add(ack_task)
                if not wait_tasks:
                    break
                done, _pending = await asyncio.wait(
                    wait_tasks,
                    timeout=remaining_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                if ack_task is not None and ack_task in done:
                    try:
                        events = ack_task.result()
                    except Exception as exc:
                        self._emit_failure(
                            "shutdown_cleanup_failed",
                            stage="cleanup",
                            fields={"cleanup_stage": "cleanup"},
                            exception=exc,
                            cause=self._primary_diagnostics,
                        )
                        break
                    for event in events:
                        await self._record_shutdown_lifecycle_event(event)
                    acknowledged = self._shutdown_ack_received()
                    ack_task = None
                    if not acknowledged:
                        ack_task = self._create_cleanup_task(
                            self._next_shutdown_lifecycle_event(process),
                            task_name="graceful-shutdown-ack",
                        )
                if exit_task in done:
                    if not exit_task.cancelled():
                        exit_task.result()
                    process_exited = self._process_exit_confirmed(process, exit_task)
                    if not process_exited:
                        break
        finally:
            process_exited = process_exited or self._process_exit_confirmed(process, exit_task)
            cleanup_tasks: list[asyncio.Task[object]] = []
            if ack_task is not None:
                if not ack_task.done():
                    ack_task.cancel()
                cleanup_tasks.append(ack_task)
            if owns_exit_task:
                if not exit_task.done():
                    exit_task.cancel()
                cleanup_tasks.append(exit_task)
            if cleanup_tasks:
                await asyncio.gather(*cleanup_tasks, return_exceptions=True)
            if owns_exit_task and self._active_process_exit_task is exit_task:
                self._active_process_exit_task = None

        self._record_process(
            "graceful_shutdown_unacknowledged" if process_exited else "graceful_shutdown_timeout",
            acknowledged=self._shutdown_acknowledged,
            process_exited=process_exited,
        )
        return False

    @staticmethod
    def _process_exit_confirmed(
        process: OverlayManagedProcess,
        exit_task: asyncio.Task[int | None],
    ) -> bool:
        _ = process
        if not exit_task.done() or exit_task.cancelled():
            return False
        try:
            return exit_task.exception() is None and exit_task.result() is not None
        except asyncio.CancelledError, Exception:
            return False

    @staticmethod
    def _process_exit_code(
        process: OverlayManagedProcess,
        exit_task: asyncio.Task[int | None],
    ) -> int | None:
        returncode = getattr(process, "returncode", None)
        if isinstance(returncode, int):
            return returncode
        if not exit_task.done() or exit_task.cancelled():
            return None
        try:
            result = exit_task.result()
        except asyncio.CancelledError, Exception:
            return None
        return result if isinstance(result, int) else None

    async def _fail(
        self,
        failure_reason: str,
        *,
        cleanup_manifest: bool = True,
        terminate_process: bool = True,
        startup_evidence: dict[str, object] | None = None,
        exception: BaseException | None = None,
    ) -> None:
        self.state = "failing"
        if self.failure_reason is None:
            self.startup_failure_evidence = (
                dict(startup_evidence) if isinstance(startup_evidence, dict) else None
            )
        self._set_shutdown_failure(
            failure_reason,
            fields={
                **(safe_exception_fields(exception) if exception is not None else {}),
                **(
                    {"winerror": self.startup_failure_evidence["win32_error"]}
                    if self.startup_failure_evidence
                    and type(self.startup_failure_evidence.get("win32_error")) is int
                    else {}
                ),
            },
            exception=exception,
        )
        failure_reason = self.failure_reason or failure_reason
        connected_session = self._last_transition in {"overlay_ready", "bridge_ready"}
        self.restart_scheduled = (
            connected_session and not self._shutdown_requested and self.runtime_stop_reason is None
        )
        self._current_phase = "failed"
        stdout_count = (
            len(self.diagnostics.child_stdout_lines) if self.diagnostics is not None else 0
        )
        stderr_count = (
            len(self.diagnostics.child_stderr_lines) if self.diagnostics is not None else 0
        )
        self._record_process(
            "failure",
            failure_reason=failure_reason,
            failure_phase=self._last_trace_phase or self._current_phase,
            phase=(
                "connected"
                if self._last_transition in {"overlay_ready", "bridge_ready"}
                else "startup"
            ),
            exit_code=self._last_exit_code,
            stdout_count=stdout_count,
            stderr_count=stderr_count,
        )

        if self.diagnostics is not None and not self._failure_dumped:
            self._diagnostic_dump_task = asyncio.create_task(
                self.diagnostics.dump_evidence(
                    outcome="failure",
                    failure_reason=failure_reason,
                    phase=(
                        "connected"
                        if self._last_transition in {"overlay_ready", "bridge_ready"}
                        else "startup"
                    ),
                    exit_code=self._last_exit_code,
                    manager_state="failed",
                    last_transition=self._last_transition,
                    manifest_path=self._manifest_path,
                    executable_path=self._executable_path,
                    executable_mtime=self._executable_mtime,
                    stdout_count=stdout_count,
                    stderr_count=stderr_count,
                    selected_target=self.selected_target,
                ),
                name="OverlayProcessManager:diagnostic-dump",
            )
            self._failure_dumped = True
        if (
            self.defer_startup_cleanup
            and not connected_session
            and self.selected_target == "steamvr"
            and failure_reason in {"steamvr_not_running", "steamvr_not_installed"}
        ):
            self._pending_failure_cleanup = (terminate_process, cleanup_manifest)
            self.state = "failed"
            return

        try:
            await self._complete_failure(
                terminate_process=terminate_process,
                cleanup_manifest=cleanup_manifest,
            )
        finally:
            await self._settle_diagnostic_dump()

    async def _complete_failure(
        self,
        *,
        terminate_process: bool,
        cleanup_manifest: bool,
    ) -> None:
        if self._late_spawn_reaper is not None:
            self.state = "failed"
            return
        process = self._process
        if terminate_process and process is not None:
            graceful_shutdown_complete = await self._request_graceful_shutdown_before_terminate(
                process
            )
            if (
                not graceful_shutdown_complete
                and getattr(process, "returncode", None) is None
                and self._last_exit_code is None
            ):
                self._shutdown_terminate_requested = True
                self._shutdown_forced = True
                self._record_process("terminate_requested", pid=getattr(process, "pid", None))
                try:
                    await process.terminate()
                except Exception as exc:
                    self._set_shutdown_failure(
                        "termination_unconfirmed",
                        fields={"cleanup_stage": "process_terminate"},
                        exception=exc,
                    )
                    self.restart_scheduled = False
                    self._record_process(
                        "termination_unconfirmed",
                        pid=getattr(process, "pid", None),
                        accepted=False,
                        **safe_exception_fields(exc),
                    )
                    self.state = "failed"
                    return
            try:
                await self._finish_process_readers(process)
            except Exception:
                self.restart_scheduled = False
                self.state = "failed"
                return
            returncode = getattr(process, "returncode", None)
            if isinstance(returncode, int):
                self._last_exit_code = returncode
                self._shutdown_exit_confirmed = True
            await self._drain_process_events(process)
            self._record_process(
                "process_exited",
                pid=getattr(process, "pid", None),
                returncode=getattr(process, "returncode", None),
            )
            self._note_outer_exit_for_cleanup(process)
            self._detach_process_lifecycle_sink(process)
            if self._process is process:
                self._process = None
        elif not terminate_process:
            if process is not None:
                try:
                    await self._finish_process_readers(process)
                except Exception:
                    self.restart_scheduled = False
                    self.state = "failed"
                    return
                await self._drain_process_events(process)
                self._note_outer_exit_for_cleanup(process)
                self._detach_process_lifecycle_sink(process)
            self._process = None

        if cleanup_manifest:
            self._cleanup_manifest()
        self.state = "failed"

    def _cleanup_manifest(self) -> None:
        manifest_path = self._manifest_path
        if manifest_path is None:
            return
        try:
            manifest_path.unlink()
        except FileNotFoundError:
            pass
        if self._manifest_path is manifest_path:
            self._manifest_path = None

    def _attach_process_diagnostics(self, process: OverlayManagedProcess) -> None:
        attach = getattr(process, "attach_diagnostics", None)
        if callable(attach) and self.diagnostics is not None:
            attach(self.diagnostics, overlay_instance_id=self.overlay_instance_id)
        attach_lifecycle_sink = getattr(process, "attach_lifecycle_sink", None)
        if callable(attach_lifecycle_sink):
            attach_lifecycle_sink(self._record_managed_process_lifecycle)

    def _record_managed_process_lifecycle(
        self,
        lifecycle_event: str,
        fields: dict[str, object],
    ) -> None:
        if lifecycle_event == "kill_requested":
            self._shutdown_kill_requested = True
            self._shutdown_forced = True
        elif lifecycle_event == "process_readers_cancelled":
            self._shutdown_reader_cleanup = "cancelled"
        elif lifecycle_event == "process_readers_finished":
            self._shutdown_reader_cleanup = "complete"
        elif lifecycle_event == "process_reader_cleanup_failed":
            self._shutdown_reader_cleanup = "failed"
            self._set_shutdown_failure("shutdown_cleanup_failed")
        elif lifecycle_event == "termination_unconfirmed":
            self._set_shutdown_failure("termination_unconfirmed")
        elif lifecycle_event == "native_diagnostic_loss":
            value = fields.get("diagnostic_dropped")
            if type(value) is int:
                self.native_diagnostic_dropped = value
                if self._last_native_loss is None:
                    self._record_native_status(fields)
        record_fields = dict(fields)
        if "event" in record_fields:
            record_fields["managed_event"] = record_fields.pop("event")
        self._record_process(lifecycle_event, **record_fields)

    @staticmethod
    def _detach_process_lifecycle_sink(process: OverlayManagedProcess) -> None:
        attach_lifecycle_sink = getattr(process, "attach_lifecycle_sink", None)
        if callable(attach_lifecycle_sink):
            attach_lifecycle_sink(None)

    async def _reconcile_terminal_process_events(
        self,
        process: OverlayManagedProcess,
        event_task: asyncio.Task[Any],
    ) -> None:
        if not event_task.done():
            event_task.cancel()
        results = await asyncio.gather(event_task, return_exceptions=True)
        events = results[0]
        if not isinstance(events, BaseException):
            if not isinstance(events, tuple):
                events = (events,)
            for event in events:
                await self._record_shutdown_lifecycle_event(event)
        await self._drain_process_events(process)

    async def _finish_process_readers(self, process: OverlayManagedProcess) -> None:
        try:
            await process.finish_readers()
        except Exception as exc:
            self._shutdown_reader_cleanup = "failed"
            diagnostics = self._emit_failure(
                "overlay_reader_cleanup_failed",
                stage="reader_cleanup",
                fields={"cleanup_stage": "reader_cleanup"},
                exception=exc,
                cause=self._primary_diagnostics,
            )
            self._set_shutdown_failure("shutdown_cleanup_failed", diagnostics=diagnostics)
            raise
        if self._shutdown_reader_cleanup != "failed":
            self._shutdown_reader_cleanup = "complete"

    async def _drain_process_events(self, process: OverlayManagedProcess) -> None:
        drain_events = getattr(process, "drain_events", None)
        if not callable(drain_events):
            return
        for event in drain_events():
            await self._record_shutdown_lifecycle_event(event)

    async def _record_shutdown_lifecycle_event(self, event: object) -> None:
        source_event = event
        if isinstance(event, _OverlayProcessEvent):
            event = event.payload
        if isinstance(event, dict):
            if event.get("type") in {"startup_error", "runtime_error"}:
                event = project_child_failure(event)
            if event.get("overlay_instance_id") not in (None, self.overlay_instance_id):
                return
            wire_generation = event.get("runtime_generation")
            if wire_generation is not None and (
                type(wire_generation) is not int or wire_generation != 1
            ):
                return
            safe_event = (
                dict(event)
                if event.get("type") in {"startup_error", "runtime_error"}
                else {
                    key: event[key]
                    for key in (
                        "type",
                        "failure_reason",
                        "startup_phase",
                        "classification",
                        "stage",
                        "cleanup_failure_reason",
                        "primary_failure_reason",
                        "diagnostic_dropped",
                        "reliable_delivery_failures",
                        "evidence_state",
                        "exit_code",
                        "runtime_generation",
                        "overlay_instance_id",
                        "stop_origin",
                        "stop_reason",
                        "cleanup_succeeded",
                    )
                    if key in event
                    and (isinstance(event[key], (str, int, float, bool)) or event[key] is None)
                }
            )
            for key in ("failure_reason", "primary_failure_reason", "cleanup_failure_reason"):
                if safe_event.get(key) is not None:
                    safe_event[key] = safe_failure_reason(safe_event[key])
            self._shutdown_evidence.append(safe_event)
            event_type = str(event.get("type", ""))
            if event_type in {
                "overlay_trace",
                "shutdown_ack",
                "shutdown_complete",
                "runtime_stop_requested",
                "owner_status",
            }:
                await self._handle_lifecycle_event(source_event, allow_ready=False)
                return
            if event_type in {"startup_error", "runtime_error"}:
                self._record_native_status(event)
                startup_phase = event.get("startup_phase")
                if isinstance(startup_phase, str) and startup_phase in CHILD_PHASES:
                    self._last_trace_phase = startup_phase
                cause = self._extract_failure_reason(event)
                self._set_shutdown_failure(cause)
                self._record_process(
                    "lifecycle_event",
                    event_type=event_type,
                    failure_reason=cause,
                    accepted=True,
                    reason="shutdown_terminal",
                )
                return
        else:
            event_type = ""
        self._record_process(
            "lifecycle_event",
            event_type=event_type,
            accepted=False,
            reason="shutdown_drain",
        )

    def _emit_failure(
        self,
        code: str,
        *,
        stage: str,
        fields: dict[str, object],
        cause: ErrorDiagnostics | None = None,
        exception: BaseException | None = None,
    ) -> ErrorDiagnostics:
        fields = dict(fields)
        native = fields.pop("native_failure", None)
        cleanup = fields.pop("cleanup_diagnostics", None)
        children: tuple[ErrorDiagnostics, ...] = (cause,) if cause is not None else ()
        if isinstance(cleanup, dict):
            children = (*children, deserialize_diagnostics(cleanup))
        if isinstance(native, dict):
            native_fields = {key: value for key, value in native.items() if key != "secondary"}
            secondary = native.get("secondary")
            native_cause = ErrorDiagnostics(
                component="overlay_process",
                operation="process_lifecycle",
                code=code,
                category="lifecycle",
                visibility="basic",
                content_policy="metadata_only",
                status_code=None,
                retry_after_ms=None,
                fields=native_fields,
                causes=(
                    (
                        ErrorDiagnostics(
                            component="overlay_process",
                            operation="process_lifecycle",
                            code=code,
                            category="lifecycle",
                            visibility="basic",
                            content_policy="metadata_only",
                            status_code=None,
                            retry_after_ms=None,
                            fields=secondary,
                        ),
                    )
                    if isinstance(secondary, dict)
                    else ()
                ),
            )
            children = (*children, native_cause)
        diagnostics = ErrorDiagnostics(
            component="overlay_process",
            operation="process_lifecycle",
            code=code,
            category="lifecycle",
            visibility="basic",
            content_policy="metadata_only",
            status_code=None,
            retry_after_ms=None,
            fields={
                key: value
                for key, value in {
                    "overlay_instance_id": self.overlay_instance_id,
                    **fields,
                }.items()
                if value is not None
            },
            generation=self._trace_generation,
            operation_id=(
                cause.operation_id
                if cause is not None
                else (
                    self.operation_id
                    if stage == "startup" or self._current_phase == "startup"
                    else None
                )
            ),
            request_id=(
                cause.request_id
                if cause is not None
                else (
                    self.request_id
                    if stage == "startup" or self._current_phase == "startup"
                    else None
                )
            ),
            cause_id=cause.diagnostic_id if cause else None,
            causes=children,
        )
        if exception is not None:
            source = exception_diagnostics(
                exception,
                component="overlay_process",
                operation="process_lifecycle",
                code=code,
                fields=diagnostics.fields,
            )
            diagnostics = replace(
                diagnostics,
                fields=source.fields,
                status_code=source.status_code,
                retry_after_ms=source.retry_after_ms,
                causes=(*children, *source.causes),
                causes_truncated=source.causes_truncated,
            )
        diagnostics = sanitize_diagnostics(diagnostics)
        self.failures = (*self.failures[-7:], diagnostics)
        emit_failure(
            logger,
            diagnostics,
            stage=stage,
            severity=(
                "info"
                if code == "stopped"
                else "warning" if code == "native_diagnostic_loss" else "error"
            ),
            disposition=(
                "cancelled"
                if code == "stopped"
                else "degraded" if code == "native_diagnostic_loss" else "failed"
            ),
        )
        return diagnostics

    def _record_native_status(self, event: dict[str, object]) -> None:
        primary = event.get("primary_failure_reason")
        if (
            primary is None
            and "primary_failure_reason" not in event
            and event.get("type") in {"startup_error", "runtime_error"}
        ):
            primary = event.get("failure_reason")
        cleanup = event.get("cleanup_failure_reason")
        if primary is not None and self.native_primary_failure_reason is None:
            self.native_primary_failure_reason = safe_failure_reason(primary)
        if cleanup is not None and self.native_cleanup_failure_reason is None:
            self.native_cleanup_failure_reason = safe_failure_reason(cleanup)
        for field_name, attribute in (
            ("diagnostic_dropped", "native_diagnostic_dropped"),
            ("reliable_delivery_failures", "native_reliable_delivery_failures"),
        ):
            value = event.get(field_name)
            if type(value) is int and 0 <= value < (1 << 63):
                setattr(self, attribute, value)
        evidence = event.get("evidence_state")
        if isinstance(evidence, str) and evidence in {
            "retained",
            "incomplete",
            "unavailable",
            "unknown",
        }:
            self.native_evidence_state = evidence
        elif primary is not None or cleanup is not None:
            self.native_evidence_state = "retained"
        fields = {
            "primary_failure_reason": self.native_primary_failure_reason,
            "cleanup_failure_reason": self.native_cleanup_failure_reason,
            "evidence_state": self.native_evidence_state,
            "diagnostic_dropped": self.native_diagnostic_dropped,
            "reliable_delivery_failures": self.native_reliable_delivery_failures,
            "native_failure": event.get("native_failure"),
            **{
                key: event[key]
                for key in (
                    "exception_class",
                    "cause_class_1",
                    "cause_class_2",
                    "cause_class_3",
                    "cause_class_4",
                    "errno",
                    "winerror",
                    "cleanup_stage",
                )
                if key in event
            },
        }
        status_key = tuple(fields.values()) + (
            event.get("rejected_records"),
            event.get("cleanup_native_failure"),
            event.get("cleanup_diagnostics"),
        )
        if status_key == self._last_native_status:
            return
        self._last_native_status = status_key
        self._record_process("native_status", **fields)
        if self.native_primary_failure_reason is not None and (
            self._primary_diagnostics is None or event.get("native_failure") is not None
        ):
            self._primary_diagnostics = self._emit_failure(
                self.native_primary_failure_reason,
                stage="native_terminal",
                fields=fields,
                cause=self._primary_diagnostics,
            )
        if self.native_cleanup_failure_reason is not None and (
            self._native_cleanup_diagnostics is None
            or event.get("cleanup_native_failure") is not None
            or event.get("cleanup_diagnostics") is not None
        ):
            self._native_cleanup_diagnostics = self._emit_failure(
                self.native_cleanup_failure_reason,
                stage="cleanup",
                fields={
                    **fields,
                    "native_failure": event.get("cleanup_native_failure"),
                    "cleanup_diagnostics": event.get("cleanup_diagnostics"),
                },
                cause=self._primary_diagnostics,
            )
            if self._primary_diagnostics is None:
                self._primary_diagnostics = self._native_cleanup_diagnostics
        loss = (
            self.native_diagnostic_dropped,
            self.native_reliable_delivery_failures,
            event.get("rejected_records"),
        )
        if loss != self._last_native_loss and any(
            type(value) is int and value > 0 for value in loss
        ):
            first_loss = self._last_native_loss is None
            self._last_native_loss = loss
            self.native_evidence_state = "incomplete"
            if first_loss:
                self._emit_failure(
                    "native_diagnostic_loss",
                    stage="native_diagnostic_delivery",
                    fields={
                        **fields,
                        "rejected_records": event.get("rejected_records"),
                        "evidence_state": "incomplete",
                    },
                    cause=self._primary_diagnostics,
                )

    def record_lifecycle_trace(
        self,
        component: str,
        event: str,
        **fields: object,
    ) -> None:
        self._record_process(
            "overlay_trace",
            trace_component=component,
            trace_event=event,
            **fields,
        )

    def _record_process(self, event: str, **fields: object) -> None:
        if self.diagnostics is not None:
            if fields.get("generation") is None:
                fields["generation"] = self._trace_generation
            if fields.get("selected_target") is None:
                fields["selected_target"] = self.selected_target
            if fields.get("fallback_reason") is None:
                fields["fallback_reason"] = self.fallback_reason
            if fields.get("geometry_authority") is None:
                fields["geometry_authority"] = self.geometry_authority
            if "parent_pid" not in fields:
                fields["parent_pid"] = os.getpid()
            if fields.get("phase") is None:
                fields["phase"] = self._current_phase
            if fields.get("accepted") is None:
                fields["accepted"] = True
            try:
                self.diagnostics.record_process(event, **fields)
            except Exception:
                return
