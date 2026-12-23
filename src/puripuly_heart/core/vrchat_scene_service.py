from __future__ import annotations

import asyncio
import logging
import ntpath
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import BinaryIO

from puripuly_heart.config.process_capture_resolution import (
    CurrentUserProcessSnapshotPort,
    ProcessSnapshot,
    ResolvedProcessCaptureIdentity,
)
from puripuly_heart.config.settings_vnext.schema import (
    CaptureTargetIntent,
    ProcessCaptureTargetIntent,
)
from puripuly_heart.core.audio.process_identity import (
    SystemProcessIdentityWatcher,
    WindowsCurrentUserProcessSnapshots,
    default_current_user_process_snapshots,
)
from puripuly_heart.core.audio.windows_process_table import snapshot_windows_processes
from puripuly_heart.core.diagnostics import emit_failure, safe_exception_fields
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.peer_sharing.contracts import RoomObservation
from puripuly_heart.core.vrchat_scene import SceneSnapshotProvider, VrchatSceneSnapshot
from puripuly_heart.core.vrchat_scene_events import UNAVAILABLE_SNAPSHOT, VrchatSceneEvent
from puripuly_heart.core.vrchat_scene_parser import parse_vrchat_scene_line
from puripuly_heart.core.vrchat_scene_tailer import (
    VrchatSceneLogCandidate,
    VrchatSceneLogTailer,
    VrchatSceneLogTruncated,
    default_vrchat_log_directory,
    process_holds_log,
)
from puripuly_heart.core.vrchat_scene_tracker import VrchatRoomTracker, VrchatScenePresenceTracker

logger = logging.getLogger(__name__)

_SCOPE_NAME = "VrchatSceneService"
_MONITOR_TASK = "monitor"
_DEFAULT_POLL_INTERVAL_S = 3.0
_DEFAULT_QUIESCENCE_S = 2.0
_VRCHAT_EXECUTABLE_BASENAME = "vrchat.exe"
_ROOM_POLL_INTERVAL_S = 0.5
type RoomObserver = Callable[[RoomObservation | None, bool], None]


def _scene_snapshots() -> CurrentUserProcessSnapshotPort:
    if sys.platform == "win32":
        return WindowsCurrentUserProcessSnapshots(
            scan=partial(
                snapshot_windows_processes,
                executable_basename=_VRCHAT_EXECUTABLE_BASENAME,
                report_unresolved=True,
            )
        )
    return default_current_user_process_snapshots()


def _create_time_of(instance_id: str | None) -> float | None:
    if not isinstance(instance_id, str):
        return None
    _head, separator, tail = instance_id.rpartition(":")
    if not separator or not tail:
        return None
    try:
        create_time = float(tail)
    except ValueError:
        return None
    if create_time <= 0:
        return None
    return create_time


def _is_newer(selected: VrchatSceneLogCandidate, current: VrchatSceneLogCandidate) -> bool:
    return (selected.name_time, selected.created, selected.modified) > (
        current.name_time,
        current.created,
        current.modified,
    )


@dataclass(slots=True)
class VrchatSceneService(SceneSnapshotProvider):
    snapshots: CurrentUserProcessSnapshotPort = field(default_factory=_scene_snapshots)
    watcher_factory: SystemProcessIdentityWatcher = field(
        default_factory=SystemProcessIdentityWatcher
    )
    log_directory: Path = field(default_factory=default_vrchat_log_directory)
    poll_interval_s: float = _DEFAULT_POLL_INTERVAL_S
    quiescence_s: float = _DEFAULT_QUIESCENCE_S
    log_owner: Callable[[int, BinaryIO], bool] = field(default=process_holds_log, repr=False)
    _pid: int | None = field(default=None, init=False, repr=False)
    _process_count: int | None = field(default=None, init=False, repr=False)
    _process_path: str | None = field(default=None, init=False, repr=False)
    _selected_vrchat: str | None = field(default=None, init=False, repr=False)
    _room_observer: RoomObserver | None = field(default=None, init=False, repr=False)
    _room_tracker: VrchatRoomTracker | None = field(default=None, init=False, repr=False)
    _room_state: tuple[RoomObservation | None, bool] = field(
        default=(None, True), init=False, repr=False
    )
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _scope: LifecycleScope = field(
        default_factory=lambda: LifecycleScope(_SCOPE_NAME), init=False, repr=False
    )
    _tracker: VrchatScenePresenceTracker = field(
        default_factory=VrchatScenePresenceTracker, init=False, repr=False
    )
    _tailer: VrchatSceneLogTailer[VrchatSceneEvent] = field(init=False, repr=False)
    _snapshot: VrchatSceneSnapshot = field(default=UNAVAILABLE_SNAPSHOT, init=False, repr=False)
    _generation: int = field(default=0, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)
    _in_lifecycle: bool = field(default=False, init=False, repr=False)
    _instance_id: str | None = field(default=None, init=False, repr=False)
    _log_candidate: VrchatSceneLogCandidate | None = field(default=None, init=False, repr=False)
    _last_activity: float = field(default=0.0, init=False, repr=False)
    _watch: object | None = field(default=None, init=False, repr=False)
    _process_observation_succeeded: bool | None = field(default=None, init=False, repr=False)
    _process_present: bool | None = field(default=None, init=False, repr=False)
    _observation_diagnostics: ErrorDiagnostics | None = field(default=None, init=False, repr=False)
    _file_failure_diagnostics: ErrorDiagnostics | None = field(default=None, init=False, repr=False)
    failure_diagnostics: ErrorDiagnostics | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.poll_interval_s <= 0:
            raise ValueError("scene poll interval must be positive")
        if self.quiescence_s < 0:
            raise ValueError("scene quiescence must be non-negative")
        self._tailer = VrchatSceneLogTailer(self.log_directory, parse_vrchat_scene_line)

    @property
    def owner_name(self) -> str:
        return _SCOPE_NAME

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def accepting_ingress(self) -> bool:
        return self._started

    def snapshot(self) -> VrchatSceneSnapshot:
        return self._snapshot

    def set_capture_target(self, target: CaptureTargetIntent) -> None:
        process = target.process
        path = process.executable_identity if process else None
        selected = None
        if path and ntpath.basename(path).casefold() == _VRCHAT_EXECUTABLE_BASENAME:
            selected = path
        if self._selected_vrchat != selected:
            self._selected_vrchat = selected
            if self._room_observer is not None:
                self._restart_room_replay()
                self._wake.set()

    def set_room_observer(self, callback: RoomObserver | None) -> None:
        previous = self._room_observer
        if previous is callback:
            return
        self._room_observer = None
        self._room_state = (None, True)
        self._room_tracker = None
        if previous is not None:
            previous(None, True)
        self._room_observer = callback
        self._process_count = None
        if callback is not None:
            self._restart_room_replay()
            callback(None, True)
        else:
            self._tailer.project_line = parse_vrchat_scene_line
            self._tailer.verify_owner = None
        self._wake.set()

    def room_state(self) -> tuple[RoomObservation | None, bool]:
        if self._room_state[0] is not None and not self._watch_healthy():
            return None, True
        return self._room_state

    def _publish_room(self, room: RoomObservation | None = None) -> None:
        observer = self._room_observer
        if observer is None:
            return
        required = not (
            self._started and self._process_count == 0 and self._selected_vrchat is None
        )
        state = (room, required)
        if state != self._room_state:
            self._room_state = state
            observer(*state)

    def _reset_room(self) -> None:
        self._room_tracker = None
        self._publish_room()

    def _new_tailer(self) -> VrchatSceneLogTailer[VrchatSceneEvent]:
        if self._room_observer is None or self._pid is None:
            return VrchatSceneLogTailer(self.log_directory, parse_vrchat_scene_line)
        return VrchatSceneLogTailer(
            self.log_directory,
            partial(parse_vrchat_scene_line, include_room=True),
            verify_owner=partial(self.log_owner, self._pid),
        )

    def _restart_room_replay(self) -> None:
        self._reset_room()
        self._tailer = self._new_tailer()
        self._log_candidate = None

    def lifecycle_owner_snapshot(self) -> dict[str, object]:
        return {
            "owner": self.owner_name,
            "status": self._snapshot.status,
            "in_lifecycle": self._in_lifecycle,
            "generation": self._generation,
            "process_observation_succeeded": self._process_observation_succeeded,
            "process_present": self._process_present,
            "observation_diagnostic_id": (
                self._observation_diagnostics.diagnostic_id
                if self._observation_diagnostics
                else None
            ),
            "file_observation_diagnostic_id": (
                self._file_failure_diagnostics.diagnostic_id
                if self._file_failure_diagnostics
                else None
            ),
        }

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        if self._scope.is_closed:
            self._scope = LifecycleScope(_SCOPE_NAME)
        self._generation += 1
        start_lifecycle_task(self._scope, self._run(), name=f"{_MONITOR_TASK}-{self._generation}")

    def stop_ingress(self) -> None:
        self._started = False
        self._generation += 1
        self._close_watch()
        self._watch = None
        self._in_lifecycle = False
        self._instance_id = None
        self._pid = None
        self._process_path = None
        self._process_count = None
        self._restart_room_replay()
        self._file_failure_diagnostics = None
        self._tracker.reset()
        self._publish_snapshot(UNAVAILABLE_SNAPSHOT)

    async def close(self) -> None:
        self.stop_ingress()
        scope = self._scope
        self._scope = LifecycleScope(_SCOPE_NAME)
        await scope.close()

    async def _run(self) -> None:
        while self._started:
            generation = self._generation
            try:
                await self._poll_once(generation)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._mark_file_failure(self._generation, error)
            interval = self.poll_interval_s
            if self._room_observer is not None:
                interval = min(interval, _ROOM_POLL_INTERVAL_S)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=interval)
            except TimeoutError:
                pass
            self._wake.clear()

    async def _poll_once(self, generation: int) -> None:
        if self._room_observer is None and self._in_lifecycle and self._watch_healthy():
            if generation != self._generation or not self._started:
                return
            await self._poll_log(generation)
            self._settle_if_quiet(generation)
            return
        tailer = self._tailer
        try:
            identity, count = await run_owned_thread_call(self._inspect_processes)
        except Exception as exc:
            if generation != self._generation or not self._started or tailer is not self._tailer:
                return
            self._process_observation_succeeded = False
            self._process_present = None
            self._snapshot = UNAVAILABLE_SNAPSHOT
            self._process_count = None
            self._reset_room()
            if self._observation_diagnostics is None:
                self._observation_diagnostics = self._diagnostics(
                    "vrchat_process_observation_failed",
                    "process_enumeration",
                    exc,
                    observation_succeeded=False,
                    process_present=None,
                )
            emit_failure(
                logger,
                self._observation_diagnostics,
                severity="warning",
                disposition="degraded",
                stage="process_enumeration",
            )
            return
        if generation != self._generation or not self._started or tailer is not self._tailer:
            return
        self._process_observation_succeeded = True
        self._process_present = identity is not None
        self._observation_diagnostics = None
        previous_count = self._process_count
        self._process_count = count
        if self._room_observer is not None:
            if count != 1:
                self._reset_room()
            elif previous_count != 1:
                self._restart_room_replay()
            if not self._watch_healthy():
                self._reset_room()
        if identity is None:
            self._end_lifecycle()
            return
        if not self._in_lifecycle or identity.instance_id != self._instance_id:
            self._begin_lifecycle(identity)
            if self._in_lifecycle:
                await self._poll_log(generation)
            return
        if self._room_observer is not None and count == 1 and not self._watch_healthy():
            self._close_watch()
            self._watch = None
            self._generation += 1
            generation = self._generation
            self._watch_process(identity)
            if not self._fresh(generation):
                return
            if self._watch_healthy():
                self._restart_room_replay()
        await self._poll_log(generation)
        self._settle_if_quiet(generation)

    def _watch_healthy(self) -> bool:
        watch = self._watch
        if watch is None or not self._in_lifecycle or self._instance_id is None:
            return False
        try:
            if not getattr(watch, "identity_verified", False):
                return False
            if not getattr(watch, "watch_thread_alive", False):
                return False
        except Exception:
            return False
        return True

    def _inspect_processes(self) -> tuple[ResolvedProcessCaptureIdentity | None, int]:
        count = 0
        best: ProcessSnapshot | None = None
        best_create = -1.0
        for item in self.snapshots.snapshots():
            executable_path = item.executable_path
            if not isinstance(executable_path, str) or not executable_path:
                count += 1
                continue
            if ntpath.basename(executable_path).casefold() != _VRCHAT_EXECUTABLE_BASENAME:
                continue
            count += 1
            if not item.is_current_user or item.pid <= 0:
                continue
            create_time = _create_time_of(item.instance_id)
            if create_time is None:
                continue
            if best is None or create_time > best_create:
                best = item
                best_create = create_time
        if best is None or not isinstance(best.executable_path, str) or not best.instance_id:
            return None, count
        target = ProcessCaptureTargetIntent.vrchat(best.executable_path)
        return (
            ResolvedProcessCaptureIdentity(
                pid=best.pid, target=target, instance_id=best.instance_id
            ),
            count,
        )

    def _begin_lifecycle(self, identity: ResolvedProcessCaptureIdentity) -> None:
        self._close_watch()
        self._watch = None
        self._in_lifecycle = True
        self._instance_id = identity.instance_id
        self._pid = identity.pid
        self._process_path = identity.target.executable_identity
        self._restart_room_replay()
        self._file_failure_diagnostics = None
        self._tracker.reset()
        self._publish_snapshot(self._tracker.snapshot())
        self._touch()
        self._watch_process(identity)

    def _watch_process(self, identity: ResolvedProcessCaptureIdentity) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        generation = self._generation
        instance_id = identity.instance_id
        try:
            self._watch = self.watcher_factory.watch(
                identity,
                lambda reason, diagnostics: loop.call_soon_threadsafe(
                    self._handle_terminal, generation, instance_id, reason, diagnostics
                ),
            )
            if not getattr(self._watch, "identity_verified", False):
                reason = getattr(self._watch, "terminal_reason", None)
                if reason is not None:
                    self._handle_terminal(
                        generation,
                        instance_id,
                        reason,
                        getattr(self._watch, "failure_diagnostics", None),
                    )
        except Exception as exc:
            self._watch = None
            emit_failure(
                logger,
                self._diagnostics("vrchat_process_watch_failed", "process_watch", exc),
                severity="warning",
                disposition="degraded",
                stage="process_watch",
            )

    def _end_lifecycle(self) -> None:
        if not self._in_lifecycle:
            if self._snapshot.status != "unavailable":
                self._publish_snapshot(UNAVAILABLE_SNAPSHOT)
            return
        self._generation += 1
        self._close_watch()
        self._watch = None
        self._in_lifecycle = False
        self._instance_id = None
        self._pid = None
        self._process_path = None
        self._restart_room_replay()
        self._file_failure_diagnostics = None
        self._tracker.reset()
        self._publish_snapshot(UNAVAILABLE_SNAPSHOT)

    def _handle_terminal(
        self,
        generation: int,
        instance_id: str,
        reason: str,
        diagnostics: ErrorDiagnostics | None,
    ) -> None:
        if generation != self._generation or not self._started:
            return
        if not self._in_lifecycle or instance_id != self._instance_id:
            return
        self._process_count = None
        self._reset_room()
        if reason == "identity_unavailable":
            if diagnostics is not None:
                self.failure_diagnostics = diagnostics
                emit_failure(
                    logger,
                    diagnostics,
                    severity="warning",
                    disposition="degraded",
                    stage="process_watch",
                )
            self._close_watch()
            self._watch = None
            return
        self._process_present = None
        self._end_lifecycle()

    async def _poll_log(self, generation: int) -> None:
        create_time = _create_time_of(self._instance_id)
        if create_time is None:
            return
        tailer = self._tailer
        current = self._log_candidate
        selected = await run_owned_thread_call(lambda: tailer.select_log(create_time))
        if not self._fresh(generation) or tailer is not self._tailer:
            return
        if self._room_observer is not None and not tailer.unique_candidate:
            self._reset_room()
        if selected is None:
            if current is None:
                return
        elif current is None or (
            selected.path != current.path
            and (tailer.unique_candidate or _is_newer(selected, current))
        ):
            await self._rebuild(generation, tailer, selected)
            return
        try:
            events = await run_owned_thread_call(tailer.read_new_lines)
        except VrchatSceneLogTruncated:
            if self._fresh(generation) and tailer is self._tailer and current is not None:
                await self._rebuild(generation, tailer, current)
            return
        except Exception as error:
            self._mark_file_failure(generation, error)
            return
        if not self._fresh(generation) or tailer is not self._tailer:
            return
        self._apply_events(events)
        if events:
            self._touch()
        self._settle_if_quiet(generation)

    async def _rebuild(
        self,
        generation: int,
        tailer: VrchatSceneLogTailer[VrchatSceneEvent],
        selected: VrchatSceneLogCandidate,
    ) -> None:
        self._reset_room()
        self._tracker.on_transition()
        self._publish_snapshot(self._tracker.snapshot())
        self._touch()
        try:
            events = await run_owned_thread_call(lambda: tailer.begin_replay(selected.path))
        except Exception as error:
            self._mark_file_failure(generation, error)
            return
        if not self._fresh(generation) or tailer is not self._tailer:
            return
        self._log_candidate = selected
        self._apply_events(events, replay=True)
        self._touch()
        self._settle_if_quiet(generation)

    def _settle_if_quiet(self, generation: int) -> None:
        if generation != self._generation or not self._started or not self._in_lifecycle:
            return
        if self._tracker.status != "syncing":
            return
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            return
        if now - self._last_activity < self.quiescence_s:
            return
        self._tracker.settle_if_quiet()
        self._publish_snapshot(self._tracker.snapshot())

    def _publish_snapshot(self, snapshot: VrchatSceneSnapshot) -> None:
        self._snapshot = snapshot

    def _mark_file_failure(self, generation: int, error: BaseException | None = None) -> None:
        if generation != self._generation or not self._started or not self._in_lifecycle:
            return
        if self._room_observer is not None:
            self._restart_room_replay()
        self._tracker.on_file_failure()
        self._snapshot = self._tracker.snapshot()
        if self._file_failure_diagnostics is None:
            self._file_failure_diagnostics = self._diagnostics(
                "vrchat_scene_log_read_failed", "scene_log_read", error
            )
            emit_failure(
                logger,
                self._file_failure_diagnostics,
                severity="warning",
                disposition="degraded",
                stage="scene_log_read",
            )

    def _apply_events(self, events: list[VrchatSceneEvent], *, replay: bool = False) -> None:
        self._file_failure_diagnostics = None
        trusted = (
            self._room_observer is not None
            and self._process_count == 1
            and (self._selected_vrchat is None or self._process_path == self._selected_vrchat)
            and self._tailer.owner_verified
            and self._watch_healthy()
        )
        if not trusted:
            self._reset_room()
        elif self._room_tracker is None:
            self._room_tracker = VrchatRoomTracker()
        for event in events:
            self._tracker.on_event(event)
            if self._room_tracker is not None:
                self._room_tracker.on_event(event)
                if not replay:
                    self._publish_room(self._room_tracker.observation())
        self._publish_snapshot(self._tracker.snapshot())
        if replay and self._room_tracker is not None:
            self._publish_room(self._room_tracker.observation())

    def _touch(self) -> None:
        try:
            self._last_activity = asyncio.get_running_loop().time()
        except RuntimeError:
            return

    def _fresh(self, generation: int) -> bool:
        return generation == self._generation and self._started and self._in_lifecycle

    def _close_watch(self) -> None:
        watch = self._watch
        if watch is None:
            return
        close = getattr(watch, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception as exc:
            emit_failure(
                logger,
                self._diagnostics("vrchat_process_watch_close_failed", "watch_close", exc),
                severity="warning",
                disposition="degraded",
                stage="watch_close",
            )

    def _diagnostics(
        self,
        code: str,
        phase: str,
        exception: BaseException | None = None,
        **fields: bool | None,
    ) -> ErrorDiagnostics:
        diagnostics = ErrorDiagnostics(
            component="vrchat_scene",
            operation=phase,
            code=code,
            category="lifecycle",
            visibility="basic",
            content_policy="metadata_only",
            status_code=None,
            retry_after_ms=None,
            fields={
                "phase": phase,
                **fields,
                **(safe_exception_fields(exception) if exception is not None else {}),
            },
            generation=self._generation,
        )
        self.failure_diagnostics = diagnostics
        return diagnostics


__all__ = ["VrchatSceneService"]
