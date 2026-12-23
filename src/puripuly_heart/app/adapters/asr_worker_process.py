from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import secrets
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from puripuly_heart.app.ports.asr_worker import (
    ASRWorkerActivation,
    ASRWorkerClientPort,
    ASRWorkerClosedError,
    ASRWorkerDevice,
    ASRWorkerEvent,
    ASRWorkerMode,
    ASRWorkerProcessFactoryPort,
    ASRWorkerRequestError,
    ASRWorkerTranscription,
)
from puripuly_heart.core.diagnostics import (
    emit_failure,
    exception_diagnostics,
    safe_exception_fields,
    sanitize_diagnostic_fields,
)
from puripuly_heart.core.gpu_devices import managed_process_environment
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.runtime_layout import current_runtime_layout

ASR_WORKER_CONTRACT_VERSION = 3
ASR_WORKER_EXECUTABLE_NAME = "PuriPulyHeartASRWorker.exe"
_MAX_FRAME_BYTES = 4 * 1024 * 1024
_STDERR_FAILURE_FLUSH_SECONDS = 0.05

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _StartupCleanupDebt:
    server: asyncio.AbstractServer | None
    temporary_directory: tempfile.TemporaryDirectory[str]
    process: asyncio.subprocess.Process | None = None
    server_closed: bool = False
    temporary_directory_closed: bool = False
    failures: tuple[dict[str, object], ...] = ()
    primary_diagnostics: ErrorDiagnostics | None = None


@dataclass(slots=True)
class DefaultASRWorkerProcessFactory(ASRWorkerProcessFactoryPort):
    executable_path: Path | None = None
    command_prefix: tuple[str, ...] = ()
    startup_timeout_s: float = 10.0
    request_timeout_s: float = 300.0
    decode_timeout_s: float = 30.0
    heartbeat_interval_ms: int = 500
    heartbeat_timeout_s: float = 3.0
    cooperative_shutdown_s: float = 2.0
    terminate_grace_s: float = 1.0
    _startup_cleanup_debt: list[_StartupCleanupDebt] = field(default_factory=list, repr=False)
    _startup_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def startup_cleanup_snapshot(self) -> dict[str, object]:
        return {
            "pending_startups": len(self._startup_cleanup_debt),
            "close_complete": not self._startup_cleanup_debt,
            "cleanup_failures": [
                dict(failure) for debt in self._startup_cleanup_debt for failure in debt.failures
            ],
        }

    async def close_pending_startups(self) -> None:
        failures: list[dict[str, object]] = []
        for debt in tuple(self._startup_cleanup_debt):
            await self._cleanup_startup(debt)
            failures.extend(debt.failures)
            if (
                debt.server_closed
                and debt.temporary_directory_closed
                and (debt.process is None or debt.process.returncode is not None)
            ):
                self._startup_cleanup_debt.remove(debt)
        if self._startup_cleanup_debt:
            raise ASRWorkerClosedError(
                "worker startup cleanup incomplete",
                code="startup_cleanup_failed",
                cleanup_failures=tuple(failures),
                cleanup_complete=False,
            )

    async def _cleanup_startup(self, debt: _StartupCleanupDebt) -> None:
        failures: list[dict[str, object]] = []
        if not debt.server_closed:
            try:
                if debt.server is not None:
                    debt.server.close()
                    await debt.server.wait_closed()
                debt.server_closed = True
            except Exception as exc:
                failures.append(
                    _asr_cleanup_failure("server_close", exc, cause=debt.primary_diagnostics)
                )
        if debt.process is not None and debt.process.returncode is None:
            try:
                await _terminate_process(debt.process, terminate_grace_s=self.terminate_grace_s)
            except Exception as exc:
                failures.append(
                    _asr_cleanup_failure("process_terminate", exc, cause=debt.primary_diagnostics)
                )
        if debt.process is None or debt.process.returncode is not None:
            try:
                debt.temporary_directory.cleanup()
                debt.temporary_directory_closed = True
            except Exception as exc:
                failures.append(
                    _asr_cleanup_failure("temp_cleanup", exc, cause=debt.primary_diagnostics)
                )
        debt.failures = tuple(failures)

    async def start(
        self,
        *,
        mode: ASRWorkerMode,
        cuda_dir: Path | None = None,
        operation_id: str | None = None,
        request_id: str | None = None,
    ) -> ASRWorkerClientPort:
        async with self._startup_lock:
            return await self._start_owned(
                mode=mode,
                cuda_dir=cuda_dir,
                operation_id=operation_id,
                request_id=request_id,
            )

    async def _start_owned(
        self,
        *,
        mode: ASRWorkerMode,
        cuda_dir: Path | None,
        operation_id: str | None,
        request_id: str | None,
    ) -> ASRWorkerClientPort:
        if self._startup_cleanup_debt:
            raise ASRWorkerClosedError(
                "worker startup cleanup incomplete",
                code="startup_cleanup_failed",
                cleanup_complete=False,
            )
        executable = (self.executable_path or self.resolve_default_executable()).resolve()
        if not executable.is_file():
            error = ASRWorkerClosedError(
                "worker executable unavailable", code="worker_executable_missing"
            )
            missing = FileNotFoundError(executable)
            error.__cause__ = missing
            error.failure_diagnostics = _emit_asr_failure(
                error.code,
                stage="startup",
                exception=error,
                operation_id=operation_id,
                request_id=request_id,
            )
            raise error from missing
        session_id = uuid4().hex
        auth_token = secrets.token_hex(32)
        temporary_directory = tempfile.TemporaryDirectory(prefix="puripuly-asr-worker-")
        manifest_path = Path(temporary_directory.name) / "launch.json"
        connection_queue: asyncio.Queue[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = (
            asyncio.Queue()
        )

        def accept_connection(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            connection_queue.put_nowait((reader, writer))

        debt = _StartupCleanupDebt(None, temporary_directory)
        self._startup_cleanup_debt.append(debt)
        process: asyncio.subprocess.Process | None = None
        try:
            server = await asyncio.start_server(
                accept_connection,
                host="127.0.0.1",
                port=0,
                limit=_MAX_FRAME_BYTES + 1,
            )
            debt.server = server
            socket = server.sockets[0] if server.sockets else None
            if socket is None:
                raise ASRWorkerClosedError(
                    "worker listener did not bind", code="listener_bind_failed"
                )
            port = int(socket.getsockname()[1])
            manifest = {
                "contract_version": ASR_WORKER_CONTRACT_VERSION,
                "session_id": session_id,
                "auth_token": auth_token,
                "connect_host": "127.0.0.1",
                "connect_port": port,
                "heartbeat_interval_ms": self.heartbeat_interval_ms,
                "mode": mode,
            }
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=True, separators=(",", ":")),
                encoding="utf-8",
            )
            os.chmod(manifest_path, 0o600)
            env = managed_process_environment(executable)
            if mode == "persistent" and cuda_dir is not None:
                directory = str(cuda_dir.resolve())
                env["PURIPULY_ASR_CUDA_DIR"] = directory
                env["PATH"] = os.pathsep.join((directory, env["PATH"]))
            process = await asyncio.create_subprocess_exec(
                *self.command_prefix,
                str(executable),
                "--config",
                str(manifest_path),
                cwd=executable.parent,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            debt.process = process
            reader, writer = await self._accept_authenticated_connection(
                connection_queue,
                session_id=session_id,
                auth_token=auth_token,
                process=process,
            )
        except BaseException as primary:
            debt.primary_diagnostics = _emit_asr_failure(
                (
                    primary.code
                    if isinstance(primary, ASRWorkerClosedError)
                    else (
                        "worker_startup_cancelled"
                        if isinstance(primary, asyncio.CancelledError)
                        else "worker_startup_failed"
                    )
                ),
                stage="startup",
                exception=primary,
                fields={
                    "worker_session_id": session_id,
                    **({"exit_code": process.returncode} if process else {}),
                },
                severity="info" if isinstance(primary, asyncio.CancelledError) else "error",
                disposition=(
                    "cancelled" if isinstance(primary, asyncio.CancelledError) else "failed"
                ),
                operation_id=operation_id,
                request_id=request_id,
            )
            await self._cleanup_startup(debt)
            complete = (
                debt.server_closed
                and debt.temporary_directory_closed
                and (process is None or process.returncode is not None)
            )
            if complete:
                self._startup_cleanup_debt.remove(debt)
            if isinstance(primary, ASRWorkerClosedError):
                primary.cleanup_failures = debt.failures
                primary.cleanup_complete = complete
                primary.failure_diagnostics = debt.primary_diagnostics
            if not complete:
                _emit_asr_failure(
                    "startup_cleanup_failed",
                    stage="cleanup",
                    fields={"close_complete": False, "evidence_state": "incomplete"},
                    cause=debt.primary_diagnostics,
                )
            raise
        server.close()
        self._startup_cleanup_debt.remove(debt)
        return _DefaultASRWorkerClient(
            process=process,
            server=server,
            reader=reader,
            writer=writer,
            session_id=session_id,
            temporary_directory=temporary_directory,
            request_timeout_s=self.request_timeout_s,
            decode_timeout_s=self.decode_timeout_s,
            heartbeat_timeout_s=self.heartbeat_timeout_s,
            cooperative_shutdown_s=self.cooperative_shutdown_s,
            terminate_grace_s=self.terminate_grace_s,
        )

    async def _accept_authenticated_connection(
        self,
        queue: asyncio.Queue[tuple[asyncio.StreamReader, asyncio.StreamWriter]],
        *,
        session_id: str,
        auth_token: str,
        process: asyncio.subprocess.Process,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout_s
        scope = LifecycleScope(f"asr-worker-startup-{session_id}")
        process_wait = start_lifecycle_task(scope, process.wait(), name="process-wait")
        attempt = 0
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise ASRWorkerClosedError(
                        "worker authentication timed out", code="authentication_timeout"
                    )
                attempt += 1
                connection_wait = start_lifecycle_task(
                    scope,
                    queue.get(),
                    name=f"connection-wait-{attempt}",
                )
                done, _pending = await asyncio.wait(
                    {connection_wait, process_wait},
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if process_wait in done:
                    raise ASRWorkerClosedError(
                        f"worker exited before authentication with code {process_wait.result()}",
                        code="worker_process_exited",
                        exit_code=process_wait.result(),
                    )
                if connection_wait not in done:
                    raise ASRWorkerClosedError(
                        "worker authentication timed out", code="authentication_timeout"
                    )
                reader, writer = connection_wait.result()
                remaining = deadline - loop.time()
                if remaining <= 0:
                    await _close_writer(writer)
                    raise ASRWorkerClosedError("worker authentication timed out")
                frame_wait = start_lifecycle_task(
                    scope,
                    reader.readline(),
                    name=f"authentication-frame-{attempt}",
                )
                done, _pending = await asyncio.wait(
                    {frame_wait, process_wait},
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if process_wait in done:
                    await _close_writer(writer)
                    raise ASRWorkerClosedError(
                        f"worker exited before authentication with code {process_wait.result()}"
                    )
                if frame_wait not in done:
                    await _close_writer(writer)
                    raise ASRWorkerClosedError("worker authentication timed out")
                raw = frame_wait.result()
                try:
                    payload = _decode_frame(raw)
                except ASRWorkerClosedError:
                    await _close_writer(writer)
                    continue
                if _authenticated(
                    payload,
                    session_id=session_id,
                    auth_token=auth_token,
                ):
                    return reader, writer
                await _close_writer(writer)
        finally:
            await scope.close()

    @classmethod
    def default_executable_candidates(
        cls,
        *,
        sys_executable: Path | None = None,
        repo_root: Path | None = None,
    ) -> tuple[Path, Path]:
        if sys_executable is None and repo_root is None:
            layout = current_runtime_layout()
            if layout.host_kind == "source":
                executable = layout.native("asr_worker", ASR_WORKER_EXECUTABLE_NAME)
            else:
                executable = layout.native(ASR_WORKER_EXECUTABLE_NAME)
            return executable, executable
        executable = (sys_executable or Path(sys.executable)).resolve()
        root = repo_root or Path(__file__).resolve().parents[4]
        return (
            executable.with_name(ASR_WORKER_EXECUTABLE_NAME),
            root / "build" / "asr_worker" / ASR_WORKER_EXECUTABLE_NAME,
        )

    @classmethod
    def resolve_default_executable(
        cls,
        *,
        sys_executable: Path | None = None,
        repo_root: Path | None = None,
    ) -> Path:
        packaged, staged = cls.default_executable_candidates(
            sys_executable=sys_executable,
            repo_root=repo_root,
        )
        if packaged.is_file():
            return packaged
        if staged.is_file():
            return staged
        return packaged


@dataclass(slots=True)
class _DefaultASRWorkerClient(ASRWorkerClientPort):
    process: asyncio.subprocess.Process
    server: asyncio.AbstractServer
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    session_id: str
    temporary_directory: tempfile.TemporaryDirectory[str]
    request_timeout_s: float
    decode_timeout_s: float
    heartbeat_timeout_s: float
    cooperative_shutdown_s: float
    terminate_grace_s: float
    _scope: LifecycleScope = field(init=False, repr=False)
    _pending: dict[str, asyncio.Future[dict[str, object]]] = field(
        init=False, default_factory=dict, repr=False
    )
    _transcriptions: dict[str, float] = field(init=False, default_factory=dict, repr=False)
    _events: asyncio.Queue[ASRWorkerEvent | None] = field(init=False, repr=False)
    _write_lock: asyncio.Lock = field(init=False, repr=False)
    _close_lock: asyncio.Lock = field(init=False, repr=False)
    _close_complete: asyncio.Event = field(init=False, repr=False)
    _last_heartbeat: float = field(init=False, repr=False)
    _terminal_error: ASRWorkerClosedError | None = field(init=False, default=None, repr=False)
    _stderr_line_count: int = field(init=False, default=0, repr=False)
    _stderr_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)
    _closing: bool = field(init=False, default=False, repr=False)
    _writer_closed: bool = field(init=False, default=False, repr=False)
    _server_closed: bool = field(init=False, default=False, repr=False)
    _tasks_closed: bool = field(init=False, default=False, repr=False)
    _temporary_directory_closed: bool = field(init=False, default=False, repr=False)
    _cleanup_failures: tuple[dict[str, object], ...] = field(init=False, default=())
    _terminal_diagnostics: ErrorDiagnostics | None = field(init=False, default=None, repr=False)
    _close_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    _writer_close_task: asyncio.Task[None] | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self._scope = LifecycleScope(f"asr-worker-client-{self.session_id}")
        self._events = asyncio.Queue()
        self._write_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._close_complete = asyncio.Event()
        self._last_heartbeat = time.monotonic()
        self._stderr_line_count = 0
        start_lifecycle_task(self._scope, self._read_frames(), name="frame-reader")
        start_lifecycle_task(self._scope, self._monitor_process(), name="process-monitor")
        start_lifecycle_task(self._scope, self._monitor_heartbeat(), name="heartbeat-monitor")
        if self.process.stdout is not None:
            start_lifecycle_task(
                self._scope,
                self._drain_stream(self.process.stdout),
                name="stdout-drain",
            )
        if self.process.stderr is not None:
            self._stderr_task = start_lifecycle_task(
                self._scope,
                self._capture_stderr(self.process.stderr),
                name="stderr-capture",
            )

    @property
    def pid(self) -> int | None:
        return self.process.pid

    @property
    def is_closed(self) -> bool:
        return self._close_complete.is_set()

    @property
    def temporary_directory_path(self) -> Path:
        return Path(self.temporary_directory.name)

    @property
    def returncode(self) -> int | None:
        return self.process.returncode

    async def discover(self) -> tuple[ASRWorkerDevice, ...]:
        payload = await self._request("discover")
        raw_devices = payload.get("devices")
        if not isinstance(raw_devices, list):
            raise ASRWorkerClosedError("worker discovery response is invalid")
        return tuple(_device_from_payload(item) for item in raw_devices)

    async def activate(
        self,
        *,
        model_path: Path,
        device_id: str,
        backend: Literal["cpu", "vulkan", "cuda"] = "vulkan",
        channel: Literal["self", "peer"] | None = None,
        n_threads: int = 2,
    ) -> ASRWorkerActivation:
        payload = await self._request(
            "activate",
            model_path=str(model_path.resolve()),
            device_id=device_id,
            backend=backend,
            channel=channel,
            n_threads=n_threads,
        )
        raw_activation = payload.get("activation")
        if not isinstance(raw_activation, dict):
            raise ASRWorkerClosedError("worker activation response is invalid")
        raw_device = raw_activation.get("device")
        if not isinstance(raw_device, dict):
            raise ASRWorkerClosedError("worker activation device is invalid")
        return ASRWorkerActivation(
            device=_device_from_payload(raw_device),
            model_load_seconds=_required_float(raw_activation, "model_load_seconds"),
            warmup_seconds=_required_float(raw_activation, "warmup_seconds"),
            model_arch=_optional_string(raw_activation, "model_arch"),
            backend=_optional_string(raw_activation, "backend"),
        )

    async def transcribe(
        self,
        *,
        request_id: str,
        channel: Literal["self", "peer"],
        audio_path: Path,
        language_hint: str | None = None,
        on_request_sent: Callable[[], None] | None = None,
    ) -> ASRWorkerTranscription:
        payload = await self._request(
            "transcribe",
            request_id=request_id,
            on_request_sent=on_request_sent,
            channel=channel,
            audio_path=str(audio_path.resolve()),
            language_hint=language_hint,
        )
        if payload.get("channel") != channel:
            raise ASRWorkerClosedError(
                "worker transcription channel is invalid", code="channel_mismatch"
            )
        raw_transcription = payload.get("transcription")
        if not isinstance(raw_transcription, dict):
            raise ASRWorkerClosedError("worker transcription response is invalid")
        text = raw_transcription.get("text")
        detected_language = raw_transcription.get("detected_language")
        if not isinstance(text, str) or not (
            detected_language is None or isinstance(detected_language, str)
        ):
            raise ASRWorkerClosedError("worker transcription fields are invalid")
        return ASRWorkerTranscription(
            text=text,
            detected_language=detected_language,
            audio_seconds=_required_float(raw_transcription, "audio_seconds"),
            decode_seconds=_required_float(raw_transcription, "decode_seconds"),
            rtf=_required_float(raw_transcription, "rtf"),
        )

    async def cancel(self, target_request_id: str) -> None:
        await self._send(
            {
                "type": "cancel",
                "request_id": uuid4().hex,
                "target_request_id": target_request_id,
            }
        )

    async def next_event(self) -> ASRWorkerEvent:
        event = await self._events.get()
        if event is None:
            raise self._terminal_error or ASRWorkerClosedError("worker event stream closed")
        return event

    async def close(self) -> None:
        if self._close_complete.is_set():
            return
        if self._close_task is None or self._close_task.done():
            self._close_task = asyncio.create_task(self._close_once(), name="asr-worker-close")
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            await asyncio.shield(self._close_task)
            raise

    async def force_close(self) -> None:
        close_task = self._close_task
        if close_task is not None and not close_task.done():
            close_task.cancel()
            await asyncio.gather(close_task, return_exceptions=True)
        await self._close_once(force=True)

    def lifecycle_receipt(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "ingress_closed": self._closed,
            "close_complete": self._close_complete.is_set(),
            "exit_code": self.process.returncode,
            "primary_code": self._terminal_error.code if self._terminal_error else None,
            "cleanup_failures": [dict(failure) for failure in self._cleanup_failures],
            "writer_closed": self._writer_closed,
            "server_closed": self._server_closed,
            "tasks_closed": self._tasks_closed,
            "temporary_directory_closed": self._temporary_directory_closed,
        }

    async def _close_once(self, *, force: bool = False) -> None:
        async with self._close_lock:
            if self._close_complete.is_set():
                return
            force = force or self._terminal_error is not None
            self._closing = True
            if self._terminal_diagnostics is None and self._terminal_error is not None:
                self._terminal_diagnostics = _emit_asr_failure(
                    self._terminal_error.code,
                    stage="runtime",
                    fields={
                        "worker_session_id": self.session_id,
                        "exit_code": self._terminal_error.exit_code,
                    },
                    exception=self._terminal_error,
                )
            self._closed = True
            failures: list[dict[str, object]] = []
            try:
                self._fail_pending(
                    self._terminal_error or ASRWorkerClosedError("worker client closed")
                )
                if self.process.returncode is None:
                    try:
                        if force:
                            if not self._writer_closed:
                                try:
                                    await self._close_writer_resource()
                                except Exception as exc:
                                    failures.append(
                                        _asr_cleanup_failure(
                                            "writer_close",
                                            exc,
                                            cause=self._terminal_diagnostics,
                                        )
                                    )
                            await _terminate_process(
                                self.process, terminate_grace_s=self.terminate_grace_s
                            )
                        else:
                            try:
                                await self._send(
                                    {"type": "shutdown", "request_id": uuid4().hex},
                                    allow_closing=True,
                                )
                            except ASRWorkerClosedError:
                                pass
                            now = asyncio.get_running_loop().time()
                            grace = max(
                                (
                                    self.cooperative_shutdown_s,
                                    *(deadline - now for deadline in self._transcriptions.values()),
                                )
                            )
                            try:
                                await asyncio.wait_for(self.process.wait(), timeout=grace)
                            except TimeoutError:
                                await _terminate_process(
                                    self.process, terminate_grace_s=self.terminate_grace_s
                                )
                    except Exception as exc:
                        failures.append(
                            _asr_cleanup_failure(
                                "process_terminate" if force else "process_wait",
                                exc,
                                cause=self._terminal_diagnostics,
                            )
                        )
                for stage, closed, close in (
                    ("writer_close", self._writer_closed, self._close_writer_resource),
                    ("server_close", self._server_closed, self._close_server_resource),
                    ("task_close", self._tasks_closed, self._close_task_resources),
                ):
                    if closed:
                        continue
                    try:
                        await close()
                    except Exception as exc:
                        failures.append(
                            _asr_cleanup_failure(stage, exc, cause=self._terminal_diagnostics)
                        )
                if self.process.returncode is not None and not self._temporary_directory_closed:
                    try:
                        self.temporary_directory.cleanup()
                        self._temporary_directory_closed = True
                    except Exception as exc:
                        failures.append(
                            _asr_cleanup_failure(
                                "temp_cleanup", exc, cause=self._terminal_diagnostics
                            )
                        )
                self._cleanup_failures = tuple(failures)
                complete = (
                    self.process.returncode is not None
                    and self._writer_closed
                    and self._server_closed
                    and self._tasks_closed
                    and self._temporary_directory_closed
                )
                if complete:
                    self._close_complete.set()
                if failures or not complete:
                    raise ASRWorkerClosedError(
                        "worker cleanup incomplete",
                        code="worker_cleanup_failed",
                        exit_code=self.process.returncode,
                        cleanup_failures=tuple(failures),
                        cleanup_complete=complete,
                    ) from self._terminal_error
            finally:
                self._closing = False

    async def _close_writer_resource(self) -> None:
        socket_resource = self.writer.get_extra_info("socket")
        self.writer.close()
        task = self._writer_close_task
        if task is None:
            task = asyncio.create_task(self.writer.wait_closed(), name="asr-worker-writer-close")
            task.add_done_callback(_retrieve_writer_close_exception)
            self._writer_close_task = task
        try:
            await asyncio.wait_for(
                asyncio.shield(task),
                timeout=max(0.1, self.terminate_grace_s),
            )
        except OSError as exc:
            if socket_resource is None or socket_resource.fileno() != -1:
                raise
            _emit_asr_failure(
                "worker_transport_closed_with_error",
                stage="writer_close",
                fields={"worker_session_id": self.session_id},
                exception=exc,
                cause=self._terminal_diagnostics,
                severity="warning",
                disposition="degraded",
            )
        self._writer_closed = True
        self._writer_close_task = None

    async def _close_server_resource(self) -> None:
        self.server.close()
        await asyncio.wait_for(
            self.server.wait_closed(),
            timeout=max(0.1, self.terminate_grace_s),
        )
        self._server_closed = True

    async def _close_task_resources(self) -> None:
        await self._scope.close()
        self._tasks_closed = True

    async def _request(
        self,
        request_type: str,
        *,
        request_id: str | None = None,
        on_request_sent: Callable[[], None] | None = None,
        **fields: object,
    ) -> dict[str, object]:
        resolved_request_id = request_id or uuid4().hex
        if resolved_request_id in self._pending:
            raise ValueError("ASR worker request_id is already active")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, object]] = loop.create_future()
        self._pending[resolved_request_id] = future
        if request_type == "transcribe":
            self._transcriptions[resolved_request_id] = loop.time() + self.decode_timeout_s
        try:
            await self._send(
                {
                    "type": request_type,
                    "request_id": resolved_request_id,
                    **fields,
                }
            )
            if on_request_sent is not None:
                on_request_sent()
            if request_type == "activate":
                return await future
            if request_type != "transcribe":
                return await asyncio.wait_for(future, timeout=self.request_timeout_s)
            try:
                return await asyncio.wait_for(future, timeout=self.decode_timeout_s)
            except TimeoutError:
                error = ASRWorkerClosedError("worker decode timed out", code="decode_timeout")
                self._log_failure_stderr(failure_code=error.code)
                self._record_terminal_failure(error)
                raise ASRWorkerRequestError(error.code, attempt_started=True) from error
        finally:
            self._pending.pop(resolved_request_id, None)

    async def _send(
        self,
        payload: dict[str, object],
        *,
        allow_closing: bool = False,
    ) -> None:
        if self._closed and not (allow_closing and self._closing):
            raise ASRWorkerClosedError("worker client is closed")
        frame = {
            **payload,
            "contract_version": ASR_WORKER_CONTRACT_VERSION,
            "session_id": self.session_id,
        }
        encoded = json.dumps(frame, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _MAX_FRAME_BYTES:
            raise ValueError("ASR worker frame exceeds maximum size")
        async with self._write_lock:
            try:
                self.writer.write(encoded + b"\n")
                await self.writer.drain()
            except (ConnectionError, OSError) as exc:
                raise ASRWorkerClosedError("worker connection write failed") from exc

    async def _read_frames(self) -> None:
        try:
            while True:
                raw = await self.reader.readline()
                if not raw:
                    if not self._closing and self._terminal_error is None:
                        self._terminal_error = ASRWorkerClosedError(
                            "worker event stream closed",
                            code="event_stream_closed",
                            exit_code=self.process.returncode,
                        )
                        self._record_terminal_failure(self._terminal_error)
                        await asyncio.sleep(_STDERR_FAILURE_FLUSH_SECONDS)
                        self._log_failure_stderr(
                            failure_code="event_stream_closed",
                            exit_code=self.process.returncode,
                        )
                    return
                payload = _decode_frame(raw)
                if not _valid_session_frame(payload, self.session_id):
                    raise ASRWorkerClosedError("worker frame session contract is invalid")
                frame_type = payload.get("type")
                if frame_type == "heartbeat":
                    self._last_heartbeat = time.monotonic()
                    continue
                if frame_type == "response":
                    await self._handle_response(payload)
                    continue
                if frame_type == "event":
                    await self._handle_event(payload)
                    continue
                raise ASRWorkerClosedError("worker frame type is invalid")
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if self._closing and isinstance(exc, (ConnectionError, OSError)):
                return
            error = ASRWorkerClosedError(
                "worker frame reader failed",
                code="frame_reader_failed",
                failure_type=safe_exception_fields(exc)["exception_class"],
            )
            self._log_failure_stderr(failure_code="frame_reader_failed")
            error.__cause__ = exc
            self._record_terminal_failure(error)
            self._fail_pending(error)
        finally:
            await self._events.put(None)

    async def _handle_response(self, payload: dict[str, object]) -> None:
        request_id = payload.get("request_id")
        if not isinstance(request_id, str):
            return
        self._transcriptions.pop(request_id, None)
        future = self._pending.get(request_id)
        if future is None or future.done():
            return
        if payload.get("status") == "ok":
            self._stderr_line_count = 0
            response_payload = payload.get("payload")
            if isinstance(response_payload, dict):
                future.set_result(cast(dict[str, object], response_payload))
            else:
                future.set_exception(ASRWorkerClosedError("worker response payload is invalid"))
            return
        code = payload.get("error_code")
        response_payload = payload.get("payload")
        classification, rejected_code = sanitize_diagnostic_fields({"native_classification": code})
        failure_code = str(classification.get("native_classification") or "worker_failure")
        if failure_code == "cancelled":
            self._stderr_line_count = 0
        else:
            await asyncio.sleep(_STDERR_FAILURE_FLUSH_SECONDS)
            self._log_failure_stderr(failure_code=failure_code)
        fields, rejected_fields = _worker_failure_fields(response_payload)
        error = ASRWorkerRequestError(
            failure_code,
            fields,
            attempt_started=payload.get("attempt_started") is True,
        )
        error.failure_diagnostics = _emit_asr_failure(
            "worker_request_failed",
            stage="runtime",
            fields={
                "worker_session_id": self.session_id,
                "native_classification": failure_code,
                **{key: fields[key] for key in ("native_reason", "native_status") if key in fields},
            },
            exception=error,
            severity="info" if failure_code == "cancelled" else "error",
            disposition="cancelled" if failure_code == "cancelled" else "failed",
            request_id=request_id,
            rejected_fields=rejected_fields + rejected_code,
        )
        future.set_exception(error)

    async def _handle_event(self, payload: dict[str, object]) -> None:
        name = payload.get("event")
        request_id = payload.get("request_id")
        fields = payload.get("fields")
        if not isinstance(name, str) or not (request_id is None or isinstance(request_id, str)):
            raise ASRWorkerClosedError("worker event is invalid")
        if not isinstance(fields, dict):
            fields = {}
        await self._events.put(
            ASRWorkerEvent(
                name=name,
                request_id=request_id,
                fields=cast(dict[str, object], fields),
            )
        )

    async def _monitor_process(self) -> None:
        await self.process.wait()
        if not self._closing:
            if self._stderr_task is not None:
                await asyncio.wait({self._stderr_task}, timeout=_STDERR_FAILURE_FLUSH_SECONDS)
            error = ASRWorkerClosedError(
                "worker process exited",
                code="worker_process_exited",
                exit_code=self.process.returncode,
            )
            self._log_failure_stderr(
                failure_code="worker_process_exited",
                exit_code=self.process.returncode,
            )
            self._record_terminal_failure(error)
            self._fail_pending(error)

    async def _monitor_heartbeat(self) -> None:
        interval = max(0.1, min(self.heartbeat_timeout_s / 3.0, 1.0))
        while not self._closed:
            await asyncio.sleep(interval)
            if time.monotonic() - self._last_heartbeat <= self.heartbeat_timeout_s:
                continue
            error = ASRWorkerClosedError(
                "worker heartbeat timed out",
                code="heartbeat_timeout",
            )
            self._log_failure_stderr(failure_code="heartbeat_timeout")
            self._record_terminal_failure(error)
            self._fail_pending(error)
            if self.process.returncode is None:
                try:
                    self.process.terminate()
                except Exception as exc:
                    _asr_cleanup_failure("process_terminate", exc, cause=self._terminal_diagnostics)
            return

    async def _drain_stream(self, stream: asyncio.StreamReader) -> None:
        while await stream.readline():
            pass

    async def _capture_stderr(self, stream: asyncio.StreamReader) -> None:
        while raw_line := await stream.readline():
            if raw_line.strip():
                self._stderr_line_count += 1

    def _record_terminal_failure(self, error: ASRWorkerClosedError) -> None:
        previous = self._terminal_diagnostics
        diagnostics = _emit_asr_failure(
            error.code,
            stage="runtime",
            fields={
                "worker_session_id": self.session_id,
                **({"exit_code": error.exit_code} if error.exit_code is not None else {}),
                **(
                    {
                        "native_classification": {
                            12: "worker_unload_failed",
                            13: "worker_connection_closed",
                            14: "worker_writer_failed",
                            15: "worker_reader_failed",
                        }[error.exit_code]
                    }
                    if error.exit_code in {12, 13, 14, 15}
                    else {}
                ),
            },
            exception=error,
            cause=previous,
        )
        error.failure_diagnostics = diagnostics
        if previous is None:
            self._terminal_diagnostics = diagnostics
            self._terminal_error = error

    def _log_failure_stderr(
        self,
        *,
        failure_code: str,
        exit_code: int | None = None,
    ) -> None:
        stderr_line_count = self._stderr_line_count
        self._stderr_line_count = 0
        if not stderr_line_count:
            return
        try:
            logger.error(
                "[ASRWorker][Failure] failure_code=%s exit_code=%s stderr_line_count=%s",
                failure_code,
                exit_code if exit_code is not None else "none",
                stderr_line_count,
            )
        except Exception:
            return

    def _fail_pending(self, error: BaseException) -> None:
        for future in tuple(self._pending.values()):
            if not future.done():
                future.set_exception(error)


def _worker_failure_fields(payload: object) -> tuple[dict[str, object], int]:
    if not isinstance(payload, dict):
        return {}, 1
    fields, rejected = sanitize_diagnostic_fields(
        {key: payload[key] for key in ("native_reason", "native_status") if key in payload}
    )
    rejected += sum(
        key
        not in {
            "native_reason",
            "native_status",
            "audio_seconds",
            "decode_seconds",
            "rtf",
            "channel",
            "backend",
        }
        for key in payload
    )
    for key in ("audio_seconds", "decode_seconds", "rtf"):
        if key not in payload:
            continue
        value = payload[key]
        if (
            type(value) in {int, float}
            and 0 <= value <= sys.float_info.max
            and math.isfinite(value)
        ):
            fields[key] = value
        else:
            rejected += 1
    for key, accepted in (("channel", {"self", "peer"}), ("backend", {"cpu", "Vulkan", "CUDA"})):
        if key not in payload:
            continue
        value = payload[key]
        if isinstance(value, str) and value in accepted:
            fields[key] = value
        else:
            rejected += 1
    return fields, rejected


def _emit_asr_failure(
    code: str,
    *,
    stage: str,
    fields: dict[str, object] | None = None,
    exception: BaseException | None = None,
    cause: ErrorDiagnostics | None = None,
    severity: str = "error",
    disposition: str = "failed",
    operation_id: str | None = None,
    request_id: str | None = None,
    rejected_fields: int = 0,
) -> ErrorDiagnostics:
    causes = (
        exception_diagnostics(
            exception,
            component="asr_worker",
            operation="process_lifecycle",
            code=code,
        ).causes
        if exception is not None
        else ()
    )
    diagnostics = ErrorDiagnostics(
        component="asr_worker",
        operation="process_lifecycle",
        code=code,
        category="lifecycle",
        visibility="basic",
        content_policy="metadata_only",
        status_code=None,
        retry_after_ms=None,
        fields={
            **(safe_exception_fields(exception) if exception is not None else {}),
            **{key: value for key, value in (fields or {}).items() if value is not None},
        },
        cause_id=cause.diagnostic_id if cause else None,
        operation_id=cause.operation_id if cause is not None else operation_id,
        request_id=cause.request_id if cause is not None else request_id,
        causes=(*causes, *((cause,) if cause is not None else ())),
        rejected_fields=rejected_fields,
    )
    emit_failure(
        logger,
        diagnostics,
        stage=stage,
        exception=exception,
        severity=severity,
        disposition=disposition,
    )
    return diagnostics


def _asr_cleanup_failure(
    stage: str, exception: Exception, *, cause: ErrorDiagnostics | None = None
) -> dict[str, object]:
    fields = {"cleanup_stage": stage, **safe_exception_fields(exception)}
    _emit_asr_failure("worker_cleanup_failed", stage=stage, fields=fields, cause=cause)
    return fields


def _decode_frame(raw: bytes) -> dict[str, object]:
    if not raw or len(raw) > _MAX_FRAME_BYTES:
        raise ASRWorkerClosedError("worker frame size is invalid")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ASRWorkerClosedError("worker frame JSON is invalid") from exc
    if not isinstance(payload, dict):
        raise ASRWorkerClosedError("worker frame must be an object")
    return cast(dict[str, object], payload)


def _authenticated(
    payload: dict[str, object],
    *,
    session_id: str,
    auth_token: str,
) -> bool:
    token = payload.get("auth_token")
    return (
        payload.get("type") == "authenticate"
        and payload.get("contract_version") == ASR_WORKER_CONTRACT_VERSION
        and payload.get("session_id") == session_id
        and payload.get("worker") == "PuriPulyHeartASRWorker"
        and isinstance(token, str)
        and hmac.compare_digest(token, auth_token)
    )


def _valid_session_frame(payload: dict[str, object], session_id: str) -> bool:
    return (
        payload.get("contract_version") == ASR_WORKER_CONTRACT_VERSION
        and payload.get("session_id") == session_id
    )


def _device_from_payload(payload: object) -> ASRWorkerDevice:
    if not isinstance(payload, dict):
        raise ASRWorkerClosedError("worker device payload is invalid")
    for field_name in ("device_id", "name", "description", "device_type"):
        if not isinstance(payload.get(field_name), str):
            raise ASRWorkerClosedError("worker device string field is invalid")
    return ASRWorkerDevice(
        device_id=cast(str, payload["device_id"]),
        registry_index=_required_int(payload, "registry_index"),
        name=cast(str, payload["name"]),
        description=cast(str, payload["description"]),
        device_type=cast(str, payload["device_type"]),
        memory_total_bytes=_required_int(payload, "memory_total_bytes"),
        memory_free_bytes=_required_int(payload, "memory_free_bytes"),
    )


def _optional_string(payload: dict[object, object], key: str) -> str | None:
    if key not in payload:  # Older v3 workers did not report bound model metadata.
        return None
    value = payload[key]
    if not isinstance(value, str) or not value:
        raise ASRWorkerClosedError(f"worker string field is invalid: {key}")
    return value


def _required_int(payload: dict[object, object], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ASRWorkerClosedError(f"worker numeric field is invalid: {key}")
    return value


def _required_float(payload: dict[object, object], key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ASRWorkerClosedError(f"worker numeric field is invalid: {key}")
    return float(value)


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    try:
        await writer.wait_closed()
    except (ConnectionError, OSError) as exc:
        _asr_cleanup_failure("writer_close", exc)


async def _terminate_process(
    process: asyncio.subprocess.Process,
    *,
    terminate_grace_s: float,
) -> None:
    if process.returncode is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(process.wait(), timeout=terminate_grace_s)
    except TimeoutError:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await asyncio.wait_for(process.wait(), timeout=max(0.1, terminate_grace_s))


__all__ = [
    "DefaultASRWorkerProcessFactory",
    "ASR_WORKER_CONTRACT_VERSION",
    "ASR_WORKER_EXECUTABLE_NAME",
]


def _retrieve_writer_close_exception(task: asyncio.Task[None]) -> None:
    if not task.cancelled():
        task.exception()
