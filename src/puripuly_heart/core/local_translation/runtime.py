from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import re
import socket
import subprocess
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, TypeVar

from puripuly_heart.core.diagnostics import sanitize_diagnostics
from puripuly_heart.core.gpu_devices import managed_process_environment
from puripuly_heart.core.local_translation.assets import (
    GEMMA_26B_MODEL_ID,
    GemmaModelSpec,
    default_gemma_install_dir,
    e4b_gemma_spec,
)
from puripuly_heart.core.local_translation.devices import (
    GpuSelection,
    match_gpu,
    select_gpu,
)
from puripuly_heart.core.local_translation.gpu_package import (
    GpuDownloadDeferred,
    ensure_gpu_package,
)
from puripuly_heart.core.local_translation.prefix_cache import GemmaPrefixCache
from puripuly_heart.core.local_translation.provisioning import (
    GemmaProvisioningCancelled,
    ensure_gemma_installed,
)
from puripuly_heart.core.local_translation.runtime_profile import (
    GEMMA_RUNTIME_PROFILE_VERSION,
    LLAMA_CPP_BUILD,
    LLAMA_CPP_COMMIT,
    EffectiveGemmaBackend,
    GemmaBackend,
    GemmaRuntimePaths,
    build_gemma_server_command,
    default_gemma_runtime_paths,
)
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.model_asset_diagnostics import model_asset_failure_diagnostics
from puripuly_heart.core.translation_backend import require_translation_preparation_allowed

GEMMA_PROMPT_TEMPLATE_VERSION = "translation-prefix-v1"
GEMMA_SLOT_COUNT = 3

_ServerResult = TypeVar("_ServerResult")


async def validate_gemma_runtime_version(executable: Path) -> None:
    process = await asyncio.create_subprocess_exec(
        str(executable),
        "--version",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=executable.parent,
        env=managed_process_environment(executable),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout=10.0)
    except BaseException as primary:
        try:
            if process.returncode is None:
                process.kill()
            await process.wait()
        except BaseException as cleanup:
            raise BaseExceptionGroup(
                "Runtime version observation and cleanup failed", (primary, cleanup)
            ) from primary
        raise
    version = output.decode("utf-8", errors="replace")
    match = re.search(
        r"^version: \S+ \(build ([0-9]{1,9}), commit ([0-9a-f]{9,40})\)\r?$",
        version,
        re.MULTILINE,
    )
    if (
        process.returncode != 0
        or match is None
        or f"b{match[1]}" != LLAMA_CPP_BUILD
        or not LLAMA_CPP_COMMIT.startswith(match[2])
    ):
        failure = ManagedGemmaRuntimeVersionError(
            f"Incompatible llama.cpp executable. Use {LLAMA_CPP_BUILD} "
            "or remove PURIPULY_HEART_LLAMA_CPP_ROOT to use the managed runtime."
        )
        failure.failure_diagnostics = model_asset_failure_diagnostics(
            failure,
            operation="runtime_version",
            code="model_assets.runtime_incompatible",
            fields={
                "exit_code": process.returncode,
                "runtime_build": int(match[1]) if match is not None else None,
                "build_match": match is not None and f"b{match[1]}" == LLAMA_CPP_BUILD,
                "commit_match": match is not None and LLAMA_CPP_COMMIT.startswith(match[2]),
            },
        )
        raise failure


class ManagedGemmaRuntimeError(RuntimeError):
    failure_diagnostics: ErrorDiagnostics | None = None


class ManagedGemmaRuntimeClosedError(ManagedGemmaRuntimeError):
    pass


class ManagedGemmaRuntimeVersionError(ManagedGemmaRuntimeError):
    pass


class ManagedGemmaRuntimeMissingError(ManagedGemmaRuntimeError):
    pass


class ManagedGemmaRuntimeProcess(Protocol):
    @property
    def returncode(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    async def wait(self) -> int: ...


@dataclass(slots=True)
class ManagedGemmaCompletion:
    retiring: bool = False
    templating: bool = False
    posting: bool = False
    unconfirmed: bool = False


class ManagedGemmaTransport(Protocol):
    async def wait_until_ready(self, *, timeout_s: float) -> None: ...

    async def prepare_prefix(
        self, *, system_prompt: str, slot_id: int, completion: ManagedGemmaCompletion | None = None
    ) -> None: ...

    async def wait_slot_processing(self, *, slot_id: int) -> int | None: ...

    async def wait_slot_idle(self, *, slot_id: int, task_id: int | None = None) -> None: ...

    async def restore_prefix(self, *, filename: str, slot_id: int) -> bool: ...

    async def save_prefix(self, *, filename: str, slot_id: int) -> None: ...

    async def translate(
        self,
        *,
        system_prompt: str,
        user_message: str,
        slot_id: int,
        max_output_tokens: int | None = None,
        completion: ManagedGemmaCompletion | None = None,
    ) -> ManagedGemmaResponse: ...

    async def close(self) -> None: ...


ManagedGemmaProcessFactory = Callable[
    [tuple[str, ...], Path],
    Awaitable[ManagedGemmaRuntimeProcess],
]
ManagedGemmaTransportFactory = Callable[[str], ManagedGemmaTransport]
GemmaProvisioner = Callable[..., Awaitable[object]]
GemmaRuntimeLogSink = Callable[[str, int], None]


@dataclass(frozen=True, slots=True)
class ManagedGemmaMetrics:
    prompt_tokens: int
    cached_prompt_tokens: int | None
    completion_tokens: int
    prompt_ms: float
    generation_ms: float
    generation_tps: float
    drafted_tokens: int | None = None
    accepted_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class ManagedGemmaResponse:
    text: str
    metrics: ManagedGemmaMetrics
    recovery_diagnostics: tuple[ErrorDiagnostics, ...] = ()
    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = ()
    recovery_diagnostics_truncated: bool = False
    secondary_diagnostics_truncated: bool = False


@dataclass(frozen=True, slots=True)
class ManagedGemmaReadiness:
    requested_backend: GemmaBackend
    effective_backend: EffectiveGemmaBackend
    source_language: str
    target_language: str
    prefix_identity: str
    device_id: str | None = None
    device_name: str | None = None
    backend_reason: str | None = None
    recovery_diagnostics: tuple[ErrorDiagnostics, ...] = ()
    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = ()
    recovery_diagnostics_truncated: bool = False
    secondary_diagnostics_truncated: bool = False


def _allocate_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


async def _default_process_factory(
    command: tuple[str, ...],
    cwd: Path,
) -> ManagedGemmaRuntimeProcess:
    return await asyncio.create_subprocess_exec(
        command[0],
        *command[1:],
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=cwd,
        env=managed_process_environment(Path(command[0])),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def build_managed_gemma_system_prompt(
    *,
    system_prompt: str,
    source_language: str,
    target_language: str,
) -> str:
    if "{source_language}" in system_prompt or "{target_language}" in system_prompt:
        return system_prompt.format(
            source_language=source_language,
            target_language=target_language,
        )
    return system_prompt


def _prefix_identity(
    *,
    spec: GemmaModelSpec,
    system_prompt: str,
    source_language: str,
    target_language: str,
    effective_backend: EffectiveGemmaBackend,
    profile_identity: str,
) -> str:
    payload = "\0".join(
        (
            spec.model_id,
            spec.revision,
            LLAMA_CPP_BUILD,
            LLAMA_CPP_COMMIT,
            effective_backend,
            profile_identity,
            GEMMA_RUNTIME_PROFILE_VERSION,
            *(f"{asset.filename}:{asset.sha256}" for asset in spec.assets),
            GEMMA_PROMPT_TEMPLATE_VERSION,
            source_language,
            target_language,
            system_prompt,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ManagedGemmaRuntimeOwner:
    resource_fields = ("process", "transport", "prefix_identity", "active_backend")
    stop_ingress = "reject readiness and translation after close"
    shutdown_policy = "close HTTP transport, terminate server, then kill after bounded grace"
    late_callback_rule = "request-local slots; drain superseded work; reject obsolete results"

    def __init__(
        self,
        *,
        install_dir: Path | None = None,
        runtime_paths: GemmaRuntimePaths | None = None,
        provisioner: GemmaProvisioner = ensure_gemma_installed,
        process_factory: ManagedGemmaProcessFactory = _default_process_factory,
        transport_factory: ManagedGemmaTransportFactory,
        port_allocator: Callable[[], int] = _allocate_loopback_port,
        log_sink: GemmaRuntimeLogSink | None = None,
        startup_timeout_s: float = 120.0,
        shutdown_timeout_s: float = 10.0,
        prefix_cache: GemmaPrefixCache | None = None,
        version_validator: Callable[[Path], Awaitable[None]] = validate_gemma_runtime_version,
    ) -> None:
        self._explicit_install_dir = None if install_dir is None else install_dir.resolve()
        self._install_dir = (self._explicit_install_dir or default_gemma_install_dir()).resolve()
        self._runtime_paths = runtime_paths or default_gemma_runtime_paths()
        self._provisioner = provisioner
        self._process_factory = process_factory
        self._transport_factory = transport_factory
        self._port_allocator = port_allocator
        self._log_sink = log_sink
        self._startup_timeout_s = max(0.1, float(startup_timeout_s))
        self._shutdown_timeout_s = max(0.1, float(shutdown_timeout_s))
        self._prefix_cache = prefix_cache
        self._version_validator = version_validator
        self._process: ManagedGemmaRuntimeProcess | None = None
        self._transport: ManagedGemmaTransport | None = None
        self._requested_backend: GemmaBackend | None = None
        self._requested_gpu_device: str | None = None
        self._gpu_selection: GpuSelection | None = None
        self._device_id: str | None = None
        self._backend_reason: str | None = None
        self._active_spec: GemmaModelSpec | None = None
        self._effective_backend: EffectiveGemmaBackend | None = None
        self._prefix_identity: str | None = None
        self._slot_identities: list[str | None] = [None] * GEMMA_SLOT_COUNT
        self._slot_lru: list[int] = list(range(GEMMA_SLOT_COUNT))
        self._busy_slots: set[int] = set()
        self._slot_changed = asyncio.Event()
        self._generation = 0
        self._unsettled = False
        self._transitioning = False
        self._readiness: ManagedGemmaReadiness | None = None
        self.on_request_ready: Callable[[ManagedGemmaReadiness], None] | None = None
        self._lock = asyncio.Lock()
        self._condition = asyncio.Condition(self._lock)
        self._server_tasks: set[asyncio.Task[object]] = set()
        self._operation_tasks: set[asyncio.Task[object]] = set()
        self._releasing = False
        self._closed = False
        self._diagnostics: deque[ErrorDiagnostics] = deque(maxlen=8)
        self._recoveries: deque[ErrorDiagnostics] = deque(maxlen=8)
        self._secondaries: deque[ErrorDiagnostics] = deque(maxlen=8)
        self._diagnostics_truncated = False
        self._recoveries_truncated = False
        self._secondaries_truncated = False

    @property
    def _has_free_slot(self) -> bool:
        return len(self._busy_slots) < (1 if self._effective_backend == "cpu" else 2)

    @property
    def preview_available(self) -> bool:
        return (
            not self._closed
            and not self._releasing
            and not self._transitioning
            and not self._unsettled
            and not self._lock.locked()
            and self._has_free_slot
        )

    @property
    def diagnostics(self) -> tuple[ErrorDiagnostics, ...]:
        return tuple(self._diagnostics)

    @property
    def diagnostics_truncated(self) -> bool:
        return self._diagnostics_truncated

    def _retain_recovery(self, diagnostics: ErrorDiagnostics) -> None:
        self._recoveries_truncated |= len(self._recoveries) == self._recoveries.maxlen
        self._recoveries.append(diagnostics)

    def _retain_secondary(self, diagnostics: ErrorDiagnostics) -> None:
        self._secondaries_truncated |= len(self._secondaries) == self._secondaries.maxlen
        self._secondaries.append(diagnostics)

    def _record_failure(
        self, failure: BaseException, *, operation: str = "runtime"
    ) -> ErrorDiagnostics:
        if isinstance(failure, ManagedGemmaRuntimeVersionError):
            operation, code = "runtime_version", "model_assets.runtime_incompatible"
        elif isinstance(failure, ManagedGemmaRuntimeMissingError):
            operation, code = "runtime_files", "model_assets.runtime_missing"
        else:
            code = "model_assets.runtime_failed"
        diagnostics = model_asset_failure_diagnostics(failure, operation=operation, code=code)
        failure.failure_diagnostics = diagnostics
        if (
            not self._diagnostics
            or self._diagnostics[-1].diagnostic_id != diagnostics.diagnostic_id
        ):
            self._diagnostics_truncated |= len(self._diagnostics) == self._diagnostics.maxlen
            self._diagnostics.append(diagnostics)
        return diagnostics

    async def _stop_after_failure(self, failure: BaseException) -> None:
        try:
            await self._stop_locked()
        except BaseException as cleanup:
            raise BaseExceptionGroup(
                "Managed Gemma operation and cleanup failed", (failure, cleanup)
            ) from failure

    def _attach_cleanup(
        self, primary: BaseException, cleanup: BaseException, *, operation: str
    ) -> None:
        diagnostics = self._record_failure(primary, operation=operation)
        secondary = self._record_failure(cleanup, operation="slot_cleanup")
        primary.failure_diagnostics = sanitize_diagnostics(
            replace(diagnostics, causes=diagnostics.causes + (secondary,))
        )

    @property
    def readiness(self) -> ManagedGemmaReadiness | None:
        process = self._process
        if process is None or process.returncode is not None:
            return None
        return self._readiness

    def serves(self, *, model_id: str, backend: GemmaBackend, gpu_device: str) -> bool:
        process = self._process
        return (
            process is not None
            and process.returncode is None
            and self._transport is not None
            and not self._unsettled
            and not self._transitioning
            and not self._releasing
            and not self._closed
            and self._active_spec is not None
            and self._active_spec.model_id == model_id
            and self._requested_backend == backend
            and self._requested_gpu_device == (gpu_device if backend == "gpu" else None)
        )

    def lifecycle_owner_snapshot(self) -> dict[str, object]:
        return {
            "owner": type(self).__name__,
            "resource_fields": self.resource_fields,
            "stop_ingress": self.stop_ingress,
            "shutdown_policy": self.shutdown_policy,
            "late_callback_rule": self.late_callback_rule,
        }

    async def prepare(
        self,
        *,
        backend: GemmaBackend,
        source_language: str,
        target_language: str,
        system_prompt: str,
        gpu_device: str = "auto",
        provision_kwargs: Mapping[str, object] | None = None,
        spec: GemmaModelSpec | None = None,
    ) -> ManagedGemmaReadiness:
        task = self._register_operation()
        try:
            async with self._condition:
                readiness, _slot_id = await self._prepare_locked(
                    backend=backend,
                    source_language=source_language,
                    target_language=target_language,
                    system_prompt=system_prompt,
                    gpu_device=gpu_device,
                    provision_kwargs=provision_kwargs or {},
                    spec=spec,
                )
                return readiness
        except BaseException as failure:
            if not isinstance(failure, asyncio.CancelledError):
                self._record_failure(failure)
            raise
        finally:
            self._operation_tasks.discard(task)

    async def translate(
        self,
        *,
        backend: GemmaBackend,
        source_language: str,
        target_language: str,
        system_prompt: str,
        user_message: str,
        gpu_device: str = "auto",
        spec: GemmaModelSpec | None = None,
        max_output_tokens: int | None = None,
    ) -> ManagedGemmaResponse:
        task = self._register_operation()
        slot_id: int | None = None
        try:
            async with self._condition:
                readiness, slot_id = await self._prepare_locked(
                    backend=backend,
                    source_language=source_language,
                    target_language=target_language,
                    system_prompt=system_prompt,
                    gpu_device=gpu_device,
                    provision_kwargs=None,
                    spec=spec,
                )
                transport = self._transport
                if transport is None:
                    raise ManagedGemmaRuntimeError("managed Gemma transport is unavailable")
                generation = self._generation
                self._busy_slots.add(slot_id)
            transport_kwargs = {
                "system_prompt": build_managed_gemma_system_prompt(
                    system_prompt=system_prompt,
                    source_language=source_language,
                    target_language=target_language,
                ),
                "user_message": user_message,
                "slot_id": slot_id,
            }
            if max_output_tokens is not None:
                transport_kwargs["max_output_tokens"] = max_output_tokens
            response = await self._translate_settled(transport, transport_kwargs, slot_id)
            self._ensure_accepting()
            if generation != self._generation:
                raise ManagedGemmaRuntimeError("managed Gemma result superseded by runtime change")
            self._ensure_process_alive()
            self._log_metrics(readiness, response.metrics)
            return ManagedGemmaResponse(
                text=response.text,
                metrics=response.metrics,
                recovery_diagnostics=tuple(self._recoveries),
                secondary_diagnostics=tuple(self._secondaries),
                recovery_diagnostics_truncated=self._recoveries_truncated,
                secondary_diagnostics_truncated=self._secondaries_truncated,
            )
        except BaseException as failure:
            if not isinstance(failure, asyncio.CancelledError):
                self._record_failure(failure)
            raise
        finally:
            if slot_id is not None:
                self._busy_slots.discard(slot_id)
                self._slot_changed.set()
            self._operation_tasks.discard(task)

    async def _wait_slot_change_locked(self) -> None:
        self._slot_changed.clear()
        self._condition.release()
        cancellation: asyncio.CancelledError | None = None
        try:
            await self._slot_changed.wait()
        finally:
            while True:
                try:
                    await self._condition.acquire()
                    break
                except asyncio.CancelledError as exc:
                    cancellation = exc
            if cancellation is not None:
                raise cancellation

    async def _drain_locked(self) -> None:
        while self._busy_slots:
            await self._wait_slot_change_locked()

    async def _await_server_work(
        self,
        work: Awaitable[_ServerResult],
        *,
        abort_on_cancel: bool = False,
        retire_on_cancel: (
            Callable[[asyncio.Future[_ServerResult]], Awaitable[None] | None] | None
        ) = None,
    ) -> _ServerResult:
        task = asyncio.ensure_future(work)
        self._server_tasks.add(task)
        retirement: asyncio.Task[None] | None = None
        cancellation: asyncio.CancelledError | None = None
        try:
            while True:
                pending = retirement if retirement is not None and not retirement.done() else task
                if pending.done():
                    break
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError as exc:
                    if cancellation is None and not task.done():
                        if abort_on_cancel:
                            task.cancel()
                        elif retire_on_cancel is not None:
                            retire = retire_on_cancel(task)
                            if retire is not None:
                                retirement = asyncio.create_task(retire)
                                self._server_tasks.add(retirement)
                    cancellation = exc
                except BaseException:
                    pass
            if cancellation is not None:
                failures = [
                    failure
                    for future in (task, retirement)
                    if future is not None
                    and not future.cancelled()
                    and (failure := future.exception()) is not None
                ]
                if failures:
                    raise BaseExceptionGroup(
                        "managed Gemma cancellation cleanup failed", [cancellation, *failures]
                    )
                raise cancellation
            return task.result()
        finally:
            self._server_tasks.discard(task)
            if retirement is not None:
                self._server_tasks.discard(retirement)

    async def _translate_settled(
        self,
        transport: ManagedGemmaTransport,
        arguments: dict[str, object],
        slot_id: int,
    ) -> ManagedGemmaResponse:
        completion = ManagedGemmaCompletion()

        def retire(task: asyncio.Future[ManagedGemmaResponse]) -> Awaitable[None] | None:
            completion.retiring = True
            if completion.templating:
                task.cancel()
            if completion.posting:
                return self._retire_completion(transport, slot_id, completion, task)
            return None

        return await self._await_server_work(
            self._run_translation(transport, arguments, slot_id, completion),
            retire_on_cancel=retire,
        )

    async def _run_translation(
        self,
        transport: ManagedGemmaTransport,
        arguments: dict[str, object],
        slot_id: int,
        completion: ManagedGemmaCompletion,
    ) -> ManagedGemmaResponse:
        try:
            return await transport.translate(completion=completion, **arguments)  # type: ignore[arg-type]
        except Exception as primary:
            if completion.unconfirmed:
                self._unsettled = True
                raise
            try:
                await transport.wait_slot_idle(slot_id=slot_id)
            except Exception as cleanup:
                self._unsettled = True
                self._attach_cleanup(primary, cleanup, operation="runtime")
                raise primary from cleanup
            self._slot_identities[slot_id] = None
            raise

    async def _retire_completion(
        self,
        transport: ManagedGemmaTransport,
        slot_id: int,
        completion: ManagedGemmaCompletion,
        work: asyncio.Future[ManagedGemmaResponse],
    ) -> None:
        process = self._process

        def same_child() -> bool:
            return (
                process is not None
                and process is self._process
                and process.returncode is None
                and transport is self._transport
            )

        if work.done() or not completion.posting or not same_child():
            return
        observer = asyncio.current_task()
        assert observer is not None

        def stop_observing(_work: asyncio.Future[ManagedGemmaResponse]) -> None:
            observer.cancel()

        work.add_done_callback(stop_observing)
        try:
            task_id = await transport.wait_slot_processing(slot_id=slot_id)
        except asyncio.CancelledError:
            if work.done():
                return
            raise
        except Exception as exc:
            if same_child():
                self._record_failure(exc, operation="slot_retirement_probe")
            return
        finally:
            work.remove_done_callback(stop_observing)
        if task_id is None or work.done() or not completion.posting or not same_child():
            return

        work.cancel()
        await asyncio.wait((work,))
        if same_child():
            try:
                await transport.wait_slot_idle(slot_id=slot_id, task_id=task_id)
            except Exception as exc:
                if same_child():
                    self._unsettled = True
                    self._record_failure(exc, operation="slot_cleanup")

    def _register_operation(self) -> asyncio.Task[object]:
        if self._closed:
            raise ManagedGemmaRuntimeClosedError("managed Gemma runtime is closed")
        if self._releasing:
            raise ManagedGemmaRuntimeError("managed Gemma runtime is releasing")
        task = asyncio.current_task()
        if task is None:
            raise ManagedGemmaRuntimeError("managed Gemma operation requires an asyncio task")
        self._operation_tasks.add(task)
        return task

    def _ensure_accepting(self) -> None:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        if self._closed:
            raise ManagedGemmaRuntimeClosedError("managed Gemma runtime is closed")
        if self._releasing:
            raise ManagedGemmaRuntimeError("managed Gemma runtime is releasing")

    async def _prepare_locked(
        self,
        *,
        backend: GemmaBackend,
        source_language: str,
        target_language: str,
        system_prompt: str,
        gpu_device: str,
        provision_kwargs: Mapping[str, object] | None,
        spec: GemmaModelSpec | None,
    ) -> tuple[ManagedGemmaReadiness, int]:
        self._ensure_accepting()
        if backend not in {"cpu", "gpu"}:
            raise ValueError("managed Gemma backend must be cpu or gpu")
        if not source_language.strip() or not target_language.strip():
            raise ValueError("managed Gemma language pair must be non-empty")
        resolved_spec = spec or self._active_spec or e4b_gemma_spec()
        if resolved_spec.model_id == GEMMA_26B_MODEL_ID and backend != "gpu":
            raise ManagedGemmaRuntimeError(
                "Gemma 4 26B requires a working GPU; select E4B for CPU inference"
            )
        install_dir = (
            self._explicit_install_dir or default_gemma_install_dir(resolved_spec)
        ).resolve()
        rendered_prompt = build_managed_gemma_system_prompt(
            system_prompt=system_prompt,
            source_language=source_language,
            target_language=target_language,
        )
        requested_gpu_device = gpu_device if backend == "gpu" else None
        while True:
            await self._condition.wait_for(lambda: not self._transitioning)
            self._ensure_accepting()
            process_alive = self._process is not None and self._process.returncode is None
            invalidate_results = (
                not process_alive
                or self._requested_backend != backend
                or self._requested_gpu_device != requested_gpu_device
                or self._active_spec != resolved_spec
                or self._install_dir != install_dir
            )
            resume_download = (
                self._backend_reason == "cuda_download_deferred"
                and provision_kwargs is not None
                and provision_kwargs.get("allow_download", True)
            )
            if invalidate_results or self._unsettled or resume_download:
                require_translation_preparation_allowed()
                self._transitioning = True
                if invalidate_results:
                    self._generation += 1
                self._readiness = None
                self._recoveries.clear()
                self._recoveries_truncated = False
                self._secondaries.clear()
                self._secondaries_truncated = False
                try:
                    await self._drain_locked()
                    self._ensure_accepting()
                    self._install_dir = install_dir
                    kwargs = dict(provision_kwargs or {})
                    kwargs.setdefault("install_dir", install_dir)
                    kwargs.setdefault("spec", resolved_spec)
                    installed = await self._provisioner(**kwargs)
                    for diagnostics in getattr(installed, "recovery_diagnostics", ()):
                        self._retain_recovery(diagnostics)
                    for diagnostics in getattr(installed, "secondary_diagnostics", ()):
                        self._retain_secondary(diagnostics)
                    self._ensure_accepting()
                    failed_gpu = (
                        self._effective_backend == "cuda"
                        and (not process_alive or self._unsettled)
                        and self._requested_gpu_device == requested_gpu_device
                        and self._active_spec == resolved_spec
                    )
                    await self._stop_locked()
                    self._gpu_selection = None
                    self._backend_reason = None
                    first: EffectiveGemmaBackend = "cpu"
                    if backend == "gpu":
                        selection = await asyncio.to_thread(
                            select_gpu, self._runtime_paths.vulkan_server, gpu_device
                        )
                        self._gpu_selection = selection
                        self._backend_reason = selection.reason
                        if failed_gpu:
                            first = "vulkan"
                            self._backend_reason = "optimized_process_failed"
                        else:
                            first = selection.package.backend if selection.package else "vulkan"
                    await self._start_available(first, resolved_spec, provision_kwargs)
                    self._requested_backend = backend
                    self._requested_gpu_device = requested_gpu_device
                    self._active_spec = resolved_spec
                finally:
                    self._transitioning = False
                    self._condition.notify_all()
            if self._has_free_slot:
                break
            await self._wait_slot_change_locked()
        while True:
            effective = self._effective_backend
            transport = self._transport
            if effective is None or transport is None:
                raise ManagedGemmaRuntimeError("managed Gemma backend is unavailable")
            identity = self._make_prefix_identity(
                resolved_spec, rendered_prompt, source_language, target_language, effective
            )
            slot_id, needs_prefix = self._assign_slot(identity)
            if not needs_prefix:
                break
            self._readiness = None
            self._slot_identities[slot_id] = None
            try:
                await self._await_server_work(
                    self._prepare_prefix(transport, identity, slot_id, rendered_prompt),
                    abort_on_cancel=not self._busy_slots,
                )
                self._ensure_process_alive()
            except Exception as exc:
                original = self._record_failure(exc, operation="prefix")
                require_translation_preparation_allowed()
                self._transitioning = True
                try:
                    await self._drain_locked()
                    self._ensure_accepting()
                    await self._stop_after_failure(exc)
                    fallback = self._fallback(effective, resolved_spec, "prefill_failed")
                    if fallback is None:
                        raise ManagedGemmaRuntimeError(
                            "managed Gemma prefix preparation failed; check backend resources "
                            "or explicitly select another supported model/backend"
                        ) from exc
                    self._retain_recovery(original)
                    await self._start_available(fallback, resolved_spec, None, previous=exc)
                    self._requested_backend = backend
                    self._requested_gpu_device = requested_gpu_device
                    self._active_spec = resolved_spec
                finally:
                    self._transitioning = False
                    self._condition.notify_all()
            else:
                self._ensure_accepting()
                self._slot_identities[slot_id] = identity
                break
        self._prefix_identity = identity
        self._ensure_accepting()
        self._ensure_process_alive()
        readiness = ManagedGemmaReadiness(
            requested_backend=backend,
            effective_backend=effective,
            source_language=source_language,
            target_language=target_language,
            prefix_identity=identity,
            device_id=self._device_id,
            device_name=self._gpu_selection.vulkan.display_name if self._gpu_selection else None,
            backend_reason=self._backend_reason,
            recovery_diagnostics=tuple(self._recoveries),
            secondary_diagnostics=tuple(self._secondaries),
            recovery_diagnostics_truncated=self._recoveries_truncated,
            secondary_diagnostics_truncated=self._secondaries_truncated,
        )
        self._readiness = readiness
        if provision_kwargs is None and self.on_request_ready is not None:
            self.on_request_ready(readiness)
        return readiness, slot_id

    def _make_prefix_identity(
        self,
        spec: GemmaModelSpec,
        prompt: str,
        source: str,
        target: str,
        backend: EffectiveGemmaBackend,
    ) -> str:
        return _prefix_identity(
            spec=spec,
            system_prompt=prompt,
            source_language=source,
            target_language=target,
            effective_backend=backend,
            profile_identity=self._profile_identity,
        )

    async def _prepare_prefix(
        self,
        transport: ManagedGemmaTransport,
        identity: str,
        slot_id: int,
        prompt: str,
    ) -> None:
        completion: ManagedGemmaCompletion | None = None
        try:
            restored = await self._restore_prefix_locked(transport, identity, slot_id)
            if not restored:
                completion = ManagedGemmaCompletion()
                await transport.prepare_prefix(
                    system_prompt=prompt, slot_id=slot_id, completion=completion
                )
                self._ensure_process_alive()
                await self._save_prefix_locked(transport, identity, slot_id)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling() and not self._busy_slots:
                await self._stop_locked()
            raise
        except Exception as primary:
            if completion is not None and completion.unconfirmed:
                self._unsettled = True
                raise
            try:
                await transport.wait_slot_idle(slot_id=slot_id)
            except Exception as cleanup:
                self._unsettled = True
                self._attach_cleanup(primary, cleanup, operation="prefix")
                raise primary from cleanup
            raise

    def _clear_slots(self) -> None:
        self._slot_identities = [None] * GEMMA_SLOT_COUNT
        self._slot_lru = list(range(GEMMA_SLOT_COUNT))
        self._prefix_identity = None

    def _touch_slot(self, slot_id: int) -> None:
        if slot_id in self._slot_lru:
            self._slot_lru.remove(slot_id)
        self._slot_lru.append(slot_id)

    def _assign_slot(self, identity: str) -> tuple[int, bool]:
        for slot_id, resident in enumerate(self._slot_identities):
            if resident == identity and slot_id not in self._busy_slots:
                self._touch_slot(slot_id)
                return slot_id, False
        for slot_id, resident in enumerate(self._slot_identities):
            if resident is None and slot_id not in self._busy_slots:
                self._touch_slot(slot_id)
                return slot_id, True
        slot_id = next(slot for slot in self._slot_lru if slot not in self._busy_slots)
        self._touch_slot(slot_id)
        return slot_id, True

    async def _restore_prefix_locked(
        self,
        transport: ManagedGemmaTransport,
        identity: str,
        slot_id: int,
    ) -> bool:
        cache = self._prefix_cache
        backend = self._effective_backend
        if cache is None or backend is None or not cache.has(identity, backend):
            return False
        filename = cache.filename_for(identity, backend)
        try:
            restored = await transport.restore_prefix(filename=filename, slot_id=slot_id)
        except Exception as primary:
            diagnostics = self._record_failure(primary, operation="prefix_restore")
            try:
                await transport.wait_slot_idle(slot_id=slot_id)
            except Exception as cleanup:
                self._attach_cleanup(primary, cleanup, operation="prefix_restore")
                raise primary from cleanup
            self._retain_recovery(diagnostics)
            return False
        if restored:
            cache.touch(identity, backend)
            self._emit(
                f"[ManagedGemma] prefix_cache restored backend={backend} identity={identity[:12]} slot={slot_id}",
                logging.INFO,
            )
        return restored

    async def _save_prefix_locked(
        self,
        transport: ManagedGemmaTransport,
        identity: str,
        slot_id: int,
    ) -> None:
        cache = self._prefix_cache
        backend = self._effective_backend
        if cache is None or backend is None:
            return
        filename = cache.filename_for(identity, backend)
        try:
            await transport.save_prefix(filename=filename, slot_id=slot_id)
        except Exception as primary:
            diagnostics = self._record_failure(primary, operation="prefix_save")
            try:
                await transport.wait_slot_idle(slot_id=slot_id)
            except Exception as cleanup:
                self._attach_cleanup(primary, cleanup, operation="prefix_save")
                raise primary from cleanup
            self._retain_recovery(diagnostics)
            self._emit(
                f"[ManagedGemma] prefix_cache save_failed backend={backend} identity={identity[:12]} slot={slot_id}",
                logging.WARNING,
            )
            return
        cache.remember(identity, backend)

    def _ensure_process_alive(self) -> None:
        process = self._process
        if process is None or process.returncode is not None:
            failure = ManagedGemmaRuntimeError("managed Gemma process exited before readiness")
            failure.failure_diagnostics = model_asset_failure_diagnostics(
                failure,
                operation="runtime",
                code="model_assets.process_exited",
                fields={"exit_code": process.returncode if process is not None else None},
            )
            raise failure

    async def _wait_for_startup(
        self,
        *,
        process: ManagedGemmaRuntimeProcess,
        transport: ManagedGemmaTransport,
        backend: EffectiveGemmaBackend,
    ) -> None:
        readiness = asyncio.create_task(
            transport.wait_until_ready(timeout_s=self._startup_timeout_s)
        )
        process_exit = asyncio.create_task(process.wait())
        primary: BaseException | None = None
        try:
            done, _pending = await asyncio.wait(
                (readiness, process_exit),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if process_exit in done:
                exit_code = process_exit.result()
                self._emit(
                    f"[ManagedGemma] process_exit phase=startup backend={backend} exit_code={exit_code}",
                    logging.ERROR,
                )
                failure = ManagedGemmaRuntimeError("managed Gemma process exited during startup")
                failure.failure_diagnostics = model_asset_failure_diagnostics(
                    failure,
                    operation="runtime_startup",
                    code="model_assets.process_exited",
                    fields={"exit_code": exit_code, "backend": backend},
                )
                raise failure
            await readiness
        except BaseException as exc:
            primary = exc
            raise
        finally:
            for task in (readiness, process_exit):
                if not task.done():
                    task.cancel()
            results = await asyncio.gather(readiness, process_exit, return_exceptions=True)
            failures = [
                result
                for result in results
                if isinstance(result, BaseException)
                and not isinstance(result, asyncio.CancelledError)
                and result is not primary
            ]
            if failures:
                if primary is not None:
                    raise BaseExceptionGroup(
                        "Managed Gemma startup observations failed", (primary, *failures)
                    ) from primary
                raise BaseExceptionGroup("Managed Gemma startup observations failed", failures)

    def _fallback(
        self, failed: EffectiveGemmaBackend, spec: GemmaModelSpec, reason: str
    ) -> EffectiveGemmaBackend | None:
        if failed == "cuda":
            fallback = "vulkan"
        elif failed == "vulkan" and spec.model_id != GEMMA_26B_MODEL_ID:
            fallback = "cpu"
        else:
            return None
        self._backend_reason = f"{failed}_{reason}"
        self._emit(
            f"[ManagedGemma] backend_fallback requested=gpu effective={fallback} reason={self._backend_reason}",
            logging.WARNING,
        )
        return fallback

    async def _start_available(
        self,
        backend: EffectiveGemmaBackend,
        spec: GemmaModelSpec,
        provision: Mapping[str, object] | None,
        *,
        previous: Exception | None = None,
    ) -> None:
        while True:
            self._ensure_accepting()
            try:
                await self._start_locked(backend, spec, provision)
                self._ensure_process_alive()
                return
            except (asyncio.CancelledError, GemmaProvisioningCancelled) as exc:
                await self._stop_after_failure(exc)
                raise
            except GpuDownloadDeferred:
                self._backend_reason = "cuda_download_deferred"
                backend = "vulkan"
            except Exception as exc:
                original = self._record_failure(exc, operation="runtime_startup")
                await self._stop_after_failure(exc)
                if isinstance(exc, ManagedGemmaRuntimeVersionError) and backend in {
                    "cpu",
                    "vulkan",
                }:
                    raise
                fallback = self._fallback(backend, spec, "start_failed")
                if fallback is None:
                    if previous is not None:
                        exc.failure_diagnostics = model_asset_failure_diagnostics(
                            ExceptionGroup("Managed Gemma backends failed", (previous, exc)),
                            operation="runtime_startup",
                            code="model_assets.runtime_failed",
                        )
                        raise
                    raise ManagedGemmaRuntimeError(
                        f"managed Gemma {backend} startup failed; "
                        "check the runtime and GPU resources or explicitly select E4B CPU"
                    ) from exc
                self._retain_recovery(original)
                previous = exc
                backend = fallback

    async def _start_locked(
        self,
        backend: EffectiveGemmaBackend,
        spec: GemmaModelSpec,
        provision: Mapping[str, object] | None,
    ) -> None:
        selection = self._gpu_selection
        if backend == "cpu":
            executable = self._runtime_paths.cpu_server
            self._device_id = None
        elif backend == "vulkan":
            assert selection is not None
            executable = self._runtime_paths.vulkan_server
            self._device_id = selection.vulkan.device_id
        else:
            assert selection is not None and selection.package is not None
            options = provision or {}
            executable = await ensure_gpu_package(
                selection.package,
                allow_download=provision is not None and options.get("allow_download", True),
                on_status=options.get("on_status"),
                cancel_event=options.get("cancel_event"),
            )
            self._device_id = (await asyncio.to_thread(match_gpu, executable, selection)).device_id
        if not executable.is_file():
            raise ManagedGemmaRuntimeMissingError(
                f"managed llama.cpp server is missing: {executable}"
            )
        await self._version_validator(executable)
        port = self._port_allocator()
        slot_save_path = None
        if self._prefix_cache is not None:
            self._prefix_cache.cache_dir.mkdir(parents=True, exist_ok=True)
            slot_save_path = self._prefix_cache.cache_dir.resolve()
        command = build_gemma_server_command(
            executable=executable,
            install_dir=self._install_dir,
            backend="cpu" if backend == "cpu" else "gpu",
            port=port,
            device=self._device_id or "none",
            slot_save_path=slot_save_path,
            spec=spec,
        )
        port_index = command.index("--port")
        profile = (*command[1:port_index], *command[port_index + 2 :], str(executable.resolve()))
        if selection is not None and backend != "cpu":
            profile += (selection.vulkan.display_name,)
            if selection.package and backend == selection.package.backend:
                profile += (selection.package.tree_sha256,)
        self._profile_identity = "\0".join(profile)
        self._unsettled = False
        self._process = await self._process_factory(command, executable.parent)
        transport = self._transport_factory(f"http://127.0.0.1:{port}")
        self._transport = transport
        self._effective_backend = backend
        await self._wait_for_startup(process=self._process, transport=transport, backend=backend)

    async def release(self) -> None:
        if self._closed:
            return
        self._releasing = True
        self._readiness = None
        await self._cancel_operations()
        async with self._lock:
            await self._stop_locked()
        self._releasing = False

    async def close(self) -> None:
        if (
            self._closed
            and self._process is None
            and self._transport is None
            and not self._operation_tasks
        ):
            return
        self._closed = True
        self._readiness = None
        await self._cancel_operations()
        async with self._lock:
            await self._stop_locked()

    async def _cancel_operations(self) -> None:
        current = asyncio.current_task()
        tasks = tuple(task for task in self._operation_tasks if task is not current)
        for task in tasks:
            task.cancel()
        if tasks:
            done, pending = await asyncio.wait(
                tasks,
                timeout=self._shutdown_timeout_s,
            )
            if done:
                self._retain_settled_results(await asyncio.gather(*done, return_exceptions=True))
            if pending:
                await self._stop_locked()
                for work in tuple(self._server_tasks):
                    work.cancel()
                done, pending = await asyncio.wait(pending, timeout=self._shutdown_timeout_s)
                if done:
                    self._retain_settled_results(
                        await asyncio.gather(*done, return_exceptions=True)
                    )
                if pending:
                    raise ManagedGemmaRuntimeError(
                        f"managed Gemma operations did not stop: {len(pending)}"
                    )

    def _retain_settled_results(self, results: list[object]) -> None:
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                self._record_failure(result, operation="cleanup")

    async def _stop_locked(self) -> None:
        transport = self._transport
        process = self._process
        self._requested_backend = None
        self._requested_gpu_device = None
        self._effective_backend = None
        self._clear_slots()
        self._readiness = None
        failures: list[BaseException] = []
        if transport is not None:
            try:
                await asyncio.wait_for(
                    transport.close(),
                    timeout=self._shutdown_timeout_s,
                )
            except BaseException as exc:
                failures.append(exc)
            else:
                if self._transport is transport:
                    self._transport = None
        if process is not None:
            process_failures: list[BaseException] = []
            if process.returncode is None:
                try:
                    process.terminate()
                except BaseException as exc:
                    process_failures.append(exc)
                else:
                    try:
                        await asyncio.wait_for(
                            process.wait(),
                            timeout=self._shutdown_timeout_s,
                        )
                    except asyncio.TimeoutError:
                        pass
                    except BaseException as exc:
                        process_failures.append(exc)
            if process.returncode is None:
                try:
                    process.kill()
                except BaseException as exc:
                    process_failures.append(exc)
                else:
                    try:
                        await asyncio.wait_for(
                            process.wait(),
                            timeout=self._shutdown_timeout_s,
                        )
                    except BaseException as exc:
                        process_failures.append(exc)
            if process.returncode is not None and self._process is process:
                for failure in process_failures:
                    if not isinstance(failure, asyncio.CancelledError):
                        self._retain_secondary(self._record_failure(failure, operation="cleanup"))
                self._process = None
            else:
                failures.extend(process_failures)
                if not process_failures:
                    failures.append(
                        ManagedGemmaRuntimeError(
                            "managed Gemma process did not stop after terminate and kill"
                        )
                    )
        if failures:
            for failure in failures:
                if not isinstance(failure, asyncio.CancelledError):
                    self._record_failure(failure, operation="cleanup")
            try:
                if len(failures) == 1:
                    raise failures[0]
                raise BaseExceptionGroup("managed Gemma runtime shutdown failed", failures)
            finally:
                self._emit(
                    f"[ManagedGemma] shutdown_failed failures={len(failures)}",
                    logging.ERROR,
                )

    def _log_metrics(
        self,
        readiness: ManagedGemmaReadiness,
        metrics: ManagedGemmaMetrics,
    ) -> None:
        fields = [
            f"backend={readiness.effective_backend}",
            f"language_pair={readiness.source_language}->{readiness.target_language}",
            f"prompt_tokens={metrics.prompt_tokens}",
        ]
        if metrics.cached_prompt_tokens is not None:
            fields.append(f"cached_prompt_tokens={metrics.cached_prompt_tokens}")
        fields.extend(
            (
                f"completion_tokens={metrics.completion_tokens}",
                f"prompt_ms={metrics.prompt_ms:.3f}",
                f"generation_ms={metrics.generation_ms:.3f}",
                f"generation_tps={metrics.generation_tps:.3f}",
            )
        )
        if readiness.effective_backend == "cpu":
            if metrics.drafted_tokens is not None:
                fields.append(f"drafted_tokens={metrics.drafted_tokens}")
            if metrics.accepted_tokens is not None:
                fields.append(f"accepted_tokens={metrics.accepted_tokens}")
        self._emit("[ManagedGemma][Performance] " + " ".join(fields), logging.INFO)

    def _emit(self, message: str, level: int) -> None:
        if self._log_sink is None:
            return
        try:
            result = self._log_sink(message, level)
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError("managed Gemma log sink must be synchronous")
        except Exception as failure:
            self._retain_secondary(self._record_failure(failure, operation="diagnostic_delivery"))


__all__ = [
    "GEMMA_PROMPT_TEMPLATE_VERSION",
    "ManagedGemmaMetrics",
    "ManagedGemmaReadiness",
    "ManagedGemmaResponse",
    "ManagedGemmaRuntimeClosedError",
    "ManagedGemmaRuntimeError",
    "ManagedGemmaRuntimeMissingError",
    "ManagedGemmaRuntimeVersionError",
    "ManagedGemmaRuntimeOwner",
    "ManagedGemmaRuntimeProcess",
    "ManagedGemmaTransport",
    "build_managed_gemma_system_prompt",
    "validate_gemma_runtime_version",
]
