from __future__ import annotations

import asyncio
import inspect
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Protocol, cast

from puripuly_heart.config.provider_values import (
    LOCAL_GPU_PROVIDERS,
    is_cloud_final_stt_provider,
    is_custom_stt_provider,
)
from puripuly_heart.core.audio.ownership import (
    AudioSegmentSettingsSnapshot,
    OwnedStreamInput,
    OwnedVadEvent,
)
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.error_messages import stt_failure_report
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    LocalASRProviderRuntimeSnapshot,
    ProviderGpuRuntimePort,
    ProviderRuntimeAttachment,
    ProviderRuntimeBuildRequest,
    ProviderRuntimeChannel,
    ProviderRuntimeChannelPhase,
    ProviderRuntimeChannelSnapshot,
    ProviderRuntimeDiagnostic,
    ProviderRuntimeEventHandler,
    ProviderRuntimeExceptionHandler,
    ProviderRuntimeGpuPhase,
    ProviderRuntimeGpuRecoveryRequest,
    ProviderRuntimeGpuSnapshot,
    ProviderRuntimeMutationResult,
    ProviderRuntimePeerEventHandler,
    ProviderRuntimeProviderFactoryPort,
    ProviderRuntimeRecoveryQuiesce,
    ProviderRuntimeReleaseMode,
    ProviderRuntimeTerminalFailureSink,
)
from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRProvisioningPort
from puripuly_heart.core.local_asr.local_stt_assets import LOCAL_QWEN_GPU_MODEL_ID
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.runtime.gpu_asr import GpuASRDiagnostic, physical_gpu_id
from puripuly_heart.core.runtime.provider_handle import ProviderRuntimeHandle
from puripuly_heart.core.stt.diagnostics import (
    recognition_cleanup_failure,
    recognition_failure_diagnostics,
)
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine
from puripuly_heart.domain.recognition import RecognitionStreamIdentity

ProviderRuntimeStateChanged = Callable[
    [LocalASRProviderRuntimeSnapshot],
    Awaitable[None] | None,
]
ProviderRuntimeDiagnosticSink = Callable[
    [ProviderRuntimeDiagnostic],
    Awaitable[None] | None,
]
ProviderGpuRuntimeFactory = Callable[
    [Callable[[GpuASRDiagnostic], Awaitable[None]]],
    ProviderGpuRuntimePort,
]

_CHANNELS: tuple[ProviderRuntimeChannel, ...] = ("self", "peer")
_COMPLETED_NO_GPU_FAILURE_CODES = frozenset({"unsupported_capability"})
logger = logging.getLogger(__name__)


class _ScopedRecognitionProvider(Protocol):
    async def handle_owned_vad_event(self, event: OwnedVadEvent) -> None: ...
    async def handle_stream_input(self, event: OwnedStreamInput) -> None: ...
    def is_current_recognition_stream(self, stream: RecognitionStreamIdentity) -> bool: ...

    async def reject_owned_segment(
        self,
        event: OwnedVadEvent,
        *,
        reason: str,
        outcome: str,
    ) -> None: ...

    async def fail_owned_segment(
        self,
        event: OwnedVadEvent,
        *,
        reason: str,
    ) -> None: ...


@dataclass(slots=True)
class _PrivateCloudSlot:
    provider_id: str
    drain_timeout_s: float
    active: bool = True
    retry: asyncio.Task[Exception | None] | None = None

    def retry_settled(self, _task: asyncio.Task[Exception | None]) -> None:
        self.retry = None


@dataclass(slots=True)
class _CommandBackend:
    engine: ScopedRecognitionEngine
    request: ProviderRuntimeBuildRequest
    revoke: Callable[[], None]
    gpu_runtime: ProviderGpuRuntimePort | None
    settled: asyncio.Event = field(default_factory=asyncio.Event)
    releasing: bool = False


class LocalASRProviderRuntimeOwner:
    resource_fields = (
        "_self_provider_handle",
        "_peer_provider_handle",
        "_gpu_runtime",
        "_gpu_recovery_lock",
        "_gpu_discovery_task",
        "_operation_tasks",
        "_provider_build_tasks",
        "_callback_tasks",
        "_scope",
        "pending provider handoffs",
        "retired providers and event drains",
        "authenticated per-channel CPU workers and shared GPU model residency",
    )
    stop_ingress = "reject new provider, discovery, activation, handoff, and retry commands"
    shutdown_policy = (
        "cancel and await owner operations, close Self and Peer providers, then close the shared "
        "GPU runtime after started native operations settle"
    )
    late_callback_rule = "provider generations reject stale events and GPU-runtime generations reject late diagnostics"

    def __init__(
        self,
        *,
        provider_factory: ProviderRuntimeProviderFactoryPort,
        gpu_runtime_factory: ProviderGpuRuntimeFactory,
        provisioning: LocalASRProvisioningPort,
        self_event_handler: ProviderRuntimeEventHandler | None = None,
        peer_event_handler: ProviderRuntimePeerEventHandler | None = None,
        retired_event_handler: ProviderRuntimeEventHandler | None = None,
        self_exception_handler: ProviderRuntimeExceptionHandler | None = None,
        peer_exception_handler: ProviderRuntimeExceptionHandler | None = None,
        state_changed: ProviderRuntimeStateChanged | None = None,
        diagnostic_sink: ProviderRuntimeDiagnosticSink | None = None,
        diagnostics_capacity: int = 256,
        prebuilt_providers: Mapping[ProviderRuntimeChannel, object | None] | None = None,
    ) -> None:
        if diagnostics_capacity < 1:
            raise ValueError("diagnostics_capacity must be positive")
        self._provider_factory = provider_factory
        self._gpu_runtime_factory = gpu_runtime_factory
        self._provisioning = provisioning
        self._state_changed = state_changed
        self._diagnostic_sink = diagnostic_sink
        self._diagnostics: deque[ProviderRuntimeDiagnostic] = deque(maxlen=diagnostics_capacity)
        self._revision = 0
        self._closing = False
        self._closed = False
        self._close_complete = False
        self._close_lock = asyncio.Lock()
        self._gpu_recovery_lock = asyncio.Lock()
        self._started = False
        initial_providers = dict(prebuilt_providers or {})
        self._channel_phases: dict[ProviderRuntimeChannel, ProviderRuntimeChannelPhase] = {
            channel: "ready" if initial_providers.get(channel) is not None else "inactive"
            for channel in _CHANNELS
        }
        self._provider_ids: dict[ProviderRuntimeChannel, str | None] = {
            channel: _prebuilt_provider_id(initial_providers.get(channel)) for channel in _CHANNELS
        }
        self._model_ids: dict[ProviderRuntimeChannel, str | None] = {
            channel: _prebuilt_model_id(initial_providers.get(channel)) for channel in _CHANNELS
        }
        self._speaker_diarization: dict[ProviderRuntimeChannel, bool] = {
            channel: False for channel in _CHANNELS
        }
        self._last_requests: dict[ProviderRuntimeChannel, ProviderRuntimeBuildRequest] = {}
        self._last_terminal_failure_sinks: dict[
            ProviderRuntimeChannel,
            ProviderRuntimeTerminalFailureSink | None,
        ] = {}
        self._pending_candidates: dict[ProviderRuntimeChannel, object] = {}
        self._pending_requests: dict[ProviderRuntimeChannel, ProviderRuntimeBuildRequest] = {}
        self._operation_tasks: dict[asyncio.Task[object], int] = {}
        self._provider_build_tasks: dict[ProviderRuntimeChannel, set[asyncio.Task[object]]] = {}
        self._callback_tasks: set[asyncio.Task[object]] = set()
        self._probe_locks = {channel: asyncio.Lock() for channel in _CHANNELS}
        self._private_cloud: dict[ProviderRuntimeChannel, _PrivateCloudSlot] = {}
        self._probe_handles: dict[ProviderRuntimeChannel, ProviderRuntimeHandle] = {}
        self._commands: dict[ProviderRuntimeChannel, _CommandBackend] = {}
        self._command_workers: set[asyncio.Task] = set()
        self._scope = LifecycleScope("local-asr-provider-runtime")
        self._gpu_generation = 0
        self._gpu_phase: ProviderRuntimeGpuPhase = "inactive"
        self._gpu_failure_code: str | None = None
        self._gpu_devices = ()
        self._gpu_discovery_attempted = False
        self._gpu_discovery_task: asyncio.Task[LocalASRProviderRuntimeSnapshot] | None = None
        self._gpu_runtime = self._create_gpu_runtime()
        self._handles: dict[ProviderRuntimeChannel, ProviderRuntimeHandle] = {
            "self": ProviderRuntimeHandle(
                name="self_stt",
                provider=initial_providers.get("self"),
                event_handler=self_event_handler,
                retired_event_handler=retired_event_handler,
                exception_handler=self_exception_handler,
                state_changed=self._on_handle_state_changed,
            ),
            "peer": ProviderRuntimeHandle(
                name="peer_stt",
                provider=initial_providers.get("peer"),
                event_handler=peer_event_handler,
                retired_event_handler=retired_event_handler,
                exception_handler=peer_exception_handler,
                state_changed=self._on_handle_state_changed,
            ),
        }

    @property
    def owner_name(self) -> str:
        return "LocalASRProviderRuntimeOwner"

    @property
    def snapshot(self) -> LocalASRProviderRuntimeSnapshot:
        channel_states = tuple(self._channel_snapshot(channel) for channel in _CHANNELS)
        runtime_state = _enum_value(getattr(self._gpu_runtime, "state", "idle"))
        worker_pid = getattr(self._gpu_runtime, "worker_pid", None)
        activation = getattr(self._gpu_runtime, "activation", None)
        active_channels = frozenset(getattr(self._gpu_runtime, "active_channels", ()))
        failure_code = self._gpu_failure_code or getattr(
            self._gpu_runtime,
            "last_failure_code",
            None,
        )
        return LocalASRProviderRuntimeSnapshot(
            channels=channel_states,
            gpu=ProviderRuntimeGpuSnapshot(
                phase="closed" if self._closed else self._gpu_phase,
                devices=tuple(self._gpu_devices),
                active_channels=active_channels,
                pending_count=int(getattr(self._gpu_runtime, "pending_count", 0)),
                worker_pid=worker_pid,
                configured_device_id=getattr(
                    self._gpu_runtime,
                    "configured_device_id",
                    None,
                ),
                configured_model_id=getattr(self._gpu_runtime, "configured_model_id", None),
                model_resident=bool(worker_pid is not None and runtime_state == "ready"),
                retry_required=bool(runtime_state == "failed" or self._gpu_phase == "failed"),
                failure_code=failure_code,
                startup_cleanup=self._gpu_runtime.startup_cleanup_snapshot,
                resolved_device_id=activation.device.device_id if activation else None,
                effective_backend=(activation.backend or "Vulkan") if activation else None,
            ),
            revision=self._revision,
            closed=self._closed,
        )

    @property
    def diagnostics(self) -> tuple[ProviderRuntimeDiagnostic, ...]:
        return tuple(self._diagnostics)

    def lifecycle_owner_snapshot(self) -> dict[str, object]:
        return {
            "owner": self.owner_name,
            "resource_fields": self.resource_fields,
            "stop_ingress": self.stop_ingress,
            "shutdown_policy": self.shutdown_policy,
            "late_callback_rule": self.late_callback_rule,
            "provider_handles": {
                channel: self._handles[channel].lifecycle_owner_snapshot() for channel in _CHANNELS
            },
        }

    async def start(self) -> None:
        self._require_open("start provider runtime")
        if self._started:
            return
        self._started = True
        await asyncio.gather(*(handle.start() for handle in self._handles.values()))
        for channel in _CHANNELS:
            if self._handles[channel].provider is not None:
                self._channel_phases[channel] = "running"
        await self._publish_state()

    async def discover_gpu(
        self,
        *,
        force: bool = False,
    ) -> LocalASRProviderRuntimeSnapshot:
        self._require_open("discover GPU devices")
        task = self._gpu_discovery_task
        if task is not None and not task.done():
            return await asyncio.shield(task)
        if not force and self._gpu_discovery_attempted:
            return self.snapshot
        task = start_lifecycle_task(
            self._scope,
            self._run_gpu_discovery(),
            name=f"{self.owner_name}:gpu-discovery:{self._gpu_generation}",
        )
        self._gpu_discovery_task = task
        try:
            return await asyncio.shield(task)
        finally:
            if self._gpu_discovery_task is task and task.done():
                self._gpu_discovery_task = None

    async def inspect_gpu_readiness(
        self,
        *,
        model_id: str = LOCAL_QWEN_GPU_MODEL_ID,
        explicit_intent: bool,
        device_id: str,
    ) -> LocalASRProviderRuntimeSnapshot:
        return await self._inspect_gpu_readiness(
            explicit_intent=explicit_intent,
            device_id=device_id,
            allow_device_change=False,
            model_id=model_id,
        )

    async def _inspect_gpu_readiness(
        self,
        *,
        explicit_intent: bool,
        device_id: str,
        allow_device_change: bool,
        model_id: str,
        record: bool = True,
    ) -> LocalASRProviderRuntimeSnapshot:
        self._require_open("inspect GPU readiness")
        if not device_id.strip():
            raise ValueError("device_id must be non-empty")

        async def settle(
            phase: ProviderRuntimeGpuPhase,
            failure_code: str | None,
            diagnostic: ProviderRuntimeDiagnostic | None = None,
        ) -> LocalASRProviderRuntimeSnapshot:
            if record:
                self._gpu_phase = phase
                self._gpu_failure_code = failure_code
            if diagnostic is not None:
                await self._emit_diagnostic(diagnostic)
            if not record:
                current = self.snapshot
                return replace(
                    current, gpu=replace(current.gpu, phase=phase, failure_code=failure_code)
                )
            await self._publish_state()
            return self.snapshot

        async with self._operation():
            if not explicit_intent:
                self._gpu_phase = "inactive"
                self._gpu_failure_code = None
                await self._publish_state()
                return self.snapshot
            current = self.snapshot
            if (
                current.gpu.active_channels
                and current.gpu.configured_model_id is not None
                and current.gpu.configured_model_id != model_id
                and not allow_device_change
            ):
                failure = "model_change_requires_quiesce"
                await self._emit_diagnostic(
                    ProviderRuntimeDiagnostic(
                        event="gpu_readiness",
                        outcome="failed",
                        phase="model_validation",
                        model_id=model_id,
                        failure_code=failure,
                    )
                )
                return replace(
                    current, gpu=replace(current.gpu, phase="failed", failure_code=failure)
                )
            await self.discover_gpu()
            known_devices = {device.device_id for device in self._gpu_devices}
            if not self._gpu_devices:
                if self._gpu_phase == "failed":
                    return self.snapshot
                return await settle("unsupported", "no_supported_gpu")
            physical_id = physical_gpu_id(device_id, self._gpu_devices)
            if physical_id != "auto" and physical_id not in known_devices:
                return await settle(
                    "failed",
                    "saved_device_missing",
                    ProviderRuntimeDiagnostic(
                        event="gpu_readiness",
                        outcome="failed",
                        phase="device_validation",
                        device_id=device_id,
                        failure_code="saved_device_missing",
                    ),
                )
            active_channels = frozenset(getattr(self._gpu_runtime, "active_channels", ()))
            configured_device_id = getattr(
                self._gpu_runtime,
                "configured_device_id",
                None,
            )
            if (
                active_channels
                and configured_device_id is not None
                and device_id != configured_device_id
                and not allow_device_change
            ):
                return await settle(
                    "failed",
                    "device_change_requires_quiesce",
                    ProviderRuntimeDiagnostic(
                        event="gpu_readiness",
                        outcome="failed",
                        phase="device_validation",
                        device_id=device_id,
                        failure_code="device_change_requires_quiesce",
                    ),
                )
            if record:
                self._gpu_phase = "validating"
                self._gpu_failure_code = None
                await self._publish_state()
            provisioning = await self._provisioning.inspect_gpu(
                model_ids=(model_id,),
                explicit_intent=True,
                verify_checksums=False,
            )
            status = provisioning.state_for(model_id).status
            phase: ProviderRuntimeGpuPhase
            if status == "ready":
                runtime_state = _enum_value(getattr(self._gpu_runtime, "state", "idle"))
                phase = (
                    "ready"
                    if runtime_state == "ready"
                    and getattr(self._gpu_runtime, "configured_model_id", model_id) == model_id
                    else "available"
                )
            elif status in {"missing", "not_requested"}:
                phase = "not_installed"
            elif status == "downloading":
                phase = "installing"
            else:
                phase = "invalid"
            failure_code = None if status == "ready" else status
            return await settle(
                phase,
                failure_code,
                ProviderRuntimeDiagnostic(
                    event="gpu_readiness",
                    outcome="ready" if status == "ready" else "unavailable",
                    phase=phase,
                    device_id=device_id,
                    model_id=model_id,
                    failure_code=failure_code,
                ),
            )

    async def replace_provider(
        self,
        request: ProviderRuntimeBuildRequest,
        *,
        start: bool,
        on_terminal_failure: ProviderRuntimeTerminalFailureSink | None = None,
    ) -> ProviderRuntimeMutationResult:
        self._require_open("replace provider")
        async with self._operation():
            readiness_failure = await self._request_readiness_failure(request)
            if readiness_failure is not None:
                return self._failed_result(
                    request,
                    failure_code=readiness_failure,
                    failure_stage="readiness",
                    failure_type="ProviderReadinessError",
                )
            channel = request.channel
            previous_provider_id = self._provider_ids[channel]
            previous_model_id = self._model_ids[channel]
            previous_request = self._last_requests.get(channel)
            previous_source_language = (
                previous_request.config.source_language if previous_request is not None else None
            )
            provider, failure_code, failure_type, failure_stage, failure_diagnostics = (
                await self._build_provider(
                    request,
                    on_terminal_failure=on_terminal_failure,
                )
            )
            if provider is None:
                return self._failed_result(
                    request,
                    previous_provider_id=previous_provider_id,
                    failure_code=failure_code or "unclassified",
                    failure_stage=failure_stage or "provider_build",
                    failure_type=failure_type,
                    failure_diagnostics=failure_diagnostics,
                )
            handle = self._handles[channel]
            previous_phase = self._channel_phases[channel]
            next_phase: ProviderRuntimeChannelPhase = (
                "running" if start else ("ready" if request.warmup else "dormant")
            )
            try:
                await handle.replace_provider(provider, start=start)
            except Exception as exc:
                if handle.provider is provider:
                    self._provider_ids[channel] = request.provider_id
                    self._speaker_diarization[channel] = _speaker_diarization(request)
                    self._model_ids[channel] = request.model_id
                    self._last_requests[channel] = request
                    self._last_terminal_failure_sinks[channel] = on_terminal_failure
                    self._channel_phases[channel] = next_phase
                else:
                    self._channel_phases[channel] = previous_phase
                    await _close_provider_for_discard(provider)
                failure_diagnostics = await self._emit_provider_failure(
                    event="provider_replace",
                    request=request,
                    exc=exc,
                    previous_provider_id=previous_provider_id,
                    previous_model_id=previous_model_id,
                    previous_source_language=previous_source_language,
                )
                await self._publish_state()
                return self._failed_result(
                    request,
                    previous_provider_id=previous_provider_id,
                    failure_code=_optional_string(getattr(exc, "code", None)) or "unclassified",
                    failure_stage="provider_replace",
                    failure_type=type(exc).__name__,
                    failure_diagnostics=failure_diagnostics,
                )
            self._provider_ids[channel] = request.provider_id
            self._speaker_diarization[channel] = _speaker_diarization(request)
            self._model_ids[channel] = request.model_id
            self._last_requests[channel] = request
            self._last_terminal_failure_sinks[channel] = on_terminal_failure
            self._channel_phases[channel] = next_phase
            await self._emit_diagnostic(
                ProviderRuntimeDiagnostic(
                    event="provider_replace",
                    outcome="applied",
                    channel=channel,
                    provider_id=request.provider_id,
                    previous_provider_id=previous_provider_id,
                    previous_model_id=previous_model_id,
                    model_id=request.model_id,
                    source_language=request.config.source_language,
                    previous_source_language=previous_source_language,
                    phase=self._channel_phases[channel],
                )
            )
            await self._publish_state()
            return ProviderRuntimeMutationResult(
                status="applied",
                request=request,
                previous_provider_id=previous_provider_id,
                snapshot=self.snapshot,
            )

    def current_provider(self, channel: ProviderRuntimeChannel) -> object | None:
        self._validate_channel(channel)
        return self._handles[channel].provider

    def recognition_probe_handle(self, channel: ProviderRuntimeChannel) -> ProviderRuntimeHandle:
        self._validate_channel(channel)
        return self._handles[channel]

    @asynccontextmanager
    async def isolated_recognition_provider(
        self,
        channel: ProviderRuntimeChannel,
        request: ProviderRuntimeBuildRequest | None,
        *,
        revoke_command: Callable[[], None] | None = None,
    ):
        self._require_open("isolated recognition")
        self._validate_channel(channel)
        handle = self._handles[channel]
        command = revoke_command is not None
        gpu_command = command and request is not None and request.provider_id in LOCAL_GPU_PROVIDERS
        async with self._operation(command=command), AsyncExitStack() as capacity:
            slot = self._private_cloud.get(channel)
            if command and slot is not None and not slot.active:
                await self._close_probe_handle(channel)
            if gpu_command:
                if self._gpu_recovery_lock.locked():
                    yield None, handle.generation
                    return
                await capacity.enter_async_context(self._gpu_recovery_lock)
            with ExitStack() as retained:
                await capacity.enter_async_context(self._probe_locks[channel])
                self._require_open("isolated recognition")
                if (
                    channel in self._private_cloud
                    or channel in self._probe_handles
                    or self._channel_phases[channel] == "building"
                ):
                    yield None, handle.generation
                    return
                provider, generation = retained.enter_context(handle.retain_current_provider())
                if command:
                    if request is None:
                        yield None, generation
                        return
                    if (
                        gpu_command
                        and self._gpu_runtime.active_channels
                        and (
                            self._gpu_runtime.configured_model_id
                            != LOCAL_GPU_MODEL_BY_PROVIDER[request.provider_id]
                            or self._gpu_runtime.configured_device_id != request.gpu_device_id
                        )
                    ):
                        yield None, generation
                        return
                    if (
                        isinstance(provider, ScopedRecognitionEngine)
                        and request.provider_id in provider.exclusive_provider_ids
                    ):
                        attached = self._last_requests.get(channel)
                        if attached is not None and not attached.same_backend(request):
                            yield None, generation
                            return
                        provider = provider.fork_backend(None)
                        retained.close()
                    elif provider is None and handle.has_resources:
                        yield None, generation
                        return
                    else:
                        retained.close()
                        if is_cloud_final_stt_provider(
                            request.provider_id
                        ) or is_custom_stt_provider(request.provider_id):
                            self._private_cloud[channel] = _PrivateCloudSlot(
                                request.provider_id, request.config.drain_timeout_s
                            )
                            retained.callback(self._release_private_cloud, channel)
                            await capacity.aclose()
                        provider = await self._provider_factory.create(
                            request, gpu_runtime=self._gpu_runtime, isolated=True
                        )
                elif provider is not None or request is None or handle.has_resources:
                    yield provider, generation
                    return
                else:
                    provider = await self._provider_factory.create(
                        request, gpu_runtime=self._gpu_runtime, isolated=True
                    )
                self._probe_handles[channel] = ProviderRuntimeHandle(
                    name=f"{channel}_isolated_recognition", provider=provider
                )
                shared = None
                if (
                    revoke_command is not None
                    and isinstance(provider, ScopedRecognitionEngine)
                    and request is not None
                ):
                    shared = self._commands[channel] = _CommandBackend(
                        provider,
                        request,
                        revoke_command,
                        self._gpu_runtime if gpu_command else None,
                    )
                    await capacity.aclose()
                try:
                    self._require_open("isolated recognition")
                    yield provider, generation
                finally:
                    if shared is not None:
                        shared.releasing = True
                    try:
                        await self._close_probe_handle(channel)
                    finally:
                        if shared is not None:
                            del self._commands[channel]
                            shared.settled.set()

    def _release_private_cloud(self, channel: ProviderRuntimeChannel) -> None:
        if channel in self._probe_handles:
            self._private_cloud[channel].active = False
        else:
            del self._private_cloud[channel]

    async def _close_probe_handle(self, channel: ProviderRuntimeChannel) -> None:
        slot = self._private_cloud.get(channel)
        if slot is None or slot.active:
            await self._close_isolated_handle(channel)
            return
        if slot.retry is None:
            slot.retry = start_lifecycle_task(
                self._scope,
                self._retry_private_cloud_close(channel, slot.provider_id),
                name=f"{channel}-private-cloud-cleanup",
            )
            slot.retry.add_done_callback(slot.retry_settled)
        async with asyncio.timeout(slot.drain_timeout_s):
            failure = await asyncio.shield(slot.retry)
        if failure is not None:
            raise failure

    async def _retry_private_cloud_close(
        self, channel: ProviderRuntimeChannel, provider_id: str
    ) -> Exception | None:
        try:
            await self._close_isolated_handle(channel)
        except Exception as exc:
            diagnostics = getattr(exc, "failure_diagnostics", None)
            if not isinstance(diagnostics, ErrorDiagnostics):
                diagnostics = recognition_cleanup_failure(
                    exc, provider=provider_id, channel=channel
                )
            await self._emit_diagnostic(
                ProviderRuntimeDiagnostic(
                    event="private_cloud_cleanup",
                    outcome="failed",
                    channel=channel,
                    provider_id=provider_id,
                    failure_type=type(exc).__name__,
                    failure_code=diagnostics.code,
                    failure_diagnostics=diagnostics,
                )
            )
            return exc
        return None

    async def _close_isolated_handle(self, channel: ProviderRuntimeChannel) -> None:
        handle = self._probe_handles[channel]
        provider = handle.provider
        if isinstance(provider, ScopedRecognitionEngine):
            await provider.close_backend_and_wait()
        await handle.close()
        self._probe_handles.pop(channel)
        slot = self._private_cloud.get(channel)
        if slot is not None and not slot.active:
            del self._private_cloud[channel]

    async def replace_prebuilt_provider(
        self,
        channel: ProviderRuntimeChannel,
        provider: object | None,
        *,
        start: bool,
    ) -> object | None:
        self._require_open("replace prebuilt provider")
        self._validate_channel(channel)
        async with self._operation():
            try:
                return await self._handles[channel].replace_provider(provider, start=start)
            finally:
                current = self._handles[channel].provider
                self._provider_ids[channel] = _prebuilt_provider_id(current)
                self._speaker_diarization[channel] = False
                self._model_ids[channel] = _prebuilt_model_id(current)
                self._channel_phases[channel] = (
                    "inactive" if current is None else "running" if start else "ready"
                )
                await self._publish_state()

    async def handoff_prebuilt_provider(
        self,
        channel: ProviderRuntimeChannel,
        provider: object,
        *,
        start: bool,
    ) -> object | None:
        self._require_open("handoff prebuilt provider")
        self._validate_channel(channel)
        async with self._operation():
            self._pending_candidates[channel] = provider
            try:
                previous = await self._handles[channel].handoff_provider_at_boundary(
                    provider,
                    start=start,
                )
            except asyncio.CancelledError as exc:
                primary = self._record_interrupted_operation(channel, exc, "provider_handoff")
                try:
                    await self._handles[channel].cancel_pending_handoff(provider)
                except Exception as cleanup_exc:
                    self._record_cleanup_failure(channel, cleanup_exc, primary_failure=primary)
                await self._discard_pending_candidate(channel, provider, primary_failure=primary)
                raise
            except Exception as exc:
                primary = self._record_interrupted_operation(channel, exc, "provider_handoff")
                await self._discard_pending_candidate(channel, provider, primary_failure=primary)
                raise
            self._pending_candidates.pop(channel, None)
            self._provider_ids[channel] = _prebuilt_provider_id(provider)
            self._speaker_diarization[channel] = False
            self._model_ids[channel] = _prebuilt_model_id(provider)
            self._channel_phases[channel] = "running" if start else "ready"
            await self._publish_state()
            return previous

    async def handoff_provider(
        self,
        request: ProviderRuntimeBuildRequest,
        *,
        start: bool,
        on_terminal_failure: ProviderRuntimeTerminalFailureSink | None = None,
    ) -> ProviderRuntimeMutationResult:
        self._require_open("handoff provider")
        async with self._operation():
            readiness_failure = await self._request_readiness_failure(request)
            if readiness_failure is not None:
                return self._failed_result(
                    request,
                    failure_code=readiness_failure,
                    failure_stage="readiness",
                    failure_type="ProviderReadinessError",
                )
            channel = request.channel
            previous_provider_id = self._provider_ids[channel]
            previous_model_id = self._model_ids[channel]
            previous_request = self._last_requests.get(channel)
            previous_source_language = (
                previous_request.config.source_language if previous_request is not None else None
            )
            provider, failure_code, failure_type, failure_stage, failure_diagnostics = (
                await self._build_provider(
                    request,
                    on_terminal_failure=on_terminal_failure,
                )
            )
            if provider is None:
                return self._failed_result(
                    request,
                    previous_provider_id=previous_provider_id,
                    failure_code=failure_code or "unclassified",
                    failure_stage=failure_stage or "provider_build",
                    failure_type=failure_type,
                    failure_diagnostics=failure_diagnostics,
                )
            self._pending_candidates[channel] = provider
            self._pending_requests[channel] = request
            try:
                await self._handles[channel].handoff_provider_at_boundary(
                    provider,
                    start=start,
                )
                if (
                    request.provider_id == "qwen_audio"
                    and self._handles[channel].provider is not provider
                ):
                    await self._handles[channel].reclaim_qwen_resources()
                    raise RuntimeError("provider_handoff_not_admitted")
            except asyncio.CancelledError as exc:
                primary = self._record_interrupted_operation(channel, exc, "provider_handoff")
                try:
                    await self._handles[channel].cancel_pending_handoff(provider)
                except Exception as cleanup_exc:
                    self._record_cleanup_failure(channel, cleanup_exc, primary_failure=primary)
                await self._discard_pending_candidate(channel, provider, primary_failure=primary)
                raise
            except Exception as exc:
                failure_diagnostics = await self._emit_provider_failure(
                    event="provider_handoff",
                    request=request,
                    exc=exc,
                    previous_provider_id=previous_provider_id,
                    previous_model_id=previous_model_id,
                    previous_source_language=previous_source_language,
                )
                await self._discard_pending_candidate(
                    channel, provider, primary_failure=failure_diagnostics
                )
                await self._publish_state()
                return self._failed_result(
                    request,
                    previous_provider_id=previous_provider_id,
                    failure_code=_optional_string(getattr(exc, "code", None)) or "unclassified",
                    failure_stage="provider_handoff",
                    failure_type=type(exc).__name__,
                    failure_diagnostics=failure_diagnostics,
                )
            self._pending_candidates.pop(channel, None)
            self._pending_requests.pop(channel, None)
            self._provider_ids[channel] = request.provider_id
            self._speaker_diarization[channel] = _speaker_diarization(request)
            self._model_ids[channel] = request.model_id
            self._last_requests[channel] = request
            self._last_terminal_failure_sinks[channel] = on_terminal_failure
            self._channel_phases[channel] = (
                "running" if start else ("ready" if request.warmup else "dormant")
            )
            await self._emit_diagnostic(
                ProviderRuntimeDiagnostic(
                    event="provider_handoff",
                    outcome="applied",
                    channel=channel,
                    provider_id=request.provider_id,
                    previous_provider_id=previous_provider_id,
                    previous_model_id=previous_model_id,
                    model_id=request.model_id,
                    source_language=request.config.source_language,
                    previous_source_language=previous_source_language,
                    phase=self._channel_phases[channel],
                )
            )
            await self._publish_state()
            return ProviderRuntimeMutationResult(
                status="applied",
                request=request,
                previous_provider_id=previous_provider_id,
                snapshot=self.snapshot,
            )

    async def commit_handoff(self, channel: ProviderRuntimeChannel) -> None:
        self._require_open("commit provider handoff")
        self._validate_channel(channel)
        request = self._pending_requests.get(channel)
        candidate = self._pending_candidates.get(channel)
        await self._handles[channel].commit_pending_handoff()
        if request is not None and self._handles[channel].provider is candidate:
            self._provider_ids[channel] = request.provider_id
            self._speaker_diarization[channel] = _speaker_diarization(request)
            self._model_ids[channel] = request.model_id
        await self._publish_state()

    async def cancel_handoff(self, channel: ProviderRuntimeChannel) -> bool:
        self._require_open("cancel provider handoff")
        self._validate_channel(channel)
        provider = self._pending_candidates.get(channel)
        if provider is None:
            return False
        cancelled = await self._handles[channel].cancel_pending_handoff(provider)
        if cancelled:
            await self._discard_pending_candidate(channel, provider)
            await self._publish_state()
        return cancelled

    async def release_channel(
        self,
        channel: ProviderRuntimeChannel,
        *,
        mode: ProviderRuntimeReleaseMode,
        release_backend_after: float | None = None,
    ) -> None:
        self._require_open("release provider channel")
        self._validate_channel(channel)
        async with self._operation():
            if mode == "abort":
                current = asyncio.current_task()
                builds = tuple(
                    task
                    for task in self._provider_build_tasks.get(channel, ())
                    if task is not current and not task.done()
                )
                for task in builds:
                    task.cancel()
                if builds:
                    await asyncio.gather(*builds, return_exceptions=True)
            handle = self._handles[channel]
            if mode == "drain":
                await handle.drain_for_toggle_off(
                    release_backend_after=release_backend_after,
                )
                self._channel_phases[channel] = "dormant"
            elif mode == "dormant":
                provider = handle.provider
                if provider is not None:
                    await handle.retire_for_dormant_reuse(provider)
                self._channel_phases[channel] = "dormant"
            elif mode == "abort":
                try:
                    await handle.abort_and_release()
                finally:
                    if handle.provider is None:
                        self._provider_ids[channel] = None
                        self._speaker_diarization[channel] = False
                        self._model_ids[channel] = None
                        self._channel_phases[channel] = "inactive"
            else:
                raise ValueError("unsupported provider release mode")
            await self._emit_diagnostic(
                ProviderRuntimeDiagnostic(
                    event="provider_release",
                    outcome="applied",
                    channel=channel,
                    provider_id=self._provider_ids[channel],
                    phase=mode,
                )
            )
            await self._publish_state()

    async def start_channel(self, channel: ProviderRuntimeChannel) -> None:
        self._require_open("start provider channel")
        self._validate_channel(channel)
        await self._handles[channel].start()
        if self._handles[channel].provider is not None:
            self._channel_phases[channel] = "running"
        await self._publish_state()

    async def warmup_channel(
        self,
        channel: ProviderRuntimeChannel,
        *,
        operation_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        self._require_open("warm provider channel")
        self._validate_channel(channel)
        async with self._operation():
            provider, generation = self._handles[channel].current_provider_generation()
            if provider is None:
                raise RuntimeError(f"no provider is attached for {channel}")
            previous_phase = self._channel_phases[channel]
            self._channel_phases[channel] = "building"
            await self._publish_state()
            try:
                if isinstance(provider, ScopedRecognitionEngine):
                    await provider.warmup(operation_id=operation_id, request_id=request_id)
                else:
                    await _call_async_method(provider, "warmup")
            except Exception as exc:
                current = self._handles[channel].is_current_provider_generation(
                    provider=provider, generation=generation
                )
                usable = None
                outcome = "superseded"
                severity = "info"
                if current:
                    self._channel_phases[channel] = previous_phase
                    usable = self._provider_ids[channel] not in LOCAL_GPU_PROVIDERS or (
                        self._gpu_phase == "ready" and channel in self._gpu_runtime.active_channels
                    )
                    outcome = "degraded" if usable else "failed"
                    severity = "warning" if usable else "error"
                diagnostics = replace(
                    recognition_failure_diagnostics(
                        exc,
                        provider=self._provider_ids[channel] or "stt",
                        channel=channel,
                        operation="provider_warmup",
                        reason="provider_not_ready",
                    ),
                    generation=generation,
                    operation_id=operation_id,
                    request_id=request_id,
                )
                diagnostics = replace(
                    diagnostics,
                    fields={
                        **diagnostics.fields,
                        "warmup_usable": usable,
                        "observed_state": previous_phase,
                    },
                )
                emit_failure(
                    logger,
                    diagnostics,
                    severity=severity,
                    disposition=outcome,
                    stage="provider_warmup",
                )
                await self._emit_diagnostic(
                    ProviderRuntimeDiagnostic(
                        event="provider_warmup",
                        outcome=outcome,
                        channel=channel,
                        provider_id=self._provider_ids[channel],
                        model_id=self._model_ids[channel],
                        phase=self._channel_phases[channel],
                        failure_code=_optional_string(getattr(exc, "code", None)),
                        failure_type=type(exc).__name__,
                        failure_diagnostics=diagnostics,
                    )
                )
                await self._publish_state()
                exc.failure_diagnostics = diagnostics
                raise
            if self._handles[channel].is_current_provider_generation(
                provider=provider,
                generation=generation,
            ):
                self._channel_phases[channel] = (
                    "running" if previous_phase == "running" else "ready"
                )
            await self._publish_state()

    async def handle_vad_event(
        self,
        channel: ProviderRuntimeChannel,
        event: object,
    ) -> None:
        self._require_open("dispatch provider VAD event")
        self._validate_channel(channel)
        if channel != "self":
            raise ValueError("unowned VAD dispatch is self-only")
        async with self._operation():
            provider, generation = self._handles[channel].current_provider_generation()
            if provider is None:
                return
            await _call_async_method_with_argument(provider, "handle_vad_event", event)
            if not self._handles[channel].is_current_provider_generation(
                provider=provider,
                generation=generation,
            ):
                return

    async def observe_source_activity(
        self,
        channel: ProviderRuntimeChannel,
        *,
        speech_observed: bool,
        observed_at_monotonic_s: float,
    ) -> None:
        self._require_open("dispatch provider source activity")
        self._validate_channel(channel)
        async with self._operation():
            for provider in self._source_fact_targets(self._handles[channel]):
                observe = getattr(provider, "observe_source_activity", None)
                if not callable(observe):
                    continue
                await observe(
                    speech_observed=speech_observed,
                    observed_at_monotonic_s=observed_at_monotonic_s,
                )

    async def observe_pending_source_work(
        self,
        channel: ProviderRuntimeChannel,
        *,
        pending: bool,
    ) -> None:
        self._require_open("dispatch pending provider source work")
        self._validate_channel(channel)
        async with self._operation():
            for provider in self._source_fact_targets(self._handles[channel]):
                observe = getattr(provider, "observe_pending_source_work", None)
                if callable(observe):
                    await observe(pending=pending)

    @staticmethod
    def _source_fact_targets(handle: ProviderRuntimeHandle) -> tuple[object, ...]:
        current, _generation = handle.current_provider_generation()
        targets: list[object] = []
        if current is not None:
            targets.append(current)
        for retained in handle.retained_scoped_providers:
            if not any(candidate is retained for candidate in targets):
                targets.append(retained)
        return tuple(targets)

    async def handle_owned_vad_event(
        self,
        channel: ProviderRuntimeChannel,
        event: OwnedVadEvent,
    ) -> None:
        self._require_open("dispatch scoped provider VAD event")
        self._validate_channel(channel)
        async with self._operation():
            target = await self._scoped_provider_for_owned_event(channel, event)
            await target.handle_owned_vad_event(event)

    async def handle_stream_input(
        self,
        channel: ProviderRuntimeChannel,
        event: OwnedStreamInput,
    ) -> None:
        self._require_open("dispatch scoped provider stream input")
        self._validate_channel(channel)
        async with self._operation():
            target = await self._scoped_provider_for_settings(channel, event.settings)
            await target.handle_stream_input(event)

    def is_current_recognition_stream(
        self,
        channel: ProviderRuntimeChannel,
        stream: RecognitionStreamIdentity,
    ) -> bool:
        if self._closed or channel != stream.channel:
            return False
        self._validate_channel(channel)
        return any(
            callable(method := getattr(target, "is_current_recognition_stream", None))
            and method(stream)
            for target in self._source_fact_targets(self._handles[channel])
        )

    async def reject_owned_segment(
        self,
        channel: ProviderRuntimeChannel,
        event: OwnedVadEvent,
        *,
        reason: str,
        outcome: str,
    ) -> None:
        self._require_open("reject scoped provider segment")
        self._validate_channel(channel)
        async with self._operation():
            target = await self._scoped_provider_for_owned_event(channel, event)
            await target.reject_owned_segment(event, reason=reason, outcome=outcome)

    async def fail_owned_segment(
        self,
        channel: ProviderRuntimeChannel,
        event: OwnedVadEvent,
        *,
        reason: str,
    ) -> None:
        self._require_open("fail scoped provider segment")
        self._validate_channel(channel)
        async with self._operation():
            target = await self._scoped_provider_for_owned_event(channel, event)
            await target.fail_owned_segment(event, reason=reason)

    async def _scoped_provider_for_owned_event(
        self,
        channel: ProviderRuntimeChannel,
        event: OwnedVadEvent,
    ) -> _ScopedRecognitionProvider:
        return await self._scoped_provider_for_settings(channel, event.segment.settings)

    async def _scoped_provider_for_settings(
        self,
        channel: ProviderRuntimeChannel,
        settings: AudioSegmentSettingsSnapshot,
    ) -> _ScopedRecognitionProvider:
        handle = self._handles[channel]
        scope = settings.provider_configuration_scope

        def accepts(provider: object) -> bool:
            return (
                getattr(provider, "scoped_settings_scope", None) == scope
                and getattr(provider, "provider_activation", None) is settings.provider_activation
            )

        current, _generation = handle.current_provider_generation()
        target = next(
            (provider for provider in handle.retained_scoped_providers if accepts(provider)),
            None,
        )
        if target is None and current is not None:
            if accepts(current):
                for retired in handle.retained_scoped_providers:
                    if not await handle.retire_retained_scoped_provider(retired):
                        raise RuntimeError("provider_resource_quarantined")
                target = current
        if target is None:
            raise RuntimeError(f"no {channel} provider accepts the segment configuration scope")
        if settings.provider_id == "qwen_audio":
            await handle.reclaim_qwen_resources(settings_scope=scope, admitted_provider=target)
        return cast(_ScopedRecognitionProvider, target)

    async def recover_gpu(
        self,
        request: ProviderRuntimeGpuRecoveryRequest,
        *,
        quiesce: ProviderRuntimeRecoveryQuiesce | None = None,
    ) -> LocalASRProviderRuntimeSnapshot:
        self._require_open("recover GPU runtime")
        targets = {item.request.channel: item for item in request.channels}
        async with self._gpu_recovery_lock:
            async with self._operation():
                for channel, command in tuple(self._commands.items()):
                    if command.gpu_runtime is not self._gpu_runtime:
                        continue
                    command.releasing = True
                    command.revoke()
                    async with asyncio.timeout(command.request.config.drain_timeout_s):
                        await command.settled.wait()
                    if channel in self._probe_handles:
                        raise RuntimeError("GPU command resource cleanup incomplete")
                unavailable_phase: ProviderRuntimeGpuPhase | None = None
                unavailable_failure_code: str | None = None
                if targets:
                    model_id = LOCAL_GPU_MODEL_BY_PROVIDER[
                        next(iter(targets.values())).request.provider_id
                    ]
                    resident_model_id = getattr(self._gpu_runtime, "configured_model_id", None)
                    preserve_resident = (
                        request.reason == "settings_restart"
                        and getattr(self._gpu_runtime, "configured_device_id", None)
                        == request.device_id
                        and resident_model_id is not None
                        and resident_model_id != model_id
                    )
                    readiness = await self._inspect_gpu_readiness(
                        explicit_intent=True,
                        device_id=request.device_id,
                        allow_device_change=True,
                        model_id=model_id,
                        record=not preserve_resident,
                    )
                    if readiness.gpu.phase not in {"available", "ready"}:
                        if preserve_resident:
                            return readiness
                        unavailable_phase = readiness.gpu.phase
                        unavailable_failure_code = readiness.gpu.failure_code
                current_gpu_channels = {
                    channel
                    for channel in _CHANNELS
                    if self._provider_ids[channel] in LOCAL_GPU_PROVIDERS
                    or channel in getattr(self._gpu_runtime, "active_channels", frozenset())
                }
                affected_channels = tuple(
                    channel
                    for channel in _CHANNELS
                    if channel in current_gpu_channels | targets.keys()
                )
                for channel, target in targets.items():
                    self._last_requests[channel] = target.request
                    self._last_terminal_failure_sinks[channel] = target.on_terminal_failure
                if unavailable_phase is None:
                    self._gpu_phase = "validating"
                    self._gpu_failure_code = None
                await self._publish_state()
                try:
                    if quiesce is not None and affected_channels:
                        await quiesce(affected_channels)
                    for channel in _CHANNELS:
                        if self._provider_ids[channel] in LOCAL_GPU_PROVIDERS:
                            await self.release_channel(channel, mode="abort")
                    previous_runtime = self._gpu_runtime
                    await previous_runtime.close()
                    self._gpu_runtime = self._create_gpu_runtime()
                    self._gpu_phase = "idle"
                    if unavailable_phase is not None:
                        self._gpu_phase = unavailable_phase
                        self._gpu_failure_code = unavailable_failure_code
                        await self._emit_diagnostic(
                            ProviderRuntimeDiagnostic(
                                event="gpu_recovery",
                                outcome="unavailable",
                                phase=unavailable_phase,
                                device_id=request.device_id,
                                failure_code=unavailable_failure_code,
                            )
                        )
                        await self._publish_state()
                        return self.snapshot
                    for channel in _CHANNELS:
                        target = targets.get(channel)
                        if target is None:
                            continue
                        result = await self.replace_provider(
                            target.request,
                            start=target.start,
                            on_terminal_failure=target.on_terminal_failure,
                        )
                        if result.status != "applied":
                            raise RuntimeError(f"GPU provider recovery failed for {channel}")
                except asyncio.CancelledError as exc:
                    if self._closing:
                        raise
                    cleanup_failures = await asyncio.shield(self._cleanup_failed_gpu_recovery())
                    if cleanup_failures:
                        raise BaseExceptionGroup(
                            "GPU provider recovery cancellation cleanup failed",
                            [exc, *cleanup_failures],
                        ) from exc
                    raise
                except Exception as exc:
                    cleanup_failures = await self._cleanup_failed_gpu_recovery()
                    self._gpu_phase = "failed"
                    self._gpu_failure_code = (
                        _optional_string(getattr(exc, "code", None)) or type(exc).__name__
                    )
                    await self._emit_diagnostic(
                        ProviderRuntimeDiagnostic(
                            event="gpu_recovery",
                            outcome="failed",
                            phase="failed",
                            device_id=request.device_id,
                            failure_code=self._gpu_failure_code,
                            failure_type=type(exc).__name__,
                        )
                    )
                    await self._publish_state()
                    if cleanup_failures:
                        raise ExceptionGroup(
                            "GPU provider recovery and cleanup failed",
                            [exc, *cleanup_failures],
                        ) from exc
                    raise
                self._gpu_phase = "ready" if targets else "inactive"
                self._gpu_failure_code = None
                await self._emit_diagnostic(
                    ProviderRuntimeDiagnostic(
                        event="gpu_recovery",
                        outcome="applied",
                        phase=self._gpu_phase,
                        device_id=request.device_id,
                    )
                )
                await self._publish_state()
                return self.snapshot

    async def _cleanup_failed_gpu_recovery(self) -> list[Exception]:
        failures: list[Exception] = []
        for channel in _CHANNELS:
            if self._provider_ids[channel] not in LOCAL_GPU_PROVIDERS:
                continue
            try:
                await self.release_channel(channel, mode="abort")
            except Exception as exc:
                failures.append(exc)
        if failures:
            return failures
        runtime = self._gpu_runtime
        try:
            await runtime.close()
        except Exception as exc:
            failures.append(exc)
        else:
            if self._gpu_runtime is runtime:
                self._gpu_runtime = self._create_gpu_runtime()
        return failures

    async def close(self) -> None:
        if self._close_complete:
            return
        async with self._close_lock:
            if self._close_complete:
                return
            self._closing = True
            self._closed = True
            self._gpu_phase = "closed"
            for channel in _CHANNELS:
                self._channel_phases[channel] = "closed"
            await self._publish_state()
            if self._command_workers:
                _, pending = await asyncio.wait(tuple(self._command_workers), timeout=1.0)
                if pending:
                    self._closing = False
                    raise TimeoutError("isolated command cleanup incomplete")
            current = asyncio.current_task()
            operation_tasks = tuple(
                task for task in self._operation_tasks if task is not current and not task.done()
            )
            for task in operation_tasks:
                task.cancel()
            discovery_task = self._gpu_discovery_task
            if (
                discovery_task is not None
                and discovery_task is not current
                and not discovery_task.done()
            ):
                discovery_task.cancel()
            failures: list[Exception] = []
            if operation_tasks:
                operation_results = await asyncio.gather(
                    *operation_tasks,
                    return_exceptions=True,
                )
                failures.extend(
                    failure
                    for result in operation_results
                    if (failure := _close_failure_from_task_result(result)) is not None
                )
            if discovery_task is not None and discovery_task is not current:
                discovery_results = await asyncio.gather(
                    discovery_task,
                    return_exceptions=True,
                )
                failures.extend(
                    failure
                    for result in discovery_results
                    if (failure := _close_failure_from_task_result(result)) is not None
                )
            for channel in _CHANNELS:
                try:
                    await self._handles[channel].close()
                except Exception as exc:
                    failures.append(exc)
            for channel, provider in tuple(self._pending_candidates.items()):
                try:
                    await self._discard_pending_candidate(channel, provider)
                except Exception as exc:
                    failures.append(exc)
            for channel in tuple(self._probe_handles):
                try:
                    await self._close_probe_handle(channel)
                except Exception as exc:
                    failures.append(exc)
            try:
                await self._gpu_runtime.close()
            except Exception as exc:
                failures.append(exc)
            callback_tasks = tuple(
                task for task in self._callback_tasks if task is not current and not task.done()
            )
            if callback_tasks:
                callback_results = await asyncio.gather(
                    *callback_tasks,
                    return_exceptions=True,
                )
                failures.extend(
                    result for result in callback_results if isinstance(result, Exception)
                )
            if not self._private_cloud:
                try:
                    await self._scope.close()
                except Exception as exc:
                    failures.append(exc)
            self._closing = False
            if failures:
                raise ExceptionGroup("Local ASR provider runtime close failed", failures)
            self._close_complete = True

    async def _run_gpu_discovery(self) -> LocalASRProviderRuntimeSnapshot:
        async with self._operation():
            self._gpu_phase = "discovering"
            self._gpu_failure_code = None
            await self._emit_diagnostic(
                ProviderRuntimeDiagnostic(
                    event="gpu_discovery",
                    outcome="started",
                    phase="discovering",
                )
            )
            await self._publish_state()
            try:
                devices = await self._gpu_runtime.discover_devices()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failure_code = _gpu_discovery_failure_code(exc)
                if failure_code in _COMPLETED_NO_GPU_FAILURE_CODES:
                    return await self._finish_gpu_discovery(
                        devices=(),
                        phase="unsupported",
                        outcome="unsupported",
                        failure_code="no_supported_gpu",
                    )
                self._gpu_discovery_attempted = False
                self._gpu_devices = ()
                self._gpu_phase = "failed"
                self._gpu_failure_code = failure_code
                await self._emit_diagnostic(
                    ProviderRuntimeDiagnostic(
                        event="gpu_discovery",
                        outcome="failed",
                        phase="failed",
                        failure_code=self._gpu_failure_code,
                        failure_type=type(exc).__name__,
                    )
                )
                await self._publish_state()
                return self.snapshot
            return await self._finish_gpu_discovery(
                devices=devices,
                phase="idle" if devices else "unsupported",
                outcome="ready" if devices else "unsupported",
                failure_code=None if devices else "no_supported_gpu",
            )

    async def _finish_gpu_discovery(
        self,
        *,
        devices: tuple[object, ...],
        phase: ProviderRuntimeGpuPhase,
        outcome: str,
        failure_code: str | None,
    ) -> LocalASRProviderRuntimeSnapshot:
        self._gpu_discovery_attempted = True
        self._gpu_devices = devices
        self._gpu_phase = phase
        self._gpu_failure_code = failure_code
        await self._emit_diagnostic(
            ProviderRuntimeDiagnostic(
                event="gpu_discovery",
                outcome=outcome,
                phase=self._gpu_phase,
                failure_code=failure_code,
            )
        )
        await self._publish_state()
        return self.snapshot

    async def _request_readiness_failure(self, request: ProviderRuntimeBuildRequest) -> str | None:
        if request.provider_id not in LOCAL_GPU_PROVIDERS:
            return None
        snapshot = await self.inspect_gpu_readiness(
            model_id=LOCAL_GPU_MODEL_BY_PROVIDER[request.provider_id],
            explicit_intent=True,
            device_id=request.gpu_device_id,
        )
        if snapshot.gpu.phase in {"available", "ready"}:
            return None
        return snapshot.gpu.failure_code or "provider_readiness_unavailable"

    async def _build_provider(
        self,
        request: ProviderRuntimeBuildRequest,
        *,
        on_terminal_failure: ProviderRuntimeTerminalFailureSink | None,
    ) -> tuple[object | None, str | None, str | None, str | None, ErrorDiagnostics | None]:
        async with self._probe_locks[request.channel]:
            return await self._build_provider_at_capacity(
                request, on_terminal_failure=on_terminal_failure
            )

    async def _build_provider_at_capacity(
        self,
        request: ProviderRuntimeBuildRequest,
        *,
        on_terminal_failure: ProviderRuntimeTerminalFailureSink | None,
    ) -> tuple[object | None, str | None, str | None, str | None, ErrorDiagnostics | None]:
        channel = request.channel
        previous_phase = self._channel_phases[channel]
        self._channel_phases[channel] = "building"
        task = asyncio.current_task()
        if task is not None and request.provider_id in LOCAL_GPU_PROVIDERS:
            self._provider_build_tasks.setdefault(channel, set()).add(task)
        provider: object | None = None
        failure_stage = "provider_build"
        try:
            await self._publish_state()
            command = self._commands.get(channel)
            if (
                command is not None
                and command.request.provider_id in command.engine.exclusive_provider_ids
                and request.provider_id in command.engine.exclusive_provider_ids
            ):
                if (
                    not command.releasing
                    and (command.gpu_runtime is None or command.gpu_runtime is self._gpu_runtime)
                    and command.request.same_backend(request)
                ):
                    provider = command.engine.fork_backend(on_terminal_failure)
                else:
                    failure_stage = "provider_reclaim"
                    async with asyncio.timeout(request.config.drain_timeout_s):
                        await command.settled.wait()
            if (
                provider is None
                and channel not in self._commands
                and channel not in self._private_cloud
                and channel in self._probe_handles
            ):
                failure_stage = "provider_reclaim"
                await self._close_probe_handle(channel)
            if request.provider_id == "qwen_audio":
                failure_stage = "provider_reclaim"
                await self._handles[channel].reclaim_qwen_resources(
                    settings_scope=(
                        request.provider_id,
                        request.provider_signature,
                        request.runtime_signature,
                    )
                )
            failure_stage = "provider_build"
            if provider is None:
                result = self._provider_factory.create(
                    request,
                    gpu_runtime=self._gpu_runtime,
                    on_terminal_failure=on_terminal_failure,
                )
                provider = await result if inspect.isawaitable(result) else result
            if provider is None:
                raise RuntimeError("provider factory returned no provider")
            if isinstance(provider, ScopedRecognitionEngine) and isinstance(
                on_terminal_failure, ProviderRuntimeAttachment
            ):
                provider.provider_activation = on_terminal_failure.token
            if request.warmup:
                failure_stage = "provider_warmup"
                if isinstance(provider, ScopedRecognitionEngine):
                    await provider.warmup(
                        operation_id=request.operation_id, request_id=request.request_id
                    )
                else:
                    await _call_async_method(provider, "warmup")
            return provider, None, None, None, None
        except asyncio.CancelledError as exc:
            if provider is not None:
                primary = self._record_interrupted_operation(channel, exc, failure_stage)
                try:
                    await _close_provider_for_discard(provider)
                except Exception as cleanup_exc:
                    self._pending_candidates[channel] = provider
                    self._pending_requests[channel] = request
                    self._record_cleanup_failure(channel, cleanup_exc, primary_failure=primary)
            raise
        except Exception as exc:
            self._channel_phases[channel] = (
                previous_phase if self._handles[channel].provider is not None else "failed"
            )
            failure_diagnostics = await self._emit_provider_failure(
                event=failure_stage,
                request=request,
                exc=exc,
                previous_provider_id=self._provider_ids[channel],
                previous_model_id=self._model_ids[channel],
                previous_source_language=(
                    self._last_requests[channel].config.source_language
                    if channel in self._last_requests
                    else None
                ),
            )
            if provider is not None:
                try:
                    await _close_provider_for_discard(provider)
                except Exception as cleanup_exc:
                    self._pending_candidates[channel] = provider
                    self._pending_requests[channel] = request
                    self._record_cleanup_failure(
                        channel, cleanup_exc, primary_failure=failure_diagnostics
                    )
            await self._publish_state()
            return (
                None,
                _optional_string(getattr(exc, "code", None)) or "unclassified",
                type(exc).__name__,
                failure_stage,
                failure_diagnostics,
            )
        finally:
            builds = self._provider_build_tasks.get(channel)
            if builds is not None and task is not None:
                builds.discard(task)
                if not builds:
                    self._provider_build_tasks.pop(channel)

    async def _discard_pending_candidate(
        self,
        channel: ProviderRuntimeChannel,
        provider: object,
        primary_failure: ErrorDiagnostics | None = None,
    ) -> None:
        if self._pending_candidates.get(channel) is not provider:
            return
        try:
            await _close_provider_for_discard(provider)
        except Exception as exc:
            self._record_cleanup_failure(channel, exc, primary_failure=primary_failure)
            if primary_failure is None:
                raise
            return
        if self._pending_candidates.get(channel) is provider:
            self._pending_candidates.pop(channel, None)
            self._pending_requests.pop(channel, None)

    def _record_interrupted_operation(
        self, channel: ProviderRuntimeChannel, exception: BaseException, stage: str
    ) -> ErrorDiagnostics:
        cancelled = isinstance(exception, asyncio.CancelledError)
        diagnostics = recognition_failure_diagnostics(
            exception,
            provider=self._provider_ids[channel] or "stt",
            channel=channel,
            operation=stage,
            reason="cancelled" if cancelled else "provider_not_ready",
        )
        diagnostics = replace(diagnostics, generation=self._handles[channel].generation)
        emit_failure(
            logger,
            diagnostics,
            stage=stage,
            severity="info" if cancelled else "error",
            disposition="cancelled" if cancelled else "failed",
        )
        return diagnostics

    def _record_cleanup_failure(
        self,
        channel: ProviderRuntimeChannel,
        exception: BaseException,
        *,
        primary_failure: ErrorDiagnostics | None = None,
    ) -> None:
        native = stt_failure_report(
            exception,
            provider=self._provider_ids[channel] or "stt",
            channel=channel,
            operation="cleanup",
        ).diagnostics
        diagnostics = replace(
            native,
            generation=self._handles[channel].generation,
            cause_id=primary_failure.diagnostic_id if primary_failure is not None else None,
            fields={**native.fields, "cleanup_confirmed": False},
        )
        emit_failure(
            logger,
            diagnostics,
            severity="warning",
            disposition="degraded",
            stage="cleanup",
            exception=exception,
        )

    async def _on_gpu_diagnostic(
        self,
        diagnostic: GpuASRDiagnostic,
        *,
        generation: int,
    ) -> None:
        if generation != self._gpu_generation or self._closing or self._closed:
            return
        fields = diagnostic.fields
        if diagnostic.kind == "worker_lifecycle":
            phase = str(fields.get("phase") or "")
            if phase in {"validating", "loading", "warming"}:
                self._gpu_phase = phase
        elif diagnostic.kind == "cuda_preparation":
            self._gpu_phase = "installing"
        elif diagnostic.kind == "cuda_fallback":
            self._gpu_phase = "loading"
        elif diagnostic.kind == "discovery_pending":
            self._gpu_phase = "discovery_pending"
        elif diagnostic.kind == "activation_ready":
            self._gpu_phase = "ready"
            self._gpu_failure_code = None
        elif diagnostic.kind == "worker_stopped":
            self._gpu_phase = "inactive"
            self._gpu_failure_code = None
        elif diagnostic.kind in {"activation_failed", "worker_failed"}:
            self._gpu_phase = "failed"
            self._gpu_failure_code = _optional_string(fields.get("failure"))
        channel = _safe_channel(fields.get("channel"))
        await self._emit_diagnostic(
            ProviderRuntimeDiagnostic(
                event=diagnostic.kind,
                outcome=_optional_string(fields.get("result") or fields.get("outcome")),
                channel=channel,
                phase=_optional_string(fields.get("phase")) or self._gpu_phase,
                model_id=_optional_string(fields.get("model")),
                device_id=_optional_string(fields.get("device")),
                backend=_optional_string(fields.get("backend")),
                failure_code=_optional_string(fields.get("failure")),
                progress_percent=_optional_int(fields.get("progress_percent")),
                model_load_seconds=_optional_float(fields.get("model_load_seconds")),
                warmup_seconds=_optional_float(fields.get("warmup_seconds")),
                audio_seconds=_optional_float(fields.get("audio_seconds")),
                decode_seconds=_optional_float(fields.get("decode_seconds")),
                rtf=_optional_float(fields.get("rtf")),
                queue_wait_seconds=_optional_float(fields.get("queue_wait_seconds")),
                worker_exit_code=_optional_int(fields.get("exit_code")),
                failure_diagnostics=diagnostic.failure_diagnostics,
            )
        )
        await self._publish_state()

    def _create_gpu_runtime(self) -> ProviderGpuRuntimePort:
        self._gpu_generation += 1
        generation = self._gpu_generation

        async def diagnostic_sink(diagnostic: GpuASRDiagnostic) -> None:
            await self._on_gpu_diagnostic(diagnostic, generation=generation)

        return self._gpu_runtime_factory(diagnostic_sink)

    def _channel_snapshot(
        self,
        channel: ProviderRuntimeChannel,
    ) -> ProviderRuntimeChannelSnapshot:
        handle = self._handles[channel]
        lifecycle = handle.lifecycle_owner_snapshot()
        provider, _generation = handle.current_provider_generation()
        return ProviderRuntimeChannelSnapshot(
            channel=channel,
            provider_id=self._provider_ids[channel],
            model_id=self._model_ids[channel],
            phase="closed" if self._closed else self._channel_phases[channel],
            generation=handle.generation,
            pending_handoff=bool(lifecycle["pending_handoff"]),
            has_resources=handle.has_resources,
            provider_live=(provider is not None and bool(getattr(provider, "is_live", True))),
            speaker_diarization=self._speaker_diarization[channel],
        )

    def _failed_result(
        self,
        request: ProviderRuntimeBuildRequest,
        *,
        failure_code: str,
        failure_stage: str,
        previous_provider_id: str | None = None,
        failure_type: str | None = None,
        failure_diagnostics: ErrorDiagnostics | None = None,
    ) -> ProviderRuntimeMutationResult:
        if previous_provider_id is None:
            previous_provider_id = self._provider_ids[request.channel]
        return ProviderRuntimeMutationResult(
            status="failed",
            request=request,
            previous_provider_id=previous_provider_id,
            snapshot=self.snapshot,
            failure_type=failure_type,
            failure_code=failure_code,
            failure_stage=failure_stage,
            failure_diagnostics=failure_diagnostics,
        )

    async def _emit_provider_failure(
        self,
        *,
        event: str,
        request: ProviderRuntimeBuildRequest,
        exc: Exception,
        previous_provider_id: str | None,
        previous_model_id: str | None,
        previous_source_language: str | None,
    ) -> ErrorDiagnostics:
        diagnostics = replace(
            recognition_failure_diagnostics(
                exc,
                provider=request.provider_id,
                channel=request.channel,
                operation=event,
                reason="provider_not_ready",
            ),
            generation=self._handles[request.channel].generation,
            operation_id=request.operation_id,
            request_id=request.request_id,
        )
        emit_failure(logger, diagnostics, stage=event)
        await self._emit_diagnostic(
            ProviderRuntimeDiagnostic(
                event=event,
                outcome="failed",
                channel=request.channel,
                provider_id=request.provider_id,
                previous_provider_id=previous_provider_id,
                previous_model_id=previous_model_id,
                model_id=request.model_id,
                source_language=request.config.source_language,
                previous_source_language=previous_source_language,
                phase=self._channel_phases[request.channel],
                failure_code=_optional_string(getattr(exc, "code", None)),
                failure_type=type(exc).__name__,
                failure_diagnostics=diagnostics,
            )
        )
        return diagnostics

    async def _emit_diagnostic(self, diagnostic: ProviderRuntimeDiagnostic) -> None:
        self._diagnostics.append(diagnostic)
        if self._diagnostic_sink is None or self._closing or self._closed:
            return
        try:
            result = self._diagnostic_sink(diagnostic)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            diagnostics = replace(
                stt_failure_report(
                    exc,
                    provider=diagnostic.provider_id or "stt",
                    channel=diagnostic.channel,
                    operation="diagnostic_delivery",
                ).diagnostics,
                cause_id=(
                    diagnostic.failure_diagnostics.diagnostic_id
                    if diagnostic.failure_diagnostics is not None
                    else None
                ),
            )
            emit_failure(
                logger,
                diagnostics,
                severity="warning",
                disposition="degraded",
                stage="diagnostic_delivery",
            )
            self._diagnostics.append(
                ProviderRuntimeDiagnostic(
                    event="diagnostic_sink",
                    outcome="failed",
                    failure_type=type(exc).__name__,
                )
            )

    async def _publish_state(self) -> None:
        self._revision += 1
        if self._state_changed is None:
            return
        try:
            result = self._state_changed(self.snapshot)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            self._diagnostics.append(
                ProviderRuntimeDiagnostic(
                    event="state_changed_sink",
                    outcome="failed",
                    failure_type=type(exc).__name__,
                    failure_diagnostics=exception_diagnostics(
                        exc,
                        component="stt.provider_runtime",
                        operation="state_changed",
                        code="diagnostic_sink_failed",
                    ),
                )
            )

    def _on_handle_state_changed(self, _handle: ProviderRuntimeHandle) -> None:
        if self._state_changed is None or self._closing or self._closed:
            return
        self._revision += 1
        try:
            result = self._state_changed(self.snapshot)
        except Exception as exc:
            self._diagnostics.append(
                ProviderRuntimeDiagnostic(
                    event="state_changed_sink",
                    outcome="failed",
                    failure_type=type(exc).__name__,
                    failure_diagnostics=exception_diagnostics(
                        exc,
                        component="stt.provider_runtime",
                        operation="state_changed",
                        code="diagnostic_sink_failed",
                    ),
                )
            )
            return
        if not inspect.isawaitable(result):
            return
        try:
            task = start_lifecycle_task(
                self._scope,
                result,
                name=f"{self.owner_name}:state-changed",
            )
        except RuntimeError:
            if inspect.iscoroutine(result):
                result.close()
            return
        self._callback_tasks.add(task)
        task.add_done_callback(self._on_callback_task_done)

    def _on_callback_task_done(self, task: asyncio.Task[object]) -> None:
        self._callback_tasks.discard(task)
        if task.cancelled():
            return
        try:
            exception = task.exception()
        except asyncio.CancelledError:
            return
        if exception is not None:
            self._diagnostics.append(
                ProviderRuntimeDiagnostic(
                    event="state_changed_sink",
                    outcome="failed",
                    failure_type=type(exception).__name__,
                    failure_diagnostics=exception_diagnostics(
                        exception,
                        component="stt.provider_runtime",
                        operation="state_changed",
                        code="diagnostic_sink_failed",
                    ),
                )
            )

    @asynccontextmanager
    async def _operation(self, *, command: bool = False):
        task = asyncio.current_task()
        if task is not None:
            self._operation_tasks[task] = self._operation_tasks.get(task, 0) + 1
            if command:
                self._command_workers.add(task)
        try:
            self._require_open("continue provider runtime operation")
            yield
        finally:
            if task is not None:
                if command:
                    self._command_workers.discard(task)
                depth = self._operation_tasks.get(task, 0)
                if depth <= 1:
                    self._operation_tasks.pop(task, None)
                else:
                    self._operation_tasks[task] = depth - 1

    def _require_open(self, operation: str) -> None:
        if self._closing or self._closed:
            state = "closing" if self._closing else "closed"
            raise RuntimeError(f"{self.owner_name} is {state}; cannot {operation}")

    @staticmethod
    def _validate_channel(channel: ProviderRuntimeChannel) -> None:
        if channel not in _CHANNELS:
            raise ValueError("provider runtime channel must be self or peer")


async def _call_async_method(resource: object, method_name: str) -> None:
    method = getattr(resource, method_name, None)
    if not callable(method):
        return
    result = method()
    if inspect.isawaitable(result):
        await result


async def _call_async_method_with_argument(
    resource: object,
    method_name: str,
    argument: object,
) -> None:
    method = getattr(resource, method_name, None)
    if not callable(method):
        return
    result = method(argument)
    if inspect.isawaitable(result):
        await result


async def _close_provider_for_discard(provider: object) -> None:
    failures: list[Exception] = []
    for method_name in ("close", "close_backend"):
        try:
            await _call_async_method(provider, method_name)
        except Exception as exc:
            failures.append(exc)
    if failures:
        raise ExceptionGroup("discarded provider close failed", failures)


def _enum_value(value: object) -> str:
    enum_value = getattr(value, "value", value)
    return str(enum_value)


def _safe_channel(value: object) -> ProviderRuntimeChannel | None:
    return value if value in _CHANNELS else None


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _gpu_discovery_failure_code(exc: BaseException) -> str:
    return _optional_string(getattr(exc, "code", None)) or type(exc).__name__


def _speaker_diarization(request: ProviderRuntimeBuildRequest) -> bool:
    return request.config.provider_options.get("enable_speaker_diarization") is True


def _prebuilt_provider_id(provider: object | None) -> str | None:
    if provider is None:
        return None
    provider_name = getattr(provider, "stt_provider_name", None)
    provider_id = getattr(provider_name, "value", provider_name)
    return provider_id if isinstance(provider_id, str) else "prebuilt"


def _prebuilt_model_id(provider: object | None) -> str | None:
    model_id = getattr(getattr(provider, "backend", None), "model_id", None)
    return model_id if isinstance(model_id, str) else None


def _close_failure_from_task_result(result: object) -> Exception | None:
    if isinstance(result, Exception):
        return result
    if isinstance(result, BaseExceptionGroup):
        _cancelled, failure = result.split(asyncio.CancelledError)
        if isinstance(failure, Exception):
            return failure
    return None


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


__all__ = [
    "LocalASRProviderRuntimeOwner",
    "ProviderGpuRuntimeFactory",
    "ProviderRuntimeDiagnosticSink",
    "ProviderRuntimeStateChanged",
]
