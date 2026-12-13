from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace

import pytest

from puripuly_heart.app.services.gpu_runtime_interaction import (
    GpuRuntimeInteractionOwner,
    GpuRuntimeInteractionState,
)
from puripuly_heart.app.services.local_asr.local_asr_diagnostics import LocalASRDiagnosticsOwner
from puripuly_heart.app.services.model_assets import ModelAssetsApplication, ModelAssetsError
from puripuly_heart.core.asr_worker import ASRWorkerDevice
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    LocalASRProviderRuntimeSnapshot,
    ProviderRuntimeChannelSnapshot,
    ProviderRuntimeDiagnostic,
    ProviderRuntimeGpuSnapshot,
)
from puripuly_heart.core.local_asr.local_asr_provisioning import (
    LocalASRInstallRequest,
    LocalASRInstallResult,
    LocalASRModelProvisioningState,
    LocalASRProvisioningActivity,
    LocalASRProvisioningSnapshot,
)
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
)
from puripuly_heart.core.local_asr.local_stt_runtime_installer import LocalSTTRuntimeInstallError
from tests.core.runtime.test_local_asr_provisioning import (
    MutableProvisioningBackend,
    _all_states,
    _state,
)
from tests.core.runtime.test_local_asr_provisioning import _owner as provisioning_owner


def _gpu_snapshot(
    *, phase: str, failure_code: str | None = None
) -> LocalASRProviderRuntimeSnapshot:
    channels = tuple(
        ProviderRuntimeChannelSnapshot(
            channel=channel,
            provider_id=None,
            model_id=None,
            phase="inactive",
            generation=0,
            pending_handoff=False,
            has_resources=False,
        )
        for channel in ("self", "peer")
    )
    device = ASRWorkerDevice(
        device_id="vulkan-index-0",
        registry_index=0,
        name="GPU 0",
        description="GPU 0",
        device_type="discrete",
        memory_total_bytes=8_000_000_000,
        memory_free_bytes=4_000_000_000,
    )
    return LocalASRProviderRuntimeSnapshot(
        channels=channels,
        gpu=ProviderRuntimeGpuSnapshot(
            phase=phase,
            devices=(device,),
            active_channels=frozenset(),
            pending_count=0,
            worker_pid=None,
            configured_device_id=None,
            model_resident=False,
            retry_required=False,
            failure_code=failure_code,
        ),
    )


class PhaseRuntime:
    def __init__(self, phase: str, *, failure_code: str | None = None) -> None:
        self.phase = phase
        self.failure_code = failure_code

    async def inspect_gpu_readiness(
        self,
        *,
        model_id="",
        explicit_intent: bool,
        device_id: str,
    ) -> LocalASRProviderRuntimeSnapshot:
        assert explicit_intent is True
        assert device_id == "auto"
        return _gpu_snapshot(phase=self.phase, failure_code=self.failure_code)


class RecordingProvisioning:
    def __init__(self) -> None:
        self.requests: list[LocalASRInstallRequest] = []
        self._snapshot = LocalASRProvisioningSnapshot(
            models=(),
            required_cpu_model_ids=(),
            gpu_model_id=LOCAL_QWEN_GPU_MODEL_ID,
            activities=(),
        )

    @property
    def snapshot(self) -> LocalASRProvisioningSnapshot:
        return self._snapshot

    def start_install(
        self,
        request: LocalASRInstallRequest,
        *,
        result_handler=None,
    ) -> asyncio.Task[LocalASRInstallResult]:
        self.requests.append(request)

        async def finish() -> LocalASRInstallResult:
            result = LocalASRInstallResult(
                request=request,
                installed_model_ids=(LOCAL_QWEN_GPU_MODEL_ID,),
                failed_model_ids=(),
                cancelled=False,
                snapshot=self._snapshot,
            )
            if result_handler is not None:
                outcome = result_handler(result)
                if inspect.isawaitable(outcome):
                    await outcome
            return result

        return asyncio.create_task(finish())


def _owner(
    runtime: PhaseRuntime,
    provisioning: RecordingProvisioning | None = None,
) -> tuple[GpuRuntimeInteractionOwner, list[object]]:
    presentations: list[object] = []

    async def retry_activation() -> None:
        return None

    owner = GpuRuntimeInteractionOwner(
        runtime_provider=lambda: runtime,
        provisioning_provider=(
            (lambda: provisioning)
            if provisioning is not None
            else (lambda: pytest.fail("provisioning should not be queried directly"))
        ),
        state_provider=lambda: GpuRuntimeInteractionState(
            settings_available=True,
            selected_model_ids=(LOCAL_QWEN_GPU_MODEL_ID,),
            locale="ko",
            device_id="auto",
        ),
        presentation_sink=presentations.append,
        diagnostic_log_sink=lambda _message: None,
        retry_activation=retry_activation,
    )
    return owner, presentations


def test_cuda_progress_clears_when_vulkan_recovers_without_manual_restart():
    owner, presentations = _owner(PhaseRuntime("available"))
    logs = []
    diagnostics = LocalASRDiagnosticsOwner(
        basic_log_sink=lambda message, level: logs.append(message),
        diagnostic_log_sink=logs.append,
        gpu_effect_sink=owner.apply_diagnostics_effect,
        gpu_discovery_origin_provider=lambda: "settings",
    )
    diagnostics.provider_runtime_diagnostic(
        ProviderRuntimeDiagnostic(event="cuda_preparation", progress_percent=31)
    )
    assert presentations[-1].notice.progress_percent == 31
    assert presentations[-1].notice.status == "cuda_preparation"
    diagnostics.provider_runtime_diagnostic(ProviderRuntimeDiagnostic(event="worker_stopped"))
    assert presentations[-1].notice is None
    assert owner.snapshot.ui_state == "inactive"
    diagnostics.provider_runtime_diagnostic(
        ProviderRuntimeDiagnostic(event="cuda_preparation", progress_percent=55)
    )
    diagnostics.provider_runtime_diagnostic(
        ProviderRuntimeDiagnostic(event="cuda_fallback", failure_code="preparation_failed")
    )
    diagnostics.provider_runtime_diagnostic(
        ProviderRuntimeDiagnostic(event="activation_ready", backend="Vulkan1", device_id="gpu-1")
    )
    assert owner.snapshot.ui_state == "ready"
    assert presentations[-1].notice is None
    assert any("Vulkan" in message and "preparation failed" in message for message in logs)
    assert any("backend=Vulkan1 device=gpu-1" in message for message in logs)


@pytest.mark.asyncio
async def test_validate_activation_keeps_active_download_in_installing_state() -> None:
    provisioning = RecordingProvisioning()
    provisioning._snapshot = replace(
        provisioning.snapshot,
        activities=(
            LocalASRProvisioningActivity(
                backend="gpu",
                model_id=LOCAL_QWEN_GPU_MODEL_ID,
                origin="model_assets",
                progress_percent=41,
                generation=1,
            ),
        ),
    )
    owner, presentations = _owner(
        PhaseRuntime("installing", failure_code="downloading"), provisioning
    )

    assert await owner.validate_activation("self", model_id=LOCAL_QWEN_GPU_MODEL_ID) == "installing"
    assert owner.snapshot.ui_state == "installing"
    assert presentations[-1].state == "installing"
    assert presentations[-1].notice is not None
    assert presentations[-1].notice.status == "installing"
    assert presentations[-1].publish_notice is True


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["not_installed", "invalid"])
async def test_validate_activation_starts_install_when_model_is_missing(
    phase: str,
) -> None:
    provisioning = RecordingProvisioning()
    owner, presentations = _owner(PhaseRuntime(phase), provisioning)

    assert await owner.validate_activation("self", model_id=LOCAL_QWEN_GPU_MODEL_ID) == "installing"
    assert owner.snapshot.ui_state == "installing"
    assert presentations[-1].state == "installing"
    await asyncio.sleep(0)
    assert provisioning.requests == [
        LocalASRInstallRequest(
            backend="gpu",
            model_ids=(LOCAL_QWEN_GPU_MODEL_ID,),
            locale="ko",
            origin="activation",
            explicit_gpu_intent=True,
        )
    ]
    await asyncio.sleep(0)


@pytest.mark.parametrize(
    ("integrity", "operation", "expected_state", "expected_notice"),
    [
        ("ready", "idle", "installed", None),
        ("missing", "download_failed", "install_failed", "install_failed"),
        ("missing", "cancelled", "not_installed", None),
        ("ready", "cancelled", "installed", None),
        ("invalid", "cancelled", "invalid", None),
    ],
)
@pytest.mark.asyncio
async def test_model_manager_gpu_download_settles_dashboard_notice(
    integrity: str,
    operation: str,
    expected_state: str,
    expected_notice: str | None,
) -> None:
    provisioning = RecordingProvisioning()
    owner, presentations = _owner(PhaseRuntime("inactive"), provisioning)
    model = LocalASRModelProvisioningState(
        model_id=COHERE_GPU_MODEL_ID,
        backend="gpu",
        integrity="missing",
        operation="downloading",
    )
    selected = replace(model, model_id=LOCAL_QWEN_GPU_MODEL_ID, integrity="ready", operation="idle")
    snapshot = LocalASRProvisioningSnapshot(
        models=(selected, model),
        required_cpu_model_ids=(),
        gpu_model_id=LOCAL_QWEN_GPU_MODEL_ID,
    )
    for percent in (0, 37, 100):
        owner.observe_provisioning(
            replace(
                snapshot,
                activities=(
                    LocalASRProvisioningActivity(
                        backend="gpu",
                        model_id=COHERE_GPU_MODEL_ID,
                        origin="model_assets",
                        progress_percent=percent,
                        generation=1,
                        failed_model_ids=(
                            (COHERE_GPU_MODEL_ID,)
                            if operation == "download_failed" and percent == 100
                            else ()
                        ),
                    ),
                ),
            )
        )
        assert presentations[-1].notice.progress_percent == percent

    provisioning._snapshot = replace(
        snapshot, models=(selected, replace(model, integrity=integrity, operation=operation))
    )
    owner.observe_provisioning(provisioning.snapshot)

    assert presentations[-1].state == expected_state
    notice = presentations[-1].notice
    assert (notice.status if notice is not None else None) == expected_notice
    assert presentations[-1].publish_notice is (expected_notice is not None)
    assert owner.snapshot.ui_state == expected_state
    assert owner.idle_ui_state() == "installed"
    if expected_notice == "install_failed":
        await owner.handle_notice_action("repair")
        assert provisioning.requests[-1].model_ids == (COHERE_GPU_MODEL_ID,)


@pytest.mark.asyncio
async def test_worker_failure_still_offers_and_routes_restart():
    owner, presentations = _owner(PhaseRuntime("failed", failure_code="worker_crashed"))
    recovered = asyncio.Event()

    async def retry():
        recovered.set()

    owner.retry_activation = retry
    reason = await owner.validate_activation("self", model_id=LOCAL_QWEN_GPU_MODEL_ID)
    assert reason == "activation_failed"
    notice = presentations[-1].notice
    assert notice.status == reason and notice.action == "restart"
    await owner.handle_notice_action(notice.action)
    assert recovered.is_set()


@pytest.mark.asyncio
async def test_unselected_asset_command_failure_reaches_asset_entry_and_gpu_status(tmp_path):
    states = _all_states()
    states[COHERE_GPU_MODEL_ID] = _state("missing", COHERE_GPU_MODEL_ID)
    store = MutableProvisioningBackend(
        states, failure=LocalSTTRuntimeInstallError("unreachable", failure_code="connection_failed")
    )
    installs = provisioning_owner(
        store, model_root=tmp_path, state_changed=lambda state: gpu.observe_provisioning(state)
    )
    gpu, presented = _owner(PhaseRuntime("inactive"), installs)
    assets = ModelAssetsApplication(
        provisioning=lambda: installs, gemma=lambda: None, locale=lambda: "en", model_root=tmp_path
    )
    try:
        await installs.inspect_gpu(
            explicit_intent=True, model_ids=(LOCAL_QWEN_GPU_MODEL_ID, COHERE_GPU_MODEL_ID)
        )
        assert gpu.idle_ui_state() == "installed"
        with pytest.raises(ModelAssetsError) as failed:
            await assets.download(COHERE_GPU_MODEL_ID)
        assert (
            failed.value.failure_code
            == assets.entry(COHERE_GPU_MODEL_ID).failure_code
            == "connection_failed"
        )
        assert store.install_calls == [COHERE_GPU_MODEL_ID]
        assert gpu.snapshot.ui_state == presented[-1].notice.status == "install_failed"
        assert gpu.idle_ui_state() == "installed"
    finally:
        await installs.close()
