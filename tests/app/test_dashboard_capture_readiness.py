from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.wiring import wiring_local_asr_provider_runtime
from puripuly_heart.composition import application_runtime
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, SecretsIntent
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
)
from puripuly_heart.core.local_asr.local_stt_runtime_installer import LocalSTTRuntimeInstallError
from puripuly_heart.domain.events import STTSessionState, UIEvent, UIEventType
from puripuly_heart.ui.i18n import get_locale, set_locale, t
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.views.dashboard import DashboardView
from tests.core.runtime.test_gpu_asr import FakeASRWorkerClient, FakeASRWorkerFactory
from tests.core.runtime.test_local_asr_provisioning import MutableProvisioningBackend, _all_states
from tests.core.runtime.test_local_asr_provisioning import _owner as provisioning_owner
from tests.core.runtime.test_self_capture_session import RecordingAdmission, build_owner


@pytest.fixture
def gpu_download_store():
    class ModelStore(MutableProvisioningBackend):
        fail_model_id = None
        blocked_model_id = None

        def inspect_gpu(self, *, manifest, **kwargs):
            self.gpu_inspections.append(manifest.model_id)
            return super().inspect_gpu(manifest=manifest, **kwargs)

        async def install(self, **kwargs):
            if kwargs["model_id"] == self.fail_model_id:
                raise LocalSTTRuntimeInstallError("controlled member failure")
            if kwargs["model_id"] == self.blocked_model_id:
                self.member_started.set()
                await self.member_release.wait()
            return await super().install(**kwargs)

    store = ModelStore(_all_states("missing"), release_install=asyncio.Event())
    store.gpu_inspections = []
    store.delivered = asyncio.Event()
    store.member_started = asyncio.Event()
    store.member_release = asyncio.Event()
    return store


@pytest.fixture
async def capture_dashboard(tmp_path, monkeypatch, request, gpu_download_store):
    gpu = getattr(request, "param", None) == "gpu"
    if gpu:

        def create_provisioning(*, gpu_install_result, **kwargs):
            async def delivered(result):
                await gpu_install_result(result)
                gpu_download_store.delivered.set()

            return provisioning_owner(
                gpu_download_store, model_root=tmp_path, gpu_install_result=delivered, **kwargs
            )

        monkeypatch.setattr(
            application_runtime, "create_local_asr_provisioning_owner", create_provisioning
        )
        monkeypatch.setattr(
            "puripuly_heart.app.services.model_assets.inspect_local_stt_install_state",
            lambda path, manifest: gpu_download_store.states[manifest.model_id],
        )
        monkeypatch.setattr(
            wiring_local_asr_provider_runtime,
            "DefaultASRWorkerProcessFactory",
            lambda: FakeASRWorkerFactory([FakeASRWorkerClient(), FakeASRWorkerClient()]),
        )
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-readiness-passphrase")
    for name in ("LOCALAPPDATA", "APPDATA", "HF_HOME"):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.setenv(name, str(directory))
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    locale = get_locale()
    set_locale("en")
    base = AppSettingsVNext()
    settings = replace(
        base,
        intent=replace(
            base.intent,
            stt=replace(base.intent.stt, provider="local_cohere_gpu" if gpu else "deepgram"),
            peer_stt=replace(base.intent.peer_stt, provider="deepgram"),
            secrets=SecretsIntent(backend="encrypted_file", encrypted_file_path="secrets.json"),
            osc=replace(base.intent.osc, connection_mode="off"),
            telemetry=replace(base.intent.telemetry, enabled=False),
        ),
    )
    dashboard = DashboardView()
    presentation = FletUiPresentationAdapter(SimpleNamespace(view_dashboard=dashboard))
    synthetic, _, provider, sources, _, _ = build_owner()
    compose_self = application_runtime.CaptureOwnerFactory.compose_self

    def compose_synthetic_capture(factory, *args, **kwargs):
        owner = compose_self(factory, *args, **kwargs)
        for field in (
            "_admission",
            "_provider",
            "_provider_request_factory",
            "_source_factory",
            "_vad_factory",
            "_run_audio_loop",
            "_vad_sink",
        ):
            if field != "_admission" or not gpu:
                setattr(owner, field, getattr(synthetic, field))
        return owner

    monkeypatch.setattr(
        application_runtime.CaptureOwnerFactory, "compose_self", compose_synthetic_capture
    )
    access = []
    app = application_runtime.compose_application_runtime(
        presentation=presentation,
        config_path=tmp_path / "settings.json",
        local_asr_evidence_sink=access.append,
    )
    try:
        await access[0].initialize(settings)
        owner = app.control().pipeline.self_capture
        bridge = presentation.create_ui_event_bridge(
            event_queue=asyncio.Queue(), runtime_logging=None
        )
        yield app, owner, dashboard, provider, bridge
    finally:
        await app.stop()
        set_locale(locale)
    assert all(source.close_calls == 1 for source in sources)


@pytest.mark.asyncio
async def test_ready_without_recognition_and_stopped_despite_late_session_events(
    capture_dashboard,
):
    app, owner, dashboard, _, bridge = capture_dashboard
    assert dashboard.display_card._display_text.value == t("display.disconnected")

    await app.set_stt_enabled(True)

    assert owner.snapshot.effective_active
    assert app.state().stt_state is None
    assert dashboard.display_card._display_text.value == t("display.connected")
    for channel in ("self", "peer"):
        await bridge._handle_event(
            UIEvent(
                type=UIEventType.SESSION_STATE_CHANGED,
                payload=STTSessionState.DISCONNECTED,
                channel=channel,
            )
        )
    assert dashboard.display_card._display_text.value == t("display.connected")

    await app.set_stt_enabled(False)
    await bridge._handle_event(
        UIEvent(
            type=UIEventType.SESSION_STATE_CHANGED,
            payload=STTSessionState.STREAMING,
            channel="self",
        )
    )

    assert not owner.snapshot.effective_active
    assert dashboard.display_card._display_text.value == t("display.disconnected")


@pytest.mark.asyncio
async def test_pending_start_can_stop_without_publishing_ready(capture_dashboard):
    app, owner, dashboard, _, _ = capture_dashboard
    admission_gate = asyncio.Event()
    owner._admission = RecordingAdmission(gate=admission_gate)
    start = asyncio.create_task(app.set_stt_enabled(True))
    try:
        async with asyncio.timeout(1):
            while not owner._admission.calls:
                await asyncio.sleep(0)
        assert not owner.snapshot.effective_active
        assert dashboard.display_card._display_text.value == t("display.connecting")

        await app.set_stt_enabled(False)
        await asyncio.gather(start, return_exceptions=True)

        assert not owner.snapshot.desired_active
        assert dashboard.display_card._display_text.value == t("display.disconnected")
    finally:
        admission_gate.set()
        await asyncio.gather(start, return_exceptions=True)


@pytest.mark.asyncio
async def test_start_failure_is_not_ready_and_recovery_preserves_specific_error(
    capture_dashboard,
):
    app, owner, dashboard, provider, _ = capture_dashboard
    provider.start_failure = RuntimeError("synthetic provider startup failure")

    await app.set_stt_enabled(True)

    assert not owner.snapshot.effective_active
    assert dashboard.display_card._display_text.value == t("display.failed")

    provider.start_failure = None
    admission_gate = asyncio.Event()
    owner._admission = RecordingAdmission(gate=admission_gate)
    recovery = asyncio.create_task(app.set_stt_enabled(True))
    try:
        async with asyncio.timeout(1):
            while not owner._admission.calls:
                await asyncio.sleep(0)
        assert dashboard.display_card._display_text.value == t("display.connecting")
        dashboard.set_display_text("Synthetic microphone error", is_error=True)
        admission_gate.set()
        await recovery
        assert owner.snapshot.effective_active
        assert dashboard.display_card._display_text.value == "Synthetic microphone error"
        dashboard._restore_status_display()
        assert dashboard.display_card._display_text.value == t("display.connected")
    finally:
        admission_gate.set()
        await asyncio.gather(recovery, return_exceptions=True)


@pytest.mark.asyncio
async def test_capture_restart_retains_translation_and_active_notice(capture_dashboard):
    app, owner, dashboard, _, _ = capture_dashboard
    await app.set_stt_enabled(True)
    dashboard.set_display_text("Synthetic source")
    dashboard.set_display_translation_text("Synthetic translation")
    dashboard.set_managed_auth_pending(True)
    notice = dashboard.display_card._display_text.value

    await app.set_stt_enabled(False)
    await app.set_stt_enabled(True)

    assert owner.snapshot.effective_active
    assert dashboard.display_card._display_text.value == notice
    dashboard.set_managed_auth_pending(False)
    assert dashboard.display_card._display_text.value == "Synthetic translation"
    dashboard._restore_status_display()
    assert dashboard.display_card._display_text.value == t("display.connected")


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_dashboard", ["gpu"], indirect=True)
@pytest.mark.parametrize("stay_on", [True, False])
async def test_gpu_install_completion_settles_talk_button(
    capture_dashboard, gpu_download_store, stay_on
):
    app, capture, dashboard, _, _ = capture_dashboard
    task = None

    def toggle(enabled):
        nonlocal task
        task = asyncio.create_task(app.set_stt_enabled(enabled))

    dashboard.on_toggle_stt = toggle
    dashboard._toggle_stt()
    await asyncio.wait_for(task, 1)
    await asyncio.wait_for(gpu_download_store.install_started.wait(), 1)
    assert capture.snapshot.state.value == "admission_pending"
    assert dashboard.stt_button._progress_control.visible
    if not stay_on:
        dashboard._toggle_stt()
        await asyncio.wait_for(task, 1)
    gpu_download_store.release_install.set()
    await asyncio.wait_for(gpu_download_store.delivered.wait(), 2)
    assert capture.snapshot.effective_active is stay_on
    assert dashboard.is_stt_on is stay_on
    assert dashboard.stt_button._is_on is stay_on
    assert not dashboard.stt_button._progress_control.visible


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_dashboard", ["gpu"], indirect=True)
@pytest.mark.parametrize(
    "partial_failure,change_locale", [(True, False), (True, True), (False, False)]
)
async def test_stock_gpu_batch_projects_result_without_mislabeling_success(
    capture_dashboard, gpu_download_store, partial_failure, change_locale
):
    app, _, dashboard, _, _ = capture_dashboard
    control = app.control()
    control.bind_instance("gpu-install-batch")
    first, second = LOCAL_QWEN_GPU_MODEL_ID, COHERE_GPU_MODEL_ID
    if partial_failure:
        gpu_download_store.fail_model_id = first
    gpu_download_store.blocked_model_id = second
    gpu_download_store.release_install.set()
    command = await control.submit(
        "models.install", {"backend": "gpu", "model_ids": [first, second]}, request_id="gpu-batch"
    )
    try:
        await asyncio.wait_for(gpu_download_store.member_started.wait(), 2)
        active_status = await control.query("models.status", {})
        (activity,) = active_status["state"]["activities"]
        assert activity["backend"] == "gpu" and activity["model_id"] == second
        assert activity["failed_model_ids"] == ([first] if partial_failure else [])
        if change_locale:
            failed_member = control.provisioning().snapshot.state_for(first)
            assert (
                failed_member.operation == "download_failed" and failed_member.failure_diagnostics
            )
            gpu_download_store.gpu_inspections.clear()
            current = await control.query("settings.current", {})
            change = await control.submit(
                "settings.apply",
                {"changes": {"locale": "ja"}},
                request_id="mid-batch-locale",
                expected_revision=current["revision"],
            )
            committed = await control.wait(change["operation_id"], timeout=3)
            assert committed["terminal"] and committed["status"] == "applied", committed
            assert committed["transaction"]["status"] == "settings_commit_success_runtime_applied"
            assert not (await control.wait(command["operation_id"], timeout=0))["terminal"]
            assert set(gpu_download_store.gpu_inspections) == {first, second}
            after_inspection = control.provisioning().snapshot
            assert after_inspection.activity_for("gpu").model_id == second
            assert (
                after_inspection.state_for(first).failure_diagnostics
                == failed_member.failure_diagnostics
            )
    finally:
        gpu_download_store.member_release.set()
    result = await control.wait(command["operation_id"], timeout=2)
    assert result["terminal"] and result["status"] == ("degraded" if partial_failure else "applied")
    assert result["failed_model_ids"] == ([first] if partial_failure else [])
    assert result["installed_model_ids"] == ([second] if partial_failure else [first, second])
    status = await control.query("models.status", {})
    assets = {item["model_id"]: item["status"] for item in status["assets"]}
    assert assets[first] == ("missing" if partial_failure else "installed")
    assert assets[second] == "installed"
    models = {item["model_id"]: item for item in status["state"]["models"]}
    assert models[first]["operation"] == ("download_failed" if partial_failure else "idle")
    assert models[second]["integrity"] == "ready"
    assert (await control.query("gpu.status", {}))["state"]["ui_state"] == (
        "install_failed" if partial_failure else "installed"
    )
    assert (dashboard._gpu_notice.status if dashboard._gpu_notice else None) == (
        "install_failed" if partial_failure else None
    )
