from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.adapters.local_asr_application import (
    LocalASRApplicationSettings,
    LocalASRApplicationStateAdapter,
)
from puripuly_heart.app.adapters.peer_capture.peer_capture_admission import (
    PeerCaptureAdmissionAdapter,
)
from puripuly_heart.app.adapters.peer_capture.peer_capture_provider import (
    PeerCaptureProviderAdapter,
)
from puripuly_heart.app.adapters.self_capture.self_capture_admission import (
    SelfCaptureAdmissionAdapter,
)
from puripuly_heart.app.ports.self_capture_admission import SelfCaptureAdmissionState
from puripuly_heart.app.services.application_control import ApplicationControlOwner
from puripuly_heart.app.services.application_control_events import ControlEvents
from puripuly_heart.app.services.local_asr.local_asr_readiness import (
    LocalASRReadinessOwner,
)
from puripuly_heart.app.services.settings.settings_transaction_result import (
    SettingsTransactionResultOwner,
)
from puripuly_heart.app.wiring.wiring_local_asr_application import LocalASRApplicationRuntime
from puripuly_heart.app.wiring.wiring_stt_factory import build_peer_stt_provider_request
from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.config.settings_vnext.schema import (
    CaptureTargetIntent,
    ProcessCaptureTargetIntent,
)
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.local_asr.local_stt_assets import COHERE_GPU_MODEL_ID
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.peer_capture import (
    PeerCaptureSessionState,
    PeerCaptureTargetResolution,
    PeerCaptureTargetStatus,
)
from puripuly_heart.core.runtime.peer_channel import PeerCaptureSessionOwner
from tests.app.test_gpu_runtime_interaction import _owner as gpu_interaction
from tests.app.test_peer_application import Harness
from tests.app.test_stt_provider_apply_vertical import (
    _ChannelReset,
    _noop,
    _peer_settings,
    _PeerTargetResolver,
)
from tests.app.test_wiring_local_asr_provider_runtime import (
    _first_self_terminal,
    _ledger_speech_events,
    _production_gpu_owner,
    _self_gpu_capture,
)
from tests.core.runtime.test_gpu_asr import DEVICE, FakeASRWorkerClient
from tests.core.runtime.test_local_asr_provisioning import (
    MutableProvisioningBackend,
    _all_states,
    _state,
)
from tests.core.runtime.test_local_asr_provisioning import _owner as provisioning_owner
from tests.core.runtime.test_peer_capture_session import FakeTargetResolver
from tests.core.runtime.test_self_capture_session import LoopHarness, RecordingSource


class _CommandSettings:
    def __init__(self, harness):
        self._harness = harness

    @property
    def canonical(self):
        return self._harness.settings.canonical

    committed_settings = canonical

    def observe_commits(self, callback):
        pass


def _peer_command_owners(
    peer_provider,
    language,
    installs,
    runtime,
    interaction,
    self_capture,
    resolver,
    *,
    process=False,
):
    harness = Harness()
    harness.settings.provider.peer_stt = STTProviderName(peer_provider)
    harness.settings.ui.peer_translation_eula_accepted = True
    canonical = _peer_settings(peer_provider)
    harness.settings.canonical = replace(
        canonical,
        intent=replace(
            canonical.intent,
            languages=replace(
                canonical.intent.languages,
                peer_source_language=language,
                peer_expected_languages=(language,),
            ),
        ),
    )
    if process:
        value = harness.settings.canonical
        harness.settings.canonical = replace(
            value,
            intent=replace(
                value.intent,
                desktop_audio=replace(
                    value.intent.desktop_audio,
                    capture_target=CaptureTargetIntent(
                        kind="process",
                        process=ProcessCaptureTargetIntent(
                            kind="generic_executable",
                            executable_identity=r"c:\synthetic\target.exe",
                        ),
                    ),
                ),
            ),
        )
    peer_app = harness.owner()

    def local_settings():
        return LocalASRApplicationSettings(
            locale="en",
            self_provider="local_cohere_gpu",
            peer_provider=harness.settings.provider.peer_stt.value,
            self_source_language="en",
            peer_source_language=language,
            self_gpu_provider=True,
            peer_gpu_provider=harness.settings.provider.peer_stt.value
            in LOCAL_GPU_MODEL_BY_PROVIDER,
            peer_requested=peer_app.local_stt_requested(),
            peer_activation_requested=peer_app.activation_requested(
                intent_enabled=harness.settings.ui.peer_translation_enabled,
                eula_accepted=harness.settings.ui.peer_translation_eula_accepted,
            ),
        )

    state = LocalASRApplicationStateAdapter(
        local_settings,
        lambda: True,
        lambda: self_capture,
        lambda: peer_app,
        lambda: installs.snapshot,
    )
    peer_pending = asyncio.Event()
    effects = []
    readiness = LocalASRReadinessOwner(
        state_provider=state.readiness,
        provisioning_provider=lambda: installs,
        cpu_repair_owner=None,
        effect_sink=effects.append,
        self_provider_available=lambda: True,
        self_channel_provider=lambda: runtime.snapshot.channel_for("self"),
        rebuild_self_provider=_noop,
        probe_self_provider=_noop,
        validate_gpu_activation=lambda current: interaction.validate_activation(
            "peer",
            model_id=LOCAL_GPU_MODEL_BY_PROVIDER[harness.settings.provider.peer_stt.value],
            is_current=current,
        ),
        load_log_sink=lambda **kwargs: None,
    )
    local_app = LocalASRApplicationRuntime(None, None, readiness, lambda: installs)
    peer_app.ensure_local_ready = lambda generation: local_app.ensure_peer_ready(
        activation_generation=generation
    )
    peer_app.clear_gpu_pending = lambda: interaction.clear_pending("peer")
    events = ControlEvents()

    def state_changed(state):
        peer_app.on_runtime_state_changed(state)
        events.publish({"topic": "capture", "channel": "peer"})
        if state.state is PeerCaptureSessionState.ADMISSION_PENDING:
            peer_pending.set()

    peer_loop = LoopHarness()
    peer_capture = PeerCaptureSessionOwner(
        admission=PeerCaptureAdmissionAdapter(lambda: True, readiness.admit_peer),
        target_resolver=resolver,
        provider=PeerCaptureProviderAdapter(runtime, _ChannelReset()),
        clock=FakeClock(),
        provider_request_factory=lambda config, warmup: build_peer_stt_provider_request(
            config, gpu_device_id=DEVICE.device_id, warmup=warmup
        ),
        source_factory=lambda config, target: RecordingSource(),
        vad_factory=lambda config: object(),
        run_audio_loop=peer_loop.run,
        vad_sink=SimpleNamespace(
            handle_owned_vad_event=lambda event: runtime.handle_owned_vad_event("peer", event)
        ),
        state_changed=state_changed,
    )
    peer_app.bind_runtime(peer_capture)
    control = ApplicationControlOwner(
        application=SimpleNamespace(
            state=lambda: harness.settings.ui,
            compatibility_settings=lambda: harness.settings.canonical,
            retry_peer_process_capture=peer_app.retry_process_capture,
            set_peer_translation_enabled=peer_app.set_enabled,
        ),
        settings=_CommandSettings(harness),
        pipeline=SimpleNamespace(
            self_capture=self_capture,
            local_asr_runtime=runtime,
            current=SimpleNamespace(peer_capture=peer_capture),
        ),
        results=SettingsTransactionResultOwner(),
        events=events,
        provisioning=lambda: installs,
        gpu=lambda: interaction,
        peer=lambda: peer_app,
        calibration=lambda: None,
        gemma=lambda: None,
        sync_ui=lambda: None,
        locale_choices=("en",),
        localize=lambda key: key,
        gemma_selection=lambda _: None,
    )
    control.bind_instance("peer-admission")
    return harness, peer_app, peer_capture, peer_loop, peer_pending, effects, control


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["resident_conflict", "install_busy", "join_install", "unsupported_cpu"]
)
async def test_peer_capture_command_settles_against_an_incumbent_self(tmp_path, scenario):
    missing = scenario in {"install_busy", "join_install"}
    peer_provider = {"join_install": "local_cohere_gpu", "unsupported_cpu": "local_cpu_auto"}.get(
        scenario, "local_qwen_gpu"
    )
    gate = asyncio.Event()
    delivered = asyncio.Event()
    store = MutableProvisioningBackend(
        _all_states("missing" if missing else "ready"), release_install=gate
    )

    async def resume(channel, _model_id):
        if channel == "self":
            await self_capture.apply_intent(self_config, enabled=True)
        else:
            await peer_app.refresh_dependencies()

    async def install_result(result):
        await interaction.resume_installed(result, resume)
        delivered.set()

    installs = provisioning_owner(
        store,
        model_root=tmp_path,
        gpu_install_result=install_result,
        state_changed=lambda state: interaction.observe_provisioning(state),
    )
    client = FakeASRWorkerClient()
    runtime, workers, self_events, _ = _production_gpu_owner(
        tmp_path, client, provisioning=installs
    )
    interaction, _ = gpu_interaction(runtime, installs)
    gpu_settings = replace(interaction.state_provider(), device_id=DEVICE.device_id)
    interaction.state_provider = lambda: gpu_settings
    self_admission = SelfCaptureAdmissionAdapter(
        state_provider=lambda _: SelfCaptureAdmissionState(True, True, True, "ready", 1),
        validate_gpu_activation=lambda: interaction.validate_activation(
            "self", model_id=COHERE_GPU_MODEL_ID
        ),
        effect_sink=lambda effect: pytest.fail(str(effect)),
    )
    self_capture, self_config, self_loop = _self_gpu_capture(
        runtime, "local_cohere_gpu", lambda _: RecordingSource(), admission=self_admission
    )
    harness, peer_app, peer_capture, peer_loop, peer_pending, effects, control = (
        _peer_command_owners(
            peer_provider,
            "fi" if scenario == "unsupported_cpu" else "ko",
            installs,
            runtime,
            interaction,
            self_capture,
            _PeerTargetResolver(),
        )
    )
    try:
        await runtime.start()
        initial = await self_capture.apply_intent(self_config, enabled=True)
        if missing:
            await asyncio.wait_for(store.install_started.wait(), 1)
            assert initial.state.value == "admission_pending"
        else:
            assert initial.effective_active
            assert (await _first_self_terminal(self_loop, self_events)).text == "self-1"
        command = await control.submit(
            "capture.set", {"channel": "peer", "enabled": True}, request_id="peer-on"
        )
        operation = command["operation_id"]
        if scenario == "join_install":
            await asyncio.wait_for(peer_pending.wait(), 1)
            assert interaction.snapshot.pending_channels == {"self", "peer"}
            assert not (await control.wait(operation, timeout=0))["terminal"]
            gate.set()
            await asyncio.wait_for(delivered.wait(), 2)
        terminal = await control.wait(operation, timeout=2)
        assert terminal["terminal"], terminal
        if scenario == "join_install":
            assert terminal["status"] == "applied", terminal
            assert terminal["channel"]["effective_active"] and peer_loop.started.is_set()
        else:
            expected = {
                "resident_conflict": "model_change_requires_quiesce",
                "install_busy": "task_busy",
                "unsupported_cpu": "language_unsupported",
            }[scenario]
            assert terminal["status"] == "degraded", terminal
            channel = terminal["channel"]
            assert channel["failure_reason"] == "admission_rejected"
            assert channel["capture"]["admission_reason"] == expected
            assert not channel["desired_active"] and not channel["effective_active"]
            assert (
                not harness.settings.ui.peer_translation_enabled and not peer_loop.started.is_set()
            )
            assert interaction.snapshot.pending_channels == ({"self"} if missing else set())
            assert runtime.current_provider("peer") is None
            if scenario == "unsupported_cpu":
                assert [effect.type.value for effect in effects] == ["peer_language_unsupported"]
            if missing:
                peer_provider = "local_cohere_gpu"
                harness.settings.provider.peer_stt = STTProviderName(peer_provider)
                harness.settings.canonical = _peer_settings(peer_provider)
                retry = await control.submit(
                    "capture.set", {"channel": "peer", "enabled": True}, request_id="peer-retry"
                )
                await asyncio.wait_for(peer_pending.wait(), 1)
                assert interaction.snapshot.pending_channels == {"self", "peer"}
                assert peer_capture.snapshot.failure_reason is None
                assert not (await control.wait(retry["operation_id"], timeout=0))["terminal"]
                gate.set()
                await asyncio.wait_for(delivered.wait(), 2)
                joined = await control.wait(retry["operation_id"], timeout=1)
                assert joined["terminal"] and joined["status"] == "applied", joined
        assert store.install_calls == ([COHERE_GPU_MODEL_ID] if missing else [])
        assert not interaction.snapshot.pending_channels
        assert runtime.snapshot.gpu.configured_model_id == COHERE_GPU_MODEL_ID
        assert workers.modes == ["discovery", "persistent"]
        final = await _first_self_terminal(self_loop, self_events)
        assert (final.outcome, final.text) == ("final", "self-1" if missing else "self-2")
    finally:
        gate.set()
        control.freeze_ingress()
        await control.drain_operations()
        await installs.close()
        await peer_capture.close()
        await self_capture.close()
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,interruption",
    [
        ("local_cohere_gpu", None),
        ("local_qwen_gpu", None),
        ("local_cohere_gpu", "disable"),
        ("local_cohere_gpu", "cancel"),
    ],
)
async def test_process_target_retry_honors_current_gpu_peer_and_publishes(
    tmp_path, monkeypatch, provider, interruption
):
    store = MutableProvisioningBackend(_all_states())
    installs = provisioning_owner(store, model_root=tmp_path)
    runtime, workers, _, peer_events = _production_gpu_owner(
        tmp_path, FakeASRWorkerClient(), provisioning=installs
    )
    interaction, _ = gpu_interaction(runtime, installs)
    gpu_settings = replace(interaction.state_provider(), device_id=DEVICE.device_id)
    interaction.state_provider = lambda: gpu_settings
    target = FakeTargetResolver()
    target.results = [
        PeerCaptureTargetResolution(PeerCaptureTargetStatus.UNAVAILABLE, reason="no_process")
    ]
    harness, peer_app, capture, loop, _, _, control = _peer_command_owners(
        provider, "ko", installs, runtime, interaction, None, target, process=True
    )
    entered, release = asyncio.Event(), asyncio.Event()
    try:
        await runtime.start()
        start = await control.submit(
            "capture.set", {"channel": "peer", "enabled": True}, request_id="before-target"
        )
        failed = await control.wait(start["operation_id"], timeout=2)
        assert failed["terminal"] and failed["status"] != "applied"
        assert capture.snapshot.retry_available and capture.snapshot.target_reason == "no_process"
        assert (
            capture.snapshot.failure_reason.value == "target_unavailable"
            and not loop.started.is_set()
        )
        assert harness.settings.ui.peer_translation_enabled and len(target.calls) == 1
        if interruption:
            model = LOCAL_GPU_MODEL_BY_PROVIDER[provider]
            store.states[model] = _state("missing", model)
            inspect_ready = runtime.inspect_gpu_readiness

            async def blocked(**kwargs):
                entered.set()
                await release.wait()
                return await inspect_ready(**kwargs)

            monkeypatch.setattr(runtime, "inspect_gpu_readiness", blocked)
        retry = await control.submit("audio.retry", {}, request_id="after-target")
        if interruption:
            await asyncio.wait_for(entered.wait(), 1)
            if interruption == "disable":
                await peer_app.set_enabled(False)
                assert not harness.settings.ui.peer_translation_enabled
            else:
                assert (await control.cancel(retry["operation_id"]))[
                    "cancellation"
                ] == "unsupported"
                control.freeze_ingress()
            release.set()
        receipt = await control.wait(retry["operation_id"], timeout=2)
        assert receipt["terminal"], receipt
        if interruption:
            assert receipt["status"] == (
                "failed" if interruption == "disable" else "interrupted"
            ), receipt
            assert len(target.calls) == 1 and not loop.started.is_set()
            assert (
                not capture.snapshot.effective_active and not interaction.snapshot.pending_channels
            )
            assert not store.install_calls and workers.modes == ["discovery"]
        else:
            assert receipt["status"] == "applied", receipt
            assert len(target.calls) == 2 and target.calls[0] == target.calls[1]
            assert capture.snapshot.effective_active and not capture.snapshot.retry_available
            assert runtime.snapshot.gpu.configured_model_id == LOCAL_GPU_MODEL_BY_PROVIDER[provider]
            await asyncio.wait_for(loop.started.wait(), 1)
            call = loop.calls[-1]
            start, end = _ledger_speech_events(call["segment_ledger"], content_samples=1600)
            await call["sink"].handle_owned_vad_event(start)
            await call["sink"].handle_owned_vad_event(end)
            published = await asyncio.wait_for(peer_events.get(), 1)
            assert (published.outcome, published.text, published.identity.segment) == (
                "final",
                "peer-1",
                start.segment.identity,
            )
    finally:
        release.set()
        control.freeze_ingress()
        await control.drain_operations()
        await capture.close()
        await installs.close()
        await runtime.close()
