from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from puripuly_heart.app.overlay_peer_contract import (
    build_overlay_peer_consumer_contract_from_state,
)
from puripuly_heart.app.ports.ui_models import OverlayPeerPresentationState
from puripuly_heart.app.services.overlay import overlay_application as overlay_app_module
from puripuly_heart.app.services.overlay.overlay_application import (
    OVERLAY_STARTUP_TIMEOUT_MS,
    OverlayApplicationOwner,
    OverlayApplicationState,
)
from puripuly_heart.app.services.overlay.overlay_session_transition import (
    OverlaySessionTransitionDiagnostic,
)
from puripuly_heart.app.services.peer_application import (
    PeerApplicationOwner,
    PeerApplicationSnapshot,
    PeerApplicationState,
)
from puripuly_heart.app.wiring import build_peer_capture_session_config
from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.config.resolved import ResolvedOverlayConfig
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.audio.windows_process_table import WindowsProcessEntry
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.overlay.manifest import OverlayLaunchManifest
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.process import OverlayProcessManager
from puripuly_heart.core.overlay.sink import OverlayEventAdapter
from puripuly_heart.core.peer_capture import (
    PeerCaptureProviderStatus,
    PeerCaptureSessionSnapshot,
    PeerCaptureSessionState,
)
from puripuly_heart.core.runtime.overlay import OverlayRuntimeHandle
from puripuly_heart.domain.models import Transcript
from tests.app.test_overlay_process_manager import FakeOverlayManagedProcess


async def _noop_async() -> None:
    return None


async def _noop_renderer(queue, overlay_instance_id: str) -> None:
    _ = queue, overlay_instance_id


class Recorder:
    def __init__(self) -> None:
        self.cancel_peer_activation_calls = 0
        self.sync_peer_effective_calls = 0
        self.states: list[tuple[str, str | None]] = []
        self.peer_activation_starting = True
        self.peer_effective_enabled = False
        self.peer_surface_states: list[str] = []
        self.logs: list[str] = []

    def cancel_peer_activation(self) -> None:
        self.cancel_peer_activation_calls += 1
        self.peer_activation_starting = False

    def sync_peer_effective(self) -> None:
        self.sync_peer_effective_calls += 1
        if self.peer_effective_enabled:
            self.peer_activation_starting = False

    def state_sink(self, state: str, failure_reason: str | None) -> None:
        self.states.append((state, failure_reason))

    def peer_snapshot(self) -> PeerApplicationSnapshot:
        return PeerApplicationSnapshot(
            intent_enabled=True,
            activation_requested=True,
            effective_enabled=self.peer_effective_enabled,
            desired_active=True,
            activation_generation=1,
            activation_starting=self.peer_activation_starting,
            model_loading=False,
            process_warning_reason=None,
            runtime_signature=None,
            provider_signature=None,
        )

    def presentation_sink(self, state: OverlayPeerPresentationState | None) -> None:
        if state is None:
            return
        contract = build_overlay_peer_consumer_contract_from_state(state)
        self.peer_surface_states.append(contract.peer.state)

    def log_basic(self, message: str, _level: int) -> None:
        self.logs.append(message)


class CaptureRuntime:
    def __init__(self) -> None:
        self.current_signature: object | None = None
        self.prepare_calls = 0
        self.policy_calls: list[tuple[bool, str]] = []
        self.close_calls = 0
        self._config = None
        self._generation = 0
        self._state = PeerCaptureSessionState.STOPPED
        self._provider_status = PeerCaptureProviderStatus.DETACHED
        self._target_status = None
        self._desired_active = False
        self._effective_active = False
        self._failure_reason = None
        self._has_source = False
        self._has_vad = False
        self._has_loop_task = False
        self._closed = False

    @property
    def snapshot(self) -> PeerCaptureSessionSnapshot:
        config = self._config
        return PeerCaptureSessionSnapshot(
            state=self._state,
            provider_status=self._provider_status,
            target_status=self._target_status,
            desired_active=self._desired_active,
            effective_active=self._effective_active,
            generation=self._generation,
            provider_id=config.provider_id if config is not None else None,
            runtime_signature=(config.runtime_signature if config is not None else None),
            capture_target=config.capture_target if config is not None else None,
            resolved_target=None,
            language=config.delivery_language if config is not None else None,
            failure_reason=self._failure_reason,
            admission_reason=None,
            target_reason=None,
            retry_available=False,
            has_source=self._has_source,
            has_vad=self._has_vad,
            has_loop_task=self._has_loop_task,
            cleanup_debt=0,
            closed=self._closed,
        )

    async def prepare_provider(self, config):
        self.prepare_calls += 1
        self._config = config
        self.current_signature = config.runtime_signature
        self._generation += 1
        self._state = PeerCaptureSessionState.STOPPED
        self._provider_status = PeerCaptureProviderStatus.READY
        self._desired_active = False
        self._effective_active = False
        self._failure_reason = None
        self._has_source = False
        self._has_vad = False
        self._has_loop_task = False
        return self.snapshot

    def activate_capture(self) -> None:
        if self._config is None:
            raise AssertionError("capture must be prepared before activation")
        self._generation += 1
        self._state = PeerCaptureSessionState.RUNNING
        self._provider_status = PeerCaptureProviderStatus.READY
        self._desired_active = True
        self._effective_active = True
        self._failure_reason = None
        self._has_source = True
        self._has_vad = True
        self._has_loop_task = True

    async def apply_policy(
        self,
        *,
        config,
        desired_active: bool,
        stop_mode: str = "retain",
    ) -> None:
        self._config = config
        self.current_signature = config.runtime_signature
        self.policy_calls.append((desired_active, stop_mode))
        if desired_active and not self._desired_active:
            self._generation += 1
        self._desired_active = desired_active
        self._effective_active = desired_active
        self._state = (
            PeerCaptureSessionState.RUNNING if desired_active else PeerCaptureSessionState.STOPPED
        )
        self._provider_status = PeerCaptureProviderStatus.READY
        self._failure_reason = None
        self._has_source = desired_active
        self._has_vad = desired_active
        self._has_loop_task = desired_active

    async def close(self) -> None:
        self.close_calls += 1
        self._closed = True
        self._desired_active = False
        self._effective_active = False
        self._state = PeerCaptureSessionState.STOPPED
        self._has_source = False
        self._has_vad = False
        self._has_loop_task = False


class PeerOverlayHarness:
    def __init__(self) -> None:
        self.overlay_state = "starting"
        self.overlay_intent_enabled = True
        self.peer_intent_enabled = False
        self.states: list[tuple[str, str | None]] = []
        self.peer_surface_states: list[str] = []
        self.fallback_notices: list[bool] = []
        self.logs: list[str] = []
        self.capture_runtime = CaptureRuntime()
        self.refresh_error: Exception | None = None
        self.peer = PeerApplicationOwner(
            state_provider=self.peer_state,
            config_factory=lambda: build_peer_capture_session_config(AppSettingsVNext()),
            peer_intent_sink=lambda enabled: setattr(
                self,
                "peer_intent_enabled",
                enabled,
            ),
            overlay_intent_sink=lambda _enabled: None,
            ensure_local_ready=self.ensure_local_ready,
            clear_cpu_pending=lambda: None,
            clear_gpu_pending=lambda: None,
            clear_switched_pending=lambda: None,
            sync_local_notice=lambda: None,
            presentation_changed=lambda: None,
            begin_overlay_start=_noop_async,
            effective_sink=lambda _peer, _context: None,
            disclosure_sink=lambda: None,
            superseded_sink=lambda: None,
            log_basic=lambda _message: None,
            log_diagnostic=lambda _message: None,
            log_failure=lambda _message: None,
        )
        self.peer.bind_runtime(self.capture_runtime)  # type: ignore[arg-type]
        self.overlay = OverlayApplicationOwner(
            state_provider=lambda: OverlayApplicationState(
                settings_available=True,
                overlay_intent_enabled=self.overlay_intent_enabled,
                configured_target="steamvr",
                locale="en",
            ),
            config_provider=lambda: cast(ResolvedOverlayConfig, object()),
            overlay_intent_sink=lambda enabled: setattr(self, "overlay_intent_enabled", enabled),
            output_provider=lambda: None,
            diagnostics_provider=lambda: None,
            peer_snapshot_provider=self.peer.snapshot,
            sync_peer_effective=self.peer.sync_effective_flags,
            cancel_peer_activation=self.peer.cancel_activation_starting,
            refresh_peer_dependencies=self.refresh_peer,
            presentation_sink=self.presentation_sink,
            state_sink=self.state_sink,
            fallback_notice_sink=self.fallback_notices.append,
            cancel_bounds_persistence=_noop_async,
            clear_bounds_suppressed=lambda: None,
            calibration_provider=lambda: cast(OverlayCalibration, object()),
            log_dir_provider=lambda: "",
            desktop_controls_factory=lambda _config: [],
            interaction_mode_sink=lambda _mode: None,
            bounds_control_sink=lambda _control: None,
            renderer_event_consumer=_noop_renderer,
            edit_interaction_mode="edit",
            clock=FakeClock(_now=0.0),
            log_basic=lambda message, _level: self.logs.append(message),
            log_diagnostic=lambda _message, _level, _exception: False,
            translation_enabled_provider=lambda: True,
        )
        self.overlay.state = "starting"
        self.overlay.active_target = "steamvr"

    def peer_state(self) -> PeerApplicationState:
        overlay_state = self.overlay.state if hasattr(self, "overlay") else self.overlay_state
        return PeerApplicationState(
            settings_available=True,
            peer_intent_enabled=self.peer_intent_enabled,
            eula_accepted=True,
            overlay_intent_enabled=True,
            peer_provider_id="local_cpu_auto",
            runtime_available=True,
            peer_provider_available=True,
            overlay_state=overlay_state,
        )

    async def ensure_local_ready(self, _generation: int) -> bool:
        return True

    async def refresh_peer(self) -> None:
        if self.refresh_error is not None:
            raise self.refresh_error
        await self.peer.refresh_dependencies()

    def state_sink(self, state: str, failure_reason: str | None) -> None:
        self.overlay_state = state
        self.states.append((state, failure_reason))

    def presentation_sink(self, state: OverlayPeerPresentationState | None) -> None:
        if state is None:
            return
        contract = build_overlay_peer_consumer_contract_from_state(state)
        self.peer_surface_states.append(contract.peer.state)

    async def activate_peer(self) -> None:
        await self.peer.set_enabled(True)
        self.overlay._notify_state()

    def assert_terminal_fallback_failure(
        self,
        *,
        expected_notices: list[bool] | None = None,
        expected_surfaces: list[str] | None = None,
    ) -> None:
        assert self.overlay.state == "failed"
        assert self.overlay.failure_reason == "steamvr_not_running"
        assert self.overlay.snapshot.fallback_active is False
        assert self.peer.snapshot().activation_starting is False
        assert self.peer_surface_states == (
            ["starting", "warning"] if expected_surfaces is None else expected_surfaces
        )
        assert self.fallback_notices == (
            [True, False] if expected_notices is None else expected_notices
        )


class _PrivateNoticeBridge:
    def __init__(self, *, desktop_runtime_controls_enabled: bool = False) -> None:
        self.desktop_runtime_controls_enabled = desktop_runtime_controls_enabled
        self.shown: list[tuple[str, float]] = []
        self.cleared = 0

    def show_private_notice(self, text: str, *, ttl_s: float) -> None:
        self.shown.append((text, ttl_s))

    def clear_private_notice(self) -> None:
        self.cleared += 1


def test_overlay_owner_forwards_private_notices_only_to_running_steamvr_renderer() -> None:
    owner = make_owner(Recorder())
    bridge = _PrivateNoticeBridge()
    runtime = OverlayRuntimeHandle()
    runtime.attach_bridge(bridge)
    runtime.attach_process_manager(SimpleNamespace(selected_target="steamvr", state="connected"))
    owner.runtime = runtime
    owner.active_target = "steamvr"
    owner.state = "connected"

    assert owner.private_notice_available() is True
    owner.show_private_notice("Captions ON", ttl_s=1.25)
    owner.clear_private_notice()
    assert bridge.shown == [("Captions ON", 1.25)]
    assert bridge.cleared == 1

    owner.active_target = "desktop"
    assert owner.private_notice_available() is False
    owner.show_private_notice("desktop", ttl_s=1.0)
    owner.clear_private_notice()
    assert bridge.shown == [("Captions ON", 1.25)]
    assert bridge.cleared == 1

    owner.active_target = "steamvr"
    runtime.attach_process_manager(SimpleNamespace(selected_target="desktop", state="connected"))
    assert owner.private_notice_available() is False
    owner.show_private_notice("mismatch", ttl_s=1.0)
    assert len(bridge.shown) == 1

    runtime.attach_process_manager(SimpleNamespace(selected_target="steamvr", state="starting"))
    assert owner.private_notice_available() is False
    owner.show_private_notice("starting", ttl_s=1.0)
    assert len(bridge.shown) == 1

    runtime.attach_process_manager(SimpleNamespace(selected_target="steamvr", state="connected"))
    owner.state = "starting"
    assert owner.private_notice_available() is False
    owner.show_private_notice("not connected", ttl_s=1.0)
    assert len(bridge.shown) == 1

    owner.state = "connected"
    runtime._closing = True
    assert owner.private_notice_available() is False
    owner.show_private_notice("closing", ttl_s=1.0)
    assert len(bridge.shown) == 1
    runtime._closing = False

    desktop_bridge = _PrivateNoticeBridge(desktop_runtime_controls_enabled=True)
    runtime.attach_bridge(desktop_bridge)
    assert owner.private_notice_available() is False
    owner.show_private_notice("desktop bridge", ttl_s=1.0)
    owner.clear_private_notice()
    assert desktop_bridge.shown == []
    assert desktop_bridge.cleared == 0

    owner.runtime = None
    assert owner.private_notice_available() is False
    owner.show_private_notice("no runtime", ttl_s=1.0)
    owner.clear_private_notice()
    assert owner.private_notice_available() is False


def test_overlay_shutdown_failure_reasons_remain_distinct_for_application_consumers() -> None:
    reasons = {
        "shutdown_not_acknowledged",
        "runtime_exit_nonzero",
        "shutdown_forced",
        "shutdown_cleanup_failed",
        "render_failed",
        "openvr_failed",
    }

    assert {
        OverlayApplicationOwner.normalize_failure_reason(reason) for reason in reasons
    } == reasons


def test_overlay_recovery_failure_is_visible_in_basic_logs() -> None:
    recorder = Recorder()
    owner = make_owner(recorder)
    owner._on_transition_diagnostic(
        OverlaySessionTransitionDiagnostic(
            operation="start",
            outcome="failed",
            failure_type="RuntimeError",
            stage="detach_presenter",
        )
    )
    assert len(recorder.logs) == 1
    assert "outcome=failed" in recorder.logs[0]
    assert "stage=detach_presenter" in recorder.logs[0]
    assert "failure_type=RuntimeError" in recorder.logs[0]


class FixedStartTransition:
    def __init__(self, status: str) -> None:
        self.status = status

    async def begin_start(self, _execution_factory) -> str:
        return self.status


class RaisingStartTransition:
    async def begin_start(self, _execution_factory) -> str:
        raise RuntimeError("fallback start failed")


class RecordingStartTransition:
    def __init__(self) -> None:
        self.calls = 0
        self.execution_state: str | None = None

    async def begin_start(self, execution_factory) -> str:
        self.calls += 1
        execution = execution_factory()
        self.execution_state = execution.state
        return "started"


def make_owner(recorder: Recorder) -> OverlayApplicationOwner:
    intent = SimpleNamespace(enabled=True)
    return OverlayApplicationOwner(
        state_provider=lambda: OverlayApplicationState(
            settings_available=True,
            overlay_intent_enabled=intent.enabled,
            configured_target="steamvr",
            locale="en",
        ),
        config_provider=lambda: cast(ResolvedOverlayConfig, object()),
        overlay_intent_sink=lambda enabled: setattr(intent, "enabled", enabled),
        output_provider=lambda: None,
        diagnostics_provider=lambda: None,
        peer_snapshot_provider=recorder.peer_snapshot,
        sync_peer_effective=recorder.sync_peer_effective,
        cancel_peer_activation=recorder.cancel_peer_activation,
        refresh_peer_dependencies=_noop_async,
        presentation_sink=recorder.presentation_sink,
        state_sink=recorder.state_sink,
        fallback_notice_sink=lambda _active: None,
        cancel_bounds_persistence=_noop_async,
        clear_bounds_suppressed=lambda: None,
        calibration_provider=lambda: cast(OverlayCalibration, object()),
        log_dir_provider=lambda: "",
        desktop_controls_factory=lambda _config: [],
        interaction_mode_sink=lambda _mode: None,
        bounds_control_sink=lambda _control: None,
        renderer_event_consumer=_noop_renderer,
        edit_interaction_mode="edit",
        clock=FakeClock(_now=0.0),
        log_basic=recorder.log_basic,
        log_diagnostic=lambda _message, _level, _exception: False,
        translation_enabled_provider=lambda: True,
    )


@pytest.fixture(autouse=True)
def _isolated_steamvr_probe(monkeypatch):
    monkeypatch.setattr(overlay_app_module, "sys", SimpleNamespace(platform="unavailable"))


@pytest.mark.asyncio
async def test_wait_start_outcome_follows_immediate_fallback_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = make_owner(Recorder())
    fallback_gate = asyncio.Event()
    original_start = OverlayApplicationOwner.run_start
    generations: list[str] = []

    async def fallback_start(self: OverlayApplicationOwner, runtime=None) -> None:
        if not generations:
            generations.append("steamvr")
            await self.handle_start_failure("steamvr_not_running")
            return
        generations.append("desktop")
        await fallback_gate.wait()
        await original_start(self, runtime)

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", fallback_start)
    await owner.set_enabled(True)
    waiting = asyncio.create_task(owner.wait_start_outcome())
    try:
        await asyncio.sleep(0)
        assert not waiting.done()
        fallback_gate.set()
        settled = await asyncio.wait_for(waiting, 1)
        assert generations == ["steamvr", "desktop"]
        assert settled["lifecycle"] == "failed"
        assert settled["failure_reason"] == "output_unavailable"
        assert settled["effective_target"] is None
    finally:
        fallback_gate.set()
        await owner.set_enabled(False)


@pytest.mark.asyncio
async def test_wait_start_outcome_tracks_owned_start_but_not_future_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = make_owner(Recorder())
    start_gate = asyncio.Event()
    retry_gate = asyncio.Event()
    original_start = OverlayApplicationOwner.run_start

    async def delayed_start(self: OverlayApplicationOwner, runtime=None) -> None:
        await start_gate.wait()
        await original_start(self, runtime)

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", delayed_start)
    await owner.set_enabled(True)
    runtime = owner.runtime
    assert runtime is not None and runtime.start_task is not None
    waiting = asyncio.create_task(owner.wait_start_outcome())
    cancelled_waiter = asyncio.create_task(owner.wait_start_outcome())
    retry_task = asyncio.create_task(retry_gate.wait())
    owner._recovery_task = retry_task
    try:
        await asyncio.sleep(0)
        assert not waiting.done()
        cancelled_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_waiter
        assert not runtime.start_task.done()

        start_gate.set()
        settled = await asyncio.wait_for(waiting, 1)
        assert settled["lifecycle"] == "failed"
        assert settled["failure_reason"] == "output_unavailable"
        assert settled["presentation_ready"] is False
        assert not retry_task.done()
    finally:
        start_gate.set()
        retry_task.cancel()
        await asyncio.gather(retry_task, return_exceptions=True)
        owner._recovery_task = None
        await owner.set_enabled(False)


@pytest.mark.asyncio
async def test_overlay_without_output_runtime_reports_unavailable_instead_of_ready() -> None:
    owner = make_owner(Recorder())

    await owner.set_enabled(True)
    runtime = owner.runtime
    assert runtime is not None and runtime.start_task is not None
    await runtime.start_task

    result = owner.output_snapshot()
    assert result["desired_enabled"] is True
    assert result["lifecycle"] == "failed"
    assert result["failure_reason"] == "output_unavailable"
    assert result["effective_target"] is None
    assert result["presentation_ready"] is False
    await owner.set_enabled(False)


def test_output_snapshot_distinguishes_attempt_from_presented_runtime_and_failure() -> None:
    owner = make_owner(Recorder())
    initial = owner.output_snapshot()
    assert initial["desired_enabled"] is True
    assert initial["configured_target"] == "steamvr"
    assert initial["effective_target"] is None
    assert initial["presentation_ready"] is False

    runtime = owner.new_runtime()
    runtime.set_overlay_instance_id("overlay-transition")
    runtime.attach_process_manager(SimpleNamespace(state="starting"))
    runtime.adopt_presenter(object())
    owner.state = "starting"
    owner.active_target = "steamvr"
    starting = owner.output_snapshot()
    assert starting["attempting_target"] == "steamvr"
    assert starting["effective_target"] is None
    assert starting["generation"] == "overlay-transition"
    assert starting["process_state"] == "starting"

    runtime.process_manager.state = "connected"
    owner.mark_connected()
    connected = owner.output_snapshot()
    assert connected["effective_target"] == "steamvr"
    assert connected["presentation_ready"] is True

    owner.on_start_failed("steamvr_not_running")
    failed = owner.output_snapshot()
    assert failed["lifecycle"] == "failed"
    assert failed["failure_reason"] == "steamvr_not_running"
    assert failed["effective_target"] is None
    assert failed["presentation_ready"] is False


def test_failure_transition_cancels_peer_activation_starting() -> None:
    for failure_reason in (
        "startup_timeout",
        "gpu_readiness_late",
        "gpu_readiness_cancelled",
        "gpu_query_failed",
        "gpu_stalled",
    ):
        recorder = Recorder()
        owner = make_owner(recorder)

        owner.on_start_failed(failure_reason)

        assert owner.state == "failed"
        assert recorder.cancel_peer_activation_calls == 1
        assert recorder.states == [("failed", failure_reason)]


def test_disconnect_transitions_cancel_peer_activation_starting() -> None:
    recorder = Recorder()
    owner = make_owner(recorder)

    owner.on_runtime_disconnected()
    owner.on_runtime_crashed()

    assert recorder.cancel_peer_activation_calls == 2


@pytest.mark.parametrize(
    "first_snapshot", ["absent", "present", "failed", "empty", "native-absent"]
)
async def test_overlay_selects_target_from_one_snapshot_per_enable(
    monkeypatch, compatibility_process_owner, first_snapshot
) -> None:
    owner, settings, _sink = compatibility_process_owner
    owner.desktop_controls_factory = lambda _config: [{"mode": "edit"}]
    notices: list[bool] = []
    owner.fallback_owner.publish_notice = notices.append
    launches: list[tuple[str | None, type, str | None]] = []
    probes = 0

    def snapshot():
        nonlocal probes
        probes += 1
        if probes == 1:
            if first_snapshot == "failed":
                raise OSError("snapshot unavailable")
            if first_snapshot == "empty":
                return ()
            if first_snapshot == "absent":
                return (WindowsProcessEntry(10, 1, "notvrserver.exe"),)
        return (WindowsProcessEntry(10, 1, "VRServer.EXE"),)

    async def start(manager: OverlayProcessManager) -> None:
        launches.append(
            (manager.selected_target, type(manager.process_runner), manager.fallback_reason)
        )
        if first_snapshot == "native-absent" and len(launches) == 1:
            manager.state = "failed"
            manager.failure_reason = "steamvr_not_running"
            return
        manager.state = "connected"

    monkeypatch.setattr(overlay_app_module, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(overlay_app_module, "list_windows_processes", snapshot)
    monkeypatch.setattr(OverlayProcessManager, "start", start)
    try:
        await owner.set_enabled(True)
        first = await asyncio.wait_for(owner.wait_start_outcome(), 2)
        assert probes == 1
        assert first["configured_target"] == settings.config.target == "steamvr"
        assert first["desired_enabled"] is True
        assert first["presentation_ready"] is True
        vr_launch = ("steamvr", overlay_app_module.DefaultOverlayProcessRunner, None)
        desktop_fallback = first_snapshot in {"absent", "native-absent"}
        if desktop_fallback:
            assert first["effective_target"] == "desktop"
            assert first["fallback_active"] is True
            desktop_launch = (
                "desktop",
                overlay_app_module.DesktopFletOverlayRunner,
                "steamvr_not_running",
            )
            expected = (
                [desktop_launch] if first_snapshot == "absent" else [vr_launch, desktop_launch]
            )
            assert notices == [True]
        else:
            assert first["effective_target"] == "steamvr"
            assert first["fallback_active"] is False
            expected = [vr_launch]
            assert notices == []
        assert launches == expected

        await owner.set_enabled(True)
        assert probes == 1
        await owner.set_enabled(False)
        await owner.set_enabled(True)
        second = await asyncio.wait_for(owner.wait_start_outcome(), 2)
        assert probes == 2
        assert launches == [*expected, vr_launch]
        assert second["configured_target"] == settings.config.target == "steamvr"
        assert second["effective_target"] == "steamvr"
        assert second["presentation_ready"] is True
        assert second["fallback_active"] is False
        assert notices == ([True, False] if desktop_fallback else [])
    finally:
        await owner.close()


async def test_disable_while_steamvr_probe_is_pending_discards_late_absence(
    monkeypatch, compatibility_process_owner
) -> None:
    owner, _settings, _sink = compatibility_process_owner
    entered = asyncio.Event()
    notices: list[bool] = []
    owner.fallback_owner.publish_notice = notices.append
    starts = []

    async def late_absence() -> bool:
        entered.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.Future()
        return True

    async def start(self, runtime) -> None:
        starts.append(runtime)

    monkeypatch.setattr(overlay_app_module, "_steamvr_is_absent", late_absence)
    monkeypatch.setattr(OverlayApplicationOwner, "run_start", start)
    try:
        await owner.set_enabled(True)
        await asyncio.wait_for(entered.wait(), 2)
        runtime = owner.runtime
        assert runtime is not None
        assert runtime.presenter is runtime.bridge is runtime.process_manager is None
        await asyncio.wait_for(owner.set_enabled(False), 2)
        assert owner.state == "off"
        assert owner.output_snapshot()["desired_enabled"] is False
        assert owner.runtime is None
        assert runtime.is_closed and not runtime.has_resources()
        assert not owner.fallback_owner.active
        assert starts == notices == []
    finally:
        await owner.close()


@pytest.fixture
async def pending_peer_overlay(monkeypatch):
    async def pending_start(self, runtime):
        await asyncio.Event().wait()

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", pending_start)
    harness = PeerOverlayHarness()
    try:
        yield harness
    finally:
        harness.refresh_error = None
        await harness.overlay.close()


async def test_caption_disable_keeps_listen_intent_and_capture_demand(pending_peer_overlay) -> None:
    harness = pending_peer_overlay
    await harness.activate_peer()
    harness.capture_runtime.activate_capture()
    harness.peer.sync_effective_flags()

    await harness.overlay.set_enabled(False)

    assert harness.overlay.state == "off"
    assert harness.peer_intent_enabled is True
    assert harness.peer.snapshot().activation_requested is True
    assert harness.capture_runtime.prepare_calls == 1
    assert harness.capture_runtime.policy_calls
    assert all(desired for desired, _stop_mode in harness.capture_runtime.policy_calls)
    assert harness.capture_runtime.close_calls == 0
    assert harness.peer.snapshot().desired_active is True
    await harness.overlay.set_enabled(True)

    assert harness.overlay.state == "starting"
    assert harness.capture_runtime.prepare_calls == 1
    assert all(desired for desired, _stop_mode in harness.capture_runtime.policy_calls)
    assert harness.capture_runtime.close_calls == 0


async def test_overlay_startup_timeout_is_shared_for_desktop_and_steamvr() -> None:
    recorder = Recorder()
    owner = make_owner(recorder)

    owner.active_target = "steamvr"
    steamvr_request = owner._generation_request()
    owner.active_target = "desktop"
    desktop_request = owner._generation_request()

    assert steamvr_request.startup_timeout_ms == OVERLAY_STARTUP_TIMEOUT_MS
    assert desktop_request.startup_timeout_ms == OVERLAY_STARTUP_TIMEOUT_MS
    assert OVERLAY_STARTUP_TIMEOUT_MS == 15000


async def test_fallback_task_creation_failure_terminates_real_peer_activation() -> None:
    harness = PeerOverlayHarness()
    await harness.activate_peer()

    def fail_task_creation(_coroutine, _name):
        raise RuntimeError("task creation failed")

    harness.overlay.fallback_owner.task_factory = fail_task_creation

    await harness.overlay.handle_start_failure("steamvr_not_running")

    harness.assert_terminal_fallback_failure()
    assert harness.overlay.fallback_owner.task is None


async def test_fallback_starts_before_peer_refresh_failure_without_hiding_peer_state(
    pending_peer_overlay,
) -> None:
    harness = pending_peer_overlay
    await harness.activate_peer()
    harness.refresh_error = RuntimeError("peer refresh failed")

    await harness.overlay.handle_start_failure("steamvr_not_running")
    fallback_task = harness.overlay.fallback_owner.task
    assert fallback_task is not None
    await fallback_task

    assert harness.overlay.state == "starting"
    assert harness.overlay.snapshot.fallback_active is True
    assert harness.peer.snapshot().activation_starting is True


async def test_successful_fallback_keeps_real_peer_starting_until_capture_effective(
    pending_peer_overlay,
) -> None:
    harness = pending_peer_overlay
    await harness.activate_peer()

    await harness.overlay.handle_start_failure("steamvr_not_running")
    fallback_task = harness.overlay.fallback_owner.task
    assert fallback_task is not None
    await fallback_task

    assert harness.peer.snapshot().activation_starting is True
    assert harness.states == [("starting", None)]
    assert harness.peer_surface_states == ["starting"]

    harness.capture_runtime.activate_capture()
    harness.peer.sync_effective_flags()
    harness.overlay.mark_connected()

    assert harness.peer.snapshot().activation_starting is False
    assert harness.states == [("starting", None), ("connected", None)]
    assert harness.peer_surface_states == ["starting", "on"]


async def test_fallback_start_exception_terminates_real_peer_activation() -> None:
    harness = PeerOverlayHarness()
    await harness.activate_peer()
    harness.overlay._transition_owner = cast(object, RaisingStartTransition())

    await harness.overlay.handle_start_failure("steamvr_not_running")
    fallback_task = harness.overlay.fallback_owner.task
    assert fallback_task is not None
    await fallback_task

    harness.assert_terminal_fallback_failure()
    assert harness.overlay.fallback_owner.task is None


async def test_fallback_teardown_failed_terminates_real_peer_activation() -> None:
    harness = PeerOverlayHarness()
    await harness.activate_peer()
    harness.overlay._transition_owner = cast(
        object,
        FixedStartTransition("teardown_failed"),
    )

    await harness.overlay.handle_start_failure("steamvr_not_running")
    fallback_task = harness.overlay.fallback_owner.task
    assert fallback_task is not None
    await fallback_task

    harness.assert_terminal_fallback_failure()
    assert harness.overlay.fallback_owner.task is None


async def test_watch_runtime_does_not_restart_when_shutdown_was_not_scheduled() -> None:
    recorder = Recorder()
    owner = make_owner(recorder)
    runtime = owner.new_runtime()
    manager = SimpleNamespace(
        state="failed",
        restart_scheduled=False,
        failure_reason="runtime_crashed",
        restart_refill_ready=False,
    )
    runtime.attach_process_manager(manager)
    owner.state = "connected"
    monitor = asyncio.get_running_loop().create_future()
    monitor.set_result(None)

    await owner.watch_runtime(manager, monitor, runtime=runtime)
    await owner._recovery_task

    assert owner.auto_restart_scheduled is False
    assert owner.state == "failed"
    assert owner.failure_reason == "runtime_crashed"


async def test_watch_runtime_restart_teardown_failure_fails_instead_of_staying_starting() -> None:
    recorder = Recorder()
    owner = make_owner(recorder)
    runtime = owner.new_runtime()
    manager = SimpleNamespace(
        state="failed",
        restart_scheduled=True,
        failure_reason="runtime_crashed",
        restart_refill_ready=False,
    )
    runtime.attach_process_manager(manager)
    owner.state = "connected"
    owner._transition_owner = cast(object, FixedStartTransition("teardown_failed"))
    monitor = asyncio.get_running_loop().create_future()
    monitor.set_result(None)

    await owner.watch_runtime(manager, monitor, runtime=runtime)
    await owner._recovery_task

    assert owner.auto_restart_scheduled is False
    assert owner.state == "failed"
    assert owner.failure_reason == "runtime_crashed"

    follow_up = RecordingStartTransition()
    owner._transition_owner = cast(object, follow_up)
    await owner.begin_start()
    assert follow_up.calls == 1
    assert follow_up.execution_state == "failed"


async def test_terminal_restart_budget_rejects_cap_plus_one_until_qualified_progress() -> None:
    owner = make_owner(Recorder())
    manager = SimpleNamespace(
        restart_scheduled=True,
        restart_refill_ready=False,
        failure_reason="runtime_crashed",
    )

    for expected_attempt in range(3):
        assert owner._should_restart_after_terminal_failure(manager)
        owner._terminal_restart_attempts += 1
        assert owner._terminal_restart_attempts == expected_attempt + 1
    assert not owner._should_restart_after_terminal_failure(manager)

    manager.restart_refill_ready = True
    assert owner._should_restart_after_terminal_failure(manager)
    assert owner._terminal_restart_attempts == 0
    assert manager.restart_refill_ready is False


@pytest.mark.parametrize("failure_reason", ["render_failed", "native_owner_unresponsive"])
@pytest.mark.parametrize("elapsed", [1.0, 31.0])
async def test_owned_monitor_recovers_with_presenter_and_original_expiration(
    monkeypatch, failure_reason: str, elapsed: float
) -> None:
    recorder = Recorder()
    owner = make_owner(recorder)
    runtime = owner.new_runtime()
    presenter = OverlayPresenter(calibration=OverlayCalibration(), clock=owner.clock)
    runtime.adopt_presenter(presenter)
    await presenter.emit(
        OverlayEventAdapter(clock=owner.clock).transcript_final(
            Transcript(
                utterance_id=uuid4(),
                channel="self",
                text="preserved caption",
                is_final=True,
                created_at=0.0,
            ),
            source_language="en",
            target_language="ko",
        )
    )
    manager = SimpleNamespace(
        state="failed",
        restart_scheduled=True,
        failure_reason=failure_reason,
        restart_refill_ready=False,
    )
    runtime.attach_process_manager(manager)
    owner.state = "connected"
    connected = asyncio.Event()

    async def start_replacement(self, replacement) -> None:
        assert runtime.is_closed
        assert runtime.monitor_task is None
        assert runtime.child_task_names == ()
        assert replacement is not runtime
        assert replacement.presenter is presenter
        owner.clock.advance(elapsed)
        await presenter.begin_runtime_epoch()
        self.mark_connected()
        connected.set()

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", start_replacement)
    monitor = asyncio.create_task(_noop_async())
    watcher = runtime.create_monitor_task(owner.watch_runtime(manager, monitor, runtime=runtime))
    await asyncio.wait_for(connected.wait(), 2.0)
    assert watcher.done()
    assert owner.state == "connected"
    assert owner.failure_reason is None
    assert bool(presenter.snapshot().blocks) is (elapsed < 8.0)
    assert recorder.cancel_peer_activation_calls == 0
    assert not any("stage=detach_presenter" in message for message in recorder.logs)
    await owner.close()


@pytest.mark.asyncio
async def test_compatibility_switch_reuses_presenter_and_accepts_clear_during_teardown(
    monkeypatch,
) -> None:
    owner = make_owner(Recorder())
    runtime = owner.new_runtime()
    runtime.vr_compatibility_mode = False
    runtime.set_overlay_instance_id("original")
    presenter = OverlayPresenter(calibration=OverlayCalibration(), clock=owner.clock)
    runtime.adopt_presenter(presenter)
    output = SimpleNamespace(overlay_sink=presenter)
    owner.output_provider = lambda: output
    owner.state = "connected"
    owner.active_target = "steamvr"
    await presenter.emit(
        OverlayEventAdapter(clock=owner.clock).transcript_final(
            Transcript(utterance_id=uuid4(), channel="self", text="current", is_final=True),
            source_language="en",
            target_language="ko",
        )
    )
    assert presenter.snapshot().blocks
    enabled = True
    started: list[bool] = []

    async def stop_after_clear() -> None:
        assert output.overlay_sink is presenter
        await output.overlay_sink.clear_for_runtime_detach()

    async def replace_sink(sink, **_opts) -> bool:
        output.overlay_sink = sink
        return True

    output.replace_overlay_sink = replace_sink
    output.reset_overlay_preview = _noop_async
    runtime.attach_process_manager(SimpleNamespace(state="connected", stop=_noop_async))

    async def start_replacement(self, generation) -> None:
        generation.set_overlay_instance_id(f"changed-{enabled}")
        generation.vr_compatibility_mode = enabled
        assert generation.presenter is presenter
        await presenter.begin_runtime_epoch(native_fresh_retry=enabled)
        assert bool(presenter.snapshot().blocks) is enabled
        generation.attach_process_manager(SimpleNamespace(state="connected", stop=stop_after_clear))
        started.append(enabled)
        self.mark_connected()

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", start_replacement)
    try:
        await owner.apply_vr_compatibility_mode(True)
        await owner.apply_vr_compatibility_mode(True)
        assert owner.output_snapshot()["effective_vr_compatibility_mode"] is True
        enabled = False
        await owner.apply_vr_compatibility_mode(False)
        assert owner.output_snapshot()["effective_vr_compatibility_mode"] is False
        assert started == [True, False]
        assert not presenter.snapshot().blocks
        assert output.overlay_sink is presenter
    finally:
        assert owner.runtime is not None
        owner.runtime.process_manager.stop = _noop_async
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["termination_unconfirmed", "shutdown_cleanup_failed"])
async def test_failed_compatibility_switch_retains_generation_until_cleanup(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    recorder = Recorder()
    owner = make_owner(recorder)
    runtime = owner.new_runtime()
    runtime.set_overlay_instance_id("old")
    runtime.vr_compatibility_mode = False
    presenter = OverlayPresenter(calibration=OverlayCalibration(), clock=owner.clock)
    runtime.adopt_presenter(presenter)
    runtime.create_monitor_task(asyncio.Event().wait())
    owner.state = "connected"
    owner.active_target = "steamvr"
    output = SimpleNamespace(overlay_sink=presenter, reset_overlay_preview=_noop_async)
    owner.output_provider = lambda: output
    adapter = OverlayEventAdapter(clock=owner.clock)
    turn = uuid4()

    async def show_caption(utterance_id, text: str) -> None:
        await presenter.emit(
            adapter.transcript_final(
                Transcript(utterance_id=utterance_id, channel="self", text=text, is_final=True),
                source_language="en",
                target_language="ko",
            )
        )

    await show_caption(turn, "current before mode switch")
    entry = presenter._presentation_state.display_entry(("self", turn))
    assert entry is not None
    deadline = presenter._entry_expiration_deadline(entry)
    assert deadline is not None and deadline > owner.clock.now()
    current_blocks = presenter.snapshot().blocks
    assert current_blocks

    async def replace_sink(sink, **_opts) -> bool:
        output.overlay_sink = sink
        return True

    output.replace_overlay_sink = replace_sink
    cleanup_obstacle = True
    attempts = 0
    starts = 0
    old_manager = SimpleNamespace(state="connected", failure_reason=None)

    async def stop_old() -> None:
        nonlocal attempts
        attempts += 1
        assert output.overlay_sink is presenter
        assert not owner.output_snapshot()["presentation_ready"]
        assert runtime.monitor_task is None
        if cleanup_obstacle:
            old_manager.state = "failed"
            old_manager.failure_reason = failure
            raise RuntimeError("injected stop failure")
        old_manager.state = "off"

    old_manager.stop = stop_old
    runtime.attach_process_manager(old_manager)

    async def start_replacement(self, replacement) -> None:
        nonlocal starts
        starts += 1
        assert runtime.is_closed and runtime.process_manager is None
        assert old_manager.state == "off"
        assert replacement.presenter is presenter and output.overlay_sink is presenter
        replacement.set_overlay_instance_id("new")
        replacement.vr_compatibility_mode = True
        await presenter.begin_runtime_epoch(native_fresh_retry=True)
        replacement.attach_process_manager(SimpleNamespace(state="connected", stop=_noop_async))
        self.mark_connected()

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", start_replacement)
    try:
        with pytest.raises(RuntimeError, match="compatibility mode was not applied"):
            await owner.apply_vr_compatibility_mode(True)
        failed = owner.output_snapshot()
        assert failed["lifecycle"] == "failed" and recorder.states[-1] == ("failed", failure)
        assert failed["desired_enabled"] is True and failed["runtime_active"] is True
        assert failed["effective_vr_compatibility_mode"] is None
        assert failed["generation"] == "old"
        assert runtime.process_manager is old_manager and not runtime.is_closed
        assert presenter.snapshot().blocks == current_blocks

        await owner.set_enabled(True)
        assert owner.state == "failed" and owner.runtime is runtime and attempts == 2
        assert starts == 0 and old_manager.state == "failed"

        cleanup_obstacle = False
        owner.clock.advance(deadline - owner.clock.now() - 0.5)
        await owner.set_enabled(True)
        recovered = await owner.wait_start_outcome()
        assert recovered["effective_vr_compatibility_mode"] is True
        assert recovered["generation"] == "new" and attempts == 3 and starts == 1
        assert presenter.snapshot().blocks == current_blocks
        assert presenter._entry_expiration_deadline(entry) == deadline
        owner.clock.advance(0.6)
        await show_caption(uuid4(), "fresh after original deadline")
        assert [block.primary_text for block in presenter.snapshot().blocks] == [
            "fresh after original deadline"
        ]
    finally:
        cleanup_obstacle = False
        await owner.close()


@pytest.fixture
def compatibility_process_owner(tmp_path):
    owner = make_owner(Recorder())
    config = ResolvedOverlayConfig(
        enabled=True,
        target="steamvr",
        show_translation=True,
        show_peer_original=True,
        calibration={},
        desktop_overlay_options={},
    )
    settings = SimpleNamespace(config=config)
    owner.config_provider = lambda: settings.config
    owner.calibration_provider = OverlayCalibration
    owner.log_dir_provider = lambda: str(tmp_path)
    sink = SimpleNamespace(overlay_sink=None, reset_overlay_preview=_noop_async)

    async def replace_sink(presenter, *, expected_current, require_match):
        if require_match and sink.overlay_sink is not expected_current:
            return False
        sink.overlay_sink = presenter
        return True

    sink.replace_overlay_sink = replace_sink
    owner.output_provider = lambda: sink
    return owner, settings, sink


async def _emit_owned_caption(presenter: OverlayPresenter, text: str) -> None:
    await presenter.emit(
        OverlayEventAdapter(clock=presenter.clock).transcript_final(
            Transcript(utterance_id=uuid4(), channel="self", text=text, is_final=True),
            source_language="en",
            target_language="ko",
        )
    )


@pytest.mark.asyncio
async def test_compatibility_switch_during_automatic_recovery_waits_for_late_spawn_reap(
    monkeypatch, tmp_path, compatibility_process_owner
) -> None:
    owner, settings, sink = compatibility_process_owner
    spawn_entered = asyncio.Event()
    release_spawn = asyncio.Event()
    reap_entered = asyncio.Event()
    release_reap = asyncio.Event()
    expiry_wake = asyncio.Semaphore(0)
    manifests: list[OverlayLaunchManifest] = []
    children: list[FakeOverlayManagedProcess] = []

    class LateChild(FakeOverlayManagedProcess):
        async def terminate(self) -> None:
            reap_entered.set()
            await release_reap.wait()
            await super().terminate()

    async def spawn(manager: OverlayProcessManager, manifest: OverlayLaunchManifest):
        manifests.append(manifest)
        manifest_path = tmp_path / f"{manifest.overlay_instance_id}.json"
        manifest_path.touch()
        if len(manifests) == 2:
            manager.graceful_shutdown_timeout_s = 0
            spawn_entered.set()
            await release_spawn.wait()
            child = LateChild(overlay_instance_id=manifest.overlay_instance_id)
        else:
            child = FakeOverlayManagedProcess(
                overlay_instance_id=manifest.overlay_instance_id, ready_event_delay_ms=0
            )
        children.append(child)
        return Path("synthetic-overlay.exe"), manifest_path, child

    async def expiry_sleep(_remaining: float) -> None:
        await expiry_wake.acquire()

    monkeypatch.setattr(overlay_app_module, "OVERLAY_TERMINAL_RESTART_BACKOFF_S", 0)
    monkeypatch.setattr(OverlayProcessManager, "_prepare_and_spawn", spawn)
    try:
        await owner.set_enabled(True)
        assert (await owner.wait_start_outcome())["effective_vr_compatibility_mode"] is False
        presenter = sink.overlay_sink
        presenter.sleep = expiry_sleep
        await _emit_owned_caption(presenter, "current before recovery")
        owner.clock.advance(4.0)
        children[0]._exit_future.set_result(15)
        await asyncio.wait_for(spawn_entered.wait(), 2.0)
        assert owner.state == "starting" and owner.auto_restart_scheduled
        retiring = owner.runtime
        manager = retiring.process_manager
        old_start = retiring.start_task
        assert owner.runtime.vr_compatibility_mode is False
        settings.config = replace(settings.config, vr_compatibility_mode=True)

        switch = asyncio.create_task(owner.apply_vr_compatibility_mode(True))
        with pytest.raises(RuntimeError, match="compatibility mode was not applied"):
            await asyncio.wait_for(switch, 1.0)
        assert old_start.cancelled()
        assert owner.state == "failed" and owner.failure_reason == "termination_unconfirmed"
        assert owner.output_snapshot()["effective_vr_compatibility_mode"] is None
        assert owner.output_snapshot()["desired_enabled"] is True
        assert owner.runtime is retiring and retiring.process_manager is manager
        assert not retiring.is_closed and sink.overlay_sink is presenter
        reaper = manager._late_spawn_reaper
        assert reaper is not None and not reaper.done()

        await asyncio.wait_for(owner.set_enabled(True), 1.0)
        assert len(manifests) == 2 and len(children) == 1 and owner.runtime is retiring
        release_spawn.set()
        await asyncio.wait_for(reap_entered.wait(), 1.0)
        assert children[1].returncode is None and not reaper.done()
        await asyncio.wait_for(owner.set_enabled(True), 1.0)
        assert len(manifests) == 2 and owner.runtime is retiring and owner.state == "failed"

        release_reap.set()
        await asyncio.wait_for(asyncio.shield(reaper), 1.0)
        assert children[1].terminated and children[1].returncode == 0
        assert manager.shutdown_receipt()["exit_confirmed"] is True
        assert manager.shutdown_receipt()["reader_cleanup"] == "complete"
        assert not (tmp_path / f"{manifests[1].overlay_instance_id}.json").exists()

        await owner.set_enabled(True)
        active = await owner.wait_start_outcome()
        assert active["effective_vr_compatibility_mode"] is True
        assert retiring.is_closed and retiring.process_manager is None
        assert [manifest.vr_compatibility_mode for manifest in manifests] == [False, False, True]
        assert sink.overlay_sink is presenter
        assert [block.primary_text for block in owner.current_bridge().snapshot().blocks] == [
            "current before recovery"
        ]
        owner.clock.advance(5.0)
        (expiry_task,) = presenter._expiration_tasks.values()
        expiry_wake.release()
        await asyncio.wait_for(asyncio.shield(expiry_task), 1.0)
        assert not owner.current_bridge().snapshot().blocks
        await _emit_owned_caption(presenter, "fresh after the old child was reaped")
        assert [block.primary_text for block in owner.current_bridge().snapshot().blocks] == [
            "fresh after the old child was reaped"
        ]
    finally:
        release_spawn.set()
        release_reap.set()
        current = owner.runtime
        if current is not None and (manager := current.process_manager) is not None:
            if (reaper := manager._late_spawn_reaper) is not None:
                await asyncio.wait_for(asyncio.shield(reaper), 1.0)
            manager.graceful_shutdown_request = None
            if (child := manager._process) is not None and child.returncode is None:
                child._exit_future.set_result(0)
        await owner.close()


@pytest.mark.asyncio
async def test_compatibility_switch_reports_acknowledged_nonzero_exit_before_clean_retry(
    monkeypatch, tmp_path, compatibility_process_owner
) -> None:
    owner, settings, sink = compatibility_process_owner
    manifests: list[OverlayLaunchManifest] = []
    children: list[FakeOverlayManagedProcess] = []

    async def spawn(manager: OverlayProcessManager, manifest: OverlayLaunchManifest):
        child = FakeOverlayManagedProcess(
            overlay_instance_id=manifest.overlay_instance_id, ready_event_delay_ms=0
        )
        manifests.append(manifest)
        children.append(child)

        async def acknowledge_shutdown() -> None:
            await child._events.put(
                {"type": "shutdown_complete", "overlay_instance_id": manifest.overlay_instance_id}
            )
            child._exit_future.set_result(1 if child is children[0] else 0)

        manager.graceful_shutdown_request = acknowledge_shutdown
        manifest_path = tmp_path / f"{manifest.overlay_instance_id}.json"
        manifest_path.touch()
        return Path("synthetic-overlay.exe"), manifest_path, child

    monkeypatch.setattr(OverlayProcessManager, "_prepare_and_spawn", spawn)
    try:
        await owner.set_enabled(True)
        assert (await owner.wait_start_outcome())["effective_vr_compatibility_mode"] is False
        old_runtime = owner.runtime
        manager = old_runtime.process_manager
        presenter = sink.overlay_sink
        await _emit_owned_caption(presenter, "current before nonzero exit")
        settings.config = replace(settings.config, vr_compatibility_mode=True)

        with pytest.raises(RuntimeError, match="compatibility mode was not applied"):
            await owner.apply_vr_compatibility_mode(True)
        status = owner.output_snapshot()
        assert status["lifecycle"] == "failed"
        assert status["failure_reason"] == "runtime_exit_nonzero"
        assert status["desired_enabled"] is True and not status["presentation_ready"]
        assert status["failure_diagnostics"]["code"] == "runtime_exit_nonzero"
        assert owner.runtime is old_runtime and old_runtime.process_manager is manager
        assert len(manifests) == 1 and not children[0].terminated and manager._process is None
        receipt = manager.shutdown_receipt()
        assert receipt["acknowledged"] and receipt["exit_confirmed"]
        assert receipt["exit_code"] == 1 and receipt["reader_cleanup"] == "complete"
        assert not receipt["cleanup_succeeded"]
        assert receipt["terminal_cause"] == "runtime_exit_nonzero"

        await owner.set_enabled(True)
        assert (await owner.wait_start_outcome())["effective_vr_compatibility_mode"] is True
        assert old_runtime.is_closed and old_runtime.process_manager is None
        assert manager.shutdown_receipt()["terminal_cause"] == "runtime_exit_nonzero"
        assert manager.stop_failure_reason is None
        assert [manifest.vr_compatibility_mode for manifest in manifests] == [False, True]
        assert sink.overlay_sink is presenter
        assert [block.primary_text for block in owner.current_bridge().snapshot().blocks] == [
            "current before nonzero exit"
        ]
        owner.clock.advance(9.0)
        await _emit_owned_caption(presenter, "fresh after clean retry")
        assert [block.primary_text for block in owner.current_bridge().snapshot().blocks] == [
            "fresh after clean retry"
        ]
    finally:
        await owner.close()


@pytest.mark.parametrize("phase", ["backoff", "teardown"])
async def test_off_drains_recovery_without_late_respawn(monkeypatch, phase: str) -> None:
    owner = make_owner(Recorder())
    runtime = owner.new_runtime()
    runtime.adopt_presenter(OverlayPresenter(calibration=OverlayCalibration(), clock=owner.clock))
    reached = asyncio.Event()
    stop_calls = 0
    starts = []

    async def stop() -> None:
        nonlocal stop_calls
        stop_calls += 1
        if phase == "teardown" and stop_calls == 1:
            reached.set()
            await asyncio.Event().wait()

    async def unexpected_start(self, replacement) -> None:
        starts.append(replacement)

    def state_changed(state, _reason) -> None:
        if phase == "backoff" and state == "starting":
            reached.set()

    owner.state_sink = state_changed
    monkeypatch.setattr(OverlayApplicationOwner, "run_start", unexpected_start)
    manager = SimpleNamespace(
        state="failed",
        restart_scheduled=True,
        failure_reason="render_failed",
        restart_refill_ready=False,
        stop=stop,
    )
    runtime.attach_process_manager(manager)
    owner.state = "connected"
    monitor = asyncio.create_task(_noop_async())
    watcher = runtime.create_monitor_task(owner.watch_runtime(manager, monitor, runtime=runtime))
    await asyncio.wait_for(reached.wait(), 2.0)
    recovery = owner._recovery_task
    assert recovery is not None
    await asyncio.wait_for(owner.set_enabled(False), 2.0)
    assert owner.state == "off"
    assert owner._recovery_task is None
    assert recovery.done()
    assert watcher.done()
    assert runtime.is_closed
    assert runtime.child_task_names == ()
    assert starts == []


async def test_stale_recovery_cannot_replace_new_generation(monkeypatch) -> None:
    owner = make_owner(Recorder())
    old_runtime = owner.new_runtime()
    reached = asyncio.Event()
    owner.state_sink = lambda state, _reason: reached.set() if state == "starting" else None
    manager = SimpleNamespace(
        state="failed",
        restart_scheduled=True,
        failure_reason="render_failed",
        restart_refill_ready=False,
    )
    old_runtime.attach_process_manager(manager)
    owner.state = "connected"
    transition = RecordingStartTransition()
    owner._transition_owner = cast(object, transition)
    monitor = asyncio.create_task(_noop_async())
    old_runtime.create_monitor_task(owner.watch_runtime(manager, monitor, runtime=old_runtime))
    await asyncio.wait_for(reached.wait(), 2.0)
    recovery = owner._recovery_task
    replacement = owner.new_runtime()
    owner.mark_connected()
    await asyncio.wait_for(recovery, 2.0)
    assert owner.runtime is replacement
    assert owner.state == "connected"
    assert transition.calls == 0
    await old_runtime.close(preserve_presenter_state=False)


@pytest.mark.parametrize("cleanup_action", ["finish", "off", "fail"])
async def test_desktop_fallback_starts_while_retired_vr_cleanup_is_blocked(
    monkeypatch, cleanup_action: str
) -> None:
    owner = make_owner(Recorder())
    old_runtime = owner.new_runtime()
    old_runtime.set_overlay_instance_id("failed-vr")
    presenter = OverlayPresenter(calibration=OverlayCalibration(), clock=owner.clock)
    old_runtime.adopt_presenter(presenter)
    adapter = OverlayEventAdapter(clock=owner.clock)
    await presenter.emit(
        adapter.transcript_final(
            Transcript(
                utterance_id=uuid4(),
                channel="self",
                text="caption survives fallback",
                is_final=True,
                created_at=0.0,
            ),
            source_language="en",
            target_language="ko",
        )
    )
    output = SimpleNamespace(overlay_sink=presenter)

    async def replace_sink(sink, *, expected_current=None, require_match=False):
        if require_match and output.overlay_sink is not expected_current:
            return False
        output.overlay_sink = sink
        return True

    output.replace_overlay_sink = replace_sink
    output.reset_overlay_preview = _noop_async
    owner.output_provider = lambda: output
    cleanup_entered = asyncio.Event()
    release_cleanup = asyncio.Event()
    fail_cleanup = cleanup_action == "fail"

    async def stop_vr() -> None:
        nonlocal fail_cleanup
        cleanup_entered.set()
        await release_cleanup.wait()
        if fail_cleanup:
            fail_cleanup = False
            raise RuntimeError("retired process cleanup failed")

    old_runtime.attach_process_manager(SimpleNamespace(stop=stop_vr))
    owner.state = "starting"
    owner.active_target = "steamvr"
    connected = asyncio.Event()

    async def start_desktop(self, runtime) -> None:
        assert self.active_target == "desktop"
        await presenter.begin_runtime_epoch()
        await replace_sink(runtime.presenter)
        self.mark_connected()
        connected.set()

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", start_desktop)
    stop_task = None
    try:
        await asyncio.wait_for(owner.handle_start_failure("steamvr_not_running"), timeout=1.0)
        await asyncio.wait_for(connected.wait(), timeout=1.0)
        await asyncio.wait_for(cleanup_entered.wait(), timeout=1.0)
        assert not release_cleanup.is_set()
        assert owner.state == "connected"
        assert output.overlay_sink is presenter
        assert presenter.snapshot().blocks[0].primary_text == "caption survives fallback"
        assert old_runtime.current_presenter_for_ingress() is None
        assert not old_runtime.is_current_instance_id("failed-vr")
        reapers = tuple(owner._retired_runtimes.values())
        assert all(not task.done() for task in reapers)
        if cleanup_action == "off":
            stop_task = asyncio.create_task(owner.set_enabled(False))
            await asyncio.wait_for(asyncio.shield(stop_task), timeout=1.0)
            assert owner.state == "off"
            assert old_runtime.has_resources()
            assert owner._retired_runtimes
        release_cleanup.set()
        await asyncio.wait_for(asyncio.gather(*reapers), timeout=1.0)
        if stop_task is not None:
            await asyncio.wait_for(stop_task, timeout=1.0)
            assert owner.state == "off"
            assert output.overlay_sink is None
        else:
            assert owner.state == "connected"
            assert output.overlay_sink is presenter
            assert presenter.snapshot().blocks[0].primary_text == "caption survives fallback"
        if cleanup_action == "fail":
            assert owner._retired_runtimes
            await owner.set_enabled(False)
            assert owner.state == "off"
            await owner.close()
        assert not owner._retired_runtimes
        assert not old_runtime.has_resources()
    finally:
        release_cleanup.set()
        if stop_task is not None:
            await stop_task
        await owner.close()


@pytest.mark.parametrize("enable_again", [False, True])
async def test_latest_toggle_during_fallback_retirement_wins(
    monkeypatch, enable_again: bool
) -> None:
    owner = make_owner(Recorder())
    runtime = owner.new_runtime()
    runtime.set_overlay_instance_id("retiring-vr")
    presenter = OverlayPresenter(calibration=OverlayCalibration(), clock=owner.clock)
    runtime.adopt_presenter(presenter)
    output = SimpleNamespace(overlay_sink=presenter)
    detach_entered = asyncio.Event()
    detach_cancelled = asyncio.Event()
    release_cancellation = asyncio.Event()
    block_detach = True

    async def replace_sink(sink, *, expected_current=None, require_match=False):
        nonlocal block_detach
        if block_detach:
            block_detach = False
            detach_entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                detach_cancelled.set()
                await release_cancellation.wait()
        if require_match and output.overlay_sink is not expected_current:
            return False
        output.overlay_sink = sink
        return True

    output.replace_overlay_sink = replace_sink
    output.reset_overlay_preview = _noop_async
    owner.output_provider = lambda: output
    owner.state = "starting"
    owner.active_target = "steamvr"
    starts = []

    async def start_desktop(self, replacement) -> None:
        starts.append(replacement)

    monkeypatch.setattr(OverlayApplicationOwner, "run_start", start_desktop)
    toggles = []
    try:
        await asyncio.wait_for(owner.handle_start_failure("steamvr_not_running"), timeout=1.0)
        await asyncio.wait_for(detach_entered.wait(), timeout=1.0)
        toggles.append(asyncio.create_task(owner.set_enabled(False)))
        await asyncio.wait_for(detach_cancelled.wait(), timeout=1)
        if enable_again:
            toggles.append(asyncio.create_task(owner.set_enabled(True)))
            await asyncio.sleep(0)
        release_cancellation.set()
        await asyncio.wait_for(asyncio.gather(*toggles), timeout=1)
        if enable_again:
            assert starts == [owner.runtime]
            assert owner.runtime is not runtime
            assert owner.active_target == "steamvr"
        else:
            assert owner.state == "off"
            assert output.overlay_sink is None
            assert not starts
        assert not runtime.has_resources()
        assert not owner._retired_runtimes
    finally:
        release_cancellation.set()
        await asyncio.gather(*toggles, return_exceptions=True)
        await owner.close()


@pytest.mark.parametrize("reason", ["runtime_quit", "driver_requested_quit"])
async def test_runtime_stop_publishes_normal_off_preserving_vr_and_independent_peer(reason):
    recorder = Recorder()
    recorder.peer_effective_enabled = True
    owner = make_owner(recorder)
    runtime = owner.new_runtime()
    runtime.adopt_presenter(OverlayPresenter(calibration=OverlayCalibration(), clock=owner.clock))
    stopped = 0

    async def stop():
        nonlocal stopped
        stopped += 1

    manager = SimpleNamespace(
        state="off",
        runtime_stop_completed=True,
        runtime_stop_reason=reason,
        failure_reason=None,
        restart_scheduled=False,
        stop=stop,
    )
    runtime.attach_process_manager(manager)
    owner.state = "connected"
    owner.active_target = "steamvr"
    owner.failure_reason = "render_failed"
    monitor = asyncio.create_task(_noop_async())
    watcher = runtime.create_monitor_task(owner.watch_runtime(manager, monitor, runtime=runtime))
    await watcher
    completion = owner._recovery_task
    assert completion is not None
    await asyncio.wait_for(completion, 2)
    assert runtime.is_closed
    assert runtime.child_task_names == ()
    assert stopped == 1
    assert owner.state == "off"
    assert owner.state_provider().overlay_intent_enabled is False
    assert owner.state_provider().configured_target == "steamvr"
    assert owner.failure_reason is None
    assert owner.auto_restart_scheduled is False
    assert owner.snapshot.fallback_active is False
    assert owner.snapshot.recovery_active is False
    assert recorder.states[-1] == ("off", None)
    assert recorder.peer_snapshot().desired_active is True
    assert recorder.peer_snapshot().effective_enabled is True
    assert owner.translation_enabled_provider() is True


@pytest.mark.parametrize("newer_intent", ["enable", "off", "shutdown", "replacement"])
async def test_normal_stop_completion_cannot_override_newer_intent(monkeypatch, newer_intent):
    owner = make_owner(Recorder())
    runtime = owner.new_runtime()
    manager = SimpleNamespace(
        state="off",
        runtime_stop_completed=True,
        runtime_stop_reason="runtime_quit",
        failure_reason=None,
        restart_scheduled=False,
        stop=_noop_async,
    )
    runtime.attach_process_manager(manager)
    owner.state = "connected"
    gate = asyncio.Event()
    watcher = runtime.create_monitor_task(gate.wait())
    completion = asyncio.create_task(
        owner._handle_runtime_stop(manager, runtime, watcher, owner._intent_generation)
    )
    await asyncio.sleep(0)
    if newer_intent == "replacement":
        replacement = owner.new_runtime()
        owner.mark_connected()
    elif newer_intent == "shutdown":
        await owner.close()
    elif newer_intent == "off":
        await owner.set_enabled(False)
    else:

        async def start_new(self, replacement):
            self.mark_connected()

        monkeypatch.setattr(OverlayApplicationOwner, "run_start", start_new)
        await owner.set_enabled(True)
        replacement = owner.runtime
        if replacement is not None and replacement.start_task is not None:
            await replacement.start_task
    gate.set()
    await asyncio.gather(completion, return_exceptions=True)
    if newer_intent in {"enable", "replacement"}:
        assert owner.runtime is replacement
        assert owner.state == "connected"
        assert owner.state_provider().overlay_intent_enabled is True
        assert replacement is not runtime
    else:
        assert owner.state == "off"
    await runtime.close(preserve_presenter_state=False)
    await owner.close()


async def test_runtime_stop_keeps_active_peer_capture_independent():
    harness = PeerOverlayHarness()
    await harness.activate_peer()
    harness.capture_runtime.activate_capture()
    harness.peer.sync_effective_flags()
    harness.overlay.mark_connected()
    runtime = harness.overlay.new_runtime()
    manager = SimpleNamespace(
        state="off",
        runtime_stop_completed=True,
        runtime_stop_reason="runtime_quit",
        failure_reason=None,
        restart_scheduled=False,
        stop=_noop_async,
    )
    runtime.attach_process_manager(manager)
    monitor = asyncio.create_task(_noop_async())
    watcher = runtime.create_monitor_task(
        harness.overlay.watch_runtime(manager, monitor, runtime=runtime)
    )
    await watcher
    completion = harness.overlay._recovery_task
    assert completion is not None
    await completion
    assert harness.overlay.state == "off"
    assert harness.overlay_intent_enabled is False
    assert harness.peer.snapshot().intent_enabled is True
    assert harness.peer.snapshot().desired_active is True
    assert harness.peer.snapshot().effective_enabled is True
    assert harness.capture_runtime.snapshot.effective_active is True
    assert harness.capture_runtime.close_calls == 0
    assert all(desired for desired, _mode in harness.capture_runtime.policy_calls)
    await harness.peer.close()


@pytest.mark.parametrize("action", ["enable", "off", "shutdown"])
async def test_new_intent_during_normal_stop_cleanup_owns_settlement(monkeypatch, action):
    owner = make_owner(Recorder())
    runtime = owner.new_runtime()
    reached = asyncio.Event()
    stop_calls = 0

    async def stop():
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            reached.set()
            await asyncio.Event().wait()

    manager = SimpleNamespace(
        state="off",
        runtime_stop_completed=True,
        runtime_stop_reason="runtime_quit",
        failure_reason=None,
        restart_scheduled=False,
        stop=stop,
    )
    runtime.attach_process_manager(manager)
    owner.state = "connected"
    monitor = asyncio.create_task(_noop_async())
    runtime.create_monitor_task(owner.watch_runtime(manager, monitor, runtime=runtime))
    await asyncio.wait_for(reached.wait(), 2)
    completion = owner._recovery_task
    assert completion is not None
    if action == "enable":

        async def start_new(self, replacement):
            self.mark_connected()

        monkeypatch.setattr(OverlayApplicationOwner, "run_start", start_new)
        await asyncio.wait_for(owner.set_enabled(True), 2)
        replacement = owner.runtime
        assert replacement is not runtime
        if replacement is not None and replacement.start_task is not None:
            await replacement.start_task
        assert owner.state == "connected"
        assert owner.state_provider().overlay_intent_enabled is True
    elif action == "off":
        await asyncio.wait_for(owner.set_enabled(False), 2)
        assert owner.state == "off"
        assert owner.state_provider().overlay_intent_enabled is False
    else:
        await asyncio.wait_for(owner.close(), 2)
        assert owner.state == "off"
    assert completion.done()
    assert runtime.is_closed
    assert runtime.child_task_names == ()
    await owner.close()


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_start_outcome_waits_through_normal_stop_application_cleanup(cleanup_fails):
    owner = make_owner(Recorder())
    runtime = owner.new_runtime()
    reached = asyncio.Event()
    release = asyncio.Event()

    async def stop():
        reached.set()
        await release.wait()
        if cleanup_fails:
            raise RuntimeError("synthetic process cleanup failure")

    manager = SimpleNamespace(
        state="off",
        runtime_stop_completed=True,
        runtime_stop_reason="runtime_quit",
        failure_reason=None,
        restart_scheduled=False,
        stop=stop,
    )
    runtime.attach_process_manager(manager)
    owner.state = "starting"
    completed = asyncio.get_running_loop().create_future()
    completed.set_result(None)
    watcher = runtime.create_monitor_task(owner.watch_runtime(manager, completed, runtime=runtime))
    waiting = asyncio.create_task(owner.wait_start_outcome())
    await asyncio.wait_for(reached.wait(), 2)
    assert owner.state == "stopping"
    assert not waiting.done()
    release.set()
    outcome = await asyncio.wait_for(waiting, 2)
    assert watcher.done()
    assert outcome["lifecycle"] == ("failed" if cleanup_fails else "off")
    assert outcome["desired_enabled"] is False
    assert outcome["auto_restart_scheduled"] is False
    assert outcome["fallback_active"] is False
    if cleanup_fails:
        assert outcome["failure_reason"] is not None
        assert runtime.is_closed is False
    else:
        assert outcome["failure_reason"] is None
        assert runtime.is_closed
    await owner.close()
