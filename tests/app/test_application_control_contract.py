from __future__ import annotations

import asyncio
import json
import logging
import socket
import sys
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from puripuly_heart.app.adapters.ui_runtime import UiManagedRuntimeAdapter
from puripuly_heart.app.services.application_control import ApplicationControlOwner
from puripuly_heart.app.services.application_control_events import ControlEvents
from puripuly_heart.app.services.capture.peer_capture_target_application import (
    PeerCaptureTargetUnavailable,
)
from puripuly_heart.app.services.managed.managed_auth import (
    ManagedAuthExecutionResult,
    ManagedAuthOwner,
    ManagedAuthState,
)
from puripuly_heart.app.services.overlay import overlay_application as overlay_app_module
from puripuly_heart.app.services.overlay.overlay_application import OverlayApplicationOwner
from puripuly_heart.app.services.settings.settings_transaction_result import (
    SettingsTransactionResultOwner,
)
from puripuly_heart.app.wiring import wiring_audio_test, wiring_runtime_pipeline
from puripuly_heart.composition import application_runtime
from puripuly_heart.composition.headless_application import (
    HeadlessApplicationPresentation,
    compose_headless_application,
)
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    PhotoIntent,
    SecretsIntent,
    STTIntent,
)
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.core.asr_worker import ASRWorkerDevice
from puripuly_heart.core.audio.format import AudioFrameF32
from puripuly_heart.core.audio.source import (
    MicrophoneTestRouteObservation,
    SelfMicCaptureChannelDecision,
    SoundDeviceInputMetadata,
)
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE, exception_diagnostics
from puripuly_heart.core.http_extensions import http_extension_secret_key
from puripuly_heart.core.messages import TransactionResult
from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.manifest import OverlayLaunchManifest
from puripuly_heart.core.overlay.process import DefaultOverlayProcessRunner
from puripuly_heart.core.peer_capture import (
    PeerCaptureResolvedTarget,
    PeerCaptureTargetResolution,
    PeerCaptureTargetStatus,
)
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore
from puripuly_heart.core.voice_input import VoiceInputRuntime
from puripuly_heart.core.vrchat_scene_service import VrchatSceneService
from puripuly_heart.domain.events import (
    SelfTurnPresentation,
    SelfTurnTargetPresentation,
    UIEvent,
    UIEventType,
)
from puripuly_heart.domain.models import Transcript, Translation
from tests.app.test_overlay_process_manager import FakeOverlayManagedProcess
from tests.helpers.scoped_provider_sessions import _deepgram_result
from tests.providers.test_deepgram_reuse import _InstalledSdkWire


def isolated_settings(path, *, osc=None, stt=None, photo=None):
    settings = AppSettingsVNext()
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            secrets=SecretsIntent(backend="encrypted_file", encrypted_file_path="secrets.json"),
            osc=osc if osc is not None else replace(settings.intent.osc, connection_mode="off"),
            stt=stt if stt is not None else settings.intent.stt,
            photo=photo if photo is not None else settings.intent.photo,
            telemetry=replace(settings.intent.telemetry, enabled=False),
        ),
    )
    path.write_text(json.dumps(to_dict(settings)), encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows control instance lease")
@pytest.mark.asyncio
async def test_failed_shared_control_publication_holds_settings_until_osc_receiver_retires(
    tmp_path, monkeypatch
):
    from puripuly_heart.app.services.osc.control_runtime import OscControlIntegrationOwner
    from puripuly_heart.cli.host import HostedApplication
    from puripuly_heart.cli.transport import request
    from puripuly_heart.config.settings_vnext.schema import OscIntent
    from puripuly_heart.core.control_instance import InstanceAlreadyRunning, acquire, discover

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    settings = tmp_path / "settings.json"
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sink,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reservation,
    ):
        sink.bind(("127.0.0.1", 0))
        reservation.bind(("127.0.0.1", 0))
        send_port = sink.getsockname()[1]
        receive_port = reservation.getsockname()[1]
        address = ("127.0.0.1", receive_port)
        isolated_settings(
            settings,
            osc=OscIntent(
                connection_mode="manual",
                port=send_port,
                send_port=send_port,
                receive_port=receive_port,
            ),
        )
        reservation.close()

        draining = asyncio.Event()
        release_receiver = asyncio.Event()
        close_osc = OscControlIntegrationOwner.close

        async def hold_receiver(owner):
            draining.set()
            await release_receiver.wait()
            await close_osc(owner)

        monkeypatch.setattr(OscControlIntegrationOwner, "close", hold_receiver)
        with acquire(settings) as lease:
            host = HostedApplication(compose_headless_application(settings), lease)
            publish = lease.publish
            failure = OSError("synthetic error after writing the discovery record")
            reported = []

            def interrupted_publish(**endpoint):
                publish(**endpoint)
                raise failure

            monkeypatch.setattr(lease, "publish", interrupted_publish)
            start = asyncio.create_task(host.start(report_failure=reported.append))
            try:
                await asyncio.wait_for(draining.wait(), timeout=5)
                assert reported == [failure]
                assert discover(settings) is None
                assert not start.done()
                with pytest.raises(InstanceAlreadyRunning):
                    with acquire(settings):
                        pass
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as contender:
                    with pytest.raises(OSError):
                        contender.bind(address)
                release_receiver.set()
                with pytest.raises(OSError) as caught:
                    await asyncio.wait_for(start, timeout=5)
                assert caught.value is failure
                with acquire(settings) as replacement_lease:
                    replacement = HostedApplication(
                        compose_headless_application(settings), replacement_lease
                    )
                    try:
                        await replacement.start()
                        endpoint = discover(settings)
                        assert endpoint is not None
                        assert endpoint.instance_id != host.instance_id
                        status = await request(
                            endpoint, "query", {"name": "app.status", "values": {}}
                        )
                        assert status["instance_id"] == replacement.instance_id
                        osc = await request(endpoint, "query", {"name": "osc.status", "values": {}})
                        assert osc["ports"] == [send_port, receive_port]
                    finally:
                        await replacement.close()
            finally:
                release_receiver.set()
                await asyncio.gather(start, return_exceptions=True)
                await host.close()

        assert discover(settings) is None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as contender:
            contender.bind(address)


@pytest.mark.asyncio
async def test_voice_input_failure_is_not_activation_and_invalid_edits_preserve_other_domains(
    tmp_path, monkeypatch, memory_osc_transports
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    voice_input = VoiceInputRuntime()
    presentation = HeadlessApplicationPresentation()
    app = application_runtime.compose_application_runtime(
        presentation=presentation, config_path=path, voice_input=voice_input
    )
    presentation.application = app
    try:
        await app.start()
        control = app.control()
        control.bind_instance("voice-input-control")
        resources = ("settings.current", "capture.channels", "overlay.status", "photo.status")
        before = [await control.query(name, {}) for name in resources]

        async def set_input(arguments):
            accepted = await control.submit("voice_input.set", arguments, request_id=uuid4().hex)
            result = await control.wait(accepted["operation_id"], timeout=5)
            assert result["terminal"] is True
            return result

        initial = await control.query("voice_input.status", {})
        assert initial["enabled"] is False and initial["worker_running"] is False
        for invalid in (
            {"enabled": 1},
            {"enabled": True, "hand": []},
            {"enabled": True, "ready": True},
            {"hand": "left"},
        ):
            assert (await set_input(invalid))["status"] == "rejected"
        assert await control.query("voice_input.status", {}) == initial

        with monkeypatch.context() as stage:
            stage.setenv("PURIPULY_HEART_NATIVE_RESOURCE_ROOT", str(tmp_path / "no-assets"))
            failed = await set_input({"enabled": True})
        assert failed["status"] == "failed"
        attempted = failed["voice_input"]
        assert attempted["enabled"] is True and attempted["hand"] == "left"
        assert attempted["worker_running"] is False and attempted["ready"] is False
        assert attempted["reason"] == "actions_missing"
        assert (await control.query("voice_input.status", {}))["session"] == attempted["session"]
        disabled = await set_input({"enabled": False})
        assert disabled["status"] == "applied"
        assert disabled["voice_input"]["enabled"] is False
        assert disabled["voice_input"]["session"] is None
        after = [await control.query(name, {}) for name in resources]
        assert after[0]["revision"] > before[0]["revision"]
        assert [{**item, "revision": None} for item in after] == [
            {**item, "revision": None} for item in before
        ]
    finally:
        await app.stop()
    with monkeypatch.context() as stage:
        stage.setenv("PURIPULY_HEART_NATIVE_RESOURCE_ROOT", str(tmp_path / "no-assets"))
        with pytest.raises(RuntimeError, match="closed"):
            await voice_input.configure(enabled=True)


class ObservedLock(asyncio.Lock):
    def __init__(self):
        super().__init__()
        self.waiters = asyncio.Queue()

    async def acquire(self):
        if self.locked():
            self.waiters.put_nowait(asyncio.current_task())
        return await super().acquire()


@pytest.mark.asyncio
async def test_native_osc_discovery_retry_uses_owner_without_settings_or_remote_success(
    tmp_path, monkeypatch, memory_osc_transports
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    service = memory_osc_transports.service
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("osc-retry-control")
        osc = app._runtime_shutdown.vrc_mic_sync()
        assert osc is not None
        configured = await control.submit(
            "settings.apply",
            {"changes": {"osc.connection": {"mode": "automatic", "receive_port": 19001}}},
            request_id="osc-auto-config",
        )
        assert (await control.wait(configured["operation_id"], timeout=5))["status"] == "applied"
        await osc.wait_automatic_query_start()
        failed = (await control.query("osc.status", {}))["output"]
        assert failed["query_failure"] == "oscquery_unavailable"
        assert failed["local_availability"] == "available"
        before = await control.query("settings.current", {})
        assert osc._receiver_owner is memory_osc_transports.receiver
        assert osc.query_runtime.service is service
        assert control.pipeline.sender in memory_osc_transports.senders
        chatboxes = list(control.pipeline.sender.chatboxes)
        persisted = path.read_bytes()
        assert control.capabilities()["commands"]["osc.discovery.retry"]["arguments"] == {}
        invalid = await control.submit(
            "osc.discovery.retry",
            {"send_port": 19000},
            request_id="osc-retry-invalid",
        )
        assert (await control.wait(invalid["operation_id"], timeout=5))["status"] == "rejected"
        assert service.started == 1
        service.fail_discovery = False
        service.block_discovery = True
        accepted = await control.submit("osc.discovery.retry", {}, request_id="osc-retry")
        await asyncio.wait_for(service.discovery_started.wait(), timeout=5)
        pending = await control.wait(accepted["operation_id"], timeout=0)
        assert pending["terminal"] is False
        service.discovery_gate.set()
        result = await control.wait(accepted["operation_id"], timeout=5)
        assert result["status"] == "applied"
        assert result["terminal"] is True
        assert result["retry_started"] is True
        assert result["effect"] == "discovery_target_applied"
        assert result["output"]["query_service_started"] is True
        assert result["output"]["remote_delivery"] == "unacknowledged"
        recovered = (await control.query("osc.status", {}))["output"]
        assert recovered["query_service_started"] is True
        assert recovered["discovered_remote_present"] is True
        assert recovered["query_failure"] is None
        assert recovered["effective_send_port"] == 19000
        assert recovered["remote_delivery"] == "unacknowledged"
        after = await control.query("settings.current", {})
        assert after["settings"] == before["settings"]
        assert after["revision"] == before["revision"] == result["revision"]
        assert path.read_bytes() == persisted
        assert control.pipeline.sender.chatboxes == chatboxes
        healthy = await control.submit("osc.discovery.retry", {}, request_id="osc-retry-healthy")
        rejected = await control.wait(healthy["operation_id"], timeout=5)
        assert rejected["status"] == "applied"
        assert rejected["retry_started"] is True
        assert rejected["effect"] == "discovery_target_applied"
        assert service.started == 2
    finally:
        service.discovery_gate.set()
        await app.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("retry", "manual", "off", "same_off"))
@pytest.mark.parametrize("packet_kind", ("settings", "runtime"))
async def test_shared_osc_configuration_orders_queued_packets_without_lock_cycle_or_stale_mutation(
    tmp_path, monkeypatch, memory_osc_transports, operation, packet_kind
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    service = memory_osc_transports.service
    tasks = []
    held = False
    lock = None
    try:
        await app.start()
        control = app.control()
        control.bind_instance("osc-lock-order")
        osc = app._runtime_shutdown.vrc_mic_sync()
        assert osc is not None
        configured = await control.submit(
            "settings.apply",
            {"changes": {"osc.connection": {"mode": "automatic", "receive_port": 19001}}},
            request_id="osc-lock-order-config",
        )
        assert (await control.wait(configured["operation_id"], timeout=5))["status"] == "applied"
        await osc.wait_automatic_query_start()
        assert osc.output_snapshot()["query_failure"] == "oscquery_unavailable"
        before = (await control.query("settings.current", {}))["settings"]["intent"]["osc"]
        requested_source = not before["chatbox_include_source"]
        runtime_calls = []
        original_translation = type(app._input_runtime).set_translation_enabled

        async def record_translation(runtime, enabled, **arguments):
            runtime_calls.append(enabled)
            return await original_translation(runtime, enabled, **arguments)

        monkeypatch.setattr(type(app._input_runtime), "set_translation_enabled", record_translation)
        lock = ObservedLock()
        control._resource_lock = lock
        await lock.acquire()
        held = True
        if operation == "retry":
            service.fail_discovery = False
            command, arguments = "osc.discovery.retry", {}
        else:
            connection = {
                "mode": "manual" if operation == "manual" else "off",
                "receive_port": 19003 if operation == "manual" else before["receive_port"],
            }
            if operation == "manual":
                connection["send_port"] = 19002
            command, arguments = "settings.apply", {"changes": {"osc.connection": connection}}
        if operation == "same_off":
            first_off = await control.submit(
                command, arguments, request_id="osc-lock-order-first-off"
            )
            first_task = control._operations[first_off["operation_id"]].task
            tasks.append(first_task)
            assert await asyncio.wait_for(lock.waiters.get(), timeout=5) is first_task
        submitted = await control.submit(command, arguments, request_id="osc-lock-order-operation")
        operation_task = control._operations[submitted["operation_id"]].task
        tasks.append(operation_task)
        assert await asyncio.wait_for(lock.waiters.get(), timeout=5) is operation_task
        address, value = (
            ("/avatar/parameters/PuriPuly_ChatboxSource", requested_source)
            if packet_kind == "settings"
            else ("/avatar/parameters/PuriPuly_Trans", False)
        )
        if packet_kind == "runtime":
            osc._peer_comparison.pop("PuriPuly_Trans", None)
        packet = asyncio.create_task(osc.router.dispatch_packet(address, value))
        tasks.append(packet)
        await asyncio.wait_for(lock.waiters.get(), timeout=5)
        assert packet in osc.router._active_invocation_tasks
        following = None
        if packet_kind == "settings":
            following = asyncio.create_task(osc.router.dispatch_packet(address, value))
            tasks.append(following)
            await asyncio.sleep(0)
            assert following not in osc.router._active_invocation_tasks
            assert len(osc.router._unsettled_commands) == 2
        lock.release()
        held = False
        result, packet_result = await asyncio.wait_for(
            asyncio.gather(control.wait(submitted["operation_id"], timeout=5), packet),
            timeout=5,
        )
        assert result["terminal"] is True
        assert result["status"] == "applied"
        fenced = operation in {"off", "same_off"}
        assert packet_result.applied is (not fenced)
        assert packet_result.error == ("router_disabled" if fenced else None)
        if following is not None:
            following_result = await asyncio.wait_for(following, timeout=5)
            assert following_result.applied is (not fenced)
            assert following_result.error == ("router_disabled" if fenced else None)
        after = (await control.query("settings.current", {}))["settings"]["intent"]["osc"]
        expected_source = (
            requested_source
            if packet_kind == "settings" and not fenced
            else before["chatbox_include_source"]
        )
        assert after["chatbox_include_source"] is expected_source
        assert runtime_calls == ([False] if packet_kind == "runtime" and not fenced else [])
        assert after["connection_mode"] == (
            "automatic" if operation == "retry" else "manual" if operation == "manual" else "off"
        )
        assert after["send_port"] == (19002 if operation == "manual" else before["send_port"])
        assert after["receive_port"] == (19003 if operation == "manual" else before["receive_port"])
        assert osc._receiver_owner is memory_osc_transports.receiver
        assert osc.query_runtime.service is service
        assert control.pipeline.sender in memory_osc_transports.senders
        assert osc.output_snapshot()["remote_delivery"] == "unacknowledged"
    finally:
        if held:
            lock.release()
        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(task for task in tasks if task is not None), return_exceptions=True)
        service.discovery_gate.set()
        await app.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("retry", "off"))
async def test_shared_osc_configuration_waits_for_started_runtime_stop_without_resource_lock_cycle(
    tmp_path, monkeypatch, memory_osc_transports, operation
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    service = memory_osc_transports.service
    entered = asyncio.Event()
    release = asyncio.Event()
    trace = []
    tasks = []
    held = False
    lock = None
    try:
        await app.start()
        control = app.control()
        control.bind_instance("osc-started-stop-order")
        osc = app._runtime_shutdown.vrc_mic_sync()
        configured = await control.submit(
            "settings.apply",
            {"changes": {"osc.connection": {"mode": "automatic", "receive_port": 19001}}},
            request_id="osc-started-stop-config",
        )
        assert (await control.wait(configured["operation_id"], timeout=5))["status"] == "applied"
        await osc.wait_automatic_query_start()
        original_stop = type(app._input_runtime).set_stt_enabled

        async def held_stop(runtime, enabled):
            assert enabled is False
            trace.append("runtime_entered")
            entered.set()
            await release.wait()
            result = await original_stop(runtime, enabled)
            trace.append("runtime_settled")
            return result

        monkeypatch.setattr(type(app._input_runtime), "set_stt_enabled", held_stop)
        lock = ObservedLock()
        control._resource_lock = lock
        await lock.acquire()
        held = True
        service.fail_discovery = False
        command, arguments = (
            ("osc.discovery.retry", {})
            if operation == "retry"
            else (
                "settings.apply",
                {"changes": {"osc.connection": {"mode": "off", "receive_port": 19001}}},
            )
        )
        submitted = await control.submit(
            command, arguments, request_id="osc-started-stop-operation"
        )
        operation_task = control._operations[submitted["operation_id"]].task
        tasks.append(operation_task)
        assert await asyncio.wait_for(lock.waiters.get(), timeout=5) is operation_task
        osc._peer_comparison.pop("PuriPuly_Talk", None)
        packet = asyncio.create_task(
            osc.router.dispatch_packet("/avatar/parameters/PuriPuly_Talk", False)
        )
        tasks.append(packet)
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert control._lock_owner is packet
        assert lock.waiters.empty()
        lock.release()
        held = False
        await asyncio.sleep(0)
        assert not operation_task.done()
        assert not osc._connection_lock.locked()
        release.set()
        result, packet_result = await asyncio.wait_for(
            asyncio.gather(control.wait(submitted["operation_id"], timeout=5), packet),
            timeout=5,
        )
        trace.append("configuration_acknowledged")
        assert trace == ["runtime_entered", "runtime_settled", "configuration_acknowledged"]
        assert result["status"] == "applied"
        assert result["terminal"] is True
        if operation == "retry":
            assert packet_result.applied is True
        elif not packet_result.applied:
            assert packet_result.error == "router_disabled"
        assert osc.output_snapshot()["remote_delivery"] == "unacknowledged"
    finally:
        release.set()
        if held:
            lock.release()
        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(task for task in tasks if task is not None), return_exceptions=True)
        await app.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", ("stop_ingress", "close"))
@pytest.mark.parametrize("packet_kind", ("settings", "runtime"))
async def test_shared_osc_lifecycle_fences_waiting_mutations_before_execution(
    tmp_path, monkeypatch, memory_osc_transports, lifecycle, packet_kind
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    tasks = []
    held = False
    lock = None
    try:
        await app.start()
        control = app.control()
        control.bind_instance("osc-lifecycle-order")
        osc = app._runtime_shutdown.vrc_mic_sync()
        configured = await control.submit(
            "settings.apply",
            {"changes": {"osc.connection": {"mode": "automatic", "receive_port": 19001}}},
            request_id="osc-lifecycle-config",
        )
        assert (await control.wait(configured["operation_id"], timeout=5))["status"] == "applied"
        await osc.wait_automatic_query_start()
        before = await control.query("settings.current", {})
        runtime_calls = []
        original_translation = type(app._input_runtime).set_translation_enabled

        async def record_translation(runtime, enabled, **arguments):
            runtime_calls.append(enabled)
            return await original_translation(runtime, enabled, **arguments)

        monkeypatch.setattr(type(app._input_runtime), "set_translation_enabled", record_translation)
        lock = ObservedLock()
        control._resource_lock = lock
        await lock.acquire()
        held = True
        address, value = (
            (
                "/avatar/parameters/PuriPuly_ChatboxSource",
                not before["settings"]["intent"]["osc"]["chatbox_include_source"],
            )
            if packet_kind == "settings"
            else ("/avatar/parameters/PuriPuly_Trans", False)
        )
        if packet_kind == "runtime":
            osc._peer_comparison.pop("PuriPuly_Trans", None)
        packet = asyncio.create_task(osc.router.dispatch_packet(address, value))
        tasks.append(packet)
        await asyncio.wait_for(lock.waiters.get(), timeout=5)
        following = None
        if packet_kind == "settings":
            following = asyncio.create_task(osc.router.dispatch_packet(address, value))
            tasks.append(following)
            await asyncio.sleep(0)
        if lifecycle == "close":
            await asyncio.wait_for(osc.close(), timeout=5)
        else:
            osc.stop_ingress()
        lock.release()
        held = False
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)
        if lifecycle == "close":
            assert isinstance(results[0], asyncio.CancelledError)
            if following is not None:
                assert results[1].applied is False
                assert results[1].error == "router_closed"
        else:
            assert all(result.applied is False for result in results)
            assert all(result.error == "router_disabled" for result in results)
        after = await control.query("settings.current", {})
        assert after["settings"] == before["settings"]
        assert after["revision"] == before["revision"]
        assert runtime_calls == []
    finally:
        if held:
            lock.release()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await app.stop()


@pytest.mark.asyncio
async def test_cli_model_only_selection_restores_saved_luna_connection(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("luna-history-control")
        for index, changes in enumerate(
            (
                {"translation.model": "gpt_6_luna"},
                {"translation.connection": "official_byok"},
                {"translation.model": "gemma4_26b_31b"},
                {"translation.model": "gpt_6_luna"},
            )
        ):
            submitted = await control.submit(
                "settings.apply",
                {"changes": changes},
                request_id=f"luna-history-{index}",
            )
            result = await control.wait(submitted["operation_id"], timeout=10)
            assert result["status"] in {"applied", "degraded"}
        translation = (await control.query("settings.current", {}))["settings"]["intent"][
            "translation"
        ]
        assert translation["model"] == "gpt_6_luna"
        assert translation["connection"] == "official_byok"
        assert translation["connection_history"]["gpt_6_luna"] == "official_byok"
        assert translation["openrouter_selection_alias"] is None
    finally:
        await app.stop()
    restarted = compose_headless_application(path)
    try:
        await restarted.start()
        restored = restarted.control()
        restored.bind_instance("luna-history-restarted")
        translation = (await restored.query("settings.current", {}))["settings"]["intent"][
            "translation"
        ]
        assert translation["model"] == "gpt_6_luna"
        assert translation["connection"] == "official_byok"
        assert translation["connection_history"]["gpt_6_luna"] == "official_byok"
    finally:
        await restarted.stop()


@pytest.mark.asyncio
async def test_cli_photo_settings_apply_and_survive_restart(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("photo-settings-control")
        initial = (await control.query("settings.current", {}))["settings"]["intent"]["photo"]
        assert (
            initial["enabled"]
            and initial["route"] == "managed"
            and not initial["delete_translated"]
        )
        submitted = await control.submit(
            "settings.apply",
            {
                "changes": {
                    "photo.enabled": False,
                    "photo.route": "gemini",
                    "photo.delete_translated": True,
                }
            },
            request_id="photo-settings",
        )
        result = await control.wait(submitted["operation_id"], timeout=10)
        assert result["status"] in {"applied", "degraded"}
        rejected = await control.submit(
            "settings.apply",
            {"changes": {"photo.route": "openai-api"}},
            request_id="photo-settings-invalid",
        )
        rejected_result = await control.wait(rejected["operation_id"], timeout=10)
        assert rejected_result["status"] == "rejected"
    finally:
        await app.stop()
    restarted = compose_headless_application(path)
    try:
        await restarted.start()
        restored = restarted.control()
        restored.bind_instance("photo-settings-restarted")
        photo = (await restored.query("settings.current", {}))["settings"]["intent"]["photo"]
        assert not photo["enabled"] and photo["route"] == "gemini" and photo["delete_translated"]
    finally:
        await restarted.stop()


@pytest.mark.asyncio
async def test_cli_custom_photo_configuration_is_local_and_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("custom-photo-control")

        async def apply(request_id, **changes):
            submitted = await control.submit(
                "settings.apply",
                {"changes": {f"photo.{key}": value for key, value in changes.items()}},
                request_id=request_id,
            )
            return await control.wait(submitted["operation_id"], timeout=10)

        await apply("incomplete", route="custom")
        missing = await control.query("photo.status", {"refresh": True})
        assert missing["route"] == "custom" and missing["availability"] == "not_connected"
        assert "allowance" not in missing and "remaining" not in missing
        for key, value in (
            ("base_url", "https://private:credentials@host"),
            ("coordinates", "unknown"),
            ("extra_body_json", '{"Authorization":"private-bearer"}'),
        ):
            rejected = await apply(key, **{key: value})
            assert rejected["status"] == "rejected"
            assert "private" not in json.dumps(rejected)
        await apply(
            "configured",
            base_url="http://private-host",
            model="private-model",
            coordinates="pixel_xyxy",
            extra_body_json='{"temperature":0.3}',
        )
        available = await control.query("photo.status", {"refresh": True})
        assert available["availability"] == "ready" and available["coordinates"] == "pixel_xyxy"
        assert "private" not in json.dumps(available)
    finally:
        await app.stop()


async def test_coordinate_test_allows_key_change_and_rejects_stale_deletion(tmp_path, monkeypatch):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path, photo=PhotoIntent(route="custom", model="my-alias"))
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_test():
        started.set()
        await release.wait()
        raise ValueError("calibration failed")

    app = compose_headless_application(path)
    monkeypatch.setattr(app, "test_photo_coordinates", slow_test)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("photo-key-control")
        assert await app.persist_provider_secret_change("photo_api_key", "original")
        revision = (await control.query("settings.current", {}))["revision"]
        probe = await control.submit("photo.test_coordinates", {}, request_id="probe")
        await asyncio.wait_for(started.wait(), timeout=3)
        replace_key = await control.submit(
            "secrets.set", {"name": "photo_api_key", "value": "replacement"}, request_id="replace"
        )
        saved = await control.wait(replace_key["operation_id"], timeout=3)
        assert saved["status"] == "applied"
        delete = await control.submit(
            "secrets.delete",
            {"name": "photo_api_key"},
            expected_revision=revision,
            request_id="stale-delete",
        )
        rejected = await control.wait(delete["operation_id"], timeout=3)
        assert rejected["status"] == "rejected" and rejected["error"]["code"] == "revision_conflict"
        assert (await control.query("secrets.presence", {}))["presence"]["photo_api_key"]
        release.set()
        assert (await control.wait(probe["operation_id"], timeout=3))["status"] == "failed"
    finally:
        release.set()
        await app.stop()


@pytest.mark.asyncio
async def test_cli_voice_route_choices_reject_unknown_tokens_and_reload_independently(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    pre_feature = json.loads(path.read_text(encoding="utf-8"))
    pre_feature["intent"]["photo"]["enabled"] = False
    for channel in ("self", "peer"):
        pre_feature["intent"]["translation"].pop(f"{channel}_voice_route")
    path.write_text(json.dumps(pre_feature), encoding="utf-8")

    direct = "gemini-4-live-translate"
    legacy = "asr_llm"
    self_field = "translation.self_voice_route"
    peer_field = "translation.peer_voice_route"
    keyboard = {
        "model": "index_translate_35b",
        "connection": "public_api",
        "previous_llm_model": "gemma4_26b_31b",
        "openrouter_selected_source": "none",
        "openrouter_selection_alias": None,
        "openrouter_provider_routing": "default",
    }
    original = {
        "model": "gemma4_26b_31b",
        "connection": "managed",
        "previous_llm_model": None,
        "openrouter_selected_source": "managed",
        "openrouter_selection_alias": "gemma4_26b_31b_managed",
        "openrouter_provider_routing": "gemma4_26b_31b_latency",
    }
    for instance, expected_self, expected_peer, changes in (
        ("pre-feature", legacy, legacy, {self_field: direct}),
        ("self-direct", direct, legacy, {self_field: legacy, peer_field: direct}),
        ("peer-direct", legacy, direct, None),
    ):
        app = compose_headless_application(path)
        try:
            await app.start()
            control = app.control()
            control.bind_instance(instance)
            catalog = await control.query("settings.choices", {})
            for field in (self_field, peer_field):
                assert set(catalog["choices"][field]) == {legacy, direct}
                assert catalog["field_schemas"][field]["type"] == "string"
            assert direct not in catalog["choices"]["translation.model"]
            assert direct not in catalog["choices"]["stt.provider"]
            before = await control.query("settings.current", {})
            translation = before["settings"]["intent"]["translation"]
            assert translation["self_voice_route"] == expected_self
            assert translation["peer_voice_route"] == expected_peer
            assert {key: translation[key] for key in keyboard} == (
                keyboard if expected_self == direct else original
            )
            if changes is None:
                continue
            invalid = await control.submit(
                "settings.apply",
                {"changes": {**changes, peer_field: "gemini"}},
                request_id="invalid-voice-route",
            )
            assert (await control.wait(invalid["operation_id"], timeout=5))["status"] == "rejected"
            after_rejection = await control.query("settings.current", {})
            assert after_rejection["revision"] == before["revision"]
            admitted = await control.submit(
                "settings.apply", {"changes": changes}, request_id="valid-voice-route"
            )
            result = await control.wait(admitted["operation_id"], timeout=5)
            assert result["status"] in {"applied", "degraded"}, result
            after = (await control.query("settings.current", {}))["settings"]["intent"]
            expected = deepcopy(before["settings"]["intent"])
            expected["translation"].update(
                {field.removeprefix("translation."): value for field, value in changes.items()},
                **(keyboard if changes[self_field] == direct else original),
            )
            assert after == expected
        finally:
            await app.stop()


@pytest.mark.asyncio
async def test_cli_vr_compatibility_is_boolean_persistent_and_does_not_enable_overlay(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    legacy_settings = json.loads(path.read_text(encoding="utf-8"))
    key = "vr_compatibility_mode"
    legacy_settings["intent"]["overlay"].pop(key)
    path.write_text(json.dumps(legacy_settings), encoding="utf-8")
    field = f"overlay.{key}"
    for initial, change in [(False, True), (True, False), (False, None)]:
        app = compose_headless_application(path)
        try:
            await app.start()
            control = app.control()
            control.bind_instance(f"caption-compatibility-{initial}-{change}")
            catalog = await control.query("settings.choices", {})
            assert catalog["field_schemas"][field] == {"type": "boolean", "free_form": False}
            before = await control.query("settings.current", {})
            assert before["settings"]["intent"]["overlay"][key] is initial
            output = (await control.query("overlay.status", {}))["output"]
            assert output["desired_enabled"] is False
            assert output["effective_vr_compatibility_mode"] is None
            if change is not None:
                admitted = await control.submit(
                    "settings.apply",
                    {"changes": {field: change}},
                    request_id=f"compatibility-{change}",
                )
                result = await control.wait(admitted["operation_id"], timeout=5)
                assert result["status"] == "applied", result
                after = (await control.query("settings.current", {}))["settings"]
                expected = deepcopy(before["settings"])
                expected["intent"]["overlay"][key] = change
                assert after == expected
        finally:
            await app.stop()


@pytest.mark.asyncio
async def test_cli_vr_compatibility_setting_replaces_running_steamvr_child(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    launches: list[tuple[OverlayLaunchManifest, FakeOverlayManagedProcess]] = []
    manifest_paths: list[Path] = []

    def prepare(_runner: DefaultOverlayProcessRunner, _manifest: OverlayLaunchManifest) -> Path:
        return tmp_path / "synthetic-overlay.exe"

    async def spawn(
        _runner: DefaultOverlayProcessRunner, _executable: Path, manifest_path: Path
    ) -> FakeOverlayManagedProcess:
        manifest_paths.append(manifest_path)
        manifest = OverlayLaunchManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        child = FakeOverlayManagedProcess(
            overlay_instance_id=manifest.overlay_instance_id, ready_event_delay_ms=0
        )
        launches.append((manifest, child))
        return child

    broadcast_shutdown = OverlayBridge.broadcast_shutdown

    async def shutdown(bridge: OverlayBridge) -> None:
        await broadcast_shutdown(bridge)
        for _, child in launches:
            if child.overlay_instance_id == bridge.overlay_instance_id and child.returncode is None:
                child._events.put_nowait(
                    {"type": "shutdown_complete", "overlay_instance_id": child.overlay_instance_id}
                )
                child._exit_future.set_result(0)
                return

    monkeypatch.setattr(overlay_app_module, "sys", SimpleNamespace(platform="unavailable"))
    monkeypatch.setattr(DefaultOverlayProcessRunner, "prepare", prepare)
    monkeypatch.setattr(DefaultOverlayProcessRunner, "spawn", spawn)
    monkeypatch.setattr(OverlayBridge, "broadcast_shutdown", shutdown)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("active-caption-compatibility")

        async def assert_running_mode(mode: bool) -> None:
            output = (await control.query("overlay.status", {}))["output"]
            assert output["presentation_ready"] is True, output
            assert output["effective_target"] == "steamvr", output
            assert output["effective_vr_compatibility_mode"] is mode, output
            manifest, child = launches[-1]
            assert manifest.vr_compatibility_mode is mode
            assert output["generation"] == manifest.overlay_instance_id
            assert child.returncode is None

        enabled = await control.submit("overlay.set", {"enabled": True}, request_id="steamvr-on")
        result = await control.wait(enabled["operation_id"], timeout=5)
        assert result["status"] == "applied", result
        await assert_running_mode(False)

        for mode in (True, False):
            admitted = await control.submit(
                "settings.apply",
                {"changes": {"overlay.vr_compatibility_mode": mode}},
                request_id=f"active-compatibility-{mode}",
            )
            result = await control.wait(admitted["operation_id"], timeout=5)
            assert result["status"] == "applied", result
            persisted = json.loads(path.read_text(encoding="utf-8"))
            assert persisted["intent"]["overlay"]["vr_compatibility_mode"] is mode
            await assert_running_mode(mode)

        assert [manifest.vr_compatibility_mode for manifest, _ in launches] == [False, True, False]
        assert [child.returncode for _, child in launches] == [0, 0, None]
    finally:
        await app.stop()
        assert all(child.returncode == 0 and not child.terminated for _, child in launches)
        assert not any(manifest_path.exists() for manifest_path in manifest_paths)


def test_headless_runtime_error_is_localized_in_dashboard_state(caplog) -> None:
    from puripuly_heart.ui.i18n import t

    presentation = HeadlessApplicationPresentation()
    presentation.set_locale("en")
    with caplog.at_level(logging.ERROR):
        presentation.show_message("local_stt.download_failed", is_error=True)

    assert presentation.dashboard.issue == t("local_stt.download_failed")
    assert [(record.levelno, record.getMessage()) for record in caplog.records] == [
        (logging.ERROR, "Application message: local_stt.download_failed")
    ]


@pytest.fixture
def headless_event_bridge():
    presentation = HeadlessApplicationPresentation()
    presentation.application = SimpleNamespace(
        get_event_language_codes=lambda: ("fr", "en"),
        state=lambda: SimpleNamespace(translation_enabled=True, stt_state=None),
        clear_managed_auth_pending_state=lambda: None,
        schedule_github_star_prompt_translation_success_observed=lambda: None,
    )
    bridge = presentation.create_ui_event_bridge(event_queue=asyncio.Queue(), runtime_logging=None)
    yield presentation, bridge
    bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ("cancelled", "expired"))
async def test_headless_self_turn_progress_rejects_stale_state_and_recovers(
    headless_event_bridge, caplog, terminal
):
    presentation, bridge = headless_event_bridge
    dashboard = presentation.dashboard
    source = SelfTurnPresentation(
        utterance_id=uuid4(),
        turn_generation=1,
        turn_order=1,
        revision=1,
        source_revision=1,
        source_text="synthetic progressive source",
        source_language="fr",
        source_closed=False,
        status="active",
        targets=(
            SelfTurnTargetPresentation("en", 1, "pending"),
            SelfTurnTargetPresentation("de", 1, "pending"),
        ),
        created_at=0.0,
    )

    async def publish(snapshot):
        await bridge._handle_event(
            UIEvent(
                UIEventType.SELF_TURN_UPDATED,
                utterance_id=snapshot.utterance_id,
                payload=snapshot,
                source="Mic",
                channel="self",
            )
        )

    def ready(snapshot, language, text):
        return SelfTurnTargetPresentation(
            language,
            snapshot.source_revision,
            "ready",
            Translation(
                snapshot.utterance_id,
                text,
                source_text=snapshot.source_text,
                source_language=snapshot.source_language,
                target_language=language,
            ),
        )

    await publish(source)
    assert dashboard.transcript == source.source_text
    assert dashboard.translation is None
    first = replace(
        source,
        revision=2,
        targets=(ready(source, "en", "synthetic first translation"), source.targets[1]),
    )
    await publish(first)
    assert dashboard.translation == "synthetic first translation"
    both = replace(
        first,
        revision=3,
        targets=(first.targets[0], ready(source, "de", "synthetic second translation")),
    )
    await publish(both)
    assert dashboard.translation.splitlines() == [
        "synthetic first translation",
        "synthetic second translation",
    ]
    extended = replace(both, revision=4, source_revision=2, source_text="synthetic extended source")
    await publish(extended)
    assert dashboard.transcript == extended.source_text
    assert dashboard.translation is None
    current = replace(
        extended,
        revision=5,
        targets=(
            ready(extended, "en", "synthetic current translation"),
            replace(both.targets[1], status="failed"),
        ),
    )
    await publish(current)
    assert dashboard.translation == "synthetic current translation"
    await publish(both)
    await publish(replace(both, revision=6))
    assert dashboard.transcript == current.source_text
    assert dashboard.translation == "synthetic current translation"
    ended = replace(current, revision=6, status=terminal)
    await publish(ended)
    assert dashboard.transcript == current.source_text
    assert dashboard.translation is None
    await publish(replace(current, revision=99, source_closed=True, status="complete"))
    assert dashboard.translation is None
    successor = replace(
        source,
        utterance_id=uuid4(),
        turn_order=2,
        source_text="synthetic successor source",
    )
    successor = replace(
        successor,
        targets=(
            ready(successor, "en", "synthetic successor translation"),
            replace(ready(successor, "de", "synthetic invalid target"), status="cancelled"),
        ),
    )
    await publish(successor)
    assert dashboard.transcript == successor.source_text
    assert dashboard.translation == "synthetic successor translation"
    await publish(replace(ended, revision=100))
    assert dashboard.transcript == successor.source_text
    assert dashboard.translation == "synthetic successor translation"
    generation = replace(
        source,
        utterance_id=uuid4(),
        turn_generation=2,
        source_text="synthetic next generation source",
    )
    generation = replace(
        generation, targets=(ready(generation, "en", "synthetic generation translation"),)
    )
    await publish(generation)
    await publish(replace(successor, revision=100, turn_order=100))
    assert dashboard.transcript == generation.source_text
    assert dashboard.translation == "synthetic generation translation"
    failures = [
        value[0]
        for record in caplog.records
        if (value := getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE, None)) is not None
        and value[0].code == "destination_publish_failed"
    ]
    assert failures == []


@pytest.mark.asyncio
@pytest.mark.parametrize("channel,source", (("self", "You"), ("peer", "Peer")))
async def test_headless_legacy_manual_and_peer_events_remain_supported(
    headless_event_bridge, caplog, channel, source
):
    presentation, bridge = headless_event_bridge
    utterance_id = uuid4()
    transcript = Transcript(utterance_id, "synthetic legacy source", True, channel=channel)
    translation = Translation(
        utterance_id,
        "synthetic legacy translation",
        source_text=transcript.text,
        source_language="fr",
        target_language="en",
        channel=channel,
    )
    for event_type, payload in (
        (UIEventType.TRANSCRIPT_FINAL, transcript),
        (UIEventType.TRANSLATION_DONE, translation),
    ):
        await bridge._handle_event(
            UIEvent(
                event_type,
                utterance_id=utterance_id,
                payload=payload,
                source=source,
                channel=channel,
            )
        )
    assert presentation.dashboard.transcript == transcript.text
    assert presentation.dashboard.translation == translation.text
    assert not any(
        value[0].code == "destination_publish_failed"
        for record in caplog.records
        if (value := getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE, None)) is not None
    )


@pytest.mark.parametrize("route", ("mixed", "provider_only", "general_only"))
@pytest.mark.parametrize("synthetic_provider", (False, True))
async def test_settings_routes_converge_provider_and_general_effects(
    tmp_path, monkeypatch, route, synthetic_provider
):
    from puripuly_heart.app.wiring import wiring_provider_runtime
    from puripuly_heart.ui.i18n import get_locale

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("mixed-settings")
        previous = await control.query("settings.current", {})
        initial_provider = control.pipeline.llm_runtime.provider
        assert initial_provider is not None
        replacement = SimpleNamespace()
        replacements = []
        audio = app._settings.application.runtime_effects._audio_test
        stop_calls = []
        stop_audio = type(audio).stop

        async def observe_stop(runtime):
            if runtime is audio:
                stop_calls.append(True)
            await stop_audio(runtime)

        monkeypatch.setattr(type(audio), "stop", observe_stop)
        from puripuly_heart.app.services import application_audio_devices

        monkeypatch.setattr(
            application_audio_devices,
            "enumerate_audio_devices",
            lambda _settings: {
                "host_apis": ["Windows WASAPI"],
                "microphones": [{"name": "isolated microphone", "host_api": "Windows WASAPI"}],
                "loopback_outputs": [],
            },
        )
        if synthetic_provider:

            def create_backend(**kwargs):
                replacements.append(kwargs)
                return replacement

            monkeypatch.setattr(
                wiring_provider_runtime, "create_translation_backend", create_backend
            )
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("127.0.0.1", 0))
            send_port = receiver.getsockname()[1]
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reservation:
                reservation.bind(("127.0.0.1", 0))
                receive_port = reservation.getsockname()[1]
            provider_changes = {
                "translation.model": "deepseek_v4_flash_41",
                "translation.connection": "official_byok",
            }
            general_changes = {
                "locale": "ja",
                "languages": {"source": "ja", "target": "en"},
                "osc.connection": {
                    "mode": "manual",
                    "send_port": send_port,
                    "receive_port": receive_port,
                },
                "chatbox.activation_notice.enabled": False,
                "self_vad.speech_threshold": 0.65,
                "audio.input_device": "isolated microphone",
            }
            changes = {}
            if route != "general_only":
                changes.update(provider_changes)
            if route != "provider_only":
                changes.update(general_changes)
            submitted = await control.submit(
                "settings.apply",
                {"changes": changes},
                request_id="mixed-settings",
                expected_revision=previous["revision"],
            )
            result = await control.wait(submitted["operation_id"], timeout=10)
            current = await control.query("settings.current", {})
            intent = current["settings"]["intent"]
            if route != "general_only":
                assert intent["translation"]["model"] == "deepseek_v4_flash_41"
                assert intent["translation"]["connection"] == "official_byok"
                assert control.pipeline.llm_runtime.provider is (
                    replacement if synthetic_provider else None
                )
                assert current["revision"] == previous["revision"] + 1
                assert result["status"] == ("applied" if synthetic_provider else "degraded")
                presentation = app._settings.application.runtime_effects._presentation
                assert presentation.projections["translation_needs_key"] is True
                assert (await control.query("secrets.presence", {}))["presence"][
                    "deepseek_api_key"
                ] is False
                if not synthetic_provider:
                    assert result["transaction"]["diagnostics"]["code"] == (
                        "provider_runtime_apply_exception"
                    )
            else:
                assert result["status"] == "applied"
                assert control.pipeline.llm_runtime.provider is initial_provider
                assert not replacements
            assert (
                json.loads(path.read_text(encoding="utf-8"))["intent"]
                == to_dict(app.compatibility_settings())["intent"]
            )
            if route != "provider_only":
                assert intent["languages"]["source_language"] == "ja"
                assert intent["languages"]["target_language"] == "en"
                config = control.pipeline.translation_runtime_configuration.snapshot().value
                assert config.source_language == "ja"
                assert config.target_language == "en"
                assert get_locale() == "ja"
                assert app.effective_osc_ports() == (send_port, receive_port)
                assert control.pipeline.current.output_runtime.activation_notice_enabled is False
                assert intent["stt"]["vad_speech_threshold"] == 0.65
                assert audio.vad_settings("self").speech_threshold == 0.65
                assert stop_calls
            else:
                assert intent["languages"] == previous["settings"]["intent"]["languages"]
                assert intent["ui"] == previous["settings"]["intent"]["ui"]
                assert app.effective_osc_ports() == (None, None)
            assert control.settings.mutation_depth == 0
            assert control.settings.rollback_pending is False
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_settings_apply_and_read_secondary_source_language(tmp_path, monkeypatch):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-gemini")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["settings_version"] = 61
    settings["intent"]["stt"]["provider"] = "gemini_transcribe"
    settings["intent"]["stt"]["gemini_transcribe"]["model"] = "gemini-3.5-transcribe-live"
    settings["intent"]["languages"]["source_language"] = "ko"
    settings["intent"]["languages"]["target_language"] = "en"
    path.write_text(json.dumps(settings), encoding="utf-8")
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("secondary-source-control")
        catalog = await control.query("settings.choices", {})
        assert catalog["models"]["stt"]["gemini_transcribe"] == ["gemini-transcribe-live-1"]
        choices = catalog["choices"]["languages"]
        assert choices["secondary_source_unset"] == ""
        assert set(choices["secondary_source_codes"]) == set(choices["codes"]) - {"ko"}
        pending = await control.submit(
            "settings.apply",
            {"changes": {"languages": {"secondary_source": "en"}}},
            request_id="set-secondary-source",
        )
        assert (await control.wait(pending["operation_id"], timeout=5))["status"] == "applied"
        current = await control.query("settings.current", {})
        assert current["settings"]["intent"]["stt"]["gemini_transcribe"]["model"] == (
            "gemini-transcribe-live-1"
        )
        languages = current["settings"]["intent"]["languages"]
        assert languages["secondary_source_language"] == "en"
        assert languages["source_language"] == "ko"
        assert languages["target_language"] == "en"
        assert languages["peer_source_mode"] == "manual"
        persisted = json.loads(path.read_text(encoding="utf-8"))
        assert persisted["intent"]["languages"]["secondary_source_language"] == "en"

        pending = await control.submit(
            "settings.apply",
            {"changes": {"languages": {"secondary_source": ""}}},
            request_id="clear-secondary-source",
        )
        assert (await control.wait(pending["operation_id"], timeout=5))["status"] == "applied"
        current = await control.query("settings.current", {})
        assert current["settings"]["intent"]["languages"]["secondary_source_language"] == ""
    finally:
        await app.stop()


@pytest.mark.parametrize("retry_route", ("mixed", "provider_only"))
@pytest.mark.parametrize("failure_mode", ("exception", "unavailable"))
async def test_failed_mixed_settings_explicit_retry_converges_without_general_only_retry(
    tmp_path, monkeypatch, retry_route, failure_mode
):
    from puripuly_heart.app.wiring import wiring_provider_runtime
    from puripuly_heart.ui.i18n import get_locale

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("mixed-provider-retry")
        previous = await control.query("settings.current", {})
        assert control.pipeline.llm_runtime.provider is not None
        replacement = SimpleNamespace()
        attempts = []
        available = False

        def create_backend(**_kwargs):
            attempts.append(available)
            if available:
                return replacement
            if failure_mode == "exception":
                raise ValueError("controlled provider construction failure")
            return None

        monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", create_backend)
        provider_changes = {
            "translation.model": "deepseek_v4_flash_41",
            "translation.connection": "official_byok",
        }
        mixed_changes = {
            **provider_changes,
            "locale": "ja",
            "languages": {"source": "ja", "target": "en"},
        }
        expected_code = (
            "provider_runtime_apply_exception"
            if failure_mode == "exception"
            else "provider_runtime_apply_unavailable"
        )
        for attempt in range(2):
            submitted = await control.submit(
                "settings.apply",
                {"changes": mixed_changes},
                request_id=f"mixed-failed-attempt-{attempt}",
            )
            result = await control.wait(submitted["operation_id"], timeout=10)
            assert result["terminal"] is True
            assert result["status"] == "degraded"
            assert result["transaction"]["status"] == "settings_commit_success_runtime_degraded"
            assert result["transaction"]["diagnostics"]["code"] == expected_code
            assert len(attempts) == attempt + 1
            assert control.pipeline.llm_runtime.provider is None
            current = await control.query("settings.current", {})
            assert current["revision"] == previous["revision"] + (attempt == 0)
            if attempt == 0:
                selected = deepcopy(current["settings"])
            else:
                assert current["settings"] == selected
            previous = current
            assert get_locale() == "ja"
            config = control.pipeline.translation_runtime_configuration.snapshot().value
            assert config.source_language == "ja"
            assert config.target_language == "en"
            assert control.settings.mutation_depth == 0
            assert control.settings.rollback_pending is False

        available = True
        for locale in ("en", "ja"):
            submitted = await control.submit(
                "settings.apply",
                {"changes": {"locale": locale}},
                request_id=f"general-only-no-provider-retry-{locale}",
            )
            general = await control.wait(submitted["operation_id"], timeout=10)
            assert general["status"] == "applied"
            assert get_locale() == locale
            assert len(attempts) == 2
            assert control.pipeline.llm_runtime.provider is None
        previous = await control.query("settings.current", {})
        submitted = await control.submit(
            "settings.apply",
            {"changes": mixed_changes if retry_route == "mixed" else provider_changes},
            request_id="explicit-provider-recovery",
        )
        recovered = await control.wait(submitted["operation_id"], timeout=10)
        assert recovered["terminal"] is True
        assert recovered["status"] == "applied"
        assert recovered["transaction"]["status"] == "settings_commit_success_runtime_applied"
        assert len(attempts) == 3
        assert control.pipeline.llm_runtime.provider is replacement
        current = await control.query("settings.current", {})
        assert current["revision"] == previous["revision"]
        assert current["settings"] == selected
        assert get_locale() == "ja"

        submitted = await control.submit(
            "settings.apply",
            {"changes": {**provider_changes, "locale": "ko", "languages": {"target": "ja"}}},
            request_id="healthy-provider-independent-general-effects",
        )
        healthy = await control.wait(submitted["operation_id"], timeout=10)
        assert healthy["status"] == "applied"
        assert len(attempts) == 3
        assert control.pipeline.llm_runtime.provider is replacement
        assert (await control.query("settings.current", {}))["revision"] == current["revision"] + 1
        assert get_locale() == "ko"
        config = control.pipeline.translation_runtime_configuration.snapshot().value
        assert config.source_language == "ja"
        assert config.target_language == "ja"
        assert (
            json.loads(path.read_text(encoding="utf-8"))["intent"]
            == to_dict(app.compatibility_settings())["intent"]
        )
        assert control.settings.mutation_depth == 0
        assert control.settings.rollback_pending is False
    finally:
        await app.stop()


@pytest.mark.parametrize(
    ("setup", "changes"),
    (
        (
            {},
            {"translation.model": "managed_gemma", "translation.connection": "cpu"},
        ),
        (
            {"translation.model": "local_llm", "translation.connection": "ollama"},
            {"local_llm.base_url": "http://127.0.0.1:12345/v1", "local_llm.model": "isolated"},
        ),
        (
            {"translation.model": "qwen38_flash", "translation.connection": "official_byok"},
            {"translation.qwen.region": "singapore"},
        ),
    ),
)
@pytest.mark.parametrize("provider_fails", (False, True))
async def test_mixed_llm_options_and_managed_switch_replace_once(
    tmp_path, monkeypatch, setup, changes, provider_fails
):
    from puripuly_heart.app.wiring import wiring_provider_runtime
    from puripuly_heart.ui.i18n import get_locale

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("mixed-options")
        assert control.pipeline.llm_runtime.provider is not None
        replacements = []

        def create_backend(**kwargs):
            provider = SimpleNamespace()
            replacements.append((provider, kwargs))
            return provider

        monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", create_backend)
        if setup:
            submitted = await control.submit(
                "settings.apply", {"changes": setup}, request_id="setup-options"
            )
            assert (await control.wait(submitted["operation_id"], timeout=10))[
                "status"
            ] == "applied"
        initial_provider = control.pipeline.llm_runtime.provider
        replacements.clear()
        if provider_fails:

            def fail_backend(**kwargs):
                replacements.append((None, kwargs))
                raise ValueError("controlled provider construction failure")

            monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", fail_backend)
        previous = await control.query("settings.current", {})
        submitted = await control.submit(
            "settings.apply",
            {"changes": {**changes, "locale": "ja", "languages": {"source": "ja", "target": "en"}}},
            request_id="mixed-options",
        )
        result = await control.wait(submitted["operation_id"], timeout=10)
        assert result["status"] == ("degraded" if provider_fails else "applied")
        assert len(replacements) == 1
        assert control.pipeline.llm_runtime.provider is replacements[0][0]
        assert control.pipeline.llm_runtime.provider is not initial_provider
        current = await control.query("settings.current", {})
        assert current["revision"] == previous["revision"] + 1
        assert current["settings"]["intent"]["ui"]["locale"] == "ja"
        assert get_locale() == "ja"
        config = control.pipeline.translation_runtime_configuration.snapshot().value
        assert config.source_language == "ja"
        assert config.target_language == "en"
        if provider_fails:
            assert (
                result["transaction"]["diagnostics"]["code"] == "provider_runtime_apply_exception"
            )
        assert control.settings.mutation_depth == 0
        assert control.settings.rollback_pending is False
    finally:
        await app.stop()


@pytest.mark.parametrize("provider_fails", (False, True))
async def test_mixed_general_failure_still_applies_provider_and_retains_causes(
    tmp_path, monkeypatch, provider_fails
):
    from puripuly_heart.app.wiring import wiring_provider_runtime
    from puripuly_heart.ui.i18n import get_locale

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("mixed-failure")
        initial_provider = control.pipeline.llm_runtime.provider
        assert initial_provider is not None
        replacement = SimpleNamespace()
        replacements = []

        def create_backend(**kwargs):
            replacements.append(kwargs)
            if provider_fails:
                raise ValueError("controlled provider construction failure")
            return replacement

        def fail_locale():
            raise RuntimeError("controlled locale presentation failure")

        monkeypatch.setattr(wiring_provider_runtime, "create_translation_backend", create_backend)
        effects = app._settings.application.runtime_effects
        monkeypatch.setattr(effects._presentation, "apply_locale", fail_locale)
        previous = await control.query("settings.current", {})
        submitted = await control.submit(
            "settings.apply",
            {
                "changes": {
                    "translation.model": "deepseek_v4_flash_41",
                    "translation.connection": "official_byok",
                    "locale": "ja",
                    "languages": {"source": "ja", "target": "en"},
                }
            },
            request_id="mixed-failure",
        )
        result = await control.wait(submitted["operation_id"], timeout=10)
        assert result["status"] == "degraded"
        assert len(replacements) == 1
        assert control.pipeline.llm_runtime.provider is (None if provider_fails else replacement)
        assert get_locale() == "ja"
        assert (
            control.pipeline.translation_runtime_configuration.snapshot().value.source_language
            == "ja"
        )
        current = await control.query("settings.current", {})
        assert current["revision"] == previous["revision"] + 1
        assert (
            json.loads(path.read_text(encoding="utf-8"))["intent"]
            == to_dict(app.compatibility_settings())["intent"]
        )
        transaction = result["transaction"]
        assert transaction["diagnostics"]["code"] == "settings_runtime_apply_exception"
        if provider_fails:
            secondary = transaction["secondary_diagnostics"]
            assert [item["code"] for item in secondary] == ["provider_runtime_apply_exception"]
            assert secondary[0]["cause_id"] == transaction["diagnostics"]["diagnostic_id"]
        assert control.settings.mutation_depth == 0
        assert control.settings.rollback_pending is False
        committed_provider = control.pipeline.llm_runtime.provider

        def fail_save(*_args):
            raise OSError("controlled next persistence failure")

        with monkeypatch.context() as patch:
            patch.setattr(control.settings.persistence, "persist", fail_save)
            submitted = await control.submit(
                "settings.apply",
                {"changes": {"locale": "en"}},
                request_id="next-save-failure",
            )
            failed = await control.wait(submitted["operation_id"], timeout=10)
        assert failed["status"] == "persistence_failed"
        assert await control.query("settings.current", {}) == current
        assert control.pipeline.llm_runtime.provider is committed_provider
    finally:
        await app.stop()


async def test_mixed_save_failure_keeps_binding_settings_and_revision_then_recovers(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("mixed-save")
        previous = await control.query("settings.current", {})
        initial_provider = control.pipeline.llm_runtime.provider
        assert initial_provider is not None
        previous_file = path.read_bytes()

        def fail_save(*_args):
            raise OSError("controlled persistence failure")

        changes = {
            "translation.model": "deepseek_v4_flash_41",
            "translation.connection": "official_byok",
            "locale": "ja",
            "languages": {"source": "ja", "target": "en"},
        }
        with monkeypatch.context() as patch:
            patch.setattr(control.settings.persistence, "persist", fail_save)
            submitted = await control.submit(
                "settings.apply", {"changes": changes}, request_id="mixed-save-failure"
            )
            result = await control.wait(submitted["operation_id"], timeout=10)
        assert result["status"] == "persistence_failed"
        assert await control.query("settings.current", {}) == previous
        assert path.read_bytes() == previous_file
        assert control.pipeline.llm_runtime.provider is initial_provider
        assert control.settings.mutation_depth == 0
        assert control.settings.rollback_pending is False
        submitted = await control.submit(
            "settings.apply",
            {"changes": changes},
            request_id="mixed-save-recovery",
            expected_revision=previous["revision"],
        )
        result = await control.wait(submitted["operation_id"], timeout=10)
        assert result["status"] == "degraded"
        assert control.pipeline.llm_runtime.provider is None
        assert (await control.query("settings.current", {}))["revision"] == previous["revision"] + 1
    finally:
        await app.stop()


async def test_provider_only_full_draft_does_not_overwrite_newer_general_settings(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("stale-provider-draft")
        stale = deepcopy(app.compatibility_settings())
        initial_provider = control.pipeline.llm_runtime.provider
        submitted = await control.submit(
            "settings.apply",
            {"changes": {"locale": "ja", "languages": {"target": "ja"}}},
            request_id="current-general",
        )
        assert (await control.wait(submitted["operation_id"], timeout=10))["status"] == "applied"
        general = deepcopy(app.compatibility_settings().intent)
        assert await app.apply_providers(stale) is True
        assert app.compatibility_settings().intent.ui == general.ui
        assert app.compatibility_settings().intent.languages == general.languages
        assert control.pipeline.llm_runtime.provider is initial_provider
    finally:
        await app.stop()


async def test_mixed_provider_interruption_retains_commit_without_claiming_runtime_applied(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("mixed-interrupted")
        previous = await control.query("settings.current", {})
        initial_provider = control.pipeline.llm_runtime.provider
        entered = asyncio.Event()

        async def block_rebuild(_settings):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(
            app._provider.provider_application.runtime, "rebuild_llm", block_rebuild
        )
        submitted = await control.submit(
            "settings.apply",
            {
                "changes": {
                    "translation.model": "deepseek_v4_flash_41",
                    "translation.connection": "official_byok",
                    "locale": "ja",
                }
            },
            request_id="mixed-interrupted",
        )
        await asyncio.wait_for(entered.wait(), timeout=10)
        control.freeze_ingress()
        await control.drain_operations()
        result = await control.operation(submitted["operation_id"])
        assert result["status"] == "interrupted"
        assert result["transaction"]["status"] == "settings_commit_success_runtime_interrupted"
        assert result["revision"] == previous["revision"] + 1
        assert json.loads(path.read_text(encoding="utf-8"))["intent"]["ui"]["locale"] == "ja"
        assert control.pipeline.llm_runtime.provider is initial_provider
        assert control.settings.mutation_depth == 0
        assert control.settings.rollback_pending is False
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_declared_extension_secret_roundtrip_is_private_and_revision_safe(
    tmp_path, monkeypatch
):
    extensions = tmp_path / "extensions"
    extensions.mkdir()
    (extensions / "sample.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "sample",
                "name": "Sample",
                "url": "https://example.test/translate",
                "headers": {"Authorization": "Bearer {{secret:key}}"},
                "request": {"query": {}, "body": {"type": "json", "value": {"text": "{{text}}"}}},
                "response": {"type": "text"},
                "secrets": [{"id": "key", "label": "API Key"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(application_runtime, "default_http_extensions_dir", lambda: extensions)
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("isolated-control")
        key = http_extension_secret_key("sample", "key")
        from puripuly_heart.ui.i18n import t

        catalog = await control.query("settings.choices", {})
        assert "sample" in catalog["choices"]["translation.http_extension_id"]
        for field in (
            "translation.model",
            "translation.connection",
            "translation.connection_history",
            "translation.previous_llm_model",
        ):
            assert "deepseek_v4_flash" not in catalog["choices"][field]
            assert "deepseek_v4_flash_41" in catalog["choices"][field]
        assert catalog["choices"]["translation.connection"]["deepseek_v4_flash_41"] == [
            "managed",
            "managed_china",
            "openrouter",
            "official_byok",
        ]
        providers = catalog["providers"]
        assert "deepseek/deepseek-v4-flash-0731" not in providers["openrouter_models"]
        assert "deepseek/deepseek-v4.1-flash-1214" in providers["openrouter_models"]
        assert {
            "deepseek_v4_flash_managed",
            "deepseek_v4_flash_byok",
        }.isdisjoint(providers["openrouter_selection_aliases"])
        assert {
            "deepseek_v4_flash_41_managed",
            "deepseek_v4_flash_41_byok",
        } <= set(providers["openrouter_selection_aliases"])
        assert "deepseek-flash" in providers["deepseek_llm_models"]
        terms = await control.query("consent.peer_translation", {})
        assert terms["accepted"] is False
        assert terms["terms"] == t("peer_translation_eula.body")
        current = await control.query("settings.current", {})
        current_locale = current["settings"]["intent"]["ui"]["locale"]
        valid_locale = next(
            (locale for locale in catalog["choices"]["locale"] if locale != current_locale),
            current_locale,
        )
        accepted = await control.submit(
            "settings.apply",
            {"changes": {"locale": valid_locale}},
            request_id="catalog-valid-locale",
        )
        applied = await control.wait(accepted["operation_id"], timeout=5)
        assert applied["status"] == "applied"
        assert (await control.query("settings.current", {}))["settings"]["intent"]["ui"][
            "locale"
        ] == valid_locale
        unchanged = await control.query("settings.current", {})
        malformed = await control.submit(
            "settings.apply",
            {
                "changes": {
                    "locale": valid_locale,
                    "translation.model": "not-a-model",
                }
            },
            request_id="catalog-invalid-model",
        )
        rejected = await control.wait(malformed["operation_id"], timeout=5)
        assert rejected["status"] == "rejected"
        after = await control.query("settings.current", {})
        assert after["settings"] == unchanged["settings"]
        assert after["revision"] == unchanged["revision"]
        assert current["revision"] <= unchanged["revision"]
        capabilities = control.capabilities()
        assert "referral_id" not in capabilities["commands"]["auth.login"]["arguments"]
        assert "managed.referral_id" not in capabilities["settings_fields"]
        bad_operations = (
            (
                "capture.set",
                {"channel": "self", "enabled": True, "accept_terms": True},
            ),
            (
                "settings.apply",
                {"changes": {"locale": valid_locale, "languages": {"source": "not-a-language"}}},
            ),
            (
                "settings.apply",
                {"changes": {"osc.connection": {"mode": "off", "receive_port": True}}},
            ),
            (
                "settings.apply",
                {"changes": {"translation.model": "deepseek_v4_flash"}},
            ),
            (
                "settings.apply",
                {"changes": {"translation.connection_history": {"not-a-model": "direct"}}},
            ),
            ("settings.apply", {"changes": {"stt.cloud_free_tier_providers": []}}),
            ("provider.apply", {"channel": "self", "provider": "not-a-provider"}),
            ("models.install", {"model_ids": "not-a-list"}),
            (
                "overlay.calibrate",
                {"action": "change", "field": "unknown", "value": 1},
            ),
            ("overlay.calibrate", {"action": "change", "field": "distance", "value": True}),
            ("overlay.calibrate", {"action": "begin", "field": "anchor", "value": "top"}),
            ("secrets.set", {"name": key, "value": 1}),
            (
                "auth.login",
                {
                    "provider": "discord",
                    "referral_id": 5,
                    "open_browser": False,
                },
            ),
            (
                "auth.login",
                {"provider": "discord", "referral_id": "retired-code"},
            ),
            (
                "auth.login",
                {
                    "provider": "qq",
                    "qq_identity": "offline",
                    "credential": "offline",
                    "referral_id": "retired-code",
                },
            ),
            ("settings.apply", {"changes": {"managed.referral_id": "retired-code"}}),
            (
                "auth.login",
                {
                    "provider": "qq",
                    "qq_identity": "offline",
                    "credential": "offline",
                    "open_browser": True,
                },
            ),
        )
        for index, (command, arguments) in enumerate(bad_operations):
            pending = await control.submit(
                command,
                arguments,
                request_id=f"invalid-{index}",
            )
            invalid = await control.wait(pending["operation_id"], timeout=5)
            assert invalid["status"] == "rejected"
        after_invalid = await control.query("settings.current", {})
        assert after_invalid["settings"] == after["settings"]
        assert (await control.query("secrets.presence", {}))["presence"][key] is False
        assert key in control.capabilities()["secret_keys"]
        before = await control.query("secrets.presence", {})
        assert before["presence"][key] is False
        secret = "sensitive-control-test-value"
        accepted = await control.submit(
            "secrets.set", {"name": key, "value": secret}, request_id="set-once"
        )
        assert accepted["terminal"] is False
        stored = await control.wait(accepted["operation_id"])
        assert stored["status"] == "applied" and stored["terminal"] is True
        assert stored["transaction"]["status"] == "settings_commit_success_runtime_applied"
        assert secret not in json.dumps(stored)
        assert secret not in json.dumps(await control.query("settings.current", {}))
        assert (await control.query("secrets.presence", {}))["presence"][key] is True
        duplicate = await control.submit(
            "secrets.set", {"name": key, "value": secret}, request_id="set-once"
        )
        assert duplicate == stored
        unknown = await control.submit(
            "secrets.set",
            {"name": "http_extension.sample.undeclared", "value": secret},
            request_id="undeclared",
        )
        rejected = await control.wait(unknown["operation_id"])
        assert rejected["status"] == "rejected" and rejected["terminal"] is True
        assert (await control.query("secrets.presence", {}))["presence"][key] is True
        unverified = await control.submit(
            "secrets.verify", {"name": key, "value": secret}, request_id="verify"
        )
        verdict = await control.wait(unverified["operation_id"])
        assert verdict["status"] == "action_required" and verdict["verification"] == "unavailable"
        assert verdict["terminal"] is True
        removed = await control.submit("secrets.delete", {"name": key}, request_id="delete")
        deleted = await control.wait(removed["operation_id"])
        assert deleted["status"] == "applied" and deleted["terminal"] is True
        assert (await control.query("secrets.presence", {}))["presence"][key] is False
    finally:
        await app.stop()


async def test_composed_rolling_probe_uses_saved_credential_edits(
    tmp_path, monkeypatch, memory_osc_transports
):
    from puripuly_heart.core import network_clients

    passphrase = "isolated-test-passphrase"
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", passphrase)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    path = tmp_path / "settings.json"
    isolated_settings(
        path,
        stt=STTIntent(provider="rolling_free", cloud_free_tier_providers=["deepgram"]),
        photo=PhotoIntent(enabled=False),
    )
    key = "deepgram_api_key"
    credentials = {
        "initial": "synthetic-original-key",
        "replaced": "synthetic-replacement-key",
        "restored": "synthetic-restored-key",
    }
    vault = EncryptedFileSecretStore(tmp_path / "secrets.json", passphrase=passphrase)
    vault.set(key, credentials["initial"])
    labels = {f"Token {value}": phase for phase, value in credentials.items()}
    connections = []
    final = _deepgram_result("synthetic recognition", from_finalize=True).model_dump_json()

    class RecognitionWire(_InstalledSdkWire):
        transport = SimpleNamespace(abort=lambda: None)

        async def send(self, payload):
            if isinstance(payload, str) and json.loads(payload)["type"] == "Finalize":
                self.messages.put_nowait(final)

    @asynccontextmanager
    async def connect(_url, *, additional_headers, **_options):
        connections.append(labels.get(additional_headers.get("Authorization"), "unexpected"))
        wire = RecognitionWire()
        try:
            yield wire
        finally:
            await wire.close()

    monkeypatch.setattr(network_clients, "external_websocket_connect", connect)
    monkeypatch.setattr(
        wiring_runtime_pipeline,
        "_default_vrchat_scene_service",
        lambda: VrchatSceneService(
            snapshots=SimpleNamespace(snapshots=lambda: ()),
            log_directory=tmp_path / "empty-scene",
        ),
    )
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("rolling-credential-control")

        async def run(command, arguments, *, request_id):
            admitted = await control.submit(command, arguments, request_id=request_id)
            receipt = await control.wait(admitted["operation_id"], timeout=5)
            assert receipt["terminal"] is True
            return receipt

        async def self_channel():
            return (await control.query("capture.channels", {}))["channels"]["self"]

        prepared = await self_channel()
        assert prepared["runtime_provider"] == "rolling_free"
        generation = prepared["provider"]["generation"]
        assert not prepared["effective_active"] and not connections

        observed = {}
        for phase in ("initial", "replaced", "deleted", "restored"):
            before = len(connections)
            if phase != "initial":
                value = credentials.get(phase)
                args = {"name": key}
                if value is not None:
                    args["value"] = value
                command = "secrets.delete" if value is None else "secrets.set"
                edit = await run(command, args, request_id=phase)
                assert edit["status"] == "applied"
                if vault.get(key) != value:
                    pytest.fail(f"{phase}: applied secret edit did not match the saved value")
                assert len(connections) == before, f"{phase}: edit opened a connection"

            probe = await run("recognition.probe", {"channel": "self"}, request_id=f"probe-{phase}")
            assert probe["configured_provider"] == "rolling_free"
            assert probe["captured_generation"] == probe["current_generation"] == generation
            observed[phase] = (connections[before:], probe["status"], probe["exercised_provider"])

        assert observed == {
            "initial": (["initial"], "applied", "deepgram"),
            "replaced": (["replaced"], "applied", "deepgram"),
            "deleted": ([], "failed", None),
            "restored": (["restored"], "applied", "deepgram"),
        }
        channel = await self_channel()
        assert not channel["desired_active"] and not channel["effective_active"]
    finally:
        await app.stop()


class LoudnessEngine:
    def speech_probability(self, samples, *, sample_rate_hz):
        return 0.9 if float(np.max(np.abs(samples))) > 0.1 else 0.05

    def reset(self):
        return None


class ControlledSource:
    def __init__(self):
        self.frame = asyncio.Event()
        self.closed = 0

    def opened_input_metadata(self):
        return {"name": "controlled", "host_api": "controlled-api"}

    async def frames(self):
        await self.frame.wait()
        samples = np.full(512 * 4, 0.75, dtype=np.float32)
        samples[::2] = -0.75
        yield AudioFrameF32(samples=samples, sample_rate_hz=16000)
        await asyncio.Event().wait()

    async def close(self):
        self.closed += 1


class ControlledTargetResolver:
    def __init__(self):
        self.available = False

    async def resolve(self, target):
        if not self.available:
            return PeerCaptureTargetResolution(
                status=PeerCaptureTargetStatus.UNAVAILABLE,
                reason="process_not_running",
            )
        return PeerCaptureTargetResolution(
            status=PeerCaptureTargetStatus.RESOLVED,
            target=PeerCaptureResolvedTarget(intent=target),
        )


@pytest.mark.asyncio
async def test_control_audio_test_reports_channel_failures_pending_stop_and_live_observations(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("isolated-audio-test")
        audio_test = app._audio_test.audio_test
        resolver = ControlledTargetResolver()
        audio_test.target_resolver = resolver
        audio_test.vad_engine_factory = LoudnessEngine
        route = MicrophoneTestRouteObservation(
            saved_host_api="",
            actual_host_api="",
            requested_device="controlled",
            hostapi_index=None,
            resolved_device_idx=None,
            resolved_device_name=None,
            failure_diagnostics=exception_diagnostics(
                RuntimeError(),
                component="capture.self",
                operation="source_open",
                code="source_open_failed",
            ),
            should_attempt_open=False,
            wasapi_auto_convert=False,
            wasapi_exclusive=False,
        )
        monkeypatch.setattr(
            wiring_audio_test, "observe_microphone_test_route", lambda **_kwargs: route
        )
        receipt = await control.submit("audio.test", {"enabled": True}, request_id="missing")
        failed = await control.wait(receipt["operation_id"], timeout=5)
        assert failed["status"] == "action_required"
        channels = failed["audio_test"]["channels"]
        assert channels["self"]["failure_reason"] == "input_route_unavailable"
        assert channels["peer"]["failure_reason"] == "target_unavailable"
        assert channels["peer"]["failure_type"] == "process_not_running"
        assert failed["audio_test"]["effective_active"] is False
        assert (await control.query("app.status", {}))["audio_test"]["state"] == "failed"

        mic = ControlledSource()
        loopback = ControlledSource()
        audio_test.microphone_source_factory = lambda **_kwargs: mic
        audio_test.loopback_source_factory = lambda _target, _device: loopback
        resolver.available = True
        monkeypatch.setattr(
            wiring_audio_test,
            "observe_microphone_test_route",
            lambda **_kwargs: replace(
                route,
                should_attempt_open=True,
                resolved_device_idx=2,
                resolved_device_name="resolved-only",
                failure_diagnostics=None,
            ),
        )
        monkeypatch.setattr(
            wiring_audio_test,
            "determine_self_mic_capture_channels",
            lambda **_kwargs: SelfMicCaptureChannelDecision(
                device_idx=2,
                internal_channels=1,
                preferred_capture_channels=1,
                metadata=SoundDeviceInputMetadata(
                    device_idx=2,
                    name="resolved-only",
                    max_input_channels=1,
                    default_samplerate=16000.0,
                    metadata_status="ok",
                ),
            ),
        )
        pending_receipt = await control.submit(
            "audio.test", {"enabled": True}, request_id="pending-stop"
        )
        pending_start = await control.wait(pending_receipt["operation_id"], timeout=0.05)
        assert pending_start["terminal"] is False
        off_receipt = await control.submit(
            "audio.test", {"enabled": False}, request_id="stop-pending"
        )
        pending_off = await control.wait(off_receipt["operation_id"], timeout=5)
        assert pending_off["status"] == "applied"
        assert pending_off["audio_test"]["state"] == "off"
        assert (mic.closed, loopback.closed) == (1, 1)
        assert (await control.wait(pending_receipt["operation_id"], timeout=5))[
            "status"
        ] == "cancelled"

        mic = ControlledSource()
        loopback = ControlledSource()
        receipt = await control.submit("audio.test", {"enabled": True}, request_id="ready")
        pending = await control.wait(receipt["operation_id"], timeout=0.05)
        assert pending["terminal"] is False
        assert (await control.query("app.status", {}))["audio_test"]["state"] == "pending"
        mic.frame.set()
        loopback.frame.set()
        ready = await control.wait(receipt["operation_id"], timeout=5)
        assert ready["status"] == "applied"
        for _ in range(100):
            status = (await control.query("app.status", {}))["audio_test"]
            if status["channels"]["peer"]["meter_level"] > 0:
                break
            await asyncio.sleep(0.01)
        assert status["state"] == "ready"
        assert status["effective_active"] is True
        for channel in ("self", "peer"):
            observed = status["channels"][channel]
            assert observed["meter_level"] == pytest.approx(0.75)
            assert observed["speech_probability"] == pytest.approx(0.9)
            assert observed["speech_detected"] is True
            assert observed["speech_threshold"] is not None
        assert status["channels"]["self"]["device"]["name"] == "controlled"
        assert status["channels"]["self"]["device"]["host_api"] == "controlled-api"
        assert status["channels"]["self"]["device_metadata_availability"] == "observed"
        off = await control.submit("audio.test", {"enabled": False}, request_id="stop")
        stopped = await control.wait(off["operation_id"], timeout=5)
        assert stopped["status"] == "applied"
        assert stopped["audio_test"]["state"] == "off"
        assert (mic.closed, loopback.closed) == (1, 1)

        resolver.available = False
        mic = ControlledSource()
        receipt = await control.submit("audio.test", {"enabled": True}, request_id="degraded")
        mic.frame.set()
        degraded = await control.wait(receipt["operation_id"], timeout=5)
        assert degraded["status"] == "degraded"
        assert degraded["audio_test"]["state"] == "degraded"
        assert degraded["audio_test"]["channels"]["self"]["state"] == "ready"
        end = await control.submit("audio.test", {"enabled": False}, request_id="end")
        assert (await control.wait(end["operation_id"], timeout=5))["status"] == "applied"
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_auth_challenge_stays_pending_until_owner_finishes_and_cancel_does_not_fake_success(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("isolated-auth")
        for outcome in (True, False):
            finish = asyncio.Event()
            entered = asyncio.Event()

            async def authorization(*, authorization_url_sink, open_browser, **_kwargs):
                assert open_browser is False
                authorization_url_sink("https://example.test/authorize?challenge=public")
                entered.set()
                await finish.wait()
                return outcome

            monkeypatch.setattr(app, "start_discord_managed_auth_from_dialog", authorization)
            receipt = await control.submit(
                "auth.login",
                {"provider": "discord", "open_browser": False},
                request_id=f"auth-{outcome}",
            )
            await asyncio.wait_for(entered.wait(), 2)
            pending = await control.operation(receipt["operation_id"])
            assert pending["status"] == "running" and pending["terminal"] is False
            assert (await control.wait(receipt["operation_id"], timeout=0.01))["terminal"] is False
            challenge = (await control.query("auth.status", {}))["challenge"]
            assert challenge["operation_id"] == receipt["operation_id"]
            assert challenge["authorization_url"].startswith("https://example.test/authorize")
            cancellation = await control.cancel(receipt["operation_id"])
            assert cancellation["cancellation"] == "unsupported"
            assert cancellation["terminal"] is False
            finish.set()
            finished = await control.wait(receipt["operation_id"], timeout=2)
            assert finished["status"] == ("applied" if outcome else "failed")
            assert finished["terminal"] is True
            assert (await control.query("auth.status", {}))["challenge"] is None
            assert "authorization_url" not in finished
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_interleaved_transactions_retain_per_operation_outcome() -> None:
    results = SettingsTransactionResultOwner()
    first_ready = asyncio.Event()
    second_done = asyncio.Event()
    applied = TransactionResult("settings_commit_success_runtime_applied", None, None)
    degraded = TransactionResult("settings_commit_success_runtime_degraded", None, None)

    async def first_operation() -> str:
        with results.capture():
            results.set(applied)
            first_ready.set()
            await second_done.wait()
            return results.current.status

    async def second_operation() -> str:
        await first_ready.wait()
        with results.capture():
            results.set(degraded)
            second_done.set()
            return results.current.status

    assert await asyncio.gather(first_operation(), second_operation()) == [
        applied.status,
        degraded.status,
    ]


@pytest.mark.asyncio
async def test_control_translation_enable_never_starts_implicit_authorization(
    tmp_path, monkeypatch, memory_osc_transports
):
    import webbrowser

    from puripuly_heart.app.wiring import wiring_managed_account

    authorization_attempts = []

    class OfflineBroker:
        def __init__(self, **_kwargs):
            pass

        def __getattr__(self, name):
            async def forbidden_request(*_args, **_kwargs):
                if name == "start_discord_oauth":
                    authorization_attempts.append("broker")
                raise AssertionError("offline test forbids external broker requests")

            return forbidden_request

        async def close(self):
            pass

    def forbidden_authorization(*_args, **_kwargs):
        authorization_attempts.append("browser_or_listener")
        raise AssertionError("control translation enable initiated browser or listener")

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    monkeypatch.setattr(wiring_managed_account, "HttpManagedOpenRouterBrokerClient", OfflineBroker)
    monkeypatch.setattr(webbrowser, "open", forbidden_authorization)
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        release = app._managed.managed.release.service
        assert release is not None
        release.discord_oauth_listener_factory = forbidden_authorization
        app.control().bind_instance("offline-control")
        osc_runtime = await memory_osc_transports.enable_manual(app)
        receipt = await app.control().submit(
            "translation.set", {"enabled": True}, request_id="enable-without-auth"
        )
        result = await app.control().wait(receipt["operation_id"], timeout=5)
        assert result["status"] == "action_required"
        assert result["terminal"] is True
        assert (await app.control().query("app.status", {}))["translation_enabled"] is False
        osc_result = await osc_runtime.router.dispatch_packet(
            "/avatar/parameters/PuriPuly_Trans", True
        )
        assert osc_result.applied is False
        assert osc_result.error == "application_rejected"
        assert (await app.control().query("app.status", {}))["translation_enabled"] is False
        assert authorization_attempts == []
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_gui_cli_and_osc_mutations_share_revision_and_preserve_focused_edits(
    tmp_path, monkeypatch, memory_osc_transports
):
    from puripuly_heart.app.ports.osc_control import SECONDARY_LANGUAGE_ID_BY_CODE
    from puripuly_heart.app.ports.settings_view import LocaleSettingsIntent
    from puripuly_heart.app.wiring import wiring_managed_account
    from puripuly_heart.core.openrouter.managed_openrouter_release import (
        UnavailableManagedOpenRouterReleaseClient,
    )

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    monkeypatch.setattr(
        wiring_managed_account,
        "HttpManagedOpenRouterBrokerClient",
        lambda **_kwargs: UnavailableManagedOpenRouterReleaseClient(),
    )
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("concurrent-control")
        osc_runtime = await memory_osc_transports.enable_manual(app)
        initial = await control.query("settings.current", {})

        await control._lock.acquire()
        try:
            gui = asyncio.create_task(app.apply_settings_intent(LocaleSettingsIntent("ja")))
            await asyncio.sleep(0)
            cli = await control.submit(
                "settings.apply",
                {"changes": {"locale": "en"}},
                request_id="stale-locale",
                expected_revision=initial["revision"],
            )
            await asyncio.sleep(0)
            osc_mutation = asyncio.create_task(
                osc_runtime.router.dispatch_packet(
                    "/avatar/parameters/PuriPuly_SelfDstLang2",
                    SECONDARY_LANGUAGE_ID_BY_CODE["zh-CN"],
                )
            )
            await asyncio.sleep(0)
            assert not gui.done() and not osc_mutation.done()
        finally:
            control._lock.release()
        await gui
        cli_result = await control.wait(cli["operation_id"], timeout=5)
        osc_result = await osc_mutation
        assert osc_result.applied is True
        assert osc_result.error is None
        final = await control.query("settings.current", {})
        assert cli_result["status"] == "rejected"
        assert cli_result["error"]["code"] == "revision_conflict"
        assert final["settings"]["intent"]["ui"]["locale"] == "ja"
        assert final["settings"]["intent"]["languages"]["secondary_target_language"] == "zh-CN"
        assert final["revision"] > initial["revision"]
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_overlay_command_waits_for_owned_start_and_distinguishes_intent_from_output(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("isolated-overlay")
        owner = app._overlay.overlay
        monkeypatch.setattr(owner, "output_provider", lambda: None)
        gate = asyncio.Event()
        entered = asyncio.Event()
        original_start = OverlayApplicationOwner.run_start
        attempts = []

        async def delayed_start(self, runtime=None):
            if self is owner:
                attempts.append(self.active_target)
                if len(attempts) == 1:
                    await self.handle_start_failure("steamvr_not_running")
                    return
                entered.set()
                await gate.wait()
            return await original_start(self, runtime)

        monkeypatch.setattr(OverlayApplicationOwner, "run_start", delayed_start)
        try:
            receipt = await control.submit(
                "overlay.set", {"enabled": True}, request_id="overlay-on"
            )
            await asyncio.wait_for(entered.wait(), 5)
            assert (await control.wait(receipt["operation_id"], timeout=0.01))["terminal"] is False
            starting = await control.query("overlay.status", {})
            assert starting["output"]["desired_enabled"] is True
            assert starting["output"]["lifecycle"] == "starting"
            assert starting["output"]["presentation_ready"] is False
            assert starting["output"]["fallback_active"] is True
            gate.set()
            result = await control.wait(receipt["operation_id"], timeout=5)
            assert attempts == ["steamvr", "desktop"]
            assert result["status"] == "action_required"
            assert result["reason"] == "output_unavailable"
            assert result["intent"] == {"requested_enabled": True, "desired_enabled": True}
            assert result["output"]["failure_reason"] == "output_unavailable"
            assert result["output"]["effective_target"] is None
            assert result["output"]["presentation_ready"] is False

            off_receipt = await control.submit(
                "overlay.set", {"enabled": False}, request_id="overlay-off"
            )
            off = await control.wait(off_receipt["operation_id"], timeout=5)
            observed = (await control.query("overlay.status", {}))["output"]
            assert off["status"] == "applied"
            assert off["intent"] == {"requested_enabled": False, "desired_enabled": False}
            assert observed["lifecycle"] == "off"
            assert observed["runtime_active"] is False
            assert observed["process_state"] is None
            assert owner.runtime is None or not owner.runtime.has_resources()
        finally:
            gate.set()
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_peer_terms_are_explicit_and_shared_acceptance_is_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("isolated-consent")
        from puripuly_heart.ui.i18n import t

        terms = await control.query("consent.peer_translation", {})
        assert terms["accepted"] is False
        assert terms["terms"] == t("peer_translation_eula.body")
        request = await control.submit(
            "capture.set",
            {"channel": "peer", "enabled": True},
            request_id="peer-without-consent",
        )
        denied = await control.wait(request["operation_id"], timeout=5)
        assert denied["status"] == "action_required"
        assert denied["action"] == "accept_peer_translation_terms"
        assert (await control.query("consent.peer_translation", {}))["accepted"] is False

        async def unavailable_peer_capture(_enabled):
            raise PeerCaptureTargetUnavailable("isolated capture unavailable")

        monkeypatch.setattr(app, "set_peer_translation_enabled", unavailable_peer_capture)
        request = await control.submit(
            "capture.set",
            {"channel": "peer", "enabled": True, "accept_terms": True},
            request_id="peer-explicit-consent",
        )
        unavailable = await control.wait(request["operation_id"], timeout=5)
        assert unavailable["status"] == "action_required"
        assert unavailable["error"]["code"] == "capture_target_unavailable"
        assert (await control.query("consent.peer_translation", {}))["accepted"] is True
        assert app.compatibility_settings().state.peer_translation.eula_accepted is True
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_activation_notice_cli_catalog_apply_and_durable_reload(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    key = "chatbox.activation_notice.enabled"
    try:
        await app.start()
        control = app.control()
        control.bind_instance("activation-notice-control")
        catalog = await control.query("settings.choices", {})
        assert key in control.capabilities()["settings_fields"]
        assert key in catalog["fields"]
        assert catalog["field_types"][key] == "boolean"
        assert catalog["field_schemas"][key] == {"type": "boolean", "free_form": False}
        initial = await control.query("settings.current", {})
        assert initial["settings"]["intent"]["osc"]["activation_notice_enabled"] is True

        submitted = await control.submit(
            "settings.apply",
            {"changes": {key: False}},
            request_id="disable-activation-notice",
        )
        result = await control.wait(submitted["operation_id"], timeout=5)
        assert result["status"] == "applied"
        disabled = await control.query("settings.current", {})
        expected = deepcopy(initial["settings"])
        expected["intent"]["osc"]["activation_notice_enabled"] = False
        assert disabled["settings"] == expected
        for index, invalid in enumerate((None, 0, 1, "false", "true", [], {})):
            submitted = await control.submit(
                "settings.apply",
                {"changes": {key: invalid}},
                request_id=f"invalid-activation-notice-{index}",
            )
            result = await control.wait(submitted["operation_id"], timeout=5)
            assert result["status"] == "rejected"
            assert await control.query("settings.current", {}) == disabled
    finally:
        await app.stop()
    restarted = compose_headless_application(path)
    try:
        await restarted.start()
        control = restarted.control()
        control.bind_instance("activation-notice-restarted")
        assert (await control.query("settings.current", {}))["settings"]["intent"]["osc"][
            "activation_notice_enabled"
        ] is False
    finally:
        await restarted.stop()


@pytest.mark.asyncio
async def test_chatbox_format_cli_apply_remembers_custom_template(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    app = compose_headless_application(path)
    key = "chatbox.source.format"
    custom = "[{translation}]\\n{original}"
    try:
        await app.start()
        control = app.control()
        control.bind_instance("chatbox-format-control")
        catalog = await control.query("settings.choices", {})
        assert catalog["field_schemas"][key] == {"type": "string", "free_form": False}

        async def apply(value: object, request_id: str) -> tuple[str, dict]:
            submitted = await control.submit(
                "settings.apply", {"changes": {key: value}}, request_id=request_id
            )
            result = await control.wait(submitted["operation_id"], timeout=5)
            osc = (await control.query("settings.current", {}))["settings"]["intent"]["osc"]
            return result["status"], osc

        status, osc = await apply(custom, "custom-format")
        assert status == "applied"
        assert (osc["chatbox_source_format"], osc["chatbox_custom_format"]) == (custom, custom)

        status, osc = await apply("{original} ({translation})", "standard-format")
        assert status == "applied"
        assert osc["chatbox_source_format"] == "{original} ({translation})"
        assert osc["chatbox_custom_format"] == custom

        for index, invalid in enumerate(("{original}", "{translation}" + "x" * 120, None, 1)):
            status, after = await apply(invalid, f"invalid-format-{index}")
            assert status == "rejected"
            assert after == osc
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_chatbox_previous_template_reaches_output_after_apply_and_restart(
    tmp_path, monkeypatch, memory_osc_transports
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(
        path,
        osc=replace(AppSettingsVNext().intent.osc, activation_notice_enabled=False),
    )

    async def send(app, *texts: str) -> list[str]:
        control = app.control()
        chatboxes = control.pipeline.sender.chatboxes
        start = len(chatboxes)
        for count, text in enumerate(texts, start=1):
            submitted = await control.submit("text.submit", {"text": text}, request_id=text)
            assert (await control.wait(submitted["operation_id"], timeout=5))["status"] == "applied"
            async with asyncio.timeout(5):
                while len(chatboxes) < start + count:
                    await asyncio.sleep(0.01)
        return chatboxes[start:]

    async def apply(app, template: str, request_id: str) -> None:
        control = app.control()
        submitted = await control.submit(
            "settings.apply",
            {"changes": {"chatbox.source.enabled": True, "chatbox.source.format": template}},
            request_id=request_id,
        )
        assert (await control.wait(submitted["operation_id"], timeout=5))["status"] == "applied"

    previous = "{previous_original:30}\\n{translation}"
    app = compose_headless_application(path)
    try:
        await app.start()
        app.control().bind_instance("chatbox-previous")
        assert await send(app, "one", "two") == ["one", "two"]
        await apply(app, previous, "previous-on")
        assert await send(app, "three", "four") == ["three", "three\nfour"]
        await apply(app, "{original}\\n{translation}", "previous-off")
        assert await send(app, "five") == ["five"]
        await apply(app, previous, "previous-on-again")
    finally:
        await app.stop()

    restarted = compose_headless_application(path)
    try:
        await restarted.start()
        restarted.control().bind_instance("chatbox-previous-restarted")
        assert await send(restarted, "six", "seven") == ["six", "six\nseven"]
    finally:
        await restarted.stop()


class _ManagedStatusApplication(UiManagedRuntimeAdapter):
    def state(self):
        return SimpleNamespace(peer_translation_eula_accepted=False)


def _managed_status_control(owner: ManagedAuthOwner) -> ApplicationControlOwner:
    return ApplicationControlOwner(
        application=_ManagedStatusApplication(SimpleNamespace(auth=owner)),
        settings=SimpleNamespace(committed_settings=AppSettingsVNext()),
        pipeline=None,
        results=SettingsTransactionResultOwner(),
        events=ControlEvents(),
        provisioning=lambda: None,
        gpu=lambda: None,
        peer=lambda: None,
        calibration=lambda: None,
        gemma=lambda: None,
        sync_ui=lambda: None,
        locale_choices=("en",),
        localize=lambda key: key,
        gemma_selection=lambda _settings: None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["qq", "discord"])
@pytest.mark.parametrize(
    ("outcome", "expected_failure"),
    [
        ("success", "none"),
        ("exception", "failed"),
        ("terminal", "failed"),
        ("action_required", "action_required"),
        ("pending", "idle_resumable"),
        ("cancel", "cancelled"),
        ("degraded", "runtime_degraded"),
    ],
)
async def test_auth_status_reports_only_observed_failure_across_reconstruction_and_retry(
    source, outcome, expected_failure
) -> None:
    state = ManagedAuthState(
        settings_available=True,
        managed_selected=True,
        managed_china=source == "qq",
        local_key_available=True,
        release_service_available=True,
        runtime_available=True,
        ingress_frozen=False,
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def execute(*_args, **_kwargs):
        calls.append(source)
        if len(calls) == 1:
            raise RuntimeError("controlled initial authentication failure")
        entered.set()
        await release.wait()
        if outcome == "exception":
            raise RuntimeError("controlled retry authentication failure")
        if outcome in {"terminal", "action_required", "pending"}:
            suffix = {
                "terminal": "retry",
                "action_required": "authorization_expired",
                "pending": "recovery_pending",
            }[outcome]
            return ManagedAuthExecutionResult(
                succeeded=False,
                delivery_ack_pending=outcome == "pending",
                message_key=f"{source}_auth.error.{suffix}",
            )
        return ManagedAuthExecutionResult(succeeded=True, runtime_rebuild="always")

    async def ensure_runtime(_mode):
        return outcome != "degraded"

    def build_owner():
        return ManagedAuthOwner(
            state_provider=lambda: state,
            pending_sink=lambda _pending: None,
            qq_executor=execute,
            discord_executor=execute,
            runtime_ensurer=ensure_runtime,
            usage_refresh_sink=lambda: None,
            message_sink=lambda *_args: None,
            result_sink=lambda _result: None,
            log_sink=lambda _message: None,
        )

    owner = build_owner()
    control = _managed_status_control(owner)

    async def attempt():
        if source == "qq":
            return await control.application.start_qq_managed_auth_from_dialog(
                qq_identity="synthetic-account", credential="synthetic-credential"
            )
        return await control.application.start_discord_managed_auth_from_dialog()

    initial = await control.query("auth.status", {})
    assert (initial["action"], initial["prompt_kind"], initial["failure_kind"]) == (
        "continue",
        source,
        "none",
    )
    assert calls == []
    assert await attempt() is not True
    failed = await control.query("auth.status", {})
    assert failed["action"] == "continue"
    assert failed["failure_kind"] == "failed"

    retry = asyncio.create_task(attempt())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        active = await control.query("auth.status", {})
        assert active["action"] == "in_progress"
        assert active["failure_kind"] == "none"
        assert owner.last_message_key is None
        assert await attempt() is not True
        assert len(calls) == 2
        assert (await control.query("auth.status", {}))["failure_kind"] == "none"
        if outcome == "cancel":
            retry.cancel()
            with pytest.raises(asyncio.CancelledError):
                await retry
        else:
            release.set()
            result = await retry
            assert (result is True) is (outcome in {"success", "degraded"})
    finally:
        release.set()
        if not retry.done():
            retry.cancel()
        await asyncio.gather(retry, return_exceptions=True)

    finished = await control.query("auth.status", {})
    assert finished["action"] == "continue"
    assert finished["failure_kind"] == expected_failure
    assert owner.pending is False
    reconstructed = _managed_status_control(build_owner())
    fresh = await reconstructed.query("auth.status", {})
    assert (fresh["action"], fresh["prompt_kind"], fresh["failure_kind"]) == (
        "continue",
        source,
        "none",
    )
    assert calls == [source, source]


@pytest.mark.asyncio
async def test_control_model_commands_download_import_delete_cancel_and_report_assets(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from puripuly_heart.app.services.model_assets import ModelAssetsApplication
    from puripuly_heart.app.services.model_assets_catalog import ModelAssetChoice
    from puripuly_heart.core.local_translation.assets import GemmaInstallState

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    monkeypatch.setattr(
        application_runtime, "default_http_extensions_dir", lambda: tmp_path / "extensions"
    )
    path = tmp_path / "settings.json"
    isolated_settings(path)

    class Provisioning:
        def __init__(self):
            self.requests = []
            self.release = asyncio.Event()
            self.started = asyncio.Event()
            self.cancelled = False
            self.snapshot = SimpleNamespace(activity_for=lambda backend: None)

        async def start_install(self, request, *, on_status=None):
            self.requests.append(request)
            self.started.set()
            await self.release.wait()
            return SimpleNamespace(
                cancelled=self.cancelled,
                failed_model_ids=(),
                failure_diagnostics=None,
                recovery_diagnostics=(),
                secondary_diagnostics=(),
            )

        async def cancel_install(self, backend, *, origin=None):
            self.cancelled = True
            self.release.set()

        async def delete_model(self, model_id):
            return None

    class Gemma:
        status = "missing"

        def install_state(self, model_id):
            return GemmaInstallState(self.status, tmp_path / "gemma")

        async def install_assets(self, **kwargs):
            self.kwargs = kwargs
            self.status = "ready"
            return SimpleNamespace(recovery_diagnostics=(), secondary_diagnostics=())

        async def delete_assets(self, model_id):
            self.status = "missing"

    provisioning, gemma = Provisioning(), Gemma()
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("isolated-models")
        app._provider.model_assets = ModelAssetsApplication(
            provisioning=lambda: provisioning,
            gemma=lambda: gemma,
            locale=lambda: "en",
            model_root=tmp_path / "models",
            choices=(
                ModelAssetChoice(
                    "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu",
                    "Granite",
                    "d",
                    "asr",
                    1,
                ),
                ModelAssetChoice("gemma-x", "Gemma", "d", "translation", 2, True, ("model.gguf",)),
            ),
        )

        status = await control.query("models.status", {})
        assert [item["status"] for item in status["assets"]] == ["missing", "missing"]

        download = await control.submit(
            "models.download",
            {
                "model_id": "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu",
                "source": "hf-mirror",
            },
            request_id="download",
        )
        await provisioning.started.wait()
        assert (await control.query("models.status", {}))["assets"][0]["status"] == "downloading"
        cancel = await control.submit(
            "models.cancel",
            {"model_id": "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu"},
            request_id="cancel",
        )
        assert (await control.wait(cancel["operation_id"], timeout=5))["status"] == "cancelled"
        cancelled = await control.wait(download["operation_id"], timeout=5)
        assert cancelled["status"] == "cancelled"
        assert provisioning.requests[0].preferred_source == "hf_mirror"

        missing = await control.submit(
            "models.import",
            {"model_id": "gemma-x", "directory": str(tmp_path)},
            request_id="import-missing",
        )
        failed = await control.wait(missing["operation_id"], timeout=5)
        assert failed["status"] == "failed" and failed["error"]["code"] == "missing_file"

        (tmp_path / "model.gguf").write_bytes(b"x")
        imported = await control.submit(
            "models.import",
            {"model_id": "gemma-x", "directory": str(tmp_path)},
            request_id="import",
        )
        done = await control.wait(imported["operation_id"], timeout=5)
        assert done["status"] == "applied" and done["asset"]["status"] == "installed"
        assert gemma.kwargs["source"] == "local"

        deleted = await control.submit(
            "models.delete", {"model_id": "gemma-x"}, request_id="delete"
        )
        removed = await control.wait(deleted["operation_id"], timeout=5)
        assert removed["status"] == "applied" and removed["asset"]["status"] == "missing"

        bad = await control.submit(
            "models.download",
            {"model_id": "gemma-x", "source": "mirror"},
            request_id="bad-source",
        )
        rejected = await control.wait(bad["operation_id"], timeout=5)
        assert rejected["status"] != "applied"
        assert rejected["error"]["code"] == "invalid_arguments"
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_retired_asr_control_inputs_publish_canonical_choices_and_preserve_local_intent(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    extensions = tmp_path / "extensions"
    extensions.mkdir()
    monkeypatch.setattr(application_runtime, "default_http_extensions_dir", lambda: extensions)
    path = tmp_path / "settings.json"
    isolated_settings(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["intent"]["languages"]["source_language"] = "fr"
    raw["intent"]["languages"]["peer_source_language"] = "ru"
    path.write_text(json.dumps(raw), encoding="utf-8")
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("cpu-migration-control")
        catalog = await control.query("settings.choices", {})
        local_choices = {
            "local_cpu_auto",
            "local_cohere_gpu",
            "local_gigaam",
            "local_fun_asr_nano",
            "local_cohere_nano",
            "local_kanaria_ja",
            "local_qwen_gpu",
        }
        for field in ("stt.provider", "peer_stt.provider"):
            choices = set(catalog["choices"][field])
            assert local_choices <= choices
            assert not choices & {
                "local_qwen",
                "local_parakeet_v3",
                "local_orukeet",
                "local_granite",
                "local_fun_asr_mlt_nano",
            }
        for index, (command, arguments, expected) in enumerate(
            (
                (
                    "provider.apply",
                    {"self": "local_cohere_nano", "peer": "local_gigaam"},
                    ("local_cohere_nano", "local_gigaam"),
                ),
                (
                    "provider.apply",
                    {"self": "local_parakeet_v3", "peer": "local_orukeet"},
                    ("local_cpu_auto", "local_cpu_auto"),
                ),
                (
                    "settings.apply",
                    {
                        "changes": {
                            "stt.provider": "local_qwen",
                            "peer_stt.provider": "local_orukeet",
                        }
                    },
                    ("local_cpu_auto", "local_cpu_auto"),
                ),
                (
                    "provider.apply",
                    {"channel": "peer", "provider": "local_cohere_nano"},
                    ("local_cpu_auto", "local_cohere_nano"),
                ),
            )
        ):
            admitted = await control.submit(command, arguments, request_id=f"cpu-migration-{index}")
            terminal = await control.wait(admitted["operation_id"], timeout=10)
            assert terminal["status"] in {"applied", "degraded"}
            current = (await control.query("settings.current", {}))["settings"]["intent"]
            assert (current["stt"]["provider"], current["peer_stt"]["provider"]) == expected
            assert current["languages"]["source_language"] == "fr"
            assert current["languages"]["peer_source_language"] == "ru"
            effective = (await control.query("providers.status", {}))["channels"]
            for channel, provider in zip(("self", "peer"), expected, strict=True):
                assert effective[channel]["selected_provider"] == provider
                assert effective[channel]["runtime_provider"] not in {
                    "local_qwen",
                    "local_parakeet_v3",
                    "local_orukeet",
                }
                assert not effective[channel]["effective_active"]
        persisted = json.loads(path.read_text(encoding="utf-8"))["intent"]
        assert persisted["stt"]["provider"] == "local_cpu_auto"
        assert persisted["peer_stt"]["provider"] == "local_cohere_nano"
    finally:
        await app.stop()


@pytest.mark.parametrize(
    ("device_id", "recovery"),
    [
        pytest.param("auto", None, id="auto"),
        pytest.param("vulkan-index-0", None, id="named"),
        pytest.param("vulkan:vulkan-index-0", None, id="force-vulkan"),
        pytest.param("auto", "failed", id="failed"),
        pytest.param("auto", "incomplete", id="incomplete"),
    ],
)
async def test_gpu_only_apply_preserves_saved_preference_through_runtime_outcome(
    tmp_path, monkeypatch, memory_osc_transports, device_id, recovery
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    stt = AppSettingsVNext().intent.stt
    isolated_settings(
        path,
        stt=replace(
            stt,
            provider=stt.provider if recovery is None else "local_qwen_gpu",
            gpu_device_id="previous-device",
        ),
    )
    app = compose_headless_application(path)
    try:
        await app.start()
        control = app.control()
        control.bind_instance("gpu-preference")
        if device_id != "auto":
            device = ASRWorkerDevice(
                device_id=device_id.removeprefix("vulkan:"),
                registry_index=0,
                name="Test GPU",
                description="Test GPU",
                device_type="discrete",
                memory_total_bytes=8_000_000_000,
                memory_free_bytes=4_000_000_000,
            )
            snapshot = control.pipeline.local_asr_runtime.snapshot
            control.gpu().observe_runtime(
                replace(snapshot, gpu=replace(snapshot.gpu, phase="idle", devices=(device,)))
            )
            choices = (await control.query("settings.choices", {}))["choices"]["stt.gpu_device_id"]
            assert any(
                choice["value"] == device.device_id and choice["available"] for choice in choices
            )
        current = await control.query("settings.current", {})
        original_bytes = path.read_bytes()
        rejected = await control.submit(
            "settings.apply",
            {"changes": {"stt.gpu_device_id": "unknown-device"}},
            request_id="invalid-gpu",
        )
        receipt = await control.wait(rejected["operation_id"], timeout=5)
        assert receipt["status"] == "rejected" and receipt["terminal"]
        assert receipt["error"]["code"] == "invalid_arguments"
        assert await control.query("settings.current", {}) == current
        assert path.read_bytes() == original_bytes

        attempts = []
        if recovery is not None:
            capture = control.pipeline.self_capture
            monkeypatch.setattr(capture, "_desired_active", True)
            runtime = control.pipeline.local_asr_runtime

            async def recover(request, *, quiesce):
                attempts.append(
                    (request.device_id, tuple(c.request.channel for c in request.channels))
                )
                if recovery == "failed":
                    capture.invalidate_intent()
                    raise RuntimeError("controlled GPU activation failure")
                return runtime.snapshot

            monkeypatch.setattr(runtime, "recover_gpu", recover)

        submitted = await control.submit(
            "settings.apply",
            {"changes": {"stt.gpu_device_id": device_id}},
            request_id="select-gpu",
            expected_revision=current["revision"],
        )
        receipt = await control.wait(submitted["operation_id"], timeout=5)
        expected = "applied" if recovery is None else "degraded"
        assert receipt["terminal"] and receipt["status"] == expected
        assert receipt["transaction"]["status"] == f"settings_commit_success_runtime_{expected}"
        assert attempts == ([] if recovery is None else [(device_id, ("self",))])
        updated = await control.query("settings.current", {})
        assert updated["revision"] == receipt["revision"] == current["revision"] + 1
        expected_intent = deepcopy(current["settings"]["intent"])
        expected_intent["stt"]["gpu_device_id"] = device_id
        assert updated["settings"]["intent"] == expected_intent
        assert app._input_runtime.self_capture.settings_provider().config.gpu_device_id == device_id
        persisted = json.loads(path.read_text(encoding="utf-8"))["intent"]
        assert persisted["stt"]["gpu_device_id"] == device_id
        channels = (await control.query("capture.channels", {}))["channels"]
        assert channels["self"]["desired_active"] is (recovery == "incomplete")
        assert not channels["self"]["effective_active"]
        assert not channels["peer"]["desired_active"]
    finally:
        await app.stop()


class _PeerRetryApplication(_ManagedStatusApplication):
    def __init__(self, outcome: bool) -> None:
        super().__init__(SimpleNamespace(auth=None))
        self.outcome = outcome
        self.retries = 0

    async def retry_peer_process_capture(self) -> bool:
        self.retries += 1
        return self.outcome


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_available", "outcome", "expected"),
    [
        (None, True, ("rejected", "no_faulted_process_capture", 0)),
        (False, True, ("rejected", "no_faulted_process_capture", 0)),
        (True, True, ("applied", None, 1)),
        (True, False, ("failed", None, 1)),
    ],
)
async def test_audio_retry_distinguishes_inapplicable_from_attempted_restart(
    retry_available, outcome, expected
) -> None:
    application = _PeerRetryApplication(outcome)
    pipeline = SimpleNamespace(
        current=(
            None
            if retry_available is None
            else SimpleNamespace(
                peer_capture=SimpleNamespace(
                    snapshot=SimpleNamespace(retry_available=retry_available)
                )
            )
        )
    )
    control = ApplicationControlOwner(
        application=application,
        settings=SimpleNamespace(
            committed_settings=AppSettingsVNext(), observe_commits=lambda _callback: None
        ),
        pipeline=pipeline,
        results=SettingsTransactionResultOwner(),
        events=ControlEvents(),
        provisioning=lambda: None,
        gpu=lambda: None,
        peer=lambda: None,
        calibration=lambda: None,
        gemma=lambda: None,
        sync_ui=lambda: None,
        locale_choices=("en",),
        localize=lambda key: key,
        gemma_selection=lambda _settings: None,
    )
    control.bind_instance("audio-retry-applicability")
    admitted = await control.submit("audio.retry", {}, request_id="audio-retry")
    terminal = await control.wait(admitted["operation_id"], timeout=5)
    status, reason, retries = expected
    assert terminal["terminal"] is True
    assert terminal["status"] == status
    assert terminal.get("reason") == reason
    assert application.retries == retries
