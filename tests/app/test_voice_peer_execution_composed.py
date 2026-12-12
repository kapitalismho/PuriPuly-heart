from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from puripuly_heart.app.services import preset_readiness
from puripuly_heart.app.wiring import wiring_local_asr_provider_runtime as runtime_wiring
from puripuly_heart.composition import application_runtime
from puripuly_heart.config import paths
from puripuly_heart.config.process_capture_resolution import ProcessCaptureResolver, ProcessSnapshot
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.preset_projection import snapshot_preset
from puripuly_heart.config.settings_vnext.preset_schema import PresetSlot
from puripuly_heart.config.settings_vnext.schema import (
    CaptureTargetIntent,
    ProcessCaptureTargetIntent,
)
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.config.translation_values import TranslationModel
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.local_translation.provisioning import GemmaProvisioningError
from puripuly_heart.core.voice_input.authority import VoiceInputIdentity
from puripuly_heart.core.voice_input.decision import (
    CatalogSlot,
    DecisionContext,
    DecisionResult,
    DecisionStatus,
    VoiceDecisionOutcome,
    bind_operation,
    make_settings,
)
from puripuly_heart.providers.llm.managed_gemma import HttpxManagedGemmaTransport
from tests.app import test_index_translation_composed as headless
from tests.app.test_preset_readiness import _install_model, _test_manifest
from tests.app.test_wiring_local_asr_provider_runtime import _ledger_speech_events
from tests.core.local_translation.test_gemma_runtime import _runtime as gemma_runtime
from tests.core.runtime.test_gpu_asr import FakeASRWorkerClient, FakeASRWorkerFactory
from tests.core.runtime.test_local_asr_provisioning import MutableProvisioningBackend, _all_states
from tests.core.runtime.test_local_asr_provisioning import _owner as provisioning_owner
from tests.core.runtime.test_self_capture_session import LoopHarness, RecordingSource

composed = headless.composed
EXE = r"C:\synthetic\peer.exe"
STATUS = ("status", None)
LISTEN = ("toggle_listen", True)


@pytest.fixture
async def peer_host(composed, tmp_path, monkeypatch):
    path, http, create = composed
    monkeypatch.setenv("SONIOX_API_KEY", "synthetic-not-used")
    assets = MutableProvisioningBackend(_all_states())
    monkeypatch.setattr(
        application_runtime,
        "create_local_asr_provisioning_owner",
        lambda **kwargs: provisioning_owner(assets, model_root=tmp_path, **kwargs),
    )
    first, second = FakeASRWorkerClient(), FakeASRWorkerClient()
    workers = FakeASRWorkerFactory([FakeASRWorkerClient(), first, second])
    monkeypatch.setattr(runtime_wiring, "DefaultASRWorkerProcessFactory", lambda: workers)
    monkeypatch.setattr(
        runtime_wiring, "local_gpu_model_path", lambda *, model_id: tmp_path / model_id
    )
    monkeypatch.setattr(preset_readiness, "load_local_stt_asset_manifest", _test_manifest)
    for model_id in LOCAL_GPU_MODEL_BY_PROVIDER.values():
        _install_model(paths.user_config_dir(), model_id)
    snapshots = [ProcessSnapshot(123, None, True, EXE, "first")]
    inventory = SimpleNamespace(snapshots=lambda: snapshots)

    def resolver_factory():
        return ProcessCaptureResolver(inventory, lambda: SimpleNamespace(available=True))

    loop = LoopHarness()
    sources = []
    history = []

    async def start(*, gemma=None, replace_translation=False, extra_workers=0):
        workers.clients.extend(FakeASRWorkerClient() for _ in range(extra_workers))
        base = load_vnext_settings(path).settings
        intent = replace(
            base.intent,
            peer_stt=replace(base.intent.peer_stt, provider="local_qwen_gpu"),
            languages=replace(
                base.intent.languages,
                peer_source_mode="manual",
                peer_source_language="ko",
                peer_target_language="en",
            ),
            desktop_audio=replace(
                base.intent.desktop_audio,
                capture_target=CaptureTargetIntent(
                    kind="process", process=ProcessCaptureTargetIntent.generic_executable(EXE)
                ),
            ),
        )
        if gemma:
            intent = replace(
                intent,
                translation=replace(
                    intent.translation, model=TranslationModel.MANAGED_GEMMA.value, connection=gemma
                ),
            )
        next_intent = replace(
            intent, peer_stt=replace(intent.peer_stt, provider="local_cohere_gpu")
        )
        if replace_translation:
            next_intent = replace(next_intent, translation=base.intent.translation)
        slot = PresetSlot(1, configuration=snapshot_preset(replace(base, intent=next_intent)))
        settings = replace(
            base,
            intent=replace(intent, presets=intent.presets.update(slot)),
            state=replace(
                base.state,
                peer_translation=replace(base.state.peer_translation, eula_accepted=True),
            ),
        )
        path.write_text(json.dumps(to_dict(settings)), encoding="utf-8")
        app, presentation = create()
        await app.start()
        presentation.projections["runtime_logging"].set_conversation_history_observer(
            history.append
        )
        control = app.control()
        capture = control.pipeline.current.peer_capture

        def source(config, target):
            result = RecordingSource()
            result.process_id = target.capture_descriptor.pid
            sources.append(result)
            return result

        monkeypatch.setattr(
            capture,
            "_target_resolver",
            replace(capture._target_resolver, resolver_factory=resolver_factory),
        )
        monkeypatch.setattr(capture, "_source_factory", source)
        monkeypatch.setattr(capture, "_vad_factory", lambda config: object())
        monkeypatch.setattr(capture, "_run_audio_loop", loop.run)
        turn = 0

        def accept(*ops):
            nonlocal turn
            turn += 1
            identity = VoiceInputIdentity("controlled-native-session", 1, turn)
            slots = control.settings.require_committed().intent.presets.slots
            context = DecisionContext(
                tuple(CatalogSlot(s.slot, s.alias, s.revision) for s in slots)
            )
            desired = make_settings(tuple(bind_operation(k, v, context) for k, v in ops))
            executor = control.voice_execution
            executor.authorize(identity)
            executor.decision(
                VoiceDecisionOutcome(
                    identity, DecisionResult(DecisionStatus.ACCEPTED, "local", settings=desired)
                )
            )
            return executor.last["operation_id"]

        async def execute(*ops):
            return await control.wait(accept(*ops), timeout=5)

        return SimpleNamespace(
            app=app,
            presentation=presentation,
            control=control,
            accept=accept,
            execute=execute,
            capture=capture,
            sources=sources,
            path=path,
            snapshots=snapshots,
            inventory=inventory,
            runtime=control.pipeline.local_asr_runtime,
            loop=loop,
            first=first,
            second=second,
            http=http,
            history=history,
        )

    return start


async def test_coordinated_gpu_preset_guards_process_before_prefix_but_in_place_handoff_survives(
    peer_host, monkeypatch
):
    host = await peer_host()
    assert (await host.execute(LISTEN))["status"] == "applied"
    assert (
        host.runtime.snapshot.gpu.configured_model_id
        == LOCAL_GPU_MODEL_BY_PROVIDER["local_qwen_gpu"]
    )
    (old_source,) = host.sources
    host.snapshots.append(ProcessSnapshot(456, None, True, EXE, "second"))
    assert (await host.execute(LISTEN))["status"] == "noop"
    assert (await host.execute(("set_peer_source", "ja")))["status"] == "applied"
    assert host.sources == [old_source] and old_source.close_calls == 0
    before = host.path.read_bytes()

    async def unexpected_caption_start(*args, **kwargs):
        pytest.fail("caption mutation dispatched before resolving preset target")

    monkeypatch.setattr(type(host.app), "set_overlay_enabled", unexpected_caption_start)
    preset = ("apply_preset", 1)
    blocked = await host.execute(("toggle_captions", True), preset, STATUS)
    assert blocked["status"] == "rejected" and blocked["reason"] == "ambiguous", blocked
    assert all(row["status"] == "unattempted" for row in blocked["goals"])
    assert blocked["goals"][0]["intent"] == "apply_preset"
    assert host.path.read_bytes() == before and old_source.close_calls == 0
    assert not host.first.is_closed and host.capture.snapshot.effective_active
    host.snapshots.pop(0)
    applied = await host.execute(preset, STATUS)
    assert applied["status"] == "applied", applied
    assert (
        applied["goals"][0]["saved"]
        and applied["goals"][1]["observation"]["controls"]["listen"]["effective"]
    )
    assert load_vnext_settings(host.path).settings.intent.peer_stt.provider == "local_cohere_gpu"
    assert (
        host.runtime.snapshot.gpu.configured_model_id
        == LOCAL_GPU_MODEL_BY_PROVIDER["local_cohere_gpu"]
    )
    assert host.first.is_closed and not host.second.is_closed
    assert (
        len(host.sources) == 2 and old_source.close_calls == 1 and not host.sources[1].close_calls
    )


async def test_dispatch_target_inventory_retains_physical_workers_until_drained(peer_host):
    host = await peer_host()
    gate = threading.Event()
    loop = asyncio.get_running_loop()
    entered = asyncio.Queue()
    started, finished = [], []

    def snapshots():
        index = len(started) + 1
        started.append(index)
        if index in (2, 4):
            loop.call_soon_threadsafe(entered.put_nowait, index)
            gate.wait()
        finished.append(index)
        return host.snapshots

    host.inventory.snapshots = snapshots
    try:
        for index in (2, 4):
            op = host.accept(LISTEN, STATUS)
            assert await asyncio.wait_for(entered.get(), 2) == index
            await host.control.cancel(op)
            result = await host.control.wait(op, timeout=2)
            assert result["terminal"] and result["status"] == "cancelled"
        refused = await host.execute(LISTEN)
        assert refused["status"] == "rejected" and refused["reason"] == "execution_cleanup_busy"
        assert started == [1, 2, 3, 4] and finished == [1, 3]
        changed = await headless.operation(
            host.app, "presets.rename", {"slot": 1, "alias": "Studio"}, "ordinary-rename"
        )
        assert (
            changed["status"] == "applied"
            and load_vnext_settings(host.path).settings.intent.presets.resolve(1).alias == "Studio"
        )
        drain = asyncio.create_task(host.control.drain_operations())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(drain), 0.03)
    finally:
        gate.set()
        await host.control.drain_operations()
    await drain
    assert sorted(finished) == started and not host.sources
    assert (await host.execute(LISTEN))["status"] == "applied"
    assert len(host.sources) == 1 and host.capture.snapshot.effective_active


@pytest.mark.parametrize("apply_preset", [False, True])
async def test_retired_source_start_read_cannot_attach_or_close_replacement(
    peer_host, apply_preset
):
    host = await peer_host()
    if apply_preset:
        assert (await host.execute(LISTEN))["status"] == "applied"
    gate = threading.Event()
    entered, exited = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    calls = []

    def snapshots():
        selected = tuple(host.snapshots)
        calls.append(selected)
        if len(calls) == 3:
            loop.call_soon_threadsafe(entered.set)
            gate.wait()
            exited.set()
        return selected

    host.inventory.snapshots = snapshots
    ops = [("apply_preset", 1)] if apply_preset else [("set_peer_source", "ja"), LISTEN]
    old = host.accept(*ops, STATUS)
    try:
        await asyncio.wait_for(entered.wait(), 3)
        assert host.capture.snapshot.state.value == "target_resolving"
        assert not host.capture.snapshot.effective_active
        saved = load_vnext_settings(host.path).settings.intent
        if apply_preset:
            assert saved.peer_stt.provider == "local_cohere_gpu"
        else:
            assert saved.languages.peer_source_language == "ja"
        host.snapshots[:] = [ProcessSnapshot(456, None, True, EXE, "replacement")]
        fresh = host.accept(LISTEN, STATUS)
        retired = await host.control.wait(old, timeout=2)
        assert retired["terminal"] and retired["status"] == "cancelled", retired
        prefix = retired["goals"][0]
        assert prefix["saved"] and prefix["committed_revision"] > 0
        if apply_preset:
            assert prefix["status"] == "cancelled"
        else:
            fact = retired["goals"][1]["controls"]["listen"]
            assert prefix["status"] == "applied" and fact["status"] == "cancelled"
            assert fact["after"]["desired"] and not fact["after"]["effective"]
        assert retired["goals"][-1]["status"] == "unattempted"
        replacement = await host.control.wait(fresh, timeout=3)
        assert replacement["status"] == "applied", replacement
        assert replacement["goals"][-1]["observation"]["controls"]["listen"]["converged"]
        assert not exited.is_set()
        live = host.sources[-1]
        count = len(host.sources)
        assert count == (2 if apply_preset else 1) and not live.close_calls
        assert live.process_id == 456
    finally:
        gate.set()
        await host.control.drain_operations()
    assert exited.is_set() and host.capture.snapshot.effective_active
    assert len(host.sources) == count and host.sources[-1] is live and not live.close_calls
    call = host.loop.calls[-1]
    start, end = _ledger_speech_events(call["segment_ledger"], content_samples=1600)
    await call["sink"].handle_owned_vad_event(start)
    await call["sink"].handle_owned_vad_event(end)
    await headless.wait_until(
        lambda: any(
            r.speaker_channel == "peer" and r.transcript_text == "peer-1" for r in host.history
        )
    )


async def test_listen_survives_managed_model_prepare_failure_and_publishes_ordinary_peer_history(
    peer_host, tmp_path, monkeypatch
):
    runtime, _, _, transports, _, _ = gemma_runtime(tmp_path)
    monkeypatch.setattr(
        application_runtime, "create_managed_gemma_runtime", lambda **kwargs: runtime
    )
    provision = runtime._provisioner
    attempts = []
    started, proceed = asyncio.Event(), asyncio.Event()

    async def unavailable(**kwargs):
        attempts.append(kwargs["spec"].model_id)
        started.set()
        await proceed.wait()
        raise GemmaProvisioningError(
            "synthetic preparation failure", failure_code="download_failed"
        )

    monkeypatch.setattr(runtime, "_provisioner", unavailable)
    host = await peer_host(gemma="cpu")
    result = await host.execute(
        ("toggle_all", {"listen": True, "talk": "keep", "translation": "keep", "captions": False}),
        STATUS,
    )
    assert result["status"] == "applied", result
    state = result["goals"][1]["observation"]["controls"]
    assert (
        state["listen"]["effective"]
        and not state["translation"]["desired"]
        and not state["captions"]["desired"]
    )
    gemma = host.control.gemma()
    await asyncio.wait_for(started.wait(), 2)
    assert gemma.snapshot.state in {"checking", "downloading", "preparing"}
    assert host.capture.snapshot.effective_active and not transports
    await asyncio.wait_for(host.loop.started.wait(), 2)
    call = host.loop.calls[-1]
    start, end = _ledger_speech_events(call["segment_ledger"], content_samples=1600)
    await call["sink"].handle_owned_vad_event(start)
    await call["sink"].handle_owned_vad_event(end)
    await headless.wait_until(
        lambda: any(
            record.speaker_channel == "peer"
            and record.transcript_text == "peer-1"
            and record.translation_text is None
            and record.metadata["disposition"] == "source_only"
            for record in host.history
        )
    )
    assert not transports and not host.app.state().translation_enabled
    proceed.set()
    await headless.wait_until(lambda: gemma.snapshot.state == "failed")
    assert gemma.snapshot.failure_diagnostics is not None
    started.clear()
    proceed.clear()
    before = len(attempts)
    receipt = await host.control.submit(
        "translation.set", {"enabled": True}, request_id="strict-gemma"
    )
    try:
        async with asyncio.timeout(3):
            await started.wait()
            assert not (await host.control.operation(receipt["operation_id"]))["terminal"]
            peer = host.control.peer().owner
            await peer.set_enabled(False, enable_captions=False)
            assert not host.capture.snapshot.effective_active
            assert not (await host.control.operation(receipt["operation_id"]))["terminal"]
            await peer.set_enabled(True, enable_captions=False)
            assert host.capture.snapshot.effective_active
    finally:
        proceed.set()
    failed = await host.control.wait(receipt["operation_id"], timeout=3)
    assert (
        failed["terminal"]
        and failed["status"] not in {"noop", "applied"}
        and len(attempts) > before
    )
    assert not host.app.state().translation_enabled and host.capture.snapshot.effective_active
    released = await host.execute(("toggle_translation", False), STATUS)
    assert released["status"] == "applied", released
    controls = released["goals"][1]["observation"]["controls"]
    assert controls["listen"]["effective"] and not controls["translation"]["desired"]
    monkeypatch.setattr(runtime, "_provisioner", provision)
    restored = await headless.operation(
        host.app, "translation.set", {"enabled": True}, "restored-gemma"
    )
    assert restored["status"] == "applied" and gemma.snapshot.state == "ready", restored
    assert (
        await headless.operation(host.app, "text.submit", {"text": "ordinary text"}, "translated")
    )["status"] == "applied"
    await headless.wait_until(lambda: host.presentation.dashboard.translation == "translated")
    assert (
        any(
            "ordinary text" in message
            for transport in transports
            for _, message in transport.translations
        )
        and host.capture.snapshot.effective_active
        and not host.http.requests
    )


async def test_listen_reports_source_only_through_gpu_and_cpu_template_failures(
    peer_host, tmp_path, monkeypatch
):
    requests = []

    def fail_template(request):
        requests.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        assert request.url.path == "/apply-template"
        return httpx.Response(503, json={"error": "unavailable"})

    def transport(url):
        result = HttpxManagedGemmaTransport(url)
        result._client = httpx.AsyncClient(
            base_url=url, transport=httpx.MockTransport(fail_template)
        )
        return result

    runtime, commands, _, _, _, _ = gemma_runtime(tmp_path, transport_builder=transport)
    monkeypatch.setattr(
        application_runtime, "create_managed_gemma_runtime", lambda **kwargs: runtime
    )
    host = await peer_host(gemma="gpu")
    result = await host.execute(LISTEN, STATUS)
    assert (
        result["status"] == "applied"
        and result["goals"][1]["observation"]["controls"]["listen"]["effective"]
    )
    gemma = host.control.gemma()
    await headless.wait_until(lambda: gemma.snapshot.state == "failed")
    assert [cmd[0] for cmd in commands] == [
        str(tmp_path / mode / "llama-server.exe") for mode in ("gpu", "cpu")
    ]
    assert requests.count("/apply-template") == 2
    failure = gemma.snapshot.failure_diagnostics
    assert failure.category == "lifecycle" and failure.code == "model_assets.runtime_failed"
    assert any(
        cause.category == "service_unavailable" and cause.status_code == 503
        for cause in failure.causes
    )
    assert not host.app.state().translation_enabled
    await asyncio.wait_for(host.loop.started.wait(), 2)
    call = host.loop.calls[-1]
    for event in _ledger_speech_events(call["segment_ledger"], content_samples=1600):
        await call["sink"].handle_owned_vad_event(event)
    await headless.wait_until(
        lambda: any(
            r.speaker_channel == "peer"
            and r.transcript_text == "peer-1"
            and r.translation_text is None
            and r.metadata["disposition"] == "source_only"
            for r in host.history
        )
    )


@pytest.mark.parametrize("retire", ["replace", "close", "off"])
async def test_optional_listen_preparation_retirement_never_launches_old_runtime(
    peer_host, tmp_path, monkeypatch, retire
):
    runtime, commands, _, _, _, _ = gemma_runtime(tmp_path)
    entered, cancelled, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    attempts = []

    async def provision(**kwargs):
        attempts.append(kwargs["cancel_event"])
        if len(attempts) == 1:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                await finish.wait()

    monkeypatch.setattr(runtime, "_provisioner", provision)
    monkeypatch.setattr(
        application_runtime, "create_managed_gemma_runtime", lambda **kwargs: runtime
    )
    host = await peer_host(
        gemma="cpu", replace_translation=True, extra_workers=2 if retire == "off" else 0
    )
    assert (await host.execute(LISTEN, STATUS))["status"] == "applied"
    await asyncio.wait_for(entered.wait(), 2)
    gemma = host.control.gemma()
    task = None
    try:
        if retire == "replace":
            task = asyncio.create_task(host.execute(("apply_preset", 1), STATUS))
        elif retire == "close":
            task = asyncio.create_task(host.app.stop())
        else:
            for _ in range(3):
                assert (await host.execute(("toggle_listen", False)))["status"] == "applied"
                assert (await host.execute(LISTEN))["status"] == "applied"
        await asyncio.wait_for(cancelled.wait(), 2)
        assert len(attempts) == 1 and attempts[0].is_set() and not commands
    finally:
        finish.set()
        result = await asyncio.wait_for(task, 5) if task is not None else None
    if retire == "off":
        await headless.wait_until(lambda: gemma.snapshot.state == "ready")
        assert len(attempts) == 2 and len(commands) == 1 and host.capture.snapshot.effective_active
        assert (await host.execute(("toggle_listen", False)))["status"] == "applied"
        await headless.wait_until(lambda: gemma.snapshot.state == "idle")
    else:
        assert not commands and gemma.snapshot.state != "ready"
        if retire == "replace":
            assert result["status"] == "applied", result
            assert host.capture.snapshot.effective_active
            assert (
                load_vnext_settings(host.path).settings.intent.translation.model
                != TranslationModel.MANAGED_GEMMA
            )
        else:
            assert not host.capture.snapshot.effective_active
