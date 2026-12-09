from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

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
    decode_plan,
)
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

    async def start(*, gemma=False):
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
                    intent.translation, model=TranslationModel.MANAGED_GEMMA.value, connection="cpu"
                ),
            )
        next_intent = replace(
            intent, peer_stt=replace(intent.peer_stt, provider="local_cohere_gpu")
        )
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
            plan = decode_plan(
                {"blocks": [[{"intent": key, "argument": arg}] for key, arg in ops]},
                DecisionContext(tuple(CatalogSlot(s.slot, s.alias, s.revision) for s in slots)),
            )
            executor = control.voice_execution
            executor.authorize(identity)
            executor.decision(
                VoiceDecisionOutcome(
                    identity, DecisionResult(DecisionStatus.ACCEPTED, "gemini", plan=plan)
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
    assert all(row["status"] == "unattempted" for row in blocked["occurrences"])
    assert host.path.read_bytes() == before and old_source.close_calls == 0
    assert not host.first.is_closed and host.capture.snapshot.effective_active
    host.snapshots.pop(0)
    applied = await host.execute(preset, STATUS)
    assert applied["status"] == "applied", applied
    assert (
        applied["occurrences"][0]["saved"]
        and applied["occurrences"][1]["observation"]["controls"]["listen"]["effective"]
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
        prefix = retired["occurrences"][0]
        assert prefix["saved"] and prefix["committed_revision"] > 0
        if apply_preset:
            assert prefix["status"] == "cancelled"
        else:
            fact = retired["occurrences"][1]["controls"]["listen"]
            assert prefix["status"] == "applied" and fact["status"] == "cancelled"
            assert fact["after"]["desired"] and not fact["after"]["effective"]
        assert retired["occurrences"][-1]["status"] == "unattempted"
        replacement = await host.control.wait(fresh, timeout=3)
        assert replacement["status"] == "applied", replacement
        assert replacement["occurrences"][-1]["observation"]["controls"]["listen"]["converged"]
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

    async def unavailable(**kwargs):
        attempts.append(kwargs["spec"].model_id)
        raise GemmaProvisioningError(
            "synthetic preparation failure", failure_code="download_failed"
        )

    monkeypatch.setattr(runtime, "_provisioner", unavailable)
    host = await peer_host(gemma=True)
    result = await host.execute(
        ("toggle_all", {"listen": True, "talk": "keep", "translation": "keep", "captions": False}),
        STATUS,
    )
    assert result["status"] == "applied", result
    state = result["occurrences"][1]["observation"]["controls"]
    assert (
        state["listen"]["effective"]
        and not state["translation"]["desired"]
        and not state["captions"]["desired"]
    )
    gemma = host.control.gemma()
    assert (
        attempts
        and gemma.snapshot.state == "failed"
        and gemma.snapshot.failure_diagnostics is not None
    )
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
    before = len(attempts)
    failed = await headless.operation(
        host.app, "translation.set", {"enabled": True}, "strict-gemma"
    )
    assert (
        failed["terminal"]
        and failed["status"] not in {"noop", "applied"}
        and len(attempts) > before
    )
    assert not host.app.state().translation_enabled and host.capture.snapshot.effective_active
    released = await host.execute(("toggle_translation", False), STATUS)
    assert released["status"] == "applied", released
    controls = released["occurrences"][1]["observation"]["controls"]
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
        transports[0].translations
        and host.capture.snapshot.effective_active
        and not host.http.requests
    )
