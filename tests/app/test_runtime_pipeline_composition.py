from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from puripuly_heart.app.wiring import wiring_direct_voice as direct_voice_module
from puripuly_heart.app.wiring import wiring_runtime_pipeline as runtime_pipeline_module
from puripuly_heart.app.wiring.wiring_local_asr_provider_runtime import (
    LocalASRProviderRuntimeFactory,
    SharedSTTProviderFactory,
)
from puripuly_heart.app.wiring.wiring_provider_runtime import (
    project_translation_runtime_settings_from_vnext,
)
from puripuly_heart.app.wiring.wiring_runtime_pipeline import (
    RuntimePipelineLauncher,
    RuntimePipelineResourceOwner,
    compose_runtime_pipeline,
    runtime_pipeline_inputs_from_vnext,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_peer_capture_session_config_from_vnext,
    build_self_capture_session_config_from_vnext,
)
from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import (
    replace_translation_runtime_enabled,
    replace_translation_runtime_settings,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    ASR_LLM_VOICE_ROUTE,
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
)
from puripuly_heart.core.audio.gate import VrcMicAudioGate
from puripuly_heart.core.clock import SystemClock
from puripuly_heart.core.osc.receiver import VrcMicState
from puripuly_heart.core.runtime.prebuilt_local_asr_provider_runtime import (
    PrebuiltLocalASRProviderRuntimeFactory,
)
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.stt.backend import STTRecognitionUnit
from puripuly_heart.core.translation_backend import TranslationBackend, TranslationBackendRequest
from puripuly_heart.domain.events import STTFinalEvent, UIEventType
from puripuly_heart.domain.models import Transcript, Translation
from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity


class ManagedRelease:
    service = None

    async def rebuild(self, *, secrets: object) -> None:
        _ = secrets


class RecordingSender:
    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events
        self.closed = False

    def close(self) -> None:
        self.closed = True
        if self.events is not None:
            self.events.append("sender")


class RecordingChatbox:
    def __init__(self) -> None:
        self.messages: list[object] = []

    def enqueue(self, message: object) -> None:
        self.messages.append(message)

    def send_typing(self, is_typing: bool) -> None:
        _ = is_typing

    def set_typing_reason(self, reason: str, active: bool) -> None:
        _ = reason, active

    def clear_typing_reasons(self) -> None:
        return

    def process_due(self) -> None:
        return

    def send_immediate(self, text: str) -> tuple[bool, None]:
        _ = text
        return True, None


class CaptureOwner:
    def __init__(self, label: str, events: list[str] | None = None) -> None:
        self.label = label
        self.events = events
        self.publication_generation_activated = None
        self.publication_generation_retired = None

    async def prepare_provider(self, config: object) -> object:
        _ = config
        return SimpleNamespace(provider_status=SimpleNamespace(value="ready"))

    def bind_publication_generation_observer(self, *, activated, retired) -> None:
        self.publication_generation_activated = activated
        self.publication_generation_retired = retired

    async def close(self) -> None:
        if self.events is not None:
            self.events.append(self.label)


def test_pipeline_reports_translation_error_before_invalid_self_capture_options() -> None:
    base = AppSettingsVNext()
    stt = replace(
        base.intent.stt,
        provider="custom_realtime",
        custom=replace(base.intent.stt.custom, extra={"audio": {}}),
    )
    invalid_self = replace(base, intent=replace(base.intent, stt=stt))
    invalid_both = replace(
        invalid_self,
        intent=replace(
            invalid_self.intent,
            translation=replace(base.intent.translation, model="unknown-model"),
        ),
    )

    with pytest.raises(ValueError, match="model must be one of"):
        runtime_pipeline_inputs_from_vnext(invalid_both, peer_translation_enabled=False)
    with pytest.raises(ValueError, match="reserved Custom STT extra key: audio"):
        runtime_pipeline_inputs_from_vnext(invalid_self, peer_translation_enabled=False)


@pytest.mark.asyncio
async def test_pipeline_composes_each_durable_owner_once_and_injects_same_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setattr(
        runtime_pipeline_module,
        "create_translation_backend",
        lambda *_a, **_k: None,
    )
    sender = RecordingSender()
    chatbox = RecordingChatbox()
    monkeypatch.setattr(runtime_pipeline_module, "VrchatOscUdpSender", lambda *_a, **_k: sender)
    monkeypatch.setattr(runtime_pipeline_module, "ChatboxPaginator", lambda *_a, **_k: chatbox)
    captured: dict[str, tuple[object, ...]] = {}

    def self_capture(*args: object) -> CaptureOwner:
        captured["self"] = args
        return CaptureOwner("self")

    def peer_capture(*args: object) -> CaptureOwner:
        captured["peer"] = args
        return CaptureOwner("peer")

    pipeline = await compose_runtime_pipeline(
        inputs=runtime_pipeline_inputs_from_vnext(
            AppSettingsVNext(), peer_translation_enabled=False
        ),
        secrets=InMemorySecretStore(),
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=None,
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
            self_provider=None,
            peer_provider=None,
        ),
        self_capture_factory=self_capture,
        peer_capture_factory=peer_capture,
        vrc_mic_state=None,
        vrc_mic_audio_gate=None,
        receiver_active=False,
        stt_failure_sink=lambda _message: None,
    )

    assert pipeline.translation_output_projection is not None
    assert pipeline.translation_output_projection.output_runtime is pipeline.output_runtime
    assert (
        pipeline.peer_translation_channel.output_projection
        is pipeline.translation_output_projection
    )
    assert pipeline.self_translation_channel.runtime is pipeline.self_runtime
    assert pipeline.peer_translation_channel.runtime is pipeline.peer_runtime
    assert pipeline.peer_translation_channel.translation_turns is pipeline.translation_turns
    assert pipeline.self_translation_channel.translation_turns is pipeline.translation_turns
    assert pipeline.translation_requests.context_resolver is pipeline.context_resolver
    assert pipeline.peer_translation_channel.diagnostics is pipeline.translation_diagnostics
    assert pipeline.peer_translation_channel.local_asr_runtime is pipeline.local_asr_runtime
    assert pipeline.translation_requests.provider_runtime is pipeline.llm_runtime
    assert pipeline.peer_translation_channel.translation_requests is pipeline.translation_requests
    assert pipeline.self_translation_channel.translation_requests is pipeline.translation_requests
    assert pipeline.translation_requests.presentation is pipeline.translation_output_projection
    assert pipeline.resource_owner.output_runtime is pipeline.output_runtime
    assert pipeline.resource_owner.local_asr_runtime is pipeline.local_asr_runtime
    assert pipeline.resource_owner.self_translation_channel is pipeline.self_translation_channel
    assert pipeline.resource_owner.peer_translation_channel is pipeline.peer_translation_channel
    assert captured["self"] == (
        pipeline.self_translation_channel,
        pipeline.local_asr_runtime,
        pipeline.self_translation_channel,
        pipeline.vrc_mic_audio_gate,
    )
    assert captured["peer"] == (
        pipeline.peer_translation_channel,
        pipeline.local_asr_runtime,
        pipeline.peer_translation_channel,
    )


@pytest.mark.asyncio
async def test_pipeline_binds_stt_event_ingress_observer_to_translation_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setattr(
        runtime_pipeline_module,
        "create_translation_backend",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        runtime_pipeline_module,
        "VrchatOscUdpSender",
        lambda *_a, **_k: RecordingSender(),
    )
    monkeypatch.setattr(
        runtime_pipeline_module,
        "ChatboxPaginator",
        lambda *_a, **_k: RecordingChatbox(),
    )
    inner = SharedSTTProviderFactory(
        secrets=object(),
        clock=SystemClock(),
        reset_deadline_s=1.0,
        gpu_model_path=Path("gpu.gguf"),
    )
    asr_factory = LocalASRProviderRuntimeFactory(
        provider_factory=inner,
        provisioning=object(),
        clock=SystemClock(),
    )

    pipeline = await compose_runtime_pipeline(
        inputs=runtime_pipeline_inputs_from_vnext(
            AppSettingsVNext(), peer_translation_enabled=False
        ),
        secrets=InMemorySecretStore(),
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=None,
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        local_asr_factory=lambda _secrets: asr_factory,
        self_capture_factory=lambda *_args: CaptureOwner("self"),
        peer_capture_factory=lambda *_args: CaptureOwner("peer"),
        vrc_mic_state=None,
        vrc_mic_audio_gate=None,
        receiver_active=False,
        stt_failure_sink=lambda _message: None,
    )

    recorded = []
    pipeline.translation_diagnostics.overlay_diagnostics = SimpleNamespace(
        record_stt=lambda event, **fields: recorded.append((event, fields))
    )
    observer = inner.event_ingress_observer
    assert observer is not None
    try:
        observer("event_received", channel="self", event_type="final")
        observer("event_received", channel="peer", event_type="partial")
        assert recorded == [
            ("event_received", {"channel": "self", "event_type": "final"}),
            ("event_received", {"channel": "peer", "event_type": "partial"}),
        ]
    finally:
        await pipeline.resource_owner.close()


@pytest.mark.asyncio
async def test_managed_gemma_startup_constructs_provider_without_preparing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []
    activation_runtime = object()

    class ManagedGemma:
        runtime = activation_runtime

        async def prepare(self, _selection: object) -> object:
            events.append("prepare")
            raise AssertionError("compose must not prepare managed Gemma")

        async def deactivate(self) -> None:
            events.append("deactivate")

    class Provider:
        async def close(self) -> None:
            events.append("close")

    def create_backend(**kwargs: object) -> Provider:
        events.append("create")
        assert kwargs["managed_gemma_runtime"] is activation_runtime
        assert kwargs["managed_gemma_release"] is runtime_pipeline_module.noop_managed_gemma_release
        return Provider()

    monkeypatch.setattr(runtime_pipeline_module, "create_translation_backend", create_backend)
    monkeypatch.setattr(
        runtime_pipeline_module,
        "VrchatOscUdpSender",
        lambda *_a, **_k: RecordingSender(),
    )
    monkeypatch.setattr(
        runtime_pipeline_module,
        "ChatboxPaginator",
        lambda *_a, **_k: RecordingChatbox(),
    )
    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            translation=replace(
                baseline.intent.translation,
                model="managed_gemma",
                connection="gpu",
            ),
        ),
    )

    pipeline = await compose_runtime_pipeline(
        inputs=runtime_pipeline_inputs_from_vnext(settings, peer_translation_enabled=False),
        secrets=InMemorySecretStore(),
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=None,
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        managed_gemma=ManagedGemma(),
        local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
            self_provider=None,
            peer_provider=None,
        ),
        self_capture_factory=lambda *_args: CaptureOwner("self"),
        peer_capture_factory=lambda *_args: CaptureOwner("peer"),
        vrc_mic_state=None,
        vrc_mic_audio_gate=None,
        receiver_active=False,
        stt_failure_sink=lambda _message: None,
    )

    assert events == ["create"]
    await pipeline.resource_owner.close_llm()
    assert events[-1] == "close"
    assert not pipeline.translation_turns.channel_ingress_open("self")
    assert not pipeline.translation_turns.channel_ingress_open("peer")
    await pipeline.start_callbacks.start_output(False)
    await pipeline.start_callbacks.open_self_ingress()
    await pipeline.start_callbacks.open_peer_ingress()
    await pipeline.start_callbacks.start_translation_turns()
    await pipeline.start_callbacks.start_local_asr()
    assert pipeline.translation_turns.channel_ingress_open("self")
    assert pipeline.translation_turns.channel_ingress_open("peer")
    await pipeline.resource_owner.close()
    assert not pipeline.translation_turns.channel_ingress_open("self")
    assert not pipeline.translation_turns.channel_ingress_open("peer")
    with pytest.raises(RuntimeError, match="closed"):
        await pipeline.translation_turns.start()


@pytest.mark.asyncio
async def test_pipeline_composition_preserves_runtime_configuration_and_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_kwargs: dict[str, object] = {}
    osc_kwargs: dict[str, object] = {}
    runtime_logging = object()

    def create_llm(*_args: object, **kwargs: object) -> None:
        llm_kwargs.update(kwargs)
        return None

    def create_osc(*_args: object, **kwargs: object) -> RecordingChatbox:
        osc_kwargs.update(kwargs)
        return RecordingChatbox()

    monkeypatch.setattr(runtime_pipeline_module, "create_translation_backend", create_llm)
    monkeypatch.setattr(
        runtime_pipeline_module,
        "VrchatOscUdpSender",
        lambda *_a, **_k: RecordingSender(),
    )
    monkeypatch.setattr(runtime_pipeline_module, "ChatboxPaginator", create_osc)

    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            osc=replace(
                baseline.intent.osc,
                chatbox_include_source=False,
                vrc_mic_intercept=True,
            ),
            languages=replace(
                baseline.intent.languages,
                peer_source_language="ja",
                peer_target_language="en",
            ),
        ),
    )
    original_state = VrcMicState(muted=False)
    gate = VrcMicAudioGate(state=original_state, enabled=False)

    pipeline = await compose_runtime_pipeline(
        inputs=runtime_pipeline_inputs_from_vnext(settings, peer_translation_enabled=False),
        secrets=InMemorySecretStore(),
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=runtime_logging,
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
            self_provider=None,
            peer_provider=None,
        ),
        self_capture_factory=lambda *_args: CaptureOwner("self"),
        peer_capture_factory=lambda *_args: CaptureOwner("peer"),
        vrc_mic_state=None,
        vrc_mic_audio_gate=gate,
        receiver_active=True,
        stt_failure_sink=lambda _message: None,
    )

    config = pipeline.translation_runtime_configuration.snapshot().value
    assert config.chatbox_include_source is False
    assert config.peer_source_language == "ja"
    assert config.peer_target_language == "en"
    assert pipeline.translation_diagnostics.runtime_logging is runtime_logging
    assert llm_kwargs["runtime_logging"] is runtime_logging
    assert osc_kwargs["runtime_logging"] is runtime_logging
    assert pipeline.vrc_mic_audio_gate is gate
    assert pipeline.vrc_mic_state is not original_state
    assert gate.state is pipeline.vrc_mic_state
    assert gate.enabled is True
    assert gate.receiver_active is True
    await pipeline.resource_owner.close()


@pytest.mark.asyncio
async def test_pipeline_launcher_replaces_owned_runtime_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []

    class PriorSelf:
        async def close(self) -> None:
            events.append("close_previous")

    class PeerApplication:
        last_intent_enabled = False

        async def replace_runtime(self, runtime: object) -> None:
            events.append(("replace_peer", runtime))

    new_self = CaptureOwner("self")
    new_peer = CaptureOwner("peer")
    pipeline = SimpleNamespace(
        prepare_self_provider=True,
        self_capture=new_self,
        peer_capture=new_peer,
    )

    async def compose(**_kwargs: object) -> object:
        events.append("compose")
        return pipeline

    monkeypatch.setattr(runtime_pipeline_module, "compose_runtime_pipeline", compose)
    peer_application = PeerApplication()

    async def configure_vrc_mic(**kwargs: object) -> None:
        events.append(("configure_vrc_mic", kwargs["enabled"]))

    launcher = RuntimePipelineLauncher(
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=object(),
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        local_asr_factory=lambda _secrets: object(),
        self_capture_factory=lambda *_args: new_self,
        peer_capture_factory=lambda *_args: new_peer,
        previous_self_capture=lambda: PriorSelf(),
        component_sink=lambda components: events.append(("apply", components)),
        peer_application=lambda: peer_application,
        configure_vrc_mic=configure_vrc_mic,
        stt_failure_sink=lambda message: events.append(("failure", message)),
        cleanup_failure_sink=lambda _message, _exception: None,
    )
    result = await launcher.launch(
        runtime_pipeline_inputs_from_vnext(AppSettingsVNext(), peer_translation_enabled=True),
        secrets=object(),
        vrc_mic_state=None,
        vrc_mic_audio_gate=None,
        receiver_active=False,
    )

    assert result is pipeline
    assert events[0] == "compose"
    assert events[1] == "close_previous"
    assert events[2:4] == [
        ("apply", pipeline),
        ("replace_peer", new_peer),
    ]
    assert events[4:] == [
        ("configure_vrc_mic", False),
    ]
    assert peer_application.last_intent_enabled is True


@pytest.mark.asyncio
async def test_pipeline_output_keeps_peer_off_chatbox_and_channels_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingOverlay:
        def __init__(self) -> None:
            self.events: list[object] = []

        async def emit(self, event: object) -> None:
            self.events.append(event)

        def active_self_overlay_metadata(self) -> None:
            return None

    chatbox = RecordingChatbox()
    overlay = RecordingOverlay()

    monkeypatch.setattr(
        runtime_pipeline_module,
        "create_translation_backend",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        runtime_pipeline_module,
        "VrchatOscUdpSender",
        lambda *_a, **_k: RecordingSender(),
    )
    monkeypatch.setattr(runtime_pipeline_module, "ChatboxPaginator", lambda *_a, **_k: chatbox)

    pipeline = await compose_runtime_pipeline(
        inputs=runtime_pipeline_inputs_from_vnext(
            AppSettingsVNext(), peer_translation_enabled=False
        ),
        secrets=InMemorySecretStore(),
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=None,
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
            self_provider=None,
            peer_provider=None,
        ),
        self_capture_factory=lambda *_args: CaptureOwner("self"),
        peer_capture_factory=lambda *_args: CaptureOwner("peer"),
        vrc_mic_state=None,
        vrc_mic_audio_gate=None,
        receiver_active=False,
        stt_failure_sink=lambda _message: None,
    )
    peer_owner = pipeline.peer_translation_channel
    output_projection = pipeline.translation_output_projection
    assert output_projection is not None
    await pipeline.start_callbacks.start_output(False)
    await pipeline.start_callbacks.open_self_ingress()
    await pipeline.start_callbacks.open_peer_ingress()
    await pipeline.start_callbacks.start_translation_turns()
    await pipeline.start_callbacks.start_local_asr()
    await output_projection.replace_overlay_sink(overlay)
    pipeline.output_runtime.activate_peer_generation(1)

    async def drain_ui_events() -> None:
        while True:
            await pipeline.ui_events.get()

    ui_drain = asyncio.create_task(drain_ui_events())

    self_id = (
        await pipeline.self_translation_channel.submit_text(
            "manual self text",
            source="You",
        )
    ).turn_id
    parent_id = uuid4()
    existing_peer_ids = set(peer_owner.runtime.utterances)
    await peer_owner.handle_stt_event(
        STTFinalEvent(
            utterance_id=parent_id,
            transcript=Transcript(
                utterance_id=parent_id,
                text="peer presentation text",
                is_final=True,
                created_at=peer_owner.clock.now(),
                channel="peer",
                publication_generation=1,
                source_order=1,
            ),
        )
    )
    await peer_owner.translation_turns.wait_for_idle()
    await pipeline.output_runtime.wait_for_peer_output_idle()
    peer_id = next(
        utterance_id
        for utterance_id, bundle in peer_owner.runtime.utterances.items()
        if utterance_id not in existing_peer_ids
        and bundle.final is not None
        and bundle.final.text == "peer presentation text"
    )
    output_projection.publish_system_disclosure("system disclosure")

    assert [getattr(message, "text") for message in chatbox.messages] == [
        "manual self text",
        "system disclosure",
    ]
    assert [getattr(event, "channel") for event in overlay.events] == [
        "self",
        "self",
        "peer",
        "peer",
    ]
    assert [getattr(event, "utterance_id") for event in overlay.events] == [
        self_id,
        self_id,
        peer_id,
        peer_id,
    ]
    peer_denials = [
        decision
        for decision in pipeline.output_runtime.routing_decisions
        if decision.publication_kind == "peer_subtitle" and decision.route == "self_chatbox"
    ]
    assert len(peer_denials) == 1
    assert peer_denials[0].reason == "peer_chatbox_denied"
    ui_drain.cancel()
    await asyncio.gather(ui_drain, return_exceptions=True)
    await pipeline.resource_owner.close()


class RecordingAsyncOwner:
    def __init__(
        self,
        label: str,
        events: list[str],
        *,
        failures: int = 0,
    ) -> None:
        self.label = label
        self.events = events
        self.failures = failures

    async def close(self) -> None:
        self.events.append(self.label)
        if self.failures:
            self.failures -= 1
            raise RuntimeError(f"{self.label} failed")

    async def reset_runtime_state(self) -> None:
        await self.close()


class RecordingTurns(RecordingAsyncOwner):
    async def open_channel_ingress(self, channel: str) -> None:
        self.events.append(f"open_{channel}")

    async def close_channel_ingress(self, channel: str) -> None:
        self.events.append(f"close_{channel}")

    async def start(self) -> None:
        self.events.append("start_turns")


class RecordingSelfChannel(RecordingAsyncOwner):
    def __init__(self, runtime: RecordingAsyncOwner, events: list[str]) -> None:
        super().__init__("self_channel", events)
        self.runtime = runtime

    async def open_ingress(self) -> None:
        self.events.append("open_self_owner")

    async def close_ingress(self) -> None:
        self.events.append("close_self_owner")


class RecordingPeerChannel(RecordingAsyncOwner):
    def __init__(self, runtime: RecordingAsyncOwner, events: list[str]) -> None:
        super().__init__("peer_channel", events)
        self.runtime = runtime

    async def open_ingress(self) -> None:
        self.events.append("open_peer_owner")

    async def close_ingress(self) -> None:
        self.events.append("close_peer_owner")


class RecordingOutput(RecordingAsyncOwner):
    async def start(self, *, auto_flush_chatbox: bool) -> None:
        self.events.append(f"start_output_{auto_flush_chatbox}")


class RecordingLocalAsr(RecordingAsyncOwner):
    async def start(self) -> None:
        self.events.append("start_local_asr")


@pytest.mark.asyncio
async def test_resource_owner_uses_one_named_start_and_close_inventory() -> None:
    events: list[str] = []
    self_runtime = RecordingAsyncOwner("self_runtime", events)
    peer_runtime = RecordingAsyncOwner("peer_runtime", events)
    resources = RuntimePipelineResourceOwner(
        sender=RecordingSender(events),
        output_runtime=RecordingOutput("output", events),
        self_runtime=self_runtime,
        peer_runtime=peer_runtime,
        self_translation_channel=RecordingSelfChannel(self_runtime, events),
        peer_translation_channel=RecordingPeerChannel(peer_runtime, events),
        translation_turns=RecordingTurns("turns", events),
        local_asr_runtime=RecordingLocalAsr("local_asr", events),
        llm_runtime=RecordingAsyncOwner("llm", events),
        self_capture=RecordingAsyncOwner("self_capture", events),
        peer_capture=RecordingAsyncOwner("peer_capture", events),
    )

    await resources.start_callbacks.start_output(True)
    await resources.start_callbacks.open_self_ingress()
    await resources.start_callbacks.open_peer_ingress()
    await resources.start_callbacks.start_translation_turns()
    await resources.start_callbacks.start_local_asr()
    assert events == [
        "start_output_True",
        "open_self_owner",
        "open_self",
        "open_peer_owner",
        "open_peer",
        "start_turns",
        "start_local_asr",
    ]

    events.clear()
    await resources.close()
    assert events == [
        "self_capture",
        "peer_capture",
        "close_self_owner",
        "close_self",
        "close_peer_owner",
        "close_peer",
        "turns",
        "output",
        "self_channel",
        "peer_channel",
        "local_asr",
        "llm",
        "sender",
    ]
    assert not resources.has_resources


@pytest.mark.parametrize("acquired_count", range(1, 12))
@pytest.mark.asyncio
async def test_resource_owner_rolls_back_every_partial_acquisition_boundary(
    acquired_count: int,
) -> None:
    events: list[str] = []
    self_runtime = RecordingAsyncOwner("self_runtime", events)
    peer_runtime = RecordingAsyncOwner("peer_runtime", events)
    acquisition_order = (
        ("sender", RecordingSender(events)),
        ("output_runtime", RecordingOutput("output", events)),
        ("self_runtime", self_runtime),
        ("peer_runtime", peer_runtime),
        ("self_translation_channel", RecordingSelfChannel(self_runtime, events)),
        ("peer_translation_channel", RecordingPeerChannel(peer_runtime, events)),
        ("translation_turns", RecordingTurns("turns", events)),
        ("local_asr_runtime", RecordingLocalAsr("local_asr", events)),
        ("llm_runtime", RecordingAsyncOwner("llm", events)),
        ("self_capture", RecordingAsyncOwner("self_capture", events)),
        ("peer_capture", RecordingAsyncOwner("peer_capture", events)),
    )
    resources = RuntimePipelineResourceOwner(
        **dict(acquisition_order[:acquired_count]),
    )

    await resources.close()

    acquired = {name for name, _owner in acquisition_order[:acquired_count]}
    self_event = "self_channel" if "self_translation_channel" in acquired else "self_runtime"
    peer_event = "peer_channel" if "peer_translation_channel" in acquired else "peer_runtime"
    expected = [
        event
        for field_name, event in (
            ("self_capture", "self_capture"),
            ("peer_capture", "peer_capture"),
            ("translation_turns", "turns"),
            ("output_runtime", "output"),
            ("self_runtime", self_event),
            (
                (
                    "peer_translation_channel"
                    if "peer_translation_channel" in acquired
                    else "peer_runtime"
                ),
                peer_event,
            ),
            ("local_asr_runtime", "local_asr"),
            ("llm_runtime", "llm"),
            ("sender", "sender"),
        )
        if field_name in acquired
    ]
    assert events == expected
    assert not resources.has_resources


@pytest.mark.asyncio
async def test_resource_owner_continues_after_failure_and_retries_only_retained_owner() -> None:
    events: list[str] = []
    failed_self = RecordingAsyncOwner("self_capture", events, failures=1)
    resources = RuntimePipelineResourceOwner(
        sender=RecordingSender(events),
        output_runtime=RecordingOutput("output", events),
        self_runtime=RecordingAsyncOwner("self_channel", events),
        peer_runtime=RecordingAsyncOwner("peer_channel", events),
        translation_turns=RecordingTurns("turns", events),
        local_asr_runtime=RecordingLocalAsr("local_asr", events),
        llm_runtime=RecordingAsyncOwner("llm", events),
        self_capture=failed_self,
        peer_capture=RecordingAsyncOwner("peer_capture", events),
    )
    resources.self_ingress_open = True
    resources.peer_ingress_open = True

    with pytest.raises(BaseExceptionGroup, match="runtime pipeline cleanup failed"):
        await resources.close()

    assert events == [
        "self_capture",
        "peer_capture",
        "close_self",
        "close_peer",
        "turns",
        "output",
        "self_channel",
        "peer_channel",
        "local_asr",
        "llm",
        "sender",
    ]
    assert resources.self_capture is failed_self
    assert resources.has_resources

    events.clear()
    await resources.close()
    assert events == ["self_capture"]
    assert not resources.has_resources


@pytest.mark.parametrize("failure_stage", ("sender", "peer_owner"))
@pytest.mark.asyncio
async def test_pipeline_composition_closes_pending_llm_on_early_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    events: list[str] = []

    class Llm:
        async def close(self) -> None:
            events.append("llm")

    def create_sender(*_args: object, **_kwargs: object) -> RecordingSender:
        if failure_stage == "sender":
            raise RuntimeError("sender construction failed")
        return RecordingSender(events)

    def create_peer_owner(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("peer_owner construction failed")

    monkeypatch.setattr(
        runtime_pipeline_module,
        "create_translation_backend",
        lambda *_a, **_k: Llm(),
    )
    monkeypatch.setattr(runtime_pipeline_module, "VrchatOscUdpSender", create_sender)
    monkeypatch.setattr(
        runtime_pipeline_module,
        "ChatboxPaginator",
        lambda *_a, **_k: RecordingChatbox(),
    )
    monkeypatch.setattr(
        runtime_pipeline_module,
        "PeerTranslationChannelOwner",
        create_peer_owner,
    )

    with pytest.raises(RuntimeError, match=f"{failure_stage} construction failed"):
        await compose_runtime_pipeline(
            inputs=runtime_pipeline_inputs_from_vnext(
                AppSettingsVNext(), peer_translation_enabled=False
            ),
            secrets=InMemorySecretStore(),
            config_path=Path("settings.json"),
            clock=SystemClock(),
            runtime_logging=None,
            managed_release=ManagedRelease(),
            managed_delegate_ready=lambda: None,
            local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
                self_provider=None,
                peer_provider=None,
            ),
            self_capture_factory=lambda *_args: CaptureOwner("self"),
            peer_capture_factory=lambda *_args: CaptureOwner("peer"),
            vrc_mic_state=None,
            vrc_mic_audio_gate=None,
            receiver_active=False,
            stt_failure_sink=lambda _message: None,
        )

    if failure_stage == "sender":
        assert events == ["llm"]
    else:
        assert events[-2:] == ["llm", "sender"]


@pytest.mark.asyncio
async def test_pipeline_launcher_retains_failed_cleanup_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    failed_self = RecordingAsyncOwner("new_self", events, failures=1)
    resources: RuntimePipelineResourceOwner | None = None

    class PriorSelf:
        async def close(self) -> None:
            events.append("prior_self")
            raise RuntimeError("prior self close failed")

    async def compose(**kwargs: object) -> object:
        nonlocal resources
        resources = kwargs["resources"]
        resources.sender = RecordingSender(events)
        resources.self_capture = failed_self
        resources.peer_capture = RecordingAsyncOwner("new_peer", events)
        return SimpleNamespace(
            prepare_self_provider=False,
            self_capture=failed_self,
            peer_capture=resources.peer_capture,
        )

    monkeypatch.setattr(runtime_pipeline_module, "compose_runtime_pipeline", compose)
    launcher = RuntimePipelineLauncher(
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=object(),
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        local_asr_factory=lambda _secrets: object(),
        self_capture_factory=lambda *_args: failed_self,
        peer_capture_factory=lambda *_args: object(),
        previous_self_capture=lambda: PriorSelf(),
        component_sink=lambda _components: events.append("applied"),
        peer_application=lambda: pytest.fail("peer runtime must not be replaced"),
        configure_vrc_mic=lambda **_kwargs: pytest.fail("VRC mic must not be configured"),
        stt_failure_sink=lambda _message: None,
        cleanup_failure_sink=lambda message, _exception: events.append(message),
    )

    with pytest.raises(BaseExceptionGroup) as raised:
        await launcher.launch(
            runtime_pipeline_inputs_from_vnext(AppSettingsVNext(), peer_translation_enabled=False),
            secrets=object(),
            vrc_mic_state=None,
            vrc_mic_audio_gate=None,
            receiver_active=False,
        )

    assert "prior self close failed" in str(raised.value.exceptions[0])
    assert launcher.failed_resources is resources
    assert events == [
        "prior_self",
        "new_self",
        "new_peer",
        "sender",
        "Runtime pipeline launch cleanup failed",
    ]

    events.clear()
    await launcher.close()
    assert events == ["new_self"]
    assert launcher.failed_resources is None


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ready", "cancel", "failure"])
async def test_pipeline_dependency_preparation_remains_responsive_and_drains_cancellation(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    construction_threads = []
    loop_thread = threading.get_ident()

    def prepare() -> None:
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(3)
            if outcome == "failure":
                raise OSError("dependency preparation failed")
        finally:
            finished.set()

    def capture(label: str) -> CaptureOwner:
        construction_threads.append(threading.get_ident())
        return CaptureOwner(label)

    monkeypatch.setattr(runtime_pipeline_module, "prepare_capture_runtime_dependencies", prepare)
    monkeypatch.setattr(runtime_pipeline_module, "create_translation_backend", lambda **_kw: None)
    monkeypatch.setattr(
        runtime_pipeline_module, "VrchatOscUdpSender", lambda **_kw: RecordingSender()
    )
    monkeypatch.setattr(
        runtime_pipeline_module, "ChatboxPaginator", lambda **_kw: RecordingChatbox()
    )
    task = asyncio.create_task(
        compose_runtime_pipeline(
            inputs=runtime_pipeline_inputs_from_vnext(
                AppSettingsVNext(), peer_translation_enabled=False
            ),
            secrets=InMemorySecretStore(),
            config_path=Path("settings.json"),
            clock=SystemClock(),
            runtime_logging=None,
            managed_release=ManagedRelease(),
            managed_delegate_ready=lambda: None,
            local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
                self_provider=None, peer_provider=None
            ),
            self_capture_factory=lambda *_args: capture("self"),
            peer_capture_factory=lambda *_args: capture("peer"),
            vrc_mic_state=None,
            vrc_mic_audio_gate=None,
            receiver_active=False,
            stt_failure_sink=lambda _message: None,
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 1)
        progressed = asyncio.Event()
        loop.call_soon(progressed.set)
        await asyncio.wait_for(progressed.wait(), 1)
        assert not task.done()
        assert construction_threads == []
        if outcome == "cancel":
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
            assert not task.done()
            assert not finished.is_set()
        release.set()
        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        elif outcome == "failure":
            with pytest.raises(OSError, match="dependency preparation failed"):
                await asyncio.wait_for(task, 1)
        else:
            pipeline = await asyncio.wait_for(task, 1)
            assert pipeline.self_capture.label == "self"
            assert pipeline.peer_capture.label == "peer"
            assert construction_threads == [loop_thread, loop_thread]
            await pipeline.resource_owner.close()
        assert finished.is_set()
        if outcome != "ready":
            assert construction_threads == []
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ready", "cancel", "failure"])
async def test_pipeline_managed_credential_observation_is_drained_before_loop_construction(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    constructors = []

    class Store(InMemorySecretStore):
        def get(self, key):
            loop.call_soon_threadsafe(entered.set)
            try:
                assert release.wait(3)
                if outcome == "failure":
                    raise OSError("credential observation unavailable")
                return super().get(key)
            finally:
                finished.set()

    class Backend:
        async def close(self):
            pass

    backend = Backend()

    def create(**_kwargs):
        constructors.append(threading.get_ident())
        return backend

    monkeypatch.setattr(runtime_pipeline_module, "create_translation_backend", create)
    monkeypatch.setattr(
        runtime_pipeline_module, "VrchatOscUdpSender", lambda **_kw: RecordingSender()
    )
    monkeypatch.setattr(
        runtime_pipeline_module, "ChatboxPaginator", lambda **_kw: RecordingChatbox()
    )
    task = asyncio.create_task(
        compose_runtime_pipeline(
            inputs=runtime_pipeline_inputs_from_vnext(
                AppSettingsVNext(), peer_translation_enabled=False
            ),
            secrets=Store(),
            config_path=Path("settings.json"),
            clock=SystemClock(),
            runtime_logging=None,
            managed_release=ManagedRelease(),
            managed_delegate_ready=lambda: None,
            local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
                self_provider=None, peer_provider=None
            ),
            self_capture_factory=lambda *_args: CaptureOwner("self"),
            peer_capture_factory=lambda *_args: CaptureOwner("peer"),
            vrc_mic_state=None,
            vrc_mic_audio_gate=None,
            receiver_active=False,
            stt_failure_sink=lambda _message: None,
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 1)
        progressed = asyncio.Event()
        loop.call_soon(progressed.set)
        await asyncio.wait_for(progressed.wait(), 1)
        assert constructors == []
        if outcome == "cancel":
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
            assert not task.done()
            assert not finished.is_set()
        release.set()
        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        else:
            pipeline = await asyncio.wait_for(task, 1)
            if outcome == "ready":
                assert pipeline.llm_runtime.provider is backend
                assert constructors == [loop_thread]
            else:
                assert pipeline.llm_runtime.provider is None
                assert constructors == []
            await pipeline.resource_owner.close()
        assert finished.is_set()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_direct_voice_channels_authorize_current_capture_and_keep_text_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openings: asyncio.Queue[tuple[str, str, bytes, Callable[[str], None]]] = asyncio.Queue()
    text_requests: asyncio.Queue[TranslationBackendRequest] = asyncio.Queue()
    rendered = asyncio.Queue()
    capture_failures = []
    captures = {}
    consent = False

    class VoiceBackend:
        def __init__(self, *, api_key: str) -> None:
            self.key = api_key

        async def open_session(self, *, target_language, on_translation, **_kwargs):
            key = self.key

            class Session:
                async def send_audio(self, pcm: bytes) -> None:
                    openings.put_nowait((key, target_language, pcm, on_translation))

                async def close(self) -> None:
                    return

            return Session()

    class TextBackend(TranslationBackend):
        async def translate(self, request: TranslationBackendRequest) -> Translation:
            text_requests.put_nowait(request)
            return Translation(request.utterance_id, f"text:{request.target_language}")

        async def close(self) -> None:
            return

    class ControlledCapture(CaptureOwner):
        def __init__(self, label, acquire) -> None:
            super().__init__(label)
            self.acquire = acquire
            self.owned = []

        def start(self, config):
            session = self.acquire(config)
            if session is not None:
                self.owned.append(session)
            return session

        async def close(self) -> None:
            for session in self.owned:
                await session.close()

    def capture_factory(label):
        def compose(*_args, get_direct_voice):
            capture = ControlledCapture(label, get_direct_voice)
            captures[label] = capture
            return capture

        return compose

    async def get(queue):
        return await asyncio.wait_for(queue.get(), 1)

    baseline = AppSettingsVNext()
    settings = replace(
        baseline,
        intent=replace(
            baseline.intent,
            translation=replace(
                baseline.intent.translation,
                self_voice_route=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
                peer_voice_route=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            ),
            languages=replace(
                baseline.intent.languages,
                source_language="ko",
                target_language="en",
                secondary_target_language="ja",
                peer_target_language="zh-CN",
            ),
        ),
    )
    secrets = InMemorySecretStore()
    secrets.set("gemini_api_key", "initial-test-key")
    monkeypatch.setattr(direct_voice_module, "GeminiLiveTranslateBackend", VoiceBackend)
    monkeypatch.setattr(runtime_pipeline_module, "create_translation_backend", lambda **_: None)
    monkeypatch.setattr(
        runtime_pipeline_module, "VrchatOscUdpSender", lambda **_: RecordingSender()
    )
    monkeypatch.setattr(runtime_pipeline_module, "ChatboxPaginator", lambda **_: RecordingChatbox())
    pipeline = await compose_runtime_pipeline(
        inputs=runtime_pipeline_inputs_from_vnext(settings, peer_translation_enabled=True),
        secrets=secrets,
        config_path=Path("settings.json"),
        clock=SystemClock(),
        runtime_logging=None,
        managed_release=ManagedRelease(),
        managed_delegate_ready=lambda: None,
        local_asr_factory=lambda _secrets: PrebuiltLocalASRProviderRuntimeFactory(
            self_provider=None,
            peer_provider=None,
        ),
        self_capture_factory=capture_factory("self"),
        peer_capture_factory=capture_factory("peer"),
        vrc_mic_state=None,
        vrc_mic_audio_gate=None,
        receiver_active=False,
        stt_failure_sink=capture_failures.append,
        voice_settings=lambda: settings,
        peer_voice_allowed=lambda: consent,
    )
    voice = pipeline.direct_voice
    assert voice is not None

    async def consume_events() -> None:
        while True:
            event = await pipeline.ui_events.get()
            if event.type is UIEventType.DIRECT_VOICE_UPDATED:
                rendered.put_nowait(event)

    consumer = asyncio.create_task(consume_events())
    try:
        assert not pipeline.prepare_self_provider
        assert not capture_failures
        await pipeline.start_callbacks.start_output(False)
        await pipeline.start_callbacks.open_self_ingress()
        await pipeline.start_callbacks.open_peer_ingress()
        await pipeline.start_callbacks.start_translation_turns()
        await pipeline.start_callbacks.start_local_asr()
        assert pipeline.llm_runtime.provider is None
        configuration = pipeline.translation_runtime_configuration
        replace_translation_runtime_enabled(configuration, False)
        self_config = build_self_capture_session_config_from_vnext(settings)
        peer_config = build_peer_capture_session_config_from_vnext(settings)
        self_capture = captures["self"]
        peer_capture = captures["peer"]
        assert self_capture.start(self_config) is None
        assert peer_capture.start(peer_config) is None

        replace_translation_runtime_enabled(configuration, True)
        self_session = self_capture.start(self_config)
        assert self_session is not None
        pcm = bytes((1, 0)) * 160
        self_session.feed(pcm, speech=True)
        first, second = await get(openings), await get(openings)
        old_callbacks = {target: callback for _, target, _, callback in (first, second)}
        assert {(key, target, packet) for key, target, packet, _ in (first, second)} == {
            ("initial-test-key", "en", pcm),
            ("initial-test-key", "ja", pcm),
        }
        old_callbacks["en"]("first voice result")
        old_event = await get(rendered)
        assert old_event.payload.targets[0].translation.text == "first voice result"

        consent = True
        peer_session = peer_capture.start(peer_config)
        assert peer_session is not None
        peer_session.feed(pcm, speech=True)
        key, target, packet, old_peer_callback = await get(openings)
        assert (key, target, packet) == ("initial-test-key", "zh-CN", pcm)
        old_peer_callback("peer voice result")
        assert (await get(rendered)).payload.direct_voice_channel == "peer"

        settings = replace(
            settings,
            intent=replace(
                settings.intent,
                languages=replace(settings.intent.languages, target_language="fr"),
            ),
        )
        voice.retire_obsolete()
        assert not self_session.active
        assert peer_session.active
        assert old_event.publication_is_current is not None
        assert not old_event.publication_is_current()
        old_callbacks["en"]("stale after a language change")
        assert self_capture.start(self_config) is None
        current = self_capture.start(build_self_capture_session_config_from_vnext(settings))
        assert current is not None
        current.feed(pcm, speech=True)
        updated = {
            target: callback
            for _, target, _, callback in (await get(openings), await get(openings))
        }
        updated["fr"]("new voice result")
        assert (await get(rendered)).payload.targets[0].translation.text == "new voice result"

        secrets.set("gemini_api_key", "rotated-test-key")
        voice.credentials_changed()
        assert not current.active and not peer_session.active
        old_peer_callback("stale after a key change")
        replace_translation_runtime_enabled(configuration, False)
        current_peer = peer_capture.start(peer_config)
        assert current_peer is not None
        current_peer.feed(pcm, speech=True)
        key, target, _, publish_peer = await get(openings)
        assert (key, target) == ("rotated-test-key", "zh-CN")
        publish_peer("peer after key rotation")
        assert (await get(rendered)).payload.targets[
            0
        ].translation.text == "peer after key rotation"

        await pipeline.llm_runtime.replace_provider(TextBackend(), start=False)
        replace_translation_runtime_settings(
            configuration, project_translation_runtime_settings_from_vnext(settings)
        )
        admission = await pipeline.self_translation_channel.submit_text("typed request")
        assert admission.status == "admitted"
        typed = await get(text_requests), await get(text_requests)
        assert {(request.text, request.target_language) for request in typed} == {
            ("typed request", "fr"),
            ("typed request", "ja"),
        }

        settings = replace(
            settings,
            intent=replace(
                settings.intent,
                translation=replace(
                    settings.intent.translation, peer_voice_route=ASR_LLM_VOICE_ROUTE
                ),
            ),
        )
        voice.retire_obsolete()
        current_peer.feed(pcm, speech=True)
        assert openings.empty()
        assert not current_peer.active
        assert build_peer_capture_session_config_from_vnext(settings).provider_context is not None

        replace_translation_runtime_settings(
            configuration,
            project_translation_runtime_settings_from_vnext(settings),
            peer_translation_enabled=True,
        )
        pipeline.output_runtime.activate_peer_generation(1)
        stream = RecognitionStreamIdentity("peer", 1, 2, "legacy-epoch", ("soniox",))

        async def recognized(text: str, order: int) -> None:
            await pipeline.peer_translation_channel.handle_recognition_unit(
                STTRecognitionUnit(RecognitionUnitIdentity(stream, uuid4(), order), text)
            )
            await pipeline.translation_turns.wait_for_idle()
            await pipeline.output_runtime.wait_for_peer_output_idle()

        await recognized("Peer speech while TRANS is off", 1)
        assert text_requests.empty()
        replace_translation_runtime_enabled(configuration, True)
        await recognized("Peer speech after TRANS is enabled", 2)
        request = await get(text_requests)
        assert (request.text, request.target_language) == (
            "Peer speech after TRANS is enabled",
            "zh-CN",
        )
    finally:
        await pipeline.resource_owner.close()
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
