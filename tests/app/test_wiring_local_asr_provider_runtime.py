from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

import puripuly_heart.app.wiring.wiring_local_asr_provider_runtime as runtime_wiring
from puripuly_heart.app.adapters.self_capture.self_capture_admission import (
    SelfCaptureAdmissionAdapter,
)
from puripuly_heart.app.adapters.self_capture.self_capture_provider import (
    SelfCaptureProviderAdapter,
)
from puripuly_heart.app.ports.asr_worker import ASRWorkerActivation, ASRWorkerRequestError
from puripuly_heart.app.ports.self_capture_admission import SelfCaptureAdmissionState
from puripuly_heart.app.wiring.wiring_local_asr_provider_runtime import (
    LocalASRProviderRuntimeFactory,
    SharedSTTProviderFactory,
    _recognition_retention_profile,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_peer_stt_provider_request,
    build_self_capture_session_config_from_vnext,
    build_self_stt_provider_request_from_config,
)
from puripuly_heart.composition import application_runtime
from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.config.resolved import (
    ResolvedCredentialRequirement,
    ResolvedSTTConfig,
)
from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.audio.ownership import AudioSegmentSettingsSnapshot, PeerAudioSegmentLedger
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeBuildRequest
from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRInstallRequest
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    COHERE_NANO_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
    LocalSTTInstallState,
)
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.peer_capture import (
    PeerCaptureLanguageFacts,
    PeerCaptureSessionConfig,
    PeerCaptureTargetIntent,
)
from puripuly_heart.core.runtime.gpu_asr import SharedGpuASRRuntime
from puripuly_heart.core.runtime.local_asr_provider_runtime import LocalASRProviderRuntimeOwner
from puripuly_heart.core.runtime.local_asr_transition import LocalASRSessionOptions
from puripuly_heart.core.runtime.self_capture import SelfCaptureSessionOwner
from puripuly_heart.core.self_capture import (
    SelfCaptureFailureReason,
    SelfCaptureSessionConfig,
    SelfCaptureSessionState,
)
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.stt.backend import (
    PermanentSTTScopedSessionError,
    STTProviderTurnTerminal,
    STTSessionProjection,
)
from puripuly_heart.core.stt.custom import (
    CustomSTTConfigurationError,
    normalize_custom_stt_extra,
    validate_peer_custom_stt_configuration,
)
from puripuly_heart.core.stt.scoped_engine import (
    ScopedRecognitionEngine,
)
from puripuly_heart.core.stt.scoped_event_buffer import STTProviderEventBuffer
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart
from puripuly_heart.providers.stt.custom import _OfflineOpenAITranscriptionSession
from puripuly_heart.providers.stt.local_cpp import LocalCppSTTBackend
from tests.app import test_index_translation_composed as headless
from tests.app.test_gpu_runtime_interaction import _owner as gpu_interaction
from tests.app.test_stt_provider_apply_vertical import _ChannelReset, _settings
from tests.core.runtime.test_gpu_asr import (
    DEVICE,
    FakeASRWorkerClient,
    FakeASRWorkerFactory,
)
from tests.core.runtime.test_local_asr_provider_runtime import (
    FakeProvisioningPort,
    _resolved_config,
)
from tests.core.runtime.test_local_asr_provisioning import MutableProvisioningBackend, _all_states
from tests.core.runtime.test_local_asr_provisioning import _owner as provisioning_owner
from tests.core.runtime.test_self_capture_session import (
    LoopHarness,
    RecordingAdmission,
    RecordingSource,
)
from tests.providers.test_local_cpp_backend import WorkerFactory
from tests.providers.test_local_cpu_backends import _ready_snapshot

composed_app = headless.composed


class _RuntimeLogging:
    def __init__(self) -> None:
        self.basic: list[tuple[str, int]] = []
        self.detailed: list[str] = []

    def emit_basic(self, message: str, *, level: int = 20) -> None:
        self.basic.append((message, level))

    def emit_diagnostic(self, message: str, **_kwargs: object) -> bool:
        self.detailed.append(message)
        return True


async def test_managed_provider_factory_uses_scoped_projection_for_both_channels(
    monkeypatch,
) -> None:
    calls: list[tuple[ResolvedSTTConfig, dict[str, object]]] = []

    class LegacySession:
        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    class Backend:
        def __init__(self) -> None:
            self.sessions: list[LegacySession] = []

        async def open_session(self, **_kwargs) -> LegacySession:
            session = LegacySession()
            self.sessions.append(session)
            return session

    backend = Backend()

    def create_backend(config: ResolvedSTTConfig, **kwargs):
        calls.append((config, kwargs))
        return backend

    monkeypatch.setattr(runtime_wiring, "create_stt_backend_from_resolved_config", create_backend)
    config = ResolvedSTTConfig(
        channel="peer",
        source_language="ja",
        provider="deepgram",
        model="nova-3",
        endpoint=None,
        region=None,
        credential=ResolvedCredentialRequirement(
            source="secret_store",
            required=True,
            reference="deepgram:stt",
        ),
        input_host_api=None,
        input_device=None,
        output_device="headphones",
        sample_rate_hz=16000,
        channels=1,
        ring_buffer_ms=500,
        drain_timeout_s=2.0,
        vad_speech_threshold=0.5,
        vad_hangover_ms=900,
        vad_pre_roll_ms=320,
        low_latency_enabled=True,
        low_latency_merge_gap_ms=600,
        low_latency_spec_retry_max=1,
        custom_vocabulary_enabled=False,
        custom_terms={},
        provider_options={},
    )
    options = LocalASRSessionOptions(source_language="ja")
    request = ProviderRuntimeBuildRequest(
        config=config,
        gpu_device_id="vk:2",
        model_id="nova-3",
        session_options=options,
        provider_signature=("deepgram", "nova-3"),
        runtime_signature=("ja", "headphones"),
        recognition_projection="scoped",
    )
    observer = object()
    runtime_logging = _RuntimeLogging()
    secrets = InMemorySecretStore()
    secrets.set("deepgram_api_key", "offline")
    factory = SharedSTTProviderFactory(
        secrets=secrets,
        clock=FakeClock(),
        reset_deadline_s=300.0,
        gpu_model_path=Path("gpu.gguf"),
        event_ingress_observer=observer,
        runtime_logging=runtime_logging,
    )
    gpu_runtime = object()

    peer_provider = await factory.create(request, gpu_runtime=gpu_runtime)
    self_config = replace(config, channel="self")
    self_provider = await factory.create(
        ProviderRuntimeBuildRequest(
            config=self_config,
            gpu_device_id="vk:2",
            model_id="nova-3",
            session_options=options,
            provider_signature=("deepgram", "nova-3"),
            runtime_signature=("ja", "microphone"),
            recognition_projection="scoped",
        ),
        gpu_runtime=gpu_runtime,
    )
    self_like_provider = await factory.create(
        ProviderRuntimeBuildRequest(
            config=self_config,
            gpu_device_id="vk:2",
            model_id="nova-3",
            session_options=options,
            provider_signature=("deepgram", "nova-3"),
            runtime_signature=("ja", "microphone"),
            recognition_projection="scoped",
        ),
        gpu_runtime=gpu_runtime,
    )

    assert peer_provider.diagnostic_sink is not None
    peer_provider.diagnostic_sink(
        SimpleNamespace(
            reason="language_run_conservation_fallback",
            identity=SimpleNamespace(
                provider_turn_id="private-turn-id",
                provider_epoch_id="private-epoch-id",
            ),
        )
    )
    peer_provider.diagnostic_sink(
        SimpleNamespace(
            reason="future_normalization_evidence",
            identity=SimpleNamespace(provider_turn_id="private-normal-turn-id"),
        )
    )
    degraded_message, degraded_level = runtime_logging.basic[-1]
    assert "reason=language_run_conservation_fallback" in degraded_message
    assert "degraded=true" in degraded_message
    assert degraded_level == 30
    assert "future_normalization_evidence" in runtime_logging.detailed[-1]
    assert "degraded=false" in runtime_logging.detailed[-1]
    rendered_diagnostics = repr((runtime_logging.basic, runtime_logging.detailed))
    assert "private-turn-id" not in rendered_diagnostics
    assert "private-epoch-id" not in rendered_diagnostics
    assert "private-normal-turn-id" not in rendered_diagnostics
    assert [call[0] for call in calls] == [config, self_config, self_config]
    basic_log_sink = calls[0][1].pop("basic_log_sink")
    assert callable(basic_log_sink)
    basic_log_sink("measured CPU attempt", 20)
    assert runtime_logging.basic[-1] == ("measured CPU attempt", 20)
    assert isinstance(peer_provider, ScopedRecognitionEngine)
    assert peer_provider.scoped_settings_scope == (
        "deepgram",
        ("deepgram", "nova-3"),
        ("ja", "headphones"),
    )
    assert peer_provider.watchdog_resolver(None).final_timeout_s == 9.0
    assert isinstance(self_provider, ScopedRecognitionEngine)
    assert self_provider.channel == "self"
    assert self_provider.scoped_settings_scope == (
        "deepgram",
        ("deepgram", "nova-3"),
        ("ja", "microphone"),
    )
    assert isinstance(self_like_provider, ScopedRecognitionEngine)
    assert self_like_provider.channel == "self"
    assert self_like_provider.scoped_settings_scope == (
        "deepgram",
        ("deepgram", "nova-3"),
        ("ja", "microphone"),
    )

    with pytest.raises(PermanentSTTScopedSessionError, match="does not implement scoped"):
        await peer_provider.session_factory(None, "epoch")
    assert backend.sessions[0].closed is True

    custom_config = replace(
        config,
        provider=STTProviderName.CUSTOM_REALTIME.value,
        provider_options={
            "mode": "realtime",
            "extra": {"turn_detection": {"type": "server_vad"}},
        },
    )
    with pytest.raises(CustomSTTConfigurationError, match="turn_detection=null"):
        await factory.create(
            ProviderRuntimeBuildRequest(
                config=custom_config,
                provider_signature=("custom",),
                runtime_signature=("custom",),
            ),
            gpu_runtime=gpu_runtime,
        )
    assert [call[0] for call in calls] == [config, self_config, self_config]


def test_custom_turn_detection_is_metadata_only_until_peer_validation() -> None:
    requested = normalize_custom_stt_extra(
        {" TURN_DETECTION ": {"type": "server_vad"}},
        preserve_turn_detection=True,
    )

    assert requested == {"turn_detection": {"type": "server_vad"}}
    assert normalize_custom_stt_extra(requested) == {}
    assert normalize_custom_stt_extra({}) == {}
    with pytest.raises(CustomSTTConfigurationError, match="turn_detection=null"):
        validate_peer_custom_stt_configuration(mode="realtime", extra=requested)
    with pytest.raises(CustomSTTConfigurationError, match="duplicate"):
        normalize_custom_stt_extra(
            {"turn_detection": None, " TURN_DETECTION ": {"type": "server_vad"}},
            preserve_turn_detection=True,
        )

    with pytest.raises(CustomSTTConfigurationError, match="turn_detection=null"):
        validate_peer_custom_stt_configuration(
            mode="realtime",
            extra={
                "turn_detection": None,
                " TURN_DETECTION ": {"type": "server_vad"},
            },
        )


def test_peer_request_rejects_custom_realtime_server_turn_detection() -> None:
    custom_config = ResolvedSTTConfig(
        channel="peer",
        source_language="en",
        provider=STTProviderName.CUSTOM_REALTIME.value,
        model="custom-model",
        endpoint="wss://example.test/realtime",
        region=None,
        credential=ResolvedCredentialRequirement(
            source="secret_store",
            required=False,
            reference="custom:stt",
        ),
        input_host_api=None,
        input_device=None,
        output_device="headphones",
        sample_rate_hz=16000,
        channels=1,
        ring_buffer_ms=500,
        drain_timeout_s=1.5,
        vad_speech_threshold=0.5,
        vad_hangover_ms=800,
        vad_pre_roll_ms=320,
        low_latency_enabled=False,
        low_latency_merge_gap_ms=600,
        low_latency_spec_retry_max=1,
        custom_vocabulary_enabled=False,
        custom_terms={},
        provider_options={
            "mode": "realtime",
            "extra": {"turn_detection": {"type": "server_vad"}},
        },
    )
    capture = PeerCaptureSessionConfig(
        provider_id=custom_config.provider,
        provider_signature=("custom",),
        runtime_signature=("custom-runtime",),
        capture_signature=("desktop",),
        capture_target=PeerCaptureTargetIntent(kind="default_output_device"),
        language=PeerCaptureLanguageFacts(
            source_mode="manual",
            source_language="en",
        ),
        target_sample_rate_hz=16000,
        vad_speech_threshold=0.5,
        vad_hangover_ms=800,
        vad_pre_roll_ms=320,
        provider_context=custom_config,
    )

    with pytest.raises(CustomSTTConfigurationError, match="turn_detection=null"):
        build_peer_stt_provider_request(capture, gpu_device_id="auto")


def test_local_asr_factory_binds_stt_event_ingress_observer() -> None:
    inner = SharedSTTProviderFactory(
        secrets=object(),
        clock=FakeClock(),
        reset_deadline_s=300.0,
        gpu_model_path=Path("gpu.gguf"),
    )
    factory = LocalASRProviderRuntimeFactory(
        provider_factory=inner,
        provisioning=object(),
        clock=FakeClock(),
    )
    observer = object()

    factory.bind_stt_event_ingress_observer(observer)

    assert inner.event_ingress_observer is observer


def _retention_settings(provider_id: str) -> AudioSegmentSettingsSnapshot:
    return AudioSegmentSettingsSnapshot(
        provider_id=provider_id,
        provider_signature=(provider_id,),
        runtime_signature=(provider_id,),
        source_mode="desktop",
        source_language="en",
        expected_languages=("en",),
        target_sample_rate_hz=16000,
        vad_speech_threshold=0.4,
        vad_hangover_ms=800,
        vad_pre_roll_ms=500,
    )


def _retention_owned_events(
    settings: AudioSegmentSettingsSnapshot,
    *,
    content_samples: int,
    prefix_samples: int = 0,
) -> tuple[object, object]:
    return _ledger_speech_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings),
        content_samples=content_samples,
        prefix_samples=prefix_samples,
    )


def _ledger_speech_events(ledger, *, content_samples, prefix_samples=0):
    segment_id = uuid4()
    total = prefix_samples + content_samples
    capture = AudioCaptureSpan(
        capture_epoch=1,
        callback_sequence=1,
        source_sample_rate_hz=16000,
        source_start_sample=prefix_samples,
        source_end_sample=total,
        source_start_monotonic_s=prefix_samples / 16000,
        source_end_monotonic_s=total / 16000,
        normalized_sample_rate_hz=16000,
        normalized_start_sample=prefix_samples,
        normalized_end_sample=total,
    )
    start = ledger.observe_vad_event(
        SpeechStart(
            segment_id,
            np.ones(prefix_samples, dtype=np.float32),
            np.ones(content_samples, dtype=np.float32),
            chunk_capture=(capture,),
        ),
        now_monotonic_s=0.0,
    )
    end = ledger.observe_vad_event(
        SpeechEnd(segment_id, trailing_silence_ms=0, reason="delivery_deadline"),
        now_monotonic_s=content_samples / 16000,
    )
    return start, end


class _TerminalBatchSession:
    def __init__(self) -> None:
        self.events = STTProviderEventBuffer()

    async def begin_turn(self, request) -> None:
        self.identity = request.identity

    async def send_turn_audio(self, identity, pcm16le, **_kwargs) -> None:
        assert identity == self.identity

    async def seal_turn(self, identity, **_kwargs) -> None:
        from puripuly_heart.core.stt.backend import STTProviderTurnTerminal

        self.events.put(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="final",
                text="accepted",
                text_authority="authoritative",
            )
        )

    async def abort_turn(self, _identity, *, reason) -> None:
        _ = reason

    async def turn_events(self):
        async for event in self.events.events():
            yield event

    async def stop(self) -> None:
        return None

    async def close(self) -> None:
        self.events.close()


def test_self_retention_profile_uses_exact_selected_sample_ceiling() -> None:
    profile = _recognition_retention_profile(
        SimpleNamespace(
            channel="self",
            provider="local_qwen_gpu",
            provider_options={},
            sample_rate_hz=16_000,
        ),
        _retention_settings("local_qwen_gpu"),
    )

    assert profile.max_retained_samples == 2_880_000
    assert profile.max_retained_bytes == 11_520_000


@pytest.mark.parametrize(
    ("vad_pre_roll_ms", "expected_samples"),
    [(500, 1_040_000), (100, 1_008_000)],
)
def test_listen_retention_profile_covers_six_seconds_and_largest_prefix(
    vad_pre_roll_ms: int,
    expected_samples: int,
) -> None:
    settings = replace(
        _retention_settings("local_qwen_gpu"),
        vad_pre_roll_ms=vad_pre_roll_ms,
    )
    profile = _recognition_retention_profile(
        SimpleNamespace(
            channel="peer",
            provider="local_qwen_gpu",
            provider_options={},
            sample_rate_hz=16_000,
        ),
        settings,
    )

    assert profile.max_retained_samples == expected_samples
    assert profile.max_retained_bytes == expected_samples * 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel", "content_samples"),
    [
        ("peer", 6 * 16000),
        ("self", 7 * 16000),
    ],
)
@pytest.mark.parametrize("provider_id", ["local_qwen_gpu", "local_cohere_nano", "local_gigaam"])
async def test_production_retention_profiles_accept_listen_boundary_and_long_self_like(
    channel: str,
    content_samples: int,
    provider_id: str,
) -> None:
    settings = _retention_settings(provider_id)
    config = SimpleNamespace(
        channel=channel,
        provider=provider_id,
        provider_options={},
        sample_rate_hz=16000,
    )
    session = _TerminalBatchSession()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        channel=channel,
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=emitted.append,
        retention_profile_resolver=lambda snapshot: _recognition_retention_profile(
            config,
            snapshot,
        ),
    )
    start, end = _retention_owned_events(
        settings,
        content_samples=content_samples,
        prefix_samples=4800 if channel == "peer" else 0,
    )

    await engine.handle_owned_vad_event(start)
    assert engine.retention_snapshot.retained_samples == content_samples + (
        4800 if channel == "peer" else 0
    )
    await engine.handle_owned_vad_event(end)

    terminal = emitted[-1]
    assert terminal.outcome == "final"
    assert terminal.text == "accepted"
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", ["custom", "custom_offline"])
async def test_production_profile_accounts_real_offline_custom_buffer_for_both_selectors(
    provider_id: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("WARNING", logger="puripuly_heart.core.stt.scoped_engine")
    settings = _retention_settings(provider_id)
    config = SimpleNamespace(
        channel="peer",
        provider=provider_id,
        provider_options={"mode": "offline"},
        sample_rate_hz=16000,
    )
    sessions: list[_OfflineOpenAITranscriptionSession] = []
    emitted: list[object] = []

    async def open_session(_settings, epoch_id):
        session = _OfflineOpenAITranscriptionSession(
            endpoint="https://example.invalid/v1/audio/transcriptions",
            model="m",
            api_key="",
            source_language="en",
            sample_rate_hz=16000,
            http_client_factory=lambda **_kwargs: SimpleNamespace(aclose=lambda: asyncio.sleep(0)),
            projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch_id),
        )
        await session.start()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        channel="peer",
        session_factory=open_session,
        event_sink=emitted.append,
        retention_profile_resolver=lambda snapshot: _recognition_retention_profile(
            config,
            snapshot,
        ),
    )
    start, _end = _retention_owned_events(settings, content_samples=1600)

    await engine.handle_owned_vad_event(start)
    session = sessions[0]
    identity = session._event_projection.active_identity
    assert identity is not None
    assert identity.segment == start.segment.identity
    assert identity.provider_epoch_id == session.projection.provider_epoch_id

    assert len(session._scoped_buffer) == 3200
    assert engine.retention_snapshot.retained_samples == 1600
    assert engine.retention_snapshot.retained_bytes == len(session._scoped_buffer)
    await engine.abort()
    await engine.close()

    assert len(emitted) == 1
    terminal = emitted[0]
    assert isinstance(terminal, STTProviderTurnTerminal)
    assert terminal.identity == identity
    assert terminal.outcome == "cancelled"
    assert terminal.failure_reason == "cancelled"
    assert terminal.text_authority == "none"
    assert terminal.epoch_disposition == "retire"
    assert engine.retention_snapshot.retained_samples == 0
    assert engine.retention_snapshot.retained_bytes == 0
    assert engine.cleanup_debt == 0
    assert not engine.is_live
    assert session._stopped
    assert session._client is None
    assert not any(
        value[0].fields.get("recognition_cause") == "provider_event_drain_timeout"
        for record in caplog.records
        if (value := getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE, None)) is not None
    )


def test_custom_realtime_profile_releases_after_completed_write() -> None:
    profile = _recognition_retention_profile(
        SimpleNamespace(
            channel="peer",
            provider="custom",
            provider_options={"mode": "realtime"},
            sample_rate_hz=16000,
        ),
        _retention_settings("custom"),
    )

    assert profile.release_after_write is True
    assert profile.retained_bytes_per_sample == 2


def _gpu_build_request(
    channel: str, *, warmup: bool, provider: str = "local_qwen_gpu"
) -> ProviderRuntimeBuildRequest:
    return ProviderRuntimeBuildRequest(
        config=_resolved_config(channel, provider),
        gpu_device_id=DEVICE.device_id,
        warmup=warmup,
        model_id=LOCAL_GPU_MODEL_BY_PROVIDER[provider],
        provider_signature=(provider,),
        runtime_signature=(provider,),
        recognition_projection="scoped",
    )


def _production_gpu_owner(
    tmp_path: Path,
    client: FakeASRWorkerClient,
    *next_clients: FakeASRWorkerClient,
    provisioning=None,
    cpu_workers=None,
) -> tuple[LocalASRProviderRuntimeOwner, FakeASRWorkerFactory, asyncio.Queue, asyncio.Queue]:
    worker_factory = FakeASRWorkerFactory([FakeASRWorkerClient(), client, *next_clients])
    self_events = asyncio.Queue()
    peer_events = asyncio.Queue()
    owner = LocalASRProviderRuntimeOwner(
        provider_factory=SharedSTTProviderFactory(
            secrets=object(),
            clock=FakeClock(),
            reset_deadline_s=300.0,
            gpu_model_path=tmp_path / "model.gguf",
            asr_process_factory=cpu_workers,
            cpu_model_root=tmp_path,
        ),
        gpu_runtime_factory=lambda sink: SharedGpuASRRuntime(
            process_factory=worker_factory,
            diagnostic_sink=sink,
        ),
        provisioning=provisioning or FakeProvisioningPort(),
        self_event_handler=self_events.put,
        peer_event_handler=peer_events.put,
    )
    return owner, worker_factory, self_events, peer_events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choice", "failure", "expected"),
    [
        ("auto", None, "CUDA0"),
        ("vulkan:1", None, "CUDA0"),
        ("vulkan:vulkan:1", None, "Vulkan1"),
        ("vulkan:auto", None, "Vulkan0"),
        ("vulkan:0", None, "Vulkan0"),
        ("auto", "ambiguous", "Vulkan0"),
        ("auto", "unsupported", "Vulkan0"),
        ("auto", "timeout", "Vulkan1"),
        ("auto", "launch", "Vulkan1"),
        ("auto", "activation", "Vulkan1"),
        ("auto", "wrong_card", "Vulkan1"),
        ("auto", "wrong_backend", "Vulkan1"),
    ],
)
async def test_gpu_owner_resolves_one_physical_card_and_retires_cuda_before_fallback(
    tmp_path, monkeypatch, choice, failure, expected
):
    from puripuly_heart.core.local_asr import cuda_package
    from puripuly_heart.core.runtime import gpu_asr

    nvidia = replace(
        DEVICE,
        device_id="vulkan:1",
        name="Vulkan1",
        registry_index=1,
        description="NVIDIA GeForce RTX 4090",
    )
    devices = (DEVICE, nvidia)
    if failure == "ambiguous":
        devices += (replace(nvidia, device_id="vulkan:2", registry_index=2),)
    prepared = []
    launches = []
    directory = tmp_path / "CUDA"

    async def discover(_client):
        return devices

    async def prepare(*, allow_download, on_status):
        assert allow_download
        prepared.append(directory)
        await on_status(SimpleNamespace(state="downloading", percent=42))
        if failure == "timeout":
            await asyncio.Event().wait()
        return directory

    class Worker(FakeASRWorkerClient):
        async def activate(self, *, model_path, device_id, backend):
            result = await super().activate(model_path=model_path, device_id=device_id)
            if backend == "cuda":
                if failure == "activation":
                    raise ASRWorkerRequestError("backend_failure")
                return replace(
                    result,
                    device=DEVICE if failure == "wrong_card" else nvidia,
                    backend="Vulkan1" if failure == "wrong_backend" else "CUDA0",
                )
            if device_id == nvidia.device_id:
                return replace(result, device=nvidia, backend="Vulkan1")
            return replace(result, backend="Vulkan0")

    first, second = Worker(), Worker()
    owner, workers, _, _ = _production_gpu_owner(tmp_path, first, second)
    start = workers.start

    async def launch(*, mode, cuda_dir=None, **kwargs):
        if mode == "persistent":
            launches.append((cuda_dir, first.is_closed))
            if cuda_dir is not None and failure == "launch":
                raise OSError("unavailable")
        return await start(mode=mode, cuda_dir=cuda_dir, **kwargs)

    monkeypatch.setattr(FakeASRWorkerClient, "discover", discover)
    monkeypatch.setattr(workers, "start", launch)
    monkeypatch.setattr(cuda_package, "ensure_asr_cuda", prepare)
    monkeypatch.setattr(
        gpu_asr,
        "supports_cuda",
        lambda name, *, asr: asr and name == nvidia.description and failure != "unsupported",
    )
    if failure == "timeout":
        monkeypatch.setattr(gpu_asr, "GPU_CUDA_PREPARATION_SECONDS", 0)

    try:
        await owner.start()
        await owner.discover_gpu()
        assert not prepared and not launches
        request = replace(_gpu_build_request("self", warmup=True), gpu_device_id=choice)
        result = await owner.replace_provider(request, start=True)
        assert result.status == "applied"
        gpu = owner.snapshot.gpu
        assert gpu.configured_device_id == choice
        assert gpu.effective_backend == expected
        assert gpu.resolved_device_id == (
            DEVICE.device_id if expected == "Vulkan0" else nvidia.device_id
        )
        assert gpu.model_resident and not gpu.retry_required
        await owner.warmup_channel("self")
        if expected == "CUDA0":
            assert launches == [(directory, False)]
            assert first.activate_calls == [(tmp_path / "model.gguf", nvidia.device_id)]
        elif failure in {"activation", "wrong_card", "wrong_backend"}:
            assert launches == [(directory, False), (None, True)]
            assert second.activate_calls == [(tmp_path / "model.gguf", nvidia.device_id)]
        elif failure == "launch":
            assert launches == [(directory, False), (None, False)]
        else:
            assert launches == [(None, False)]
        if expected == "CUDA0" or failure in {
            "timeout",
            "launch",
            "activation",
            "wrong_card",
            "wrong_backend",
        }:
            assert prepared == [directory]
            assert any(
                d.event == "cuda_preparation" and d.progress_percent == 42
                for d in owner.diagnostics
            )
        else:
            assert not prepared
        ready = [d for d in owner.diagnostics if d.event == "activation_ready"]
        assert [d.backend for d in ready] == [expected]
        if failure:
            assert any(d.event == "cuda_fallback" and d.failure_code for d in owner.diagnostics)
            assert not any(d.event == "activation_failed" for d in owner.diagnostics)
    finally:
        await owner.close()


async def _recognize_gpu_speech(
    owner,
    channel,
    events,
    *,
    settings: AudioSegmentSettingsSnapshot | None = None,
) -> object:
    start, end = _retention_owned_events(
        settings or _retention_settings("local_qwen_gpu"),
        content_samples=1600,
    )
    await owner.handle_owned_vad_event(channel, start)
    await owner.handle_owned_vad_event(channel, end)
    return await asyncio.wait_for(events.get(), timeout=1)


def _self_gpu_capture(runtime, provider, source_factory, *, admission=None):
    config = SelfCaptureSessionConfig(
        provider_id=provider,
        provider_signature=(provider,),
        capture_signature=("microphone",),
        runtime_signature=(provider,),
        target_sample_rate_hz=16000,
        local_gpu=True,
    )
    capture, loop = _capture_with_runtime(
        runtime,
        source_factory,
        lambda config, warmup: _gpu_build_request(
            "self", provider=config.provider_id, warmup=warmup
        ),
        admission=admission,
    )
    return capture, config, loop


def _capture_with_runtime(runtime, source_factory, build_request, *, admission=None):
    loop = LoopHarness()
    capture = SelfCaptureSessionOwner(
        admission=admission or RecordingAdmission(),
        provider=SelfCaptureProviderAdapter(runtime, _ChannelReset()),
        provider_request_factory=build_request,
        source_factory=source_factory,
        vad_factory=lambda _config: object(),
        run_audio_loop=loop.run,
        vad_sink=SimpleNamespace(
            handle_vad_event=lambda event: runtime.handle_owned_vad_event("self", event)
        ),
    )
    return capture, loop


async def _first_self_terminal(loop, events):
    await asyncio.wait_for(loop.started.wait(), timeout=10)
    sink = loop.calls[0]["sink"]
    utterance = uuid4()
    pcm = np.ones(1600, dtype=np.float32)
    await sink.handle_vad_event(SpeechStart(utterance, pcm[:0], pcm))
    await sink.handle_vad_event(SpeechEnd(utterance))
    return await asyncio.wait_for(events.get(), timeout=10)


@pytest.mark.asyncio
@pytest.mark.parametrize("optional_warmup_timeout", [False, True])
async def test_cpu_auto_dormant_language_change_recognizes_with_new_nano_hint(
    tmp_path, monkeypatch, optional_warmup_timeout
):
    class ImmediateWorkers(WorkerFactory):
        async def start(self, **options):
            worker = await super().start(**options)
            worker.finish.set()
            return worker

    cpu_workers = ImmediateWorkers()
    monkeypatch.setattr(
        "puripuly_heart.providers.stt.local_cpu.inspect_required_cpu_model_installs",
        lambda *args, **kwargs: _ready_snapshot(),
    )
    monkeypatch.setattr(LocalCppSTTBackend, "_validate_runtime_assets", lambda self: None)
    runtime, _, events, _ = _production_gpu_owner(
        tmp_path, FakeASRWorkerClient(), cpu_workers=cpu_workers
    )
    capture, loop = _capture_with_runtime(
        runtime,
        lambda _: RecordingSource(),
        lambda config, warmup: build_self_stt_provider_request_from_config(config, warmup=warmup),
    )
    korean = _settings("local_cpu_auto")
    english = replace(
        korean,
        intent=replace(
            korean.intent, languages=replace(korean.intent.languages, source_language="en")
        ),
    )
    en = build_self_capture_session_config_from_vnext(english)
    ko = build_self_capture_session_config_from_vnext(korean)
    try:
        await runtime.start()
        assert en.model_id == ko.model_id == COHERE_NANO_MODEL_ID
        await capture.prepare_provider(en)
        attached = runtime.current_provider("self")
        assert attached is not None
        await capture.prepare_provider(en)
        assert runtime.current_provider("self") is attached
        await capture.prepare_provider(ko)
        assert not cpu_workers.workers and not loop.started.is_set()
        if optional_warmup_timeout:

            def timeout():
                raise TimeoutError("PRIVATE_WARMUP_DETAIL")

            monkeypatch.setattr(runtime.current_provider("self"), "backend_prepare", timeout)
        assert (await capture.apply_intent(ko, enabled=True)).effective_active
        if optional_warmup_timeout:
            (failure,) = [d for d in runtime.diagnostics if d.event == "provider_warmup"]
            assert failure.outcome == "degraded"
            assert failure.failure_diagnostics.category == "timeout"
            assert failure.failure_diagnostics.fields["warmup_usable"] is True
            assert "PRIVATE_" not in repr(failure.failure_diagnostics)
        terminal = await _first_self_terminal(loop, events)
        assert (terminal.outcome, terminal.text) == ("final", "completed speech")
        (worker,) = cpu_workers.workers
        assert worker.language_hints == ["ko"]
    finally:
        await capture.close()
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_origin,keep_waiting",
    [("activation", True), ("model_assets", True), ("model_assets", False)],
)
async def test_install_completion_resumes_only_matching_still_waiting_capture(
    tmp_path, first_origin, keep_waiting
):
    gate = asyncio.Event()
    store = MutableProvisioningBackend(_all_states("missing"), release_install=gate)
    completed = asyncio.Event()
    resumed = []

    async def resume(channel, model_id):
        resumed.append((channel, model_id))
        await capture.apply_intent(config, enabled=True)

    async def install_result(result):
        await interaction.resume_installed(result, resume)
        completed.set()

    installs = provisioning_owner(
        store,
        model_root=tmp_path,
        gpu_install_result=install_result,
        state_changed=lambda state: interaction.observe_provisioning(state),
    )
    client = FakeASRWorkerClient()
    runtime, _, events, _ = _production_gpu_owner(tmp_path, client, provisioning=installs)
    interaction, _ = gpu_interaction(runtime, installs)
    admission = SelfCaptureAdmissionAdapter(
        state_provider=lambda _: SelfCaptureAdmissionState(True, True, True, "ready", 1),
        validate_gpu_activation=lambda: interaction.validate_activation(
            "self", model_id=COHERE_GPU_MODEL_ID
        ),
        effect_sink=lambda effect: pytest.fail(str(effect)),
    )
    capture, config, loop = _self_gpu_capture(
        runtime, "local_cohere_gpu", lambda _: RecordingSource(), admission=admission
    )
    try:
        await runtime.start()
        if first_origin == "model_assets":
            installs.start_install(
                LocalASRInstallRequest(
                    backend="gpu",
                    model_ids=(COHERE_GPU_MODEL_ID,),
                    locale="en",
                    origin=first_origin,
                    explicit_gpu_intent=True,
                )
            )
            await asyncio.wait_for(store.install_started.wait(), timeout=1)
        waiting = await capture.apply_intent(config, enabled=True)
        assert waiting.state is SelfCaptureSessionState.ADMISSION_PENDING and waiting.desired_active
        await asyncio.wait_for(store.install_started.wait(), timeout=1)
        assert (
            await interaction.validate_activation("peer", model_id=LOCAL_QWEN_GPU_MODEL_ID)
            == "task_busy"
        )
        assert interaction.snapshot.pending_channels == {"self"}
        if not keep_waiting:
            interaction.clear_pending("self")
            await capture.apply_intent(config, enabled=False)
        gate.set()
        await asyncio.wait_for(completed.wait(), timeout=2)
        assert store.install_calls == [COHERE_GPU_MODEL_ID]
        assert not interaction.snapshot.pending_channels
        if keep_waiting:
            assert resumed == [("self", COHERE_GPU_MODEL_ID)]
            assert (
                runtime.snapshot.gpu.active_channels == {"self"}
                and capture.snapshot.effective_active
            )
            terminal = await _first_self_terminal(loop, events)
            assert (terminal.outcome, terminal.text) == ("final", "self-1")
        else:
            assert not resumed and not runtime.snapshot.gpu.model_resident
    finally:
        gate.set()
        await installs.close()
        await capture.close()
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["local_qwen_gpu", "local_cohere_gpu"])
@pytest.mark.parametrize("peer_active", [False, True])
async def test_activate_dormant_gpu_selection_before_source_open(tmp_path, provider, peer_active):
    client = FakeASRWorkerClient()
    runtime, workers, events, peer_events = _production_gpu_owner(tmp_path, client)
    opened = []

    def source_factory(_config):
        opened.append(
            (runtime.snapshot.gpu.configured_model_id, runtime.snapshot.gpu.active_channels)
        )
        return RecordingSource()

    capture, config, loop = _self_gpu_capture(runtime, provider, source_factory)
    model_id = LOCAL_GPU_MODEL_BY_PROVIDER[provider]
    settings = _retention_settings(provider)
    try:
        await runtime.start()
        await capture.prepare_provider(config)
        attached = runtime.current_provider("self")
        assert attached is not None
        assert workers.modes == ["discovery"]
        assert not opened and not runtime.snapshot.gpu.model_resident
        if peer_active:
            peer = await runtime.replace_provider(
                _gpu_build_request("peer", provider=provider, warmup=True), start=True
            )
            assert peer.status == "applied"
        active = await capture.apply_intent(config, enabled=True)
        assert active.effective_active
        assert opened == [(model_id, {"self", "peer"} if peer_active else {"self"})]
        assert runtime.current_provider("self") is attached
        assert workers.modes == ["discovery", "persistent"]
        assert len(client.activate_calls) == 1
        terminal = await _first_self_terminal(loop, events)
        assert (terminal.outcome, terminal.text) == ("final", "self-1")
        await capture.apply_intent(config, enabled=False)
        if peer_active:
            assert runtime.snapshot.gpu.active_channels == {"peer"}
            other = await _recognize_gpu_speech(runtime, "peer", peer_events, settings=settings)
            assert (other.outcome, other.text) == ("final", "peer-2")
        else:
            assert not runtime.snapshot.gpu.model_resident
    finally:
        await capture.close()
        await runtime.close()
    assert client.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["cancel", "worker_failure", "conflict"])
async def test_dormant_gpu_activation_cleans_up_without_opening_source(tmp_path, outcome):
    gate = asyncio.Event()
    client = FakeASRWorkerClient(
        activation_gate=gate if outcome == "cancel" else None,
        activation_error=(
            ASRWorkerRequestError("out_of_memory", {"raw_payload": "PRIVATE_GPU_DETAIL"})
            if outcome == "worker_failure"
            else None
        ),
    )
    runtime, workers, _, peer_events = _production_gpu_owner(tmp_path, client)
    capture, config, _ = _self_gpu_capture(
        runtime, "local_cohere_gpu", lambda _: pytest.fail("source opened before GPU ready")
    )
    task = None
    try:
        await runtime.start()
        await capture.prepare_provider(config)
        if outcome == "conflict":
            peer = await runtime.replace_provider(
                _gpu_build_request("peer", warmup=True), start=True
            )
            assert peer.status == "applied"
            interaction, presentations = gpu_interaction(runtime)
            interaction.observe_runtime(runtime.snapshot)
            interaction.set_ui_state("ready", origin="activation")
            healthy = interaction.snapshot
            interaction.retry_activation = lambda: pytest.fail("must not restart healthy Peer")
            assert (
                await interaction.validate_activation("self", model_id=COHERE_GPU_MODEL_ID)
                == "model_change_requires_quiesce"
            )
            assert interaction.snapshot == healthy
            assert presentations[-1].state == "ready" and presentations[-1].notice is None
            await interaction.handle_notice_action("restart")
        task = asyncio.create_task(capture.apply_intent(config, enabled=True))
        if outcome == "cancel":
            await asyncio.wait_for(client.activation_started.wait(), timeout=1)
            stopped = await asyncio.wait_for(capture.apply_intent(config, enabled=False), timeout=1)
            assert stopped.state is SelfCaptureSessionState.STOPPED
            await task
        else:
            failed = await task
            assert failed.state is SelfCaptureSessionState.FAULTED
            assert failed.failure_reason is SelfCaptureFailureReason.PROVIDER_FAILED
            assert not failed.desired_active
            assert failed.failure_diagnostics.operation == "provider_warmup"
            assert failed.failure_diagnostics.fields["warmup_usable"] is False
            (failure,) = [d for d in runtime.diagnostics if d.event == "provider_warmup"]
            assert failure.outcome == "failed"
            assert failure.failure_diagnostics.fields["warmup_usable"] is False
            assert failure.failure_diagnostics.diagnostic_id in {
                cause.diagnostic_id for cause in failed.failure_diagnostics.causes
            }
            assert "PRIVATE_" not in repr(failed.failure_diagnostics)
        assert not capture.snapshot.effective_active
        assert runtime.current_provider("self") is None
        if outcome == "conflict":
            assert runtime.snapshot.gpu.active_channels == {"peer"}
            assert runtime.snapshot.gpu.configured_model_id == LOCAL_QWEN_GPU_MODEL_ID
            terminal = await _recognize_gpu_speech(runtime, "peer", peer_events)
            assert (terminal.outcome, terminal.text) == ("final", "peer-1")
            assert client.close_calls == 0
        else:
            assert not runtime.snapshot.gpu.active_channels
            assert runtime.snapshot.gpu.worker_pid is None
            assert client.is_closed
        assert workers.modes == ["discovery", "persistent"]
    finally:
        gate.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        await capture.close()
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial", "target", "mode"),
    [
        (initial, target, mode)
        for initial, target in [
            ("local_qwen_gpu", "local_cohere_gpu"),
            ("local_cohere_gpu", "local_qwen_gpu"),
        ]
        for mode in ["preset", "settings", "dormant", "conflicting_peer", "missing"]
    ]
    + [("local_qwen_gpu", "local_cohere_gpu", "unsupported_language")],
)
async def test_same_device_gpu_model_change_preserves_other_capture_and_keeps_recognizing(
    composed_app, tmp_path, monkeypatch, initial, target, mode
):
    _, http, create = composed_app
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
    loop = LoopHarness()
    app, presentation = create()
    await app.start()
    control = app.control()
    runtime = control.pipeline.local_asr_runtime
    capture = control.pipeline.self_capture
    monkeypatch.setattr(capture, "_source_factory", lambda _: RecordingSource())
    monkeypatch.setattr(capture, "_vad_factory", lambda _: object())
    monkeypatch.setattr(capture, "_run_audio_loop", loop.run)
    current = app.compatibility_settings()
    device = current.intent.stt.gpu_device_id
    if mode == "preset":
        candidate = replace(
            current,
            intent=replace(current.intent, stt=replace(current.intent.stt, provider=initial)),
        )
        assert (await app.apply_preset_candidate(candidate)).applied
    else:
        selected = await headless.operation(
            app,
            "provider.apply",
            {"channel": "both" if mode == "conflicting_peer" else "self", "provider": initial},
            "initial",
        )
        assert selected["status"] == "applied"
    if mode == "unsupported_language":
        current = app.compatibility_settings()
        candidate = replace(
            current,
            intent=replace(
                current.intent, languages=replace(current.intent.languages, source_language="ru")
            ),
        )
        assert (await app.apply_preset_candidate(candidate)).applied
    if mode == "dormant":
        probe = await headless.operation(app, "recognition.probe", {"channel": "self"}, "first")
        assert probe["recognition_result"] == "succeeded"
    else:
        opened = await headless.operation(
            app, "capture.set", {"channel": "self", "enabled": True}, "talk"
        )
        assert opened["status"] == "applied"
        await asyncio.wait_for(loop.started.wait(), 1)
    assert runtime.snapshot.gpu.active_channels == {"self"}
    assert runtime.snapshot.gpu.configured_model_id == LOCAL_GPU_MODEL_BY_PROVIDER[initial]

    target_model = LOCAL_GPU_MODEL_BY_PROVIDER[target]
    if mode == "conflicting_peer":
        peer = await runtime.replace_provider(
            replace(
                _gpu_build_request("peer", provider=initial, warmup=True),
                gpu_device_id=device,
            ),
            start=True,
        )
        assert peer.status == "applied", peer.failure_code
    before = (await control.query("capture.channels", {}))["channels"]
    gpu_before = (await control.query("gpu.status", {}))["runtime"]
    assert (gpu_before["phase"], gpu_before["failure_code"]) == ("ready", None)
    assert before["self"]["desired_active"] == (mode != "dormant")
    assert before["self"]["effective_active"] == (mode != "dormant")
    assert not before["peer"]["desired_active"] and not before["peer"]["effective_active"]
    if mode == "missing":
        assets.states[target_model] = LocalSTTInstallState(status="missing")
    rejected = mode in {"conflicting_peer", "missing", "unsupported_language"}
    if mode == "preset":
        current = app.compatibility_settings()
        candidate = replace(
            current,
            intent=replace(current.intent, stt=replace(current.intent.stt, provider=target)),
        )
        applied = await app.apply_preset_candidate(candidate)
        assert applied.saved and applied.applied
        assert app.preset_runtime_converged(candidate)
    else:
        applied = await headless.operation(
            app, "provider.apply", {"channel": "self", "provider": target}, "switch"
        )
        assert applied["status"] == ("degraded" if rejected else "applied")
        if mode == "missing":
            receipt = applied["transaction"]["diagnostics"]
            assert receipt["code"] == "stt_runtime_apply_not_converged"
            (cause,) = receipt["causes"]
            assert (cause["code"], cause["channel"]) == ("missing", "self")
            assert cause["fields"]["model_id"] == target_model
            assert cause["fields"]["provider"] == target
    expected_model = LOCAL_GPU_MODEL_BY_PROVIDER[initial] if rejected else target_model
    expected_channels = {"self", "peer"} if mode == "conflicting_peer" else {"self"}
    gpu_after = (await control.query("gpu.status", {}))["runtime"]
    assert (gpu_after["phase"], gpu_after["failure_code"]) == ("ready", None)
    assert gpu_after["configured_model_id"] == expected_model
    assert gpu_after["model_resident"]
    assert runtime.snapshot.gpu.configured_model_id == expected_model
    assert runtime.snapshot.gpu.configured_device_id == device
    assert runtime.snapshot.gpu.active_channels == expected_channels
    assert first.is_closed == (not rejected)
    after = (await control.query("capture.channels", {}))["channels"]
    assert after["self"]["desired_active"] == before["self"]["desired_active"]
    assert after["self"]["effective_active"] == before["self"]["effective_active"]
    assert after["peer"] == before["peer"]

    if mode == "dormant":
        assert not loop.calls
        probe = await headless.operation(app, "recognition.probe", {"channel": "self"}, "second")
        assert probe["recognition_result"] == "succeeded"
        assert probe["exercised_provider"] == target
        assert len(first.transcribe_calls) == 1
    else:
        sink = loop.calls[-1]["sink"]
        utterance = uuid4()
        pcm = np.ones(1600, dtype=np.float32)
        await sink.handle_vad_event(SpeechStart(utterance, pcm[:0], pcm))
        await sink.handle_vad_event(SpeechEnd(utterance))
        await headless.wait_until(lambda: presentation.dashboard.transcript == "self-1")
        assert len(first.transcribe_calls) == int(rejected)
        gpu_final = (await control.query("gpu.status", {}))["runtime"]
        assert (gpu_final["phase"], gpu_final["configured_model_id"]) == (
            "ready",
            expected_model,
        )
    if rejected:
        assert not second.activate_calls
        assert not second.transcribe_calls
        assert workers.modes == ["discovery", "persistent"]
    else:
        assert len(second.transcribe_calls) == 1
        assert second.activate_calls == [(tmp_path / target_model, device)]
        assert workers.modes == ["discovery", "persistent", "persistent"]
    if mode == "preset":
        engine = runtime.current_provider("self")
        assert (await app.apply_preset_candidate(candidate)).applied
        assert runtime.current_provider("self") is engine and not second.is_closed
    assert not assets.install_calls and not http.requests


@pytest.mark.asyncio
async def test_conflicting_peer_model_cannot_preempt_self_or_hijack_queued_recognition(tmp_path):
    first, second = FakeASRWorkerClient(), FakeASRWorkerClient()
    owner, workers, self_events, peer_events = _production_gpu_owner(tmp_path, first, second)
    try:
        await owner.start()
        active = await owner.replace_provider(_gpu_build_request("self", warmup=True), start=True)
        assert active.status == "applied"
        peer = _gpu_build_request("peer", warmup=True, provider="local_cohere_gpu")
        denied = await owner.replace_provider(peer, start=True)
        assert denied.status == "failed"
        assert denied.failure_code == "model_change_requires_quiesce"
        assert owner.snapshot.gpu.phase == "ready"
        assert owner.snapshot.gpu.failure_code is None
        assert owner.snapshot.gpu.active_channels == {"self"}
        assert owner.snapshot.gpu.configured_model_id == LOCAL_QWEN_GPU_MODEL_ID
        assert (await _recognize_gpu_speech(owner, "self", self_events)).text == "self-1"
        assert workers.modes == ["discovery", "persistent"]
        await owner.release_channel("self", mode="abort")
        activated = await owner.replace_provider(peer, start=True)
        assert activated.status == "applied"
        assert owner.snapshot.gpu.configured_model_id == COHERE_GPU_MODEL_ID
        assert owner.snapshot.gpu.active_channels == {"peer"}
        result = await _recognize_gpu_speech(
            owner, "peer", peer_events, settings=_retention_settings("local_cohere_gpu")
        )
        assert (result.outcome, result.text) == ("final", "peer-1")
        assert second.transcribe_calls[0][-1] == "en"
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("peer_active", [False, True])
async def test_production_self_ingress_prepares_gpu_before_first_speech(
    tmp_path: Path,
    peer_active: bool,
) -> None:
    client = FakeASRWorkerClient()
    owner, workers, self_events, peer_events = _production_gpu_owner(tmp_path, client)
    adapter = SelfCaptureProviderAdapter(owner, None)
    config = SelfCaptureSessionConfig(
        provider_id="local_qwen_gpu",
        provider_signature=("local_qwen_gpu",),
        capture_signature=("capture",),
        runtime_signature=("local_qwen_gpu",),
        target_sample_rate_hz=16000,
        local_gpu=True,
    )
    try:
        await owner.start()
        if peer_active:
            peer_result = await owner.replace_provider(
                _gpu_build_request("peer", warmup=True),
                start=True,
            )
            assert peer_result.status == "applied"
            assert owner.snapshot.gpu.active_channels == frozenset({"peer"})
            assert owner.snapshot.gpu.model_resident
        else:
            assert owner.snapshot.gpu.active_channels == frozenset()
            assert not owner.snapshot.gpu.model_resident
        assert not adapter.is_ready(config)
        result = await owner.replace_provider(
            _gpu_build_request("self", warmup=True),
            start=False,
        )
        assert result.status == "applied"
        assert adapter.is_ready(config)
        await adapter.start_ingress()
        expected_channels = frozenset({"self", "peer"} if peer_active else {"self"})
        assert owner.snapshot.gpu.active_channels == expected_channels
        assert owner.snapshot.gpu.phase == "ready"
        assert owner.snapshot.gpu.model_resident
        assert owner.snapshot.gpu.worker_pid == client.pid
        assert workers.modes == ["discovery", "persistent"]
        assert len(client.activate_calls) == 1
        assert client.transcribe_calls == []
        assert self_events.empty()
        assert peer_events.empty()
        await adapter.warmup()
        assert len(client.activate_calls) == 1
        terminal = await _recognize_gpu_speech(owner, "self", self_events)
        assert terminal.outcome == "final"
        assert terminal.text == "self-1"
        assert len(client.activate_calls) == 1
        await owner.release_channel("self", mode="abort")
        if peer_active:
            assert owner.snapshot.gpu.active_channels == frozenset({"peer"})
            assert owner.snapshot.gpu.worker_pid == client.pid
            assert client.close_calls == 0
            peer_terminal = await _recognize_gpu_speech(owner, "peer", peer_events)
            assert peer_terminal.outcome == "final"
            assert peer_terminal.text == "peer-2"
        else:
            assert owner.snapshot.gpu.active_channels == frozenset()
            assert client.close_calls == 1
    finally:
        await owner.close()
    assert client.close_calls == 1


@pytest.mark.asyncio
async def test_production_peer_without_warmup_stays_lazy_until_requested(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient()
    owner, workers, _self_events, _peer_events = _production_gpu_owner(tmp_path, client)
    try:
        await owner.start()
        result = await owner.replace_provider(
            _gpu_build_request("peer", warmup=False),
            start=True,
        )
        assert result.status == "applied"
        assert workers.modes == ["discovery"]
        assert owner.snapshot.gpu.active_channels == frozenset()
        await owner.warmup_channel("peer")
        assert workers.modes == ["discovery", "persistent"]
        assert owner.snapshot.gpu.active_channels == frozenset({"peer"})
        assert owner.snapshot.gpu.model_resident
        assert client.transcribe_calls == []
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_production_failed_gpu_preparation_discards_backend_resources(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient(activation_error=ASRWorkerRequestError("model_missing"))
    owner, workers, self_events, _peer_events = _production_gpu_owner(tmp_path, client)
    try:
        await owner.start()
        result = await owner.replace_provider(
            _gpu_build_request("self", warmup=True),
            start=False,
        )
        assert result.status == "failed"
        assert result.failure_code == "model_missing"
        assert result.failure_stage == "provider_warmup"
        assert result.failure_type == "GpuASRManualRetryRequired"
        assert owner.current_provider("self") is None
        assert owner.snapshot.gpu.active_channels == frozenset()
        assert not owner.snapshot.gpu.model_resident
        assert workers.modes == ["discovery", "persistent"]
        assert client.close_calls == 1
        assert client.transcribe_calls == []
        assert self_events.empty()
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_production_cancelled_gpu_preparation_discards_backend_resources(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient(activation_gate=asyncio.Event())
    owner, workers, self_events, _peer_events = _production_gpu_owner(tmp_path, client)
    await owner.start()
    building = asyncio.create_task(
        owner.replace_provider(_gpu_build_request("self", warmup=True), start=False)
    )
    try:
        await asyncio.wait_for(client.activation_started.wait(), timeout=1)
        building.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(building, timeout=1)
        assert owner.current_provider("self") is None
        assert owner.snapshot.gpu.active_channels == frozenset()
        assert not owner.snapshot.gpu.model_resident
        assert workers.modes == ["discovery", "persistent"]
        assert client.close_calls == 1
        assert client.transcribe_calls == []
        assert self_events.empty()
    finally:
        client.activation_gate.set()
        await asyncio.gather(building, return_exceptions=True)
        await owner.close()


@pytest.mark.asyncio
async def test_scoped_gpu_warmup_cannot_revive_closing_or_closed_engine(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient(activation_gate=asyncio.Event())
    owner, _workers, self_events, _peer_events = _production_gpu_owner(tmp_path, client)
    await owner.start()
    result = await owner.replace_provider(
        _gpu_build_request("self", warmup=False),
        start=False,
    )
    assert result.status == "applied"
    engine = owner.current_provider("self")
    preparing = asyncio.create_task(engine.warmup())
    closing = None
    try:
        await asyncio.wait_for(client.activation_started.wait(), timeout=1)
        closing = asyncio.create_task(engine.close_backend())
        async with asyncio.timeout(1):
            while engine.is_live:
                await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="engine is closed"):
            await engine.warmup()
        client.activation_gate.set()
        with pytest.raises(RuntimeError, match="engine is closed"):
            await asyncio.wait_for(preparing, timeout=1)
        await asyncio.wait_for(closing, timeout=1)
        assert owner.snapshot.gpu.active_channels == frozenset()
        assert client.close_calls == 1
        assert client.transcribe_calls == []
        assert self_events.empty()
        with pytest.raises(RuntimeError, match="engine is closed"):
            await engine.warmup()
    finally:
        client.activation_gate.set()
        await asyncio.gather(
            preparing,
            *(() if closing is None else (closing,)),
            return_exceptions=True,
        )
        await owner.close()


@pytest.mark.asyncio
async def test_production_same_channel_replacement_survives_retired_backend_close(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient()
    owner, workers, self_events, _peer_events = _production_gpu_owner(tmp_path, client)
    try:
        await owner.start()
        request = _gpu_build_request("self", warmup=True)
        assert (await owner.replace_provider(request, start=True)).status == "applied"
        retired = owner.current_provider("self")
        replacement = replace(request, runtime_signature=("replacement_input",))
        assert (await owner.replace_provider(replacement, start=True)).status == "applied"
        current = owner.current_provider("self")
        assert current is not retired
        assert owner.snapshot.gpu.active_channels == frozenset({"self"})
        assert owner.snapshot.gpu.model_resident
        assert client.close_calls == 0
        assert workers.modes == ["discovery", "persistent"]
        assert len(client.activate_calls) == 1
        terminal = await _recognize_gpu_speech(
            owner,
            "self",
            self_events,
            settings=replace(
                _retention_settings("local_qwen_gpu"),
                runtime_signature=replacement.runtime_signature,
            ),
        )
        assert terminal.outcome == "final"
        assert terminal.text == "self-1"
        assert not retired.is_live
        assert owner.snapshot.gpu.active_channels == frozenset({"self"})
        assert client.close_calls == 0
        await owner.release_channel("self", mode="abort")
        assert owner.snapshot.gpu.active_channels == frozenset()
        assert client.close_calls == 1
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_production_cancelled_same_channel_candidate_preserves_live_preparation(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient(activation_gate=asyncio.Event())
    owner, workers, self_events, _peer_events = _production_gpu_owner(tmp_path, client)
    await owner.start()
    request = _gpu_build_request("self", warmup=False)
    assert (await owner.replace_provider(request, start=True)).status == "applied"
    current = owner.current_provider("self")
    warming = asyncio.create_task(owner.warmup_channel("self"))
    candidate = None
    try:
        await asyncio.wait_for(client.activation_started.wait(), timeout=1)
        candidate = asyncio.create_task(
            owner.replace_provider(replace(request, warmup=True), start=True)
        )
        async with asyncio.timeout(1):
            while len(owner._gpu_runtime._active_channels.get("self", ())) != 2:
                await asyncio.sleep(0)
        candidate.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(candidate, timeout=1)
        assert owner.current_provider("self") is current
        assert current.is_live
        assert owner.snapshot.gpu.active_channels == frozenset({"self"})
        assert client.close_calls == 0
        assert not warming.done()
        client.activation_gate.set()
        await asyncio.wait_for(warming, timeout=1)
        assert owner.snapshot.gpu.model_resident
        assert workers.modes == ["discovery", "persistent"]
        terminal = await _recognize_gpu_speech(owner, "self", self_events)
        assert terminal.outcome == "final"
        assert terminal.text == "self-1"
    finally:
        client.activation_gate.set()
        await asyncio.gather(
            warming,
            *(() if candidate is None else (candidate,)),
            return_exceptions=True,
        )
        await owner.close()
    assert client.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ready", "cancel", "failure"])
@pytest.mark.parametrize("provider_id", ["local_cohere_nano", "local_gigaam"])
async def test_cpu_backend_preparation_drains_without_constructing_cancelled_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str, provider_id: str
) -> None:
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    construction_threads = []
    original_prepare = runtime_wiring.prepare_local_stt_backend_dependencies
    original_create = runtime_wiring.create_stt_backend_from_resolved_config

    def prepare(config: ResolvedSTTConfig) -> None:
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(3)
            if outcome == "failure":
                raise OSError("selected backend unavailable")
            original_prepare(config)
        finally:
            finished.set()

    def create(config: ResolvedSTTConfig, **kwargs: object) -> object:
        construction_threads.append(threading.get_ident())
        return original_create(config, **kwargs)

    monkeypatch.setattr(runtime_wiring, "prepare_local_stt_backend_dependencies", prepare)
    monkeypatch.setattr(runtime_wiring, "create_stt_backend_from_resolved_config", create)
    factory = SharedSTTProviderFactory(
        secrets=InMemorySecretStore(),
        clock=FakeClock(),
        reset_deadline_s=300,
        gpu_model_path=None,
    )
    request = replace(
        _gpu_build_request("self", warmup=False),
        config=replace(_resolved_config("self", provider_id), source_language="en"),
    )
    task = asyncio.create_task(factory.create(request, gpu_runtime=object()))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        progressed = asyncio.Event()
        loop.call_soon(progressed.set)
        await asyncio.wait_for(progressed.wait(), 1)
        assert not task.done()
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
            with pytest.raises(OSError, match="selected backend unavailable"):
                await asyncio.wait_for(task, 1)
        else:
            provider = await asyncio.wait_for(task, 1)
            assert provider.accepted_settings_scope[0] == provider_id
            assert construction_threads == [loop_thread]
            await provider.close_backend()
        assert finished.is_set()
        if outcome != "ready":
            assert construction_threads == []
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "model_id"),
    [("local_qwen_gpu", LOCAL_QWEN_GPU_MODEL_ID), ("local_cohere_gpu", COHERE_GPU_MODEL_ID)],
)
async def test_gpu_backend_resolves_default_path_without_blocking_or_starting_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider_id: str, model_id: str
) -> None:
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    model_path = tmp_path / "synthetic-selected.gguf"

    class Runtime:
        activation_calls = 0
        deactivation_calls = 0

        async def activate_channel(self, *_args, **_kwargs):
            self.activation_calls += 1
            return ASRWorkerActivation(DEVICE, model_load_seconds=0.1, warmup_seconds=0.2)

        async def deactivate_channel(self, *_args, **_kwargs):
            self.deactivation_calls += 1

    runtime = Runtime()

    def resolve(**kwargs) -> Path:
        assert kwargs == {"model_id": model_id}
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(3)
        return model_path

    monkeypatch.setattr(runtime_wiring, "local_gpu_model_path", resolve)
    factory = SharedSTTProviderFactory(
        secrets=object(), clock=FakeClock(), reset_deadline_s=300, gpu_model_path=None
    )
    task = asyncio.create_task(
        factory.create(
            _gpu_build_request("self", warmup=False, provider=provider_id), gpu_runtime=runtime
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert not task.done()
        release.set()
        provider = await asyncio.wait_for(task, 1)
        assert runtime.activation_calls == 0
        assert provider.accepted_settings_scope[0] == provider_id
        assert provider.backend_prepare.__self__.model_id == model_id
        assert provider.backend_prepare.__self__.language_hint == "ko"
        assert provider.backend_prepare.__self__.model_path == model_path
        await provider.close_backend()
        assert runtime.activation_calls == 0
        assert runtime.deactivation_calls == 1
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("replacement", ["second", ""])
async def test_retained_rolling_handshake_uses_credential_committed_after_handoff(
    monkeypatch, replacement
):
    from puripuly_heart.core.storage.secrets import InMemorySecretStore
    from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
    from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend
    from tests.core.runtime.test_local_asr_provider_runtime import FakeGpuRuntimeFactory

    store = InMemorySecretStore()
    store.set("elevenlabs_scribe_api_key", "higher")
    store.set("deepgram_api_key", "first")
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    entered, release = asyncio.Event(), asyncio.Event()
    attempts = []

    async def higher(self, *, projection):
        entered.set()
        await release.wait()
        raise RuntimeError("401")

    async def lower(self, *, projection):
        attempts.append(await self.resolve_api_key())
        return _TerminalBatchSession()

    monkeypatch.setattr(ElevenLabsScribeSTTBackend, "open_session", higher)
    monkeypatch.setattr(DeepgramRealtimeSTTBackend, "open_session", lower)
    factory = SharedSTTProviderFactory(store, FakeClock(), 300, None)
    owner = LocalASRProviderRuntimeOwner(
        provider_factory=factory,
        gpu_runtime_factory=FakeGpuRuntimeFactory(),
        provisioning=FakeProvisioningPort(),
    )
    rolling = ProviderRuntimeBuildRequest(
        config=replace(
            _resolved_config("self", "rolling_free"),
            provider_options={"members": ("elevenlabs_scribe", "deepgram")},
        ),
        recognition_projection="scoped",
        provider_signature=("rolling_free",),
        runtime_signature=("rolling_free",),
    )
    direct = replace(
        rolling,
        config=_resolved_config("self", "deepgram"),
        provider_signature=("deepgram",),
        runtime_signature=("deepgram",),
    )
    await owner.start()
    pending = None
    try:
        assert (await owner.replace_provider(rolling, start=True)).status == "applied"
        original = owner.current_provider("self")
        start, end = _retention_owned_events(original.probe_settings, content_samples=1600)
        pending = asyncio.create_task(owner.handle_owned_vad_event("self", start))
        await asyncio.wait_for(entered.wait(), 1)
        assert (await owner.handoff_provider(direct, start=True)).status == "applied"
        current = owner.current_provider("self")
        assert current is not original
        if replacement:
            store.set("deepgram_api_key", replacement)
        else:
            store.delete("deepgram_api_key")
        factory.stt_credentials.rebind("deepgram_api_key", replacement)
        release.set()
        await asyncio.wait_for(pending, 1)
        await owner.handle_owned_vad_event("self", end)
        assert attempts == ([replacement] if replacement else [])

        store.set("deepgram_api_key", "restored")
        factory.stt_credentials.rebind("deepgram_api_key", "restored")
        start, end = _retention_owned_events(current.probe_settings, content_samples=1600)
        await owner.handle_owned_vad_event("self", start)
        await owner.handle_owned_vad_event("self", end)
        assert attempts == ([replacement, "restored"] if replacement else ["restored"])
    finally:
        release.set()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        await owner.close()


async def test_rolling_startup_cleanup_debt_reaches_runtime_close_and_rebind_gate(monkeypatch):
    from puripuly_heart.app.wiring.wiring_stt_factory import _prepared_rolling_definition
    from puripuly_heart.core.stt.rolling import RollingMemberCredential, RollingSTTBackend
    from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend

    failed_connections = []
    fail_cleanup = True

    class FailedConnection:
        closed = False

        async def recv(self):
            raise ValueError("PRIVATE_STARTUP_FAILURE")

        async def close(self):
            if fail_cleanup:
                raise PermissionError(13, "PRIVATE_STARTUP_CLEANUP")
            self.closed = True

    async def connect(url, *, additional_headers):
        connection = FailedConnection()
        failed_connections.append(connection)
        return connection

    class AvailableSession:
        closed = False

        async def close(self):
            self.closed = True

    class AvailableBackend:
        def __init__(self):
            self.close_calls = 0
            self.sessions = []

        async def open_session(self, **kwargs):
            session = AvailableSession()
            self.sessions.append(session)
            return session

        async def close(self):
            self.close_calls += 1
            for session in self.sessions:
                await session.close()

    available = AvailableBackend()
    credential = RollingMemberCredential("synthetic-old-key")
    failed = _prepared_rolling_definition(
        name=STTProviderName.ELEVENLABS_SCRIBE,
        credential=credential,
        build=lambda key: ElevenLabsScribeSTTBackend(api_key=key, websocket_factory=connect),
    )
    alternate = _prepared_rolling_definition(
        name=STTProviderName.DEEPGRAM,
        credential=RollingMemberCredential("synthetic-alternate-key"),
        build=lambda key: available,
    )
    rolling = RollingSTTBackend(providers=(failed, alternate), channel="self")
    monkeypatch.setattr(
        runtime_wiring, "create_stt_backend_from_resolved_config", lambda *args, **kwargs: rolling
    )
    factory = SharedSTTProviderFactory(
        secrets=InMemorySecretStore(),
        clock=FakeClock(),
        reset_deadline_s=300,
        gpu_model_path=Path("synthetic-unused.gguf"),
    )
    provider = await factory.create(
        ProviderRuntimeBuildRequest(
            config=_resolved_config("self", "rolling_free"),
            recognition_projection="scoped",
            provider_signature=("rolling_free",),
            runtime_signature=("self", "synthetic"),
        ),
        gpu_runtime=object(),
    )
    try:
        for _ in range(2):
            session = await rolling.open_session()
            assert session.provider_name is STTProviderName.DEEPGRAM
            await session.close()
        assert len(failed_connections) == 1
        assert len(failed.build_backend()._starting_sessions) == 1
        credential.update("synthetic-rotated-key")
        session = await rolling.open_session()
        assert session.provider_name is STTProviderName.DEEPGRAM
        await session.close()
        assert len(failed_connections) == 1
        credential.update("")
        with pytest.raises(Exception):
            await provider.close_backend_and_wait()
        assert not failed_connections[0].closed
        assert available.close_calls >= 1
        assert all(session.closed for session in available.sessions)
        fail_cleanup = False
        await provider.close_backend_and_wait()
        assert failed_connections[0].closed
    finally:
        fail_cleanup = False
        await provider.close_backend_and_wait()


@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("provider", list(STTProviderName))
def test_every_recognition_provider_waits_at_most_twelve_seconds_for_final(
    provider: STTProviderName, channel: str
) -> None:
    config = SimpleNamespace(
        provider=provider.value,
        channel=channel,
        drain_timeout_s=1.5,
        provider_options={},
    )

    watchdogs = runtime_wiring._recognition_watchdogs(config)

    assert watchdogs.final_timeout_s <= 12.0
