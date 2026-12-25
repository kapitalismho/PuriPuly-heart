from __future__ import annotations

import asyncio
import threading
import wave
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

import puripuly_heart.core.runtime.gpu_asr as gpu_asr_module
from puripuly_heart.app.ports.asr_worker import (
    ASRWorkerActivation,
    ASRWorkerDevice,
    ASRWorkerTranscription,
)
from puripuly_heart.core.audio.ownership import (
    AudioSegmentIdentity,
    AudioSegmentSettingsSnapshot,
    SegmentContinuation,
)
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
)
from puripuly_heart.core.runtime.gpu_asr import (
    GpuASRDecodeDropped,
    GpuASRPendingTurn,
    GpuASRRuntimeState,
    GpuASRWorkDiscarded,
    GpuASRWorkExpired,
    SharedGpuASRRuntime,
)
from puripuly_heart.core.stt.backend import (
    STTBackendTranscriptEvent,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTSessionProjection,
)
from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend
from tests.core.runtime.test_gpu_asr import (
    FakeASRWorkerClient,
    FakeASRWorkerFactory,
)

SCOPED_PROJECTION = STTSessionProjection(mode="scoped", provider_epoch_id="gpu-epoch")


pytestmark = pytest.mark.asyncio


class FakeSharedGpuRuntime:
    def __init__(self) -> None:
        self.active_channels: set[str] = set()
        self.owners: dict[str, set[object]] = {}
        self.activations: list[tuple[str, Path, str, str]] = []
        self.submissions: list[tuple[str, np.ndarray, float, str | None]] = []
        self.deactivations: list[str] = []
        self.deactivation_failures = 0
        self.detected_language: str | None = "en"
        self.model_arch: str | None = None
        self.text = "hello"
        self.submit_failures: list[BaseException] = []

    async def activate_channel(
        self,
        channel: str,
        *,
        owner: object,
        model_path: Path,
        model_id: str,
        device_id: str,
        operation_id: str | None = None,
        request_id: str | None = None,
    ) -> ASRWorkerActivation:
        self.active_channels.add(channel)
        self.owners.setdefault(channel, set()).add(owner)
        self.activations.append((channel, model_path, model_id, device_id))
        return ASRWorkerActivation(
            device=ASRWorkerDevice(
                device_id="vk:0",
                registry_index=0,
                name="GPU",
                description="GPU",
                device_type="discrete",
                memory_total_bytes=1,
                memory_free_bytes=1,
            ),
            model_load_seconds=0.1,
            model_arch=self.model_arch,
            warmup_seconds=0.2,
        )

    async def submit(
        self,
        channel: str,
        samples_f32: np.ndarray,
        *,
        speech_end_at: float,
        language_hint: str | None = None,
    ) -> ASRWorkerTranscription:
        self.submissions.append((channel, samples_f32.copy(), speech_end_at, language_hint))
        if self.submit_failures:
            raise self.submit_failures.pop(0)
        return ASRWorkerTranscription(
            text=self.text,
            detected_language=self.detected_language,
            audio_seconds=0.01,
            decode_seconds=0.02,
            rtf=2.0,
        )

    async def submit_pcm16(
        self,
        channel: str,
        pcm16le: bytes,
        *,
        speech_end_at: float,
        language_hint: str | None = None,
        turn: GpuASRPendingTurn,
    ) -> ASRWorkerTranscription:
        from puripuly_heart.core.audio.format import pcm16le_bytes_to_float32

        if turn.withdrawn:
            raise asyncio.CancelledError
        return await self.submit(
            channel,
            pcm16le_bytes_to_float32(pcm16le),
            speech_end_at=speech_end_at,
            language_hint=language_hint,
        )

    async def withdraw_pending_turn(self, turn: GpuASRPendingTurn) -> None:
        turn.withdrawn = True

    async def deactivate_channel(self, channel: str, *, owner: object) -> None:
        owners = self.owners.get(channel)
        if owners is None or owner not in owners:
            return
        if self.deactivation_failures > 0:
            self.deactivation_failures -= 1
            raise RuntimeError("GPU shutdown failed")
        owners.remove(owner)
        if owners:
            return
        self.owners.pop(channel)
        self.active_channels.discard(channel)
        self.deactivations.append(channel)


def _scoped_request(
    order: int,
    *,
    channel: str = "peer",
    provider_epoch_id: str = "gpu-epoch",
) -> STTProviderTurnRequest:
    identity = STTProviderTurnIdentity(
        segment=AudioSegmentIdentity(
            activation_generation=1,
            segment_order=order,
            segment_id=uuid4(),
            capture_epoch=1,
        ),
        provider_epoch_id=provider_epoch_id,
        provider_turn_id=f"gpu-turn-{order}",
    )
    return STTProviderTurnRequest(
        identity=identity,
        settings=AudioSegmentSettingsSnapshot(
            provider_id="local_qwen_gpu",
            provider_signature=("local_qwen_gpu",),
            runtime_signature=("local_qwen_gpu",),
            source_mode="desktop",
            source_language="auto",
            expected_languages=("en",),
            target_sample_rate_hz=16000,
            vad_speech_threshold=0.4,
            vad_hangover_ms=800,
            vad_pre_roll_ms=500,
        ),
        channel=channel,
    )


@pytest.mark.parametrize("detected, retained", [(None, ""), ("ja", ""), ("zh", "zh")])
async def test_scoped_manual_gpu_distinguishes_empty_metadata_and_hint_echo_from_actual_detection(
    tmp_path, detected, retained
):
    runtime = FakeSharedGpuRuntime()
    runtime.detected_language = detected
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
        source_mode="manual",
        language_hint="ja",
    )
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    try:
        turn = _scoped_request(1)
        await session.begin_turn(turn)
        await session.send_turn_audio(
            turn.identity,
            b"\x00\x40" * 160,
            payload_sequence=1,
            source_ranges=(),
            context_only=False,
        )
        await session.seal_turn(
            turn.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=800,
        )
        terminal = await asyncio.wait_for(anext(session.turn_events()), 1)
        assert terminal.text == "hello" and terminal.outcome == "final"
        assert terminal.reading_detected_language == retained
        assert terminal.final_language_runs == () and runtime.submissions[0][3] == "ja"
    finally:
        await session.close()
        await backend.close()


@pytest.mark.parametrize(
    ("arch", "model_id", "outcome"),
    [
        ("qwen3_asr", "experiment", "suppressed"),
        ("cohere_v2", LOCAL_QWEN_GPU_MODEL_ID, "final"),
        (None, LOCAL_QWEN_GPU_MODEL_ID, "suppressed"),
        (None, COHERE_GPU_MODEL_ID, "final"),
        ("cohere_v2", COHERE_GPU_MODEL_ID, "final"),
        (None, "experiment", "final"),
    ],
)
async def test_scoped_qwen_suppression_follows_loaded_architecture(
    arch: str | None, model_id: str, outcome: str, tmp_path: Path
) -> None:
    runtime = FakeSharedGpuRuntime()
    runtime.model_arch = arch
    runtime.preview_available = True
    runtime.text = "leşme"
    backend = LocalGpuSTTBackend(runtime, "peer", tmp_path / "model.gguf", model_id, "auto")
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    try:
        request = _scoped_request(1)
        await session.begin_turn(request)
        await session.send_turn_audio(
            request.identity,
            b"\x00\x40" * 160,
            payload_sequence=1,
            source_ranges=(),
            context_only=False,
        )
        events = session.turn_events()
        session.request_preview(request.identity, budget_ms=976)
        await asyncio.gather(*session._tasks)
        if outcome == "final":
            preview = await asyncio.wait_for(anext(events), timeout=1)
            assert isinstance(preview, STTProviderTurnUpdate) and preview.text == "leşme"
        runtime.text = "acia"
        await session.seal_turn(
            request.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=800,
        )
        terminal = await asyncio.wait_for(anext(events), timeout=1)
        assert isinstance(terminal, STTProviderTurnTerminal)
        assert terminal.outcome == outcome
        if outcome == "final":
            assert terminal.text == "acia"
    finally:
        await session.close()
        await backend.close()


async def test_gpu_scoped_terminal_preserves_identity_and_expiry_is_not_empty(
    tmp_path: Path,
) -> None:
    runtime = FakeSharedGpuRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
        source_mode="auto",
    )
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    first = _scoped_request(1)
    await session.begin_turn(first)
    await session.send_turn_audio(
        first.identity,
        b"\x00\x40" * 160,
        payload_sequence=1,
        source_ranges=(),
        context_only=False,
    )
    await session.seal_turn(
        first.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert isinstance(terminal, STTProviderTurnTerminal)
    assert terminal.identity == first.identity
    assert terminal.outcome == "final"
    assert terminal.final_language_runs[0].language == "en"

    runtime.submit_failures.append(GpuASRWorkExpired("expired"))
    second = _scoped_request(2)
    await session.begin_turn(second)
    await session.send_turn_audio(
        second.identity,
        b"\x00\x40" * 160,
        payload_sequence=1,
        source_ranges=(),
        context_only=False,
    )
    await session.seal_turn(
        second.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.identity == second.identity
    assert terminal.outcome == "expired"
    assert terminal.text_authority == "none"
    await session.close()
    await backend.close()


async def test_gpu_scoped_empty_error_and_close_terminal_matrix(tmp_path: Path) -> None:
    runtime = FakeSharedGpuRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
    )
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    empty = _scoped_request(1)
    await session.begin_turn(empty)
    await session.seal_turn(
        empty.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "empty"
    await session.close()

    session = await backend.open_session(projection=SCOPED_PROJECTION)
    runtime.submit_failures.append(RuntimeError("native decode error"))
    failed = _scoped_request(2)
    await session.begin_turn(failed)
    await session.send_turn_audio(
        failed.identity,
        b"\x00\x40" * 160,
        payload_sequence=1,
        source_ranges=(),
        context_only=False,
    )
    await session.seal_turn(
        failed.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "failed"
    assert terminal.epoch_disposition == "retire"
    await session.close()

    session = await backend.open_session(projection=SCOPED_PROJECTION)
    closed = _scoped_request(3)
    await session.begin_turn(closed)
    stream = session.turn_events()
    await session.close()
    terminal = await asyncio.wait_for(stream.__anext__(), timeout=1)
    assert terminal.outcome == "failed"
    assert terminal.failure_reason == "session_closed"
    await backend.close()


async def test_gpu_active_timeout_quarantines_resource_until_repeated_off_cleanup(
    tmp_path: Path,
) -> None:
    class BlockingRuntime(FakeSharedGpuRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def submit(
            self,
            channel: str,
            samples_f32: np.ndarray,
            *,
            speech_end_at: float,
            language_hint: str | None = None,
        ) -> ASRWorkerTranscription:
            self.submissions.append((channel, samples_f32.copy(), speech_end_at, language_hint))
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                await self.release.wait()
                raise
            return ASRWorkerTranscription(
                text="late",
                detected_language=None,
                audio_seconds=0.01,
                decode_seconds=0.02,
                rtf=2.0,
            )

    runtime = BlockingRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
        active_decode_timeout_s=0.01,
    )
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(1)
    await session.begin_turn(request)
    await session.send_turn_audio(
        request.identity,
        b"\x00\x40" * 160,
        payload_sequence=1,
        source_ranges=(),
        context_only=False,
    )
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=800,
    )
    with pytest.raises(RuntimeError, match="already sealed"):
        await session.seal_turn(
            request.identity,
            sealed_content_ranges=(),
            seal_reason="duplicate",
            observed_trailing_silence_ms=800,
        )
    await asyncio.wait_for(runtime.started.wait(), timeout=1)
    terminal = await asyncio.wait_for(session.turn_events().__anext__(), timeout=1)
    assert terminal.outcome == "failed"
    assert terminal.failure_reason == "local_decode_timeout"
    assert terminal.epoch_disposition == "retire"
    with pytest.raises(RuntimeError, match="awaiting decode cleanup"):
        await backend.open_session(projection=SCOPED_PROJECTION)
    assert len(runtime.submissions) == 1
    assert runtime.deactivations == []

    first_off = asyncio.create_task(session.abort_for_toggle_off())
    second_off = asyncio.create_task(session.abort_for_toggle_off())
    await asyncio.sleep(0)
    assert not first_off.done()
    assert len(runtime.submissions) == 1
    assert runtime.deactivations == []
    runtime.release.set()
    await asyncio.wait_for(first_off, timeout=1)
    await asyncio.wait_for(second_off, timeout=1)

    replacement = await backend.open_session()
    assert len(runtime.activations) == 1
    await replacement.close()
    await backend.close()
    assert runtime.deactivations == ["self"]


async def test_backend_is_lazy_and_deactivates_only_its_channel(tmp_path: Path) -> None:
    runtime = FakeSharedGpuRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
    )

    assert runtime.activations == []

    session = await backend.open_session()
    assert runtime.activations == [("self", tmp_path / "model.gguf", "gpu-model", "vk:0")]
    second_session = await backend.open_session()

    assert runtime.activations == [
        ("self", tmp_path / "model.gguf", "gpu-model", "vk:0"),
    ]

    await session.close()
    await second_session.close()
    assert runtime.deactivations == []
    await backend.close()
    assert runtime.deactivations == ["self"]


async def test_backend_close_can_retry_after_runtime_shutdown_failure(tmp_path: Path) -> None:
    runtime = FakeSharedGpuRuntime()
    runtime.deactivation_failures = 1
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
    )
    await backend.open_session()

    with pytest.raises(RuntimeError, match="GPU shutdown failed"):
        await backend.close()

    await backend.close()
    assert runtime.deactivations == ["self"]


@pytest.mark.parametrize(
    ("text", "confirmed_attempt", "outcome", "decoded"),
    [
        ("hello", 1, "final", [160]),
        ("hello", None, "final", [160, 320]),
        ("hello", 2, "final", [160, 320]),
        ("", 1, "empty", [160, 320]),
        ("leşme", 1, "suppressed", [160, 320]),
    ],
)
async def test_confirmed_self_preview_is_the_final_without_another_decode(
    text, confirmed_attempt, outcome, decoded, tmp_path
):
    runtime = FakeSharedGpuRuntime()
    runtime.model_arch = "qwen3_asr"
    runtime.preview_available = True
    runtime.text = text
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id=LOCAL_QWEN_GPU_MODEL_ID,
        device_id="vk:0",
        language_hint="ko",
    )
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    events = session.turn_events()
    turn = _scoped_request(1, channel="self")
    try:
        await session.begin_turn(turn)
        await session.send_turn_audio(
            turn.identity, bytes(320), payload_sequence=1, source_ranges=(), context_only=False
        )
        session.request_preview(turn.identity, budget_ms=224)
        await asyncio.gather(*session._tasks)
        if text == "hello":
            assert isinstance(await asyncio.wait_for(anext(events), 1), STTProviderTurnUpdate)
        await session.send_turn_audio(
            turn.identity, bytes(320), payload_sequence=2, source_ranges=(), context_only=False
        )
        if confirmed_attempt is not None:
            session.confirm_preview(turn.identity, attempt=confirmed_attempt)
        await session.seal_turn(
            turn.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=400,
        )
        final = await asyncio.wait_for(anext(events), 1)
        assert isinstance(final, STTProviderTurnTerminal)
        assert final.outcome == outcome
        assert final.text == (text if outcome == "final" else "")
        assert final.from_preview is (len(decoded) == 1)
        assert [samples.size for _, samples, _, _ in runtime.submissions] == decoded
    finally:
        await session.close()
        await backend.close()


@pytest.mark.parametrize("model_id", [COHERE_GPU_MODEL_ID, LOCAL_QWEN_GPU_MODEL_ID])
@pytest.mark.parametrize("channel", ["peer", "self"])
@pytest.mark.parametrize("busy", [False, True])
async def test_preview_yields_to_other_final_and_preserves_language_policy(
    tmp_path, model_id, channel, busy
):
    gate = asyncio.Event()
    decoded = []

    class InspectingWorker(FakeASRWorkerClient):
        async def transcribe(self, *, audio_path, **kwargs):
            with wave.open(str(audio_path), "rb") as wav:
                decoded.append(wav.readframes(wav.getnframes()))
            return await super().transcribe(audio_path=audio_path, **kwargs)

    client = InspectingWorker(transcribe_gate=gate)
    runtime = SharedGpuASRRuntime(process_factory=FakeASRWorkerFactory([client]))
    model = tmp_path / "model.gguf"
    backend = LocalGpuSTTBackend(
        runtime,
        channel,
        model,
        model_id,
        "auto",
        source_mode="auto" if channel == "peer" else "manual",
    )
    other_channel = "peer" if channel == "self" else "self"
    other = LocalGpuSTTBackend(runtime, other_channel, model, model_id, "auto")
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    try:
        if busy:
            await other.prepare()
            work = asyncio.create_task(
                runtime.submit_pcm16(
                    other_channel, bytes(320), speech_end_at=backend.speech_end_clock()
                )
            )
            await asyncio.wait_for(client.started.wait(), 1)
        turn = _scoped_request(1, channel=channel)
        await session.begin_turn(turn)
        await session.send_turn_audio(
            turn.identity, bytes(320), payload_sequence=1, source_ranges=(), context_only=False
        )
        session.request_preview(turn.identity, budget_ms=224)
        gate.set()
        events = session.turn_events()
        repeated = channel == "self" and not busy
        if busy:
            assert (await work).text == f"{other_channel}-1"
        else:
            preview = await asyncio.wait_for(anext(events), 1)
            assert isinstance(preview, STTProviderTurnUpdate)
            assert preview.text == f"{channel}-1" and preview.stability == "provisional"
            assert [run.language for run in preview.final_language_runs] == (
                ["en"] if channel == "peer" else []
            )
            if repeated:
                await session.send_turn_audio(
                    turn.identity,
                    b"\x00\x40" * 160,
                    payload_sequence=2,
                    source_ranges=(),
                    context_only=False,
                )
                session.request_preview(turn.identity, budget_ms=224, attempt=2)
                second = await asyncio.wait_for(anext(events), 1)
                assert isinstance(second, STTProviderTurnUpdate)
                assert (second.sequence, second.text) == (2, "self-2")
        await session.seal_turn(
            turn.identity,
            sealed_content_ranges=(),
            seal_reason="delivery_deadline",
            observed_trailing_silence_ms=0,
        )
        final = await asyncio.wait_for(anext(events), 1)
        assert isinstance(final, STTProviderTurnTerminal)
        assert final.text == ("self-3" if repeated else f"{channel}-2")
        if repeated:
            combined = bytes(320) + b"\x00\x40" * 160
            assert decoded == [bytes(320), combined, combined]
        else:
            assert decoded == [bytes(320), bytes(320)]
        assert [run.language for run in final.final_language_runs] == (
            ["en"] if channel == "peer" else []
        )
    finally:
        gate.set()
        await session.close()
        await other.close()
        await backend.close()
        await runtime.close()


async def test_preparation_and_session_open_share_one_resource(tmp_path: Path) -> None:
    client = FakeASRWorkerClient(activation_gate=asyncio.Event())
    factory = FakeASRWorkerFactory([client])
    runtime = SharedGpuASRRuntime(process_factory=factory)
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vulkan:0",
    )
    preparing = asyncio.create_task(backend.prepare())
    await asyncio.wait_for(client.activation_started.wait(), timeout=1)
    opening = asyncio.create_task(backend.open_session(projection=SCOPED_PROJECTION))
    preparing_again = asyncio.create_task(backend.prepare())
    client.activation_gate.set()
    try:
        await asyncio.wait_for(preparing, timeout=1)
        session = await asyncio.wait_for(opening, timeout=1)
        await asyncio.wait_for(preparing_again, timeout=1)
        assert factory.modes == ["persistent"]
        assert len(client.activate_calls) == 1
        assert runtime.active_channels == frozenset({"self"})
        assert runtime.state == GpuASRRuntimeState.READY
        assert client.transcribe_calls == []
        await session.close()
        assert not client.is_closed
        await backend.close()
        await backend.close()
        assert client.close_calls == 1
        assert runtime.active_channels == frozenset()
        with pytest.raises(RuntimeError, match="backend is closed"):
            await backend.prepare()
        with pytest.raises(RuntimeError, match="backend is closed"):
            await backend.open_session()
    finally:
        await backend.close()
        await runtime.close()


async def test_closing_preparation_releases_only_self_during_shared_activation(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient(activation_gate=asyncio.Event())
    factory = FakeASRWorkerFactory([client])
    runtime = SharedGpuASRRuntime(process_factory=factory)
    backends = {
        channel: LocalGpuSTTBackend(
            runtime=runtime,
            channel=channel,
            model_path=tmp_path / "model.gguf",
            model_id="gpu-model",
            device_id="vulkan:0",
        )
        for channel in ("self", "peer")
    }
    peer_preparing = asyncio.create_task(backends["peer"].prepare())
    await asyncio.wait_for(client.activation_started.wait(), timeout=1)
    self_preparing = asyncio.create_task(backends["self"].prepare())
    try:
        async with asyncio.timeout(1):
            while "self" not in runtime.active_channels:
                await asyncio.sleep(0)
        await asyncio.wait_for(backends["self"].close(), timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(self_preparing, timeout=1)
        assert runtime.active_channels == frozenset({"peer"})
        assert client.close_calls == 0
        assert not peer_preparing.done()
        client.activation_gate.set()
        await asyncio.wait_for(peer_preparing, timeout=1)
        assert runtime.state == GpuASRRuntimeState.READY
        assert factory.modes == ["persistent"]
        assert len(client.activate_calls) == 1
        assert client.transcribe_calls == []
        await backends["peer"].close()
        assert client.close_calls == 1
    finally:
        client.activation_gate.set()
        await asyncio.gather(self_preparing, peer_preparing, return_exceptions=True)
        for backend in backends.values():
            await backend.close()
        await runtime.close()


async def test_close_aborts_preparation_and_session_open_without_model_readiness(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient(activation_gate=asyncio.Event())
    runtime = SharedGpuASRRuntime(process_factory=FakeASRWorkerFactory([client]))
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vulkan:0",
    )
    preparing = asyncio.create_task(backend.prepare())
    await asyncio.wait_for(client.activation_started.wait(), timeout=1)
    opening = asyncio.create_task(backend.open_session(projection=SCOPED_PROJECTION))
    await asyncio.sleep(0)
    try:
        await asyncio.wait_for(backend.close(), timeout=1)
        for pending in (preparing, opening):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pending, timeout=1)
        assert not client.activation_gate.is_set()
        assert runtime.active_channels == frozenset()
        assert client.close_calls == 1
        assert client.is_closed
        assert runtime.worker_pid is None
        assert runtime.state == GpuASRRuntimeState.STOPPED
        with pytest.raises(RuntimeError, match="backend is closed"):
            await backend.prepare()
    finally:
        client.activation_gate.set()
        await asyncio.gather(preparing, opening, return_exceptions=True)
        await backend.close()
        await runtime.close()


async def test_session_submits_float_audio_at_speech_end_without_blocking() -> None:
    runtime = FakeSharedGpuRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
        speech_end_clock=lambda: 12.5,
    )
    session = await backend.open_session()

    await session.send_audio_f32(np.array([0.25, -0.25], dtype=np.float32))
    await session.on_speech_end()
    event = await asyncio.wait_for(anext(session.events()), timeout=0.5)

    assert event.text == "hello"
    assert event.is_final is True
    assert event.final_language_runs == ()
    assert len(runtime.submissions) == 1
    channel, samples, speech_end_at, language_hint = runtime.submissions[0]
    assert channel == "peer"
    assert np.array_equal(samples, np.array([0.25, -0.25], dtype=np.float32))
    assert speech_end_at == 12.5
    assert language_hint is None

    await session.close()
    await backend.close()


async def test_gpu_qwen_preserves_full_audio_on_speech_end() -> None:
    runtime = FakeSharedGpuRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=Path("model.gguf"),
        model_id="qwen3-asr-1.7b",
        device_id="auto",
    )
    session = await backend.open_session()
    samples = np.arange(16_000, dtype=np.float32)

    await session.send_audio_f32(samples)
    await session.on_speech_end(trailing_silence_ms=400)
    event = await asyncio.wait_for(anext(session.events()), timeout=0.5)

    assert event == STTBackendTranscriptEvent(text="hello", is_final=True)
    assert len(runtime.submissions) == 1
    assert np.array_equal(runtime.submissions[0][1], samples)
    await session.close()
    await backend.close()


async def test_decode_drop_emits_empty_final_and_keeps_session_for_new_utterance() -> None:
    runtime = FakeSharedGpuRuntime()
    runtime.submit_failures.append(GpuASRDecodeDropped("decode_failure"))
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
    )
    session = await backend.open_session()
    events = session.events()

    await session.send_audio_f32(np.zeros(120_000, dtype=np.float32))
    await session.on_speech_end()
    dropped = await asyncio.wait_for(anext(events), timeout=0.5)
    await session.send_audio_f32(np.ones(1600, dtype=np.float32))
    await session.on_speech_end()
    recovered = await asyncio.wait_for(anext(events), timeout=0.5)

    assert dropped.text == ""
    assert dropped.is_final is True
    assert recovered.text == "hello"
    assert recovered.is_final is True
    assert len(runtime.submissions) == 2
    assert runtime.submissions[0][1].size == 120_000
    assert runtime.submissions[1][1].size == 1600
    await session.close()
    await backend.close()


async def test_work_expiry_emits_empty_final_and_keeps_session_for_new_utterance() -> None:
    runtime = FakeSharedGpuRuntime()
    runtime.submit_failures.append(GpuASRWorkExpired("speech_end_ttl"))
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
    )
    session = await backend.open_session()
    events = session.events()

    await session.send_audio_f32(np.zeros(120_000, dtype=np.float32))
    await session.on_speech_end()
    expired = await asyncio.wait_for(anext(events), timeout=0.5)
    await session.send_audio_f32(np.ones(1600, dtype=np.float32))
    await session.on_speech_end()
    recovered = await asyncio.wait_for(anext(events), timeout=0.5)

    assert expired.text == ""
    assert expired.is_final is True
    assert recovered.text == "hello"
    assert recovered.is_final is True
    assert len(runtime.submissions) == 2
    await session.close()
    await backend.close()


async def test_work_discard_still_fails_the_session() -> None:
    runtime = FakeSharedGpuRuntime()
    runtime.submit_failures.append(GpuASRWorkDiscarded("channel_disabled"))
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
    )
    session = await backend.open_session()
    events = session.events()

    await session.send_audio_f32(np.ones(1600, dtype=np.float32))
    await session.on_speech_end()
    dropped = await asyncio.wait_for(anext(events), timeout=0.5)

    assert dropped.text == ""
    assert dropped.is_final is True
    with pytest.raises(GpuASRWorkDiscarded, match="channel_disabled"):
        await asyncio.wait_for(anext(events), timeout=0.5)

    await session.close()
    await backend.close()


async def test_peer_auto_emits_one_detected_language_run_for_whole_utterance() -> None:
    runtime = FakeSharedGpuRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
        source_mode="auto",
        language_hint=None,
    )
    session = await backend.open_session()

    await session.send_audio_f32(np.array([0.25], dtype=np.float32))
    await session.on_speech_end()
    event = await asyncio.wait_for(anext(session.events()), timeout=0.5)

    assert [(run.text, run.language) for run in event.final_language_runs] == [("hello", "en")]
    assert runtime.submissions[0][3] is None
    await session.close()
    await backend.close()


async def test_peer_manual_passes_hint_without_exposing_detected_language_run() -> None:
    runtime = FakeSharedGpuRuntime()
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
        source_mode="manual",
        language_hint="ja",
    )
    session = await backend.open_session()

    await session.send_audio_f32(np.array([0.25], dtype=np.float32))
    await session.on_speech_end()
    event = await asyncio.wait_for(anext(session.events()), timeout=0.5)

    assert event.final_language_runs == ()
    assert runtime.submissions[0][3] == "ja"
    await session.close()
    await backend.close()


async def test_peer_auto_missing_detected_language_omits_run_for_manual_fallback() -> None:
    runtime = FakeSharedGpuRuntime()
    runtime.detected_language = None
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
        source_mode="auto",
    )
    session = await backend.open_session()

    await session.send_audio_f32(np.array([0.25], dtype=np.float32))
    await session.on_speech_end()
    event = await asyncio.wait_for(anext(session.events()), timeout=0.5)

    assert event.text == "hello"
    assert event.final_language_runs == ()
    await session.close()
    await backend.close()


async def test_two_scoped_gpu_adapters_share_lease_and_cancel_only_one_client(
    tmp_path: Path,
) -> None:
    class GatedSharedGpuRuntime(FakeSharedGpuRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.gates = {"self": asyncio.Event(), "peer": asyncio.Event()}

        async def submit(
            self,
            channel: str,
            samples_f32: np.ndarray,
            *,
            speech_end_at: float,
            language_hint: str | None = None,
        ) -> ASRWorkerTranscription:
            self.submissions.append((channel, samples_f32.copy(), speech_end_at, language_hint))
            await self.gates[channel].wait()
            return ASRWorkerTranscription(
                text=f"{channel}-text",
                detected_language="en",
                audio_seconds=0.01,
                decode_seconds=0.02,
                rtf=2.0,
            )

    runtime = GatedSharedGpuRuntime()
    self_backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
        source_mode="manual",
    )
    peer_backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vk:0",
        source_mode="manual",
    )
    self_session = await self_backend.open_session(
        projection=STTSessionProjection("scoped", "self-epoch")
    )
    peer_session = await peer_backend.open_session(
        projection=STTSessionProjection("scoped", "peer-epoch")
    )
    self_request = _scoped_request(
        1,
        channel="self",
        provider_epoch_id="self-epoch",
    )
    peer_request = _scoped_request(
        1,
        channel="peer",
        provider_epoch_id="peer-epoch",
    )
    for session, request in (
        (self_session, self_request),
        (peer_session, peer_request),
    ):
        await session.begin_turn(request)
        await session.send_turn_audio(
            request.identity,
            b"\x00\x40" * 160,
            payload_sequence=1,
            source_ranges=(),
            context_only=False,
        )
        await session.seal_turn(
            request.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=800,
        )

    for _ in range(100):
        if len(runtime.submissions) == 2:
            break
        await asyncio.sleep(0)
    assert {item[0] for item in runtime.submissions} == {"self", "peer"}
    assert runtime.active_channels == {"self", "peer"}

    await self_session.abort_turn(self_request.identity, reason="self_off")
    self_terminal = await asyncio.wait_for(anext(self_session.turn_events()), timeout=0.5)
    assert (self_terminal.outcome, self_terminal.failure_reason) == (
        "cancelled",
        "self_off",
    )
    runtime.gates["self"].set()
    await self_session.close()
    await self_backend.close()
    assert runtime.active_channels == {"peer"}

    runtime.gates["peer"].set()
    peer_terminal = await asyncio.wait_for(anext(peer_session.turn_events()), timeout=0.5)
    assert (peer_terminal.outcome, peer_terminal.text) == ("final", "peer-text")
    assert [
        (item.identity.provider_epoch_id, item.identity.segment.segment_id)
        for item in (self_terminal, peer_terminal)
    ] == [
        ("self-epoch", self_request.identity.segment.segment_id),
        ("peer-epoch", peer_request.identity.segment.segment_id),
    ]
    await peer_session.close()
    await peer_backend.close()
    assert runtime.active_channels == set()


async def test_scoped_gpu_pending_capacity_reason_is_preserved() -> None:
    runtime = FakeSharedGpuRuntime()
    runtime.submit_failures.append(GpuASRWorkDiscarded("pending_capacity"))
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="peer",
        model_path=Path("model.gguf"),
        model_id="gpu-model",
        device_id="auto",
    )
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(1)
    await session.begin_turn(request)
    await session.send_turn_audio(
        request.identity,
        b"\x00\x40" * 160,
        payload_sequence=1,
        source_ranges=(),
        context_only=False,
    )
    await session.seal_turn(
        request.identity,
        sealed_content_ranges=(),
        seal_reason="silence",
        observed_trailing_silence_ms=0,
    )

    terminal = await asyncio.wait_for(anext(session.turn_events()), timeout=0.5)

    assert terminal.outcome == "failed"
    assert terminal.failure_reason == "pending_capacity"
    await session.close()
    await backend.close()


async def test_failed_same_channel_preparation_cannot_release_live_owner(
    tmp_path: Path,
) -> None:
    client = FakeASRWorkerClient()
    factory = FakeASRWorkerFactory([client])
    runtime = SharedGpuASRRuntime(process_factory=factory)
    current = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id="gpu-model",
        device_id="vulkan:0",
    )
    candidate = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "other-model.gguf",
        model_id="other-model",
        device_id="vulkan:0",
    )
    try:
        await current.prepare()
        with pytest.raises(RuntimeError, match="share one model and device"):
            await candidate.prepare()
        await candidate.close()
        assert runtime.active_channels == frozenset({"self"})
        assert runtime.state == GpuASRRuntimeState.READY
        assert client.close_calls == 0
        session = await current.open_session(projection=SCOPED_PROJECTION)
        await session.close()
        assert factory.modes == ["persistent"]
        assert len(client.activate_calls) == 1
        await current.close()
        assert client.close_calls == 1
    finally:
        await candidate.close()
        await current.close()
        await runtime.close()


@pytest.mark.parametrize("abort_at", ["seal", "submit", "queue"])
async def test_aborting_one_sealed_peer_turn_preserves_eligible_finals(
    tmp_path: Path, abort_at: str
) -> None:
    gate = asyncio.Event()
    decoded = []

    class InspectingWorker(FakeASRWorkerClient):
        async def transcribe(self, *, channel, audio_path, **kwargs):
            with wave.open(str(audio_path), "rb") as wav:
                decoded.append((channel, int.from_bytes(wav.readframes(1), "little")))
            return await super().transcribe(channel=channel, audio_path=audio_path, **kwargs)

    client = InspectingWorker(transcribe_gate=gate)
    runtime = SharedGpuASRRuntime(
        process_factory=FakeASRWorkerFactory([client]), pending_limit_per_channel=1
    )
    model = tmp_path / "model.gguf"
    self_backend = LocalGpuSTTBackend(runtime, "self", model, "gpu-model", "vk:0")
    peer_backend = LocalGpuSTTBackend(runtime, "peer", model, "gpu-model", "vk:0")
    self_session = await self_backend.open_session(projection=SCOPED_PROJECTION)
    peer_session = await peer_backend.open_session(projection=SCOPED_PROJECTION)

    async def begin(session, request, sample):
        await session.begin_turn(request)
        await session.send_turn_audio(
            request.identity,
            sample.to_bytes(2, "little"),
            payload_sequence=1,
            source_ranges=(),
            context_only=False,
        )

    async def seal(session, request):
        await session.seal_turn(
            request.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=0,
        )

    async def wait_for_pending(count):
        async with asyncio.timeout(2):
            while runtime.pending_count != count:
                await asyncio.sleep(0)

    active = _scoped_request(1, channel="self")
    next_self = _scoped_request(2, channel="self")
    old = _scoped_request(1)
    good = _scoped_request(2)
    try:
        await begin(self_session, active, 101)
        await seal(self_session, active)
        await asyncio.wait_for(client.started.wait(), timeout=2)
        await begin(self_session, next_self, 404)
        await seal(self_session, next_self)
        await wait_for_pending(1)
        await begin(peer_session, old, 202)
        await seal(peer_session, old)
        if abort_at == "submit":
            await asyncio.sleep(0)
            assert runtime.pending_count == 1
        elif abort_at == "queue":
            await wait_for_pending(2)
        await begin(peer_session, good, 303)
        async with asyncio.timeout(2):
            await peer_session.abort_turn(old.identity, reason="toggle_off")
        assert runtime.pending_count == 1
        cancel = await asyncio.wait_for(anext(peer_session.turn_events()), timeout=2)
        assert (cancel.identity, cancel.outcome, cancel.failure_reason) == (
            old.identity,
            "cancelled",
            "toggle_off",
        )

        await seal(peer_session, good)
        await wait_for_pending(2)
        gate.set()
        await asyncio.wait_for(peer_session.stop(), timeout=2)
        final = await asyncio.wait_for(anext(peer_session.turn_events()), timeout=2)
        assert (final.identity, final.outcome, final.text) == (good.identity, "final", "peer-3")
        final = await asyncio.wait_for(anext(self_session.turn_events()), timeout=2)
        assert (final.identity, final.outcome, final.text) == (active.identity, "final", "self-1")
        final = await asyncio.wait_for(anext(self_session.turn_events()), timeout=2)
        assert (final.identity, final.outcome, final.text) == (
            next_self.identity,
            "final",
            "self-2",
        )
        assert decoded == [("self", 101), ("self", 404), ("peer", 303)]
        assert client.cancel_calls == []
        assert client.close_calls == 0
    finally:
        gate.set()
        await peer_session.close()
        await self_session.close()
        await peer_backend.close()
        await self_backend.close()
        await runtime.close()


@pytest.mark.parametrize("worker_started", [False, True])
async def test_scoped_abort_drains_staging_or_already_started_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_started: bool
) -> None:
    staged = threading.Event()
    release = threading.Event()
    worker_gate = asyncio.Event()
    write = gpu_asr_module._write_pcm16_wav
    paths = []

    def stage(path, samples):
        write(path, samples)
        paths.append(path)
        staged.set()
        if not worker_started:
            assert release.wait(3)

    monkeypatch.setattr(gpu_asr_module, "_write_pcm16_wav", stage)
    client = FakeASRWorkerClient(transcribe_gate=worker_gate)
    runtime = SharedGpuASRRuntime(process_factory=FakeASRWorkerFactory([client]))
    backend = LocalGpuSTTBackend(runtime, "peer", tmp_path / "model.gguf", "gpu-model", "vk:0")
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    request = _scoped_request(1)
    try:
        await session.begin_turn(request)
        await session.send_turn_audio(
            request.identity, b"\x01\x00", payload_sequence=1, source_ranges=(), context_only=False
        )
        await session.seal_turn(
            request.identity,
            sealed_content_ranges=(),
            seal_reason="silence",
            observed_trailing_silence_ms=0,
        )
        if worker_started:
            await asyncio.wait_for(client.started.wait(), timeout=2)
        else:
            assert await asyncio.to_thread(staged.wait, 2)
        async with asyncio.timeout(2):
            await session.abort_turn(request.identity, reason="toggle_off")
        terminal = await asyncio.wait_for(anext(session.turn_events()), timeout=2)
        assert (terminal.identity, terminal.outcome) == (request.identity, "cancelled")
        stopping = asyncio.create_task(session.stop())
        done, _ = await asyncio.wait({stopping}, timeout=0.05)
        assert not done
        release.set()
        worker_gate.set()
        await asyncio.wait_for(stopping, timeout=2)
        assert [channel for _, channel, _ in client.transcribe_calls] == (
            ["peer"] if worker_started else []
        )
        assert client.cancel_calls == []
        assert [event async for event in session.turn_events()] == []
    finally:
        release.set()
        worker_gate.set()
        await session.close()
        await backend.close()
        await runtime.close()
    assert not paths[0].exists()


@pytest.mark.parametrize(
    ("case", "language", "source_mode", "texts", "lengths", "text", "joined"),
    [
        ("joined", "ko", "manual", ["one", "one two"], [160, 480], "one two", True),
        ("empty", "ko", "manual", ["one", "", "two"], [160, 480, 320], "two", False),
        ("hallucination", "ko", "manual", ["one", "acia", "two"], [160, 480, 320], "two", False),
        ("stale", "ko", "manual", ["one", "one two", "two"], [160, 480, 320], "two", False),
        ("japanese", "ja", "manual", ["one", "two"], [160, 320], "two", False),
        ("auto", None, "auto", ["one", "two"], [160, 320], "two", False),
    ],
)
async def test_self_gpu_continuation_decodes_retained_audio_together(
    case, language, source_mode, texts, lengths, text, joined, tmp_path, monkeypatch
):
    runtime = FakeSharedGpuRuntime()
    runtime.model_arch = "qwen3_asr"
    pending = iter(texts)
    submit = runtime.submit

    async def submit_next(*args, **kwargs):
        runtime.text = next(pending)
        return await submit(*args, **kwargs)

    monkeypatch.setattr(runtime, "submit", submit_next)
    backend = LocalGpuSTTBackend(
        runtime=runtime,
        channel="self",
        model_path=tmp_path / "model.gguf",
        model_id=LOCAL_QWEN_GPU_MODEL_ID,
        device_id="vk:0",
        source_mode=source_mode,
        language_hint=language,
    )
    session = await backend.open_session(projection=SCOPED_PROJECTION)
    events = session.turn_events()
    turns = [_scoped_request(order, channel="self") for order in (1, 2)]
    try:
        for index, turn in enumerate(turns):
            await session.begin_turn(turn)
            await session.send_turn_audio(
                turn.identity,
                b"\x00\x40" * 160 * (index + 1),
                payload_sequence=1,
                source_ranges=(),
                context_only=False,
            )
            session.continue_from(
                turn.identity,
                SegmentContinuation(
                    tuple(earlier.identity.segment.segment_id for earlier in turns[:index]),
                    lambda: case != "stale",
                ),
            )
            await session.seal_turn(
                turn.identity,
                sealed_content_ranges=(),
                seal_reason="silence",
                observed_trailing_silence_ms=400,
            )
            terminal = await asyncio.wait_for(anext(events), 1)
        assert terminal.identity == turns[1].identity and terminal.outcome == "final"
        assert terminal.text == text
        assert terminal.continued_segment_ids == (
            (turns[0].identity.segment.segment_id,) if joined else ()
        )
        assert [samples.size for _, samples, _, _ in runtime.submissions] == lengths
    finally:
        await session.close()
        await backend.close()
