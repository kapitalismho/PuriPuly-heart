from __future__ import annotations

from pathlib import Path

import pytest

from puripuly_heart.app.adapters.self_capture.self_capture_vad import SelfCaptureVadAdapter
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_capture_session_config_from_vnext,
)
from puripuly_heart.config.resolved import vad_exit_threshold
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.self_capture import SelfCaptureSessionConfig
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart, VadGating
from tests.helpers.vad import SequenceVadEngine, chunk_samples


def _config() -> SelfCaptureSessionConfig:
    return SelfCaptureSessionConfig(
        provider_id="soniox",
        provider_signature=("provider",),
        runtime_signature=("runtime",),
        capture_signature=("capture",),
        target_sample_rate_hz=24000,
        ring_buffer_ms=1800,
        vad_speech_threshold=0.67,
        vad_hangover_ms=875,
    )


def test_adapter_constructs_engine_and_exact_self_gating_policy() -> None:
    model_path = Path("self-vad.onnx")
    model_calls: list[bool] = []
    engine_calls: list[dict[str, object]] = []
    gating_calls: list[dict[str, object]] = []
    engine = object()
    vad = object()

    def model_path_resolver() -> Path:
        model_calls.append(True)
        return model_path

    def engine_factory(**kwargs: object) -> object:
        engine_calls.append(dict(kwargs))
        return engine

    def gating_factory(**kwargs: object) -> object:
        gating_calls.append(dict(kwargs))
        return vad

    adapter = SelfCaptureVadAdapter(
        model_path_resolver=model_path_resolver,
        engine_factory=engine_factory,
        gating_factory=gating_factory,
    )

    result = adapter(_config())

    assert result is vad
    assert model_calls == [True]
    assert engine_calls == [{"model_path": model_path}]
    assert gating_calls == [
        {
            "engine": engine,
            "sample_rate_hz": 24000,
            "ring_buffer_ms": 1800,
            "speech_threshold": 0.67,
            "continuation_threshold": vad_exit_threshold(0.67),
            "hangover_ms": 875,
        }
    ]


@pytest.mark.parametrize("resume", [False, True])
def test_self_capture_ends_after_416ms_of_contiguous_silence(resume: bool) -> None:
    probabilities = [0.9] + [0.0] * 12
    if resume:
        probabilities += [0.25] + [0.0] * 12
    probabilities.append(0.0)
    engine = SequenceVadEngine(probs=probabilities)
    adapter = SelfCaptureVadAdapter(
        model_path_resolver=lambda: Path("self-vad.onnx"),
        engine_factory=lambda **kwargs: engine,
        gating_factory=VadGating,
    )
    vad = adapter(build_self_capture_session_config_from_vnext(AppSettingsVNext()))
    chunk = chunk_samples(0.0, n=vad.chunk_samples)
    (start,) = vad.process_chunk(chunk)
    assert isinstance(start, SpeechStart)

    for _ in probabilities[1:-1]:
        events = vad.process_chunk(chunk)
        assert not any(isinstance(event, SpeechEnd) for event in events)
        assert vad.in_speech

    events = vad.process_chunk(chunk)
    (end,) = [event for event in events if isinstance(event, SpeechEnd)]
    assert end.utterance_id == start.utterance_id
    assert end.reason == "silence"
    assert end.trailing_silence_ms == 416
    assert not vad.in_speech
