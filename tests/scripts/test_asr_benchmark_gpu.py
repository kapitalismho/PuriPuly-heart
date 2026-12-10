import asyncio
import json
import runpy
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from benchmarks.asr import adapters, resources
from puripuly_heart.core.asr_worker import ASRWorkerRequestError
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.local_asr.local_stt_assets import LOCAL_QWEN_GPU_MODEL_ID
from puripuly_heart.core.runtime.gpu_asr import GpuASRWorkDiscarded
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart
from tests.core.runtime.test_gpu_asr import FakeASRWorkerClient


@pytest.fixture
def bench(monkeypatch):
    directory = Path(adapters.__file__).parent
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setitem(sys.modules, "adapters", adapters)
    monkeypatch.setitem(sys.modules, "resources", resources)
    monkeypatch.setenv("PYTHONPATH", "")
    return directory


@pytest.mark.parametrize(
    "model, outcome",
    [(LOCAL_QWEN_GPU_MODEL_ID, "suppressed"), ("cohere-transcribe-2.0-q6-k", "final")],
)
async def test_shared_gpu_turn_results_preserve_channel_and_raw_text(
    tmp_path, monkeypatch, bench, model, outcome
):
    class Worker(FakeASRWorkerClient):
        async def activate(self, **kwargs):
            activation = await super().activate(**kwargs)
            return replace(
                activation,
                model_arch="qwen3_asr" if model == LOCAL_QWEN_GPU_MODEL_ID else "cohere_v2",
                backend="Vulkan",
            )

        async def transcribe(self, **kwargs):
            result = await super().transcribe(**kwargs)
            return replace(
                result,
                text="acia" if kwargs["channel"] == "self" else "peer words",
                detected_language=None,
            )

    class OneTurn:
        def __init__(self, *_, **kwargs):
            self.id = uuid4()

        def process_chunk(self, chunk):
            return [SpeechStart(self.id, chunk[:0], chunk)]

        def seal_active(self, **kwargs):
            return SpeechEnd(self.id)

    release = asyncio.Event()
    worker = Worker(transcribe_gate=release)

    async def start(*args, **kwargs):
        return worker

    monkeypatch.setattr(adapters.DefaultASRWorkerProcessFactory, "start", start)
    replay = runpy.run_path(str(bench / "replay.py"))["replay"]
    monkeypatch.setitem(replay.__globals__, "SileroVadOnnx", lambda _: None)
    monkeypatch.setitem(replay.__globals__, "VadGating", OneTurn)
    config = {
        "adapter": "gpu",
        "model_id": model,
        "files": [{"root": "model", "path": "fixture.gguf"}],
    }
    adapter = adapters.ModelAdapter(config, "ko", tmp_path, tmp_path, tmp_path / "worker")
    output = tmp_path / "segments.jsonl"
    try:
        await adapter.initialize()
        replay_task = asyncio.create_task(
            replay(
                adapter,
                {
                    "language": "ko",
                    "replay_window_id": "synthetic",
                    "duration_s": 0.032,
                    "turns": [
                        {"id": "t", "offset_s": 0, "duration_s": 0.032, "speech_end_s": 0.02}
                    ],
                },
                bytes(1024),
                tmp_path,
                "clean",
                output,
                channels=("self", "peer"),
            )
        )
        try:
            async with asyncio.timeout(2):
                await worker.started.wait()
                while not adapter.runtime.pending_count:
                    await asyncio.sleep(0)
                assert len(worker.transcribe_calls) == 1
        finally:
            release.set()
            summary = await asyncio.wait_for(replay_task, timeout=2)
    finally:
        await adapter.close()
    assert len(worker.activate_calls) == 1
    assert [(c, hint) for _, c, hint in worker.transcribe_calls] == [("self", "ko"), ("peer", "ko")]
    self_row, peer_row = (json.loads(line) for line in output.read_text().splitlines())
    assert (self_row["raw_text"], self_row["status"], self_row["text"]) == (
        "acia",
        outcome,
        "acia" if outcome == "final" else "",
    )
    assert (peer_row["raw_text"], peer_row["status"], peer_row["text"]) == (
        "peer words",
        "final",
        "peer words",
    )
    assert peer_row["configured_language"] == "ko" and peer_row["detected_language"] is None
    assert [t["nonempty_final_covers_end"] for t in summary["source_turns"]] == [
        outcome == "final",
        True,
    ]
    waits = {
        e["channel"]: e["gpu_queue_wait_seconds"]
        for e in summary["gpu_queue_events"]
        if e["kind"] == "decode_timing"
    }
    assert waits["peer"] > 0
    assert summary["sampled_peak_pending_including_active_lower_bound"] == 2
    assert summary["sealed_awaiting_terminal_at_ingress_end"] == 2
    assert summary["pending_after_drain"] == 0


async def test_capacity_drop_expiry_and_later_delivery_share_one_gpu_queue(
    tmp_path, monkeypatch, bench
):
    release = asyncio.Event()
    worker = FakeASRWorkerClient(transcribe_gate=release)
    clock = FakeClock()

    async def start(*args, **kwargs):
        return worker

    class BackToBackTurns:
        def __init__(self, *args, **kwargs):
            pass

        def process_chunk(self, chunk):
            utterance = uuid4()
            return [SpeechStart(utterance, chunk[:0], chunk), SpeechEnd(utterance)]

        def seal_active(self, **kwargs):
            return None

    monkeypatch.setattr(adapters.DefaultASRWorkerProcessFactory, "start", start)
    replay = runpy.run_path(str(bench / "replay.py"))["replay"]
    monkeypatch.setitem(replay.__globals__, "SileroVadOnnx", lambda _: None)
    monkeypatch.setitem(replay.__globals__, "VadGating", BackToBackTurns)
    config = {
        "adapter": "gpu",
        "model_id": "cohere",
        "files": [{"root": "model", "path": "fixture.gguf"}],
    }
    adapter = adapters.ModelAdapter(config, "en", tmp_path, tmp_path, tmp_path / "worker")
    adapter.runtime._clock = clock
    for backend in adapter.gpu_backends.values():
        backend.speech_end_clock = clock.now
    submit = adapter.runtime.submit_pcm16

    async def expire_pending_on_first_capacity_drop(*args, **kwargs):
        try:
            return await submit(*args, **kwargs)
        except GpuASRWorkDiscarded as error:
            if error.reason == "pending_capacity" and not release.is_set():
                clock.advance(13)
                release.set()
            raise

    monkeypatch.setattr(adapter.runtime, "submit_pcm16", expire_pending_on_first_capacity_drop)
    output = tmp_path / "segments.jsonl"
    pairs = 20
    duration = pairs * 512 / 16000
    try:
        await adapter.initialize()
        summary = await asyncio.wait_for(
            replay(
                adapter,
                {
                    "language": "en",
                    "replay_window_id": "synthetic",
                    "duration_s": duration,
                    "turns": [],
                },
                bytes(1024 * pairs),
                tmp_path,
                "clean",
                output,
                channels=("self", "peer"),
            ),
            timeout=4,
        )
    finally:
        release.set()
        await adapter.close()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2 * pairs and summary["admitted_source_end_s"] == duration
    assert summary["stop_reason"] is None and summary["pending_after_drain"] == 0
    assert any(r["failure_reason"] == "pending_capacity" and r["status"] == "dropped" for r in rows)
    assert summary["counts"]["expired"] > 0
    assert {r["channel"] for r in rows[-2:] if r["status"] == "final" and r["text"]} == {
        "self",
        "peer",
    }
    assert summary["counts"]["delivered"] + summary["counts"]["expired"] + summary["counts"][
        "dropped"
    ] == len(rows)


async def test_native_truncation_keeps_reference_and_is_not_success(tmp_path, monkeypatch, bench):
    failure = ASRWorkerRequestError(
        "decode_failure",
        {"native_reason": "output_truncated", "decode_seconds": 0.1},
        attempt_started=True,
    )
    worker = FakeASRWorkerClient(transcribe_error=failure)
    recovery = FakeASRWorkerClient()
    clients = iter((worker, recovery))

    async def start(*args, **kwargs):
        return next(clients)

    monkeypatch.setattr(adapters.DefaultASRWorkerProcessFactory, "start", start)
    measured = runpy.run_path(str(bench / "run.py"))["measured_decode"]
    model = {
        "adapter": "gpu",
        "model_id": "cohere",
        "files": [{"root": "model", "path": "fixture.gguf"}],
    }
    adapter = adapters.ModelAdapter(model, "ja", tmp_path, tmp_path, tmp_path / "worker")
    try:
        await adapter.initialize()
        row = await measured(
            adapter, bytes(1024), {"reference": "日本語"}, SimpleNamespace(sample=lambda: 0), 2
        )
    finally:
        await adapter.close()
    assert row["reference"] == "日本語" and row["status"] == "truncated"
    assert row["text"] == "" and row["raw_text"] is None
    assert row["native_error"]["native_reason"] == "output_truncated"
    assert row["detected_language"] is None


async def test_cpu_recovery_is_measured_but_only_stable_decode_is_warm(
    tmp_path, monkeypatch, bench
):
    from benchmarks.asr import score

    class CpuWorker(FakeASRWorkerClient):
        async def activate(self, *, model_path, device_id, **kwargs):
            return await super().activate(model_path=model_path, device_id=device_id)

        async def transcribe(self, **kwargs):
            return replace(await super().transcribe(**kwargs), text="yes")

    failure = ASRWorkerRequestError(
        "decode_failure", {"native_reason": "output_truncated"}, attempt_started=True
    )
    clients = iter((CpuWorker(transcribe_error=failure), CpuWorker()))

    async def start(*args, **kwargs):
        return next(clients)

    monkeypatch.setattr(adapters.DefaultASRWorkerProcessFactory, "start", start)
    measured = runpy.run_path(str(bench / "run.py"))["measured_decode"]
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"fixture")
    config = {
        "adapter": "gguf",
        "language_hint": "explicit",
        "files": [{"root": "model", "path": model.name}],
    }
    adapter = adapters.ModelAdapter(config, "en", tmp_path, tmp_path, tmp_path / "worker")
    rows = []
    try:
        await adapter.initialize()
        for i, reference in enumerate(("lost", "yes", "yes")):
            rows.append(
                await measured(
                    adapter,
                    bytes(1024),
                    {
                        "id": str(i),
                        "language": "en",
                        "variant": "clean",
                        "phase": "primary",
                        "reference": reference,
                        "duration_s": 0.032,
                    },
                    SimpleNamespace(sample=lambda: 0),
                    2,
                )
            )
    finally:
        await adapter.close()
    assert [r["status"] for r in rows] == ["truncated", "ok", "ok"]
    assert [r["residency"] for r in rows] == ["resident", "reloaded", "resident"]
    assert [
        (r["activation_generation_before"], r["activation_generation_after"]) for r in rows
    ] == [(1, 1), (1, 2), (2, 2)]
    assert rows[1]["reload_activation"]["model_load_seconds"] > 0
    score.classify_timings(rows, {})
    summary = score.aggregate(rows, partial(score.accuracy, language="en"))
    assert (summary["reference_units"], summary["edits"]) == (3, 1)
    assert summary["pcm_to_text_ms"]["n"] == 1
    assert summary["pcm_to_text_ms"]["p50"] == rows[2]["elapsed_ms"]
