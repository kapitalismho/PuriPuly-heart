import asyncio
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from benchmarks.asr import adapters, resources
from puripuly_heart.core.asr_worker import ASRWorkerRequestError
from puripuly_heart.core.local_asr.local_stt_assets import LOCAL_QWEN_GPU_MODEL_ID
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
