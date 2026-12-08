import json
import runpy
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.asr import adapters, resources
from puripuly_heart.core.asr_worker import ASRWorkerRequestError


@pytest.mark.parametrize("persistent", [False, True], ids=["close-recovered", "close-failed"])
async def test_explicit_model_failure_remains_in_metadata_and_ends_sampling(
    tmp_path: Path, monkeypatch, persistent: bool
):
    primary = ASRWorkerRequestError("model_invalid")
    secondary = PermissionError(13, "worker close denied")

    class Worker:
        is_closed = False
        closes = 0

        async def activate(self, **kwargs):
            pending = json.loads((tmp_path / "en-bad-primary-meta.json").read_text())
            assert pending["rows"] == 1 and pending["completed_rows"] == 0
            assert pending["cleanup_status"] == "pending" and "utc_finished" not in pending
            raise primary

        async def close(self):
            self.closes += 1
            if persistent or self.closes == 1:
                raise secondary
            self.is_closed = True

    worker = Worker()

    async def start(self, **kwargs):
        return worker

    sampler = resources.ResourceSampler()
    try:
        monkeypatch.setattr(adapters.DefaultASRWorkerProcessFactory, "start", start)
        monkeypatch.setattr(resources, "ResourceSampler", lambda: sampler)
        monkeypatch.setattr(resources, "identity", lambda *_: {})
        monkeypatch.setitem(sys.modules, "resources", resources)
        monkeypatch.setitem(sys.modules, "adapters", adapters)
        benchmark = Path(adapters.__file__).parent
        monkeypatch.syspath_prepend(str(benchmark))
        monkeypatch.setenv("PYTHONPATH", "")
        execute = runpy.run_path(str(benchmark / "run.py"))["execute"]
        monkeypatch.setattr(sys, "prefix", str(tmp_path))
        model = tmp_path / "bad.gguf"
        model.write_bytes(b"invalid")
        configs = {
            "models": {
                "bad": {
                    "adapter": "gguf",
                    "languages": ["en"],
                    "files": [
                        {
                            "root": "model",
                            "path": model.name,
                            "bytes": 7,
                            "sha256": resources.sha256(model),
                        }
                    ],
                }
            }
        }
        config = tmp_path / "models.json"
        config.write_text(json.dumps(configs))
        utterance = tmp_path / "turn.wav"
        with wave.open(str(utterance), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(b"\0\0" * 512)
        reference = {
            "id": "failed-speech",
            "language": "en",
            "variant": "clean",
            "reference": "no",
            "path": utterance.name,
            "sha256": resources.sha256(utterance),
        }
        (tmp_path / "en.jsonl").write_text(json.dumps(reference))
        args = SimpleNamespace(
            model="bad",
            language="en",
            model_root=tmp_path,
            app_model_root=tmp_path,
            inputs=tmp_path,
            data_root=tmp_path,
            output=tmp_path,
            worker=tmp_path / "worker",
            mode="primary",
            config=config,
            limit=1,
            device="auto",
            timeout=2,
            replay_channels="self",
        )
        expected = secondary if persistent else primary
        with pytest.raises(type(expected)) as caught:
            await execute(args, configs)
        assert caught.value is expected
        assert primary.cleanup_diagnostics[0].cause_id == primary.failure_diagnostics.diagnostic_id
        meta = json.loads((tmp_path / "en-bad-primary-meta.json").read_text())
        assert meta["initialization_error"] == "ASRWorkerRequestError: model_invalid"
        assert ("cleanup" in meta) == worker.is_closed == (not persistent)
        assert meta["cleanup_status"] == ("failed" if persistent else "ok")
        assert meta["utc_finished"]
        failed = json.loads((tmp_path / "en-bad-primary.jsonl").read_text())
        assert (failed["status"], failed["reference"], failed["text"]) == (
            "initialization_failed",
            "no",
            "",
        )
        assert meta["rows"] == meta["completed_rows"] == 1
        assert not sampler.thread.is_alive()
    finally:
        if sampler.thread.is_alive():
            sampler.close()
