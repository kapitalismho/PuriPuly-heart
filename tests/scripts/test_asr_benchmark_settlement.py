import json
import runpy
import sys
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
        (tmp_path / "en.jsonl").write_text("")
        args = SimpleNamespace(
            model="bad",
            language="en",
            model_root=tmp_path,
            app_model_root=tmp_path,
            inputs=tmp_path,
            data_root=tmp_path,
            output=tmp_path,
            worker=tmp_path / "worker",
            mode="smoke",
            config=config,
            limit=1,
        )
        expected = secondary if persistent else primary
        with pytest.raises(type(expected)) as caught:
            await execute(args, configs)
        assert caught.value is expected
        assert primary.cleanup_diagnostics[0].cause_id == primary.failure_diagnostics.diagnostic_id
        meta = json.loads((tmp_path / "en-bad-smoke-meta.json").read_text())
        assert meta["initialization_error"] == "ASRWorkerRequestError: model_invalid"
        assert ("cleanup" in meta) == worker.is_closed == (not persistent)
        assert not (tmp_path / "en-bad-smoke.jsonl").exists()
        assert not sampler.thread.is_alive()
    finally:
        if sampler.thread.is_alive():
            sampler.close()
