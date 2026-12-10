import json
import runpy
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.asr import adapters, resources
from puripuly_heart.core.asr_worker import ASRWorkerRequestError
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_NANO_MODEL_ID,
    KANARIA_JAPANESE_MODEL_ID,
)


def load_runner(monkeypatch):
    benchmark = Path(adapters.__file__).parent
    monkeypatch.setitem(sys.modules, "resources", resources)
    monkeypatch.setitem(sys.modules, "adapters", adapters)
    monkeypatch.syspath_prepend(str(benchmark))
    monkeypatch.setenv("PYTHONPATH", "")
    return runpy.run_path(str(benchmark / "run.py"))


@pytest.mark.parametrize("mode", ["primary", "smoke", "replay"])
def test_runner_requires_audio_root_before_reading_inputs(tmp_path, monkeypatch, capsys, mode):
    main = load_runner(monkeypatch)["main"]
    output = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--mode",
            mode,
            "--model",
            "test",
            "--language",
            "ja",
            "--config",
            str(tmp_path / "unread.json"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "--data-root" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("model_id", "language"),
    [(COHERE_NANO_MODEL_ID, "ko"), (KANARIA_JAPANESE_MODEL_ID, "ja")],
)
def test_matched_frozen_app_model_retains_decoder_file_identities(
    tmp_path, monkeypatch, model_id, language
):
    model_config = load_runner(monkeypatch)["model_config"]
    frozen = model_config({"adapter": "app", "model_id": model_id})
    admitted = model_config(json.loads(json.dumps(frozen)))
    assert admitted == frozen
    app_root = tmp_path / "app"
    backend = adapters.ModelAdapter(
        admitted, language, app_root, tmp_path, tmp_path / "worker"
    ).backend
    files = admitted["files"]
    assert all(f["root"] == "app" for f in files)
    paths = [app_root / f["path"] for f in files]
    if model_id == KANARIA_JAPANESE_MODEL_ID:
        assert paths == [
            backend.model_dir / "onnx/encoder.q8.onnx",
            backend.model_dir / "onnx/decoder.onnx",
            backend.model_dir / "onnx/joiner.onnx",
            backend.model_dir / "tokens.txt",
        ]
    else:
        assert paths == [backend._resolve_model_path()]


@pytest.mark.parametrize("drift", ["path", "root", "hash", "missing tokens", "model ID"])
async def test_runner_rejects_catalog_drift_before_loading(tmp_path, monkeypatch, drift):
    runner = load_runner(monkeypatch)
    model_id = COHERE_NANO_MODEL_ID if drift == "path" else KANARIA_JAPANESE_MODEL_ID
    frozen = runner["model_config"]({"adapter": "app", "model_id": model_id})
    if drift == "path":
        stale = tmp_path / "old.gguf"
        stale.write_bytes(b"superseded model")
        frozen["files"][0].update(
            path=stale.name, bytes=stale.stat().st_size, sha256=resources.sha256(stale)
        )
    elif drift == "root":
        frozen["files"][-1]["root"] = "model"
    elif drift == "hash":
        frozen["files"][-1]["sha256"] = frozen["files"][0]["sha256"]
    elif drift == "missing tokens":
        frozen["files"].pop()
    else:
        frozen["model_id"] = COHERE_NANO_MODEL_ID
    args = SimpleNamespace(
        model="candidate",
        language="ko" if drift == "path" else "ja",
        app_model_root=tmp_path,
        model_root=tmp_path / "experiment",
        output=tmp_path / "results",
    )
    with pytest.raises(ValueError, match="Frozen app model differs from the current catalog"):
        await runner["execute"](args, {"models": {args.model: frozen}})
    assert not args.output.exists()


def test_explicit_nano_uses_its_frozen_model_root_file(tmp_path, monkeypatch):
    runner = load_runner(monkeypatch)
    registry = json.loads((runner["BENCHMARK"] / "models.json").read_bytes())
    frozen = registry["models"]["cohere-nano-q8-0"]
    admitted = runner["model_config"](frozen)
    assert admitted == frozen
    model_root = tmp_path / "experiment"
    backend = adapters.ModelAdapter(
        admitted, "ko", tmp_path / "app", model_root, tmp_path / "worker"
    ).backend
    assert backend._resolve_model_path() == model_root / frozen["files"][0]["path"]


@pytest.mark.parametrize("roots", [["app"], ["model", "model"], []])
async def test_explicit_gguf_rejects_files_not_consumed_by_adapter(tmp_path, monkeypatch, roots):
    runner = load_runner(monkeypatch)
    args = SimpleNamespace(
        language="ko", model="explicit", model_root=tmp_path / "model", app_model_root=tmp_path
    )
    frozen = {
        "adapter": "gguf",
        "languages": ["ko"],
        "files": [{"root": root, "path": f"{i}.gguf"} for i, root in enumerate(roots)],
    }
    with pytest.raises(ValueError, match="Explicit GGUF requires one file under --model-root"):
        await runner["execute"](args, {"models": {args.model: frozen}})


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
        execute = load_runner(monkeypatch)["execute"]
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
