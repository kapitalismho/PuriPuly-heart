import copy
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.asr import adapters, runtime_contract, score

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "benchmarks/asr"
if str(BENCHMARK) not in sys.path:
    sys.path.insert(0, str(BENCHMARK))
import run as benchmark_run

MODELS = json.loads((BENCHMARK / "models.json").read_text(encoding="utf-8"))["models"]
PRIMARY = {
    "ja-parakeet-ja-sherpa204": "parakeet-ja-sherpa204",
    "ja-kanaria-ja": "kanaria-ja",
    "ja-haas-ja-v1.5-int8": "haas-ja-v1.5-int8",
}


def test_primary_registry_pins_three_workers_and_keeps_existing_cells():
    assert {alias for alias in MODELS} >= {
        "cohere-nano-q8-0",
        "cohere-q6-k",
        "cohere-q8-0",
        "fourier-2b",
        "fun-asr-mlt",
        "gigaam",
        "granite",
        "qwen-q6-k",
    }
    assert not (BENCHMARK / "kanaria").exists()
    for alias in PRIMARY.values():
        config = MODELS[alias]
        assert config["adapter"] == "worker"
        assert config["study_role"] == "primary"
        assert config["languages"] == ["ja"]
        assert config["files"]
        assert config["worker"]["kind"] in ("python", "native")
        assert config["worker"]["threads"] == 2
        assert config["provenance"]["expected_activation"]
    parakeet = MODELS["parakeet-ja-sherpa204"]
    assert parakeet["worker"] == {
        "kind": "python",
        "environment": "sherpa204",
        "script": "worker.py",
        "model_dir": "parakeet-tdt-ctc-0.6b-ja-int8-sherpa",
        "threads": 2,
        "profile": "nemo-ctc",
        "feature_dim": 80,
        "hints": "unsupported",
        "args": ["--profile", "nemo-ctc", "--feature-dim", "80"],
    }
    assert parakeet["provenance"]["runtime"]["ort_api_version"] == "1.28.2"
    assert parakeet["provenance"]["runtime"]["ort_dll_sha256"] == (
        "7f66f939a881baf4f46a2216496798edf4a1429878b646d12674aa62f27d8a25"
    )
    kanaria = MODELS["kanaria-ja"]
    assert kanaria["model_id"] == "kanaria-v1.0-ja-q8"
    assert kanaria["worker"]["executable"] == (
        "build/transducer_asr_worker/TransducerASRWorker.exe"
    )
    assert kanaria["worker"]["beam_size"] == 4
    assert kanaria["worker"]["hints"] == "supported"
    haas = MODELS["haas-ja-v1.5-int8"]
    assert len(haas["files"]) == 13
    assert (
        next(f for f in haas["files"] if f["path"].endswith("encoder_weights.bin"))["sha256"]
        == "5bdc29727071800d5164282b04024703d8bda5e4eeae5b8d5db9a57f3fc9072d"
    )
    assert haas["worker"]["environment"] == "haas_v15"
    assert haas["worker"]["kind"] == "python"
    assert haas["worker"]["args"] == ["--mode", "verbatim"]
    assert haas["worker"]["env"] == {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "BLIS_NUM_THREADS": "2",
    }
    assert haas["provenance"]["runner"]["source_commit"] == (
        "b4c7a4febb51c91ca8ec9d11e1851ae61022866c"
    )
    assert haas["provenance"]["runtime"]["ort_api_version"] == "1.24.4"


def test_worker_commands_use_declared_paths_and_optional_hotwords_header(tmp_path):
    runtimes = {
        "worker_python": tmp_path / "worker-python.exe",
        "transducer_worker": tmp_path / "kanaria.exe",
    }
    parakeet, parakeet_files = adapters.worker_command(
        MODELS["parakeet-ja-sherpa204"], tmp_path / "model", tmp_path / "app", runtimes
    )
    assert parakeet == [
        str(tmp_path / "worker-python.exe"),
        "-I",
        str(BENCHMARK / "sherpa204/worker.py"),
        "--model-dir",
        str(tmp_path / "model/parakeet-tdt-ctc-0.6b-ja-int8-sherpa"),
        "--threads",
        "2",
        "--profile",
        "nemo-ctc",
        "--feature-dim",
        "80",
    ]
    assert parakeet_files == (tmp_path / "worker-python.exe", BENCHMARK / "sherpa204/worker.py")
    kanaria, kanaria_files = adapters.worker_command(
        MODELS["kanaria-ja"],
        tmp_path / "model",
        tmp_path / "app",
        runtimes,
        hints=[{"surface": "用語", "readings": ["ようご"]}],
    )
    assert kanaria == [
        str(tmp_path / "kanaria.exe"),
        "--model-dir",
        str(tmp_path / "app/kanaria-v1.0-ja-q8"),
        "--threads",
        "2",
        "--ort-dylib",
        str(tmp_path / "onnxruntime.dll"),
        "--beam-size",
        "4",
        "--await-hotwords",
    ]
    assert kanaria_files == (tmp_path / "kanaria.exe", tmp_path / "onnxruntime.dll")
    haas, haas_files = adapters.worker_command(
        MODELS["haas-ja-v1.5-int8"],
        tmp_path / "model",
        tmp_path / "app",
        runtimes,
        hints=[{"surface": "用語", "readings": ["ようご"]}],
    )
    assert haas == [
        str(tmp_path / "worker-python.exe"),
        "-I",
        str(BENCHMARK / "haas_v15/worker.py"),
        "--model-dir",
        str(tmp_path / "model/Haas-ja-v1.5-int8"),
        "--threads",
        "2",
        "--mode",
        "verbatim",
        "--await-hotwords",
    ]
    assert haas_files == (tmp_path / "worker-python.exe", BENCHMARK / "haas_v15/worker.py")


def test_hint_modes_map_app_readings_and_reject_unsupported_workers():
    def hints(alias, mode):
        return benchmark_run.load_hints(
            SimpleNamespace(model=alias, hint_mode=mode, hint_file=None), MODELS[alias]
        )

    entries, meta = hints("kanaria-ja", "none")
    assert entries == [] and meta == {"mode": "none", "supported": True, "entries": 0}
    entries, meta = hints("parakeet-ja-sherpa204", "none")
    assert entries == [] and meta == {"mode": "none", "supported": False, "entries": 0}
    with pytest.raises(ValueError, match="no recognition hint mechanism"):
        hints("parakeet-ja-sherpa204", "reading")
    reading, meta = hints("kanaria-ja", "reading")
    assert meta["mode"] == "reading" and meta["entries"] == len(reading) == 41
    assert next(e for e in reading if e["surface"] == "桔梗")["readings"] == ["ききょう"]
    app, meta = hints("kanaria-ja", "app")
    assert meta["mode"] == "app" and meta["entries"] == len(app) == 41
    app_by_surface = {e["surface"]: e["readings"] for e in app}
    assert app_by_surface["桔梗"] == []
    assert app_by_surface["マヌカ"] == ["まぬか"]
    assert app_by_surface["アイリ"] == ["あいり"]
    haas, meta = hints("haas-ja-v1.5-int8", "reading")
    assert meta["entries"] == len(haas) == 41


def test_isolated_environment_drops_runtime_and_thread_overrides(monkeypatch):
    path = os.pathsep.join(
        [
            r"C:\tools\onnxruntime\bin",
            r"C:\tools\sherpa\lib",
            r"C:\keep\bin",
        ]
    )
    monkeypatch.setenv("PATH", path)
    monkeypatch.setenv("PYTHONPATH", "bad")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.setenv("KEEP_ME", "yes")
    env = adapters.isolated_environment(MODELS["haas-ja-v1.5-int8"]["worker"]["env"])
    assert "PYTHONPATH" not in env
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "2"
    assert env["KEEP_ME"] == "yes"
    assert env["PATH"] == r"C:\keep\bin"


@pytest.mark.parametrize("alias", list(PRIMARY.values()))
def test_runtime_contract_accepts_only_proven_worker_runtime(alias):
    config = MODELS[alias]
    profile = config["provenance"]
    runtime = profile["runtime"]
    expected = profile["expected_activation"]
    activation = {
        "event": "ready",
        "protocol": 1,
        "pid": 123,
        "launcher_pid": 456,
        "load_ms": 12.5,
        "threads": config["worker"]["threads"],
        **copy.deepcopy(expected),
    }
    reported = expected.get("onnxruntime") or {}
    module = reported.get("module") or "external/onnxruntime.dll"
    digest = runtime.get("ort_binary_sha256") or runtime["ort_dll_sha256"]
    modules = [{"file": module, "bytes": 10, "sha256": digest}]
    build = {
        "interpreter": {"bytes": 1, "sha256": "a" * 64},
        "script": {"bytes": 2, "sha256": "b" * 64},
    }
    evidence = runtime_contract.runtime_evidence(config, activation, build, modules)
    fingerprint = runtime_contract.validate_runtime_evidence(config, evidence)
    dynamic = {**activation, "pid": 999, "launcher_pid": 888, "load_ms": 99.0}
    same = runtime_contract.runtime_evidence(config, dynamic, build, modules)
    assert same["fingerprint"] == fingerprint

    bad_activation = copy.deepcopy(activation)
    if "packages" in expected:
        name = next(iter(expected["packages"]))
        bad_activation["packages"][name] = "0.0.0"
    else:
        bad_activation["parapper_commit"] = "bad"
    with pytest.raises(ValueError, match="worker activation"):
        runtime_contract.runtime_evidence(config, bad_activation, build, modules)
    bad_modules = [{"file": module, "bytes": 10, "sha256": "0" * 64}]
    with pytest.raises(ValueError, match="loaded ONNX Runtime binary hash"):
        runtime_contract.runtime_evidence(config, activation, build, bad_modules)
    bad_threads = {**activation, "threads": 4}
    with pytest.raises(ValueError, match="worker threads"):
        runtime_contract.runtime_evidence(config, bad_threads, build, modules)
    tampered = {**evidence, "fingerprint": "f" * 64}
    with pytest.raises(ValueError, match="runtime fingerprint"):
        runtime_contract.validate_runtime_evidence(config, tampered)


def _haas_worker_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "haas_v15_worker", BENCHMARK / "haas_v15/worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ClockedStream:
    """OnnxStreamSession stand-in: 2560-sample chunks, 10240-sample right context."""

    chunk, right = 2560, 10240

    def __init__(self, clock, step_s, flush_s):
        self.clock, self.step_s, self.flush_s = clock, step_s, flush_s
        self.received = self.decoded = 0

    def push(self, samples):
        self.received += samples.size

    def ready(self):
        return self.received > self.decoded + self.chunk + self.right

    def step(self):
        self.clock[0] += self.step_s
        self.decoded += self.chunk

    def flush(self):
        self.clock[0] += self.flush_s
        return "text"


@pytest.mark.parametrize(
    ("step_s", "expected_ms"),
    [
        # Faster than real time: only the flush remains after the last sample.
        (0.05, 30.0),
        # 0.32 s per 0.16 s chunk: every step from the first ready point onward queues.
        (0.32, None),
    ],
)
def test_streamed_clip_models_one_x_paced_final_latency(monkeypatch, step_s, expected_ms):
    import numpy as np

    worker = _haas_worker_module()
    clock = [0.0]
    monkeypatch.setattr(worker.time, "perf_counter", lambda: clock[0])
    samples = np.zeros(16000 * 4, dtype=np.float32)
    result = worker.stream_whole(_ClockedStream(clock, step_s, 0.03), samples, 16000)
    steps = result["stream"]["steps"]
    if expected_ms is None:
        first_ready = (2560 + 10240 + 512) / 16000
        first_ready = math.ceil(first_ready * 16000 / 512) * 512 / 16000
        expected_ms = (first_ready + steps * step_s + 0.03 - 4.0) * 1000
    assert steps == (samples.size - 2560 - 10240 - 1) // 2560 + 1
    assert result["stream"]["paced_final_latency_ms"] == pytest.approx(expected_ms)
    assert result["stream"]["compute_ms"] == pytest.approx((steps * step_s + 0.03) * 1000)


def test_provenance_fallbacks_keep_dev_profile_settings():
    gpu = benchmark_run.provenance(MODELS["cohere-q6-k"])
    assert gpu == {
        "engine": "transcribe.cpp-vulkan",
        "decoder": "transcribe.cpp",
        "threads": {"requested": 2},
        "timestamps": "none",
        "itn_policy": "not requested",
        "actual_backend": None,
    }
    gguf = benchmark_run.provenance(MODELS["granite"])
    assert gguf["engine"] == "transcribe.cpp-cpu"
    assert gguf["itn_policy"] == "on when supported by loaded CPU model"
    explicit = benchmark_run.provenance({"adapter": "worker", "provenance": {"engine": "explicit"}})
    assert explicit == {"engine": "explicit"}


def test_southeast_asian_scoring_preserves_tones_and_word_boundaries():
    assert score.accuracy("กี่ คำ", "กีคำ", "th") == (5, 1)
    assert score.accuracy("Bánh mì!", "ba\u0301nh mi", "vi") == (2, 1)
    assert score.accuracy("Halo, dunia!", "halo", "id") == (2, 1)
