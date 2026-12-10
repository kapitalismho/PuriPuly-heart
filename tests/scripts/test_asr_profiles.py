import json
import os
import runpy
import sys
import time
import wave
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from benchmarks.asr import adapters, resources, runtime_contract
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_NANO_MODEL_ID,
    PARAKEET_JAPANESE_MODEL_ID,
)

PRIMARY = ("parakeet-ja-sherpa204", "kanaria-q8-greedy", "kanaria-q8-beam4", "haas-ja-v1-int8")

FAKE_WORKER = """
import json, os, sys, time
from pathlib import Path
mode = sys.argv[1]
if mode == "hang-start":
    Path(__file__).with_suffix(".pid").write_text(str(os.getpid()), encoding="ascii")
    time.sleep(2)
out = sys.stdout.buffer
def emit(value):
    out.write((json.dumps(value, ensure_ascii=False) + "\\n").encode("utf-8"))
    out.flush()
if mode == "fatal":
    emit({"event": "fatal", "error": "model missing"})
    sys.exit(1)
ready = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
emit({"event": "ready", "protocol": 1, "pid": os.getpid(), "load_ms": 1.0, **ready})
stdin = sys.stdin.buffer
while True:
    header = stdin.readline()
    if not header:
        break
    request = json.loads(header)
    payload = stdin.read(request["samples"] * 4)
    if mode == "hang-decode" and request["samples"] == 40:
        time.sleep(2)
    if mode == "exit":
        sys.stderr.write("worker crashed\\n")
        sys.exit(3)
    reply = {"id": request["id"], "status": "ok", "recognize_ms": 2.5}
    if mode == "mismatch":
        reply["id"] += 1
    if mode == "error":
        reply.update(status="error", error="decoder exploded")
    reply["text"] = f" {len(payload) // 4}サンプル。 "
    emit(reply)
"""


def load_runner(monkeypatch):
    benchmark = Path(adapters.__file__).parent
    monkeypatch.setitem(sys.modules, "resources", resources)
    monkeypatch.setitem(sys.modules, "adapters", adapters)
    monkeypatch.syspath_prepend(str(benchmark))
    monkeypatch.setenv("PYTHONPATH", "")
    return runpy.run_path(str(benchmark / "run.py"))


@pytest.fixture
def registry():
    path = Path(adapters.__file__).parent / "models.json"
    return json.loads(path.read_text(encoding="utf-8"))["models"]


@pytest.fixture
def fake_worker(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    return lambda mode, ready=None: [sys.executable, "-I", script, mode, json.dumps(ready or {})]


def test_primary_profiles_are_pinned_and_kanaria_decoders_differ_only_in_decoding(
    monkeypatch, registry
):
    for name in PRIMARY:
        profile = registry[name]
        assert profile["study_role"] == "primary" and profile["languages"] == ["ja"]
        assert profile["files"] and all(
            f["root"] == "model" and f["bytes"] > 0 and len(f["sha256"]) == 64
            for f in profile["files"]
        )
        assert "transcribe.cpp" not in json.dumps(profile["provenance"])
    assert registry["sherpa-ja"]["study_role"] == "control"
    greedy, beam = registry["kanaria-q8-greedy"], registry["kanaria-q8-beam4"]
    shared = {key for key in greedy if key not in ("worker", "provenance")}
    assert all(greedy[key] == beam[key] for key in shared)
    assert {k: v for k, v in greedy["worker"].items() if k not in ("decoding", "beam_size")} == {
        k: v for k, v in beam["worker"].items() if k not in ("decoding", "beam_size")
    }
    assert (greedy["worker"]["decoding"], "beam_size" in greedy["worker"]) == ("greedy", False)
    assert (beam["worker"]["decoding"], beam["worker"]["beam_size"]) == ("modified-beam", 4)
    for key in ("threads", "features", "quantization", "runtime", "input"):
        assert greedy["provenance"][key] == beam["provenance"][key]
    assert greedy["provenance"]["decoder"] != beam["provenance"]["decoder"]
    threads = greedy["provenance"]["threads"]
    assert threads["encoder"] == {"intra_op": 2, "inter_op": 1}
    assert threads["decoder"] == threads["joiner"] == {"intra_op": 1, "inter_op": 1}
    assert registry["haas-ja-v1-int8"]["worker"]["feature_dim"] == 128
    parakeet = registry["parakeet-ja-sherpa204"]
    assert [f["sha256"] for f in parakeet["files"]] == [
        f["sha256"]
        for f in load_runner(monkeypatch)["model_config"](
            {"adapter": "app", "model_id": PARAKEET_JAPANESE_MODEL_ID}
        )["files"]
        if f["path"].endswith(("model.int8.onnx", "tokens.txt"))
    ]


def test_kanaria_commands_select_decoding_and_shared_runtime(registry, tmp_path):
    runtimes = {"kanaria_worker": tmp_path / "worker.exe", "sherpa_python": tmp_path / "py.exe"}
    greedy, _ = adapters.worker_command(registry["kanaria-q8-greedy"], tmp_path, runtimes)
    beam, _ = adapters.worker_command(registry["kanaria-q8-beam4"], tmp_path, runtimes)
    assert greedy[greedy.index("--decoding") + 1] == "greedy" and "--beam-size" not in greedy
    assert beam[beam.index("--decoding") + 1 :] == ["modified-beam", "--beam-size", "4"]
    assert greedy[: greedy.index("--decoding")] == beam[: beam.index("--decoding")]
    haas, _ = adapters.worker_command(registry["haas-ja-v1-int8"], tmp_path, runtimes)
    assert haas[haas.index("--feature-dim") + 1] == "128"
    assert haas[haas.index("--profile") + 1] == "nemo-transducer"


def test_provenance_follows_engine_not_profile_name(monkeypatch):
    runner = load_runner(monkeypatch)
    sherpa = runner["provenance"](
        runner["model_config"]({"adapter": "app", "model_id": PARAKEET_JAPANESE_MODEL_ID})
    )
    assert sherpa["decoder"] == "sherpa-onnx NeMo CTC greedy_search"
    assert sherpa["timestamps"] is None and sherpa["actual_backend"] == "sherpa-onnx CPU"
    nano = runner["provenance"](
        runner["model_config"]({"adapter": "app", "model_id": COHERE_NANO_MODEL_ID})
    )
    assert (nano["decoder"], nano["timestamps"]) == ("transcribe.cpp", "none")
    assert nano["itn_policy"] == "on when supported by loaded CPU model"
    gpu = runner["provenance"]({"adapter": "gpu", "model_id": "cohere-transcribe-2.0-q6-k"})
    assert (gpu["engine"], gpu["itn_policy"]) == ("transcribe.cpp-vulkan", "not requested")


@pytest.mark.parametrize(
    "change",
    ["app root", "no provenance", "kanaria without runtime"],
)
def test_worker_profiles_reject_unpinned_definitions(monkeypatch, registry, change):
    runner = load_runner(monkeypatch)
    profile = json.loads(json.dumps(registry["kanaria-q8-greedy"]))
    if change == "app root":
        profile["files"][0]["root"] = "app"
    elif change == "no provenance":
        del profile["provenance"]
    else:
        del profile["runtime_archive"]
    with pytest.raises(ValueError, match="Worker profiles require pinned"):
        runner["model_config"](profile)


def test_worker_client_frames_audio_and_keeps_raw_text(fake_worker):
    client = adapters.WorkerClient(fake_worker("ok"), adapters.isolated_environment())
    try:
        assert client.read_ready()["pid"] > 0
        first = client.recognize(np.zeros(1600, dtype=np.float32))
        second = client.recognize(np.ones(3, dtype=np.float32))
    finally:
        assert client.close() == 0
    assert first.text == " 1600サンプル。 " and second.text == " 3サンプル。 "
    assert first.decode_seconds == 0.0025


@pytest.mark.parametrize(
    ("mode", "error", "message"),
    [
        ("fatal", adapters.WorkerError, "model missing"),
        ("exit", adapters.WorkerError, "worker crashed"),
        ("mismatch", adapters.WorkerError, "response 2 for request 1"),
        ("error", adapters.WorkerRecognitionError, "decoder exploded"),
    ],
)
def test_worker_client_surfaces_failures(fake_worker, mode, error, message):
    client = None
    with pytest.raises(error, match=message):
        client = adapters.WorkerClient(fake_worker(mode), adapters.isolated_environment())
        client.read_ready()
        client.recognize(np.zeros(10, dtype=np.float32))
    if client is not None:
        client.close()


def test_isolated_environment_drops_runtime_search_paths(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "product/src")
    monkeypatch.setenv("ORT_DYLIB_PATH", "elsewhere/onnxruntime.dll")
    monkeypatch.setenv(
        "PATH", os.pathsep.join(["C:/venv/onnxruntime/capi", "C:/tools", "C:/x/sherpa_onnx/lib"])
    )
    environment = adapters.isolated_environment()
    assert "PYTHONPATH" not in environment and "ORT_DYLIB_PATH" not in environment
    assert environment["PATH"] == "C:/tools"


def sherpa_observation(profile):
    runtime = profile["provenance"]["runtime"]
    activation = {
        "backend": profile["provenance"]["actual_backend"],
        "engine": "sherpa-onnx offline_recognizer._Recognizer",
        "profile": profile["worker"]["profile"],
        "feature_dim": profile["worker"]["feature_dim"],
        "decoding": "greedy_search",
        "requested_threads": profile["worker"]["threads"],
        "packages": dict(runtime["packages"]),
        "python": "3.14.10",
        "onnxruntime": {
            "module": "site-packages/sherpa_onnx/lib/onnxruntime.dll",
            "api_version": runtime["ort_api_version"],
        },
    }
    modules = [
        {
            "file": "site-packages/sherpa_onnx/lib/onnxruntime.dll",
            "bytes": 42,
            "sha256": runtime["ort_dll_sha256"],
        },
        {
            "file": "site-packages/sherpa_onnx/lib/_sherpa_onnx.cp314-win_amd64.pyd",
            "bytes": 43,
            "sha256": "f" * 64,
        },
    ]
    return activation, modules


@pytest.mark.parametrize("mismatch", [None, "sherpa-onnx-core", "ort_api_version", "unmapped_ort"])
async def test_worker_profile_metadata_records_actual_provenance(
    tmp_path, monkeypatch, registry, fake_worker, mismatch
):
    monkeypatch.setattr(resources, "identity", lambda *_: {})
    runner = load_runner(monkeypatch)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    profile = json.loads(json.dumps(registry["haas-ja-v1-int8"]))
    for artifact in profile["files"]:
        path = tmp_path / artifact["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(artifact["path"].encode())
        artifact.update(bytes=path.stat().st_size, sha256=resources.sha256(path))
    sherpa_python = tmp_path / "env/Scripts/python.exe"
    sherpa_python.parent.mkdir(parents=True)
    sherpa_python.write_bytes(b"stub")
    ready, modules = sherpa_observation(profile)
    monkeypatch.setattr(adapters, "native_modules", lambda *_, **__: modules)
    if mismatch == "sherpa-onnx-core":
        ready["packages"][mismatch] = "2.0.3"
    elif mismatch == "ort_api_version":
        del ready["onnxruntime"]["api_version"]
    elif mismatch == "unmapped_ort":
        modules.pop(0)
    command = fake_worker("ok", ready)
    monkeypatch.setattr(
        adapters, "worker_command", lambda *_: (command, (Path(command[0]), command[2]))
    )
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(b"\0\0" * 800)
    row = {
        "id": "ja-clip",
        "language": "ja",
        "variant": "clean",
        "reference": "はい",
        "path": clip.name,
        "sha256": resources.sha256(clip),
    }
    (tmp_path / "ja.jsonl").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    configs = {"models": {"haas-ja-v1-int8": profile}}
    config = tmp_path / "models.json"
    config.write_text(json.dumps(configs), encoding="utf-8")
    args = SimpleNamespace(
        model="haas-ja-v1-int8",
        language="ja",
        model_root=tmp_path,
        app_model_root=tmp_path,
        inputs=tmp_path,
        data_root=tmp_path,
        output=tmp_path / "runs",
        worker=tmp_path / "worker",
        mode="primary",
        config=config,
        limit=None,
        device="auto",
        timeout=30,
        replay_channels="self",
        kanaria_worker=tmp_path / "kanaria.exe",
        sherpa_python=sherpa_python,
    )
    if mismatch is None:
        await runner["execute"](args, configs)
    else:
        with pytest.raises(ValueError, match="Invalid recognizer runtime"):
            await runner["execute"](args, configs)
    meta = json.loads((args.output / "ja-haas-ja-v1-int8-primary-meta.json").read_text("utf-8"))
    result = json.loads((args.output / "ja-haas-ja-v1-int8-primary.jsonl").read_text("utf-8"))
    assert meta["cleanup_status"] == "ok" and meta["completed_rows"] == 1
    if mismatch is not None:
        assert result["status"] == "initialization_failed"
        assert "validated_runtime" not in meta and "first_and_warmups" not in meta
        return
    assert meta["study_role"] == "primary"
    assert meta["provenance"] == profile["provenance"]
    assert (
        meta["settings"]["decoder"] == "sherpa-onnx NeMo TDT (KDA prediction network) greedy_search"
    )
    assert meta["settings"]["timestamps"] is None
    assert meta["actual_backend"] == "sherpa-onnx 2.0.4 CPU worker"
    assert "transcribe.cpp" not in json.dumps({k: meta[k] for k in ("settings", "boundary")})
    assert meta["activation"]["event"] == "ready"
    assert runtime_contract.validate_runtime_evidence(profile, meta["validated_runtime"])
    assert meta["runtime_observed"]["loaded_native_modules"] == modules
    recognizer = meta["resources"]["recognizer_process"]
    assert recognizer["worker_starts"] >= 1 and recognizer["sampled_peak_rss_bytes"] > 0
    assert [w["phase"] for w in meta["first_and_warmups"]] == ["first", "warmup", "warmup"]
    assert (result["status"], result["text"], result["raw_text"]) == (
        "ok",
        "800サンプル。",
        " 800サンプル。 ",
    )
    assert result["native"]["decode_seconds"] == 0.0025 and result["residency"] == "resident"


def test_kanaria_runtime_comparison_ignores_path_and_decoder_but_requires_observed_ort(registry):
    greedy = registry["kanaria-q8-greedy"]
    beam = registry["kanaria-q8-beam4"]
    provenance = greedy["provenance"]
    activation = {
        "event": "ready",
        "protocol": 1,
        "backend": provenance["actual_backend"],
        "requested_threads": 2,
        "engine": "parapper-models ReazonSpeechOrtAsrEngine::new_with_decoding",
        "model": "AsrModel::KanariaJaLocal",
        "precision": "AsrPrecision::Int8Float32",
        "parapper_commit": provenance["source"]["commit"],
        "ort_dylib_file": "onnxruntime.dll",
        "ort_api_version": provenance["runtime"]["ort_api_version"],
        "decoding": {"strategy": "Greedy"},
    }
    build = {"worker": {"bytes": 84, "sha256": "a" * 64}}
    dll = greedy["runtime_archive"]["files"][0]
    modules = [{"file": "root-A/onnxruntime.dll", **dll}]
    first = runtime_contract.runtime_evidence(greedy, activation, build, modules)
    other_activation = {**activation, "decoding": {"strategy": "ModifiedBeam", "beam_size": 4}}
    other_modules = [{**modules[0], "file": "root-B/onnxruntime.dll"}]
    second = runtime_contract.runtime_evidence(beam, other_activation, build, other_modules)
    assert first["fingerprint"] == runtime_contract.validate_runtime_evidence(beam, second)
    with pytest.raises(ValueError, match="Kanaria decoder"):
        runtime_contract.validate_runtime_evidence(beam, first)
    with pytest.raises(ValueError, match="runtime fingerprint"):
        runtime_contract.validate_runtime_evidence(
            beam, {**second, "build": {"worker": {**build["worker"], "sha256": "b" * 64}}}
        )
    other_activation.pop("ort_api_version")
    with pytest.raises(ValueError, match="ORT API version"):
        runtime_contract.validate_runtime_evidence(beam, second)


@pytest.mark.parametrize("mode", ["hang-start", "hang-decode"])
async def test_hung_worker_is_reaped_and_a_new_worker_recovers(
    tmp_path, monkeypatch, registry, fake_worker, mode
):
    profile = registry["haas-ja-v1-int8"]
    ready, modules = sherpa_observation(profile)
    monkeypatch.setattr(adapters, "native_modules", lambda *_, **__: modules)
    clients = []

    def start(*args):
        client = client_type(*args)
        clients.append(client)
        return client

    client_type = adapters.WorkerClient
    monkeypatch.setattr(adapters, "WorkerClient", start)
    backend = adapters.WorkerBackend(
        model_dir=tmp_path,
        model_id=profile["model_id"],
        provider_id="test",
        command=tuple(fake_worker(mode, ready)),
        environment=adapters.isolated_environment(),
        required_files=(),
        config=profile,
        request_timeout_s=0.3,
        observer=adapters.ObservedFactory(tmp_path / "unused"),
    )
    try:
        if mode == "hang-decode":
            await backend._ensure_recognizer()
        started = time.perf_counter()
        with pytest.raises(TimeoutError):
            await backend.decode_pcm16le(b"\x00\x00" * 40)
        assert time.perf_counter() - started < 1
        if mode == "hang-start":
            child_pid = int((tmp_path / "fake_worker.pid").read_text("ascii"))
            with suppress(psutil.NoSuchProcess):
                psutil.Process(child_pid).wait(timeout=0.1)
        assert clients[0].process.returncode is not None
        assert backend.observer.worker_pid is None
        generation = backend.observer.activation_generation
        original = backend.observer.validated_runtime
        backend.command = tuple(fake_worker("ok", ready))
        if original:
            modules[1] = {**modules[1], "sha256": "c" * 64}
            with pytest.raises(adapters.WorkerError, match="fingerprint changed"):
                await backend.decode_pcm16le(b"\x00\x00" * 41)
            assert clients[-1].process.returncode is not None
            assert backend.observer.activation_generation == generation
            modules[1] = {**modules[1], "sha256": "f" * 64}
        assert await backend.decode_pcm16le(b"\x00\x00" * 41) == "41サンプル。"
        assert backend.observer.activation_generation == generation + 1
        assert clients[-1].pid != clients[0].pid
    finally:
        await backend.close()
    assert clients[-1].process.returncode == 0


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("今日は雨で。", "雨です明日は晴れます", ("雨で", 0, 2, True)),
        ("今日は雨です。", "明日は晴れます", ("", 0, 0, False)),
        ("今日は雨", "明日は晴れます", ("", 2, 0, False)),
    ],
    ids=["repeated-and-false-closure", "true-sentence-end", "dropped-at-cut"],
)
def test_boundary_cases_report_join_errors_against_the_turn_reference(
    monkeypatch, left, right, expected
):
    load_runner(monkeypatch)
    replay = runpy.run_path(str(Path(adapters.__file__).parent / "replay.py"))
    turn = {
        "id": "turn",
        "offset_s": 0.0,
        "duration_s": 10.0,
        "reference_available": True,
        "reference": "今日は雨です。明日は晴れます。",
    }
    rows = [
        {
            "id": "a",
            "channel": "peer",
            "source_start_s": 0.0,
            "source_end_s": 4.0,
            "status": "final",
            "text": left,
            "raw_text": left,
            "seal_reason": "delivery_deadline",
        },
        {
            "id": "b",
            "channel": "peer",
            "source_start_s": 3.7,
            "source_end_s": 10.0,
            "status": "final",
            "text": right,
            "raw_text": right,
            "seal_reason": "source_eof",
        },
        {
            "id": "self-only",
            "channel": "self",
            "source_start_s": 0.0,
            "source_end_s": 10.0,
            "status": "final",
            "text": "x",
        },
    ]
    (case,) = replay["boundary_cases"]([turn], rows, "peer", "ja")
    assert (case["left_segment"], case["right_segment"], case["seal_reason"]) == (
        "a",
        "b",
        "delivery_deadline",
    )
    assert (
        case["repeated_at_join"],
        case["deleted_units_near_join"],
        case["inserted_units_near_join"],
        case["false_sentence_closure"],
    ) == expected
    totals = replay["boundary_totals"]([case])
    assert totals["joins"] == 1 and totals["false_sentence_closures"] == expected[3]
    assert replay["boundary_cases"]([turn], rows, "self", "ja") == []


@pytest.mark.parametrize("neighbor_start", [2, 8])
def test_boundary_metrics_keep_one_join_without_scoring_multi_turn_audio(
    monkeypatch, neighbor_start
):
    load_runner(monkeypatch)
    replay = runpy.run_path(str(Path(adapters.__file__).parent / "replay.py"))
    turns = [
        {
            "id": "one",
            "offset_s": 0,
            "duration_s": 10,
            "reference_available": True,
            "reference": "こんにちは、今日も寒い。",
        },
        {
            "id": "two",
            "offset_s": neighbor_start,
            "duration_s": 10,
            "reference_available": True,
            "reference": "隣の人の話です。",
        },
    ]
    rows = [
        {
            "id": "a",
            "channel": "peer",
            "source_start_s": 0,
            "source_end_s": 5,
            "status": "final",
            "text": "こんにちは。",
        },
        {
            "id": "b",
            "channel": "peer",
            "source_start_s": 4.7,
            "source_end_s": 10,
            "status": "final",
            "text": "今日も寒い。隣の人の話です。",
        },
    ]
    (case,) = replay["boundary_cases"](turns, rows, "peer", "ja")
    assert case["cut_s"] == 5
    assert case["attribution"] == (
        "multiple_source_turns_at_cut"
        if neighbor_start < 5
        else "segment_overlaps_multiple_source_turns"
    )
    assert "inserted_units_near_join" not in case
    totals = replay["boundary_totals"]([case])
    assert (totals["joins"], totals["scored_joins"], totals["inserted_units_near_joins"]) == (1, 0, 0)


def test_replay_range_uses_exact_frames_and_excludes_partial_references(monkeypatch):
    runner = load_runner(monkeypatch)
    frames = runner["replay_range_frames"]((1.00006, 3))
    assert frames == (16001, 48000)
    manifest = {
        "replay_window_id": "source",
        "duration_s": 4,
        "turns": [
            {
                "id": "clipped-left",
                "offset_s": 0.5,
                "duration_s": 0.75,
                "speech_end_s": 1.25,
                "reference_available": True,
                "reference": "外",
            },
            {
                "id": "inside",
                "offset_s": 1.5,
                "duration_s": 1,
                "speech_end_s": 2.5,
                "reference_available": True,
                "reference": "内",
            },
            {
                "id": "clipped-right",
                "offset_s": 2.75,
                "duration_s": 0.75,
                "speech_end_s": 3.5,
                "reference_available": True,
                "reference": "外",
            },
        ],
    }
    pcm = b"\x01\x00" * 16001 + b"\x02\x00" * 31999 + b"\x03\x00" * 16000
    selected, audio = runner["slice_replay"](manifest, pcm, frames)
    assert audio == b"\x02\x00" * 31999
    assert selected["replay_window_id"] != selected["source_replay_window_id"] == "source"
    assert [turn["reference"] for turn in selected["turns"]] == [None, "内", None]
    assert [turn["reference_available"] for turn in selected["turns"]] == [False, True, False]
    assert selected["turns"][1]["offset_s"] == pytest.approx(1.5 - 16001 / 16000)
    assert selected["turns"][-1]["speech_end_s"] is None
    with pytest.raises(ValueError, match="beyond the frozen WAV"):
        runner["slice_replay"](manifest, pcm, (16001, 64001))


@pytest.mark.parametrize(
    ("channels", "language", "expected"),
    [
        ("self", "ja", "replay-ja-self.json"),
        ("self-mixed", "ja", "replay-ja.json"),
        ("peer", "ja", "replay-ja.json"),
        ("self-peer", "ja", "replay-ja.json"),
        ("self", "en", "replay-en.json"),
    ],
)
def test_self_replay_uses_the_declared_single_speaker_window(
    tmp_path, monkeypatch, channels, language, expected
):
    sources = {"languages": {"ja": {"self_replay": "replay-ja-self.json"}, "en": {}}}
    (tmp_path / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    runner = load_runner(monkeypatch)
    assert runner["replay_manifest_name"](tmp_path, language, channels) == expected


def test_committed_ja_self_window_is_one_speaker_with_partner_turns(monkeypatch):
    inputs = Path(adapters.__file__).parent / "inputs"
    name = load_runner(monkeypatch)["replay_manifest_name"](inputs, "ja", "self")
    manifest = json.loads((inputs / name).read_text(encoding="utf-8"))
    mixed = json.loads((inputs / "replay-ja.json").read_text(encoding="utf-8"))
    assert (
        manifest["channel"] == "self" and manifest["replay_window_id"] != mixed["replay_window_id"]
    )
    assert {t["speaker_id"] for t in manifest["turns"]} == {manifest["speaker_id"]}
    assert manifest["speaker_id"] not in {t["speaker_id"] for t in manifest["partner_turns"]}
    assert {t["id"] for t in manifest["turns"] + manifest["partner_turns"]} == {
        t["id"] for t in mixed["turns"]
    }


def test_partner_leakage_separates_partner_output_from_self_speech(monkeypatch):
    load_runner(monkeypatch)
    replay = runpy.run_path(str(Path(adapters.__file__).parent / "replay.py"))
    own = [
        {"id": "s1", "offset_s": 0.0, "duration_s": 4.0, "reference": "今日は雨です。"},
        {"id": "s2", "offset_s": 8.0, "duration_s": 4.0, "reference": "明日は晴れます。"},
    ]
    partner = [
        {
            "id": "p1",
            "offset_s": 5.0,
            "duration_s": 2.0,
            "reference": "そうなんですか",
            "speaker_id": "x",
        },
        {
            "id": "p2",
            "offset_s": 13.0,
            "duration_s": 2.0,
            "reference": "なるほどね",
            "speaker_id": "x",
        },
        {
            "id": "p3",
            "offset_s": 16.0,
            "duration_s": 2.0,
            "reference": "本当ですか",
            "speaker_id": "x",
        },
    ]

    def row(name, start, end, text):
        return {
            "id": name,
            "channel": "self",
            "source_start_s": start,
            "source_end_s": end,
            "status": "final",
            "text": text,
        }

    rows = [
        row("a", 0.0, 4.2, "今日は雨です"),
        row("b", 5.1, 6.8, "そうなんですか"),
        row("c", 8.0, 14.0, "明日は晴れますなるほどね"),
        row("d", 16.2, 17.0, ""),
    ]
    found = replay["partner_leakage"](partner, own, rows, "self", "ja")
    by_turn = {t["turn_id"]: t for t in found["turns"]}
    assert by_turn["p1"]["partner_only_segments"] == ["b"]
    assert by_turn["p1"]["partner_only_text"] == "そうなんですか"
    assert by_turn["p1"]["likely_leakage"]
    assert by_turn["p2"]["partner_only_segments"] == []
    assert by_turn["p2"]["matched_reference_units"] == 5 and by_turn["p2"]["likely_leakage"]
    assert by_turn["p3"]["partner_only_segments"] == ["d"]
    assert not by_turn["p3"]["likely_leakage"] and by_turn["p3"]["match_ratio"] == 0
    assert (found["likely_leakage_turns"], found["partner_only_nonempty_turns"]) == (2, 1)
