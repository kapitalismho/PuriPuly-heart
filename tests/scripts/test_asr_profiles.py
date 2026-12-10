import json
import os
import runpy
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.asr import adapters, resources
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_NANO_MODEL_ID,
    PARAKEET_JAPANESE_MODEL_ID,
)

PRIMARY = ("parakeet-ja-sherpa204", "kanaria-q8-greedy", "kanaria-q8-beam4", "haas-ja-v1-int8")

FAKE_WORKER = """
import json, os, sys
mode = sys.argv[1]
out = sys.stdout.buffer
def emit(value):
    out.write((json.dumps(value, ensure_ascii=False) + "\\n").encode("utf-8"))
    out.flush()
if mode == "fatal":
    emit({"event": "fatal", "error": "model missing"})
    sys.exit(1)
emit({"event": "ready", "protocol": 1, "pid": os.getpid(), "load_ms": 1.0})
stdin = sys.stdin.buffer
while True:
    header = stdin.readline()
    if not header:
        break
    request = json.loads(header)
    payload = stdin.read(request["samples"] * 4)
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
    return lambda mode: [sys.executable, "-I", script, mode]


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
        assert client.ready["event"] == "ready" and client.ready["pid"] > 0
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


async def test_worker_profile_metadata_records_actual_provenance(
    tmp_path, monkeypatch, registry, fake_worker
):
    monkeypatch.setattr(resources, "identity", lambda *_: {})
    monkeypatch.setattr(resources, "native_modules", lambda *_: [])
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
    command = fake_worker("ok")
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
    await runner["execute"](args, configs)
    meta = json.loads((args.output / "ja-haas-ja-v1-int8-primary-meta.json").read_text("utf-8"))
    result = json.loads((args.output / "ja-haas-ja-v1-int8-primary.jsonl").read_text("utf-8"))
    assert meta["cleanup_status"] == "ok" and meta["completed_rows"] == 1
    assert meta["study_role"] == "primary"
    assert meta["provenance"] == profile["provenance"]
    assert (
        meta["settings"]["decoder"] == "sherpa-onnx NeMo TDT (KDA prediction network) greedy_search"
    )
    assert meta["settings"]["timestamps"] is None
    assert meta["actual_backend"] == "sherpa-onnx 2.0.4 CPU worker"
    assert "transcribe.cpp" not in json.dumps({k: meta[k] for k in ("settings", "boundary")})
    assert meta["activation"]["event"] == "ready"
    assert meta["runtime_observed"]["loaded_native_modules"] == []
    recognizer = meta["resources"]["recognizer_process"]
    assert recognizer["worker_starts"] >= 1 and recognizer["sampled_peak_rss_bytes"] > 0
    assert [w["phase"] for w in meta["first_and_warmups"]] == ["first", "warmup", "warmup"]
    assert (result["status"], result["text"], result["raw_text"]) == (
        "ok",
        "800サンプル。",
        " 800サンプル。 ",
    )
    assert result["native"]["decode_seconds"] == 0.0025 and result["residency"] == "resident"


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
