from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import math
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src")

from resources import ResourceSampler, identity, sha256
from runtime_contract import WORKER_ADAPTERS


def read_pcm(path, expected_hash=None):
    if expected_hash is not None and sha256(path) != expected_hash:
        raise ValueError(f"Audio hash mismatch: {path.name}")
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected mono16k PCM16: {path.name}")
        return stream.readframes(stream.getnframes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def model_config(config):
    if config["adapter"] == "gguf":
        files = config.get("files", [])
        if len(files) != 1 or files[0].get("root") != "model":
            raise ValueError("Explicit GGUF requires one file under --model-root")
    if config["adapter"] in WORKER_ADAPTERS:
        worker = config.get("worker")
        if not isinstance(worker, dict) or not isinstance(config.get("provenance"), dict):
            raise ValueError("Worker profiles require worker settings and provenance")
        if worker.get("kind") not in ("python", "native"):
            raise ValueError("Worker profiles require worker kind python or native")
        if worker["kind"] == "python" and not worker.get("environment"):
            raise ValueError("Python worker profiles require a locked environment directory")
        if worker["kind"] == "native" and not worker.get("executable"):
            raise ValueError("Native worker profiles require a worker executable")
        if not isinstance(worker.get("threads"), int) or worker["threads"] <= 0:
            raise ValueError("Worker profiles require a positive thread count")
        if not worker.get("model_dir"):
            raise ValueError("Worker profiles require worker.model_dir")
        if config.get("files") and {f.get("root") for f in config["files"]} not in (
            {"model"},
            {"app"},
        ):
            raise ValueError(
                "Explicit worker model files must be pinned under --model-root or --app-model-root"
            )
    if "files" in config and config["adapter"] != "app":
        return config
    from puripuly_heart.core.local_asr.local_stt_assets import load_local_stt_asset_manifest
    from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_CPU_MODEL_CONTRACTS

    manifest = load_local_stt_asset_manifest(config["model_id"])
    resolved = {
        **config,
        "languages": (
            config["languages"]
            if "languages" in config
            else sorted(LOCAL_CPU_MODEL_CONTRACTS[manifest.model_id].supported_language_codes)
        ),
        "repository": manifest.sources["huggingface"].repo_id,
        "upstream": manifest.upstream_repo,
        "engine": manifest.engine,
        "revision": manifest.sources["huggingface"].revision,
        "files": [
            {
                "root": "app",
                "path": f"{manifest.install_dirname}/{asset.relative_path}",
                "bytes": asset.size_bytes,
                "sha256": asset.sha256,
            }
            for asset in manifest.files
        ],
    }
    if "files" in config:
        if any(resolved[key] != value for key, value in config.items()):
            raise ValueError(
                f"Frozen app model differs from the current catalog: {manifest.model_id}"
            )
        return config
    return resolved


def verify_file(path, artifact):
    measured = {"file": artifact["path"], "bytes": path.stat().st_size, "sha256": sha256(path)}
    if measured["bytes"] != artifact["bytes"] or measured["sha256"] != artifact["sha256"]:
        raise ValueError(f"Model artifact integrity mismatch: {artifact['path']}")
    return measured


def download_url(url, target, artifact):
    import shutil
    from urllib.request import urlopen

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        partial = Path(directory) / target.name
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        measured = verify_file(partial, artifact)
        partial.rename(target)
    return measured


def download_explicit(config, args):
    host = "hf-mirror.com" if args.source == "hf_mirror" else "huggingface.co"
    files = []
    for artifact in config["files"]:
        target = args.model_root / artifact["path"]
        if target.exists():
            files.append(verify_file(target, artifact))
            continue
        remote = artifact.get("remote_path", artifact["path"])
        url = f"https://{host}/{config['repository']}/resolve/{config['revision']}/{remote}"
        files.append(download_url(url, target, artifact))
    return files


def verify_models(config, args):
    files = []
    for artifact in config["files"]:
        path = (args.app_model_root if artifact["root"] == "app" else args.model_root) / artifact[
            "path"
        ]
        files.append(verify_file(path, artifact))
    return files


def provenance(config):
    """Per-profile engine/runtime/decoder identity; never inferred from the profile name."""
    if "provenance" in config:
        return config["provenance"]
    adapter = config["adapter"]
    engine = config.get("engine") or (
        "transcribe.cpp-vulkan" if adapter == "gpu" else "transcribe.cpp-cpu"
    )
    return {
        "engine": engine,
        "decoder": "transcribe.cpp",
        "threads": {"requested": 2},
        "timestamps": "none",
        "itn_policy": (
            "not requested" if adapter == "gpu" else "on when supported by loaded CPU model"
        ),
        "actual_backend": None,
    }


def artifact_identity(path, label):
    return {"file": label, "bytes": path.stat().st_size, "sha256": sha256(path)}


def recognizer_build(config, args):
    worker = config["worker"]
    if worker["kind"] == "native":
        executable = args.kanaria_worker or args.worker or (ROOT / worker["executable"])
        dll = executable.with_name(worker.get("ort_dylib", "onnxruntime.dll"))
        return {
            "worker": artifact_identity(executable, executable.name),
            "ort_dylib": artifact_identity(dll, dll.name),
        }
    environment = BENCHMARK / worker["environment"]
    python = args.worker_python or (environment / ".venv/Scripts/python.exe")
    entries = {}
    for path in sorted(environment.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(environment)
        if any(part in (".venv", "__pycache__") for part in relative.parts):
            continue
        entries[relative.as_posix()] = artifact_identity(path, relative.as_posix())
    script = environment / worker.get("script", "worker.py")
    return {
        "environment": entries,
        "python": artifact_identity(python, f"{worker['environment']}/.venv python"),
        "script": artifact_identity(script, script.name),
    }


def observe_runtime(adapter, args, worker_profile):
    import psutil

    if worker_profile:
        pid = adapter.observed.worker_pid
        runtime = adapter.observed.validated_runtime or {}
        return {
            "process": "isolated recognizer worker (no recognizer runtime in the benchmark runner)",
            "loaded_native_modules": runtime.get("loaded_native_modules"),
            "os_threads_after_load": psutil.Process(pid).num_threads() if pid else None,
        }
    return None


def load_hints(args, config):
    mode = args.hint_mode
    worker = config.get("worker") or {}
    vocabulary_only = config.get("hints") == "custom_vocabulary"
    supported = worker.get("hints") == "supported" or vocabulary_only
    if mode == "none":
        return [], {"mode": "none", "supported": supported, "entries": 0}
    if not supported:
        raise ValueError(f"{args.model} has no recognition hint mechanism")
    if vocabulary_only and mode == "reading":
        raise ValueError(f"{args.model} takes surface terms only; use --hint-mode app")
    path = args.hint_file or (BENCHMARK / "inputs/hints-ja-reading.json")
    raw = path.read_bytes()
    reading_list = json.loads(raw)
    if not isinstance(reading_list, list) or not reading_list:
        raise ValueError(f"Hint file must be a non-empty list: {path}")
    for entry in reading_list:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"surface", "readings"}
            or not isinstance(entry["surface"], str)
            or not entry["surface"].strip()
            or not isinstance(entry["readings"], list)
            or not all(isinstance(reading, str) for reading in entry["readings"])
        ):
            raise ValueError(f"Invalid hint entry in {path}")
    if mode == "reading":
        entries = reading_list
    else:
        from puripuly_heart.providers.stt.local_kanaria import kanaria_hotword_entries

        entries = kanaria_hotword_entries([entry["surface"] for entry in reading_list])
    return entries, {
        "mode": mode,
        "supported": True,
        "file": path.as_posix(),
        "file_sha256": sha256(path),
        "entries": len(entries),
    }


async def measured_decode(adapter, pcm, row, sampler, timeout):
    before = sampler.sample()
    generation = adapter.observed.activation_generation
    resident = adapter.resident
    start = time.perf_counter()
    result = {
        **row,
        "text": "",
        "raw_text": None,
        "native": None,
        "detected_language": None,
        "configured_language": getattr(adapter.backend, "language_hint", adapter.language),
        "status": "ok",
        "error": None,
    }
    try:
        result["text"] = await asyncio.wait_for(adapter.decode(pcm, result), timeout=timeout)
    except TimeoutError as error:
        result.update(status="timeout", error=type(error).__name__)
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    result["elapsed_ms"] = (time.perf_counter() - start) * 1000
    result["cpu_seconds"] = sampler.sample() - before
    current_generation = adapter.observed.activation_generation
    reactivated = current_generation != generation
    result["activation_generation_before"] = generation or None
    result["activation_generation_after"] = current_generation or None
    if reactivated:
        result["reload_activation"] = adapter.observed.activation
        if getattr(adapter.observed, "validated_runtime", None) is not None:
            result["reload_validated_runtime"] = adapter.observed.validated_runtime
    result["residency"] = (
        "reloaded"
        if reactivated or (not resident and adapter.resident)
        else "resident" if resident else "unknown"
    )
    if result.get("native_error", {}).get("native_reason") == "output_truncated":
        result["status"] = "truncated"
    return result


def replay_manifest_name(inputs, language, replay_channels):
    """Self replay uses the frozen single-speaker window when the language declares one."""
    if replay_channels == "self":
        sources = json.loads((inputs / "sources.json").read_text(encoding="utf-8"))
        name = sources["languages"].get(language, {}).get("self_replay")
        if name:
            return name
    return f"replay-{language}.json"


def replay_range_frames(seconds):
    samples = [value * 16000 for value in seconds]
    if not all(math.isfinite(value) for value in samples):
        raise ValueError("--replay-range needs finite start and end frame offsets")
    start, end = map(round, samples)
    if seconds[0] < 0 or start >= end:
        raise ValueError("--replay-range needs 0 <= start < end after frame rounding")
    return start, end


def slice_replay(manifest, pcm, frames):
    first, last = frames
    if last > len(pcm) // 2:
        raise ValueError("--replay-range extends beyond the frozen WAV")
    start, end = first / 16000, last / 16000

    def cut_turns(turns):
        for turn in turns:
            left = turn["offset_s"]
            right = left + turn["duration_s"]
            if left >= end or right <= start:
                continue
            speech_end = turn.get("speech_end_s")
            whole = left >= start and right <= end
            yield {
                **turn,
                "offset_s": max(left, start) - start,
                "duration_s": min(right, end) - max(left, start),
                "speech_end_s": (
                    speech_end - start
                    if speech_end is not None and start <= speech_end <= end
                    else None
                ),
                "reference_available": whole and turn.get("reference_available", False),
                "reference": turn.get("reference") if whole else None,
            }

    selected = {
        **manifest,
        "source_replay_window_id": manifest["replay_window_id"],
        "replay_window_id": f"{manifest['replay_window_id']}-frames-{first}-{last}",
        "replay_range_frames": {"start": first, "end": last, "sample_rate_hz": 16000},
        "duration_s": (last - first) / 16000,
    }
    for key in ("turns", "partner_turns"):
        if key in manifest:
            selected[key] = list(cut_turns(manifest[key]))
    return selected, memoryview(pcm)[first * 2 : last * 2]


async def execute(args, configs):
    from adapters import ModelAdapter, worker_command

    config = model_config(configs["models"][args.model])
    if args.language not in config["languages"]:
        raise ValueError("Model does not declare requested language")
    artifacts = verify_models(config, args)
    inputs_path = args.inputs / (
        f"long-{args.language}.jsonl" if args.mode == "long" else f"{args.language}.jsonl"
    )
    rows = [
        json.loads(line) for line in inputs_path.read_text(encoding="utf-8").splitlines() if line
    ]
    if args.limit:
        rows = rows[: args.limit]
    elif args.mode == "smoke":
        rows = [row for row in rows if row["variant"] == "clean"][:3]
    clean = [r for r in rows if r["variant"] == "clean"][:3]
    audio = {
        row["id"]: read_pcm(args.data_root / row["path"], row["sha256"])
        for row in (clean if args.mode == "replay" else rows)
    }
    args.output.mkdir(parents=True, exist_ok=True)
    gpu = config["adapter"] == "gpu"
    worker_profile = config["adapter"] in WORKER_ADAPTERS
    kind = config["worker"]["kind"] if worker_profile else None
    hints, hint_metadata = load_hints(args, config)
    runtimes = {
        "worker_python": args.worker_python,
        "kanaria_worker": (
            args.kanaria_worker or args.worker if worker_profile and kind == "native" else None
        ),
    }
    if worker_profile:
        preview, executables = worker_command(
            config, args.model_root, args.app_model_root, runtimes, hints
        )
        worker = executables[0]
    else:
        worker = args.worker or ROOT / "build/asr_worker/PuriPulyHeartASRWorker.exe"
    profile = provenance(config)
    contention = args.replay_channels == "self-peer"
    if contention and (not gpu or args.mode != "replay"):
        raise ValueError("--replay-channels self-peer requires GPU replay")
    if args.replay_channels == "peer" and args.mode != "replay":
        raise ValueError("--replay-channels peer requires replay mode")
    cell = f"{args.language}-{args.model}"
    if args.hint_mode != "none":
        cell += f"-hints-{args.hint_mode}"
    if args.mode == "replay" and args.replay_channels != "self":
        cell += f"-{args.replay_channels}"
    replay_frames = None
    if args.mode == "replay" and args.replay_range is not None:
        replay_frames = replay_range_frames(args.replay_range)
        cell += f"-frames-{replay_frames[0]}-{replay_frames[1]}"
    tag = f"{cell}-{args.mode}"
    pipeline_policy = None
    if config["adapter"] == "cloud":
        from app_pipeline import POLICY as pipeline_policy
    metadata = {
        "cell": cell,
        "mode": args.mode,
        "utc_started": datetime.datetime.now(datetime.UTC).isoformat(),
        "host": identity(ROOT, Path(worker)),
        "model": config,
        "study_role": config.get("study_role"),
        "provenance": profile,
        "hints": hint_metadata,
        "verified_artifacts": artifacts,
        "download_bytes": {
            "model_files": sum(a["bytes"] for a in artifacts),
        },
        "inputs_sha256": sha256(inputs_path),
        "model_config_sha256": sha256(args.config),
        "settings": {
            "device_requested": args.device if gpu else "cpu",
            "backend_requested": "vulkan" if gpu else "cpu",
            "language": args.language,
            "inference_threads": (
                profile["threads"].get("requested", 2)
                if isinstance(profile["threads"], dict)
                else profile["threads"]
            ),
            "batch": 1,
            "resident": True,
            "serial": True,
            "replay_channels": args.replay_channels if args.mode == "replay" else None,
            "timeout_s": args.timeout,
            "timestamps": profile.get("timestamps"),
            "decoder": profile.get("decoder"),
            "itn_policy": profile.get("itn_policy"),
            "threads": profile.get("threads"),
            "hints": hint_metadata,
            "prompt_context_custom_vocabulary_external_correction": False,
            "warmups": 2,
            "first_decode_separate": True,
        },
        "boundary": (
            "Preloaded mono16k PCM16 paced at 1x with 0.5 s leading and 2 s trailing digital silence -> "
            + pipeline_policy
            + " elapsed_ms spans the whole paced input plus settling; input_end_to_last_unit_ms is the "
            "latency from the end of the clip to the last final recognition unit."
            if config["adapter"] == "cloud"
            else (
                "Preloaded mono16k PCM16 -> scoped app GPU turn, shared Vulkan queue/WAV/IPC -> terminal event."
                if gpu
                else (
                    "Preloaded mono16k PCM16 -> app PCM conversion -> cancellable float32 pipe IPC "
                    "-> isolated worker process -> one raw recognize call -> returned text."
                    if worker_profile
                    else "Preloaded mono16k PCM16 -> app decode_pcm16le -> returned text. "
                    "GGUF includes conversion, temporary WAV/write/read and authenticated IPC."
                )
            )
        )
        + (
            " Native decode_seconds times the worker's whole recognize call (features, encoder, decoder);"
            " elapsed_ms adds conversion and IPC."
            if worker_profile
            else "" if config["adapter"] == "cloud" else " Native decode_seconds excludes WAV/IPC."
        )
        + " No translation, caption display, file loading or hashing.",
        "resource_boundary": (
            "From immediately before activation through owned backend shutdown; process-tree CPU is accumulated "
            "user+system time, 50ms sampling plus row boundaries. A child that starts/exits between samples "
            "may be missed. Lifetime working-set maxima summed across processes need not be simultaneous; "
            "tree RSS is sampled simultaneously. Worker-only WDDM dedicated usage is sampled independently."
        ),
        "rows": len(rows),
        "completed_rows": 0,
        "cleanup_status": "pending",
    }
    source_paths = [
        "benchmarks/asr/run.py",
        "benchmarks/asr/adapters.py",
        "benchmarks/asr/replay.py",
        "benchmarks/asr/resources.py",
        "benchmarks/asr/runtime_contract.py",
        "benchmarks/asr/worker_server.py",
        "benchmarks/asr/score.py",
        "benchmarks/asr/judge.py",
        "native/asr_worker/Cargo.toml",
        "native/asr_worker/Cargo.lock",
        "native/asr_worker/src/engine.rs",
        "native/asr_worker/src/protocol.rs",
        "native/asr_worker/src/main.rs",
        "native/kanaria_asr_worker/Cargo.toml",
        "native/kanaria_asr_worker/Cargo.lock",
        "native/kanaria_asr_worker/src/hotwords.rs",
        "native/kanaria_asr_worker/src/protocol.rs",
        "native/kanaria_asr_worker/src/main.rs",
        "src/puripuly_heart/core/asr_worker.py",
        "src/puripuly_heart/app/adapters/asr_worker_process.py",
        "src/puripuly_heart/core/runtime/gpu_asr.py",
        "src/puripuly_heart/providers/stt/local_gpu.py",
        "src/puripuly_heart/core/stt/local_qwen_hallucination.py",
        "src/puripuly_heart/providers/stt/local_cpp.py",
        "src/puripuly_heart/providers/stt/local_session.py",
        "src/puripuly_heart/providers/stt/local_decode.py",
        "src/puripuly_heart/providers/stt/local_kanaria.py",
        "src/puripuly_heart/core/vad/gating.py",
        "src/puripuly_heart/data/vad/silero_vad.onnx",
    ]
    metadata["source_sha256"] = {path: sha256(ROOT / path) for path in source_paths}
    metadata["thread_environment"] = {
        name: os.environ.get(name)
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        )
    }
    if worker_profile:
        metadata["recognizer_build"] = recognizer_build(config, args)
        if config["worker"].get("env"):
            metadata["worker_environment"] = config["worker"]["env"]
            metadata["worker_command"] = [str(part) for part in preview]
    native_site = Path(sys.prefix) / "Lib/site-packages"
    metadata["python_native_build"] = (
        [
            {
                "file": path.relative_to(native_site).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for pattern in (
                "onnxruntime/capi/*.pyd",
                "onnxruntime/capi/*.dll",
            )
            for path in sorted(native_site.glob(pattern))
        ]
        if not worker_profile
        else []
    )
    adapter = ModelAdapter(
        config,
        args.language,
        args.app_model_root,
        args.model_root,
        worker,
        args.device,
        runtimes=runtimes,
        timeout=args.timeout,
        hints=hints,
    )
    metadata["settings"]["language_hint"] = getattr(adapter.backend, "language_hint", None)
    metadata_path = args.output / f"{tag}-meta.json"
    save(metadata_path, metadata)
    if gpu:
        sampler = ResourceSampler(worker_pid=lambda: adapter.runtime.worker_pid)
    elif worker_profile:
        sampler = ResourceSampler(recognizer_pid=lambda: adapter.observed.worker_pid)
    else:
        sampler = ResourceSampler()
    metadata["resource_phases"] = {"before_load": sampler.snapshot(reset_phase=True)}
    try:
        start = time.perf_counter()
        try:
            await adapter.initialize()
            metadata["initialize_ms"] = (time.perf_counter() - start) * 1000
            metadata["activation"] = adapter.observed.activation
            activation = adapter.observed.activation
            if worker_profile:
                metadata["validated_runtime"] = adapter.observed.validated_runtime
            metadata["actual_backend"] = (
                activation.get("backend")
                if activation is not None and activation.get("backend")
                else profile.get("actual_backend")
            )
            metadata["runtime_observed"] = observe_runtime(adapter, args, worker_profile)
            metadata["settings"]["style"] = (
                "verbatim" if activation and activation.get("model_arch") == "cohere_v2" else None
            )
            metadata["resource_phases"]["load_and_native_warmup"] = sampler.snapshot(
                reset_phase=True
            )
        except Exception as error:
            metadata.update(
                initialize_ms=(time.perf_counter() - start) * 1000,
                initialization_error=f"{type(error).__name__}: {error}",
            )
            if rows and args.mode in ("primary", "smoke"):
                with (args.output / f"{tag}.jsonl").open("w", encoding="utf-8") as stream:
                    for row in rows:
                        failed = {
                            **row,
                            "model": args.model,
                            "phase": args.mode,
                            "text": "",
                            "status": "initialization_failed",
                            "error": metadata["initialization_error"],
                        }
                        stream.write(json.dumps(failed, ensure_ascii=False) + "\n")
                        metadata["completed_rows"] += 1
            raise
        warmup_rows = []
        if not clean:
            raise ValueError(
                "At least one clean speech item is required for first decode and warmup"
            )
        for index in range(3):
            row = clean[index % len(clean)]
            result = await measured_decode(
                adapter,
                audio[row["id"]],
                {**row, "model": args.model, "phase": "first" if index == 0 else "warmup"},
                sampler,
                args.timeout,
            )
            warmup_rows.append(result)
        metadata["first_and_warmups"] = warmup_rows
        metadata["resource_phases"]["first_and_warmups"] = sampler.snapshot(reset_phase=True)
        if args.mode in ("primary", "smoke"):
            output = args.output / f"{tag}.jsonl"
            with output.open("w", encoding="utf-8") as stream:
                for index, row in enumerate(rows, 1):
                    result = await measured_decode(
                        adapter,
                        audio[row["id"]],
                        {**row, "model": args.model, "phase": args.mode},
                        sampler,
                        args.timeout,
                    )
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    metadata["completed_rows"] = index
                    print(
                        f"{tag} {index}/{len(rows)} {result['status']} {result['elapsed_ms']:.1f}ms",
                        flush=True,
                    )
        elif args.mode == "long":
            import numpy as np
            from app_pipeline import POLICY, run_pipeline

            metadata["pipeline_policy"] = POLICY
            output = args.output / f"{tag}.jsonl"
            with output.open("w", encoding="utf-8") as stream:
                for index, row in enumerate(rows, 1):
                    samples = np.frombuffer(audio[row["id"]], dtype="<i2").astype(np.float32)
                    result = {**row, "model": args.model, "phase": "long", "status": "ok"}
                    before = sampler.sample()
                    start = time.perf_counter()
                    try:
                        observed = await run_pipeline(
                            adapter, samples / 32768.0, language=args.language
                        )
                    except Exception as error:
                        result.update(status="failed", error=f"{type(error).__name__}: {error}")
                    else:
                        result.update(
                            text=observed["text"], raw_text=observed["raw_text"], pipeline=observed
                        )
                        if observed["failures"]:
                            result["status"] = "recognition_failures"
                    result["elapsed_ms"] = (time.perf_counter() - start) * 1000
                    result["cpu_seconds"] = sampler.sample() - before
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    metadata["completed_rows"] = index
                    blocks = len(result.get("pipeline", {}).get("blocks", []))
                    print(
                        f"{tag} {index}/{len(rows)} {result['status']} blocks={blocks}", flush=True
                    )
        else:
            del audio
            from replay import replay

            manifest_name = replay_manifest_name(args.inputs, args.language, args.replay_channels)
            manifest_path = args.inputs / manifest_name
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metadata["replay_manifest"] = manifest_name
            metadata["replay_window_id"] = manifest["replay_window_id"]
            metadata["source_replay_window_id"] = manifest["replay_window_id"]
            metadata["source_wav_sha256"] = manifest["sha256"]
            metadata["replay_manifest_sha256"] = sha256(manifest_path)
            for variant in ("clean", "noise15"):
                audio_hash = manifest["sha256"][variant]
                if not audio_hash:
                    raise ValueError(f"Frozen replay WAV requires a pinned hash: {variant}")
                pcm = read_pcm(args.data_root / manifest["paths"][variant], audio_hash)
                replay_manifest = manifest
                if replay_frames is not None:
                    replay_manifest, pcm = slice_replay(manifest, pcm, replay_frames)
                    metadata["replay_window_id"] = replay_manifest["replay_window_id"]
                    metadata["replay_range_frames"] = replay_manifest["replay_range_frames"]
                summary = await replay(
                    adapter,
                    replay_manifest,
                    pcm,
                    ROOT,
                    variant,
                    args.output / f"{cell}-{variant}-replay.jsonl",
                    channels={"self-peer": ("self", "peer"), "peer": ("peer",)}.get(
                        args.replay_channels, ("self",)
                    ),
                )
                summary["actual_backend"] = metadata["actual_backend"]
                summary["source_wav_sha256"] = audio_hash
                summary["source_replay_window_id"] = manifest["replay_window_id"]
                if replay_frames is None:
                    summary["pcm_file_sha256"] = audio_hash
                else:
                    summary["replay_range_frames"] = replay_manifest["replay_range_frames"]
                if worker_profile:
                    summary["validated_runtime"] = metadata["validated_runtime"]
                summary["replay_manifest"] = manifest_name
                summary["replay_window_id"] = replay_manifest["replay_window_id"]
                summary["replay_manifest_sha256"] = metadata["replay_manifest_sha256"]
                save(args.output / f"{cell}-{variant}-replay-summary.json", summary)
                print(f"{cell} replay {variant}: {summary['counts']}", flush=True)
    except BaseException as error:
        metadata["run_error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        metadata["resources_before_close"] = sampler.snapshot(reset_phase=True)
        try:
            await adapter.close()
        except Exception as error:
            metadata["cleanup_status"] = "failed"
            metadata["cleanup_error"] = f"{type(error).__name__}: {error}"
            raise
        else:
            metadata["cleanup_status"] = "ok"
            metadata["cleanup"] = (
                "Owned backend closed. No settings/secrets/discovery/translation/TTS/network inference initialized."
            )
        finally:
            metadata["resources"] = sampler.close()
            metadata["utc_finished"] = datetime.datetime.now(datetime.UTC).isoformat()
            save(metadata_path, metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=BENCHMARK / "models.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--language")
    parser.add_argument(
        "--mode", choices=("download", "smoke", "primary", "replay", "long"), default="primary"
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--model-root", type=Path, default=BENCHMARK / "models")
    parser.add_argument("--app-model-root", type=Path, default=BENCHMARK / "models")
    parser.add_argument("--worker", type=Path)
    parser.add_argument(
        "--worker-python",
        type=Path,
        help="Python interpreter of the isolated worker environment (default: "
        "benchmarks/asr/<environment>/.venv/Scripts/python.exe)",
    )
    parser.add_argument(
        "--kanaria-worker",
        type=Path,
        help="Shipped Kanaria worker executable (default from the profile or build/kanaria_asr_worker)",
    )
    parser.add_argument("--inputs", type=Path, default=BENCHMARK / "inputs")
    parser.add_argument("--output", type=Path, default=BENCHMARK / "results")
    parser.add_argument("--hint-mode", choices=("none", "app", "reading"), default="none")
    parser.add_argument(
        "--hint-file",
        type=Path,
        help="Reading-aware hint JSON for app/reading modes (default: inputs/hints-ja-reading.json)",
    )
    parser.add_argument(
        "--device", default="auto", help="Vulkan device ID (default: first discovered)"
    )
    parser.add_argument(
        "--replay-channels",
        choices=("self", "self-mixed", "self-peer", "peer"),
        default="self",
        help="self: Self VAD on the language's single-speaker Self window when declared in "
        "sources.json (else the mixed window); self-mixed: Self VAD on the mixed window; "
        "self-peer: GPU mirror of the Self gate to two channels on the mixed window; "
        "peer: production Peer VAD + SmartTurn/deadline delivery on the mixed window",
    )
    parser.add_argument(
        "--replay-range",
        type=float,
        nargs=2,
        metavar=("START_S", "END_S"),
        help="Replay only this time range from the hash-checked frozen WAVs (end exclusive).",
    )
    parser.add_argument("--source", choices=("huggingface", "hf_mirror"))
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--timeout",
        type=float,
        default=60,
        help="Seconds for an inference row and isolated worker startup/decode.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.replay_range is not None:
        if args.mode != "replay":
            parser.error("--replay-range requires replay mode")
        try:
            replay_range_frames(args.replay_range)
        except ValueError as error:
            parser.error(str(error))
    if args.mode != "download" and args.data_root is None:
        parser.error("Inference requires an explicit --data-root")
    configs = json.loads(args.config.read_text(encoding="utf-8"))
    if args.mode == "download":
        from puripuly_heart.core.local_asr.local_stt_runtime_installer import (
            ensure_local_stt_installed,
        )

        config = model_config(configs["models"][args.model])
        if config["files"][0]["root"] != "app":
            downloaded = download_explicit(config, args)
            print(json.dumps(downloaded))
            return
        installed = asyncio.run(
            ensure_local_stt_installed(
                model_id=config["model_id"],
                model_root=args.app_model_root,
                preferred_source=args.source,
            )
        )
        print(json.dumps(installed.to_dict()))
        return
    if not args.language:
        parser.error("Inference requires --language")
    asyncio.run(execute(args, configs))


if __name__ == "__main__":
    main()
