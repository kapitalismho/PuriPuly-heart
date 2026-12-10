from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath

WORKER_PROTOCOL = 1
WORKER_ADAPTERS = ("kanaria", "sherpa-worker")


def _require(condition, reason):
    if not condition:
        raise ValueError(f"Invalid recognizer runtime: {reason}")


def _check(actual, expected, label):
    _require(actual == expected, f"{label}: expected {expected!r}, observed {actual!r}")


def _file_content(item):
    size, digest = item.get("bytes"), item.get("sha256")
    _require(type(size) is int and size > 0, "missing file size")
    _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "missing file hash")
    return {"bytes": size, "sha256": digest}


def _fingerprint(config, activation, build, modules):
    profile = config["provenance"]
    runtime = profile["runtime"]
    worker = config["worker"]
    _check(activation.get("event"), "ready", "worker greeting")
    _check(activation.get("protocol"), WORKER_PROTOCOL, "worker protocol")
    _check(activation.get("backend"), profile["actual_backend"], "backend")
    _check(activation.get("requested_threads"), worker["threads"], "worker threads")
    native = {}
    for module in modules:
        name = PurePosixPath(module["file"]).name.lower()
        _require(name not in native, f"multiple mapped {name} libraries")
        native[name] = _file_content(module)
    ort = native.get("onnxruntime.dll")
    _require(ort is not None, "ONNX Runtime DLL not mapped in the worker")
    identity = {
        "protocol": WORKER_PROTOCOL,
        "backend": activation["backend"],
        "threads": activation["requested_threads"],
        "native": native,
    }
    if config["adapter"] == "kanaria":
        _check(set(build), {"worker"}, "worker build roles")
        _check(
            activation.get("engine"),
            "parapper-models ReazonSpeechOrtAsrEngine::new_with_decoding",
            "worker engine",
        )
        _check(activation.get("parapper_commit"), profile["source"]["commit"], "Parapper commit")
        _check(activation.get("model"), "AsrModel::KanariaJaLocal", "worker model")
        _check(activation.get("precision"), "AsrPrecision::Int8Float32", "worker precision")
        _check(activation.get("ort_dylib_file"), "onnxruntime.dll", "ORT entry point library")
        decoder = {"strategy": profile["decoding"]["strategy"]}
        if "beam_size" in worker:
            decoder["beam_size"] = worker["beam_size"]
        _check(activation.get("decoding"), decoder, "Kanaria decoder")
        archive_dll, *others = config["runtime_archive"]["files"]
        _check(ort, _file_content(archive_dll), "loaded ORT DLL")
        for item in others:
            name = PurePosixPath(item["path"]).name.lower()
            if name in native:
                _check(native[name], _file_content(item), f"loaded {name}")
        identity["parapper_commit"] = activation["parapper_commit"]
        ort_version = activation.get("ort_api_version")
    else:
        _check(config["adapter"], "sherpa-worker", "isolated worker adapter")
        _check(set(build), {"script", "interpreter"}, "worker build roles")
        _check(activation.get("engine"), "sherpa-onnx offline_recognizer._Recognizer", "worker engine")
        _check(activation.get("profile"), worker["profile"], "sherpa profile")
        _check(activation.get("feature_dim"), worker["feature_dim"], "sherpa feature dimension")
        _check(activation.get("decoding"), "greedy_search", "sherpa decoder")
        _check(activation.get("packages"), runtime["packages"], "sherpa worker packages")
        _require(
            any(name.startswith("_sherpa_onnx") and name.endswith(".pyd") for name in native),
            "sherpa native extension not mapped in the worker",
        )
        _check(ort["sha256"], runtime["ort_dll_sha256"], "loaded bundled ORT DLL hash")
        reported_ort = activation.get("onnxruntime") or {}
        _check(
            reported_ort.get("module"),
            "site-packages/sherpa_onnx/lib/onnxruntime.dll",
            "ORT module",
        )
        ort_version = reported_ort.get("api_version")
        python = activation.get("python")
        _require(isinstance(python, str) and bool(python), "missing Python version")
        identity.update(packages=activation["packages"], python=python)
    _check(ort_version, runtime["ort_api_version"], "loaded ORT API version")
    identity.update(
        ort_api_version=ort_version,
        build={role: _file_content(item) for role, item in build.items()},
    )
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def runtime_evidence(config, activation, build, modules):
    return {
        "version": 1,
        "activation": activation,
        "build": build,
        "loaded_native_modules": modules,
        "fingerprint": _fingerprint(config, activation, build, modules),
    }


def validate_runtime_evidence(config, evidence) -> str:
    try:
        _check(evidence.get("version"), 1, "runtime evidence version")
        fingerprint = _fingerprint(
            config, evidence["activation"], evidence["build"], evidence["loaded_native_modules"]
        )
        _check(evidence.get("fingerprint"), fingerprint, "runtime fingerprint")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Invalid recognizer runtime: missing or malformed evidence") from error
    return fingerprint
