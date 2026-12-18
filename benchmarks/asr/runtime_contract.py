from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath

WORKER_PROTOCOL = 1
WORKER_ADAPTERS = ("worker",)
DYNAMIC_ACTIVATION_KEYS = frozenset({"event", "protocol", "pid", "launcher_pid", "load_ms"})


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


def _expect(actual, expected, label):
    if isinstance(expected, dict):
        _require(isinstance(actual, dict), f"{label}: expected an object")
        for key, value in expected.items():
            _require(key in actual, f"{label}: missing {key}")
            _expect(actual[key], value, f"{label}.{key}")
    else:
        _check(actual, expected, label)


def _fingerprint(config, activation, build, modules):
    profile = config["provenance"]
    runtime = profile["runtime"]
    worker = config["worker"]
    _check(activation.get("event"), "ready", "worker greeting")
    _check(activation.get("protocol"), WORKER_PROTOCOL, "worker protocol")
    _check(activation.get("threads"), worker["threads"], "worker threads")
    if "requested_threads" in activation:
        _check(activation["requested_threads"], worker["threads"], "worker requested threads")
    _expect(activation, profile.get("expected_activation", {}), "worker activation")
    native = {}
    for module in modules:
        name = PurePosixPath(module["file"]).name.lower()
        _require(name not in native, f"multiple mapped {name} libraries")
        native[name] = _file_content(module)
    reported = activation.get("onnxruntime")
    if not isinstance(reported, dict):
        reported = {}
    reported_module = reported.get("module")
    if reported_module is None:
        reported_module = "onnxruntime.dll"
    matches = [
        (module, content)
        for module, content in (
            (module, native.get(PurePosixPath(module["file"]).name.lower()))
            for module in modules
            if PurePosixPath(module["file"]).name.lower()
            == PurePosixPath(reported_module).name.lower()
        )
        if content is not None
    ]
    _require(bool(matches), f"reported ONNX Runtime module not mapped: {reported_module!r}")
    _require(len(matches) == 1, f"ambiguous mapped module {reported_module!r}")
    ort = matches[0][1]
    expected_hash = runtime.get("ort_binary_sha256") or runtime.get("ort_dll_sha256")
    _require(bool(expected_hash), "missing expected ONNX Runtime binary hash")
    _check(ort["sha256"], expected_hash, "loaded ONNX Runtime binary hash")
    reported_api = activation.get("ort_api_version")
    if reported_api is None:
        reported_api = reported.get("api_version")
    _check(reported_api, runtime["ort_api_version"], "loaded ORT API version")
    _require(isinstance(build, dict) and build, "missing worker build identity")
    build = {role: _file_content(item) for role, item in build.items()}
    reported = {
        key: value
        for key, value in activation.items()
        if key not in DYNAMIC_ACTIVATION_KEYS
    }
    encoded = json.dumps(
        {
            "protocol": WORKER_PROTOCOL,
            "threads": activation["threads"],
            "activation": reported,
            "native": native,
            "build": build,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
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
