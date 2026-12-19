"""Shared stdin/stdout framing for out-of-process benchmark ASR workers.

A worker announces one JSON ready line (or a fatal line) on stdout, then for each
request reads one JSON header line followed by little-endian float32 samples on
stdin and answers with one JSON line. A worker started with ``--await-hotwords``
first reads one JSON line ``{"type": "hotwords", "entries": [{surface, readings}]}``
before announcing readiness, matching the shipped Kanaria worker handshake.

A streaming worker also accepts ``stream_push`` and ``stream_finish`` requests whose
header carries an integer ``stream`` key: pushes feed samples to that open stream and
answer with its current text; a finish feeds any remaining samples, flushes and closes
the stream, and answers with its final text.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import sys
import time

import numpy as np

MAX_SAMPLES = 16000 * 600
THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def emit(value):
    sys.stdout.buffer.write((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def loaded_onnxruntime():
    """Identify the loaded ONNX Runtime binary, shared DLL or statically linked wheel extension."""
    if sys.platform != "win32":
        return None

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    buffer = ctypes.create_unicode_buffer(32768)

    handle = kernel32.GetModuleHandleW("onnxruntime.dll")
    if handle:
        kernel32.GetModuleFileNameW(handle, buffer, len(buffer))
        library = ctypes.WinDLL(buffer.value)

        class OrtApiBase(ctypes.Structure):
            _fields_ = [("GetApi", ctypes.c_void_p), ("GetVersionString", ctypes.c_void_p)]

        library.OrtGetApiBase.restype = ctypes.POINTER(OrtApiBase)
        version = ctypes.CFUNCTYPE(ctypes.c_char_p)(
            library.OrtGetApiBase().contents.GetVersionString
        )
        api_version = version().decode()
    else:
        handle = kernel32.GetModuleHandleW("onnxruntime_pybind11_state.pyd")
        if not handle:
            return None
        kernel32.GetModuleFileNameW(handle, buffer, len(buffer))
        api_version = importlib.metadata.version("onnxruntime")
    parts = buffer.value.replace("\\", "/").split("/")
    module = "/".join(
        parts[parts.index("site-packages") :] if "site-packages" in parts else parts[-1:]
    )
    return {"module": module, "api_version": api_version}


def thread_environment():
    return {name: os.environ.get(name) for name in THREAD_ENV_NAMES}


def read_hotwords_header(stream):
    line = stream.readline()
    if not line:
        raise ValueError("stdin closed before the hotwords header")
    try:
        value = json.loads(line)
    except ValueError as error:
        raise ValueError("invalid hotwords header") from error
    if (
        not isinstance(value, dict)
        or value.get("type") != "hotwords"
        or not isinstance(value.get("entries"), list)
    ):
        raise ValueError("invalid hotwords header")
    entries = []
    for entry in value["entries"]:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("surface"), str)
            or not entry["surface"].strip()
            or not isinstance(entry.get("readings"), list)
            or not all(isinstance(reading, str) for reading in entry["readings"])
        ):
            raise ValueError("invalid hotwords entry")
        entries.append({"surface": entry["surface"], "readings": list(entry["readings"])})
    return entries


REQUEST_TYPES = ("recognize", "stream_push", "stream_finish")


def serve(recognize, ready, *, await_hotwords=False, handle_hotwords=None, stream=None):
    """Pump framed requests until stdin closes.

    ``recognize(samples)`` and the optional ``stream.push(key, samples)`` /
    ``stream.finish(key, samples)`` return the text or a dict with ``text`` and extra
    response fields.
    """
    source = sys.stdin.buffer
    hotwords = None
    if await_hotwords:
        entries = read_hotwords_header(source)
        if handle_hotwords is None:
            raise ValueError("this worker has no recognition hint mechanism")
        hotwords = handle_hotwords(entries)
    payload = {
        "event": "ready",
        "protocol": 1,
        "pid": os.getpid(),
        "thread_environment": thread_environment(),
        **ready,
    }
    if hotwords is not None:
        payload["hotwords"] = hotwords
    emit(payload)
    while True:
        header = source.readline()
        if not header:
            return
        try:
            request = json.loads(header)
            if (
                not isinstance(request, dict)
                or request.get("type") not in REQUEST_TYPES
                or type(request.get("id")) is not int
                or type(request.get("samples")) is not int
                or request["samples"] < 0
                or (request["type"] != "recognize" and type(request.get("stream")) is not int)
            ):
                raise ValueError("invalid request header")
            if request["type"] != "recognize" and stream is None:
                raise ValueError("this worker does not stream")
        except ValueError as error:
            emit({"event": "fatal", "error": f"invalid request header: {error}"})
            raise SystemExit(1)
        count = request["samples"]
        payload_bytes = count * 4
        if count > MAX_SAMPLES:
            remaining = payload_bytes
            while remaining:
                chunk = source.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                remaining -= len(chunk)
            emit(
                {
                    "id": request["id"],
                    "status": "error",
                    "error": f"recognize request exceeds {MAX_SAMPLES} samples",
                    "recognize_ms": 0.0,
                }
            )
            continue
        data = source.read(payload_bytes)
        if len(data) != payload_bytes:
            emit({"event": "fatal", "error": "audio payload ended early"})
            raise SystemExit(1)
        samples = np.frombuffer(data, dtype="<f4").astype(np.float32)
        started = time.perf_counter()
        try:
            if request["type"] == "recognize":
                result = recognize(samples)
            elif request["type"] == "stream_push":
                result = stream.push(request["stream"], samples)
            else:
                result = stream.finish(request["stream"], samples)
        except Exception as error:  # noqa: BLE001 - reported to the benchmark client
            response = {"status": "error", "error": f"{type(error).__name__}: {error}"}
        else:
            response = {
                "status": "ok",
                **(result if isinstance(result, dict) else {"text": result}),
            }
        response.update(
            id=request["id"],
            recognize_ms=(time.perf_counter() - started) * 1000,
        )
        emit(response)
