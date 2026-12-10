"""Benchmark worker for the isolated sherpa-onnx 2.0.4 environment.

Protocol (shared with the Kanaria worker): one JSON ready/fatal line on stdout;
then, per request, a JSON header line ``{"id": int, "samples": int}`` on stdin
followed by ``samples`` little-endian float32 values, answered by one JSON line.
Stdin EOF ends the process.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import importlib.metadata
import json
import os
import sys
import time

import numpy as np

MAX_SAMPLES = 16000 * 600


def emit(value):
    sys.stdout.buffer.write((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def loaded_onnxruntime():
    if sys.platform != "win32":
        return None

    class OrtApiBase(ctypes.Structure):
        _fields_ = [("GetApi", ctypes.c_void_p), ("GetVersionString", ctypes.c_void_p)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    handle = kernel32.GetModuleHandleW("onnxruntime.dll")
    if not handle:
        return None
    buffer = ctypes.create_unicode_buffer(32768)
    kernel32.GetModuleFileNameW(handle, buffer, len(buffer))
    library = ctypes.WinDLL(buffer.value)
    library.OrtGetApiBase.restype = ctypes.POINTER(OrtApiBase)
    version = ctypes.CFUNCTYPE(ctypes.c_char_p)(library.OrtGetApiBase().contents.GetVersionString)
    parts = buffer.value.replace("\\", "/").split("/")
    module = "/".join(
        parts[parts.index("site-packages") :] if "site-packages" in parts else parts[-1:]
    )
    return {"module": module, "api_version": version().decode()}


def create(args):
    import sherpa_onnx

    recognizer_class = importlib.import_module("sherpa_onnx.offline_recognizer")._Recognizer
    directory = args.model_dir
    common = {
        "tokens": os.path.join(directory, "tokens.txt"),
        "num_threads": args.threads,
        "debug": False,
        "provider": "cpu",
    }
    if args.profile == "nemo-ctc":
        model = sherpa_onnx.OfflineModelConfig(
            nemo_ctc=sherpa_onnx.OfflineNemoEncDecCtcModelConfig(
                model=os.path.join(directory, "model.int8.onnx")
            ),
            **common,
        )
    else:
        model = sherpa_onnx.OfflineModelConfig(
            transducer=sherpa_onnx.OfflineTransducerModelConfig(
                encoder_filename=os.path.join(directory, "encoder.int8.onnx"),
                decoder_filename=os.path.join(directory, "decoder.int8.onnx"),
                joiner_filename=os.path.join(directory, "joiner.int8.onnx"),
            ),
            model_type="nemo_transducer",
            **common,
        )
    config = sherpa_onnx.OfflineRecognizerConfig(
        feat_config=sherpa_onnx.FeatureExtractorConfig(
            sampling_rate=16000, feature_dim=args.feature_dim
        ),
        model_config=model,
        decoding_method="greedy_search",
    )
    return recognizer_class(config), config


def recognize(recognizer, samples):
    stream = recognizer.create_stream()
    np.clip(samples, -1.0, 1.0, out=samples)
    stream.accept_waveform(16000, samples)
    recognizer.decode_stream(stream)
    return str(getattr(stream.result, "text", ""))


def serve(args):
    started = time.perf_counter()
    recognizer, config = create(args)
    load_ms = (time.perf_counter() - started) * 1000
    packages = {
        name: importlib.metadata.version(name)
        for name in ("sherpa-onnx", "sherpa-onnx-core", "numpy")
    }
    emit(
        {
            "event": "ready",
            "protocol": 1,
            "pid": os.getpid(),
            "load_ms": load_ms,
            "backend": f"sherpa-onnx {packages['sherpa-onnx']} CPU worker",
            "engine": "sherpa-onnx offline_recognizer._Recognizer",
            "profile": args.profile,
            "packages": packages,
            "feature_dim": args.feature_dim,
            "decoding": config.decoding_method,
            "python": sys.version.split()[0],
            "requested_threads": args.threads,
            "recognizer_config": str(config),
            "onnxruntime": loaded_onnxruntime(),
        }
    )
    stdin = sys.stdin.buffer
    while True:
        header = stdin.readline()
        if not header:
            return
        request = json.loads(header)
        count = int(request["samples"])
        if count > MAX_SAMPLES:
            raise ValueError(f"request {request['id']} exceeds {MAX_SAMPLES} samples")
        payload = stdin.read(count * 4)
        if len(payload) != count * 4:
            raise EOFError("audio payload ended early")
        samples = np.frombuffer(payload, dtype="<f4").astype(np.float32)
        started = time.perf_counter()
        try:
            text = recognize(recognizer, samples)
        except Exception as error:
            response = {"status": "error", "error": f"{type(error).__name__}: {error}"}
        else:
            response = {"status": "ok", "text": text}
        response.update(id=request["id"], recognize_ms=(time.perf_counter() - started) * 1000)
        emit(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("nemo-ctc", "nemo-transducer"), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--feature-dim", type=int, required=True)
    args = parser.parse_args()
    try:
        serve(args)
    except Exception as error:
        emit({"event": "fatal", "error": f"{type(error).__name__}: {error}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
