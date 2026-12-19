"""Isolated sherpa-onnx 2.0.4 worker for Parakeet Japanese (benchmark profile).

Speaks the shared benchmark worker contract (benchmarks/asr/worker_server.py).
The CTC runtime has no recognition-hint mechanism; pass no hotwords header.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from worker_server import emit, loaded_onnxruntime, serve  # noqa: E402


def create(args):
    import os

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
    import numpy as np

    stream = recognizer.create_stream()
    np.clip(samples, -1.0, 1.0, out=samples)
    stream.accept_waveform(16000, samples)
    recognizer.decode_stream(stream)
    return str(getattr(stream.result, "text", ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("nemo-ctc", "nemo-transducer"), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--feature-dim", type=int, required=True)
    parser.add_argument("--await-hotwords", action="store_true")
    args = parser.parse_args()
    try:
        recognizer, config = create(args)
        packages = {
            name: importlib.metadata.version(name)
            for name in ("sherpa-onnx", "sherpa-onnx-core", "numpy")
        }
        ready = {
            "backend": f"sherpa-onnx {packages['sherpa-onnx']} CPU worker",
            "engine": "sherpa-onnx offline_recognizer._Recognizer",
            "profile": args.profile,
            "packages": packages,
            "feature_dim": args.feature_dim,
            "decoding": config.decoding_method,
            "python": sys.version.split()[0],
            "threads": args.threads,
            "onnxruntime": loaded_onnxruntime(),
        }

        def handle_hotwords(entries):
            if entries:
                raise ValueError("sherpa-onnx Parakeet CTC has no recognition hint mechanism")
            return {"supported": False, "received": 0}

        serve(
            lambda samples: recognize(recognizer, samples),
            ready,
            await_hotwords=args.await_hotwords,
            handle_hotwords=handle_hotwords,
        )
    except Exception as error:
        emit({"event": "fatal", "error": f"{type(error).__name__}: {error}"})
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
