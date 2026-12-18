"""Isolated Haas-ja v1.5 ONNX worker for the ASR benchmark.

Uses the vendored Haas-ASR ondevice/onnx runner at commit
b4c7a4febb51c91ca8ec9d11e1851ae61022866c (Apache-2.0, see LICENSE).
Speaks the shared benchmark worker contract and maps startup hotwords to the
runner's Vocabulary with its upstream default alpha.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from worker_server import emit, loaded_onnxruntime, serve  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--mode", choices=("verbatim",), default="verbatim")
    parser.add_argument("--await-hotwords", action="store_true")
    args = parser.parse_args()
    try:
        from ondevice.onnx.boosting import Vocabulary
        from ondevice.onnx.run import OnnxTranscriber

        transcriber = OnnxTranscriber(
            Path(args.model_dir),
            provider="cpu",
            threads=args.threads,
            decoder_backend="native",
        )
        # Load the encoder graph (and external weights) before announcing readiness so
        # the resident worker owns the loaded runtime and cold start includes model load.
        transcriber._get_encoder()
        config = transcriber.config
        version = importlib.metadata.version("onnxruntime")
        packages = {
            name: importlib.metadata.version(name)
            for name in ("onnxruntime", "numpy", "soundfile")
        }
        ready = {
            "backend": f"Haas-ASR ondevice.onnx OnnxTranscriber CPU worker "
            f"(onnxruntime {version})",
            "engine": "Haas-ASR ondevice.onnx.run.OnnxTranscriber",
            "model": config["model"],
            "precision": config["precision"],
            "format": config["format"],
            "decoder": "native",
            "mode": args.mode,
            "sample_rate": config["sample_rate"],
            "mel_dim": config["mel"]["n_mels"],
            "packages": packages,
            "python": sys.version.split()[0],
            "threads": args.threads,
            "onnxruntime": loaded_onnxruntime(),
        }
        vocabulary = None

        def handle_hotwords(entries):
            nonlocal vocabulary
            words = {}
            rejected = 0
            for entry in entries:
                surface = entry["surface"].strip()
                if not surface:
                    rejected += 1
                    continue
                words[surface] = list(entry["readings"])
            vocabulary = Vocabulary(words)
            return {
                "accepted": len(vocabulary.words),
                "rejected": rejected,
                "alpha": vocabulary.alpha,
            }

        def recognize(samples):
            return transcriber.transcribe(samples, mode=args.mode, vocabulary=vocabulary)

        serve(
            recognize,
            ready,
            await_hotwords=args.await_hotwords,
            handle_hotwords=handle_hotwords,
        )
    except Exception as error:
        emit({"event": "fatal", "error": f"{type(error).__name__}: {error}"})
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
