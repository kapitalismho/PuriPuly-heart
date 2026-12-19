"""Isolated Haas-ja v1.5 ONNX worker for the ASR benchmark.

Uses the vendored Haas-ASR ondevice/onnx runner at commit
b4c7a4febb51c91ca8ec9d11e1851ae61022866c (Apache-2.0, see LICENSE).
Speaks the shared benchmark worker contract and maps startup hotwords to the
runner's Vocabulary with its upstream default alpha. With ``--stream`` it decodes
through the runner's buffered streaming session (OnnxStreamSession) at the model's
default chunk and right context instead of offline transcription.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from worker_server import emit, loaded_onnxruntime, serve  # noqa: E402

PUSH_SAMPLES = 512


class Streams:
    """Open streaming sessions keyed by the client's stream id."""

    def __init__(self, create):
        self.create = create
        self.sessions = {}

    def _advance(self, session, samples):
        if samples.size:
            session.push(samples)
        steps = []
        while session.ready():
            started = time.perf_counter()
            session.step()
            steps.append(time.perf_counter() - started)
        return steps

    def push(self, key, samples):
        session = self.sessions.get(key)
        if session is None:
            session = self.sessions[key] = self.create()
        steps = self._advance(session, samples)
        return {"text": session.text, "steps": len(steps), "step_ms": sum(steps) * 1000}

    def finish(self, key, samples):
        session = self.sessions.pop(key, None) or self.create()
        steps = self._advance(session, samples)
        started = time.perf_counter()
        text = session.flush()
        flush = time.perf_counter() - started
        return {
            "text": text,
            "steps": len(steps),
            "step_ms": sum(steps) * 1000,
            "flush_ms": flush * 1000,
        }


def stream_whole(session, samples, sample_rate):
    """Stream one clip in capture-sized pushes and model a 1x-paced timeline.

    Each step can start only once the audio it needs has arrived; the worker runs steps
    one at a time, so the modeled clock is max(clock, arrival) + measured step time.
    """
    clock = 0.0
    steps = []
    for start in range(0, samples.size, PUSH_SAMPLES):
        chunk = samples[start : start + PUSH_SAMPLES]
        session.push(chunk)
        arrival = (start + chunk.size) / sample_rate
        while session.ready():
            began = time.perf_counter()
            session.step()
            took = time.perf_counter() - began
            clock = max(clock, arrival) + took
            steps.append(took)
    end = samples.size / sample_rate
    began = time.perf_counter()
    text = session.flush()
    flush = time.perf_counter() - began
    clock = max(clock, end) + flush
    return {
        "text": text,
        "stream": {
            "steps": len(steps),
            "step_ms_p50": statistics.median(steps) * 1000 if steps else None,
            "step_ms_max": max(steps) * 1000 if steps else None,
            "compute_ms": (sum(steps) + flush) * 1000,
            "flush_ms": flush * 1000,
            "paced_final_latency_ms": (clock - end) * 1000,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--mode", choices=("verbatim",), default="verbatim")
    parser.add_argument("--await-hotwords", action="store_true")
    parser.add_argument("--stream", action="store_true")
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
        if not args.stream:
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
        if args.stream:
            probe = transcriber.make_stream_session(mode=args.mode)
            transcriber._get_stream_encoder(fast=probe.right >= probe.conv_right_pad)
            ready["streaming"] = {
                "left_frames": probe.left,
                "chunk_frames": probe.chunk,
                "right_frames": probe.right,
                "frame_ms": probe.per_frame * 1000 / config["sample_rate"],
                "algorithmic_latency_ms": probe.latency_seconds * 1000,
                "push_samples": PUSH_SAMPLES,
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

        def open_stream():
            return transcriber.make_stream_session(mode=args.mode, vocabulary=vocabulary)

        def recognize(samples):
            if args.stream:
                return stream_whole(open_stream(), samples, config["sample_rate"])
            return transcriber.transcribe(samples, mode=args.mode, vocabulary=vocabulary)

        serve(
            recognize,
            ready,
            await_hotwords=args.await_hotwords,
            handle_hotwords=handle_hotwords,
            stream=Streams(open_stream) if args.stream else None,
        )
    except Exception as error:
        emit({"event": "fatal", "error": f"{type(error).__name__}: {error}"})
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
