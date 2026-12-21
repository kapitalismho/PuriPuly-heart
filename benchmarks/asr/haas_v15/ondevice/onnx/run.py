"""Run a converted Haas ONNX model directory with ONNX Runtime (no PyTorch or NeMo needed).

    uv run --group ondevice python -m ondevice.onnx.run outputs/onnx/Haas-ja-v1.5-int8 audio.wav
    uv run --group ondevice python -m ondevice.onnx.run outputs/onnx/Haas-ja-v1.5-int8 audio.wav \\
        --stream --chunk 2 --right 8 --mode intended --word "Haas=ハース"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ondevice.common.decoder import NativeDecoderSession, NativeDecoderWeights
from ondevice.common.runtime import (
    FORMAT_VERSION,
    QUIET_WINDOW_SECONDS,
    SEARCH_SECONDS,
    STREAM_CHUNKS,
    MelConfig,
    MelFrontend,
    Tokenizer,
    check_voiceprint,
    split_at_quiet_points,
)
from ondevice.onnx.boosting import (
    BoostingTree,
    StreamGuard,
    TextEncoder,
    Vocabulary,
    choose,
    has_speech,
)
from ondevice.onnx.decoder import OrtDecoderSession

PROVIDER_MAP = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "qnn": "QNNExecutionProvider",
    "xnnpack": "XnnpackExecutionProvider",
}

DEFAULT_CHUNK_SECONDS = 30.0
MAX_CHUNK_SECONDS = 300.0


@dataclass
class Timings:
    frontend: float = 0.0
    encoder: float = 0.0
    decoder: float = 0.0


def _resolve_providers(provider: str) -> list[str]:
    avail = ort.get_available_providers()
    if provider == "auto":
        # Prefer GPU/NPU providers where available, except CoreMLExecutionProvider on macOS
        # (use ondevice/coreml for native Core ML; ORT CPU is faster for dynamic-shape models).
        preferred = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "QNNExecutionProvider",
            "XnnpackExecutionProvider",
            "CPUExecutionProvider",
        ]
        chosen = [p for p in preferred if p in avail]
        return chosen or ["CPUExecutionProvider"]
    key = provider.lower()
    ep = PROVIDER_MAP.get(key, provider)
    if ep not in avail:
        print(f"warning: {ep} is not available ({avail}); falling back to CPU", file=sys.stderr)
        return ["CPUExecutionProvider"]
    return [ep] if ep == "CPUExecutionProvider" else [ep, "CPUExecutionProvider"]


def _session_options(threads: int | None) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    n_threads = threads if (threads is not None and threads > 0) else min(10, os.cpu_count() or 4)
    opts.intra_op_num_threads = n_threads
    opts.inter_op_num_threads = 1
    return opts


def _make_streaming_masks(
    t_enc: int, left: int, chunk: int, right: int, offset: int, right_pad: int
) -> tuple[np.ndarray, np.ndarray | None]:
    t = np.arange(t_enc, dtype=np.int64)
    rem = offset % chunk
    c_start = ((t - rem) // chunk) * chunk + rem
    start = np.maximum(0, c_start - left)
    end = c_start + chunk - 1 + right
    j = t[None, :]
    allowed = (j >= start[:, None]) & (j <= end[:, None])
    attn_mask = np.where(allowed, np.float32(0.0), np.float32(-1e9))[None, None]  # [1, 1, T, T]
    if right_pad <= 0 or right >= right_pad:
        return attn_mask, None
    conv_mask = np.stack(
        [((t + o > end) & (t + o < t_enc)).astype(np.float32) for o in range(1, right_pad + 1)],
        axis=0,
    )[
        None
    ]  # [1, right_pad, T]
    return attn_mask, conv_mask


class OnnxStreamSession:
    """Live buffered streaming session matching ``haas_asr.streaming.StreamSession``.

    The session keeps only the audio it still needs (the left context onwards), and the
    tokens of everything it has decoded, so use one session per utterance or recording.
    """

    def __init__(
        self,
        transcriber: OnnxTranscriber,
        *,
        chunk: int | None = None,
        right: int | None = None,
        mode: str | None = None,
        speaker: np.ndarray | None = None,
        vocabulary: Vocabulary | None = None,
    ):
        sc = transcriber.config["streaming"]
        if sc is None:
            raise ValueError("this model has no unified streaming configuration")
        c = int(sc["chunk"]) if chunk is None else int(chunk)
        r = int(sc["right"]) if right is None else int(right)
        if c not in STREAM_CHUNKS:
            raise ValueError(f"chunk must be 1 or 2, got {c}")
        if not (min(sc["rights"]) <= r <= max(sc["rights"])):
            raise ValueError(
                f"right {r} is outside trained range {min(sc['rights'])}..{max(sc['rights'])}"
            )

        self.transcriber = transcriber
        self.left = int(sc["left"])
        self.chunk = c
        self.right = r
        self.conv_right_pad = int(sc["conv_right_pad"])
        self.sample_rate = int(transcriber.config["sample_rate"])
        self.per_frame = int(transcriber.config["mel"]["hop"]) * int(
            transcriber.config["subsampling"]
        )
        self.left_samples = self.left * self.per_frame
        self.chunk_samples = self.chunk * self.per_frame
        self.right_samples = self.right * self.per_frame
        self.min_samples = 2 * int(transcriber.config["mel"]["hop"])

        mode_idx = transcriber._mode_index(mode)
        self.speaker = (
            None
            if speaker is None
            else check_voiceprint(speaker, transcriber.config["speaker_embedding_dim"])
        )
        boost = transcriber._boosting_tree(vocabulary) if vocabulary else None
        self._plain_dec = transcriber._make_decoder_session(mode_idx, None)
        self._boost_dec = transcriber._make_decoder_session(mode_idx, boost) if boost else None
        self._guard = StreamGuard(vocabulary) if (vocabulary and boost) else None

        # Positions are in samples since the start of the session; `_audio` holds the
        # samples from `_base` on.
        self._audio = np.zeros(0, dtype=np.float32)
        self._base = 0
        self._received = 0
        self._decoded = 0
        self._heard = 0
        self._speech = False
        self._plain_ids: list[int] = []
        self._boost_ids: list[int] = []
        self.done = False
        self.timings = Timings()
        self._mask_cache: (
            tuple[tuple[int, int, int, int, int], tuple[np.ndarray, np.ndarray | None]] | None
        ) = None

    @property
    def latency_seconds(self) -> float:
        return (self.chunk_samples + self.right_samples) / self.sample_rate

    def push(self, samples: np.ndarray) -> None:
        if self.done:
            raise RuntimeError("the stream has ended")
        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size:
            self._audio = np.concatenate([self._audio, arr])
            self._received += arr.size

    def ready(self) -> bool:
        return (
            not self.done
            and self._received > self._decoded + self.chunk_samples + self.right_samples
        )

    def _masks(self, t_enc: int, offset: int) -> tuple[np.ndarray, np.ndarray | None]:
        key = (t_enc, self.left, self.chunk, self.right, offset)
        if self._mask_cache is not None and self._mask_cache[0] == key:
            return self._mask_cache[1]
        res = _make_streaming_masks(
            t_enc, self.left, self.chunk, self.right, offset, self.conv_right_pad
        )
        self._mask_cache = (key, res)
        return res

    def step(self, final: bool = False) -> bool:
        total = self._received
        end = self._decoded + self.chunk_samples + self.right_samples
        last = end >= total
        if self.done or total <= self._decoded or (last and not final):
            return False

        start = max(0, self._decoded - self.left_samples)
        stop = min(end, total)
        left_frames = (self._decoded - start) // self.per_frame

        if stop - start >= self.min_samples:
            t0 = time.perf_counter()
            mel = self.transcriber.frontend(self._audio[start - self._base : stop - self._base])
            self.timings.frontend += time.perf_counter() - t0

            t0 = time.perf_counter()
            use_fast = self.right >= self.conv_right_pad
            t_enc = mel.shape[1]
            for _ in range(int(round(np.log2(self.transcriber.config["subsampling"])))):
                t_enc = (t_enc - 1) // 2 + 1
            attn_blocked, conv_mask = self._masks(t_enc, left_frames)
            projected, enc_len = self.transcriber._run_stream_encoder(
                mel, attn_blocked, conv_mask, self.speaker, use_fast=use_fast
            )
            self.timings.encoder += time.perf_counter() - t0

            avail = max(0, enc_len - left_frames)
            to_decode = avail if last else min(self.chunk, avail)
            t0 = time.perf_counter()
            if to_decode > 0:
                chunk_proj = projected[left_frames : left_frames + to_decode]
                self._plain_dec.decode_chunk(chunk_proj, self._plain_ids)
                if self._boost_dec is not None:
                    self._boost_dec.decode_chunk(chunk_proj, self._boost_ids)
            if self._guard is not None:
                if not self._speech and stop > self._heard:
                    heard = self._audio[self._heard - self._base : stop - self._base]
                    self._speech = has_speech(heard, self.sample_rate)
                self._heard = max(self._heard, stop)
                ptxt = self.transcriber.tokenizer.text(self._plain_ids)
                btxt = self.transcriber.tokenizer.text(self._boost_ids)
                if last:
                    self._guard.finish(ptxt, btxt, self._speech)
                else:
                    self._guard.update(ptxt, btxt, self._speech)
            self.timings.decoder += time.perf_counter() - t0
        elif self._guard is not None and last:
            self._guard.finish(
                self.transcriber.tokenizer.text(self._plain_ids),
                self.transcriber.tokenizer.text(self._boost_ids),
                self._speech,
            )

        self._decoded = total if last else self._decoded + self.chunk_samples
        self.done = last
        # Later steps read from the left context of `_decoded` on; drop what is before it.
        keep = max(0, self._decoded - self.left_samples)
        if keep > self._base:
            self._audio = self._audio[keep - self._base :].copy()
            self._base = keep
        return True

    def flush(self) -> str:
        while self.step(final=True):
            pass
        self.done = True
        if self._guard is not None and self._decoded == 0:
            self._guard.finish("", "", False)
        return self.text

    @property
    def text(self) -> str:
        if self._guard is not None:
            return self._guard.text
        return self.transcriber.tokenizer.text(self._plain_ids)


class OnnxTranscriber:
    """Self-contained ONNX Runtime ASR pipeline (offline, long-form, focus, vocab, streaming)."""

    def __init__(
        self,
        directory: Path,
        *,
        provider: str = "auto",
        threads: int | None = None,
        decoder_backend: str = "native",
    ):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        if self.config.get("format") != FORMAT_VERSION:
            raise ValueError(f"unsupported model format {self.config.get('format')}")
        self.providers = _resolve_providers(provider)
        self._threads = threads
        self.decoder_backend = decoder_backend

        self.frontend = MelFrontend(self.directory, MelConfig(**self.config["mel"]))
        self.tokenizer = Tokenizer(self.directory, self.config["punctuation"])
        self.timings = Timings()

        opts = _session_options(threads)
        self._enc_sess: ort.InferenceSession | None = None
        self._stream_sess: ort.InferenceSession | None = None
        self._stream_fast_sess: ort.InferenceSession | None = None
        self._spk_sess: ort.InferenceSession | None = None

        if decoder_backend not in ("native", "onnx"):
            raise ValueError(f"decoder_backend must be 'native' or 'onnx', got {decoder_backend!r}")
        if decoder_backend == "native":
            bin_path = self.directory / "decoder.bin"
            if not bin_path.exists():
                raise FileNotFoundError(
                    f"missing {bin_path}; use decoder_backend='onnx' to decode with the ONNX graphs"
                )
            self._native_dec = NativeDecoderWeights(bin_path)
            self._dec_step_sess = None
            self._dec_joint_sess = None
        else:
            self._native_dec = None
            self._dec_step_sess = ort.InferenceSession(
                str(self.directory / "decoder_step.onnx"), opts, providers=["CPUExecutionProvider"]
            )
            self._dec_joint_sess = ort.InferenceSession(
                str(self.directory / "decoder_joint.onnx"), opts, providers=["CPUExecutionProvider"]
            )

        self._text_encoder: TextEncoder | None = None
        self._boost_cache: tuple[tuple[str, ...], float, BoostingTree] | None = None

    @property
    def modes(self) -> list[str]:
        return list(self.config["modes"])

    @property
    def supports_streaming(self) -> bool:
        return self.config["streaming"] is not None

    def _get_encoder(self) -> ort.InferenceSession:
        if self._enc_sess is None:
            self._enc_sess = ort.InferenceSession(
                str(self.directory / "encoder.onnx"),
                _session_options(self._threads),
                providers=self.providers,
            )
        return self._enc_sess

    def _get_stream_encoder(self, fast: bool) -> ort.InferenceSession:
        if fast:
            if self._stream_fast_sess is None:
                self._stream_fast_sess = ort.InferenceSession(
                    str(self.directory / "encoder_stream_fast.onnx"),
                    _session_options(self._threads),
                    providers=self.providers,
                )
            return self._stream_fast_sess
        if self._stream_sess is None:
            self._stream_sess = ort.InferenceSession(
                str(self.directory / "encoder_stream.onnx"),
                _session_options(self._threads),
                providers=self.providers,
            )
        return self._stream_sess

    def _speaker_feeds(self, speaker: np.ndarray | None) -> dict[str, np.ndarray]:
        dim = self.config["speaker_embedding_dim"]
        if dim is None:
            return {}
        if speaker is None:
            return {
                "speaker_embedding": np.zeros((1, dim), dtype=np.float32),
                "speaker_weight": np.zeros((1,), dtype=np.float32),
            }
        return {
            "speaker_embedding": speaker[None].astype(np.float32),
            "speaker_weight": np.ones((1,), dtype=np.float32),
        }

    def _run_encoder(self, mel: np.ndarray, speaker: np.ndarray | None) -> tuple[np.ndarray, int]:
        sess = self._get_encoder()
        feeds = {
            "mel": mel[None].astype(np.float32),
            **self._speaker_feeds(speaker),
        }
        projected, enc_len = sess.run(None, feeds)
        n = int(enc_len[0])
        return np.ascontiguousarray(projected[0, :n], dtype=np.float32), n

    def _run_stream_encoder(
        self,
        mel: np.ndarray,
        attn_mask: np.ndarray,
        conv_mask: np.ndarray | None,
        speaker: np.ndarray | None,
        *,
        use_fast: bool,
    ) -> tuple[np.ndarray, int]:
        sess = self._get_stream_encoder(fast=use_fast)
        feeds: dict[str, np.ndarray] = {
            "mel": mel[None].astype(np.float32),
            "attn_mask": attn_mask,
            **self._speaker_feeds(speaker),
        }
        if not use_fast:
            if conv_mask is None:
                pad = max(int(self.config["streaming"]["conv_right_pad"]), 1)
                conv_mask = np.zeros((1, pad, attn_mask.shape[2]), dtype=np.float32)
            feeds["conv_right_mask"] = conv_mask
        projected, enc_len = sess.run(None, feeds)
        n = int(enc_len[0])
        return np.ascontiguousarray(projected[0, :n], dtype=np.float32), n

    def _mode_index(self, mode: str | None) -> int:
        if mode is None:
            return 0
        modes = self.modes
        if mode not in modes:
            raise ValueError(f"unknown mode {mode!r}; available modes: {modes}")
        return modes.index(mode)

    def _boosting_tree(self, vocabulary: Vocabulary) -> BoostingTree:
        if (
            self._boost_cache is not None
            and self._boost_cache[0] == vocabulary.spellings
            and self._boost_cache[1] == vocabulary.alpha
        ):
            return self._boost_cache[2]
        if self._text_encoder is None:
            tok_path = self.directory / "tokenizer.json"
            if not tok_path.exists():
                raise FileNotFoundError(
                    f"missing {tok_path}: this model's tokenizer does not support a custom "
                    "vocabulary"
                )
            self._text_encoder = TextEncoder(tok_path)
        tree = BoostingTree(vocabulary, self._text_encoder)
        self._boost_cache = (vocabulary.spellings, vocabulary.alpha, tree)
        return tree

    def _make_decoder_session(self, mode_idx: int, boost: BoostingTree | None):
        if self._native_dec is not None:
            return NativeDecoderSession(
                self._native_dec,
                self.config["durations"],
                self.config["max_symbols"],
                mode=mode_idx,
                boost=boost,
            )
        return OrtDecoderSession(
            self._dec_step_sess,
            self._dec_joint_sess,
            self.config["state_size"],
            self.config["blank_id"],
            self.config["durations"],
            self.config["max_symbols"],
            mode=mode_idx,
            boost=boost,
        )

    def voiceprint(self, audio: np.ndarray) -> np.ndarray:
        """Compute unit-length speaker voiceprint from mono 16 kHz enrollment audio."""
        bounds = self.config["enrollment_seconds"]
        if bounds is None:
            raise ValueError("this model directory has no speaker network (speaker.onnx)")
        x = np.asarray(audio, dtype=np.float32).ravel()
        sr = int(self.config["sample_rate"])
        sec = x.size / sr
        if not (bounds[0] <= sec <= bounds[1]):
            raise ValueError(
                f"enrollment audio is {sec:.2f} s; expected {bounds[0]} to {bounds[1]} s"
            )
        if self._spk_sess is None:
            self._spk_sess = ort.InferenceSession(
                str(self.directory / "speaker.onnx"),
                _session_options(self._threads),
                providers=self.providers,
            )
        (vp,) = self._spk_sess.run(None, {"audio": x[None]})
        return np.ascontiguousarray(vp[0], dtype=np.float32)

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        mode: str | None = None,
        speaker: np.ndarray | None = None,
        vocabulary: Vocabulary | None = None,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    ) -> str:
        """Offline (and automatic long-form quiet-point chunked) transcription."""
        if not (0 < chunk_seconds <= MAX_CHUNK_SECONDS):
            raise ValueError(
                f"chunk_seconds must be in (0, {MAX_CHUNK_SECONDS}], got {chunk_seconds}"
            )
        x = np.asarray(audio, dtype=np.float32).ravel()
        mode_idx = self._mode_index(mode)
        vp = (
            None
            if speaker is None
            else check_voiceprint(speaker, self.config["speaker_embedding_dim"])
        )
        boost = self._boosting_tree(vocabulary) if vocabulary else None
        sr = int(self.config["sample_rate"])
        chunk_samples = int(chunk_seconds * sr)
        if x.size <= chunk_samples:
            ranges = [(0, x.size)]
        else:
            ranges = split_at_quiet_points(
                x, chunk_samples, int(SEARCH_SECONDS * sr), int(QUIET_WINDOW_SECONDS * sr)
            )
        texts: list[str] = []
        min_samples = 2 * int(self.config["mel"]["hop"])
        for a, b in ranges:
            if b - a < min_samples:
                continue
            piece = x[a:b]
            t0 = time.perf_counter()
            mel = self.frontend(piece)
            self.timings.frontend += time.perf_counter() - t0
            if mel.shape[1] == 0:
                continue
            t0 = time.perf_counter()
            projected, _ = self._run_encoder(mel, vp)
            self.timings.encoder += time.perf_counter() - t0
            t0 = time.perf_counter()
            plain_ids: list[int] = []
            self._make_decoder_session(mode_idx, None).decode_chunk(projected, plain_ids)
            plain = self.tokenizer.text(plain_ids)
            if boost is not None and vocabulary is not None:
                boost_ids: list[int] = []
                self._make_decoder_session(mode_idx, boost).decode_chunk(projected, boost_ids)
                texts.append(
                    choose(plain, self.tokenizer.text(boost_ids), vocabulary, has_speech(piece, sr))
                )
            else:
                texts.append(plain)
            self.timings.decoder += time.perf_counter() - t0
        return "".join(texts)

    def make_stream_session(
        self,
        *,
        chunk: int | None = None,
        right: int | None = None,
        mode: str | None = None,
        speaker: np.ndarray | None = None,
        vocabulary: Vocabulary | None = None,
    ) -> OnnxStreamSession:
        return OnnxStreamSession(
            self, chunk=chunk, right=right, mode=mode, speaker=speaker, vocabulary=vocabulary
        )

    def transcribe_streaming(
        self,
        audio: np.ndarray,
        *,
        chunk: int | None = None,
        right: int | None = None,
        mode: str | None = None,
        speaker: np.ndarray | None = None,
        vocabulary: Vocabulary | None = None,
    ) -> str:
        session = self.make_stream_session(
            chunk=chunk, right=right, mode=mode, speaker=speaker, vocabulary=vocabulary
        )
        session.push(audio)
        text = session.flush()
        self.timings.frontend += session.timings.frontend
        self.timings.encoder += session.timings.encoder
        self.timings.decoder += session.timings.decoder
        return text


def _load_audio(path: Path, sample_rate: int) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz audio, got {sr} Hz")
    return np.ascontiguousarray(data, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path, help="converted ONNX model directory")
    parser.add_argument("audio", type=Path, nargs="*", help="16 kHz audio files (WAV/FLAC/...)")
    parser.add_argument("--mode", help="output mode (default: model default)")
    parser.add_argument("--speaker", type=Path, help="unit-length raw float32 voiceprint")
    parser.add_argument("--enroll", type=Path, help="enrollment audio for target speaker")
    parser.add_argument("--save-voiceprint", type=Path, help="write enrolled voiceprint (.f32)")
    parser.add_argument(
        "--word", action="append", default=[], help='custom word, e.g. "Haas=ハース"'
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="boosting strength (default: auto by vocabulary size)",
    )
    parser.add_argument("--stream", action="store_true", help="buffered streaming transcription")
    parser.add_argument(
        "--chunk", type=int, help="streaming chunk in encoder frames (default: the model's)"
    )
    parser.add_argument(
        "--right",
        type=int,
        help="streaming right context in encoder frames (default: the model's)",
    )
    parser.add_argument(
        "--chunk-seconds", type=float, default=DEFAULT_CHUNK_SECONDS, help="long-form chunk seconds"
    )
    parser.add_argument(
        "--provider",
        default="auto",
        help="Execution Provider: auto, cpu, cuda, dml, coreml, openvino, qnn, xnnpack",
    )
    parser.add_argument(
        "-t", "--threads", type=int, help="CPU intra-op threads (default: min(10, cores))"
    )
    parser.add_argument(
        "--decoder", choices=("native", "onnx"), default="native", help="decoder backend"
    )
    parser.add_argument("--warmup", action="store_true", help="warm up on first clip before timing")
    parser.add_argument(
        "--timing", action="store_true", help="print load and RTFx timings on stderr"
    )
    args = parser.parse_args()
    if args.alpha is not None and (not math.isfinite(args.alpha) or args.alpha <= 0):
        parser.error("--alpha must be a positive number")

    if args.speaker and args.enroll:
        parser.error("give --speaker or --enroll, not both")
    if args.save_voiceprint and not args.enroll:
        parser.error("--save-voiceprint needs --enroll")
    if not args.audio and not args.save_voiceprint:
        parser.error("need at least one audio file (or --enroll with --save-voiceprint)")

    t_load = time.perf_counter()
    asr = OnnxTranscriber(
        args.model_dir,
        provider=args.provider,
        threads=args.threads,
        decoder_backend=args.decoder,
    )
    load_s = time.perf_counter() - t_load
    sr = int(asr.config["sample_rate"])

    speaker = None
    if args.speaker:
        speaker = np.fromfile(args.speaker, dtype="<f4")
    elif args.enroll:
        t0 = time.perf_counter()
        speaker = asr.voiceprint(_load_audio(args.enroll, sr))
        if args.timing:
            print(f"enrollment {time.perf_counter() - t0:.3f} s", file=sys.stderr)
        if args.save_voiceprint:
            speaker.astype("<f4").tofile(args.save_voiceprint)

    vocab = Vocabulary.parse(args.word, alpha=args.alpha) if args.word else None

    def run(wav: np.ndarray) -> str:
        if args.stream:
            return asr.transcribe_streaming(
                wav,
                chunk=args.chunk,
                right=args.right,
                mode=args.mode,
                speaker=speaker,
                vocabulary=vocab,
            )
        return asr.transcribe(
            wav,
            mode=args.mode,
            speaker=speaker,
            vocabulary=vocab,
            chunk_seconds=args.chunk_seconds,
        )

    if args.warmup and args.audio:
        run(_load_audio(args.audio[0], sr))
        asr.timings = Timings()

    audio_s = 0.0
    busy = 0.0
    for path in args.audio:
        wav = _load_audio(path, sr)
        t0 = time.perf_counter()
        text = run(wav)
        busy += time.perf_counter() - t0
        audio_s += wav.size / sr
        print(text if len(args.audio) == 1 else f"{path}\t{text}")

    if args.timing and args.audio:
        t = asr.timings
        print(
            f"load {load_s:.2f} s; {len(args.audio)} files, {audio_s:.1f} s in {busy:.3f} s: "
            f"RTFx {audio_s / busy:.1f} (providers: {asr.providers})",
            file=sys.stderr,
        )
        print(
            f"frontend {t.frontend:.3f} s, encoder {t.encoder:.3f} s, decoder {t.decoder:.3f} s",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
