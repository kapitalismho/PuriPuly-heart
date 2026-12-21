"""What a Python runner needs besides its models, in NumPy only (no PyTorch, no NeMo).

* ``MelFrontend``: NeMo's ``AudioToMelSpectrogramPreprocessor`` at inference (no dither):

  1. pre-emphasis y[n] = x[n] - preemph * x[n-1] (y[0] = x[0]);
  2. STFT with the model's window centred in the n_fft frame, the signal zero-padded by
     n_fft / 2 on both sides;
  3. power spectrum |X|^2, the mel filterbank, log(mel + log_guard);
  4. per-feature normalisation over the valid frames (samples // hop): mean, and standard
     deviation with N - 1 plus std_eps.

  The window and filterbank are the model's own (``mel_window.f32`` and
  ``mel_filterbank.f32`` in a converted model directory), since NeMo stores them in the
  model file.
* ``Tokenizer`` / ``detokenize``: label ids to text, as SentencePiece and NeMo write it.
* ``check_voiceprint``: haas_asr's rule for a voiceprint (unit length, used as given).
* ``split_at_quiet_points``: the cuts of long audio, as ``haas_asr.longform`` places them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The version of a converted model directory's layout (``format`` in config.json).
FORMAT_VERSION = 1

# How far from 1 a voiceprint's norm may be (haas_asr's rule).
UNIT_TOLERANCE = 1e-3

# Long audio is cut into chunks, each cut moved to the quietest QUIET_WINDOW_SECONDS
# within SEARCH_SECONDS of its target (haas_asr.longform's values). A runtime whose
# encoder has a longest input cuts chunks CHUNK_MARGIN_SECONDS shorter than it, so that
# a cut moved later still fits.
SEARCH_SECONDS = 2.0
QUIET_WINDOW_SECONDS = 0.1
CHUNK_MARGIN_SECONDS = 2.5

STREAM_CHUNKS = (1, 2)  # the streaming chunk sizes offered (haas_asr.streaming.CHUNKS)

WORD_START = "▁"  # SentencePiece's word-start mark
UNKNOWN_PIECE = "<unk>"
DEFAULT_CONTROL_PIECES = frozenset({"<s>", "</s>", "<pad>"})  # SentencePiece's names
UNKNOWN_TEXT = " ⁇ "  # what SentencePiece writes for an unknown piece
BYTE_PIECE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


# ---------------------------------------------------------------------------- frontend
@dataclass(frozen=True)
class MelConfig:
    """The ``mel`` section of config.json."""

    n_fft: int
    hop: int
    preemph: float
    log_guard: float
    std_eps: float
    n_mels: int

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class MelFrontend:
    """The log-mel frontend of a model directory (see the module docstring), in float32."""

    def __init__(self, directory: Path, config: MelConfig):
        n_bins = config.n_fft // 2 + 1
        window = np.fromfile(Path(directory) / "mel_window.f32", dtype="<f4")
        bank = np.fromfile(Path(directory) / "mel_filterbank.f32", dtype="<f4")
        self._set(window, bank.reshape(config.n_mels, n_bins), config)

    @classmethod
    def from_arrays(
        cls, window: np.ndarray, filterbank: np.ndarray, config: MelConfig
    ) -> MelFrontend:
        """From the model's window [win_length] and filterbank [n_mels, n_fft // 2 + 1]."""
        frontend = cls.__new__(cls)
        frontend._set(np.asarray(window), np.asarray(filterbank), config)
        return frontend

    def _set(self, window: np.ndarray, filterbank: np.ndarray, config: MelConfig) -> None:
        self.config = config
        self.model_window = window.astype(np.float32)
        padded = np.zeros(config.n_fft, dtype=np.float32)
        left = (config.n_fft - window.size) // 2
        padded[left : left + window.size] = window
        self.window = padded  # n_fft long: the model's window, centred
        self.filterbank = filterbank.astype(np.float32)

    def save(self, directory: Path) -> None:
        """Write ``mel_window.f32`` and ``mel_filterbank.f32``."""
        self.model_window.astype("<f4").tofile(Path(directory) / "mel_window.f32")
        self.filterbank.astype("<f4").tofile(Path(directory) / "mel_filterbank.f32")

    def valid_frames(self, samples: int) -> int:
        return samples // self.config.hop

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """Mono float32 audio [N] -> normalised log-mel features [n_mels, frames] float32."""
        x = np.asarray(audio, dtype=np.float32).ravel()
        frames = self.valid_frames(x.size)
        if frames == 0:
            return np.zeros((self.config.n_mels, 0), dtype=np.float32)
        n_fft, hop = self.config.n_fft, self.config.hop
        half = n_fft // 2

        sig = np.zeros(x.size + 2 * half, dtype=np.float32)
        sig[half] = x[0]
        if x.size > 1:
            sig[half + 1 : half + x.size] = x[1:] - self.config.preemph * x[:-1]

        # Strided view of [frames, n_fft] without copying
        stride = sig.strides[0]
        windowed = (
            np.lib.stride_tricks.as_strided(
                sig, shape=(frames, n_fft), strides=(hop * stride, stride)
            )
            * self.window
        )
        spec = np.fft.rfft(windowed, n=n_fft, axis=1)
        power = (spec.real.astype(np.float32) ** 2) + (spec.imag.astype(np.float32) ** 2)
        mel = self.filterbank @ power.T  # [n_mels, frames]
        mel = np.log(mel + np.float32(self.config.log_guard))

        # Per-feature normalisation in float64, as NeMo computes it.
        mel64 = mel.astype(np.float64)
        mean = mel64.mean(axis=1, keepdims=True)
        if frames > 1:
            std = np.sqrt(((mel64 - mean) ** 2).sum(axis=1, keepdims=True) / (frames - 1))
        else:
            std = np.zeros_like(mean)
        return ((mel64 - mean) / (std + self.config.std_eps)).astype(np.float32)


# ---------------------------------------------------------------------------- text
def decode_utf8(data: bytes) -> str:
    """UTF-8 with one U+FFFD per byte that does not start a valid character, as
    SentencePiece decodes byte pieces (Python's "replace" merges an invalid run)."""
    out, i = [], 0
    while i < len(data):
        lead = data[i]
        size = 1 if lead < 0x80 else 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
        try:
            out.append(data[i : i + size].decode("utf-8"))
            i += size
        except UnicodeDecodeError:
            out.append("�")
            i += 1
    return "".join(out)


def detokenize(pieces: list[str], punctuation, control=frozenset()) -> str:
    """SentencePiece decoding (the word-start mark is a space, a run of <0xNN> pieces is
    UTF-8 bytes, the pieces in `control` are not written), then NeMo's rule of no space
    before punctuation, stripped."""
    parts: list[str] = []
    run = bytearray()  # consecutive byte pieces; any other piece ends the run
    for piece in pieces:
        if match := BYTE_PIECE.fullmatch(piece):
            run.append(int(match.group(1), 16))
            continue
        if run:
            parts.append(decode_utf8(bytes(run)))
            run.clear()
        if piece == UNKNOWN_PIECE:
            parts.append(UNKNOWN_TEXT)
        elif piece not in control:
            parts.append(piece.replace(WORD_START, " "))
    parts.append(decode_utf8(bytes(run)))
    text = "".join(parts)
    kept = [
        c
        for i, c in enumerate(text)
        if not (c.isspace() and i + 1 < len(text) and text[i + 1] in punctuation)
    ]
    return "".join(kept).strip()


def control_pieces(directory: Path) -> frozenset[str]:
    """The tokenizer's control pieces (such as a sentence-start piece), which SentencePiece
    does not write: those ``tokenizer.json`` marks as control. A directory without that
    file (the converter writes it for the tokenizers it can describe) does not say what
    its pieces are, so SentencePiece's default control pieces are taken: ``<s>``,
    ``</s>`` and ``<pad>``."""
    path = Path(directory) / "tokenizer.json"
    if not path.is_file():
        return DEFAULT_CONTROL_PIECES
    pieces = json.loads(path.read_text(encoding="utf-8"))["pieces"]
    return frozenset(piece for piece, _, kind in pieces if kind == "control")


class Tokenizer:
    """Label ids to text for a model directory (``vocab.json``; see ``detokenize``)."""

    def __init__(self, directory: Path, punctuation: list[str]):
        directory = Path(directory)
        self.pieces: list[str] = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.punctuation = set(punctuation)
        self.control = control_pieces(directory)

    def text(self, ids: list[int]) -> str:
        return detokenize([self.pieces[i] for i in ids], self.punctuation, self.control)


# ---------------------------------------------------------------------------- speaker
def check_voiceprint(voiceprint, dim: int | None, tolerance: float = UNIT_TOLERANCE) -> np.ndarray:
    """`voiceprint` as a float32 vector if a model with `dim`-sized speaker conditioning
    (None: none) can take it: the right size and unit length. Raises ValueError otherwise;
    a voiceprint is never re-normalised."""
    if dim is None:
        raise ValueError("this model has no speaker conditioning")
    v = np.asarray(voiceprint, np.float32).reshape(-1)
    if v.size != dim:
        raise ValueError(f"a voiceprint has {dim} values, got {v.size}")
    norm = float(np.linalg.norm(v.astype(np.float64)))
    if not abs(norm - 1.0) <= tolerance:  # also refuses NaN
        raise ValueError(
            f"a voiceprint must be unit length (norm 1 within {tolerance}), got norm {norm:.6f}"
        )
    return v


# ---------------------------------------------------------------------------- long audio
def _quietest_window(audio: np.ndarray, window: int) -> int:
    """Offset of the `window`-sample span with the least energy (the same sums as
    ``haas_asr.longform``)."""
    hop = 160
    if window >= hop and window % hop == 0 and audio.size >= window:
        n_frames = audio.size // hop
        w_frames = window // hop
        if n_frames > w_frames:
            frames = np.ascontiguousarray(audio[: n_frames * hop], dtype=np.float32).reshape(
                n_frames, hop
            )
            frame_e = (frames * frames).sum(axis=1)
            energy = np.empty(n_frames + 1, dtype=np.float64)
            energy[0] = 0.0
            np.cumsum(frame_e, dtype=np.float64, out=energy[1:])
            return int(np.argmin(energy[w_frames:] - energy[:-w_frames])) * hop
    span = audio.astype(np.float64)
    energy = np.empty(span.size + 1, dtype=np.float64)
    energy[0] = 0.0
    np.cumsum(span * span, out=energy[1:])
    return int(np.argmin(energy[window:] - energy[:-window]))


def split_at_quiet_points(
    audio: np.ndarray, chunk: int, search: int, window: int
) -> list[tuple[int, int]]:
    """``(start, end)`` sample ranges that cover `audio` without gaps, in chunks of about
    `chunk` samples: each cut is at the centre of the quietest `window` samples within
    `search` samples of its target (as ``haas_asr.longform.split_at_quiet_points``)."""
    if chunk <= 0:
        raise ValueError(f"chunk size must be positive, got {chunk}")
    n = len(audio)
    bounds: list[tuple[int, int]] = []
    start = 0
    while n - start > chunk:
        target = start + chunk
        low = max(start + chunk // 2, target - search)
        high = min(n - window, target + search)
        cut = target
        if high > low:
            cut = low + _quietest_window(audio[low : high + window], window) + window // 2
        bounds.append((start, cut))
        start = cut
    if start < n:
        bounds.append((start, n))
    return bounds
