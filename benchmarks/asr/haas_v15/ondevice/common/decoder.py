"""``decoder.bin``: the decoder (prediction network and joint) as plain float32 weights,
and greedy TDT decoding with them in NumPy (no PyTorch, no NeMo).

The decoder is small and runs once per emitted label, so the runtimes compute it
directly (NumPy here, Accelerate in Swift) instead of calling a model per step.

File layout, little-endian:

    header   "HKDA", then 12 uint32: version, layers, pred_hidden D, heads H,
             head_dim K, head_v_dim V, conv_size W, has_final_norm, joint_hidden J,
             vocab_size (the blank's id), n_durations, n_modes; then 2 float32: the
             LayerNorm / gated-RMSNorm epsilon and the q/k L2-norm epsilon
    embed    [vocab_size + 1, D]
    modes    [n_modes, D]         each mode's vector, the default mode's (zeros) first
    per layer:
        norm weight, bias          [D], [D]
        in_proj                    [2 HK + HV + 2 V + H, D]: the q, k, v, f_proj[0],
                                   g_proj[0] and b projections of the layer's input,
                                   stacked so one product gives them all
        q, k, v conv               [HK, W], [HK, W], [HV, W]
        f_proj[1]                  [HK, V]
        A_log, dt_bias             [H], [HK]
        g_proj[1] weight, bias     [HV, V], [HV]
        o_norm weight, o_proj      [V], [D, HV]
    final norm weight, bias        [D], [D]  (if has_final_norm)
    joint.pred weight, bias        [J, D], [J]
    joint output weight, bias      [vocab_size + 1 + n_durations, J], [...]

(HK = H * K, HV = H * V.) The math is ``ondevice.reference.kda``'s.

Greedy TDT decoding follows ``ondevice.reference.tdt`` (NeMo's label-looping decoder for
a batch of one); ``greedy_chunk`` is that loop for a stream decoded chunk by chunk.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DECODER_BIN_MAGIC = b"HKDA"
DECODER_BIN_VERSION = 1
DECODER_BIN_HEADER = "<4s12I2f"

# joint(t) -> (label, duration in frames) at frame t of the chunk
Joint = Callable[[int], tuple[int, int]]
# emit(label, t): feed an emitted label to the prediction network. A decoder that
# computes the joint at frame t in the same call returns its (label, duration).
Emit = Callable[[int, int], "tuple[int, int] | None"]


def greedy_chunk(
    frames: int,
    labels: list[int],
    joint: Joint,
    emit: Emit,
    *,
    blank_id: int,
    max_symbols: int | None,
    start: int = 0,
    first: tuple[int, int] | None = None,
) -> int:
    """Greedy TDT decoding of one chunk of `frames` encoder frames, appending the emitted
    labels to `labels`. `start` is the frame to begin at (what the previous chunk's last
    duration carried over) and `first` the joint's answer there, if already computed.
    Returns the next chunk's `start`.

    `joint` and `emit` give durations in frames, a blank's being at least 1. The rules
    are ``ondevice.reference.tdt``'s."""
    t = start
    last_time, repeats = -1, 0  # frame of the last emitted label, labels emitted there
    pending = first
    while t < frames:
        label_time = t
        token, duration = pending if pending is not None else joint(t)
        t += duration
        while token == blank_id and t < frames:
            label_time = t
            token, duration = joint(t)
            t += duration
        if token == blank_id:
            break  # t ran past the end
        labels.append(token)
        repeats = repeats + 1 if last_time == label_time else 1
        last_time = label_time
        if t < frames and max_symbols is not None and repeats >= max_symbols and last_time == t:
            t += 1
        pending = emit(token, min(t, frames - 1))
    return t - frames


def _f32(tensor) -> np.ndarray:
    """A PyTorch tensor (or an array) as float32 NumPy."""
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().float().numpy()
    return np.ascontiguousarray(tensor, dtype="<f4")


def save_decoder_weights(ref, path: Path) -> None:
    """Write ``decoder.bin`` for a reference model (``ondevice.reference``)."""
    from ondevice.reference.kda import NORM_EPS, QK_L2NORM_EPS

    net = ref.prednet
    s = net.layers[0].shape
    embed = _f32(net.embed.weight)
    modes = np.zeros((1, embed.shape[1]), dtype="<f4")
    if ref.mode_term is not None:
        modes = np.concatenate([modes, _f32(ref.mode_term)])

    with Path(path).open("wb") as f:
        f.write(
            struct.pack(
                DECODER_BIN_HEADER,
                DECODER_BIN_MAGIC,
                DECODER_BIN_VERSION,
                len(net.layers),
                int(embed.shape[1]),
                int(s.num_heads),
                int(s.head_dim),
                int(s.head_v_dim),
                int(s.conv_size),
                1 if net.final_norm is not None else 0,
                int(ref.joint_out.in_features),
                int(ref.blank_id),
                len(ref.durations),
                int(modes.shape[0]),
                float(NORM_EPS),
                float(QK_L2NORM_EPS),
            )
        )

        def write(*tensors) -> None:
            for tensor in tensors:
                f.write(_f32(tensor).tobytes())

        write(embed, modes)
        for norm, layer in zip(net.norms, net.layers, strict=True):
            write(norm.weight, norm.bias)
            write(  # in_proj, one matrix
                layer.q_proj.weight,
                layer.k_proj.weight,
                layer.v_proj.weight,
                layer.f_proj[0].weight,
                layer.g_proj[0].weight,
                layer.b_proj.weight,
            )
            write(
                layer.q_conv1d.weight.squeeze(1),
                layer.k_conv1d.weight.squeeze(1),
                layer.v_conv1d.weight.squeeze(1),
                layer.f_proj[1].weight,
                layer.A_log,
                layer.dt_bias,
                layer.g_proj[1].weight,
                layer.g_proj[1].bias,
                layer.o_norm.weight,
                layer.o_proj.weight,
            )
        if net.final_norm is not None:
            write(net.final_norm.weight, net.final_norm.bias)
        write(ref.joint_pred.weight, ref.joint_pred.bias)
        write(ref.joint_out.weight, ref.joint_out.bias)


@dataclass
class _KDALayer:
    norm_w: np.ndarray
    norm_b: np.ndarray
    in_proj: np.ndarray  # [2*HK + HV + 2*V + H, D]
    q_conv: np.ndarray  # [HK, W]
    k_conv: np.ndarray  # [HK, W]
    v_conv: np.ndarray  # [HV, W]
    f1: np.ndarray  # [HK, V]
    a_log: np.ndarray  # [H]
    dt_bias: np.ndarray  # [HK]
    g1: np.ndarray  # [HV, V]
    g1_bias: np.ndarray  # [HV]
    o_norm: np.ndarray  # [V]
    o_proj: np.ndarray  # [D, HV]


class NativeDecoderWeights:
    """The weights of a ``decoder.bin``."""

    def __init__(self, path: Path):
        raw = Path(path).read_bytes()
        header_size = struct.calcsize(DECODER_BIN_HEADER)
        if len(raw) < header_size:
            raise ValueError("decoder.bin is truncated")
        (
            magic,
            version,
            self.pred_layers,
            self.pred_hidden,
            self.kda_heads,
            self.kda_head_dim,
            self.kda_head_v_dim,
            self.kda_conv,
            has_final_norm,
            self.joint_hidden,
            self.vocab_size,
            self.n_durations,
            self.n_modes,
            self.norm_eps,
            self.qk_l2norm_eps,
        ) = struct.unpack_from(DECODER_BIN_HEADER, raw, 0)
        if magic != DECODER_BIN_MAGIC or version != DECODER_BIN_VERSION:
            raise ValueError(f"unsupported decoder.bin header ({magic!r}, v{version})")
        self.has_final_norm = bool(has_final_norm)
        buf = np.frombuffer(raw, dtype="<f4", offset=header_size)
        pos = 0

        def take(*shape: int) -> np.ndarray:
            nonlocal pos
            n = math.prod(shape)
            arr = np.ascontiguousarray(buf[pos : pos + n].reshape(shape), dtype=np.float32)
            pos += n
            return arr

        D = self.pred_hidden
        H, K, V, W = self.kda_heads, self.kda_head_dim, self.kda_head_v_dim, self.kda_conv
        HK, HV = H * K, H * V
        in_rows = 2 * HK + HV + 2 * V + H

        self.embed = take(self.vocab_size + 1, D)
        self.modes = take(self.n_modes, D)
        self.layers: list[_KDALayer] = []
        for _ in range(self.pred_layers):
            self.layers.append(
                _KDALayer(
                    norm_w=take(D),
                    norm_b=take(D),
                    in_proj=take(in_rows, D),
                    q_conv=take(HK, W),
                    k_conv=take(HK, W),
                    v_conv=take(HV, W),
                    f1=take(HK, V),
                    a_log=take(H),
                    dt_bias=take(HK),
                    g1=take(HV, V),
                    g1_bias=take(HV),
                    o_norm=take(V),
                    o_proj=take(D, HV),
                )
            )
        self.final_norm_w = take(D) if self.has_final_norm else None
        self.final_norm_b = take(D) if self.has_final_norm else None
        self.joint_pred_w = take(self.joint_hidden, D)
        self.joint_pred_b = take(self.joint_hidden)
        n_out = self.vocab_size + 1 + self.n_durations
        self.joint_out_w = take(n_out, self.joint_hidden)
        self.joint_out_b = take(n_out)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean()
    diff = x - mean
    rstd = np.float32(1.0 / math.sqrt(float(np.dot(diff, diff)) / x.size + eps))
    return diff * rstd * w + b


def _short_conv(x: np.ndarray, cache: np.ndarray, w: np.ndarray) -> np.ndarray:
    cache[:, :-1] = cache[:, 1:]
    cache[:, -1] = x
    return _silu((cache * w).sum(axis=1))


class NativeDecoderSession:
    """One stream's greedy TDT decoding with a ``decoder.bin``'s weights: the prediction
    network's state is kept between chunks.

    `mode` is the mode's index (0: the default mode). `boost`, a custom vocabulary's
    boosting tree, adds its bonus to the labels' scores wherever the joint picks a
    label: an object with ``ROOT`` (the start state) and ``advance(state) -> (bonus
    [vocab_size], next state [vocab_size])``."""

    def __init__(
        self,
        weights: NativeDecoderWeights,
        durations: Sequence[int],
        max_symbols: int | None,
        mode: int = 0,
        boost=None,
    ):
        self.w = weights
        self.durations = durations
        self.max_symbols = max_symbols
        self.blank_id = weights.vocab_size
        self.mode_vec = weights.modes[mode]
        self.boost = boost
        self.boost_state = boost.ROOT if boost is not None else 0
        self.time_jump = 0

        H, K, V, W = (
            weights.kda_heads,
            weights.kda_head_dim,
            weights.kda_head_v_dim,
            weights.kda_conv,
        )
        HK, HV = H * K, H * V
        self._conv_q = [np.zeros((HK, W), dtype=np.float32) for _ in range(weights.pred_layers)]
        self._conv_k = [np.zeros((HK, W), dtype=np.float32) for _ in range(weights.pred_layers)]
        self._conv_v = [np.zeros((HV, W), dtype=np.float32) for _ in range(weights.pred_layers)]
        self._memory = [np.zeros((H, K, V), dtype=np.float32) for _ in range(weights.pred_layers)]
        self._pred_proj = np.zeros(weights.joint_hidden, dtype=np.float32)
        self._advance(self.blank_id)

    def _kda_step(self, idx: int, x: np.ndarray) -> np.ndarray:
        w = self.w
        L = w.layers[idx]
        H, K, V = w.kda_heads, w.kda_head_dim, w.kda_head_v_dim
        HK, HV = H * K, H * V

        proj = L.in_proj @ x
        q = _short_conv(proj[:HK], self._conv_q[idx], L.q_conv).reshape(H, K)
        k = _short_conv(proj[HK : 2 * HK], self._conv_k[idx], L.k_conv).reshape(H, K)
        v = _short_conv(proj[2 * HK : 2 * HK + HV], self._conv_v[idx], L.v_conv).reshape(H, V)
        f0 = proj[2 * HK + HV : 2 * HK + HV + V]
        g0 = proj[2 * HK + HV + V : 2 * HK + HV + 2 * V]
        beta = _sigmoid(proj[2 * HK + HV + 2 * V :])  # [H]

        g = (L.f1 @ f0 + L.dt_bias).reshape(H, K)
        gate = _sigmoid(L.g1 @ g0 + L.g1_bias).reshape(H, V)

        scale = np.float32(1.0 / math.sqrt(K))
        q = q * (scale / np.sqrt((q * q).sum(axis=1, keepdims=True) + w.qk_l2norm_eps))
        k = k / np.sqrt((k * k).sum(axis=1, keepdims=True) + w.qk_l2norm_eps)
        a = np.exp(L.a_log)[:, None]  # [H, 1]
        decay = np.exp(-a * _softplus(g))  # [H, K]

        S = self._memory[idx]
        S *= decay[:, :, None]
        kS = (k[:, None, :] @ S)[:, 0, :]
        delta = (v - kS) * beta[:, None]
        S += k[:, :, None] * delta[:, None, :]
        o = (q[:, None, :] @ S)[:, 0, :]

        ms = (o * o).mean(axis=1, keepdims=True)
        rstd = np.float32(1.0) / np.sqrt(ms + np.float32(w.norm_eps))
        o = o * rstd * L.o_norm[None, :] * gate
        return L.o_proj @ o.reshape(HV)

    def _advance(self, label: int) -> None:
        w = self.w
        x = w.embed[label] + self.mode_vec
        for i, L in enumerate(w.layers):
            normed = _layer_norm(x, L.norm_w, L.norm_b, w.norm_eps)
            x = x + self._kda_step(i, normed)
        if w.has_final_norm:
            x = _layer_norm(x, w.final_norm_w, w.final_norm_b, w.norm_eps)
        self._pred_proj = w.joint_pred_w @ x + w.joint_pred_b

    def _joint(self, frame: np.ndarray) -> tuple[int, int]:
        w = self.w
        h = np.maximum(frame + self._pred_proj, np.float32(0.0))
        logits = w.joint_out_w @ h + w.joint_out_b
        n_labels = self.blank_id + 1
        token = int(np.argmax(logits[:n_labels]))
        if self.boost is not None and token != self.blank_id:
            bonus, _ = self.boost.advance(self.boost_state)
            token = int(np.argmax(logits[: self.blank_id] + bonus))
        dur_idx = int(np.argmax(logits[n_labels:]))
        duration = self.durations[dur_idx]
        if token == self.blank_id and duration == 0:
            duration = 1
        return token, duration

    def _emit(self, token: int, t: int) -> None:
        self._advance(token)
        if self.boost is not None:
            _, nxt = self.boost.advance(self.boost_state)
            self.boost_state = int(nxt[token])

    def decode_chunk(self, projected: np.ndarray, labels: list[int]) -> None:
        """Decode the encoder's ``encoded_projected`` [frames, joint_hidden] of the next
        chunk, appending the emitted labels to `labels`."""
        if projected.shape[0] <= 0:
            return
        self.time_jump = greedy_chunk(
            projected.shape[0],
            labels,
            lambda t: self._joint(projected[t]),
            self._emit,
            blank_id=self.blank_id,
            max_symbols=self.max_symbols,
            start=self.time_jump,
        )
