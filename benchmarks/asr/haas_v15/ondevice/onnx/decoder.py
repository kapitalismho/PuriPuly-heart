"""Greedy TDT decoding with the decoder's ONNX graphs.

The runner's default decoder, ``ondevice.common.decoder.NativeDecoderSession``, computes
the small recurrent decoder directly in NumPy from ``decoder.bin``, with no ONNX Runtime
call per step. ``OrtDecoderSession`` here runs ``decoder_step.onnx`` and
``decoder_joint.onnx`` through ONNX Runtime instead, as a runtime that only runs ONNX
graphs would. Both decode with the same greedy TDT loop
(``ondevice.common.decoder.greedy_chunk``).
"""

from __future__ import annotations

import numpy as np

from ondevice.common.decoder import greedy_chunk


class OrtDecoderSession:
    """One stream's greedy TDT decoding with ``decoder_step.onnx`` (the prediction network
    after a label, then the joint at the next frame) and ``decoder_joint.onnx`` (the joint
    at another frame). `mode` and `boost` are as for ``NativeDecoderSession``."""

    def __init__(
        self,
        step_sess,
        joint_sess,
        state_size: int,
        blank_id: int,
        durations: list[int],
        max_symbols: int | None,
        mode: int = 0,
        boost=None,
    ):
        self.step_sess = step_sess
        self.joint_sess = joint_sess
        self.blank_id = blank_id
        self.durations = durations
        self.max_symbols = max_symbols
        self.mode_arr = np.array([mode], dtype=np.int32)
        self.boost = boost
        self.boost_state = boost.ROOT if boost is not None else 0
        self.time_jump = 0
        self.state = np.zeros((1, state_size), dtype=np.float32)
        self.pred_proj: np.ndarray | None = None

    def _pick(self, token_arr, dur_arr, label_logits: np.ndarray) -> tuple[int, int]:
        token = int(token_arr[0])
        if self.boost is not None and token != self.blank_id:
            bonus, _ = self.boost.advance(self.boost_state)
            token = int(np.argmax(label_logits[0, : self.blank_id] + bonus))
        duration = self.durations[int(dur_arr[0])]
        if token == self.blank_id and duration == 0:
            duration = 1
        return token, duration

    def _run_step(self, label: int, frame: np.ndarray) -> tuple[int, int]:
        self.pred_proj, self.state, token_arr, dur_arr, logits = self.step_sess.run(
            None,
            {
                "label": np.array([label], dtype=np.int32),
                "decoder_state": self.state,
                "mode": self.mode_arr,
                "encoded_projected": frame[None],
            },
        )
        return self._pick(token_arr, dur_arr, logits)

    def _run_joint(self, frame: np.ndarray) -> tuple[int, int]:
        token_arr, dur_arr, logits = self.joint_sess.run(
            None,
            {"encoded_projected": frame[None], "decoder_projected": self.pred_proj},
        )
        return self._pick(token_arr, dur_arr, logits)

    def decode_chunk(self, projected: np.ndarray, labels: list[int]) -> None:
        """Decode the encoder's ``encoded_projected`` [frames, joint_hidden] of the next
        chunk, appending the emitted labels to `labels`."""
        frames = projected.shape[0]
        if frames <= 0:
            return
        start, first = self.time_jump, None
        if self.pred_proj is None:  # the start step: the prediction network after the blank
            first = self._run_step(self.blank_id, projected[min(start, frames - 1)])

        def emit(token: int, t: int) -> tuple[int, int]:
            if self.boost is not None:
                _, nxt = self.boost.advance(self.boost_state)
                self.boost_state = int(nxt[token])
            return self._run_step(token, projected[t])

        self.time_jump = greedy_chunk(
            frames,
            labels,
            lambda t: self._run_joint(projected[t]),
            emit,
            blank_id=self.blank_id,
            max_symbols=self.max_symbols,
            start=start,
            first=first,
        )
