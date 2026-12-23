from __future__ import annotations

import numpy as np
import soxr


class SampleFormat:
    INT16 = "int16"
    FLOAT32 = "float32"


class AudioConverter:
    def __init__(
        self,
        *,
        src_rate: int,
        src_channels: int,
        src_width: int,
        src_format: str,
        dst_rate: int,
        dst_channels: int,
        dst_width: int,
        dst_format: str,
        resample_quality: str,
    ) -> None:
        if (
            src_format != SampleFormat.INT16
            or src_width != 2
            or dst_format != SampleFormat.FLOAT32
            or dst_width != 4
            or src_channels != dst_channels
        ):
            raise ValueError("unsupported process capture format")
        self._channels = src_channels
        self._stream = soxr.ResampleStream(
            src_rate, dst_rate, src_channels, dtype="float32", quality="HQ"
        )

    def convert(self, data: bytes) -> bytes:
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        return self._stream.resample_chunk(samples.reshape(-1, self._channels)).tobytes()
