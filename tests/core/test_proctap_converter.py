from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from puripuly_heart.core.audio.proctap_converter import AudioConverter, SampleFormat


def _converter() -> AudioConverter:
    return AudioConverter(
        src_rate=44100,
        src_channels=2,
        src_width=2,
        src_format=SampleFormat.INT16,
        dst_rate=48000,
        dst_channels=2,
        dst_width=4,
        dst_format=SampleFormat.FLOAT32,
        resample_quality="best",
    )


def test_fallback_audio_keeps_its_tone_across_ten_millisecond_chunks() -> None:
    seconds = np.arange(44100) / 44100
    left = np.sin(2 * np.pi * 440 * seconds) * 0.5
    right = np.sin(2 * np.pi * 1000 * seconds) * 0.25
    source = (np.stack([left, right], axis=1) * 32767).astype("<i2")
    converter = _converter()

    chunks = [
        np.frombuffer(converter.convert(source[start : start + 441].tobytes()), "<f4")
        for start in range(0, len(source), 441)
    ]
    output = np.concatenate(chunks).reshape(-1, 2)

    assert 0.95 * 48000 < len(output) <= 48000
    steady = output[4800:43200]
    time = np.arange(len(steady)) / 48000
    for channel, frequency, amplitude in ((0, 440, 0.5), (1, 1000, 0.25)):
        basis = np.stack(
            [np.sin(2 * np.pi * frequency * time), np.cos(2 * np.pi * frequency * time)], axis=1
        )
        fit, *_ = np.linalg.lstsq(basis, steady[:, channel], rcond=None)
        assert np.hypot(*fit) == pytest.approx(amplitude, rel=0.005)
        residual = steady[:, channel] - basis @ fit
        assert np.sqrt(np.mean(residual**2)) < amplitude * 0.001


def test_other_formats_are_refused() -> None:
    with pytest.raises(ValueError, match="unsupported process capture format"):
        AudioConverter(
            src_rate=44100,
            src_channels=1,
            src_width=2,
            src_format=SampleFormat.INT16,
            dst_rate=48000,
            dst_channels=2,
            dst_width=4,
            dst_format=SampleFormat.FLOAT32,
            resample_quality="best",
        )


@pytest.mark.skipif(sys.platform != "win32", reason="requires the pinned Windows ProcTap backend")
def test_the_capture_backend_uses_this_converter_without_scipy() -> None:
    script = """
import sys
sys.modules["scipy"] = None
from puripuly_heart.core.audio import proctap_converter, process_source
factory = process_source.ProcTapProcessAudioCaptureFactory()
try:
    factory.create(pid=0, on_data=lambda *_: None)
except Exception:
    pass
from proctap.backends import windows
assert windows.AudioConverter is proctap_converter.AudioConverter
assert not any(name.startswith("scipy.") for name in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "scipy" not in result.stderr
