from __future__ import annotations

import json

import numpy as np
import pytest

from benchmarks.p2p.voice_delay_analysis import CAPTURE_RATE, analyze

_MS = CAPTURE_RATE // 1000
_CLOCK = 8_765_432_109_876_543_210
_BANDS = (145, 350, 750, 1500, 3000)
_LAGS = ("onset_lag_ms", "end_lag_ms", "xcorr_lag_ms")


def _stimulus(bands=_BANDS, *, periodic=False):
    audio = np.zeros(6800 * _MS, dtype=np.float32)
    times = (100, 400, 700, 1000, 1300) if periodic else (100, 383, 698, 907, 1433)
    widths = (40,) * 5 if periodic else (32, 57, 33, 46, 39)
    for center, width, band in zip(times, widths, bands, strict=True):
        start = (2000 + center) * _MS
        t = np.arange(width * _MS) / CAPTURE_RATE
        wave = np.sin(2 * np.pi * band * t) * np.hanning(len(t))
        audio[start : start + len(wave)] = 0.5 * wave
    return audio


def _chunks(audio, *, start_ms=0, block_ms=20, origin=_CLOCK, omit=(), skew_ppm=0):
    block = _MS * block_ms
    arrivals = []
    for i in range(0, len(audio), block):
        if i // block in omit:
            continue
        chunk = audio[i : i + block]
        last = i + len(chunk) - 1
        last_ns = round(last * 1e9 / CAPTURE_RATE * (1 + skew_ppm / 1e6))
        arrivals.append((origin + start_ms * 10**6 + last_ns, chunk))
    return arrivals


@pytest.mark.parametrize("delay", [0, 20, 230, 3000])
def test_recovers_common_clock_lags_with_different_capture_starts_and_blocks(delay):
    clip = _stimulus()
    reference = _chunks(np.pad(clip, (67 * _MS, 0)), start_ms=-67, block_ms=11)
    delayed = np.pad(clip * 0.13, (delay * _MS, 0))
    listener = _chunks(delayed[123 * _MS :], start_ms=123, block_ms=17)

    row = analyze(reference, listener, clip)

    assert row["rejected"] is None
    assert [row[name] for name in _LAGS] == [delay] * 3
    assert row["clip_match"]["lag_ms"] == delay
    assert row["clip_match"]["reference"]["issue"] is None
    assert row["clip_match"]["listener"]["issue"] is None
    assert row["route_isolation_verified"] is False
    assert ("near_zero_lag_route_ambiguous" in row["flags"]) == (delay <= 20)
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("offset", [-170, 3010])
def test_signed_template_check_rejects_out_of_range_not_clamped_lag(offset):
    clip = _stimulus()
    row = analyze(_chunks(clip), _chunks(clip, start_ms=offset), clip)

    assert row["rejected"] == "clip_lag_outside_window"
    assert row["clip_match"]["lag_ms"] == offset
    assert row["end_lag_ms"] == offset
    assert 0 <= row["xcorr_lag_ms"] <= 3000


def test_observes_small_rate_skew_without_changing_the_common_origin():
    clip = _stimulus()
    reference = _chunks(clip, block_ms=10)
    listener = _chunks(clip, start_ms=300, skew_ppm=750)

    row = analyze(reference, listener, clip)

    assert row["rejected"] is None
    assert row["capture_timing"]["listener"]["gap_count"] > 0
    assert all(abs(row[name] - 300) <= 10 for name in _LAGS)
    shifted = _chunks(clip, origin=_CLOCK + 10**14)
    assert analyze(reference, shifted, clip)["rejected"] == "capture_span_incompatible_with_trial"


def test_only_gaps_that_undermine_clip_timing_reject():
    clip = _stimulus()
    reference = _chunks(clip)
    during_clip = analyze(reference, _chunks(clip, start_ms=300, omit=(122, 123)), clip)
    in_padding = analyze(reference, _chunks(clip, start_ms=300, omit=(10, 11)), clip)

    assert during_clip["rejected"] == "listener_clip_capture_discontinuity"
    assert in_padding["rejected"] is None
    assert [in_padding[name] for name in _LAGS] == [300] * 3
    for row in (during_clip, in_padding):
        assert row["capture_timing"]["listener"]["gap_count"] == 1
        assert row["capture_timing"]["listener"]["max_gap_ms"] == 40


def test_incomplete_capture_cannot_establish_a_quiet_ending():
    clip = _stimulus()
    partial_listener = clip[: 3510 * _MS]
    row = analyze(_chunks(clip), _chunks(partial_listener, start_ms=240), clip)

    assert row["clip_match"]["listener"]["matched"]
    assert row["rejected"] == "listener_clip_missing_boundary_coverage"


@pytest.mark.parametrize("source", ["silence", "other_clip", "envelope_shaped_noise"])
def test_rejects_silence_and_other_signals_even_with_matching_energy_timing(source):
    clip = _stimulus()
    if source == "silence":
        listener = np.zeros_like(clip)
    elif source == "other_clip":
        listener = _stimulus(_BANDS[2:] + _BANDS[:2])
    else:
        frames = clip.reshape(-1, 10 * _MS)
        envelope = np.sqrt(np.mean(frames**2, axis=1))
        noise = np.random.default_rng(42).standard_normal(frames.shape, dtype=np.float32)
        listener = (noise * envelope[:, None]).ravel()

    row = analyze(_chunks(clip), _chunks(listener, start_ms=250), clip)

    if source == "silence":
        assert row["rejected"] == "listener_no_speech"
        assert all(row[name] is None for name in _LAGS)
    else:
        assert row["xcorr_lag_ms"] == 250
        assert row["rejected"] == "listener_clip_not_matched"
        assert not row["clip_match"]["listener"]["matched"]
    json.dumps(row, allow_nan=False)


def test_known_clip_agreement_does_not_override_ambiguous_envelopes():
    clip = _stimulus(periodic=True)
    row = analyze(_chunks(clip), _chunks(clip, start_ms=240), clip)

    assert row["rejected"] == "ambiguous_correlation_peak"
    assert [row[name] for name in _LAGS] == [240] * 3
    assert 1 < row["xcorr_peak_ratio"] < 1.5
    assert row["clip_match"]["reference"]["issue"] is None
    assert row["clip_match"]["listener"]["issue"] is None


def test_reference_replay_is_evidence_against_isolated_route():
    clip = _stimulus()
    shift = 2000 * _MS
    with_replay = np.pad(clip, (0, shift)) + 0.8 * np.pad(clip, (shift, 0))
    row = analyze(_chunks(with_replay), _chunks(clip, start_ms=300), clip)

    assert row["rejected"] == "reference_multiple_clip_matches"
    assert row["clip_match"]["reference"]["additional_match"]
    assert row["route_isolation_verified"] is False


def test_discrepant_ending_is_flagged_but_separate_late_audio_rejects():
    clip = _stimulus()
    reference = _chunks(clip)
    burst = np.sin(2 * np.pi * 900 * np.arange(30 * _MS) / CAPTURE_RATE) * 0.04

    with_tail = clip.copy()
    with_tail[3620 * _MS : 3650 * _MS] += burst
    tail = analyze(reference, _chunks(with_tail, start_ms=300), clip)
    assert tail["rejected"] is None
    assert tail["xcorr_lag_ms"] == 300
    assert tail["end_lag_ms"] - tail["xcorr_lag_ms"] > 100
    assert "end_xcorr_disagreement" in tail["flags"]

    after_silence = clip.copy()
    after_silence[4050 * _MS : 4080 * _MS] += burst
    noisy = analyze(reference, _chunks(after_silence, start_ms=300), clip)
    assert noisy["rejected"] == "listener_activity_outside_clip_window"
