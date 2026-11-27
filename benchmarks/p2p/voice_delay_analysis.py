from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import soxr

CAPTURE_RATE = 48_000
ANALYSIS_RATE = 16_000
FRAME_MS = 10
_CAPTURE_FRAME = CAPTURE_RATE // 100
_FRAME = ANALYSIS_RATE // 100
_MAX_LAG = 3000 // FRAME_MS
_PEAK_EXCLUSION = 50 // FRAME_MS
_SPEECH_FLOOR = 10 ** (-30 / 20)
_PRE_ROLL = 2 * CAPTURE_RATE
_POST_ROLL = 3 * CAPTURE_RATE

Chunks = Sequence[tuple[int, np.ndarray]]


def _place_chunks(chunks: Chunks, origin_ns: int) -> list[tuple[int, np.ndarray]]:
    placed = []
    for arrival_ns, samples in chunks:
        last = ((int(arrival_ns) - origin_ns) * CAPTURE_RATE + 500_000_000) // 1_000_000_000
        placed.append((last + 1 - len(samples), samples))
    return placed


def _assemble(placed: list[tuple[int, np.ndarray]], length: int):
    signal = np.zeros(length, dtype=np.float32)
    coverage = np.zeros(length, dtype=np.uint8)
    previous_end = placed[0][0]
    max_gap = max_overlap = gaps = overlaps = 0
    for start, samples in placed:
        end = start + len(samples)
        delta = start - previous_end
        if delta > 0:
            max_gap = max(max_gap, delta)
            gaps += 1
        elif delta < 0:
            max_overlap = max(max_overlap, -delta)
            overlaps += 1
        signal[start:end] = samples
        coverage[start:end] = np.where(coverage[start:end] == 0, 1, 2)
        previous_end = end
    return signal, coverage == 1, {
        "gap_count": gaps,
        "overlap_count": overlaps,
        "max_gap_ms": max_gap * 1000 / CAPTURE_RATE,
        "max_overlap_ms": max_overlap * 1000 / CAPTURE_RATE,
    }


def _as_frames(signal: np.ndarray):
    samples = soxr.resample(signal, CAPTURE_RATE, ANALYSIS_RATE)
    rms = np.sqrt(np.mean(np.square(samples.reshape(-1, _FRAME), dtype=np.float64), axis=1))
    return samples, rms


def _speech(rms: np.ndarray) -> np.ndarray:
    peak = rms.max()
    return np.flatnonzero(rms >= _SPEECH_FLOOR * peak) if peak > 0 else np.empty(0, dtype=int)


def _spectral_shape(samples: np.ndarray) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, _FRAME), 3 * _FRAME)[
        ::_FRAME
    ]
    power = np.abs(np.fft.rfft(windows * np.hanning(3 * _FRAME))) ** 2
    edges = np.array([100, 250, 500, 1000, 2000, 4000, 6500]) * (3 * _FRAME) // ANALYSIS_RATE
    bands = np.add.reduceat(power, edges, axis=1)[:, :-1]
    log_bands = np.log(np.maximum(bands, max(np.finfo(float).tiny, bands.max() * 1e-5)))
    return log_bands - log_bands.mean(axis=1, keepdims=True)


def _clip_match(
    samples: np.ndarray,
    rms: np.ndarray,
    template: np.ndarray,
    template_rms: np.ndarray,
    active: np.ndarray,
) -> dict:
    colors = _spectral_shape(samples)
    centered = active[:, None] * (template - template[active].mean(axis=0))
    weight = active.astype(float)
    active_count = weight.sum()
    shape_product = np.zeros(len(rms) - len(template) + 1)
    shape_energy = np.zeros_like(shape_product)
    for signal, target in zip(colors.T, centered.T, strict=True):
        total = np.correlate(signal, weight, mode="valid")
        shape_product += np.correlate(signal, target, mode="valid")
        shape_energy += np.correlate(signal**2, weight, mode="valid") - total**2 / active_count
    shape_norm = np.sqrt(np.maximum(0.0, shape_energy) * np.sum(centered**2))
    shape_score = np.clip(shape_product / np.maximum(shape_norm, 1e-10), -1.0, 1.0)
    envelope_norm = np.sqrt(
        np.correlate(rms**2, np.ones(len(template_rms)), mode="valid") * np.sum(template_rms**2)
    )
    envelope_score = np.clip(
        np.correlate(rms, template_rms, mode="valid") / np.maximum(envelope_norm, 1e-30), 0.0, 1.0
    )
    hits = (shape_score >= 0.60) & (envelope_score >= 0.75)
    combined = shape_score * envelope_score
    start = int(np.argmax(np.where(hits, combined, -1.0) if hits.any() else combined))
    matched = bool(hits[start])
    peaks = np.r_[True, combined[1:] >= combined[:-1]] & np.r_[combined[:-1] > combined[1:], True]
    hits[max(0, start - _PEAK_EXCLUSION) : start + _PEAK_EXCLUSION + 1] = False
    return {
        "matched": matched,
        "spectral_score": float(shape_score[start]),
        "envelope_score": float(envelope_score[start]),
        "first_template_frame": start,
        "additional_match": bool(np.any(hits & peaks)),
    }


def _clip_window_issue(coverage: np.ndarray, speech: np.ndarray, start: int, size: int) -> str | None:
    end = start + size
    before = 200 // FRAME_MS
    after = 300 // FRAME_MS
    if speech[0] < start - before:
        if np.diff(np.r_[speech[speech < start], start]).max(initial=0) >= before:
            return "activity_outside_clip_window"
    if speech[-1] >= end + after:
        if np.diff(np.r_[end - 1, speech[speech >= end]]).max(initial=0) >= after:
            return "activity_outside_clip_window"
    window_start = min(start - before, int(speech[0]) - 3)
    window_end = max(end + after, int(speech[-1]) + 4)
    if window_start < 0 or window_end > len(coverage):
        return "clip_missing_boundary_coverage"
    quiet_before = coverage[window_start : speech[0]]
    quiet_after = coverage[speech[-1] + 1 : window_end]
    if min(quiet_before.mean(), quiet_after.mean()) < 0.80:
        return "clip_missing_boundary_coverage"
    during = coverage[window_start:window_end].ravel()
    missing_edges = np.flatnonzero(np.diff(np.r_[False, ~during, False]))
    longest_gap = max(missing_edges[1::2] - missing_edges[::2], default=0)
    if during.mean() < 0.80 or longest_gap > 20 * CAPTURE_RATE // 1000:
        return "clip_capture_discontinuity"
    return None


def analyze(reference: Chunks, listener: Chunks, stimulus: np.ndarray) -> dict:
    result = {
        "end_lag_ms": None,
        "onset_lag_ms": None,
        "xcorr_lag_ms": None,
        "xcorr_peak_ratio": None,
        "rejected": None,
        "flags": [],
        "clip_match": {},
        "route_isolation_verified": False,
    }
    if stimulus.ndim != 1 or not np.isfinite(stimulus).all() or len(stimulus) <= _PRE_ROLL + _POST_ROLL:
        return result | {"rejected": "invalid_stimulus"}
    streams = {
        "reference": [(ns, samples) for ns, samples in reference if len(samples)],
        "listener": [(ns, samples) for ns, samples in listener if len(samples)],
    }
    for route, chunks in streams.items():
        if not chunks:
            return result | {"rejected": f"{route}_no_capture"}
        if any(s.ndim != 1 or not np.isfinite(s).all() for _, s in chunks):
            return result | {"rejected": f"{route}_invalid_audio"}
        if any(ns < prev for (prev, _), (ns, _) in zip(chunks, chunks[1:])):
            return result | {"rejected": f"{route}_nonmonotonic_timestamps"}

    first_arrival_ns = min(int(chunks[0][0]) for chunks in streams.values())
    placed = {route: _place_chunks(chunks, first_arrival_ns) for route, chunks in streams.items()}
    first_sample = min(start for chunks in placed.values() for start, _ in chunks)
    last_sample = max(start + len(samples) for chunks in placed.values() for start, samples in chunks)
    length = last_sample - first_sample
    if length > len(stimulus) + 10 * CAPTURE_RATE:
        return result | {"rejected": "capture_span_incompatible_with_trial"}
    length += (-length) % _CAPTURE_FRAME

    stimulus = np.pad(stimulus, (0, (-len(stimulus)) % _CAPTURE_FRAME))
    template_samples, template_rms = _as_frames(stimulus)
    if not np.isfinite(template_rms).all():
        return result | {"rejected": "invalid_stimulus"}
    template_speech = _speech(template_rms)
    if not len(template_speech):
        return result | {"rejected": "stimulus_no_speech"}
    clip = slice(int(template_speech[0]), int(template_speech[-1]) + 1)
    template_rms = template_rms[clip]
    template = _spectral_shape(template_samples)[clip]
    active = template_rms >= 0.10 * template_rms.max()
    if active.sum() < 3:
        return result | {"rejected": "stimulus_insufficient_clip_features"}

    signals = {}
    result["capture_timing"] = {}
    for route, chunks in placed.items():
        audio, coverage, timing = _assemble(
            [(start - first_sample, samples) for start, samples in chunks], length
        )
        samples, rms = _as_frames(audio)
        if not np.isfinite(rms).all():
            return result | {"rejected": f"{route}_invalid_audio"}
        speech = _speech(rms)
        match = None
        issue = None
        if not len(speech):
            issue = "no_speech"
        elif len(rms) < len(template):
            issue = "clip_not_matched"
        else:
            match = _clip_match(samples, rms, template, template_rms, active)
            if not match["matched"]:
                issue = "clip_not_matched"
            elif match["additional_match"]:
                issue = "multiple_clip_matches"
            else:
                issue = _clip_window_issue(
                    coverage.reshape(-1, _CAPTURE_FRAME), speech, match["first_template_frame"], len(template)
                )
        if issue is not None and result["rejected"] is None:
            result["rejected"] = f"{route}_{issue}"
        if match is not None:
            match["issue"] = issue
        result["clip_match"][route] = match
        result["capture_timing"][route] = timing
        signals[route] = rms, speech

    ref_rms, ref_speech = signals["reference"]
    listen_rms, listen_speech = signals["listener"]
    if not len(ref_speech) or not len(listen_speech):
        return result
    result["end_lag_ms"] = int(listen_speech[-1] - ref_speech[-1]) * FRAME_MS
    result["onset_lag_ms"] = int(listen_speech[0] - ref_speech[0]) * FRAME_MS
    origin = len(ref_rms) - 1
    xcorr = np.correlate(listen_rms, ref_rms, mode="full")[origin : origin + _MAX_LAG + 1]
    lag = int(np.argmax(xcorr))
    alternatives = np.r_[xcorr[: max(0, lag - _PEAK_EXCLUSION)], xcorr[lag + _PEAK_EXCLUSION + 1 :]]
    runner_up = alternatives.max(initial=0.0)
    ratio = float(xcorr[lag] / runner_up) if runner_up > 0 else None
    result["xcorr_lag_ms"] = lag * FRAME_MS
    result["xcorr_peak_ratio"] = ratio
    if abs(result["end_lag_ms"] - result["xcorr_lag_ms"]) > 100:
        result["flags"].append("end_xcorr_disagreement")
    if not all(0 <= result[k] <= _MAX_LAG * FRAME_MS for k in ("onset_lag_ms", "end_lag_ms")):
        result["flags"].append("endpoint_outside_lag_window")
    ref_match = result["clip_match"]["reference"]
    listen_match = result["clip_match"]["listener"]
    if ref_match and listen_match and ref_match["matched"] and listen_match["matched"]:
        clip_lag = listen_match["first_template_frame"] - ref_match["first_template_frame"]
        result["clip_match"]["lag_ms"] = clip_lag * FRAME_MS
        if 0 <= clip_lag * FRAME_MS <= 20 and ref_match["issue"] is None and listen_match["issue"] is None:
            result["flags"].append("near_zero_lag_route_ambiguous")
        if result["rejected"] is None:
            if not 0 <= clip_lag <= _MAX_LAG:
                result["rejected"] = "clip_lag_outside_window"
            elif abs(clip_lag - lag) > _PEAK_EXCLUSION:
                result["rejected"] = "correlation_lag_does_not_match_clip"
    if result["rejected"] is None:
        if xcorr[lag] == 0:
            result["rejected"] = "no_correlation_peak"
        elif ratio is not None and ratio < 1.5:
            result["rejected"] = "ambiguous_correlation_peak"
    return result
