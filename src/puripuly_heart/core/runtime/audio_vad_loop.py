from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import sys
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import replace

import numpy as np

from puripuly_heart.core.audio.format import (
    AudioCaptureSpan,
    AudioFrameF32,
    float32_to_pcm16le_bytes,
    reshape_audio_samples_f32,
)
from puripuly_heart.core.audio.gate import DirectCaptureGate, VrcMicAudioGate
from puripuly_heart.core.audio.listen_delivery import ListenDeliveryController
from puripuly_heart.core.audio.ownership import CaptureStreamInput, PeerAudioSegmentLedger
from puripuly_heart.core.audio.smart_turn import SmartTurnInferenceOwner
from puripuly_heart.core.audio.source import AudioSource
from puripuly_heart.core.audio.streaming_resampler import CaptureMappedStreamingResampler
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.peer_sharing.recovery import PeerRecoveryAudio
from puripuly_heart.core.runtime.direct_voice_capture import DirectVoiceCapture
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart, VadGating
from puripuly_heart.core.vad.sink import VadEventSink

logger = logging.getLogger(__name__)


def _capture_prefix(
    ranges: list[AudioCaptureSpan],
    sample_count: int,
) -> tuple[AudioCaptureSpan, ...]:
    remaining = sample_count
    selected: list[AudioCaptureSpan] = []
    while remaining > 0 and ranges:
        item = ranges[0]
        item_count = item.normalized_sample_count
        if item_count <= remaining:
            selected.append(item)
            ranges.pop(0)
            remaining -= item_count
            continue
        start = item.normalized_start_sample
        end = item.normalized_end_sample
        if start is None or end is None:
            raise ValueError("normalized capture range is missing")
        split = start + remaining
        selected.append(item.slice_normalized(start, split))
        ranges[0] = item.slice_normalized(split, end)
        remaining = 0
    return tuple(selected)


def _stream_onset_context(
    onset: tuple[np.ndarray, tuple[AudioCaptureSpan, ...]] | None,
    capture: tuple[AudioCaptureSpan, ...],
    source_floor: int,
) -> tuple[np.ndarray | None, tuple[AudioCaptureSpan, ...]]:
    if onset is None or not capture:
        return None, ()
    samples, ranges = onset
    cursor = capture[0].normalized_start_sample
    if cursor is None:
        return None, ()
    selected: list[AudioCaptureSpan] = []
    count = 0
    for span in reversed(ranges):
        start, end = span.normalized_start_sample, span.normalized_end_sample
        if (
            span.capture_epoch != capture[0].capture_epoch
            or start is None
            or end != cursor
            or end <= source_floor
        ):
            break
        left = max(start, source_floor)
        selected.append(span if left == start else span.slice_normalized(left, end))
        count += end - left
        cursor = left
        if left != start or span.discontinuity_before is not None:
            break
    if not count or count > samples.size:
        return None, ()
    selected.reverse()
    return samples[-count:], tuple(selected)


def _terminal_reason(source: object) -> str | None:
    current = source
    for _ in range(4):
        reason = getattr(current, "terminal_reason", None)
        if isinstance(reason, str):
            return reason
        current = getattr(current, "source", None)
        if current is None:
            return None
    return None


def _terminal_discarded_capture(source: object) -> tuple[AudioCaptureSpan, ...]:
    current = source
    for _ in range(4):
        discarded = getattr(current, "terminal_discarded_capture", None)
        if isinstance(discarded, tuple):
            return discarded
        current = getattr(current, "source", None)
        if current is None:
            return ()
    return ()


async def _frames_with_progress(
    source: AudioSource,
    *,
    channel_label: str,
    log_basic: Callable[[str], object] | None,
    monotonic_clock: Callable[[], float],
    no_frame_timeout_s: float,
    on_source_end: Callable[[], None] | None = None,
) -> AsyncIterator[AudioFrameF32]:
    if log_basic is None:
        async for frame in source.frames():
            yield frame
        return

    last_frame_at = monotonic_clock()
    no_frames_reported = False
    finished = asyncio.Event()

    def emit(message: str) -> None:
        with contextlib.suppress(Exception):
            log_basic(message)

    async def monitor() -> None:
        nonlocal no_frames_reported
        while not finished.is_set():
            try:
                await asyncio.wait_for(finished.wait(), timeout=no_frame_timeout_s)
            except asyncio.TimeoutError:
                age_s = max(0.0, monotonic_clock() - last_frame_at)
                if age_s >= no_frame_timeout_s and not no_frames_reported:
                    no_frames_reported = True
                    emit(
                        f"[Capture] progress channel={channel_label} "
                        f"state=no_frames wait_ms={int(age_s * 1000)}"
                    )

    monitor_task = asyncio.create_task(
        monitor(),
        name=f"capture-progress:{channel_label}",
    )
    try:
        async for frame in source.frames():
            last_frame_at = monotonic_clock()
            if no_frames_reported:
                no_frames_reported = False
                emit(f"[Capture] progress channel={channel_label} state=frames_resumed")
            yield frame
    finally:
        if on_source_end is not None:
            on_source_end()
        finished.set()
        await monitor_task


async def run_audio_vad_loop(
    *,
    source: AudioSource,
    vad: VadGating,
    sink: VadEventSink | None,
    target_sample_rate_hz: int,
    audio_gate: VrcMicAudioGate | None = None,
    channel_label: str = "self",
    log_basic: Callable[[str], object] | None = None,
    segment_ledger: PeerAudioSegmentLedger | None = None,
    monotonic_clock: Callable[[], float] = time.monotonic,
    smart_turn_owner: SmartTurnInferenceOwner | None = None,
    peer_diagnostic_interval_audio_ms: float = 10_000.0,
    no_frame_timeout_s: float = 10.0,
    direct_voice: DirectVoiceCapture | None = None,
    direct_capture_gate: DirectCaptureGate | None = None,
) -> None:
    chunk_samples = vad.chunk_samples
    empty_buffer = np.empty((0,), dtype=np.float32)
    buffer = empty_buffer
    capture_buffer: list[AudioCaptureSpan] = []
    normalizer: CaptureMappedStreamingResampler | None = None
    source_format: tuple[int, int] | None = None
    synthetic_source_next_sample = 0
    last_capture_epoch: int | None = None
    synthetic_sequence = 0
    delivery_controller: ListenDeliveryController | None = None
    direct_started = False
    direct_speech = False
    gate_stream_blocked = False
    stream_context_scope: tuple[object, ...] | None = None
    stream_context_floor = 0
    peer_diagnostics = sink is not None and channel_label.lower() == "peer"
    sharing: PeerRecoveryAudio | None = getattr(sink, "sharing_audio", None)
    sharing_boundary = sharing.boundary if sharing is not None else 0
    leading_quiet_chunks = 0
    window_samples = 0
    window_square_sum = 0.0
    window_max_probability: float | None = None
    window_threshold_min: float | None = None
    window_threshold_max: float | None = None
    window_threshold_hits = 0
    window_discarded = 0
    window_max_discarded_chunks = 0
    window_committed = 0
    window_rollovers = 0
    window_generation = getattr(vad, "diagnostic_generation", None)
    last_discarded_count = getattr(vad, "discarded_candidate_count", 0)
    window_settings: tuple[float | None, float | None, int | str, int | str] | None = None

    def _score(value: float | None) -> str:
        return "unknown" if value is None else f"{value:.4f}"

    def _flush_peer_window(reason: str) -> None:
        nonlocal window_samples, window_square_sum, window_max_probability
        nonlocal window_threshold_min, window_threshold_max, window_threshold_hits
        nonlocal window_discarded, window_max_discarded_chunks, window_committed
        nonlocal window_rollovers, window_generation, last_discarded_count
        nonlocal window_settings
        if not peer_diagnostics:
            return
        discarded_count = getattr(vad, "discarded_candidate_count", last_discarded_count)
        if discarded_count > last_discarded_count:
            window_discarded += discarded_count - last_discarded_count
            window_max_discarded_chunks = max(
                window_max_discarded_chunks,
                getattr(vad, "last_discarded_candidate_chunks", 0),
            )
            last_discarded_count = discarded_count
        if window_samples or window_discarded:
            rms = math.sqrt(window_square_sum / window_samples) if window_samples else 0.0
            chunk_ms = chunk_samples * 1000.0 / target_sample_rate_hz
            with contextlib.suppress(Exception):
                logger.info(
                    "[VAD] window channel=peer reason=%s generation=%s observed_audio_ms=%d "
                    "input_rms=%.5f max_probability=%s threshold_min=%s threshold_max=%s "
                    "threshold_hits=%d candidate_discarded=%d candidate_max_run_ms=%.1f "
                    "candidate_pending_chunks=%s committed=%d rollovers=%d "
                    "onset_threshold=%s continuation_threshold=%s "
                    "start_debounce_chunks=%s start_commit_chunks=%s",
                    reason,
                    window_generation if window_generation is not None else "unknown",
                    round(window_samples * 1000.0 / target_sample_rate_hz),
                    rms,
                    _score(window_max_probability),
                    _score(window_threshold_min),
                    _score(window_threshold_max),
                    window_threshold_hits,
                    window_discarded,
                    window_max_discarded_chunks * chunk_ms,
                    getattr(vad, "pending_candidate_chunks", "unknown"),
                    window_committed,
                    window_rollovers,
                    _score(window_settings[0] if window_settings else None),
                    _score(window_settings[1] if window_settings else None),
                    window_settings[2] if window_settings else "unknown",
                    window_settings[3] if window_settings else "unknown",
                )
        window_samples = 0
        window_square_sum = 0.0
        window_max_probability = None
        window_threshold_min = None
        window_threshold_max = None
        window_threshold_hits = 0
        window_discarded = 0
        window_max_discarded_chunks = 0
        window_committed = 0
        window_rollovers = 0
        window_generation = getattr(vad, "diagnostic_generation", None)
        window_settings = None

    def _close_direct_gate() -> None:
        nonlocal buffer, normalizer, direct_speech
        assert direct_voice is not None
        buffer = empty_buffer
        normalizer = None
        direct_speech = False
        vad.reset()
        direct_voice.gate_closed()

    def _feed_direct_audio(normalized: np.ndarray) -> None:
        nonlocal buffer, direct_started, direct_speech
        assert direct_voice is not None
        observed = np.concatenate((buffer, normalized)) if buffer.size else normalized
        offset = 0
        onset: int | None = None
        observed_speech = False
        while offset + chunk_samples <= observed.size:
            end = offset + chunk_samples
            direct_speech = vad.observe_chunk_activity(observed[offset:end])
            if direct_speech:
                observed_speech = True
                if onset is None and not direct_started:
                    onset = offset
            offset = end
        buffer = observed[offset:] if offset < observed.size else empty_buffer
        if direct_started:
            speech = observed_speech if offset else direct_speech
            direct_voice.feed(float32_to_pcm16le_bytes(normalized), speech=speech)
        elif onset is not None:
            direct_started = True
            direct_voice.feed(float32_to_pcm16le_bytes(observed[onset:]), speech=True)

    async def _emit_owned(owned: object) -> None:
        assert sink is not None
        await sink.handle_owned_vad_event(owned)

    if segment_ledger is not None and bool(getattr(vad, "external_delivery_boundaries", False)):
        delivery_controller = ListenDeliveryController(
            vad=vad,
            ledger=segment_ledger,
            emit=_emit_owned,
            monotonic_clock=monotonic_clock,
            smart_turn_owner=smart_turn_owner,
            activity_log=log_basic,
        )
        owner_task = asyncio.current_task()
        if owner_task is not None:
            owner_task.add_done_callback(lambda _task: delivery_controller.cancel())

    def _log_vad_activity(event: object) -> None:
        if log_basic is None:
            return
        label = "Peer" if channel_label.lower() == "peer" else "Self"
        message: str | None = None
        if isinstance(event, SpeechStart):
            message = (
                f"[{label} · VAD] Speech started."
                if event.genuine_onset
                else f"[{label} · VAD] Segment continued after rollover."
            )
        elif isinstance(event, SpeechEnd):
            suffix = (
                f" Trailing silence {event.trailing_silence_ms} ms."
                if event.trailing_silence_ms > 0
                else ""
            )
            message = f"[{label} · VAD] Speech ended.{suffix}"
        if message is not None:
            with contextlib.suppress(Exception):
                log_basic(message)

    async def _dispatch(event: object) -> None:
        if peer_diagnostics and isinstance(event, SpeechStart):
            with contextlib.suppress(Exception):
                logger.info(
                    "[VAD] committed channel=peer utterance_id=%s kind=%s "
                    "applied_threshold=%s onset_threshold=%s continuation_threshold=%s "
                    "start_commit_chunks=%s",
                    event.utterance_id,
                    "onset" if event.genuine_onset else "rollover",
                    (
                        f"{vad.last_applied_threshold:.4f}"
                        if getattr(vad, "last_applied_threshold", None) is not None
                        else "unknown"
                    ),
                    getattr(vad, "speech_threshold", "unknown"),
                    getattr(vad, "continuation_threshold", "unknown"),
                    getattr(vad, "start_commit_chunks", "unknown"),
                )
        _log_vad_activity(event)
        if (
            segment_ledger is not None
            and isinstance(event, SpeechChunk | SpeechEnd)
            and segment_ledger.is_segment_terminal(event.utterance_id)
        ):
            if delivery_controller is not None:
                await delivery_controller.handle_vad_event(event)
            return
        if segment_ledger is None:
            assert sink is not None
            await sink.handle_vad_event(event)
            return
        if delivery_controller is not None:
            await delivery_controller.handle_vad_event(event)
            return
        owned = segment_ledger.observe_vad_event(
            event,
            now_monotonic_s=monotonic_clock(),
        )
        await _emit_owned(owned)

    async def _process_buffered_chunks() -> None:
        nonlocal gate_stream_blocked
        nonlocal leading_quiet_chunks
        nonlocal stream_context_scope, stream_context_floor
        nonlocal buffer
        nonlocal window_samples, window_square_sum, window_max_probability
        nonlocal window_threshold_min, window_threshold_max, window_threshold_hits
        nonlocal window_discarded, window_max_discarded_chunks, window_committed
        nonlocal window_rollovers, window_generation, last_discarded_count, window_settings
        while buffer.size >= chunk_samples:
            if sharing is not None and sharing_boundary != sharing.boundary:
                return
            chunk = buffer[:chunk_samples]
            buffer = buffer[chunk_samples:]
            chunk_capture = _capture_prefix(capture_buffer, chunk_samples)
            permitted = True
            if audio_gate is not None:
                gated = audio_gate.process_chunk(chunk)
                permitted = gated is chunk
                chunk = gated
            if chunk_capture:
                stream_ledger = segment_ledger or getattr(sink, "ledger", None)
                context_scope = (
                    chunk_capture[0].capture_epoch,
                    getattr(vad, "diagnostic_generation", None),
                    getattr(stream_ledger, "activation_generation", None),
                    getattr(stream_ledger, "settings", None),
                )
                if context_scope != stream_context_scope:
                    stream_context_scope = context_scope
                    stream_context_floor = chunk_capture[0].normalized_start_sample or 0
                if not permitted:
                    stream_context_floor = (
                        chunk_capture[-1].normalized_end_sample or stream_context_floor
                    )
            if peer_diagnostics:
                generation = getattr(vad, "diagnostic_generation", None)
                if generation != window_generation:
                    _flush_peer_window("settings_change")
                window_generation = generation
                if window_settings is None:
                    window_settings = (
                        getattr(vad, "speech_threshold", None),
                        getattr(vad, "continuation_threshold", None),
                        getattr(vad, "start_debounce_chunks", "unknown"),
                        getattr(vad, "start_commit_chunks", "unknown"),
                    )
            async with (
                delivery_controller.capture_frame_lock
                if delivery_controller is not None
                else contextlib.nullcontext()
            ):
                if sharing is not None and sharing_boundary != sharing.boundary:
                    return
                if sharing is not None and sharing.skip_leading_speech:
                    probability = vad.engine.speech_probability(
                        chunk, sample_rate_hz=target_sample_rate_hz
                    )
                    if probability >= vad.continuation_threshold:
                        leading_quiet_chunks = 0
                    else:
                        leading_quiet_chunks += 1
                        if leading_quiet_chunks >= max(1, vad.hangover_chunks):
                            sharing.skip_leading_speech = False
                            leading_quiet_chunks = 0
                            vad.reset()
                    continue
                process_owned = getattr(vad, "process_owned_chunk", None)
                events = (
                    process_owned(chunk, chunk_capture)
                    if callable(process_owned)
                    else vad.process_chunk(chunk)
                )
                speech_observed = bool(getattr(vad, "last_observation_was_speech", False))
                if peer_diagnostics:
                    window_samples += chunk.size
                    window_square_sum += float(np.dot(chunk, chunk))
                    probability = getattr(vad, "last_probability", None)
                    threshold = getattr(vad, "last_applied_threshold", None)
                    if probability is not None:
                        window_max_probability = (
                            probability
                            if window_max_probability is None
                            else max(window_max_probability, probability)
                        )
                    if threshold is not None:
                        window_threshold_min = (
                            threshold
                            if window_threshold_min is None
                            else min(window_threshold_min, threshold)
                        )
                        window_threshold_max = (
                            threshold
                            if window_threshold_max is None
                            else max(window_threshold_max, threshold)
                        )
                    window_threshold_hits += speech_observed
                    discarded_count = getattr(
                        vad, "discarded_candidate_count", last_discarded_count
                    )
                    if discarded_count > last_discarded_count:
                        window_discarded += discarded_count - last_discarded_count
                        window_max_discarded_chunks = max(
                            window_max_discarded_chunks,
                            getattr(vad, "last_discarded_candidate_chunks", 0),
                        )
                        last_discarded_count = discarded_count
                    for event in events:
                        if isinstance(event, SpeechStart):
                            window_committed += 1
                            window_rollovers += not event.genuine_onset
                    if getattr(vad, "diagnostic_generation", None) != window_generation:
                        _flush_peer_window("settings_change")
                observe_source_activity = getattr(sink, "observe_source_activity", None)
                if callable(observe_source_activity):
                    await observe_source_activity(
                        speech_observed=speech_observed,
                        observed_at_monotonic_s=monotonic_clock(),
                    )
                if sharing is not None and sharing_boundary != sharing.boundary:
                    return
                handle_stream_input = getattr(sink, "handle_stream_input", None)
                if callable(handle_stream_input):
                    if not permitted:
                        if not gate_stream_blocked:
                            await handle_stream_input(
                                CaptureStreamInput(
                                    chunk=chunk[:0],
                                    capture=(),
                                    boundary_reason="source_discontinuity",
                                )
                            )
                        gate_stream_blocked = True
                    elif chunk_capture:
                        gate_stream_blocked = False
                        real_samples = sum(span.normalized_sample_count for span in chunk_capture)
                        pre_roll, pre_roll_capture = _stream_onset_context(
                            getattr(vad, "onset_pre_roll", None),
                            chunk_capture,
                            stream_context_floor,
                        )
                        await handle_stream_input(
                            CaptureStreamInput(
                                chunk=chunk[:real_samples],
                                capture=chunk_capture,
                                speech_observed=speech_observed,
                                pre_roll=pre_roll,
                                pre_roll_capture=pre_roll_capture,
                            )
                        )
                for event in events:
                    if sharing is not None and sharing_boundary != sharing.boundary:
                        return
                    await _dispatch(event)
            if (
                peer_diagnostics
                and window_samples * 1000.0 / target_sample_rate_hz
                >= peer_diagnostic_interval_audio_ms
            ):
                _flush_peer_window("interval")
            if delivery_controller is not None:
                await delivery_controller.observe_acoustic_chunk(
                    speech_observed=speech_observed,
                    capture=chunk_capture,
                )

    async def _handle_discontinuity(
        discarded_capture: tuple[AudioCaptureSpan, ...] = (),
        *,
        command_pause: bool = False,
    ) -> None:
        nonlocal buffer, capture_buffer
        nonlocal gate_stream_blocked
        nonlocal stream_context_scope, stream_context_floor
        stream_context_scope = None
        stream_context_floor = 0
        gate_stream_blocked = False
        handle_stream_input = getattr(sink, "handle_stream_input", None)
        if callable(handle_stream_input):
            await handle_stream_input(
                CaptureStreamInput(
                    chunk=np.empty((0,), dtype=np.float32),
                    capture=(),
                    boundary_reason="command_pause" if command_pause else "source_discontinuity",
                )
            )
        segment_id = segment_ledger.current_open_segment_id if segment_ledger is not None else None
        if segment_ledger is not None:
            segment_ledger.claim_open_content_for_failure((*capture_buffer, *discarded_capture))
        buffer = np.empty((0,), dtype=np.float32)
        capture_buffer = []
        seal_active = getattr(vad, "seal_active", None)
        sealed = seal_active(reason="source_discontinuity") if callable(seal_active) else None
        if sealed is not None:
            await _dispatch(sealed)
        elif hasattr(vad, "reset"):
            vad.reset()
        _flush_peer_window("discontinuity")
        if delivery_controller is not None:
            delivery_controller.invalidate_context()
        if segment_ledger is not None and segment_id is not None:
            segment_ledger.terminalize(
                segment_id,
                outcome="failed",
                now_monotonic_s=monotonic_clock(),
            )

    def _source_capture(frame: AudioFrameF32) -> AudioCaptureSpan:
        nonlocal synthetic_source_next_sample, synthetic_sequence
        capture = frame.capture
        if capture is not None:
            return capture
        reshaped = reshape_audio_samples_f32(frame.samples, channels=frame.channels)
        sample_count = int(reshaped.shape[0])
        observed_at = monotonic_clock()
        start = synthetic_source_next_sample
        synthetic_source_next_sample += sample_count
        sequence = synthetic_sequence
        synthetic_sequence += 1
        return AudioCaptureSpan(
            capture_epoch=0,
            callback_sequence=sequence,
            source_sample_rate_hz=frame.sample_rate_hz,
            source_start_sample=start,
            source_end_sample=start + sample_count,
            source_start_monotonic_s=observed_at - sample_count / frame.sample_rate_hz,
            source_end_monotonic_s=observed_at,
        )

    async def _feed(pcm: np.ndarray, mapping: AudioCaptureSpan) -> None:
        nonlocal buffer
        buffer = np.concatenate((buffer, pcm)) if buffer.size else pcm
        capture_buffer.append(mapping)
        await _process_buffered_chunks()

    async def _replay() -> None:
        assert sharing is not None
        while not sharing.direct and sharing_boundary == sharing.boundary:
            replay = sharing.pop()
            if replay is None:
                break
            await _feed(*replay)

    in_frame = False
    replay_scope: LifecycleScope | None = None
    replay_task: asyncio.Task[None] | None = None

    def wake_capture() -> None:
        nonlocal replay_task, replay_scope
        if not in_frame and (replay_task is None or replay_task.done()):
            if replay_scope is None:
                replay_scope = LifecycleScope("PeerAudioRecovery")
            replay_task = start_lifecycle_task(replay_scope, _replay(), name="resume")

    async def _route_audio(pcm: np.ndarray, mapping: AudioCaptureSpan) -> None:
        nonlocal sharing_boundary, buffer, stream_context_scope, leading_quiet_chunks
        if sharing is not None:
            if sharing_boundary != sharing.boundary:
                sharing_boundary = sharing.boundary
                leading_quiet_chunks = 0
                buffer = buffer[:0]
                capture_buffer.clear()
                stream_context_scope = None
                sealed = vad.seal_active(reason="source_eof")
                if sealed is not None and (
                    segment_ledger is None or segment_ledger.contains_segment(sealed.utterance_id)
                ):
                    await _dispatch(sealed)
                if delivery_controller is not None:
                    delivery_controller.invalidate_context()
            if sharing.direct:
                sharing.retain(pcm, mapping)
                return
            if sharing.recovering:
                await _replay()
                if sharing.direct or sharing_boundary != sharing.boundary:
                    return
                selected = sharing.after_cut(pcm, mapping)
                if selected is None:
                    return
                pcm, mapping = selected
        await _feed(pcm, mapping)

    if sharing is not None:
        sharing.on_fallback = wake_capture
    owns_direct_gate = False
    try:
        if direct_voice is not None:
            if direct_capture_gate is None and audio_gate is not None:
                direct_capture_gate = audio_gate.watch_direct_capture()
                owns_direct_gate = True
            if direct_capture_gate is not None:
                direct_capture_gate.on_close = _close_direct_gate
                direct_capture_gate.sync()
                direct_capture_gate.on_prepare = direct_voice.prepare
            if direct_capture_gate is None or direct_capture_gate.can_prepare:
                direct_voice.prepare()
        async for frame in _frames_with_progress(
            source,
            channel_label=channel_label,
            log_basic=log_basic,
            monotonic_clock=monotonic_clock,
            no_frame_timeout_s=no_frame_timeout_s,
            on_source_end=direct_voice.retire if direct_voice is not None else None,
        ):
            if sink is None and direct_voice is None:
                continue
            if direct_capture_gate is not None:
                direct_capture_gate.sync()
                if not direct_capture_gate.permitted:
                    continue
            capture = frame.capture
            if direct_capture_gate is not None and direct_capture_gate.eligible_since is not None:
                if (
                    capture is None
                    or capture.source_start_monotonic_s < direct_capture_gate.eligible_since
                ):
                    continue
            in_frame = True
            if replay_task is not None:
                await replay_task
                replay_task = None
            if capture is None and frame.samples.size:
                capture = _source_capture(frame)
            epoch_changed = (
                capture is not None
                and last_capture_epoch is not None
                and capture.capture_epoch != last_capture_epoch
            )
            if capture is not None:
                last_capture_epoch = capture.capture_epoch
            frame_format = (frame.sample_rate_hz, frame.channels)
            if source_format is None:
                source_format = frame_format
            elif frame_format != source_format:
                raise ValueError(
                    "source audio format changed during streaming: "
                    f"expected {source_format[0]}Hz/{source_format[1]}ch, "
                    f"got {frame.sample_rate_hz}Hz/{frame.channels}ch"
                )
            if normalizer is None:
                normalizer = CaptureMappedStreamingResampler(
                    input_sample_rate_hz=frame.sample_rate_hz,
                    output_sample_rate_hz=target_sample_rate_hz,
                    input_channels=frame.channels,
                )

            normalized, normalized_capture, normalizer_discarded = normalizer.process(
                frame.samples,
                capture,
            )
            discontinuity = frame.discontinuity_before or (
                capture.discontinuity_before if capture is not None else None
            )
            discarded = (*frame.discarded_capture_before, *normalizer_discarded)
            if discontinuity is not None or epoch_changed:
                if direct_voice is not None:
                    buffer = empty_buffer
                    direct_speech = False
                    vad.reset()
                else:
                    if sharing is not None and sharing.direct:
                        sharing.discard_frames()
                    await _handle_discontinuity(
                        discarded,
                        command_pause=not epoch_changed
                        and discontinuity is not None
                        and discontinuity.command_pause,
                    )
            elif discarded and segment_ledger is not None:
                segment_ledger.claim_open_content_for_failure(discarded)

            if normalized.size:
                if normalized_capture is None:
                    raise RuntimeError("normalized audio has no capture mapping")
                if direct_voice is not None:
                    _feed_direct_audio(normalized)
                else:
                    await _route_audio(normalized, normalized_capture)
            if sharing is not None and not sharing.direct and sharing.recovering:
                await _replay()
            in_frame = False
        if sink is None:
            return
        in_frame = True
        if replay_task is not None:
            await replay_task
        terminal_reason = _terminal_reason(source)
        if normalizer is None:
            return
        orderly = terminal_reason in {None, "closed"}
        tail, tail_capture, discarded = normalizer.finish(orderly=orderly)
        discarded = (*discarded, *_terminal_discarded_capture(source))
        if not orderly:
            await _handle_discontinuity(discarded)
            return
        if discarded and segment_ledger is not None:
            segment_ledger.claim_open_content_for_failure(discarded)
        if tail.size:
            if tail_capture is None:
                raise RuntimeError("resampler tail has no capture mapping")
            await _route_audio(tail, tail_capture)
        await _process_buffered_chunks()

        if buffer.size and not (
            getattr(vad, "in_speech", False) or getattr(vad, "continuation_pending", False)
        ):
            handle_stream_input = getattr(sink, "handle_stream_input", None)
            if callable(handle_stream_input):
                tail_chunk = audio_gate.process_chunk(buffer) if audio_gate is not None else buffer
                if tail_chunk is buffer:
                    await handle_stream_input(
                        CaptureStreamInput(chunk=buffer, capture=tuple(capture_buffer))
                    )
        if buffer.size and (
            getattr(vad, "in_speech", False) or getattr(vad, "continuation_pending", False)
        ):
            real_tail_count = int(buffer.size)
            buffer = np.concatenate(
                [
                    buffer,
                    np.zeros((chunk_samples - real_tail_count,), dtype=np.float32),
                ]
            )
            await _process_buffered_chunks()

        seal_active = getattr(vad, "seal_active", None)
        sealed = seal_active(reason="source_eof") if callable(seal_active) else None
        if sealed is not None:
            await _dispatch(sealed)
        _flush_peer_window("eof")
        if delivery_controller is not None:
            await delivery_controller.close()
        handle_stream_input = getattr(sink, "handle_stream_input", None)
        if callable(handle_stream_input):
            await handle_stream_input(
                CaptureStreamInput(
                    chunk=np.empty((0,), dtype=np.float32),
                    capture=(),
                    boundary_reason="source_eof",
                )
            )
    except asyncio.CancelledError:
        _flush_peer_window("cancel")
        raise
    finally:
        if direct_voice is not None:
            direct_voice.retire()
        if direct_capture_gate is not None:
            if owns_direct_gate:
                direct_capture_gate.close()
            else:
                direct_capture_gate.on_close = None
                direct_capture_gate.on_prepare = None
        if sharing is not None:
            sharing.on_fallback = None
        if replay_scope is not None:
            await replay_scope.close()
        _flush_peer_window("exit")
        if delivery_controller is not None:
            primary_exception = sys.exception()
            try:
                await delivery_controller.close()
            except Exception as cleanup_exception:
                diagnostics = exception_diagnostics(
                    cleanup_exception,
                    component="capture.peer",
                    operation="cleanup",
                    code="capture.peer.cleanup_failed",
                    fields={"cleanup_confirmed": False},
                )
                cleanup_exception.failure_diagnostics = diagnostics
                if primary_exception is None:
                    raise
                if isinstance(primary_exception, asyncio.CancelledError):
                    primary_exception.failure_diagnostics = diagnostics
                else:
                    primary = exception_diagnostics(
                        primary_exception,
                        component="capture.peer",
                        operation="source_read",
                        code="capture.peer.source_failure",
                    )
                    primary_exception.failure_diagnostics = replace(
                        primary,
                        causes=(*primary.causes, diagnostics),
                    )
                emit_failure(logger, diagnostics, disposition="degraded", stage="cleanup")
