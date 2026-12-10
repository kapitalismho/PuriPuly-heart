from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from contextlib import AsyncExitStack
from uuid import uuid4

import numpy as np
from adapters import record_native, record_native_error, seal, turn_request
from score import percentiles, units

from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_self_capture_session_config_from_vnext,
)
from puripuly_heart.config.resolved import vad_exit_threshold
from puripuly_heart.config.runtime_resolution import (
    PEER_STT_DEFAULT_VAD_HANGOVER_MS,
    PEER_STT_DEFAULT_VAD_PRE_ROLL_MS,
    PEER_STT_DEFAULT_VAD_SPEECH_THRESHOLD,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.audio.listen_delivery import ListenDeliveryController
from puripuly_heart.core.audio.ownership import AudioSegmentSettingsSnapshot, PeerAudioSegmentLedger
from puripuly_heart.core.audio.smart_turn import (
    SMART_TURN_INPUT_REVISION,
    SmartTurnInferenceOwner,
    smart_turn_language_profile,
)
from puripuly_heart.core.orchestrator.self_translation_channel import SelfTranslationChannelOwner
from puripuly_heart.core.stt.backend import STTProviderTurnTerminal
from puripuly_heart.core.vad.gating import (
    SpeechChunk,
    SpeechEnd,
    SpeechStart,
    VadGating,
    create_peer_vad_gating,
)
from puripuly_heart.core.vad.silero import SileroVadOnnx

SENTENCE_END = "。．.？?！!"
BOUNDARY_WINDOW_UNITS = 3
LEAKAGE_MATCH_RATIO = 0.5
SELF_PATHS = (
    "Self: production VadGating with the Self capture policy resolved from default settings "
    "(build_self_capture_session_config_from_vnext; see vad_policy), the backend's scoped "
    "session and decode queue, and "
    "SelfTranslationChannelOwner._merge_text for joining consecutive segments. Not exercised: "
    "capture-owner ingress/retention, Self merge-buffer resume timers, translation and display."
)
PEER_PATHS = (
    "Peer: production create_peer_vad_gating (Peer default onset/hangover/pre-roll, external "
    "delivery boundaries, 300 ms hard-rollover overlap), PeerAudioSegmentLedger and "
    "ListenDeliveryController (4 s/5 s pause steps, 6 s hard deadline with rollover, SmartTurn "
    "probe/complete/incomplete windows at the production threshold), the same scoped session "
    "path, and the Self merge helper for joining. The mixed two-speaker window is paced through "
    "one Peer channel: not independent loopback capture, Peer caption assembly or translation."
)


def self_vad_policy():
    config = build_self_capture_session_config_from_vnext(AppSettingsVNext())
    return {
        "ring_buffer_ms": config.ring_buffer_ms,
        "speech_threshold": config.vad_speech_threshold,
        "continuation_threshold": vad_exit_threshold(config.vad_speech_threshold),
        "hangover_ms": config.vad_hangover_ms,
        "basis": "build_self_capture_session_config_from_vnext(AppSettingsVNext()) and "
        "vad_exit_threshold, as SelfCaptureVadAdapter applies them",
    }


def merge_parts(parts):
    return SelfTranslationChannelOwner._merge_text(SelfTranslationChannelOwner, parts)


def reference_units(text, language):
    result = []
    for char in text or "":
        pieces = units(char, language)
        if pieces:
            result.extend([unit, False] for unit in pieces)
        elif char in SENTENCE_END and result:
            result[-1][1] = True
    return result


def alignment(reference, hypothesis):
    """Levenshtein path as (operation, reference index, hypothesis index) tuples."""
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = [[0] * columns for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(columns):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, columns):
            cost[i][j] = min(
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
                cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )
    path, i, j = [], rows - 1, columns - 1
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            path.append(("match" if reference[i - 1] == hypothesis[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            path.append(("delete", i - 1, j))
            i -= 1
        else:
            path.append(("insert", i, j - 1))
            j -= 1
    return path[::-1]


def repeated_join(left, right):
    for size in range(min(len(left), len(right)), 1, -1):
        if left[-size:] == right[:size]:
            return "".join(right[:size])
    return ""


def boundary_cases(turns, rows, channel, language):
    """Mid-turn segment joins: dropped/repeated text near each join and false closure."""
    cases = []
    for turn in turns:
        if not turn.get("reference_available"):
            continue
        start, end = turn["offset_s"], turn["offset_s"] + turn["duration_s"]
        parts = sorted(
            (
                row
                for row in rows
                if row["channel"] == channel
                and row["source_end_s"] is not None
                and row["source_start_s"] < end
                and row["source_end_s"] > start
            ),
            key=lambda row: row["source_start_s"],
        )
        joins = [
            index for index in range(len(parts) - 1) if start < parts[index]["source_end_s"] < end
        ]
        if not joins:
            continue
        texts = [row["text"] if row["status"] == "final" else "" for row in parts]
        merged = merge_parts(texts)
        reference = reference_units(turn["reference"], language)
        hypothesis = units(merged, language)
        path = alignment([unit for unit, _ in reference], hypothesis)
        offsets = np.cumsum([len(units(text, language)) for text in texts]).tolist()
        for index in joins:
            join = offsets[index]
            near = [
                op
                for op in path
                if op[0] in ("delete", "insert") and abs(op[2] - join) <= BOUNDARY_WINDOW_UNITS
            ]
            aligned = [op[1] for op in path if op[0] != "insert" and op[2] < join]
            reference_closed = bool(aligned) and reference[aligned[-1]][1]
            left = (parts[index].get("raw_text") or texts[index]).rstrip()
            closes = bool(left) and left[-1] in SENTENCE_END
            cases.append(
                {
                    "turn_id": turn["id"],
                    "channel": channel,
                    "left_segment": parts[index]["id"],
                    "right_segment": parts[index + 1]["id"],
                    "cut_s": parts[index]["source_end_s"],
                    "seal_reason": parts[index].get("seal_reason"),
                    "left_status": parts[index]["status"],
                    "right_status": parts[index + 1]["status"],
                    "left_tail": texts[index][-12:],
                    "right_head": texts[index + 1][:12],
                    "repeated_at_join": repeated_join(
                        units(texts[index], language), units(texts[index + 1], language)
                    ),
                    "deleted_units_near_join": sum(op[0] == "delete" for op in near),
                    "inserted_units_near_join": sum(op[0] == "insert" for op in near),
                    "left_ends_with_sentence_closure": closes,
                    "reference_sentence_end_at_join": reference_closed,
                    "false_sentence_closure": closes and not reference_closed,
                }
            )
    return cases


def boundary_totals(cases):
    return {
        "joins": len(cases),
        "by_seal_reason": dict(Counter(case["seal_reason"] for case in cases)),
        "joins_with_deleted_units": sum(case["deleted_units_near_join"] > 0 for case in cases),
        "deleted_units_near_joins": sum(case["deleted_units_near_join"] for case in cases),
        "joins_with_inserted_units": sum(case["inserted_units_near_join"] > 0 for case in cases),
        "inserted_units_near_joins": sum(case["inserted_units_near_join"] for case in cases),
        "joins_with_repeated_text": sum(bool(case["repeated_at_join"]) for case in cases),
        "left_sentence_closures": sum(case["left_ends_with_sentence_closure"] for case in cases),
        "false_sentence_closures": sum(case["false_sentence_closure"] for case in cases),
        "window_units": BOUNDARY_WINDOW_UNITS,
        "definition": (
            "A join is the cut between consecutive segments of one channel inside one referenced "
            "source turn. Units are normalized score units without punctuation. Deleted/inserted "
            "counts are Levenshtein edits of the merged turn text against the turn reference "
            f"within {BOUNDARY_WINDOW_UNITS} units of the join; repeated text is an identical "
            "suffix/prefix of at least two units across the join. False closure is a left "
            "segment ending in 。．.？?！! where the aligned reference has no sentence end."
        ),
    }


def overlap_s(row, start, end):
    if row["source_end_s"] is None:
        return 0.0
    return max(0.0, min(row["source_end_s"], end) - max(row["source_start_s"], start))


def partner_leakage(partner_turns, self_turns, rows, channel, language):
    """Partner speech recognized on a single-speaker Self track."""
    rows = [row for row in rows if row["channel"] == channel]
    spans = [(t["offset_s"], t["offset_s"] + t["duration_s"]) for t in self_turns]
    turns = []
    for turn in partner_turns:
        start, end = turn["offset_s"], turn["offset_s"] + turn["duration_s"]
        covering = sorted(
            (row for row in rows if overlap_s(row, start, end) > 0),
            key=lambda row: row["source_start_s"],
        )
        partner_only = [row for row in covering if not any(overlap_s(row, *span) for span in spans)]
        text = merge_parts([row["text"] for row in covering if row["status"] == "final"])
        own = merge_parts(
            [
                t["reference"]
                for t in self_turns
                if any(
                    overlap_s(row, t["offset_s"], t["offset_s"] + t["duration_s"])
                    for row in covering
                )
            ]
        )
        hypothesis = units(text, language)
        unexplained = [
            hypothesis[op[2]]
            for op in alignment(units(own, language), hypothesis)
            if op[0] in ("insert", "sub")
        ]
        reference = units(turn["reference"], language)
        matched = sum(op[0] == "match" for op in alignment(reference, unexplained))
        nonempty_partner_only = [
            row for row in partner_only if row["status"] == "final" and row["text"]
        ]
        ratio = matched / len(reference) if reference else None
        turns.append(
            {
                "turn_id": turn["id"],
                "speaker_id": turn.get("speaker_id"),
                "covering_segments": [row["id"] for row in covering],
                "partner_only_segments": [row["id"] for row in partner_only],
                "partner_only_text": merge_parts([row["text"] for row in nonempty_partner_only]),
                "unexplained_units": len(unexplained),
                "reference_units": len(reference),
                "matched_reference_units": matched,
                "match_ratio": ratio,
                "likely_leakage": bool(nonempty_partner_only)
                or (ratio is not None and ratio >= LEAKAGE_MATCH_RATIO),
            }
        )
    return {
        "partner_turns": len(turns),
        "partner_turns_covered_by_segments": sum(bool(t["covering_segments"]) for t in turns),
        "partner_only_segments": sum(len(t["partner_only_segments"]) for t in turns),
        "partner_only_nonempty_turns": sum(bool(t["partner_only_text"]) for t in turns),
        "likely_leakage_turns": sum(t["likely_leakage"] for t in turns),
        "matched_reference_units": sum(t["matched_reference_units"] for t in turns),
        "reference_units": sum(t["reference_units"] for t in turns),
        "definition": (
            "Per partner turn: Self segments overlapping it, segments overlapping no Self "
            "turn (partner-only), and partner reference units Levenshtein-matched within the "
            "covering output units that the overlapping Self references do not explain "
            "(insertions/substitutions). Likely leakage = nonempty partner-only output or match "
            f"ratio >= {LEAKAGE_MATCH_RATIO}. Recognition errors can match common characters "
            "by chance; partner audibility in the track is not independently established."
        ),
        "turns": turns,
    }


def observe_cpu_queue(session, observed, segments):
    coordinator = session._decode_coordinator

    def wrap(handler, kind):
        async def handle(item):
            identity = session._scoped_job_identities.get(item.job.sequence)
            if identity is not None:
                row = segments[identity.provider_turn_id]
                row.update(
                    decode_ms=getattr(item, "inference_ms", None), queue_wait_ms=item.queue_wait_ms
                )
                if kind == "completion" and observed.last_native is not None:
                    record_native(row, observed.last_native)
                elif kind == "failure" and hasattr(item.error, "fields"):
                    record_native_error(row, item.error)
            await handler(item)

        return handle

    coordinator.on_completion = wrap(coordinator.on_completion, "completion")
    coordinator.on_failure = wrap(coordinator.on_failure, "failure")
    coordinator.on_expired = wrap(coordinator.on_expired, "expiry")
    return coordinator


def source_coverage(turns, rows, channels):
    coverage = []
    for channel in channels:
        for turn in turns:
            end = turn.get("speech_end_s")
            candidates = [
                row
                for row in rows
                if row["channel"] == channel
                and end is not None
                and row["source_end_s"] is not None
                and row["source_start_s"] <= end <= row["source_end_s"]
            ]
            finals = [row for row in candidates if row["status"] == "final" and row["text"]]
            first = min((row["consumer_final_s"] for row in finals), default=None)
            coverage.append(
                {
                    "id": turn["id"],
                    "channel": channel,
                    "speech_end_s": end,
                    "reference_available": turn.get("reference_available", False),
                    "input_end_covered": bool(candidates),
                    "nonempty_final_covers_end": bool(finals),
                    "segment_ids": [row["id"] for row in candidates],
                    "speech_end_to_consumer_ms": (
                        (first - end) * 1000 if first is not None else None
                    ),
                }
            )
    return coverage


async def replay(adapter, manifest, pcm, root, variant, output, *, channels=("self",)):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    peer = channels == ("peer",)
    engine = SileroVadOnnx(root / "src/puripuly_heart/data/vad/silero_vad.onnx")
    if peer:
        policy = {
            "ring_buffer_ms": PEER_STT_DEFAULT_VAD_PRE_ROLL_MS,
            "speech_threshold": PEER_STT_DEFAULT_VAD_SPEECH_THRESHOLD,
            "continuation_threshold": vad_exit_threshold(PEER_STT_DEFAULT_VAD_SPEECH_THRESHOLD),
            "hangover_ms": PEER_STT_DEFAULT_VAD_HANGOVER_MS,
            "basis": "create_peer_vad_gating with the PEER_STT_DEFAULT_* settings",
        }
        gate = create_peer_vad_gating(
            engine,
            sample_rate_hz=16000,
            ring_buffer_ms=PEER_STT_DEFAULT_VAD_PRE_ROLL_MS,
            speech_threshold=PEER_STT_DEFAULT_VAD_SPEECH_THRESHOLD,
            hangover_ms=PEER_STT_DEFAULT_VAD_HANGOVER_MS,
        )
    else:
        policy = self_vad_policy()
        gate = VadGating(
            engine,
            sample_rate_hz=16000,
            ring_buffer_ms=policy["ring_buffer_ms"],
            speech_threshold=policy["speech_threshold"],
            continuation_threshold=policy["continuation_threshold"],
            hangover_ms=policy["hangover_ms"],
        )
    delivery = smart_turn = None
    seal_details = {}
    frontier = 0.0
    segments = {}
    epochs = {channel: f"benchmark-{uuid4().hex}" for channel in channels}
    sessions = {}
    active = {}
    timeline = []
    counts = Counter(
        delivered=0,
        failed=0,
        expired=0,
        dropped=0,
        replaced=0,
        merged=0,
        empty=0,
        suppressed=0,
        truncated=0,
        timeout=0,
    )
    final_queue = asyncio.Queue()
    terminal_count = 0
    stopped = None
    retired = False
    max_pending = 0
    payload_sequence = 0
    coord = None
    adapter.gpu_events.clear()

    def pending():
        if adapter.gpu:
            return adapter.runtime.pending_count + int(adapter.runtime._active_work is not None)
        return coord.pending_jobs

    def observe_dispatch(channel):
        nonlocal max_pending
        depth = pending()
        max_pending = max(max_pending, depth)
        timeline.append(
            {
                "observation": "worker_dispatch",
                "channel": channel,
                "wall_s": time.perf_counter() - origin,
                "pending": depth,
            }
        )

    async def receive(session):
        async for event in session.turn_events():
            if isinstance(event, STTProviderTurnTerminal):
                final_queue.put_nowait((event, time.perf_counter() - origin))

    async def consume():
        nonlocal terminal_count, stopped, retired
        while True:
            event, producer_at = await final_queue.get()
            now = time.perf_counter() - origin
            row = segments[event.identity.provider_turn_id]
            status = event.outcome
            if row.get("native_error", {}).get("native_reason") == "output_truncated":
                status = "truncated"
            elif event.failure_reason == "local_decode_timeout":
                status = "timeout"
            elif event.failure_reason in ("pending_capacity", "GpuASRDecodeDropped"):
                status = "dropped"
            row.update(
                status=status,
                app_outcome=event.outcome,
                text=event.text,
                failure_reason=event.failure_reason,
                producer_final_s=producer_at,
                consumer_final_s=now,
                final_consumer_queue_ms=(now - producer_at) * 1000,
            )
            counts["delivered" if status == "final" else status] += 1
            if event.epoch_disposition == "retire":
                retired = True
                stopped = f"{row['channel']} provider epoch retired: {event.failure_reason}"
            terminal_count += 1
            end = row.get("estimated_speech_end_s")
            row["speech_end_to_consumer_ms"] = (now - end) * 1000 if end is not None else None
            final_queue.task_done()

    async def send(chunk):
        nonlocal payload_sequence
        payload_sequence += 1
        payload = (np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes()
        for channel, identity in active.items():
            await sessions[channel].send_turn_audio(
                identity,
                payload,
                payload_sequence=payload_sequence,
                source_ranges=(),
                context_only=False,
            )

    async def process(events, source_end):
        nonlocal payload_sequence, max_pending
        for event in events:
            if isinstance(event, SpeechStart):
                start = max(0, source_end - (len(event.pre_roll) + len(event.chunk)) / 16000)
                for channel in channels:
                    request = turn_request(
                        channel,
                        adapter.provider,
                        manifest["language"],
                        epochs[channel],
                        len(segments) + 1,
                        event.utterance_id,
                    )
                    key = request.identity.provider_turn_id
                    segments[key] = {
                        "id": key,
                        "channel": channel,
                        "source_start_s": start,
                        "source_end_s": None,
                        "status": "open",
                        "text": "",
                        "raw_text": None,
                        "detected_language": None,
                        "configured_language": adapter.backend.language_hint,
                    }
                    await sessions[channel].begin_turn(request)
                    active[channel] = request.identity
                payload_sequence = 0
                if event.pre_roll.size:
                    await send(event.pre_roll)
                await send(event.chunk)
            elif isinstance(event, SpeechChunk):
                await send(event.chunk)
            elif isinstance(event, SpeechEnd):
                for channel, identity in active.items():
                    row = segments[identity.provider_turn_id]
                    row.update(
                        source_end_s=source_end,
                        enqueue_s=time.perf_counter() - origin,
                        seal_reason=event.reason,
                        **seal_details.pop(event.utterance_id, {}),
                    )
                    overlapping = [
                        t
                        for t in manifest["turns"]
                        if t["offset_s"] < source_end
                        and t["offset_s"] + t["duration_s"] > row["source_start_s"]
                    ]
                    ends = [
                        t["speech_end_s"]
                        for t in overlapping
                        if t.get("speech_end_s") is not None
                        and row["source_start_s"] <= t["speech_end_s"] <= source_end
                    ]
                    row["estimated_speech_end_s"] = max(ends, default=None)
                    row["source_turn_ids"] = [t["id"] for t in overlapping]
                    row["endpoint_ms"] = (row["enqueue_s"] - max(ends)) * 1000 if ends else None
                    await seal(
                        sessions[channel], identity, row, event.reason, event.trailing_silence_ms
                    )
                active.clear()
                await asyncio.sleep(0)
                max_pending = max(max_pending, pending())

    async def emit_owned(owned):
        event = owned.event
        if isinstance(event, SpeechEnd):
            seal_details[event.utterance_id] = {
                "delivery_pause_s": owned.segment.delivery_pause_s,
                "smart_turn_incomplete": owned.segment.smart_turn_incomplete,
                "genuine_onset": owned.segment.genuine_onset,
            }
        await process([event], frontier)

    async def feed(chunk, offset):
        if not peer:
            await process(gate.process_chunk(chunk), frontier)
            return
        capture = (
            AudioCaptureSpan(
                capture_epoch=1,
                callback_sequence=offset // 512,
                source_sample_rate_hz=16000,
                source_start_sample=offset,
                source_end_sample=offset + 512,
                source_start_monotonic_s=offset / 16000,
                source_end_monotonic_s=(offset + 512) / 16000,
                normalized_sample_rate_hz=16000,
                normalized_start_sample=offset,
                normalized_end_sample=offset + 512,
            ),
        )
        async with delivery.capture_frame_lock:
            events = gate.process_owned_chunk(chunk, capture)
            speech = gate.last_observation_was_speech
            for event in events:
                await delivery.handle_vad_event(event)
        await delivery.observe_acoustic_chunk(speech_observed=speech, capture=capture)

    async with AsyncExitStack() as stack:
        for channel in channels:
            session = sessions[channel] = await adapter.session(channel, epochs[channel])
            stack.push_async_callback(session.close)
        if not adapter.gpu:
            coord = observe_cpu_queue(sessions[channels[0]], adapter.observed, segments)
        origin = time.perf_counter()
        if peer:
            smart_turn = SmartTurnInferenceOwner(clock=lambda: time.perf_counter() - origin)
            stack.push_async_callback(smart_turn.close)
            smart_turn.request_prepare()
            prepare_deadline = time.perf_counter() + 30
            while (
                smart_turn.snapshot.availability == "loading"
                and time.perf_counter() < prepare_deadline
            ):
                await asyncio.sleep(0.05)
            profile, threshold = smart_turn_language_profile("manual", manifest["language"])
            settings = AudioSegmentSettingsSnapshot(
                provider_id=adapter.provider,
                provider_signature=(adapter.provider,),
                runtime_signature=(adapter.provider,),
                source_mode="manual",
                source_language=manifest["language"],
                expected_languages=(manifest["language"],),
                target_sample_rate_hz=16000,
                vad_speech_threshold=PEER_STT_DEFAULT_VAD_SPEECH_THRESHOLD,
                vad_hangover_ms=PEER_STT_DEFAULT_VAD_HANGOVER_MS,
                vad_pre_roll_ms=PEER_STT_DEFAULT_VAD_PRE_ROLL_MS,
                vad_exit_threshold=gate.continuation_threshold,
                delivery_profile_effective=profile,
                delivery_availability=smart_turn.snapshot.availability,
                delivery_threshold=threshold,
                delivery_input_revision=SMART_TURN_INPUT_REVISION if profile == "on" else None,
            )
            origin = time.perf_counter()
            delivery = ListenDeliveryController(
                vad=gate,
                ledger=PeerAudioSegmentLedger(activation_generation=1, settings=settings),
                emit=emit_owned,
                monotonic_clock=lambda: time.perf_counter() - origin,
                smart_turn_owner=smart_turn,
            )
            stack.push_async_callback(delivery.close)
        origin = time.perf_counter()
        if adapter.gpu:
            adapter.observed.on_dispatch = observe_dispatch
            stack.callback(setattr, adapter.observed, "on_dispatch", None)
        tasks = [asyncio.create_task(receive(session)) for session in sessions.values()]
        tasks.append(asyncio.create_task(consume()))
        try:
            admitted_end = 0.0
            for offset in range(0, len(samples), 512):
                source_end = min(len(samples), offset + 512) / 16000
                await asyncio.sleep(max(0, origin + source_end - time.perf_counter()))
                if stopped:
                    break
                chunk = samples[offset : offset + 512]
                if chunk.size < 512:
                    chunk = np.pad(chunk, (0, 512 - chunk.size))
                frontier = source_end
                await feed(chunk, offset)
                admitted_end = source_end
                depth = pending()
                max_pending = max(max_pending, depth)
                if offset % (512 * 16) == 0:
                    timeline.append(
                        {
                            "source_s": source_end,
                            "wall_s": time.perf_counter() - origin,
                            "pending": depth,
                            "buffered_audio_ms": coord.buffered_audio_ms if coord else None,
                        }
                    )
                if counts["failed"] >= 3 or (not adapter.gpu and depth > 12):
                    stopped = "three failures" if counts["failed"] >= 3 else "pending backlog >12"
                    break
            if not retired:
                final_event = gate.seal_active(reason="source_eof")
                if final_event is not None and peer:
                    await delivery.handle_vad_event(final_event)
                elif final_event is not None:
                    await process([final_event], admitted_end)
            ingress_end = time.perf_counter() - origin
            pending_at_ingress_end = pending()
            sealed_awaiting_terminal = len(segments) - len(active) - terminal_count
            drain_deadline = time.perf_counter() + 45
            while (
                terminal_count < len(segments) - len(active)
                and time.perf_counter() < drain_deadline
            ):
                await asyncio.sleep(0.05)
            if terminal_count < len(segments) - len(active):
                stopped = stopped or "45s drain bound"
                client = getattr(adapter.backend, "_recognizer", None)
                if hasattr(client, "force_close"):
                    await client.force_close()
            await final_queue.join()
            total_wall = time.perf_counter() - origin
            pending_after_drain = pending()
            for row in segments.values():
                if row["status"] == "open":
                    row["status"] = "dropped"
                    row["failure_reason"] = stopped or "no terminal"
                    counts["dropped"] += 1
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    rows = list(segments.values())
    turns = source_coverage(manifest["turns"], rows, channels)
    attempts = adapter.gpu_events
    waits = [e["gpu_queue_wait_seconds"] * 1000 for e in attempts if e["kind"] == "decode_timing"]
    native_ms = [
        e["decode_seconds"] * 1000
        for e in attempts
        if e["kind"] == "decode_attempt" and "decode_seconds" in e
    ]
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    cases = {
        channel: boundary_cases(manifest["turns"], rows, channel, manifest["language"])
        for channel in channels
    }
    smart_turn_state = smart_turn.snapshot if smart_turn is not None else None
    single_speaker = "partner_turns" in manifest
    return {
        "segmentation": "peer-delivery" if peer else "self-vad",
        "vad_policy": policy,
        "window": {
            "replay_window_id": manifest["replay_window_id"],
            "kind": (
                f"single-speaker {manifest['speaker_id']} track"
                if single_speaker
                else "mixed two-speaker window"
            ),
        },
        "partner_leakage": (
            {
                channel: partner_leakage(
                    manifest["partner_turns"],
                    manifest["turns"],
                    rows,
                    channel,
                    manifest["language"],
                )
                for channel in channels
            }
            if single_speaker
            else None
        ),
        "production_paths": PEER_PATHS if peer else SELF_PATHS,
        "boundary_totals": {channel: boundary_totals(found) for channel, found in cases.items()},
        "boundary_cases": cases,
        "smart_turn": (
            {
                "availability": smart_turn_state.availability,
                "inference_count": smart_turn_state.inference_count,
                "busy_skip_count": smart_turn_state.busy_skip_count,
                "late_count": smart_turn_state.late_count,
                "last_error": smart_turn_state.last_error,
            }
            if smart_turn_state is not None
            else None
        ),
        "language": manifest["language"],
        "variant": variant,
        "duration_s": manifest["duration_s"],
        "channels": channels,
        "admitted_source_end_s": admitted_end,
        "ingress_wall_s": ingress_end,
        "total_wall_s": total_wall,
        "counts": dict(counts),
        "segments": len(rows),
        "counts_by_channel": {
            c: dict(Counter(r["status"] for r in rows if r["channel"] == c)) for c in channels
        },
        (
            "sampled_peak_pending_including_active_lower_bound"
            if adapter.gpu
            else "max_pending_including_active"
        ): max_pending,
        "sealed_awaiting_terminal_at_ingress_end": sealed_awaiting_terminal,
        "pending_at_ingress_end": pending_at_ingress_end,
        "pending_after_drain": pending_after_drain,
        "recovery_after_ingress_s": total_wall - ingress_end,
        "stop_reason": stopped,
        "segment_speech_end_to_consumer_ms": percentiles(
            [r.get("speech_end_to_consumer_ms") for r in rows if r["status"] == "final"]
        ),
        "source_turn_speech_end_to_consumer_ms": percentiles(
            [r["speech_end_to_consumer_ms"] for r in turns]
        ),
        "endpoint_ms": percentiles([r.get("endpoint_ms") for r in rows]),
        "queue_wait_ms": percentiles(
            waits if adapter.gpu else [r.get("queue_wait_ms") for r in rows]
        ),
        "decode_ms": percentiles(native_ms if adapter.gpu else [r.get("decode_ms") for r in rows]),
        "final_consumer_queue_ms": percentiles([r.get("final_consumer_queue_ms") for r in rows]),
        "endpoint_multi_source_turn_segments": sum(
            len(r.get("source_turn_ids", [])) > 1 for r in rows
        ),
        "source_turns": turns,
        "queue_timeline": timeline,
        "gpu_queue_events": list(attempts),
        "boundary": (
            "1x PCM -> frozen Silero Self endpoint -> scoped app sessions -> terminal event -> experiment consumer. "
            "Shared GPU queue has 12s speech-end TTL and eight pending slots per channel; CPU FIFO pending TTL 12s. "
            "GPU queue_wait_ms measures enqueue to dequeue for decode_timing events; decode_ms is native for GPU, "
            "app decode for CPU. GPU depth snapshots sample ingress and worker dispatch, not every enqueue; "
            "the sampled peak is a lower bound. A sealed turn can still be awaiting submission at ingress end. "
            "Per-event failures/expiry retained. Bypasses capture-owner ingress/retention. "
            "Not GUI, translation, network or displayed-caption timing."
        ),
        "contention": (
            "Same gated PCM and seal mirrored to Self then Peer (synthetic simultaneous load, not two independent microphones)."
            if len(channels) > 1
            else None
        ),
        "speech_end": "Shared clean-source estimate inside source annotations; not acoustic or lexical ground truth.",
    }
