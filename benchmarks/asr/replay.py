from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from contextlib import AsyncExitStack
from uuid import uuid4

import numpy as np
from adapters import record_native, record_native_error, seal, turn_request
from score import percentiles

from puripuly_heart.core.stt.backend import STTProviderTurnTerminal
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart, VadGating
from puripuly_heart.core.vad.silero import SileroVadOnnx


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
    gate = VadGating(
        SileroVadOnnx(root / "src/puripuly_heart/data/vad/silero_vad.onnx"),
        sample_rate_hz=16000,
        ring_buffer_ms=500,
        speech_threshold=0.3,
        continuation_threshold=0.2,
        hangover_ms=500,
    )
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

    async with AsyncExitStack() as stack:
        for channel in channels:
            session = sessions[channel] = await adapter.session(channel, epochs[channel])
            stack.push_async_callback(session.close)
        if not adapter.gpu:
            coord = observe_cpu_queue(sessions["self"], adapter.observed, segments)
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
                await process(gate.process_chunk(chunk), source_end)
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
                if final_event is not None:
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
    return {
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
