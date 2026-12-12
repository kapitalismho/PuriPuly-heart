"""Compare an already-running SteamVR session using only an owned synthetic caption child.

Run on Windows from the candidate checkout: .venv/Scripts/python.exe
scripts/measure_vr_caption_motion.py --exe PATH [--mode compatibility]. Start SteamVR
and the authorized workload separately. Output is JSON; no image readback, launches
of SteamVR/VRChat, or changes to settings. HMD state is not physical observation.
Native stage timings are read after child exit and matched by scene revision, not
by compositor frame or wall-clock window.
A separate post-input health check and owned shutdown receipt gate completion.
The health check samples the owner; it does not prove continuous quiescence.

Prepare the 220 ms Basic scroll one-wearing playlist without OpenVR: --rehearsal --trial-exe PATH
--output FRESH_DIR. Retain the separate session.json command card and its report hash.
Only the authorized operator runs it, with SteamVR and the workload already up.
The native cue labels case and variant; the console numbers them. Use --control
COMMAND --output LIVE_DIR --attempt N (current.json); stop needs no attempt.
Observe takes --note "wearer feedback" during review. No microphone or capture.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes as ct
import hashlib
import json
import os
import platform
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from ctypes import wintypes as win
from dataclasses import replace
from pathlib import Path

from puripuly_heart.core.overlay.bridge import OverlayBridge
from puripuly_heart.core.overlay.manifest import OVERLAY_CONTRACT_VERSION, OverlayLaunchManifest
from puripuly_heart.core.overlay.protocol import (
    NativeFreshRenderGenerations,
    NativeFreshRenderTargets,
    NativeQuietTailEpisode,
    NativeQuietTailEpisodes,
    OverlayPresentationBlock,
    OverlayPresentationSnapshot,
)

if __package__:
    from . import vr_caption_trial as trial
else:
    import vr_caption_trial as trial

WINDOW_SECONDS = 0.250
FINAL_SETTLE_SECONDS = {"normal": 0.250, "compatibility": 0.550}
SETTLEMENT_TIMEOUT_SECONDS = 4
OPENVR_UNKNOWN_OVERLAY = 10
ORIGIN = time.perf_counter()
TRACE_NAME = "caption-motion-timing.json"
TRACE_MAX_RECORDS = 512
TRACE_MAX_BYTES = 2 * 1024 * 1024
TRACE_LOSS_FIELDS = ("dropped_records", "logger_dropped_records", "reliable_delivery_failures")
TRACE_FAILURE_FIELDS = ("primary_failure_reason", "cleanup_failure_reason")
TIMED_STAGES = {
    "render_returned": ("success", ("cpu_prepare_us", "cpu_render_us")),
    "readiness_observed": ("ready", ("readiness_us",)),
    "submission_attempted": ("attempted", ()),
    "submission_returned": ("success", ("submission_return_us",)),
}
HANDOFF_STAGES = tuple(TIMED_STAGES)


class TrackedPose(ct.Structure):
    _fields_ = [
        ("transform", ct.c_float * 12),
        ("velocity", ct.c_float * 3),
        ("angular_velocity", ct.c_float * 3),
        ("result", ct.c_int32),
        ("valid", ct.c_bool),
        ("connected", ct.c_bool),
    ]


class FrameTiming(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32)
        for name in ("size", "index", "presents", "mis_presented", "dropped", "reprojection_flags")
    ] + [
        ("system_seconds", ct.c_double),
        *[
            (name, ct.c_float)
            for name in (
                "pre_submit_gpu_ms",
                "post_submit_gpu_ms",
                "total_gpu_ms",
                "compositor_gpu_ms",
                "compositor_cpu_ms",
                "idle_cpu_ms",
                "client_interval_ms",
                "present_call_ms",
                "wait_for_present_ms",
                "submit_ms",
                "wait_get_poses_ms",
                "new_poses_ms",
                "new_frame_ms",
                "update_start_ms",
                "update_end_ms",
                "render_start_ms",
            )
        ],
        ("hmd_pose", TrackedPose),
        ("vsyncs_ready", ct.c_uint32),
        ("vsyncs_to_view", ct.c_uint32),
        ("transfer_latency_ms", ct.c_float),
    ]


def bind(library, name, result, *arguments):
    fn = getattr(library, name)
    fn.restype, fn.argtypes = result, arguments
    return fn


class OpenVR:
    """Windows x64 function tables pinned to openvr v2.15.6's headers/openvr_capi.h."""

    def __init__(self, dll: Path):
        self.dll = ct.CDLL(str(dll))
        self.shutdown = bind(self.dll, "VR_ShutdownInternal", None)
        self.interface = bind(
            self.dll, "VR_GetGenericInterface", ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_int)
        )
        self.describe = bind(
            self.dll, "VR_GetVRInitErrorAsEnglishDescription", ct.c_char_p, ct.c_int
        )

    def presence(self):
        return {
            "runtime_installed": bind(self.dll, "VR_IsRuntimeInstalled", ct.c_bool)(),
            "hmd_present": bind(self.dll, "VR_IsHmdPresent", ct.c_bool)(),
        }

    def entry(self, version, slot, result, *arguments):
        error = ct.c_int()
        table = self.interface(b"FnTable:" + version, ct.byref(error))
        if not table or error.value:
            raise self.failure(version.decode(), error.value)
        address = (ct.c_void_p * (slot + 1)).from_address(table)[slot]
        if address is None:
            raise RuntimeError(f"Missing OpenVR entry {version!r} slot {slot}")
        return ct.WINFUNCTYPE(result, *arguments)(address)

    def failure(self, stage, code):
        return RuntimeError(f"{stage}: {code} {self.describe(code).decode(errors='replace')}")

    def __enter__(self):
        init = bind(self.dll, "VR_InitInternal", ct.c_uint32, ct.POINTER(ct.c_int), ct.c_int)
        error = ct.c_int()
        init(ct.byref(error), 3)
        if error.value:
            raise self.failure("VR_InitInternal(background)", error.value)
        try:
            system = b"IVRSystem_026"
            self.activity = self.entry(system, 16, ct.c_int, ct.c_uint32)
            self.connected = self.entry(system, 21, ct.c_bool, ct.c_uint32)
            self.property = self.entry(
                system, 23, ct.c_float, ct.c_uint32, ct.c_int, ct.POINTER(ct.c_int)
            )
            self.runtime_version = self.entry(system, 49, ct.c_char_p)
            self.frame_timings = self.entry(
                b"IVRCompositor_029", 11, ct.c_uint32, ct.POINTER(FrameTiming), ct.c_uint32
            )
            self.scene_focus_process = self.entry(b"IVRCompositor_029", 24, ct.c_uint32)
            overlay = b"IVROverlay_028"
            self.find = self.entry(overlay, 0, ct.c_int, ct.c_char_p, ct.POINTER(ct.c_uint64))
            self.pid = self.entry(overlay, 10, ct.c_uint32, ct.c_uint64)
            self.visible = self.entry(overlay, 45, ct.c_bool, ct.c_uint64)
            self.texel_aspect = self.entry(
                overlay, 19, ct.c_int, ct.c_uint64, ct.POINTER(ct.c_float)
            )
            self.texture_size = self.entry(
                overlay, 66, ct.c_int, ct.c_uint64, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32)
            )
        except BaseException:
            self.shutdown()
            raise
        return self

    def __exit__(self, *_):
        self.shutdown()

    def hmd_state(self):
        error = ct.c_int()
        rate = float(self.property(0, 2002, ct.byref(error)))
        return {
            "hmd_connected": self.connected(0),
            "hmd_activity_enum": self.activity(0),
            "refresh_hz": rate if not error.value and rate > 0 else None,
            "refresh_property_error": error.value,
            "has_compositor_scene_focus": bool(self.scene_focus_process()),
        }

    def overlay_state(self, instance, process):
        handle = ct.c_uint64()
        key = f"com.puripuly.heart.overlay.{instance}".encode()
        error = self.find(key, ct.byref(handle))
        if error:
            return {"lookup_error": error}
        if self.pid(handle) != process:
            return {"render_pid_matches_child": False, "runtime_visible": None}
        width, height, aspect = ct.c_uint32(), ct.c_uint32(), ct.c_float()
        size_error = self.texture_size(handle, ct.byref(width), ct.byref(height))
        aspect_error = self.texel_aspect(handle, ct.byref(aspect))
        return {
            "render_pid_matches_child": True,
            "runtime_visible": self.visible(handle),
            "texture_size": None if size_error else [width.value, height.value],
            "texel_aspect": None if aspect_error else aspect.value,
            "texture_size_error": size_error,
            "texel_aspect_error": aspect_error,
        }

    def frames(self):
        records = (FrameTiming * 256)()
        records[0].size = ct.sizeof(FrameTiming)
        count = self.frame_timings(records, len(records))
        return {frame.index: frame for frame in records[:count]}


def frame_summary(before, after):
    if not before or not after:
        return {"available": False, "boundary_frame_counts": [len(before), len(after)]}
    latest = max(before)
    frames = [frame for index, frame in after.items() if index > latest]
    gaps = max(after) - latest - len(frames)
    return {
        "available": bool(frames),
        "previous_latest_index": latest,
        "latest_index": max(after),
        "frames": len(frames),
        "missing_frames": gaps,
        "hmd_pose_valid_count": sum(f.hmd_pose.valid for f in frames),
        "dropped": sum(f.dropped for f in frames),
        "mis_presented": sum(f.mis_presented for f in frames),
        "reprojected_for_cpu": sum(bool(f.reprojection_flags & 0x01) for f in frames),
        "reprojected_for_gpu": sum(bool(f.reprojection_flags & 0x02) for f in frames),
        "motion_smoothed": sum(bool(f.reprojection_flags & 0x08) for f in frames),
        "reprojection_flags_counts": {
            str(flag): sum(f.reprojection_flags == flag for f in frames)
            for flag in sorted({f.reprojection_flags for f in frames})
        },
        **{
            key: {"median": statistics.median(values), "max": max(values)} if values else None
            for key in (
                "total_gpu_ms",
                "compositor_gpu_ms",
                "post_submit_gpu_ms",
                "compositor_cpu_ms",
            )
            for values in [[float(getattr(f, key)) for f in frames]]
        },
    }


class ProcessCounters:
    def __init__(self, pid):
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        open_process = bind(kernel, "OpenProcess", win.HANDLE, win.DWORD, win.BOOL, win.DWORD)
        self.close = bind(kernel, "CloseHandle", win.BOOL, win.HANDLE)
        self.times = bind(
            kernel, "GetProcessTimes", win.BOOL, win.HANDLE, *[ct.POINTER(win.FILETIME)] * 4
        )
        self.handle = open_process(0x1000, False, pid)
        if not self.handle:
            raise ct.WinError(ct.get_last_error())

    def cpu_ms(self):
        values = [win.FILETIME() for _ in range(4)]
        if not self.times(self.handle, *[ct.byref(t) for t in values]):
            raise ct.WinError(ct.get_last_error())
        return sum((t.dwHighDateTime << 32) | t.dwLowDateTime for t in values[2:]) / 10_000

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close(self.handle)


def caption(channel, turn, main, *, language="en"):
    identity = f"{channel}:synthetic-{turn}"
    return OverlayPresentationBlock(
        id=identity,
        occupant_key=identity,
        appearance_seq=turn,
        channel=channel,
        block_variant="finalized",
        primary_text=main,
        secondary_text="原稿・synthetic original",
        secondary_enabled=True,
        primary_language=language,
        secondary_language="ja",
        logical_turn_key=identity,
        speaker_style="gold" if channel == "peer" else None,
    )


def scene(previous, blocks):
    revision = previous.revision + 1
    blocks = list(blocks)
    by_channel = {block.channel: block for block in blocks}
    return OverlayPresentationSnapshot(
        revision=revision,
        blocks=blocks,
        lower_slot=previous.retains_lower_slot(blocks),
        speaker_divider=True,
        native_fresh_render_generations=NativeFreshRenderGenerations(
            **dict.fromkeys(by_channel, revision)
        ),
        native_fresh_render_targets=NativeFreshRenderTargets(
            **{channel: block.id for channel, block in by_channel.items()}
        ),
        native_quiet_tail_episodes=NativeQuietTailEpisodes(
            **{
                channel: NativeQuietTailEpisode(
                    "final" if block.block_variant == "finalized" else "stream",
                    block.appearance_seq,
                )
                for channel, block in by_channel.items()
            }
        ),
    )


def effective_output(windows):
    for window in windows:
        if window["window"] == "unchanged_idle":
            state = window["overlay"]
            if state.get("render_pid_matches_child") and state.get("runtime_visible"):
                size, aspect = state.get("texture_size"), state.get("texel_aspect")
                if size == [3072, 396] and aspect == 0.5:
                    return "wide"
                if size == [1536, 396] and aspect == 1.0:
                    return "h2"
    return None


def workload():
    short = caption("self", 1, "Synthetic short caption")
    peer_source = "こんにちは 세계"
    wrapped = replace(
        caption(
            "peer", 2, "다국어 줄바꿈 테스트。これは画面に収まる日本語字幕です。" * 3, language="ko"
        ),
        secondary_text=peer_source,
    )
    preview = replace(wrapped, block_variant="active_peer", primary_text="", secondary_text="こん")
    fallback = replace(
        wrapped,
        primary_text=peer_source,
        primary_language="ja",
        secondary_enabled=False,
        peer_primary_is_source=True,
    )
    yield "cold_short", WINDOW_SECONDS, [(0, (short,))]
    yield "overlap_interims_and_source", 0.400, [
        (0, (short, preview)),
        (0.040, (short, replace(preview, secondary_text="こんにちは"))),
        (0.090, (short, fallback)),
    ]
    third = caption("self", 3, "Third turn")
    fourth = caption("peer", 4, "Fourth turn")
    fifth = caption("self", 5, "Interrupted turn")
    sixth = caption("peer", 6, "Arrived mid-push")
    yield "wrapped_translation", 0.400, [(0, (short, wrapped))]
    yield "first_push", 0.400, [(0, (wrapped, third))]
    yield "repeat_push", 0.400, [(0, (third, fourth))]
    yield "interrupted_push", 0.400, [
        (0, (fourth, fifth)),
        (0.060, (fifth, sixth)),
    ]
    yield "unchanged_idle", 0.900, []
    yield "clear", 0.850, [
        (0, (sixth, caption("self", 7, "Clear while moving"))),
        (0.060, ()),
    ]
    yield "fresh_after_idle", WINDOW_SECONDS, [
        (0, (caption("self", 8, "Fresh after idle and clear"),))
    ]


async def drain_lines(stream, shutdown_events=None):
    records = []
    async for line in stream:
        text = line.decode(errors="replace").strip()
        payload = text.removeprefix("EVENT ")
        kind = "lifecycle"
        if "native_retry " in text:
            payload = text.split("native_retry ", 1)[1]
            kind = "native_retry"
        try:
            parsed = json.loads(payload)
        except ValueError:
            if (
                "startup_failure" in text
                or "renderer" in text
                or "runtime_failure" in text
                or "caption_motion_trace_write_failed" in text
            ):
                records.append(("diagnostic", text))
        else:
            if isinstance(parsed, dict):
                records.append((kind, parsed))
                if (
                    shutdown_events is not None
                    and text.startswith("EVENT ")
                    and parsed.get("type") == "shutdown_complete"
                ):
                    shutdown_events.append((time.perf_counter(), parsed))
    return records


async def drain_status(bridge, records, ready, status_changed):
    while True:
        event = await bridge.messages.get()
        if event.get("type") in {"overlay_ready", "owner_status", "startup_error", "runtime_error"}:
            records.append((time.perf_counter() - ORIGIN, event))
            status_changed.set()
        if event.get("type") == "overlay_ready":
            ready.set()


async def observe_settlement(bridge, statuses, status_changed, revision, minimum_seconds, index):
    covered_at = None
    while True:
        while index < len(statuses):
            _, status = statuses[index]
            index += 1
            if not (
                status.get("health_challenge_validated") is True
                and status.get("classification") == "healthy_idle"
                and status.get("latest_applied_revision") == revision
                and status.get("latest_handoff_revision") == revision
                and status.get("current_covered_handoff") is True
            ):
                continue
            if covered_at is None:
                covered_at = bridge.clock.now()
                first_challenge = status["health_challenge_id"]
            else:
                observed_seconds = status["health_challenge_issued_at"] - covered_at
                if observed_seconds >= minimum_seconds:
                    return {
                        "final_revision": revision,
                        "first_cover_challenge_id": first_challenge,
                        "settled_challenge_id": status["health_challenge_id"],
                        "minimum_seconds_after_cover": minimum_seconds,
                        "challenged_seconds_after_cover_observed": observed_seconds,
                    }
        status_changed.clear()
        await status_changed.wait()


def parent_shutdown_receipt(shutdown_events, requested_at, instance, generation):
    if requested_at is not None:
        for observed_at, event in shutdown_events:
            if (
                observed_at >= requested_at
                and event.get("overlay_instance_id") == instance
                and event.get("runtime_generation") == generation
                and event.get("stop_origin") == "parent"
                and event.get("stop_reason") == "app_requested"
                and event.get("cleanup_succeeded") is True
            ):
                return event
    return None


def nonnegative_int(value):
    return type(value) is int and value >= 0


def ordered_handoff_revisions(records):
    complete = set()
    pending = None
    next_stage = 0
    last_generation = last_attempt = -1
    preempted = stalled = -1
    for record in records:
        stage = record["stage"]
        if stage not in TIMED_STAGES:
            continue
        revision = record["scene_generation"]
        generation = record.get("render_generation")
        attempt = record.get("submission_attempt")
        identity = (revision, generation, attempt)
        outcome, durations = TIMED_STAGES[stage]
        if (
            stage == "render_returned"
            and record.get("reason") == "terminal_pose_recompose"
            and pending is not None
            and pending[0] == revision
            and HANDOFF_STAGES[next_stage] == "submission_attempted"
        ):
            pending, next_stage = None, 0
        if (
            stage != HANDOFF_STAGES[next_stage]
            or (pending is not None and identity != pending)
            or not nonnegative_int(generation)
            or not nonnegative_int(attempt)
            or not all(nonnegative_int(record.get(key)) for key in durations)
        ):
            return complete, "unordered_or_uncorrelated_handoff"
        if stage == "render_returned":
            if generation <= last_generation or attempt <= last_attempt:
                return complete, "reused_handoff_identity"
            last_generation, last_attempt = generation, attempt
        actual = record["outcome"]
        if stage == "readiness_observed" and actual in {"cancelled", "timed_out"}:
            if actual == "cancelled":
                preempted = max(preempted, revision)
            else:
                stalled = max(stalled, revision)
            pending, next_stage = None, 0
        elif actual != outcome:
            return complete, "handoff_stage_failed"
        elif stage == "submission_returned":
            complete.add(revision)
            if revision > preempted:
                preempted = -1
            if revision >= stalled:
                stalled = -1
            pending, next_stage = None, 0
        else:
            pending, next_stage = identity, next_stage + 1
    if pending is not None:
        return complete, "unfinished_handoff"
    if preempted >= 0 or stalled >= 0:
        return complete, "unresolved_readiness_termination"
    return complete, None


def correlate_native_trace(records, windows):
    by_revision = {
        revision: {"revision": revision, "input_window": window["window"], "record_sequences": []}
        for window in windows
        for revision, _, _ in window["inputs"]
    }
    complete_revisions, issue = ordered_handoff_revisions(records)
    for record in records:
        revision = record["scene_generation"]
        if record["stage"] in TIMED_STAGES and revision in by_revision:
            by_revision[revision]["record_sequences"].append(record["sequence"])
    for revision, correlation in by_revision.items():
        correlation["has_complete_handoff_timing"] = revision in complete_revisions
    missing = [
        window["inputs"][-1][0]
        for window in windows
        if window["inputs"] and window["inputs"][-1][0] not in complete_revisions
    ]
    return list(by_revision.values()), missing, issue


def read_native_trace(log_dir, reached_ready, exit_code, windows, *, probe_completed=False):
    unavailable = {"status": "incomplete" if reached_ready else "init_failed", "records": []}
    try:
        with (log_dir / TRACE_NAME).open("rb") as file:
            data = file.read(TRACE_MAX_BYTES + 1)
    except FileNotFoundError:
        return {**unavailable, "status": "missing" if reached_ready else "init_failed"}
    except OSError:
        return {**unavailable, "reason": "unreadable"}
    if len(data) > TRACE_MAX_BYTES:
        return {**unavailable, "reason": "size_limit_exceeded"}
    try:
        payload = json.loads(data)
    except ValueError, RecursionError:
        return {**unavailable, "reason": "invalid_json"}
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
        or type(payload.get("completed")) is not bool
        or not isinstance(payload.get("records"), list)
        or len(payload["records"]) > TRACE_MAX_RECORDS
        or not all(nonnegative_int(payload.get(key)) for key in TRACE_LOSS_FIELDS)
        or not all(
            key in payload and (payload[key] is None or isinstance(payload[key], str))
            for key in TRACE_FAILURE_FIELDS
        )
    ):
        return {**unavailable, "reason": "invalid_envelope"}
    records = payload["records"]
    if not all(
        isinstance(record, dict)
        and nonnegative_int(record.get("sequence"))
        and nonnegative_int(record.get("scene_generation"))
        and isinstance(record.get("stage"), str)
        and isinstance(record.get("outcome"), str)
        for record in records
    ):
        return {**unavailable, "reason": "invalid_record"}
    by_revision, missing, handoff_issue = correlate_native_trace(records, windows)
    payload["input_revision_correlations"] = by_revision
    payload["final_input_revisions_without_complete_handoff_timing"] = missing
    if not reached_ready:
        payload["status"] = "init_failed"
    elif any(payload[key] for key in TRACE_LOSS_FIELDS) or any(
        record["sequence"] != sequence for sequence, record in enumerate(records, 1)
    ):
        payload.update(status="lost", reason="reported_loss_or_sequence_gap")
    elif (
        not payload["completed"]
        or exit_code != 0
        or any(payload[key] is not None for key in TRACE_FAILURE_FIELDS)
    ):
        payload.update(status="incomplete", reason="owner_or_process_did_not_finish_cleanly")
    elif handoff_issue is not None:
        payload.update(status="incomplete", reason=handoff_issue)
    elif not records or not windows or missing:
        payload.update(status="incomplete", reason="missing_handoff_timing")
    elif not probe_completed:
        payload.update(status="incomplete", reason="missing_probe_completion_evidence")
    else:
        payload["status"] = "complete"
    return payload


async def run(vr, executable, version, mode, requested_output):
    instance = f"motion-probe-{secrets.token_hex(8)}"
    token = secrets.token_urlsafe()
    bridge = OverlayBridge(token, overlay_instance_id=instance)
    env = os.environ.copy()
    for key in (
        "PURIPULY_CAPTION_MOTION",
        "PURIPULY_OVERLAY_QUIET_TAIL_PROFILE",
        "PURIPULY_OVERLAY_HANDOFF_EXPERIMENT",
        "PURIPULY_LOG_PIPE_CHILD",
    ):
        env.pop(key, None)
    if requested_output == "h2":
        env["PURIPULY_CAPTION_MOTION"] = "h2"
    env["PURIPULY_CAPTION_MOTION_TRACE"] = "1"
    statuses, windows = [], []
    failure = None
    trace = {"status": "not_started", "records": []}
    reached_ready = False
    settlement = shutdown_requested_at = shutdown_receipt = after_exit_overlay = None
    shutdown_events = []
    with tempfile.TemporaryDirectory(prefix="caption-motion-") as root:
        await bridge.start()
        ready = asyncio.Event()
        status_changed = asyncio.Event()
        status_task = asyncio.create_task(drain_status(bridge, statuses, ready, status_changed))
        child = None
        try:
            manifest = OverlayLaunchManifest(
                OVERLAY_CONTRACT_VERSION,
                version,
                instance,
                bridge.url,
                token,
                os.getpid(),
                5000,
                root,
                "INFO",
                "en",
                vr_compatibility_mode=mode == "compatibility",
            )
            config = Path(root, "caption.json")
            config.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
            child = await asyncio.create_subprocess_exec(
                str(executable),
                "--config",
                str(config),
                env=env,
                cwd=root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout = asyncio.create_task(drain_lines(child.stdout, shutdown_events))
            stderr = asyncio.create_task(drain_lines(child.stderr))
            exited = asyncio.create_task(child.wait())
            readiness = asyncio.create_task(ready.wait())
            try:
                await asyncio.wait(
                    (readiness, exited), timeout=7, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                readiness.cancel()
                await asyncio.gather(readiness, return_exceptions=True)
            if not ready.is_set() or exited.done():
                raise RuntimeError(
                    "owned production child did not reach authenticated overlay_ready"
                )
            current = OverlayPresentationSnapshot()
            with ProcessCounters(child.pid) as counters:
                for label, length, events in workload():
                    before = vr.frames()
                    cpu = counters.cpu_ms()
                    start = time.perf_counter()
                    inputs = []
                    for offset, blocks in events:
                        await asyncio.sleep(max(0, start + offset - time.perf_counter()))
                        current = scene(current, blocks)
                        receipt = await bridge.replace_snapshot(current)
                        inputs.append(
                            (current.revision, receipt.outcome, time.perf_counter() - start)
                        )
                    await asyncio.sleep(max(0, start + length - time.perf_counter()))
                    elapsed = time.perf_counter() - start
                    cpu_ms = counters.cpu_ms() - cpu
                    after = vr.frames()
                    windows.append(
                        {
                            "window": label,
                            "elapsed_s": elapsed,
                            "at_s": start - ORIGIN,
                            "inputs": inputs,
                            "child_user_plus_kernel_ms": cpu_ms,
                            "hmd": vr.hmd_state(),
                            "overlay": vr.overlay_state(instance, child.pid),
                            "compositor_not_overlay_attributable": frame_summary(before, after),
                        }
                    )
                    if exited.done():
                        raise RuntimeError("owned production child exited during replay")
            settling = asyncio.create_task(
                observe_settlement(
                    bridge,
                    statuses,
                    status_changed,
                    current.revision,
                    FINAL_SETTLE_SECONDS[mode],
                    len(statuses),
                )
            )
            try:
                await asyncio.wait(
                    (settling, exited),
                    timeout=SETTLEMENT_TIMEOUT_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if exited.done():
                    raise RuntimeError("owned production child exited before final settlement")
                if not settling.done():
                    raise RuntimeError("final revision settlement was not observed")
                settlement = settling.result()
            finally:
                settling.cancel()
                await asyncio.gather(settling, return_exceptions=True)
            shutdown_requested_at = time.perf_counter()
            await bridge.broadcast_shutdown()
            await asyncio.wait_for(asyncio.shield(exited), timeout=3)
            if child.returncode:
                raise RuntimeError("owned production child returned non-zero after shutdown")
        except (RuntimeError, OSError, TimeoutError) as exc:
            failure = str(exc)
        finally:
            if child is not None:
                if child.returncode is None:
                    child.kill()
                    await child.wait()
                child_records = (await stdout) + (await stderr)
                shutdown_receipt = parent_shutdown_receipt(
                    shutdown_events, shutdown_requested_at, instance, bridge.runtime_generation
                )
                after_exit_overlay = vr.overlay_state(instance, child.pid)
                reached_ready = ready.is_set() or any(
                    kind == "lifecycle"
                    and record.get("type") == "overlay_ready"
                    and record.get("overlay_instance_id") == instance
                    for kind, record in child_records
                )
                trace = read_native_trace(
                    Path(manifest.log_dir),
                    reached_ready,
                    child.returncode,
                    windows,
                    probe_completed=(
                        failure is None
                        and settlement is not None
                        and shutdown_receipt is not None
                        and after_exit_overlay.get("lookup_error") == OPENVR_UNKNOWN_OVERLAY
                    ),
                )
            else:
                child_records = []
            status_task.cancel()
            await asyncio.gather(status_task, return_exceptions=True)
            await bridge.stop()
    if failure is None and trace["status"] != "complete":
        failure = f"native caption timing trace {trace['status']}"
    output = effective_output(windows)
    if failure is None and output != requested_output:
        failure = f"requested {requested_output}, observed {output or 'unknown'} overlay geometry"
    return {
        "requested_output": requested_output,
        "effective_output": output,
        "mode": mode,
        "returncode": child.returncode if child is not None else None,
        "failure": failure,
        "reached_ready": reached_ready,
        "native_caption_trace": trace,
        "windows": windows,
        "child_events": child_records,
        "owner_status": statuses,
        "bridge_receipts": [(r.scene_revision, r.outcome) for r in bridge.delivery_receipts],
        "after_exit_overlay": after_exit_overlay,
        "final_settlement": settlement,
        "parent_shutdown_requested": shutdown_requested_at is not None,
        "parent_shutdown_complete": shutdown_receipt,
    }


def runtime_processes():
    import psutil

    names = ("vrserver.exe", "vrcompositor.exe", "vrchat.exe")
    found = {name: [] for name in names}
    for process in psutil.process_iter(["pid", "name"]):
        name = (process.info["name"] or "").lower()
        if name in found:
            found[name].append(process.pid)
    missing = [name for name in names[:2] if not found[name]]
    if missing:
        raise RuntimeError(f"SteamVR must already be running; missing {', '.join(missing)}")
    return found


def hardware():
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    query = (
        "$ErrorActionPreference='Stop';"
        "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
        "@{cpu=@((Get-CimInstance Win32_Processor).Name);"
        "video=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)}"
        "| ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-Command", query],
            check=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
        return {"os": platform.platform(), **json.loads(result.stdout.decode("utf-8-sig"))}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"os": platform.platform(), "inventory_unavailable": str(exc)}


@contextmanager
def trial_runtime(executable):
    devices = hardware()
    processes = runtime_processes()
    with OpenVR(executable.with_name("openvr_api.dll")) as vr:
        state = vr.hmd_state()
        if not state["hmd_connected"] or state["refresh_hz"] is None:
            raise RuntimeError(f"connected HMD with reported refresh required: {state}")

        @contextmanager
        def measure(attempt):
            runtime_processes()
            before = vr.frames()
            try:
                yield
            finally:
                attempt["compositor_case_interval"] = frame_summary(before, vr.frames())

        yield {
            "hardware": devices,
            "processes": processes,
            "steamvr_version": (vr.runtime_version() or b"").decode(errors="replace"),
            "initial_hmd": state,
            "workload_limit": "Process presence does not establish scene, settings or representativeness.",
        }, measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--exe", type=Path, help="Staged production overlay exe with its DLL, hash and font"
    )
    action.add_argument(
        "--preflight",
        action="store_true",
        help="Inspect an already-running runtime and HMD state; no overlay launch",
    )
    action.add_argument(
        "--rehearsal",
        action="store_true",
        help="Offline D3D11 and decoded PNG comparison (requires Pillow); no OpenVR",
    )
    action.add_argument(
        "--session", action="store_true", help="Live playlist on already-running SteamVR"
    )
    action.add_argument("--control", choices=trial.COMMANDS, help="Send a bounded session command")
    parser.add_argument("--trial-exe", type=Path, help="Staged caption_motion_trial executable")
    parser.add_argument("--output", type=Path, help="Fresh run directory (existing for --control)")
    parser.add_argument(
        "--prepared", type=Path, help="Completed matching offline rehearsal directory"
    )
    parser.add_argument("--prepared-sha256", help="Rehearsal report hash from the offline card")
    parser.add_argument("--attempt", type=int, help="Attempt shown in current.json for --control")
    parser.add_argument("--note", help="Explicit feedback from the wearer for --control observe")
    parser.add_argument("--mode", choices=("normal", "compatibility"))
    parser.add_argument("--order", choices=("h2-wide", "wide-h2"))
    args = parser.parse_args()
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        parser.error("requires Windows x64")
    if args.session != (args.prepared_sha256 is not None):
        parser.error("--session requires --prepared-sha256 from the offline session card")
    if args.rehearsal or args.session or args.control:
        if args.mode or args.order:
            parser.error("--mode and --order apply to the production child probe")
        if not args.control and (args.note or args.attempt is not None):
            parser.error("--attempt and --note require --control")
        if args.control and (args.trial_exe or args.prepared):
            parser.error("--control uses only the session's --output directory")
        if args.output is None:
            parser.error("--output is required")
        try:
            if args.control:
                trial.send_control(args.output, args.control, args.attempt, args.note)
                return 0
            if args.trial_exe is None or args.session != (args.prepared is not None):
                parser.error("--trial-exe is required; --session also requires --prepared")
            return trial.execute(
                args.trial_exe,
                args.output,
                args.prepared,
                args.session,
                trial_runtime,
                prepared_sha256=args.prepared_sha256,
            )
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
    if any((args.trial_exe, args.prepared, args.output, args.note, args.attempt is not None)):
        parser.error("trial and control options do not apply to the production probe")
    args.mode = args.mode or "normal"
    args.order = args.order or "wide-h2"
    return asyncio.run(production_probe(args))


async def production_probe(args):
    repository = Path(__file__).resolve().parents[1]
    dll = repository / "third_party/openvr/win64/openvr_api.dll"
    result = {"physical_headset_observed": False}
    try:
        result["processes"] = runtime_processes()
        vr = OpenVR(dll)
        result["presence"] = vr.presence()
        with vr:
            result["steamvr_version"] = (vr.runtime_version() or b"").decode(errors="replace")
            result["initial_hmd"] = vr.hmd_state()
            if not args.preflight:
                executable = args.exe.resolve(strict=True)
                with executable.open("rb") as file:
                    result["exe_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
                check = await asyncio.create_subprocess_exec(
                    str(executable),
                    "--check-startup-contract",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    check_stdout, check_stderr = await asyncio.wait_for(
                        check.communicate(), timeout=5
                    )
                except TimeoutError:
                    check.kill()
                    await check.wait()
                    raise RuntimeError("startup contract check exceeded 5 seconds") from None
                if check.returncode:
                    raise RuntimeError(
                        f"startup contract check failed: {check.returncode}: {check_stderr!r}"
                    )
                contract = json.loads(check_stdout)
                if contract["contract_version"] != OVERLAY_CONTRACT_VERSION:
                    raise RuntimeError("native and Python bridge contract versions differ")
                result["app_version"] = contract["app_version"]
                result["runs"] = []
                for output in args.order.split("-"):
                    runtime_processes()
                    result["runs"].append(
                        await run(vr, executable, result["app_version"], args.mode, output)
                    )
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        result["failure"] = str(exc)
    print(json.dumps(result, indent=2))
    return int(
        "failure" in result or any(run["failure"] is not None for run in result.get("runs", []))
    )


if __name__ == "__main__":
    raise SystemExit(main())
