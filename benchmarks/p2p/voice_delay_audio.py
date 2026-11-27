from __future__ import annotations

import logging
import ntpath
import re
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from typing import Any

import numpy as np

_RATE = 48_000
_NS = 1_000_000_000
_BUFFER_FRAMES = _RATE // 50
_REFERENCE_BUFFER_FRAMES = _RATE // 100
_GAP_NS = 20_000_000
_MATERIAL_TIMING_NS = 60_000_000
_POLL_S = 0.02
_TAIL_NS = 250_000_000
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_CABLE_RENDER = "CABLE Input (VB-Audio Virtual Cable)"
_CABLE_REFERENCE = "CABLE Output (VB-Audio Virtual Cable)"
_LOOPBACK_SUFFIX = " [Loopback]"
_PATHS = {"same_pc_proctap", "same_pc_loopback", "device_mic"}
_MIX_INPUT_TERMS = (
    "vb-audio",
    "voicemeeter",
    "virtual",
    "loopback",
    "stereo mix",
    "what u hear",
    "what you hear",
    "wave out mix",
)
Chunk = tuple[int, np.ndarray]


def _load_wasapi():
    if sys.platform != "win32":
        raise RuntimeError("voice delay acquisition requires Windows WASAPI")
    import pyaudiowpatch

    return pyaudiowpatch


def _load_proctap():
    from proctap._native import ProcessLoopback

    from puripuly_heart.config.process_capture_platform import (
        get_process_capture_platform_availability,
    )
    from puripuly_heart.core.audio.process_source import ProcTapProcessAudioCaptureFactory

    availability = get_process_capture_platform_availability()
    if not availability.available:
        raise RuntimeError(f"ProcTap is unavailable: {availability.reason}")
    if not callable(getattr(ProcessLoopback, "is_process_specific", None)):
        raise RuntimeError("ProcTap cannot verify process-only capture")
    return ProcTapProcessAudioCaptureFactory()


def _numeric_index(index: int | None) -> bool:
    return type(index) is int and index >= 0


@contextmanager
def _listener_process(pid: int):
    import _winapi

    import psutil

    handle = _winapi.OpenProcess(
        _winapi.SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid
    )
    try:

        def check_alive() -> None:
            if _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_TIMEOUT:
                raise RuntimeError("the selected listener process exited")

        check_alive()
        process = psutil.Process(pid)
        with process.oneshot():
            if ntpath.basename(process.exe()).casefold() != "vrchat.exe":
                raise RuntimeError("the selected PID is not VRChat.exe")
            if process.username().casefold() != psutil.Process().username().casefold():
                raise RuntimeError("the selected PID is not owned by the current Windows user")
            profiles = [
                arg
                for arg in process.cmdline()[1:]
                if arg.casefold() == "--profile" or arg.casefold().startswith("--profile=")
            ]
            if profiles != ["--profile=1"]:
                raise RuntimeError("the selected VRChat.exe must have exactly --profile=1")
        check_alive()
        yield check_alive
    finally:
        _winapi.CloseHandle(handle)


def _device_inventory(manager, pa) -> list[dict]:
    wasapi = manager.get_host_api_info_by_type(pa.paWASAPI)
    devices = []
    for index in range(manager.get_device_count()):
        info = manager.get_device_info_by_index(index)
        if info["hostApi"] == wasapi["index"]:
            devices.append(
                {
                    "index": index,
                    "name": str(info["name"]),
                    "input_channels": int(info["maxInputChannels"]),
                    "output_channels": int(info["maxOutputChannels"]),
                    "loopback": bool(info["isLoopbackDevice"]),
                    "default_rate_hz": float(info["defaultSampleRate"]),
                    "default_input": index == wasapi["defaultInputDevice"],
                    "default_output": index == wasapi["defaultOutputDevice"],
                }
            )
    return devices


def _ordinary(endpoint: dict, direction: str) -> bool:
    other = "input" if direction == "output" else "output"
    return (
        not endpoint["loopback"]
        and endpoint[f"{direction}_channels"] > 0
        and endpoint[f"{other}_channels"] == 0
    )


def _cable_name_key(name: str) -> str:
    return re.sub(r"\s*([()])\s*", r"\1", name.strip()).casefold()


def _select_routes(
    path: str, device: int | None, pid: int | None, devices: list[dict], problems: list[str]
) -> dict:
    def cable(name: str, direction: str) -> dict | None:
        expected = _cable_name_key(name)
        matches = [d for d in devices if _cable_name_key(d["name"]) == expected]
        if len(matches) != 1 or not _ordinary(matches[0], direction):
            problems.append(
                f"expected one ordinary WASAPI {direction} named {name!r}; found "
                f"{[d['index'] for d in matches]}"
            )
            return None
        return matches[0]

    render = cable(_CABLE_RENDER, "output")
    reference = cable(_CABLE_REFERENCE, "input")
    listener = None
    listener_render = None
    if render and render["default_output"]:
        problems.append(
            "CABLE Input is the WASAPI default output; desktop audio could enter the reference"
        )
    if path not in _PATHS:
        problems.append(f"unknown audio path: {path!r}")
    elif path == "same_pc_proctap":
        if not _numeric_index(pid) or pid == 0:
            problems.append(
                "same_pc_proctap requires an explicit positive listener PID (--profile=1)"
            )
        if device is not None:
            problems.append("same_pc_proctap does not accept a listener device index")
    else:
        if pid is not None:
            problems.append(f"{path} does not accept a listener PID")
        if not _numeric_index(device):
            problems.append(f"{path} requires an explicit numeric WASAPI device index")
        else:
            listener = next((d for d in devices if d["index"] == device), None)
            if listener is None:
                problems.append(f"device {device} is not a WASAPI endpoint")
            elif path == "same_pc_loopback":
                name = listener["name"]
                render_name = name.removesuffix(_LOOPBACK_SUFFIX).casefold()
                paired = [
                    d
                    for d in devices
                    if d["name"].casefold() == render_name and _ordinary(d, "output")
                ]
                copies = [d for d in devices if d["name"].casefold() == name.casefold()]
                if not (
                    listener["loopback"]
                    and listener["input_channels"] > 0
                    and listener["output_channels"] == 0
                    and name.endswith(_LOOPBACK_SUFFIX)
                    and len(paired) == len(copies) == 1
                ):
                    problems.append(
                        "select a uniquely paired WASAPI [Loopback] input for the dedicated listener output"
                    )
                else:
                    listener_render = paired[0]
                    if listener_render["default_output"]:
                        problems.append(
                            "the WASAPI default output cannot be the dedicated listener loopback"
                        )
                    if "vb-audio" in render_name or render_name == _CABLE_RENDER.casefold():
                        problems.append("the listener loopback must not capture the VB-Audio cable")
            else:
                folded = listener["name"].casefold()
                if (
                    not _ordinary(listener, "input")
                    or any(term in folded for term in _MIX_INPUT_TERMS)
                    or sum(d["name"].casefold() == folded for d in devices) != 1
                    or (reference and listener["index"] == reference["index"])
                ):
                    problems.append(
                        "select an unambiguous ordinary WASAPI microphone, not a cable, virtual input or mix"
                    )
    return {
        "playback": render,
        "reference": reference,
        "listener": listener,
        "listener_render": listener_render,
    }


def _error(label: str, exc: Exception) -> str:
    return f"{label}: {type(exc).__name__}: {exc}"


def inspect_audio(path: str, device: int | None, pid: int | None) -> dict:
    problems: list[str] = []
    devices: list[dict] = []
    routes: dict = {}
    try:
        pa = _load_wasapi()
        with pa.PyAudio() as manager:
            devices = _device_inventory(manager, pa)
            routes = _select_routes(path, device, pid, devices, problems)
    except Exception as exc:
        problems.append(_error("WASAPI endpoint inventory unavailable", exc))
    if path == "same_pc_proctap":
        try:
            _load_proctap()
            if _numeric_index(pid) and pid != 0:
                with _listener_process(pid):
                    pass
        except Exception as exc:
            problems.append(_error("ProcTap preflight failed", exc))
    return {"problems": problems, "devices": devices, "routes": routes}


class _Input:
    def __init__(self, channels: int, trial_frames: int, *, process: bool = False):
        self.channels = channels
        self.process = process
        self.capacity_frames = trial_frames + 5 * _RATE
        self.capacity_buffers = self.capacity_frames // 48
        self.buffers: list[tuple[int, bytes, int]] = []
        self.frames = 0
        self.status: Counter[int] = Counter()
        self.storage_drop_count = 0
        self.malformed_count = 0
        self.accepting = False

    def record(self, stamp: int, data: bytes, frames: int, status: int = 0) -> None:
        if not self.accepting:
            return
        if status:
            self.status[status] += 1
        if not isinstance(data, bytes) or len(data) % (self.channels * 4):
            self.malformed_count += 1
            return
        count = len(data) // (self.channels * 4)
        if (
            type(frames) is not int
            or count == 0
            or (frames != count and not (self.process and frames == -1))
        ):
            self.malformed_count += 1
            return
        if len(self.buffers) >= self.capacity_buffers or self.frames + count > self.capacity_frames:
            self.storage_drop_count += 1
            return
        self.buffers.append((stamp, data, count))
        self.frames += count

    def callback(self, pa):
        def on_data(data, frames, _time_info, status):
            stamp = time.perf_counter_ns()
            self.record(stamp, data, frames, status)
            return None, pa.paContinue

        return on_data

    def proc_callback(self, data: bytes, frames: int) -> None:
        stamp = time.perf_counter_ns()
        self.record(stamp, data, frames)

    def problem(self) -> str | None:
        if self.status:
            return "PortAudio input status reported missing or compromised samples"
        if self.storage_drop_count:
            return "capture storage capacity exceeded"
        if self.malformed_count:
            return "malformed capture buffers"
        return None

    def finish(self) -> tuple[list[Chunk], dict, str | None]:
        chunks = []
        sizes: Counter[int] = Counter()
        gap_count = largest_gap_ns = largest_overlap_ns = nonfinite_count = 0
        previous = None
        for stamp, data, count in self.buffers:
            values = np.frombuffer(data, dtype="<f4").reshape(count, self.channels)
            mono = values[:, 0] if self.channels == 1 else values.mean(axis=1, dtype=np.float32)
            if not np.isfinite(mono).all():
                nonfinite_count += 1
            chunks.append((stamp, mono))
            sizes[count] += 1
            if previous is not None:
                excess = stamp - previous - count * _NS // _RATE
                largest_gap_ns = max(largest_gap_ns, excess)
                largest_overlap_ns = max(largest_overlap_ns, -excess)
                gap_count += excess > _GAP_NS
            previous = stamp
        max_buffer_ns = max(sizes, default=0) * _NS // _RATE
        stats = {
            "buffer_count": len(chunks),
            "sample_count": self.frames,
            "buffer_size_histogram_frames": dict(sizes),
            "first_arrival_ns": chunks[0][0] if chunks else None,
            "last_arrival_ns": previous,
            "arrival_gap_count": gap_count,
            "largest_arrival_gap_ms": largest_gap_ns / 1e6,
            "largest_arrival_overlap_ms": largest_overlap_ns / 1e6,
            "capture_storage_drop_count": self.storage_drop_count,
            "malformed_buffer_count": self.malformed_count,
            "nonfinite_buffer_count": nonfinite_count,
            "status_count": None if self.process else self.status.total(),
            "status_flag_count_by_value": None if self.process else dict(self.status),
            "device_drop_count": None,
            "buffer_timing_scale_ms": max_buffer_ns / 1e6 if sizes else None,
        }
        problem = self.problem()
        if not problem:
            if nonfinite_count:
                problem = "capture contained nonfinite audio"
            elif max(largest_gap_ns, largest_overlap_ns, max_buffer_ns) > _MATERIAL_TIMING_NS:
                problem = "capture arrival timing exceeded 60 ms (gap, overlap or buffered span)"
        return chunks, stats, problem


class _Output:
    def __init__(self, samples: np.ndarray, channels: int, pa):
        self.pa = pa
        self.channels = channels
        self.frames = len(samples)
        self.pcm = (samples if channels == 1 else np.repeat(samples, channels)).tobytes()
        self.submitted_frames = self.padding_frames = self.callback_count = 0
        self.status: Counter[int] = Counter()
        self.bad_frame_count = self.compromised_status_flags = 0

    def callback(self, _data, frames, _time_info, status):
        self.callback_count += 1
        if status:
            self.status[status] += 1
            self.compromised_status_flags |= status & ~self.pa.paPrimingOutput
        if frames <= 0:
            self.bad_frame_count += 1
            return None, self.pa.paAbort
        start = self.submitted_frames
        self.submitted_frames = min(self.frames, start + frames)
        stride = self.channels * 4
        data = self.pcm[start * stride : self.submitted_frames * stride]
        if self.submitted_frames == self.frames:
            padded = frames - (self.submitted_frames - start)
            self.padding_frames += padded
            return (data + bytes(padded * stride) if padded else data), self.pa.paComplete
        return data, self.pa.paContinue

    def problem(self) -> str | None:
        if self.bad_frame_count:
            return "playback requested an invalid buffer size"
        if self.compromised_status_flags:
            return "PortAudio playback status reported missing or compromised samples"
        return None

    def stats(self) -> dict:
        return {
            "requested_frames": self.frames,
            "submitted_frames": self.submitted_frames,
            "padding_frames": self.padding_frames,
            "callback_count": self.callback_count,
            "status_count": self.status.total(),
            "status_flag_count_by_value": dict(self.status),
        }


class _ProcTapErrors(logging.Handler):
    def __init__(self):
        super().__init__(logging.ERROR)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1


def _run_window(
    output,
    player: _Output,
    inputs: dict[str, _Input],
    input_streams: dict,
    check_process,
    proc_errors: _ProcTapErrors,
    stats: dict,
) -> None:
    start = stats["playback_start_requested_ns"] = time.perf_counter_ns()
    deadline = start + player.frames * _NS // _RATE + 2 * _NS
    output.start_stream()
    stopped = None
    while True:
        now = time.perf_counter_ns()
        check_process()
        if proc_errors.count:
            raise RuntimeError("ProcTap reported a backend error")
        if problem := player.problem():
            raise RuntimeError(problem)
        for name, recorder in inputs.items():
            if problem := recorder.problem():
                raise RuntimeError(f"{name}: {problem}")
        for name, stream in input_streams.items():
            if not stream.is_active():
                raise RuntimeError(f"{name} input stream stopped during the trial")
            if (
                (name == "reference" or stats["path"] == "device_mic")
                and now - start >= _NS
                and not inputs[name].buffers
            ):
                raise RuntimeError(f"{name} input did not deliver buffers during pre-roll")
        if stopped is None and not output.is_active():
            if player.submitted_frames != player.frames:
                raise RuntimeError("playback stopped before all stimulus frames were submitted")
            stopped = stats["playback_drained_observed_ns"] = time.perf_counter_ns()
        if stopped is None and now >= deadline:
            raise TimeoutError("playback did not drain before the deadline")
        if stopped is not None and now >= stopped + _TAIL_NS:
            return
        time.sleep(_POLL_S)


def capture_trial(
    path: str,
    device: int | None,
    pid: int | None,
    samples: np.ndarray,
    *,
    expected_routes: dict | None = None,
) -> tuple[list[Chunk], list[Chunk], dict]:
    stats: dict[str, Any] = {
        "path": path,
        "listener_pid": pid if path == "same_pc_proctap" else None,
        "sample_rate_hz": _RATE,
        "timestamp_basis": "perf_counter_ns at callback entry, assigned to the buffer's last sample",
        "timing_uncertainty": "Buffer duration is observable; backend and scheduling delay are not bounded by it.",
        "invalid_reason": None,
        "cleanup_confirmed": True,
    }
    if (
        samples.ndim != 1
        or samples.dtype != np.float32
        or len(samples) <= 5 * _RATE
        or not np.isfinite(samples).all()
        or np.any(samples[: 2 * _RATE])
        or np.any(samples[-3 * _RATE :])
    ):
        stats["invalid_reason"] = (
            "expected finite mono float32 at 48 kHz, including 2 s of pre-roll and 3 s of post-roll silence"
        )
        return [], [], stats

    problems: list[str] = []
    inputs: dict[str, _Input] = {}
    input_streams: dict = {}
    player = None
    proc_errors = _ProcTapErrors()
    stage = "WASAPI setup"
    with ExitStack() as resources:

        def clean(label, operation, *args):
            try:
                operation(*args)
            except Exception as exc:
                stats["cleanup_confirmed"] = False
                problems.append(_error(label, exc))

        try:
            pa = _load_wasapi()
            manager = pa.PyAudio()
            resources.callback(clean, "WASAPI termination failed", manager.terminate)
            stage = "WASAPI route validation"
            route_problems: list[str] = []
            routes = stats["routes"] = _select_routes(
                path, device, pid, _device_inventory(manager, pa), route_problems
            )
            if route_problems:
                raise RuntimeError("; ".join(route_problems))
            if expected_routes is not None and routes != expected_routes:
                raise RuntimeError(
                    "selected WASAPI endpoints changed since preflight; nothing was opened"
                )

            render = routes["playback"]
            player = _Output(samples, min(2, render["output_channels"]), pa)
            process_capture = None

            def check_process() -> None:
                pass

            if path == "same_pc_proctap":
                stage = "ProcTap setup"
                from puripuly_heart.core.audio.source import AudioSourceOpenFailure

                factory = _load_proctap()
                process_scope = _listener_process(pid)
                check_process = process_scope.__enter__()
                resources.callback(
                    clean,
                    "listener process handle cleanup failed",
                    lambda: process_scope.__exit__(None, None, None),
                )
                proc_logger = logging.getLogger("proctap")
                proc_logger.addHandler(proc_errors)
                resources.callback(proc_logger.removeHandler, proc_errors)

                def close_process(capture) -> None:
                    errors_before = proc_errors.count
                    capture.close()
                    if proc_errors.count != errors_before:
                        raise RuntimeError("ProcTap logged errors during shutdown")

                listener = inputs["listener"] = _Input(2, len(samples), process=True)
                check_process()
                try:
                    process_capture = factory.create(pid=pid, on_data=listener.proc_callback)
                except AudioSourceOpenFailure as exc:
                    resources.callback(clean, "ProcTap cleanup failed", close_process, exc.source)
                    raise
                resources.callback(clean, "ProcTap cleanup failed", close_process, process_capture)
                check_process()

            stage = "WASAPI stream open"
            for name in ("reference", "listener"):
                if name == "listener" and process_capture is not None:
                    continue
                endpoint = routes[name]
                channels = endpoint["input_channels"]
                recorder = inputs[name] = _Input(channels, len(samples))
                stream = input_streams[name] = manager.open(
                    format=pa.paFloat32,
                    rate=_RATE,
                    channels=channels,
                    input=True,
                    input_device_index=endpoint["index"],
                    frames_per_buffer=(
                        _REFERENCE_BUFFER_FRAMES if name == "reference" else _BUFFER_FRAMES
                    ),
                    stream_callback=recorder.callback(pa),
                    start=False,
                )
                resources.callback(clean, f"{name} stream close failed", stream.close)
            output = manager.open(
                format=pa.paFloat32,
                rate=_RATE,
                channels=player.channels,
                output=True,
                output_device_index=render["index"],
                frames_per_buffer=_BUFFER_FRAMES,
                stream_callback=player.callback,
                start=False,
            )
            resources.callback(clean, "playback stream close failed", output.close)

            stage = "capture start"
            stats["capture_admission_opened_ns"] = time.perf_counter_ns()
            for recorder in inputs.values():
                recorder.accepting = True
            check_process()
            if process_capture is not None:
                process_capture.start()
                check_process()
            for stream in input_streams.values():
                stream.start_stream()
            stage = "capture window"
            _run_window(output, player, inputs, input_streams, check_process, proc_errors, stats)
        except Exception as exc:
            problems.append(_error(stage, exc))
        finally:
            for recorder in inputs.values():
                recorder.accepting = False
            if "capture_admission_opened_ns" in stats:
                stats["capture_admission_closed_ns"] = time.perf_counter_ns()

    if player is not None:
        stats["playback"] = player.stats()
    if path == "same_pc_proctap":
        stats["proctap_backend_error_log_count"] = proc_errors.count
        if proc_errors.count:
            problems.append("ProcTap logged native read/conversion/stop errors")
    chunks_by_stream = {}
    for name, recorder in inputs.items():
        chunks, stats[name], problem = recorder.finish()
        chunks_by_stream[name] = chunks
        if problem:
            problems.append(f"{name}: {problem}")
        if not chunks:
            problems.append(f"{name}: no capture buffers arrived")
        elif name == "reference" or path == "device_mic":
            start = stats.get("playback_start_requested_ns")
            drained = stats.get("playback_drained_observed_ns")
            if start is not None and chunks[0][0] > start + _NS:
                problems.append(f"{name}: incomplete capture at the start of playback")
            if drained is not None and chunks[-1][0] < drained:
                problems.append(f"{name}: incomplete capture at the end of playback")
    stats["invalid_reason"] = "; ".join(dict.fromkeys(problems)) or None
    return chunks_by_stream.get("reference", []), chunks_by_stream.get("listener", []), stats
