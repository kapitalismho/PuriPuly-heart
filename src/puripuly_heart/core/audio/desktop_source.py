from __future__ import annotations

import contextlib
import logging
import platform
import queue
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Sequence

import janus
import numpy as np

from puripuly_heart.core.audio.format import AudioFrameF32
from puripuly_heart.core.audio.native_audio import (
    close_loopback_manager,
    native_audio_lock,
    open_loopback_manager,
)
from puripuly_heart.core.audio.source import (
    AudioSourceOpenFailure,
    CaptureProgressionSnapshot,
    PhysicalCaptureProgression,
)
from puripuly_heart.core.diagnostics import exception_diagnostics
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.runtime.logging import emit_basic_log

logger = logging.getLogger(__name__)

_CALLBACK_WARNING_MIN_INTERVAL_S = 1.0


@dataclass(frozen=True, slots=True)
class DesktopLoopbackDevice:
    index: int
    name: str
    channels: int
    sample_rate_hz: int


@dataclass(frozen=True, slots=True)
class DesktopLoopbackDeviceResolution:
    device: DesktopLoopbackDevice | None
    used_default_fallback: bool


@dataclass(slots=True)
class DesktopLoopbackDeviceResolver:
    devices: Sequence[DesktopLoopbackDevice | str]
    default_device: DesktopLoopbackDevice | str | None = None

    def resolve(self, *, saved_device_name: str) -> DesktopLoopbackDevice | str | None:
        return self.resolve_with_metadata(saved_device_name=saved_device_name).device

    def resolve_with_metadata(self, *, saved_device_name: str) -> DesktopLoopbackDeviceResolution:
        if saved_device_name:
            for device in self.devices:
                if self._device_name(device) == saved_device_name:
                    return DesktopLoopbackDeviceResolution(
                        device=device, used_default_fallback=False
                    )

        return DesktopLoopbackDeviceResolution(
            device=self.default_device,
            used_default_fallback=bool(saved_device_name and self.default_device is not None),
        )

    @staticmethod
    def _device_name(device: DesktopLoopbackDevice | str) -> str:
        if isinstance(device, DesktopLoopbackDevice):
            return device.name
        return str(device)


@dataclass(slots=True)
class DesktopLoopbackAudioSource:
    device_name: str = ""
    frames_per_buffer: int = 1024
    max_queue_frames: int = 64

    _queue: janus.Queue[AudioFrameF32 | None] = field(init=False, repr=False)
    _stream: Any = field(init=False, default=None, repr=False)
    _manager: Any = field(init=False, default=None, repr=False)
    _closed: bool = field(init=False, default=False)
    _actual_sample_rate_hz: int = field(init=False, repr=False)
    _resolved_device: DesktopLoopbackDevice = field(init=False, repr=False)
    _used_default_fallback: bool = field(init=False, default=False, repr=False)
    _callback_status_count: int = field(init=False, default=0, repr=False)
    _queue_drop_count: int = field(init=False, default=0, repr=False)
    _last_callback_status: object | None = field(init=False, default=None, repr=False)
    _last_reported_callback_status_count: int = field(init=False, default=0, repr=False)
    _last_reported_queue_drop_count: int = field(init=False, default=0, repr=False)
    _last_callback_warning_monotonic_s: float = field(init=False, default=float("-inf"), repr=False)
    _progression: PhysicalCaptureProgression = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.frames_per_buffer <= 0:
            raise ValueError("frames_per_buffer must be > 0")
        if self.max_queue_frames <= 0:
            raise ValueError("max_queue_frames must be > 0")

        pyaudio = _import_pyaudiowpatch()
        self._queue = janus.Queue(maxsize=self.max_queue_frames)

        manager = open_loopback_manager(pyaudio)
        self._manager = manager
        try:
            devices = _enumerate_loopback_devices(manager)
            selection_failures: list[Exception] = []
            default_device = _get_default_loopback_device(manager, selection_failures)
            resolution = DesktopLoopbackDeviceResolver(
                devices=devices, default_device=default_device
            ).resolve_with_metadata(saved_device_name=self.device_name)
            resolved = resolution.device
            if not isinstance(resolved, DesktopLoopbackDevice):
                failure = RuntimeError("No Windows loopback output device is available")
                if selection_failures:
                    failure.failure_diagnostics = exception_diagnostics(
                        ExceptionGroup("loopback device resolution failed", selection_failures),
                        component="capture.peer",
                        operation="device_resolution",
                        code="capture.peer.source_open_failed",
                    )
                raise failure
            if resolution.used_default_fallback:
                emit_basic_log(
                    logger,
                    "[Peer · Capture] The selected loopback device is unavailable; "
                    "the default loopback device is active.",
                    level=logging.WARNING,
                )

            self._resolved_device = resolved
            self._actual_sample_rate_hz = resolved.sample_rate_hz
            self._used_default_fallback = resolution.used_default_fallback
            self._progression = PhysicalCaptureProgression(sample_rate_hz=resolved.sample_rate_hz)

            continue_flag = getattr(pyaudio, "paContinue", 0)
            float32_format = getattr(pyaudio, "paFloat32")

            def _callback(in_data, _frame_count, _time_info, status_flags):
                if self._closed:
                    return (None, continue_flag)
                if status_flags:
                    self._callback_status_count += 1
                    self._last_callback_status = status_flags
                if in_data:
                    try:
                        samples = np.frombuffer(in_data, dtype=np.float32).copy()
                        derived_frame_count = int(samples.size // resolved.channels)
                        frame_count = (
                            int(_frame_count)
                            if isinstance(_frame_count, int)
                            and not isinstance(_frame_count, bool)
                            and _frame_count > 0
                            else derived_frame_count
                        )
                        capture = self._progression.observe_frame(
                            sample_count=frame_count,
                            observed_at_monotonic_s=time.monotonic(),
                            unknown_discontinuity=bool(status_flags),
                        )
                        frame = AudioFrameF32(
                            samples=samples,
                            sample_rate_hz=self._actual_sample_rate_hz,
                            channels=self._resolved_device.channels,
                            capture=capture,
                        )
                        self._queue.sync_q.put_nowait(frame)
                        self._progression.mark_admitted(capture)
                    except queue.Full:
                        self._queue_drop_count += 1
                        return (None, continue_flag)
                return (None, continue_flag)

            with native_audio_lock:
                stream = manager.open(
                    format=float32_format,
                    channels=resolved.channels,
                    rate=resolved.sample_rate_hz,
                    input=True,
                    input_device_index=resolved.index,
                    frames_per_buffer=self.frames_per_buffer,
                    stream_callback=_callback,
                )
                self._stream = stream
                stream.start_stream()
        except Exception as exc:
            try:
                self._close_native_resources()
            except Exception as cleanup_exc:
                failure = ExceptionGroup(
                    "desktop capture setup and cleanup failed", [exc, cleanup_exc]
                )
                failure.failure_diagnostics = exception_diagnostics(
                    failure,
                    component="capture.peer",
                    operation="source_open",
                    code="capture.peer.source_open_failed",
                    fields={"cleanup_confirmed": False},
                )
                raise AudioSourceOpenFailure(self, failure) from None
            self._queue.close()
            raise

    @property
    def resolved_device_name(self) -> str:
        return self._resolved_device.name

    @property
    def resolved_device_index(self) -> int:
        return self._resolved_device.index

    @property
    def resolved_channels(self) -> int:
        return self._resolved_device.channels

    @property
    def actual_sample_rate_hz(self) -> int:
        return self._actual_sample_rate_hz

    @property
    def used_default_fallback(self) -> bool:
        return self._used_default_fallback

    @property
    def callback_status_count(self) -> int:
        return self._callback_status_count

    @property
    def queue_drop_count(self) -> int:
        return self._queue_drop_count

    @property
    def last_callback_status(self) -> object | None:
        return self._last_callback_status

    @property
    def capture_progression_snapshot(self) -> CaptureProgressionSnapshot:
        return self._progression.snapshot

    async def frames(self) -> AsyncIterator[AudioFrameF32]:
        while True:
            item = await self._queue.async_q.get()
            if item is None:
                return
            self._report_callback_warnings_from_consumer()
            yield item

    def _report_callback_warnings_from_consumer(self) -> None:
        callback_status_count = self._callback_status_count
        queue_drop_count = self._queue_drop_count
        status_new_count = callback_status_count - self._last_reported_callback_status_count
        drop_new_count = queue_drop_count - self._last_reported_queue_drop_count
        if status_new_count <= 0 and drop_new_count <= 0:
            return

        now = time.monotonic()
        if now - self._last_callback_warning_monotonic_s < _CALLBACK_WARNING_MIN_INTERVAL_S:
            return

        self._last_callback_warning_monotonic_s = now
        self._last_reported_callback_status_count = callback_status_count
        self._last_reported_queue_drop_count = queue_drop_count
        with contextlib.suppress(Exception):
            emit_basic_log(
                logger,
                "[Peer · Capture] Audio callback interruption observed · "
                "Callback events %s (+%s) · Dropped frames %s (+%s)",
                callback_status_count,
                max(0, status_new_count),
                queue_drop_count,
                max(0, drop_new_count),
                level=logging.WARNING,
            )

    async def close(self) -> None:
        if self._closed and self._stream is None and self._manager is None:
            return
        self._closed = True

        try:
            await run_owned_thread_call(self._close_native_resources)
        finally:
            try:
                self._queue.sync_q.put_nowait(None)
            except queue.Full, janus.SyncQueueShutDown:
                pass
            self._queue.close()
            await self._queue.wait_closed()

    def _close_native_resources(self) -> None:
        failures: list[Exception] = []
        stream = self._stream
        if stream is not None:
            try:
                with native_audio_lock:
                    stream.stop_stream()
            except Exception as exc:
                failures.append(exc)
            try:
                with native_audio_lock:
                    stream.close()
            except Exception as exc:
                failures.append(exc)
            else:
                self._stream = None
        manager = self._manager
        if manager is not None:
            try:
                close_loopback_manager(manager)
            except Exception as exc:
                failures.append(exc)
            else:
                self._manager = None
        if failures:
            failure = ExceptionGroup("desktop capture cleanup failed", failures)
            failure.failure_diagnostics = exception_diagnostics(
                failure,
                component="capture.peer",
                operation="cleanup",
                code="capture.peer.cleanup_failed",
                fields={"cleanup_confirmed": self._stream is None and self._manager is None},
            )
            raise failure


def _import_pyaudiowpatch() -> Any:
    if platform.system() != "Windows":
        raise RuntimeError("Desktop loopback capture requires Windows")

    import pyaudiowpatch as pyaudio  # type: ignore

    return pyaudio


def _enumerate_loopback_devices(manager: Any) -> list[DesktopLoopbackDevice]:
    return [_coerce_device_info(info) for info in manager.get_loopback_device_info_generator()]


def _get_default_loopback_device(
    manager: Any, failures: list[Exception]
) -> DesktopLoopbackDevice | None:
    try:
        return _coerce_device_info(manager.get_default_wasapi_loopback())
    except Exception as exc:
        failures.append(exc)
    try:
        default_output = manager.get_default_wasapi_device(deviceType="output")
        if default_output is None:
            return None
        analogue = manager.get_wasapi_loopback_analogue_by_dict(default_output)
        return _coerce_device_info(analogue)
    except Exception as exc:
        failures.append(exc)
    return None


def _coerce_device_info(info: Any) -> DesktopLoopbackDevice:
    if not isinstance(info, dict):
        raise TypeError("loopback device info must be a dictionary")

    index = int(info.get("index", -1))
    name = str(info.get("name", "") or "")
    channels = int(
        info.get(
            "maxInputChannels",
            info.get(
                "max_input_channels",
                info.get("maxOutputChannels", info.get("max_output_channels", 0)),
            ),
        )
        or 0
    )
    channels = max(channels, 1)
    sample_rate_raw = info.get("defaultSampleRate", info.get("default_sample_rate", 48000.0))
    sample_rate_hz = int(round(float(sample_rate_raw or 48000.0)))

    if index < 0 or not name:
        raise ValueError("loopback device info is missing a usable index or name")

    return DesktopLoopbackDevice(
        index=index,
        name=name,
        channels=channels,
        sample_rate_hz=sample_rate_hz,
    )
