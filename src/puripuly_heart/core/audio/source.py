from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol

import janus
import numpy as np

from puripuly_heart.config.audio_host_api import normalize_input_host_api
from puripuly_heart.core.audio.format import (
    AudioCaptureDiscontinuity,
    AudioCaptureSpan,
    AudioFrameF32,
)
from puripuly_heart.core.audio.native_audio import (
    close_input_stream,
    import_sounddevice,
    native_audio_lock,
    open_input_stream,
)
from puripuly_heart.core.diagnostics import exception_diagnostics
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.runtime.logging import emit_basic_log

logger = logging.getLogger(__name__)

_CALLBACK_WARNING_MIN_INTERVAL_S = 1.0


@dataclass(frozen=True, slots=True)
class SoundDeviceInputMetadata:
    device_idx: int | None
    name: str | None
    max_input_channels: int | None
    default_samplerate: float | None
    metadata_status: str
    failure_diagnostics: ErrorDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class SelfMicCaptureChannelDecision:
    device_idx: int | None
    internal_channels: int
    preferred_capture_channels: int
    metadata: SoundDeviceInputMetadata


@dataclass(frozen=True, slots=True)
class MicrophoneTestRouteObservation:
    saved_host_api: str
    actual_host_api: str
    requested_device: str
    hostapi_index: int | None
    resolved_device_idx: int | None
    resolved_device_name: str | None
    should_attempt_open: bool
    wasapi_auto_convert: bool = False
    wasapi_exclusive: bool = False
    failure_diagnostics: ErrorDiagnostics | None = None


def _input_metadata_from_info(
    *,
    device_idx: int | None,
    info: object,
    ok_status: str,
    invalid_status: str,
) -> SoundDeviceInputMetadata:
    if not hasattr(info, "get"):
        return SoundDeviceInputMetadata(
            device_idx=device_idx,
            name=None,
            max_input_channels=None,
            default_samplerate=None,
            metadata_status=invalid_status,
            failure_diagnostics=_metadata_failure(ValueError()),
        )

    get_value = info.get  # type: ignore[attr-defined]
    name_value = get_value("name", None)
    name = str(name_value) if name_value is not None else None

    try:
        max_input_channels = int(get_value("max_input_channels", 0) or 0)
    except Exception as exc:
        return SoundDeviceInputMetadata(
            device_idx=device_idx,
            name=name,
            max_input_channels=None,
            default_samplerate=None,
            metadata_status=invalid_status,
            failure_diagnostics=_metadata_failure(exc),
        )

    samplerate_value = get_value("default_samplerate", None)
    if samplerate_value is None:
        default_samplerate = None
    else:
        try:
            default_samplerate = float(samplerate_value)
        except Exception:
            default_samplerate = None

    if max_input_channels <= 0:
        return SoundDeviceInputMetadata(
            device_idx=device_idx,
            name=name,
            max_input_channels=max_input_channels,
            default_samplerate=default_samplerate,
            metadata_status=invalid_status,
            failure_diagnostics=_metadata_failure(ValueError()),
        )

    return SoundDeviceInputMetadata(
        device_idx=device_idx,
        name=name,
        max_input_channels=max_input_channels,
        default_samplerate=default_samplerate,
        metadata_status=ok_status,
    )


def _metadata_failure(exception: BaseException) -> ErrorDiagnostics:
    return exception_diagnostics(
        exception,
        component="capture.self",
        operation="device_metadata",
        code="capture.self.device_metadata_failed",
    )


def query_sounddevice_input_metadata(device_idx: int | None) -> SoundDeviceInputMetadata:
    sd = import_sounddevice()

    if device_idx is None:
        try:
            info = sd.query_devices(kind="input")
        except Exception as exc:
            return SoundDeviceInputMetadata(
                device_idx=None,
                name=None,
                max_input_channels=None,
                default_samplerate=None,
                metadata_status="query_failed",
                failure_diagnostics=_metadata_failure(exc),
            )
        return _input_metadata_from_info(
            device_idx=None,
            info=info,
            ok_status="default_resolved",
            invalid_status="unavailable",
        )

    try:
        devices = sd.query_devices()
    except Exception as exc:
        return SoundDeviceInputMetadata(
            device_idx=device_idx,
            name=None,
            max_input_channels=None,
            default_samplerate=None,
            metadata_status="query_failed",
            failure_diagnostics=_metadata_failure(exc),
        )

    if device_idx < 0 or device_idx >= len(devices):
        return SoundDeviceInputMetadata(
            device_idx=device_idx,
            name=None,
            max_input_channels=None,
            default_samplerate=None,
            metadata_status="invalid",
            failure_diagnostics=_metadata_failure(IndexError()),
        )

    return _input_metadata_from_info(
        device_idx=device_idx,
        info=devices[device_idx],
        ok_status="ok",
        invalid_status="invalid",
    )


def determine_self_mic_capture_channels(
    *,
    device_idx: int | None,
    internal_channels: int,
    metadata: SoundDeviceInputMetadata | None = None,
) -> SelfMicCaptureChannelDecision:
    if internal_channels <= 0:
        raise ValueError("internal_channels must be > 0")

    resolved_metadata = metadata or query_sounddevice_input_metadata(device_idx)
    max_input_channels = resolved_metadata.max_input_channels
    if (
        resolved_metadata.metadata_status in {"ok", "default_resolved"}
        and max_input_channels is not None
        and max_input_channels > 0
    ):
        preferred_capture_channels = min(max_input_channels, 2)
    else:
        preferred_capture_channels = internal_channels

    return SelfMicCaptureChannelDecision(
        device_idx=device_idx,
        internal_channels=internal_channels,
        preferred_capture_channels=preferred_capture_channels,
        metadata=resolved_metadata,
    )


def _sounddevice_mapping_get(item: object, key: str, default: object = None) -> object:
    getter = getattr(item, "get", None)
    if callable(getter):
        return getter(key, default)
    return default


def _sounddevice_device_name(item: object) -> str | None:
    value = _sounddevice_mapping_get(item, "name", None)
    return str(value) if value is not None else None


def _sounddevice_input_channels(item: object) -> int:
    try:
        return int(_sounddevice_mapping_get(item, "max_input_channels", 0) or 0)
    except Exception:
        return 0


def _sounddevice_device_hostapi_index(item: object) -> int | None:
    value = _sounddevice_mapping_get(item, "hostapi", None)
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _microphone_test_observation(
    *,
    saved_host_api: str,
    actual_host_api: str,
    requested_device: str,
    hostapi_index: int | None,
    resolved_device_idx: int | None,
    resolved_device_name: str | None,
    should_attempt_open: bool,
    wasapi_auto_convert: bool,
    wasapi_exclusive: bool,
    resolution_exception: BaseException | None = None,
) -> MicrophoneTestRouteObservation:
    return MicrophoneTestRouteObservation(
        saved_host_api=saved_host_api,
        actual_host_api=actual_host_api,
        requested_device=requested_device,
        hostapi_index=hostapi_index,
        resolved_device_idx=resolved_device_idx,
        resolved_device_name=resolved_device_name,
        failure_diagnostics=(
            exception_diagnostics(
                resolution_exception,
                component="capture.self",
                operation="device_resolution",
                code="capture.self.device_resolution_failed",
            )
            if resolution_exception is not None
            else None
        ),
        should_attempt_open=should_attempt_open,
        wasapi_auto_convert=wasapi_auto_convert,
        wasapi_exclusive=wasapi_exclusive,
    )


def _microphone_test_device_idx_resolves(
    devices: list[object],
    device_idx: int,
    *,
    hostapi_index: int | None,
) -> bool:
    if device_idx < 0 or device_idx >= len(devices):
        return False
    info = devices[device_idx]
    if _sounddevice_input_channels(info) <= 0:
        return False
    if hostapi_index is None:
        return True
    return _sounddevice_device_hostapi_index(info) == hostapi_index


def _resolve_microphone_test_requested_device_idx(
    devices: list[object],
    *,
    requested_device: str,
    hostapi_index: int | None,
) -> int | None:
    with contextlib.suppress(ValueError):
        idx = int(requested_device)
        if _microphone_test_device_idx_resolves(
            devices,
            idx,
            hostapi_index=hostapi_index,
        ):
            return idx

    requested_device_lower = requested_device.lower()
    for idx, info in enumerate(devices):
        if not _microphone_test_device_idx_resolves(
            devices,
            idx,
            hostapi_index=hostapi_index,
        ):
            continue
        name = _sounddevice_device_name(info) or ""
        if name.lower() == requested_device_lower:
            return idx
    return None


def observe_microphone_test_route(
    *,
    saved_host_api: str | None = "",
    requested_device: str | None = "",
) -> MicrophoneTestRouteObservation:
    """Resolve the manual microphone-test route without hidden fallback.

    ``device_idx=None`` remains an openable route only for true Auto/system-default
    testing, where both the normalized Host API and requested device are blank.
    Any explicit Host API or device miss returns a neutral observation and sets
    ``should_attempt_open`` to ``False`` for the downstream capture/logging layer.
    """

    profile = normalize_input_host_api(saved_host_api)
    saved_value = profile.saved_value
    actual_host_api = profile.actual_host_api
    requested_value = str(requested_device or "").strip()

    if not actual_host_api and not requested_value:
        return _microphone_test_observation(
            saved_host_api=saved_value,
            actual_host_api=actual_host_api,
            requested_device=requested_value,
            hostapi_index=None,
            resolved_device_idx=None,
            resolved_device_name=None,
            should_attempt_open=True,
            wasapi_auto_convert=profile.wasapi_auto_convert,
            wasapi_exclusive=profile.wasapi_exclusive,
        )

    sd = import_sounddevice()

    hostapi_index: int | None = None
    hostapis: list[object] = []
    if actual_host_api:
        try:
            hostapis = list(sd.query_hostapis())
        except Exception as exc:
            return _microphone_test_observation(
                saved_host_api=saved_value,
                actual_host_api=actual_host_api,
                requested_device=requested_value,
                hostapi_index=None,
                resolved_device_idx=None,
                resolved_device_name=None,
                should_attempt_open=False,
                wasapi_auto_convert=profile.wasapi_auto_convert,
                wasapi_exclusive=profile.wasapi_exclusive,
                resolution_exception=exc,
            )

        for idx, item in enumerate(hostapis):
            name = str(_sounddevice_mapping_get(item, "name", "") or "")
            if name.lower() == actual_host_api.lower():
                hostapi_index = idx
                break
        if hostapi_index is None:
            return _microphone_test_observation(
                saved_host_api=saved_value,
                actual_host_api=actual_host_api,
                requested_device=requested_value,
                hostapi_index=None,
                resolved_device_idx=None,
                resolved_device_name=None,
                should_attempt_open=False,
                wasapi_auto_convert=profile.wasapi_auto_convert,
                wasapi_exclusive=profile.wasapi_exclusive,
            )

    try:
        devices = list(sd.query_devices())
    except Exception as exc:
        return _microphone_test_observation(
            saved_host_api=saved_value,
            actual_host_api=actual_host_api,
            requested_device=requested_value,
            hostapi_index=hostapi_index,
            resolved_device_idx=None,
            resolved_device_name=None,
            should_attempt_open=False,
            wasapi_auto_convert=profile.wasapi_auto_convert,
            wasapi_exclusive=profile.wasapi_exclusive,
            resolution_exception=exc,
        )

    resolved_device_idx: int | None = None
    if requested_value:
        resolved_device_idx = _resolve_microphone_test_requested_device_idx(
            devices,
            requested_device=requested_value,
            hostapi_index=hostapi_index,
        )
    elif hostapi_index is not None:
        default_input = _sounddevice_mapping_get(
            hostapis[hostapi_index],
            "default_input_device",
            None,
        )
        if type(default_input) is int and _microphone_test_device_idx_resolves(
            devices,
            default_input,
            hostapi_index=hostapi_index,
        ):
            resolved_device_idx = default_input

    resolved_device_name = (
        _sounddevice_device_name(devices[resolved_device_idx])
        if resolved_device_idx is not None
        else None
    )
    return _microphone_test_observation(
        saved_host_api=saved_value,
        actual_host_api=actual_host_api,
        requested_device=requested_value,
        hostapi_index=hostapi_index,
        resolved_device_idx=resolved_device_idx,
        resolved_device_name=resolved_device_name,
        should_attempt_open=resolved_device_idx is not None,
        wasapi_auto_convert=profile.wasapi_auto_convert,
        wasapi_exclusive=profile.wasapi_exclusive,
    )


@dataclass(frozen=True, slots=True)
class CaptureProgressionSnapshot:
    capture_epoch: int
    next_callback_sequence: int
    next_source_sample: int
    admitted_source_end_sample: int | None
    unknown_discontinuity_count: int


class PhysicalCaptureProgression:
    def __init__(self, *, sample_rate_hz: int) -> None:
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        self.sample_rate_hz = sample_rate_hz
        self._capture_epoch = 0
        self._next_callback_sequence = 0
        self._next_source_sample = 0
        self._admitted_capture_epoch: int | None = None
        self._admitted_source_end_sample: int | None = None
        self._unknown_discontinuity_count = 0
        self._lock = threading.Lock()

    @property
    def snapshot(self) -> CaptureProgressionSnapshot:
        with self._lock:
            return CaptureProgressionSnapshot(
                capture_epoch=self._capture_epoch,
                next_callback_sequence=self._next_callback_sequence,
                next_source_sample=self._next_source_sample,
                admitted_source_end_sample=self._admitted_source_end_sample,
                unknown_discontinuity_count=self._unknown_discontinuity_count,
            )

    def observe_frame(
        self,
        *,
        sample_count: int,
        observed_at_monotonic_s: float,
        unknown_discontinuity: bool = False,
    ) -> AudioCaptureSpan:
        if sample_count <= 0:
            raise ValueError("sample_count must be positive")
        with self._lock:
            if unknown_discontinuity:
                self._capture_epoch += 1
                self._next_source_sample = 0
                self._unknown_discontinuity_count += 1
            start_sample = self._next_source_sample
            end_sample = start_sample + sample_count
            sequence = self._next_callback_sequence
            self._next_callback_sequence += 1
            self._next_source_sample = end_sample
            discontinuity = self._discontinuity_before(
                capture_epoch=self._capture_epoch,
                start_sample=start_sample,
                observed_at_monotonic_s=observed_at_monotonic_s,
                force_unknown=unknown_discontinuity,
            )
            duration_s = sample_count / self.sample_rate_hz
            return AudioCaptureSpan(
                capture_epoch=self._capture_epoch,
                callback_sequence=sequence,
                source_sample_rate_hz=self.sample_rate_hz,
                source_start_sample=start_sample,
                source_end_sample=end_sample,
                source_start_monotonic_s=observed_at_monotonic_s - duration_s,
                source_end_monotonic_s=observed_at_monotonic_s,
                discontinuity_before=discontinuity,
            )

    def mark_admitted(self, span: AudioCaptureSpan) -> None:
        with self._lock:
            self._admitted_capture_epoch = span.capture_epoch
            self._admitted_source_end_sample = span.source_end_sample

    def observe_unknown_discontinuity(self, *, observed_at_monotonic_s: float) -> None:
        _ = observed_at_monotonic_s
        with self._lock:
            self._capture_epoch += 1
            self._next_source_sample = 0
            self._unknown_discontinuity_count += 1

    def _discontinuity_before(
        self,
        *,
        capture_epoch: int,
        start_sample: int,
        observed_at_monotonic_s: float,
        force_unknown: bool,
    ) -> AudioCaptureDiscontinuity | None:
        admitted_epoch = self._admitted_capture_epoch
        admitted_end = self._admitted_source_end_sample
        if force_unknown or (admitted_epoch is not None and admitted_epoch != capture_epoch):
            return AudioCaptureDiscontinuity(
                kind="unknown_loss",
                lost_source_samples=None,
                observed_at_monotonic_s=observed_at_monotonic_s,
            )
        if (
            admitted_epoch == capture_epoch
            and admitted_end is not None
            and start_sample > admitted_end
        ):
            return AudioCaptureDiscontinuity(
                kind="known_loss",
                lost_source_samples=start_sample - admitted_end,
                observed_at_monotonic_s=observed_at_monotonic_s,
            )
        return None


class AudioSource(Protocol):
    async def frames(self) -> AsyncIterator[AudioFrameF32]: ...
    async def close(self) -> None: ...


class AudioSourceOpenFailure(RuntimeError):
    def __init__(self, source: AudioSource, failure: Exception) -> None:
        super().__init__("audio_source_open_cleanup_failed")
        self.source = source
        self.failure = failure
        diagnostics = getattr(failure, "failure_diagnostics", None)
        self.failure_diagnostics = (
            diagnostics
            if isinstance(diagnostics, ErrorDiagnostics)
            else exception_diagnostics(
                failure,
                component="capture.self",
                operation="source_open",
                code="capture.self.source_open_failed",
                fields={"cleanup_confirmed": False},
            )
        )


@dataclass(slots=True)
class SoundDeviceAudioSource(AudioSource):
    """Audio source using sounddevice/PortAudio.

    If sample_rate_hz is None, the device's default sample rate is used.
    This is important for WASAPI which may not support arbitrary sample rates.
    """

    sample_rate_hz: int | None = None
    channels: int = 1
    device: int | str | None = None
    blocksize: int | None = None
    wasapi_auto_convert: bool = False
    wasapi_exclusive: bool = False
    max_queue_frames: int = 64

    _queue: janus.Queue[AudioFrameF32 | None] = field(init=False, repr=False)
    _stream: object = field(init=False, repr=False)
    _closed: bool = field(init=False, default=False)
    _close_complete: bool = field(init=False, default=False, repr=False)
    _native_close_complete: bool = field(init=False, default=False, repr=False)
    _native_close_error: Exception | None = field(init=False, default=None, repr=False)
    _actual_sample_rate_hz: int = field(init=False, repr=False)
    _opened_channels: int = field(init=False, repr=False)
    _frame_channels: int = field(init=False, repr=False)
    _callback_status_count: int = field(init=False, default=0, repr=False)
    _queue_drop_count: int = field(init=False, default=0, repr=False)
    _last_callback_status: object | None = field(init=False, default=None, repr=False)
    _last_reported_callback_status_count: int = field(init=False, default=0, repr=False)
    _last_reported_queue_drop_count: int = field(init=False, default=0, repr=False)
    _last_callback_warning_monotonic_s: float = field(init=False, default=float("-inf"), repr=False)
    _progression: PhysicalCaptureProgression = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sample_rate_hz is not None and self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be > 0 or None")
        if self.channels <= 0:
            raise ValueError("channels must be > 0")
        if self.max_queue_frames <= 0:
            raise ValueError("max_queue_frames must be > 0")

        sd = import_sounddevice()

        needs_wasapi_settings = self.wasapi_auto_convert or self.wasapi_exclusive
        wasapi_settings = getattr(sd, "WasapiSettings", None)
        if needs_wasapi_settings and wasapi_settings is None:
            raise RuntimeError("WASAPI settings support is unavailable in sounddevice")

        self._queue = janus.Queue(maxsize=self.max_queue_frames)
        self._opened_channels = self.channels
        self._frame_channels = self.channels

        def _callback(indata, _frames, _time, status):  # called from PortAudio thread
            if self._closed:
                return
            if status:
                self._callback_status_count += 1
                self._last_callback_status = status

            try:
                samples = np.asarray(indata, dtype=np.float32).copy()
                if samples.ndim == 2 and samples.shape[-1] > 0:
                    frame_channels = int(samples.shape[-1])
                    sample_count = int(samples.shape[0])
                else:
                    frame_channels = self._opened_channels
                    sample_count = int(samples.size // frame_channels)
                self._frame_channels = frame_channels
                capture = self._progression.observe_frame(
                    sample_count=sample_count,
                    observed_at_monotonic_s=time.monotonic(),
                    unknown_discontinuity=bool(status),
                )
                frame = AudioFrameF32(
                    samples=samples,
                    sample_rate_hz=self._actual_sample_rate_hz,
                    channels=frame_channels,
                    capture=capture,
                )
                self._queue.sync_q.put_nowait(frame)
                self._progression.mark_admitted(capture)
            except queue.Full:
                self._queue_drop_count += 1
                return

        stream_kwargs = {
            "samplerate": self.sample_rate_hz,  # None = use device default
            "channels": self.channels,
            "dtype": "float32",
            "callback": _callback,
            "device": self.device,
            "blocksize": self.blocksize or 0,
        }
        if needs_wasapi_settings:
            stream_kwargs["extra_settings"] = wasapi_settings(
                exclusive=self.wasapi_exclusive,
                auto_convert=self.wasapi_auto_convert,
            )

        stream = open_input_stream(sd, **stream_kwargs)
        self._stream = stream
        try:
            actual_sample_rate_hz = int(stream.samplerate)
            self._actual_sample_rate_hz = actual_sample_rate_hz
            self._progression = PhysicalCaptureProgression(sample_rate_hz=actual_sample_rate_hz)
            with native_audio_lock:
                stream.start()
        except Exception as exc:
            self._closed = True
            try:
                self._close_native()
            except Exception as cleanup_exc:
                failure = ExceptionGroup("Audio source open and cleanup failed", [exc, cleanup_exc])
                raise AudioSourceOpenFailure(self, failure) from failure
            finally:
                self._queue.close()
            self._close_complete = True
            raise
        self._opened_channels = self.channels

    def opened_input_metadata(self) -> dict:
        sd = import_sounddevice()

        actual_device = self._stream.device
        if isinstance(actual_device, tuple):
            actual_device = actual_device[0]
        metadata = sd.query_devices(actual_device, "input")
        api = sd.query_hostapis(metadata["hostapi"])
        return dict(
            device_index=actual_device,
            name=metadata["name"],
            host_api=api["name"],
            sample_rate=self.actual_sample_rate_hz,
            channels=self.opened_channels,
        )

    @property
    def actual_sample_rate_hz(self) -> int:
        return self._actual_sample_rate_hz

    @property
    def requested_channels(self) -> int:
        return self.channels

    @property
    def opened_channels(self) -> int:
        return self._opened_channels

    @property
    def frame_channels(self) -> int:
        return self._frame_channels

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
            self._frame_channels = item.channels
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
                "[Self · Capture] Audio callback interruption observed · "
                "Callback events %s (+%s) · Dropped frames %s (+%s)",
                callback_status_count,
                max(0, status_new_count),
                queue_drop_count,
                max(0, drop_new_count),
                level=logging.WARNING,
            )

    async def close(self) -> None:
        if self._close_complete:
            return
        self._closed = True
        try:
            await run_owned_thread_call(self._close_native)
            self._close_complete = True
        except asyncio.CancelledError as exc:
            if self._native_close_error is not None:
                raise self._native_close_error from exc
            self._close_complete = self._native_close_complete
            raise
        finally:
            try:
                self._queue.sync_q.put_nowait(None)
            except Exception:
                pass
            self._queue.close()
            with contextlib.suppress(Exception):
                await self._queue.wait_closed()

    def _close_native(self) -> None:
        self._native_close_error = None
        if self._native_close_complete:
            return
        failures: list[Exception] = []
        try:
            with native_audio_lock:
                self._stream.stop()
        except Exception as exc:
            failures.append(exc)
        try:
            close_input_stream(self._stream)
        except Exception as exc:
            failures.append(exc)
        else:
            self._native_close_complete = True
        if len(failures) == 1:
            self._native_close_error = failures[0]
        elif failures:
            self._native_close_error = ExceptionGroup(
                "Audio source native cleanup failed", failures
            )
        if self._native_close_error is not None:
            raise self._native_close_error


def resolve_sounddevice_input_device(*, host_api: str = "", device: str = "") -> int | None:
    host_api = (host_api or "").strip()
    device = (device or "").strip()
    if not host_api and not device:
        return None

    sd = import_sounddevice()

    hostapis = sd.query_hostapis()
    devices = sd.query_devices()

    hostapi_index: int | None = None
    if host_api:
        for idx, item in enumerate(hostapis):
            name = str(item.get("name", "") or "")
            if name.lower() == host_api.lower():
                hostapi_index = idx
                break

    if device:
        with contextlib.suppress(ValueError):
            idx = int(device)
            if 0 <= idx < len(devices) and int(devices[idx].get("max_input_channels", 0) or 0) > 0:
                hostapi_value = devices[idx].get("hostapi")
                if hostapi_value is None:
                    hostapi_value = -1
                if hostapi_index is None or int(hostapi_value) == hostapi_index:
                    return idx

    if hostapi_index is not None and not device:
        default_input = hostapis[hostapi_index].get("default_input_device")
        if isinstance(default_input, int) and default_input >= 0:
            return default_input

    for idx, info in enumerate(devices):
        if int(info.get("max_input_channels", 0) or 0) <= 0:
            continue
        hostapi_value = info.get("hostapi")
        if hostapi_value is None:
            hostapi_value = -1
        if hostapi_index is not None and int(hostapi_value) != hostapi_index:
            continue
        if device:
            name = str(info.get("name", "") or "")
            if name.lower() != device.lower():
                continue
        return idx

    return None


import contextlib  # keep main logic compact
