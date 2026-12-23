from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.adapters.audio_test_sources import (
    LoopbackAudioTestSourceOpener,
    MicrophoneAudioTestSourceOpener,
)
from puripuly_heart.app.ports.audio_test import AudioTestSourceUnavailable
from puripuly_heart.app.wiring.wiring_composition import create_self_capture_source_adapter
from puripuly_heart.core.audio import native_audio
from puripuly_heart.core.audio.source import (
    MicrophoneTestRouteObservation,
    SoundDeviceAudioSource,
    determine_self_mic_capture_channels,
    observe_microphone_test_route,
)
from puripuly_heart.core.diagnostics import exception_diagnostics
from puripuly_heart.core.peer_capture import (
    PeerCaptureResolvedTarget,
    PeerCaptureTargetIntent,
    PeerCaptureTargetResolution,
    PeerCaptureTargetStatus,
)
from puripuly_heart.core.self_capture import SelfCaptureSessionConfig


@pytest.mark.asyncio
@pytest.mark.parametrize("host_api", ["", "Windows WASAPI"])
async def test_default_mic_follows_windows_changes_between_meter_and_talk(monkeypatch, host_api):
    current = 1
    cached = 0
    devices = [
        {"name": name, "max_input_channels": i + 1, "hostapi": 0}
        for i, name in enumerate(("Headset", "Desk"))
    ]

    def initialize():
        nonlocal cached
        cached = current

    class Stream:
        samplerate = 48000

        def __init__(self, *, device, channels, **_kwargs):
            self.device = cached if device is None else device
            if self.device != current or channels != current + 1:
                raise OSError("stale device or channel count")

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    def query_devices(device=None, kind=None):
        if device is not None:
            return devices[device]
        return devices[cached] if kind == "input" else devices

    def query_hostapis(index=None):
        api = {"name": "Windows WASAPI", "default_input_device": cached}
        return [api] if index is None else api

    sd = SimpleNamespace(
        _initialized=1,
        _terminate=lambda: None,
        _initialize=initialize,
        query_devices=query_devices,
        query_hostapis=query_hostapis,
        InputStream=Stream,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(native_audio, "sys", SimpleNamespace(platform="win32", modules=sys.modules))
    meter = MicrophoneAudioTestSourceOpener(
        saved_host_api=host_api,
        requested_device="",
        internal_channels=1,
        route_observer=observe_microphone_test_route,
        channel_decision=determine_self_mic_capture_channels,
        source_factory=SoundDeviceAudioSource,
        log_sink=lambda _line: None,
    )
    opened = await meter.open(on_acquired=lambda _: None)
    try:
        assert opened.device["name"] == "Desk"
        current = 0
        with native_audio.microphone_inventory():
            assert sd.query_devices(kind="input")["name"] == "Desk"
    finally:
        await opened.source.close()

    talk = create_self_capture_source_adapter(log_diagnostic=lambda *args, **kwargs: None)
    source = talk(SelfCaptureSessionConfig("local", (), (), (), 16000, input_host_api=host_api))
    try:
        assert source.opened_input_metadata()["name"] == "Headset"
        assert source.opened_channels == 1
    finally:
        await source.close()


def _route(*, attempt: bool = True, error: str | None = None) -> MicrophoneTestRouteObservation:
    return MicrophoneTestRouteObservation(
        saved_host_api="Windows WASAPI",
        actual_host_api="Windows WASAPI",
        requested_device="Desk Mic",
        hostapi_index=2,
        resolved_device_idx=7 if attempt else None,
        resolved_device_name="Desk Mic" if attempt else None,
        failure_diagnostics=(
            exception_diagnostics(
                LookupError(error),
                component="capture.self",
                operation="source_open",
                code="source_open_failed",
            )
            if error
            else None
        ),
        should_attempt_open=attempt,
    )


def _microphone(route, source_factory, logs=None) -> MicrophoneAudioTestSourceOpener:
    return MicrophoneAudioTestSourceOpener(
        saved_host_api="Windows WASAPI",
        requested_device="Desk Mic",
        internal_channels=1,
        route_observer=lambda **_kwargs: route,
        channel_decision=lambda **_kwargs: SimpleNamespace(preferred_capture_channels=2),
        source_factory=source_factory,
        log_sink=(logs if logs is not None else []).append,
    )


@pytest.mark.asyncio
async def test_microphone_route_miss_is_unavailable_without_opening() -> None:
    opened: list[object] = []

    with pytest.raises(AudioTestSourceUnavailable) as raised:
        await _microphone(_route(attempt=False, error="LookupError"), opened.append).open(
            on_acquired=lambda _source: None
        )

    assert (raised.value.reason, raised.value.cause) == ("input_route_unavailable", "LookupError")
    assert opened == []


@pytest.mark.asyncio
async def test_microphone_falls_back_to_internal_channels_and_reports_opened_device() -> None:
    calls: list[int] = []
    logs: list[str] = []

    class Source:
        def opened_input_metadata(self) -> dict[str, object]:
            return {"name": "Desk Mic (2- USB)", "host_api": "Windows WASAPI", "channels": 1}

    def factory(**kwargs):
        calls.append(kwargs["channels"])
        assert kwargs["device"] == 7
        if kwargs["channels"] == 2:
            raise OSError("invalid channel count")
        return Source()

    opened = await _microphone(_route(), factory, logs).open(on_acquired=lambda _source: None)

    assert calls == [2, 1]
    assert opened.device == {
        "kind": "input_device",
        "name": "Desk Mic (2- USB)",
        "host_api": "Windows WASAPI",
        "default_fallback": False,
        "metadata_availability": "observed",
    }
    assert any("channel fallback" in line for line in logs)
    (recovered,) = opened.recovery_diagnostics
    assert recovered.code == "source_open_failed"
    assert recovered.fields["exception_class"] == "OSError"
    assert "invalid channel count" not in repr(recovered)


class Resolver:
    def __init__(self, resolution: PeerCaptureTargetResolution) -> None:
        self.resolution = resolution
        self.targets: list[PeerCaptureTargetIntent] = []

    async def resolve(self, target: PeerCaptureTargetIntent) -> PeerCaptureTargetResolution:
        self.targets.append(target)
        return self.resolution


@pytest.mark.asyncio
async def test_loopback_unresolved_target_is_unavailable() -> None:
    target = PeerCaptureTargetIntent(kind="process", process_kind="vrchat")
    resolver = Resolver(
        PeerCaptureTargetResolution(
            status=PeerCaptureTargetStatus.UNAVAILABLE,
            reason="process_not_running",
        )
    )
    opened: list[object] = []

    with pytest.raises(AudioTestSourceUnavailable) as raised:
        await LoopbackAudioTestSourceOpener(
            target=target,
            output_device="",
            target_resolver=resolver,
            source_factory=lambda *args: opened.append(args),
        ).open(on_acquired=lambda _source: None)

    assert (raised.value.reason, raised.value.cause) == (
        "target_unavailable",
        "process_not_running",
    )
    assert resolver.targets == [target]
    assert opened == []


@pytest.mark.asyncio
async def test_loopback_opens_resolved_targets_with_the_live_target_and_device_facts() -> None:
    device_target = PeerCaptureTargetIntent(kind="named_output_device", device_name="Headset")
    resolved = PeerCaptureResolvedTarget(intent=device_target)
    calls: list[tuple[object, str]] = []
    source = SimpleNamespace(resolved_device_name="Speakers", used_default_fallback=True)

    def factory(target: PeerCaptureResolvedTarget, output_device: str) -> object:
        calls.append((target, output_device))
        return source

    opened = await LoopbackAudioTestSourceOpener(
        target=device_target,
        output_device="Headset",
        target_resolver=Resolver(
            PeerCaptureTargetResolution(status=PeerCaptureTargetStatus.RESOLVED, target=resolved)
        ),
        source_factory=factory,
    ).open(on_acquired=lambda _source: None)

    assert calls == [(resolved, "Headset")]
    assert opened.source is source
    assert opened.device == {
        "kind": "output_device",
        "name": "Speakers",
        "default_fallback": True,
    }

    process_target = PeerCaptureTargetIntent(
        kind="process",
        process_kind="vrchat",
        executable_basename="VRChat.exe",
    )
    opened = await LoopbackAudioTestSourceOpener(
        target=process_target,
        output_device="",
        target_resolver=Resolver(
            PeerCaptureTargetResolution(
                status=PeerCaptureTargetStatus.RESOLVED,
                target=PeerCaptureResolvedTarget(intent=process_target),
            )
        ),
        source_factory=lambda *_args: object(),
    ).open(on_acquired=lambda _source: None)

    assert opened.device["kind"] == "process"
    assert opened.device["name"] == "VRChat.exe"


@pytest.mark.asyncio
async def test_diagnostic_opener_does_not_hide_explicit_channel_open_failure():
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        raise OSError("private native device error")

    opener = replace(
        _microphone(_route(), factory),
        expected_device_name="Desk Mic",
        allow_channel_fallback=False,
    )
    with pytest.raises(OSError):
        await opener.open(on_acquired=lambda _source: pytest.fail("No source was acquired"))
    assert len(calls) == 1
    assert calls[0]["device"] == 7 and calls[0]["channels"] == 2


@pytest.mark.asyncio
async def test_diagnostic_opener_rejects_index_reuse_before_opening_a_different_microphone():
    calls = []
    opener = replace(
        _microphone(replace(_route(), resolved_device_name="Different Mic"), calls.append),
        expected_device_name="Desk Mic",
        allow_channel_fallback=False,
    )
    with pytest.raises(AudioTestSourceUnavailable) as raised:
        await opener.open(on_acquired=lambda _source: pytest.fail("No source was acquired"))
    assert raised.value.reason == "input_route_changed"
    assert calls == []


@pytest.mark.asyncio
async def test_opened_metadata_failure_preserves_existing_open_success_without_fabricated_name():
    class Source:
        def opened_input_metadata(self):
            raise PermissionError(13, "PRIVATE-METADATA-PATH")

    source = Source()
    acquired = []
    opened = await _microphone(_route(), lambda **kwargs: source).open(on_acquired=acquired.append)
    assert opened.source is source and acquired == [source]
    assert opened.device["metadata_availability"] == "unavailable"
    assert opened.device["name"] is None and opened.device["host_api"] is None
    diagnostic = opened.device["diagnostics"]
    assert diagnostic["code"] == "capture.self.device_metadata_failed"
    assert diagnostic["operation"] == "device_metadata"
    assert diagnostic["fields"]["exception_class"] == "PermissionError"
    assert diagnostic["fields"]["errno"] == 13
    assert "PRIVATE" not in repr(opened.device)
    assert opened.recovery_diagnostics == ()


@pytest.mark.asyncio
async def test_missing_opened_metadata_is_unavailable_not_an_observed_route_name():
    source = object()
    opened = await _microphone(_route(), lambda **kwargs: source).open(
        on_acquired=lambda value: None
    )
    assert opened.source is source
    assert opened.device["metadata_availability"] == "unavailable"
    assert opened.device["name"] is None
    assert "diagnostics" not in opened.device
