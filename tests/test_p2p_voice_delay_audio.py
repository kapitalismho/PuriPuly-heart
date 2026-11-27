import json
import logging
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.p2p import voice_delay_audio as audio

FRAME = 960
STEP_NS = 20_000_000


def endpoint(name, *, inputs=0, outputs=0, loopback=False, host=2):
    return {
        "name": name,
        "maxInputChannels": inputs,
        "maxOutputChannels": outputs,
        "isLoopbackDevice": loopback,
        "hostApi": host,
        "defaultSampleRate": 48_000,
    }


class FakeWASAPI:
    paWASAPI = 13
    paFloat32 = 1
    paContinue = 0
    paComplete = 1
    paAbort = 2
    paPrimingOutput = 16

    def __init__(self):
        cable = "CABLE Input(VB-Audio Virtual Cable)"
        self.devices = [
            endpoint(cable, outputs=2),
            endpoint("CABLE Output(VB-Audio Virtual Cable)", inputs=1),
            endpoint(cable + " [Loopback]", inputs=2, loopback=True),
            endpoint("Desktop Speakers", outputs=2),
            endpoint("Desktop Speakers [Loopback]", inputs=2, loopback=True),
            endpoint("Dedicated USB Speakers", outputs=2),
            endpoint("Dedicated USB Speakers [Loopback]", inputs=2, loopback=True),
            endpoint("마이크(2- fifine Microphone)", inputs=1),
            endpoint("Stereo Mix", inputs=2),
            endpoint(cable, outputs=2, host=1),
            endpoint("CABLE In 16ch(VB-Audio Virtual Cable)", outputs=16),
        ]
        self.now = 1_000_000_000
        self.default_output = 3
        self.streams = []
        self.played = []
        self.events = []
        self.first_receipts = {}
        self.paused_input = None
        self.overflow_input = None
        self.failing_close = None
        self.process_callback = None
        self.process_active = False
        self.held = False

    def PyAudio(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.terminate()

    def terminate(self):
        self.events.append("terminate")

    def get_host_api_info_by_type(self, host):
        assert host == self.paWASAPI
        return {"index": 2, "defaultOutputDevice": self.default_output, "defaultInputDevice": 7}

    def get_device_count(self):
        return len(self.devices)

    def get_device_info_by_index(self, index):
        return self.devices[index]

    def open(self, **kwargs):
        assert kwargs["rate"] == 48_000
        assert kwargs["start"] is False
        stream = FakeStream(self, kwargs)
        self.streams.append(stream)
        self.events.append(("open", stream.index))
        return stream

    def tick(self, seconds):
        assert seconds == 0.02
        for _ in range(2):
            self.now += STEP_NS // 2
            for stream in self.streams:
                stream.tick()
        if self.process_active:
            self.first_receipts.setdefault("process", self.now)
            data = np.tile(np.array([0.25, 0.75], dtype=np.float32), FRAME).tobytes()
            self.process_callback(data, -1)


class FakeStream:
    def __init__(self, host, options):
        self.host = host
        self.output = options.get("output", False)
        self.index = options.get("output_device_index", options.get("input_device_index"))
        self.channels = options["channels"]
        self.frames = options["frames_per_buffer"]
        self.period_ns = self.frames * STEP_NS // FRAME
        self.next_callback_ns = None
        self.callback = options["stream_callback"]
        self.active = False
        self.complete_ns = None

    def start_stream(self):
        self.host.events.append(("start", self.index))
        self.active = True
        self.next_callback_ns = self.host.now + self.period_ns

    def is_active(self):
        return self.active

    def close(self):
        self.host.events.append(("close", self.index))
        self.active = False
        if self.host.failing_close == self.index:
            raise OSError("synthetic close failure")

    def tick(self):
        if not self.active or self.host.now < self.next_callback_ns:
            return
        self.next_callback_ns += self.period_ns
        if self.output:
            if self.complete_ns is not None:
                if self.host.now >= self.complete_ns:
                    self.active = False
                return
            block, flag = self.callback(None, self.frames, {}, 0)
            self.host.played.append(block)
            if flag == self.host.paComplete:
                self.complete_ns = self.host.now + 2 * STEP_NS
            return
        if self.host.paused_input == self.index and self.host.now < 2_200_000_000:
            return
        self.host.first_receipts.setdefault(self.index, self.host.now)
        data = np.full((self.frames, self.channels), 0.25, dtype=np.float32).tobytes()
        self.callback(data, self.frames, {}, 2 if self.host.overflow_input == self.index else 0)


@pytest.fixture
def hardware(monkeypatch):
    fake = FakeWASAPI()
    monkeypatch.setattr(audio, "_load_wasapi", lambda: fake)
    monkeypatch.setattr(
        audio, "time", SimpleNamespace(perf_counter_ns=lambda: fake.now, sleep=fake.tick)
    )
    return fake


@pytest.fixture
def samples():
    values = np.zeros(5 * 48_000 + 111, dtype=np.float32)
    values[2 * 48_000 : 2 * 48_000 + 111] = -0.375
    return values


def test_inventory_does_not_open_streams_or_require_pid(hardware, monkeypatch):
    monkeypatch.setattr(audio, "_load_proctap", object)
    result = audio.inspect_audio("same_pc_proctap", None, None)
    assert result["routes"]["playback"]["index"] == 0
    assert result["routes"]["reference"]["index"] == 1
    assert len(result["devices"]) == len(hardware.devices) - 1
    assert "explicit positive listener PID" in " ".join(result["problems"])
    assert hardware.events == ["terminate"]


@pytest.mark.parametrize(
    ("path", "device", "reason"),
    [
        ("device_mic", None, "explicit numeric"),
        ("device_mic", 1, "not a cable"),
        ("device_mic", 8, "not a cable"),
        ("same_pc_loopback", 2, "must not capture the VB-Audio cable"),
        ("same_pc_loopback", 4, "WASAPI default output"),
        ("same_pc_loopback", 5, "uniquely paired"),
        ("same_pc_loopback", None, "explicit numeric"),
    ],
)
def test_unsafe_routes_never_open_streams(hardware, samples, path, device, reason):
    ref, listener, stats = audio.capture_trial(path, device, None, samples)
    assert ref == listener == []
    assert reason in stats["invalid_reason"]
    assert hardware.events == ["terminate"]


def test_duplicate_ordinary_cable_is_ambiguous(hardware):
    duplicate = hardware.devices[0] | {"name": "CABLE Input (VB-Audio Virtual Cable)"}
    hardware.devices.append(duplicate)
    result = audio.inspect_audio("device_mic", 7, None)
    assert result["routes"]["playback"] is None
    assert "expected one ordinary WASAPI output" in " ".join(result["problems"])
    assert hardware.events == ["terminate"]


@pytest.mark.parametrize("spacing", ["", " ", "\u00a0"])
def test_ordinary_cable_matches_parenthesis_spacing_with_localized_mic(hardware, spacing):
    original_render = f"CABLE Input{spacing}(VB-Audio Virtual Cable)"
    original_reference = f"CABLE Output{spacing}(VB-Audio Virtual Cable)"
    hardware.devices[0]["name"] = original_render
    hardware.devices[1]["name"] = original_reference
    result = audio.inspect_audio("device_mic", 7, None)
    assert not result["problems"]
    assert result["routes"]["playback"]["name"] == original_render
    assert result["routes"]["reference"]["name"] == original_reference
    assert result["routes"]["reference"]["input_channels"] == 1
    assert result["routes"]["listener"]["name"] == "마이크(2- fifine Microphone)"
    assert hardware.events == ["terminate"]


def test_sibling_virtual_endpoints_do_not_replace_ordinary_cable(hardware):
    hardware.devices[0]["name"] = "CABLE-A Input(VB-Audio Cable A)"
    hardware.devices[1]["name"] = "CABLE Output 16ch(VB-Audio Virtual Cable)"
    result = audio.inspect_audio("device_mic", 7, None)
    assert result["routes"]["playback"] is None
    assert result["routes"]["reference"] is None
    assert len(result["problems"]) == 2
    assert hardware.events == ["terminate"]


@pytest.mark.parametrize(("path", "device"), [("same_pc_loopback", 6), ("device_mic", 7)])
def test_selected_endpoint_cannot_change_after_preflight(hardware, samples, path, device):
    route = audio.inspect_audio(path, device, None)
    assert not route["problems"]
    if path == "same_pc_loopback":
        assert route["routes"]["listener_render"]["index"] == 5
        hardware.devices[5]["name"] = "Replacement Headphones"
        hardware.devices[6]["name"] = "Replacement Headphones [Loopback]"
    else:
        hardware.devices[7]["name"] = "Microphone (Replacement USB Audio)"
    ref, listener, stats = audio.capture_trial(
        path, device, None, samples, expected_routes=route["routes"]
    )
    assert ref == listener == []
    assert "changed since preflight" in stats["invalid_reason"]
    assert hardware.events == ["terminate", "terminate"]


@pytest.mark.parametrize(("path", "device"), [("device_mic", 7), ("same_pc_loopback", 6)])
def test_explicit_path_retains_both_receipt_timelines_and_waits_for_playout(
    hardware, samples, path, device
):
    routes = audio.inspect_audio(path, device, None)["routes"]
    hardware.devices[8]["name"] = "Unrelated audio endpoint"
    reference, listener, stats = audio.capture_trial(
        path, device, None, samples, expected_routes=routes
    )
    assert stats["invalid_reason"] is None
    assert stats["cleanup_confirmed"] is True
    assert hardware.events[4:7] == [("start", 1), ("start", device), ("start", 0)]
    assert hardware.events[-4:] == [("close", 0), ("close", device), ("close", 1), "terminate"]
    for chunks, index, name in ((reference, 1, "reference"), (listener, device, "listener")):
        assert chunks[0][0] == hardware.first_receipts[index]
        assert chunks[-1][0] > stats["playback_drained_observed_ns"]
        frames = 480 if name == "reference" else FRAME
        assert chunks[0][1].shape == (frames,)
        assert stats[name]["buffer_size_histogram_frames"] == {frames: len(chunks)}
        assert chunks[0][1].dtype == np.float32
        assert (chunks[0][1] == 0.25).all()
        assert stats[name]["buffer_count"] == len(chunks)
        assert stats[name]["arrival_gap_count"] == 0
        assert stats[name]["capture_storage_drop_count"] == 0
        assert stats[name]["device_drop_count"] is None
    actual = np.frombuffer(b"".join(hardware.played), dtype=np.float32).reshape(-1, 2)
    np.testing.assert_array_equal(actual[: len(samples), 0], samples)
    np.testing.assert_array_equal(actual[:, 0], actual[:, 1])
    assert not actual[len(samples) :].any()
    assert stats["playback"]["padding_frames"] == len(actual) - len(samples)
    assert stats["playback"]["callback_count"] == (len(samples) + FRAME - 1) // FRAME
    assert stats["playback_drained_observed_ns"] == hardware.streams[-1].complete_ns
    json.dumps(stats, allow_nan=False)


def test_capture_startup_and_close_failures_remain_visible(hardware, samples):
    hardware.paused_input = hardware.failing_close = 1
    _, _, stats = audio.capture_trial("device_mic", 7, None, samples)
    assert "reference input did not deliver buffers during pre-roll" in stats["invalid_reason"]
    assert "reference stream close failed" in stats["invalid_reason"]
    assert stats["cleanup_confirmed"] is False
    assert hardware.events[-4:] == [("close", 0), ("close", 7), ("close", 1), "terminate"]
    assert stats["playback"]["submitted_frames"] < 2 * 48_000


def test_portaudio_status_is_not_mislabeled_as_a_count_of_drops(hardware, samples):
    hardware.overflow_input = 7
    _, listener, stats = audio.capture_trial("device_mic", 7, None, samples)
    assert listener
    assert "listener: PortAudio input status" in stats["invalid_reason"]
    assert stats["listener"]["status_flag_count_by_value"] == {2: 1}
    assert stats["listener"]["capture_storage_drop_count"] == 0
    assert stats["listener"]["device_drop_count"] is None
    assert stats["reference"]["status_count"] == 0


@pytest.mark.parametrize("shutdown_error", [False, True])
def test_proctap_uses_callback_and_holds_identity_until_settlement(
    hardware, samples, monkeypatch, shutdown_error
):
    @contextmanager
    def identity(pid):
        assert pid == 4321 and not hardware.held
        hardware.held = True
        yield lambda: None
        assert not hardware.process_active
        hardware.held = False

    def start():
        assert hardware.held
        hardware.process_active = True
        hardware.events.append("process start")

    def close():
        assert hardware.held
        hardware.process_active = False
        hardware.events.append("process close")
        if shutdown_error:
            logging.getLogger("proctap").error("synthetic native stop error")

    def create(*, pid, on_data):
        assert pid == 4321 and hardware.held
        hardware.process_callback = on_data
        return SimpleNamespace(start=start, close=close)

    monkeypatch.setattr(audio, "_listener_process", identity)
    monkeypatch.setattr(audio, "_load_proctap", lambda: SimpleNamespace(create=create))
    monkeypatch.setitem(
        sys.modules,
        "puripuly_heart.core.audio.source",
        SimpleNamespace(AudioSourceOpenFailure=type("AudioSourceOpenFailure", (Exception,), {})),
    )
    reference, listener, stats = audio.capture_trial("same_pc_proctap", None, 4321, samples)
    assert reference[0][1].shape == (480,)
    if shutdown_error:
        assert "ProcTap cleanup failed" in stats["invalid_reason"]
        assert stats["cleanup_confirmed"] is False
    else:
        assert stats["invalid_reason"] is None
        assert stats["cleanup_confirmed"] is True
    assert stats["listener"]["status_count"] is None
    assert listener[0][0] == hardware.first_receipts["process"]
    assert (listener[0][1] == 0.5).all()
    assert [stream.index for stream in hardware.streams] == [1, 0]
    assert hardware.events[-2:] == ["process close", "terminate"]
    assert not hardware.held


def test_arrival_gap_and_bounded_storage_are_independent():
    recorder = audio._Input(1, FRAME)
    recorder.accepting = True
    data = np.zeros(FRAME, dtype=np.float32).tobytes()
    recorder.record(STEP_NS, data, FRAME)
    recorder.record(6 * STEP_NS, data, FRAME)
    recorder.capacity_buffers = 2
    recorder.record(7 * STEP_NS, data, FRAME)
    chunks, stats, reason = recorder.finish()
    assert len(chunks) == 2
    assert stats["largest_arrival_gap_ms"] == 80
    assert stats["arrival_gap_count"] == 1
    assert stats["capture_storage_drop_count"] == 1
    assert stats["status_count"] == 0
    assert reason == "capture storage capacity exceeded"


def test_arrival_stall_rejects_otherwise_complete_capture():
    recorder = audio._Input(1, FRAME)
    recorder.accepting = True
    data = np.zeros(FRAME, dtype=np.float32).tobytes()
    recorder.record(STEP_NS, data, FRAME)
    recorder.record(6 * STEP_NS, data, FRAME)
    _, stats, reason = recorder.finish()
    assert stats["capture_storage_drop_count"] == stats["status_count"] == 0
    assert "capture arrival timing exceeded" in reason


@pytest.mark.parametrize("profiles", [["--profile=1"], ["--profile=0", "--profile=1"]])
def test_process_identity_checks_exact_profile_and_exit_with_pinned_handle(monkeypatch, profiles):
    from contextlib import nullcontext

    handle = object()
    closed = []
    waited = {handle: 258}
    monkeypatch.setitem(
        sys.modules,
        "_winapi",
        SimpleNamespace(
            SYNCHRONIZE=0x100000,
            WAIT_TIMEOUT=258,
            OpenProcess=lambda access, inherit, pid: handle,
            WaitForSingleObject=lambda instance, timeout: waited[instance],
            CloseHandle=closed.append,
        ),
    )
    listener = SimpleNamespace(
        exe=lambda: r"C:\VRChat\VRChat.exe",
        oneshot=nullcontext,
        username=lambda: "operator",
        cmdline=lambda: ["VRChat.exe", "--no-vr", *profiles],
    )
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda pid=None: listener))
    if len(profiles) == 1:
        with audio._listener_process(4321) as check_alive:
            assert not closed
            waited[handle] = 0
            with pytest.raises(RuntimeError, match="listener process exited"):
                check_alive()
    else:
        with pytest.raises(RuntimeError, match="must have exactly --profile=1"):
            with audio._listener_process(4321):
                pytest.fail("conflicting profiles must not establish a capture target")
    assert closed == [handle]
