from __future__ import annotations

import asyncio
import hashlib
import json
from collections import deque
from types import SimpleNamespace

import pytest

from puripuly_heart.app.ports import peer_sharing as peer_sharing_port
from puripuly_heart.app.services import peer_sharing as peer_sharing_service
from puripuly_heart.app.services.peer_sharing import PeerSharingRuntime
from puripuly_heart.app.services.peer_sharing_access import (
    PeerSharingAccess,
    PeerSharingPreferences,
)
from puripuly_heart.config.settings_vnext.schema import CaptureTargetIntent
from puripuly_heart.core.peer_sharing.contracts import RoomObservation
from puripuly_heart.core.peer_sharing.recovery import PeerRecoveryAudio
from puripuly_heart.core.peer_sharing.session import (
    Original,
    Outbound,
    SharingSession,
    WireRevoked,
)
from tests.core.test_peer_sharing_session import key


def member(name):
    return f"usr_{name}"


def observation(own, members, instance="wrld_x:1~friends(usr_z)", eligible=True, names=None):
    return RoomObservation(
        instance, frozenset(map(member, members)), member(own), eligible, names or {}
    )


def person(name, state, palette_index=None):
    return peer_sharing_port.PeerSharingParticipant(1, name, state, palette_index)


class Clock:
    def __init__(self):
        self.now = 100.0
        self.wall = 10_000.0

    def monotonic(self):
        return self.now

    def wall_time(self):
        return self.wall


class FakeScene:
    def __init__(self):
        self.observer = None
        self.targets = []

    def set_capture_target(self, target):
        self.targets.append(target)

    def set_room_observer(self, callback):
        self.observer = callback

    def emit(self, room, vrchat_required=True):
        if self.observer is not None:
            self.observer(room, vrchat_required)


class FakeSelfCapture:
    def __init__(self):
        self.sender = None
        self.ready = True

    def bind_source_sender(self, sender):
        if self.sender is not None and self.sender is not sender:
            self.sender.set_capture(None)
        self.sender = sender
        if sender is not None:
            self._sync()

    def _sync(self):
        if self.sender is None:
            return
        if self.ready:
            self.sender.set_capture(1, "local_cohere_nano")
        else:
            self.sender.set_capture(None)

    def set_ready(self, ready):
        self.ready = ready
        self._sync()


class FakePeerCapture:
    def __init__(self):
        self.sharing_audio = PeerRecoveryAudio()
        self.desired = True
        self.effective = True
        self.generation = 1
        self.requested = False
        self.state = "running"
        self.sharing_state_changed = None

    @property
    def snapshot(self):
        return SimpleNamespace(
            desired_active=self.desired,
            effective_active=self.effective,
            state=SimpleNamespace(value=self.state),
        )

    @property
    def sharing_generation(self):
        return self.generation if self.effective else None

    def set_sharing_route(self, direct):
        self.requested = direct
        self.sharing_audio.route(direct and self.sharing_generation is not None)

    def cutoff_sharing_room(self):
        return self.generation

    def set_listening(self, *, desired, effective, state=None):
        self.desired = desired
        self.effective = effective
        self.state = state or ("running" if effective else "stopped")
        if not effective:
            self.sharing_audio.discard()
        self.sharing_audio.route(self.requested and self.sharing_generation is not None)
        if self.sharing_state_changed is not None:
            self.sharing_state_changed()


class FakeSpeakerIdentities:
    reserved = ()

    def reserve(self, indexes):
        self.reserved = tuple(indexes)


class FakeCloudCaptions:
    shared_saturated = False
    shared_translated = None

    def __init__(self):
        self.speaker_identities = FakeSpeakerIdentities()

    def sharing_boundary(self):
        pass


class FakeChannel:
    def __init__(self):
        self.accepting_events = True
        self.cloud_captions = FakeCloudCaptions()
        self.mixed_audio_blocked = None

    def cutoff_sharing_room(self, retired):
        pass


class FakeTransport:
    def __init__(self, network, callbacks):
        self.network = network
        self.callbacks = callbacks

    async def start(self):
        self.callbacks["on_local_key"](self.network.local_key)

    async def stop(self):
        pass

    def cutoff(self, link=None):
        pass

    def set_topic(self, topic):
        pass

    def send(self, link, data, *, sensitive=True):
        self.network.inbox.append(("to_remote", self.network.link, json.loads(data)))
        return True

    def set_retained(self, link, retained):
        pass


class EndpointNetwork:
    def __init__(self, clock):
        self.clock = clock
        self.local_key_hex = key("a")
        self.local_key = bytes.fromhex(self.local_key_hex)
        self.remote_key_hex = key("b")
        self.remote = SharingSession(clock=clock.monotonic, wall_clock=clock.wall_time)
        self.remote.set_local_key(self.remote_key_hex)
        self.runtime = None
        self.link = 1
        self.handshake = hashlib.sha512(b"handshake").digest()
        self.inbox = deque()
        self._flushing = False
        self._callbacks = None

    @property
    def run(self):
        return self.runtime._run

    def make_transport(self, **callbacks):
        self._callbacks = callbacks
        return FakeTransport(self, callbacks)

    def enqueue_remote(self, events):
        for event in events:
            if isinstance(event, Original):
                self.remote.original_admitted(event.value)
            elif isinstance(event, Outbound) and event.peer == self.local_key_hex:
                self.inbox.append(("to_runtime", self.link, event.frame))
            elif isinstance(event, WireRevoked):
                pass

    def flush(self):
        if self._flushing:
            return
        self._flushing = True
        try:
            for _ in range(4096):
                if not self.inbox:
                    return
                kind, link, frame = self.inbox.popleft()
                if kind == "to_remote":
                    self.enqueue_remote(self.remote.receive(self.local_key_hex, frame))
                else:
                    self.run._frame(link, json.dumps(frame).encode("utf-8"))
            raise AssertionError("sharing control exchange did not converge")
        finally:
            self._flushing = False

    def connect(self):
        self._callbacks["on_connect"](self.link, bytes.fromhex(self.remote_key_hex), self.handshake)
        self.enqueue_remote(self.remote.connected(self.local_key_hex, self.handshake.hex()))
        self.flush()

    def step(self, count=1, *, remote=True, runtime=True):
        for _ in range(count):
            self.clock.now += 0.5
            self.clock.wall += 0.5
            if remote:
                self.enqueue_remote(self.remote.tick())
            if runtime:
                self.run.apply(self.run.session.tick())
            self.flush()


def build_runtime(monkeypatch):
    clock = Clock()
    network = EndpointNetwork(clock)
    scene = FakeScene()
    self_capture = FakeSelfCapture()
    peer_capture = FakePeerCapture()
    channel = FakeChannel()
    monkeypatch.setattr(
        peer_sharing_service,
        "P2PTransport",
        lambda **callbacks: network.make_transport(**callbacks),
    )
    runtime = PeerSharingRuntime(
        scene,
        self_capture,
        peer_capture,
        channel,
        CaptureTargetIntent.default_output_device(),
    )
    runtime._session = SharingSession(clock=clock.monotonic, wall_clock=clock.wall_time)
    network.runtime = runtime
    return runtime, network, scene, self_capture, peer_capture, channel, clock


def test_unavailable_presentation_reports_stable_reason():
    snapshot = peer_sharing_port.unavailable_presentation()
    assert snapshot == peer_sharing_port.unavailable_presentation("pipeline_stopped")
    assert snapshot.available is False
    assert snapshot.unavailable_reason == "pipeline_stopped"
    assert snapshot.active is False
    assert snapshot.mode == "off"
    assert snapshot.receive_route == "off"
    assert snapshot.outgoing_ready is False
    assert snapshot.participants == ()
    assert snapshot.fallback_reason is None
    assert peer_sharing_port.unavailable_presentation("listen_off").unavailable_reason == (
        "listen_off"
    )


async def test_auto_presentation_derives_routes_fallback_and_stop(monkeypatch):
    runtime, network, scene, _self_capture, peer_capture, channel, clock = build_runtime(
        monkeypatch
    )
    snapshots = []
    loop = asyncio.get_running_loop()
    callback_loops = []

    def observe(snapshot):
        snapshots.append(snapshot)
        callback_loops.append(asyncio.get_running_loop() is loop)

    unsubscribe = runtime.observe(observe)
    try:
        initial = runtime.presentation()
        assert initial.available is True
        assert initial.active is False
        assert initial.mode == "off"
        assert initial.receive_route == "off"

        await runtime.start_auto()
        started = runtime.presentation()
        assert started.available is True
        assert started.active is True
        assert started.mode == "auto"
        assert started.receive_route == "waiting"
        assert started.outgoing_ready is False
        assert snapshots and snapshots[-1] == started

        scene.emit(observation("a", "ab", names={"usr_a": "Ann", "usr_b": "Bo"}))
        network.remote.observe_room(observation("b", "ab"))
        network.remote.enable_auto()
        network.remote.set_ready(True)
        waiting = runtime.presentation()
        assert waiting.active is True
        assert waiting.outgoing_ready is True
        assert waiting.receive_route == "waiting"
        assert waiting.participants == (person("Bo", "absent"),)
        assert not channel.cloud_captions.speaker_identities.reserved

        network.connect()
        network.step(4)
        direct = runtime.presentation()
        assert direct.receive_route == "direct"
        assert direct.outgoing_ready is True
        assert direct.fallback_reason is None
        assert direct.participants == (person("Bo", "connected", 1),)
        assert channel.cloud_captions.speaker_identities.reserved == (1,)
        assert any(snapshot.receive_route == "direct" for snapshot in snapshots)

        clock.now += 2.0
        clock.wall += 2.0
        run = network.run
        run.apply(run.session.tick())
        timeout = runtime.presentation()
        assert timeout.receive_route == "game_audio"
        assert timeout.fallback_reason == "heartbeat_timeout"
        assert timeout.participants == (person("Bo", "absent", 1),)
        assert timeout.outgoing_ready is True

        network.step(8)
        assert runtime.presentation().receive_route == "direct"

        network.enqueue_remote(network.remote.set_ready(False))
        network.flush()
        not_ready = runtime.presentation()
        assert not_ready.receive_route == "game_audio"
        assert not_ready.fallback_reason == "peer_not_ready"
        assert not_ready.participants == (person("Bo", "preparing", 1),)
        network.enqueue_remote(network.remote.set_ready(True))
        network.flush()
        network.step(6)
        assert runtime.presentation().receive_route == "direct"

        peer_capture.set_listening(desired=False, effective=False)
        network.flush()
        assert not network.remote.can_publish
        assert network.remote.direct
        listen_off = runtime.presentation()
        assert listen_off.active is True
        assert listen_off.receive_route == "off"
        assert listen_off.fallback_reason == "listen_off"
        assert listen_off.outgoing_ready is True
        peer_capture.set_listening(desired=True, effective=True)
        network.flush()
        assert not network.remote.can_publish
        network.step(2)
        assert network.remote.can_publish
        assert runtime.presentation().receive_route == "direct"

        scene.emit(observation("a", "abcde"))
        too_large = runtime.presentation()
        assert too_large.receive_route == "game_audio"
        assert too_large.fallback_reason == "fifth_participant"
        assert too_large.participants == ()
        assert channel.cloud_captions.speaker_identities.reserved == (1,)
        peer_capture.set_listening(desired=False, effective=False)
        assert runtime.presentation().fallback_reason == "fifth_participant"
        peer_capture.set_listening(desired=True, effective=True)

        await runtime.stop()
        stopped = runtime.presentation()
        assert stopped.available is True
        assert stopped.active is False
        assert stopped.mode == "off"
        assert stopped.receive_route == "off"
        assert stopped.outgoing_ready is False
        assert stopped.participants == ()
        assert stopped.fallback_reason is None
        assert snapshots[-1] == stopped
        assert callback_loops and all(callback_loops)

        unsubscribe()
        count = len(snapshots)
        await runtime.close()
        closed = runtime.presentation()
        assert closed.available is False
        assert closed.unavailable_reason == "pipeline_stopped"
        assert closed.active is False
        assert len(snapshots) == count
    finally:
        await runtime.close()


async def test_invited_member_connects_without_confirmation(monkeypatch):
    runtime, network, scene, _self_capture, _peer_capture, _channel, _clock = build_runtime(
        monkeypatch
    )
    try:
        group = await runtime.create_manual(ttl_s=60)
        scene.emit(None, False)
        created = runtime.presentation()
        assert created.active is True
        assert created.mode == "manual"
        assert created.receive_route == "waiting"
        assert created.participants == ()

        network.remote.observe_room(None, vrchat_required=False)
        network.remote.join_manual(group)
        network.connect()
        network.enqueue_remote(network.remote.set_ready(True))
        network.flush()
        network.step(4)
        direct = runtime.presentation()
        assert direct.receive_route == "direct"
        assert direct.participants == (person(None, "connected", 1),)
        network.enqueue_remote(network.remote.stop())
        network.flush()
        assert runtime.presentation().participants == ()
    finally:
        await runtime.close()


async def test_access_requires_the_notice_and_refuses_bad_invitations(monkeypatch):
    runtime, _network, scene, *_ = build_runtime(monkeypatch)
    saved = PeerSharingPreferences()

    async def save(preferences):
        nonlocal saved
        saved = preferences

    access = PeerSharingAccess(preferences=lambda: saved, save=save, clock=lambda: 10_000.0)
    published = []
    access.observe(published.append)
    assert access.presentation().available is False
    try:
        access.attach(runtime)
        assert published[-1].available is True
        for start in (access.start, access.invite, lambda: access.join("PURI")):
            with pytest.raises(PermissionError):
                await start()
        assert access.presentation().active is False
        await access.accept_notice()
        assert saved == PeerSharingPreferences(notice_accepted=True)
        await access.start()
        assert saved.enabled
        scene.emit(None, True)
        await access.invite()
        assert published[-1].fallback_reason == "not_together"
        await access.leave()
        scene.emit(None, False)
        assert published[-1].mode == "auto"
        code = await access.invite()
        assert published[-1].mode == "manual"
        assert await access.invite() == code
        await access.leave()
        assert published[-1].mode == "auto"
        assert await access.join("not an invitation") is False
        assert await access.join(code) is False
        assert access.presentation().mode == "auto"
        await access.stop()
        assert published[-1].active is False
        assert saved == PeerSharingPreferences(notice_accepted=True)
    finally:
        await runtime.close()


@pytest.mark.parametrize(
    ("preferences", "resumes"),
    [
        (PeerSharingPreferences(notice_accepted=True, enabled=True), True),
        (PeerSharingPreferences(notice_accepted=False, enabled=True), False),
        (PeerSharingPreferences(notice_accepted=True, enabled=False), False),
    ],
)
async def test_direct_link_resumes_only_with_a_current_notice(monkeypatch, preferences, resumes):
    runtime, *_ = build_runtime(monkeypatch)

    async def save(_preferences):
        raise AssertionError("resuming must not change preferences")

    access = PeerSharingAccess(preferences=lambda: preferences, save=save)
    try:
        access.attach(runtime)
        await asyncio.sleep(0.05)
        assert access.presentation().active is resumes
    finally:
        await runtime.close()


async def test_turning_off_is_remembered_before_the_connection_closes(monkeypatch):
    runtime, *_ = build_runtime(monkeypatch)
    saved = PeerSharingPreferences(notice_accepted=True, enabled=True)
    events = []

    async def save(preferences):
        nonlocal saved
        saved = preferences
        events.append("saved")

    stop = runtime.stop

    async def failing_stop():
        events.append("closing")
        await stop()
        raise RuntimeError("teardown failed")

    access = PeerSharingAccess(preferences=lambda: saved, save=save)
    try:
        access.attach(runtime)
        monkeypatch.setattr(runtime, "stop", failing_stop)
        with pytest.raises(RuntimeError):
            await access.stop()
        assert events == ["saved", "closing"] and saved.enabled is False
        await asyncio.sleep(0.05)
        assert access.presentation().active is False
    finally:
        monkeypatch.setattr(runtime, "stop", stop)
        await runtime.close()


async def test_lost_network_is_reported_while_direct_link_stays_on(monkeypatch):
    runtime, network, *_ = build_runtime(monkeypatch)
    try:
        await runtime.start_auto()
        network._callbacks["on_failed"]()
        failed = runtime.presentation()
        assert failed.active is True
        assert (failed.receive_route, failed.fallback_reason) == ("off", "network_unavailable")
    finally:
        await runtime.close()


async def test_start_without_listen_does_not_authorize_inbound_originals(monkeypatch):
    runtime, network, scene, _, peer_capture, _, _ = build_runtime(monkeypatch)
    peer_capture.set_listening(desired=False, effective=False)
    try:
        await runtime.start_auto()
        scene.emit(observation("a", "ab"), True)
        network.remote.observe_room(observation("b", "ab"))
        network.remote.enable_auto()
        network.remote.set_ready(True)
        network.connect()
        network.step(4)
        assert network.remote.direct and not network.remote.can_publish
        peer_capture.set_listening(desired=True, effective=False)
        network.step(2)
        assert not network.remote.can_publish
        peer_capture.set_listening(desired=True, effective=True)
        network.step(2)
        assert network.remote.can_publish and runtime.direct
    finally:
        await runtime.close()


@pytest.mark.parametrize("desired", [True, False])
async def test_listen_state_is_reported_truthfully(monkeypatch, desired):
    runtime, network, scene, _self_capture, peer_capture, _channel, _clock = build_runtime(
        monkeypatch
    )
    try:
        await runtime.start_auto()
        scene.emit(observation("a", "ab"), True)
        network.remote.observe_room(observation("b", "ab"))
        network.remote.enable_auto()
        network.remote.set_ready(True)
        network.connect()
        network.step(4)
        assert runtime.presentation().receive_route == "direct"
        peer_capture.set_listening(desired=desired, effective=False)
        network.run.apply([])
        snapshot = runtime.presentation()
        assert snapshot.active is True
        assert snapshot.receive_route == ("connecting" if desired else "off")
        assert snapshot.fallback_reason == (None if desired else "listen_off")
        peer_capture.set_listening(desired=False, effective=False, state="faulted")
        network.run.apply([])
        faulted = runtime.presentation()
        assert faulted.active is True
        assert faulted.receive_route == "off"
        assert faulted.fallback_reason == "listen_unavailable"
    finally:
        await runtime.close()
