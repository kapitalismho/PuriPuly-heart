from __future__ import annotations

import asyncio
import json
from collections import deque

from puripuly_heart.app.p2p_transport import P2PTransport
from puripuly_heart.config.settings_vnext.schema import CaptureTargetIntent
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.orchestrator.peer_translation_channel import PeerTranslationChannelOwner
from puripuly_heart.core.peer_sharing.contracts import RoomObservation, SourceUnit
from puripuly_heart.core.peer_sharing.receiver import PeerOriginalReceiver
from puripuly_heart.core.peer_sharing.sender import SelfSourceSender
from puripuly_heart.core.peer_sharing.session import (
    Cutoff,
    ManualGroup,
    ManualSnapshot,
    Original,
    Outbound,
    Route,
    SessionEvent,
    SharingSession,
    Topic,
    WireRevoked,
)
from puripuly_heart.core.runtime.peer_channel import PeerCaptureSessionOwner
from puripuly_heart.core.runtime.self_capture import SelfCaptureSessionOwner
from puripuly_heart.core.vrchat_scene_service import VrchatSceneService


class _SharingRun:
    def __init__(self, session: SharingSession, receiver: PeerOriginalReceiver) -> None:
        self.session = session
        self.receiver = receiver
        self.ready = False
        self.watching = False
        self.bound = False
        self.lifecycle = LifecycleScope("PeerSharing")
        self._keys: dict[int, str] = {}
        self._links: dict[str, int] = {}
        self._events: deque[SessionEvent] = deque()
        self._dispatching = False
        self.sender = SelfSourceSender(on_source=self._publish, on_ready=self._set_ready)
        self.transport = P2PTransport(
            on_local_key=lambda key: self.apply(self.session.set_local_key(key.hex())),
            on_connect=self._connect,
            on_frame=self._frame,
            on_disconnect=self._disconnect,
        )

    def _connect(self, link: int, key: bytes, handshake: bytes) -> None:
        peer = key.hex()
        self._keys[link] = peer
        self._links[peer] = link
        self.apply(self.session.connected(peer, handshake.hex()))

    def _disconnect(self, link: int) -> None:
        peer = self._keys.pop(link, None)
        if peer is not None and self._links.get(peer) == link:
            del self._links[peer]
            self.apply(self.session.disconnected(peer))

    def _frame(self, link: int, data: bytes) -> None:
        peer = self._keys.get(link)
        if peer is None or self._links.get(peer) != link:
            return
        try:
            message = json.loads(data.decode("utf-8"))
        except ValueError, RecursionError:
            return
        if isinstance(message, dict):
            self._sync_receive_capacity()
            self.apply(self.session.receive(peer, message))

    def room(self, room: RoomObservation | None, vrchat_required: bool) -> None:
        if self.watching:
            self.apply(self.session.observe_room(room, vrchat_required=vrchat_required))

    def _set_ready(self, ready: bool) -> None:
        if self.ready != ready:
            self.ready = ready
            self.apply(self.session.set_ready(ready))

    def _publish(self, scope: str, unit: SourceUnit) -> None:
        self.apply(self.session.publish(scope, unit))

    def _sync_receive_capacity(self) -> None:
        if events := self.session.set_receive_capacity(self.receiver.has_capacity):
            self.apply(events)

    def apply(self, events: list[SessionEvent]) -> None:
        self._events.extend(events)
        if self._dispatching:
            return
        self._dispatching = True
        try:
            while self._events:
                event = self._events.popleft()
                match event:
                    case Cutoff(scope=scope):
                        self.transport.cutoff()
                        self.ready = False
                        self.sender.set_scope(scope)
                        self._set_ready(self.sender.ready)
                    case WireRevoked(peer=peer):
                        if (link := self._links.get(peer)) is not None:
                            self.transport.cutoff(link)
                    case Topic(topic=topic):
                        self.transport.set_topic(
                            bytes.fromhex(topic) if topic is not None else None
                        )
                    case Route(session=session, generation=generation, direct=direct):
                        self.receiver.set_scope(session, generation, direct)
                    case Original(value=original):
                        if self.receiver.admit(original):
                            self.session.original_admitted(original)
                        self._sync_receive_capacity()
                    case Outbound(peer=peer, frame=frame):
                        link = self._links.get(peer)
                        if link is not None:
                            data = json.dumps(
                                frame, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                            )
                            self.transport.send(
                                link, data.encode("utf-8"), sensitive=event.sensitive
                            )
            for key, link in tuple(self._links.items()):
                self.transport.set_retained(link, self.session.retains_link(key))
            self.sender.set_dispatch_active(self.session.can_publish)
        finally:
            self._dispatching = False

    async def tick(self) -> None:
        while True:
            self._sync_receive_capacity()
            self.apply(self.session.tick())
            await asyncio.sleep(0.1)


class PeerSharingRuntime:
    def __init__(
        self,
        scene: VrchatSceneService,
        self_capture: SelfCaptureSessionOwner,
        peer_capture: PeerCaptureSessionOwner,
        channel: PeerTranslationChannelOwner,
        capture_target: CaptureTargetIntent,
    ) -> None:
        self._scene = scene
        self._self_capture = self_capture
        self._peer_capture = peer_capture
        self._channel = channel
        self._target = capture_target
        self._receiver: PeerOriginalReceiver | None = None
        self._run: _SharingRun | None = None
        self._session: SharingSession | None = None
        self._lock = asyncio.Lock()
        self._frozen = False

    @property
    def direct(self) -> bool:
        return self._receiver is not None and self._receiver.direct

    @property
    def ready(self) -> bool:
        return self._run is not None and self._run.session.ready

    @property
    def manual_snapshot(self) -> ManualSnapshot | None:
        return self._run.session.manual_snapshot if self._run is not None else None

    def set_capture_target(self, target: CaptureTargetIntent) -> None:
        if target != self._target:
            self._target = target
            if self._run is not None and self._run.watching:
                self._scene.set_capture_target(target)

    async def _activate(self) -> _SharingRun:
        if self._frozen:
            raise RuntimeError("Peer sharing is closed")
        if self._run is not None:
            return self._run
        if self._receiver is None:
            self._receiver = PeerOriginalReceiver(self._peer_capture, self._channel)
        if self._session is None:
            self._session = SharingSession()
        run = self._run = _SharingRun(self._session, self._receiver)
        try:
            await run.transport.start()
            if self._frozen:
                raise RuntimeError("Peer sharing is closed")
            self._scene.set_capture_target(self._target)
            run.watching = True
            self._scene.set_room_observer(run.room)
            run.bound = True
            self._self_capture.bind_source_sender(run.sender)
            start_lifecycle_task(run.lifecycle, run.tick(), name="health")
            return run
        except BaseException:
            await self._dispose(run)
            raise

    async def start_auto(self) -> None:
        async with self._lock:
            run = await self._activate()
            run.apply(run.session.enable_auto())

    async def create_manual(self, *, ttl_s: float = 3600) -> ManualGroup:
        async with self._lock:
            run = await self._activate()
            invitation, events = run.session.create_manual(ttl_s=ttl_s)
            run.apply(events)
            return invitation

    async def join_manual(self, group: ManualGroup) -> None:
        async with self._lock:
            run = await self._activate()
            run.apply(run.session.join_manual(group))

    def confirm_manual(self, reviewed: ManualSnapshot) -> None:
        if self._frozen or self._run is None:
            raise RuntimeError("Peer sharing is not active")
        self._run.apply(self._run.session.confirm_manual(reviewed))

    def freeze(self) -> None:
        self._frozen = True
        if self._run is not None:
            self._run.apply(self._run.session.stop())
        if self._receiver is not None:
            self._receiver.cancel_direct()

    async def _dispose(self, run: _SharingRun) -> None:
        run.apply(run.session.stop())
        if run.bound:
            run.bound = False
            self._self_capture.bind_source_sender(None)
        try:
            await run.lifecycle.close()
        finally:
            try:
                await run.transport.stop()
                if not self._frozen:
                    # Keep observing the room while admitted work drains. A queued start
                    # is not a room change; the observer can still report a real one.
                    await run.receiver.drain_direct()
            finally:
                if run.watching:
                    run.watching = False
                    self._scene.set_room_observer(None)
                run.session.observe_room(None)
                self._run = None

    async def stop(self) -> None:
        async with self._lock:
            if self._run is not None:
                await self._dispose(self._run)

    async def close(self) -> None:
        self.freeze()
        try:
            await self.stop()
        finally:
            if self._receiver is not None:
                await self._receiver.close()
                self._receiver = None
