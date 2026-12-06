from __future__ import annotations

import asyncio
import json
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.orchestrator.peer_translation_channel import PeerTranslationChannelOwner
from puripuly_heart.core.peer_sharing.contracts import ReceivedOriginal
from puripuly_heart.core.runtime.peer_channel import PeerCaptureSessionOwner


class PeerOriginalReceiver:
    def __init__(
        self, capture: PeerCaptureSessionOwner, channel: PeerTranslationChannelOwner
    ) -> None:
        self._capture = capture
        self._channel = channel
        self._session: str | None = None
        self._generation = 0
        self._requested = False
        self._observed_room = False
        self._frozen = False
        self._room = uuid4().hex
        self._speakers: dict[str, str] = {}
        self._seen: set[UUID] = set()
        self._work: set[asyncio.Task[None]] = set()
        self._pending = 0
        self._saturated = False
        self._lifecycle = LifecycleScope("PeerOriginalReceiver")
        channel.mixed_audio_blocked = lambda: self.direct

    @property
    def has_capacity(self) -> bool:
        """Receive intent may be renewed after a saturated batch has drained."""
        return not self._saturated

    @property
    def direct(self) -> bool:
        return (
            self.has_capacity
            and self._capture.sharing_audio.direct
            and self._capture.sharing_generation is not None
            and self._channel.accepting_events
        )

    def set_scope(self, session: str | None, generation: int, direct: bool) -> None:
        if self._lifecycle.is_closed:
            raise RuntimeError("Peer original receiver is closed")
        if self._frozen:
            return
        direct = direct and session is not None and self.has_capacity
        if (session, generation, direct) == (self._session, self._generation, self._requested):
            return
        if session != self._session:
            if self._observed_room:
                retired = self._capture.cutoff_sharing_room()
                self._channel.cutoff_sharing_room(retired)
                for task in self._work:
                    task.cancel()
            self._observed_room = True
            self._seen.clear()
            self._speakers.clear()
            self._room = uuid4().hex
        if self._requested or direct:
            self._channel.cloud_captions.sharing_boundary()
        self._session, self._generation, self._requested = session, generation, direct
        self._capture.set_sharing_route(direct)

    def admit(self, original: ReceivedOriginal) -> bool:
        if (
            not self.direct
            or original.session != self._session
            or original.generation != self._generation
            or not original.unit.text.strip()
            or len(original.unit.text) > self._channel.cloud_captions.max_source_chars
        ):
            return False
        identity = uuid5(
            NAMESPACE_URL,
            json.dumps((original.session, original.sender, original.run, original.unit.unit_id)),
        )
        if identity in self._seen:
            return False
        # Reserve before advancing the audio cut, caption order or context:
        # the eager MT task can enter application code before it is registered.
        self._pending += 1
        self._saturated = self._pending >= self._channel.cloud_captions.max_requests
        self._seen.add(identity)
        speaker = self._speakers.get(original.sender)
        if speaker is None:
            speaker = f"peer {len(self._speakers) + 1}"
            self._speakers[original.sender] = speaker
        generation = self._capture.sharing_generation
        assert generation is not None
        self._capture.sharing_audio.received(
            self._capture.clock.now(), original.unit.end_delay_s, estimated=original.unit.estimated
        )
        task = start_lifecycle_task(
            self._lifecycle,
            self._channel.handle_shared_original(
                original.unit,
                identity=identity,
                speaker=speaker,
                room=self._room,
                scope=(self._room, original.generation, speaker, original.run, generation),
                generation=generation,
            ),
            name=f"{self._room}:{identity}",
            eager_start=True,
        )
        self._work.add(task)
        task.add_done_callback(self._settled)
        if self._saturated:
            self.set_scope(self._session, self._generation, False)
        return True

    def _settled(self, task: asyncio.Task[None]) -> None:
        self._work.discard(task)
        self._pending -= 1
        if not self._pending:
            self._saturated = False

    async def drain_direct(self) -> None:
        tasks = tuple(self._work)
        if tasks:
            await asyncio.wait(tasks)
            for task in tasks:
                if not task.cancelled():
                    task.result()

    def cancel_direct(self) -> None:
        if self._frozen:
            return
        self._frozen = True
        self._requested = False
        if any(not task.done() for task in self._work):
            self._channel.cutoff_sharing_room(self._capture.cutoff_sharing_room())
        else:
            self._capture.sharing_audio.discard()
        self._capture.set_sharing_route(False)
        for task in self._work:
            task.cancel()

    async def close(self) -> None:
        self.cancel_direct()
        self._channel.mixed_audio_blocked = None
        self._seen.clear()
        self._speakers.clear()
        await self._lifecycle.close()
