from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.orchestrator.peer_translation_channel import PeerTranslationChannelOwner
from puripuly_heart.core.peer_sharing.contracts import ReceivedOriginal
from puripuly_heart.core.runtime.peer_channel import PeerCaptureSessionOwner

_CAPTION_LIMIT = 64

type SpeechSink = Callable[[str, str, str, str, bool], None]


@dataclass(slots=True)
class _Preview:
    identity: UUID
    attempt: int
    caption_id: UUID | None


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
        self._previews: dict[str, _Preview] = {}
        self._palette: dict[str, int] = {}
        self._reserved: frozenset[int] = frozenset()
        self._captions: OrderedDict[UUID, tuple[str, str]] = OrderedDict()
        self.on_speech: SpeechSink | None = None
        self._work: set[asyncio.Task[None]] = set()
        self._lifecycle = LifecycleScope("PeerOriginalReceiver")
        channel.mixed_audio_blocked = lambda: self.direct
        channel.cloud_captions.shared_translated = self._translated

    def set_palette(self, palette: Mapping[str, int], *, reserved: frozenset[int]) -> None:
        self._palette = dict(palette)
        if reserved != self._reserved:
            self._reserved = reserved
            self._channel.cloud_captions.speaker_identities.reserve(reserved)

    def _speech(self, sender: str, turn: str, kind: str, text: str, final: bool) -> None:
        if self.on_speech is not None:
            self.on_speech(sender, turn, kind, text, final)

    def _translated(self, caption_ids: tuple[UUID, ...], text: str, final: bool) -> None:
        captions = [self._captions[uid] for uid in caption_ids if uid in self._captions]
        if final:
            for uid in caption_ids:
                self._captions.pop(uid, None)
        if captions:
            self._speech(*captions[-1], "translation", text, final)

    @property
    def has_capacity(self) -> bool:
        return not self._channel.cloud_captions.shared_saturated

    @property
    def can_receive(self) -> bool:
        return (
            not self._frozen
            and self._capture.sharing_generation is not None
            and self._channel.accepting_events
            and self.has_capacity
        )

    @property
    def direct(self) -> bool:
        return self._capture.sharing_audio.direct and self.can_receive

    def set_scope(self, session: str | None, generation: int, direct: bool) -> None:
        if self._lifecycle.is_closed:
            raise RuntimeError("Peer original receiver is closed")
        if self._frozen:
            return
        direct = direct and session is not None and self.has_capacity
        if (session, generation, direct) == (self._session, self._generation, self._requested):
            return
        self._withdraw_previews()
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

    def _withdraw_previews(self) -> None:
        for preview in self._previews.values():
            if preview.caption_id is not None:
                self._channel.cloud_captions.withdraw_shared(preview.caption_id)
        self._previews.clear()

    def admit(self, original: ReceivedOriginal) -> bool:
        unit = original.unit
        if (
            not self.direct
            or original.session != self._session
            or original.generation != self._generation
            or (unit.stage != "cancel" and not unit.text.strip())
            or len(unit.text) > self._channel.cloud_captions.max_source_chars
        ):
            return False
        identity = uuid5(
            NAMESPACE_URL,
            json.dumps((original.session, original.sender, original.run, original.unit.unit_id)),
        )
        if identity in self._seen:
            return False
        preview = self._previews.get(original.sender)
        same_unit = preview is not None and preview.identity == identity
        if unit.stage == "cancel":
            if not same_unit or preview.attempt != unit.attempt or preview.caption_id is None:
                return False
            self._channel.cloud_captions.withdraw_shared(preview.caption_id)
            self._captions.pop(preview.caption_id, None)
            preview.caption_id = None
            self._speech(original.sender, str(identity), "withdrawn", "", True)
            return True
        if unit.stage == "preview":
            if same_unit and unit.attempt <= preview.attempt:
                return False
            if preview is not None and preview.caption_id is not None:
                self._channel.cloud_captions.withdraw_shared(preview.caption_id)
                self._captions.pop(preview.caption_id, None)
            caption_id = uuid4()
            self._previews[original.sender] = _Preview(identity, unit.attempt, caption_id)
        else:
            self._seen.add(identity)
            caption_id = identity
            if same_unit:
                self._previews.pop(original.sender)
                caption_id = preview.caption_id or identity
            self._capture.sharing_audio.received(
                self._capture.clock.now(), unit.end_delay_s, estimated=unit.estimated
            )
        speaker = self._speakers.get(original.sender)
        if speaker is None:
            speaker = f"peer {len(self._speakers) + 1}"
            self._speakers[original.sender] = speaker
        generation = self._capture.sharing_generation
        assert generation is not None
        self._captions[caption_id] = (original.sender, str(identity))
        if len(self._captions) > _CAPTION_LIMIT:
            self._captions.popitem(last=False)
        self._speech(
            original.sender, str(identity), "original", unit.text.strip(), unit.stage == "final"
        )
        task = start_lifecycle_task(
            self._lifecycle,
            self._channel.handle_shared_original(
                unit,
                identity=caption_id,
                speaker=speaker,
                palette_index=self._palette.get(original.sender),
                room=self._room,
                scope=(self._room, original.generation, speaker, original.run, generation),
                generation=generation,
            ),
            name=f"{self._room}:{identity}",
            eager_start=True,
        )
        self._work.add(task)
        task.add_done_callback(self._work.discard)
        if not self.has_capacity:
            self.set_scope(self._session, self._generation, False)
        return True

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
        self._withdraw_previews()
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
        self._channel.cloud_captions.shared_translated = None
        self.set_palette({}, reserved=frozenset())
        self._captions.clear()
        self._seen.clear()
        self._speakers.clear()
        await self._lifecycle.close()
