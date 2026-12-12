from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from uuid import UUID
from weakref import WeakValueDictionary

from puripuly_heart.domain.models import ChannelId, UtteranceBundle
from puripuly_heart.domain.readings import ReadingContext
from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionTextOrigin

_LOW_LATENCY_COMMITTED_TOMBSTONE_LIMIT = 1024


def _validate_channel(channel: str) -> None:
    if channel not in ("self", "peer"):
        raise ValueError(f"invalid channel: {channel!r}")


@dataclass(frozen=True, slots=True)
class _ContextTranslation:
    target_language: str
    text: str
    version: int


@dataclass(slots=True, weakref_slot=True)
class _ContextRevision:
    version: tuple[int, int]
    origin: str
    target_versions: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ContextEntry:
    text: str
    source_language: str
    target_language: str
    timestamp: float
    channel: ChannelId = "self"
    origin: str = ""
    utterance_id: UUID | None = None
    revision: int = 0
    generation: int | None = None
    source_index: int = 0
    _translations: tuple[_ContextTranslation, ...] = field(default=(), repr=False)
    _authority: _ContextRevision | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_channel(self.channel)
        if not self.origin:
            object.__setattr__(self, "origin", self.channel)

    def translation_for(self, target_language: str) -> str | None:
        if self._authority is None:
            return None
        version = self._authority.target_versions.get(target_language)
        for target in self._translations:
            if target.target_language == target_language and target.version == version:
                return target.text
        return None

    def without_translations(self) -> ContextEntry:
        return replace(self, _translations=(), _authority=None)


@dataclass(slots=True)
class _MergeBuffer:
    merge_id: UUID
    parts: list[str] = field(default_factory=list)
    utterance_ids: list[UUID] = field(default_factory=list)
    recognition_origins: dict[UUID, tuple[RecognitionTextOrigin, ...]] = field(default_factory=dict)
    reading_contexts: dict[UUID, ReadingContext] = field(default_factory=dict)
    start_time: float | None = None
    last_end_time: float | None = None
    recognition_scope: tuple[object, ...] | None = None
    recognition_stream: RecognitionStreamIdentity | None = None
    resume_pending: bool = False
    resume_confirmed: bool = False
    resume_utterance_id: UUID | None = None
    awaiting_vad_end: bool = False
    awaiting_vad_utterance_id: UUID | None = None
    awaiting_vad_timeout_task: asyncio.Task[None] | None = None
    finalize_wait_task: asyncio.Task[None] | None = None
    finalize_wait_started_at: float | None = None
    resume_end_timeout_task: asyncio.Task[None] | None = None


@dataclass(slots=True)
class ChannelRuntime:
    channel: ChannelId
    stt: object | None = None
    stt_task: asyncio.Task[None] | None = None
    utterances: dict[UUID, UtteranceBundle] = field(default_factory=dict)
    translation_tasks: dict[UUID, asyncio.Task[None]] = field(default_factory=dict)
    utterance_sources: dict[UUID, str] = field(default_factory=dict)
    utterance_start_times: dict[UUID, float] = field(default_factory=dict)
    translation_history: list[ContextEntry] = field(default_factory=list)
    speech_ended_ids: set[UUID] = field(default_factory=set)
    low_latency_committed_utterance_ids: OrderedDict[UUID, None] = field(
        default_factory=OrderedDict
    )
    merge_buffer: _MergeBuffer | None = None
    _context_revisions: WeakValueDictionary[tuple[UUID, int], _ContextRevision] = field(
        default_factory=WeakValueDictionary, init=False, repr=False
    )

    def __post_init__(self) -> None:
        _validate_channel(self.channel)

    def get_or_create_bundle(self, utterance_id: UUID) -> UtteranceBundle:
        bundle = self.utterances.get(utterance_id)
        if bundle is None:
            bundle = UtteranceBundle(utterance_id=utterance_id, channel=self.channel)
            self.utterances[utterance_id] = bundle
        return bundle

    def remember_source(self, utterance_id: UUID, source: str | None) -> None:
        if source:
            self.utterance_sources[utterance_id] = source

    def get_source(self, utterance_id: UUID) -> str | None:
        return self.utterance_sources.get(utterance_id)

    def remember_low_latency_committed_utterance(self, utterance_id: UUID) -> None:
        self.low_latency_committed_utterance_ids.pop(utterance_id, None)
        self.low_latency_committed_utterance_ids[utterance_id] = None
        while (
            len(self.low_latency_committed_utterance_ids) > _LOW_LATENCY_COMMITTED_TOMBSTONE_LIMIT
        ):
            self.low_latency_committed_utterance_ids.popitem(last=False)

    def clear_context(self) -> None:
        for authority in self._context_revisions.values():
            authority.target_versions.clear()
        self._context_revisions.clear()
        self.translation_history.clear()

    def invalidate_context_translation(self, utterance_id: UUID, *, source_index: int = 0) -> None:
        authority = self._context_revisions.pop((utterance_id, source_index), None)
        if authority is not None:
            authority.target_versions.clear()

    def remember_context(
        self,
        text: str,
        *,
        timestamp: float,
        source_language: str = "",
        target_language: str = "",
        max_entries: int | None = None,
        origin: str | None = None,
        utterance_id: UUID | None = None,
        revision: int = 0,
        generation: int | None = None,
        source_index: int = 0,
    ) -> None:
        text_clean = text.strip()

        history = self.translation_history
        if utterance_id is not None:
            incoming_version = (-1 if generation is None else generation, revision)
            authority = self._context_revisions.get((utterance_id, source_index))
            if authority is not None and incoming_version <= authority.version:
                return
            for index, entry in enumerate(history):
                if entry.utterance_id != utterance_id or entry.source_index != source_index:
                    continue
                previous_generation = -1 if entry.generation is None else entry.generation
                if incoming_version <= (previous_generation, entry.revision):
                    return
                del history[index]
                break
            self.invalidate_context_translation(utterance_id, source_index=source_index)
        if len(text_clean) < 2:
            return

        history.append(
            ContextEntry(
                text=text_clean,
                source_language=source_language,
                target_language=target_language,
                timestamp=timestamp,
                channel=self.channel,
                origin=origin or self.channel,
                utterance_id=utterance_id,
                revision=revision,
                generation=generation,
                source_index=source_index,
            )
        )
        if max_entries is not None and max_entries > 0:
            del history[:-max_entries]

    def remember_translation(
        self,
        *,
        utterance_id: UUID,
        revision: int,
        generation: int | None,
        target_language: str,
        text: str,
        source_index: int = 0,
        source_text: str | None = None,
    ) -> None:
        if not text.strip():
            return
        source_text = None if source_text is None else source_text.strip()
        for index, entry in enumerate(self.translation_history):
            if (
                entry.utterance_id == utterance_id
                and entry.source_index == source_index
                and entry.generation == generation
                and entry.revision == revision
                and (source_text is None or entry.text == source_text)
            ):
                if entry.translation_for(target_language) == text:
                    return
                identity = (utterance_id, source_index)
                authority = self._context_revisions.get(identity)
                if authority is None:
                    authority = _ContextRevision(
                        (-1 if generation is None else generation, revision), entry.origin
                    )
                    self._context_revisions[identity] = authority
                version = authority.target_versions.get(target_language, -1) + 1
                authority.target_versions[target_language] = version
                target = _ContextTranslation(target_language, text, version)
                translations = tuple(
                    item for item in entry._translations if item.target_language != target_language
                )
                self.translation_history[index] = replace(
                    entry, _translations=(*translations, target), _authority=authority
                )
                return

    def get_valid_context(
        self,
        *,
        now: float,
        source_language: str,
        time_window_s: float,
        max_entries: int,
        exclude_utterance_ids: frozenset[UUID] = frozenset(),
    ) -> list[ContextEntry]:
        eligible = [
            entry
            for entry in self.translation_history
            if entry.utterance_id not in exclude_utterance_ids
            and 0 <= now - entry.timestamp < time_window_s
            and (
                source_language == "auto"
                or not entry.source_language
                or entry.source_language == source_language
            )
            and len(entry.text.strip()) >= (1 if self.channel == "peer" and entry.revision else 2)
        ]
        if max_entries > 0 and len(eligible) > max_entries:
            return eligible[-max_entries:]
        return eligible

    async def clear_self_speech_state(self) -> None:
        if self.channel != "self":
            raise ValueError("speech-origin reset requires the Self channel")
        merge_buffer = self.merge_buffer
        if merge_buffer is not None:
            tasks = (
                merge_buffer.finalize_wait_task,
                merge_buffer.awaiting_vad_timeout_task,
                merge_buffer.resume_end_timeout_task,
            )
            for task in tasks:
                if task is not None and not task.done():
                    task.cancel()
            await asyncio.gather(
                *(task for task in tasks if task is not None),
                return_exceptions=True,
            )
        speech_ids = {
            utterance_id
            for utterance_id, source in self.utterance_sources.items()
            if source == "Mic"
        }
        if merge_buffer is not None:
            speech_ids.update(merge_buffer.utterance_ids)
        for utterance_id in speech_ids:
            self.utterances.pop(utterance_id, None)
            self.utterance_sources.pop(utterance_id, None)
            self.utterance_start_times.pop(utterance_id, None)
            self.speech_ended_ids.discard(utterance_id)
        self.merge_buffer = None

    async def clear_live_translation_state(self) -> None:
        translation_task_ids = set(self.translation_tasks)
        translation_tasks = list(self.translation_tasks.values())
        for task in translation_tasks:
            task.cancel()
        if translation_tasks:
            await asyncio.gather(*translation_tasks, return_exceptions=True)
        self.translation_tasks.clear()

        for utterance_id in translation_task_ids:
            self.utterance_start_times.pop(utterance_id, None)
            self.speech_ended_ids.discard(utterance_id)

        await self._clear_merge_state()

    async def reset_speech_runtime_state(self) -> None:
        await self._clear_merge_state()
        self.utterances.clear()
        self.utterance_sources.clear()
        for identity, authority in tuple(self._context_revisions.items()):
            if authority.origin == "self":
                authority.target_versions.clear()
                del self._context_revisions[identity]
        self.translation_history[:] = [
            entry for entry in self.translation_history if entry.origin != "self"
        ]
        self.utterance_start_times.clear()
        self.speech_ended_ids.clear()
        self.low_latency_committed_utterance_ids.clear()
        self.stt_task = None

    async def _clear_merge_state(self) -> None:
        if self.merge_buffer is None:
            return

        merge_buffer = self.merge_buffer
        merge_tasks = [
            merge_buffer.finalize_wait_task,
            merge_buffer.awaiting_vad_timeout_task,
            merge_buffer.resume_end_timeout_task,
        ]
        for task in merge_tasks:
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *(task for task in merge_tasks if task is not None), return_exceptions=True
        )
        for utterance_id in merge_buffer.utterance_ids:
            self.utterances.pop(utterance_id, None)
            self.utterance_sources.pop(utterance_id, None)
            self.utterance_start_times.pop(utterance_id, None)
            self.speech_ended_ids.discard(utterance_id)

        self.merge_buffer = None

    async def reset_runtime_state(self) -> None:
        await self.clear_live_translation_state()
        self.utterances.clear()
        self.utterance_sources.clear()
        self.utterance_start_times.clear()
        self.clear_context()
        self.speech_ended_ids.clear()
        self.low_latency_committed_utterance_ids.clear()
        self.stt_task = None
