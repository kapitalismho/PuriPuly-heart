from __future__ import annotations

import asyncio
import hashlib
import re
from collections import OrderedDict
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from uuid import UUID, uuid4

from puripuly_heart.core.audio.ownership import AudioSegmentSnapshot
from puripuly_heart.core.clock import Clock
from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task
from puripuly_heart.core.orchestrator.channel_runtime import ChannelRuntime, ContextEntry
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfigSnapshot,
    translation_configs_match,
)
from puripuly_heart.core.orchestrator.translation_output_projection import (
    TranslationOutputProjectionOwner,
)
from puripuly_heart.core.orchestrator.translation_request import (
    PreparedTranslationRequest,
    TranslationProcessRequest,
    TranslationRequestPort,
    _UnmappedDetectedLanguage,
)
from puripuly_heart.core.orchestrator.translation_turn import (
    TranslationOutputSubmission,
    _final_transcript_fragment,
    _final_transcript_segments,
    _FinalTranscriptSegment,
    _native_peer_source_groups,
    _source_speaker_runs,
    _translation_turn_child_id,
)
from puripuly_heart.core.overlay.peer_caption_layout import estimate_peer_translation_lines
from puripuly_heart.core.overlay.sink import (
    PeerCaptionLineage,
    PeerCaptionRevision,
    PeerPreviewLifetime,
)
from puripuly_heart.core.peer_sharing.contracts import SourceUnit
from puripuly_heart.core.speaker_identity import (
    PeerSpeakerIdentityAllocator,
    native_peer_attribution,
)
from puripuly_heart.core.stt.backend import (
    STTFinalSpeakerRevision,
    STTNativeSegmentRef,
    STTNativeSpeakerMerge,
    STTProviderTurnUpdate,
)
from puripuly_heart.domain.models import (
    FinalLanguageRun,
    FinalSpeakerRun,
    SpeakerAssignment,
    SpeakerAttribution,
    SpeakerKey,
    Transcript,
)
from puripuly_heart.domain.readings import ReadingContext, merge_reading_contexts

PeerRequestKind = Literal["final", "preview", "repair", "continuation"]
_SCRIBE_SOURCE = "elevenlabs_scribe"
_SCRIBE_RETENTION = 32
_NATIVE_PEER_SPEAKERS = frozenset({"soniox", _SCRIBE_SOURCE})
_OPEN_WORDS = frozenset(
    "a about am an and are as at because but can could for from had has have her his how if in "
    "is its may might must my of on or our shall should so that the their they to was were what "
    "when which while who will with would your".split()
)
_KOREAN_ENDINGS = tuple(
    "면서 지만 는데 은데 어서 아서 해서 니까 으며 며 고 면 도록 려고 다가 거나 든지 은 는 이 가 을 를 에 "
    "에서 의 와 과 로 으로 도 만".split()
)
_REPLIES = {
    "en": frozenset(
        "yeah yes yep no nope okay ok right sure mhm uh-huh hmm oh wow really exactly true".split()
    ),
    "ko": frozenset("네 예 응 어 아니 아니요 아뇨 그래 그렇죠 맞아 맞아요 음 아 오".split()),
    "ja": frozenset("はい うん いいえ ええ そう".split()),
}


def preview_source(text: str) -> str:
    text = text.strip()
    boundaries = tuple(re.finditer(r"[.!?。？！,，、;；:：…—](?:[.!?…]*)", text))
    for boundary in reversed(boundaries):
        if boundary.end() >= len(text) / 2:
            return text[: boundary.end()].strip()
    return text


def join_action(
    previous: str,
    incoming: str,
    *,
    language: str,
    gap_s: float | None,
    expected_lines: float,
    provider_id: str,
    sealed: AudioSegmentSnapshot | None,
    decay: bool = False,
) -> Literal["merge", "continuation", "independent"]:
    language = language.lower().split("-", 1)[0]
    reply_text = incoming.lower().strip(" \t\n.!?。？！,，、:;\"'“”‘’")
    replies = _REPLIES.get(language, frozenset())
    words = re.findall(r"\w+(?:-\w+)*", reply_text)
    if gap_s is None or gap_s > 1.5 or (words and all(word in replies for word in words)):
        return "independent"
    previous = previous.rstrip()
    incoming = incoming.lstrip()
    previous_words = previous.rstrip(".!?。？！,，、:;\"'“”‘’").split()
    last_word = previous_words[-1].lower() if previous_words else ""
    r0 = (
        previous.endswith(("—", "-", "...", "…", ",", "，", "、"))
        or not previous.endswith((".", "?", "!", "。", "？", "！"))
        or (language == "en" and (last_word in _OPEN_WORDS or (incoming and incoming[0].islower())))
        or (language == "ko" and last_word.endswith(_KOREAN_ENDINGS))
    )
    acoustic = sealed is not None and (
        sealed.seal_reason == "delivery_deadline"
        or (
            sealed.seal_reason == "delivery_pause"
            and sealed.delivery_pause_s is not None
            and sealed.sealed_at_monotonic_s is not None
            and sealed.sealed_at_monotonic_s - sealed.opened_at_monotonic_s >= 4.0
            and sealed.delivery_pause_s < 0.5
        )
        or sealed.smart_turn_incomplete
    )
    r1 = (
        (
            previous.endswith(("—", "–", "-", "…", "...", ",", "，", "、", ":", ";"))
            or decay
            or (provider_id != "gemini_transcribe" and acoustic)
        )
        and not previous.endswith(("?", "!", "？", "！"))
        and expected_lines <= 4
    )
    if not (r0 or r1):
        return "independent"
    return "merge" if expected_lines <= 2 else "continuation"


@dataclass(slots=True)
class _ScribeCommit:
    native_segment: STTNativeSegmentRef
    provider_epoch: object
    transcript: Transcript


@dataclass(frozen=True, slots=True)
class _ScribePart:
    commit: _ScribeCommit | None
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start

    def runs(self, scope: str) -> tuple[FinalSpeakerRun, ...]:
        if self.commit is None:
            return (
                FinalSpeakerRun(
                    " ", None, scope, source=_SCRIBE_SOURCE, attribution_state="missing"
                ),
            )
        return _source_speaker_runs(self.commit.transcript, self.start, self.end)


@dataclass(slots=True, eq=False)
class _ScribeFamily:
    config: TranslationRuntimeConfigSnapshot
    lineage: PeerCaptionLineage | None
    captions: tuple[_Caption, ...] = ()


@dataclass(slots=True, eq=False)
class _Caption:
    utterance_id: UUID
    generation: int
    source_order: int
    provider_id: str
    scope: tuple[object, ...]
    source_language: str | None = None
    source: str = ""
    revision: int = 0
    published_revision: int = 0
    accepted_revision: int = 0
    context: tuple[ContextEntry, ...] | None = None
    last_final_at: float | None = None
    sealed: AudioSegmentSnapshot | None = None
    decay: bool = False
    superseded: tuple[UUID, ...] = ()
    speaker_assignment: SpeakerAssignment | None = None
    native_speakers: bool = False
    source_runs: tuple[FinalSpeakerRun, ...] = ()
    continuity_key: SpeakerKey | None = None
    scribe_continuity: SpeakerKey | None = None
    scribe_continues: UUID | None = None
    admitted: asyncio.Event = field(default_factory=asyncio.Event)
    predecessor: asyncio.Event | None = None
    absorbed_admissions: dict[UUID, asyncio.Event] = field(default_factory=dict)
    final_admissions: set[asyncio.Event] = field(default_factory=set)
    scribe_family: _ScribeFamily | None = None
    scribe_parts: tuple[_ScribePart, ...] = ()
    lineage: PeerCaptionLineage | None = None
    required_lineage_members: tuple[UUID, ...] = ()
    history_after: UUID | None = None
    history_removals: tuple[UUID, ...] = ()
    preview_lifetime: PeerPreviewLifetime | None = None
    translating_task: asyncio.Task[None] | None = field(default=None, repr=False)
    reading_context: ReadingContext = ReadingContext()


@dataclass(slots=True)
class _Segment:
    caption: _Caption
    first_partial_at: float
    next_check_at: float
    partial: str
    config: TranslationRuntimeConfigSnapshot
    last_partial_length: int = 0
    last_preview_source: str = ""
    preview_task: asyncio.Task[None] | None = None
    timer: asyncio.Task[None] | None = None
    pending: str | None = None
    closed: bool = False
    preview_frozen: bool = False
    local_preview: bool = False
    shared_request: PreparedTranslationRequest | None = None
    shared_result: TranslationOutputSubmission | None = None
    source_is_current: Callable[[], bool] | None = None

    @property
    def preview_deadline_at(self) -> float | None:
        lifetime = self.caption.preview_lifetime
        return lifetime.deadline_at if lifetime is not None else None


@dataclass(slots=True)
class PeerCaptionOwner:
    runtime: ChannelRuntime
    requests: TranslationRequestPort
    output: TranslationOutputProjectionOwner
    clock: Clock
    speaker_identities: PeerSpeakerIdentityAllocator = field(
        default_factory=PeerSpeakerIdentityAllocator
    )
    speaker_diarization: Callable[[str], bool] = lambda _provider_id: False
    shared_translated: Callable[[tuple[UUID, ...], str, bool], None] | None = None
    max_source_chars: int = 65536
    max_requests: int = 32
    request_timeout_s: float = 30.0
    max_shared_waiting: int = 32
    _shared_waiting: int = field(init=False, default=0)
    shared_saturated: bool = field(init=False, default=False)
    _segments: dict[UUID, _Segment] = field(default_factory=dict)
    _preview_deadlines: dict[UUID, tuple[tuple[object, ...], float]] = field(default_factory=dict)
    _last: _Caption | None = None
    _tail: asyncio.Event | None = None
    _completed: OrderedDict[UUID, None] = field(default_factory=OrderedDict)
    _scribe_commits: OrderedDict[UUID, _ScribeCommit] = field(default_factory=OrderedDict)
    _scribe_families: OrderedDict[UUID, _ScribeFamily] = field(default_factory=OrderedDict)
    _tasks: set[asyncio.Task[None]] = field(default_factory=set)
    _scope: LifecycleScope = field(default_factory=lambda: LifecycleScope("PeerCaptionOwner"))
    _slots: asyncio.Semaphore = field(init=False)
    _epoch: int = 0
    request_counts: dict[str, int] = field(
        default_factory=lambda: {kind: 0 for kind in ("preview", "final", "repair", "continuation")}
    )

    def __post_init__(self) -> None:
        self._slots = asyncio.Semaphore(self.max_requests)

    def _start(self, coroutine: Coroutine[Any, Any, None], name: str) -> asyncio.Task[None]:
        task = start_lifecycle_task(self._scope, coroutine, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def sharing_boundary(self) -> None:
        self._last = None

    def cutoff_room(self) -> None:
        self._epoch += 1
        self.sharing_boundary()
        for utterance_id in tuple(self._segments):
            self.abandon(utterance_id)
        for task in self._tasks:
            task.cancel()
        self._tail = None
        self._scribe_commits.clear()
        self._scribe_families.clear()

    async def reset(self) -> None:
        self._epoch += 1
        for segment in self._segments.values():
            segment.closed = True
        await self.output.reset_peer_caption_admission()
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._scope.close()
        self._scope = LifecycleScope("PeerCaptionOwner")
        self._segments.clear()
        self._preview_deadlines.clear()
        self._last = None
        self._tail = None
        self._completed.clear()
        self._scribe_commits.clear()
        self._scribe_families.clear()

    async def drain(self) -> None:
        for utterance_id in tuple(self._segments):
            self.abandon(utterance_id)
        self._preview_deadlines.clear()
        await self.wait_for_idle()

    async def wait_for_idle(self) -> None:
        while True:
            requests = tuple(task for task in self._tasks if ":timer:" not in task.get_name())
            if not requests:
                return
            results = await asyncio.gather(*requests, return_exceptions=True)
            self._tasks.difference_update(requests)
            for result in results:
                if isinstance(result, Exception):
                    raise result

    def _new_caption(
        self,
        transcript: Transcript,
        provider_id: str,
        scope: tuple[object, ...],
        *,
        track_scribe_lineage: bool,
    ) -> _Caption:
        if transcript.publication_generation is None or transcript.source_order is None:
            raise ValueError("Cloud Peer requires admitted publication identity")
        caption = _Caption(
            transcript.utterance_id,
            transcript.publication_generation,
            transcript.source_order,
            provider_id,
            scope,
            predecessor=self._tail,
        )
        if track_scribe_lineage:
            caption.lineage = self.output.output_runtime.open_peer_caption_lineage()
        self._tail = caption.admitted
        return caption

    def _snapshot_context(
        self,
        caption: _Caption,
        config: TranslationRuntimeConfigSnapshot,
        *,
        all_eligible: bool = False,
    ) -> tuple[ContextEntry, ...]:
        if all_eligible:
            config = replace(config, value=replace(config.value, integrated_context_max_entries=0))
        return self.requests.snapshot_context(
            channel="peer",
            config_snapshot=config,
            exclude_utterance_ids=frozenset((caption.utterance_id,)),
            detected_language=caption.source_language,
        )

    def _continuation_context(
        self, caption: _Caption, previous: _Caption, config: TranslationRuntimeConfigSnapshot
    ) -> tuple[ContextEntry, ...] | None:
        context = self._snapshot_context(caption, config)
        index = next(
            (i for i in range(len(context) - 1, -1, -1) if context[i].channel == "peer"), -1
        )
        if index < 0:
            if not context:
                return None
            eligible = self._snapshot_context(caption, config, all_eligible=True)
            entry = next((entry for entry in reversed(eligible) if entry.channel == "peer"), None)
            if entry is None:
                return None
            context = (entry, *context[1:])
            index = 0
        entry = context[index]
        if (
            entry.utterance_id != previous.utterance_id
            or entry.generation != previous.generation
            or entry.revision != previous.revision
        ):
            return None
        target = self.requests.target_language_for("peer", config.value)
        text = entry.translation_for(target)
        if text is not None and not self.output.output_runtime.peer_caption_translation_is_shown(
            previous.utterance_id, previous.generation, previous.revision, target, text
        ):
            entry = entry.without_translations()
            return (*context[:index], entry, *context[index + 1 :])
        return context

    def _revalidate_frozen_context(
        self,
        context: tuple[ContextEntry, ...],
        config: TranslationRuntimeConfigSnapshot,
    ) -> tuple[ContextEntry, ...]:
        target = self.requests.target_language_for("peer", config.value)
        cutoff = self.clock.now() - config.value.integrated_context_time_window_s
        updated: list[ContextEntry] | None = None
        for index, entry in enumerate(context):
            if entry.timestamp <= cutoff and entry.translation_for(target) is not None:
                if updated is None:
                    updated = list(context)
                updated[index] = entry.without_translations()
        return tuple(updated) if updated is not None else context

    def _history_entry(
        self,
        caption: _Caption,
        config: TranslationRuntimeConfigSnapshot,
        prepared: PreparedTranslationRequest | None = None,
    ) -> ContextEntry:
        assert caption.last_final_at is not None
        return ContextEntry(
            caption.source,
            prepared.source_language if prepared is not None else caption.source_language or "",
            self.requests.target_language_for("peer", config.value),
            caption.last_final_at,
            channel="peer",
            origin=self._shared_speaker(caption) or "peer",
            utterance_id=caption.utterance_id,
            revision=caption.revision,
            generation=caption.generation,
        )

    def _trim_history(self, config: TranslationRuntimeConfigSnapshot) -> None:
        limit = config.value.integrated_context_max_entries
        if limit > 0:
            del self.runtime.translation_history[:-limit]

    @staticmethod
    def _shared_speaker(caption: _Caption) -> str | None:
        assignment = caption.speaker_assignment
        if assignment is not None and assignment.attribution.source == "peer_sharing":
            key = assignment.attribution.key
            if key is not None:
                return key.local_speaker_id
        return None

    def _prepare(
        self,
        caption: _Caption,
        source: str,
        kind: PeerRequestKind,
        config: TranslationRuntimeConfigSnapshot,
    ) -> PreparedTranslationRequest | None:
        context = caption.context
        if context is None:
            context = caption.context = self._snapshot_context(caption, config)
        elif kind != "continuation":
            context = self._revalidate_frozen_context(context, config)
        try:
            prepared = self.requests.prepare(
                source,
                channel="peer",
                config_snapshot=config,
                detected_language=caption.source_language,
                peer_request_kind=kind,
                frozen_context_entries=context,
            )
        except _UnmappedDetectedLanguage:
            return None
        speaker = self._shared_speaker(caption)
        if speaker is not None and config.value.integrated_context_enabled:
            history = f"{prepared.context}\n" if prepared.context else ""
            prepared = replace(prepared, context=f"{history}Current speaker: {speaker}")
        return replace(prepared, provider_generation=self.requests.provider_generation)

    async def set_preview_deadline(
        self, utterance_id: UUID, *, scope: tuple[object, ...], expires_at_s: float
    ) -> None:
        if self.is_completed(utterance_id):
            return
        segment = self._segments.get(utterance_id)
        if segment is None:
            self._preview_deadlines.setdefault(utterance_id, (scope, expires_at_s))
            return
        lifetime = segment.caption.preview_lifetime
        if (
            lifetime is None
            or segment.caption.scope != scope
            or segment.closed
            or lifetime.deadline_at is not None
        ):
            return
        lifetime.deadline_at = expires_at_s
        if not self._preview_is_current(segment):
            await self._freeze_preview(segment)
            return
        if expires_at_s < segment.next_check_at:
            if segment.timer is not None:
                segment.timer.cancel()
            self._start_preview_timer(segment)

    def _preview_is_current(self, segment: _Segment) -> bool:
        return (
            not segment.closed
            and not segment.preview_frozen
            and (not segment.local_preview or self._translation_active())
            and (segment.source_is_current is None or segment.source_is_current())
            and (
                segment.preview_deadline_at is None
                or self.clock.now() < segment.preview_deadline_at
            )
        )

    def _start_preview_timer(self, segment: _Segment) -> None:
        phase = "refresh" if segment.preview_deadline_at is None else "deadline"
        segment.timer = self._start(
            self._timer(segment), f"peer:timer:{segment.caption.utterance_id}:{phase}"
        )

    async def _freeze_preview(self, segment: _Segment) -> None:
        segment.preview_frozen = True
        segment.pending = None
        if segment.timer is not None and segment.timer is not asyncio.current_task():
            segment.timer.cancel()
        if segment.preview_task is not None:
            segment.preview_task.cancel()
        await self.output.output_runtime.freeze_peer_caption_preview(segment.caption.utterance_id)

    def can_preview_local(self) -> bool:
        return len(self._segments) < 2 and self.can_preview_shared()

    def can_preview_shared(self) -> bool:
        return (
            not self._slots.locked()
            and self.output.has_overlay_destination
            and self.requests.preview_available
            and self.requests.translation_enabled_for("peer")
        )

    def shared_preview_order(self, uid: UUID) -> int | None:
        segment = self._segments.get(uid)
        return segment.caption.source_order if segment is not None else None

    def preview_shared(
        self,
        uid: UUID,
        run: FinalSpeakerRun,
        *,
        palette_index: int | None,
        generation: int,
        order: int,
        scope: tuple[object, ...],
        config: TranslationRuntimeConfigSnapshot,
    ) -> None:
        caption = _Caption(
            uid,
            generation,
            order,
            "peer_sharing",
            scope,
            speaker_assignment=SpeakerAssignment(
                run.attribution,
                scope_order=(generation, order, 0),
                palette_index=palette_index,
            ),
        )
        self._start_preview(caption, run.text, run.text, config)

    def withdraw_shared(self, uid: UUID) -> None:
        segment = self._segments.get(uid)
        if segment is not None:
            self.abandon(uid)
            if segment.caption.accepted_revision:
                self.output.output_runtime.withdraw_peer_preview(uid)

    def preview_local(
        self,
        event: STTProviderTurnUpdate,
        *,
        provider_id: str,
        order: int,
        scope: tuple[object, ...],
        config: TranslationRuntimeConfigSnapshot,
    ) -> None:
        uid = event.identity.segment.segment_id
        generation = event.identity.segment.activation_generation
        if (
            uid in self._completed
            or uid in self._segments
            or len(event.text) > self.max_source_chars
            or not self.can_preview_local()
        ):
            return
        source = preview_source(event.text)
        if not source:
            return
        runs = event.final_language_runs
        caption = _Caption(
            uid,
            generation,
            order,
            provider_id,
            scope,
            source_language=runs[0].language if runs else None,
            speaker_assignment=SpeakerAssignment(
                SpeakerAttribution("non_diarized"), scope_order=(generation, order, 0)
            ),
            reading_context=event.identity.reading_context,
        )
        self._start_preview(caption, event.text, source, config, event.is_current)

    def _start_preview(
        self,
        caption: _Caption,
        text: str,
        source: str,
        config: TranslationRuntimeConfigSnapshot,
        is_current: Callable[[], bool] | None = None,
    ) -> None:
        segment = _Segment(
            caption,
            self.clock.now(),
            float("inf"),
            text,
            config,
            pending=source,
            local_preview=True,
            source_is_current=is_current,
        )
        uid = caption.utterance_id
        self._segments[uid] = segment
        segment.preview_task = self._start(self._previews(segment), f"peer:preview:{uid}")

    async def finish_local_preview(self, uid: UUID) -> None:
        segment = self._segments.get(uid)
        if segment is None or not segment.local_preview:
            await self.retire(uid)
            return
        self._complete(uid)
        if not segment.caption.accepted_revision:
            self.abandon(uid)
            return
        await self._freeze_preview(segment)

    def local_replacement_revision(self, uid: UUID) -> int:
        segment = self._segments.get(uid)
        if segment is None or not segment.local_preview:
            return 0
        return segment.caption.revision + 1

    async def partial(
        self,
        transcript: Transcript,
        *,
        provider_id: str,
        scope: tuple[object, ...],
        config: TranslationRuntimeConfigSnapshot,
        source_is_current: Callable[[], bool] | None = None,
    ) -> None:
        if not self.output.output_runtime.peer_publication_is_authorized(
            transcript.publication_generation, transcript.source_order
        ):
            return
        if transcript.utterance_id in self._completed:
            return
        segment = self._segments.get(transcript.utterance_id)
        deadline = None
        if segment is not None:
            if not self._preview_is_current(segment):
                return
        elif provider_id == "gemini_transcribe":
            remembered = self._preview_deadlines.get(transcript.utterance_id)
            if remembered is not None and remembered[0] == scope:
                deadline = remembered[1]
                if self.clock.now() >= deadline:
                    return
        if len(transcript.text) > self.max_source_chars:
            raise ValueError("Peer partial text capacity exceeded")
        if not transcript.text.strip():
            if segment is not None and provider_id != "qwen_audio":
                segment.caption.revision += 1
                segment.partial = ""
                segment.pending = None
                if segment.preview_task is not None:
                    segment.preview_task.cancel()
                await self.output.supersede_peer_caption_previews((transcript.utterance_id,))
            return
        if segment is None:
            if len(self._segments) >= 2:
                raise ValueError("Peer open segment capacity exceeded")
            started = (
                transcript.created_at if transcript.created_at is not None else self.clock.now()
            )
            diarization = self.speaker_diarization(provider_id)
            caption = self._new_caption(
                transcript,
                provider_id,
                scope,
                track_scribe_lineage=provider_id == _SCRIBE_SOURCE and diarization,
            )
            if provider_id == "gemini_transcribe":
                caption.preview_lifetime = PeerPreviewLifetime(deadline)
            if not diarization:
                caption.speaker_assignment = SpeakerAssignment(
                    SpeakerAttribution("non_diarized"),
                    scope_order=(caption.generation, caption.source_order, 0),
                )
            segment = _Segment(
                caption,
                started,
                started + 5.0,
                transcript.text,
                config,
                source_is_current=source_is_current,
            )
            self._segments[transcript.utterance_id] = segment
            self._preview_deadlines.pop(transcript.utterance_id, None)
            self._start_preview_timer(segment)
        segment.partial = transcript.text

    async def _timer(self, segment: _Segment) -> None:
        while not segment.closed and not segment.preview_frozen:
            wake_at = segment.next_check_at
            if segment.preview_deadline_at is not None:
                wake_at = min(wake_at, segment.preview_deadline_at)
            await asyncio.sleep(max(0.0, wake_at - self.clock.now()))
            await self._check_preview(segment)

    def _translation_active(self) -> bool:
        return self.requests.provider_available and self.requests.translation_enabled_for("peer")

    async def check_previews(self) -> None:
        for segment in tuple(self._segments.values()):
            await self._check_preview(segment)

    async def _check_preview(self, segment: _Segment) -> None:
        if segment.closed or segment.preview_frozen:
            return
        if not self._preview_is_current(segment):
            await self._freeze_preview(segment)
            return
        now = self.clock.now()
        if now < segment.next_check_at:
            return
        segment.next_check_at = now + 4.0
        if not self._translation_active():
            return
        source = preview_source(segment.partial)
        if len(segment.partial) > segment.last_partial_length and len(source) > len(
            segment.last_preview_source
        ):
            segment.last_partial_length = len(segment.partial)
            segment.last_preview_source = source
            segment.pending = source
        if segment.pending is not None and (
            segment.preview_task is None or segment.preview_task.done()
        ):
            segment.preview_task = self._start(
                self._previews(segment), f"peer:preview:{segment.caption.utterance_id}"
            )

    async def _previews(self, segment: _Segment) -> None:
        while segment.pending is not None and self._preview_is_current(segment):
            if not self._translation_active():
                return
            source, segment.pending = segment.pending, None
            if segment.local_preview and (
                self._slots.locked()
                or not self.requests.preview_available
                or not self.output.has_overlay_destination
            ):
                return
            shared = segment.caption.provider_id == "peer_sharing"
            prepared = self._prepare(
                segment.caption, source, "final" if shared else "preview", segment.config
            )
            await self._slots.acquire()
            if not self._preview_is_current(segment):
                self._slots.release()
                return
            if not self._translation_active():
                self._slots.release()
                if segment.pending is None:
                    segment.pending = source
                return
            if prepared is not None:
                prepared = replace(prepared, provider_generation=self.requests.provider_generation)
            if shared:
                segment.shared_request = prepared
            segment.caption.revision += 1
            revision = segment.caption.revision
            await self._execute(
                segment.caption,
                source,
                "preview",
                revision,
                segment.config,
                prepared,
                segment,
                assignment=segment.caption.speaker_assignment,
                admitted=segment.caption.admitted,
                predecessor=segment.caption.predecessor,
                peer_preview_lifetime=segment.caption.preview_lifetime,
            )

    def abandon(self, utterance_id: UUID) -> None:
        self._preview_deadlines.pop(utterance_id, None)
        segment = self._segments.pop(utterance_id, None)
        if segment is None:
            return
        segment.closed = True
        segment.pending = None
        segment.caption.admitted.set()
        for task in (segment.timer, segment.preview_task):
            if task is not None:
                task.cancel()

    def _complete(self, utterance_id: UUID) -> None:
        self._preview_deadlines.pop(utterance_id, None)
        self._completed[utterance_id] = None
        while len(self._completed) > 4096:
            self._completed.popitem(last=False)

    async def retire(self, utterance_id: UUID) -> None:
        segment = self._segments.get(utterance_id)
        self._complete(utterance_id)
        if segment is None:
            return
        caption = segment.caption
        self.abandon(utterance_id)
        caption.revision += 1
        await self.output.supersede_peer_caption_previews((utterance_id,))
        await self.output.project_peer_caption(
            TranslationOutputSubmission(
                caption.utterance_id,
                caption.utterance_id,
                0,
                "peer",
                "Peer",
                "",
                caption.source_language,
                self.requests.target_language_for("peer", segment.config.value),
                "source_only",
                segment.config,
                publication_generation=caption.generation,
                source_order=caption.source_order,
                peer_caption_revision=caption.revision,
                peer_superseded_unit_ids=caption.superseded,
                speaker_assignment=caption.speaker_assignment,
            ),
            peer_preview_lifetime=caption.preview_lifetime,
        )

    async def retire_epoch(self, provider_epoch_id: str) -> None:
        for utterance_id, (scope, _deadline) in tuple(self._preview_deadlines.items()):
            if scope[-1:] == (provider_epoch_id,):
                self._complete(utterance_id)
        for utterance_id, segment in tuple(self._segments.items()):
            if segment.caption.scope[-1:] == (provider_epoch_id,):
                await self.retire(utterance_id)
        for uid, family in tuple(self._scribe_families.items()):
            if family.captions and family.captions[0].scope[-1:] == (provider_epoch_id,):
                self._scribe_families.pop(uid)
        for uid, commit in tuple(self._scribe_commits.items()):
            if commit.provider_epoch == provider_epoch_id:
                self._scribe_commits.pop(uid)

    def is_completed(self, utterance_id: UUID) -> bool:
        return utterance_id in self._completed

    async def _confirm_shared(
        self,
        segment: _Segment,
        source: str,
        kind: PeerRequestKind,
        revision: int,
        config: TranslationRuntimeConfigSnapshot,
        prepared: PreparedTranslationRequest | None,
    ) -> TranslationOutputSubmission | None:
        task = segment.preview_task
        draft = segment.shared_request
        if (
            kind != "final"
            or draft is None
            or prepared is None
            or not self._translation_active()
            or not translation_configs_match(segment.config.value, config.value)
            or replace(draft, requested_at=prepared.requested_at) != prepared
            or not self.output.soft_reuse_mode(segment.partial, source, trailing_only=True)
        ):
            if task is not None:
                task.cancel()
            return None
        if task is not None and segment.shared_result is None:
            await task
        result = segment.shared_result
        if (
            result is None
            or result.translation is None
            or draft.provider_generation != self.requests.provider_generation
        ):
            return None
        translation = result.translation
        if source != result.source_text:
            translation = replace(
                translation, source_text=source, source_text_hash=None, source_text_len=None
            )
        return replace(
            result,
            source_text=source,
            translation=translation,
            config_snapshot=config,
            peer_request_kind="final",
            peer_caption_revision=revision,
        )

    async def shared_final(
        self,
        transcript: Transcript,
        *,
        unit: SourceUnit,
        palette_index: int | None,
        scope: tuple[object, ...],
        config: TranslationRuntimeConfigSnapshot,
    ) -> None:
        assignment = SpeakerAssignment(
            transcript.final_speaker_runs[0].attribution,
            scope_order=(transcript.publication_generation or 0, transcript.source_order or 0, 0),
            palette_index=palette_index,
            source_text_range=transcript.source_text_range,
            source_text_revision=transcript.source_text_revision,
        )
        await self._final_fragment(
            transcript,
            assignment,
            provider_id="peer_sharing",
            scope=scope,
            config=config,
            sealed=None,
            native_speakers=False,
            scribe_commit=None,
            scribe_family=None,
            shared_unit=unit,
        )

    async def final(
        self,
        transcript: Transcript,
        *,
        provider_id: str,
        scope: tuple[object, ...],
        config: TranslationRuntimeConfigSnapshot,
        sealed: AudioSegmentSnapshot | None = None,
        native_segment: STTNativeSegmentRef | None = None,
    ) -> None:
        owner_epoch = self._epoch
        if not self.output.output_runtime.peer_publication_is_authorized(
            transcript.publication_generation, transcript.source_order
        ):
            return
        if transcript.utterance_id in self._completed:
            return
        if len(transcript.text) > self.max_source_chars:
            raise ValueError("Peer final text capacity exceeded")
        if not transcript.text.strip():
            await self.retire(transcript.utterance_id)
            return
        target = self.requests.target_language_for("peer", config.value)
        native_speakers = provider_id in _NATIVE_PEER_SPEAKERS and any(
            run.source == provider_id for run in transcript.final_speaker_runs
        )
        scribe_commit = None
        scribe_family = None
        if native_segment is not None and provider_id == _SCRIBE_SOURCE:
            scribe_commit = _ScribeCommit(native_segment, scope[-1], transcript)
            self._scribe_commits[transcript.utterance_id] = scribe_commit
            if len(self._scribe_commits) > _SCRIBE_RETENTION:
                self._scribe_commits.popitem(last=False)
        source_groups = (
            _native_peer_source_groups(transcript)
            if native_speakers
            else _final_transcript_segments(transcript, split_speakers=True)
        )
        if not source_groups and scribe_commit is not None:
            source_groups = (
                _FinalTranscriptSegment(transcript.text, "", source_text_end=len(transcript.text)),
            )
        fragments = tuple(
            _final_transcript_fragment(
                transcript,
                segment,
                (
                    transcript.utterance_id
                    if sequence == 0
                    else _translation_turn_child_id(
                        transcript.utterance_id,
                        turn_kind="peer",
                        run_index=sequence,
                        target_index=0,
                        run_language=segment.language,
                        target_language=target,
                        primary_uses_parent_identity=False,
                    )
                ),
                preserve_speaker_runs=native_speakers,
            )
            for sequence, segment in enumerate(
                segment for segment in source_groups if segment.text.strip()
            )
        )
        if not fragments:
            await self.retire(transcript.utterance_id)
            return
        assignments = tuple(
            self.speaker_identities.observe(
                fragment, child_sequence=sequence, native_speakers=native_speakers
            )
            for sequence, fragment in enumerate(fragments)
        )
        for fragment in fragments:
            self.speaker_identities.retire(fragment.utterance_id)
        self._complete(transcript.utterance_id)
        for fragment, assignment in zip(fragments, assignments, strict=True):
            caption = await self._final_fragment(
                fragment,
                assignment,
                provider_id=provider_id,
                scope=scope,
                config=config,
                sealed=sealed,
                native_speakers=native_speakers,
                scribe_commit=scribe_commit,
                scribe_family=scribe_family,
            )
            if owner_epoch != self._epoch:
                return
            scribe_family = caption.scribe_family
        if scribe_family is not None:
            family_id = scribe_family.captions[0].utterance_id
            self._scribe_families[family_id] = scribe_family
            self._scribe_families.move_to_end(family_id)
            if len(self._scribe_families) > _SCRIBE_RETENTION:
                self._scribe_families.popitem(last=False)

    async def _final_fragment(
        self,
        transcript: Transcript,
        assignment: SpeakerAssignment,
        *,
        provider_id: str,
        scope: tuple[object, ...],
        config: TranslationRuntimeConfigSnapshot,
        sealed: AudioSegmentSnapshot | None,
        native_speakers: bool,
        scribe_commit: _ScribeCommit | None,
        scribe_family: _ScribeFamily | None,
        shared_unit: SourceUnit | None = None,
    ) -> _Caption:
        segment = self._segments.pop(transcript.utterance_id, None)
        if segment is not None:
            segment.closed = True
            segment.pending = None
            if shared_unit is None:
                for task in (segment.timer, segment.preview_task):
                    if task is not None:
                        task.cancel()
        if segment is not None and shared_unit is None:
            caption = segment.caption
        else:
            caption = self._new_caption(
                transcript, provider_id, scope, track_scribe_lineage=scribe_commit is not None
            )
            if segment is not None:
                caption.revision = segment.caption.revision
        if scribe_commit is not None:
            if scribe_family is None:
                scribe_family = _ScribeFamily(config, caption.lineage)
            caption.lineage = scribe_family.lineage
            caption.scribe_family = scribe_family
            start, end = transcript.source_text_range or (0, len(transcript.text))
            caption.scribe_parts = (_ScribePart(scribe_commit, start, end),)
        request_admission = caption.admitted
        if native_speakers and segment is not None:
            request_admission = asyncio.Event()
            self._tail = request_admission
            if scribe_commit is not None:
                caption.admitted = request_admission
        caption.speaker_assignment = assignment
        caption.native_speakers = native_speakers
        caption.source_runs = transcript.final_speaker_runs
        caption.reading_context = transcript.reading_context
        caption.continuity_key = assignment.attribution.key
        languages = {run.language for run in transcript.final_language_runs if run.language}
        caption.source_language = next(iter(languages)) if len(languages) == 1 else None
        source = transcript.text
        kind: PeerRequestKind = "final"
        previous = self._last
        if previous is not None and previous.scope == scope and previous.provider_id == provider_id:
            previous_language = previous.source_language or self.requests.source_language_for(
                "peer", config.value
            )
            separator = "" if previous.source[-1:].isspace() or source[:1].isspace() else " "
            merged = previous.source + separator + source
            gap = (
                None
                if segment is None or previous.last_final_at is None
                else segment.first_partial_at - previous.last_final_at
            )
            if shared_unit is not None:
                gap = None if shared_unit.estimated else shared_unit.gap_s
            previous_key = self._resolved_continuity(previous)
            native_compatible = not (previous.native_speakers or native_speakers) or (
                previous.native_speakers
                and native_speakers
                and previous.generation == caption.generation
                and previous.source_language == caption.source_language
                and previous.speaker_assignment is not None
                and previous.speaker_assignment.attribution.state in ("identified", "missing")
                and assignment.attribution.state in ("identified", "missing")
                and previous.speaker_assignment.attribution.speaker_scope_id
                == assignment.attribution.speaker_scope_id
                and (
                    previous_key is None
                    or assignment.attribution.key is None
                    or previous_key == assignment.attribution.key
                )
            )
            scribe_compatible = scribe_commit is None or (
                previous.scribe_family is not None
                and (
                    previous.lineage is None
                    or self.output.output_runtime.peer_caption_lineage_is_live(previous.lineage)
                )
                and self._translation_active()
                and sum(len(member.source) for member in previous.scribe_family.captions)
                + len(scribe_commit.transcript.text)
                + len(separator)
                <= self.max_source_chars
            )
            action = (
                join_action(
                    previous.source,
                    source,
                    language=previous_language,
                    gap_s=gap,
                    expected_lines=estimate_peer_translation_lines(
                        merged,
                        previous_language,
                        self.requests.target_language_for("peer", config.value),
                        text_scale=self.output.peer_caption_text_scale,
                    ),
                    provider_id=provider_id,
                    sealed=previous.sealed,
                    decay=previous.decay,
                )
                if native_compatible and scribe_compatible and len(merged) <= self.max_source_chars
                else "independent"
            )
            continuity_key = previous_key or assignment.attribution.key
            if action == "merge":
                previous.superseded = tuple(
                    dict.fromkeys((*previous.superseded, caption.utterance_id, *caption.superseded))
                )
                previous.absorbed_admissions[caption.utterance_id] = caption.admitted
                if scribe_commit is not None:
                    previous.final_admissions.add(request_admission)
                if scribe_commit is not None and previous.scribe_family is not None:
                    scribe_family = previous.scribe_family
                    previous.scribe_parts += (
                        *((_ScribePart(None, 0, 1),) if separator else ()),
                        *caption.scribe_parts,
                    )
                previous.reading_context = merge_reading_contexts(
                    (
                        (previous.source, previous.reading_context),
                        (
                            separator,
                            replace(
                                caption.reading_context, language_runs=(), detected_language=""
                            ),
                        ),
                        (source, caption.reading_context),
                    )
                )
                caption = previous
                source = merged
                kind = "repair"
                if native_speakers:
                    prior = previous.speaker_assignment
                    if prior is None:
                        raise RuntimeError("Native Peer repair requires source attribution")
                    representative = prior if prior.attribution.key is not None else assignment
                    caption.speaker_assignment = replace(
                        representative,
                        scope_order=prior.scope_order,
                        source_text_range=None,
                        source_text_revision=hashlib.sha256(merged.encode("utf-8")).hexdigest()[
                            :16
                        ],
                    )
                    caption.source_runs = (
                        *previous.source_runs,
                        *(
                            (
                                FinalSpeakerRun(
                                    separator,
                                    None,
                                    assignment.attribution.speaker_scope_id,
                                    source=assignment.attribution.source,
                                    attribution_state="missing",
                                ),
                            )
                            if separator
                            else ()
                        ),
                        *transcript.final_speaker_runs,
                    )
                    caption.speaker_assignment = replace(
                        caption.speaker_assignment,
                        attribution=native_peer_attribution(merged, caption.source_runs),
                    )
                    caption.continuity_key = continuity_key
                elif previous.speaker_assignment is not None:
                    prior = previous.speaker_assignment
                    incoming = assignment.attribution
                    attribution = (
                        prior.attribution
                        if (
                            prior.attribution.key is not None
                            and prior.attribution.key == incoming.key
                        )
                        or (
                            prior.attribution.state == "non_diarized"
                            and incoming.state == "non_diarized"
                        )
                        else SpeakerAttribution("mixed")
                    )
                    previous.speaker_assignment = replace(
                        prior,
                        attribution=attribution,
                        source_text_range=None,
                        source_text_revision=None,
                    )
                if not native_speakers:
                    self._tail = caption.admitted
            elif action == "continuation":
                context = self._continuation_context(caption, previous, config)
                if context is not None:
                    kind = "continuation"
                    caption.context = context
                    if scribe_commit is not None:
                        caption.scribe_continues = previous.utterance_id
                        caption.scribe_continuity = previous_key
                    else:
                        caption.continuity_key = continuity_key
        caption.source = source
        caption.last_final_at = self.clock.now()
        if scribe_family is not None and caption not in scribe_family.captions:
            scribe_family.captions += (caption,)
        caption.sealed = sealed
        caption.revision += 1
        if caption.scribe_family is not None:
            caption.required_lineage_members = ()
            self._cancel_scribe_translation(caption)
        self._last = caption
        if shared_unit is not None:
            caption.decay = shared_unit.seal == "decay" and not shared_unit.estimated
        self.runtime.invalidate_context_translation(caption.utterance_id)
        prepared = self._prepare(caption, source, kind, config)
        self.runtime.translation_history[:] = [
            entry
            for entry in self.runtime.translation_history
            if entry.utterance_id != caption.utterance_id
        ]
        self.runtime.translation_history.append(self._history_entry(caption, config, prepared))
        self._trim_history(config)
        revision = caption.revision
        superseded = caption.superseded
        request_assignment = caption.speaker_assignment
        request_language = caption.source_language
        admission_epoch = self._epoch
        promoted = None
        if shared_unit is not None and segment is not None:
            promoted = await self._confirm_shared(segment, source, kind, revision, config, prepared)
            if admission_epoch != self._epoch:
                return caption
        waiting = shared_unit is not None and promoted is None
        if waiting:
            self._shared_waiting += 1
            if self._shared_waiting >= self.max_shared_waiting:
                self.shared_saturated = True
        try:
            await self.output.supersede_peer_caption_previews((caption.utterance_id, *superseded))
            if admission_epoch != self._epoch:
                return caption
            request_predecessor = caption.predecessor
            if promoted is None:
                await self._slots.acquire()
        finally:
            if waiting:
                self._shared_waiting -= 1
                if not self._shared_waiting:
                    self.shared_saturated = False
        if admission_epoch != self._epoch:
            if promoted is None:
                self._slots.release()
            return caption
        if caption.scribe_family is not None:
            caption.final_admissions.add(request_admission)
            self._start(
                self._execute(
                    caption,
                    source,
                    kind,
                    revision,
                    config,
                    prepared,
                    superseded=superseded,
                    assignment=request_assignment,
                    detected_language=request_language,
                    admitted=request_admission,
                    predecessor=caption.predecessor,
                ),
                f"peer:{kind}:{caption.utterance_id}:{revision}",
            )
            return caption
        request = self._execute(
            caption,
            source,
            kind,
            revision,
            config,
            prepared,
            superseded=superseded,
            assignment=request_assignment,
            detected_language=request_language,
            admitted=request_admission,
            predecessor=request_predecessor,
            promoted=promoted,
            peer_preview_lifetime=(
                caption.preview_lifetime
                if caption.provider_id == provider_id and caption.scope == scope
                else None
            ),
        )
        if shared_unit is not None:
            await request
            await self.output.output_runtime.wait_for_peer_caption_output(
                caption.generation, caption.source_order, caption.utterance_id
            )
        else:
            self._start(request, f"peer:{kind}:{caption.utterance_id}:{revision}")
        return caption

    async def speaker_evidence(
        self,
        revisions: tuple[STTFinalSpeakerRevision, ...],
        *,
        is_current: Callable[[], bool] | None,
        speaker_merge: STTNativeSpeakerMerge | None,
    ) -> None:
        if is_current is not None and not is_current():
            return
        if speaker_merge is not None and any(
            revision.native_segment.provider_session_id == speaker_merge.provider_session_id
            for revision in revisions
        ):
            self.speaker_identities.merge_speaker_ids(
                _SCRIBE_SOURCE,
                speaker_merge.provider_session_id,
                speaker_merge.from_speaker_id,
                speaker_merge.to_speaker_id,
            )
        changed: set[UUID] = set()
        for revision in revisions:
            uid = revision.identity.segment.segment_id
            commit = self._scribe_commits.get(uid)
            if (
                commit is None
                or commit.native_segment != revision.native_segment
                or commit.provider_epoch != revision.identity.provider_epoch_id
                or not self.output.output_runtime.peer_publication_is_authorized(
                    commit.transcript.publication_generation, commit.transcript.source_order
                )
                or commit.transcript.final_speaker_runs == revision.final_speaker_runs
            ):
                continue
            commit.transcript = replace(
                commit.transcript, final_speaker_runs=revision.final_speaker_runs
            )
            changed.add(uid)
        if not changed:
            return
        for family in tuple(self._scribe_families.values()):
            if is_current is not None and not is_current():
                break
            if any(
                part.commit is not None and part.commit.transcript.utterance_id in changed
                for caption in family.captions
                for part in caption.scribe_parts
            ):
                if (
                    family.lineage is not None
                    and not self.output.output_runtime.peer_caption_lineage_is_live(family.lineage)
                ):
                    continue
                await self._revise_scribe_family(family, is_current)

    async def _revise_scribe_family(
        self, family: _ScribeFamily, is_current: Callable[[], bool] | None
    ) -> None:
        old = family.captions
        root = old[0]
        ranges: list[tuple[int, int]] = []
        offset = 0
        for caption in old:
            end = offset + len(caption.source)
            ranges.append((offset, end))
            offset = end
        parts = tuple(part for caption in old for part in caption.scribe_parts)
        first_commit = next(part.commit for part in parts if part.commit is not None)
        scope = first_commit.native_segment.provider_session_id
        text = "".join(caption.source for caption in old)
        aggregate = Transcript(
            root.utterance_id,
            text,
            True,
            channel="peer",
            final_language_runs=tuple(
                FinalLanguageRun(caption.source, caption.source_language or "") for caption in old
            ),
            final_speaker_runs=tuple(run for part in parts for run in part.runs(scope)),
            publication_generation=root.generation,
            source_order=root.source_order,
            reading_context=merge_reading_contexts(
                tuple((c.source, c.reading_context) for c in old)
            ),
        )
        live = tuple(self._scribe_member_is_live(caption) for caption in old)
        groups = self._revised_source_groups(aggregate, old, ranges, live)
        exact = {
            (start, end, caption.source_language or ""): caption
            for (start, end), caption in zip(ranges, old, strict=True)
        }
        reused = {
            caption
            for group in groups
            if (
                caption := exact.get(
                    (group.source_text_start, group.source_text_end, group.language)
                )
            )
            is not None
        }
        layout: list[tuple[_Caption, Transcript, tuple[_Caption, ...], bool]] = []
        for group in groups:
            start, end = group.source_text_start, group.source_text_end
            overlaps = tuple(
                caption
                for (left, right), caption in zip(ranges, old, strict=True)
                if left < end and right > start
            )
            caption = exact.get((start, end, group.language))
            content_changed = caption is None
            if caption is None:
                caption = next((item for item in overlaps if item not in reused), None)
                if caption is None:
                    parent = overlaps[0]
                    caption = _Caption(
                        uuid4(),
                        parent.generation,
                        parent.source_order,
                        parent.provider_id,
                        parent.scope,
                        last_final_at=parent.last_final_at,
                        sealed=parent.sealed,
                        native_speakers=True,
                        scribe_family=family,
                        lineage=family.lineage,
                    )
                reused.add(caption)
            fragment = _final_transcript_fragment(
                aggregate, group, caption.utterance_id, preserve_speaker_runs=True
            )
            if fragment.source_order != caption.source_order:
                fragment = replace(fragment, source_order=caption.source_order)
            layout.append((caption, fragment, overlaps, content_changed))
        removed = tuple(caption for caption in old if caption not in reused)
        for caption in removed:
            self.runtime.invalidate_context_translation(caption.utterance_id)
            caption.revision += 1
            for replacement, _fragment, overlaps, _changed in layout:
                if caption in overlaps:
                    replacement.final_admissions.update(caption.final_admissions)
                    replacement.final_admissions.add(caption.admitted)
                    replacement.absorbed_admissions.update(caption.absorbed_admissions)
                    break
            caption.final_admissions.clear()
            caption.absorbed_admissions.clear()
        next_captions = tuple(caption for caption, _text, _old, _changed in layout)
        family.captions = next_captions
        tail_was_in_family = any(
            self._tail is member.admitted or self._tail in member.final_admissions for member in old
        )
        repairs: list[tuple[_Caption, PreparedTranslationRequest | None, asyncio.Event]] = []
        patches: list[_Caption] = []
        original_contexts = {caption: caption.context or () for caption in old}
        old_ids = {caption.utterance_id for caption in old}
        previous_entries = {
            entry.utterance_id: entry
            for entry in self.runtime.translation_history
            if entry.utterance_id in old_ids
        }
        revised_entries: list[ContextEntry] = []
        changed_history_ids: set[UUID] = set()
        context_limit = family.config.value.integrated_context_max_entries
        predecessor = root.predecessor
        previous: _Caption | None = None
        for index, (caption, fragment, overlaps, content_changed) in enumerate(layout):
            history_entry = previous_entries.get(caption.utterance_id)
            if not content_changed and caption.source_runs == fragment.final_speaker_runs:
                previous = caption
                predecessor = caption.admitted
                revised_entries.append(history_entry or self._history_entry(caption, family.config))
                continue
            assignment = self.speaker_identities.observe(
                fragment, child_sequence=index, native_speakers=True, late=True
            )
            self.speaker_identities.retire(fragment.utterance_id)
            changed_assignment = caption.speaker_assignment is None or (
                caption.speaker_assignment.attribution,
                caption.speaker_assignment.palette_index,
                caption.speaker_assignment.palette_overflow,
            ) != (assignment.attribution, assignment.palette_index, assignment.palette_overflow)
            caption.speaker_assignment = assignment
            caption.source_runs = fragment.final_speaker_runs
            caption.continuity_key = assignment.attribution.key
            if content_changed:
                self.runtime.invalidate_context_translation(caption.utterance_id)
                caption.scribe_continues = overlaps[0].scribe_continues
                caption.revision += 1
                caption.source = fragment.text
                caption.reading_context = fragment.reading_context
                caption.source_language = fragment.final_language_runs[0].language or None
                start, end = fragment.source_text_range or (0, len(fragment.text))
                caption.scribe_parts = self._slice_scribe_parts(parts, start, end)
                caption.required_lineage_members = tuple(
                    dict.fromkeys(
                        uid
                        for item in overlaps
                        for uid in (
                            (item.utterance_id,)
                            if family.lineage is not None
                            and item.utterance_id in family.lineage.admitted_members
                            else (item.utterance_id, *item.required_lineage_members)
                        )
                        if uid != caption.utterance_id
                    )
                )
                original_context = original_contexts.get(caption, original_contexts[overlaps[0]])
                original_members = {
                    entry.utterance_id: entry
                    for entry in original_context
                    if entry.channel == "peer" and entry.utterance_id in old_ids
                }
                context = [
                    entry
                    for entry in original_context
                    if entry.channel != "peer" or entry.utterance_id not in old_ids
                ]
                for prior in revised_entries:
                    frozen = original_members.get(prior.utterance_id)
                    if (
                        frozen is not None
                        and frozen.generation == prior.generation
                        and frozen.revision == prior.revision
                    ):
                        context.append(frozen)
                    elif prior.utterance_id in changed_history_ids:
                        context.append(prior)
                context.sort(key=lambda entry: entry.timestamp)
                caption.context = tuple(context[-context_limit:] if context_limit > 0 else context)
                caption.predecessor = predecessor
                caption.history_after = previous.utterance_id if previous is not None else None
                covered = tuple(item for item in overlaps if item in removed)
                affected = tuple(
                    uid for item in covered for uid in (item.utterance_id, *item.history_removals)
                )
                caption.history_removals = tuple(
                    dict.fromkeys((*caption.history_removals, *affected))
                )
                caption.superseded = tuple(
                    dict.fromkeys(
                        (
                            *caption.superseded,
                            *affected,
                            *(uid for item in covered for uid in item.superseded),
                        )
                    )
                )
                prepared = self._prepare(caption, caption.source, "repair", family.config)
                history_entry = self._history_entry(caption, family.config, prepared)
                changed_history_ids.add(caption.utterance_id)
                admission = asyncio.Event()
                caption.final_admissions.add(admission)
                repairs.append((caption, prepared, admission))
            elif (
                changed_assignment
                and caption.accepted_revision
                and caption.lineage is not None
                and self._scribe_member_is_live(caption)
            ):
                patches.append(caption)
            previous = caption
            predecessor = admission if content_changed else caption.admitted
            revised_entries.append(history_entry or self._history_entry(caption, family.config))
        if self._last in old:
            self._last = next_captions[-1]
            if tail_was_in_family:
                self._tail = predecessor or self._last.admitted
        if repairs:
            self._revise_scribe_context(old_ids, revised_entries, family.config)
            boundaries = {
                prior.utterance_id: caption.utterance_id
                for caption, _fragment, overlaps, _changed in layout
                for prior in overlaps
            }
            for retained in self._scribe_families.values():
                for member in retained.captions:
                    if member.scribe_continues in boundaries:
                        member.scribe_continues = boundaries[member.scribe_continues]
        for caption in removed:
            self._cancel_scribe_translation(caption)
        for caption, prepared, admission in repairs:
            self._cancel_scribe_translation(caption)
            self._start(
                self._execute_scribe_request(
                    caption,
                    family.config,
                    prepared,
                    kind="repair",
                    revision=caption.revision,
                    admitted=admission,
                ),
                f"peer:repair:{caption.utterance_id}:{caption.revision}",
            )
        for caption in patches:
            await self._publish_scribe_attribution(caption, family.config, is_current)

    def _resolved_continuity(self, caption: _Caption) -> SpeakerKey | None:
        key = caption.continuity_key
        preceding = caption.scribe_continues
        if key is not None or preceding is None:
            return key
        retained = {
            member.utterance_id: member
            for family in self._scribe_families.values()
            for member in family.captions
        }
        for _ in range(_SCRIBE_RETENTION):
            if preceding not in retained:
                return caption.scribe_continuity
            previous = retained[preceding]
            if previous.continuity_key is not None:
                return previous.continuity_key
            preceding = previous.scribe_continues
        return caption.scribe_continuity

    def _scribe_member_is_live(self, caption: _Caption) -> bool:
        return (
            caption.lineage is None
            or self.output.output_runtime.peer_caption_lineage_members_are_live(
                caption.lineage,
                (
                    (caption.utterance_id,)
                    if caption.utterance_id in caption.lineage.admitted_members
                    else (caption.utterance_id, *caption.required_lineage_members)
                ),
            )
        )

    @staticmethod
    def _revised_source_groups(
        aggregate: Transcript,
        old: tuple[_Caption, ...],
        ranges: list[tuple[int, int]],
        live: tuple[bool, ...],
    ) -> tuple[_FinalTranscriptSegment, ...]:
        groups: list[_FinalTranscriptSegment] = []
        index = 0
        while index < len(old):
            start, end = ranges[index]
            if not live[index]:
                groups.append(
                    _FinalTranscriptSegment(
                        old[index].source,
                        old[index].source_language or "",
                        source_text_start=start,
                        source_text_end=end,
                    )
                )
                index += 1
                continue
            stop = index + 1
            while stop < len(old) and live[stop]:
                stop += 1
            end = ranges[stop - 1][1]
            if index == 0 and stop == len(old):
                unit = aggregate
            else:
                unit = replace(
                    aggregate,
                    text=aggregate.text[start:end],
                    final_language_runs=aggregate.final_language_runs[index:stop],
                    final_speaker_runs=_source_speaker_runs(aggregate, start, end),
                )
            segments = _native_peer_source_groups(unit)
            if segments:
                groups.extend(
                    replace(
                        segment,
                        source_text_start=segment.source_text_start + start,
                        source_text_end=segment.source_text_end + start,
                    )
                    for segment in segments
                )
            else:
                groups.append(
                    _FinalTranscriptSegment(
                        unit.text,
                        old[index].source_language or "",
                        source_text_start=start,
                        source_text_end=end,
                    )
                )
            index = stop
        return tuple(groups)

    @staticmethod
    def _slice_scribe_parts(
        parts: tuple[_ScribePart, ...], start: int, end: int
    ) -> tuple[_ScribePart, ...]:
        selected = []
        offset = 0
        for part in parts:
            stop = offset + part.size
            if offset < end and stop > start:
                selected.append(
                    _ScribePart(
                        part.commit,
                        part.start + max(0, start - offset),
                        part.start + min(part.size, end - offset),
                    )
                )
            if stop >= end:
                break
            offset = stop
        return tuple(selected)

    def _revise_scribe_context(
        self,
        old_ids: set[UUID],
        revised: list[ContextEntry],
        config: TranslationRuntimeConfigSnapshot,
    ) -> None:
        history = self.runtime.translation_history
        first = next(
            (index for index, entry in enumerate(history) if entry.utterance_id in old_ids),
            None,
        )
        if first is None:
            return
        history[first:] = [
            *revised,
            *(entry for entry in history[first:] if entry.utterance_id not in old_ids),
        ]
        self._trim_history(config)

    @staticmethod
    def _cancel_scribe_translation(caption: _Caption) -> None:
        task = caption.translating_task
        if task is not None and not task.cancelling():
            caption.translating_task = None
            task.cancel()

    @staticmethod
    def _settle_scribe_admission(caption: _Caption) -> None:
        caption.admitted.set()
        for admission in caption.final_admissions:
            admission.set()
        caption.final_admissions.clear()
        for admission in caption.absorbed_admissions.values():
            admission.set()
        caption.absorbed_admissions.clear()

    async def _execute_scribe_request(
        self,
        caption: _Caption,
        config: TranslationRuntimeConfigSnapshot,
        prepared: PreparedTranslationRequest | None,
        *,
        kind: PeerRequestKind,
        revision: int,
        admitted: asyncio.Event,
    ) -> None:
        epoch = self._epoch
        await self._slots.acquire()
        if (
            epoch != self._epoch
            or revision != caption.revision
            or (
                caption.lineage is not None
                and not self.output.output_runtime.peer_caption_lineage_members_are_live(
                    caption.lineage, (caption.utterance_id, *caption.required_lineage_members)
                )
            )
        ):
            self._slots.release()
            if revision == caption.revision:
                self._settle_scribe_admission(caption)
            return
        await self._execute(
            caption,
            caption.source,
            kind,
            revision,
            config,
            prepared,
            superseded=caption.superseded,
            detected_language=caption.source_language,
            admitted=admitted,
            predecessor=caption.predecessor,
        )

    async def _publish_scribe_attribution(
        self,
        caption: _Caption,
        config: TranslationRuntimeConfigSnapshot,
        is_current: Callable[[], bool] | None,
    ) -> None:
        lineage = caption.lineage
        if lineage is None:
            return
        assignment = caption.speaker_assignment
        epoch = self._epoch
        revision = caption.revision
        await self.output.project_peer_overlay(
            TranslationOutputSubmission(
                caption.utterance_id,
                caption.utterance_id,
                0,
                "peer",
                "Peer",
                "",
                caption.source_language,
                self.requests.target_language_for("peer", config.value),
                "source_only",
                config,
                publication_generation=caption.generation,
                source_order=caption.source_order,
                peer_caption_revision=caption.accepted_revision,
                speaker_assignment=assignment,
                peer_lineage_revision=PeerCaptionRevision(
                    lineage,
                    attribution_only=True,
                    is_current=lambda: (
                        epoch == self._epoch
                        and revision == caption.revision
                        and assignment == caption.speaker_assignment
                        and (is_current is None or is_current())
                    ),
                ),
            )
        )

    async def _execute(
        self,
        caption: _Caption,
        source: str,
        kind: PeerRequestKind,
        revision: int,
        config: TranslationRuntimeConfigSnapshot,
        prepared: PreparedTranslationRequest | None,
        segment: _Segment | None = None,
        superseded: tuple[UUID, ...] = (),
        assignment: SpeakerAssignment | None = None,
        detected_language: str | None = None,
        *,
        admitted: asyncio.Event,
        predecessor: asyncio.Event | None,
        peer_preview_lifetime: PeerPreviewLifetime | None = None,
        promoted: TranslationOutputSubmission | None = None,
    ) -> None:
        epoch = self._epoch
        scribe_plan = caption.scribe_family is not None
        required_members = caption.required_lineage_members
        reading_context = caption.reading_context

        def is_current() -> bool:
            return (
                epoch == self._epoch
                and (
                    caption.provider_id != "peer_sharing"
                    or self.output.output_runtime.peer_publication_is_authorized(
                        caption.generation, caption.source_order
                    )
                )
                and (not scribe_plan or caption.revision == revision)
                and (segment is None or self._preview_is_current(segment))
            )

        source_language = prepared.source_language if prepared is not None else detected_language
        target_language = self.requests.target_language_for("peer", config.value)
        try:
            if not is_current():
                return
            if promoted is not None:
                submission = promoted
            else:
                submission = await self._translate(
                    caption,
                    source,
                    kind,
                    revision,
                    config,
                    prepared,
                    segment,
                    superseded,
                    source_language,
                    target_language,
                    scribe_plan,
                )
                if segment is not None and segment.shared_request is not None:
                    segment.shared_result = submission
            if not is_current():
                return
            if scribe_plan:
                assignment = caption.speaker_assignment
            submission = replace(
                submission,
                reading_context=reading_context,
                speaker_assignment=assignment,
                peer_history_after=caption.history_after if scribe_plan else None,
                peer_history_removals=caption.history_removals if scribe_plan else (),
                peer_lineage_revision=(
                    PeerCaptionRevision(caption.lineage, required_members, is_current=is_current)
                    if caption.lineage is not None
                    else None
                ),
                translation=(
                    None
                    if submission.translation is None
                    else replace(submission.translation, speaker_assignment=assignment)
                ),
            )
            if submission.failure_code == "stale_provider_completion":
                return
            if not is_current() or revision < caption.accepted_revision:
                return
            if kind == "preview" and (
                submission.translation is None or revision < caption.revision
            ):
                return
            if not self.output.output_runtime.register_peer_caption_identity(
                caption.utterance_id, caption.generation, caption.source_order
            ):
                return
            if (
                kind != "preview"
                and revision == caption.revision
                and submission.translation is not None
            ):
                self.runtime.remember_translation(
                    utterance_id=caption.utterance_id,
                    revision=revision,
                    generation=caption.generation,
                    target_language=target_language,
                    text=submission.translation.text,
                )
            caption.accepted_revision = revision
            if (
                self.shared_translated is not None
                and caption.provider_id == "peer_sharing"
                and submission.translation is not None
            ):
                self.shared_translated(
                    (caption.utterance_id, *superseded),
                    submission.translation.text,
                    kind != "preview",
                )
            await self.output.project_peer_overlay(
                submission,
                peer_preview_is_current=(
                    is_current
                    if segment is not None
                    and (
                        segment.local_preview
                        or segment.source_is_current is not None
                        or caption.provider_id == "gemini_transcribe"
                    )
                    else None
                ),
                peer_preview_lifetime=peer_preview_lifetime,
            )
            if predecessor is not None and not admitted.is_set():
                await predecessor.wait()
            if (
                not is_current()
                or revision < caption.accepted_revision
                or not self.output.output_runtime.peer_publication_is_authorized(
                    caption.generation, caption.source_order
                )
            ):
                return
            await self.output.project_peer_caption(submission, overlay_projected=True)
            caption.published_revision = max(caption.published_revision, revision)
        finally:
            if scribe_plan:
                if kind != "preview" and revision == caption.revision:
                    self._settle_scribe_admission(caption)
            elif (
                kind != "preview" and revision >= caption.accepted_revision
            ) or caption.published_revision:
                admitted.set()
                caption.admitted.set()
                for utterance_id in superseded:
                    absorbed = caption.absorbed_admissions.pop(utterance_id, None)
                    if absorbed is not None:
                        absorbed.set()
            if promoted is None:
                self._slots.release()

    async def _translate(
        self,
        caption: _Caption,
        source: str,
        kind: PeerRequestKind,
        revision: int,
        config: TranslationRuntimeConfigSnapshot,
        prepared: PreparedTranslationRequest | None,
        segment: _Segment | None,
        superseded: tuple[UUID, ...],
        source_language: str | None,
        target_language: str,
        scribe_plan: bool,
    ) -> TranslationOutputSubmission:
        self.request_counts[kind] += 1
        request = TranslationProcessRequest(
            parent_utterance_id=caption.utterance_id,
            utterance_id=caption.utterance_id,
            sequence=0,
            text=source,
            channel="peer",
            source="Peer",
            target_language=target_language,
            context_policy="integrated_preferred",
            config_snapshot=config,
            detected_language=source_language if source_language != "auto" else None,
            publication_generation=caption.generation,
            source_order=caption.source_order,
            turn_kind="peer",
            expected_provider_generation=(
                prepared.provider_generation
                if prepared is not None
                else self.requests.provider_generation
            ),
            draft=segment is not None and segment.local_preview,
            peer_request_kind=kind,
            peer_caption_revision=revision,
            peer_superseded_unit_ids=superseded,
        )
        try:
            async with asyncio.timeout(self.request_timeout_s):
                task = asyncio.current_task() if scribe_plan and kind != "preview" else None
                if task is not None:
                    caption.translating_task = task
                try:
                    result = await self.requests.process(request, prepared=prepared)
                finally:
                    if task is not None and caption.translating_task is task:
                        caption.translating_task = None
            submission = result.output
            if submission is None:
                raise RuntimeError("Peer translation completed without output")
        except TimeoutError:
            submission = TranslationOutputSubmission(
                caption.utterance_id,
                caption.utterance_id,
                0,
                "peer",
                "Peer",
                source,
                source_language,
                target_language,
                "failed",
                config,
                failure_code="translation_timeout",
                publication_generation=caption.generation,
                source_order=caption.source_order,
                peer_request_kind=kind,
                peer_caption_revision=revision,
                peer_superseded_unit_ids=superseded,
                context_texts=prepared.context_texts if prepared is not None else None,
            )
        return submission
