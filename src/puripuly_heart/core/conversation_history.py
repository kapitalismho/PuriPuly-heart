from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import NamedTuple

from puripuly_heart.core.observability import ConversationRecord as ConversationObservation
from puripuly_heart.core.readings import (
    ReadingAnnotation,
    ReadingService,
    ReadingSignature,
    ReadingSubscription,
)
from puripuly_heart.domain.events import SelfTurnPresentation
from puripuly_heart.domain.readings import ReadingContext

MAX_CONVERSATION_RECORDS = 1000
CLEANUP_BATCH = 500
_HISTORY_READING_CONCURRENCY = 4


class _ReadingKey(NamedTuple):
    parent: str
    utterance: str
    channel: str
    target_index: int | None
    revision: int
    peer_revision: int
    translated: bool
    text: str
    context: ReadingContext


def _format_conversation_timestamp(origin_wall_clock_ms: int | None) -> str:
    timestamp_s = origin_wall_clock_ms / 1000.0 if origin_wall_clock_ms is not None else time.time()
    return datetime.fromtimestamp(timestamp_s).strftime("%H:%M:%S")


@dataclass(frozen=True, slots=True)
class ConversationRecord:
    timestamp_label: str
    source: str
    channel: str
    source_text: str | None
    translated_text: str | None
    utterance_id: str
    source_language: str | None = None
    target_language: str | None = None
    target_index: int | None = None
    disposition: str = "translated"
    turn_kind: str | None = None
    turn_generation: int | None = None
    presentation_revision: int = 0
    source_revision: int = 0
    translation_source_revision: int | None = None
    turn_status: str | None = None
    accepted: bool = True
    parent_utterance_id: str | None = None
    peer_caption_revision: int = 0
    peer_history_after: str | None = None
    peer_history_removals: tuple[str, ...] = ()
    reading_context: ReadingContext = ReadingContext()
    reading_target_language: str | None = None
    readings_allowed: bool = True
    source_readings: ReadingAnnotation | None = None
    translation_readings: ReadingAnnotation | None = None
    source_reading_eligible: bool = False
    translation_reading_eligible: bool = False
    _source_signature: ReadingSignature | None = field(default=None, repr=False, compare=False)
    _translation_signature: ReadingSignature | None = field(default=None, repr=False, compare=False)

    def reading_key(self, translated: bool) -> _ReadingKey | None:
        text = self.translated_text if translated else self.source_text
        if not self.readings_allowed or not text:
            return None
        if (
            translated
            and self.translation_source_revision is not None
            and self.translation_source_revision != self.source_revision
        ):
            return None
        context = (
            ReadingContext(
                target_language=self.reading_target_language or self.target_language or ""
            )
            if translated
            else self.reading_context
        )
        return _ReadingKey(
            self.parent_utterance_id or self.utterance_id,
            self.utterance_id,
            self.channel,
            self.target_index,
            self.presentation_revision,
            self.peer_caption_revision,
            translated,
            text,
            context,
        )


class ConversationHistoryModel:
    def __init__(
        self,
        *,
        max_entries: int = MAX_CONVERSATION_RECORDS,
        cleanup_batch: int = CLEANUP_BATCH,
    ) -> None:
        self._max_entries = max_entries
        self._cleanup_batch = cleanup_batch
        self._records: list[ConversationRecord] = []
        self._peer_revisions: OrderedDict[str, tuple[int, bool, bool]] = OrderedDict()

    @property
    def records(self) -> tuple[ConversationRecord, ...]:
        return tuple(self._records)

    def append(self, record: ConversationRecord) -> bool:
        if record.channel == "peer" and record.peer_caption_revision > 0:
            return self._append_peer_caption(record)
        parent_id = record.parent_utterance_id or record.utterance_id
        matches = [
            index
            for index, previous in enumerate(self._records)
            if previous.channel == record.channel
            and (previous.parent_utterance_id or previous.utterance_id) == parent_id
            and previous.turn_generation is not None
            and (
                (record.target_index is None and record.target_language is None)
                or (
                    record.target_index is not None and previous.target_index == record.target_index
                )
                or (
                    record.target_index is None
                    and previous.target_language == record.target_language
                )
            )
        ]
        if matches:
            changed = False
            for index in matches:
                previous = self._records[index]
                source_text = record.source_text or previous.source_text
                translated_text = record.translated_text or previous.translated_text
                if (
                    previous.accepted
                    and source_text == previous.source_text
                    and translated_text == previous.translated_text
                ):
                    continue
                changed = True
                self._records[index] = replace(
                    previous,
                    accepted=True,
                    source_text=source_text,
                    translated_text=translated_text,
                    reading_context=(
                        record.reading_context if record.source_text else previous.reading_context
                    ),
                    reading_target_language=(
                        record.reading_target_language
                        if record.translated_text
                        else previous.reading_target_language
                    ),
                    source_readings=(
                        previous.source_readings if source_text == previous.source_text else None
                    ),
                    translation_readings=(
                        previous.translation_readings
                        if translated_text == previous.translated_text
                        else None
                    ),
                )
            return changed
        self._records.append(record)
        if len(self._records) > self._max_entries + self._cleanup_batch:
            del self._records[: self._cleanup_batch]
        return True

    def _append_peer_caption(self, record: ConversationRecord) -> bool:
        unit_id = record.parent_utterance_id or record.utterance_id
        revision = record.peer_caption_revision
        previous_revision = self._peer_revisions.get(unit_id)
        has_source = record.source_text is not None
        has_translation = record.translated_text is not None
        if previous_revision is not None:
            if revision < previous_revision[0]:
                return False
            if revision == previous_revision[0]:
                has_source = has_source and not previous_revision[1]
                has_translation = has_translation and not previous_revision[2]
                if not has_source and not has_translation:
                    return False
        same_revision = previous_revision is not None and revision == previous_revision[0]
        self._peer_revisions[unit_id] = (
            revision,
            has_source or (same_revision and previous_revision[1]),
            has_translation or (same_revision and previous_revision[2]),
        )
        self._peer_revisions.move_to_end(unit_id)
        while len(self._peer_revisions) > 2 * (self._max_entries + self._cleanup_batch):
            self._peer_revisions.popitem(last=False)
        if record.peer_history_removals:
            retired = set(record.peer_history_removals) - {unit_id}
            self._records[:] = [
                previous
                for previous in self._records
                if previous.channel != "peer" or previous.utterance_id not in retired
            ]
        for index, previous in enumerate(self._records):
            if previous.channel != "peer" or previous.utterance_id != unit_id:
                continue
            self._records[index] = replace(
                record,
                utterance_id=unit_id,
                timestamp_label=previous.timestamp_label,
                source=previous.source,
                source_text=(
                    record.source_text
                    if has_source
                    else previous.source_text if same_revision else None
                ),
                translated_text=(
                    record.translated_text
                    if has_translation
                    else previous.translated_text if same_revision else None
                ),
                source_language=record.source_language or previous.source_language,
                reading_context=(
                    record.reading_context
                    if has_source or not same_revision
                    else previous.reading_context
                ),
                reading_target_language=(
                    record.reading_target_language
                    if has_translation or not same_revision
                    else previous.reading_target_language
                ),
                source_readings=(
                    previous.source_readings if same_revision and not has_source else None
                ),
                translation_readings=(
                    previous.translation_readings if same_revision and not has_translation else None
                ),
                _source_signature=(
                    previous._source_signature if same_revision and not has_source else None
                ),
                _translation_signature=(
                    previous._translation_signature
                    if same_revision and not has_translation
                    else None
                ),
                target_language=record.target_language or previous.target_language,
                target_index=(
                    record.target_index
                    if record.target_index is not None
                    else previous.target_index
                ),
            )
            return True
        if record.utterance_id is not unit_id:
            record = replace(record, utterance_id=unit_id)
        if record.peer_history_after is None:
            self._records.append(record)
        else:
            index = next(
                (
                    index + 1
                    for index, previous in enumerate(self._records)
                    if previous.channel == "peer"
                    and previous.utterance_id == record.peer_history_after
                ),
                len(self._records),
            )
            self._records.insert(index, record)
        if len(self._records) > self._max_entries + self._cleanup_batch:
            del self._records[: self._cleanup_batch]
        return True

    def update_self_turn(self, snapshot: SelfTurnPresentation, *, source: str) -> bool:
        utterance_id = str(snapshot.utterance_id)
        indices = []
        existing = []
        for index, record in enumerate(self._records):
            if (
                record.channel == "self"
                and (record.parent_utterance_id or record.utterance_id) == utterance_id
            ):
                indices.append(index)
                existing.append(record)
        managed = next((record for record in existing if record.turn_generation is not None), None)
        if managed is not None and (
            snapshot.turn_generation != managed.turn_generation
            or snapshot.revision <= managed.presentation_revision
            or snapshot.source_revision < managed.source_revision
            or (managed.turn_status != "active" and snapshot.status != managed.turn_status)
        ):
            return False
        timestamp = (
            existing[0].timestamp_label if existing else _format_conversation_timestamp(None)
        )
        replacements = []
        for index, target in enumerate(snapshot.targets or (None,)):
            language = target.target_language if target is not None else None
            previous = next(
                (
                    record
                    for record in existing
                    if (target is not None and record.target_index == index)
                    or record.target_language == language
                    or (
                        target is not None
                        and target.status == "source_only"
                        and record.target_language is None
                        and record.target_index is None
                    )
                ),
                None,
            )
            translation = target.translation if target is not None else None
            replacements.append(
                ConversationRecord(
                    timestamp_label=timestamp,
                    source=source,
                    channel="self",
                    utterance_id=utterance_id,
                    source_text=snapshot.source_text,
                    translated_text=translation.text if translation is not None else None,
                    source_language=snapshot.source_language,
                    target_language=language,
                    target_index=index if target is not None else None,
                    disposition=target.status if target is not None else "source_only",
                    turn_kind="speech",
                    turn_generation=snapshot.turn_generation,
                    presentation_revision=snapshot.revision,
                    source_revision=snapshot.source_revision,
                    translation_source_revision=(
                        target.source_revision if translation is not None else None
                    ),
                    turn_status=snapshot.status,
                    accepted=previous.accepted if previous is not None else False,
                    parent_utterance_id=utterance_id,
                    reading_context=snapshot.reading_context,
                    reading_target_language=language,
                    readings_allowed=snapshot.source_closed
                    and snapshot.status not in ("expired", "cancelled"),
                )
            )
        insertion = indices[0] if indices else len(self._records)
        for index in reversed(indices):
            del self._records[index]
        self._records[insertion:insertion] = replacements
        if len(self._records) > self._max_entries + self._cleanup_batch:
            del self._records[: self._cleanup_batch]
        return True

    def prepare_readings(
        self, parent: str | None, service: ReadingService | None, *, rebound: bool
    ) -> tuple[dict[_ReadingKey, ReadingSignature], bool]:
        requests = {}
        changed = False
        for index, record in enumerate(self._records):
            if parent is not None and parent != (record.parent_utterance_id or record.utterance_id):
                continue
            updates = {}
            for translated in (False, True):
                key = record.reading_key(translated) if service is not None else None
                signature = service.signature(key.text, key.context) if key is not None else None
                eligible = signature is not None
                signature_field = "_translation_signature" if translated else "_source_signature"
                signature_changed = getattr(record, signature_field) != signature
                if signature_changed:
                    updates[signature_field] = signature
                flag = "translation_reading_eligible" if translated else "source_reading_eligible"
                field = "translation_readings" if translated else "source_readings"
                if getattr(record, flag) != eligible:
                    updates[flag] = eligible
                annotation = getattr(record, field)
                if annotation is not None and (rebound or signature_changed or not eligible):
                    updates[field] = None
                    annotation = None
                if signature is not None and annotation is None:
                    requests[key] = signature
            if updates:
                self._records[index] = replace(record, **updates)
                changed = True
        return requests, changed

    def apply_reading(self, key: _ReadingKey, annotation: ReadingAnnotation) -> bool:
        translated = key.translated
        changed = False
        for index, record in enumerate(self._records):
            if (
                record.parent_utterance_id or record.utterance_id
            ) == key.parent and record.reading_key(translated) == key:
                field = "translation_readings" if translated else "source_readings"
                if getattr(record, field) != annotation:
                    self._records[index] = replace(record, **{field: annotation})
                    changed = True
        return changed


@dataclass(slots=True)
class _PendingReading:
    signature: ReadingSignature
    subscription: ReadingSubscription | None = None


class ConversationHistory:
    def __init__(
        self,
        *,
        max_entries: int = MAX_CONVERSATION_RECORDS,
        cleanup_batch: int = CLEANUP_BATCH,
    ) -> None:
        self._model = ConversationHistoryModel(max_entries=max_entries, cleanup_batch=cleanup_batch)
        self._record_observers: list[Callable[[], None]] = []
        self._self_turn_observers: list[Callable[[SelfTurnPresentation, str], None]] = []
        self._reading_service: ReadingService | None = None
        self._reading_subscriptions: dict[_ReadingKey, _PendingReading] = {}
        self._reading_queue: dict[_ReadingKey, ReadingSignature] = {}
        self._reading_queue_capacity = 2 * (max_entries + cleanup_batch)
        self._reading_epoch = 0

    def bind_readings(self, service: ReadingService | None) -> None:
        if service is not self._reading_service:
            self._reading_service = service
            self._reading_epoch += 1
            self._schedule_readings(None, rebound=True)

    def refresh_readings(self) -> None:
        self._reading_epoch += 1
        self._schedule_readings(None)

    def _schedule_readings(
        self, parent: str | None, *, base_changed: bool = False, rebound: bool = False
    ) -> None:
        service = self._reading_service
        if service is None and parent is not None:
            if base_changed:
                self._notify_records_changed()
            return
        epoch = self._reading_epoch
        current, changed = self._model.prepare_readings(parent, service, rebound=rebound)
        if base_changed or changed:
            self._notify_records_changed()
        if epoch != self._reading_epoch:
            return
        for key, pending in tuple(self._reading_subscriptions.items()):
            if (parent is None or key.parent == parent) and (
                rebound or current.get(key) != pending.signature
            ):
                pending.subscription.cancel()
                del self._reading_subscriptions[key]
        for key in tuple(self._reading_queue):
            if (parent is None or key.parent == parent) and key not in current:
                del self._reading_queue[key]
        if service is None:
            return
        for key, signature in current.items():
            if key not in self._reading_subscriptions:
                self._reading_queue[key] = signature
        while len(self._reading_queue) > self._reading_queue_capacity:
            del self._reading_queue[next(iter(self._reading_queue))]
        self._dispatch_readings(service)

    def _dispatch_readings(self, service: ReadingService) -> None:
        while (
            self._reading_queue and len(self._reading_subscriptions) < _HISTORY_READING_CONCURRENCY
        ):
            key, signature = self._reading_queue.popitem()
            pending = _PendingReading(signature)

            def ready(result, *, key=key, pending=pending):
                if self._reading_subscriptions.get(key) is not pending:
                    return
                del self._reading_subscriptions[key]
                if service.signature(key.text, key.context) == pending.signature:
                    if self._model.apply_reading(key, result):
                        self._notify_records_changed()
                if service is self._reading_service:
                    self._dispatch_readings(service)

            pending.subscription = service.subscribe(key.text, key.context, ready)
            if pending.subscription is not None:
                self._reading_subscriptions[key] = pending

    @property
    def conversation_records(self) -> tuple[ConversationRecord, ...]:
        return self._model.records

    def observe_records(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._record_observers.append(callback)
        return lambda: self._record_observers.remove(callback)

    def _notify_records_changed(self) -> None:
        for callback in tuple(self._record_observers):
            callback()

    def observe_self_turns(
        self, callback: Callable[[SelfTurnPresentation, str], None]
    ) -> Callable[[], None]:
        self._self_turn_observers.append(callback)
        return lambda: self._self_turn_observers.remove(callback)

    def observe_conversation(self, record: ConversationObservation) -> None:
        metadata = record.metadata
        revision = metadata.get("peer_caption_revision")
        history_after = metadata.get("peer_history_after")
        history_removals = metadata.get("peer_history_removals")
        self.append_conversation_record(
            source=str(
                metadata.get("source") or ("Listen" if record.speaker_channel == "peer" else "Mic")
            ),
            channel=record.speaker_channel,
            utterance_id=record.utterance_id,
            parent_utterance_id=metadata.get("parent_utterance_id"),
            source_text=record.transcript_text,
            translated_text=record.translation_text,
            reading_context=record.reading_context,
            source_language=record.source_language,
            target_language=record.target_language,
            target_index=metadata.get("target_index"),
            disposition=str(metadata.get("disposition") or "accepted"),
            origin_wall_clock_ms=metadata.get("origin_wall_clock_ms"),
            turn_kind=metadata.get("turn_kind"),
            peer_caption_revision=revision if isinstance(revision, int) and revision > 0 else 0,
            peer_history_after=history_after if isinstance(history_after, str) else None,
            peer_history_removals=(
                tuple(history_removals.split(",")) if isinstance(history_removals, str) else ()
            ),
        )

    def append_conversation_record(
        self,
        *,
        source: str,
        channel: str,
        utterance_id: str,
        source_text: str | None,
        translated_text: str | None,
        source_language: str | None = None,
        target_language: str | None = None,
        target_index: int | None = None,
        disposition: str = "translated",
        origin_wall_clock_ms: int | None = None,
        turn_kind: str | None = None,
        parent_utterance_id: str | None = None,
        peer_caption_revision: int = 0,
        peer_history_after: str | None = None,
        peer_history_removals: tuple[str, ...] = (),
        reading_context: ReadingContext = ReadingContext(),
    ) -> None:
        cleaned_source = source_text.strip() if isinstance(source_text, str) else None
        cleaned_translation = translated_text.strip() if isinstance(translated_text, str) else None
        if not cleaned_source and not cleaned_translation:
            return
        if cleaned_source and source_text != cleaned_source:
            start = len(source_text) - len(source_text.lstrip())
            reading_context = reading_context.sliced(
                source_text, start, start + len(cleaned_source)
            )
        changed = self._model.append(
            ConversationRecord(
                timestamp_label=_format_conversation_timestamp(origin_wall_clock_ms),
                source=source.strip() or ("Listen" if channel == "peer" else "Mic"),
                channel=channel,
                utterance_id=utterance_id,
                source_text=cleaned_source or None,
                translated_text=cleaned_translation or None,
                source_language=source_language,
                target_language=target_language,
                target_index=target_index,
                disposition=disposition,
                reading_context=(
                    replace(reading_context, target_language="")
                    if reading_context.target_language
                    else reading_context
                ),
                reading_target_language=reading_context.target_language or None,
                readings_allowed=disposition not in ("expired", "cancelled", "stale"),
                turn_kind=turn_kind,
                parent_utterance_id=parent_utterance_id,
                peer_caption_revision=peer_caption_revision,
                peer_history_after=peer_history_after,
                peer_history_removals=peer_history_removals,
            )
        )
        self._schedule_readings(parent_utterance_id or utterance_id, base_changed=changed)

    def update_self_turn(self, snapshot: SelfTurnPresentation, *, source: str) -> None:
        if self._model.update_self_turn(snapshot, source=source):
            self._schedule_readings(str(snapshot.utterance_id), base_changed=True)
        for callback in tuple(self._self_turn_observers):
            callback(snapshot, source)
