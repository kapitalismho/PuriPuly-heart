from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import TypeGuard

from puripuly_heart.core.stt.backend import (
    STTFinalSpeakerEvidence,
    STTProviderEpochEnded,
    STTProviderInputTerminal,
    STTProviderTurnEvent,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTRecognitionPreviewDeadline,
    STTRecognitionUnit,
    STTRecognitionUnitTerminal,
)


class STTProviderEventBufferClosed(RuntimeError):
    __slots__ = ()


class STTProviderEventBuffer:
    MAX_EVENTS = 512
    MAX_RECOGNITION_BYTES = 1024 * 1024

    def __init__(self, *, max_events: int = MAX_EVENTS) -> None:
        if max_events <= 0 or max_events > self.MAX_EVENTS:
            raise ValueError(f"max_events must be between 1 and {self.MAX_EVENTS}")
        self._max_events = max_events
        self._events: deque[tuple[STTProviderTurnEvent, int]] = deque()
        self._recognition_bytes = 0
        self._wake = asyncio.Event()
        self._space = asyncio.Event()
        self._closed = False
        self._retired_epochs: set[str] = set()
        self._retired_epoch_order: deque[str] = deque()

    @property
    def depth(self) -> int:
        return len(self._events)

    @property
    def max_events(self) -> int:
        return self._max_events

    async def wait_for_capacity(
        self, event: STTProviderTurnEvent, *, is_current: Callable[[], bool]
    ) -> bool:
        size = _recognition_bytes(event)
        while not self._closed and is_current():
            if size > self.MAX_RECOGNITION_BYTES:
                return True
            if (
                len(self._events) < self._max_events
                and size + self._recognition_bytes <= self.MAX_RECOGNITION_BYTES
            ):
                return True
            self._space.clear()
            await self._space.wait()
        return False

    def discard_updates(self, *, epoch_id: str | None = None) -> None:
        for _ in range(len(self._events)):
            entry = self._events.popleft()
            event, size = entry
            if isinstance(event, STTProviderTurnUpdate) and (
                epoch_id is None or _event_epoch_id(event) == epoch_id
            ):
                self._recognition_bytes -= size
            else:
                self._events.append(entry)
        self.wake_admission()

    def wake_admission(self) -> None:
        self._space.set()

    def fold_speaker_evidence(
        self, event: STTFinalSpeakerEvidence
    ) -> STTFinalSpeakerEvidence | None:
        revisions = {item.identity: item for item in event.revisions}
        for index, (queued, queued_size) in enumerate(self._events):
            if not isinstance(queued, STTProviderTurnTerminal):
                continue
            item = revisions.get(queued.identity)
            if item is None or queued.native_segment != item.native_segment:
                continue
            if queued.text != "".join(run.text for run in item.final_speaker_runs):
                continue
            amended = replace(queued, final_speaker_runs=item.final_speaker_runs)
            amended_size = _recognition_bytes(amended)
            total = self._recognition_bytes - queued_size + amended_size
            if total <= self.MAX_RECOGNITION_BYTES:
                self._events[index] = (amended, amended_size)
                self._recognition_bytes = total
                revisions.pop(queued.identity)
        if not revisions and event.speaker_merge is None:
            return None
        return replace(event, revisions=tuple(revisions.values()))

    def put(self, event: STTProviderTurnEvent, *, preserve_observations: bool = False) -> bool:
        if self._closed:
            raise STTProviderEventBufferClosed("provider event buffer is closed")
        epoch_id = _event_epoch_id(event)
        if epoch_id in self._retired_epochs:
            return False
        size = _recognition_bytes(event)
        non_retracting_empty = (
            isinstance(event, STTProviderTurnUpdate) and event.non_retracting_empty
        )
        if size + self._recognition_bytes > self.MAX_RECOGNITION_BYTES:
            if isinstance(event, STTFinalSpeakerEvidence) or non_retracting_empty:
                return False
            self._fail_epoch(epoch_id)
            return False
        if not preserve_observations and _is_provisional_snapshot(event):
            self._remove_matching_provisional_snapshots(event)
        if (
            not preserve_observations
            and not non_retracting_empty
            and len(self._events) >= self._max_events
        ):
            self._discard_provisional_snapshots_until_room()
        if len(self._events) >= self._max_events:
            if isinstance(event, STTFinalSpeakerEvidence) or (
                isinstance(event, STTProviderTurnUpdate) and event.stability == "provisional"
            ):
                return False
            if isinstance(event, (STTProviderTurnUpdate, STTProviderTurnTerminal)):
                self._fail_scoped_turn(event)
                return False
            if isinstance(
                event,
                STTProviderInputTerminal
                | STTRecognitionPreviewDeadline
                | STTRecognitionUnit
                | STTRecognitionUnitTerminal,
            ):
                self._fail_epoch(epoch_id)
                return False
            if isinstance(event, STTProviderEpochEnded):
                return self._append_retirement(event, event.provider_epoch_id)
        self._events.append((event, size))
        self._recognition_bytes += size
        self._wake.set()
        return True

    def close(self) -> None:
        self._closed = True
        self._wake.set()
        self.wake_admission()

    async def get(self) -> STTProviderTurnEvent:
        while True:
            if self._events:
                event, size = self._events.popleft()
                self._recognition_bytes -= size
                self.wake_admission()
                if not self._events:
                    self._wake.clear()
                return event
            if self._closed:
                raise STTProviderEventBufferClosed("provider event buffer is closed")
            self._wake.clear()
            if self._events:
                self._wake.set()
                continue
            await self._wake.wait()

    async def events(self) -> AsyncIterator[STTProviderTurnEvent]:
        while True:
            try:
                yield await self.get()
            except STTProviderEventBufferClosed:
                return

    def _remove_matching_provisional_snapshots(self, incoming: STTProviderTurnUpdate) -> None:
        for _ in range(len(self._events)):
            entry = self._events.popleft()
            event, size = entry
            if (
                _is_provisional_snapshot(event)
                and event.identity == incoming.identity
                and (not incoming.non_retracting_empty or event.non_retracting_empty)
            ):
                self._recognition_bytes -= size
            else:
                self._events.append(entry)

    def _discard_provisional_snapshots_until_room(self) -> None:
        discard = None
        for index, (event, _) in enumerate(self._events):
            if not _is_provisional_snapshot(event):
                continue
            if event.non_retracting_empty:
                discard = index
                break
            if discard is None:
                discard = index
        if discard is not None:
            self._recognition_bytes -= self._events[discard][1]
            del self._events[discard]

    def _fail_scoped_turn(
        self,
        event: STTProviderTurnUpdate | STTProviderTurnTerminal,
    ) -> None:
        identity = event.identity
        self._append_retirement(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="failed",
                text_authority="none",
                failure_reason="provider_event_buffer_overflow",
                epoch_disposition="retire",
                is_current=event.is_current,
            ),
            identity.provider_epoch_id,
        )

    def _fail_epoch(self, epoch_id: str) -> None:
        self._append_retirement(
            STTProviderEpochEnded(epoch_id, orderly=False, reason="provider_event_buffer_overflow"),
            epoch_id,
        )

    def _append_retirement(self, event: STTProviderTurnEvent, epoch_id: str) -> bool:
        retained = deque()
        removed_bytes = 0
        for entry in self._events:
            queued, size = entry
            if _event_epoch_id(queued) == epoch_id and isinstance(
                queued, STTProviderTurnUpdate | STTFinalSpeakerEvidence
            ):
                removed_bytes += size
            else:
                retained.append(entry)
        if len(retained) >= self._max_events + 1:
            return False
        self._events = retained
        size = _recognition_bytes(event)
        self._events.append((event, size))
        self._retire_epoch(epoch_id)
        self._recognition_bytes += size - removed_bytes
        self._wake.set()
        self.wake_admission()
        return True

    def _retire_epoch(self, epoch_id: str) -> None:
        if epoch_id in self._retired_epochs:
            return
        self._retired_epochs.add(epoch_id)
        self._retired_epoch_order.append(epoch_id)
        while len(self._retired_epoch_order) > 4096:
            self._retired_epochs.discard(self._retired_epoch_order.popleft())


def _is_provisional_snapshot(event: STTProviderTurnEvent) -> TypeGuard[STTProviderTurnUpdate]:
    return (
        isinstance(event, STTProviderTurnUpdate)
        and event.stability == "provisional"
        and event.assembly == "replace"
    )


def _event_epoch_id(event: STTProviderTurnEvent) -> str:
    if isinstance(event, STTProviderEpochEnded | STTFinalSpeakerEvidence):
        return event.provider_epoch_id
    if isinstance(event, STTRecognitionPreviewDeadline):
        return event.stream.provider_epoch_id
    if isinstance(event, STTRecognitionUnitTerminal):
        return event.unit.identity.stream.provider_epoch_id
    if isinstance(event, STTRecognitionUnit):
        return event.identity.stream.provider_epoch_id
    return event.identity.provider_epoch_id


def _recognition_bytes(event: STTProviderTurnEvent) -> int:
    if isinstance(event, STTRecognitionUnitTerminal):
        return event.unit.retained_bytes
    if isinstance(event, STTRecognitionUnit):
        return event.retained_bytes
    if isinstance(event, STTFinalSpeakerEvidence):
        return sum(
            128 + len(run.text.encode("utf-8")) + len((run.speaker_id or "").encode("utf-8"))
            for revision in event.revisions
            for run in revision.final_speaker_runs
        )
    if isinstance(event, (STTProviderTurnUpdate, STTProviderTurnTerminal)):
        size = len(event.text.encode("utf-8"))
        size += sum(
            len(run.text.encode("utf-8")) + len(run.language.encode("utf-8"))
            for run in event.final_language_runs
        )
        size += sum(
            len(run.text.encode("utf-8"))
            + sum(
                len(value.encode("utf-8"))
                for value in (run.speaker_id, run.session_scope, run.source, run.attribution_state)
                if value is not None
            )
            for run in event.final_speaker_runs
        )
        provenance = (
            (event.provenance,) if isinstance(event, STTProviderTurnUpdate) else event.provenance
        )
        size += sum(
            sum(
                len(value.encode("utf-8"))
                for value in (
                    item.native_event_id,
                    item.native_request_id,
                    item.native_item_id,
                    item.native_task_id,
                    item.barrier,
                )
                if value is not None
            )
            + (item.transcription.retained_bytes if item.transcription is not None else 0)
            for item in provenance
        )
        contributions = (
            (event.contribution,)
            if isinstance(event, STTProviderTurnUpdate)
            else event.included_contributions
        )
        size += sum(
            len(item.contribution_id.encode("utf-8")) + 16
            for item in contributions
            if item is not None
        )
        return size + sum(
            128 + (origin.native.retained_bytes if origin.native is not None else 0)
            for origin in event.recognition_origins
        )
    return 0


__all__ = [
    "STTProviderEventBuffer",
    "STTProviderEventBufferClosed",
]
