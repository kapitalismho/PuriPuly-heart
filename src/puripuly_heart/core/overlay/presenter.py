from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol
from uuid import UUID

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import Clock, SystemClock
from puripuly_heart.core.readings import ReadingService

from .peer_caption_layout import peer_fragment_reading_budget
from .presenter_acceptance import PresenterAcceptanceLedger
from .presenter_projection import NativeRetryIntentProjection
from .presenter_readings import PresenterReadings
from .protocol import (
    SPEAKER_IDENTITY_STYLES,
    OverlayPresentationBlock,
    OverlayPresentationCalibration,
    OverlayPresentationSnapshot,
)
from .sink import (
    OverlayApplicationReceipt,
    OverlayEventUnion,
    OverlaySink,
    PeerActiveUpdate,
    PeerCaptionLineage,
    PeerPacingWaitObserver,
    PeerTranscriptFinal,
    SelfActiveClear,
    SelfActiveUpdate,
    SelfTranscriptFinal,
    TranslationFinal,
    TranslationStreamUpdate,
    UtteranceClosed,
)
from .state import (
    ActiveSelfOverlayMetadata,
    OverlayEntryRemovalRecord,
    OverlayPresentationEntry,
    OverlayPresentationState,
    OverlayReductionResult,
    PeerFragmentPlan,
    PeerFragmentRegistration,
)
from .state import (
    OverlayLogicalTurnEntry as _LogicalTurnEntry,
)

VISIBLE_WINDOW_TARGET_BLOCKS = 2

LATE_ARRIVAL_WINDOW_SECONDS = 5.0
VISIBLE_TTL_SECONDS = 8.0
SELF_TRANSLATION_MIN_VISIBLE_SECONDS = 4.0
SleepFn = Callable[[float], Awaitable[None]]
PEER_REPLACEMENT_INTERVAL_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class PeerFragmentState:
    logical_id: UUID
    id: str
    index: int
    revision: int
    registered_at: float | None
    registration_order: int | None
    visible_since: float | None
    last_meaningful_visible_at: float | None
    pending: bool
    departed: bool
    dormant: bool
    protected_until: float | None
    expires_at: float | None


@dataclass(frozen=True, slots=True)
class _PeerCaptionRegistration:
    generation: int
    is_current: Callable[[], bool] | None
    started_at: float | None


class OverlayPresentationTransport(Protocol):
    async def replace_snapshot(
        self,
        snapshot: OverlayPresentationSnapshot,
        *,
        block_expirations: Mapping[str, float | None] | None = None,
    ) -> object: ...

    async def broadcast_shutdown(self) -> None: ...


@dataclass(slots=True)
class OverlayPresenter(OverlaySink):
    calibration: OverlayCalibration
    bridge: OverlayPresentationTransport | None = None
    clock: Clock = field(default_factory=SystemClock)
    sleep: SleepFn = asyncio.sleep
    visible_window_target_blocks: int = VISIBLE_WINDOW_TARGET_BLOCKS
    show_translation: bool = True
    show_peer_original: bool = True
    translation_enabled: bool = True
    native_retry_enabled: bool = False
    task_factory: Any | None = None
    reading_service: ReadingService | None = None
    _readings: PresenterReadings = field(init=False, default_factory=PresenterReadings)
    _reading_task: asyncio.Task[None] | None = field(init=False, default=None)
    _reading_dirty: bool = field(init=False, default=False)

    _acceptance: PresenterAcceptanceLedger = field(
        init=False,
        default_factory=PresenterAcceptanceLedger,
    )
    _expiration_tasks: dict[tuple[str, UUID], asyncio.Task[None]] = field(
        init=False,
        default_factory=dict,
    )
    _revision: int = field(init=False, default=0)
    _appearance_seq: int = field(init=False, default=0)
    _retry_projection: NativeRetryIntentProjection = field(
        init=False,
        default_factory=NativeRetryIntentProjection,
    )
    _presentation_state: OverlayPresentationState = field(init=False)
    _ownership_transition_lock: asyncio.Lock = field(
        init=False,
        default_factory=asyncio.Lock,
    )
    _closing: bool = field(init=False, default=False)
    _last_new_occupant_at: float | None = field(init=False, default=None)
    _peer_admission_changed: asyncio.Event = field(init=False, default_factory=asyncio.Event)
    _peer_admission_task: asyncio.Task[Any] | None = field(init=False, default=None)
    _closed: bool = field(init=False, default=False)
    _active_speaker_scope: tuple[str, str] | None = field(init=False, default=None)
    _active_speaker_order: tuple[int, int, int] = field(init=False, default=(0, 0, 0))
    _retired_peer_generation: int = field(init=False, default=-1)
    _peer_lineage_scene: object = field(init=False, default_factory=object)
    _peer_registration_context: dict[str, _PeerCaptionRegistration] = field(
        init=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        self._presentation_state = OverlayPresentationState(
            peer_text_scale=self.calibration.text_scale
        )
        self._retry_projection.reset(enabled=self.native_retry_enabled)
        self._presentation_state.generate_snapshot(
            revision=0,
            calibration=_calibration_from_overlay(self.calibration),
            rendered_entries=[],
        )

    @property
    def peer_caption_text_scale(self) -> float:
        return self.calibration.text_scale

    @property
    def _entries(self) -> dict[tuple[str, UUID], _LogicalTurnEntry]:
        return self._presentation_state.entries

    @property
    def _retired_preview_self_seqs(self) -> OrderedDict[tuple[str, UUID], int]:
        return self._presentation_state.retired_preview_self_seqs

    @property
    def _live_self_turn_key(self) -> tuple[str, UUID] | None:
        return self._presentation_state.live_self_turn_key

    @_live_self_turn_key.setter
    def _live_self_turn_key(self, key: tuple[str, UUID] | None) -> None:
        self._presentation_state.live_self_turn_key = key

    @property
    def _live_peer_turn_key(self) -> tuple[str, UUID] | None:
        return self._presentation_state.live_peer_turn_key

    @_live_peer_turn_key.setter
    def _live_peer_turn_key(self, key: tuple[str, UUID] | None) -> None:
        self._presentation_state.live_peer_turn_key = key

    def active_self_overlay_metadata(self) -> ActiveSelfOverlayMetadata | None:
        return self._presentation_state.active_self_overlay_metadata()

    def _finish_reduction_result(self, result: OverlayReductionResult) -> bool:
        self._drain_presentation_state_removals()
        if result.readings_changed and not result.changed and self.reading_service is not None:
            self._queue_reading_repaint()
        return result.changed

    def _terminal_update_reason(
        self,
        channel: str | None,
        utterance_id: UUID | None,
    ) -> str | None:
        return self._acceptance.terminal_reason(self._entry_key(channel, utterance_id))

    def attach_bridge(self, bridge: OverlayPresentationTransport) -> None:
        self.bridge = bridge

    def detach_bridge(self) -> None:
        self.bridge = None

    def snapshot(self) -> OverlayPresentationSnapshot:
        return self._presentation_state.snapshot()

    def snapshot_expirations(self) -> dict[str, float | None]:
        return self._block_expirations(self._snapshot_entries(self.snapshot()))

    @staticmethod
    def _snapshot_entries(
        snapshot: OverlayPresentationSnapshot,
    ) -> list[tuple[tuple[str, UUID], OverlayPresentationBlock]]:
        return [
            ((block.channel, UUID(block.id.split(":", 1)[1])), block) for block in snapshot.blocks
        ]

    def _block_expirations(
        self, entries: Iterable[tuple[tuple[str, UUID], OverlayPresentationBlock]]
    ) -> dict[str, float | None]:
        return {
            block.id: self._entry_expiration_deadline(entry)
            for key, block in entries
            if (entry := self._presentation_state.display_entry(key)) is not None
        }

    def reset_scene(self) -> None:
        self._reset_readings()
        self._peer_lineage_scene = object()
        self._cancel_all_expiration_tasks()
        self._clear_entries_for_reason("scene_reset")
        self._acceptance.reset()
        self._retired_preview_self_seqs.clear()
        self._live_self_turn_key = None
        self._live_peer_turn_key = None
        self._revision = 0
        self._last_new_occupant_at = None
        self._signal_peer_admission_change()
        self._appearance_seq = 0
        self._active_speaker_scope = None
        self._active_speaker_order = (0, 0, 0)
        self._retry_projection.clear_scene()
        self._presentation_state.generate_snapshot(
            revision=0,
            calibration=_calibration_from_overlay(self.calibration),
            rendered_entries=[],
        )

    async def clear_for_runtime_detach(self) -> None:
        reading_task = self._reset_readings()
        if reading_task is not None:
            await asyncio.gather(reading_task, return_exceptions=True)
        self._peer_lineage_scene = object()
        await self._cancel_all_expiration_tasks_and_wait()
        self._clear_entries_for_reason("scene_reset")
        self._acceptance.reset()
        self._retired_peer_generation = -1
        self._last_new_occupant_at = None
        self._signal_peer_admission_change()
        self._retired_preview_self_seqs.clear()
        self._live_self_turn_key = None
        self._live_peer_turn_key = None
        self._active_speaker_scope = None
        self._active_speaker_order = (0, 0, 0)
        self._revision += 1
        self._retry_projection.clear_scene()
        snapshot = self._presentation_state.generate_snapshot(
            revision=self._revision,
            calibration=_calibration_from_overlay(self.calibration),
            rendered_entries=[],
        )
        if self.bridge is not None:
            await self.bridge.replace_snapshot(snapshot, block_expirations={})

    def application_receipt(self, publication_id: str) -> OverlayApplicationReceipt | None:
        return self._acceptance.receipt(publication_id)

    def peer_fragment_states(self, parent_id: UUID | None = None) -> tuple[PeerFragmentState, ...]:
        entries = (*self._entries.values(), *self._presentation_state.peer_registrations.values())
        return tuple(
            self._fragment_state(entry)
            for entry in entries
            if entry.channel == "peer"
            and entry.peer_registered_at is not None
            and (parent_id is None or (entry.peer_parent_id or entry.utterance_id) == parent_id)
        )

    def peer_fragment_state(self, parent_id: UUID, index: int) -> PeerFragmentState | None:
        parent = self._entries.get(("peer", parent_id))
        if parent is None:
            return None
        if index == 0:
            return self._fragment_state(parent) if parent.peer_registered_at is not None else None
        entry = next(
            (
                entry
                for entry in self._presentation_state.peer_registrations.values()
                if entry.peer_parent_id == parent_id and entry.peer_fragment_index == index
            ),
            None,
        )
        return None if entry is None else self._fragment_state(entry)

    async def withdraw_peer_preview(self, utterance_id: UUID) -> None:
        async with self._ownership_transition_lock:
            key = ("peer", utterance_id)
            entry = self._entries.get(key)
            if entry is None or entry.peer_caption_final:
                return
            self._presentation_state.remove_peer_caption(
                key, reason="peer_caption_retired", now=self.clock.now(), seq=entry.last_updated_seq
            )
            self._drain_presentation_state_removals()
            await self._publish_if_changed()

    def peer_caption_translation_is_shown(
        self,
        utterance_id: UUID,
        publication_generation: int,
        revision: int,
        target_language: str,
        text: str,
    ) -> bool:
        parent = self._entries.get(("peer", utterance_id))
        if (
            parent is None
            or parent.peer_publication_generation != publication_generation
            or parent.peer_caption_revision != revision
            or not parent.peer_caption_final
            or not self._peer_parent_is_current(parent)
            or parent.peer_partition_is_source
            or parent.translation_language != target_language
            or parent.translation_text != text
            or not parent.translation_update_id
        ):
            return False
        fragments = parent.peer_fragments
        blocks = self.snapshot().blocks
        if not fragments or len(fragments) > len(blocks):
            return False
        visible: set[int] = set()
        for block in blocks:
            if (
                block.update_id != parent.translation_update_id
                or block.primary_language != target_language
            ):
                continue
            entry = self._entry_for_block(block.id)
            if entry is not parent and not (
                isinstance(entry, PeerFragmentRegistration) and entry.parent is parent
            ):
                continue
            index = entry.peer_translation_index
            if (
                index is not None
                and index < len(fragments)
                and block.primary_text == fragments[index]
            ):
                visible.add(index)
        return len(visible) == len(fragments)

    def _fragment_state(self, entry: OverlayPresentationEntry) -> PeerFragmentState:
        return PeerFragmentState(
            logical_id=entry.peer_parent_id or entry.utterance_id,
            id=entry.block_id,
            index=entry.peer_fragment_index,
            revision=entry.peer_caption_revision,
            registered_at=entry.peer_registered_at,
            registration_order=entry.appearance_seq,
            visible_since=entry.visible_since,
            last_meaningful_visible_at=entry.last_meaningful_visible_at,
            pending=entry.peer_pending,
            departed=entry.peer_departed,
            dormant=entry.peer_dormant,
            protected_until=entry.peer_protected_until,
            expires_at=self._entry_expiration_deadline(entry),
        )

    async def emit(self, event: OverlayEventUnion) -> OverlayApplicationReceipt:
        receipt_event = event
        existing = self._acceptance.retained_receipt(receipt_event)
        if existing is not None:
            return existing
        async with self._ownership_transition_lock:
            existing = self._acceptance.retained_receipt(receipt_event)
            if existing is not None:
                return existing
            expired = self._expire_closed_entries(now=self.clock.now())
            self._discard_revoked_peer_pending()
            event = self._acceptance.normalize_sequence(event, self._entries)
            registration = self._peer_registration_context.get(event.event_id)
            replaces_expired_preview = (
                registration is not None
                and registration.generation == event.turn_generation
                and self._acceptance.can_replace_expired_peer_preview(event)
            )
            peer_fragments = self._presentation_state.peer_fragment_plan(
                event, translation_enabled=self.translation_enabled
            )
            rejection_reason = self._application_rejection_reason(
                event,
                peer_fragments=peer_fragments,
                replaces_expired_preview=replaces_expired_preview,
            )
            if rejection_reason is not None:
                if expired:
                    await self._publish_if_changed()
                receipt = OverlayApplicationReceipt(
                    stage="application_accepted",
                    outcome="stale" if rejection_reason == "stale" else "not_applied",
                    publication_id=event.event_id,
                    scene_revision=self._revision,
                    cause=rejection_reason,
                )
                self._acceptance.remember_receipt(receipt_event, receipt)
                return receipt

            def remember_application() -> None:
                entry = self._entries.get((event.channel, event.utterance_id))
                registered = (
                    event.channel == "peer"
                    and entry is not None
                    and (
                        entry.peer_pending
                        or any(
                            child.parent is entry and child.peer_pending
                            for child in self._presentation_state.peer_registrations.values()
                        )
                    )
                    and not any(
                        (visible := self._entry_for_block(block.id)) is not None
                        and (visible.peer_parent_id or visible.utterance_id) == entry.utterance_id
                        for block in self.snapshot().blocks
                    )
                )
                nonlocal receipt
                receipt = OverlayApplicationReceipt(
                    stage="application_accepted",
                    outcome="registered" if registered else "applied",
                    publication_id=event.event_id,
                    scene_revision=None if registered else self._revision,
                )
                self._acceptance.remember_receipt(receipt_event, receipt)

            if replaces_expired_preview:
                self._acceptance.consume_expired_peer_preview(
                    self._entry_key(event.channel, event.utterance_id)
                )
            await self._emit_serialized(
                event,
                expired=expired,
                peer_fragments=peer_fragments,
                on_accepted=remember_application,
                replaces_expired_preview=replaces_expired_preview,
            )
            return receipt

    def open_peer_caption_lineage(self) -> PeerCaptionLineage:
        return PeerCaptionLineage(self._peer_lineage_scene)

    def peer_caption_lineage_is_live(self, lineage: PeerCaptionLineage) -> bool:
        return (
            lineage.scene is self._peer_lineage_scene
            and not (self._closing or self._closed)
            and (
                not lineage.admitted_members
                or any(
                    self._live_peer_lineage_member(lineage, uid) for uid in lineage.admitted_members
                )
            )
        )

    def peer_caption_lineage_members_are_live(
        self, lineage: PeerCaptionLineage, members: tuple[UUID, ...]
    ) -> bool:
        return self.peer_caption_lineage_is_live(lineage) and all(
            uid not in lineage.admitted_members or self._live_peer_lineage_member(lineage, uid)
            for uid in members
        )

    def _live_peer_lineage_member(self, lineage: PeerCaptionLineage, uid: UUID) -> bool:
        entry = self._entries.get(("peer", uid))
        if (
            entry is None
            or entry.peer_lineage is not lineage
            or entry.retained_hidden
            or not self._peer_parent_is_current(entry)
        ):
            return False
        now = self.clock.now()
        for member in (entry, *self._presentation_state.peer_registrations.values()):
            if member is not entry and member.peer_parent_id != uid:
                continue
            if member.peer_departed or member.peer_dormant or member.peer_registered_at is None:
                continue
            deadline = self._entry_expiration_deadline(member)
            if member.peer_pending or deadline is None or now < deadline:
                return True
        return False

    async def register_peer_caption(
        self,
        event: OverlayEventUnion,
        *,
        publication_generation: int,
        is_current: Callable[[], bool] | None = None,
        on_wait: PeerPacingWaitObserver | None = None,
        admission_started_at: float | None = None,
    ) -> OverlayApplicationReceipt:
        self._peer_registration_context[event.event_id] = _PeerCaptionRegistration(
            publication_generation, is_current, admission_started_at
        )
        try:
            receipt = await self.emit(event)
            pending = self._next_pending_peer()
            if receipt.outcome == "registered" and on_wait is not None and pending is not None:
                on_wait(
                    "protected_rows"
                    if self._pending_peer_delay(pending) is None
                    else "replacement_gate"
                )
            return receipt
        finally:
            self._peer_registration_context.pop(event.event_id, None)

    def retire_peer_generation(self, publication_generation: int) -> None:
        self._retired_peer_generation = max(self._retired_peer_generation, publication_generation)
        self._discard_revoked_peer_pending()
        self._signal_peer_admission_change()

    def refresh_peer_caption_currentness(self) -> None:
        self._discard_revoked_peer_pending()
        self._signal_peer_admission_change()

    def _peer_parent_is_current(self, entry: _LogicalTurnEntry) -> bool:
        return (
            entry.peer_publication_generation is None
            or entry.peer_publication_generation > self._retired_peer_generation
        ) and (entry.peer_is_current is None or entry.peer_is_current())

    def _discard_revoked_peer_pending(self) -> None:
        for key, parent in tuple(self._entries.items()):
            if parent.channel != "peer" or self._peer_parent_is_current(parent):
                continue
            reason = (
                "publication_generation_retired"
                if parent.peer_publication_generation is not None
                and parent.peer_publication_generation <= self._retired_peer_generation
                else "publication_revoked"
            )
            for child_key, child in tuple(self._presentation_state.peer_registrations.items()):
                if child.parent is parent and (child.peer_pending or child.peer_dormant):
                    self._presentation_state.remove_entry(
                        child_key,
                        reason=reason,
                        now=self.clock.now(),
                        tombstone_seq=parent.last_updated_seq,
                    )
            if parent.peer_pending or parent.peer_dormant:
                self._presentation_state.remove_entry(
                    key,
                    reason=reason,
                    now=self.clock.now(),
                    tombstone_seq=parent.last_updated_seq,
                )
        self._drain_presentation_state_removals()

    async def _wait_peer_admission(self, delay: float | None) -> None:
        wake = self._peer_admission_changed
        if delay is None:
            await wake.wait()
            return
        tasks = (asyncio.create_task(wake.wait()), asyncio.create_task(self.sleep(delay)))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                await task
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _entry_for_block(self, block_id: str) -> OverlayPresentationEntry | None:
        return next(
            (
                entry
                for entry in self._presentation_state.display_entries().values()
                if entry.block_id == block_id
            ),
            None,
        )

    def _next_pending_peer(self) -> OverlayPresentationEntry | None:
        return min(
            (
                entry
                for entry in (
                    *self._entries.values(),
                    *self._presentation_state.peer_registrations.values(),
                )
                if entry.channel == "peer"
                and entry.peer_pending
                and not entry.caption_staged
                and not entry.peer_dormant
                and (entry.peer_preview_is_current is None or entry.peer_preview_is_current())
            ),
            key=lambda entry: entry.appearance_seq,
            default=None,
        )

    def _pending_peer_delay(self, entry: OverlayPresentationEntry) -> float | None:
        blocks = [
            block
            for block in self.snapshot().blocks
            if (current := self._entry_for_block(block.id)) is not None
            and not current.peer_departed
        ]
        if len(blocks) < self.visible_window_target_blocks:
            return 0.0
        protected = {
            f"{key[0]}:{key[1]}"
            for key in (self._live_self_turn_key, self._live_peer_turn_key)
            if key is not None
        }
        upper = next(
            (self._entry_for_block(block.id) for block in blocks if block.id not in protected), None
        )
        if upper is None:
            return None
        now = self.clock.now()
        deadline = entry.peer_registered_at + PEER_REPLACEMENT_INTERVAL_SECONDS
        protection = (
            upper.peer_protected_until
            if self.translation_enabled
            else (
                None
                if self._last_new_occupant_at is None
                else self._last_new_occupant_at + PEER_REPLACEMENT_INTERVAL_SECONDS
            )
        )
        return max(0.0, min(deadline, protection if protection is not None else now) - now)

    async def _run_peer_admission(self) -> None:
        try:
            while not self._closing:
                async with self._ownership_transition_lock:
                    self._discard_revoked_peer_pending()
                    entry = self._next_pending_peer()
                    if entry is None:
                        return
                    delay = self._pending_peer_delay(entry)
                    if delay == 0:
                        await self._publish_if_changed()
                        continue
                await self._wait_peer_admission(delay)
        finally:
            if self._peer_admission_task is self._current_task():
                self._peer_admission_task = None

    def _ensure_peer_admission_task(self) -> None:
        if self._next_pending_peer() is not None and not self._closing:
            if self._peer_admission_task is None or self._peer_admission_task.done():
                self._peer_admission_task = self._create_task(
                    self._run_peer_admission(), task_name="peer-fragment-admission"
                )

    def _signal_peer_admission_change(self) -> None:
        previous = self._peer_admission_changed
        self._peer_admission_changed = asyncio.Event()
        previous.set()

    async def _emit_serialized(
        self,
        event: OverlayEventUnion,
        *,
        expired: bool,
        peer_fragments: PeerFragmentPlan | None = None,
        on_accepted: Callable[[], None] | None = None,
        replaces_expired_preview: bool = False,
    ) -> None:
        key = (event.channel, event.utterance_id)
        previous = self._entries.get(key)
        first_registration = previous is None or previous.peer_registered_at is None
        closing_live_self_source = (
            isinstance(event, SelfActiveUpdate)
            and event.caption_source_closed is True
            and self._live_self_turn_key == key
            and previous is not None
            and not previous.source_closed
        )
        now = self.clock.now()
        expired = self._expire_closed_entries(now=now) or expired
        changed = self._apply_event(event, now=now, peer_fragments=peer_fragments)
        entry = self._entries.get(key)
        registration = self._peer_registration_context.get(event.event_id)
        if isinstance(event, TranslationStreamUpdate) and entry is not None:
            entry.peer_preview_is_current = event.peer_preview_is_current
        if registration is not None and entry is not None:
            entry.peer_publication_generation = registration.generation
            entry.peer_is_current = registration.is_current
            if first_registration and self._presentation_state.entry_is_publishable(
                entry,
                show_peer_original=self.show_peer_original,
                translation_enabled=self.translation_enabled,
            ):
                if entry.peer_registered_at is None:
                    entry.peer_registered_at = self.clock.now()
                    entry.appearance_seq = self._next_appearance_seq()
                    entry.publishable_seq = entry.appearance_seq
                    entry.peer_pending = not any(
                        block.id == entry.block_id for block in self.snapshot().blocks
                    )
                    if entry.peer_pending:
                        entry.visible_since = None
                        entry.last_meaningful_visible_at = None
                if registration.started_at is not None and not replaces_expired_preview:
                    entry.peer_registered_at = registration.started_at
        self._acceptance.record_entry_ordering(event, self._entries)
        attribution_only = (
            isinstance(event, TranslationStreamUpdate)
            and event.peer_lineage_revision is not None
            and event.peer_lineage_revision.attribution_only
        )
        if changed or expired:
            await self._publish_if_changed(
                admit_peer=event.channel != "self" and not attribution_only,
                attribution_only=attribution_only,
                force_protocol_publish=closing_live_self_source,
                on_accepted=on_accepted,
            )
        elif on_accepted is not None:
            on_accepted()

    def _application_rejection_reason(
        self,
        event: OverlayEventUnion,
        *,
        peer_fragments: PeerFragmentPlan | None = None,
        replaces_expired_preview: bool = False,
    ) -> str | None:
        if event.direct_voice_is_current is not None and not event.direct_voice_is_current():
            return "publication_revoked"
        registration = self._peer_registration_context.get(event.event_id)
        if registration is not None and (
            registration.generation <= self._retired_peer_generation
            or (registration.is_current is not None and not registration.is_current())
        ):
            return "publication_revoked"
        if (
            isinstance(event, TranslationStreamUpdate)
            and event.peer_preview_is_current is not None
            and not event.peer_preview_is_current()
        ):
            return "peer_preview_expired"
        entry = self._entries.get((event.channel, event.utterance_id))
        if (
            entry is not None
            and entry.channel == "peer"
            and (
                (entry.direct_voice and event.direct_voice_is_current is None)
                or not self._peer_parent_is_current(entry)
            )
        ):
            return "stale"
        if isinstance(event, TranslationStreamUpdate) and event.peer_lineage_revision is not None:
            update = event.peer_lineage_revision
            lineage = update.lineage
            if (
                (update.is_current is not None and not update.is_current())
                or not self.peer_caption_lineage_members_are_live(lineage, update.required_members)
                or (
                    len(lineage.admitted_members) >= 4096
                    and event.utterance_id not in lineage.admitted_members
                )
                or (
                    (event.utterance_id in lineage.admitted_members or update.attribution_only)
                    and not self._live_peer_lineage_member(lineage, event.utterance_id)
                )
            ):
                return "peer_caption_lineage_retired"
            if update.attribution_only:
                if entry is None or event.seq <= entry.last_updated_seq:
                    return "stale"
                return None
        return self._acceptance.rejection_reason(
            event,
            self._entries,
            closed=self._closing or self._closed,
            peer_fragments=peer_fragments,
            replaces_expired_preview=replaces_expired_preview,
        )

    async def update_calibration(self, calibration: OverlayCalibration) -> None:
        async with self._ownership_transition_lock:
            if calibration == self.calibration:
                return
            self.calibration = calibration.copy()
            if self._presentation_state.peer_text_scale != calibration.text_scale:
                self._presentation_state.peer_text_scale = calibration.text_scale
                self._reconcile_peer_views(
                    entry
                    for entry in tuple(self._entries.values())
                    if entry.channel == "peer"
                    and entry.peer_parent_id is None
                    and entry.peer_fragments
                )
            await self._publish_if_changed()

    async def update_display_preferences(
        self,
        *,
        show_translation: bool,
        show_peer_original: bool,
    ) -> None:
        async with self._ownership_transition_lock:
            next_show_translation = bool(show_translation)
            next_show_peer_original = bool(show_peer_original)
            if (
                next_show_translation == self.show_translation
                and next_show_peer_original == self.show_peer_original
            ):
                return
            self.show_translation = next_show_translation
            self.show_peer_original = next_show_peer_original
            await self._publish_if_changed()

    async def update_translation_enabled(self, enabled: bool) -> None:
        async with self._ownership_transition_lock:
            next_enabled = bool(enabled)
            if next_enabled == self.translation_enabled:
                return
            self.translation_enabled = next_enabled
            self._reconcile_peer_views(
                entry
                for entry in tuple(self._entries.values())
                if entry.channel == "peer"
                and (
                    entry.translation_text.strip()
                    or entry.original_text.strip()
                    or entry.peer_fragments
                )
            )
            for key, entry in (
                *self._entries.items(),
                *self._presentation_state.peer_registrations.items(),
            ):
                self._schedule_expiration(key, entry)
            await self._publish_if_changed(admit_peer=False)
            for _ in range(self.visible_window_target_blocks):
                pending = self._next_pending_peer()
                if pending is None or self._pending_peer_delay(pending) != 0:
                    break
                await self._publish_if_changed()

    def _reconcile_peer_views(self, entries: Iterable[_LogicalTurnEntry]) -> None:
        retained_payload_bytes = sum(
            self._acceptance.entry_payload_bytes(entry) for entry in self._entries.values()
        )
        now = self.clock.now()
        for entry in entries:
            key = ("peer", entry.utterance_id)
            if entry.direct_voice:
                continue
            previous = self._acceptance.entry_payload_bytes(entry)
            fragments = self._presentation_state.peer_view_plan(
                entry,
                source_text=entry.original_text or entry.live_text,
                translation_text=entry.translation_text,
                source_view=not self.translation_enabled or entry.peer_source_only,
                revision=False,
            )
            rejection = self._acceptance.peer_repartition_rejection_reason(
                entry, fragments, retained_payload_bytes=retained_payload_bytes
            )
            if rejection is not None:
                self._presentation_state.remove_peer_caption(
                    key, reason=rejection, now=now, seq=entry.last_updated_seq
                )
            else:
                self._presentation_state.reconcile_peer_fragments(
                    entry,
                    now=now,
                    next_appearance_seq=self._next_appearance_seq,
                    fragments=fragments,
                )
            retained_payload_bytes += (
                self._acceptance.entry_payload_bytes(self._entries.get(key)) - previous
            )
        self._drain_presentation_state_removals()

    async def begin_runtime_epoch(self, *, native_fresh_retry: bool = False) -> None:
        async with self._ownership_transition_lock:
            enable_retry = native_fresh_retry and not self._closing and not self._closed
            if enable_retry:
                self._retry_projection.begin(enabled=True, snapshot=self.snapshot())
            elif self.native_retry_enabled:
                self._retry_projection.reset()
            self.native_retry_enabled = enable_retry
            await self._publish_if_changed(force_protocol_publish=True)
            self._rearm_expiration_tasks_from_original_deadlines()

    async def broadcast_shutdown(self) -> None:
        if self.bridge is None:
            return
        await self.bridge.broadcast_shutdown()

    async def close(self) -> None:
        async with self._ownership_transition_lock:
            if self._closed:
                return
            self._closing = True
            admission = self._peer_admission_task
            if admission is not None:
                admission.cancel()
                await asyncio.gather(admission, return_exceptions=True)
                self._peer_admission_task = None
            self._signal_peer_admission_change()
            await self.clear_for_runtime_detach()
            self.native_retry_enabled = False
            self._retry_projection.reset()
            self._closed = True

    def _apply_event(
        self, event: OverlayEventUnion, *, now: float, peer_fragments: PeerFragmentPlan | None
    ) -> bool:
        if event.channel == "self":
            return self._apply_self_event(event, now=now)
        if event.channel == "peer":
            return self._apply_peer_event(event, now=now, peer_fragments=peer_fragments)

        return False

    def _apply_self_event(self, event: OverlayEventUnion, *, now: float) -> bool:
        if isinstance(event, SelfActiveUpdate):
            return self._apply_self_active_update(event, now=now)
        if isinstance(event, SelfActiveClear):
            return self._apply_self_active_clear(event, now=now)
        if isinstance(event, SelfTranscriptFinal):
            return self._apply_self_finalized_update(event, now=now)
        if isinstance(event, (TranslationStreamUpdate, TranslationFinal)):
            return self._apply_self_translation_update(event, now=now)
        if isinstance(event, UtteranceClosed):
            return self._apply_self_utterance_closed(event, now=now)
        return False

    def _apply_peer_event(
        self,
        event: OverlayEventUnion,
        *,
        now: float,
        peer_fragments: PeerFragmentPlan | None = None,
    ) -> bool:
        if isinstance(event, PeerActiveUpdate):
            # Reserved compatibility/fallback path. Normal product peer overlay
            # rows become primary-visible when translation arrives, not from
            # source-only active speech.
            return self._apply_peer_active_update(event, now=now)
        if isinstance(event, PeerTranscriptFinal):
            return self._apply_peer_finalized_update(event, now=now)
        if isinstance(event, (TranslationStreamUpdate, TranslationFinal)):
            return self._apply_peer_translation_update(
                event, now=now, peer_fragments=peer_fragments
            )
        if isinstance(event, UtteranceClosed):
            return self._apply_peer_utterance_closed(event, now=now)
        return False

    def _apply_self_active_update(self, event: SelfActiveUpdate, *, now: float) -> bool:
        if event.caption_source_closed is not None:
            changed = self._finish_reduction_result(
                self._presentation_state.apply_self_caption_update(
                    event,
                    now=now,
                    show_translation=self.show_translation,
                    show_peer_original=self.show_peer_original,
                    translation_enabled=self.translation_enabled,
                    visible_window_target_blocks=self.visible_window_target_blocks,
                    next_appearance_seq=self._next_appearance_seq,
                    terminal_update_reason=self._terminal_update_reason,
                )
            )
            key = self._entry_key(event.channel, event.utterance_id)
            entry = self._entries.get(key)
            if entry is not None:
                self._schedule_expiration(key, entry)
            return changed
        result = self._presentation_state.apply_self_active_update(
            event,
            now=now,
            show_translation=self.show_translation,
            terminal_update_reason=self._terminal_update_reason,
        )
        return self._finish_reduction_result(result)

    def _apply_peer_active_update(self, event: PeerActiveUpdate, *, now: float) -> bool:
        result = self._presentation_state.apply_peer_active_update(
            event,
            now=now,
            show_peer_original=self.show_peer_original,
            next_appearance_seq=self._next_appearance_seq,
            terminal_update_reason=self._terminal_update_reason,
            translation_enabled=self.translation_enabled,
        )
        return self._finish_peer_reduction_result(result, event)

    def _apply_peer_finalized_update(
        self,
        event: PeerTranscriptFinal,
        *,
        now: float,
    ) -> bool:
        result = self._presentation_state.apply_peer_finalized_update(
            event,
            now=now,
            show_peer_original=self.show_peer_original,
            next_appearance_seq=self._next_appearance_seq,
            terminal_update_reason=self._terminal_update_reason,
            translation_enabled=self.translation_enabled,
        )
        return self._finish_peer_reduction_result(result, event)

    def _apply_peer_translation_update(
        self,
        event: TranslationStreamUpdate | TranslationFinal,
        *,
        now: float,
        peer_fragments: PeerFragmentPlan | None = None,
    ) -> bool:
        result = self._presentation_state.apply_peer_translation_update(
            event,
            now=now,
            show_peer_original=self.show_peer_original,
            next_appearance_seq=self._next_appearance_seq,
            terminal_update_reason=self._terminal_update_reason,
            translation_enabled=self.translation_enabled,
            peer_fragments=peer_fragments,
        )
        changed = self._finish_peer_reduction_result(result, event)
        if changed and (
            event.text.strip()
            or (isinstance(event, TranslationFinal) and event.peer_caption_revision > 0)
        ):
            for unit_id in event.peer_superseded_unit_ids:
                if unit_id != event.utterance_id:
                    self._acceptance.remember_scene_terminal(
                        ("peer", unit_id), "absorbed_by_repair"
                    )
        return changed

    def _apply_peer_utterance_closed(self, event: UtteranceClosed, *, now: float) -> bool:
        result = self._presentation_state.apply_peer_utterance_closed(
            event,
            now=now,
            is_tombstoned=self._is_tombstoned,
        )
        return self._finish_peer_reduction_result(result, event)

    def _finish_peer_reduction_result(
        self,
        result: OverlayReductionResult,
        event: OverlayEventUnion,
    ) -> bool:
        changed = self._finish_reduction_result(result)
        if changed:
            key = self._entry_key(event.channel, event.utterance_id)
            entry = self._entries.get(key)
            if entry is not None and (
                entry.closed_seq is not None or entry.retained_hidden or entry.direct_voice
            ):
                self._schedule_expiration(key, entry)
        return changed

    def _apply_self_active_clear(self, event: SelfActiveClear, *, now: float) -> bool:
        result = self._presentation_state.apply_self_active_clear(
            event,
            now=now,
            show_translation=self.show_translation,
        )
        return self._finish_reduction_result(result)

    def _apply_self_finalized_update(
        self,
        event: SelfTranscriptFinal,
        *,
        now: float,
    ) -> bool:
        result = self._presentation_state.apply_self_finalized_update(
            event,
            now=now,
            show_translation=self.show_translation,
            next_appearance_seq=self._next_appearance_seq,
            terminal_update_reason=self._terminal_update_reason,
        )
        changed = self._finish_reduction_result(result)
        if changed:
            key = self._entry_key(event.channel, event.utterance_id)
            entry = self._entries.get(key)
            if entry is not None and (entry.closed_seq is not None or entry.retained_hidden):
                self._schedule_expiration(key, entry)
        return changed

    def _apply_self_translation_update(
        self,
        event: TranslationStreamUpdate | TranslationFinal,
        *,
        now: float,
    ) -> bool:
        result = self._presentation_state.apply_self_translation_update(
            event,
            now=now,
            show_translation=self.show_translation,
            next_appearance_seq=self._next_appearance_seq,
            terminal_update_reason=self._terminal_update_reason,
        )
        changed = self._finish_reduction_result(result)
        if changed:
            key = self._entry_key(event.channel, event.utterance_id)
            entry = self._entries.get(key)
            if entry is not None and (entry.closed_seq is not None or entry.retained_hidden):
                self._schedule_expiration(key, entry)
        return changed

    def _apply_self_utterance_closed(self, event: UtteranceClosed, *, now: float) -> bool:
        result = self._presentation_state.apply_self_utterance_closed(
            event,
            now=now,
            is_tombstoned=self._is_tombstoned,
        )
        changed = self._finish_reduction_result(result)
        if changed:
            key = self._entry_key(event.channel, event.utterance_id)
            entry = self._entries.get(key)
            if entry is not None:
                self._schedule_expiration(key, entry)
        return changed

    def _entry_key(self, channel: str | None, utterance_id: UUID | None) -> tuple[str, UUID]:
        if channel not in ("self", "peer"):
            raise ValueError(f"invalid overlay channel: {channel!r}")
        if utterance_id is None:
            raise ValueError("overlay presenter requires utterance_id for finalized entries")
        return (channel, utterance_id)

    def _is_tombstoned(self, channel: str | None, utterance_id: UUID | None) -> bool:
        return self._acceptance.is_tombstoned(self._entry_key(channel, utterance_id))

    def _live_turn_key_for_channel(self, channel: str) -> tuple[str, UUID] | None:
        if channel == "self":
            return self._live_self_turn_key
        if channel == "peer":
            return self._live_peer_turn_key
        raise ValueError(f"invalid overlay channel: {channel!r}")

    def _set_live_turn_key_for_channel(
        self,
        channel: str,
        key: tuple[str, UUID] | None,
    ) -> None:
        if channel == "self":
            self._live_self_turn_key = key
            return
        if channel == "peer":
            self._live_peer_turn_key = key
            return
        raise ValueError(f"invalid overlay channel: {channel!r}")

    def _live_entry_for_channel(
        self,
        channel: str,
    ) -> tuple[tuple[str, UUID], _LogicalTurnEntry] | None:
        live_key = self._live_turn_key_for_channel(channel)
        if live_key is None:
            return None
        entry = self._entries.get(live_key)
        if entry is None:
            self._set_live_turn_key_for_channel(channel, None)
            return None
        return live_key, entry

    def _live_self_entry(self) -> tuple[tuple[str, UUID], _LogicalTurnEntry] | None:
        return self._live_entry_for_channel("self")

    def _live_peer_entry(self) -> tuple[tuple[str, UUID], _LogicalTurnEntry] | None:
        return self._live_entry_for_channel("peer")

    async def _publish_if_changed(
        self,
        *,
        admit_peer: bool = True,
        force_protocol_publish: bool = False,
        attribution_only: bool = False,
        on_accepted: Callable[[], None] | None = None,
    ) -> None:
        now = self.clock.now()
        self._discard_revoked_peer_pending()
        for key, entry in tuple(self._entries.items()):
            guard = entry.direct_voice_is_current
            if guard is not None and not guard():
                self._remove_entry(key, reason="publication_revoked", now=now)
        self._expire_closed_entries(now=now)
        self._presentation_state.promote_staged_self(
            now=now,
            show_translation=self.show_translation,
            show_peer_original=self.show_peer_original,
            translation_enabled=self.translation_enabled,
            capacity=self.visible_window_target_blocks,
        )
        self._drain_presentation_state_removals()
        previous_snapshot = self.snapshot()
        pending = self._next_pending_peer()
        if admit_peer and pending is not None and self._pending_peer_delay(pending) == 0:
            pending.peer_pending = False
        previous_occupants = {block.id for block in previous_snapshot.blocks}
        selection = self._presentation_state.visible_block_selection(
            entries=self._presentation_state.display_entries(),
            live_self_entry=self._live_self_entry(),
            live_peer_entry=self._live_peer_entry(),
            visible_window_target_blocks=self.visible_window_target_blocks,
            show_translation=self.show_translation,
            show_peer_original=self.show_peer_original,
            next_appearance_seq=self._next_appearance_seq,
            translation_enabled=self.translation_enabled,
        )
        self._mark_entries_visible(selection.selected_keys)
        self._prune_displaced_finalized_entries(
            set(selection.selected_keys),
            candidate_keys=selection.candidate_keys,
        )
        for protected_key in selection.protected_keys:
            active_entry = self._entries.get(protected_key)
            if active_entry is not None:
                active_entry.ever_visible = True
        rendered_entries = selection.rendered_entries
        rendered_entries = self._apply_speaker_presentation(rendered_entries)
        rendered_entries = self._reading_blocks(rendered_entries)
        speaker_divider = self._speaker_divider(rendered_entries)
        next_blocks = [block for _, block in rendered_entries]
        self_scene_changed = (
            self.native_retry_enabled
            and self._retry_projection.reconcile_self_scene(previous_snapshot.blocks, next_blocks)
        )
        next_calibration = _calibration_from_overlay(self.calibration)
        peer_scene_changed = (
            self._retry_projection.reconcile_peer_scene(
                previous_snapshot.blocks,
                next_blocks,
                phases={
                    entry.block_id: (
                        "final"
                        if entry.peer_caption_final or entry.peer_caption_revision < 0
                        else "stream"
                    )
                    for entry in self._presentation_state.display_entries().values()
                    if entry.channel == "peer"
                },
            )
            if self.native_retry_enabled and not attribution_only
            else False
        )
        previous_rendered_signature = self._presentation_state.rendered_blocks_signature(
            previous_snapshot.blocks
        )
        next_rendered_signature = self._presentation_state.rendered_blocks_signature(next_blocks)
        self._refresh_visible_expiration_deadlines(
            rendered_entries,
            previous_blocks=previous_snapshot.blocks,
            now=now,
        )
        if (
            next_rendered_signature == previous_rendered_signature
            and speaker_divider == previous_snapshot.speaker_divider
            and next_calibration == previous_snapshot.calibration
            and not peer_scene_changed
            and not self_scene_changed
            and not force_protocol_publish
        ):
            self._ensure_peer_admission_task()
            self._signal_peer_admission_change()
            if on_accepted is not None:
                on_accepted()
            return

        if self.native_retry_enabled:
            self._retry_projection.prune(next_blocks)
        self._revision += 1
        snapshot = self._presentation_state.generate_snapshot(
            revision=self._revision,
            calibration=next_calibration,
            rendered_entries=[
                (key, self._guard_direct_voice_block(key, block)) for key, block in rendered_entries
            ],
            native_fresh_render_generations=(
                self._retry_projection.generations if self.native_retry_enabled else None
            ),
            native_fresh_render_targets=(
                self._retry_projection.targets if self.native_retry_enabled else None
            ),
            native_quiet_tail_episodes=(
                self._retry_projection.episodes if self.native_retry_enabled else None
            ),
            entry_ordering=self._acceptance.entry_ordering,
            semantic_retirement_frontiers=self._acceptance.retired_turn_frontiers,
            speaker_divider=speaker_divider,
        )
        next_occupants = {block.id for block in snapshot.blocks}
        if next_occupants - previous_occupants:
            self._last_new_occupant_at = now
        self._signal_peer_admission_change()
        self._ensure_peer_admission_task()
        if on_accepted is not None:
            on_accepted()
        if self.bridge is not None:
            await self.bridge.replace_snapshot(
                snapshot,
                block_expirations=self._block_expirations(rendered_entries),
            )

    def _guard_direct_voice_block(
        self, key: tuple[str, UUID], block: OverlayPresentationBlock
    ) -> OverlayPresentationBlock:
        entry = self._entries.get(key)
        if entry is None or (route_is_current := entry.direct_voice_is_current) is None:
            return block
        deadline = self._entry_expiration_deadline(entry)

        def is_current() -> bool:
            return (
                self._entries.get(key) is entry
                and not entry.direct_voice_hidden
                and (deadline is None or self.clock.now() < deadline)
                and route_is_current()
            )

        return replace(block, direct_voice_is_current=is_current)

    def _reset_readings(self) -> asyncio.Task[None] | None:
        self._readings.retain(set())
        task, self._reading_task = self._reading_task, None
        self._reading_dirty = False
        if task is not None:
            task.cancel()
        return task

    def _reading_blocks(self, rendered_entries):
        service = self.reading_service
        if service is None:
            return rendered_entries
        current = set()
        now = self.clock.now()
        result = []
        for key, block in rendered_entries:
            live = False
            entry = self._presentation_state.display_entry(key)
            if entry is not None:
                deadline = self._entry_expiration_deadline(entry)
                parent = entry.parent if isinstance(entry, PeerFragmentRegistration) else entry
                direct_live = not parent.direct_voice_hidden and (
                    parent.direct_voice_is_current is None or parent.direct_voice_is_current()
                )
                if (
                    direct_live
                    and (deadline is None or deadline > now)
                    and self._peer_parent_is_current(parent)
                ):
                    live = True
                    block = self._readings.project(
                        service,
                        block,
                        entry,
                        show_translation=self.show_translation,
                        current=current,
                        repaint=self._queue_reading_repaint,
                    )
            if not live and (
                block.primary_reading_eligible
                or block.secondary_reading_eligible
                or block.primary_readings
                or block.secondary_readings
            ):
                block = replace(
                    block,
                    primary_reading_eligible=False,
                    secondary_reading_eligible=False,
                    primary_reading_text=None,
                    secondary_reading_text=None,
                    primary_readings=None,
                    secondary_readings=None,
                )
            result.append((key, block))
        self._readings.retain(current)
        return result

    def _queue_reading_repaint(self) -> None:
        if self._closing or self._closed:
            return
        self._reading_dirty = True
        if self._reading_task is None or self._reading_task.done():
            self._reading_task = self._create_task(self._flush_readings(), task_name="readings")

    async def _flush_readings(self) -> None:
        while self._reading_dirty:
            self._reading_dirty = False
            await self.refresh_readings()

    async def refresh_readings(self) -> None:
        async with self._ownership_transition_lock:
            if self._closing or self._closed or self.reading_service is None:
                return
            previous = self.snapshot()
            entries = self._snapshot_entries(previous)
            blocks = [block for _, block in self._reading_blocks(entries)]
            if blocks == previous.blocks:
                return
            self._revision += 1
            snapshot = self._presentation_state.update_reading_blocks(self._revision, blocks)
            if self.bridge is not None:
                await self.bridge.replace_snapshot(
                    snapshot, block_expirations=self._block_expirations(entries)
                )

    def _refresh_visible_expiration_deadlines(
        self,
        rendered_entries: list[tuple[tuple[str, UUID], OverlayPresentationBlock]],
        *,
        previous_blocks: list[OverlayPresentationBlock],
        now: float,
    ) -> None:
        previous_signatures = {
            block.id: self._presentation_state.visible_block_content_signature(block)
            for block in previous_blocks
        }
        previous_upper = (
            next((block.id for block in previous_blocks if block.channel == "peer"), None)
            if len(previous_blocks) > 1
            else None
        )
        upper = (
            next((block.id for _, block in rendered_entries if block.channel == "peer"), None)
            if len(rendered_entries) > 1
            else None
        )
        for key, block in rendered_entries:
            entry = self._presentation_state.display_entry(key)
            if entry is None:
                continue
            previous_deadline = self._entry_expiration_deadline(entry)
            changed = previous_signatures.get(
                block.id
            ) != self._presentation_state.visible_block_content_signature(block)
            new_occurrence = block.id not in previous_signatures
            if changed:
                entry.ever_visible = True
                if entry.visible_since is None or new_occurrence:
                    entry.visible_since = now
                entry.last_meaningful_visible_at = now
                if entry.channel == "peer":
                    parent = self._presentation_state.logical_entry(key)
                    parent.peer_last_visible_at = now
            if entry.channel == "peer":
                if new_occurrence:
                    entry.peer_promoted_at = None
                if block.id == upper and self.translation_enabled:
                    if block.id != previous_upper or entry.peer_promoted_at is None:
                        entry.peer_promoted_at = now
                    entry.peer_protected_until = max(
                        (
                            now
                            if entry.last_meaningful_visible_at is None
                            else entry.last_meaningful_visible_at
                        )
                        + peer_fragment_reading_budget(block.primary_text),
                        entry.peer_promoted_at + 2.0,
                    )
                else:
                    entry.peer_promoted_at = None
                    entry.peer_protected_until = None
                if (
                    changed
                    or previous_deadline != self._entry_expiration_deadline(entry)
                    or self._expiration_tasks.get(key) is self._current_task()
                    or key not in self._expiration_tasks
                ):
                    self._schedule_expiration(key, entry)
            elif changed:
                self._schedule_expiration(key, entry)

    def _prune_displaced_finalized_entries(
        self,
        visible_entry_keys: set[tuple[str, UUID]],
        *,
        candidate_keys: list[tuple[str, UUID]],
    ) -> None:
        displaced_keys = [
            key
            for key in candidate_keys
            if (entry := self._presentation_state.display_entry(key)) is not None
            and self._presentation_state.entry_is_selectable(
                entry,
                show_peer_original=self.show_peer_original,
                translation_enabled=self.translation_enabled,
            )
            and key not in visible_entry_keys
        ]
        for key in displaced_keys:
            entry = self._presentation_state.display_entry(key)
            if entry is None:
                continue
            if isinstance(entry, _LogicalTurnEntry) and entry.hide_open_direct_voice():
                self._cancel_expiration_task(key)
                continue
            self._remove_entry(
                key,
                reason="evicted_by_newer_turn",
                now=self.clock.now(),
                tombstone_seq=entry.last_updated_seq,
            )

    def _mark_entries_visible(self, visible_entry_keys: list[tuple[str, UUID]]) -> None:
        for key in visible_entry_keys:
            entry = self._presentation_state.display_entry(key)
            if entry is not None:
                if entry.retained_hidden:
                    entry.retained_hidden = False
                    entry.window_evicted_at = None
                    self._schedule_expiration(key, entry)
                entry.ever_visible = True
                if isinstance(entry, PeerFragmentRegistration):
                    entry.parent.ever_visible = True

    def _apply_speaker_presentation(
        self,
        rendered_entries: list[tuple[tuple[str, UUID], OverlayPresentationBlock]],
    ) -> list[tuple[tuple[str, UUID], OverlayPresentationBlock]]:
        for key, block in rendered_entries:
            if block.channel != "peer":
                continue
            entry = self._presentation_state.logical_entry(key)
            assignment = None if entry is None else entry.speaker_assignment
            if assignment is None:
                continue
            attribution = assignment.attribution
            if (
                attribution.state == "identified"
                and attribution.source != "peer_sharing"
                and attribution.source
                and attribution.speaker_scope_id
                and assignment.scope_order > self._active_speaker_order
            ):
                self._active_speaker_order = assignment.scope_order
                self._active_speaker_scope = (
                    attribution.source,
                    attribution.speaker_scope_id,
                )

        colored_old_scope = any(
            block.channel == "peer"
            and (entry := self._presentation_state.logical_entry(key)) is not None
            and entry.speaker_style not in (None, "gray")
            and entry.speaker_assignment is not None
            and entry.speaker_assignment.attribution.state == "identified"
            and entry.speaker_assignment.attribution.source != "peer_sharing"
            and (
                entry.speaker_assignment.attribution.source,
                entry.speaker_assignment.attribution.speaker_scope_id,
            )
            != self._active_speaker_scope
            for key, block in rendered_entries
        )
        styled: list[tuple[tuple[str, UUID], OverlayPresentationBlock]] = []
        for key, block in rendered_entries:
            if block.channel != "peer":
                styled.append((key, block))
                continue
            entry = self._presentation_state.logical_entry(key)
            if entry is None:
                continue
            if entry.speaker_style is None:
                entry.speaker_style, entry.speaker_gray_reason = self._speaker_style_for_assignment(
                    entry,
                    colored_old_scope=colored_old_scope,
                )
            styled.append((key, replace(block, speaker_style=entry.speaker_style)))
        return styled

    def _speaker_style_for_assignment(
        self,
        entry: _LogicalTurnEntry,
        *,
        colored_old_scope: bool,
    ) -> tuple[str, str | None]:
        assignment = entry.speaker_assignment
        if assignment is None:
            return "gray", "not_ready"
        attribution = assignment.attribution
        if attribution.state == "non_diarized":
            return "gold", None
        if attribution.state != "identified":
            return "gray", attribution.state
        if attribution.key is None:
            return "gray", "malformed"
        scope = (attribution.source, attribution.speaker_scope_id)
        if attribution.source != "peer_sharing" and (
            scope == entry.speaker_handoff_scope
            or scope != self._active_speaker_scope
            or colored_old_scope
        ):
            entry.speaker_handoff_scope = scope
            return "gray", "scope_handoff"
        index = assignment.palette_index
        if index is not None and 0 <= index < len(SPEAKER_IDENTITY_STYLES):
            return SPEAKER_IDENTITY_STYLES[index], None
        if assignment.palette_overflow:
            return "gray", "palette_overflow"
        return "gray", "unallocated"

    def _speaker_divider(
        self,
        rendered_entries: list[tuple[tuple[str, UUID], OverlayPresentationBlock]],
    ) -> bool:
        if len(rendered_entries) != 2:
            return False
        speaker_keys = []
        for key, block in rendered_entries:
            entry = self._presentation_state.logical_entry(key)
            if (
                block.channel != "peer"
                or entry is None
                or entry.speaker_gray_reason != "palette_overflow"
                or entry.speaker_assignment is None
                or not entry.speaker_assignment.palette_overflow
                or entry.speaker_assignment.attribution.state != "identified"
                or entry.speaker_assignment.attribution.key is None
            ):
                return False
            speaker_keys.append(entry.speaker_assignment.attribution.key)
        first, second = speaker_keys
        return (
            first.source == second.source
            and first.speaker_scope_id == second.speaker_scope_id
            and first != second
        )

    def _next_appearance_seq(self) -> int:
        self._appearance_seq = (
            max(
                (
                    self._appearance_seq,
                    *(
                        entry.appearance_seq or entry.first_input_seq or 0
                        for entry in self._entries.values()
                    ),
                )
            )
            + 1
        )
        return self._appearance_seq

    def _rearm_expiration_tasks_from_original_deadlines(self) -> None:
        for key, entry in tuple(self._presentation_state.display_entries().items()):
            self._schedule_expiration(key, entry)

    def _schedule_expiration(
        self,
        key: tuple[str, UUID],
        entry: OverlayPresentationEntry,
    ) -> None:
        if self._expiration_tasks.get(key) is self._current_task():
            self._expiration_tasks.pop(key, None)
        else:
            self._cancel_expiration_task(key)
        if self._entry_next_wake(entry) is None:
            return
        entry.expiration_revision += 1
        self._expiration_tasks[key] = self._create_task(
            self._expire_entry_after_ttl(key, entry.expiration_revision),
            task_name=f"presenter-expiration:{key[0]}:{key[1]}",
        )

    async def _expire_entry_after_ttl(
        self, key: tuple[str, UUID], expiration_revision: int
    ) -> None:
        try:
            while True:
                async with self._ownership_transition_lock:
                    entry = self._presentation_state.display_entry(key)
                    if entry is None or entry.expiration_revision != expiration_revision:
                        return
                    deadline = self._entry_next_wake(entry)
                    if deadline is None:
                        return
                    remaining = deadline - self.clock.now()
                    if remaining <= 0:
                        await self._publish_if_changed()
                        return
                await self.sleep(remaining)
        except asyncio.CancelledError:
            raise
        finally:
            current_task = self._current_task()
            if current_task is not None and self._expiration_tasks.get(key) is current_task:
                self._expiration_tasks.pop(key, None)

    def _expire_closed_entries(self, *, now: float) -> bool:
        current_task = self._current_task()
        expired = self._presentation_state.expire_entries(
            now=now,
            show_translation=self.show_translation,
            late_arrival_window_seconds=LATE_ARRIVAL_WINDOW_SECONDS,
            visible_ttl_seconds=VISIBLE_TTL_SECONDS,
            self_translation_min_visible_seconds=SELF_TRANSLATION_MIN_VISIBLE_SECONDS,
        )
        self._drain_presentation_state_removals(current_task=current_task)
        return expired

    def _entry_expiration_deadline(self, entry: OverlayPresentationEntry) -> float | None:
        return self._entry_expiration_components(entry)[0]

    def _entry_next_wake(self, entry: OverlayPresentationEntry) -> float | None:
        return self._entry_expiration_deadline(entry)

    def _entry_expiration_components(
        self,
        entry: OverlayPresentationEntry,
    ) -> tuple[float | None, float | None, float | None]:
        return self._presentation_state.entry_expiration_components(
            entry,
            show_translation=self.show_translation,
            late_arrival_window_seconds=LATE_ARRIVAL_WINDOW_SECONDS,
            visible_ttl_seconds=VISIBLE_TTL_SECONDS,
            self_translation_min_visible_seconds=SELF_TRANSLATION_MIN_VISIBLE_SECONDS,
        )

    def _remove_entry(
        self,
        key: tuple[str, UUID],
        *,
        reason: str,
        now: float | None = None,
        current_task: asyncio.Task[None] | None = None,
        tombstone_seq: int | None = None,
    ) -> None:
        if self._expiration_tasks.get(key) is not current_task:
            self._cancel_expiration_task(key)
        self._presentation_state.remove_entry(
            key,
            reason=reason,
            now=now,
            tombstone_seq=tombstone_seq,
        )
        self._drain_presentation_state_removals(current_task=current_task)

    def _drain_presentation_state_removals(
        self,
        *,
        current_task: asyncio.Task[None] | None = None,
    ) -> None:
        for record in self._presentation_state.drain_pending_removals():
            if self._expiration_tasks.get(record.key) is not current_task:
                self._cancel_expiration_task(record.key)
            self._record_removed_entry(record)

    def _record_removed_entry(self, record: OverlayEntryRemovalRecord) -> None:
        key = record.key
        entry = record.entry
        if isinstance(entry, PeerFragmentRegistration):
            return
        seq = record.tombstone_seq if record.tombstone_seq is not None else entry.closed_seq
        if record.reason == "expired" and entry.ever_visible:
            self._acceptance.remember_scene_terminal(key, record.reason)
            lifetime = entry.peer_preview_lifetime
            if (
                lifetime is not None
                and lifetime.is_frozen_at(record.now)
                and not entry.peer_preview_was_evicted
                and not entry.retained_hidden
                and entry.closed_seq is None
                and self._peer_parent_is_current(entry)
            ):
                self._acceptance.remember_expired_peer_preview(
                    key, lifetime, revision=entry.peer_caption_revision, seq=entry.last_updated_seq
                )
        if record.reason in {
            "evicted_by_newer_turn",
            "absorbed_by_repair",
            "peer_caption_retired",
            "publication_generation_retired",
            "publication_revoked",
            "presenter_payload_exhausted",
        }:
            self._acceptance.remember_scene_terminal(key, record.reason)
        if seq is not None:
            self._acceptance.remember_tombstone(key, seq)
        self._acceptance.retire_entry(key)

    def _cancel_expiration_task(self, key: tuple[str, UUID]) -> None:
        task = self._expiration_tasks.pop(key, None)
        if task is not None and not task.done():
            task.cancel()

    def _cancel_all_expiration_tasks(self) -> None:
        for task in self._expiration_tasks.values():
            if not task.done():
                task.cancel()
        self._expiration_tasks.clear()

    async def _cancel_all_expiration_tasks_and_wait(self) -> None:
        tasks = tuple(self._expiration_tasks.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        self._expiration_tasks.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _create_task(
        self,
        coroutine: Coroutine[Any, Any, Any],
        *,
        task_name: str,
    ) -> asyncio.Task[Any]:
        if self.task_factory is not None:
            return self.task_factory(coroutine, task_name=task_name)
        return asyncio.create_task(coroutine, name=f"OverlayPresenter:{task_name}")

    def _current_task(self) -> asyncio.Task[None] | None:
        try:
            return asyncio.current_task()
        except RuntimeError:
            return None

    def _clear_entries_for_reason(self, reason: str) -> None:
        for key in list(self._presentation_state.peer_registrations) + list(self._entries):
            self._remove_entry(key, reason=reason, now=self.clock.now())


def _calibration_from_overlay(
    calibration: OverlayCalibration,
) -> OverlayPresentationCalibration:
    return OverlayPresentationCalibration(
        anchor=calibration.anchor,
        offset_x=calibration.offset_x,
        offset_y=calibration.offset_y,
        distance=calibration.distance,
        text_scale=calibration.text_scale,
        background_alpha=calibration.background_alpha,
    )
