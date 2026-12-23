from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from operator import itemgetter
from typing import TYPE_CHECKING, Literal
from uuid import UUID

import numpy as np

from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.domain.readings import ReadingContext

if TYPE_CHECKING:
    from puripuly_heart.core.peer_sharing.sender import SelfSourceCapture

SegmentTerminalOutcome = Literal[
    "final",
    "submitted",
    "empty",
    "degraded",
    "suppressed",
    "failed",
    "expired",
    "cancelled",
]


@dataclass(frozen=True, slots=True)
class AudioSegmentSettingsSnapshot:
    provider_id: str
    provider_signature: tuple[object, ...]
    runtime_signature: tuple[object, ...]
    source_mode: str
    source_language: str
    expected_languages: tuple[str, ...]
    target_sample_rate_hz: int
    vad_speech_threshold: float
    vad_hangover_ms: int
    vad_pre_roll_ms: int
    vad_exit_threshold: float | None = None
    delivery_profile_effective: str = "off"
    delivery_availability: str = "disabled"
    delivery_threshold: float | None = None
    delivery_input_revision: str | None = None
    provider_activation: object | None = field(default=None, repr=False)

    @property
    def reading_context(self) -> ReadingContext:
        return ReadingContext.selection(
            self.source_mode, self.source_language, self.expected_languages
        )

    @property
    def provider_configuration_scope(self) -> tuple[object, ...]:
        return (self.provider_id, self.provider_signature, self.runtime_signature)

    @property
    def recognition_scope(self) -> tuple[object, ...]:
        scope = self.provider_configuration_scope
        if self.provider_activation is None:
            return scope
        return (*scope, self.provider_activation)


@dataclass(frozen=True, slots=True)
class AudioSegmentIdentity:
    activation_generation: int
    segment_order: int
    segment_id: UUID
    capture_epoch: int


@dataclass(frozen=True, slots=True)
class AudioSegmentSnapshot:
    identity: AudioSegmentIdentity
    settings: AudioSegmentSettingsSnapshot
    content_ranges: tuple[AudioCaptureSpan, ...]
    context_ranges: tuple[AudioCaptureSpan, ...]
    failed_ranges: tuple[AudioCaptureSpan, ...]
    content_sample_count: int
    context_sample_count: int
    failed_normalized_sample_count: int
    failed_source_sample_count: int
    prefix_context_sample_count: int
    synthetic_context_sample_count: int
    genuine_onset: bool
    state: Literal["open", "sealed", "terminal"]
    opened_at_monotonic_s: float
    sealed_at_monotonic_s: float | None
    seal_reason: str | None
    delivery_pause_s: float | None = None
    smart_turn_incomplete: bool = False
    delivery_failure_diagnostics: ErrorDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class AudioSegmentTerminalReceipt:
    identity: AudioSegmentIdentity
    outcome: SegmentTerminalOutcome
    segment: AudioSegmentSnapshot
    terminal_at_monotonic_s: float
    provider_epoch_id: str | None = None
    provider_turn_id: str | None = None
    native_request_id: str | None = None
    text_authority: Literal["authoritative", "degraded", "none"] = "none"
    failure_reason: str | None = None


@dataclass(slots=True)
class AudioRetentionBudget:
    capacity_bytes: int
    capacity_sample_equivalents: int
    _allocations: dict[int, tuple[object, int, int]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _used_bytes: int = field(default=0, init=False)
    _used_sample_equivalents: int = field(default=0, init=False)
    _high_water_bytes: int = field(default=0, init=False)
    _high_water_sample_equivalents: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.capacity_bytes <= 0 or self.capacity_sample_equivalents <= 0:
            raise ValueError("audio retention capacities must be positive")

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def used_sample_equivalents(self) -> int:
        return self._used_sample_equivalents

    @property
    def high_water_bytes(self) -> int:
        return self._high_water_bytes

    @property
    def high_water_sample_equivalents(self) -> int:
        return self._high_water_sample_equivalents

    def try_reserve(
        self,
        owner: object,
        byte_count: int,
        *,
        sample_equivalents: int,
    ) -> bool:
        if byte_count < 0 or sample_equivalents < 0:
            raise ValueError("audio retention reservation cannot be negative")
        owner_id = id(owner)
        existing = self._allocations.get(owner_id)
        if existing is not None:
            existing_owner, existing_bytes, existing_samples = existing
            if existing_owner is not owner:
                raise RuntimeError("audio retention allocation identity collision")
            if existing_bytes != byte_count or existing_samples != sample_equivalents:
                raise ValueError("audio retention allocation size changed")
            return True
        if (
            self._used_bytes + byte_count > self.capacity_bytes
            or self._used_sample_equivalents + sample_equivalents > self.capacity_sample_equivalents
        ):
            return False
        self._allocations[owner_id] = (owner, byte_count, sample_equivalents)
        self._used_bytes += byte_count
        self._used_sample_equivalents += sample_equivalents
        self._high_water_bytes = max(self._high_water_bytes, self._used_bytes)
        self._high_water_sample_equivalents = max(
            self._high_water_sample_equivalents,
            self._used_sample_equivalents,
        )
        return True

    def release(self, owner: object) -> None:
        owner_id = id(owner)
        existing = self._allocations.get(owner_id)
        if existing is None:
            return
        existing_owner, retained_bytes, retained_samples = existing
        if existing_owner is not owner:
            raise RuntimeError("audio retention allocation identity collision")
        self._allocations.pop(owner_id)
        self._used_bytes -= retained_bytes
        self._used_sample_equivalents -= retained_samples

    def allocation_for(self, owner: object) -> int:
        existing = self._allocations.get(id(owner))
        if existing is None:
            return 0
        existing_owner, retained_bytes, _retained_samples = existing
        return retained_bytes if existing_owner is owner else 0


SELF_RETAINED_AUDIO_CAPACITY_SAMPLE_EQUIVALENTS = 2_880_000
SELF_RETAINED_AUDIO_CAPACITY_BYTES = 11_520_000


@dataclass(frozen=True, slots=True)
class AudioRetentionBinding:
    budget: AudioRetentionBudget
    dispatcher_owner: object


@dataclass(frozen=True, slots=True)
class SegmentContinuation:
    segment_ids: tuple[UUID, ...]
    is_current: Callable[[], bool] = field(compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class OwnedVadEvent:
    event: object
    segment: AudioSegmentSnapshot
    retention: AudioRetentionBinding | None = None
    self_source: SelfSourceCapture | None = field(default=None, compare=False, repr=False)
    preview_attempt: int = 0
    preview_budget_ms: int = 0
    confirmed_preview_attempt: int = 0
    continuation: SegmentContinuation | None = None


@dataclass(frozen=True, slots=True)
class CaptureStreamInput:
    chunk: np.ndarray
    capture: tuple[AudioCaptureSpan, ...]
    boundary_reason: str | None = None
    speech_observed: bool = False
    pre_roll: np.ndarray | None = None
    pre_roll_capture: tuple[AudioCaptureSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class OwnedStreamInput:
    event: CaptureStreamInput
    ledger: PeerAudioSegmentLedger
    settings: AudioSegmentSettingsSnapshot
    activation_generation: int
    retention: AudioRetentionBinding | None = None
    is_current: Callable[[], bool] | None = None
    self_source: SelfSourceCapture | None = field(default=None, compare=False, repr=False)
    at_self_turn_boundary: bool = False


@dataclass(slots=True)
class _MutableSegment:
    identity: AudioSegmentIdentity
    settings: AudioSegmentSettingsSnapshot
    opened_at_monotonic_s: float
    genuine_onset: bool
    context_ranges: tuple[AudioCaptureSpan, ...]
    prefix_context_sample_count: int
    content_ranges: list[AudioCaptureSpan] = field(default_factory=list)
    failed_ranges: list[AudioCaptureSpan] = field(default_factory=list)
    synthetic_context_sample_count: int = 0
    sealed_at_monotonic_s: float | None = None
    seal_reason: str | None = None
    delivery_pause_s: float | None = None
    smart_turn_incomplete: bool = False
    terminal: AudioSegmentTerminalReceipt | None = None
    delivery_failure_diagnostics: ErrorDiagnostics | None = None


class PeerAudioSegmentLedger:
    _MAX_RETIRED_RECEIPTS = 4096
    _MAX_CLAIM_INTERVALS_PER_EPOCH = 64

    def __init__(
        self,
        *,
        activation_generation: int,
        settings: AudioSegmentSettingsSnapshot,
    ) -> None:
        self._activation_generation = activation_generation
        self._settings = settings
        self._next_order = 1
        self._next_retirement_order = 1
        self._open_segment_id: UUID | None = None
        self._segments: dict[UUID, _MutableSegment] = {}
        self._segment_ids_by_order: dict[int, UUID] = {}
        self._terminal_by_order: dict[int, AudioSegmentTerminalReceipt] = {}
        self._retired_receipts: OrderedDict[UUID, AudioSegmentTerminalReceipt] = OrderedDict()
        self._ready_terminal_receipts: list[AudioSegmentTerminalReceipt] = []
        self._claimed_ranges: dict[int, list[tuple[int, int]]] = {}

    def rebind(
        self,
        *,
        activation_generation: int,
        settings: AudioSegmentSettingsSnapshot,
    ) -> None:
        self._activation_generation = activation_generation
        self._settings = settings

    @property
    def settings(self) -> AudioSegmentSettingsSnapshot:
        return self._settings

    @property
    def current_open_segment_id(self) -> UUID | None:
        return self._open_segment_id

    @property
    def snapshots(self) -> tuple[AudioSegmentSnapshot, ...]:
        return tuple(
            self._snapshot(self._segments[self._segment_ids_by_order[order]])
            for order in sorted(self._segment_ids_by_order)
        )

    @property
    def terminal_receipts(self) -> tuple[AudioSegmentTerminalReceipt, ...]:
        receipts = [
            *self._retired_receipts.values(),
            *self._terminal_by_order.values(),
        ]
        return tuple(sorted(receipts, key=lambda item: item.identity.segment_order))

    @property
    def activation_generation(self) -> int:
        return self._activation_generation

    def take_ready_terminal_receipts(self) -> tuple[AudioSegmentTerminalReceipt, ...]:
        receipts = tuple(self._ready_terminal_receipts)
        self._ready_terminal_receipts.clear()
        return receipts

    def retain_delivery_failure(self, diagnostics: ErrorDiagnostics) -> bool:
        try:
            segment_id = UUID(diagnostics.turn_id)
        except TypeError, ValueError, AttributeError:
            return False
        segment = self._segments.get(segment_id)
        receipt = (
            segment.terminal if segment is not None else self._retired_receipts.get(segment_id)
        )
        identity = (
            segment.identity
            if segment is not None
            else (receipt.identity if receipt is not None else None)
        )
        if identity is None or diagnostics.generation != identity.activation_generation:
            return False
        previous = (
            segment.delivery_failure_diagnostics
            if segment is not None
            else receipt.segment.delivery_failure_diagnostics
        )
        if previous is not None:
            if previous.diagnostic_id == diagnostics.diagnostic_id or any(
                cause.diagnostic_id == diagnostics.diagnostic_id for cause in previous.causes
            ):
                return True
            diagnostics = replace(
                previous,
                causes=(*previous.causes[-15:], diagnostics),
                causes_truncated=previous.causes_truncated or len(previous.causes) >= 16,
            )
        if segment is not None:
            segment.delivery_failure_diagnostics = diagnostics
        if receipt is not None:
            receipt = replace(
                receipt, segment=replace(receipt.segment, delivery_failure_diagnostics=diagnostics)
            )
            if segment is not None:
                segment.terminal = receipt
                self._terminal_by_order[receipt.identity.segment_order] = receipt
            else:
                self._retired_receipts[segment_id] = receipt
            self._ready_terminal_receipts = [
                receipt if item.identity.segment_id == segment_id else item
                for item in self._ready_terminal_receipts
            ]
        return True

    def observe_vad_event(
        self,
        event: object,
        *,
        now_monotonic_s: float,
        delivery_pause_s: float | None = None,
        smart_turn_incomplete: bool = False,
    ) -> OwnedVadEvent:
        from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart

        if isinstance(event, SpeechStart):
            if self._open_segment_id is not None:
                raise RuntimeError("cannot open a segment while another segment is open")
            capture_epoch = self._capture_epoch(event.chunk_capture)
            identity = AudioSegmentIdentity(
                activation_generation=self._activation_generation,
                segment_order=self._next_order,
                segment_id=event.utterance_id,
                capture_epoch=capture_epoch,
            )
            self._next_order += 1
            segment = _MutableSegment(
                identity=identity,
                settings=self._settings,
                opened_at_monotonic_s=self._content_opened_at(
                    event.chunk_capture,
                    fallback=now_monotonic_s,
                ),
                genuine_onset=event.genuine_onset,
                context_ranges=tuple(event.pre_roll_capture),
                prefix_context_sample_count=sum(
                    span.normalized_sample_count for span in event.pre_roll_capture
                ),
            )
            self._segments[event.utterance_id] = segment
            self._segment_ids_by_order[identity.segment_order] = event.utterance_id
            self._open_segment_id = event.utterance_id
            self._append_content(segment, event.chunk_capture, int(event.chunk.size))
            return OwnedVadEvent(event=event, segment=self._snapshot(segment))

        if isinstance(event, SpeechChunk):
            segment = self._require_writable_segment(event.utterance_id)
            self._append_content(segment, event.chunk_capture, int(event.chunk.size))
            return OwnedVadEvent(event=event, segment=self._snapshot(segment))

        if isinstance(event, SpeechEnd):
            segment = self._require_writable_segment(event.utterance_id)
            segment.sealed_at_monotonic_s = now_monotonic_s
            segment.seal_reason = event.reason
            segment.delivery_pause_s = delivery_pause_s
            segment.smart_turn_incomplete = smart_turn_incomplete
            if self._open_segment_id == event.utterance_id:
                self._open_segment_id = None
            return OwnedVadEvent(event=event, segment=self._snapshot(segment))

        raise TypeError(f"unknown VAD event: {type(event)!r}")

    def claim_open_content_for_failure(
        self,
        ranges: tuple[AudioCaptureSpan, ...],
    ) -> None:
        segment_id = self._open_segment_id
        if segment_id is None:
            return
        segment = self._require_writable_segment(segment_id)
        for item in ranges:
            if item.normalized_sample_count:
                segment.failed_ranges.extend(self._claim_ranges((item,)))
            else:
                segment.failed_ranges.append(item)

    def terminalize(
        self,
        segment_id: UUID,
        *,
        outcome: SegmentTerminalOutcome,
        now_monotonic_s: float,
        provider_epoch_id: str | None = None,
        provider_turn_id: str | None = None,
        native_request_id: str | None = None,
        text_authority: Literal["authoritative", "degraded", "none"] = "none",
        failure_reason: str | None = None,
    ) -> AudioSegmentTerminalReceipt:
        retired = self._retired_receipts.get(segment_id)
        if retired is not None:
            return retired
        segment = self._require_segment(segment_id)
        if segment.terminal is not None:
            return segment.terminal
        if segment.sealed_at_monotonic_s is None:
            raise RuntimeError("cannot terminalize an open audio segment")
        return self._terminalize_sealed(
            segment,
            outcome=outcome,
            now_monotonic_s=now_monotonic_s,
            provider_epoch_id=provider_epoch_id,
            provider_turn_id=provider_turn_id,
            native_request_id=native_request_id,
            text_authority=text_authority,
            failure_reason=failure_reason,
        )

    def terminalize_for_failure(
        self,
        segment_id: UUID,
        *,
        now_monotonic_s: float,
        failure_reason: str,
        provider_epoch_id: str | None = None,
        provider_turn_id: str | None = None,
        text_authority: Literal["authoritative", "degraded", "none"] = "none",
        outcome: SegmentTerminalOutcome = "failed",
    ) -> AudioSegmentTerminalReceipt:
        retired = self._retired_receipts.get(segment_id)
        if retired is not None:
            return retired
        segment = self._require_segment(segment_id)
        if segment.terminal is not None:
            return segment.terminal
        if segment.sealed_at_monotonic_s is None:
            segment.sealed_at_monotonic_s = now_monotonic_s
            segment.seal_reason = failure_reason
            if self._open_segment_id == segment_id:
                self._open_segment_id = None
        return self._terminalize_sealed(
            segment,
            outcome=outcome,
            now_monotonic_s=now_monotonic_s,
            provider_epoch_id=provider_epoch_id,
            provider_turn_id=provider_turn_id,
            text_authority=text_authority,
            failure_reason=failure_reason,
        )

    def terminalize_open_for_source_loss(
        self,
        *,
        now_monotonic_s: float,
    ) -> AudioSegmentTerminalReceipt | None:
        segment_id = self._open_segment_id
        if segment_id is None:
            return None
        segment = self._require_writable_segment(segment_id)
        segment.sealed_at_monotonic_s = now_monotonic_s
        segment.seal_reason = "source_discontinuity"
        self._open_segment_id = None
        return self._terminalize_sealed(
            segment,
            outcome="failed",
            now_monotonic_s=now_monotonic_s,
            text_authority="none",
        )

    def cancel_unfinished(
        self, *, now_monotonic_s: float
    ) -> tuple[AudioSegmentTerminalReceipt, ...]:
        receipts: list[AudioSegmentTerminalReceipt] = []
        segment_ids = tuple(
            self._segment_ids_by_order[order] for order in sorted(self._segment_ids_by_order)
        )
        for segment_id in segment_ids:
            segment = self._segments.get(segment_id)
            if segment is None or segment.terminal is not None:
                continue
            if segment.sealed_at_monotonic_s is None:
                segment.sealed_at_monotonic_s = now_monotonic_s
                segment.seal_reason = "cancelled"
                if self._open_segment_id == segment_id:
                    self._open_segment_id = None
            receipts.append(
                self._terminalize_sealed(
                    segment,
                    outcome="cancelled",
                    now_monotonic_s=now_monotonic_s,
                )
            )
        return tuple(receipts)

    def fail_unresolved_after_drain(
        self,
        *,
        now_monotonic_s: float,
    ) -> tuple[AudioSegmentTerminalReceipt, ...]:
        receipts: list[AudioSegmentTerminalReceipt] = []
        segment_ids = tuple(
            self._segment_ids_by_order[order] for order in sorted(self._segment_ids_by_order)
        )
        for segment_id in segment_ids:
            segment = self._segments.get(segment_id)
            if segment is None or segment.terminal is not None:
                continue
            if segment.sealed_at_monotonic_s is None:
                raise RuntimeError("provider drain completed with an open audio segment")
            receipts.append(
                self._terminalize_sealed(
                    segment,
                    outcome="failed",
                    now_monotonic_s=now_monotonic_s,
                    text_authority="none",
                    failure_reason="provider_drain_without_scoped_terminal",
                )
            )
        return tuple(receipts)

    def _append_content(
        self,
        segment: _MutableSegment,
        ranges: tuple[AudioCaptureSpan, ...],
        delivered_sample_count: int,
    ) -> None:
        claimed = self._claim_ranges(ranges)
        self._extend_coalesced_ranges(segment.content_ranges, claimed)
        real_sample_count = sum(item.normalized_sample_count for item in ranges)
        segment.synthetic_context_sample_count += max(0, delivered_sample_count - real_sample_count)

    @staticmethod
    def _extend_coalesced_ranges(
        target: list[AudioCaptureSpan],
        incoming: list[AudioCaptureSpan],
    ) -> None:
        for item in incoming:
            if not target:
                target.append(item)
                continue
            previous = target[-1]
            contiguous = (
                item.discontinuity_before is None
                and previous.capture_epoch == item.capture_epoch
                and previous.source_sample_rate_hz == item.source_sample_rate_hz
                and previous.source_end_sample == item.source_start_sample
                and previous.normalized_sample_rate_hz == item.normalized_sample_rate_hz
                and previous.normalized_end_sample == item.normalized_start_sample
            )
            if not contiguous:
                target.append(item)
                continue
            target[-1] = replace(
                previous,
                source_end_sample=item.source_end_sample,
                source_end_monotonic_s=item.source_end_monotonic_s,
                normalized_end_sample=item.normalized_end_sample,
            )

    def _claim_ranges(
        self,
        ranges: tuple[AudioCaptureSpan, ...],
    ) -> list[AudioCaptureSpan]:
        claimed: list[AudioCaptureSpan] = []
        for item in ranges:
            self._prune_claimed_epochs(item.capture_epoch)
            start = item.normalized_start_sample
            end = item.normalized_end_sample
            if start is None or end is None or end <= start:
                continue
            prior = self._claimed_ranges.setdefault(item.capture_epoch, [])
            first = bisect_left(prior, start, key=itemgetter(1))
            stop = first
            cursor = start
            while stop < len(prior):
                prior_start, prior_end = prior[stop]
                if prior_start > end:
                    break
                if cursor < prior_start:
                    claimed.append(item.slice_normalized(cursor, prior_start))
                cursor = max(cursor, prior_end)
                stop += 1
            if cursor < end:
                claimed.append(item.slice_normalized(cursor, end))

            if first == stop:
                prior.insert(first, (start, end))
                if len(prior) > self._MAX_CLAIM_INTERVALS_PER_EPOCH:
                    del prior[0]
            else:
                prior[first:stop] = [(min(start, prior[first][0]), max(end, prior[stop - 1][1]))]
        return claimed

    @staticmethod
    def _capture_epoch(ranges: tuple[AudioCaptureSpan, ...]) -> int:
        return ranges[0].capture_epoch if ranges else 0

    @staticmethod
    def _content_opened_at(
        ranges: tuple[AudioCaptureSpan, ...],
        *,
        fallback: float,
    ) -> float:
        return ranges[0].source_start_monotonic_s if ranges else fallback

    def contains_segment(self, segment_id: UUID) -> bool:
        return segment_id in self._segments or segment_id in self._retired_receipts

    def segment_snapshot(self, segment_id: UUID) -> AudioSegmentSnapshot | None:
        segment = self._segments.get(segment_id)
        if segment is not None:
            if segment.terminal is None:
                return self._snapshot(segment)
            return segment.terminal.segment
        receipt = self._retired_receipts.get(segment_id)
        return receipt.segment if receipt is not None else None

    def terminal_receipt(self, segment_id: UUID) -> AudioSegmentTerminalReceipt | None:
        segment = self._segments.get(segment_id)
        return segment.terminal if segment is not None else self._retired_receipts.get(segment_id)

    def is_segment_terminal(self, segment_id: UUID) -> bool:
        return self.terminal_receipt(segment_id) is not None

    def _terminalize_sealed(
        self,
        segment: _MutableSegment,
        *,
        outcome: SegmentTerminalOutcome,
        now_monotonic_s: float,
        provider_epoch_id: str | None = None,
        provider_turn_id: str | None = None,
        native_request_id: str | None = None,
        text_authority: Literal["authoritative", "degraded", "none"] = "none",
        failure_reason: str | None = None,
    ) -> AudioSegmentTerminalReceipt:
        if outcome == "empty" and text_authority != "authoritative":
            raise ValueError("empty terminal outcome requires authoritative provider completion")
        receipt = AudioSegmentTerminalReceipt(
            identity=segment.identity,
            outcome=outcome,
            segment=self._snapshot(segment, terminal=True),
            terminal_at_monotonic_s=now_monotonic_s,
            provider_epoch_id=provider_epoch_id,
            provider_turn_id=provider_turn_id,
            native_request_id=native_request_id,
            text_authority=text_authority,
            failure_reason=failure_reason,
        )
        segment.terminal = receipt
        self._terminal_by_order[segment.identity.segment_order] = receipt
        self._retire_ready_terminal_receipts()
        return receipt

    def _retire_ready_terminal_receipts(self) -> None:
        while self._next_retirement_order in self._terminal_by_order:
            order = self._next_retirement_order
            receipt = self._terminal_by_order.pop(order)
            self._next_retirement_order += 1
            segment_id = self._segment_ids_by_order.pop(order)
            self._segments.pop(segment_id, None)
            self._retired_receipts[segment_id] = receipt
            self._ready_terminal_receipts.append(receipt)
            self._retired_receipts.move_to_end(segment_id)
            while len(self._retired_receipts) > self._MAX_RETIRED_RECEIPTS:
                self._retired_receipts.popitem(last=False)

    def _require_writable_segment(self, segment_id: UUID) -> _MutableSegment:
        segment = self._require_segment(segment_id)
        if segment.terminal is not None:
            raise RuntimeError("cannot mutate a terminal audio segment")
        if segment.sealed_at_monotonic_s is not None:
            raise RuntimeError("cannot mutate a sealed audio segment")
        return segment

    def _require_segment(self, segment_id: UUID) -> _MutableSegment:
        segment = self._segments.get(segment_id)
        if segment is None:
            if segment_id in self._retired_receipts:
                raise RuntimeError("cannot mutate a terminal audio segment")
            raise KeyError(f"unknown segment: {segment_id}")
        return segment

    def _prune_claimed_epochs(self, current_epoch: int) -> None:
        for capture_epoch in tuple(self._claimed_ranges):
            if capture_epoch != current_epoch:
                self._claimed_ranges.pop(capture_epoch, None)

    @staticmethod
    def _snapshot(
        segment: _MutableSegment,
        *,
        terminal: bool = False,
    ) -> AudioSegmentSnapshot:
        content_ranges = tuple(segment.content_ranges)
        failed_ranges = tuple(segment.failed_ranges)
        content_sample_count = sum(item.normalized_sample_count for item in content_ranges)
        failed_normalized_sample_count = sum(item.normalized_sample_count for item in failed_ranges)
        failed_source_sample_count = sum(item.source_sample_count for item in failed_ranges)
        if terminal or segment.terminal is not None:
            state: Literal["open", "sealed", "terminal"] = "terminal"
        elif segment.sealed_at_monotonic_s is not None:
            state = "sealed"
        else:
            state = "open"
        return AudioSegmentSnapshot(
            identity=segment.identity,
            settings=segment.settings,
            content_ranges=content_ranges,
            failed_ranges=failed_ranges,
            context_ranges=segment.context_ranges,
            content_sample_count=content_sample_count,
            failed_normalized_sample_count=failed_normalized_sample_count,
            failed_source_sample_count=failed_source_sample_count,
            context_sample_count=(
                segment.prefix_context_sample_count + segment.synthetic_context_sample_count
            ),
            prefix_context_sample_count=segment.prefix_context_sample_count,
            synthetic_context_sample_count=segment.synthetic_context_sample_count,
            genuine_onset=segment.genuine_onset,
            state=state,
            opened_at_monotonic_s=segment.opened_at_monotonic_s,
            sealed_at_monotonic_s=segment.sealed_at_monotonic_s,
            seal_reason=segment.seal_reason,
            delivery_pause_s=segment.delivery_pause_s,
            smart_turn_incomplete=segment.smart_turn_incomplete,
            delivery_failure_diagnostics=segment.delivery_failure_diagnostics,
        )


__all__ = [
    "AudioRetentionBinding",
    "AudioRetentionBudget",
    "AudioSegmentIdentity",
    "AudioSegmentSettingsSnapshot",
    "AudioSegmentSnapshot",
    "AudioSegmentTerminalReceipt",
    "CaptureStreamInput",
    "OwnedVadEvent",
    "OwnedStreamInput",
    "PeerAudioSegmentLedger",
    "SELF_RETAINED_AUDIO_CAPACITY_BYTES",
    "SELF_RETAINED_AUDIO_CAPACITY_SAMPLE_EQUIVALENTS",
    "SegmentTerminalOutcome",
]
