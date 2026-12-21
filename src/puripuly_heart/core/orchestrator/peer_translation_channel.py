from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from uuid import UUID

from puripuly_heart.config.provider_values import is_cloud_final_stt_provider
from puripuly_heart.core.audio.listen_delivery import ListenDeliveryController
from puripuly_heart.core.audio.ownership import (
    AudioSegmentIdentity,
    AudioSegmentSnapshot,
    AudioSegmentTerminalReceipt,
    OwnedStreamInput,
    OwnedVadEvent,
)
from puripuly_heart.core.clock import Clock, SystemClock
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    LocalASRProviderRuntimePort,
)
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_OFFLINE_PROVIDERS
from puripuly_heart.core.orchestrator.channel_runtime import (
    ChannelRuntime,
)
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigSnapshot,
    TranslationRuntimeConfigSnapshotPort,
)
from puripuly_heart.core.orchestrator.peer_caption import PeerCaptionOwner
from puripuly_heart.core.orchestrator.translation_diagnostics import (
    LatencyInheritanceDiagnostic,
    LatencyStageDiagnostic,
    RuntimeDiagnostic,
    SttEventLoopFailureDiagnostic,
    TranslationLatencyDiagnosticsOwner,
)
from puripuly_heart.core.orchestrator.translation_output_projection import (
    TranslationOutputProjectionOwner,
    TranslationResultProjectionReceipt,
    TranslationUiMessage,
)
from puripuly_heart.core.orchestrator.translation_request import (
    PreparedTranslationRequest,
    TranslationProcessRequest,
    TranslationRequestPort,
)
from puripuly_heart.core.orchestrator.translation_turn import (
    TranslationOutputSubmission,
    TranslationTurnChild,
    TranslationTurnKind,
    TranslationTurnLifecycleOwner,
    TranslationTurnOutcome,
    TranslationTurnProcessResult,
    TranslationTurnRequest,
)
from puripuly_heart.core.peer_sharing.contracts import SourceUnit
from puripuly_heart.core.speaker_identity import PeerSpeakerIdentityAllocator
from puripuly_heart.core.stt.backend import (
    STTFinalSpeakerRevision,
    STTNativeSegmentRef,
    STTNativeSpeakerMerge,
    STTProviderEpochEnded,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTRecognitionPreviewDeadline,
    STTRecognitionUnit,
    STTRecognitionUnitTerminal,
)
from puripuly_heart.core.stt.recognition_units import recognition_transcript
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from puripuly_heart.domain.events import (
    STTErrorEvent,
    STTFinalEvent,
    STTPartialEvent,
    STTSessionStateEvent,
    UIEventType,
)
from puripuly_heart.domain.models import (
    ChannelId,
    FinalSpeakerRun,
    Transcript,
    Translation,
)
from puripuly_heart.domain.recognition import RecognitionStreamIdentity

_LOCAL_PREVIEW_SECONDS = 5


@dataclass(slots=True)
class PeerTranslationChannelOwner:
    runtime: ChannelRuntime = field(repr=False)
    config_snapshot: TranslationRuntimeConfigSnapshotPort = field(repr=False)
    translation_turns: TranslationTurnLifecycleOwner = field(repr=False)
    local_asr_runtime: LocalASRProviderRuntimePort = field(repr=False)
    translation_requests: TranslationRequestPort = field(repr=False)
    output_projection: TranslationOutputProjectionOwner = field(repr=False)
    diagnostics: TranslationLatencyDiagnosticsOwner = field(repr=False)
    clock: Clock = field(default_factory=SystemClock)
    _peer_turn_parent_ids: dict[UUID, UUID] = field(default_factory=dict)
    _peer_parent_turn_ids: dict[UUID, set[UUID]] = field(default_factory=dict)
    _peer_completed_turn_ids: set[UUID] = field(default_factory=set)
    _peer_parent_speech_end_times: dict[UUID, float] = field(default_factory=dict)
    _peer_translation_parent_ids: set[UUID] = field(default_factory=set)
    _prepared_requests: dict[UUID, PreparedTranslationRequest] = field(default_factory=dict)
    _speaker_identities: PeerSpeakerIdentityAllocator = field(
        default_factory=PeerSpeakerIdentityAllocator
    )
    _publication_order_by_generation: dict[int, int] = field(default_factory=dict)
    _unit_publication_order_by_generation: dict[int, int] = field(default_factory=dict)
    _turn_order_offset_by_generation: dict[int, int] = field(default_factory=dict)
    _turn_order_offsets: OrderedDict[tuple[int, str], int] = field(default_factory=OrderedDict)
    _retired_local_vad_ids: OrderedDict[UUID, None] = field(default_factory=OrderedDict)
    _accepting_events: bool = field(init=False, default=True)
    _obsolete_room_generation: int = field(init=False, default=-1)
    mixed_audio_blocked: Callable[[], bool] | None = None
    _local_preview_segment: AudioSegmentIdentity | None = field(init=False, default=None)
    cloud_captions: PeerCaptionOwner = field(init=False)
    _cloud_final_scopes: dict[
        UUID,
        tuple[str, tuple[object, ...], AudioSegmentSnapshot | None, STTNativeSegmentRef | None],
    ] = field(default_factory=dict)
    _native_caption_orders: dict[UUID, tuple[RecognitionStreamIdentity, int]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if self.runtime.channel != "peer":
            raise ValueError("Peer translation owner requires the Peer channel runtime")
        self.cloud_captions = PeerCaptionOwner(
            self.runtime,
            self.translation_requests,
            self.output_projection,
            self.clock,
            speaker_identities=self._speaker_identities,
            speaker_diarization=self._speaker_diarization,
        )

    def _speaker_diarization(self, provider_id: str) -> bool:
        channel = self.local_asr_runtime.snapshot.channel_for("peer")
        return channel.provider_id == provider_id and channel.speaker_diarization

    @property
    def accepting_events(self) -> bool:
        return self._accepting_events

    def set_clock(self, clock: Clock) -> None:
        self.clock = clock
        self.cloud_captions.clock = clock

    async def open_ingress(self) -> None:
        self._accepting_events = True

    async def close_ingress(self) -> None:
        self._accepting_events = False
        self._local_preview_segment = None
        await self.cloud_captions.drain()

    async def close(self) -> None:
        self._accepting_events = False
        await self.cloud_captions.reset()
        self._cloud_final_scopes.clear()
        self._native_caption_orders.clear()
        await self.translation_turns.cancel_pending(channel="peer")
        await self.runtime.reset_runtime_state()
        self._prepared_requests.clear()
        self._speaker_identities.reset()
        self._clear_peer_logical_turn_state()
        self._retired_local_vad_ids.clear()
        self._publication_order_by_generation.clear()
        self._unit_publication_order_by_generation.clear()
        self._turn_order_offset_by_generation.clear()
        self._turn_order_offsets.clear()
        self.diagnostics.clear_latency_state(channel="peer")

    def translation_runtime_config_snapshot(self) -> TranslationRuntimeConfigSnapshot:
        return self.config_snapshot()

    def _emit_basic(
        self,
        message: str,
        *args: object,
        level: int = logging.INFO,
        fallback_level: int | None = None,
    ) -> None:
        self.diagnostics.emit(
            RuntimeDiagnostic(
                message=message,
                args=args,
                level=level,
                fallback_level=fallback_level,
            )
        )

    def _record_latency_stage(
        self,
        *,
        channel: ChannelId,
        utterance_id: UUID,
        stage: str,
        timestamp: float | None = None,
        overwrite: bool = True,
        publish_now: bool = True,
    ) -> None:
        self.diagnostics.record_latency_stage(
            LatencyStageDiagnostic(
                channel=channel,
                utterance_id=utterance_id,
                stage=stage,
                timestamp=timestamp,
                overwrite=overwrite,
                publish_now=publish_now,
            )
        )

    def _inherit_latency_for_output(
        self,
        *,
        channel: ChannelId,
        output_utterance_id: UUID,
        source_utterance_ids: list[UUID],
    ) -> None:
        self.diagnostics.inherit_latency(
            LatencyInheritanceDiagnostic(
                channel=channel,
                output_utterance_id=output_utterance_id,
                source_utterance_ids=tuple(source_utterance_ids),
            )
        )

    def _clear_latency_timeline(self, *, channel: ChannelId, utterance_id: UUID) -> None:
        self.diagnostics.clear_latency_timeline(channel, utterance_id)

    def _clear_latency_state(self, *, channel: ChannelId | None = None) -> None:
        self.diagnostics.clear_latency_state(channel)

    def _clear_runtime_latency_bookkeeping(self, *, channel: ChannelId, utterance_id: UUID) -> None:
        if channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer channel")
        self.runtime.utterance_start_times.pop(utterance_id, None)
        self.runtime.speech_ended_ids.discard(utterance_id)

    def _finalize_latency_timeline(self, *, channel: ChannelId, utterance_id: UUID) -> None:
        self._clear_runtime_latency_bookkeeping(channel=channel, utterance_id=utterance_id)
        self._clear_latency_timeline(channel=channel, utterance_id=utterance_id)

    def _clear_peer_logical_turn_state(self) -> None:
        self._local_preview_segment = None
        self._peer_turn_parent_ids.clear()
        self._peer_parent_turn_ids.clear()
        self._peer_completed_turn_ids.clear()
        self._peer_parent_speech_end_times.clear()
        self._speaker_identities.reset()
        self._peer_translation_parent_ids.clear()

    def _peer_parent_speech_end_time(self, parent_utterance_id: UUID) -> float | None:
        parent_end_time = self.runtime.utterance_start_times.get(parent_utterance_id)
        if parent_end_time is not None:
            return parent_end_time
        return self._peer_parent_speech_end_times.get(parent_utterance_id)

    def _peer_parent_speech_ended(self, parent_utterance_id: UUID) -> bool:
        return (
            parent_utterance_id in self.runtime.speech_ended_ids
            or parent_utterance_id in self._peer_parent_speech_end_times
        )

    def _register_peer_logical_turn(
        self,
        *,
        parent_utterance_id: UUID,
        peer_turn_id: UUID,
    ) -> None:
        self._peer_turn_parent_ids[peer_turn_id] = parent_utterance_id
        self._peer_parent_turn_ids.setdefault(parent_utterance_id, set()).add(peer_turn_id)
        self._inherit_peer_parent_vad_bookkeeping(
            parent_utterance_id=parent_utterance_id,
            peer_turn_id=peer_turn_id,
        )

    def _inherit_peer_parent_vad_bookkeeping(
        self,
        *,
        parent_utterance_id: UUID,
        peer_turn_id: UUID,
    ) -> None:
        runtime = self.runtime
        parent_end_time = self._peer_parent_speech_end_time(parent_utterance_id)
        if parent_end_time is not None:
            runtime.utterance_start_times[peer_turn_id] = parent_end_time
            self._record_latency_stage(
                channel="peer",
                utterance_id=peer_turn_id,
                stage="speech_end",
                timestamp=parent_end_time,
                overwrite=False,
            )
        if self._peer_parent_speech_ended(parent_utterance_id):
            runtime.speech_ended_ids.add(peer_turn_id)
        self._inherit_latency_for_output(
            channel="peer",
            output_utterance_id=peer_turn_id,
            source_utterance_ids=[parent_utterance_id],
        )

    def _clear_peer_parent_vad_bookkeeping(
        self,
        parent_utterance_id: UUID,
        *,
        preserve_parent_speech_end_time: bool = False,
    ) -> None:
        peer_turn_ids = self._peer_parent_turn_ids.pop(parent_utterance_id, set())
        for peer_turn_id in peer_turn_ids:
            self._peer_turn_parent_ids.pop(peer_turn_id, None)
            self._peer_completed_turn_ids.discard(peer_turn_id)
        self.runtime.utterance_start_times.pop(parent_utterance_id, None)
        self.runtime.speech_ended_ids.discard(parent_utterance_id)
        if not preserve_parent_speech_end_time:
            self._peer_parent_speech_end_times.pop(parent_utterance_id, None)
        self._clear_latency_timeline(channel="peer", utterance_id=parent_utterance_id)

    def _maybe_clear_completed_peer_parent(
        self,
        parent_utterance_id: UUID,
        *,
        preserve_parent_speech_end_time: bool = False,
    ) -> None:
        peer_turn_ids = self._peer_parent_turn_ids.get(parent_utterance_id)
        if not peer_turn_ids:
            self._clear_peer_parent_vad_bookkeeping(
                parent_utterance_id,
                preserve_parent_speech_end_time=preserve_parent_speech_end_time,
            )
            return
        if not self._peer_parent_speech_ended(parent_utterance_id):
            return
        if peer_turn_ids.issubset(self._peer_completed_turn_ids):
            self._clear_peer_parent_vad_bookkeeping(
                parent_utterance_id,
                preserve_parent_speech_end_time=preserve_parent_speech_end_time,
            )

    def _complete_peer_logical_turn(
        self,
        peer_turn_id: UUID,
        *,
        preserve_parent_speech_end_time: bool = False,
    ) -> None:
        parent_utterance_id = self._peer_turn_parent_ids.get(peer_turn_id)
        if parent_utterance_id is None:
            return
        self._peer_completed_turn_ids.add(peer_turn_id)
        self._maybe_clear_completed_peer_parent(
            parent_utterance_id,
            preserve_parent_speech_end_time=preserve_parent_speech_end_time,
        )

    def release_input_segment(self, segment_id: UUID) -> None:
        self._clear_peer_parent_vad_bookkeeping(segment_id)
        self._retired_local_vad_ids[segment_id] = None
        self._retired_local_vad_ids.move_to_end(segment_id)
        if len(self._retired_local_vad_ids) > 4096:
            self._retired_local_vad_ids.popitem(last=False)

    def _emit_stt_event_loop_failure(
        self,
        exc: Exception,
        *,
        provider: object | None = None,
        channel: ChannelId = "peer",
    ) -> None:
        self.diagnostics.record_stt_event_loop_failure(
            SttEventLoopFailureDiagnostic(
                exception=exc,
                provider=provider,
                default_channel=channel,
            )
        )

    async def reset_provider_channel(self, channel: ChannelId) -> None:
        if channel != "peer":
            raise ValueError("Peer translation owner cannot reset a non-Peer channel")
        await self.translation_turns.cancel_pending(channel="peer")
        await self.cloud_captions.reset()
        self._cloud_final_scopes.clear()
        self._native_caption_orders.clear()
        await self.runtime.reset_runtime_state()
        self._clear_peer_logical_turn_state()
        self._retired_local_vad_ids.clear()
        self._clear_latency_state(channel="peer")

    async def observe_source_activity(
        self,
        *,
        speech_observed: bool,
        observed_at_monotonic_s: float,
    ) -> None:
        self._require_ingress()
        await self.local_asr_runtime.observe_source_activity(
            "peer",
            speech_observed=speech_observed,
            observed_at_monotonic_s=observed_at_monotonic_s,
        )

    async def observe_pending_source_work(self, *, pending: bool) -> None:
        self._require_ingress()
        await self.local_asr_runtime.observe_pending_source_work("peer", pending=pending)

    async def handle_stream_input(self, owned: OwnedStreamInput) -> None:
        self._require_ingress()
        await self.local_asr_runtime.handle_stream_input("peer", owned)

    def cutoff_sharing_room(self, retired_generation: int | None) -> None:
        if retired_generation is not None:
            self._obsolete_room_generation = max(self._obsolete_room_generation, retired_generation)
        self.cloud_captions.cutoff_room()
        self.runtime.clear_context()

    def _room_retired(self, generation: int | None) -> bool:
        return generation is not None and generation <= self._obsolete_room_generation

    async def handle_shared_original(
        self,
        unit: SourceUnit,
        *,
        identity: UUID,
        speaker: str,
        palette_index: int | None,
        room: str,
        scope: tuple[object, ...],
        generation: int,
    ) -> None:
        if unit.stage == "preview" and not self.cloud_captions.can_preview_shared():
            return
        order = self.cloud_captions.shared_preview_order(identity)
        if order is None:
            order = self._allocate_publication_order(generation)
        if not self.output_projection.output_runtime.peer_publication_is_authorized(
            generation, order
        ):
            return
        self._unit_publication_order_by_generation = {
            generation: self._publication_order_by_generation[generation]
        }
        # A parked recognizer can keep the same provider epoch. Its next fresh
        # segment must start after any originals admitted during that pause.
        self._turn_order_offsets.clear()
        run = FinalSpeakerRun(
            unit.text, speaker, room, source="peer_sharing", attribution_state="identified"
        )
        config = self.translation_runtime_config_snapshot()
        if unit.stage == "preview":
            self.cloud_captions.preview_shared(
                identity,
                run,
                palette_index=palette_index,
                generation=generation,
                order=order,
                scope=scope,
                config=config,
            )
            return
        transcript = Transcript(
            identity,
            unit.text,
            True,
            self.clock.now(),
            "peer",
            final_speaker_runs=(run,),
            publication_generation=generation,
            source_order=order,
        )
        await self.cloud_captions.shared_final(
            transcript, unit=unit, palette_index=palette_index, scope=scope, config=config
        )

    def _allocate_publication_order(
        self,
        activation_generation: int,
        *,
        source_order: int | None = None,
    ) -> int:
        order = max(
            self._publication_order_by_generation.get(activation_generation, 0) + 1,
            source_order or 1,
        )
        self._publication_order_by_generation = {activation_generation: order}
        return order

    def _turn_publication_order(
        self,
        activation_generation: int,
        provider_epoch_id: str,
        segment_order: int,
    ) -> int:
        key = (activation_generation, provider_epoch_id)
        offset = self._turn_order_offsets.get(key)
        if offset is None:
            offset = max(
                self._turn_order_offset_by_generation.get(activation_generation, 0),
                self._unit_publication_order_by_generation.get(activation_generation, 0)
                + 1
                - segment_order,
            )
            self._turn_order_offset_by_generation = {activation_generation: offset}
            self._turn_order_offsets[key] = offset
            while len(self._turn_order_offsets) > 64:
                self._turn_order_offsets.popitem(last=False)
        return segment_order + offset

    async def handle_peer_owned_vad_event(self, owned: object) -> None:
        if not isinstance(owned, OwnedVadEvent):
            raise TypeError("peer owned VAD event must use OwnedVadEvent")
        self._record_peer_owned_vad_event(owned)
        if isinstance(owned.event, SpeechEnd):
            if self._local_preview_segment == owned.segment.identity:
                self._local_preview_segment = None
        elif budget_ms := self._local_preview_budget_ms(owned):
            self._local_preview_segment = owned.segment.identity
            owned = replace(owned, preview_attempt=1, preview_budget_ms=budget_ms)
        await self.local_asr_runtime.handle_owned_vad_event("peer", owned)
        if isinstance(owned.event, SpeechEnd):
            await self.local_asr_runtime.commit_handoff("peer")

    def _local_preview_budget_ms(self, owned: OwnedVadEvent) -> int:
        segment = owned.segment
        rate = segment.settings.target_sample_rate_hz
        threshold = _LOCAL_PREVIEW_SECONDS * rate
        count = segment.content_sample_count
        if not (
            threshold <= count < ListenDeliveryController.HARD_LIMIT_S * rate
            and isinstance(owned.event, SpeechStart | SpeechChunk)
            and count - owned.event.chunk.size < threshold
            and (isinstance(owned.event, SpeechStart) or owned.event.speech_observed)
            and segment.settings.provider_id in LOCAL_OFFLINE_PROVIDERS
            and self.output_projection.output_runtime.peer_publication_is_authorized(
                segment.identity.activation_generation, segment.identity.segment_order
            )
            and self.cloud_captions.can_preview_local()
        ):
            return 0
        age_s = max(count / rate, self.clock.now() - segment.opened_at_monotonic_s)
        return max(0, int((ListenDeliveryController.HARD_LIMIT_S - age_s) * 1000))

    def _record_peer_owned_vad_event(self, owned: OwnedVadEvent) -> None:
        self._require_ingress()
        event = owned.event
        if (
            not isinstance(event, SpeechEnd)
            or event.utterance_id in self._retired_local_vad_ids
            or self.translation_turns.is_parent_closed(event.utterance_id)
        ):
            return
        speech_end_at = owned.segment.sealed_at_monotonic_s
        if speech_end_at is None:
            raise ValueError("peer owned SpeechEnd must carry a sealed segment")
        source_end_at = (
            owned.segment.content_ranges[-1].source_end_monotonic_s
            if owned.segment.content_ranges
            else speech_end_at
        )
        self._record_latency_stage(
            channel="peer",
            utterance_id=event.utterance_id,
            stage="last_speech",
            timestamp=source_end_at - event.trailing_silence_ms / 1000.0,
            publish_now=False,
        )
        self.runtime.utterance_start_times[event.utterance_id] = speech_end_at
        self.runtime.speech_ended_ids.add(event.utterance_id)
        self._peer_parent_speech_end_times[event.utterance_id] = speech_end_at
        self._record_latency_stage(
            channel="peer",
            utterance_id=event.utterance_id,
            stage="speech_end",
            timestamp=speech_end_at,
        )
        for peer_turn_id in tuple(self._peer_parent_turn_ids.get(event.utterance_id, set())):
            if peer_turn_id in self._peer_completed_turn_ids:
                continue
            self._inherit_peer_parent_vad_bookkeeping(
                parent_utterance_id=event.utterance_id,
                peer_turn_id=peer_turn_id,
            )
        if event.utterance_id in self._peer_parent_turn_ids:
            self._maybe_clear_completed_peer_parent(event.utterance_id)

    async def handle_recognition_unit(self, unit: STTRecognitionUnit) -> None:
        self._require_ingress()
        stream = unit.identity.stream
        if stream.channel != "peer":
            raise ValueError("Peer translation owner received non-Peer recognition unit")
        if not unit.is_final and self.cloud_captions.is_completed(unit.identity.unit_id):
            return
        self.diagnostics.record_recognition_latency(unit)
        remembered = self._native_caption_orders.pop(unit.identity.unit_id, None)
        if remembered is None and not unit.is_final and not unit.text.strip():
            return
        provider_id = stream.recognizer_id or (
            str(stream.settings_scope[0]) if stream.settings_scope else ""
        )
        if not unit.is_final and not self._cloud_captions_accept(provider_id):
            if remembered is not None:
                self._native_caption_orders[unit.identity.unit_id] = remembered
            return
        if remembered is None:
            order = self._allocate_publication_order(stream.activation_generation)
            self._unit_publication_order_by_generation = {stream.activation_generation: order}
        else:
            order = remembered[1]
        if not unit.is_final:
            self._native_caption_orders[unit.identity.unit_id] = (stream, order)
            await self.cloud_captions.partial(
                Transcript(
                    unit.identity.unit_id,
                    unit.text,
                    False,
                    created_at=unit.observed_at,
                    channel="peer",
                    publication_generation=stream.activation_generation,
                    source_order=order,
                ),
                provider_id=provider_id,
                scope=(
                    stream.activation_generation,
                    stream.capture_epoch,
                    stream.provider_epoch_id,
                ),
                config=self.translation_runtime_config_snapshot(),
            )
            return
        transcript = recognition_transcript(
            unit,
            created_at=self.clock.now(),
            publication_order=order,
        )
        self._cloud_final_scopes[transcript.utterance_id] = (
            provider_id,
            (stream.activation_generation, stream.capture_epoch, stream.provider_epoch_id),
            None,
            None,
        )
        await self.handle_stt_event(
            STTFinalEvent(utterance_id=transcript.utterance_id, transcript=transcript)
        )

    async def handle_recognition_preview_deadline(
        self, event: STTRecognitionPreviewDeadline
    ) -> None:
        stream = event.stream
        provider_id = stream.recognizer_id or (
            str(stream.settings_scope[0]) if stream.settings_scope else ""
        )
        if (
            not self._accepting_events
            or stream.channel != "peer"
            or provider_id != "gemini_transcribe"
        ):
            return
        remembered = self._native_caption_orders.get(event.unit_id)
        if remembered is not None and remembered[0] != stream:
            return
        await self.cloud_captions.set_preview_deadline(
            event.unit_id,
            scope=(stream.activation_generation, stream.capture_epoch, stream.provider_epoch_id),
            expires_at_s=event.expires_at_s,
        )

    async def handle_recognition_unit_terminal(self, event: STTRecognitionUnitTerminal) -> None:
        if event.unit.identity.stream.channel != "peer":
            raise ValueError("Peer translation owner received non-Peer recognition unit")
        if event.outcome == "final" and event.unit.text:
            await self.handle_recognition_unit(event.unit)
            return
        self._native_caption_orders.pop(event.unit.identity.unit_id, None)
        await self.cloud_captions.retire(event.unit.identity.unit_id)

    async def handle_provider_epoch_ended(self, event: STTProviderEpochEnded) -> None:
        for unit_id, (stream, _order) in tuple(self._native_caption_orders.items()):
            if stream.provider_epoch_id == event.provider_epoch_id:
                self._native_caption_orders.pop(unit_id, None)
        await self.cloud_captions.retire_epoch(event.provider_epoch_id)

    async def handle_speaker_evidence(
        self,
        revisions: tuple[STTFinalSpeakerRevision, ...],
        *,
        is_current: Callable[[], bool] | None,
        speaker_merge: STTNativeSpeakerMerge | None,
    ) -> None:
        if not self._accepting_events:
            return
        await self.cloud_captions.speaker_evidence(
            revisions, is_current=is_current, speaker_merge=speaker_merge
        )

    async def handle_provider_turn_terminal(
        self,
        receipt: AudioSegmentTerminalReceipt,
        terminal: STTProviderTurnTerminal,
    ) -> STTFinalEvent | None:
        self._require_ingress()
        if receipt.identity != terminal.identity.segment:
            raise ValueError("provider terminal receipt identity mismatch")
        if terminal.is_current is not None and not terminal.is_current():
            await self.cloud_captions.retire(receipt.identity.segment_id)
            return None
        if terminal.outcome not in {"final", "degraded"} or not terminal.text:
            await self.cloud_captions.retire(receipt.identity.segment_id)
            self.diagnostics.emit(
                RuntimeDiagnostic(
                    message=(
                        "[Pipeline] turn_result channel=peer utterance_id=%s "
                        "origin=peer recognition=%s provider_epoch=%s provider_turn=%s "
                        "cause=%s"
                    ),
                    args=(
                        receipt.identity.segment_id,
                        terminal.outcome,
                        receipt.provider_epoch_id or "none",
                        receipt.provider_turn_id or "none",
                        terminal.failure_reason or receipt.failure_reason or terminal.outcome,
                    ),
                    level=(logging.ERROR if terminal.outcome == "failed" else logging.INFO),
                    diagnostic_only=True,
                )
            )
            return None
        transcript = Transcript(
            utterance_id=receipt.identity.segment_id,
            text=terminal.text,
            is_final=True,
            created_at=self.clock.now(),
            channel="peer",
            final_language_runs=terminal.final_language_runs,
            reading_context=replace(
                receipt.segment.settings.reading_context,
                detected_language=terminal.reading_detected_language,
            ),
            final_speaker_runs=terminal.final_speaker_runs,
            recognition_origins=terminal.recognition_origins,
            publication_generation=receipt.identity.activation_generation,
            source_order=self._allocate_publication_order(
                receipt.identity.activation_generation,
                source_order=self._turn_publication_order(
                    receipt.identity.activation_generation,
                    terminal.identity.provider_epoch_id,
                    receipt.identity.segment_order,
                ),
            ),
        )
        event = STTFinalEvent(
            utterance_id=receipt.identity.segment_id,
            transcript=transcript,
        )
        self._cloud_final_scopes[transcript.utterance_id] = (
            terminal.identity.recognizer_id or receipt.segment.settings.provider_id,
            (
                receipt.identity.activation_generation,
                receipt.identity.capture_epoch,
                terminal.identity.provider_epoch_id,
            ),
            receipt.segment,
            terminal.native_segment,
        )
        await self.handle_stt_event(event)
        return event

    async def clear_language_runtime_state(self, *, channel: ChannelId) -> None:
        if channel != "peer":
            raise ValueError("Peer translation owner cannot clear a non-Peer channel")
        await self.translation_turns.cancel_pending(channel="peer")
        await self.cloud_captions.reset()
        self._cloud_final_scopes.clear()
        self._native_caption_orders.clear()
        await self.runtime.clear_live_translation_state()
        self._clear_peer_logical_turn_state()
        self._retired_local_vad_ids.clear()
        self._clear_latency_state(channel="peer")

    async def handle_stt_event_loop_exception(
        self,
        exc: Exception,
        *,
        channel: ChannelId = "peer",
    ) -> None:
        if channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer exception")
        self._emit_stt_event_loop_failure(exc, channel=channel)

    async def handle_stt_event(self, event: object) -> None:
        self._require_ingress()
        utterance_id = getattr(event, "utterance_id", None)
        self.diagnostics.record_stt_ingress(
            "stt_handler_start",
            channel="peer",
            event_type=type(event).__name__,
            utterance_id=None if utterance_id is None else str(utterance_id),
        )
        if isinstance(event, STTSessionStateEvent):
            if event.channel != "peer":
                raise ValueError("Peer translation owner received a non-Peer session event")
            self._emit_basic(
                "[Translation] STT state: channel=%s state=%s",
                event.channel,
                event.state.name,
            )
            await self.output_projection.publish_ui(
                TranslationUiMessage(
                    event_type=UIEventType.SESSION_STATE_CHANGED,
                    payload=event.state,
                    channel=event.channel,
                )
            )
            return

        if isinstance(event, STTErrorEvent):
            if event.channel != "peer":
                raise ValueError("Peer translation owner received a non-Peer error event")
            if not event.runtime_log_handled:
                self._emit_basic(
                    "[Translation] Peer STT runtime failure",
                    level=logging.ERROR,
                )
            return

        if isinstance(event, STTPartialEvent):
            if event.channel != "peer":
                raise ValueError("Peer translation owner received a non-Peer partial event")
            if self._room_retired(event.transcript.publication_generation) or (
                self.mixed_audio_blocked is not None and self.mixed_audio_blocked()
            ):
                return
            provider_id = self._current_provider_id()
            if self._cloud_captions_accept(provider_id):
                await self.cloud_captions.partial(
                    event.transcript,
                    provider_id=provider_id,
                    scope=(event.transcript.publication_generation, provider_id),
                    config=self.translation_runtime_config_snapshot(),
                )
            return

        if isinstance(event, STTFinalEvent):
            if event.channel != "peer":
                raise ValueError("Peer translation owner received a non-Peer final event")
            metadata = self._cloud_final_scopes.pop(event.transcript.utterance_id, None)
            if self._room_retired(event.transcript.publication_generation) or (
                metadata is None
                and self.mixed_audio_blocked is not None
                and self.mixed_audio_blocked()
            ):
                return
            if metadata is None:
                provider_id = self._current_provider_id()
                metadata = (
                    provider_id,
                    (event.transcript.publication_generation, provider_id),
                    None,
                    None,
                )
            provider_id, scope, sealed, native_segment = metadata
            if native_segment is not None or self._cloud_captions_accept(provider_id):
                await self.cloud_captions.final(
                    event.transcript,
                    provider_id=provider_id,
                    scope=scope,
                    config=self.translation_runtime_config_snapshot(),
                    sealed=sealed,
                    native_segment=native_segment,
                )
                return
            await self.cloud_captions.finish_local_preview(event.transcript.utterance_id)
            if self._room_retired(event.transcript.publication_generation):
                return
            configuration = self.translation_runtime_config_snapshot().value
            self.diagnostics.emit(
                RuntimeDiagnostic(
                    message=(
                        "[Pipeline] turn_result channel=peer utterance_id=%s "
                        "origin=peer recognition=completed source_language=%s"
                    ),
                    args=(
                        event.transcript.utterance_id,
                        self._source_language_for(self.runtime, configuration),
                    ),
                    diagnostic_only=True,
                )
            )
            await self._ensure_translation(
                event.transcript,
                turn_kind="peer",
                wait_for_parent=(
                    not self.translation_requests.provider_available
                    or not self._translation_enabled_for_runtime(self.runtime)
                ),
            )

    async def handle_retired_stt_event(self, event: object) -> None:
        if isinstance(event, STTFinalEvent) and event.channel == "peer":
            await self.handle_stt_event(event)

    def _current_provider_id(self) -> str:
        return self.local_asr_runtime.snapshot.channel_for("peer").provider_id or ""

    def _cloud_translation_enabled(self) -> bool:
        return (
            self.translation_requests.provider_available
            and self._translation_enabled_for_runtime(self.runtime)
        )

    def _cloud_captions_accept(self, provider_id: str) -> bool:
        return is_cloud_final_stt_provider(provider_id) and self._cloud_translation_enabled()

    async def handle_provider_update(self, event: STTProviderTurnUpdate) -> None:
        if not self._accepting_events or (event.is_current is not None and not event.is_current()):
            return
        identity = event.identity
        provider_id = identity.recognizer_id or (
            str(identity.settings_scope[0]) if identity.settings_scope else ""
        )
        local = provider_id in LOCAL_OFFLINE_PROVIDERS
        if local:
            if identity.segment != self._local_preview_segment:
                return
            self._local_preview_segment = None
        elif not self._cloud_captions_accept(provider_id):
            return
        source_order = self._turn_publication_order(
            identity.segment.activation_generation,
            identity.provider_epoch_id,
            identity.segment.segment_order,
        )
        if not self.output_projection.output_runtime.peer_publication_is_authorized(
            identity.segment.activation_generation, source_order
        ):
            return
        scope = (
            identity.segment.activation_generation,
            identity.segment.capture_epoch,
            identity.provider_epoch_id,
        )
        if local:
            self.cloud_captions.preview_local(
                event,
                provider_id=provider_id,
                order=source_order,
                scope=scope,
                config=self.translation_runtime_config_snapshot(),
            )
            return
        await self.cloud_captions.partial(
            Transcript(
                identity.segment.segment_id,
                event.text,
                False,
                created_at=(
                    event.first_nonempty_at
                    if event.first_nonempty_at is not None
                    else event.observed_at if event.observed_at is not None else self.clock.now()
                ),
                channel="peer",
                publication_generation=identity.segment.activation_generation,
                source_order=source_order,
            ),
            provider_id=provider_id,
            scope=scope,
            config=self.translation_runtime_config_snapshot(),
            source_is_current=event.is_current,
        )

    def _require_ingress(self) -> None:
        if not self._accepting_events:
            raise RuntimeError("Peer translation ingress is closed")

    async def on_child_created(self, child: TranslationTurnChild) -> None:
        if child.channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer child")
        if self._room_retired(child.transcript.publication_generation):
            raise asyncio.CancelledError
        self._register_peer_logical_turn(
            parent_utterance_id=child.parent_utterance_id,
            peer_turn_id=child.utterance_id,
        )
        transcript = child.transcript
        runtime = self.runtime
        bundle = runtime.get_or_create_bundle(transcript.utterance_id)
        bundle.with_transcript(transcript)
        self._remember_source(transcript.utterance_id, child.source, channel="peer")
        await self.output_projection.publish_ui(
            TranslationUiMessage(
                event_type=UIEventType.TRANSCRIPT_FINAL,
                utterance_id=transcript.utterance_id,
                payload=transcript,
                source=child.source,
                transcript_language=self.output_projection.conversation_source_language(
                    "peer", child.detected_language, child.config_snapshot.value
                ),
                publication_generation=transcript.publication_generation,
                source_order=transcript.source_order,
                parent_utterance_id=child.parent_utterance_id,
            )
        )
        self._record_latency_stage(
            channel="peer",
            utterance_id=transcript.utterance_id,
            stage="stt_final",
        )

    async def process_child(
        self,
        child: TranslationTurnChild,
        cancellation_requested: Callable[[], bool],
    ) -> TranslationTurnProcessResult:
        if child.channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer child")
        runtime = self.runtime

        def cancelled() -> bool:
            return (
                self._room_retired(child.transcript.publication_generation)
                or cancellation_requested()
            )

        config_snapshot = child.config_snapshot
        if cancelled():
            raise asyncio.CancelledError
        target_language = (
            self._target_language_for(runtime, config_snapshot.value)
            if child.target_language == "und"
            else child.target_language
        )
        request = self._translation_process_request(child, target_language)
        prepared = self._prepared_requests.get(child.utterance_id)
        if child.precomputed_translation is not None:
            self.translation_requests.remember_precomputed(
                request, child.precomputed_translation, prepared=prepared
            )
            result = TranslationTurnProcessResult(
                "translated",
                TranslationOutputSubmission(
                    parent_utterance_id=child.parent_utterance_id,
                    child_utterance_id=child.utterance_id,
                    sequence=child.sequence,
                    channel=child.channel,
                    source=child.source,
                    source_text=child.transcript.text,
                    source_language=child.detected_language,
                    target_language=target_language,
                    outcome="translated",
                    config_snapshot=config_snapshot,
                    translation=child.precomputed_translation,
                    target_index=child.target_index,
                    turn_generation=child.turn_generation,
                    turn_order=child.turn_order,
                    publication_generation=child.transcript.publication_generation,
                    source_order=child.transcript.source_order,
                    turn_kind=child.turn_kind,
                    parent_output_count=child.parent_output_count,
                    context_texts=None if prepared is None else prepared.context_texts,
                ),
            )
        else:
            result = await self.translation_requests.process(
                request,
                cancellation_requested=cancelled,
                prepared=prepared,
            )
        if cancelled():
            raise asyncio.CancelledError
        if result.output is not None:
            result = replace(
                result,
                output=replace(result.output, reading_context=child.transcript.reading_context),
            )
            revision = self.cloud_captions.local_replacement_revision(child.parent_utterance_id)
            await self.output_projection.project_peer_overlay(
                self._prepared_output_submission(result.output),
                early=True,
                cancellation_requested=cancelled,
                local_replacement_revision=revision,
            )
            if revision and result.output.failure_code != "stale_provider_completion":
                self.cloud_captions.abandon(child.parent_utterance_id)
        return result

    @staticmethod
    def _translation_process_request(
        child: TranslationTurnChild,
        target_language: str,
    ) -> TranslationProcessRequest:
        return TranslationProcessRequest(
            parent_utterance_id=child.parent_utterance_id,
            utterance_id=child.utterance_id,
            sequence=child.sequence,
            text=child.transcript.text,
            channel=child.channel,
            source=child.source,
            target_language=target_language,
            context_policy=child.context_policy,
            detected_language=child.detected_language,
            config_snapshot=child.config_snapshot,
            target_index=child.target_index,
            turn_generation=child.turn_generation,
            turn_order=child.turn_order,
            publication_generation=child.transcript.publication_generation,
            source_order=child.transcript.source_order,
            turn_kind=child.turn_kind,
            parent_output_count=child.parent_output_count,
        )

    async def on_child_started(
        self,
        child: TranslationTurnChild,
        task: asyncio.Task[TranslationTurnProcessResult],
    ) -> None:
        if child.channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer child")
        self.runtime.translation_tasks[child.utterance_id] = task

    async def on_parent_admitted(
        self,
        children: tuple[TranslationTurnChild, ...],
    ) -> None:
        if any(child.channel != "peer" for child in children):
            raise ValueError("Peer translation owner received a non-Peer parent")
        if any(self._room_retired(child.transcript.publication_generation) for child in children):
            raise asyncio.CancelledError
        for child in children:
            self._speaker_identities.observe(
                child.transcript,
                child_sequence=child.sequence,
            )
        segment_count = 0
        unknown_span_count = 0
        for child in children:
            if child.target_index != 0:
                continue
            segment_count += 1
            if (
                not child.transcript.final_speaker_runs
                or child.transcript.final_speaker_runs[0].speaker_id is None
            ):
                unknown_span_count += 1
        self.diagnostics.emit(
            RuntimeDiagnostic(
                message=(
                    "[Diagnostic][Translation] peer_final_segmentation "
                    "parent_utterance_id=%s segment_count=%s unknown_span_count=%s"
                ),
                args=(
                    children[0].parent_utterance_id if children else None,
                    segment_count,
                    unknown_span_count,
                ),
                diagnostic_only=True,
            )
        )
        requests = tuple(
            self._translation_process_request(
                child,
                (
                    self._target_language_for(self.runtime, child.config_snapshot.value)
                    if child.target_language == "und"
                    else child.target_language
                ),
            )
            for child in children
        )
        self._prepared_requests.update(self.translation_requests.admit_peer(requests))
        if not await self.output_projection.admit_translation_parent(children):
            raise RuntimeError("Peer translation output admission rejected parent")

    async def on_child_terminal(
        self,
        child: TranslationTurnChild,
        outcome: TranslationTurnOutcome,
    ) -> None:
        if child.channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer child")
        prepared = self._prepared_requests.pop(child.utterance_id, None)
        runtime = self.runtime
        runtime.translation_tasks.pop(child.utterance_id, None)
        retired = self._room_retired(child.transcript.publication_generation)
        output_submitted = self.translation_turns.child_output_was_submitted(child.utterance_id)
        if not output_submitted and not retired:
            self.output_projection.record_child_terminal_conversation(
                child,
                outcome,
                context_texts=None if prepared is None else prepared.context_texts,
            )
        if (
            outcome
            in {
                "source_only",
                "failed",
                "cancelled",
            }
            and not output_submitted
            and not retired
            and not self.output_projection.peer_overlay_was_projected(
                child.parent_utterance_id, child.sequence
            )
        ):
            configuration = child.config_snapshot.value
            assignment = self._speaker_identities.assignment_for(child.utterance_id)
            await self.output_projection.project_peer_source_only(
                transcript=child.transcript,
                source_language=self._source_language_for(runtime, configuration),
                target_language=self._target_language_for(runtime, configuration),
                close_is_final=outcome == "source_only",
                finalize_latency=True,
                speaker_assignment=assignment,
            )
            await self.output_projection.publish_peer_chatbox_denial(child.utterance_id)
            self._clear_runtime_latency_bookkeeping(
                channel="peer",
                utterance_id=child.utterance_id,
            )
        await self.output_projection.complete_translation_parent_output(
            parent_utterance_id=child.parent_utterance_id,
            channel=child.channel,
            turn_kind=child.turn_kind,
            sequence=child.sequence,
            target_index=child.target_index,
            dual_target_self=False,
        )
        self._complete_peer_logical_turn(
            child.utterance_id,
            preserve_parent_speech_end_time=True,
        )
        self._speaker_identities.retire(child.utterance_id)

    async def on_parent_closed(self, parent_utterance_id: UUID) -> None:
        if self.cloud_captions.local_replacement_revision(parent_utterance_id):
            await self.cloud_captions.retire(parent_utterance_id)
        if parent_utterance_id in self._peer_translation_parent_ids:
            self._peer_translation_parent_ids.discard(parent_utterance_id)
            self._clear_peer_parent_vad_bookkeeping(parent_utterance_id)

    async def on_parent_rejected(self, parent_utterance_id: UUID) -> None:
        if self.cloud_captions.local_replacement_revision(parent_utterance_id):
            await self.cloud_captions.retire(parent_utterance_id)
        if parent_utterance_id in self._peer_translation_parent_ids:
            try:
                await self.output_projection.publish_peer_chatbox_denial(parent_utterance_id)
                self._clear_runtime_latency_bookkeeping(
                    channel="peer",
                    utterance_id=parent_utterance_id,
                )
            finally:
                if not self.translation_turns.is_parent_active(parent_utterance_id):
                    self._peer_translation_parent_ids.discard(parent_utterance_id)

    def _remember_source(
        self,
        utterance_id: UUID,
        source: str | None,
        *,
        channel: ChannelId = "peer",
    ) -> None:
        if channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer source")
        self.runtime.remember_source(utterance_id, source)

    def _get_source(self, utterance_id: UUID, *, channel: ChannelId = "peer") -> str | None:
        if channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer source")
        return self.runtime.get_source(utterance_id)

    def _source_language_for(
        self,
        runtime: ChannelRuntime,
        configuration: TranslationRuntimeConfig | None = None,
    ) -> str:
        return self.translation_requests.source_language_for(runtime.channel, configuration)

    def _target_language_for(
        self,
        runtime: ChannelRuntime,
        configuration: TranslationRuntimeConfig | None = None,
    ) -> str:
        return self.translation_requests.target_language_for(runtime.channel, configuration)

    def _translation_enabled_for_runtime(
        self,
        runtime: ChannelRuntime,
        configuration: TranslationRuntimeConfig | None = None,
    ) -> bool:
        return self.translation_requests.translation_enabled_for(
            runtime.channel,
            configuration,
        )

    async def _ensure_translation(
        self,
        transcript: Transcript,
        *,
        turn_kind: TranslationTurnKind | None = None,
        precomputed_translation: Translation | None = None,
        wait_for_parent: bool = False,
        config_snapshot: TranslationRuntimeConfigSnapshot | None = None,
    ) -> None:
        if transcript.channel != "peer":
            raise ValueError("Peer translation owner received a non-Peer transcript")
        runtime = self.runtime
        config_snapshot = config_snapshot or self.translation_runtime_config_snapshot()
        resolved_kind = turn_kind or "peer"
        if resolved_kind != "peer":
            raise ValueError("Peer translation owner received a non-Peer turn")
        self._peer_translation_parent_ids.add(transcript.utterance_id)
        source = self._get_source(transcript.utterance_id, channel="peer")
        if source is None:
            source = "Peer"
        await self.translation_turns.submit(
            TranslationTurnRequest(
                transcript=transcript,
                source=source,
                turn_kind=resolved_kind,
                target_languages=(self._target_language_for(runtime, config_snapshot.value),),
                precomputed_translation=precomputed_translation,
                config_snapshot=config_snapshot,
            ),
            wait_for_parent=wait_for_parent,
        )

    def _with_prepared_context(
        self,
        submission: TranslationOutputSubmission,
    ) -> TranslationOutputSubmission:
        if submission.context_texts is not None:
            return submission
        prepared = self._prepared_requests.get(submission.child_utterance_id)
        if prepared is None:
            return submission
        return replace(submission, context_texts=prepared.context_texts)

    def _prepared_output_submission(
        self, submission: TranslationOutputSubmission
    ) -> TranslationOutputSubmission:
        assignment = self._speaker_identities.assignment_for(submission.child_utterance_id)
        if assignment is not None:
            submission = replace(
                submission,
                speaker_assignment=assignment,
                translation=(
                    None
                    if submission.translation is None
                    else replace(submission.translation, speaker_assignment=assignment)
                ),
            )
        return self._with_prepared_context(submission)

    async def submit_translation_output(
        self,
        submission: TranslationOutputSubmission,
    ) -> TranslationResultProjectionReceipt:
        if submission.channel != "peer":
            raise ValueError("Peer translation owner received non-Peer output")
        return await self._publish_translation_result(self._prepared_output_submission(submission))

    async def _publish_translation_result(
        self,
        submission: TranslationOutputSubmission,
    ) -> TranslationResultProjectionReceipt:
        if submission.channel != "peer":
            raise ValueError("Peer translation owner received non-Peer output")
        runtime = self.runtime
        utterance_id = submission.child_utterance_id
        translation = submission.translation
        admitted_destinations = await self.output_projection.await_translation_parent_output(
            submission
        )
        try:
            if self._room_retired(submission.publication_generation):
                return TranslationResultProjectionReceipt(True)
            if translation is not None:
                runtime.get_or_create_bundle(utterance_id).with_translation(translation)
            receipt = await self.output_projection.project_translation_result(
                submission,
                admitted_destinations=admitted_destinations,
            )
            if receipt.clear_runtime_latency_bookkeeping:
                self._clear_runtime_latency_bookkeeping(
                    channel=runtime.channel,
                    utterance_id=utterance_id,
                )
            if receipt.complete_peer_logical_turn:
                self._complete_peer_logical_turn(utterance_id)
        finally:
            await self.output_projection.complete_translation_parent_output(
                parent_utterance_id=submission.parent_utterance_id,
                channel=submission.channel,
                turn_kind=submission.turn_kind or submission.channel,
                sequence=submission.sequence,
                target_index=submission.target_index,
                dual_target_self=False,
                destinations=admitted_destinations,
            )
        return receipt


__all__ = ["PeerTranslationChannelOwner"]
