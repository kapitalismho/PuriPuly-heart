from __future__ import annotations

import asyncio
import base64
import json
import logging
import socket
import ssl
from dataclasses import dataclass, field, replace
from typing import Any, cast
from uuid import uuid4

import numpy as np
import pytest
from websockets.asyncio.client import ClientConnection, connect
from websockets.asyncio.server import serve
from websockets.frames import Frame, Opcode

from puripuly_heart.core import network_clients
from puripuly_heart.core.audio.format import AudioCaptureSpan, float32_to_pcm16le_bytes
from puripuly_heart.core.audio.ownership import (
    AudioRetentionBinding,
    AudioRetentionBudget,
    AudioSegmentSettingsSnapshot,
    AudioSegmentTerminalReceipt,
    CaptureStreamInput,
    OwnedStreamInput,
    OwnedVadEvent,
    PeerAudioSegmentLedger,
)
from puripuly_heart.core.speech_boundary import SpeechBoundaryReason
from puripuly_heart.core.stt.backend import (
    STTChannelAvailability,
    STTContributionConsumptionLedger,
    STTFinalSpeakerEvidence,
    STTFinalSpeakerRevision,
    STTNativeProvenance,
    STTNativeSegmentRef,
    STTProviderAudioFence,
    STTProviderEpochEnded,
    STTProviderInputTerminal,
    STTProviderTurnEvent,
    STTProviderTurnIdentity,
    STTProviderTurnRequest,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTRecognitionPreviewDeadline,
    STTRecognitionUnit,
    STTRecognitionUnitTerminal,
    STTSessionProjection,
)
from puripuly_heart.core.stt.diagnostics import recognition_cause
from puripuly_heart.core.stt.scoped_engine import (
    ScopedRecognitionEngine,
    STTRecognitionWatchdogs,
    STTRetentionProfile,
)
from puripuly_heart.core.stt.scoped_event_buffer import STTProviderEventBuffer
from puripuly_heart.core.stt.scoped_normalizer import (
    STTNormalizationError,
    STTScopedTurnNormalizer,
)
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from puripuly_heart.domain.models import FinalLanguageRun, FinalSpeakerRun
from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from puripuly_heart.providers.stt.elevenlabs_scribe import ElevenLabsScribeSTTBackend
from puripuly_heart.providers.stt.soniox import SonioxRealtimeSTTBackend
from tests.helpers.scoped_provider_sessions import _deepgram_result, _request


@dataclass(slots=True)
class ControlledScopedSession:
    buffer: STTProviderEventBuffer
    begin_gate: asyncio.Event
    send_gate: asyncio.Event
    requests: list[STTProviderTurnRequest]
    seal_gate: asyncio.Event
    calls: list[tuple[object, ...]]
    terminal_on_seal: tuple[str, str] | None = None
    allows_sealed_turn_overlap: bool = False

    def __init__(self) -> None:
        self.buffer = STTProviderEventBuffer()
        self.begin_gate = asyncio.Event()
        self.send_gate = asyncio.Event()
        self.seal_gate = asyncio.Event()
        self.begin_gate.set()
        self.send_gate.set()
        self.seal_gate.set()
        self.requests = []
        self.calls = []
        self.terminal_on_seal = None
        self.allows_sealed_turn_overlap = False

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        self.requests.append(request)
        self.calls.append(("begin", request.identity))
        await self.begin_gate.wait()
        self.calls.append(("begin_done", request.identity))

    async def send_turn_audio(
        self,
        identity: STTProviderTurnIdentity,
        pcm16le: bytes,
        *,
        payload_sequence: int,
        source_ranges: tuple[AudioCaptureSpan, ...],
        context_only: bool,
    ) -> None:
        self.calls.append(
            ("send", identity, payload_sequence, len(pcm16le), source_ranges, context_only)
        )
        await self.send_gate.wait()
        self.calls.append(("send_done", identity, payload_sequence))

    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None:
        self.calls.append(
            (
                "seal",
                identity,
                sealed_content_ranges,
                seal_reason,
                observed_trailing_silence_ms,
            )
        )
        await self.seal_gate.wait()
        self.calls.append(("seal_done", identity))
        if self.terminal_on_seal is not None:
            outcome, text = self.terminal_on_seal
            self.buffer.put(
                STTProviderTurnTerminal(
                    identity=identity,
                    outcome=outcome,
                    text=text,
                    text_authority="authoritative",
                )
            )

    async def abort_turn(self, identity: STTProviderTurnIdentity, *, reason: str) -> None:
        self.calls.append(("abort", identity, reason))

    async def turn_events(self):
        async for event in self.buffer.events():
            yield event

    async def stop(self) -> None:
        self.calls.append(("stop",))

    async def close(self) -> None:
        self.calls.append(("close",))
        self.buffer.close()

    def emit(self, event: object) -> bool:
        return self.buffer.put(cast(STTProviderTurnEvent, event))


class BarrierCleanupScopedSession(ControlledScopedSession):
    __slots__ = ("stop_gate", "close_gate", "stop_cancellations", "close_cancellations")

    def __init__(self) -> None:
        super().__init__()
        self.stop_gate = asyncio.Event()
        self.close_gate = asyncio.Event()
        self.stop_cancellations = 0
        self.close_cancellations = 0

    async def stop(self) -> None:
        self.calls.append(("stop",))
        while not self.stop_gate.is_set():
            try:
                await self.stop_gate.wait()
            except asyncio.CancelledError:
                self.stop_cancellations += 1
                task = asyncio.current_task()
                if task is not None:
                    task.uncancel()
        self.calls.append(("stop_done",))

    async def close(self) -> None:
        self.calls.append(("close",))
        while not self.close_gate.is_set():
            try:
                await self.close_gate.wait()
            except asyncio.CancelledError:
                self.close_cancellations += 1
                task = asyncio.current_task()
                if task is not None:
                    task.uncancel()
        self.calls.append(("close_done",))
        self.buffer.close()


def settings(
    provider_id: str = "deepgram", *, signature: str = "a"
) -> AudioSegmentSettingsSnapshot:
    return AudioSegmentSettingsSnapshot(
        provider_id=provider_id,
        provider_signature=(signature,),
        runtime_signature=(signature,),
        source_mode="desktop",
        source_language="en",
        expected_languages=("en",),
        target_sample_rate_hz=16000,
        vad_speech_threshold=0.4,
        vad_hangover_ms=800,
        vad_pre_roll_ms=500,
    )


def span(sequence: int, start: int, end: int) -> AudioCaptureSpan:
    return AudioCaptureSpan(
        capture_epoch=1,
        callback_sequence=sequence,
        source_sample_rate_hz=16000,
        source_start_sample=start,
        source_end_sample=end,
        source_start_monotonic_s=start / 16000,
        source_end_monotonic_s=end / 16000,
        normalized_sample_rate_hz=16000,
        normalized_start_sample=start,
        normalized_end_sample=end,
    )


def segment_events(
    ledger: PeerAudioSegmentLedger,
    *,
    start_sample: int,
    now: float,
    reason: SpeechBoundaryReason = "silence",
    trailing_silence_ms: int = 224,
) -> tuple[OwnedVadEvent, OwnedVadEvent, OwnedVadEvent]:
    segment_id = uuid4()
    pre = span(start_sample, start_sample, start_sample + 2)
    first = span(start_sample + 1, start_sample + 2, start_sample + 6)
    second = span(start_sample + 2, start_sample + 6, start_sample + 10)
    start = ledger.observe_vad_event(
        SpeechStart(
            segment_id,
            np.array([0.1, 0.1], dtype=np.float32),
            np.array([0.2] * 4, dtype=np.float32),
            pre_roll_capture=(pre,),
            chunk_capture=(first,),
        ),
        now_monotonic_s=now,
    )
    chunk = ledger.observe_vad_event(
        SpeechChunk(
            segment_id,
            np.array([0.3] * 4, dtype=np.float32),
            chunk_capture=(second,),
        ),
        now_monotonic_s=now + 0.1,
    )
    end = ledger.observe_vad_event(
        SpeechEnd(segment_id, trailing_silence_ms=trailing_silence_ms, reason=reason),
        now_monotonic_s=now + 0.2,
    )
    return start, chunk, end


async def wait_until(predicate, *, timeout: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0)


def watchdogs(**overrides: float) -> STTRecognitionWatchdogs:
    values: dict[str, Any] = {
        "readiness_timeout_s": 0.2,
        "write_timeout_s": 0.2,
        "final_timeout_s": 0.03,
        "drain_timeout_s": 0.03,
        "idle_timeout_s": 60.0,
        "connect_attempts": 3,
        "connect_retry_base_s": 0.001,
        "connect_retry_max_s": 0.002,
    }
    values.update(overrides)
    return STTRecognitionWatchdogs(**values)


@dataclass(slots=True)
class ControlledMonotonicClock:
    value: float = 0.0
    sleepers: list[tuple[float, asyncio.Future[None]]] = field(default_factory=list)

    def now(self) -> float:
        return self.value

    async def sleep(self, delay_s: float) -> None:
        if delay_s <= 0:
            await asyncio.sleep(0)
            return
        future = asyncio.get_running_loop().create_future()
        self.sleepers.append((self.value + delay_s, future))
        await future

    async def advance_to(self, value: float) -> None:
        self.value = value
        for deadline, future in tuple(self.sleepers):
            if deadline <= value and not future.done():
                future.set_result(None)
        await asyncio.sleep(0)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_ordered_actual_writes_and_final_wait_starts_after_end_write() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings())
    start, chunk, end = segment_events(ledger, start_sample=10, now=2.0)
    session = ControlledScopedSession()
    session.begin_gate.clear()
    session.send_gate.clear()
    session.seal_gate.clear()
    session.terminal_on_seal = ("final", "  repeated repeated  ")
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=lambda event: emitted.append(event),
        watchdog_resolver=lambda _settings: watchdogs(write_timeout_s=0.3),
    )

    start_task = asyncio.create_task(engine.handle_owned_vad_event(start))
    await wait_until(lambda: bool(session.calls))
    assert ledger.snapshots[0].state == "sealed"
    assert [call[0] for call in session.calls] == ["begin"]

    session.begin_gate.set()
    await wait_until(lambda: any(call[0] == "send" for call in session.calls))
    session.send_gate.set()
    await start_task
    await engine.handle_owned_vad_event(chunk)

    end_task = asyncio.create_task(engine.handle_owned_vad_event(end))
    await wait_until(lambda: any(call[0] == "seal" for call in session.calls))
    await asyncio.sleep(0.05)
    assert not any(isinstance(item, STTProviderTurnTerminal) for item in emitted)

    session.seal_gate.set()
    await end_task
    operation_order = [call[0] for call in session.calls if call[0] not in ("stop", "close")]
    assert operation_order == [
        "begin",
        "begin_done",
        "send",
        "send_done",
        "send",
        "send_done",
        "send",
        "send_done",
        "seal",
        "seal_done",
    ]
    terminal = next(item for item in emitted if isinstance(item, STTProviderTurnTerminal))
    assert terminal.text == "repeated repeated"
    assert terminal.final_language_runs == ()
    await engine.close()


@pytest.mark.asyncio
async def test_successor_start_waits_without_holding_ingress_lock_for_predecessor_terminal() -> (
    None
):
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    a_start, _a_chunk, a_end = segment_events(ledger, start_sample=100, now=1.0)
    b_start, _b_chunk, b_end = segment_events(ledger, start_sample=200, now=2.0)
    session = ControlledScopedSession()
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=lambda _event: None,
        watchdog_resolver=lambda _settings: watchdogs(),
    )

    await engine.handle_owned_vad_event(a_start)
    a_identity = session.requests[0].identity
    a_end_task = asyncio.create_task(engine.handle_owned_vad_event(a_end))
    await wait_until(lambda: any(call[0] == "seal_done" for call in session.calls))
    b_start_task = asyncio.create_task(engine.handle_owned_vad_event(b_start))
    await asyncio.sleep(0)
    assert not b_start_task.done()
    assert len(session.requests) == 1

    session.emit(
        STTProviderTurnTerminal(
            identity=a_identity,
            outcome="empty",
            text_authority="authoritative",
            epoch_disposition="reuse",
        )
    )
    await a_end_task
    await b_start_task
    assert len(session.requests) == 2
    assert session.requests[1].identity.provider_epoch_id == a_identity.provider_epoch_id

    session.terminal_on_seal = ("empty", "")
    await engine.handle_owned_vad_event(b_end)
    await engine.close()


@pytest.mark.asyncio
async def test_sealed_overlap_admits_successor_and_orders_out_of_order_terminals_before_delivery() -> (
    None
):
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("local_cpu_auto"))
    a_start, _a_chunk, a_end = segment_events(ledger, start_sample=100, now=1.0)
    b_start, _b_chunk, b_end = segment_events(ledger, start_sample=200, now=2.0)
    session = ControlledScopedSession()
    session.allows_sealed_turn_overlap = True
    delivered: list[STTProviderTurnTerminal] = []
    delivery_gate = asyncio.Event()

    async def receive(event: object) -> None:
        if isinstance(event, STTProviderTurnTerminal):
            delivered.append(event)
            if len(delivered) == 1:
                await delivery_gate.wait()

    engine = ScopedRecognitionEngine(
        channel="self",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    engine.bind_event_sink(receive)

    await engine.handle_owned_vad_event(a_start)
    a_identity = session.requests[0].identity
    await engine.handle_owned_vad_event(a_end)
    await engine.handle_owned_vad_event(b_start)
    b_identity = session.requests[1].identity
    await engine.handle_owned_vad_event(b_end)

    session.emit(
        STTProviderTurnTerminal(
            identity=b_identity,
            outcome="final",
            text="b",
            text_authority="authoritative",
        )
    )
    await asyncio.sleep(0)
    assert delivered == []

    session.emit(
        STTProviderTurnTerminal(
            identity=a_identity,
            outcome="final",
            text="a",
            text_authority="authoritative",
        )
    )
    await wait_until(lambda: len(delivered) == 1)
    assert delivered[0].identity == a_identity
    assert engine.is_at_turn_boundary

    delivery_gate.set()
    await wait_until(lambda: len(delivered) == 2)
    assert [terminal.identity for terminal in delivered] == [a_identity, b_identity]
    await engine.close()


@pytest.mark.asyncio
async def test_successor_begin_failure_drains_predecessor_terminal_from_retiring_epoch() -> None:
    class FailingSuccessorSession(ControlledScopedSession):
        async def begin_turn(self, request: STTProviderTurnRequest) -> None:
            await super().begin_turn(request)
            if len(self.requests) == 2:
                raise RuntimeError("successor begin failed")

        async def stop(self) -> None:
            self.calls.append(("stop",))
            first = self.requests[0].identity
            self.emit(
                STTProviderTurnTerminal(
                    identity=first,
                    outcome="final",
                    text="a-final-text",
                    text_authority="authoritative",
                )
            )

    ledger = PeerAudioSegmentLedger(
        activation_generation=1,
        settings=settings("local_cpu_auto"),
    )
    a_start, _a_chunk, a_end = segment_events(ledger, start_sample=100, now=1.0)
    b_start, _b_chunk, _b_end = segment_events(ledger, start_sample=200, now=2.0)
    session = FailingSuccessorSession()
    session.allows_sealed_turn_overlap = True
    emitted: list[STTProviderTurnTerminal] = []
    engine = ScopedRecognitionEngine(
        channel="self",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=lambda event: (
            emitted.append(event) if isinstance(event, STTProviderTurnTerminal) else None
        ),
        watchdog_resolver=lambda _settings: watchdogs(final_timeout_s=0.1),
    )

    await engine.handle_owned_vad_event(a_start)
    await engine.handle_owned_vad_event(a_end)
    await engine.handle_owned_vad_event(b_start)
    await wait_until(lambda: len(emitted) == 2, timeout=0.5)

    assert [(item.outcome, item.text, item.failure_reason) for item in emitted] == [
        ("final", "a-final-text", None),
        ("failed", "", "provider_begin_failed"),
    ]
    assert [item.identity for item in emitted] == [
        session.requests[0].identity,
        session.requests[1].identity,
    ]
    await engine.close()


@pytest.mark.asyncio
async def test_empty_a_late_a_and_duplicates_cannot_shift_b() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    a_start, _a_chunk, a_end = segment_events(ledger, start_sample=100, now=1.0)
    b_start, _b_chunk, b_end = segment_events(ledger, start_sample=200, now=2.0)
    session = ControlledScopedSession()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=lambda event: emitted.append(event),
        watchdog_resolver=lambda _settings: watchdogs(),
    )

    await engine.handle_owned_vad_event(a_start)
    a_identity = session.calls[0][1]
    a_end_task = asyncio.create_task(engine.handle_owned_vad_event(a_end))
    await wait_until(lambda: any(call[0] == "seal" for call in session.calls))
    session.emit(
        STTProviderTurnTerminal(
            identity=a_identity,
            outcome="empty",
            text_authority="authoritative",
            provenance=(STTNativeProvenance(native_event_id="a-terminal"),),
        )
    )
    await a_end_task

    await engine.handle_owned_vad_event(b_start)
    b_identity = next(call[1] for call in reversed(session.calls) if call[0] == "begin")
    session.emit(
        STTProviderTurnTerminal(
            identity=a_identity,
            outcome="final",
            text="late-a",
            text_authority="authoritative",
            provenance=(STTNativeProvenance(native_event_id="late-a"),),
        )
    )
    session.emit(
        STTProviderTurnUpdate(
            identity=b_identity,
            sequence=1,
            stability="stable",
            assembly="append",
            text="echo",
            provenance=STTNativeProvenance(native_event_id="b-1"),
        )
    )
    session.emit(
        STTProviderTurnUpdate(
            identity=b_identity,
            sequence=2,
            stability="stable",
            assembly="append",
            text="echo",
            provenance=STTNativeProvenance(native_event_id="b-2"),
        )
    )
    b_end_task = asyncio.create_task(engine.handle_owned_vad_event(b_end))
    await wait_until(lambda: sum(call[0] == "seal" for call in session.calls) == 2)
    b_terminal = STTProviderTurnTerminal(
        identity=b_identity,
        outcome="final",
        text_authority="authoritative",
        provenance=(STTNativeProvenance(native_event_id="b-terminal"),),
    )
    session.emit(b_terminal)
    session.emit(b_terminal)
    await b_end_task
    terminals = [item for item in emitted if isinstance(item, STTProviderTurnTerminal)]
    assert [(item.identity, item.outcome, item.text) for item in terminals] == [
        (a_identity, "empty", ""),
        (b_identity, "final", "echoecho"),
    ]
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize(
    "reason",
    ["soniox_request_failed", "soniox_protocol_ambiguity", "soniox_receive_failed"],
)
async def test_terminal_evidence_preserves_owned_failure_for_both_channels(
    channel: str,
    reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=37, settings=settings("soniox"))
    start, _chunk, end = segment_events(ledger, start_sample=550, now=2.0)
    session = ControlledScopedSession()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        channel=cast(Any, channel),
        event_sink=lambda event: emitted.append(event),
        watchdog_resolver=lambda _settings: watchdogs(final_timeout_s=0.2),
    )
    with caplog.at_level(logging.INFO, logger="puripuly_heart.core.stt.scoped_engine"):
        await engine.handle_owned_vad_event(start)
        identity = session.requests[0].identity
        ending = asyncio.create_task(engine.handle_owned_vad_event(end))
        await wait_until(
            lambda: engine._turn is not None and engine._turn.final_wait_started_at_s is not None
        )
        session.emit(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="failed",
                text_authority="none",
                failure_reason=f"{reason}:private transcript and response",
                epoch_disposition="retire",
            )
        )
        await ending
        session.emit(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="cancelled",
                text_authority="none",
                failure_reason="toggle_off",
            )
        )
        await engine.close()

    records = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("[Recognition] terminal ")
    ]
    assert len(records) == 1
    fields = dict(token.split("=", 1) for token in records[0].split()[2:])
    assert fields["channel"] == channel
    assert fields["utterance_id"] == str(identity.segment.segment_id)
    assert fields["epoch"] == identity.provider_epoch_id
    assert fields["turn"] == identity.provider_turn_id
    assert fields["activation_generation"] == "37"
    assert fields["outcome"] == "failed"
    assert fields["cause"] == reason
    assert fields["final_timeout_ms"] == "200"
    assert fields["final_wait_ms"] != "none"
    assert "private transcript and response" not in records[0]
    terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    assert len(terminals) == 1
    assert terminals[0].failure_reason == f"{reason}:private transcript and response"


@pytest.mark.asyncio
async def test_peer_recognition_survives_logging_handler_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    start, _chunk, end = segment_events(ledger, start_sample=650, now=3.0)
    session = ControlledScopedSession()
    session.terminal_on_seal = ("final", "recognized")
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(),
    )

    def broken_handler(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("handler unavailable")

    monkeypatch.setattr("puripuly_heart.core.stt.scoped_engine.logger.info", broken_handler)
    await engine.handle_owned_vad_event(start)
    await engine.handle_owned_vad_event(end)
    assert [
        (event.outcome, event.text)
        for event in emitted
        if isinstance(event, STTProviderTurnTerminal)
    ] == [("final", "recognized")]
    await engine.close()


def test_event_buffer_coalesces_provisional_and_fails_stable_overflow() -> None:
    identity = STTProviderTurnIdentity(
        segment=segment_events(
            PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
            start_sample=300,
            now=3.0,
        )[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="turn",
    )
    buffer = STTProviderEventBuffer()
    for sequence in range(300):
        assert buffer.put(
            STTProviderTurnUpdate(
                identity=identity,
                sequence=sequence,
                stability="provisional",
                assembly="replace",
                text=str(sequence),
            )
        )
    assert buffer.depth == 1

    stable_buffer = STTProviderEventBuffer()
    for sequence in range(stable_buffer.max_events):
        assert stable_buffer.put(
            STTProviderTurnUpdate(
                identity=identity,
                sequence=sequence,
                stability="stable",
                assembly="append",
                text="x",
            )
        )
    assert not stable_buffer.put(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text="done",
            text_authority="authoritative",
        )
    )
    assert stable_buffer.depth == 1
    failed = asyncio.run(stable_buffer.get())
    assert isinstance(failed, STTProviderTurnTerminal)
    assert failed.failure_reason == "provider_event_buffer_overflow"
    assert failed.epoch_disposition == "retire"


@pytest.mark.parametrize("replace_matching", [True, False], ids=["coalesce", "evict-oldest"])
async def test_provisional_removal_preserves_fifo_and_exact_byte_capacity(replace_matching):
    turn, other, finished = (_request("deepgram", i).identity for i in range(3))
    buffer = STTProviderEventBuffer(max_events=5)
    old = STTProviderTurnUpdate(
        turn,
        1,
        "provisional",
        "replace",
        "이전",
        provenance=STTNativeProvenance(native_item_id="구"),
    )
    final = STTProviderTurnTerminal(finished, "final", "끝", text_authority="authoritative")
    unrelated = STTProviderTurnUpdate(other, 1, "provisional", "replace", "별도")
    later = replace(old, sequence=2, text="수정")
    stable = STTProviderTurnUpdate(turn, 3, "stable", "append", "확정")
    for event in (old, final, unrelated, later, stable):
        assert buffer.put(event, preserve_observations=True)
    assert buffer.depth == 5

    if replace_matching:
        incoming = STTProviderTurnUpdate(turn, 4, "provisional", "replace", "말")
        survivors = [final, unrelated, stable]
    else:
        incoming = STTProviderTurnUpdate(turn, 4, "stable", "append", "말")
        survivors = [final, unrelated, later, stable]
    assert buffer.put(incoming)
    assert buffer.depth == len(survivors) + 1
    assert [await buffer.get() for _ in survivors] == survivors

    remaining = buffer.MAX_RECOGNITION_BYTES - len(incoming.text.encode("utf-8"))
    filler = STTProviderTurnUpdate(other, 2, "stable", "append", "x" * remaining)
    assert buffer.put(filler)
    assert not buffer.put(STTProviderTurnUpdate(turn, 5, "provisional", "replace", "!"))
    assert buffer.depth == 2
    assert await buffer.get() == filler
    assert await buffer.get() == STTProviderEpochEnded(
        turn.provider_epoch_id, orderly=False, reason="provider_event_buffer_overflow"
    )


async def test_queued_speaker_revision_respects_and_releases_byte_capacity():
    identity = _request("elevenlabs_scribe", 1).identity
    other = _request("elevenlabs_scribe", 2).identity
    buffer = STTProviderEventBuffer()
    segment = STTNativeSegmentRef("session", 0)
    terminal = STTProviderTurnTerminal(
        identity, "final", "말", text_authority="authoritative", native_segment=segment
    )
    runs = (FinalSpeakerRun("말", "A", "session", source="scribe", attribution_state="identified"),)
    evidence = STTFinalSpeakerEvidence(
        identity.provider_epoch_id, (STTFinalSpeakerRevision(identity, segment, runs),), 1.0
    )
    pressure = STTProviderTurnUpdate(
        other, 1, "stable", "append", "x" * (buffer.MAX_RECOGNITION_BYTES - len("말".encode()))
    )
    assert buffer.put(pressure)
    assert buffer.put(terminal)
    assert buffer.fold_speaker_evidence(evidence) == evidence
    assert await buffer.get() is pressure
    assert buffer.fold_speaker_evidence(evidence) is None
    assert not buffer.put(pressure)
    assert await buffer.get() == replace(terminal, final_speaker_runs=runs)
    assert await buffer.get() == STTProviderEpochEnded(
        other.provider_epoch_id, orderly=False, reason="provider_event_buffer_overflow"
    )
    full = replace(
        pressure,
        identity=_request("elevenlabs_scribe", 3).identity,
        text="x" * buffer.MAX_RECOGNITION_BYTES,
    )
    assert buffer.put(full)
    assert await buffer.get() is full


@pytest.mark.parametrize("non_retracting", [False, True], ids=["retraction", "non-retracting"])
@pytest.mark.parametrize("capacity", [1, 2])
async def test_queued_empty_snapshot_respects_retraction_semantics(non_retracting, capacity):
    identity = _request("qwen_audio" if non_retracting else "deepgram").identity
    buffer = STTProviderEventBuffer(max_events=capacity)
    growth = STTProviderTurnUpdate(identity, 1, "provisional", "replace", "The path is clear")
    empty = replace(growth, sequence=2, text="", non_retracting_empty=non_retracting)
    assert buffer.put(growth)
    admitted = buffer.put(empty)
    if not non_retracting:
        assert admitted and buffer.depth == 1
        assert await buffer.get() == empty
    else:
        assert await buffer.get() == growth
        if capacity == 2:
            assert admitted
            assert await buffer.get() == empty
        else:
            assert not admitted
    assert buffer.depth == 0


async def test_buffer_evicts_non_retracting_empty_before_meaningful_growth():
    identity = _request("qwen_audio", 1).identity
    other = _request("qwen_audio", 2).identity
    buffer = STTProviderEventBuffer(max_events=2)
    growth = STTProviderTurnUpdate(identity, 1, "provisional", "replace", "The path is clear")
    empty = replace(growth, sequence=2, text="", non_retracting_empty=True)
    final = STTProviderTurnTerminal(other, "final", "Done", text_authority="authoritative")

    assert buffer.put(growth)
    assert buffer.put(empty)
    assert buffer.put(final)
    assert [await buffer.get(), await buffer.get()] == [growth, final]


def test_independent_final_byte_pressure_is_explicit_and_releases_on_consumption() -> None:
    from puripuly_heart.core.stt.backend import STTRecognitionUnit, STTRecognitionUnitTerminal
    from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity

    stream = RecognitionStreamIdentity("peer", 1, 1, "epoch", ())
    buffer = STTProviderEventBuffer()
    text = "가" * (buffer.MAX_RECOGNITION_BYTES // 3)
    first = STTRecognitionUnitTerminal(
        STTRecognitionUnit(RecognitionUnitIdentity(stream, uuid4(), 1), text), "final"
    )
    second = STTRecognitionUnitTerminal(
        STTRecognitionUnit(RecognitionUnitIdentity(stream, uuid4(), 2), text), "final"
    )
    rejected = STTRecognitionUnitTerminal(
        STTRecognitionUnit(RecognitionUnitIdentity(stream, uuid4(), 3), "overflow"), "final"
    )
    assert buffer.put(first)
    assert asyncio.run(buffer.get()) == first
    assert buffer.put(second)
    assert not buffer.put(rejected)
    assert not buffer.put(rejected)
    assert buffer.depth == 2
    assert asyncio.run(buffer.get()) == second
    terminal = asyncio.run(buffer.get())
    assert terminal == STTProviderEpochEnded(
        "epoch", orderly=False, reason="provider_event_buffer_overflow"
    )
    assert buffer.depth == 0
    assert not buffer.put(STTRecognitionUnit(RecognitionUnitIdentity(stream, uuid4(), 4), "late"))


def test_independent_final_count_pressure_preserves_order_and_other_epoch() -> None:
    from puripuly_heart.core.stt.backend import STTRecognitionUnit, STTRecognitionUnitTerminal
    from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity

    stream = RecognitionStreamIdentity("peer", 1, 1, "epoch", ())
    other_stream = RecognitionStreamIdentity("peer", 1, 1, "other", ())
    buffer = STTProviderEventBuffer(max_events=2)
    first = STTRecognitionUnitTerminal(
        STTRecognitionUnit(RecognitionUnitIdentity(stream, uuid4(), 1), "first"), "final"
    )
    other = STTRecognitionUnitTerminal(
        STTRecognitionUnit(RecognitionUnitIdentity(other_stream, uuid4(), 1), "other"), "final"
    )
    rejected = STTRecognitionUnitTerminal(
        STTRecognitionUnit(RecognitionUnitIdentity(stream, uuid4(), 2), "rejected"), "final"
    )
    assert buffer.put(first)
    assert buffer.put(other)
    assert not buffer.put(rejected)
    assert not buffer.put(rejected)
    assert buffer.depth == 3
    assert [asyncio.run(buffer.get()) for _ in range(3)] == [
        first,
        other,
        STTProviderEpochEnded("epoch", orderly=False, reason="provider_event_buffer_overflow"),
    ]
    assert not buffer.put(rejected)
    assert buffer.put(STTProviderEpochEnded("other", orderly=True, reason="completed"))
    assert asyncio.run(buffer.get()) == STTProviderEpochEnded(
        "other", orderly=True, reason="completed"
    )


def test_stream_source_overlap_never_replays_already_submitted_samples() -> None:
    from puripuly_heart.core.stt.stream_input import STTStreamInputMap

    mapping = STTStreamInputMap()
    first, write = mapping.prepare(b"aabbccdd", (span(1, 0, 4),))
    assert first == b"aabbccdd" and write is not None
    mapping.commit(write)
    second, write = mapping.prepare(b"ccddeeff", (span(2, 2, 6),))
    assert second == b"eeff" and write is not None
    mapping.commit(write)
    assert mapping.covers((span(3, 0, 6),))
    assert mapping.prepare(b"aabb", (span(4, 0, 2),)) == (b"", None)
    with pytest.raises(ValueError, match="discontinuity"):
        mapping.prepare(b"zz", (span(5, 7, 8),))
    assert mapping.sent_samples == 6


@pytest.mark.parametrize("start,end", [(0, 2), (2, 5), (1, 4)])
def test_context_overlap_submits_only_unseen_suffix(start: int, end: int) -> None:
    from puripuly_heart.core.stt.stream_input import STTStreamInputMap

    mapping = STTStreamInputMap()
    original = b"aabbccddeeff"
    payload, initial = mapping.prepare(original[:8], (span(1, 0, 4),))
    assert payload == original[:8] and initial is not None
    mapping.commit(initial)
    payload, context = mapping.prepare(original[start * 2 : end * 2], (span(2, start, end),))
    assert payload == original[max(4, start) * 2 : end * 2]
    if context is not None:
        mapping.commit(context)
    frontier = max(4, end)
    assert mapping.covers((span(3, 0, frontier),))
    remaining, write = mapping.prepare(original[6:12], (span(4, 3, 6),))
    assert remaining == original[frontier * 2 : 12] and write is not None
    mapping.commit(write)
    assert mapping.sent_samples == 6


def test_initial_context_is_retained_but_later_prefix_is_not_replayed() -> None:
    from puripuly_heart.core.stt.stream_input import STTStreamInputMap

    mapping = STTStreamInputMap()
    payload, initial = mapping.prepare(b"aabb", (span(1, 4, 6),))
    assert payload == b"aabb" and initial is not None
    mapping.commit(initial)
    assert mapping.prepare(b"zzzz", (span(2, 0, 2),)) == (b"", None)
    for ranges in (
        (span(3, 7, 9),),
        (span(4, 6, 7), span(5, 8, 9)),
        (replace(span(6, 4, 6), capture_epoch=2),),
    ):
        with pytest.raises(ValueError, match="discontinuity|epoch"):
            mapping.prepare(b"ccdd", ranges)
    assert mapping.sent_samples == 2
    assert not mapping.covers((span(7, 0, 2),))


def test_command_gap_never_counts_as_transmitted_audio_or_replays_on_overlap():
    from puripuly_heart.core.audio.format import AudioCaptureDiscontinuity
    from puripuly_heart.core.stt.stream_input import STTStreamInputMap

    mapping = STTStreamInputMap()
    _, first = mapping.prepare(b"aabb", (span(1, 0, 2),))
    mapping.commit(first)
    gap = AudioCaptureDiscontinuity("unknown_loss", 1.0, command_pause=True)
    resumed = replace(span(3, 8, 10), discontinuity_before=gap)
    payload, write = mapping.prepare(b"ccdd", (resumed,))
    assert payload == b"ccdd"
    mapping.commit(write)
    assert mapping.sent_samples == 4 and mapping.covers((resumed,))
    assert not mapping.covers((span(2, 2, 8),))
    assert mapping.prepare(b"xxyyccdd", (span(4, 6, 10),)) == (b"", None)
    with pytest.raises(ValueError, match="discontinuity"):
        mapping.prepare(b"ee", (span(5, 11, 12),))


def test_stream_source_history_does_not_expire_continuous_input_at_two_minutes() -> None:
    from puripuly_heart.core.stt.stream_input import STTStreamInputMap

    mapping = STTStreamInputMap()
    pcm = b"\x01\x00" * 16000
    for second in range(180):
        payload, write = mapping.prepare(pcm, (span(second, second * 16000, (second + 1) * 16000),))
        assert payload == pcm and write is not None
        mapping.commit(write)
    assert mapping.sent_samples == 180 * 16000
    assert mapping.covers((span(180, 0, 180 * 16000),))


def test_normalizer_enforces_text_and_language_run_bounds() -> None:
    identity = STTProviderTurnIdentity(
        segment=segment_events(
            PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
            start_sample=400,
            now=4.0,
        )[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="turn",
    )
    accepted = "a" * STTScopedTurnNormalizer.MAX_ASSEMBLY_BYTES
    normalizer = STTScopedTurnNormalizer(identity)
    exact = normalizer.apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text=accepted,
            text_authority="authoritative",
        )
    )
    assert exact.text == accepted
    assert exact.final_language_runs == ()

    oversized = STTScopedTurnNormalizer(identity)
    with pytest.raises(STTNormalizationError, match="provider_result_too_large"):
        oversized.apply_terminal(
            STTProviderTurnTerminal(
                identity=identity,
                outcome="final",
                text=accepted + "a",
                text_authority="authoritative",
            )
        )

    diagnostics: list[object] = []
    runs_256 = tuple(
        FinalLanguageRun(text="x", language="en" if index % 2 else "ja") for index in range(256)
    )
    bounded = STTScopedTurnNormalizer(identity, diagnostic_sink=diagnostics.append)
    result_256 = bounded.apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text=" " + ("x" * 256) + " ",
            final_language_runs=(
                FinalLanguageRun(text=" ", language="ja"),
                *runs_256,
                FinalLanguageRun(text=" ", language="en"),
            ),
            text_authority="authoritative",
        )
    )
    assert result_256.text == "x" * 256
    assert len(result_256.final_language_runs) == 256
    assert "".join(run.text for run in result_256.final_language_runs) == result_256.text
    assert diagnostics == []

    runs_257 = tuple(
        FinalLanguageRun(text="y", language="en" if index % 2 else "ja") for index in range(257)
    )
    fallback = STTScopedTurnNormalizer(identity, diagnostic_sink=diagnostics.append)
    result_257 = fallback.apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text="y" * 257,
            final_language_runs=runs_257,
            text_authority="authoritative",
        )
    )
    assert result_257.final_language_runs == (FinalLanguageRun(text="y" * 257, language=""),)
    assert diagnostics


def test_normalizer_accepts_metadata_free_updates_and_terminal_without_diagnostics() -> None:
    identity = STTProviderTurnIdentity(
        segment=segment_events(
            PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
            start_sample=425,
            now=4.25,
        )[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="metadata-free",
    )
    diagnostics: list[object] = []
    normalizer = STTScopedTurnNormalizer(identity, diagnostic_sink=diagnostics.append)

    provisional = normalizer.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=1,
            stability="provisional",
            assembly="replace",
            text="draft",
        )
    )
    stable = normalizer.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=2,
            stability="stable",
            assembly="replace",
            text="hello",
        )
    )
    terminal = normalizer.apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text="  hello world  ",
            text_authority="authoritative",
        )
    )

    assert provisional is not None and (provisional.text, provisional.final_language_runs) == (
        "draft",
        (),
    )
    assert stable is not None and (stable.text, stable.final_language_runs) == ("hello", ())
    assert (terminal.text, terminal.final_language_runs) == ("hello world", ())
    assert diagnostics == []


def test_normalizer_append_preserves_known_and_absent_language_regions() -> None:
    identity = STTProviderTurnIdentity(
        segment=segment_events(
            PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
            start_sample=430,
            now=4.3,
        )[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="mixed-metadata",
    )
    diagnostics: list[object] = []
    normalizer = STTScopedTurnNormalizer(identity, diagnostic_sink=diagnostics.append)

    updates = (
        ("hello ", (FinalLanguageRun(text="hello ", language="en"),)),
        ("there ", ()),
        ("世界", (FinalLanguageRun(text="世界", language="ja"),)),
    )
    result = None
    for sequence, (text, runs) in enumerate(updates, start=1):
        result = normalizer.apply_update(
            STTProviderTurnUpdate(
                identity=identity,
                sequence=sequence,
                stability="stable",
                assembly="append",
                text=text,
                final_language_runs=runs,
            )
        )

    assert result is not None
    assert result.text == "hello there 世界"
    assert result.final_language_runs == (
        FinalLanguageRun(text="hello ", language="en"),
        FinalLanguageRun(text="there ", language=""),
        FinalLanguageRun(text="世界", language="ja"),
    )
    assert diagnostics == []


def test_corrupt_appended_language_metadata_repairs_only_its_text() -> None:
    identity = STTProviderTurnIdentity(
        segment=segment_events(
            PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
            start_sample=440,
            now=4.4,
        )[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="repaired-metadata",
    )
    diagnostics: list[object] = []
    normalizer = STTScopedTurnNormalizer(identity, diagnostic_sink=diagnostics.append)

    updates = (
        ("hello ", (FinalLanguageRun(text="hello ", language="en"),)),
        ("broken ", (FinalLanguageRun(text="broken ", language="   "),)),
        ("世界", (FinalLanguageRun(text="世界", language="ja"),)),
    )
    result = None
    for sequence, (text, runs) in enumerate(updates, start=1):
        result = normalizer.apply_update(
            STTProviderTurnUpdate(
                identity=identity,
                sequence=sequence,
                stability="stable",
                assembly="append",
                text=text,
                final_language_runs=runs,
            )
        )

    assert result is not None
    assert result.text == "hello broken 世界"
    assert result.final_language_runs == (
        FinalLanguageRun(text="hello ", language="en"),
        FinalLanguageRun(text="broken ", language=""),
        FinalLanguageRun(text="世界", language="ja"),
    )
    assert diagnostics


def test_normalizer_bounds_private_raw_whitespace_and_cumulative_appends() -> None:
    identity = STTProviderTurnIdentity(
        segment=segment_events(
            PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
            start_sample=450,
            now=4.5,
        )[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="raw-bound",
    )
    oversized_raw = STTScopedTurnNormalizer(identity)
    with pytest.raises(STTNormalizationError, match="provider_result_too_large"):
        oversized_raw.apply_update(
            STTProviderTurnUpdate(
                identity=identity,
                sequence=1,
                stability="stable",
                assembly="append",
                text=" " * (2 * STTScopedTurnNormalizer.MAX_ASSEMBLY_BYTES) + "x",
            )
        )
    assert oversized_raw.stable_text == ""
    recovered = oversized_raw.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=2,
            stability="stable",
            assembly="append",
            text="ok",
        )
    )
    assert recovered is not None and recovered.text == "ok"

    cumulative = STTScopedTurnNormalizer(identity)
    first = cumulative.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=1,
            stability="stable",
            assembly="append",
            text="hello",
        )
    )
    whitespace = " " * (STTScopedTurnNormalizer.MAX_ASSEMBLY_BYTES // 4)
    middle = cumulative.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=2,
            stability="stable",
            assembly="append",
            text=whitespace,
        )
    )
    assert first is not None and middle is not None
    assert middle.text == "hello"
    for sequence in range(3, 7):
        try:
            cumulative.apply_update(
                STTProviderTurnUpdate(
                    identity=identity,
                    sequence=sequence,
                    stability="stable",
                    assembly="append",
                    text=whitespace,
                )
            )
        except STTNormalizationError as exc:
            assert exc.reason == "provider_result_too_large"
            break
    else:
        pytest.fail("raw whitespace accumulation exceeded the assembly limit")
    assert cumulative.stable_text == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", ["local_cpu_auto", "local_cohere_nano", "local_gigaam"])
async def test_local_write_timeout_keeps_one_quarantined_resource(provider_id: str) -> None:
    local_settings = settings(provider_id)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=local_settings)
    a_start, _a_chunk, a_end = segment_events(ledger, start_sample=500, now=5.0)
    b_start, _b_chunk, b_end = segment_events(ledger, start_sample=600, now=6.0)
    session = ControlledScopedSession()
    session.send_gate.clear()
    factory_calls = 0
    emitted: list[object] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        nonlocal factory_calls
        factory_calls += 1
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda event: emitted.append(event),
        watchdog_resolver=lambda _settings: watchdogs(write_timeout_s=0.01),
    )
    await engine.handle_owned_vad_event(a_start)
    await engine.handle_owned_vad_event(a_end)
    assert engine.cleanup_debt == 1

    await engine.handle_owned_vad_event(b_start)
    await engine.handle_owned_vad_event(b_end)
    terminals = [item for item in emitted if isinstance(item, STTProviderTurnTerminal)]
    assert factory_calls == 1
    assert [item.outcome for item in terminals] == ["failed", "failed"]
    assert terminals[1].failure_reason == "provider_not_ready"

    session.send_gate.set()
    await wait_until(lambda: engine.cleanup_debt == 0)
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "first_outcome", "first_text"),
    [
        ("custom", "empty", ""),
        ("qwen_asr", "final", "alpha"),
    ],
)
async def test_idle_epoch_end_forces_fresh_session_without_replaying_audio(
    provider_id: str,
    first_outcome: str,
    first_text: str,
) -> None:
    provider_settings = settings(provider_id)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=provider_settings)
    first_start, _first_chunk, first_end = segment_events(
        ledger,
        start_sample=1100,
        now=11.0,
    )
    second_start, _second_chunk, second_end = segment_events(
        ledger,
        start_sample=1200,
        now=12.0,
    )
    first = ControlledScopedSession()
    first.terminal_on_seal = (first_outcome, first_text)
    second = ControlledScopedSession()
    second.terminal_on_seal = ("final", "bravo")
    sessions = [first, second]
    emitted: list[object] = []
    factory_epochs: list[str] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, epoch_id: str):
        factory_epochs.append(epoch_id)
        return sessions.pop(0)

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda event: emitted.append(event),
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    await engine.handle_owned_vad_event(first_start)
    await engine.handle_owned_vad_event(first_end)
    first_terminal = next(event for event in emitted if isinstance(event, STTProviderTurnTerminal))
    old_epoch_id = first_terminal.identity.provider_epoch_id
    assert first.emit(
        STTProviderEpochEnded(
            provider_epoch_id=old_epoch_id,
            orderly=True,
            reason="native_idle_end",
        )
    )

    await engine.handle_owned_vad_event(second_start)
    assert ("close",) in first.calls
    assert second.emit(
        STTProviderEpochEnded(
            provider_epoch_id=old_epoch_id,
            orderly=True,
            reason="duplicate_old_epoch_end",
        )
    )
    await engine.handle_owned_vad_event(second_end)
    terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    second_terminal = terminals[-1]
    assert len(factory_epochs) == 2
    assert factory_epochs[0] != factory_epochs[1]
    assert second_terminal.identity.segment == second_start.segment.identity
    assert second_terminal.identity.provider_epoch_id == factory_epochs[1]
    assert (second_terminal.outcome, second_terminal.text) == ("final", "bravo")
    first_identities = {call[1] for call in first.calls if call[0] in ("begin", "send", "seal")}
    second_identities = {call[1] for call in second.calls if call[0] in ("begin", "send", "seal")}
    assert first_identities == {first_terminal.identity}
    assert second_identities == {second_terminal.identity}
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", ["deepgram", "elevenlabs_scribe"])
@pytest.mark.parametrize("hold_confirmation", [False, True], ids=["stop", "watchdog-quarantine"])
async def test_cloud_cleanup_interrupts_blocked_websocket_write(
    monkeypatch, provider_id: str, hold_confirmation: bool
) -> None:
    is_scribe = provider_id == "elevenlabs_scribe"
    clients = []
    received = []
    emitted = []
    blocked = asyncio.Event()
    send_settled = asyncio.Event()
    physical_loss = asyncio.Event()
    confirm_loss = asyncio.get_running_loop().create_future()
    provider_settings = settings(provider_id)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=provider_settings)
    first, denied, fresh = [
        segment_events(ledger, start_sample=600 + index * 100, now=6.0 + index)
        for index in range(3)
    ]
    fresh_start = fresh[0].event
    assert isinstance(fresh_start, SpeechStart)
    fresh_start.pre_roll[:] = 0.4
    fresh_start.chunk[:] = 0.5

    def result(text: str, *, final: bool) -> str:
        if is_scribe:
            kind = "committed_transcript" if final else "partial_transcript"
            return json.dumps({"message_type": kind, "text": text})
        return _deepgram_result(text, from_finalize=final, is_final=final).model_dump_json()

    late_frames = b"".join(
        Frame(Opcode.TEXT, result("retired speech", final=final).encode()).serialize(mask=False)
        for final in (False, True)
    )

    async def handler(connection) -> None:
        audio = []
        received.append(audio)
        if is_scribe:
            await connection.send(
                json.dumps({"message_type": "session_started", "session_id": "s"})
            )
        async for message in connection:
            if not is_scribe and isinstance(message, bytes):
                audio.append(message)
                continue
            frame = json.loads(message)
            if is_scribe and frame["audio_base_64"]:
                audio.append(base64.b64decode(frame["audio_base_64"]))
            if (is_scribe and frame["commit"]) or frame.get("type") == "Finalize":
                await connection.send(result("fresh speech", final=True))

    async with serve(handler, "127.0.0.1", 0, ping_interval=None, close_timeout=0.2) as server:
        port = server.sockets[0].getsockname()[1]

        def redirect(_url, *, create_connection=ClientConnection, **kwargs):
            class ObservedConnection(create_connection):
                def connection_made(self, transport) -> None:
                    super().connection_made(transport)
                    clients.append(self)

                async def send(self, message, *args, **options):
                    if self is clients[0] and not blocked.is_set():
                        self.pause_writing()
                        blocked.set()
                        try:
                            await super().send(message, *args, **options)
                        finally:
                            send_settled.set()
                    else:
                        await super().send(message, *args, **options)

                def connection_lost(self, exc) -> None:
                    if (
                        self is clients[0]
                        and blocked.is_set()
                        and hold_confirmation
                        and not confirm_loss.done()
                    ):
                        self.data_received(late_frames)
                        parent = super()
                        confirm_loss.add_done_callback(lambda _: parent.connection_lost(exc))
                        physical_loss.set()
                        return
                    super().connection_lost(exc)
                    if self is clients[0]:
                        physical_loss.set()

            return connect(
                f"ws://127.0.0.1:{port}",
                create_connection=ObservedConnection,
                proxy=None,
                ping_interval=None,
                close_timeout=0.2,
                **kwargs,
            )

        monkeypatch.setattr(network_clients, "external_websocket_connect", redirect)
        backend: DeepgramRealtimeSTTBackend | ElevenLabsScribeSTTBackend = (
            ElevenLabsScribeSTTBackend(api_key="controlled")
            if is_scribe
            else DeepgramRealtimeSTTBackend(
                api_key="controlled", language="en", stream_label="peer"
            )
        )

        async def factory(_settings, epoch):
            return await backend.open_session(
                projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
            )

        engine = ScopedRecognitionEngine(
            session_factory=factory,
            event_sink=emitted.append,
            watchdog_resolver=lambda _: watchdogs(
                readiness_timeout_s=0.5, write_timeout_s=0.1, final_timeout_s=0.3
            ),
        )
        first_dispatch = asyncio.create_task(engine.handle_owned_vad_event(first[0]))
        try:
            await asyncio.wait_for(blocked.wait(), 1)
            assert not send_settled.is_set()
            if not hold_confirmation:
                await engine.stop()
            await asyncio.wait_for(first_dispatch, 1)
            await asyncio.wait_for(physical_loss.wait(), 1)
            await engine.handle_owned_vad_event(first[2])

            if hold_confirmation:
                await engine.handle_owned_vad_event(denied[0])
                await engine.handle_owned_vad_event(denied[2])
                assert len(clients) == 1 and engine.cleanup_debt == 1
                confirm_loss.set_result(None)
                await engine.stop()

            await asyncio.wait_for(send_settled.wait(), 1)
            await wait_until(lambda: engine.cleanup_debt == 0)
            await engine.handle_owned_vad_event(fresh[0])
            await engine.handle_owned_vad_event(fresh[2])
            await wait_until(
                lambda: any(
                    isinstance(event, STTProviderTurnTerminal) and event.outcome == "final"
                    for event in emitted
                )
            )
            assert len(received) == 2
            assert received[1] == [
                float32_to_pcm16le_bytes(fresh_start.pre_roll),
                float32_to_pcm16le_bytes(fresh_start.chunk),
            ]
            terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
            expected = (
                [
                    (first, "failed", "provider_send_timeout"),
                    (denied, "failed", "provider_not_ready"),
                ]
                if hold_confirmation
                else [(first, "cancelled", "stopped")]
            )
            assert [
                (event.identity.segment, event.outcome, event.failure_reason)
                for event in terminals[:-1]
            ] == [(turn[0].segment.identity, outcome, reason) for turn, outcome, reason in expected]
            assert (terminals[-1].identity.segment, terminals[-1].text) == (
                fresh[0].segment.identity,
                "fresh speech",
            )
            assert (
                terminals[-1].identity.provider_epoch_id != terminals[0].identity.provider_epoch_id
            )
            assert not any("retired speech" in getattr(event, "text", "") for event in emitted)
        finally:
            if not confirm_loss.done():
                confirm_loss.set_result(None)
            if clients and not clients[0].transport.is_closing():
                clients[0].transport.abort()
            await first_dispatch
            await engine.close()


@pytest.mark.asyncio
async def test_cloud_cleanup_quarantines_one_epoch_until_physical_release() -> None:
    cloud_settings = settings("deepgram")
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=cloud_settings)
    segments = [
        segment_events(ledger, start_sample=600 + index * 100, now=6.0 + index)
        for index in range(3)
    ]
    session = BarrierCleanupScopedSession()
    session.terminal_on_seal = ("failed", "")
    factory_calls = 0
    emitted: list[object] = []
    provider_failures: list[Exception] = []
    backend_closes: list[None] = []

    async def close_backend() -> None:
        backend_closes.append(None)

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        nonlocal factory_calls
        factory_calls += 1
        return session

    async def release_on_teardown() -> None:
        try:
            await asyncio.sleep(10)
        finally:
            session.stop_gate.set()
            session.close_gate.set()

    teardown_release = asyncio.create_task(release_on_teardown())

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda event: emitted.append(event),
        terminal_failure_sink=lambda exc: provider_failures.append(exc),
        backend_close=close_backend,
        watchdog_resolver=lambda _settings: watchdogs(
            readiness_timeout_s=0.01,
            drain_timeout_s=0.01,
        ),
        event_drain_timeout_s=0.01,
    )
    first_start, _first_chunk, first_end = segments[0]
    await engine.handle_owned_vad_event(first_start)
    await engine.handle_owned_vad_event(first_end)
    await wait_until(lambda: session.stop_cancellations == 1)

    for start, _chunk, end in segments[1:]:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)

    terminals = [item for item in emitted if isinstance(item, STTProviderTurnTerminal)]
    assert factory_calls == 1
    assert engine.cleanup_debt == 1
    assert len(terminals) == 3
    assert [item.outcome for item in terminals] == ["failed", "failed", "failed"]
    assert [item.failure_reason for item in terminals[1:]] == [
        "provider_not_ready",
        "provider_not_ready",
    ]
    assert len(provider_failures) == 1
    assert session.calls.count(("stop",)) == 1
    assert session.calls.count(("close",)) == 0

    await asyncio.wait_for(engine.abort_for_toggle_off(), timeout=0.05)
    await asyncio.wait_for(engine.close_backend(), timeout=0.05)
    assert engine.cleanup_debt == 1
    assert backend_closes == []
    assert len(provider_failures) == 1

    session.stop_gate.set()
    await wait_until(lambda: session.close_cancellations == 1)
    assert engine.cleanup_debt == 1
    session.close_gate.set()
    await wait_until(lambda: engine.cleanup_debt == 0)
    assert backend_closes == [None]
    assert session.calls.count(("stop_done",)) == 1
    assert session.calls.count(("close",)) == 1
    assert session.calls.count(("close_done",)) == 1
    teardown_release.cancel()
    await asyncio.gather(teardown_release, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("close_failure", ["cancelled", "exception"])
@pytest.mark.parametrize("retry_safe", [True, None])
async def test_unconfirmed_retry_safe_cleanup_keeps_resources_owned_until_reclaim_and_shutdown(
    close_failure: str, retry_safe: bool | None
) -> None:
    class ResourceSession(ControlledScopedSession):
        def __init__(self, outcome: str, text: str) -> None:
            super().__init__()
            self.resource = socket.socket()
            self.release = asyncio.Event()
            self.close_entered = asyncio.Event()
            self.close_exited = asyncio.Event()
            self.terminal_on_seal = (outcome, text)
            if retry_safe is not None:
                self.readiness_retry_safe = retry_safe

        async def close(self) -> None:
            self.close_entered.set()
            try:
                if not self.release.is_set():
                    if close_failure == "exception":
                        raise OSError("physical resource still open")
                    await self.release.wait()
                self.resource.close()
                await super().close()
            finally:
                self.close_exited.set()

    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("deepgram"))
    segments = [
        segment_events(ledger, start_sample=index * 100, now=float(index)) for index in range(3)
    ]
    sessions: list[ResourceSession] = []
    emitted: list[object] = []
    backend_closes: list[None] = []

    async def factory(_settings, _epoch):
        session = (
            ResourceSession("failed", "") if not sessions else ResourceSession("final", "fresh")
        )
        sessions.append(session)
        return session

    async def close_backend() -> None:
        backend_closes.append(None)

    def open_resources() -> int:
        return sum(session.resource.fileno() >= 0 for session in sessions)

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=emitted.append,
        backend_close=close_backend,
        watchdog_resolver=lambda _: watchdogs(
            readiness_timeout_s=0.05,
            drain_timeout_s=0.01,
        ),
        event_drain_timeout_s=0.05,
    )
    try:
        await engine.handle_owned_vad_event(segments[0][0])
        await engine.handle_owned_vad_event(segments[0][2])
        first = sessions[0]
        await asyncio.wait_for(first.close_entered.wait(), timeout=1)
        await asyncio.wait_for(first.close_exited.wait(), timeout=1)
        await wait_until(lambda: not engine._cleanup_tasks)
        assert engine.cleanup_debt == 1 and open_resources() == 1
        assert getattr(first, "readiness_retry_safe", True)
        old_identity = first.requests[0].identity
        assert first.emit(
            STTProviderTurnTerminal(
                old_identity,
                outcome="final",
                text="obsolete",
                text_authority="authoritative",
            )
        )

        await engine.handle_owned_vad_event(segments[1][0])
        await engine.handle_owned_vad_event(segments[1][2])
        assert len(sessions) == 1 and open_resources() == 1
        assert engine.cleanup_debt == 1
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert [event.outcome for event in terminals] == ["failed", "failed"]
        assert terminals[-1].failure_reason == "provider_not_ready"

        first.release.set()
        await engine.abort(reason="toggle_off")
        await engine.handle_owned_vad_event(segments[2][0])
        await engine.handle_owned_vad_event(segments[2][2])
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert [(event.outcome, event.text) for event in terminals] == [
            ("failed", ""),
            ("failed", ""),
            ("final", "fresh"),
        ]
        assert len(sessions) == 2 and open_resources() == 1
        assert engine.cleanup_debt == 0
        assert first.resource.fileno() == -1
        assert [request.identity.segment for request in sessions[1].requests] == [
            segments[2][0].segment.identity
        ]

        with pytest.raises(RuntimeError, match="provider_resource_quarantined"):
            await engine.close_backend_and_wait()
        await wait_until(lambda: not engine._cleanup_tasks)
        assert open_resources() == 1 and engine.cleanup_debt == 1
        assert backend_closes == []
        sessions[1].release.set()
        await engine.close_backend_and_wait()
        assert open_resources() == 0 and engine.cleanup_debt == 0
        assert backend_closes == [None]
    finally:
        for session in sessions:
            session.release.set()
        try:
            await engine.close_backend_and_wait()
        finally:
            for session in sessions:
                session.resource.close()


@pytest.mark.asyncio
async def test_recovery_is_three_attempts_with_point_eight_and_one_point_six_backoff() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    start, _chunk, end = segment_events(ledger, start_sample=800, now=8.0)
    attempts = 0
    delays: list[float] = []
    emitted: list[object] = []
    terminal_failures: list[Exception] = []

    async def failing_factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        nonlocal attempts
        attempts += 1
        raise ConnectionError("offline")

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    engine = ScopedRecognitionEngine(
        session_factory=failing_factory,
        event_sink=lambda event: emitted.append(event),
        watchdog_resolver=lambda _settings: STTRecognitionWatchdogs(),
        sleep=record_sleep,
        terminal_failure_sink=lambda failure: terminal_failures.append(failure),
    )
    await engine.handle_owned_vad_event(start)
    await engine.handle_owned_vad_event(end)

    assert attempts == 3
    assert delays == [0.8, 1.6]
    terminal = next(item for item in emitted if isinstance(item, STTProviderTurnTerminal))
    assert terminal.outcome == "failed"
    assert terminal.failure_reason == "provider_not_ready"
    assert len(terminal_failures) == 1
    assert terminal_failures[0].diagnostic_id
    assert terminal_failures[0].channel == engine.channel
    assert terminal.failure_diagnostics is not None
    assert terminal.failure_diagnostics.fields["outcome"] == "failed"
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["timeout", "network", "service_unavailable", "rate_limit"])
async def test_connection_cooldown_retries_new_audio_after_repeated_outages(cause: str) -> None:
    class StatusError(RuntimeError):
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            super().__init__("temporarily unavailable")

    unavailable = {
        "timeout": TimeoutError("unavailable"),
        "network": ConnectionError("unavailable"),
        "service_unavailable": StatusError(503),
        "rate_limit": StatusError(429),
    }[cause]
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    failures: list[object] = []
    attempts: list[float] = []
    session = ControlledScopedSession()
    session.terminal_on_seal = ("final", "recovered speech")

    async def factory(_settings, _epoch):
        attempts.append(clock.now())
        if len(attempts) <= 6:
            raise RuntimeError("connection failed") from unavailable
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        channel="peer",
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        monotonic_clock=clock.now,
        sleep=lambda _delay: asyncio.sleep(0),
        watchdog_resolver=lambda _: watchdogs(connect_recovery_cooldown_s=30.0),
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    times = (0.0, 29.999, 30.0, 59.999, 60.0)
    starts: list[OwnedVadEvent] = []
    try:
        for index, now in enumerate(times):
            await clock.advance_to(now)
            start, chunk, end = segment_events(ledger, start_sample=800 + index * 20, now=now)
            starts.append(start)
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(chunk)
            await engine.handle_owned_vad_event(end)
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert attempts == [0.0] * 3 + [30.0] * 3 + [60.0]
        assert [
            (event.outcome, (event.channel_availability is STTChannelAvailability.RECOVERING))
            for event in terminals
        ] == [
            ("failed", True),
            ("failed", True),
            ("failed", True),
            ("failed", True),
            ("final", False),
        ]
        assert terminals[-1].text == "recovered speech"
        assert [request.identity.segment for request in session.requests] == [
            starts[-1].segment.identity
        ]
        assert sum(call[3] for call in session.calls if call[0] == "send") == 20
        failure_diagnostics = [event.failure_diagnostics for event in terminals[:-1]]
        assert all(diagnostics is not None for diagnostics in failure_diagnostics)
        assert len({diagnostics.diagnostic_id for diagnostics in failure_diagnostics}) == 4
        assert len({diagnostics.cause_id for diagnostics in failure_diagnostics}) == 1
        assert failures == []
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cause", ["auth", "configuration", "quota", "tls", "missing_certificate", "unknown"]
)
async def test_connection_cooldown_does_not_reopen_permanent_failures(cause: str) -> None:
    class StatusError(RuntimeError):
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            super().__init__("rejected")

    rejection = {
        "auth": StatusError(401),
        "configuration": StatusError(400),
        "quota": StatusError(402),
        "tls": ssl.SSLCertVerificationError("certificate rejected"),
        "missing_certificate": FileNotFoundError("certificate file missing"),
        "unknown": RuntimeError("unclassified failure"),
    }[cause]
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    failures: list[object] = []
    attempts = 0
    recovered = ControlledScopedSession()
    recovered.terminal_on_seal = ("final", "must not be admitted")

    async def factory(_settings, _epoch):
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise RuntimeError("connection failed") from rejection
        return recovered

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        monotonic_clock=clock.now,
        sleep=lambda _delay: asyncio.sleep(0),
        watchdog_resolver=lambda _: watchdogs(connect_recovery_cooldown_s=30.0),
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    try:
        for index, now in enumerate((0.0, 60.0)):
            await clock.advance_to(now)
            start, _chunk, end = segment_events(ledger, start_sample=1000 + index * 20, now=now)
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(end)
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert [
            (event.outcome, (event.channel_availability is STTChannelAvailability.RECOVERING))
            for event in terminals
        ] == [
            ("failed", False),
            ("failed", False),
        ]
        assert attempts == 3
        assert len(failures) == 1
        assert recovered.requests == []
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_toggle_off_clears_connection_cooldown_for_explicit_reenable() -> None:
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    failures: list[object] = []
    attempts = 0
    recovered = ControlledScopedSession()
    recovered.terminal_on_seal = ("final", "fresh activation")

    async def factory(_settings, _epoch):
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise TimeoutError("unavailable")
        return recovered

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        monotonic_clock=clock.now,
        sleep=lambda _delay: asyncio.sleep(0),
        watchdog_resolver=lambda _: watchdogs(connect_recovery_cooldown_s=30.0),
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    start, _chunk, end = segment_events(ledger, start_sample=1200, now=0.0)
    try:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        await engine.abort_for_toggle_off()
        await clock.advance_to(1.0)
        fresh = PeerAudioSegmentLedger(activation_generation=2, settings=settings("qwen_audio"))
        start, _chunk, end = segment_events(fresh, start_sample=1300, now=1.0)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert [(event.outcome, event.text) for event in terminals] == [
            ("failed", ""),
            ("final", "fresh activation"),
        ]
        assert terminals[-1].identity.segment.activation_generation == 2
        assert attempts == 4
        assert failures == []
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["toggle_off", "close_backend"])
async def test_stopping_cooldown_recovery_reclaims_late_connection(stop: str) -> None:
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    failures: list[object] = []
    attempts = 0
    open_gate = asyncio.Event()
    late = ControlledScopedSession()
    late.terminal_on_seal = ("final", "must not publish")

    async def factory(_settings, _epoch):
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise TimeoutError("unavailable")
        await open_gate.wait()
        return late

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        monotonic_clock=clock.now,
        sleep=lambda _delay: asyncio.sleep(0),
        watchdog_resolver=lambda _: watchdogs(
            readiness_timeout_s=1.0, connect_recovery_cooldown_s=30.0
        ),
        event_drain_timeout_s=0.01,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    start, _chunk, end = segment_events(ledger, start_sample=1400, now=0.0)
    pending = None
    try:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        await clock.advance_to(30.0)
        next_start, _chunk, _end = segment_events(ledger, start_sample=1500, now=30.0)
        pending = asyncio.create_task(engine.handle_owned_vad_event(next_start))
        await wait_until(lambda: attempts == 4)
        if stop == "toggle_off":
            await engine.abort_for_toggle_off()
        else:
            await engine.close_backend()
        open_gate.set()
        await pending
        await wait_until(lambda: engine.cleanup_debt == 0)
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert [
            (event.outcome, (event.channel_availability is STTChannelAvailability.RECOVERING))
            for event in terminals
        ] == [("failed", True)]
        assert late.requests == []
        assert ("close",) in late.calls
        assert failures == []
    finally:
        open_gate.set()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        await engine.close()


@pytest.mark.asyncio
async def test_ready_then_failed_epochs_exhaust_one_recovery_episode() -> None:
    emitted: list[object] = []
    sessions: list[ControlledScopedSession] = []

    class ReadyThenFailedSession(ControlledScopedSession):
        async def begin_turn(self, request: STTProviderTurnRequest) -> None:
            await super().begin_turn(request)
            self.buffer.put(
                STTProviderEpochEnded(
                    provider_epoch_id=request.identity.provider_epoch_id,
                    orderly=False,
                    reason="ready_then_failed",
                    provider_turn_id=request.identity.provider_turn_id,
                    failure_retryable=True,
                )
            )

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ReadyThenFailedSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda event: emitted.append(event),
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())

    for index in range(4):
        start, _chunk, end = segment_events(
            ledger,
            start_sample=1000 + index * 20,
            now=10.0 + index,
        )
        await engine.handle_owned_vad_event(start)
        await asyncio.sleep(0)
        await engine.handle_owned_vad_event(end)

    terminals = [item for item in emitted if isinstance(item, STTProviderTurnTerminal)]
    assert len(sessions) == 3
    assert [terminal.outcome for terminal in terminals] == ["failed"] * 4
    assert [terminal.failure_reason for terminal in terminals[:3]] == ["ready_then_failed"] * 3
    assert terminals[3].failure_reason == "provider_not_ready"
    await engine.close()


async def finish_soniox_turn(
    engine: ScopedRecognitionEngine,
    session: ControlledScopedSession,
    end: OwnedVadEvent,
    *,
    retryable: bool,
    reason: str = "soniox_receive_failed",
) -> STTProviderTurnIdentity:
    identity = session.requests[-1].identity
    session.emit(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="failed",
            failure_reason=reason,
            failure_retryable=retryable,
            epoch_disposition="retire",
        )
    )
    await engine.handle_owned_vad_event(end)
    return identity


@pytest.mark.asyncio
async def test_soniox_transient_recovers_next_utterance_without_replaying_failed_audio() -> None:
    emitted: list[object] = []
    sessions: list[ControlledScopedSession] = []
    delays: list[float] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        sessions.append(session)
        return session

    async def sleep(delay: float) -> None:
        delays.append(delay)

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        channel="self",
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(
            connect_retry_base_s=0.8, connect_retry_max_s=1.6
        ),
        sleep=sleep,
        session_lifetime_enabled=False,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    first_start, _first_chunk, first_end = segment_events(ledger, start_sample=2000, now=20.0)
    second_start, _second_chunk, second_end = segment_events(ledger, start_sample=2020, now=21.0)
    await engine.handle_owned_vad_event(first_start)
    first_identity = await finish_soniox_turn(engine, sessions[0], first_end, retryable=True)
    await wait_until(lambda: ("close",) in sessions[0].calls)
    await engine.handle_owned_vad_event(second_start)
    second_identity = sessions[1].requests[0].identity
    sessions[1].terminal_on_seal = ("final", "recognized")
    await engine.handle_owned_vad_event(second_end)
    terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    assert [
        (item.outcome, (item.channel_availability is STTChannelAvailability.RECOVERING))
        for item in terminals
    ] == [
        ("failed", True),
        ("final", False),
    ]
    assert terminals[0].failure_reason == "soniox_receive_failed"
    assert terminals[0].failure_retryable
    assert first_identity.provider_epoch_id != second_identity.provider_epoch_id
    assert [call[0] for call in sessions[1].calls].count("send") == 2
    assert delays == [0.8]
    await engine.close()


@pytest.mark.asyncio
async def test_soniox_write_timeout_cancels_write_and_recovers_new_epoch() -> None:
    emitted: list[object] = []
    sessions: list[ControlledScopedSession] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        if not sessions:
            session.send_gate.clear()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        channel="self",
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(write_timeout_s=0.01),
        session_lifetime_enabled=False,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    start, _chunk, end = segment_events(ledger, start_sample=2100, now=21.0)
    successor_start, _chunk, successor_end = segment_events(ledger, start_sample=2120, now=22.0)
    await engine.handle_owned_vad_event(start)
    await engine.handle_owned_vad_event(end)
    await wait_until(lambda: ("close",) in sessions[0].calls)
    sessions[0].send_gate.set()
    await engine.handle_owned_vad_event(successor_start)
    sessions[1].terminal_on_seal = ("final", "next")
    await engine.handle_owned_vad_event(successor_end)
    terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    assert terminals[0].failure_reason == "provider_send_timeout"
    assert terminals[0].failure_retryable
    assert terminals[0].channel_availability is STTChannelAvailability.RECOVERING
    assert terminals[1].outcome == "final"
    assert len([call for call in sessions[0].calls if call[0] == "send_done"]) == 0
    assert len([call for call in sessions[1].calls if call[0] == "send"]) == 2
    await engine.close()


@pytest.mark.asyncio
async def test_soniox_three_transient_turn_failures_exhaust_episode_and_final_resets_it() -> None:
    emitted: list[object] = []
    failures: list[Exception] = []
    sessions: list[ControlledScopedSession] = []
    delays: list[float] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        sessions.append(session)
        return session

    async def sleep(delay: float) -> None:
        delays.append(delay)

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        channel="self",
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _settings: watchdogs(
            connect_retry_base_s=0.8, connect_retry_max_s=1.6
        ),
        sleep=sleep,
        session_lifetime_enabled=False,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    for index in range(4):
        start, _chunk, end = segment_events(
            ledger, start_sample=3000 + 20 * index, now=30.0 + index
        )
        await engine.handle_owned_vad_event(start)
        if index < 3:
            await finish_soniox_turn(engine, sessions[index], end, retryable=True)
            await wait_until(lambda: ("close",) in sessions[index].calls)
        else:
            await engine.handle_owned_vad_event(end)
    terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    assert len(sessions) == 3
    assert [
        (item.channel_availability is STTChannelAvailability.RECOVERING) for item in terminals
    ] == [True, True, False, False]
    assert [item.failure_reason for item in terminals[:3]] == ["soniox_receive_failed"] * 3
    assert delays == [0.8, 1.6]
    assert len(failures) == 1
    await engine.close()

    reset_sessions: list[ControlledScopedSession] = []
    reset_events: list[object] = []

    async def reset_factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        reset_sessions.append(session)
        return session

    reset = ScopedRecognitionEngine(
        session_factory=reset_factory,
        channel="self",
        event_sink=reset_events.append,
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    fresh = PeerAudioSegmentLedger(activation_generation=2, settings=settings("soniox"))
    for index in range(3):
        start, _chunk, end = segment_events(fresh, start_sample=4000 + index * 20, now=40.0 + index)
        await reset.handle_owned_vad_event(start)
        if index == 1:
            reset_sessions[-1].terminal_on_seal = ("final", "recovered")
            await reset.handle_owned_vad_event(end)
            reset_sessions[-1].terminal_on_seal = None
        else:
            await finish_soniox_turn(reset, reset_sessions[-1], end, retryable=True)
        if index != 1:
            await wait_until(lambda: ("close",) in reset_sessions[-1].calls)
    assert [
        (item.channel_availability is STTChannelAvailability.RECOVERING)
        for item in reset_events
        if isinstance(item, STTProviderTurnTerminal)
    ] == [True, False, True]
    await reset.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_soniox_fatal_provider_terminal_never_opens_another_epoch(channel: str) -> None:
    emitted: list[object] = []
    sessions: list[ControlledScopedSession] = []
    failures: list[Exception] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        channel=cast(Any, channel),
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    for index in range(3):
        start, _chunk, end = segment_events(
            ledger, start_sample=5000 + 20 * index, now=50.0 + index
        )
        await engine.handle_owned_vad_event(start)
        if index == 0:
            await finish_soniox_turn(
                engine, sessions[0], end, retryable=False, reason="soniox_request_failed"
            )
            await wait_until(lambda: ("close",) in sessions[0].calls)
        else:
            await engine.handle_owned_vad_event(end)
    terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    assert len(sessions) == 1
    assert terminals[0].failure_reason == "soniox_request_failed"
    assert not any(
        (item.channel_availability is STTChannelAvailability.RECOVERING) for item in terminals
    )
    assert len(failures) == 1
    await engine.close()


def test_normalizer_preserves_provider_retryability_and_engine_recovery_metadata() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    start, _chunk, _end = segment_events(ledger, start_sample=6000, now=60.0)
    identity = STTProviderTurnIdentity(start.segment.identity, "epoch", "turn")
    normalized = STTScopedTurnNormalizer(identity).apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="failed",
            failure_reason="soniox_request_failed",
            epoch_disposition="retire",
            failure_retryable=True,
            channel_availability=(
                STTChannelAvailability.RECOVERING if True else STTChannelAvailability.UNAVAILABLE
            ),
        )
    )
    assert normalized.failure_reason == "soniox_request_failed"
    assert normalized.failure_retryable is True
    assert (normalized.channel_availability is STTChannelAvailability.RECOVERING) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["backoff", "opening"])
async def test_soniox_toggle_during_recovery_never_installs_late_epoch(phase: str) -> None:
    emitted: list[object] = []
    failures: list[Exception] = []
    sessions: list[ControlledScopedSession] = []
    sleep_gate = asyncio.Event()
    open_gate = asyncio.Event()

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        sessions.append(session)
        if len(sessions) == 2:
            await open_gate.wait()
        return session

    async def sleep(_delay: float) -> None:
        await sleep_gate.wait()

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        channel="self",
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _settings: watchdogs(readiness_timeout_s=0.5),
        sleep=sleep,
        session_lifetime_enabled=False,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    first_start, _chunk, first_end = segment_events(ledger, start_sample=7000, now=70.0)
    next_start, _chunk, _next_end = segment_events(ledger, start_sample=7020, now=71.0)
    await engine.handle_owned_vad_event(first_start)
    await finish_soniox_turn(engine, sessions[0], first_end, retryable=True)
    await wait_until(lambda: ("close",) in sessions[0].calls)
    pending_start = asyncio.create_task(engine.handle_owned_vad_event(next_start))
    await asyncio.sleep(0)
    if phase == "opening":
        sleep_gate.set()
        await wait_until(lambda: len(sessions) == 2)
    await engine.abort_for_toggle_off()
    sleep_gate.set()
    open_gate.set()
    await pending_start
    if phase == "opening":
        await wait_until(lambda: ("close",) in sessions[1].calls)
    assert len(sessions) == (1 if phase == "backoff" else 2)
    if phase == "opening":
        assert not any(call[0] == "begin" for call in sessions[1].calls)
    assert len([event for event in emitted if isinstance(event, STTProviderTurnTerminal)]) == 1
    assert not failures
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["backoff", "opening"])
async def test_soniox_local_server_cancelled_recovery_never_activates_late_connection(
    phase: str,
) -> None:
    sessions = []
    failures = []
    requests = []
    configurations = []
    error_gate = asyncio.Event()
    backoff_started = asyncio.Event()
    backoff_release = asyncio.Event()
    opening_started = asyncio.Event()
    opening_release = asyncio.Event()
    opening_closed = asyncio.Event()

    async def process_request(connection, request):
        requests.append(request.headers.get("Authorization") == "Bearer local-cancel-key")
        if len(requests) == 2:
            opening_started.set()
            await opening_release.wait()

    async def handler(connection) -> None:
        configurations.append(json.loads(await connection.recv()))
        if len(configurations) == 2:
            await connection.wait_closed()
            opening_closed.set()
            return
        await error_gate.wait()
        await connection.send(
            json.dumps({"error_code": 429, "error_type": "max_concurrent_connections_reached"})
        )
        await connection.close()

    async def sleep(delay: float) -> None:
        if delay <= 1.6:
            backoff_started.set()
            await backoff_release.wait()
        else:
            await asyncio.sleep(delay)

    async with serve(
        handler, "127.0.0.1", 0, process_request=process_request, ping_interval=None
    ) as server:
        host, port = server.sockets[0].getsockname()[:2]
        backend = SonioxRealtimeSTTBackend(
            api_key="local-cancel-key", language_hints=["en"], endpoint=f"ws://{host}:{port}"
        )

        async def factory(_settings: AudioSegmentSettingsSnapshot, epoch: str):
            session = await backend.open_session(
                projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
            )
            sessions.append(session)
            return session

        engine = ScopedRecognitionEngine(
            session_factory=factory,
            event_sink=lambda _event: None,
            terminal_failure_sink=failures.append,
            watchdog_resolver=lambda _settings: watchdogs(readiness_timeout_s=2),
            sleep=sleep,
        )
        ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
        start, _chunk, end = segment_events(ledger, start_sample=7000, now=70.0)
        next_start, _chunk, _end = segment_events(ledger, start_sample=7020, now=71.0)
        pending = None
        try:
            await engine.handle_owned_vad_event(start)
            error_gate.set()
            await wait_until(lambda: sessions[0]._recv_task.done())
            await engine.handle_owned_vad_event(end)
            await wait_until(lambda: sessions[0]._ws is None)
            pending = asyncio.create_task(engine.handle_owned_vad_event(next_start))
            await asyncio.wait_for(backoff_started.wait(), timeout=1)
            if phase == "opening":
                backoff_release.set()
                await asyncio.wait_for(opening_started.wait(), timeout=1)
            await engine.abort_for_toggle_off()
            backoff_release.set()
            opening_release.set()
            await asyncio.wait_for(pending, timeout=1)
            if phase == "opening":
                await asyncio.wait_for(opening_closed.wait(), timeout=1)
            assert requests == [True] * (2 if phase == "opening" else 1)
            assert len(configurations) == len(sessions) == (2 if phase == "opening" else 1)
            assert all("api_key" not in config for config in configurations)
            assert all(session._ws is None for session in sessions)
            assert all(
                task.done()
                for session in sessions
                for task in (session._send_task, session._recv_task, session._keepalive_task)
            )
            assert not failures
        finally:
            error_gate.set()
            backoff_release.set()
            opening_release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        ({"error_code": 401, "error_type": "unauthenticated"}, False),
        ({"error_code": 400, "error_type": "invalid_request"}, False),
        ({"error_code": 403, "error_type": "permission_denied"}, False),
        ({"error_code": 429, "error_type": "limit_exceeded"}, True),
        ({"error_code": 429, "error_type": "max_concurrent_connections_reached"}, True),
        ({"error_code": 429, "error": "legacy"}, True),
        ({"error_code": 429, "error_type": "unknown"}, False),
        ({"error_code": 429, "error_type": "unauthenticated"}, False),
        ({"error_code": 429, "error_type": None}, False),
        ({"error_code": 401, "error_type": "max_concurrent_connections_reached"}, False),
        ({}, True),
    ],
    ids=[
        "early401",
        "early400",
        "early403",
        "limit",
        "concurrency-limit",
        "legacy-limit",
        "unknown-type",
        "contradictory-type",
        "null-type",
        "mismatched-code",
        "closure-only",
    ],
)
async def test_soniox_error_before_configuration_send_prioritizes_structured_failure(
    channel: str, error: dict[str, object], retryable: bool, monkeypatch, caplog
) -> None:
    requests = []
    clients = []
    configurations = []
    failures = []
    delays = []
    emitted = []
    marker = "early-start-private-key"
    original_send = ClientConnection.send

    async def send_after_server_close(connection, payload, **kwargs):
        clients.append(connection)
        await asyncio.wait_for(connection.wait_closed(), timeout=1)
        return await original_send(connection, payload, **kwargs)

    monkeypatch.setattr(ClientConnection, "send", send_after_server_close)

    async def handler(connection):
        requests.append(
            connection.request.headers.get("Authorization") == f"Bearer {marker}"
            and "Sec-WebSocket-Protocol" not in connection.request.headers
        )
        await connection.send(json.dumps({"tokens": []}))
        if error:
            await connection.send(json.dumps({**error, "error_message": marker}))
        await connection.close(code=1000)
        async for message in connection:
            configurations.append(message)

    async def sleep(delay):
        delays.append(delay)

    async with serve(handler, "127.0.0.1", 0, ping_interval=None) as server:
        host, port = server.sockets[0].getsockname()[:2]
        backend = SonioxRealtimeSTTBackend(
            api_key=marker, language_hints=["en"], endpoint=f"ws://{host}:{port}"
        )

        async def factory(_settings, epoch):
            assert all(client.close_code == 1000 for client in clients)
            return await backend.open_session(
                projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
            )

        engine = ScopedRecognitionEngine(
            session_factory=factory,
            channel=cast(Any, channel),
            event_sink=emitted.append,
            terminal_failure_sink=failures.append,
            watchdog_resolver=lambda _settings: watchdogs(
                readiness_timeout_s=2, connect_retry_base_s=0.8, connect_retry_max_s=1.6
            ),
            sleep=sleep,
        )
        ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
        try:
            with caplog.at_level(logging.INFO):
                for index in range(3):
                    start, _chunk, end = segment_events(
                        ledger, start_sample=7500 + index * 20, now=75.0 + index
                    )
                    await engine.handle_owned_vad_event(start)
                    await engine.handle_owned_vad_event(end)
                attempts = 3 if retryable else 1
                assert requests == [True] * attempts
                assert len(clients) == attempts
                assert configurations == []
                assert len(failures) == 1
                if error and not retryable:
                    assert failures[0].code == "stt.soniox_request_failed"
                    assert failures[0].channel == channel
                assert delays == ([0.8, 1.6] if retryable else [])
                assert engine._session is None
                assert not engine.cleanup_debt
                assert not engine._factory_tasks
                assert all(client.close_code == 1000 for client in clients)
                assert marker not in caplog.text
                assert all(marker not in str(failure) for failure in failures)
                assert (
                    len([event for event in emitted if isinstance(event, STTProviderTurnTerminal)])
                    == 3
                )
        finally:
            await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize(
    ("error", "retryable", "idle"),
    [
        ({"error_code": 401, "error_type": "unauthenticated"}, False, False),
        ({"error_code": 401, "error_type": "unauthenticated"}, False, True),
        ({"error_code": 400, "error_type": "invalid_request"}, False, False),
        ({"error_code": 403, "error_type": "permission_denied"}, False, False),
        ({"error_code": 429, "error_type": "limit_exceeded"}, True, False),
        ({"error_code": 429, "error_type": "max_concurrent_connections_reached"}, True, False),
        ({"error_code": 429, "error": "legacy"}, True, False),
        ({"error_code": 429, "error_type": "unknown"}, False, False),
        ({"error_code": 429, "error_type": "unauthenticated"}, False, False),
        ({"error_code": 401, "error_type": "max_concurrent_connections_reached"}, False, False),
    ],
)
async def test_soniox_post_connect_error_releases_epochs_and_bounds_recovery(
    channel: str, error: dict[str, object], retryable: bool, idle: bool, caplog
) -> None:
    emitted: list[object] = []
    sessions = []
    failures: list[Exception] = []
    delays: list[float] = []
    gates: list[asyncio.Event] = []
    closed: list[bool] = []
    authenticated: list[bool] = []
    configurations: list[dict[str, object]] = []
    marker = "local-runtime-private-key"

    async def handler(connection) -> None:
        gate = asyncio.Event()
        gates.append(gate)
        closed.append(False)
        index = len(gates) - 1
        authenticated.append(
            connection.request.headers.get("Authorization") == f"Bearer {marker}"
            and "Sec-WebSocket-Protocol" not in connection.request.headers
        )
        configurations.append(json.loads(await connection.recv()))
        if idle:
            async for message in connection:
                if isinstance(message, str) and json.loads(message).get("type") == "finalize":
                    await connection.send(
                        json.dumps({"tokens": [{"text": "<fin>", "is_final": True}]})
                    )
                    break
        await gate.wait()
        await connection.send(json.dumps({**error, "error_message": marker}))
        await connection.close(code=1000)
        closed[index] = True

    async def sleep(delay: float) -> None:
        if delay <= 1.6:
            delays.append(delay)
        else:
            await asyncio.sleep(delay)

    async with serve(handler, "127.0.0.1", 0, ping_interval=None) as server:
        host, port = server.sockets[0].getsockname()[:2]
        backend = SonioxRealtimeSTTBackend(
            api_key=marker,
            endpoint=f"ws://{host}:{port}",
            language_hints=["en"],
            keepalive_interval_s=0.01,
        )

        async def factory(_settings: AudioSegmentSettingsSnapshot, epoch: str):
            assert all(closed)
            assert all(session._ws is None for session in sessions)
            session = await backend.open_session(
                projection=STTSessionProjection(mode="scoped", provider_epoch_id=epoch)
            )
            sessions.append(session)
            return session

        engine = ScopedRecognitionEngine(
            session_factory=factory,
            channel=cast(Any, channel),
            event_sink=emitted.append,
            terminal_failure_sink=failures.append,
            watchdog_resolver=lambda _settings: watchdogs(
                connect_retry_base_s=0.8, connect_retry_max_s=1.6
            ),
            sleep=sleep,
            session_lifetime_enabled=False,
        )
        ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
        attempts = 3 if retryable else 1
        try:
            with caplog.at_level(logging.INFO):
                for index in range(attempts + 2):
                    start, _chunk, end = segment_events(
                        ledger, start_sample=8000 + index * 20, now=80.0 + index
                    )
                    await engine.handle_owned_vad_event(start)
                    if index < attempts:
                        await wait_until(lambda: len(gates) == index + 1)
                        if idle:
                            await engine.handle_owned_vad_event(end)
                            await wait_until(
                                lambda: any(
                                    isinstance(event, STTProviderTurnTerminal)
                                    and event.outcome == "empty"
                                    for event in emitted
                                )
                            )
                        gates[index].set()
                        await wait_until(lambda: sessions[index]._recv_task.done())
                        if not idle:
                            await engine.handle_owned_vad_event(end)
                        await wait_until(lambda: sessions[index]._ws is None and closed[index])
                    else:
                        await engine.handle_owned_vad_event(end)
                assert len(sessions) == attempts
                assert len(failures) == 1
                terminals = [
                    event for event in emitted if isinstance(event, STTProviderTurnTerminal)
                ]
                if not idle:
                    assert [event.failure_retryable for event in terminals[:attempts]] == [
                        retryable
                    ] * attempts
                    assert [
                        (event.channel_availability is STTChannelAvailability.RECOVERING)
                        for event in terminals[:attempts]
                    ] == ([True, True, False] if retryable else [False])
                assert delays == ([0.8, 1.6] if retryable else [])
                assert authenticated == [True] * attempts
                assert all("api_key" not in config for config in configurations)
                assert marker not in caplog.text
                assert all(marker not in str(failure) for failure in failures)
                assert all(
                    task.done()
                    for session in sessions
                    for task in (session._send_task, session._recv_task, session._keepalive_task)
                )
        finally:
            for gate in gates:
                gate.set()
            await engine.close()


@pytest.mark.asyncio
async def test_soniox_idle_transient_epoch_counts_once_and_recovers_on_next_start() -> None:
    sessions: list[ControlledScopedSession] = []
    emitted: list[object] = []
    delays: list[float] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        sessions.append(session)
        return session

    async def sleep(delay: float) -> None:
        delays.append(delay)

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        channel="self",
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(),
        sleep=sleep,
        session_lifetime_enabled=False,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    first_start, _chunk, first_end = segment_events(ledger, start_sample=9000, now=90.0)
    next_start, _chunk, next_end = segment_events(ledger, start_sample=9020, now=91.0)
    await engine.handle_owned_vad_event(first_start)
    sessions[0].terminal_on_seal = ("final", "healthy")
    await engine.handle_owned_vad_event(first_end)
    sessions[0].emit(
        STTProviderEpochEnded(
            provider_epoch_id=sessions[0].requests[0].identity.provider_epoch_id,
            orderly=False,
            reason="soniox_receive_failed",
            failure_retryable=True,
        )
    )
    await wait_until(lambda: ("close",) in sessions[0].calls)
    await engine.handle_owned_vad_event(next_start)
    sessions[1].terminal_on_seal = ("final", "next")
    await engine.handle_owned_vad_event(next_end)
    assert len(sessions) == 2
    assert delays == [0.001]
    await engine.close()


@pytest.mark.asyncio
async def test_configuration_change_rotates_at_turn_boundary() -> None:
    first_ledger = PeerAudioSegmentLedger(
        activation_generation=1,
        settings=settings(signature="old"),
    )
    second_ledger = PeerAudioSegmentLedger(
        activation_generation=1,
        settings=settings(signature="new"),
    )
    first = segment_events(first_ledger, start_sample=900, now=9.0)
    second = segment_events(second_ledger, start_sample=1000, now=10.0)
    sessions: list[ControlledScopedSession] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        session.terminal_on_seal = ("empty", "")
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda _event: None,
        watchdog_resolver=lambda _settings: watchdogs(),
    )

    await engine.handle_owned_vad_event(first[0])
    await engine.handle_owned_vad_event(first[2])
    await engine.handle_owned_vad_event(second[0])
    await engine.handle_owned_vad_event(second[2])

    assert len(sessions) == 2
    await wait_until(lambda: any(call[0] == "close" for call in sessions[0].calls))
    await engine.close()


@pytest.mark.asyncio
async def test_idle_closes_at_sixty_seconds_without_callbacks_even_after_long_healthy_age() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    first = segment_events(ledger, start_sample=900, now=9.0)
    session = ControlledScopedSession()
    session.terminal_on_seal = ("empty", "")
    clock = ControlledMonotonicClock()
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=lambda _event: None,
        watchdog_resolver=lambda _settings: watchdogs(),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )

    await engine.observe_source_activity(speech_observed=True)
    await engine.handle_owned_vad_event(first[0])
    await engine.handle_owned_vad_event(first[2])
    await clock.advance_to(300.0)
    assert not any(call[0] == "close" for call in session.calls)

    await engine.observe_source_activity(speech_observed=False)
    await clock.advance_to(359.9)
    assert not any(call[0] == "close" for call in session.calls)
    await engine.observe_source_activity(speech_observed=True)
    await engine.observe_source_activity(speech_observed=False)
    await clock.advance_to(419.8)
    assert not any(call[0] == "close" for call in session.calls)
    await clock.advance_to(419.9)
    await wait_until(lambda: any(call[0] == "close" for call in session.calls))
    await engine.close()


@pytest.mark.asyncio
async def test_unresolved_turn_delays_idle_until_terminal_without_new_source_callback() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    first = segment_events(ledger, start_sample=900, now=9.0)
    session = ControlledScopedSession()
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )

    await engine.handle_owned_vad_event(first[0])
    end_task = asyncio.create_task(engine.handle_owned_vad_event(first[2]))
    await wait_until(lambda: any(call[0] == "seal_done" for call in session.calls))
    await clock.advance_to(60.0)
    assert not any(call[0] == "close" for call in session.calls)

    session.emit(
        STTProviderTurnTerminal(
            identity=session.requests[0].identity,
            outcome="final",
            text="complete",
            text_authority="authoritative",
            epoch_disposition="reuse",
        )
    )
    await end_task
    await wait_until(lambda: any(call[0] == "close" for call in session.calls))
    assert [event.text for event in emitted if isinstance(event, STTProviderTurnTerminal)] == [
        "complete"
    ]
    await engine.close()


@pytest.mark.asyncio
async def test_pending_owned_input_blocks_idle_until_queue_drains() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    first = segment_events(ledger, start_sample=900, now=9.0)
    session = ControlledScopedSession()
    session.terminal_on_seal = ("empty", "")
    clock = ControlledMonotonicClock()
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=lambda _event: None,
        watchdog_resolver=lambda _settings: watchdogs(),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )

    await engine.handle_owned_vad_event(first[0])
    await engine.handle_owned_vad_event(first[2])
    await engine.observe_pending_source_work(pending=True)
    await clock.advance_to(90.0)
    assert not any(call[0] == "close" for call in session.calls)
    await engine.observe_pending_source_work(pending=False)
    await wait_until(lambda: any(call[0] == "close" for call in session.calls))
    await engine.close()


@pytest.mark.asyncio
async def test_idle_retirement_reopens_only_for_demand() -> None:
    first = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=900,
        now=9.0,
    )
    second = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=1000,
        now=10.0,
    )
    sessions: list[ControlledScopedSession] = []
    clock = ControlledMonotonicClock()

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        session.terminal_on_seal = ("empty", "")
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda _event: None,
        watchdog_resolver=lambda _settings: watchdogs(),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )

    await engine.handle_owned_vad_event(first[0])
    await engine.handle_owned_vad_event(first[2])
    await clock.advance_to(59.9)
    assert len(sessions) == 1
    assert not any(call[0] == "close" for call in sessions[0].calls)
    await clock.advance_to(60.0)
    await wait_until(lambda: any(call[0] == "close" for call in sessions[0].calls))
    await wait_until(lambda: engine.cleanup_debt == 0)
    await clock.advance_to(300.0)
    assert len(sessions) == 1
    await engine.handle_owned_vad_event(second[0])
    await engine.handle_owned_vad_event(second[2])
    assert len(sessions) == 2
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_id",
    ["custom_offline", "local_cpu_auto", "local_cohere_nano", "local_gigaam", "local_qwen_gpu"],
)
async def test_disabled_session_lifetime_keeps_healthy_session_past_180s(
    provider_id: str,
) -> None:
    provider_settings = settings(provider_id)
    first = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=provider_settings),
        start_sample=900,
        now=9.0,
    )
    second = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=provider_settings),
        start_sample=1000,
        now=10.0,
    )
    sessions: list[ControlledScopedSession] = []
    clock = ControlledMonotonicClock()

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        session.terminal_on_seal = ("empty", "")
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda _event: None,
        watchdog_resolver=lambda _settings: watchdogs(),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        session_lifetime_enabled=False,
    )

    await engine.handle_owned_vad_event(first[0])
    await engine.handle_owned_vad_event(first[2])
    await clock.advance_to(300.0)
    await engine.handle_owned_vad_event(second[0])
    await engine.handle_owned_vad_event(second[2])
    assert len(sessions) == 1
    assert not any(call[0] == "close" for call in sessions[0].calls)
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_ceiling_fails_active_turn_and_releases_successor_without_replaying_audio(
    channel: str,
) -> None:
    class ProviderCappedSession(ControlledScopedSession):
        max_session_age_s = 5.0

    first = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=900,
        now=9.0,
    )
    second = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=1000,
        now=10.0,
    )
    sessions: list[ControlledScopedSession] = []
    emitted: list[object] = []
    clock = ControlledMonotonicClock()

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ProviderCappedSession()
        session.terminal_on_seal = ("empty", "")
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        channel=channel,
        session_factory=factory,
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(max_session_age_s=8.0),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )

    await engine.observe_source_activity(speech_observed=True)
    await engine.handle_owned_vad_event(first[0])
    await clock.advance_to(4.9)
    assert not any(call[0] == "close" for call in sessions[0].calls)
    successor_start = asyncio.create_task(engine.handle_owned_vad_event(second[0]))
    await asyncio.sleep(0)
    assert not successor_start.done()
    await clock.advance_to(5.0)
    await wait_until(lambda: any(call[0] == "close" for call in sessions[0].calls))
    failed = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    if channel == "peer":
        assert failed == []
        assert not successor_start.done()
    else:
        assert len(failed) == 1
    await engine.handle_owned_vad_event(first[2])
    failed = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    assert len(failed) == 1
    assert failed[0].outcome == "failed"
    assert failed[0].failure_reason == "provider_session_lifetime_exceeded"
    await wait_until(lambda: engine.cleanup_debt == 0)
    await successor_start
    await engine.handle_owned_vad_event(second[2])
    assert len(sessions) == 2
    assert len(sessions[1].requests) == 1
    assert len([event for event in emitted if isinstance(event, STTProviderTurnTerminal)]) == 2
    await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocked_phase", "holds_cancellation"),
    [("begin", False), ("send", False), ("seal", False), ("send", True)],
)
async def test_session_ceiling_preempts_writes_and_retains_cleanup_ownership(
    blocked_phase: str, holds_cancellation: bool
) -> None:
    class CappedSession(ControlledScopedSession):
        async def send_turn_audio(self, *args, **kwargs) -> None:
            try:
                await super().send_turn_audio(*args, **kwargs)
            except asyncio.CancelledError:
                if not holds_cancellation:
                    raise
                await self.send_gate.wait()

    first = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=900,
        now=9.0,
    )
    second = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=1000,
        now=10.0,
    )
    session = CappedSession()
    successor = ControlledScopedSession()
    successor.terminal_on_seal = ("final", "recovered")
    sessions = iter((session, successor))
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        channel="peer",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=next(sessions)),
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(max_session_age_s=0.05, write_timeout_s=0.5),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )
    pending = None
    try:
        await engine.observe_source_activity(speech_observed=True)
        if blocked_phase != "begin":
            await engine.handle_owned_vad_event(first[0])
        getattr(session, f"{blocked_phase}_gate").clear()
        event = first[{"begin": 0, "send": 1, "seal": 2}[blocked_phase]]
        call_count = len(session.calls)
        pending = asyncio.create_task(engine.handle_owned_vad_event(event))
        await wait_until(
            lambda: any(call[0] == blocked_phase for call in session.calls[call_count:])
        )
        await clock.advance_to(0.05)
        await asyncio.wait_for(pending, timeout=2.0)
        if blocked_phase != "seal":
            assert not any(isinstance(event, STTProviderTurnTerminal) for event in emitted)
            await engine.handle_owned_vad_event(first[2])
        failed = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert len(failed) == 1
        assert failed[0].failure_reason == "provider_session_lifetime_exceeded"
        if holds_cancellation:
            assert engine.cleanup_debt == 1
            assert ("stop",) not in session.calls
            session.send_gate.set()
        await wait_until(lambda: engine.cleanup_debt == 0)
        assert session.calls.count(("close",)) == 1
        await engine.handle_owned_vad_event(second[0])
        await engine.handle_owned_vad_event(second[2])
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert [event.text for event in terminals] == ["", "recovered"]
        assert successor.requests[0].identity.segment == second[0].segment.identity
        assert terminals[0].identity.provider_epoch_id != terminals[1].identity.provider_epoch_id
    finally:
        session.begin_gate.set()
        session.send_gate.set()
        session.seal_gate.set()
        if pending is not None:
            await pending
        await engine.close()


@pytest.mark.asyncio
async def test_watchdog_ceiling_retires_idle_session_before_silence_deadline() -> None:
    first = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=900,
        now=9.0,
    )
    session = ControlledScopedSession()
    session.terminal_on_seal = ("empty", "")
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(max_session_age_s=4.0),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )

    await engine.observe_source_activity(speech_observed=True)
    await engine.handle_owned_vad_event(first[0])
    await engine.handle_owned_vad_event(first[2])
    await clock.advance_to(3.9)
    assert not any(call[0] == "close" for call in session.calls)
    await clock.advance_to(4.0)
    await wait_until(lambda: any(call[0] == "close" for call in session.calls))
    assert [event.outcome for event in emitted if isinstance(event, STTProviderTurnTerminal)] == [
        "empty"
    ]
    await engine.close()


@pytest.mark.asyncio
async def test_ceiling_rotates_at_boundary_before_admitting_successor() -> None:
    first = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=900,
        now=9.0,
    )
    second = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=1000,
        now=10.0,
    )
    sessions: list[ControlledScopedSession] = []
    clock = ControlledMonotonicClock()

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        session = ControlledScopedSession()
        session.terminal_on_seal = ("empty", "")
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=lambda _event: None,
        watchdog_resolver=lambda _settings: watchdogs(max_session_age_s=5.0),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )

    await engine.observe_source_activity(speech_observed=True)
    await engine.handle_owned_vad_event(first[0])
    await engine.handle_owned_vad_event(first[2])
    await clock.advance_to(4.8)
    await engine.handle_owned_vad_event(second[0])
    await engine.handle_owned_vad_event(second[2])
    assert len(sessions) == 2
    assert len(sessions[0].requests) == len(sessions[1].requests) == 1
    await wait_until(lambda: any(call[0] == "close" for call in sessions[0].calls))
    await engine.close()


def test_whitespace_stable_contributions_match_normalized_terminal_ranges() -> None:
    request_identity = STTProviderTurnIdentity(
        segment=PeerAudioSegmentLedger(
            activation_generation=1,
            settings=settings(),
        )
        .observe_vad_event(
            SpeechStart(
                uuid4(),
                np.empty((0,), dtype=np.float32),
                np.ones(1, dtype=np.float32),
            ),
            now_monotonic_s=0.0,
        )
        .segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="turn",
    )
    normalizer = STTScopedTurnNormalizer(request_identity)
    ledger = STTContributionConsumptionLedger()
    stable = normalizer.apply_update(
        STTProviderTurnUpdate(
            identity=request_identity,
            sequence=1,
            stability="stable",
            assembly="replace",
            text="  hello 世界  ",
            final_language_runs=(
                FinalLanguageRun(text="  hello ", language="en"),
                FinalLanguageRun(text="世界  ", language="ja"),
            ),
        )
    )
    assert stable is not None
    terminal = normalizer.apply_terminal(
        STTProviderTurnTerminal(
            identity=request_identity,
            outcome="final",
            text="  hello 世界  ",
            final_language_runs=(
                FinalLanguageRun(text="  hello ", language="en"),
                FinalLanguageRun(text="世界  ", language="ja"),
            ),
            text_authority="authoritative",
        )
    )

    assert stable.text == "hello 世界"
    assert terminal.text == "hello 世界"
    assert terminal.included_contributions == (stable.contribution,)
    assert ledger.consume(stable) == "hello 世界"
    assert ledger.consume(terminal) == ""
    assert "".join(run.text for run in terminal.final_language_runs) == terminal.text


def test_append_separators_and_cumulative_raw_whitespace_preserve_exact_suffixes() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    identity = STTProviderTurnIdentity(
        segment=segment_events(ledger, start_sample=1750, now=17.5)[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="spaced-turn",
    )
    consumption = STTContributionConsumptionLedger()

    trailing = STTScopedTurnNormalizer(identity)
    first = trailing.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=1,
            stability="stable",
            assembly="append",
            text="hello ",
            final_language_runs=(FinalLanguageRun(text="hello ", language="en"),),
        )
    )
    second = trailing.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=2,
            stability="stable",
            assembly="append",
            text="世界",
            final_language_runs=(FinalLanguageRun(text="世界", language="ja"),),
        )
    )
    assert first is not None and second is not None
    assert (first.text, second.text) == ("hello", "hello 世界")
    assert first.contribution is not None and (
        first.contribution.text_start,
        first.contribution.text_end,
    ) == (0, 5)
    assert second.contribution is not None and (
        second.contribution.text_start,
        second.contribution.text_end,
    ) == (5, 8)
    assert consumption.consume(first) == "hello"
    trailing_terminal = trailing.apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text="hello 世界",
            final_language_runs=(
                FinalLanguageRun(text="hello ", language="en"),
                FinalLanguageRun(text="世界", language="ja"),
            ),
            text_authority="authoritative",
        )
    )
    assert consumption.consume(trailing_terminal) == " 世界"
    assert [item.contribution_id for item in trailing_terminal.included_contributions] == [
        "spaced-turn:1",
        "spaced-turn:2",
    ]

    cumulative_identity = replace(identity, provider_turn_id="cumulative-turn")
    cumulative = STTScopedTurnNormalizer(cumulative_identity)
    cumulative_first = cumulative.apply_update(
        STTProviderTurnUpdate(
            identity=cumulative_identity,
            sequence=1,
            stability="stable",
            assembly="replace",
            text="  hello ",
        )
    )
    cumulative_second = cumulative.apply_update(
        STTProviderTurnUpdate(
            identity=cumulative_identity,
            sequence=2,
            stability="stable",
            assembly="replace",
            text="  hello world  ",
        )
    )
    assert cumulative_first is not None and cumulative_second is not None
    assert (cumulative_first.text, cumulative_second.text) == ("hello", "hello world")
    assert cumulative_second.contribution is not None
    assert (
        cumulative_second.contribution.text_start,
        cumulative_second.contribution.text_end,
    ) == (5, 11)
    cumulative_terminal = cumulative.apply_terminal(
        STTProviderTurnTerminal(
            identity=cumulative_identity,
            outcome="final",
            text="  hello world  ",
            text_authority="authoritative",
        )
    )
    assert STTContributionConsumptionLedger().consume(cumulative_terminal) == "hello world"


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_phase", ["open", "write", "final"])
async def test_abort_immediately_invalidates_authority_while_native_phase_is_blocked(
    blocked_phase: str,
) -> None:
    provider_settings = settings()
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=provider_settings)
    start, _chunk, end = segment_events(ledger, start_sample=2000, now=20.0)
    session = ControlledScopedSession()
    factory_gate = asyncio.Event()
    factory_gate.set()
    if blocked_phase == "write":
        session.send_gate.clear()
    emitted: list[object] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        await factory_gate.wait()
        return session

    if blocked_phase == "open":
        factory_gate.clear()
    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(
            readiness_timeout_s=1.0,
            write_timeout_s=1.0,
            final_timeout_s=1.0,
        ),
    )
    operation = asyncio.create_task(engine.handle_owned_vad_event(start))
    if blocked_phase == "open":
        await asyncio.sleep(0)
    else:
        await wait_until(lambda: bool(session.calls))
    if blocked_phase == "final":
        await operation
        operation = asyncio.create_task(engine.handle_owned_vad_event(end))
        await wait_until(lambda: ("seal_done", session.requests[0].identity) in session.calls)

    await asyncio.wait_for(engine.abort_for_toggle_off(), timeout=0.05)
    assert engine.is_at_turn_boundary
    assert engine.scoped_settings_scope is None
    assert not any(
        isinstance(event, STTProviderTurnTerminal) and event.outcome == "final" for event in emitted
    )

    factory_gate.set()
    session.send_gate.set()
    await asyncio.wait_for(operation, timeout=1.0)
    await engine.close()


@pytest.mark.asyncio
async def test_abort_during_first_start_payload_prevents_second_payload_write() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    start, _chunk, _end = segment_events(ledger, start_sample=2050, now=20.5)
    session = ControlledScopedSession()
    session.send_gate.clear()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(write_timeout_s=1.0),
    )

    start_task = asyncio.create_task(engine.handle_owned_vad_event(start))
    await wait_until(lambda: sum(call[0] == "send" for call in session.calls) == 1)
    await engine.abort_for_toggle_off()
    session.send_gate.set()
    await start_task
    await wait_until(lambda: any(call[0] == "stop" for call in session.calls))

    assert sum(call[0] == "send" for call in session.calls) == 1
    assert sum(call[0] == "send_done" for call in session.calls) == 1
    assert sum(call[0] == "abort" for call in session.calls) == 1
    terminals = [item for item in emitted if isinstance(item, STTProviderTurnTerminal)]
    assert len(terminals) == 1
    assert terminals[0].outcome == "cancelled"
    await engine.close()


@pytest.mark.asyncio
async def test_bound_event_sink_does_not_block_speech_end_on_downstream_delivery() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    start, _chunk, end = segment_events(ledger, start_sample=1200, now=12.0)
    session = ControlledScopedSession()
    session.terminal_on_seal = ("final", "ready")
    sink_started = asyncio.Event()
    release_sink = asyncio.Event()
    emitted: list[STTProviderTurnEvent] = []

    async def blocked_sink(event: STTProviderTurnEvent) -> None:
        sink_started.set()
        await release_sink.wait()
        emitted.append(event)

    engine = ScopedRecognitionEngine(
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    engine.bind_event_sink(blocked_sink)

    await engine.handle_owned_vad_event(start)
    await asyncio.wait_for(engine.handle_owned_vad_event(end), timeout=0.2)
    await asyncio.wait_for(sink_started.wait(), timeout=0.2)
    assert emitted == []

    release_sink.set()
    await asyncio.wait_for(engine.wait_for_event_ingress_drain(), timeout=0.2)
    assert len(emitted) == 1
    assert isinstance(emitted[0], STTProviderTurnTerminal)
    await engine.close()


@pytest.mark.asyncio
async def test_bound_event_sink_failure_does_not_stop_later_delivery() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    first_start, _first_chunk, first_end = segment_events(ledger, start_sample=1400, now=14.0)
    second_start, _second_chunk, second_end = segment_events(ledger, start_sample=1500, now=15.0)
    session = ControlledScopedSession()
    session.terminal_on_seal = ("final", "ready")
    delivered: list[STTProviderTurnTerminal] = []

    async def failing_once(event: STTProviderTurnEvent) -> None:
        if not isinstance(event, STTProviderTurnTerminal):
            return
        if not delivered:
            delivered.append(event)
            raise ValueError("downstream rejected the first terminal")
        delivered.append(event)

    engine = ScopedRecognitionEngine(
        channel="peer",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    engine.bind_event_sink(failing_once)

    await engine.handle_owned_vad_event(first_start)
    await engine.handle_owned_vad_event(first_end)
    await wait_until(lambda: len(delivered) == 1)
    await engine.handle_owned_vad_event(second_start)
    await engine.handle_owned_vad_event(second_end)
    await wait_until(lambda: len(delivered) == 2)
    await asyncio.wait_for(engine.wait_for_event_ingress_drain(), timeout=0.2)

    assert [terminal.identity for terminal in delivered] == [
        request.identity for request in session.requests
    ]
    await engine.close()


@pytest.mark.asyncio
async def test_retired_soniox_epoch_delivery_failure_keeps_fail_stop() -> None:
    class EpochEndingSession(ControlledScopedSession):
        epoch_id = ""

        async def stop(self) -> None:
            await super().stop()
            self.buffer.put(STTProviderEpochEnded(self.epoch_id, orderly=True, reason="stopped"))

    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    start, _chunk, end = segment_events(ledger, start_sample=1700, now=17.0)
    session = EpochEndingSession()

    async def factory(_settings, epoch_id):
        session.epoch_id = epoch_id
        return session

    async def failing_epoch_end(event: object) -> None:
        if isinstance(event, STTProviderEpochEnded):
            raise ValueError("downstream rejected the retired epoch")

    engine = ScopedRecognitionEngine(
        channel="peer",
        session_factory=factory,
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    engine.bind_event_sink(failing_epoch_end)

    await engine.handle_owned_vad_event(start)
    await engine.handle_owned_vad_event(end)
    session.emit(
        STTProviderTurnTerminal(
            identity=session.requests[0].identity,
            outcome="final",
            text="retiring",
            text_authority="authoritative",
            epoch_disposition="retire",
        )
    )
    await wait_until(lambda: engine._event_dispatch_task.done())

    with pytest.raises(ValueError, match="retired epoch"):
        engine._event_dispatch_task.result()
    assert engine._event_delivery_failed is True
    await engine.close()


@pytest.mark.asyncio
async def test_turn_identity_carries_the_session_recognizer_without_changing_identity() -> None:
    class MemberSession(ControlledScopedSession):
        recognizer_id = "elevenlabs_scribe"

    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("rolling_free"))
    start, _chunk, end = segment_events(ledger, start_sample=1600, now=16.0)
    session = MemberSession()
    session.terminal_on_seal = ("final", "ready")
    delivered: list[STTProviderTurnTerminal] = []

    async def receive(event: STTProviderTurnEvent) -> None:
        if isinstance(event, STTProviderTurnTerminal):
            delivered.append(event)

    engine = ScopedRecognitionEngine(
        channel="peer",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        watchdog_resolver=lambda _settings: watchdogs(),
    )
    engine.bind_event_sink(receive)

    await engine.handle_owned_vad_event(start)
    await engine.handle_owned_vad_event(end)
    await wait_until(lambda: len(delivered) == 1)

    identity = delivered[0].identity
    assert identity.recognizer_id == "elevenlabs_scribe"
    assert identity.settings_scope[0] == "rolling_free"
    assert identity == replace(identity, recognizer_id=None)
    await engine.close()


def test_stable_contribution_provenance_preserves_suffix_and_detects_contradiction() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    identity = STTProviderTurnIdentity(
        segment=segment_events(ledger, start_sample=1300, now=13.0)[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="turn",
    )
    normalizer = STTScopedTurnNormalizer(identity)
    consumption = STTContributionConsumptionLedger()
    stable_a = normalizer.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=1,
            stability="stable",
            assembly="append",
            text="A",
        )
    )
    stable_b = normalizer.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=2,
            stability="stable",
            assembly="append",
            text="B",
        )
    )
    assert stable_a is not None and consumption.consume(stable_a) == "A"
    assert stable_b is not None
    terminal = normalizer.apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text="AB",
            text_authority="authoritative",
        )
    )
    assert consumption.consume(terminal) == "B"
    assert consumption.consume(terminal) == ""
    assert [item.contribution_id for item in terminal.included_contributions] == [
        "turn:1",
        "turn:2",
    ]
    other_ledger = PeerAudioSegmentLedger(activation_generation=2, settings=settings())
    other_identity = STTProviderTurnIdentity(
        segment=segment_events(other_ledger, start_sample=1500, now=15.0)[0].segment.identity,
        provider_epoch_id="other-epoch",
        provider_turn_id="other-turn",
    )
    assert (
        consumption.consume(
            STTProviderTurnTerminal(
                identity=other_identity,
                outcome="final",
                text="terminal-only",
                text_authority="authoritative",
            )
        )
        == "terminal-only"
    )

    inconsistent = STTScopedTurnNormalizer(identity)
    inconsistent.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=1,
            stability="stable",
            assembly="replace",
            text="stable",
        )
    )
    with pytest.raises(STTNormalizationError, match="provider_stable_prefix_inconsistent"):
        inconsistent.apply_update(
            STTProviderTurnUpdate(
                identity=identity,
                sequence=2,
                stability="stable",
                assembly="replace",
                text="changed",
            )
        )


def test_terminal_consumption_includes_unpublished_authoritative_tail_once() -> None:
    identity = STTProviderTurnIdentity(
        segment=segment_events(
            PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
            start_sample=1600,
            now=16.0,
        )[0].segment.identity,
        provider_epoch_id="epoch",
        provider_turn_id="tail-turn",
    )
    normalizer = STTScopedTurnNormalizer(identity)
    stable = normalizer.apply_update(
        STTProviderTurnUpdate(
            identity=identity,
            sequence=1,
            stability="stable",
            assembly="append",
            text="A",
        )
    )
    assert stable is not None
    terminal = normalizer.apply_terminal(
        STTProviderTurnTerminal(
            identity=identity,
            outcome="final",
            text="AB",
            text_authority="authoritative",
        )
    )
    assert [
        (item.contribution_id, item.text_start, item.text_end)
        for item in terminal.included_contributions
    ] == [("tail-turn:1", 0, 1)]

    early = STTContributionConsumptionLedger()
    assert early.consume(stable) == "A"
    assert early.consume(terminal) == "B"
    assert early.consume(terminal) == ""

    terminal_only = STTContributionConsumptionLedger()
    assert terminal_only.consume(terminal) == "AB"
    assert terminal_only.consume(terminal) == ""


@pytest.mark.asyncio
async def test_self_like_binding_has_no_time_cut_and_fails_at_retained_pcm_bound() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    start, _chunk, end = segment_events(ledger, start_sample=1400, now=14.0)
    session = ControlledScopedSession()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        channel="self",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(),
        retention_profile_resolver=lambda _settings: STTRetentionProfile(
            max_retained_samples=5,
            max_retained_bytes=20,
            release_after_write=False,
        ),
    )

    await engine.handle_owned_vad_event(start)

    terminals = [item for item in emitted if isinstance(item, STTProviderTurnTerminal)]
    assert len(terminals) == 1
    assert terminals[0].failure_reason == "buffer_exhausted"
    assert engine.retention_snapshot.retained_samples == 0
    await engine.handle_owned_vad_event(end)

    assert session.requests[0].channel == "self"
    assert session.requests[0].identity.segment == start.segment.identity
    assert len([item for item in emitted if isinstance(item, STTProviderTurnTerminal)]) == 1
    assert not any(call[0] == "seal" for call in session.calls)
    await engine.close()


@pytest.mark.asyncio
async def test_shared_budget_counts_old_local_retention_against_new_scoped_engine() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    old_start, _old_chunk, old_end = segment_events(
        ledger,
        start_sample=1500,
        now=15.0,
    )
    new_start, _new_chunk, _new_end = segment_events(
        ledger,
        start_sample=1600,
        now=16.0,
    )
    budget = AudioRetentionBudget(
        capacity_bytes=100,
        capacity_sample_equivalents=21,
    )

    def bind(owned: OwnedVadEvent) -> tuple[OwnedVadEvent, object]:
        dispatcher_owner = object()
        retained_bytes = sum(
            samples.nbytes
            for samples in (
                getattr(owned.event, "pre_roll", None),
                getattr(owned.event, "chunk", None),
            )
            if samples is not None
        )
        assert budget.try_reserve(
            dispatcher_owner,
            retained_bytes,
            sample_equivalents=retained_bytes // 4,
        )
        return (
            replace(
                owned,
                retention=AudioRetentionBinding(
                    budget=budget,
                    dispatcher_owner=dispatcher_owner,
                ),
            ),
            dispatcher_owner,
        )

    profile = STTRetentionProfile(
        max_retained_samples=100,
        max_retained_bytes=400,
        release_after_write=False,
        retained_bytes_per_sample=4,
    )
    old_session = ControlledScopedSession()
    old_session.terminal_on_seal = ("empty", "")
    old_events: list[STTProviderTurnEvent] = []
    old_engine = ScopedRecognitionEngine(
        channel="self",
        session_factory=lambda _settings, _epoch: asyncio.sleep(
            0,
            result=old_session,
        ),
        watchdog_resolver=lambda _settings: watchdogs(),
        retention_profile_resolver=lambda _settings: profile,
    )
    old_engine.bind_event_sink(old_events.append)
    new_session = ControlledScopedSession()
    new_terminals: list[STTProviderTurnTerminal] = []
    new_engine = ScopedRecognitionEngine(
        channel="self",
        session_factory=lambda _settings, _epoch: asyncio.sleep(
            0,
            result=new_session,
        ),
        event_sink=lambda event: (
            new_terminals.append(event) if isinstance(event, STTProviderTurnTerminal) else None
        ),
        watchdog_resolver=lambda _settings: watchdogs(),
        retention_profile_resolver=lambda _settings: profile,
    )

    bound_old, old_dispatcher = bind(old_start)
    await old_engine.handle_owned_vad_event(bound_old)
    budget.release(old_dispatcher)
    assert budget.used_bytes == 24

    bound_new, new_dispatcher = bind(new_start)
    await new_engine.handle_owned_vad_event(bound_new)
    budget.release(new_dispatcher)
    assert new_terminals[-1].failure_reason == "buffer_exhausted"
    assert budget.used_bytes == 24
    assert budget.high_water_bytes == 64
    assert budget.high_water_sample_equivalents == 18
    await old_engine.handle_owned_vad_event(old_end)
    await wait_until(lambda: budget.used_bytes == 0)
    await new_engine.close()
    await old_engine.close()
    assert [
        (event.identity, event.outcome)
        for event in old_events
        if isinstance(event, STTProviderTurnTerminal)
    ] == [(old_session.requests[0].identity, "empty")]


@pytest.mark.asyncio
async def test_streaming_scoped_engine_releases_native_copy_after_each_write() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    start, _chunk, end = segment_events(ledger, start_sample=1700, now=17.0)
    budget = AudioRetentionBudget(
        capacity_bytes=60,
        capacity_sample_equivalents=100,
    )
    dispatcher_owner = object()
    assert budget.try_reserve(
        dispatcher_owner,
        24,
        sample_equivalents=6,
    )
    start = replace(
        start,
        retention=AudioRetentionBinding(
            budget=budget,
            dispatcher_owner=dispatcher_owner,
        ),
    )
    session = ControlledScopedSession()
    session.terminal_on_seal = ("empty", "")
    emitted: list[STTProviderTurnEvent] = []
    engine = ScopedRecognitionEngine(
        channel="self",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        watchdog_resolver=lambda _settings: watchdogs(),
        retention_profile_resolver=lambda _settings: STTRetentionProfile(
            max_retained_samples=100,
            max_retained_bytes=400,
            release_after_write=True,
            retained_bytes_per_sample=4,
        ),
    )
    engine.bind_event_sink(emitted.append)

    await engine.handle_owned_vad_event(start)
    assert budget.used_bytes == 24
    assert budget.high_water_bytes == 48
    budget.release(dispatcher_owner)
    assert budget.used_bytes == 0
    await engine.handle_owned_vad_event(end)
    await engine.close()
    assert [
        (event.identity, event.outcome)
        for event in emitted
        if isinstance(event, STTProviderTurnTerminal)
    ] == [(session.requests[0].identity, "empty")]


@pytest.mark.asyncio
@pytest.mark.parametrize("native_outcome", ["final", "failed", None])
async def test_session_ceiling_overrides_cached_terminal_before_peer_source_seal(
    native_outcome: str | None,
) -> None:
    first = segment_events(
        PeerAudioSegmentLedger(activation_generation=1, settings=settings()),
        start_sample=1900,
        now=19.0,
    )
    session = ControlledScopedSession()
    clock = ControlledMonotonicClock()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        channel="peer",
        session_factory=lambda _settings, _epoch: asyncio.sleep(0, result=session),
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(max_session_age_s=5.0),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )
    try:
        await engine.observe_source_activity(speech_observed=True)
        await engine.handle_owned_vad_event(first[0])
        identity = session.requests[0].identity
        if native_outcome is not None:
            session.emit(
                STTProviderTurnTerminal(
                    identity=identity,
                    outcome=native_outcome,
                    text="early result" if native_outcome == "final" else "",
                    text_authority="authoritative" if native_outcome == "final" else "none",
                    failure_reason=None if native_outcome == "final" else "transport_failed",
                    epoch_disposition="retire",
                )
            )
        session.emit(
            STTProviderEpochEnded(
                provider_epoch_id=identity.provider_epoch_id,
                orderly=False,
                reason="transport_failed",
            )
        )
        await wait_until(lambda: any(isinstance(event, STTProviderEpochEnded) for event in emitted))
        await clock.advance_to(5.0)
        await wait_until(lambda: ("close",) in session.calls)
        assert not any(isinstance(event, STTProviderTurnTerminal) for event in emitted)
        await engine.handle_owned_vad_event(first[2])
        terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
        assert len(terminals) == 1
        assert terminals[0].outcome == "failed"
        assert terminals[0].failure_reason == "provider_session_lifetime_exceeded"
        assert terminals[0].text == ""
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_timeout_diagnostics_keep_original_epoch_and_frozen_watchdog_after_config_change(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_start, _first_chunk, first_end = segment_events(
        PeerAudioSegmentLedger(activation_generation=41, settings=settings("soniox")),
        start_sample=2000,
        now=20.0,
    )
    second_start, _second_chunk, second_end = segment_events(
        PeerAudioSegmentLedger(activation_generation=42, settings=settings("soniox")),
        start_sample=2100,
        now=21.0,
    )
    first = ControlledScopedSession()
    second = ControlledScopedSession()
    second.terminal_on_seal = ("final", "next")
    sessions = [first, second]
    clock = ControlledMonotonicClock(value=10.0)
    configured_timeout_s = 0.012
    emitted: list[object] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        return sessions.pop(0)

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=emitted.append,
        watchdog_resolver=lambda _settings: watchdogs(final_timeout_s=configured_timeout_s),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )
    with caplog.at_level(logging.INFO, logger="puripuly_heart.core.stt.scoped_engine"):
        await engine.handle_owned_vad_event(first_start)
        first_identity = first.requests[0].identity
        configured_timeout_s = 0.2
        ending = asyncio.create_task(engine.handle_owned_vad_event(first_end))
        await wait_until(
            lambda: engine._turn is not None and engine._turn.final_wait_started_at_s is not None
        )
        clock.value = 10.015625
        await ending
        await wait_until(lambda: ("close",) in first.calls)

        await engine.handle_owned_vad_event(second_start)
        second_identity = second.requests[0].identity
        assert second_identity.provider_epoch_id != first_identity.provider_epoch_id
        second.emit(
            STTProviderEpochEnded(
                provider_epoch_id=first_identity.provider_epoch_id,
                orderly=False,
                reason="soniox_receive_failed",
            )
        )
        second.emit(
            STTProviderTurnTerminal(
                identity=first_identity,
                outcome="cancelled",
                text_authority="none",
                failure_reason="toggle_off",
            )
        )
        await engine.handle_owned_vad_event(second_end)
        await engine.close()

    records = [
        dict(token.split("=", 1) for token in record.getMessage().split()[2:])
        for record in caplog.records
        if record.getMessage().startswith("[Recognition] terminal ")
    ]
    assert len(records) == 2
    by_utterance = {record["utterance_id"]: record for record in records}
    original = by_utterance[str(first_identity.segment.segment_id)]
    successor = by_utterance[str(second_identity.segment.segment_id)]
    assert original["epoch"] == first_identity.provider_epoch_id
    assert original["turn"] == first_identity.provider_turn_id
    assert original["activation_generation"] == "41"
    assert original["cause"] == "provider_final_timeout"
    assert original["final_timeout_ms"] == "12"
    assert original["failure_retryable"] == "1"
    assert original["recovery_pending"] == "1"
    assert int(original["final_wait_ms"]) == 15
    assert successor["epoch"] == second_identity.provider_epoch_id
    assert successor["turn"] == second_identity.provider_turn_id
    assert successor["activation_generation"] == "42"
    assert successor["outcome"] == "final"
    assert successor["cause"] == "none"
    assert successor["final_timeout_ms"] == "200"
    assert successor["recovery_pending"] == "0"
    terminals = [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]
    assert [(event.identity, event.outcome) for event in terminals] == [
        (first_identity, "failed"),
        (second_identity, "final"),
    ]


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("soniox_write_failed:private exception and transcript", "soniox_write_failed"),
        ("soniox_keepalive_failed", "soniox_keepalive_failed"),
        ("soniox_connection_ended", "soniox_connection_ended"),
        ("soniox_stream_finished", "soniox_stream_finished"),
        ("soniox_idle_authoritative_text", "soniox_idle_authoritative_text"),
        ("soniox_token_buffer_overflow", "soniox_token_buffer_overflow"),
        ("toggle_off", "toggle_off"),
        ("server_message:soniox_receive_failed", "unclassified"),
        ("provider_reported", "unclassified"),
        (None, "none"),
    ],
)
def test_recognition_cause_exposes_only_owned_reason_prefixes(
    reason: str | None,
    expected: str,
) -> None:
    assert recognition_cause(reason) == expected


class ControlledStreamSession(ControlledScopedSession):
    accepts_stream_input = True
    independent_recognition_units = True

    def __init__(self) -> None:
        from puripuly_heart.core.stt.stream_input import STTStreamInputMap

        super().__init__()
        self.mapping = STTStreamInputMap()
        self.stream: RecognitionStreamIdentity | None = None
        self.audio: list[tuple[bytes, tuple[AudioCaptureSpan, ...]]] = []
        self._audio_since_fence = False
        self.failure: Exception | None = None
        self.write_entered = asyncio.Event()
        self.write_cancelled = asyncio.Event()

    async def begin_stream(self, stream: RecognitionStreamIdentity) -> None:
        self.stream = stream

    async def begin_turn(self, request: STTProviderTurnRequest) -> None:
        await super().begin_turn(request)
        await self.begin_stream(
            RecognitionStreamIdentity(
                request.channel,
                request.identity.segment.activation_generation,
                request.identity.segment.capture_epoch,
                request.identity.provider_epoch_id,
                request.identity.settings_scope,
            )
        )

    async def send_turn_audio(
        self,
        identity: STTProviderTurnIdentity,
        pcm16le: bytes,
        *,
        payload_sequence: int,
        source_ranges: tuple[AudioCaptureSpan, ...],
        context_only: bool,
    ) -> None:
        await self.send_stream_audio(pcm16le, source_ranges=source_ranges)

    async def send_stream_audio(
        self, pcm16le: bytes, *, source_ranges: tuple[AudioCaptureSpan, ...]
    ) -> None:
        self.write_entered.set()
        try:
            await self.send_gate.wait()
        except asyncio.CancelledError:
            self.write_cancelled.set()
            raise
        if self.failure is not None:
            raise self.failure
        pcm, write = self.mapping.prepare(pcm16le, source_ranges)
        if write is not None:
            self.mapping.commit(write)
            self.audio.append((pcm, source_ranges))
            self._audio_since_fence = True

    async def seal_turn(
        self,
        identity: STTProviderTurnIdentity,
        *,
        sealed_content_ranges: tuple[AudioCaptureSpan, ...],
        seal_reason: str,
        observed_trailing_silence_ms: int | None,
    ) -> None:
        await super().seal_turn(
            identity,
            sealed_content_ranges=sealed_content_ranges,
            seal_reason=seal_reason,
            observed_trailing_silence_ms=observed_trailing_silence_ms,
        )
        request = self.requests[-1]
        clock = request.recognition_fence_clock
        if self._audio_since_fence and clock is not None:
            self.emit(
                STTProviderInputTerminal(
                    identity,
                    "submitted",
                    request.channel,
                    independent_recognition=True,
                    audio_fence=STTProviderAudioFence(
                        clock(), seal_reason, observed_trailing_silence_ms
                    ),
                )
            )
        self._audio_since_fence = False

    def recognition_source_covers(self, ranges: tuple[AudioCaptureSpan, ...]) -> bool:
        return self.mapping.covers(ranges)

    async def end_stream(self, *, reason: str) -> None:
        self.calls.append(("end_stream", reason))


def stream_input(
    ledger: PeerAudioSegmentLedger,
    start: int,
    end: int,
    *,
    speech_observed: bool = False,
    **kwargs: Any,
) -> OwnedStreamInput:
    return OwnedStreamInput(
        CaptureStreamInput(
            np.full(end - start, 0.4, dtype=np.float32),
            (span(start, start, end),),
            speech_observed=speech_observed,
        ),
        ledger,
        ledger.settings,
        ledger.activation_generation,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("successor_epoch", [1, 2])
async def test_queued_capture_discontinuity_retires_stream_after_successor_arrives(
    channel: str, successor_epoch: int
) -> None:
    from types import SimpleNamespace

    from puripuly_heart.core.runtime import peer_channel, self_capture

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    start, _, _ = segment_events(ledger, start_sample=0, now=0)
    session = ControlledStreamSession()
    emitted: list[object] = []
    engine = ScopedRecognitionEngine(
        lambda _settings, _epoch: asyncio.sleep(0, result=session),
        channel=channel,
        event_sink=emitted.append,
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=1.0),
    )
    runtime = SimpleNamespace(
        segment_ledger=ledger,
        source_capture=None,
        _current_stream_capture_epoch=None,
        is_current_generation=lambda generation: generation == 3,
    )
    retired_sources: list[AudioSegmentTerminalReceipt] = []

    class NativeCaptureBoundary:
        async def handle_vad_event(self, event: OwnedVadEvent) -> None:
            await engine.handle_owned_vad_event(event)

        async def handle_stream_input(self, event: OwnedStreamInput) -> None:
            await engine.handle_stream_input(event)

        async def handle_source_segment_retired(self, receipt: AudioSegmentTerminalReceipt) -> None:
            retired_sources.append(receipt)

    if channel == "self":
        guard = self_capture._GenerationGuardedVadSink(
            sink=NativeCaptureBoundary(),
            owner=runtime,
            capture_generation=self_capture._CaptureGeneration(3),
            ledger=ledger,
            retention_budget=AudioRetentionBudget(
                capacity_bytes=4096, capacity_sample_equivalents=1024
            ),
        )
    else:
        ready = asyncio.Event()
        ready.set()
        guard = peer_channel._GenerationGuardedVadSink(
            sink=engine,
            runtime=runtime,
            capture_generation=peer_channel._CaptureGeneration(3),
            provider_ingress_ready=ready,
        )
    try:
        await engine.handle_owned_vad_event(start)
        session.send_gate.clear()
        session.write_entered.clear()
        await guard.handle_stream_input(stream_input(ledger, 6, 10).event)
        await asyncio.wait_for(session.write_entered.wait(), timeout=1.0)
        await guard.handle_stream_input(
            CaptureStreamInput(
                np.empty((0,), dtype=np.float32), (), boundary_reason="source_discontinuity"
            )
        )
        await guard.handle_stream_input(
            CaptureStreamInput(
                np.full(4, 0.4, dtype=np.float32),
                (replace(span(3, 10, 14), capture_epoch=successor_epoch),),
            )
        )
        session.send_gate.set()
        await asyncio.wait_for(guard.finish(), timeout=1.0)
        await wait_until(
            lambda: any(
                isinstance(event, STTProviderInputTerminal)
                and event.outcome == "cancelled"
                and event.failure_reason == "source_discontinuity"
                for event in emitted
            )
        )
        await wait_until(lambda: ("close",) in session.calls)
        assert [
            (capture.capture_epoch, capture.source_start_sample, capture.source_end_sample)
            for _, ranges in session.audio
            for capture in ranges
        ] == [(1, 0, 2), (1, 2, 6), (1, 6, 10)]
        assert guard.retention_budget.used_bytes == 0
        assert retired_sources == []
    finally:
        session.send_gate.set()
        await guard.abort()
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "error"])
@pytest.mark.parametrize("with_context", [False, True])
async def test_continuous_stream_write_failure_recovers_unsent_frames_and_new_finals(
    failure: str, with_context: bool
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    first_start, _, _ = segment_events(ledger, start_sample=0, now=0)
    sessions: list[ControlledStreamSession] = []
    emitted: list[object] = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="self",
        event_sink=emitted.append,
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=0.01),
    )
    try:
        await engine.handle_owned_vad_event(first_start)
        old_stream = sessions[0].stream
        assert old_stream is not None
        sessions[0].write_entered.clear()
        if failure == "timeout":
            sessions[0].send_gate.clear()
        else:
            sessions[0].failure = OSError("wire failed")
        await engine.handle_stream_input(stream_input(ledger, 6, 10, speech_observed=True))
        if failure == "timeout":
            await wait_until(sessions[0].write_cancelled.is_set)
        await engine.handle_stream_input(stream_input(ledger, 6, 10))
        assert len(sessions) == 1
        recovery_input = (
            stream_input(ledger, 12, 16) if with_context else stream_input(ledger, 8, 14)
        )
        if with_context:
            recovery_input = replace(
                recovery_input,
                event=replace(
                    recovery_input.event,
                    pre_roll=np.full(2, 0.1, dtype=np.float32),
                    pre_roll_capture=(span(10, 10, 12),),
                ),
            )
        await engine.handle_stream_input(recovery_input)
        assert len(sessions) == 2
        recovered = sessions[1]
        assert recovered.requests == []
        assert [
            (s.normalized_start_sample, s.normalized_end_sample)
            for _, ranges in recovered.audio
            for s in ranges
        ] == ([(12, 16)] if with_context else [(10, 14)])
        new_stream = recovered.stream
        assert new_stream is not None and new_stream != old_stream
        assert not engine.is_current_recognition_stream(old_stream)
        assert engine.is_current_recognition_stream(new_stream)
        recovered.emit(
            STTRecognitionUnit(RecognitionUnitIdentity(old_stream, uuid4(), 1), "stale final")
        )
        recovered.emit(
            STTRecognitionUnit(RecognitionUnitIdentity(new_stream, uuid4(), 1), "recovered final")
        )
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        finals = [e for e in emitted if isinstance(e, STTRecognitionUnitTerminal)]
        assert [e.unit.text for e in finals] == ["recovered final"]
        assert finals[0].unit.identity.stream == new_stream
        assert finals[0].unit.estimated_last_speech_at is None
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_stream_recovery_connection_failure_exhausts_once_not_on_every_frame() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    start, _, _ = segment_events(ledger, start_sample=0, now=0)
    session = ControlledStreamSession()
    opens = 0
    failures: list[Exception] = []
    emitted: list[STTProviderTurnEvent] = []

    async def factory(_settings, _epoch):
        nonlocal opens
        opens += 1
        if opens > 1:
            raise OSError("connection unavailable")
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="self",
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=0.01),
        terminal_failure_sink=failures.append,
    )
    engine.bind_event_sink(emitted.append)
    try:
        await engine.handle_owned_vad_event(start)
        session.send_gate.clear()
        await engine.handle_stream_input(stream_input(ledger, 6, 10))
        for left in range(10, 34, 4):
            await engine.handle_stream_input(stream_input(ledger, left, left + 4))
        await wait_until(lambda: len(failures) == 1)
        assert opens == 3
        assert failures[0].diagnostic_id
        assert failures[0].channel == engine.channel
    finally:
        await engine.close()
    assert [
        (event.identity, event.outcome)
        for event in emitted
        if isinstance(event, STTProviderInputTerminal)
    ] == [(session.requests[0].identity, "cancelled")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalidation",
    [
        "stopped",
        "toggle_off",
        "muted",
        "source_discontinuity",
        "settings",
        "activation",
        "capture",
        "cancelled",
    ],
)
@pytest.mark.parametrize("recovery", ["write_failure", "normal_idle"])
async def test_inflight_stream_recovery_cannot_revive_invalidated_capture(
    invalidation: str, recovery: str
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    start, _, end = segment_events(ledger, start_sample=0, now=100)
    clock = ControlledMonotonicClock(value=100)
    sessions = [ControlledStreamSession(), ControlledStreamSession()]
    emitted: list[STTProviderTurnEvent] = []
    opening = asyncio.Event()
    release = asyncio.Event()
    capture_current = True
    opens = 0

    async def sleep(delay):
        await (asyncio.sleep(0) if delay < 1 else clock.sleep(delay))

    async def factory(_settings, _epoch):
        nonlocal opens
        opens += 1
        if opens == 2:
            opening.set()
            await release.wait()
        return sessions[opens - 1]

    engine = ScopedRecognitionEngine(
        factory,
        channel="self",
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=0.01),
        monotonic_clock=clock.now,
        sleep=sleep,
    )
    engine.bind_event_sink(emitted.append)
    try:
        await engine.handle_owned_vad_event(start)
        if recovery == "normal_idle":
            await engine.handle_owned_vad_event(end)
            await clock.advance_to(161)
            await wait_until(lambda: ("close",) in sessions[0].calls)
        else:
            sessions[0].send_gate.clear()
            await engine.handle_stream_input(stream_input(ledger, 6, 10))
        onset = stream_input(
            ledger, 10, 14, speech_observed=True, is_current=lambda: capture_current
        )
        onset = replace(
            onset,
            event=replace(
                onset.event,
                pre_roll=np.full(4, 0.1, dtype=np.float32),
                pre_roll_capture=(span(6, 6, 10),),
            ),
        )
        pending = asyncio.create_task(engine.handle_stream_input(onset))
        await opening.wait()
        if invalidation == "settings":
            ledger.rebind(
                activation_generation=3, settings=settings("gemini_transcribe", signature="b")
            )
        elif invalidation == "activation":
            ledger.rebind(activation_generation=4, settings=ledger.settings)
        elif invalidation == "capture":
            capture_current = False
        elif invalidation == "cancelled":
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        else:
            await engine.abort(reason=invalidation)
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        await wait_until(lambda: ("close",) in sessions[1].calls)
        assert sessions[1].stream is None
        assert sessions[1].audio == []
        assert sessions[1].requests == []
        await engine.handle_stream_input(stream_input(ledger, 14, 18))
        assert opens == 2
    finally:
        release.set()
        await engine.close()
    expected_outcome = "cancelled" if recovery == "write_failure" else "submitted"
    assert [
        (event.identity, event.outcome)
        for event in emitted
        if isinstance(event, STTProviderInputTerminal)
    ] == [(sessions[0].requests[0].identity, expected_outcome)]


@pytest.mark.asyncio
async def test_continuous_stream_recovery_waits_for_physical_cleanup_and_stops_if_quarantined() -> (
    None
):
    class QuarantinedStreamSession(ControlledStreamSession):
        def __init__(self) -> None:
            super().__init__()
            self.release = asyncio.Event()

        async def stop(self) -> None:
            self.calls.append(("stop",))
            while not self.release.is_set():
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    pass

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    start, _, _ = segment_events(ledger, start_sample=0, now=0)
    session = QuarantinedStreamSession()
    opens = 0
    failures: list[Exception] = []
    emitted: list[STTProviderTurnEvent] = []

    async def factory(_settings, _epoch):
        nonlocal opens
        opens += 1
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="self",
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=0.01, readiness_timeout_s=0.01),
        terminal_failure_sink=failures.append,
    )
    engine.bind_event_sink(emitted.append)
    try:
        await engine.handle_owned_vad_event(start)
        session.send_gate.clear()
        await engine.handle_stream_input(stream_input(ledger, 6, 10))
        await engine.handle_stream_input(stream_input(ledger, 10, 14))
        await engine.handle_stream_input(stream_input(ledger, 14, 18))
        assert opens == 1
        assert len(failures) == 1
        assert failures[0].category == "timeout"
        assert failures[0].code == "stt.provider_stream_write_timeout"
        session.release.set()
        await wait_until(lambda: engine.cleanup_debt == 0)
        await engine.handle_stream_input(stream_input(ledger, 18, 22))
        assert opens == 1
    finally:
        session.release.set()
        await engine.close()
    assert [
        (event.identity, event.outcome)
        for event in emitted
        if isinstance(event, STTProviderInputTerminal)
    ] == [(session.requests[0].identity, "cancelled")]


@pytest.mark.asyncio
async def test_independent_scoped_context_deduplicates_seen_audio_and_retains_initial_context() -> (
    None
):
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    first, _, end = segment_events(ledger, start_sample=0, now=0)
    session = ControlledStreamSession()
    emitted: list[STTProviderTurnEvent] = []

    async def factory(_settings, _epoch):
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="self",
        watchdog_resolver=lambda _: watchdogs(),
    )
    engine.bind_event_sink(emitted.append)
    try:
        await engine.handle_owned_vad_event(first)
        await engine.handle_stream_input(stream_input(ledger, 6, 10))
        await engine.handle_owned_vad_event(end)
        successor = ledger.observe_vad_event(
            SpeechStart(
                uuid4(),
                np.full(2, 0.1, dtype=np.float32),
                np.full(4, 0.2, dtype=np.float32),
                pre_roll_capture=(span(10, 4, 6),),
                chunk_capture=(span(11, 10, 14),),
            ),
            now_monotonic_s=1,
        )
        await engine.handle_owned_vad_event(successor)
        assert [
            (s.normalized_start_sample, s.normalized_end_sample)
            for _, ranges in session.audio
            for s in ranges
        ] == [(0, 2), (2, 6), (6, 10), (10, 14)]
    finally:
        await engine.close()
    assert [
        (event.identity, event.outcome)
        for event in emitted
        if isinstance(event, STTProviderInputTerminal)
    ] == [
        (session.requests[0].identity, "submitted"),
        (session.requests[1].identity, "cancelled"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_independent_final_freezes_latest_source_speech_before_deferred_delivery(
    channel: str,
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    first, chunk, end = segment_events(ledger, start_sample=0, now=100)
    session = ControlledStreamSession()
    emitted: list[STTRecognitionUnitTerminal] = []
    delivery_entered = asyncio.Event()
    release_delivery = asyncio.Event()

    async def factory(_settings, _epoch):
        return session

    async def sink(event):
        if isinstance(event, STTRecognitionUnitTerminal):
            delivery_entered.set()
            await release_delivery.wait()
            emitted.append(event)

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        monotonic_clock=lambda: 500.0,
        watchdog_resolver=lambda _: watchdogs(),
    )
    engine.bind_event_sink(sink)
    try:
        await engine.observe_source_activity(speech_observed=True, observed_at_monotonic_s=400)
        await engine.handle_stream_input(stream_input(ledger, 6, 10, speech_observed=True))
        await engine.handle_stream_input(stream_input(ledger, 10, 14))
        await engine.handle_owned_vad_event(first)
        await engine.handle_owned_vad_event(chunk)
        await engine.handle_stream_input(stream_input(ledger, 10, 14))
        assert session.stream is not None
        session.emit(STTRecognitionUnit(RecognitionUnitIdentity(session.stream, uuid4(), 1), "one"))
        await asyncio.wait_for(delivery_entered.wait(), timeout=1)
        session.emit(STTRecognitionUnit(RecognitionUnitIdentity(session.stream, uuid4(), 2), "two"))
        await wait_until(lambda: engine._last_receipt_sequence == 2)
        await engine.handle_stream_input(stream_input(ledger, 14, 18, speech_observed=True))
        await engine.handle_owned_vad_event(end)
        release_delivery.set()
        await wait_until(lambda: len(emitted) == 2)
        assert [(event.unit.text, event.unit.estimated_last_speech_at) for event in emitted] == [
            ("one", 10 / 16000),
            ("two", 10 / 16000),
        ]
        session.emit(
            STTRecognitionUnit(RecognitionUnitIdentity(session.stream, uuid4(), 3), "after seal")
        )
        await wait_until(lambda: len(emitted) == 3)
        assert emitted[2].unit.estimated_last_speech_at == 18 / 16000
    finally:
        release_delivery.set()
        await engine.close()


@pytest.mark.asyncio
async def test_independent_final_without_observed_source_speech_has_no_estimate() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    first, _, _ = segment_events(ledger, start_sample=0, now=100)
    session = ControlledStreamSession()
    emitted: list[STTProviderTurnEvent] = []

    async def factory(_settings, _epoch):
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=emitted.append,
        monotonic_clock=lambda: 500.0,
        watchdog_resolver=lambda _: watchdogs(),
    )
    try:
        await engine.observe_source_activity(speech_observed=True, observed_at_monotonic_s=400)
        await engine.handle_stream_input(stream_input(ledger, 2, 6))
        await engine.handle_owned_vad_event(first)
        await engine.handle_stream_input(stream_input(ledger, 6, 10))
        assert session.stream is not None
        session.emit(
            STTRecognitionUnit(RecognitionUnitIdentity(session.stream, uuid4(), 1), "final")
        )
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        finals = [event for event in emitted if isinstance(event, STTRecognitionUnitTerminal)]
        assert finals[0].unit.estimated_last_speech_at is None
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_independent_seal_logs_open_unit_and_late_final_latency(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    first, chunk, end = segment_events(ledger, start_sample=0, now=100)
    session = ControlledStreamSession()
    clock = ControlledMonotonicClock(value=500.0)

    async def factory(_settings, _epoch):
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="peer",
        event_sink=lambda _event: None,
        monotonic_clock=clock.now,
        watchdog_resolver=lambda _: watchdogs(),
    )
    with caplog.at_level(logging.INFO, logger="puripuly_heart.core.stt.scoped_engine"):
        try:
            await engine.handle_stream_input(stream_input(ledger, 6, 10, speech_observed=True))
            await engine.handle_owned_vad_event(first)
            await engine.handle_owned_vad_event(chunk)
            assert session.stream is not None
            unit_id = uuid4()
            for sequence, text in enumerate(("hel", "hello", "hello the"), start=1):
                session.emit(
                    STTRecognitionUnit(
                        RecognitionUnitIdentity(session.stream, unit_id, sequence),
                        f"private {text}",
                        is_final=False,
                    )
                )
                await wait_until(
                    lambda sequence=sequence: engine._last_receipt_sequence == sequence
                )
                clock.value += 0.5
            await engine.handle_stream_input(stream_input(ledger, 10, 14))
            await engine.handle_owned_vad_event(end)
            clock.value += 0.42
            session.emit(
                STTRecognitionUnit(
                    RecognitionUnitIdentity(session.stream, unit_id, 4), "private hello there"
                )
            )
            await wait_until(lambda: engine._last_receipt_sequence == 4)
        finally:
            await engine.close()

    messages = [record.getMessage() for record in caplog.records]
    terminal = [line for line in messages if line.startswith("[Recognition] terminal ")]
    assert len(terminal) == 1
    assert terminal[0].endswith(
        "unit_partials=3 unit_finals=0 open_unit_ms=1500 open_unit_receipts=3"
    )
    unit_final = [line for line in messages if line.startswith("[Recognition] unit_final ")]
    assert unit_final == [
        "[Recognition] unit_final channel=peer provider=gemini_transcribe "
        f"epoch={session.stream.provider_epoch_id} seal_reason=silence after_seal_ms=420 "
        "unit_ms=1920 unit_receipts=4"
    ]
    assert not any("private" in line for line in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel", "provider", "member", "reason", "pause_ms", "should_freeze"),
    [
        ("peer", "gemini_transcribe", None, "delivery_pause", 512, True),
        ("peer", "rolling_free", "gemini_transcribe", "silence", 800, True),
        ("peer", "gemini_transcribe", None, "delivery_pause", 192, False),
        ("peer", "gemini_transcribe", None, "delivery_deadline", 512, False),
        ("self", "gemini_transcribe", None, "silence", 800, False),
        ("peer", "rolling_free", "other", "delivery_pause", 800, False),
    ],
)
async def test_peer_preview_grace_preserves_native_final(
    channel, provider, member, reason, pause_ms, should_freeze
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings(provider))
    start, chunk, end = segment_events(
        ledger, start_sample=0, now=100, reason=reason, trailing_silence_ms=pause_ms
    )
    session = ControlledStreamSession()
    session.recognizer_id = member
    clock = ControlledMonotonicClock(value=100.0)
    emitted = []

    async def factory(_settings, _epoch):
        return session

    engine = ScopedRecognitionEngine(
        factory, channel=channel, event_sink=emitted.append, monotonic_clock=clock.now
    )
    try:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        uid = uuid4()

        async def send(sequence, text, *, final=False):
            unit = STTRecognitionUnit(
                RecognitionUnitIdentity(session.stream, uid, sequence), text, is_final=final
            )
            session.emit(unit)
            await wait_until(lambda: engine._last_receipt_sequence == sequence)

        await send(1, "before pause")
        session.seal_gate.clear()
        sealing = asyncio.create_task(engine.handle_owned_vad_event(end))
        try:
            await wait_until(lambda: any(call[0] == "seal" for call in session.calls))
            session.emit(
                STTProviderInputTerminal(session.requests[-1].identity, "submitted", channel)
            )
            await send(2, "during seal")
            assert not any(isinstance(e, STTRecognitionPreviewDeadline) for e in emitted)
            clock.value += 1.0
        finally:
            session.seal_gate.set()
            await sealing
        clock.value += 0.599
        await send(3, "within grace")
        clock.value += 0.002
        await send(4, "past grace")
        await send(5, "corrected ending", final=True)
        assert [e.text for e in emitted if isinstance(e, STTRecognitionUnit)] == [
            "before pause",
            "during seal",
            "within grace",
            *([] if should_freeze else ["past grace"]),
        ]
        finals = [e.unit for e in emitted if isinstance(e, STTRecognitionUnitTerminal)]
        assert [(u.identity.unit_id, u.text) for u in finals] == [(uid, "corrected ending")]
        assert [e.unit_id for e in emitted if isinstance(e, STTRecognitionPreviewDeadline)] == (
            [uid] if should_freeze else []
        )
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("final_before_ack", [True, False], ids=["before-ack", "after-ack"])
async def test_ordered_gemini_fence_resolves_final_before_stall_retirement(
    monkeypatch, final_before_ack: bool
) -> None:
    from puripuly_heart.providers.stt.gemini_transcribe import _GeminiTranscribeLiveSession
    from tests.helpers.scoped_provider_sessions import (
        _FakeGeminiLive,
        _gemini_message,
        _gemini_session,
    )

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock(value=100.0)
    wire_entered = asyncio.Event()
    release_wire = asyncio.Event()
    receipt_held = asyncio.Event()
    release_receipt = asyncio.Event()
    second_end = False
    emitted: list[STTProviderTurnEvent] = []
    sessions = []
    original_send = _FakeGeminiLive.send_realtime_input
    original_events = _GeminiTranscribeLiveSession.turn_events

    async def send_realtime_input(live, **options):
        if second_end and options.get("audio_stream_end"):
            wire_entered.set()
            await release_wire.wait()
        await original_send(live, **options)

    async def turn_events(session):
        async for event in original_events(session):
            if second_end and (
                (final_before_ack and isinstance(event, STTRecognitionUnit) and event.is_final)
                or (
                    not final_before_ack
                    and isinstance(event, STTProviderInputTerminal)
                    and event.audio_fence is not None
                )
            ):
                receipt_held.set()
                await release_receipt.wait()
            yield event

    monkeypatch.setattr(_FakeGeminiLive, "send_realtime_input", send_realtime_input)
    monkeypatch.setattr(_GeminiTranscribeLiveSession, "turn_events", turn_events)

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        sessions.append((session, live))
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=2.0),
    )
    sealing = None
    try:
        start, chunk, end = segment_events(ledger, start_sample=0, now=100, trailing_silence_ms=500)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        session, live = sessions[0]
        live.push(_gemini_message(interim="first preview"))
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))
        partial = next(e for e in emitted if isinstance(e, STTRecognitionUnit))
        await engine.handle_owned_vad_event(end)
        await wait_until(lambda: any(isinstance(e, STTRecognitionPreviewDeadline) for e in emitted))

        clock.value = 101.0
        start, chunk, end = segment_events(
            ledger, start_sample=10, now=101, trailing_silence_ms=500
        )
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        second_end = True
        sealing = asyncio.create_task(engine.handle_owned_vad_event(end))
        await asyncio.wait_for(wire_entered.wait(), 1)
        final = _gemini_message(final="native result")
        if final_before_ack:
            live.push(final)
            await asyncio.wait_for(receipt_held.wait(), 1)
        release_wire.set()
        await asyncio.wait_for(sealing, 1)
        if final_before_ack:
            live.push(_gemini_message(interim="opened after acknowledgement"))
            await wait_until(lambda: session._receipt_sequence == 3)
        else:
            await asyncio.wait_for(receipt_held.wait(), 1)
            live.push(final)
            await wait_until(lambda: session._receipt_sequence == 2)
        assert engine._session is session
        assert not any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted)
        assert sum(item.get("audio_stream_end", False) for item in live.sent) == 2

        release_receipt.set()
        if final_before_ack:
            await wait_until(lambda: engine._last_receipt_sequence == 3)
            clock.value = 102.0
            live.push(_gemini_message(interim="independent preview still growing"))
            await wait_until(lambda: engine._last_receipt_sequence == 4)
            assert [e.unit_id for e in emitted if isinstance(e, STTRecognitionPreviewDeadline)] == [
                partial.identity.unit_id
            ]
            assert [e.text for e in emitted if isinstance(e, STTRecognitionUnit)][-2:] == [
                "opened after acknowledgement",
                "independent preview still growing",
            ]
            await engine.handle_stream_input(stream_input(ledger, 20, 24, speech_observed=True))
            assert len(sessions) == 1 and not live.closed
            assert [
                (e.unit.identity.unit_id, e.unit.text)
                for e in emitted
                if isinstance(e, STTRecognitionUnitTerminal)
            ] == [(partial.identity.unit_id, "native result")]
        else:
            await wait_until(lambda: live.closed)
            assert not any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted)
            await engine.handle_stream_input(stream_input(ledger, 20, 24))
            assert len(sessions) == 1
            await engine.handle_stream_input(stream_input(ledger, 24, 28, speech_observed=True))
            assert len(sessions) == 2
            assert [item["audio"]["data"] for item in sessions[1][1].sent] == [b"\x33\x33" * 4]
    finally:
        release_wire.set()
        release_receipt.set()
        if sealing is not None:
            await asyncio.gather(sealing, return_exceptions=True)
        await engine.close()


@pytest.mark.asyncio
async def test_ordered_gemini_fence_does_not_arm_first_post_write_interim(monkeypatch) -> None:
    from tests.helpers.scoped_provider_sessions import (
        _FakeGeminiLive,
        _gemini_message,
        _gemini_session,
    )

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    start, chunk, end = segment_events(ledger, start_sample=0, now=100, trailing_silence_ms=500)
    clock = ControlledMonotonicClock(value=100.0)
    wire_entered = asyncio.Event()
    release_wire = asyncio.Event()
    emitted: list[STTProviderTurnEvent] = []
    connections = []
    original_send = _FakeGeminiLive.send_realtime_input

    async def send_realtime_input(live, **options):
        if options.get("audio_stream_end"):
            wire_entered.set()
            await release_wire.wait()
        await original_send(live, **options)

    monkeypatch.setattr(_FakeGeminiLive, "send_realtime_input", send_realtime_input)

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        connections.append(live)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=2.0),
    )
    sealing = None
    try:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        live = connections[0]
        sealing = asyncio.create_task(engine.handle_owned_vad_event(end))
        await asyncio.wait_for(wire_entered.wait(), 1)
        interim = _gemini_message(interim="first post-write preview")
        release_wire.set()
        live.push(interim)
        await asyncio.wait_for(sealing, 1)
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))

        clock.value += 0.7
        live.push(_gemini_message(interim="post-write preview grows"))
        live.push(_gemini_message(final="native final"))
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        assert sum(item.get("audio_stream_end", False) for item in live.sent) == 1
        assert not any(isinstance(e, STTRecognitionPreviewDeadline) for e in emitted)
        partials = [e for e in emitted if isinstance(e, STTRecognitionUnit)]
        assert [e.text for e in partials] == [
            "first post-write preview",
            "post-write preview grows",
        ]
        finals = [e.unit for e in emitted if isinstance(e, STTRecognitionUnitTerminal)]
        assert [(unit.identity.unit_id, unit.text) for unit in finals] == [
            (partials[0].identity.unit_id, "native final")
        ]
    finally:
        release_wire.set()
        if sealing is not None:
            await asyncio.gather(sealing, return_exceptions=True)
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("previous_unit", [False, True], ids=["first-unit", "successor"])
async def test_ordered_gemini_fence_arms_unit_open_at_write_with_absolute_grace(
    monkeypatch, previous_unit: bool
) -> None:
    from tests.helpers.scoped_provider_sessions import (
        _FakeGeminiLive,
        _gemini_message,
        _gemini_session,
    )

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock(value=100.0)
    wire_entered = asyncio.Event()
    release_wire = asyncio.Event()
    preview_held = asyncio.Event()
    release_preview = asyncio.Event()
    hold_wire = False
    emitted: list[STTProviderTurnEvent] = []
    sessions = []
    original_send = _FakeGeminiLive.send_realtime_input

    async def send_realtime_input(live, **options):
        if hold_wire and options.get("audio_stream_end"):
            wire_entered.set()
            await release_wire.wait()
        await original_send(live, **options)

    monkeypatch.setattr(_FakeGeminiLive, "send_realtime_input", send_realtime_input)

    async def sink(event):
        emitted.append(event)
        if isinstance(event, STTRecognitionUnit) and event.text == "opens during write":
            preview_held.set()
            await release_preview.wait()

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        sessions.append((session, live))
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=sink,
        monotonic_clock=clock.now,
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=2.0),
    )
    sealing = None
    try:
        if previous_unit:
            start, chunk, end = segment_events(
                ledger, start_sample=0, now=99, trailing_silence_ms=500
            )
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(chunk)
            sessions[0][1].push(_gemini_message(interim="previous unit"))
            await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))
            await engine.handle_owned_vad_event(end)
            await wait_until(
                lambda: any(isinstance(e, STTRecognitionPreviewDeadline) for e in emitted)
            )
        clock.value = 101.0
        start, chunk, end = segment_events(
            ledger, start_sample=10 if previous_unit else 0, now=101, trailing_silence_ms=500
        )
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        hold_wire = True
        sealing = asyncio.create_task(engine.handle_owned_vad_event(end))
        await asyncio.wait_for(wire_entered.wait(), 1)
        session, live = sessions[0]
        if previous_unit:
            live.push(_gemini_message(final="previous final"))
            await wait_until(
                lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted)
            )
        live.push(_gemini_message(interim="opens during write"))
        await asyncio.wait_for(preview_held.wait(), 1)
        partial = next(
            e
            for e in emitted
            if isinstance(e, STTRecognitionUnit) and e.text == "opens during write"
        )
        assert not sealing.done()
        assert not any(
            isinstance(e, STTRecognitionPreviewDeadline) and e.unit_id == partial.identity.unit_id
            for e in emitted
        )
        clock.value = 102.0
        release_wire.set()
        await asyncio.wait_for(sealing, 1)
        clock.value = 103.0
        live.push(_gemini_message(interim="already past grace"))
        live.push(_gemini_message(final="new native final"))
        release_preview.set()
        await wait_until(
            lambda: sum(isinstance(e, STTRecognitionUnitTerminal) for e in emitted)
            == (2 if previous_unit else 1)
        )
        deadlines = [e for e in emitted if isinstance(e, STTRecognitionPreviewDeadline)]
        assert len(deadlines) == (2 if previous_unit else 1)
        assert deadlines[-1].unit_id == partial.identity.unit_id
        assert deadlines[-1].expires_at_s == pytest.approx(102.6)
        assert [e.text for e in emitted if isinstance(e, STTRecognitionUnit)] == [
            *(["previous unit"] if previous_unit else []),
            "opens during write",
        ]
        assert [
            (e.unit.identity.unit_id, e.unit.text)
            for e in emitted
            if isinstance(e, STTRecognitionUnitTerminal)
        ][-1] == (partial.identity.unit_id, "new native final")
        assert engine._session is session and not live.closed
    finally:
        release_wire.set()
        release_preview.set()
        if sealing is not None:
            await asyncio.gather(sealing, return_exceptions=True)
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel", "preview", "onset"),
    [
        ("self", False, False),
        ("self", False, True),
        ("peer", True, True),
        ("peer", False, True),
        ("peer", True, False),
    ],
)
async def test_gemini_missed_local_onset_keeps_native_final_across_guard(
    channel: str, preview: bool, onset: bool
) -> None:
    from tests.helpers.scoped_provider_sessions import _gemini_message, _gemini_session

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock()
    wires = []
    emitted = []

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        wires.append(live)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        watchdog_resolver=lambda _: watchdogs(
            max_session_age_s=10.0, write_timeout_s=2.0, drain_timeout_s=0.2
        ),
    )
    try:
        start, chunk, end = segment_events(ledger, start_sample=0, now=0)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        await clock.advance_to(7.70)
        await engine.handle_owned_vad_event(end)
        await clock.advance_to(7.75)
        await engine.handle_stream_input(stream_input(ledger, 10, 16))
        if preview:
            wires[0].push(_gemini_message(interim="late"))
            await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))
        await clock.advance_to(7.78)
        successor = asyncio.create_task(
            engine.handle_stream_input(stream_input(ledger, 16, 20, speech_observed=onset))
        )
        await wait_until(lambda: any(t < 10 and not f.done() for t, f in clock.sleepers))
        assert len(wires) == 1
        assert wires[0].sent[-1] == {"audio_stream_end": True}
        if not preview or onset:
            wires[0].push(_gemini_message(final="late final"))
            await wait_until(
                lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted)
            )
            assert [e.unit.text for e in emitted if isinstance(e, STTRecognitionUnitTerminal)] == [
                "late final"
            ]
        await clock.advance_to(7.99)
        await asyncio.wait_for(successor, 1.0)
        assert len(wires) == 2
        assert wires[1].sent[0]["audio"]["data"] == float32_to_pcm16le_bytes(
            np.full(4, 0.4, dtype=np.float32)
        )
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("sealed_at", [9.4, 9.9])
async def test_peer_preview_at_cap_sends_first_successor_frame_to_new_session(
    sealed_at: float,
) -> None:
    from tests.helpers.scoped_provider_sessions import _gemini_message, _gemini_session

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock()
    sessions = []
    emitted = []

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        sessions.append(live)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="peer",
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        watchdog_resolver=lambda _: watchdogs(max_session_age_s=10.0, drain_timeout_s=0.5),
    )
    try:
        start, chunk, end = segment_events(ledger, start_sample=0, now=0)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        await clock.advance_to(sealed_at)
        sessions[0].push(_gemini_message(interim="unfinished"))
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))
        await engine.handle_owned_vad_event(end)
        frame = stream_input(ledger, 10, 16, speech_observed=True)
        successor = asyncio.create_task(engine.handle_stream_input(frame))
        await wait_until(lambda: sum(not f.done() for _, f in clock.sleepers) >= 2)
        await clock.advance_to(min(sealed_at + 0.5, 10.0))
        await asyncio.wait_for(successor, 1.0)
        assert len(sessions) == 2
        assert sessions[0].sent[-1] == {"audio_stream_end": True}
        assert [item["audio"]["data"] for item in sessions[1].sent] == [
            float32_to_pcm16le_bytes(frame.event.chunk)
        ]
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_gemini_ceiling_rotation_at_speech_start_keeps_whole_utterance(channel: str) -> None:
    from tests.helpers.scoped_provider_sessions import _gemini_message, _gemini_session

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock()
    sessions = []
    emitted: list[object] = []

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        sessions.append((session, live))
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        watchdog_resolver=lambda _: watchdogs(max_session_age_s=10.0, write_timeout_s=2.0),
    )
    try:
        for event in segment_events(ledger, start_sample=0, now=0.0):
            await engine.handle_owned_vad_event(event)
        for i in range(5):
            await clock.advance_to(7.79 + i * 0.032)
            await engine.handle_stream_input(
                stream_input(ledger, 10 + i * 2, 12 + i * 2, speech_observed=i == 3)
            )
        await clock.advance_to(7.95)
        successor = asyncio.create_task(
            engine.handle_stream_input(stream_input(ledger, 20, 26, speech_observed=True))
        )
        await wait_until(lambda: any(t < 10 and not f.done() for t, f in clock.sleepers))
        assert sessions[0][1].sent[-1] == {"audio_stream_end": True}
        await clock.advance_to(7.99)
        await asyncio.wait_for(successor, 1.0)
        for event in segment_events(ledger, start_sample=20, now=7.99):
            await engine.handle_owned_vad_event(event)

        assert len(sessions) == 2
        assert not any(
            isinstance(e, STTProviderInputTerminal | STTProviderTurnTerminal)
            and e.outcome == "failed"
            for e in emitted
        )
        old_live, live = sessions[0][1], sessions[1][1]
        assert b"".join(
            item["audio"]["data"] for item in old_live.sent if "audio" in item
        ) == float32_to_pcm16le_bytes(
            np.array([0.1] * 2 + [0.2] * 4 + [0.3] * 4 + [0.4] * 10, np.float32)
        )
        assert b"".join(
            item["audio"]["data"] for item in live.sent if "audio" in item
        ) == float32_to_pcm16le_bytes(np.array([0.4] * 6 + [0.3] * 4, np.float32))
        assert live.sent[-1] == {"audio_stream_end": True}
        live.push(_gemini_message(final="whole utterance"))
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        assert [e.unit.text for e in emitted if isinstance(e, STTRecognitionUnitTerminal)] == [
            "whole utterance"
        ]
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_gemini_seal_near_ceiling_keeps_session_until_its_final(channel: str) -> None:
    from tests.helpers.scoped_provider_sessions import _gemini_message, _gemini_session

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock()
    sessions = []
    emitted: list[object] = []

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        sessions.append((session, live))
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        watchdog_resolver=lambda _: watchdogs(max_session_age_s=10.0, write_timeout_s=2.0),
    )
    try:
        start, chunk, end = segment_events(ledger, start_sample=0, now=0.0)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        await clock.advance_to(9.0)
        await engine.handle_owned_vad_event(end)
        session, live = sessions[0]
        successor = asyncio.create_task(
            engine.handle_stream_input(stream_input(ledger, 10, 16, speech_observed=True))
        )
        await wait_until(lambda: any(t < 10 and not f.done() for t, f in clock.sleepers))
        live.push(_gemini_message(final="sealed near ceiling"))
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        assert [e.unit.text for e in emitted if isinstance(e, STTRecognitionUnitTerminal)] == [
            "sealed near ceiling"
        ]
        assert len(sessions) == 1 and engine._session is session and not live.closed
        assert live.sent[-1] == {"audio_stream_end": True}
        await clock.advance_to(9.04)
        await asyncio.wait_for(successor, 1)
        assert len(sessions) == 2
        for event in segment_events(ledger, start_sample=10, now=9.04):
            await engine.handle_owned_vad_event(event)
        next_live = sessions[1][1]
        assert b"".join(
            item["audio"]["data"] for item in next_live.sent if "audio" in item
        ) == float32_to_pcm16le_bytes(np.array([0.4] * 6 + [0.3] * 4, np.float32))
        next_live.push(_gemini_message(final="fresh"))
        await wait_until(
            lambda: len([e for e in emitted if isinstance(e, STTRecognitionUnitTerminal)]) == 2
        )
        assert [e.unit.text for e in emitted if isinstance(e, STTRecognitionUnitTerminal)] == [
            "sealed near ceiling",
            "fresh",
        ]
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_peer_gemini_opens_fresh_epoch_for_long_speech_crossing_old_guard() -> None:
    from types import SimpleNamespace

    from puripuly_heart.app.wiring.wiring_local_asr_provider_runtime import _recognition_watchdogs

    config = SimpleNamespace(provider="gemini_transcribe", channel="peer", drain_timeout_s=2.0)
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings(config.provider))
    clock = ControlledMonotonicClock()
    sessions = []
    emitted = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="peer",
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        watchdog_resolver=lambda _: _recognition_watchdogs(config),
    )
    try:
        await engine.observe_source_activity(speech_observed=True)
        for event in segment_events(ledger, start_sample=0, now=0):
            await engine.handle_owned_vad_event(event)
        await clock.advance_to(530.98)
        await engine.handle_stream_input(stream_input(ledger, 10, 16, speech_observed=True))
        await clock.advance_to(531.04)
        await engine.handle_stream_input(stream_input(ledger, 16, 20, speech_observed=True))
        start, chunk, end = segment_events(ledger, start_sample=10, now=531.04)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        await clock.advance_to(540.18)
        await engine.handle_owned_vad_event(end)
        assert [e.outcome for e in emitted if isinstance(e, STTProviderInputTerminal)] == [
            "submitted",
            "submitted",
        ]
        assert len(sessions) == 2
        assert [
            (part.normalized_start_sample, part.normalized_end_sample)
            for _, spans in sessions[1].audio
            for part in spans
        ] == [(10, 16), (16, 20)]
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_expired_peer_preview_accepts_final_at_second_seal_inside_guard() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock()
    sessions = []
    emitted = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel="peer",
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        watchdog_resolver=lambda _: watchdogs(max_session_age_s=10.0, write_timeout_s=2.0),
    )
    try:
        start, chunk, end = segment_events(
            ledger, start_sample=0, now=0, reason="silence", trailing_silence_ms=900
        )
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        stream = sessions[0].stream
        uid = uuid4()
        sessions[0].emit(
            STTRecognitionUnit(RecognitionUnitIdentity(stream, uid, 1), "preview", is_final=False)
        )
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))
        await engine.handle_owned_vad_event(end)
        await wait_until(lambda: any(isinstance(e, STTRecognitionPreviewDeadline) for e in emitted))
        await clock.advance_to(7.93)
        await engine.handle_stream_input(stream_input(ledger, 10, 16, speech_observed=True))
        await clock.advance_to(7.97)
        for event in segment_events(
            ledger, start_sample=10, now=7.97, reason="silence", trailing_silence_ms=900
        ):
            await engine.handle_owned_vad_event(event)
        sessions[0].emit(STTRecognitionUnit(RecognitionUnitIdentity(stream, uid, 2), "corrected"))
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        assert [e.unit.text for e in emitted if isinstance(e, STTRecognitionUnitTerminal)] == [
            "corrected"
        ]
        await clock.advance_to(8.1)
        successor = stream_input(ledger, 20, 24)
        await engine.handle_stream_input(successor)
        assert sessions[1].audio[0][1] == successor.event.capture
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_streamed_onset_crossing_guard_stays_on_one_session_until_seal() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock()
    sessions = []
    emitted = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=emitted.append,
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        watchdog_resolver=lambda _: watchdogs(max_session_age_s=10.0, write_timeout_s=2.0),
    )
    try:
        for event in segment_events(ledger, start_sample=0, now=0):
            await engine.handle_owned_vad_event(event)
        await clock.advance_to(7.93)
        await engine.handle_stream_input(stream_input(ledger, 10, 16, speech_observed=True))
        await clock.advance_to(7.97)
        await engine.handle_stream_input(stream_input(ledger, 16, 20, speech_observed=True))
        for event in segment_events(ledger, start_sample=10, now=7.97):
            await engine.handle_owned_vad_event(event)
        assert [e.outcome for e in emitted if isinstance(e, STTProviderInputTerminal)] == [
            "submitted",
            "submitted",
        ]
        assert len(sessions) == 1
        await clock.advance_to(8.1)
        await engine.handle_stream_input(stream_input(ledger, 20, 24))
        assert [
            (span.normalized_start_sample, span.normalized_end_sample)
            for session in sessions
            for _, ranges in session.audio
            for span in ranges
        ] == [(0, 2), (2, 6), (6, 10), (10, 16), (16, 20), (20, 24)]
        assert len(sessions) == 2
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_stalled_gemini_unit_resumes_only_with_fresh_speech() -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock(value=100.0)
    sessions = []
    emitted = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(factory, event_sink=emitted.append, monotonic_clock=clock.now)
    try:
        for start_sample in (0, 10):
            start, chunk, end = segment_events(
                ledger, start_sample=start_sample, now=clock.now(), trailing_silence_ms=512
            )
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(chunk)
            if start_sample == 0:
                sessions[0].emit(
                    STTRecognitionUnit(
                        RecognitionUnitIdentity(sessions[0].stream, uuid4(), 1),
                        "open",
                        is_final=False,
                    )
                )
                await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))
            await engine.handle_owned_vad_event(end)
            clock.value += 1.0
        await wait_until(lambda: ("close",) in sessions[0].calls)
        await engine.handle_stream_input(stream_input(ledger, 20, 22))
        assert len(sessions) == 1
        fresh = stream_input(ledger, 22, 25, speech_observed=True)
        pre_roll = np.array([0.1, 0.2, 0.3, 0.5], dtype=np.float32)
        await engine.handle_stream_input(
            replace(
                fresh,
                event=replace(fresh.event, pre_roll=pre_roll, pre_roll_capture=(span(18, 18, 22),)),
            )
        )
        assert len(sessions) == 2
        assert sessions[1].audio == [
            (
                float32_to_pcm16le_bytes(pre_roll[2:]),
                (span(18, 18, 22).slice_normalized(20, 22),),
            ),
            (float32_to_pcm16le_bytes(fresh.event.chunk), fresh.event.capture),
        ]
        sessions[1].emit(
            STTRecognitionUnit(RecognitionUnitIdentity(sessions[1].stream, uuid4(), 1), "next")
        )
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        assert [e.unit.text for e in emitted if isinstance(e, STTRecognitionUnitTerminal)] == [
            "next"
        ]
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("segment_start", "expected_payloads", "expected_content"),
    [
        (19, [(22, 25, False), (25, 29, False)], [(22, 29)]),
        (21, [(22, 23, True), (23, 27, False), (27, 31, False)], [(23, 31)]),
    ],
    ids=["overlapping-content", "overlapping-context"],
)
async def test_stalled_rolling_gemini_keeps_ready_turn_fallback_without_replay(
    segment_start, expected_payloads, expected_content
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("rolling_free"))
    clock = ControlledMonotonicClock(value=100.0)
    gemini = ControlledStreamSession()
    gemini.recognizer_id = "gemini_transcribe"

    class Fallback(ControlledScopedSession):
        recognizer_id = "deepgram"

    fallback = Fallback()
    fallback.terminal_on_seal = ("final", "fresh scoped result")
    sessions = []
    emitted: list[STTProviderTurnEvent] = []

    async def factory(_settings, _epoch):
        session = gemini if not sessions else fallback
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(factory, event_sink=emitted.append, monotonic_clock=clock.now)
    try:
        for start_sample in (0, 10):
            start, chunk, end = segment_events(
                ledger, start_sample=start_sample, now=clock.now(), trailing_silence_ms=500
            )
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(chunk)
            if start_sample == 0:
                gemini.emit(
                    STTRecognitionUnit(
                        RecognitionUnitIdentity(gemini.stream, uuid4(), 1),
                        "open",
                        is_final=False,
                    )
                )
                await wait_until(lambda: any(isinstance(e, STTRecognitionUnit) for e in emitted))
            else:
                await engine.handle_stream_input(stream_input(ledger, 20, 22))
            await engine.handle_owned_vad_event(end)
            clock.value += 1.0

        await wait_until(lambda: ("close",) in gemini.calls)
        await engine.handle_stream_input(stream_input(ledger, 22, 23))
        assert sessions == [gemini]
        await engine.handle_stream_input(
            stream_input(ledger, segment_start + 2, segment_start + 6, speech_observed=True)
        )
        assert sessions == [gemini, fallback]
        assert fallback.calls == []

        start, chunk, end = segment_events(ledger, start_sample=segment_start, now=clock.now())
        for event in (start, chunk, end):
            await engine.handle_owned_vad_event(event)
        assert sessions == [gemini, fallback]
        assert len(fallback.requests) == 1
        assert fallback.requests[0].identity.recognizer_id == "deepgram"
        assert fallback.requests[0].identity.segment.activation_generation == 3
        assert [
            (capture.normalized_start_sample, capture.normalized_end_sample, call[5])
            for call in fallback.calls
            if call[0] == "send"
            for capture in call[4]
        ] == expected_payloads
        assert [
            (capture.normalized_start_sample, capture.normalized_end_sample)
            for call in fallback.calls
            if call[0] == "seal"
            for capture in call[2]
        ] == expected_content
        assert [e.text for e in emitted if isinstance(e, STTProviderTurnTerminal)] == [
            "fresh scoped result"
        ]
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    [
        "abort",
        "source_discontinuity",
        "provider_epoch",
        "capture_epoch",
        "capture_epoch_with_speech",
        "activation",
        "settings",
    ],
)
async def test_independent_new_stream_does_not_reuse_retired_speech(boundary: str) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    first, _, end = segment_events(ledger, start_sample=0, now=100)
    sessions: list[ControlledStreamSession] = []
    emitted: list[STTProviderTurnEvent] = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=emitted.append,
        watchdog_resolver=lambda _: watchdogs(),
    )
    try:
        await engine.handle_stream_input(stream_input(ledger, 2, 6, speech_observed=True))
        await engine.handle_owned_vad_event(first)
        await engine.handle_owned_vad_event(end)
        old_stream = sessions[0].stream
        assert old_stream is not None
        if boundary == "abort":
            await engine.abort(reason="toggle_off")
        elif boundary == "source_discontinuity":
            await engine.handle_stream_input(
                OwnedStreamInput(
                    CaptureStreamInput(
                        np.empty((0,), dtype=np.float32),
                        (),
                        boundary_reason="source_discontinuity",
                    ),
                    ledger,
                    ledger.settings,
                    ledger.activation_generation,
                )
            )
        elif boundary == "provider_epoch":
            sessions[0].emit(
                STTProviderEpochEnded(old_stream.provider_epoch_id, orderly=True, reason="closed")
            )
            await wait_until(lambda: engine._session is None)
        successor_ledger = PeerAudioSegmentLedger(
            activation_generation=4 if boundary == "activation" else 3,
            settings=(
                settings("gemini_transcribe", signature="next")
                if boundary == "settings"
                else ledger.settings
            ),
        )
        successor_capture = replace(
            span(2, 10, 14),
            capture_epoch=2 if boundary.startswith("capture_epoch") else 1,
        )
        successor = successor_ledger.observe_vad_event(
            SpeechStart(
                uuid4(),
                np.empty((0,), dtype=np.float32),
                np.full(4, 0.2, dtype=np.float32),
                chunk_capture=(successor_capture,),
            ),
            now_monotonic_s=200,
        )
        if boundary == "capture_epoch_with_speech":
            await engine.handle_stream_input(
                OwnedStreamInput(
                    CaptureStreamInput(
                        np.full(4, 0.2, dtype=np.float32),
                        (successor_capture,),
                        speech_observed=True,
                    ),
                    successor_ledger,
                    successor_ledger.settings,
                    successor_ledger.activation_generation,
                )
            )
        await engine.handle_owned_vad_event(successor)
        session = sessions[-1]
        assert session.stream is not None
        assert session.stream != old_stream
        session.emit(STTRecognitionUnit(RecognitionUnitIdentity(old_stream, uuid4(), 1), "stale"))
        session.emit(
            STTRecognitionUnit(RecognitionUnitIdentity(session.stream, uuid4(), 1), "current")
        )
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        finals = [event for event in emitted if isinstance(event, STTRecognitionUnitTerminal)]
        assert [(event.unit.text, event.unit.estimated_last_speech_at) for event in finals] == [
            ("current", 14 / 16000 if boundary == "capture_epoch_with_speech" else None)
        ]
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("during_drain", [False, True])
async def test_planned_rotation_preserves_original_silence_deadline(
    channel: str, during_drain: bool
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock(value=100)
    sessions = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        watchdog_resolver=lambda _: watchdogs(max_session_age_s=61, write_timeout_s=2),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
        event_sink=lambda _: None,
    )
    try:
        start, chunk, end = segment_events(ledger, start_sample=0, now=100)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(chunk)
        if during_drain:
            await clock.advance_to(159.99)
        await engine.handle_owned_vad_event(end)
        if during_drain:
            quiet = asyncio.create_task(engine.handle_stream_input(stream_input(ledger, 10, 16)))
            await wait_until(lambda: any(t > 160 and not f.done() for t, f in clock.sleepers))
            await clock.advance_to(160.03)
            await asyncio.wait_for(quiet, 1.0)
        else:
            await clock.advance_to(159)
            await engine.handle_stream_input(stream_input(ledger, 10, 16))
            assert sessions[1].audio[-1][1] == (span(10, 10, 16),)
            await clock.advance_to(160)
        count = 1 if during_drain else 2
        await wait_until(lambda: ("close",) in sessions[count - 1].calls)
        await engine.handle_stream_input(stream_input(ledger, 16, 20))
        assert len(sessions) == count
        await engine.handle_stream_input(stream_input(ledger, 20, 26, speech_observed=True))
        assert len(sessions) == count + 1
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_native_speech_extends_idle_but_silence_sleeps_until_source_speech(
    channel: str,
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("gemini_transcribe"))
    start, _, end = segment_events(ledger, start_sample=0, now=100)
    clock = ControlledMonotonicClock(value=100)
    sessions: list[ControlledStreamSession] = []
    emitted: list[object] = []
    failures: list[Exception] = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _: watchdogs(),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )
    try:
        await engine.observe_source_activity(speech_observed=True)
        await engine.handle_stream_input(stream_input(ledger, 0, 6, speech_observed=True))
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        await engine.observe_source_activity(speech_observed=False)
        session = sessions[0]
        assert session.stream is not None
        await clock.advance_to(154)
        await engine.handle_stream_input(stream_input(ledger, 6, 10))
        session.emit(
            STTRecognitionUnit(
                RecognitionUnitIdentity(session.stream, uuid4(), 1), "still speaking"
            )
        )
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        await clock.advance_to(161)
        await engine.handle_stream_input(stream_input(ledger, 10, 14))
        assert len(sessions) == 1
        assert ("close",) not in session.calls
        assert session.audio[-1][1] == (span(10, 10, 14),)
        finals = [e for e in emitted if isinstance(e, STTRecognitionUnitTerminal)]
        assert finals[0].unit.estimated_last_speech_at == 6 / 16000
        await clock.advance_to(200)
        session.emit(STTRecognitionUnit(RecognitionUnitIdentity(session.stream, uuid4(), 2), ""))
        await wait_until(
            lambda: len([e for e in emitted if isinstance(e, STTRecognitionUnitTerminal)]) == 2
        )
        await clock.advance_to(214)
        await wait_until(lambda: ("close",) in session.calls)
        before = tuple(session.audio)
        await engine.handle_stream_input(stream_input(ledger, 14, 18))
        await engine.handle_stream_input(stream_input(ledger, 18, 22))
        assert len(sessions) == 1
        assert tuple(session.audio) == before
        await engine.handle_stream_input(stream_input(ledger, 22, 26, speech_observed=True))
        assert len(sessions) == 2
        assert sessions[1].requests == []
        assert sessions[1].audio == [(b"\x33\x33" * 4, (span(22, 22, 26),))]
        assert failures == []
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retirement", ["max_age", "receive_failure", "go_away", "event_eof"])
@pytest.mark.parametrize("with_context", [False, True])
@pytest.mark.parametrize("open_turn", [False, True])
async def test_independent_retirement_resumes_unsent_audio_without_new_local_turn(
    retirement: str, open_turn: bool, with_context: bool
) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("gemini_transcribe"))
    start, _, end = segment_events(ledger, start_sample=0, now=100)
    clock = ControlledMonotonicClock(value=100)
    sessions: list[ControlledStreamSession] = []
    emitted: list[object] = []
    failures: list[Exception] = []

    async def sleep(delay):
        if delay < 1:
            await asyncio.sleep(0)
        else:
            await clock.sleep(delay)

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _: watchdogs(max_session_age_s=540),
        monotonic_clock=clock.now,
        sleep=sleep,
    )
    try:
        await engine.observe_source_activity(speech_observed=True)
        await engine.handle_owned_vad_event(start)
        if not open_turn:
            await engine.handle_owned_vad_event(end)
        await engine.handle_stream_input(stream_input(ledger, 6, 10))
        previous = sessions[0]
        old_stream = previous.stream
        assert old_stream is not None
        if retirement == "max_age":
            await clock.advance_to(640)
        elif retirement == "event_eof":
            previous.buffer.close()
        else:
            previous.emit(
                STTProviderEpochEnded(
                    old_stream.provider_epoch_id,
                    orderly=False,
                    reason="gemini_go_away" if retirement == "go_away" else "gemini_receive_failed",
                )
            )
        await wait_until(lambda: ("close",) in previous.calls)
        recovery_input = (
            stream_input(ledger, 12, 16) if with_context else stream_input(ledger, 8, 14)
        )
        if with_context:
            recovery_input = replace(
                recovery_input,
                event=replace(
                    recovery_input.event,
                    pre_roll=np.full(2, 0.1, dtype=np.float32),
                    pre_roll_capture=(span(10, 10, 12),),
                ),
            )
        await engine.handle_stream_input(recovery_input)
        assert len(sessions) == 2
        successor = sessions[1]
        assert successor.requests == []
        assert [
            (s.normalized_start_sample, s.normalized_end_sample)
            for _, ranges in successor.audio
            for s in ranges
        ] == ([(12, 16)] if with_context else [(10, 14)])
        assert successor.stream is not None and successor.stream != old_stream
        successor.emit(STTRecognitionUnit(RecognitionUnitIdentity(old_stream, uuid4(), 1), "old"))
        successor.emit(
            STTRecognitionUnit(RecognitionUnitIdentity(successor.stream, uuid4(), 1), "recovered")
        )
        await wait_until(lambda: any(isinstance(e, STTRecognitionUnitTerminal) for e in emitted))
        assert [e.unit.text for e in emitted if isinstance(e, STTRecognitionUnitTerminal)] == [
            "recovered"
        ]
        terminals = [e for e in emitted if isinstance(e, STTProviderInputTerminal)]
        assert len(terminals) == 1
        assert terminals[0].outcome == ("failed" if open_turn else "submitted")
        assert terminals[0].independent_recognition
        if open_turn:
            assert terminals[0].channel_availability is STTChannelAvailability.RECOVERING
        assert failures == []
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["connect", "begin"])
async def test_retired_stream_recovery_exhaustion_faults_once_and_stops_reopening(
    failure: str,
) -> None:
    class RejectedStream(ControlledStreamSession):
        async def begin_stream(self, stream):
            raise OSError("closed before admission")

    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("gemini_transcribe"))
    start, _, end = segment_events(ledger, start_sample=0, now=0)
    session = ControlledStreamSession()
    opens = 0
    failures: list[Exception] = []

    async def factory(_settings, _epoch):
        nonlocal opens
        opens += 1
        if opens == 1:
            return session
        if failure == "connect":
            raise OSError("unavailable")
        return RejectedStream()

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=lambda _: None,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _: watchdogs(),
    )
    try:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        assert session.stream is not None
        session.emit(
            STTProviderEpochEnded(
                session.stream.provider_epoch_id, orderly=False, reason="gemini_receive_failed"
            )
        )
        await wait_until(lambda: ("close",) in session.calls)
        for left in range(6, 46, 4):
            await engine.handle_stream_input(stream_input(ledger, left, left + 4))
        assert opens == 3
        assert len(failures) == 1
        assert failures[0].diagnostic_id
        assert failures[0].channel == engine.channel
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["muted", "source_discontinuity", "toggle_off", "source_eof"])
async def test_retired_stream_cannot_reopen_after_capture_boundary(boundary: str) -> None:
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("gemini_transcribe"))
    start, _, end = segment_events(ledger, start_sample=0, now=0)
    sessions: list[ControlledStreamSession] = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        event_sink=lambda _: None,
        watchdog_resolver=lambda _: watchdogs(),
    )
    try:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        assert sessions[0].stream is not None
        sessions[0].emit(
            STTProviderEpochEnded(
                sessions[0].stream.provider_epoch_id, orderly=False, reason="gemini_receive_failed"
            )
        )
        await wait_until(lambda: ("close",) in sessions[0].calls)
        await engine.handle_stream_input(
            OwnedStreamInput(
                CaptureStreamInput(np.empty(0, dtype=np.float32), (), boundary_reason=boundary),
                ledger,
                ledger.settings,
                ledger.activation_generation,
            )
        )
        await engine.handle_stream_input(stream_input(ledger, 6, 10, speech_observed=True))
        assert len(sessions) == 1
        assert sessions[0].audio[-1][1] == (span(1, 2, 6),)
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel", "mode", "positive_frames"),
    [
        ("self", "cold", 1),
        ("self", "warm", 1),
        ("self", "post_idle", 1),
        ("peer", "cold", 3),
        ("peer", "warm", 3),
        ("peer", "post_idle", 3),
        ("peer", "post_idle", 1),
        ("self", "context_error", 1),
        ("self", "context_timeout", 1),
        ("peer", "context_error", 3),
        ("peer", "context_timeout", 3),
        ("peer", "context_error", 1),
        ("peer", "context_timeout", 1),
    ],
)
async def test_capture_resume_preserves_real_context_before_onset_once(
    channel: str, mode: str, positive_frames: int
) -> None:
    from puripuly_heart.core.audio.format import AudioFrameF32, float32_to_pcm16le_bytes
    from puripuly_heart.core.runtime.audio_vad_loop import run_audio_vad_loop
    from puripuly_heart.core.vad.gating import VadGating, create_peer_vad_gating
    from tests.helpers.audio import FakeAudioSource
    from tests.helpers.vad import SequenceVadEngine

    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock(value=100)
    sessions: list[ControlledStreamSession] = []
    emitted: list[object] = []
    failures: list[Exception] = []
    context_failed = mode in {"context_error", "context_timeout"}
    budget = AudioRetentionBudget(capacity_bytes=65536, capacity_sample_equivalents=16384)

    async def sleep(delay):
        await (asyncio.sleep(0) if delay < 1 else clock.sleep(delay))

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        if len(sessions) == 1:
            if mode == "context_error":
                session.failure = OSError("context delivery ambiguous")
            elif mode == "context_timeout":
                session.send_gate.clear()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=0.01),
        monotonic_clock=clock.now,
        sleep=sleep,
    )
    start_sample = 10
    samples = (np.arange((16 + positive_frames) * 512, dtype=np.int32) % 24001 - 12000).astype(
        np.float32
    ) / 32767
    frames = [
        AudioFrameF32(
            samples=samples[index * 512 : (index + 1) * 512],
            sample_rate_hz=16000,
            capture=span(index, start_sample + index * 512, start_sample + (index + 1) * 512),
        )
        for index in range(16 + positive_frames)
    ]
    vad_engine = SequenceVadEngine([0.1] * 16 + [0.9] * positive_frames)
    vad = (
        create_peer_vad_gating(
            vad_engine, sample_rate_hz=16000, ring_buffer_ms=500, hangover_ms=500
        )
        if channel == "peer"
        else VadGating(vad_engine, sample_rate_hz=16000, ring_buffer_ms=500, hangover_ms=500)
    )
    submitted_before_local_start: list[bytes] = []
    local_starts: list[SpeechStart] = []

    class Sink:
        async def handle_stream_input(self, event: CaptureStreamInput) -> None:
            await engine.handle_stream_input(
                OwnedStreamInput(
                    event,
                    ledger,
                    ledger.settings,
                    ledger.activation_generation,
                    retention=AudioRetentionBinding(budget, object()),
                )
            )
            if event.speech_observed and not local_starts:
                submitted_before_local_start.append(
                    b"".join(pcm for pcm, _ranges in sessions[-1].audio) if sessions else b""
                )

        async def handle_owned_vad_event(self, event: OwnedVadEvent) -> None:
            if isinstance(event.event, SpeechStart):
                local_starts.append(event.event)
            await engine.handle_owned_vad_event(event)

    try:
        if mode != "cold":
            first = segment_events(ledger, start_sample=0, now=100)
            for event in first:
                await engine.handle_owned_vad_event(event)
            if mode not in {"cold", "warm"}:
                await clock.advance_to(161)
                await wait_until(lambda: ("close",) in sessions[0].calls)
        initial_pcm = b"".join(pcm for pcm, _ranges in sessions[0].audio) if sessions else b""
        await run_audio_vad_loop(
            source=FakeAudioSource(frames),
            vad=vad,
            sink=Sink(),
            target_sample_rate_hz=16000,
            segment_ledger=ledger,
            channel_label=channel,
            monotonic_clock=clock.now,
        )
        assert len(sessions) == (3 if context_failed else (2 if mode == "post_idle" else 1))
        resumed = sessions[-1]
        resumed_offset = 16 * 512 if context_failed else 192
        expected = (
            initial_pcm + float32_to_pcm16le_bytes(samples)
            if mode == "warm"
            else float32_to_pcm16le_bytes(samples[resumed_offset:])
        )
        assert b"".join(pcm for pcm, _ranges in resumed.audio) == expected
        assert resumed.mapping.sent_samples == len(expected) // 2
        expected_start = 0 if mode == "warm" else start_sample + resumed_offset
        assert resumed.mapping.covers((span(0, expected_start, start_sample + samples.size),))
        assert len(local_starts) == (0 if channel == "peer" and positive_frames == 1 else 1)
        if mode not in {"cold", "warm"}:
            assert len(resumed.requests) == (1 if local_starts else 0)
            assert submitted_before_local_start[0] == float32_to_pcm16le_bytes(
                samples[resumed_offset : 16 * 512 + 512]
            )
        assert failures == []
        assert budget.used_bytes == 0
        assert budget.used_sample_equivalents == 0
        if context_failed:
            assert sessions[1].audio == []
            assert ("close",) in sessions[1].calls
        if not local_starts:
            assert resumed.stream is not None
            resumed.emit(
                STTRecognitionUnit(
                    RecognitionUnitIdentity(resumed.stream, uuid4(), 1), "native only"
                )
            )
            await wait_until(
                lambda: any(isinstance(event, STTRecognitionUnitTerminal) for event in emitted)
            )
            assert [
                event.unit.text
                for event in emitted
                if isinstance(event, STTRecognitionUnitTerminal)
            ] == ["native only"]
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("finish", ["drain", "abort", "capacity"])
async def test_capture_dispatch_accounts_for_context_and_releases_it(
    channel: str, finish: str
) -> None:
    from types import SimpleNamespace

    from puripuly_heart.core.runtime import peer_channel, self_capture

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    runtime = SimpleNamespace(
        segment_ledger=ledger,
        source_capture=None,
        _current_stream_capture_epoch=None,
        is_current_generation=lambda generation: generation == 3,
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    delivered: list[OwnedStreamInput] = []

    class Sink:
        async def handle_stream_input(self, event: OwnedStreamInput) -> None:
            delivered.append(event)
            entered.set()
            await release.wait()

    budget = AudioRetentionBudget(
        capacity_bytes=128 if finish == "capacity" else 4096,
        capacity_sample_equivalents=1024,
    )
    if channel == "self":
        guard = self_capture._GenerationGuardedVadSink(
            sink=Sink(),
            owner=runtime,
            capture_generation=self_capture._CaptureGeneration(3),
            ledger=ledger,
            retention_budget=budget,
        )
    else:
        ready = asyncio.Event()
        ready.set()
        guard = peer_channel._GenerationGuardedVadSink(
            sink=Sink(),
            runtime=runtime,
            capture_generation=peer_channel._CaptureGeneration(3),
            provider_ingress_ready=ready,
        )
        guard.retention_budget = budget
    event = CaptureStreamInput(
        np.full(4, 0.4, dtype=np.float32),
        (span(20, 20, 24),),
        speech_observed=True,
        pre_roll=np.full(20, 0.1, dtype=np.float32),
        pre_roll_capture=(span(0, 0, 20),),
    )
    try:
        await guard.handle_stream_input(event)
        await entered.wait()
        assert budget.used_bytes == 96
        assert budget.used_sample_equivalents == 24
        await guard.handle_stream_input(event)
        assert budget.used_bytes == (96 if finish == "capacity" else 192)
        if finish == "abort":
            await guard.abort()
            assert len(delivered) == 1
        else:
            release.set()
            await guard.finish()
            if finish == "capacity":
                assert [item.event.boundary_reason for item in delivered] == [
                    None,
                    "source_discontinuity",
                ]
            else:
                assert len(delivered) == 2
        assert budget.used_bytes == 0
        assert budget.used_sample_equivalents == 0
    finally:
        release.set()
        await guard.abort()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("invalidation", ["none", "capture_epoch", "settings", "activation"])
async def test_successful_resume_context_does_not_admit_newly_stale_onset(
    channel: str, invalidation: str
) -> None:
    from types import SimpleNamespace

    from puripuly_heart.core.audio.format import float32_to_pcm16le_bytes
    from puripuly_heart.core.runtime import peer_channel, self_capture

    ledger = PeerAudioSegmentLedger(activation_generation=3, settings=settings("gemini_transcribe"))
    clock = ControlledMonotonicClock(value=100)
    sessions: list[ControlledStreamSession] = []
    emitted: list[STTProviderTurnEvent] = []

    async def factory(_settings, _epoch):
        session = ControlledStreamSession()
        if sessions:
            session.send_gate.clear()
        sessions.append(session)
        return session

    engine = ScopedRecognitionEngine(
        factory,
        channel=channel,
        watchdog_resolver=lambda _: watchdogs(write_timeout_s=1.0),
        monotonic_clock=clock.now,
        sleep=clock.sleep,
    )
    engine.bind_event_sink(emitted.append)
    runtime = SimpleNamespace(
        segment_ledger=ledger,
        source_capture=None,
        _current_stream_capture_epoch=None,
        is_current_generation=lambda generation: generation == 3,
    )

    class NativeCaptureBoundary:
        async def handle_stream_input(self, event: OwnedStreamInput) -> None:
            await engine.handle_stream_input(event)

    if channel == "self":
        guard = self_capture._GenerationGuardedVadSink(
            sink=NativeCaptureBoundary(),
            owner=runtime,
            capture_generation=self_capture._CaptureGeneration(3),
            ledger=ledger,
            retention_budget=AudioRetentionBudget(
                capacity_bytes=4096, capacity_sample_equivalents=1024
            ),
        )
    else:
        ready = asyncio.Event()
        ready.set()
        guard = peer_channel._GenerationGuardedVadSink(
            sink=engine,
            runtime=runtime,
            capture_generation=peer_channel._CaptureGeneration(3),
            provider_ingress_ready=ready,
        )
    context = np.full(10, 0.1, dtype=np.float32)
    onset = np.full(4, 0.4, dtype=np.float32)
    try:
        for event in segment_events(ledger, start_sample=0, now=100):
            await engine.handle_owned_vad_event(event)
        await clock.advance_to(161)
        await wait_until(lambda: ("close",) in sessions[0].calls)
        await guard.handle_stream_input(
            CaptureStreamInput(
                onset,
                (span(20, 20, 24),),
                speech_observed=True,
                pre_roll=context,
                pre_roll_capture=(span(10, 10, 20),),
            )
        )
        await wait_until(lambda: len(sessions) == 2)
        resumed = sessions[1]
        await asyncio.wait_for(resumed.write_entered.wait(), timeout=1.0)
        if invalidation == "capture_epoch":
            await guard.handle_stream_input(
                CaptureStreamInput(
                    np.empty(0, dtype=np.float32), (), boundary_reason="source_discontinuity"
                )
            )
            await guard.handle_stream_input(
                CaptureStreamInput(
                    np.full(4, 0.5, dtype=np.float32),
                    (replace(span(24, 24, 28), capture_epoch=2),),
                )
            )
        elif invalidation == "settings":
            ledger.rebind(
                activation_generation=3,
                settings=settings("gemini_transcribe", signature="successor"),
            )
        elif invalidation == "activation":
            ledger.rebind(activation_generation=4, settings=ledger.settings)
        resumed.send_gate.set()
        await asyncio.wait_for(guard.finish(), timeout=1.0)
        expected = [(float32_to_pcm16le_bytes(context), (span(10, 10, 20),))]
        if invalidation == "none":
            expected.append((float32_to_pcm16le_bytes(onset), (span(20, 20, 24),)))
        assert resumed.audio == expected
        assert guard.retention_budget.used_bytes == 0
        assert guard.retention_budget.used_sample_equivalents == 0
    finally:
        for session in sessions:
            session.send_gate.set()
        await guard.abort()
        await engine.close()
    assert [
        (event.identity, event.outcome)
        for event in emitted
        if isinstance(event, STTProviderInputTerminal)
    ] == [(sessions[0].requests[0].identity, "submitted")]


async def test_bounded_backend_close_keeps_pending_cleanup_for_explicit_settlement():
    entered = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()

    async def close_backend():
        entered.set()
        await release.wait()
        closed.set()

    async def factory(_settings, _epoch):
        pytest.fail("backend close must not open a recognition session")

    engine = ScopedRecognitionEngine(
        factory, backend_close=close_backend, event_drain_timeout_s=0.001
    )
    waiting = None
    try:
        await asyncio.wait_for(engine.close_backend(), timeout=1)
        assert entered.is_set() and not closed.is_set()
        assert engine.cleanup_debt > 0
        waiting = asyncio.create_task(engine.close_backend_and_wait())
        await asyncio.sleep(0)
        assert not waiting.done() and not closed.is_set()
        release.set()
        await asyncio.wait_for(waiting, timeout=1)
        assert closed.is_set() and engine.cleanup_debt == 0
        await engine.close_backend_and_wait()
    finally:
        release.set()
        if waiting is not None:
            await waiting
        await engine.close_backend_and_wait()


async def test_failed_backend_teardown_remains_owned_and_retryable_until_resource_release():
    fail = True
    resource_alive = True

    async def close_backend():
        nonlocal resource_alive
        if fail:
            raise RuntimeError("controlled cleanup failure")
        resource_alive = False

    async def factory(_settings, _epoch):
        pytest.fail("backend close must not open a recognition session")

    engine = ScopedRecognitionEngine(factory, backend_close=close_backend)
    try:
        with pytest.raises(RuntimeError):
            await engine.close_backend_and_wait()
        assert resource_alive and engine.cleanup_debt > 0
        fail = False
        await engine.close_backend_and_wait()
        assert not resource_alive and engine.cleanup_debt == 0
    finally:
        fail = False
        await engine.close_backend_and_wait()


async def test_readiness_exhaustion_keeps_each_attempt_without_changing_budget() -> None:
    from puripuly_heart.core.stt.backend import STTChannelAvailability
    from puripuly_heart.core.stt.diagnostics import recognition_failure_diagnostics

    attempts = []
    delays = []
    emitted = []
    failures = []

    async def factory(_settings, _epoch):
        error = ConnectionError("PRIVATE_READINESS_DETAIL")
        error.failure_diagnostics = recognition_failure_diagnostics(
            error,
            provider="soniox",
            channel="peer",
            operation="readiness",
            reason="provider_not_ready",
        )
        error.failure_diagnostics = replace(
            error.failure_diagnostics,
            fields={
                **error.failure_diagnostics.fields,
                "channel_availability": "recovering",
                "recovery_pending": True,
            },
        )
        attempts.append(error.failure_diagnostics)
        raise error

    async def sleep(delay):
        delays.append(delay)

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=emitted.append,
        terminal_failure_sink=failures.append,
        watchdog_resolver=lambda _: STTRecognitionWatchdogs(),
        sleep=sleep,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings())
    start, _, end = segment_events(ledger, start_sample=800, now=8.0)
    try:
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        assert len(attempts) == 3 and delays == [0.8, 1.6]
        aggregate = failures[0]
        retained = {aggregate.diagnostic_id, *(cause.diagnostic_id for cause in aggregate.causes)}
        assert {cause.diagnostic_id for cause in attempts} <= retained
        terminal = next(event for event in emitted if isinstance(event, STTProviderTurnTerminal))
        assert terminal.outcome == "failed"
        assert terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
        assert terminal.failure_diagnostics.fields["channel_availability"] == "unavailable"
        assert terminal.failure_diagnostics.fields["recovery_pending"] is False
        assert aggregate.fields["channel_availability"] == "unavailable"
        assert aggregate.fields["recovery_pending"] is False
        assert any(cause.fields.get("recovery_pending") is True for cause in aggregate.causes)
        assert "PRIVATE" not in repr(terminal.failure_diagnostics)
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "outcome", "reason", "survives"),
    [
        ("deepgram", "degraded", "deepgram_finalize_ack_missing", True),
        ("elevenlabs_scribe", "failed", "provider_final_timeout", True),
        ("soniox", "failed", "soniox_receive_failed", False),
    ],
)
async def test_cloud_final_timeouts_do_not_consume_channel_recovery_budget(
    provider_id: str, outcome: str, reason: str, survives: bool
) -> None:
    class FailingSession(ControlledScopedSession):
        async def seal_turn(self, identity, **kwargs) -> None:
            await super().seal_turn(identity, **kwargs)
            self.buffer.put(
                STTProviderTurnTerminal(
                    identity=identity,
                    outcome=outcome,
                    text="partial" if outcome == "degraded" else "",
                    text_authority="degraded" if outcome == "degraded" else "none",
                    failure_reason=reason,
                    epoch_disposition="retire",
                    failure_retryable=True,
                )
            )

    sessions: list[FailingSession] = []
    notified: list[object] = []
    emitted: list[object] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        sessions.append(FailingSession())
        return sessions[-1]

    async def no_sleep(_delay: float) -> None:
        return None

    async def failed(failure: object) -> None:
        notified.append(failure)

    engine = ScopedRecognitionEngine(
        session_factory=factory,
        event_sink=emitted.append,
        terminal_failure_sink=failed,
        sleep=no_sleep,
        watchdog_resolver=lambda _settings: watchdogs(final_timeout_s=1.0),
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings(provider_id))

    def terminals() -> list[STTProviderTurnTerminal]:
        return [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]

    try:
        for order in range(4):
            start, _chunk, end = segment_events(ledger, start_sample=order * 100, now=order)
            try:
                await engine.handle_owned_vad_event(start)
                await engine.handle_owned_vad_event(end)
            except Exception:
                assert not survives
                break
            await wait_until(lambda order=order: len(terminals()) == order + 1)
    finally:
        await engine.close()

    if survives:
        assert len(sessions) == 4
        assert [event.outcome for event in terminals()] == [outcome] * 4
        assert all(
            event.channel_availability is STTChannelAvailability.RECOVERING for event in terminals()
        )
        assert not notified
    else:
        assert terminals()[-1].channel_availability is STTChannelAvailability.UNAVAILABLE
        assert notified


@pytest.mark.asyncio
async def test_final_timeout_keeps_visible_provisional_text_and_admits_waiting_turn() -> None:
    class SilentFinalSession(ControlledScopedSession):
        async def begin_turn(self, request: STTProviderTurnRequest) -> None:
            await super().begin_turn(request)
            self.buffer.put(
                STTProviderTurnUpdate(
                    identity=request.identity,
                    sequence=1,
                    stability="provisional",
                    assembly="replace",
                    text=f"visible {len(self.requests)}",
                )
            )

    sessions: list[SilentFinalSession] = []
    emitted: list[object] = []

    async def factory(_settings: AudioSegmentSettingsSnapshot, _epoch: str):
        sessions.append(SilentFinalSession())
        return sessions[-1]

    async def no_sleep(_delay: float) -> None:
        return None

    engine = ScopedRecognitionEngine(
        channel="self",
        session_factory=factory,
        event_sink=emitted.append,
        sleep=no_sleep,
        watchdog_resolver=lambda _settings: watchdogs(final_timeout_s=0.05),
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("soniox"))
    a_start, _a_chunk, a_end = segment_events(ledger, start_sample=100, now=1.0)
    b_start, _b_chunk, b_end = segment_events(ledger, start_sample=200, now=2.0)

    def terminals() -> list[STTProviderTurnTerminal]:
        return [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]

    try:
        await engine.handle_owned_vad_event(a_start)
        await engine.handle_owned_vad_event(a_end)
        await engine.handle_owned_vad_event(b_start)
        await engine.handle_owned_vad_event(b_end)
        await wait_until(lambda: len(terminals()) == 2)
    finally:
        await engine.close()

    assert [
        (event.identity.segment, event.outcome, event.text, event.failure_reason)
        for event in terminals()
    ] == [
        (a_start.segment.identity, "degraded", "visible 1", "provider_final_timeout"),
        (b_start.segment.identity, "degraded", "visible 1", "provider_final_timeout"),
    ]
    assert all(
        event.channel_availability is STTChannelAvailability.RECOVERING for event in terminals()
    )
