from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.stt.backend import (
    STTChannelAvailability,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTSessionProjection,
)
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine
from puripuly_heart.providers.stt.qwen_audio import QwenAudioStreamingSTTBackend, _QwenAudioSession
from tests.core.test_self_translation_low_latency import FakeLLMProvider
from tests.core.test_stt_scoped_engine import (
    ControlledMonotonicClock,
    segment_events,
    settings,
    wait_until,
    watchdogs,
)
from tests.helpers.fakes import RecordingOscQueue
from tests.helpers.translation_owners import compose_translation_test_harness
from tests.providers.test_qwen_audio import ScriptedSocket, SocketFactory, control, native
from tests.providers.test_qwen_audio_delivery_recovery import SelfSourceObserver


async def make_engine(
    channel, *, sink=None, factory=None, clock=None, finish_timeout_s=0.5, send_timeout_s=0.2
):
    factory = factory or SocketFactory()
    sessions = []

    async def open_owned(_settings, epoch):
        backend = QwenAudioStreamingSTTBackend(
            api_key="offline",
            channel=channel,
            language_hints=("en",),
            websocket_factory=factory,
            task_start_timeout_s=0.2,
            task_finish_timeout_s=finish_timeout_s,
            send_timeout_s=send_timeout_s,
        )
        if clock is not None:
            backend.monotonic_clock = clock.now
        session = await backend.open_session(projection=STTSessionProjection("scoped", epoch))
        sessions.append(session)
        return session

    options = {"monotonic_clock": clock.now, "sleep": clock.sleep} if clock else {}
    engine = ScopedRecognitionEngine(
        channel=channel,
        session_factory=open_owned,
        event_sink=sink,
        watchdog_resolver=lambda _: watchdogs(final_timeout_s=0.8),
        **options,
    )
    return engine, factory, sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [False, True])
async def test_self_successor_stable_waits_for_predecessor_and_merge_preserves_native_order(
    prefix,
):
    harness = compose_translation_test_harness(
        stt=None,
        llm=None,
        osc=RecordingOscQueue(),
        clock=FakeClock(),
        low_latency_mode=True,
        low_latency_awaiting_vad_timeout_s=60,
        low_latency_finalize_wait_ms=500,
    )
    owner = harness.self_owner
    emitted = []

    source_observer = SelfSourceObserver(harness)

    async def sink(event):
        emitted.append(event)
        await owner.handle_stt_event(event)

    engine, factory, _sessions = await make_engine("self", sink=sink)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    a_start, _, a_end = segment_events(ledger, start_sample=0, now=0)
    b_start, _, b_end = segment_events(ledger, start_sample=100, now=1)
    try:
        await harness.start()
        await engine.handle_owned_vad_event(a_start)
        a = factory.sockets[0]
        if prefix:
            await a.push(native(a.task_ids[0], 1, " A prefix "))
            await wait_until(lambda: owner.merge_buffer is not None)
            assert owner.merge_buffer.parts == [" A prefix "]
        await engine.handle_owned_vad_event(a_end)
        await owner.handle_vad_event(a_end.event)
        await engine.handle_owned_vad_event(b_start)
        b = factory.sockets[1]
        await b.push(native(b.task_ids[0], 1, " B stable "))
        await b.push(native(b.task_ids[0], 2, " B tail "))
        await engine.handle_owned_vad_event(b_end)
        await owner.handle_vad_event(b_end.event)
        await b.push(control(b.task_ids[0], "task-finished"))
        await wait_until(lambda: any(turn.terminal_ready.done() for turn in engine._turns.values()))
        assert not any(
            event.identity.segment.segment_id == b_start.event.utterance_id for event in emitted
        )
        assert (owner.merge_buffer.parts if owner.merge_buffer is not None else []) == (
            [" A prefix "] if prefix else []
        )
        await a.push(native(a.task_ids[0], 2 if prefix else 1, " A drain "))
        await a.push(control(a.task_ids[0], "task-finished"))
        await wait_until(
            lambda: sum(isinstance(event, STTProviderTurnTerminal) for event in emitted) == 2
        )
        expected_a = " A prefix  A drain " if prefix else " A drain "
        assert owner.merge_buffer.parts == [expected_a, " B stable  B tail "]
        assert [event.text for event in emitted if isinstance(event, STTProviderTurnTerminal)] == [
            expected_a,
            " B stable  B tail ",
        ]
        await wait_until(lambda: len(source_observer.final_sources()) == 1, timeout=2)
        finals = source_observer.final_sources()
        assert len(finals) == 1
        final = finals[0]
        assert final.text == expected_a + " B stable  B tail "
        assert [
            final.text[origin.text_start : origin.text_end] for origin in final.recognition_origins
        ] == ([" A prefix "] if prefix else []) + [" A drain ", " B stable ", " B tail "]
    finally:
        await engine.close()
        await harness.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_first", [False, True])
async def test_peer_completed_segments_only_reach_real_owner_in_source_order_with_origins(
    fail_first,
):
    harness = compose_translation_test_harness(
        stt=None, llm=None, osc=RecordingOscQueue(), clock=FakeClock()
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    admitted = []

    async def sink(event):
        if isinstance(event, STTProviderTurnUpdate):
            await harness.peer_owner.handle_provider_update(event)
            return
        if not isinstance(event, STTProviderTurnTerminal):
            pytest.fail("Only source snapshots and terminal bundles may reach the Peer owner")
        receipt = ledger.terminalize(
            event.identity.segment.segment_id,
            outcome=event.outcome,
            now_monotonic_s=2,
            provider_epoch_id=event.identity.provider_epoch_id,
            provider_turn_id=event.identity.provider_turn_id,
            text_authority=event.text_authority,
            failure_reason=event.failure_reason,
        )
        result = await harness.peer_owner.handle_provider_turn_terminal(receipt, event)
        if result is not None:
            admitted.append(result.transcript)

    engine, factory, _ = await make_engine("peer", sink=sink)
    a_start, _, a_end = segment_events(ledger, start_sample=0, now=0)
    b_start, _, b_end = segment_events(ledger, start_sample=100, now=1)
    try:
        await harness.start()
        harness.output_runtime.activate_peer_generation(1)
        await engine.handle_owned_vad_event(a_start)
        a = factory.sockets[0]
        if not fail_first:
            await a.push(native(a.task_ids[0], 1, " equal "))
        await engine.handle_owned_vad_event(a_end)
        await engine.handle_owned_vad_event(b_start)
        b = factory.sockets[1]
        await b.push(native(b.task_ids[0], 1, " equal "))
        await b.push(native(b.task_ids[0], 2, " equal "))
        await engine.handle_owned_vad_event(b_end)
        await b.push(control(b.task_ids[0], "task-finished"))
        await wait_until(lambda: any(turn.terminal_ready.done() for turn in engine._turns.values()))
        assert admitted == []
        if fail_first:
            await a.push(control(a.task_ids[0], "task-failed", error_code="500"))
        else:
            await a.push(native(a.task_ids[0], 2, " tail "))
            await a.push(control(a.task_ids[0], "task-finished"))
        await wait_until(lambda: len(admitted) == (1 if fail_first else 2))
        assert [transcript.text for transcript in admitted] == (
            [" equal  equal "] if fail_first else [" equal  tail ", " equal  equal "]
        )
        assert [transcript.source_order for transcript in admitted] == (
            [2] if fail_first else [1, 2]
        )
        assert all(len(transcript.recognition_origins) == 2 for transcript in admitted)
        assert harness.osc.messages == [] and harness.osc.immediate_messages == []
    finally:
        await engine.close()
        await harness.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("ordered", [False, True], ids=["session-queue", "ordered-successor"])
async def test_wss_blank_preserves_growing_preview_after_confirmed_prefix(ordered, monkeypatch):
    provider_updates = []
    turn_events = _QwenAudioSession.turn_events

    async def observe_delivery(session):
        async for event in turn_events(session):
            yield event
            if isinstance(event, STTProviderTurnUpdate):
                provider_updates.append(event)

    monkeypatch.setattr(_QwenAudioSession, "turn_events", observe_delivery)
    clock = FakeClock(asyncio.get_running_loop().time())
    translator = FakeLLMProvider(delay_s=0)
    harness = compose_translation_test_harness(
        stt=None,
        llm=translator,
        osc=RecordingOscQueue(),
        clock=clock,
        source_language="en",
        target_language="ko",
        peer_source_language="en",
        peer_target_language="ko",
        peer_translation_enabled=True,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    updates, terminals = [], []

    async def consume(event):
        if isinstance(event, STTProviderTurnUpdate):
            updates.append(event)
            await harness.peer_owner.handle_provider_update(event)
        elif isinstance(event, STTProviderTurnTerminal):
            receipt = ledger.terminalize(
                event.identity.segment.segment_id,
                outcome=event.outcome,
                now_monotonic_s=clock.now(),
                provider_epoch_id=event.identity.provider_epoch_id,
                provider_turn_id=event.identity.provider_turn_id,
                text_authority=event.text_authority,
            )
            await harness.peer_owner.handle_provider_turn_terminal(receipt, event)
            terminals.append(event)

    engine, factory, _ = await make_engine("peer")
    engine.bind_event_sink(consume)
    try:
        await harness.start()
        harness.output_runtime.activate_peer_generation(1)
        if ordered:
            a_start, _, a_end = segment_events(ledger, start_sample=0, now=clock.now())
            await engine.handle_owned_vad_event(a_start)
            await engine.handle_owned_vad_event(a_end)
            a = factory.sockets[0]
        start, _, end = segment_events(ledger, start_sample=100, now=clock.now() + 1)
        await engine.handle_owned_vad_event(start)
        socket = factory.sockets[-1]
        task_id = socket.task_ids[-1]
        confirmed = "Known!"
        growing = "a longer hypothesis that is not confirmed"
        latest = f"{confirmed} {growing}"
        for packet in (
            native(task_id, text=confirmed, begin_time=0, end_time=0.25),
            native(task_id, 2, "older guess", sentence_end=False),
            native(task_id, 2, growing, sentence_end=False),
            native(task_id, 2, "", sentence_end=False),
            native(task_id, 2, " \t", sentence_end=False),
        ):
            await socket.push(packet)

        await wait_until(lambda: len(provider_updates) >= 3)
        assert [event.text for event in provider_updates] == [confirmed, latest, ""]
        first_at = provider_updates[0].observed_at
        assert first_at is not None
        assert all(event.first_nonempty_at == first_at for event in provider_updates)
        if ordered:
            assert socket is not a
            assert not updates and not terminals
            await a.push(control(a.task_ids[0], "task-finished"))

        await wait_until(lambda: any(event.text == latest for event in updates))
        if not ordered:
            await wait_until(lambda: any(event.text == "" for event in updates))
            assert not updates[-1].recognition_origins
        clock.advance(first_at + 4.99 - clock.now())
        await harness.peer_owner.cloud_captions.check_previews()
        assert translator.calls == []
        clock.advance(0.02)
        await harness.peer_owner.cloud_captions.check_previews()
        await harness.peer_owner.cloud_captions.wait_for_idle()
        assert [call["text"] for call in translator.calls] == [latest]
        assert harness.peer_runtime.translation_history == []

        await engine.handle_owned_vad_event(end)
        await socket.push(control(task_id, "task-finished"))
        await wait_until(lambda: any(event.outcome == "final" for event in terminals))
        await harness.peer_owner.cloud_captions.wait_for_idle()
        assert [event.text for event in terminals] == (["", confirmed] if ordered else [confirmed])
        assert [call["text"] for call in translator.calls] == [latest, confirmed]
        assert [entry.text for entry in harness.peer_runtime.translation_history] == [confirmed]
    finally:
        await engine.close()
        await harness.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_two_logical_turn_limit_holds_completed_successor_until_predecessor_resolves(channel):
    emitted = []
    engine, factory, _ = await make_engine(channel, sink=emitted.append)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    segments = [
        segment_events(ledger, start_sample=index * 100, now=float(index)) for index in range(3)
    ]
    third_start = None
    try:
        for start, _, end in segments[:2]:
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(end)
        third_start = asyncio.create_task(engine.handle_owned_vad_event(segments[2][0]))
        await asyncio.sleep(0.01)
        a, b = factory.sockets
        await b.push(native(b.task_ids[0], text="B"))
        await b.push(control(b.task_ids[0], "task-finished"))
        await asyncio.sleep(0.01)
        assert not third_start.done() and len(engine._turns) == 2
        assert (
            len(factory.sockets) == 2
            and sum(len(socket.task_ids) for socket in factory.sockets) == 2
        )
        await a.push(control(a.task_ids[0], "task-finished"))
        await third_start
        await engine.handle_owned_vad_event(segments[2][2])
        assert len(factory.sockets) == 2 and len(a.task_ids) == 2
        await a.push(control(a.task_ids[-1], "task-finished"))
        await wait_until(
            lambda: sum(isinstance(event, STTProviderTurnTerminal) for event in emitted) == 3
        )
    finally:
        if third_start is not None and not third_start.done():
            third_start.cancel()
            await asyncio.gather(third_start, return_exceptions=True)
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_failed_predecessor_releases_completed_successor_before_physical_close_and_reclaims(
    channel,
):
    class CloseBlockedSocket(ScriptedSocket):
        def __init__(self):
            super().__init__()
            self.close_entered = asyncio.Event()
            self.release = asyncio.Event()

        async def close(self):
            self.close_entered.set()
            await self.release.wait()
            await super().close()

    old = [CloseBlockedSocket(), CloseBlockedSocket()]
    factory = SocketFactory(old)
    emitted = []
    engine, _, sessions = await make_engine(
        channel,
        sink=emitted.append,
        factory=factory,
        finish_timeout_s=60,
        send_timeout_s=60,
    )
    engine.watchdog_resolver = lambda _: watchdogs(final_timeout_s=60)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    segments = [
        segment_events(ledger, start_sample=index * 100, now=float(index)) for index in range(2)
    ]

    def terminals():
        return [event for event in emitted if isinstance(event, STTProviderTurnTerminal)]

    def open_sockets():
        return sum(not socket.closed for socket in factory.sockets)

    try:
        for start, _, end in segments[:2]:
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(end)
        a, b = old
        await b.push(native(b.task_ids[0], text="completed B"))
        await b.push(control(b.task_ids[0], "task-finished"))
        await wait_until(
            lambda: any(
                turn.identity.segment == segments[1][0].segment.identity
                and turn.terminal_ready.done()
                for turn in engine._turns.values()
            )
        )
        assert terminals() == []
        await a.push(control(a.task_ids[0], "task-failed", error_code="500"))
        await asyncio.wait_for(a.close_entered.wait(), timeout=1)
        await wait_until(lambda: len(terminals()) == 2)
        assert [(event.identity.segment, event.outcome, event.text) for event in terminals()] == [
            (segments[0][0].segment.identity, "failed", ""),
            (segments[1][0].segment.identity, "final", "completed B"),
        ]
        assert terminals()[0].failure_reason == "provider_task_failed"
        assert terminals()[0].channel_availability is STTChannelAvailability.UNAVAILABLE
        assert terminals()[1].channel_availability is STTChannelAvailability.CONTINUE
        assert engine._terminal_failure_notified
        assert not any(socket.release.is_set() for socket in old)
        assert open_sockets() == 2
        await asyncio.wait_for(b.close_entered.wait(), timeout=1)
        await wait_until(lambda: not engine._cleanup_tasks)
        assert engine.cleanup_debt == 1 and open_sockets() == 2
        audio_before_retry = [
            [value for value in socket.sent if isinstance(value, bytes)] for socket in old
        ]

        await engine.abort_for_toggle_off()
        ledger.rebind(activation_generation=2, settings=ledger.settings)
        assert not engine._terminal_failure_notified
        blocked, _, blocked_end = segment_events(ledger, start_sample=200, now=2)
        await engine.handle_owned_vad_event(blocked)
        await engine.handle_owned_vad_event(blocked_end)
        assert len(sessions) == 1 and len(factory.sockets) == 2
        assert open_sockets() == 2 and engine.cleanup_debt == 1
        assert [(event.outcome, event.text) for event in terminals()] == [
            ("failed", ""),
            ("final", "completed B"),
            ("failed", ""),
        ]
        assert terminals()[-1].failure_reason == "provider_not_ready"
        assert terminals()[-1].identity.segment == blocked.segment.identity
        assert terminals()[-1].channel_availability is STTChannelAvailability.UNAVAILABLE
        assert engine._terminal_failure_notified
        assert [
            [value for value in socket.sent if isinstance(value, bytes)] for socket in old
        ] == audio_before_retry
        for socket in old:
            await sessions[0].inject_event(native(socket.task_ids[0], 2, "obsolete"))
            await sessions[0].inject_event(control(socket.task_ids[0], "task-finished"))
            socket.release.set()

        assert await engine._reclaim_quarantined_session(0.5)
        assert all(socket.closed for socket in old) and engine.cleanup_debt == 0
        stopped, _, stopped_end = segment_events(ledger, start_sample=300, now=3)
        await engine.handle_owned_vad_event(stopped)
        await engine.handle_owned_vad_event(stopped_end)
        assert len(sessions) == 1 and len(factory.sockets) == 2
        assert open_sockets() == 0
        assert len(terminals()) == 4
        assert terminals()[-1].identity.segment == stopped.segment.identity
        assert terminals()[-1].outcome == "failed"
        assert terminals()[-1].channel_availability is STTChannelAvailability.UNAVAILABLE

        await engine.abort_for_toggle_off()
        ledger.rebind(activation_generation=3, settings=ledger.settings)
        fresh_start, _, fresh_end = segment_events(ledger, start_sample=400, now=4)
        await engine.handle_owned_vad_event(fresh_start)
        await engine.handle_owned_vad_event(fresh_end)
        assert len(sessions) == 2 and len(factory.sockets) == 3
        assert all(socket.closed for socket in old) and open_sockets() == 1
        fresh = factory.sockets[-1]
        await fresh.push(native(fresh.task_ids[0], text="fresh"))
        await fresh.push(control(fresh.task_ids[0], "task-finished"))
        await wait_until(lambda: len(terminals()) == 5)
        assert [(event.identity.segment, event.outcome, event.text) for event in terminals()][
            -1
        ] == (fresh_start.segment.identity, "final", "fresh")
        assert terminals()[-1].channel_availability is STTChannelAvailability.CONTINUE
        assert not any(
            "obsolete" in event.text
            for event in emitted
            if isinstance(event, (STTProviderTurnTerminal, STTProviderTurnUpdate))
        )
        assert engine.cleanup_debt == 0
        await engine.close()
        assert open_sockets() == 0
    finally:
        for socket in old:
            socket.release.set()
        try:
            await engine.abort()
            await engine.close()
        finally:
            await asyncio.gather(*(socket.close() for socket in factory.sockets))


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("reason", ["toggle_off", "configuration_replaced", "source_discontinuity"])
async def test_abort_invalidates_both_slots_then_new_scope_recovers_without_old_audio(
    channel, reason
):
    emitted = []
    engine, factory, _ = await make_engine(channel, sink=emitted.append)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    try:
        for index in range(2):
            start, _, end = segment_events(ledger, start_sample=index * 100, now=index)
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(end)
        old = list(factory.sockets)
        if channel == "self":
            await old[1].push(native(old[1].task_ids[0], text="queued revoked update"))
            await wait_until(
                lambda: any(turn.pending_update is not None for turn in engine._turns.values())
            )
        await engine.abort(reason=reason)
        await wait_until(lambda: all(socket.closed for socket in old))
        for socket in old:
            await socket.push(native(socket.task_ids[0], text="obsolete"))
            await socket.push(control(socket.task_ids[0], "task-finished"))
        fresh_ledger = PeerAudioSegmentLedger(
            activation_generation=2, settings=settings("qwen_audio", signature="new")
        )
        start, _, end = segment_events(fresh_ledger, start_sample=1000, now=3)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        fresh = factory.sockets[-1]
        await fresh.push(native(fresh.task_ids[0], text="fresh"))
        await fresh.push(control(fresh.task_ids[0], "task-finished"))
        await wait_until(
            lambda: any(
                isinstance(event, STTProviderTurnTerminal) and event.text == "fresh"
                for event in emitted
            )
        )
        assert not any(
            "obsolete" in event.text
            for event in emitted
            if isinstance(event, (STTProviderTurnTerminal, STTProviderTurnUpdate))
        )
        assert all(
            event.text == ""
            for event in emitted
            if isinstance(event, STTProviderTurnTerminal) and event.outcome == "cancelled"
        )
        assert not any(
            "queued revoked update" in event.text
            for event in emitted
            if isinstance(event, STTProviderTurnUpdate)
        )
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_close_drains_delayed_tail_before_retiring_authority(channel):
    events = []
    engine, factory, _ = await make_engine(channel, sink=events.append)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    for index in range(2):
        start, _, end = segment_events(ledger, start_sample=index * 100, now=index)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
    closing = asyncio.create_task(engine.close())
    await asyncio.sleep(0)
    for socket in reversed(factory.sockets):
        await socket.push(native(socket.task_ids[0], text=" tail "))
        await socket.push(control(socket.task_ids[0], "task-finished"))
    await closing
    assert [event.text for event in events if isinstance(event, STTProviderTurnTerminal)] == [
        " tail ",
        " tail ",
    ]
    assert all(socket.closed for socket in factory.sockets)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
async def test_source_idle_retires_without_empty_tasks_or_filler_audio(channel):
    clock = ControlledMonotonicClock()
    events = []
    engine, factory, _ = await make_engine(channel, sink=events.append, clock=clock)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    start, _, end = segment_events(ledger, start_sample=0, now=0)
    try:
        await engine.observe_source_activity(speech_observed=True, observed_at_monotonic_s=0)
        await engine.handle_owned_vad_event(start)
        await engine.handle_owned_vad_event(end)
        socket = factory.sockets[0]
        await socket.push(native(socket.task_ids[0], text="last"))
        await socket.push(control(socket.task_ids[0], "task-finished"))
        await wait_until(lambda: len(engine._turns) == 0)
        await engine.observe_source_activity(speech_observed=False, observed_at_monotonic_s=0)
        pcm = [value for value in socket.sent if isinstance(value, bytes)]
        await clock.advance_to(59.9)
        assert not socket.closed
        await clock.advance_to(60.0)
        await wait_until(lambda: socket.closed)
        assert [value for value in socket.sent if isinstance(value, bytes)] == pcm
        assert len(socket.task_ids) == 1
    finally:
        await engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["self", "peer"])
@pytest.mark.parametrize("confirm_abort", [True, False])
async def test_idle_close_cancellation_requires_confirmed_release_before_fresh_recognition(
    channel, confirm_abort
):
    class RetiringSocket(ScriptedSocket):
        def __init__(self):
            super().__init__()
            self.abort_requested = asyncio.Event()
            self.release = asyncio.Event()
            self.transport = SimpleNamespace(abort=self.abort_requested.set)

        async def close(self):
            if not self.closed:
                await self.release.wait()
                await super().close()

        async def wait_closed(self):
            if confirm_abort:
                await self.abort_requested.wait()
            else:
                await self.release.wait()
            await super().close()

    sockets = [RetiringSocket(), RetiringSocket()]
    factory = SocketFactory(sockets)
    clock = ControlledMonotonicClock()
    events = []
    engine, _, _ = await make_engine(channel, sink=events.append, factory=factory, clock=clock)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    try:
        await engine.observe_source_activity(speech_observed=True, observed_at_monotonic_s=0)
        for index in range(2):
            start, _, end = segment_events(ledger, start_sample=index * 100, now=0)
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(end)
        for index, socket in enumerate(sockets):
            await socket.push(native(socket.task_ids[0], text=f"Before {index}."))
            await socket.push(control(socket.task_ids[0], "task-finished"))
        await wait_until(lambda: len(events) >= 2 and not engine._turns)
        await engine.observe_source_activity(speech_observed=False, observed_at_monotonic_s=0)
        await clock.advance_to(60)
        await wait_until(lambda: all(socket.abort_requested.is_set() for socket in sockets))
        await wait_until(lambda: not engine._cleanup_tasks, timeout=2)
        if confirm_abort:
            assert all(socket.closed for socket in sockets)
        else:
            assert not any(socket.closed for socket in sockets)
            assert engine.cleanup_debt == 1
            blocked, _, blocked_end = segment_events(ledger, start_sample=200, now=60)
            await engine.handle_owned_vad_event(blocked)
            await engine.handle_owned_vad_event(blocked_end)
            assert len(factory.sockets) == 2
            assert any(
                isinstance(event, STTProviderTurnTerminal) and event.outcome == "failed"
                for event in events
            )
            blocked_terminal = [
                event for event in events if isinstance(event, STTProviderTurnTerminal)
            ][-1]
            assert blocked_terminal.identity.segment == blocked.segment.identity
            assert blocked_terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
            await engine.abort_for_toggle_off()
            ledger.rebind(activation_generation=2, settings=ledger.settings)
            renewed, _, renewed_end = segment_events(ledger, start_sample=300, now=60)
            await engine.handle_owned_vad_event(renewed)
            await engine.handle_owned_vad_event(renewed_end)
            assert len(factory.sockets) == 2 and not any(socket.closed for socket in sockets)
            assert engine.cleanup_debt == 1
            renewed_terminal = [
                event for event in events if isinstance(event, STTProviderTurnTerminal)
            ][-1]
            assert renewed_terminal.identity.segment == renewed.segment.identity
            assert renewed_terminal.outcome == "failed"
            assert renewed_terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
            for socket in sockets:
                socket.release.set()
            assert await engine._reclaim_quarantined_session(0.5)
            assert all(socket.closed for socket in sockets) and engine.cleanup_debt == 0
            stopped, _, stopped_end = segment_events(ledger, start_sample=400, now=60)
            await engine.handle_owned_vad_event(stopped)
            await engine.handle_owned_vad_event(stopped_end)
            assert len(factory.sockets) == 2
            stopped_terminal = [
                event for event in events if isinstance(event, STTProviderTurnTerminal)
            ][-1]
            assert stopped_terminal.identity.segment == stopped.segment.identity
            assert stopped_terminal.outcome == "failed"
            assert stopped_terminal.channel_availability is STTChannelAvailability.UNAVAILABLE
            await engine.abort_for_toggle_off()
            ledger.rebind(activation_generation=3, settings=ledger.settings)
        fresh_start, _, fresh_end = segment_events(ledger, start_sample=500, now=60)
        await engine.handle_owned_vad_event(fresh_start)
        await engine.handle_owned_vad_event(fresh_end)
        fresh = factory.sockets[-1]
        assert len(factory.sockets) == 3 and all(socket.closed for socket in sockets)
        await fresh.push(native(fresh.task_ids[0], text="Fresh source."))
        await fresh.push(control(fresh.task_ids[0], "task-finished"))
        await wait_until(
            lambda: any(
                isinstance(event, STTProviderTurnTerminal) and event.text == "Fresh source."
                for event in events
            )
        )
        fresh_terminal = [event for event in events if isinstance(event, STTProviderTurnTerminal)][
            -1
        ]
        assert fresh_terminal.identity.segment == fresh_start.segment.identity
        assert fresh_terminal.channel_availability is STTChannelAvailability.CONTINUE
        assert [
            event.text
            for event in events
            if isinstance(event, STTProviderTurnTerminal) and event.outcome == "final"
        ] == ["Before 0.", "Before 1.", "Fresh source."]
        assert engine.cleanup_debt == 0
    finally:
        for socket in sockets:
            socket.release.set()
        await engine.close()


@pytest.mark.asyncio
async def test_self_ordered_pending_stable_survives_engine_timeout_as_degraded_once():
    events = []
    engine, factory, _ = await make_engine("self", sink=events.append)
    engine.watchdog_resolver = lambda _: watchdogs(final_timeout_s=0.03)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=settings("qwen_audio"))
    try:
        for index in range(2):
            start, _, end = segment_events(ledger, start_sample=index * 100, now=index)
            await engine.handle_owned_vad_event(start)
            await engine.handle_owned_vad_event(end)
        successor = factory.sockets[1]
        await successor.push(native(successor.task_ids[0], text=" retained stable "))
        await wait_until(
            lambda: any(turn.pending_update is not None for turn in engine._turns.values())
        )
        assert events == []
        await wait_until(
            lambda: sum(isinstance(event, STTProviderTurnTerminal) for event in events) == 2
        )
        terminals = [event for event in events if isinstance(event, STTProviderTurnTerminal)]
        assert [(event.outcome, event.text) for event in terminals] == [
            ("failed", ""),
            ("degraded", " retained stable "),
        ]
        from puripuly_heart.core.stt.backend import STTContributionConsumptionLedger

        ledger_consumption = STTContributionConsumptionLedger()
        assert "".join(ledger_consumption.consume(event) for event in events) == " retained stable "
        for socket in factory.sockets:
            await socket.push(control(socket.task_ids[0], "task-finished"))
    finally:
        await engine.close()
