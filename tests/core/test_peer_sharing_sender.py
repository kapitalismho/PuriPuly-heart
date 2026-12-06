from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest
from google.genai import types
from google.genai.errors import ClientError

from puripuly_heart.app.adapters.self_capture.self_capture_vad_sink import SelfCaptureVadSinkAdapter
from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.core.audio.format import AudioCaptureSpan
from puripuly_heart.core.audio.ownership import CaptureStreamInput
from puripuly_heart.core.peer_sharing.sender import SelfSourceSender
from puripuly_heart.core.stt.backend import STTSessionProjection
from puripuly_heart.core.stt.rolling import RollingProviderDefinition, RollingSTTBackend
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine, STTRecognitionWatchdogs
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart, VadGating
from tests.core.runtime.test_self_capture_session import (
    BlockingScopedSession,
    build_owner,
    config,
    wait_until,
)
from tests.core.test_stt_rolling_recovery import _CloudWires
from tests.helpers.fakes import RecordingOscQueue
from tests.helpers.scoped_provider_sessions import _gemini_message, _gemini_session
from tests.helpers.translation_owners import compose_translation_test_harness
from tests.helpers.vad import SequenceVadEngine


@asynccontextmanager
async def _pipeline(provider, factory, *, sharing=True, low_latency=False, backend_close=None):
    cfg = replace(config(), provider_id=provider)
    engine = ScopedRecognitionEngine(
        factory,
        channel="self",
        backend_close=backend_close,
        accepted_settings_scope=(cfg.provider_id, cfg.provider_signature, cfg.runtime_signature),
        watchdog_resolver=lambda _: STTRecognitionWatchdogs(connect_retry_base_s=0.001),
    )
    local = RecordingOscQueue()
    owners = compose_translation_test_harness(
        stt=engine,
        osc=local,
        translation_enabled=False,
        low_latency_mode=low_latency,
        low_latency_finalize_wait_ms=50,
    )
    capture, _, _, _, loop, _ = build_owner(
        sink=SelfCaptureVadSinkAdapter(lambda: owners.self_owner)
    )
    owners.translation_turns.output.bind_self_capture(capture)
    sent = []
    readiness = []
    sender = SelfSourceSender(
        lambda scope, unit: sent.append((scope, unit)),
        lambda ready: readiness.append((ready, time.monotonic())),
    )
    try:
        await owners.start()
        await capture.apply_intent(cfg, enabled=True)
        await loop.started.wait()
        sink = loop.calls[0]["sink"]
        engine.provider_activation = sink.ledger.settings.provider_activation
        if sharing:
            sender.set_scope("a")
            capture.bind_source_sender(sender)
        yield engine, sink, local, sender, sent, readiness, capture
    finally:
        await capture.close()
        await owners.stop()


def _audio(first, *, at=None, n=16):
    at = time.monotonic() if at is None else at
    span = AudioCaptureSpan(
        1,
        first,
        16000,
        first,
        first + n,
        at,
        at + n / 16000,
        normalized_sample_rate_hz=16000,
        normalized_start_sample=first,
        normalized_end_sample=first + n,
    )
    return CaptureStreamInput(np.full(n, 0.4, dtype=np.float32), (span,), speech_observed=True)


async def _onset(sink, first, *, pre=None, at=None):
    chunk = _audio(first, at=at)
    await sink.handle_stream_input(chunk)
    uid = uuid4()
    await sink.handle_vad_event(
        SpeechStart(
            uid,
            np.empty(0, np.float32) if pre is None else pre.chunk,
            chunk.chunk,
            () if pre is None else pre.capture,
            chunk.capture,
        )
    )
    return uid


def _retire(live):
    live.push(types.LiveServerMessage(go_away=types.LiveServerGoAway(time_left="0s")))


@pytest.mark.asyncio
@pytest.mark.parametrize("cutoff", ["room", "roster", "stop"])
async def test_native_gemini_units_survive_cutoff_only_on_ordinary_self(
    cutoff, record_property, monkeypatch
):
    from puripuly_heart.core.stt.backend import STTRecognitionUnit
    from puripuly_heart.providers.stt.gemini_transcribe import _GeminiTranscribeLiveSession

    receive = _GeminiTranscribeLiveSession.turn_events

    async def retransmit(session):
        async for event in receive(session):
            yield event
            if isinstance(event, STTRecognitionUnit):
                yield event

    monkeypatch.setattr(_GeminiTranscribeLiveSession, "turn_events", retransmit)
    lives = []

    async def factory(_settings, epoch):
        session, live = await _gemini_session(epoch=epoch)
        lives.append(live)
        return session

    async with _pipeline("gemini_transcribe", factory, low_latency=True) as setup:
        engine, sink, local, sender, sent, readiness, _ = setup
        assert not sender.ready
        uid = await _onset(sink, 0)
        await wait_until(lambda: lives and lives[0].sent)
        first = _gemini_message(final=" one ")
        first.server_content.input_transcription.finished = False
        lives[0].push(_gemini_message(interim="ignore"))
        lives[0].push(first)
        await wait_until(lambda: len(sent) == 1)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: any(item.get("audio_stream_end") for item in lives[0].sent))
        lives[0].push(_gemini_message(final=""))
        lives[0].push(_gemini_message(final="repeat"))
        lives[0].push(_gemini_message(final="repeat"))
        await wait_until(lambda: len(local.messages) == 3)
        assert [unit.text for _, unit in sent] == [" one ", "repeat", "repeat"]
        assert len({unit.unit_id for _, unit in sent}) == 3
        assert all(
            scope == "a" and unit.estimated and unit.seal is None and unit.gap_s is None
            for scope, unit in sent
        )
        assert [str(msg.utterance_id) for msg in local.messages] == [u.unit_id for _, u in sent]
        assert engine.is_at_turn_boundary
        cutoff_at = time.monotonic()
        new_scope = {"room": "b", "roster": "a/new-roster", "stop": "a"}[cutoff]
        sender.set_scope(None if cutoff == "stop" else new_scope)
        if cutoff == "stop":
            sender.set_scope(new_scope)
        assert not sender.ready
        lives[0].push(_gemini_message(final="old pending"))
        await wait_until(lambda: len(local.messages) == 4)
        assert len(lives) == 1 and not lives[0].closed
        assert [u.text for _, u in sent] == [" one ", "repeat", "repeat"]
        _retire(lives[0])
        await wait_until(lambda: lives[0].closed)
        await sink.handle_stream_input(replace(_audio(16), speech_observed=False))
        await wait_until(lambda: len(lives) == 2 and lives[1].sent)
        lives[1].push(_gemini_message(final="fresh"))
        await wait_until(lambda: len(local.messages) == 5)
        assert [msg.text for msg in local.messages] == [
            " one ",
            "repeat",
            "repeat",
            "old pending",
            "fresh",
        ]
        assert (sent[-1][0], sent[-1][1].text) == (new_scope, "fresh")
        assert [value for value, _ in readiness] == [True, False, True]
        record_property(
            "cutoff_to_successor_ready_ms", round(1000 * (readiness[-1][1] - cutoff_at), 3)
        )


@pytest.mark.asyncio
async def test_enabling_does_not_promote_existing_session_or_pre_cutoff_preroll():
    lives = []

    async def factory(_, epoch):
        session, live = await _gemini_session(epoch=epoch)
        lives.append(live)
        return session

    async with _pipeline("gemini_transcribe", factory, sharing=False) as setup:
        _, sink, local, sender, sent, _, capture = setup
        old_audio = _audio(32)
        uid = await _onset(sink, 16)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: lives and any(i.get("audio_stream_end") for i in lives[0].sent))
        capture.bind_source_sender(sender)
        sender.set_scope("a")
        lives[0].push(_gemini_message(final="before sharing"))
        await wait_until(lambda: len(local.messages) == 1)
        assert not sender.ready and not sent
        _retire(lives[0])
        await wait_until(lambda: lives[0].closed)
        fresh = _audio(48)
        uid = uuid4()
        await sink.handle_vad_event(
            SpeechStart(uid, old_audio.chunk, fresh.chunk, old_audio.capture, fresh.capture)
        )
        await sink.handle_stream_input(fresh)
        await wait_until(lambda: len(lives) == 2 and lives[1].sent)
        lives[1].push(_gemini_message(final="mixed prefix"))
        await wait_until(lambda: len(local.messages) == 2)
        assert not sender.ready and not sent
        capture.bind_source_sender(None)
        lives[1].push(_gemini_message(final="after detach"))
        await wait_until(lambda: len(local.messages) == 3)
        assert [m.text for m in local.messages] == [
            "before sharing",
            "mixed prefix",
            "after detach",
        ]
        assert not sent


@pytest.mark.asyncio
async def test_rolling_gemini_switches_to_segment_terminals_and_does_not_retag_old_text(
    monkeypatch,
):
    lives = []
    cloud = _CloudWires(monkeypatch)
    deepgram = STTProviderName.DEEPGRAM

    class GeminiBackend:
        async def open_session(self, *, projection):
            session, live = await _gemini_session(epoch=projection.provider_epoch_id)
            lives.append(live)
            return session

    rolling = RollingSTTBackend(
        (
            RollingProviderDefinition(
                STTProviderName.GEMINI_TRANSCRIBE, GeminiBackend, lambda: True
            ),
            cloud.definition(deepgram),
        ),
        channel="self",
    )

    async def factory(_, epoch):
        return await rolling.open_session(projection=STTSessionProjection("scoped", epoch))

    async with _pipeline("rolling_free", factory, backend_close=rolling.close) as setup:
        _, sink, local, sender, sent, readiness, _ = setup
        assert not sender.ready
        uid = await _onset(sink, 0)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: lives and any(i.get("audio_stream_end") for i in lives[0].sent))
        lives[0].push(_gemini_message(final="from Gemini"))
        await wait_until(lambda: len(local.messages) == 1)
        assert sent[0][1].estimated and sent[0][1].text == "from Gemini"
        lives[0].push(ClientError(403, {"error": {"status": "PERMISSION_DENIED"}}))
        lives[0].push(_gemini_message(final="from closed transport"))
        await wait_until(lambda: not sender.ready)
        uid = await _onset(sink, 32)
        await sink.handle_vad_event(SpeechEnd(uid, reason="decay"))
        await wait_until(lambda: cloud.wires[deepgram] and cloud.commits(deepgram))
        cloud.final(cloud.wire(deepgram), "from standby")
        await wait_until(lambda: len(local.messages) == 2)
        assert [m.text for m in local.messages] == ["from Gemini", "from standby"]
        assert [unit.text for _, unit in sent] == ["from Gemini", "from standby"]
        assert (sent[1][1].unit_id, sent[1][1].seal, sent[1][1].estimated) == (
            str(uid),
            "decay",
            False,
        )
        assert [value for value, _ in readiness] == [True, False, True]


@pytest.mark.parametrize(
    "active,frames,expected_chunks,reason",
    [
        (True, 126, 6, "decay"),
        (True, 122, 6, "decay"),
        (True, 10, 16, "silence"),
        (False, 126, 24, "silence"),
    ],
)
def test_only_active_sharing_shortens_self_hangover(active, frames, expected_chunks, reason):
    gate = VadGating(
        SequenceVadEngine(probs=[1] * frames + [0] * expected_chunks),
        sample_rate_hz=16000,
        hangover_ms=768,
    )
    sender = SelfSourceSender(lambda *_: None, lambda _: None)
    sender.set_scope("a")
    sender.set_capture(1, "local_granite")
    sender.set_dispatch_active(active)
    gate.sharing_segments = sender.sharing_segments
    chunk = np.ones(gate.chunk_samples, np.float32)
    for _ in range(frames + expected_chunks - 1):
        assert not any(isinstance(ev, SpeechEnd) for ev in gate.process_chunk(chunk))
    assert [ev.reason for ev in gate.process_chunk(chunk) if isinstance(ev, SpeechEnd)] == [reason]


@pytest.mark.asyncio
async def test_segment_authority_is_captured_at_onset_and_self_still_merges():
    from puripuly_heart.core.stt.backend import STTProviderTurnTerminal

    class Script(BlockingScopedSession):
        texts = iter(["first", "second", "crossing", "fresh"])

        async def seal_turn(self, identity, **kwargs):
            await self.events.put(
                STTProviderTurnTerminal(
                    identity, "final", next(self.texts), text_authority="authoritative"
                )
            )

    session = Script()
    session.release_first_send.set()
    session.release_second_send.set()

    async def factory(_, epoch):
        return session

    async with _pipeline("local_granite", factory, low_latency=True) as setup:
        _, sink, local, sender, sent, readiness, capture = setup
        assert sender.ready
        first = await _onset(sink, 0)
        await sink.handle_vad_event(SpeechEnd(first))
        await wait_until(lambda: len(sent) == 1)
        assert not local.messages
        second = await _onset(sink, 16)
        await sink.handle_vad_event(SpeechEnd(second, reason="decay"))
        await wait_until(lambda: len(sent) == 2)
        assert [unit.unit_id for _, unit in sent] == [str(first), str(second)]
        assert [unit.seal for _, unit in sent] == ["silence", "decay"]
        assert sent[0][1].gap_s is None and sent[1][1].gap_s is not None
        assert not any(unit.estimated for _, unit in sent)
        await wait_until(lambda: bool(local.messages))
        assert [m.text for m in local.messages] == ["first second"]
        crossing = await _onset(sink, 32)
        sender.set_scope("next room")
        await sink.handle_vad_event(SpeechEnd(crossing))
        await wait_until(lambda: len(local.messages) == 2)
        assert local.messages[-1].text == "crossing"
        assert len(sent) == 2
        fresh = await _onset(sink, 48)
        await sink.handle_vad_event(SpeechEnd(fresh))
        await wait_until(lambda: len(sent) == 3)
        assert sent[-1][0] == "next room" and sent[-1][1].unit_id == str(fresh)
        assert sent[-1][1].gap_s is None
        capture.note_recognition_failure("provider_failed")
        assert not sender.ready and readiness[-1][0] is False


def test_segment_timing_uses_gated_capture_not_final_or_seal_receipt():
    from puripuly_heart.core.audio.ownership import AudioSegmentIdentity
    from puripuly_heart.core.stt.backend import STTProviderTurnIdentity, STTProviderTurnTerminal

    now = 100.0
    sent = []
    sender = SelfSourceSender(lambda _, unit: sent.append(unit), lambda _: None, clock=lambda: now)
    sender.set_scope("room")
    sender.set_capture(1, "local_granite")
    capture = sender.capture
    assert capture is not None

    def piece(order, start, dispatch):
        nonlocal now
        uid = uuid4()
        speech = _audio(order * 320, at=start, n=160)
        capture.observe_input(speech)
        capture.observe_vad(SpeechStart(uid, speech.chunk[:0], speech.chunk, (), speech.capture))
        pause = _audio(order * 320 + 160, at=start + 0.5, n=160)
        capture.observe_input(replace(pause, speech_observed=False))
        capture.observe_vad(SpeechEnd(uid, trailing_silence_ms=500))
        identity = STTProviderTurnIdentity(
            AudioSegmentIdentity(1, order, uid, 1), "epoch", str(uid)
        )
        now = dispatch
        capture.segment_terminal(
            STTProviderTurnTerminal(identity, "final", "same", text_authority="authoritative")
        )

    piece(1, 101.0, 101.8)
    piece(2, 103.0, 104.0)
    assert sent[0].end_delay_s == pytest.approx(0.79)
    assert sent[1].end_delay_s == pytest.approx(0.99)
    assert sent[1].gap_s == pytest.approx(1.99)
    assert sent[0].unit_id != sent[1].unit_id


def test_healthy_segment_recognizer_readvertises_on_verified_roster_change():
    from types import SimpleNamespace

    from puripuly_heart.app.services.peer_sharing import _SharingRun
    from tests.core.test_peer_sharing_session import Network, observation, unit

    network = Network("abc")
    a, b, c = network.clients.values()
    routes = []
    run = _SharingRun(a, SimpleNamespace(set_scope=lambda *route: routes.append(route)))
    run.sender.set_capture(1, "local_granite")

    def change(roster):
        for name, client in network.clients.items():
            changed = client.observe_room(observation(name, roster))
            if client is a:
                run.apply(changed)
            network.apply(name, changed)
            if client is not a:
                network.apply(name, client.set_ready(True))

    for name, client in network.clients.items():
        network.apply(name, client.enable_auto())
    change("abc")
    network.connect("a", "b")
    network.connect("a", "c")
    network.connect("b", "c")
    network.step(4)
    network.say("a", unit("before"))
    assert {n for n, o in network.originals if o.unit.unit_id == "before"} == {"b", "c"}
    change("ab")
    assert not a.direct and not b.direct and not c.direct
    network.step(4)
    network.say("a", unit("after"))
    assert [n for n, o in network.originals if o.unit.unit_id == "after"] == ["b"]
