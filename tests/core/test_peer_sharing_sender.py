from __future__ import annotations

import asyncio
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
from puripuly_heart.core.audio.format import AudioCaptureDiscontinuity, AudioCaptureSpan
from puripuly_heart.core.audio.ownership import CaptureStreamInput
from puripuly_heart.core.peer_sharing.contracts import SourceUnit
from puripuly_heart.core.peer_sharing.sender import SelfSourceSender
from puripuly_heart.core.stt.backend import (
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTSessionProjection,
)
from puripuly_heart.core.stt.rolling import RollingProviderDefinition, RollingSTTBackend
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine, STTRecognitionWatchdogs
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart, VadGating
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
async def _pipeline(
    provider, factory, *, sharing=True, low_latency=False, backend_close=None, config_overrides=None
):
    cfg = replace(config(), provider_id=provider)
    engine = ScopedRecognitionEngine(
        factory,
        channel="self",
        backend_close=backend_close,
        accepted_settings_scope=(cfg.provider_id, cfg.provider_signature, cfg.runtime_signature),
        watchdog_resolver=lambda _: STTRecognitionWatchdogs(connect_retry_base_s=0.001),
    )
    local = RecordingOscQueue()
    config_values = {
        "translation_enabled": False,
        "low_latency_mode": low_latency,
        "low_latency_finalize_wait_ms": 50,
    }
    if config_overrides:
        config_values.update(config_overrides)
    owners = compose_translation_test_harness(stt=engine, osc=local, **config_values)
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
            if isinstance(event, STTRecognitionUnit) and event.is_final:
                origins.append((event.text, event.identity))
            if isinstance(event, STTRecognitionUnit):
                yield event

    monkeypatch.setattr(_GeminiTranscribeLiveSession, "turn_events", retransmit)
    lives = []
    origins = []
    clock = asyncio.get_running_loop()
    real_clock = clock.time
    offset = 0.0
    monkeypatch.setattr(clock, "time", lambda: real_clock() + offset)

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
        await wait_until(lambda: len(local.messages) == 1)
        assert [msg.text for msg in local.messages] == ["one repeat repeat"]
        assert [unit.text for _, unit in sent] == [" one ", "repeat", "repeat"]
        assert len({unit.unit_id for _, unit in sent}) == 3
        assert all(
            scope == "a" and unit.estimated and unit.seal is None and unit.gap_s is None
            for scope, unit in sent
        )
        assert engine.is_at_turn_boundary
        cutoff_at = time.monotonic()
        new_scope = {"room": "b", "roster": "a/new-roster", "stop": "a"}[cutoff]
        sender.set_scope(None if cutoff == "stop" else new_scope)
        if cutoff == "stop":
            sender.set_scope(new_scope)
        assert not sender.ready
        uid = await _onset(sink, 16)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(
            lambda: len(lives) == 2 and any(i.get("audio_stream_end") for i in lives[1].sent)
        )
        lives[1].push(_gemini_message(final="fresh"))
        await wait_until(lambda: len(local.messages) == 2)
        # A slow old final arrives after the successor has already published; neither waits.
        offset += 6
        await asyncio.sleep(0)
        assert not lives[0].closed
        lives[0].push(_gemini_message(final="old pending"))
        await wait_until(lambda: len(local.messages) == 3)
        assert [msg.text for msg in local.messages] == [
            "one repeat repeat",
            "fresh",
            "old pending",
        ]
        assert [text for text, _ in origins if text] == [
            " one ",
            "repeat",
            "repeat",
            "fresh",
            "old pending",
        ]
        assert origins[-1][1].stream == origins[0][1].stream != origins[-2][1].stream
        assert [unit.text for _, unit in sent] == [" one ", "repeat", "repeat", "fresh"]
        assert (sent[-1][0], sent[-1][1].text) == (new_scope, "fresh")
        assert [value for value, _ in readiness] == [True, False, True]
        record_property(
            "cutoff_to_successor_ready_ms", round(1000 * (readiness[-1][1] - cutoff_at), 3)
        )
        if cutoff == "room":
            offset += 60
            await wait_until(lambda: lives[0].closed)
            assert not lives[1].closed and sender.ready
    assert all(live.closed for live in lives)


@pytest.mark.asyncio
async def test_enabling_does_not_promote_existing_session_or_pre_cutoff_preroll():
    from puripuly_heart.core.audio.format import float32_to_pcm16le_bytes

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
        lives[1].push(_gemini_message(final="fresh onset"))
        await wait_until(lambda: len(local.messages) == 2)
        assert sender.ready and [unit.text for _, unit in sent] == ["fresh onset"]
        assert b"".join(i["audio"]["data"] for i in lives[1].sent if "audio" in i) == (
            float32_to_pcm16le_bytes(fresh.chunk)
        )
        capture.bind_source_sender(None)
        lives[1].push(_gemini_message(final="after detach"))
        await wait_until(lambda: len(local.messages) == 3)
        assert [m.text for m in local.messages] == [
            "before sharing",
            "fresh onset",
            "after detach",
        ]
        assert [unit.text for _, unit in sent] == ["fresh onset"]


async def test_idle_command_pause_preserves_first_shared_final_but_real_loss_revokes():
    lives = []

    async def factory(_, epoch):
        session, live = await _gemini_session(epoch=epoch)
        lives.append(live)
        return session

    async with _pipeline("gemini_transcribe", factory) as setup:
        _, sink, _, sender, sent, readiness, _ = setup
        uid = await _onset(sink, 0)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: lives and any(i.get("audio_stream_end") for i in lives[0].sent))
        pause = CaptureStreamInput(np.empty(0, np.float32), (), boundary_reason="command_pause")
        await sink.handle_stream_input(pause)
        resumed = _audio(16000)
        gap = AudioCaptureDiscontinuity("unknown_loss", time.monotonic(), command_pause=True)
        resumed_span = replace(resumed.capture[0], discontinuity_before=gap)
        await sink.handle_stream_input(
            replace(resumed, capture=(resumed_span,), speech_observed=False)
        )
        uid = await _onset(sink, 16016)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: sum(bool(i.get("audio_stream_end")) for i in lives[0].sent) == 2)
        lives[0].push(_gemini_message(final="after command"))
        await wait_until(lambda: sent)
        assert [unit.text for _, unit in sent] == ["after command"]
        assert [ready for ready, _ in readiness] == [True]
        await sink.handle_stream_input(replace(pause, boundary_reason="source_discontinuity"))
        assert not sender.ready


@pytest.mark.asyncio
@pytest.mark.parametrize("sharing", ["on", "off", "cut_during_debounce", "unmapped_context"])
async def test_idle_recovery_keeps_first_stream_frame_and_vad_commit_on_one_writer(
    sharing, monkeypatch
):
    from puripuly_heart.core.audio.format import float32_to_pcm16le_bytes
    from puripuly_heart.core.vad.gating import SpeechChunk

    lives = []

    async def factory(_, epoch):
        session, live = await _gemini_session(epoch=epoch)
        lives.append(live)
        return session

    def frame(first):
        item = _audio(first, at=1000 + first / 16000)
        item.chunk.fill(first / 128)
        return item

    def pcm(live):
        return b"".join(item["audio"]["data"] for item in live.sent if "audio" in item)

    clock = asyncio.get_running_loop()
    real_time = clock.time
    offset = 0
    monkeypatch.setattr(clock, "time", lambda: real_time() + offset)
    async with _pipeline("gemini_transcribe", factory, sharing=False) as setup:
        engine, sink, local, sender, sent, _, capture = setup
        sender.clock = lambda: 1000 + 32 / 16000
        engine.monotonic_clock = clock.time
        uid = await _onset(sink, 0)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: lives and any(i.get("audio_stream_end") for i in lives[0].sent))
        offset += 61
        await wait_until(lambda: lives[0].closed)
        old = frame(16)
        if sharing != "off":
            sender.set_scope("room")
            capture.bind_source_sender(sender)
        clean_context, first, second = (frame(n) for n in (32, 48, 64))
        context = np.concatenate((old.chunk, clean_context.chunk))
        ranges = old.capture + clean_context.capture
        if sharing == "unmapped_context":
            ranges = ()
        await sink.handle_stream_input(replace(first, pre_roll=context, pre_roll_capture=ranges))
        first_pcm = float32_to_pcm16le_bytes(first.chunk)
        await wait_until(lambda: len(lives) == 2 and pcm(lives[1]).endswith(first_pcm))
        if sharing == "cut_during_debounce":
            sender.set_scope("new room")
        await sink.handle_stream_input(second)
        uid = uuid4()
        await sink.handle_vad_event(SpeechStart(uid, context, first.chunk, ranges, first.capture))
        await sink.handle_vad_event(SpeechChunk(uid, second.chunk, second.capture))
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: any(i.get("audio_stream_end") for i in lives[-1].sent))
        assert len(lives) == 2
        prefix = context if sharing == "off" else clean_context.chunk
        if sharing == "unmapped_context":
            prefix = context[:0]
        expected = np.concatenate((prefix, first.chunk, second.chunk))
        assert pcm(lives[1]) == float32_to_pcm16le_bytes(expected)
        lives[1].push(_gemini_message(final="entire onset"))
        await wait_until(lambda: len(local.messages) == 1)
        assert [msg.text for msg in local.messages] == ["entire onset"]
        assert [(key, unit.text) for key, unit in sent] == (
            [("room", "entire onset")] if sharing in ("on", "unmapped_context") else []
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["gemini_transcribe", "rolling_free"])
async def test_active_and_debounced_turn_finish_on_old_writer_then_handoff_once(provider):
    from puripuly_heart.core.audio.format import float32_to_pcm16le_bytes

    lives = []

    class GeminiBackend:
        async def open_session(self, *, projection):
            assert sum(not old.closed for old in lives) < 2
            # An evicted reader must actually close before the next socket is opened.
            session, live = await _gemini_session(epoch=projection.provider_epoch_id)
            lives.append(live)
            return session

    backend = (
        RollingSTTBackend(
            (
                RollingProviderDefinition(
                    STTProviderName.GEMINI_TRANSCRIBE, GeminiBackend, lambda: True
                ),
            ),
            channel="self",
        )
        if provider == "rolling_free"
        else GeminiBackend()
    )

    async def factory(_, epoch):
        return await backend.open_session(projection=STTSessionProjection("scoped", epoch))

    def audio(first, *, speech=True):
        frame = _audio(first)
        frame.chunk.fill((first + 1) / 128)
        return replace(frame, speech_observed=speech)

    def start(frame, pre):
        return SpeechStart(uuid4(), pre.chunk, frame.chunk, pre.capture, frame.capture)

    def pcm(live):
        return b"".join(item["audio"]["data"] for item in live.sent if "audio" in item)

    encoded = float32_to_pcm16le_bytes
    async with _pipeline(provider, factory, backend_close=getattr(backend, "close", None)) as setup:
        _, sink, local, sender, sent, _, _ = setup
        uid = await _onset(sink, 0)
        await sink.handle_vad_event(SpeechEnd(uid))
        await wait_until(lambda: lives and any(i.get("audio_stream_end") for i in lives[0].sent))
        # The first positive frame is already at Gemini, but local VAD is still debouncing.
        candidate = audio(16)
        await sink.handle_stream_input(candidate)
        await wait_until(lambda: pcm(lives[0]).endswith(encoded(candidate.chunk)))
        sender.set_scope("b")
        crossing = start(candidate, _audio(0))
        await sink.handle_vad_event(crossing)
        middle = audio(32)
        await sink.handle_stream_input(middle)
        sender.set_scope("c")
        await sink.handle_vad_event(SpeechEnd(crossing.utterance_id))
        await wait_until(lambda: sum(bool(i.get("audio_stream_end")) for i in lives[0].sent) == 2)
        assert len(lives) == 1 and not sender.ready

        idle = audio(48, speech=False)
        await sink.handle_stream_input(idle)
        await wait_until(lambda: pcm(lives[0]).endswith(encoded(idle.chunk)))
        assert len(lives) == 1
        old_bytes = pcm(lives[0])
        # Capture reports an overlapping span: half was already submitted as idle.
        fresh = audio(56)
        fresh.chunk[:8] = idle.chunk[-8:]
        await sink.handle_stream_input(
            replace(fresh, pre_roll=idle.chunk, pre_roll_capture=idle.capture)
        )
        event = start(fresh, idle)
        await sink.handle_vad_event(event)
        await sink.handle_vad_event(SpeechEnd(event.utterance_id))
        await wait_until(
            lambda: len(lives) == 2 and any(i.get("audio_stream_end") for i in lives[1].sent)
        )
        assert pcm(lives[0]) == old_bytes and pcm(lives[1]) == encoded(fresh.chunk[8:])
        lives[1].push(_gemini_message(final="fresh c"))
        await wait_until(lambda: len(local.messages) == 1)
        lives[0].push(_gemini_message(final="crossing"))
        await wait_until(lambda: len(local.messages) == 2)

        sender.set_scope(None)
        sender.set_scope("d")
        sender.set_scope("e")
        assert len(lives) == 2
        fresh = audio(80)
        await sink.handle_stream_input(fresh)
        await wait_until(lambda: len(lives) == 3 and pcm(lives[2]) == encoded(fresh.chunk))
        assert lives[0].closed and not lives[1].closed
        lives[0].push(_gemini_message(final="after eviction"))
        lives[2].push(_gemini_message(final="fresh e"))
        await wait_until(lambda: len(local.messages) == 3)
        lives[1].push(_gemini_message(final="pending c"))
        await wait_until(lambda: len(local.messages) == 4)
        assert [msg.text for msg in local.messages] == [
            "fresh c",
            "crossing",
            "fresh e",
            "pending c",
        ]
        assert [(scope, unit.text) for scope, unit in sent] == [("c", "fresh c"), ("e", "fresh e")]
        _retire(lives[1])
        await wait_until(lambda: lives[1].closed)
        assert not lives[2].closed
    assert all(live.closed for live in lives)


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
    "active,frames,hangover_ms,expected_chunks,reason",
    [
        (True, 126, 400, 6, "decay"),
        (True, 122, 400, 6, "decay"),
        (True, 10, 400, 13, "silence"),
        (True, 10, 768, 24, "silence"),
        (True, 126, 128, 4, "silence"),
        (False, 126, 768, 24, "silence"),
    ],
)
def test_sharing_preserves_self_hangover_except_for_long_pause_decay(
    active, frames, hangover_ms, expected_chunks, reason
):
    gate = VadGating(
        SequenceVadEngine(probs=[1] * frames + [0] * expected_chunks),
        sample_rate_hz=16000,
        hangover_ms=hangover_ms,
    )
    sender = SelfSourceSender(lambda *_: None, lambda _: None)
    sender.set_scope("a")
    sender.set_capture(1, "local_cohere_nano")
    sender.set_dispatch_active(active)
    gate.sharing_segments = sender.sharing_segments
    chunk = np.ones(gate.chunk_samples, np.float32)
    for _ in range(frames + expected_chunks - 1):
        assert not any(isinstance(ev, SpeechEnd) for ev in gate.process_chunk(chunk))
    last, end = gate.process_chunk(chunk)
    assert last.ends_segment and end.reason == reason
    assert end.trailing_silence_ms == expected_chunks * 32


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

    async with _pipeline("local_cohere_nano", factory, low_latency=True) as setup:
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


class _DelayedSegmentSession(BlockingScopedSession):
    def __init__(self):
        super().__init__()
        self.release_first_send.set()
        self.release_second_send.set()
        self.sealed = {}

    async def open(self, _settings, _epoch):
        return self

    async def seal_turn(self, identity, **kwargs):
        self.sealed[identity.segment.segment_id] = identity

    async def final(self, uid, text, *, retry=False):
        from puripuly_heart.core.stt.backend import STTProviderTurnTerminal

        await wait_until(lambda: uid in self.sealed)
        terminal = STTProviderTurnTerminal(
            self.sealed.pop(uid), "final", text, text_authority="authoritative"
        )
        self.events.put_nowait(terminal)
        if retry:
            self.events.put_nowait(terminal)


async def _mute_boundary(sink):
    await sink.handle_stream_input(
        CaptureStreamInput(np.empty(0, np.float32), (), boundary_reason="source_discontinuity")
    )


@pytest.mark.asyncio
async def test_mute_preserves_delayed_sealed_final_but_not_open_speech():
    session = _DelayedSegmentSession()
    async with _pipeline("local_cohere_nano", session.open) as setup:
        _, sink, local, _, sent, readiness, _ = setup
        sealed = await _onset(sink, 0)
        await sink.handle_vad_event(SpeechEnd(sealed, reason="decay"))
        await wait_until(lambda: sealed in session.sealed)
        await _mute_boundary(sink)
        await session.final(sealed, "before mute", retry=True)
        await wait_until(lambda: len(local.messages) == 1)
        assert [(key, u.unit_id, u.text, u.seal) for key, u in sent] == [
            ("a", str(sealed), "before mute", "decay")
        ]

        after = await _onset(sink, 16)
        await sink.handle_vad_event(SpeechEnd(after))
        await session.final(after, "after mute")
        await wait_until(lambda: len(local.messages) == 2)
        assert sent[-1][1].unit_id == str(after) and sent[-1][1].gap_s is None

        crossing = await _onset(sink, 32)
        await _mute_boundary(sink)
        await sink.handle_stream_input(_audio(48))
        await sink.handle_vad_event(SpeechEnd(crossing))
        await session.final(crossing, "spans mute")
        await wait_until(lambda: len(local.messages) == 3)
        assert [m.text for m in local.messages] == ["before mute", "after mute", "spans mute"]
        assert [u.text for _, u in sent] == ["before mute", "after mute"]
        assert [ready for ready, _ in readiness] == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("next_scope", ["new room", "new roster", None])
async def test_scope_change_revokes_sealed_final_held_across_mute(next_scope):
    session = _DelayedSegmentSession()
    async with _pipeline("local_cohere_nano", session.open) as setup:
        _, sink, local, sender, sent, _, _ = setup
        sealed = await _onset(sink, 0)
        await sink.handle_vad_event(SpeechEnd(sealed))
        await wait_until(lambda: sealed in session.sealed)
        await _mute_boundary(sink)
        sender.set_scope(next_scope)
        if next_scope is None:
            sender.set_scope("a")
        await session.final(sealed, "old conversation")
        await wait_until(lambda: len(local.messages) == 1)
        assert not sent

        fresh = await _onset(sink, 16)
        await sink.handle_vad_event(SpeechEnd(fresh))
        await session.final(fresh, "new conversation")
        await wait_until(lambda: len(local.messages) == 2)
        assert [m.text for m in local.messages] == ["old conversation", "new conversation"]
        assert [(key, u.text) for key, u in sent] == [(next_scope or "a", "new conversation")]


class _PreviewScopedSession(BlockingScopedSession):
    def __init__(self) -> None:
        super().__init__()
        self.release_first_send.set()
        self.release_second_send.set()
        self.previews: list[tuple[object, int, int]] = []
        self.final_text = "final text"

    def request_preview(self, identity, *, budget_ms: int, attempt: int = 1) -> None:
        self.previews.append((identity, attempt, budget_ms))

    def emit_preview(self, identity, attempt: int, text: str) -> None:
        self.events.put_nowait(
            STTProviderTurnUpdate(identity, attempt, "provisional", "replace", text)
        )

    async def seal_turn(self, identity, **kwargs: object) -> None:
        await self.events.put(
            STTProviderTurnTerminal(
                identity,
                "final",
                text=self.final_text,
                text_authority="authoritative",
            )
        )


def _local_audio(first: int, n: int, *, base: float, speech: bool = True):
    item = _audio(first, at=base + first / 16000, n=n)
    return item if speech else replace(item, speech_observed=False)


async def _feed_sink(
    sink,
    uid,
    first: int,
    n: int,
    speech: bool,
    *,
    base: float,
    start: bool = False,
) -> None:
    item = _local_audio(first, n, base=base, speech=speech)
    await sink.handle_stream_input(item)
    if start:
        await sink.handle_vad_event(
            SpeechStart(uid, np.empty(0, np.float32), item.chunk, (), item.capture)
        )
    else:
        await sink.handle_vad_event(
            SpeechChunk(uid, item.chunk, item.capture, speech_observed=speech)
        )


def _start_capture_piece(capture, uid, *, at: float = 101.0):
    speech = _audio(0, at=at, n=16000)
    capture.observe_input(speech)
    capture.observe_vad(SpeechStart(uid, np.empty(0, np.float32), speech.chunk, (), speech.capture))
    return speech


def _finish_capture_piece(capture, uid, *, at: float = 102.0) -> None:
    silence = replace(_audio(16000, at=at, n=512), speech_observed=False)
    capture.observe_input(silence)
    capture.observe_vad(SpeechEnd(uid, trailing_silence_ms=400))


def _preview_identity(uid, *, generation: int = 1, epoch: str = "epoch", order: int = 1):
    from puripuly_heart.core.audio.ownership import AudioSegmentIdentity
    from puripuly_heart.core.stt.backend import STTProviderTurnIdentity

    return STTProviderTurnIdentity(
        AudioSegmentIdentity(generation, order, uid, 1), epoch, f"turn-{order}"
    )


def test_local_preview_cancels_on_resume_and_rejects_stale_attempts():
    now = 100.0
    sent = []
    sender = SelfSourceSender(
        lambda scope, unit: sent.append((scope, unit)), lambda _: None, clock=lambda: now
    )
    sender.set_scope("room")
    sender.set_capture(1, "local_cohere_nano")
    capture = sender.capture
    assert capture is not None
    sender.set_dispatch_active(True)
    uid = uuid4()
    _start_capture_piece(capture, uid)
    capture.session_opened("epoch", "local_cohere_nano", None)
    identity = _preview_identity(uid)

    assert capture.can_share_preview(uid)
    assert not capture.publish_preview(identity, 1, "")
    assert not capture.publish_preview(identity, 1, "   ")
    assert not capture.publish_preview(_preview_identity(uid, generation=2), 1, "stale gen")
    assert not capture.publish_preview(_preview_identity(uid, epoch="old"), 1, "stale epoch")
    assert not sent
    assert capture.publish_preview(identity, 1, " early ")
    assert sent[-1] == (
        "room",
        SourceUnit(str(uid), " early ", None, None, 0.0, False, "preview", 1),
    )
    assert not capture.publish_preview(identity, 1, "duplicate")

    speech = _audio(16000, at=102.2, n=512)
    capture.observe_vad(SpeechChunk(uid, speech.chunk, speech.capture, speech_observed=True))
    assert sent[-1] == (
        "room",
        SourceUnit(str(uid), "", None, None, 0.0, False, "cancel", 1),
    )
    assert not capture.publish_preview(identity, 1, "late")
    assert capture.publish_preview(identity, 2, " more ")
    assert sent[-1][1] == SourceUnit(str(uid), " more ", None, None, 0.0, False, "preview", 2)
    assert not capture.publish_preview(identity, 1, "older")

    capture.session_retired("epoch")
    assert sent[-1] == (
        "room",
        SourceUnit(str(uid), "", None, None, 0.0, False, "cancel", 2),
    )
    assert not capture.publish_preview(identity, 2, "retired session")
    count = len(sent)
    sender.set_scope("other")
    assert len(sent) == count
    assert not capture.publish_preview(identity, 2, "across scope")


@pytest.mark.parametrize(
    "outcome,text,authority,stages",
    [
        ("final", "completed", "authoritative", ["preview", "final"]),
        ("final", "", "authoritative", ["preview", "cancel"]),
        ("final", "degraded", "degraded", ["preview", "cancel"]),
        ("empty", "", "authoritative", ["preview", "cancel"]),
        ("failed", "", "none", ["preview", "cancel"]),
        ("cancelled", "", "none", ["preview", "cancel"]),
    ],
)
def test_local_preview_final_confirms_and_invalid_outcomes_cancel(outcome, text, authority, stages):
    now = 100.0
    sent = []
    sender = SelfSourceSender(
        lambda scope, unit: sent.append((scope, unit)), lambda _: None, clock=lambda: now
    )
    sender.set_scope("room")
    sender.set_capture(1, "local_cohere_nano")
    capture = sender.capture
    assert capture is not None
    sender.set_dispatch_active(True)
    uid = uuid4()
    _start_capture_piece(capture, uid)
    identity = _preview_identity(uid)
    assert capture.publish_preview(identity, 1, "partial")
    _finish_capture_piece(capture, uid)
    now = 102.5
    capture.segment_terminal(
        STTProviderTurnTerminal(identity, outcome, text, text_authority=authority)
    )

    assert [unit.stage for _, unit in sent] == stages
    assert all(unit.unit_id == str(uid) and scope == "room" for scope, unit in sent)
    assert sent[0][1] == SourceUnit(str(uid), "partial", None, None, 0.0, False, "preview", 1)
    if outcome == "final" and authority == "authoritative" and text:
        final = sent[-1][1]
        assert (final.text, final.seal, final.gap_s, final.end_delay_s, final.estimated) == (
            text,
            "silence",
            None,
            0.5,
            False,
        )
        assert final.attempt == 0
    else:
        cancel = sent[-1][1]
        assert cancel == SourceUnit(str(uid), "", None, None, 0.0, False, "cancel", 1)


def test_local_preview_privacy_requires_local_active_target_and_open_piece():
    now = 100.0
    sent = []
    sender = SelfSourceSender(
        lambda scope, unit: sent.append((scope, unit)), lambda _: None, clock=lambda: now
    )
    sender.set_scope("room")
    sender.set_capture(1, "local_cohere_nano")
    capture = sender.capture
    assert capture is not None
    uid = uuid4()
    _start_capture_piece(capture, uid)
    identity = _preview_identity(uid)

    assert not capture.can_share_preview(uid)
    assert not capture.publish_preview(identity, 1, "not target")
    sender.set_dispatch_active(True)
    assert capture.can_share_preview(uid)
    assert capture.publish_preview(identity, 1, "targeted")
    assert len(sent) == 1
    _finish_capture_piece(capture, uid)
    assert not capture.can_share_preview(uid)
    assert not capture.publish_preview(identity, 2, "sealed")
    assert len(sent) == 1

    for provider in ("deepgram", "gemini_transcribe", "rolling_free"):
        other_sender = SelfSourceSender(lambda *_: None, lambda _: None, clock=lambda: now)
        other_sender.set_scope("room")
        other_sender.set_capture(1, provider)
        other_sender.set_dispatch_active(True)
        other = other_sender.capture
        assert other is not None
        other_uid = uuid4()
        _start_capture_piece(other, other_uid)
        assert not other.can_share_preview(other_uid)
        assert not other.publish_preview(_preview_identity(other_uid), 1, "cloud")


def test_local_preview_discontinuity_cancels_without_leaking_text():
    now = 100.0
    sent = []
    sender = SelfSourceSender(
        lambda scope, unit: sent.append((scope, unit)), lambda _: None, clock=lambda: now
    )
    sender.set_scope("room")
    sender.set_capture(1, "local_cohere_nano")
    capture = sender.capture
    assert capture is not None
    sender.set_dispatch_active(True)
    uid = uuid4()
    _start_capture_piece(capture, uid)
    identity = _preview_identity(uid)
    assert capture.publish_preview(identity, 1, "command-free")
    capture.observe_input(
        CaptureStreamInput(np.empty(0, np.float32), (), boundary_reason="source_discontinuity")
    )
    assert [(unit.stage, unit.text, unit.attempt) for _, unit in sent] == [
        ("preview", "command-free", 1),
        ("cancel", "", 1),
    ]
    assert not capture.publish_preview(identity, 1, "late")
    assert not capture.publish_preview(identity, 2, "late")


@pytest.mark.asyncio
async def test_self_pause_shares_local_preview_cancel_and_final_without_translation():
    session = _PreviewScopedSession()
    session.final_text = "early words more"

    async def factory(_, epoch):
        return session

    async with _pipeline("local_cohere_nano", factory, low_latency=True) as setup:
        _, sink, _, sender, sent, _, _ = setup
        sender.set_dispatch_active(True)
        base = time.monotonic()
        uid = uuid4()
        await _feed_sink(sink, uid, 0, 16000, True, base=base, start=True)
        await _feed_sink(sink, uid, 16000, 3072, False, base=base)
        await wait_until(lambda: len(session.previews) == 1)
        identity, attempt, _ = session.previews[0]
        assert attempt == 1
        session.emit_preview(identity, 1, " early words ")
        await wait_until(lambda: len(sent) == 1)
        first = sent[0][1]
        assert (first.unit_id, first.stage, first.attempt, first.text) == (
            str(uid),
            "preview",
            1,
            " early words ",
        )
        assert (first.gap_s, first.seal, first.end_delay_s, first.estimated) == (
            None,
            None,
            0.0,
            False,
        )

        await _feed_sink(sink, uid, 19072, 8000, True, base=base)
        await wait_until(lambda: len(sent) == 2)
        assert sent[1][1] == SourceUnit(str(uid), "", None, None, 0.0, False, "cancel", 1)

        await _feed_sink(sink, uid, 27072, 3072, False, base=base)
        await wait_until(lambda: len(session.previews) == 2)
        identity2, attempt2, _ = session.previews[1]
        assert attempt2 == 2
        session.emit_preview(identity2, 2, "more words")
        await wait_until(lambda: len(sent) == 3)
        assert sent[2][1] == SourceUnit(
            str(uid), "more words", None, None, 0.0, False, "preview", 2
        )
        session.emit_preview(identity, 1, "stale first")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(sent) == 3

        await sink.handle_vad_event(SpeechEnd(uid, trailing_silence_ms=400))
        await wait_until(lambda: len(sent) == 4)
        final = sent[3][1]
        assert (final.unit_id, final.stage, final.attempt, final.text) == (
            str(uid),
            "final",
            0,
            "early words more",
        )
        assert final.estimated is False and final.seal == "silence"
        session.emit_preview(identity2, 2, "late after final")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(sent) == 4


@pytest.mark.asyncio
async def test_self_pause_shares_local_preview_under_direct_voice_config():
    session = _PreviewScopedSession()

    async def factory(_, epoch):
        return session

    async with _pipeline(
        "local_cohere_nano",
        factory,
        low_latency=True,
        config_overrides={"self_direct_voice": True},
    ) as setup:
        _, sink, _, sender, sent, _, _ = setup
        sender.set_dispatch_active(True)
        base = time.monotonic()
        uid = uuid4()
        await _feed_sink(sink, uid, 0, 16000, True, base=base, start=True)
        await _feed_sink(sink, uid, 16000, 3072, False, base=base)
        await wait_until(lambda: len(session.previews) == 1)
        identity, attempt, _ = session.previews[0]
        session.emit_preview(identity, attempt, "direct voice source")
        await wait_until(lambda: len(sent) == 1)
        assert sent[0][1] == SourceUnit(
            str(uid), "direct voice source", None, None, 0.0, False, "preview", 1
        )


@pytest.mark.asyncio
async def test_self_pause_does_not_run_preview_asr_without_active_target():
    session = _PreviewScopedSession()

    async def factory(_, epoch):
        return session

    async with _pipeline("local_cohere_nano", factory, low_latency=True) as setup:
        _, sink, _, sender, sent, _, _ = setup
        base = time.monotonic()
        uid = uuid4()
        await _feed_sink(sink, uid, 0, 16000, True, base=base, start=True)
        await _feed_sink(sink, uid, 16000, 3072, False, base=base)
        await asyncio.sleep(0.05)
        assert not session.previews and not sent


def test_segment_timing_uses_gated_capture_not_final_or_seal_receipt():
    from puripuly_heart.core.audio.ownership import AudioSegmentIdentity
    from puripuly_heart.core.stt.backend import STTProviderTurnIdentity, STTProviderTurnTerminal

    now = 100.0
    sent = []
    sender = SelfSourceSender(lambda _, unit: sent.append(unit), lambda _: None, clock=lambda: now)
    sender.set_scope("room")
    sender.set_capture(1, "local_cohere_nano")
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
    run.sender.set_capture(1, "local_cohere_nano")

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
