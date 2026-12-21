from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import numpy as np
import pytest

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.audio.format import AudioCaptureSpan, AudioFrameF32
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.peer_sharing.contracts import ReceivedOriginal, SourceUnit
from puripuly_heart.core.peer_sharing.receiver import PeerOriginalReceiver
from puripuly_heart.core.runtime.audio_vad_loop import run_audio_vad_loop
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechStart, VadGating
from puripuly_heart.domain.events import STTFinalEvent
from tests.core.runtime.test_peer_capture_session import make_config, make_owner
from tests.core.test_peer_caption_lifecycle import idle, setup, transcript, turn_loop


def original(sender, identity, text, *, session="room", generation=1, gap=None, seal=None):
    return ReceivedOriginal(
        session, sender, "run", generation, SourceUnit(identity, text, gap, seal, 0.5, seal is None)
    )


@asynccontextmanager
async def route(*, overlay_sink=None, caption_limits=None, **capture_options):
    harness, backend, events, clock = setup(overlay_sink=overlay_sink)
    if caption_limits:
        harness.peer_owner.cloud_captions = replace(
            harness.peer_owner.cloud_captions, **caption_limits
        )
    harness.replace_configuration(integrated_context_enabled=True)
    capture, *_ = make_owner(clock=clock, **capture_options)
    capture.bind_publication_generation_observer(
        activated=harness.output_runtime.activate_peer_generation,
        retired=harness.output_runtime.retire_peer_generation,
    )
    receiver = PeerOriginalReceiver(capture, harness.peer_owner)
    try:
        await harness.start()
        receiver.set_scope("room", 1, True)
        assert not receiver.direct
        await capture.apply_intent(make_config(), enabled=True)
        assert receiver.direct
        yield receiver, capture, harness, backend, events, clock
    finally:
        await receiver.close()
        await capture.close()
        await harness.stop()


def provisional(message, attempt=1, *, cancel=False):
    return replace(
        message,
        unit=SourceUnit(
            message.unit.unit_id,
            "" if cancel else message.unit.text,
            None,
            None,
            0.0,
            False,
            "cancel" if cancel else "preview",
            attempt,
        ),
    )


@pytest.mark.parametrize(
    "case", ["ready", "pending", "punctuation", "changed", "failure", "config"]
)
async def test_direct_preview_promotes_only_compatible_translation(case):
    async with route() as (receiver, _, harness, backend, events, _):
        initial = original("a", "1", "The blue car", seal="silence")
        preview = provisional(initial)
        backend.block = case == "pending"
        if case == "failure":
            backend.failures.add(initial.unit.text)
        assert receiver.admit(preview)
        assert not receiver.admit(preview)
        await turn_loop()
        assert [r.text for r in backend.calls] == ["The blue car"]
        assert backend.calls[0].context == "Current speaker: peer 1"
        assert not harness.peer_runtime.translation_history and not harness.osc.messages
        if case not in {"pending", "failure"}:
            assert [e.type for e in events] == ["translation_stream_update"]
            assert events[0].source_text == "The blue car"
        final_text = {"punctuation": "The blue car.", "changed": "The red car"}.get(
            case, initial.unit.text
        )
        if case == "config":
            harness.replace_configuration(peer_target_language="ja")
        backend.failures.clear()
        final = replace(initial, unit=replace(initial.unit, text=final_text))
        assert receiver.admit(final)
        assert not receiver.admit(final)
        assert not receiver.admit(preview)
        await turn_loop()
        if backend.block:
            assert len(backend.calls) == 1 and not backend.completions[0].cancelled()
            backend.completions[0].set_result(None)
        await asyncio.wait_for(receiver.drain_direct(), 1)
        await idle(harness)
        expected = ["The blue car"]
        if case in {"changed", "failure", "config"}:
            expected.append(final_text)
        assert [r.text for r in backend.calls] == expected
        (event,) = [e for e in events if e.type == "translation_final"]
        assert event.utterance_id == backend.calls[0].utterance_id
        assert event.source_text == final_text and event.text == f"translated:{expected[-1]}"
        assert event.source_text_len == len(final_text)
        (entry,) = harness.peer_runtime.translation_history
        assert entry.text == final_text and entry.origin == "peer 1"
        assert entry.translation_for(event.target_language) == event.text
        assert not harness.osc.messages


@pytest.mark.parametrize("boundary", ["resume", "route", "room", "listen"])
async def test_direct_withdrawal_removes_visible_preview_without_retiring_final(boundary):
    presenter = OverlayPresenter(OverlayCalibration())
    try:
        async with route(overlay_sink=presenter) as (receiver, capture, harness, backend, _, _):
            initial = original("a", "1", "We can go", seal="silence")
            preview = provisional(initial)
            assert receiver.admit(preview)
            await idle(harness)
            assert [b.primary_text for b in presenter.snapshot().blocks] == ["translated:We can go"]
            if boundary == "resume":
                assert receiver.admit(provisional(initial, cancel=True))
                assert not receiver.admit(preview)
            elif boundary == "listen":
                await capture.apply_intent(make_config(), enabled=False)
                receiver.set_scope("room", 2, False)
            else:
                receiver.set_scope("other" if boundary == "room" else "room", 2, False)
            await turn_loop()
            assert not presenter.snapshot().blocks
            assert not harness.peer_runtime.translation_history
            if boundary == "resume":
                second = original("a", "1", "We can go tomorrow.", seal="silence")
                assert receiver.admit(provisional(second, 2))
                assert not receiver.admit(provisional(initial, cancel=True))
                await idle(harness)
                (early,) = presenter.snapshot().blocks
                assert receiver.admit(second)
                await receiver.drain_direct()
                await idle(harness)
                (confirmed,) = presenter.snapshot().blocks
                assert confirmed.id == early.id
                assert confirmed.primary_text == "translated:We can go tomorrow."
                assert len(backend.calls) == 2
                assert [e.text for e in harness.peer_runtime.translation_history] == [
                    second.unit.text
                ]
    finally:
        await presenter.close()


async def test_shared_preview_does_not_reserve_history_order_or_block_another_speaker():
    async with route() as (receiver, _, harness, backend, events, _):
        initial = original("a", "1", "Not confirmed", seal="silence")
        backend.block = True
        assert receiver.admit(provisional(initial))
        await turn_loop()
        backend.block = False
        assert receiver.admit(original("b", "1", "First final.", seal="silence"))
        await asyncio.wait_for(receiver.drain_direct(), 1)
        assert backend.calls[-1].context == "Current speaker: peer 2"
        assert [entry.text for entry in harness.peer_runtime.translation_history] == [
            "First final."
        ]
        assert receiver.admit(initial)
        await asyncio.wait_for(receiver.drain_direct(), 1)
        await idle(harness)
        assert backend.completions[0].cancelled()
        assert "First final." in backend.calls[-1].context
        assert [e.source_text for e in events if e.type == "translation_final"] == [
            "First final.",
            "Not confirmed",
        ]


async def test_speech_events_follow_the_newest_turn_when_utterances_join():
    async with route() as (receiver, _, harness, _, _, _):
        heard = []
        receiver.on_speech = lambda *event: heard.append(event)
        first = original("a", "1", "I want to", seal="silence")
        second = original("a", "2", "go there.", gap=0.1, seal="silence")
        assert receiver.admit(first)
        await receiver.drain_direct()
        await idle(harness)
        assert receiver.admit(second)
        await receiver.drain_direct()
        await idle(harness)
        turns = list(dict.fromkeys(turn for _, turn, *_ in heard))
        assert len(turns) == 2
        assert [(turns.index(turn), kind, text) for _, turn, kind, text, _ in heard] == [
            (0, "original", "I want to"),
            (0, "translation", "translated:I want to"),
            (1, "original", "go there."),
            (1, "translation", "translated:I want to go there."),
        ]


async def test_shared_preview_repair_uses_the_joined_source_not_a_fragment_translation():
    async with route() as (receiver, _, harness, backend, events, _):
        assert receiver.admit(original("a", "1", "First", seal="decay"))
        await receiver.drain_direct()
        second = original("a", "2", "part.", gap=0.2, seal="silence")
        assert receiver.admit(provisional(second))
        await turn_loop()
        assert receiver.admit(second)
        await receiver.drain_direct()
        await idle(harness)
        assert [r.text for r in backend.calls] == ["First", "part.", "First part."]
        assert [entry.text for entry in harness.peer_runtime.translation_history] == ["First part."]
        assert events[-1].text == "translated:First part."


async def test_verified_speakers_deduplicate_by_unit_and_keep_admitted_mt_across_loss():
    async with route() as (receiver, capture, harness, backend, events, _):
        backend.block = True
        a = original("private-account-a", "same-id", "same words")
        b = replace(a, sender="private-account-b")
        assert receiver.admit(a) and receiver.admit(b)
        assert not receiver.admit(a)
        mixed = transcript("blocked mix", 100, final=True)
        await harness.peer_owner.handle_stt_event(STTFinalEvent(mixed.utterance_id, mixed))
        receiver.set_scope("room", 2, False)
        assert not receiver.admit(replace(b, generation=2))
        await turn_loop()
        assert [r.text for r in backend.calls] == ["same words", "same words"]
        assert backend.calls[0].utterance_id != backend.calls[1].utterance_id
        assert backend.calls[0].system_prompt == backend.calls[1].system_prompt
        assert backend.calls[0].context == "Current speaker: peer 1"
        assert backend.calls[1].context == '- [peer 1] "same words"\nCurrent speaker: peer 2'
        for future in backend.completions:
            future.set_result(None)
        await receiver.drain_direct()
        await idle(harness)
        finals = [event for event in events if event.type == "translation_final"]
        assert {event.utterance_id for event in finals} == {r.utterance_id for r in backend.calls}
        assert {e.speaker_assignment.attribution.key.local_speaker_id for e in finals} == {
            "peer 1",
            "peer 2",
        }
        assert [e.origin for e in harness.peer_runtime.translation_history] == ["peer 1", "peer 2"]
        receiver.set_scope("room", 3, True)
        assert not receiver.admit(replace(a, generation=3))
        await capture.apply_intent(make_config(), enabled=False)
        assert not receiver.direct and not receiver.admit(replace(a, generation=3, run="new"))
        assert harness.osc.messages == []


async def test_room_cutoff_rejects_late_mixed_and_direct_then_admits_fresh():
    async with route() as (receiver, _, harness, backend, events, _clock):
        backend.block = True
        old = original("sender", "old", "must not publish")
        assert receiver.admit(old)
        await turn_loop()
        assert len(backend.completions) == 1
        receiver.set_scope("another room", 1, False)
        obsolete = transcript("must not translate", 2, final=True)
        await harness.peer_owner.handle_stt_event(STTFinalEvent(obsolete.utterance_id, obsolete))
        receiver.set_scope("another room", 2, True)
        backend.block = False
        assert not receiver.admit(old)
        assert receiver.admit(
            original("sender", "new", "fresh words", session="another room", generation=2)
        )
        await receiver.drain_direct()
        await idle(harness)
        assert [r.text for r in backend.calls] == ["must not publish", "fresh words"]
        assert [e.text for e in harness.peer_runtime.translation_history] == ["fresh words"]
        assert [e.source_text for e in events if e.type == "translation_final"] == ["fresh words"]
        assert "must not" not in backend.calls[-1].context


async def test_only_adjacent_same_sender_and_run_can_join_on_a_known_gap():
    async with route() as (receiver, _, harness, backend, _events, _clock):
        for message in (
            original("a", "1", "Finished.", seal="decay"),
            original("b", "2", "Another", seal="silence"),
            original("a", "3", "Next.", gap=0.2, seal="silence"),
            original("b", "4", "piece", gap=0.8, seal="silence"),
            original("b", "4b", "more", gap=0.8, seal="silence"),
            original("a", "a1", "Ended.", seal="decay"),
            original("a", "a2", "Next.", gap=0.2, seal="decay"),
            replace(original("a", "a3", "Fresh.", gap=0.2, seal="silence"), run="new"),
            original("b", "5", "fragment"),
            original("b", "6", "fragment"),
        ):
            assert receiver.admit(message)
        await receiver.drain_direct()
        await idle(harness)
        assert [r.text for r in backend.calls] == [
            "Finished.",
            "Another",
            "Next.",
            "piece",
            "piece more",
            "Ended.",
            "Ended. Next.",
            "Fresh.",
            "fragment",
            "fragment",
        ]
        ids = [r.utterance_id for r in backend.calls]
        assert ids[0] != ids[2] and ids[1] != ids[3]
        assert ids[3] == ids[4] and ids[5] == ids[6]
        assert ids[6] != ids[7] and ids[8] != ids[9]
        assert [entry.text for entry in harness.peer_runtime.translation_history] == [
            "Ended. Next.",
            "Fresh.",
            "fragment",
            "fragment",
        ]


async def test_saturated_receiver_falls_back_drains_once_and_renews_only_on_a_fresh_route():
    limits = {"max_requests": 1, "max_shared_waiting": 2}
    async with route(caption_limits=limits) as (receiver, _, harness, backend, events, _clock):
        backend.block = True
        units = [original("a", str(i), f"Direct {i}.") for i in range(5)]
        assert receiver.admit(units[0])
        assert receiver.admit(units[1])
        assert receiver.direct and receiver.has_capacity
        assert [u for u in units[2:] if receiver.admit(u)] == [units[2]]
        assert not receiver.has_capacity and not receiver.direct
        receiver.set_scope("room", 2, True)
        assert not receiver.direct
        await turn_loop()
        assert [r.text for r in backend.calls] == ["Direct 0."]
        assert [e.text for e in harness.peer_runtime.translation_history] == [
            u.unit.text for u in units[:3]
        ]
        mixed = transcript("Mixed during drain.", 4, final=True)
        mixed_work = asyncio.create_task(
            harness.peer_owner.handle_stt_event(STTFinalEvent(mixed.utterance_id, mixed))
        )
        await turn_loop()
        assert backend.calls[-1].text == mixed.text
        mixed_completion = backend.completions[1]
        backend.completions[0].set_result(None)
        await turn_loop()
        assert backend.calls[-1].text == "Direct 1."
        assert not receiver.has_capacity
        backend.completions[2].set_result(None)
        await turn_loop()
        assert backend.calls[-1].text == "Direct 2."
        assert receiver.has_capacity and not receiver.direct
        receiver.set_scope("room", 3, True)
        assert not receiver.admit(units[3])
        assert not receiver.admit(replace(units[0], generation=3))
        backend.block = False
        assert receiver.admit(replace(units[3], generation=3))
        backend.completions[3].set_result(None)
        await asyncio.wait_for(receiver.drain_direct(), 1)
        assert [e.source_text for e in events if e.type == "translation_final"] == [
            u.unit.text for u in units[:4]
        ]
        mixed_completion.set_result(None)
        await mixed_work
        await idle(harness)
        assert [r.text for r in backend.calls] == [
            "Direct 0.",
            mixed.text,
            "Direct 1.",
            "Direct 2.",
            "Direct 3.",
        ]


async def test_room_change_cancels_waiting_originals_before_they_reach_translation():
    limits = {"max_requests": 1, "max_shared_waiting": 1}
    async with route(caption_limits=limits) as (receiver, _, harness, backend, events, _):
        backend.block = True
        assert receiver.admit(original("a", "1", "in flight"))
        await turn_loop()
        assert receiver.admit(original("a", "2", "obsolete"))
        assert not receiver.has_capacity
        receiver.set_scope("new", 2, False)
        await receiver.drain_direct()
        backend.block = False
        receiver.set_scope("new", 3, True)
        assert receiver.admit(original("a", "3", "fresh", session="new", generation=3))
        await receiver.drain_direct()
        await idle(harness)
        assert [r.text for r in backend.calls] == ["in flight", "fresh"]
        assert [e.source_text for e in events if e.type == "translation_final"] == ["fresh"]


class WordSource:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.sample = 0

    async def frames(self):
        while True:
            frame, done = await self.queue.get()
            yield frame
            done.set()

    async def word(self, code):
        start = self.sample
        self.sample += 1600
        frame = AudioFrameF32(
            np.full(1600, code, dtype=np.float32),
            16000,
            capture=AudioCaptureSpan(
                1, start // 1600, 16000, start, self.sample, start / 16000, self.sample / 16000
            ),
        )
        done = asyncio.Event()
        self.queue.put_nowait((frame, done))
        await asyncio.wait_for(done.wait(), 1)

    async def close(self):
        pass


class WordVad:
    def speech_probability(self, samples, *, sample_rate_hz):
        return float(bool(samples.any()))

    def reset(self):
        pass


@pytest.mark.parametrize("saturated", [False, True], ids=["network-loss", "capacity"])
async def test_estimated_fallback_counts_boundary_words_at_actual_peer_recognition_handoff(
    saturated,
):
    source = WordSource()
    words = []

    class RecognizerIngress:
        async def handle_owned_vad_event(self, owned):
            if isinstance(owned.event, (SpeechStart, SpeechChunk)):
                words.append(int(owned.event.chunk[0]))

    async with route(
        caption_limits={"max_requests": 1, "max_shared_waiting": 1},
        source_factory=lambda *_: source,
        vad_factory=lambda _: VadGating(
            WordVad(), sample_rate_hz=16000, chunk_samples=1600, ring_buffer_ms=100, hangover_ms=100
        ),
        run_audio_loop=run_audio_vad_loop,
        sink=RecognizerIngress(),
    ) as (receiver, _, _, backend, _events, clock):
        if saturated:
            backend.block = True
            assert receiver.admit(original("a", "prior", "earlier"))
            assert receiver.direct
        for code in range(1, 7):
            await source.word(code)
        assert not words
        clock.advance(0.5)
        message = original("a", "last", "one two three")
        assert receiver.admit(replace(message, unit=replace(message.unit, end_delay_s=0.5)))
        if saturated:
            assert not receiver.has_capacity and not receiver.direct
            rejected = original("b", "overflow", "new words")
            # This later estimate would erase the buffered suffix if rejection
            # accidentally advanced the recovery cut before checking capacity.
            assert not receiver.admit(replace(rejected, unit=replace(rejected.unit, end_delay_s=0)))
        else:
            assert receiver.admit(provisional(original("a", "open", "not yet confirmed")))
            receiver.set_scope("room", 2, False)
        await turn_loop()
        assert words == [5, 6]
        await source.word(7)
        await turn_loop()
        assert words == [5, 6, 7]
        delivered = [1, 2, 3, *words]
        assert (len(set(range(1, 8)) - set(delivered)), len(delivered) - len(set(delivered))) == (
            1,
            0,
        )
        if saturated:
            backend.block = False
            backend.completions[0].set_result(None)
            await receiver.drain_direct()


async def test_seven_second_buffer_does_not_recognize_a_turn_already_in_progress_at_its_start():
    source = WordSource()
    words = []

    class RecognizerIngress:
        async def handle_owned_vad_event(self, owned):
            if isinstance(owned.event, (SpeechStart, SpeechChunk)):
                words.append(int(owned.event.chunk[0]))

    async with route(
        source_factory=lambda *_: source,
        vad_factory=lambda _: VadGating(
            WordVad(),
            sample_rate_hz=16000,
            chunk_samples=1600,
            ring_buffer_ms=100,
            hangover_ms=100,
            external_delivery_boundaries=True,
        ),
        run_audio_loop=run_audio_vad_loop,
        sink=RecognizerIngress(),
    ) as (receiver, _, _harness, _backend, _events, clock):
        assert receiver.admit(original("a", "old", "before loss"))
        for code in (99, 0, *([7] * 70), 0, 8):
            await source.word(code)
        assert not words
        clock.advance(7.4)
        receiver.set_scope("room", 2, False)
        await source.word(9)
        await turn_loop()
        assert words == [8, 9]


@pytest.mark.parametrize("change_room", [False, True], ids=["drain", "cutoff"])
async def test_admitted_mixed_mt_keeps_capture_scope_without_inventing_a_speaker(change_room):
    async with route() as (receiver, _, harness, backend, events, _clock):
        receiver.set_scope("room", 2, False)
        backend.block = True
        mixed = transcript("mixed audio", 1, final=True)
        await harness.peer_owner.handle_stt_event(STTFinalEvent(mixed.utterance_id, mixed))
        await turn_loop()
        assert [r.text for r in backend.calls] == ["mixed audio"]
        receiver.set_scope("other" if change_room else "room", 3, True)
        backend.completions[0].set_result(None)
        await turn_loop()
        await idle(harness)
        assert [entry.text for entry in harness.peer_runtime.translation_history] == (
            [] if change_room else ["mixed audio"]
        )
        displayed = [e for e in events if e.type == "translation_final"]
        if change_room:
            assert not displayed
        else:
            assert [e.source_text for e in displayed] == ["mixed audio"]
            assert all(e.speaker_assignment.attribution.key is None for e in displayed)


async def test_stop_drains_its_destination_write_without_waiting_for_later_mixed_work():
    class Sink:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.mixed_started = asyncio.Event()
            self.mixed_release = asyncio.Event()

        async def emit(self, event):
            text = getattr(event, "source_text", None)
            if text == "direct":
                self.started.set()
                await self.release.wait()
            elif text == "mixed":
                self.mixed_started.set()
                await self.mixed_release.wait()

    sink = Sink()
    async with route(overlay_sink=sink, caption_limits={"max_requests": 1}) as (
        receiver,
        _,
        harness,
        backend,
        _,
        _clock,
    ):
        try:
            assert receiver.admit(original("a", "u", "direct"))
            await asyncio.wait_for(sink.started.wait(), 1)
            assert receiver.admit(original("a", "v", "next"))
            await turn_loop()
            assert [r.text for r in backend.calls] == ["direct", "next"]
            assert receiver.direct
            receiver.set_scope("room", 2, False)
            draining = asyncio.create_task(receiver.drain_direct())
            mixed = transcript("mixed", 3, final=True)
            await harness.peer_owner.handle_stt_event(STTFinalEvent(mixed.utterance_id, mixed))
            await turn_loop()
            assert not draining.done()
            sink.release.set()
            await asyncio.wait_for(sink.mixed_started.wait(), 1)
            await asyncio.wait_for(draining, 1)
        finally:
            sink.release.set()
            sink.mixed_release.set()


async def test_close_retires_a_stalled_destination_without_waiting_for_display():
    started = asyncio.Event()
    cancelled = asyncio.Event()
    release = asyncio.Event()
    displayed = []

    class Sink:
        async def emit(self, event):
            if getattr(event, "source_text", None) == "stalled":
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
                displayed.append(event.source_text)

    async with route(overlay_sink=Sink()) as (receiver, _, _harness, _backend, _, _clock):
        try:
            assert receiver.admit(original("a", "u", "stalled"))
            await asyncio.wait_for(started.wait(), 1)
            receiver.set_scope("room", 2, False)
            await asyncio.wait_for(receiver.close(), 1)
            await asyncio.wait_for(cancelled.wait(), 1)
        finally:
            release.set()
        assert not displayed


async def test_opted_out_context_preserves_source_and_omits_room_sender_metadata():
    async with route() as (receiver, _, harness, backend, _events, _clock):
        harness.replace_configuration(integrated_context_enabled=False)
        assert receiver.admit(original("private-a", "u", "  first  "))
        await receiver.drain_direct()
        assert receiver.admit(original("private-b", "u", "second"))
        await receiver.drain_direct()
        assert [r.text for r in backend.calls] == ["  first  ", "second"]
        assert not backend.calls[0].context
        assert all(
            "Current speaker" not in r.context
            and "peer 1" not in r.context
            and "private-" not in r.context
            for r in backend.calls
        )
