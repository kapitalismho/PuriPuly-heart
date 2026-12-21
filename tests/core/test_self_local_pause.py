from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import (
    replace_translation_runtime_enabled,
)
from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.core.peer_sharing.contracts import SourceUnit
from puripuly_heart.core.peer_sharing.sender import SelfSourceSender
from puripuly_heart.core.stt.backend import STTSessionProjection
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from puripuly_heart.domain.events import UIEventType
from tests.core.test_peer_caption_lifecycle import ControlledBackend, turn_loop
from tests.core.test_stt_scoped_engine import settings, span, wait_until
from tests.helpers.fakes import FakeSender
from tests.helpers.translation_owners import compose_translation_test_harness
from tests.providers.offline_backend import OfflineBackendStub


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "pending",
        "comma",
        "period_pending",
        "question",
        "decimal",
        "negation",
        "internal",
        "changed",
        "resumed",
        "short_resume",
        "third_pause",
        "stale",
        "skipped_first",
        "long_budget",
        "cancellable",
        "uncancellable",
        "over_budget",
        "empty",
        "failure",
        "disabled",
        "disable_after_request",
        "brief_resume",
        "continuous",
        "decay",
    ],
)
async def test_self_pause_translation_requires_confirmed_audio(case, tmp_path, monkeypatch):
    clock = FakeClock()
    sender = FakeSender()
    llm = ControlledBackend()
    llm.block = case in {"pending", "period_pending", "resumed", "short_resume", "third_pause"}
    if case == "failure":
        llm.failures.add("ten")
    provider = OfflineBackendStub(model_dir=tmp_path, stream_label="self")
    if case == "cancellable":
        monkeypatch.setattr(OfflineBackendStub, "supports_decode_cancellation", True)
    config = replace(
        settings(provider.provider_id),
        source_mode="manual",
        vad_hangover_ms=500 if case == "long_budget" else 400,
    )
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=config)
    uid = uuid4()
    sizes = []
    initial = {"decimal": ".5 kg", "internal": "ten again"}.get(case, "ten")
    final = {
        "changed": "twelve",
        "empty": "",
        "comma": "ten,",
        "period_pending": "ten。",
        "question": "ten?",
        "decimal": "5 kg",
        "internal": "ten, again",
        "negation": "not ten",
        "resumed": "ten again",
        "short_resume": "ten more",
        "skipped_first": "ten again",
        "third_pause": "ten again today",
        "stale": "ten more",
    }.get(case, "ten")
    first_decode = asyncio.Event()
    release_first = asyncio.Event()
    final_started = asyncio.Event()
    release = asyncio.Event()

    async def decode(samples):
        sizes.append(samples.size)
        if ledger.segment_snapshot(uid).state == "sealed":
            final_started.set()
            await release.wait()
            return final
        if len(sizes) == 1:
            first_decode.set()
            if case == "stale":
                await release_first.wait()
            if case == "skipped_first":
                return ""
            return initial
        return "ten again"

    async def session_factory(_settings, epoch):
        return await provider.open_session(projection=STTSessionProjection("scoped", epoch))

    monkeypatch.setattr(provider, "_recognizer", object())
    monkeypatch.setattr(provider, "_decode_owned", decode)
    engine = ScopedRecognitionEngine(
        session_factory=session_factory,
        channel="self",
        accepted_settings_scope=config.recognition_scope,
        monotonic_clock=clock.now,
        backend_close=provider.close,
    )
    harness = compose_translation_test_harness(
        stt=engine,
        llm=llm,
        osc=ChatboxPaginator(sender=sender, clock=clock),
        clock=clock,
        source_language="en",
        target_language="ja",
        translation_enabled=case != "disabled",
        low_latency_mode=True,
        low_latency_finalize_wait_ms=0,
    )
    owner = harness.self_owner
    position = 0
    sequence = 0

    async def deliver(event):
        await owner.handle_vad_event(ledger.observe_vad_event(event, now_monotonic_s=clock.now()))

    async def feed(samples, speech, *, ends_segment=False):
        nonlocal position, sequence
        ranges = (span(sequence, position, position + samples),)
        block = np.full(samples, 0.1 if speech else 0, dtype=np.float32)
        clock.advance(samples / 16000)
        if not sequence:
            await deliver(SpeechStart(uid, np.empty(0, np.float32), block, chunk_capture=ranges))
        else:
            await deliver(
                SpeechChunk(uid, block, ranges, speech_observed=speech, ends_segment=ends_segment)
            )
        sequence += 1
        position += samples

    try:
        await harness.start()
        speech_samples = 16000
        if case in {"long_budget", "over_budget"}:
            speech_samples = 48000
        elif case in {"cancellable", "uncancellable"}:
            speech_samples = 38400
        await feed(speech_samples, True)
        if case == "continuous":
            for _ in range(8):
                await feed(16000, True)
        await feed(2560, False)
        await turn_loop()
        assert not sizes and not llm.calls
        if case == "brief_resume":
            await feed(512, True)
            await feed(2560, False)
            await turn_loop()
            assert not sizes and not llm.calls
        await feed(512, False, ends_segment=case == "decay")
        pause_size = position
        skipped = case in {"disabled", "continuous", "over_budget", "uncancellable", "decay"}
        previews = [] if skipped else [pause_size]
        if case in {"stale", "skipped_first"}:
            await asyncio.wait_for(first_decode.wait(), 1)
            await turn_loop()
            assert not llm.calls
        elif previews:
            await wait_until(lambda: bool(llm.calls), timeout=1)
            await turn_loop()
            assert not sender.sent and not harness.self_runtime.translation_history
            assert all(
                harness.ui_events.get_nowait().type is not UIEventType.SELF_TURN_UPDATED
                for _ in range(harness.ui_events.qsize())
            )
            llm.failures.clear()
        if case == "disable_after_request":
            replace_translation_runtime_enabled(harness.configuration, False)
        if case in {"resumed", "short_resume", "third_pause", "stale", "skipped_first"}:
            llm.block = False
            await feed(7999 if case == "short_resume" else 8000, True)
            if llm.completions:
                await wait_until(lambda: llm.completions[0].cancelled(), timeout=1)
            for _ in range(6):
                await feed(512, False)
            if case == "stale":
                release_first.set()
                await turn_loop()
                assert not llm.calls
            elif case != "short_resume":
                previews.append(position)
                await wait_until(lambda: llm.calls and llm.calls[-1].text == "ten again", timeout=1)
                assert not sender.sent and not harness.self_runtime.translation_history
            if case == "third_pause":
                await feed(8000, True)
                await feed(3072, False)
                await turn_loop()
        if case == "decay":
            await turn_loop()
            assert not sizes and not llm.calls
            await deliver(SpeechEnd(uid, trailing_silence_ms=192, reason="decay"))
        else:
            await feed(4928 if case == "long_budget" else 3328, False)
            await deliver(SpeechEnd(uid, trailing_silence_ms=config.vad_hangover_ms))
        await asyncio.wait_for(final_started.wait(), 1)
        assert not sender.sent
        assert sizes == previews + [position]
        release.set()
        if case in {"pending", "period_pending"}:
            await wait_until(lambda: not owner._acoustic_continuations, timeout=1)
            llm.completions[0].set_result(None)
        if final:
            await wait_until(lambda: bool(sender.sent), timeout=1)
        else:
            await wait_until(lambda: not owner._acoustic_continuations, timeout=1)
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), 1)
        if case in {"disabled", "disable_after_request"}:
            assert len(llm.calls) == (1 if case == "disable_after_request" else 0)
            assert sender.sent == [final]
        elif not final:
            assert not sender.sent and not harness.self_runtime.translation_history
        else:
            expected = [final]
            if case in {"comma", "period_pending"}:
                expected = [initial]
            elif case == "third_pause":
                expected = [initial, "ten again", final]
            elif case in {
                "changed",
                "resumed",
                "short_resume",
                "failure",
                "question",
                "negation",
                "internal",
                "decimal",
            }:
                expected = [initial, final]
            assert [call.text for call in llm.calls] == expected
            assert sender.sent == [f"{final} (translated:{expected[-1]})"]
            (entry,) = harness.self_runtime.translation_history
            assert entry.text == final
            assert entry.translation_for("ja") == f"translated:{expected[-1]}"
    finally:
        release_first.set()
        release.set()
        await harness.stop()


async def test_self_pause_shares_local_preview_with_translation_disabled(tmp_path, monkeypatch):
    clock = FakeClock()
    sender = FakeSender()
    llm = ControlledBackend()
    provider = OfflineBackendStub(model_dir=tmp_path, stream_label="self")
    config = replace(settings(provider.provider_id), source_mode="manual", vad_hangover_ms=400)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=config)
    uid = uuid4()
    sizes = []

    async def decode(samples):
        sizes.append(samples.size)
        return "ten" if len(sizes) == 1 else "ten again"

    async def session_factory(_settings, epoch):
        return await provider.open_session(projection=STTSessionProjection("scoped", epoch))

    monkeypatch.setattr(provider, "_recognizer", object())
    monkeypatch.setattr(provider, "_decode_owned", decode)
    engine = ScopedRecognitionEngine(
        session_factory=session_factory,
        channel="self",
        accepted_settings_scope=config.recognition_scope,
        monotonic_clock=clock.now,
        backend_close=provider.close,
    )
    harness = compose_translation_test_harness(
        stt=engine,
        llm=llm,
        osc=ChatboxPaginator(sender=sender, clock=clock),
        clock=clock,
        source_language="en",
        target_language="ja",
        translation_enabled=False,
        low_latency_mode=True,
        low_latency_finalize_wait_ms=0,
    )
    owner = harness.self_owner
    shared = []
    sharing = SelfSourceSender(
        lambda scope, unit: shared.append((scope, unit)),
        lambda _: None,
        clock=clock.now,
    )
    sharing.set_scope("room")
    sharing.set_capture(1, config.provider_id)
    sharing.set_dispatch_active(True)
    source = sharing.capture
    assert source is not None
    position = 0
    sequence = 0

    async def deliver(event):
        owned = ledger.observe_vad_event(event, now_monotonic_s=clock.now())
        source.observe_vad(event)
        await owner.handle_vad_event(replace(owned, self_source=source))

    async def feed(samples, speech):
        nonlocal position, sequence
        ranges = (span(sequence, position, position + samples),)
        block = np.full(samples, 0.1 if speech else 0, dtype=np.float32)
        clock.advance(samples / 16000)
        if not sequence:
            await deliver(SpeechStart(uid, np.empty(0, np.float32), block, chunk_capture=ranges))
        else:
            await deliver(SpeechChunk(uid, block, ranges, speech_observed=speech))
        sequence += 1
        position += samples

    try:
        await harness.start()
        await feed(16000, True)
        await feed(2560, False)
        await turn_loop()
        assert not shared and not sizes and not llm.calls
        await feed(512, False)
        await wait_until(lambda: bool(shared), timeout=1)
        assert shared[-1] == (
            "room",
            SourceUnit(str(uid), "ten", None, None, 0.0, False, "preview", 1),
        )
        assert len(sizes) == 1
        assert not llm.calls and not harness.self_runtime.translation_history
        assert not sender.sent

        await feed(8000, True)
        await wait_until(lambda: len(shared) == 2, timeout=1)
        assert shared[-1] == (
            "room",
            SourceUnit(str(uid), "", None, None, 0.0, False, "cancel", 1),
        )
        await feed(3072, False)
        await wait_until(lambda: len(shared) == 3, timeout=1)
        assert shared[-1] == (
            "room",
            SourceUnit(str(uid), "ten again", None, None, 0.0, False, "preview", 2),
        )
        assert len(sizes) == 2
        assert not llm.calls and not harness.self_runtime.translation_history
        assert not sender.sent
    finally:
        await harness.stop()
