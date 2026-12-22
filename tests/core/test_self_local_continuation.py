from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.core.stt.backend import STTSessionProjection
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from tests.core.test_peer_caption_lifecycle import ControlledBackend
from tests.core.test_stt_scoped_engine import settings, span, wait_until
from tests.helpers.fakes import FakeSender
from tests.helpers.translation_owners import compose_translation_test_harness
from tests.providers.offline_backend import OfflineBackendStub

SECOND = 16000


@pytest.mark.parametrize(
    ("case", "seconds", "decoded", "committed"),
    [
        ("joined", (1, 2), [1, 3], ["joined 3"]),
        ("three_parts", (1, 2, 3), [1, 3, 6], ["joined 6"]),
        ("empty", (1, 2), [1, 3, 2], ["part 1 part 2"]),
        ("punctuation_only", (1, 2), [1, 3, 2], ["part 1 part 2"]),
        ("earlier_part_already_sent", (1, 2), [1, 3, 2], ["part 1", "part 2"]),
        ("noise_between", (1, 2, 3), [1, 3, 2, 6], ["joined 6"]),
        ("over_limit", (10, 3, 1), [10, 3, 1], ["part 10 part 3 part 1"]),
        ("unsupported", (1, 2), [1, 2], ["part 1 part 2"]),
    ],
)
async def test_continued_local_speech_is_recognized_in_one_decode(
    case, seconds, decoded, committed, tmp_path, monkeypatch
):
    clock = FakeClock()
    sender = FakeSender()
    provider = OfflineBackendStub(model_dir=tmp_path, stream_label="self")
    config = replace(settings(provider.provider_id), source_mode="manual", vad_hangover_ms=400)
    ledger = PeerAudioSegmentLedger(activation_generation=1, settings=config)
    sizes = []
    release = asyncio.Event()

    async def decode(samples):
        size = samples.size // SECOND
        sizes.append(size)
        if size in seconds and (len(sizes) == 1 or size != sum(seconds[:2])):
            return "" if case == "noise_between" and size == 2 else f"part {size}"
        if case == "earlier_part_already_sent":
            await release.wait()
        if case in {"empty", "noise_between"} and size == sum(seconds[:2]):
            return ""
        return "。" if case == "punctuation_only" else f"joined {size}"

    async def session_factory(_settings, epoch):
        return await provider.open_session(projection=STTSessionProjection("scoped", epoch))

    monkeypatch.setattr(OfflineBackendStub, "joins_continuations", case != "unsupported")
    monkeypatch.setattr(provider, "_recognizer", object())
    monkeypatch.setattr(provider, "_decode_owned", decode)
    harness = compose_translation_test_harness(
        stt=ScopedRecognitionEngine(
            session_factory=session_factory,
            channel="self",
            accepted_settings_scope=config.recognition_scope,
            monotonic_clock=clock.now,
            backend_close=provider.close,
        ),
        llm=ControlledBackend(),
        osc=ChatboxPaginator(sender=sender, clock=clock),
        clock=clock,
        source_language="en",
        target_language="ja",
        low_latency_mode=True,
        low_latency_finalize_wait_ms=200,
        low_latency_awaiting_vad_timeout_s=(0.05 if case == "earlier_part_already_sent" else 3.0),
    )
    owner = harness.self_owner
    history = harness.self_runtime.translation_history
    sequence = 0

    async def deliver(event):
        await owner.handle_vad_event(ledger.observe_vad_event(event, now_monotonic_s=clock.now()))

    async def speak(length):
        nonlocal sequence
        uid = uuid4()
        for index in range(4):
            block = np.full(length * SECOND // 4, 0.1, dtype=np.float32)
            position = sequence * SECOND * 10
            ranges = (span(sequence, position, position + block.size),)
            sequence += 1
            await deliver(
                SpeechChunk(uid, block, ranges, speech_observed=True)
                if index
                else SpeechStart(uid, np.empty(0, np.float32), block, chunk_capture=ranges)
            )
        await deliver(SpeechEnd(uid, trailing_silence_ms=400))

    try:
        await harness.start()
        for index, length in enumerate(seconds):
            await speak(length)
            if case == "earlier_part_already_sent" and index:
                await wait_until(lambda: len(history) == 1, timeout=2)
                release.set()
            await wait_until(lambda: not owner._acoustic_continuations, timeout=2)
        await wait_until(lambda: len(history) == len(committed), timeout=2)
        await asyncio.wait_for(harness.translation_turns.wait_for_idle(), 1)
        assert sizes == decoded
        assert [entry.text for entry in history] == committed
        assert sender.sent[-1] == f"{committed[-1]} (translated:{committed[-1]})"
        assert owner.merge_buffer is None
    finally:
        release.set()
        await harness.stop()
