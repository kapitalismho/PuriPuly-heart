from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from puripuly_heart.core.audio.ownership import PeerAudioSegmentLedger
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.core.runtime_logging import _is_metadata_only_text
from puripuly_heart.core.stt.backend import STTSessionProjection
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from tests.core.test_peer_caption_lifecycle import ControlledBackend, turn_loop
from tests.core.test_stt_scoped_engine import settings, span, wait_until
from tests.helpers.fakes import FakeSender
from tests.helpers.translation_owners import compose_translation_test_harness
from tests.providers.offline_backend import OfflineBackendStub

BLOCK = 512
SPOKEN = 40
EARLY = 6
HANGOVER = 13
USED_EARLY = {"silence", "hint_before_the_early_cut", "spoke_on_then_silence"}


class SelfVoice:
    def __init__(self, tmp_path, monkeypatch, decode, *, decode_clock=None):
        self.clock = FakeClock()
        self.sender = FakeSender()
        self.decoded: list[int] = []
        provider = OfflineBackendStub(model_dir=tmp_path, stream_label="self")
        if decode_clock is not None:
            provider.decode_clock = decode_clock
        config = replace(settings(provider.provider_id), source_mode="manual", vad_hangover_ms=400)
        self.ledger = PeerAudioSegmentLedger(activation_generation=1, settings=config)

        async def recorded(samples):
            self.decoded.append(samples.size // BLOCK)
            return await decode(len(self.decoded))

        async def session_factory(_settings, epoch):
            return await provider.open_session(projection=STTSessionProjection("scoped", epoch))

        monkeypatch.setattr(OfflineBackendStub, "joins_continuations", True)
        monkeypatch.setattr(provider, "_recognizer", object())
        monkeypatch.setattr(provider, "_decode_owned", recorded)
        self.harness = compose_translation_test_harness(
            stt=ScopedRecognitionEngine(
                session_factory=session_factory,
                channel="self",
                accepted_settings_scope=config.recognition_scope,
                monotonic_clock=self.clock.now,
                backend_close=provider.close,
            ),
            llm=ControlledBackend(),
            osc=ChatboxPaginator(sender=self.sender, clock=self.clock),
            clock=self.clock,
            source_language="en",
            target_language="ja",
            low_latency_mode=True,
            low_latency_finalize_wait_ms=200,
        )
        self.owner = self.harness.self_owner
        self.sequence = 0
        self.utterance = None

    @property
    def committed(self):
        return [entry.text for entry in self.harness.self_runtime.translation_history]

    async def deliver(self, event):
        await self.owner.handle_vad_event(
            self.ledger.observe_vad_event(event, now_monotonic_s=self.clock.now())
        )

    async def hear(self, blocks, *, speech, probability, level):
        for _ in range(blocks):
            position = self.sequence * BLOCK
            ranges = (span(self.sequence, position, position + BLOCK),)
            block = np.full(BLOCK, level, dtype=np.float32)
            self.sequence += 1
            self.clock.advance(BLOCK / 16000)
            if self.utterance is None:
                self.utterance = uuid4()
                event = SpeechStart(
                    self.utterance,
                    np.empty(0, np.float32),
                    block,
                    chunk_capture=ranges,
                    speech_probability=probability,
                )
            else:
                event = SpeechChunk(
                    self.utterance,
                    block,
                    ranges,
                    speech_observed=speech,
                    speech_probability=probability,
                )
            await self.deliver(event)

    async def speak(self, blocks=SPOKEN, *, probability=0.9):
        await self.hear(blocks, speech=True, probability=probability, level=0.1)

    async def silence(self, blocks, *, probability=0.01, level=0.001):
        await self.hear(blocks, speech=False, probability=probability, level=level)

    async def end(self, *, reason="silence"):
        utterance, self.utterance = self.utterance, None
        await self.deliver(SpeechEnd(utterance, trailing_silence_ms=416, reason=reason))


@pytest.mark.parametrize(
    ("case", "decoded"),
    [
        ("silence", [46]),
        ("hint_before_the_early_cut", [46]),
        ("spoke_on_then_silence", [46, 86]),
        ("hint_after_the_early_cut", [46, 53]),
        ("hardly_any_clear_speech", [46, 53]),
        ("noisy_surroundings", [46, 53]),
        ("spoke_on_briefly", [46, 63]),
        ("empty_early_text", [46, 53]),
        ("only_punctuation_early", [46, 53]),
        ("failed_early", [46, 53]),
        ("early_still_running", [46, 53]),
        ("not_ended_by_silence", [46, 53]),
    ],
)
async def test_self_sentence_is_recognized_again_unless_only_silence_followed(
    case, decoded, tmp_path, monkeypatch, caplog
):
    caplog.set_level("INFO")
    release = asyncio.Event()

    async def decode(number):
        if number == 1:
            if case == "early_still_running":
                await release.wait()
            if case == "failed_early":
                raise RuntimeError("decode failed")
            if case in {"empty_early_text", "only_punctuation_early"}:
                return "" if case == "empty_early_text" else "..."
        return f"pass {number}"

    voice = SelfVoice(tmp_path, monkeypatch, decode)
    try:
        await voice.harness.start()
        if case == "hardly_any_clear_speech":
            await voice.speak(3)
            await voice.speak(SPOKEN - 3, probability=0.45)
        else:
            await voice.speak()
        quiet = {"level": 0.03} if case == "noisy_surroundings" else {}
        if case == "hint_before_the_early_cut":
            await voice.silence(EARLY, probability=0.3)
        else:
            await voice.silence(EARLY, **quiet)
        await turn_loop()
        if case == "spoke_on_then_silence":
            await voice.speak(34)
            await voice.silence(EARLY)
            await turn_loop()
        elif case == "spoke_on_briefly":
            await voice.speak(4)
            await voice.silence(EARLY)
            await turn_loop()
        if case == "hint_after_the_early_cut":
            await voice.silence(1, probability=0.08)
            await voice.silence(HANGOVER - EARLY - 1)
        else:
            await voice.silence(HANGOVER - EARLY, **quiet)
        await turn_loop()
        assert not voice.sender.sent and not voice.committed
        await voice.end(reason="decay" if case == "not_ended_by_silence" else "silence")
        release.set()
        await wait_until(lambda: bool(voice.sender.sent), timeout=2)
        await asyncio.wait_for(voice.harness.translation_turns.wait_for_idle(), 1)
        text = f"pass {len(decoded)}"
        assert voice.decoded == decoded
        assert voice.committed == [text]
        assert voice.sender.sent == [f"{text} (translated:{text})"]
        (terminal,) = (
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("[Recognition] terminal ")
        )
        assert ("from_preview=1" in terminal) is (case in USED_EARLY)
        assert _is_metadata_only_text(terminal)
    finally:
        release.set()
        await voice.harness.stop()


async def test_sentence_recognized_once_is_still_joined_with_what_follows(tmp_path, monkeypatch):
    async def decode(number):
        return f"pass {number}"

    voice = SelfVoice(tmp_path, monkeypatch, decode)
    try:
        await voice.harness.start()
        await voice.speak()
        await voice.silence(EARLY)
        await turn_loop()
        await voice.silence(HANGOVER - EARLY)
        await voice.end()
        await wait_until(lambda: not voice.owner._acoustic_continuations, timeout=2)
        assert voice.decoded == [46] and not voice.committed
        await voice.speak(SPOKEN)
        await voice.silence(HANGOVER)
        await voice.end()
        await wait_until(lambda: bool(voice.committed), timeout=2)
        await asyncio.wait_for(voice.harness.translation_turns.wait_for_idle(), 1)
        assert voice.decoded == [46, 106]
        assert voice.committed == ["pass 2"]
    finally:
        await voice.harness.stop()


async def test_slow_early_recognition_stops_the_next_one(tmp_path, monkeypatch):
    elapsed = 0.0

    async def decode(number):
        nonlocal elapsed
        elapsed += 1.0
        return f"pass {number}"

    voice = SelfVoice(tmp_path, monkeypatch, decode, decode_clock=lambda: elapsed)
    try:
        await voice.harness.start()
        for count in (1, 2):
            await voice.speak()
            await voice.silence(EARLY)
            await turn_loop()
            await voice.silence(HANGOVER - EARLY)
            await voice.end()
            await wait_until(lambda count=count: len(voice.committed) == count, timeout=2)
            await asyncio.wait_for(voice.harness.translation_turns.wait_for_idle(), 1)
        assert voice.decoded == [46, 53]
        assert voice.committed == ["pass 1", "pass 2"]
    finally:
        await voice.harness.stop()
