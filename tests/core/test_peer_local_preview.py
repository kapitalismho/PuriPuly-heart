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
from puripuly_heart.core.stt.backend import (
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTSessionProjection,
)
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine
from puripuly_heart.core.vad.gating import SpeechChunk, SpeechEnd, SpeechStart
from tests.core.test_peer_caption_lifecycle import ControlledBackend, idle
from tests.core.test_stt_scoped_engine import settings, span, wait_until
from tests.helpers.caption_timeline import Surface, Timeline, presenter_for
from tests.helpers.fakes import RecordingOscQueue
from tests.helpers.translation_owners import compose_translation_test_harness
from tests.providers.offline_backend import OfflineBackendStub


@pytest.mark.parametrize(
    "case",
    [
        "visible",
        "pending",
        "failed",
        "short",
        "quiet",
        "late",
        "slow_cpu",
        "disabled",
        "disable_after_preview",
        "no_overlay",
        "retired",
    ],
)
async def test_peer_local_preview_keeps_one_independent_final(case, tmp_path, monkeypatch):
    timeline = Timeline()
    surface = Surface()
    presenter = presenter_for(timeline, surface)
    llm = ControlledBackend()
    llm.translations = {"途中の認識": "draft", "確定した認識": "complete"}
    llm.block = case == "pending"
    if case == "failed":
        llm.failures.add("途中の認識")
    harness = compose_translation_test_harness(
        llm=llm,
        osc=RecordingOscQueue(),
        clock=timeline.clock,
        overlay_sink=None if case == "no_overlay" else presenter,
        peer_source_language="ja",
        peer_target_language="en",
        peer_translation_enabled=case != "disabled",
        translation_enabled=True,
    )
    owner = harness.peer_owner
    provider = OfflineBackendStub(model_dir=tmp_path, stream_label="peer")
    ledger = PeerAudioSegmentLedger(
        activation_generation=1,
        settings=replace(
            settings(provider.provider_id),
            source_mode="manual",
            source_language="ja",
            expected_languages=("ja",),
        ),
    )
    uid = uuid4()
    sizes = []
    terminal = asyncio.Event()
    rate = 16000

    async def decode(samples):
        sizes.append(samples.size)
        return "確定した認識" if ledger.segment_snapshot(uid).state == "sealed" else "途中の認識"

    async def session_factory(_settings, epoch):
        session = await provider.open_session(projection=STTSessionProjection("scoped", epoch))
        if case == "slow_cpu":
            session._recent_rtf = 0.05
        return session

    async def receive(event):
        if isinstance(event, STTProviderTurnUpdate):
            await owner.handle_provider_update(event)
        elif isinstance(event, STTProviderTurnTerminal):
            receipt = ledger.terminalize(
                uid,
                outcome=event.outcome,
                now_monotonic_s=timeline.clock.now(),
                text_authority=event.text_authority,
            )
            await owner.handle_provider_turn_terminal(receipt, event)
            terminal.set()

    engine = ScopedRecognitionEngine(session_factory=session_factory, event_sink=receive)

    async def forward(_runtime, channel, owned):
        assert channel == "peer"
        await engine.handle_owned_vad_event(owned)

    async def deliver(event):
        await owner.handle_peer_owned_vad_event(
            ledger.observe_vad_event(event, now_monotonic_s=timeline.clock.now())
        )

    monkeypatch.setattr(provider, "_recognizer", object())
    monkeypatch.setattr(provider, "_decode_owned", decode)
    monkeypatch.setattr(type(owner.local_asr_runtime), "handle_owned_vad_event", forward)
    visible = case in {"visible", "disable_after_preview"}
    expected_preview = visible or case in {"pending", "failed"}
    try:
        await harness.start()
        if case == "disabled":
            await presenter.update_translation_enabled(False)
        await timeline.advance(1)
        await deliver(
            SpeechStart(
                uid,
                np.zeros(rate, dtype=np.float32),
                np.ones(4 * rate, dtype=np.float32),
                pre_roll_capture=(span(0, 0, rate),),
                chunk_capture=(span(1, rate, 5 * rate),),
            )
        )
        await timeline.advance(4)
        assert not sizes and not llm.calls
        if case == "retired":
            harness.output_runtime.retire_peer_generation(1)
        if case != "short":
            await timeline.advance(1.9 if case == "late" else 1)
            await deliver(
                SpeechChunk(
                    uid,
                    np.ones(rate, dtype=np.float32),
                    chunk_capture=(span(2, 5 * rate, 6 * rate),),
                    speech_observed=case != "quiet",
                )
            )
            if expected_preview:
                await wait_until(lambda: bool(llm.calls), timeout=2)
                if case != "pending":
                    await idle(harness)
            else:
                await timeline.advance(0)
            if visible:
                (preview,) = presenter.snapshot().blocks
                assert preview.primary_text == "draft"
                assert not harness.peer_runtime.translation_history
                if case == "disable_after_preview":
                    replace_translation_runtime_enabled(harness.configuration, False)
                    await presenter.update_translation_enabled(False)
            else:
                assert not presenter.snapshot().blocks
            llm.block = False
            await deliver(
                SpeechChunk(uid, np.ones(rate, dtype=np.float32), (span(3, 6 * rate, 7 * rate),))
            )
        await deliver(SpeechEnd(uid, reason="silence" if case == "short" else "delivery_deadline"))
        await asyncio.wait_for(terminal.wait(), 2)
        await harness.translation_turns.wait_for_idle()
        await idle(harness)
        assert sizes == ([6 * rate] if expected_preview else []) + [
            (5 if case == "short" else 7) * rate
        ]
        if case == "retired":
            assert not surface.snapshots
            assert all(call.text == "確定した認識" for call in llm.calls)
        elif case in {"disabled", "disable_after_preview"}:
            assert [c.text for c in llm.calls] == (["途中の認識"] if visible else [])
            (block,) = presenter.snapshot().blocks
            assert block.primary_text == "確定した認識"
        else:
            assert [call.text for call in llm.calls] == (
                ["途中の認識", "確定した認識"] if expected_preview else ["確定した認識"]
            )
            assert "途中の認識" not in llm.calls[-1].context
            assert [entry.text for entry in harness.peer_runtime.translation_history] == [
                "確定した認識"
            ]
            if case != "no_overlay":
                (block,) = presenter.snapshot().blocks
                assert block.primary_text == "complete"
                if case == "visible":
                    assert block.id == preview.id
                else:
                    assert all(
                        b.primary_text != "draft" for s in surface.snapshots for b in s.blocks
                    )
        assert not harness.osc.messages
    finally:
        await engine.close()
        await provider.close()
        await harness.stop()
        await presenter.close()
