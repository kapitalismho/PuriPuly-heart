from __future__ import annotations

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest
import regex

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.audio.ownership import AudioSegmentIdentity, AudioSegmentSettingsSnapshot
from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.core.orchestrator.configuration import TranslationRuntimeConfig
from puripuly_heart.core.output.router import OutputRouter
from puripuly_heart.core.output.subtitle import PeerSubtitlePublication
from puripuly_heart.core.overlay.peer_caption_layout import peer_caption_fragments
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.protocol import OverlayPresentationBlock
from puripuly_heart.core.overlay.sink import (
    SelfActiveUpdate,
    SelfTranscriptFinal,
    SubtitleOverlayOutputAdapter,
    TranslationFinal,
)
from puripuly_heart.core.readings import ReadingAnnotation, ReadingService, ReadingSpan
from puripuly_heart.core.readings.converter import ReadingConverter
from puripuly_heart.core.stt.backend import STTProviderTurnIdentity, STTProviderTurnTerminal
from puripuly_heart.domain.events import (
    SelfTurnPresentation,
    SelfTurnTargetPresentation,
    UIEvent,
    UIEventType,
)
from puripuly_heart.domain.models import FinalLanguageRun, Transcript, Translation
from puripuly_heart.domain.readings import ReadingContext, merge_reading_contexts
from puripuly_heart.ui.event_dispatch import (
    AppDashboardEventDestination,
    AppHistoryEventDestination,
    UIEventBridge,
)
from tests.core.test_dual_target_translation_lifecycle import (
    ConcurrentRecordingProvider,
    RecordingOsc,
)
from tests.core.test_peer_overlay_policy import Surface, Timeline, caption
from tests.core.test_translation_output_projection_owner import (
    admit_and_project_single_translation,
    make_owner,
    submission,
)
from tests.core.test_translation_owner_branch_coverage import _make_runtime_logging_capture
from tests.helpers.reading_dictionary import compile_reading_dictionary
from tests.helpers.self_stream import until
from tests.helpers.translation_owners import compose_translation_test_harness
from tests.ui.test_event_bridge import RecordingDashboardDestination, RecordingHistoryDestination


class HeldReadings:
    def __init__(self):
        self.generation = 0
        self.pending = []
        self.enabled = True

    def eligible(self, text, context, *, start=0, end=None):
        return self.enabled and bool(text[start:end])

    def signature(self, text, context):
        return (text, context) if self.eligible(text, context) else None

    def lookup(self, text, context):
        return None

    def subscribe(self, text, context, on_ready):
        if not self.eligible(text, context):
            return None
        self.pending.append((text, context, on_ready))
        return asyncio.get_running_loop().call_later(60, lambda: None)


def ruby(text, reading):
    return ReadingAnnotation(text, (ReadingSpan(0, len(text), text, reading, "ja", "furigana"),))


@pytest.mark.asyncio
async def test_final_readings_update_only_current_scene_without_restarting_deadline():
    timeline, surface, service = Timeline(), Surface(), HeldReadings()
    presenter = OverlayPresenter(
        OverlayCalibration(),
        clock=timeline.clock,
        sleep=timeline.sleep,
        bridge=surface,
        reading_service=service,
    )
    uid = uuid4()
    try:
        await presenter.emit(caption(1, uid, "学生", final=False))
        assert not service.pending
        receipt = await presenter.emit(
            replace(
                caption(2, uid, "学生", source="学校", revision=2),
                target_language="ja",
                reading_context=ReadingContext("explicit", "ja"),
            )
        )
        initial = presenter.snapshot().blocks[0]
        state = presenter.peer_fragment_state(uid, 0)
        assert (
            state is not None and presenter.application_receipt(receipt.publication_id) is receipt
        )
        deadline = surface.expirations[initial.id]
        assert initial.primary_reading_eligible and initial.secondary_reading_eligible
        assert initial.primary_readings is None and initial.primary_text == "学生"
        ready = next(callback for text, _, callback in service.pending if text == "学生")
        await timeline.advance(1)
        ready(ruby("学生", "がくせい"))
        await timeline.advance(0)
        block = presenter.snapshot().blocks[0]
        assert block.primary_readings == ruby("学生", "がくせい")
        assert (
            presenter.peer_fragment_state(uid, 0) == state
            and surface.expirations[block.id] == deadline
        )
        assert presenter.application_receipt(receipt.publication_id) is receipt
        assert OverlayPresentationBlock.from_dict(block.to_dict()) == block
        bad = OverlayPresentationBlock.from_dict(
            block.to_dict() | {"primary_readings": [{"start": 0, "end": 4, "text": "x"}]}
        )
        assert bad.primary_text == block.primary_text and bad.primary_readings is None
        await presenter.emit(replace(caption(3, uid, "東京", revision=3), target_language="ja"))
        ready(ruby("学生", "がくせい"))
        await timeline.advance(0)
        assert presenter.snapshot().blocks[0].primary_readings is None
        obsolete = next(callback for text, _, callback in service.pending if text == "東京")
        service.enabled = False
        service.generation += 1
        await presenter.refresh_readings()
        obsolete(ruby("東京", "とうきょう"))
        assert not presenter.snapshot().blocks[0].primary_reading_eligible
        service.enabled = True
        service.generation += 1
        await presenter.refresh_readings()
        current = next(cb for text, _, cb in reversed(service.pending) if text == "東京")
        await timeline.advance(9)
        current(ruby("東京", "とうきょう"))
        await timeline.advance(0)
        assert not presenter.snapshot().blocks
    finally:
        await presenter.close()
    obsolete(ruby("東京", "とうきょう"))
    await timeline.advance(0)
    assert not presenter.snapshot().blocks


@pytest.mark.asyncio
async def test_remote_source_evidence_and_complete_word_readings_before_fragment_projection():
    service, surface, timeline = HeldReadings(), Surface(), Timeline()
    presenter = OverlayPresenter(
        OverlayCalibration(),
        bridge=surface,
        clock=timeline.clock,
        sleep=timeline.sleep,
        reading_service=service,
    )
    text = "東京都" * 20 + "👨‍👩‍👦e\u0301"
    uid = uuid4()
    try:
        await SubtitleOverlayOutputAdapter(presenter).publish_peer_subtitle(
            PeerSubtitlePublication(
                str(uid),
                "東京",
                text,
                "zh-CN",
                "ja",
                True,
                {},
                reading_context=ReadingContext("explicit", "zh-CN"),
            )
        )
        await timeline.advance(0)  # Promote the second occupant before delivering held callbacks.
        assert [
            (ctx.source_language, ctx.detected_language)
            for t, ctx, _ in service.pending
            if t == "東京"
        ] == [("zh-CN", "")]
        requests = [
            cb for t, ctx, cb in service.pending if t == text and ctx.target_language == "ja"
        ]
        assert requests and all(t in ("東京", text) for t, _, _ in service.pending)
        spans = tuple(
            ReadingSpan(i, i + 3, "東京都", "とうきょうと" if i % 2 else "ひがし", "ja", "furigana")
            for i in range(0, 60, 3)
        ) + (
            ReadingSpan(60, len(text), text[60:]),
        )
        for cb in requests:
            cb(ReadingAnnotation(text, spans))
        await timeline.advance(0)
        blocks = presenter.snapshot().blocks
        fragments = peer_caption_fragments(text)
        assert len(blocks) == len(fragments) == 2
        assert fragments[0].end % 3  # The word crosses a genuine occupant boundary.
        bounds = {0, *(m.end() for m in regex.finditer(r"\X", text))}
        for block, fragment in zip(blocks, fragments, strict=True):
            annotation = block.primary_readings
            assert annotation is not None and annotation.text == text[fragment.start : fragment.end]
            assert fragment.start in bounds and fragment.end in bounds
            assert [
                (s.start + fragment.start, s.text, s.reading) for s in annotation.spans if s.reading
            ] == [
                (s.start, s.text, s.reading)
                for s in spans
                if s.reading and fragment.start <= s.start and s.end <= fragment.end
            ]
    finally:
        await presenter.close()


@pytest.mark.parametrize(
    ("mode", "languages", "detected", "expected"),
    [
        ("manual", ("ja",), "", "ja"),
        ("auto", ("ja", "zh"), "", ""),
        ("auto", ("ja",), "", ""),
        ("manual", ("ja",), "zh", "zh"),
    ],
)
async def test_empty_asr_metadata_uses_captured_selection_not_later_fallback(
    mode, languages, detected, expected
):
    settings = AudioSegmentSettingsSnapshot(
        "provider", (), (), mode, "ja", languages, 16000, 0.4, 800, 500
    )
    uid = uuid4()
    identity = STTProviderTurnIdentity(
        AudioSegmentIdentity(1, 1, uid, 0),
        "epoch",
        "turn",
        reading_context=settings.reading_context,
    )
    terminal = STTProviderTurnTerminal(
        identity,
        "final",
        "東京",
        text_authority="authoritative",
        reading_detected_language=detected,
    )
    h = compose_translation_test_harness(
        osc=RecordingOsc(), source_language="ko", self_source_mode="manual"
    )
    reader = ReadingService()
    try:
        await h.self_owner.handle_stt_event(terminal)
        context = h.self_runtime.utterances[uid].final.reading_context
        assert context.detected_language == detected
        assert context.source_mode == (
            "multilingual" if len(languages) > 1 else "auto" if mode == "auto" else "explicit"
        )
        for language in ("ko", "zh", "ja"):
            reader.configure(enabled=frozenset({language}))
            assert reader.eligible("東京", context) is (expected == language)
    finally:
        await reader.aclose()
        await h.translation_turns.close()


def test_assembled_final_preserves_whole_detection_only_when_supported_by_every_part():
    japanese = ReadingContext(detected_language="ja")
    chinese = ReadingContext(detected_language="zh")
    same = merge_reading_contexts((("東京", japanese), (" ", ReadingContext()), ("大学", japanese)))
    assert same.detected_language == "ja"
    mixed = merge_reading_contexts((("東京", japanese), ("大学", chinese)))
    assert mixed.detected_language == ""
    assert mixed.language_runs == (FinalLanguageRun("東京", "ja"), FinalLanguageRun("大学", "zh"))


@pytest.mark.parametrize("unsupported_first", [False, True])
async def test_manual_han_uses_primary_with_multi_mic_and_both_targets_survive_dropdown_change(
    unsupported_first,
):
    class ConflictingLabelProvider(ConcurrentRecordingProvider):
        async def translate(self, **kwargs):
            result = await super().translate(**kwargs)
            return replace(result, target_language="en")

    class TargetReadings(HeldReadings):
        def eligible(self, text, context):
            return super().eligible(text, context) and not (
                unsupported_first and context.target_language == "zh-CN"
            )

    service = TargetReadings()
    history = ConversationHistory()
    history.bind_readings(service)
    logger, _ = _make_runtime_logging_capture()
    logger.set_conversation_history_observer(history.observe_conversation)
    provider = ConflictingLabelProvider()
    osc = RecordingOsc()
    h = compose_translation_test_harness(
        llm=provider,
        osc=osc,
        runtime_logging=logger,
        source_language="ja",
        self_source_mode="auto",
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ko"),
    )
    try:
        accepted = await h.self_owner.submit_text("東京")
        calls = [await asyncio.wait_for(provider.started.get(), 1) for _ in range(2)]
        assert {c["target_language"] for c in calls} == {"zh-CN", "ko"}
        h.replace_configuration(source_language="en", target_language="en")
        provider.release.set()
        await h.translation_turns.wait_for_idle()
        contexts = {text: c for text, c, _ in service.pending}
        assert contexts["東京"] == ReadingContext("explicit", "ja")
        assert contexts["translated-ko"].target_language == "ko"
        if unsupported_first:
            assert "translated-zh-CN" not in contexts
        else:
            assert contexts["translated-zh-CN"].target_language == "zh-CN"
        assert {r.target_language for r in history.conversation_records if r.translated_text} == {
            "en"
        }
        original = next(cb for text, _, cb in service.pending if text == "東京")
        before = tuple((m.utterance_id, m.text) for m in osc.messages)
        original(ruby("東京", "とうきょう"))
        source = next(r for r in history.conversation_records if r.source_text == "東京")
        assert source.source_readings == ruby("東京", "とうきょう") and source.utterance_id == str(
            accepted.turn_id
        )
        assert all("とうきょう" not in m.text for m in osc.messages)
        assert tuple((m.utterance_id, m.text) for m in osc.messages) == before
        assert provider.started.empty()
    finally:
        provider.release.set()
        await h.translation_turns.close()
        history.bind_readings(None)
        logger.close()


async def test_replaced_history_revision_and_unbound_view_reject_old_readings():
    service, history, uid = HeldReadings(), ConversationHistory(), uuid4()
    history.bind_readings(service)
    first = SelfTurnPresentation(uid, 0, 0, 1, 1, "東京", "ja", False, "active", (), 0)
    history.update_self_turn(first, source="Mic")
    assert not service.pending
    history.update_self_turn(replace(first, revision=2, source_closed=True), source="Mic")
    stale = service.pending[-1][2]
    translation = Translation(uid, "学校", target_language="ja")
    target = SelfTurnTargetPresentation("ja", 2, "ready", translation)
    history.update_self_turn(
        replace(
            first,
            source_revision=2,
            revision=3,
            source_text="中国",
            source_closed=True,
            targets=(target,),
        ),
        source="Mic",
    )
    stale(ruby("東京", "とうきょう"))
    assert history.conversation_records[0].source_readings is None
    current = next(cb for text, _, cb in service.pending if text == "学校")
    current(ruby("学校", "がっこう"))
    (row,) = history.conversation_records
    assert row.translated_text == "学校" and row.translation_readings.text == "学校"
    history.bind_readings(None)
    current(ruby("学校", "がっこう"))
    assert history.conversation_records[0].translation_readings is None


async def test_history_unbinding_during_base_notification_never_subscribes_closed_view():
    service, history = HeldReadings(), ConversationHistory()
    history.bind_readings(service)
    observed = []

    def close_view():
        (row,) = history.conversation_records
        observed.append((row.source_text, row.source_reading_eligible))
        if row.source_reading_eligible:
            history.bind_readings(None)

    history.observe_records(close_view)
    history.append_conversation_record(
        source="Mic",
        channel="self",
        utterance_id=str(uuid4()),
        source_text="東京",
        translated_text=None,
    )
    assert observed == [("東京", True), ("東京", False)]
    assert not service.pending


async def test_dashboard_reading_metadata_respects_row_request_and_close_without_republishing():
    class Dashboard(RecordingDashboardDestination):
        def __init__(self):
            super().__init__()
            self.updates = []

        def apply_caption_reading(self, update):
            self.updates.append(update)

    dashboard, history, service = Dashboard(), RecordingHistoryDestination(), HeldReadings()
    bridge = UIEventBridge(
        event_queue=asyncio.Queue(),
        dashboard_destination=dashboard,
        history_destination=history,
        reading_service=service,
        get_language_codes=lambda: ("en", "en"),
    )
    uid = uuid4()
    try:
        partial = Transcript(uid, "東", False)
        await bridge._handle_event(UIEvent(type=UIEventType.TRANSCRIPT_PARTIAL, payload=partial))
        assert not service.pending
        assert not dashboard.transcripts[-1]["reading_eligible"]
        first = Transcript(uid, "東京", True, reading_context=ReadingContext("explicit", "ja"))
        await bridge._handle_event(UIEvent(type=UIEventType.TRANSCRIPT_FINAL, payload=first))
        assert dashboard.transcripts[-1]["reading_eligible"]
        old = service.pending[-1][2]
        current = replace(first, text="学校")
        await bridge._handle_event(UIEvent(type=UIEventType.TRANSCRIPT_FINAL, payload=current))
        latest = service.pending[-1][2]
        translated = Translation(uid, "中国", target_language="en", reading_target_language="zh")
        await bridge._handle_event(UIEvent(type=UIEventType.TRANSLATION_DONE, payload=translated))
        assert service.pending[-1][1] == ReadingContext(target_language="zh")
        assert dashboard.translations[-1]["reading_eligible"]
        before = (list(history.entries), list(dashboard.transcripts), list(dashboard.translations))
        old(ruby("東京", "とうきょう"))
        latest(ruby("学校", "がっこう"))
        assert [update.text for update in dashboard.updates] == ["学校"]
        assert dashboard.updates[0].eligible
        assert (history.entries, dashboard.transcripts, dashboard.translations) == before
    finally:
        bridge.close()
    latest(ruby("学校", "がっこう"))
    assert len(dashboard.updates) == 1


@pytest.mark.parametrize(
    ("tail", "word", "guide"),
    [
        ("東京駅で会う。", "東京", "とうきょう"),
        ("学校へ行く", "学校", "がっこう"),
        ("学校\r\r\n", "学校", "がっこう"),
    ],
)
async def test_peer_soft_wrap_preserves_complete_word_and_off_to_ready_admission(
    tmp_path, tail, word, guide
):
    dictionary = compile_reading_dictionary(tmp_path / "dictionary")
    service, surface, timeline = ReadingService(), Surface(), Timeline()
    presenter = OverlayPresenter(
        OverlayCalibration(),
        reading_service=service,
        bridge=surface,
        clock=timeline.clock,
        sleep=timeline.sleep,
    )
    uid, text = uuid4(), "あ" * 27 + tail
    canonical = text.replace("\r\r\n", "\r\n")
    try:
        receipt = await presenter.emit(replace(caption(1, uid, text), target_language="ja"))
        (off,) = presenter.snapshot().blocks
        ordinary = off.primary_text
        assert word[0] + "\n" + word[1] in ordinary and off.primary_reading_text is None
        registration = presenter.peer_fragment_state(uid, 0)
        deadline = surface.expirations[off.id]
        await timeline.advance(1)
        service.configure(enabled=frozenset({"ja"}), dictionary_path=dictionary)
        await presenter.refresh_readings()
        (pending,) = presenter.snapshot().blocks
        assert pending.primary_reading_eligible and pending.primary_readings is None
        assert pending.primary_reading_text == canonical
        await until(lambda: presenter.snapshot().blocks[0].primary_readings)
        (ready,) = presenter.snapshot().blocks
        assert ready.primary_readings.text == ready.primary_reading_text == canonical
        assert (27, 29, word, guide) in [
            (s.start, s.end, s.text, s.reading) for s in ready.primary_readings.spans
        ]
        assert OverlayPresentationBlock.from_dict(ready.to_dict()) == ready
        for override in (
            {"primary_reading_text": "incorrect"},
            {"primary_reading_text": text[:1] + "\n" + text[1:]},
            {"primary_reading_text": 3},
            {"primary_readings": [{"start": 0, "end": 2, "text": word}]},
        ):
            fallback = OverlayPresentationBlock.from_dict(ready.to_dict() | override)
            assert fallback.primary_text == ordinary and fallback.primary_readings is None
            assert fallback.primary_reading_text is None and not fallback.primary_reading_eligible
        for b in (pending, ready):
            assert (
                b.primary_text == ordinary
                and b.id == off.id
                and b.appearance_seq == off.appearance_seq
            )
        assert presenter.application_receipt(receipt.publication_id) is receipt
        assert (
            presenter.peer_fragment_state(uid, 0) == registration
            and surface.expirations[off.id] == deadline
        )
        service.configure(enabled=frozenset())
        await presenter.refresh_readings()
        assert presenter.snapshot().blocks == [off] and surface.expirations[off.id] == deadline
        await timeline.advance(deadline - timeline.clock.now())
        assert not presenter.snapshot().blocks
    finally:
        await presenter.close()
        await service.aclose()


async def test_peer_reading_renderer_keeps_genuine_hard_break_and_literal_crlf(tmp_path):
    service, timeline = ReadingService(), Timeline()
    service.configure(
        enabled=frozenset({"ja"}),
        dictionary_path=compile_reading_dictionary(tmp_path / "dictionary"),
    )
    presenter = OverlayPresenter(
        OverlayCalibration(), reading_service=service, clock=timeline.clock, sleep=timeline.sleep
    )
    text = "東京\r\n学校"
    try:
        await presenter.emit(replace(caption(1, uuid4(), text), target_language="ja"))
        await until(lambda: presenter.snapshot().blocks[0].primary_readings)
        (block,) = presenter.snapshot().blocks
        assert block.primary_text == "東京\n学校"
        assert block.primary_reading_text == block.primary_readings.text == text
        assert [(s.start, s.end, s.text, s.reading) for s in block.primary_readings.spans] == [
            (0, 2, "東京", "とうきょう"),
            (2, 4, "\r\n", None),
            (4, 6, "学校", "がっこう"),
        ]
        assert OverlayPresentationBlock.from_dict(block.to_dict()) == block
    finally:
        await presenter.close()
        await service.aclose()


@pytest.mark.parametrize(
    ("language", "text", "word", "guide", "pending"),
    [
        ("ko", "학교 " * 13 + "같이", "같이", "gachi", False),
        ("ja", "あ" * 27 + "学校へ行く", "学校", "がっこう", True),
        *(("ko", "같이\r\r\n학교", "학교", "hakgyo", pending) for pending in (False, True)),
        *(("ko", "학교 " * 33 + "같이", "학교", "hakgyo", pending) for pending in (False, True)),
    ],
)
async def test_final_source_only_moves_reading_binding_to_secondary_without_reconversion(
    monkeypatch, tmp_path, language, text, word, guide, pending
):
    import threading

    service, timeline, surface = ReadingService(cache_size=1), Timeline(), Surface()
    dictionary = compile_reading_dictionary(tmp_path / "d") if language == "ja" else None
    service.configure(enabled=frozenset({language}), dictionary_path=dictionary)
    presenter = OverlayPresenter(
        OverlayCalibration(),
        clock=timeline.clock,
        sleep=timeline.sleep,
        bridge=surface,
        reading_service=service,
        translation_enabled=False,
    )
    owner, chatbox, ui, config = make_owner(overlay=presenter)
    context = ReadingContext("explicit", language)
    calls, subscriptions = [], []
    gate = threading.Event()
    convert = ReadingConverter.convert
    subscribe = service.subscribe

    def converting(converter, source, runs):
        calls.append(source)
        if pending and source == text:
            assert gate.wait(3)
        return convert(converter, source, runs)

    def subscribing(source, ctx, ready):
        subscriptions.append(source)
        return subscribe(source, ctx, ready)

    monkeypatch.setattr(ReadingConverter, "convert", converting)
    monkeypatch.setattr(service, "subscribe", subscribing)
    try:
        result = replace(
            submission(config, channel="peer", outcome="source_only"),
            source_text=text,
            source_language=language,
            reading_context=context,
        )
        await admit_and_project_single_translation(owner, result)
        await owner.output_runtime.wait_for_peer_output_idle()
        await until(lambda: text in calls)
        if not pending:
            await until(lambda: presenter.snapshot().blocks[0].primary_readings)
            done = asyncio.get_running_loop().create_future()
            assert service.subscribe("먹는", context, done.set_result)
            await asyncio.wait_for(done, 3)
            assert service.lookup(text, context) is None
        before = presenter.snapshot().blocks[0]
        assert OverlayPresentationBlock.from_dict(before.to_dict()).peer_primary_is_source
        count = subscriptions.count(text)
        frames_before_toggle = len(surface.snapshots)
        original_deadline = surface.expirations[before.id]
        await presenter.update_translation_enabled(True)
        moved = next(b for b in presenter.snapshot().blocks if b.id == before.id)
        assert (
            before.primary_reading_eligible
            and moved.secondary_enabled
            and moved.secondary_reading_eligible
        )
        assert (
            not moved.primary_text
            and not moved.peer_primary_is_source
            and not moved.primary_reading_eligible
            and not moved.primary_readings
        )
        assert moved.id == before.id and moved.appearance_seq == before.appearance_seq
        fragment = peer_caption_fragments(text)[0]
        assert moved.secondary_text == fragment.text and "\n" in moved.secondary_text
        canonical = text[fragment.start : fragment.end].replace("\r\r\n", "\r\n")
        assert moved.secondary_reading_text == canonical
        if pending:
            assert moved.secondary_readings is None
            if language == "ja":
                assert "学\n校" in moved.secondary_text
        else:
            assert before.primary_readings.text == text
            published = [
                b
                for scene in surface.snapshots[frames_before_toggle:]
                for b in scene.blocks
                if b.id == before.id and b.secondary_text
            ]
            assert published and all(
                b.secondary_readings and b.secondary_readings.text == canonical for b in published
            )
            if canonical == text:
                assert moved.secondary_readings is before.primary_readings
        assert surface.expirations[moved.id] == original_deadline
        deadline = surface.expirations[moved.id]
        await timeline.advance(0.5)
        gate.set()
        await until(
            lambda: any(
                b.id == moved.id and b.secondary_readings for b in presenter.snapshot().blocks
            )
        )
        ready = next(b for b in presenter.snapshot().blocks if b.id == moved.id)
        assert ready.secondary_readings.text == canonical
        guides = [(s.start, s.text, s.reading) for s in ready.secondary_readings.spans if s.reading]
        assert (canonical.index(word), word, guide) in guides
        if fragment.end < len(text):
            assert text.endswith("같이") and "같이" not in canonical
            assert guides == [
                (m.start(), "학교", "hakgyo") for m in regex.finditer("학교", canonical)
            ]
        assert subscriptions.count(text) == count and calls.count(text) == 1
        assert surface.expirations[ready.id] == deadline and not ui.events and not chatbox.messages
        assert OverlayPresentationBlock.from_dict(ready.to_dict()) == ready
        for invalid in (
            {"secondary_reading_text": "unrelated"},
            {"secondary_readings": [{"start": 0}]},
        ):
            fallback = OverlayPresentationBlock.from_dict(ready.to_dict() | invalid)
            assert (
                fallback.secondary_text == ready.secondary_text
                and not fallback.secondary_reading_eligible
            )
            assert fallback.secondary_readings is None and fallback.secondary_reading_text is None
        await timeline.advance(deadline - timeline.clock.now())
        if fragment.end == len(text):
            assert not presenter.snapshot().blocks
        else:
            assert all(b.id != before.id for b in presenter.snapshot().blocks)
    finally:
        gate.set()
        await owner.output_runtime.close()
        await presenter.close()
        await service.aclose()


@pytest.mark.parametrize(
    ("separator", "canonical"),
    [
        ("\r\r\n", "\r\n"),
        ("\r\n", "\r\n"),
        ("\r\n\r\n", "\r\n\r\n"),
        ("\r\r", "\r\r"),
        ("\n\n", "\n\n"),
        ("\r\r\n\n", "\r\n\n"),
    ],
)
async def test_peer_planner_emits_decodable_hard_break_budgets_and_visible_guides(
    separator, canonical
):
    service, surface, timeline = ReadingService(), Surface(), Timeline()
    service.configure(enabled=frozenset({"ko"}))
    presenter = OverlayPresenter(
        OverlayCalibration(),
        reading_service=service,
        bridge=surface,
        clock=timeline.clock,
        sleep=timeline.sleep,
    )
    text, uid = "같이" + separator + "학교", uuid4()
    try:
        await SubtitleOverlayOutputAdapter(presenter).publish_peer_subtitle(
            PeerSubtitlePublication(str(uid), "source", text, "en", "ko", True, {})
        )
        await timeline.advance(0)
        base = presenter.snapshot().blocks
        deadlines = dict(surface.expirations)
        await until(
            lambda: all(b.primary_readings is not None for b in presenter.snapshot().blocks)
        )
        ready = presenter.snapshot().blocks
        assert (
            [b.primary_text for b in ready]
            == [b.primary_text for b in base]
            == [f.text for f in peer_caption_fragments(text)]
        )
        assert [(b.id, b.appearance_seq) for b in base] == [(b.id, b.appearance_seq) for b in ready]
        assert deadlines == surface.expirations
        decoded = [OverlayPresentationBlock.from_dict(b.to_dict()) for b in ready]
        assert decoded == ready
        assert "".join(b.primary_readings.text for b in decoded) == "같이" + canonical + "학교"
        assert [
            (span.text, span.reading)
            for b in decoded
            for span in b.primary_readings.spans
            if span.reading
        ] == [("같이", "gachi"), ("학교", "hakgyo")]
        assert decoded[0].primary_readings.spans[0].start == 0
        if separator == "\r\r\n":
            (block,) = decoded
            assert block.primary_text == "같이\n학교"
            assert [(s.start, s.end) for s in block.primary_readings.spans if s.reading] == [
                (0, 2),
                (4, 6),
            ]
            fallback = OverlayPresentationBlock.from_dict(
                block.to_dict() | {"primary_reading_text": text}
            )
            assert fallback.primary_text == block.primary_text and fallback.primary_readings is None
            assert not fallback.primary_reading_eligible and fallback.primary_reading_text is None
    finally:
        await presenter.close()
        await service.aclose()


@pytest.mark.parametrize(("language", "word"), [("ko", "같이"), ("ja", "学校")])
async def test_latin_only_peer_fragment_never_reserves_neighboring_word_guides(
    language, word, tmp_path, monkeypatch
):
    dictionary = compile_reading_dictionary(tmp_path / "dictionary") if language == "ja" else None
    service, surface, timeline = ReadingService(), Surface(), Timeline()
    service.configure(enabled=frozenset({language}), dictionary_path=dictionary)
    presenter = OverlayPresenter(
        OverlayCalibration(),
        reading_service=service,
        bridge=surface,
        clock=timeline.clock,
        sleep=timeline.sleep,
    )
    text = "One two three four five six seven eight nine. " * 3 + word
    calls = []
    original = ReadingConverter.convert

    def convert(converter, text, runs):
        calls.append(text)
        return original(converter, text, runs)

    monkeypatch.setattr(ReadingConverter, "convert", convert)
    try:
        await presenter.emit(replace(caption(1, uuid4(), text), target_language=language))
        await timeline.advance(0)
        all_blocks = presenter.snapshot().blocks
        assert len(all_blocks) == 2 and word not in all_blocks[0].primary_text
        assert not all_blocks[0].primary_reading_eligible and all_blocks[0].primary_readings is None
        assert word in all_blocks[1].primary_text and all_blocks[1].primary_reading_eligible
        await until(lambda: presenter.snapshot().blocks[1].primary_readings)
        plain, guided = presenter.snapshot().blocks
        assert plain == all_blocks[0]
        assert [(s.text, s.language) for s in guided.primary_readings.spans if s.reading] == [
            (word, language)
        ]
        assert calls == [text]
    finally:
        await presenter.close()
        await service.aclose()


@pytest.mark.parametrize(
    ("displayed", "hidden", "revision", "expected"),
    [
        ("failed", "ready", 1, False),
        ("failed", "pending", 1, False),
        ("pending", "ready", 1, True),
        ("pending", "ready", 0, False),
        ("ready", "pending", 1, True),
    ],
)
async def test_self_secondary_reservation_follows_only_current_display_target(
    displayed, hidden, revision, expected
):
    service = ReadingService()
    service.configure(enabled=frozenset({"ko"}))
    presenter = OverlayPresenter(OverlayCalibration(), reading_service=service)
    owner, _, _, configuration = make_owner(
        configuration=TranslationRuntimeConfig(
            target_language="en", self_target_languages=("en", "ja")
        ),
        overlay=presenter,
    )
    uid = uuid4()
    targets = tuple(
        SelfTurnTargetPresentation(
            lang,
            rev,
            status,
            Translation(uid, text, target_language=lang) if status == "ready" else None,
        )
        for lang, rev, status, text in (
            ("en", revision, displayed, "English"),
            ("ja", 1, hidden, "東京"),
        )
    )
    snapshot = SelfTurnPresentation(
        uid,
        1,
        1,
        1,
        1,
        "같이",
        "ko",
        True,
        "active" if "pending" in (displayed, hidden) else "failed",
        targets,
        0,
        ReadingContext("explicit", "ko"),
    )
    try:
        await owner.project_self_turn(snapshot, configuration.snapshot(), source="Mic")
        await until(lambda: presenter.snapshot().blocks)
        block = presenter.snapshot().blocks[0]
        assert block.primary_text == "같이" and block.primary_reading_eligible
        assert block.secondary_text == ("English" if displayed == "ready" else "")
        assert block.secondary_enabled is expected
    finally:
        await owner.output_runtime.close()
        await presenter.close()
        await service.aclose()


async def test_unrelated_toggle_preserves_pending_and_evicted_results_across_surfaces(monkeypatch):
    import threading

    service, history, timeline = ReadingService(cache_size=1), ConversationHistory(), Timeline()
    service.configure(enabled=frozenset({"ko"}))

    class Dashboard(RecordingDashboardDestination):
        def __init__(self):
            super().__init__()
            self.patches = []

        def apply_caption_reading(self, update):
            self.patches.append(update)

    dashboard = Dashboard()
    bridge = UIEventBridge(
        event_queue=asyncio.Queue(),
        dashboard_destination=dashboard,
        history_destination=AppHistoryEventDestination(None, history),
        reading_service=service,
    )
    presenter = OverlayPresenter(
        OverlayCalibration(), reading_service=service, clock=timeline.clock, sleep=timeline.sleep
    )
    ko = ReadingContext("explicit", "ko")
    uid = uuid4()
    calls, notifications = [], []
    release = threading.Event()
    original = ReadingConverter.convert

    def convert(converter, text, runs):
        calls.append(text)
        if text == "같이":
            assert release.wait(3)
        return original(converter, text, runs)

    monkeypatch.setattr(ReadingConverter, "convert", convert)
    history.observe_records(lambda: notifications.append(history.conversation_records))

    def append(text, context=ko):
        history.append_conversation_record(
            source="Mic",
            channel="self",
            utterance_id=str(uuid4()),
            source_text=text,
            translated_text=None,
            reading_context=context,
        )

    try:
        append("같이")
        await presenter.emit(caption(1, uid, "같이"))
        await bridge._handle_event(
            UIEvent(
                type=UIEventType.TRANSCRIPT_FINAL,
                payload=Transcript(uid, "같이", True, reading_context=ko),
            )
        )
        await until(lambda: calls == ["같이"])
        service.configure(enabled=frozenset({"ko", "ja"}))
        bridge.refresh_readings()
        await presenter.refresh_readings()
        release.set()
        await until(
            lambda: history.conversation_records[0].source_readings
            and dashboard.patches
            and presenter.snapshot().blocks[0].primary_readings
        )
        assert (
            len(dashboard.patches) == 1
            and dashboard.patches[0].annotation.spans[0].reading == "gachi"
        )
        append("한글")
        append("먹는")
        mixed = "같이 银行"
        append(
            mixed,
            ReadingContext(
                language_runs=(FinalLanguageRun("같이 ", "ko"), FinalLanguageRun("银行", "zh"))
            ),
        )
        await until(
            lambda: all(row.source_readings is not None for row in history.conversation_records)
        )
        assert calls.count("같이") == 1 and len(calls) == 4
        assert service.lookup("같이", ko) is None
        rows = history.conversation_records
        scene = presenter.snapshot()
        calls.clear()
        notifications.clear()
        service.configure(enabled=frozenset({"ko", "zh"}))
        bridge.refresh_readings()
        await presenter.refresh_readings()
        assert presenter.snapshot() is scene and len(dashboard.patches) == 1
        assert notifications and notifications[0][-1].source_readings is None
        await until(lambda: history.conversation_records[-1].source_readings is not None)
        assert all(
            all(old is new for old, new in zip(rows[:3], update[:3], strict=True))
            for update in notifications
        )
        assert calls == [mixed]
        assert {
            s.language for s in history.conversation_records[-1].source_readings.spans if s.reading
        } == {"ko", "zh"}
        service.configure(enabled=frozenset())
        bridge.refresh_readings()
        await presenter.refresh_readings()
        assert dashboard.patches[-1].annotation is None and not dashboard.patches[-1].eligible
        assert not presenter.snapshot().blocks[0].primary_reading_eligible
        assert all(
            not row.source_reading_eligible and row.source_readings is None
            for row in history.conversation_records
        )
    finally:
        release.set()
        bridge.close()
        await presenter.close()
        await service.aclose()


async def test_dictionary_withdrawal_and_replacement_invalidates_only_japanese_rows(tmp_path):
    old = compile_reading_dictionary(tmp_path / "old")
    new = compile_reading_dictionary(tmp_path / "new", today_kana="コンニチ")
    service, history = ReadingService(cache_size=1), ConversationHistory()
    service.configure(enabled=frozenset({"ko", "ja"}), dictionary_path=old)
    history.bind_readings(service)
    try:
        for word, lang in (("같이", "ko"), ("今日", "ja")):
            history.append_conversation_record(
                source="Mic",
                channel="self",
                utterance_id=str(uuid4()),
                source_text=word,
                translated_text=None,
                reading_context=ReadingContext("explicit", lang),
            )
        await until(
            lambda: all(row.source_readings is not None for row in history.conversation_records)
        )
        ko, ja = history.conversation_records
        assert ja.source_readings.spans[0].reading == "きょう"
        for path in (None, new):
            service.configure(enabled=frozenset({"ko", "ja"}), dictionary_path=path)
            history.refresh_readings()
            current_ko, current_ja = history.conversation_records
            assert current_ko is ko and current_ja.source_text == "今日"
            assert current_ja.source_reading_eligible and current_ja.source_readings is None
        await until(lambda: history.conversation_records[1].source_readings is not None)
        assert history.conversation_records[1].source_readings.spans[0].reading == "こんにち"
    finally:
        history.bind_readings(None)
        await service.aclose()


@pytest.mark.parametrize("enabled", [{"ja"}, {"ko"}, {"zh"}, set()])
async def test_first_managed_caption_and_history_notification_include_selected_role_eligibility(
    enabled,
):
    class Dashboard:
        def __init__(self):
            self.base = []
            self.patches = []

        def set_self_turn(self, snapshot, *, source_reading_eligible, translation_reading_eligible):
            self.base.append(
                (snapshot.source_text, source_reading_eligible, translation_reading_eligible)
            )

        def apply_caption_reading(self, update):
            self.patches.append(update)

    class SelectiveReadings(HeldReadings):
        def eligible(self, text, context):
            return self.enabled and (context.target_language or context.source_language) in enabled

    service, dashboard, history, uid = (
        SelectiveReadings(),
        Dashboard(),
        ConversationHistory(),
        uuid4(),
    )
    notifications = []
    history.observe_records(lambda: notifications.append(history.conversation_records))
    bridge = UIEventBridge(
        event_queue=asyncio.Queue(),
        dashboard_destination=AppDashboardEventDestination(dashboard),
        history_destination=AppHistoryEventDestination(None, history),
        reading_service=service,
    )
    first = SelfTurnPresentation(
        uid,
        0,
        0,
        1,
        1,
        "東京",
        "en",
        True,
        "complete",
        tuple(
            SelfTurnTargetPresentation(
                lang,
                1,
                "ready",
                Translation(uid, text, target_language="en", reading_target_language=lang),
            )
            for lang, text in (("ko", "학생"), ("zh", "学校"))
        ),
        0,
        ReadingContext("explicit", "ja"),
    )
    try:
        await bridge._handle_event(UIEvent(type=UIEventType.SELF_TURN_UPDATED, payload=first))
        assert dashboard.base == [("東京", "ja" in enabled, "ko" in enabled)]
        assert not dashboard.patches
        assert len(notifications) == 1
        rows = notifications[0]
        assert [
            (row.source_reading_eligible, row.translation_reading_eligible) for row in rows
        ] == [("ja" in enabled, "ko" in enabled), ("ja" in enabled, "zh" in enabled)]
        assert all(row.source_readings is None and row.translation_readings is None for row in rows)
        if not enabled:
            assert not service.pending
        service.enabled = False
        service.generation += 1
        bridge.refresh_readings()
        assert not any(
            row.source_reading_eligible or row.translation_reading_eligible
            for row in history.conversation_records
        )
        assert not any(
            update.eligible or update.annotation is not None for update in dashboard.patches
        )
        assert len(dashboard.base) == 1
    finally:
        bridge.close()


@pytest.mark.parametrize("expected", [False, True])
async def test_blank_secondary_uses_retained_turn_expectation_despite_global_toggle(expected):
    service, surface, timeline = HeldReadings(), Surface(), Timeline()
    uid = uuid4()
    presenter = OverlayPresenter(
        OverlayCalibration(),
        bridge=surface,
        clock=timeline.clock,
        sleep=timeline.sleep,
        reading_service=service,
    )
    try:
        await presenter.emit(
            SelfTranscriptFinal(
                event_id="source",
                seq=1,
                utterance_id=uid,
                channel="self",
                created_at=0,
                text="学生",
                source_language="ja",
                target_language="ko",
                reading_context=ReadingContext("explicit", "ja"),
                translation_expected=expected,
            )
        )
        assert presenter.snapshot().blocks[0].primary_reading_eligible
        await presenter.update_translation_enabled(False)
        assert presenter.snapshot().blocks[0].secondary_enabled is expected
        await presenter.emit(
            TranslationFinal(
                event_id="target",
                seq=2,
                utterance_id=uid,
                channel="self",
                created_at=0,
                text="학생",
                source_language="ja",
                target_language="ko",
            )
        )
        block = presenter.snapshot().blocks[0]
        assert block.secondary_enabled and block.secondary_text == "학생"
    finally:
        await presenter.close()


@pytest.mark.parametrize(
    ("context", "source_eligible"),
    [
        (None, False),
        (ReadingContext("multilingual", "ja"), False),
        (ReadingContext("explicit", "zh"), True),
        (ReadingContext(detected_language="zh"), True),
        (ReadingContext(language_runs=(FinalLanguageRun("東京", "zh"),)), True),
    ],
)
async def test_shared_remote_han_rejects_display_only_label_but_keeps_qualified_context_and_target(
    context, source_eligible
):
    reader, timeline = ReadingService(), Timeline()
    reader.configure(enabled=frozenset({"ko", "zh"}))
    presenter = OverlayPresenter(
        OverlayCalibration(), clock=timeline.clock, sleep=timeline.sleep, reading_service=reader
    )
    router = OutputRouter(subtitle_overlay=SubtitleOverlayOutputAdapter(presenter))
    uid = uuid4()
    try:
        await presenter.emit(
            SelfTranscriptFinal(
                event_id="mic",
                seq=1,
                utterance_id=uuid4(),
                channel="self",
                created_at=0,
                text="上海",
                source_language="zh",
                target_language="en",
                reading_context=ReadingContext("explicit", "zh"),
            )
        )
        publication = PeerSubtitlePublication(str(uid), "東京", "학생", "zh", "ko", True, {})
        (decision,) = await router.publish_peer_subtitle(
            replace(publication, reading_context=context) if context is not None else publication
        )
        assert decision.decision == "published"
        remote = next(block for block in presenter.snapshot().blocks if block.channel == "peer")
        assert remote.primary_text == "학생" and remote.primary_reading_eligible
        assert remote.secondary_text == "東京" and remote.secondary_language == "zh"
        assert remote.secondary_reading_eligible is source_eligible
    finally:
        await presenter.close()
        await reader.aclose()


async def test_corrected_source_and_retired_generation_reject_late_guides_at_original_expiry():
    timeline, surface, service = Timeline(), Surface(), HeldReadings()
    presenter = OverlayPresenter(
        OverlayCalibration(),
        clock=timeline.clock,
        sleep=timeline.sleep,
        bridge=surface,
        reading_service=service,
        native_retry_enabled=True,
    )
    uid = uuid4()
    event = caption(1, uid, "School", source="学生")
    try:
        await presenter.register_peer_caption(event, publication_generation=1)
        obsolete = next(cb for text, _, cb in service.pending if text == "学生")
        await timeline.advance(1)
        receipt = await presenter.register_peer_caption(
            caption(2, uid, "School", source="学校", revision=2), publication_generation=1
        )
        corrected = surface.snapshots[-1]
        (block,) = corrected.blocks
        assert block.secondary_text == "学校" and block.secondary_reading_eligible
        assert surface.expirations[block.id] == 9
        obsolete(ruby("学生", "がくせい"))
        await timeline.advance(0)
        assert surface.snapshots[-1] is corrected

        retired = next(cb for text, _, cb in service.pending if text == "学校")
        presenter.retire_peer_generation(1)
        retired(ruby("学校", "がっこう"))
        await timeline.advance(0)
        (base,) = surface.snapshots[-1].blocks
        assert base.secondary_text == "学校" and base.secondary_readings is None
        assert surface.expirations[block.id] == 9
        assert presenter.application_receipt(receipt.publication_id) is receipt
        assert (
            surface.snapshots[-1].native_quiet_tail_episodes == corrected.native_quiet_tail_episodes
        )

        timeline.clock.advance(8)
        rejected = await presenter.register_peer_caption(
            caption(3, uid, "School", source="学生", revision=3), publication_generation=1
        )
        assert rejected.cause == "publication_revoked"
        assert surface.snapshots[-1].blocks == []
        retired(ruby("学校", "がっこう"))
        await timeline.advance(0)
        assert presenter.snapshot().blocks == []

        fresh = uuid4()
        await presenter.register_peer_caption(
            caption(4, fresh, "School", source="学校"), publication_generation=2
        )
        ready = next(cb for text, _, cb in reversed(service.pending) if text == "学校")
        ready(ruby("学校", "がっこう"))
        await timeline.advance(0)
        (current,) = surface.snapshots[-1].blocks
        assert current.id == f"peer:{fresh}"
        assert current.secondary_readings == ruby("学校", "がっこう")
    finally:
        await presenter.close()


async def test_empty_secondary_reservation_changes_without_extending_source_lifetime():
    timeline, surface, service = Timeline(), Surface(), HeldReadings()
    service.enabled = False
    presenter = OverlayPresenter(
        OverlayCalibration(),
        clock=timeline.clock,
        sleep=timeline.sleep,
        bridge=surface,
        native_retry_enabled=True,
        reading_service=service,
    )
    uid = uuid4()
    source = SelfActiveUpdate(
        event_id="source",
        seq=1,
        utterance_id=uid,
        channel="self",
        created_at=0,
        occupant_key=f"self:{uid}",
        text="学校",
        caption_revision=1,
        caption_source_closed=True,
        translation_expected=False,
        reading_context=ReadingContext("explicit", "ja"),
    )
    try:
        await presenter.emit(source)
        (base,) = surface.snapshots[-1].blocks
        assert base.secondary_enabled and not base.primary_reading_eligible
        deadline = surface.expirations[base.id]
        await timeline.advance(1)
        service.enabled = True
        service.generation += 1
        await presenter.emit(caption(2, uuid4(), "neighbor"))
        visible = next(b for b in surface.snapshots[-1].blocks if b.id == base.id)
        assert visible.primary_reading_eligible and not visible.secondary_enabled
        assert surface.expirations[base.id] == deadline

        await timeline.advance(1)
        before = surface.snapshots[-1]
        await presenter.emit(
            replace(
                source, event_id="pending", seq=3, caption_revision=2, translation_expected=True
            )
        )
        await timeline.advance(0)
        scene = surface.snapshots[-1]
        reserved = next(b for b in scene.blocks if b.id == base.id)
        assert reserved.secondary_enabled and not reserved.secondary_text
        assert reserved.primary_text == "学校" and reserved.appearance_seq == base.appearance_seq
        assert scene.native_quiet_tail_episodes == before.native_quiet_tail_episodes
        assert surface.expirations[base.id] == deadline
        await timeline.advance(deadline - timeline.clock.now())
        assert all(b.id != base.id for b in surface.snapshots[-1].blocks)
    finally:
        await presenter.close()
