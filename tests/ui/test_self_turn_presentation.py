from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from puripuly_heart.core.conversation_history import ConversationHistory, ConversationHistoryModel
from puripuly_heart.core.runtime_logging import RuntimeLoggingSinks, SessionRuntimeLoggingService
from puripuly_heart.core.vad.gating import SpeechEnd
from puripuly_heart.domain.events import (
    SelfTurnPresentation,
    SelfTurnTargetPresentation,
    STTFinalEvent,
    UIEvent,
    UIEventType,
)
from puripuly_heart.domain.models import FinalLanguageRun, Transcript, Translation
from puripuly_heart.ui.event_projection import EventProjectionService
from puripuly_heart.ui.i18n import get_locale, set_locale
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.views.dashboard import DashboardView
from tests.helpers.self_turn_presentation import (
    ControlledSourceOverlay,
    OwnerPresentation,
    eventually,
    independent_recognition,
)


def draft(*, order=1, generation=1, targets=("en",)):
    return SelfTurnPresentation(
        utterance_id=uuid4(),
        turn_generation=generation,
        turn_order=order,
        revision=1,
        source_revision=1,
        source_text="最初",
        source_language="ja",
        source_closed=False,
        status="active",
        targets=tuple(SelfTurnTargetPresentation(language, 1, "pending") for language in targets),
        created_at=0.0,
    )


def ready(snapshot, text="first", *, target_index=0):
    targets = list(snapshot.targets)
    target = targets[target_index]
    targets[target_index] = replace(
        target,
        source_revision=snapshot.source_revision,
        status="ready",
        translation=Translation(
            snapshot.utterance_id,
            text,
            source_text=snapshot.source_text,
            source_language=snapshot.source_language,
            target_language=target.target_language,
        ),
    )
    return replace(snapshot, revision=snapshot.revision + 1, targets=tuple(targets))


@pytest.fixture
def presentation():
    locale = get_locale()
    set_locale("en")
    dashboard = DashboardView()
    logs = ConversationHistory()
    root = logging.Logger(f"self-turn-root-{uuid4()}")
    session = logging.Logger(f"self-turn-session-{uuid4()}")
    session.propagate = False
    stream = io.StringIO()
    runtime = SessionRuntimeLoggingService(
        root_logger=root,
        session_logger=session,
        sinks=RuntimeLoggingSinks(
            stream_handler=logging.StreamHandler(stream),
            file_handler=logging.NullHandler(),
            log_file=Path("synthetic-self-turn.log"),
        ),
    )
    host = SimpleNamespace(view_dashboard=dashboard, conversation_history=logs)
    adapter = FletUiPresentationAdapter(host)
    adapter.bind_conversation_history(runtime)
    bridge = adapter.create_ui_event_bridge(
        event_queue=asyncio.Queue(maxsize=4), runtime_logging=runtime
    )
    yield SimpleNamespace(dashboard=dashboard, logs=logs, runtime=runtime, bridge=bridge)
    bridge.close()
    runtime.close()
    set_locale(locale)


async def publish(presentation, snapshot, *, authority=None):
    await presentation.bridge._handle_event(
        UIEvent(
            UIEventType.SELF_TURN_UPDATED,
            utterance_id=snapshot.utterance_id,
            payload=snapshot,
            source="Mic",
            delivery_authority=authority,
        )
    )


def accept(presentation, snapshot):
    target = snapshot.targets[0]
    presentation.runtime.record_conversation_observation(
        utterance_id=str(snapshot.utterance_id),
        speaker_channel="self",
        transcript_text=snapshot.source_text,
        translation_text=target.translation.text if target.translation else None,
        source_language=snapshot.source_language,
        target_language=target.target_language,
        metadata={"source": "Mic", "target_index": 0, "disposition": "translated"},
    )


@pytest.mark.asyncio
async def test_one_visible_turn_progresses_without_final_translation_flicker(
    presentation, monkeypatch
):
    card = presentation.dashboard.display_card
    observed = []
    sync = card._sync_display

    def appearance():
        text = card._display_text
        return (
            text.value,
            text.font_family,
            text.style.letter_spacing,
            text.size,
            text.max_lines,
            text.color,
            text.weight,
        )

    def capture(*args, **kwargs):
        result = sync(*args, **kwargs)
        observed.append(appearance())
        return result

    monkeypatch.setattr(card, "_sync_display", capture)
    source = draft()
    await publish(presentation, source)
    assert card._display_text.value == "最初"
    first = ready(source)
    await publish(presentation, first)
    assert card._display_text.value == "first"
    row = presentation.logs.conversation_records[0]
    timestamp = row.timestamp_label
    assert not row.accepted
    assert len(presentation.runtime._conversation_record_keys) == 0
    extended = replace(first, revision=3, source_revision=2, source_text="最初の続き")
    await publish(presentation, extended)
    assert card._display_text.value == "最初の続き"
    assert presentation.logs.conversation_records[0].translation_source_revision == 1
    assert presentation.logs.conversation_records[0].source_revision == 2
    second = ready(extended, "extended translation")
    await publish(presentation, second)
    assert card._display_text.value == "extended translation"
    translated_appearance = appearance()
    observed.clear()
    sealed = replace(second, revision=5, source_closed=True)
    await publish(presentation, sealed)
    assert card._display_text.value == "extended translation"
    final = replace(sealed, revision=6, status="complete")
    accept(presentation, final)
    accept(presentation, final)
    await publish(presentation, final)
    assert appearance() == translated_appearance
    assert all(state == translated_appearance for state in observed)
    assert presentation.dashboard._self_turn_snapshot == final
    assert len(presentation.logs.conversation_records) == 1
    record = presentation.logs.conversation_records[0]
    assert record.timestamp_label == timestamp
    assert record.accepted and record.turn_status == "complete"
    assert record.translated_text == "extended translation"
    assert len(presentation.runtime._conversation_record_keys) == 1


@pytest.mark.asyncio
async def test_old_final_only_updates_own_row_and_legacy_events_cannot_regress_managed_turn(
    presentation,
):
    old = ready(draft())
    await publish(presentation, old)
    successor = ready(draft(order=2), "successor")
    await publish(presentation, successor)
    final = replace(old, revision=3, source_closed=True, status="complete")
    accept(presentation, final)
    await publish(presentation, final)
    assert presentation.dashboard.display_card._display_text.value == "successor"
    assert len(presentation.logs.conversation_records) == 2
    assert presentation.logs.conversation_records[0].turn_status == "complete"
    await presentation.bridge._handle_event(
        UIEvent(
            UIEventType.TRANSCRIPT_FINAL, payload=Transcript(old.utterance_id, "obsolete", True)
        )
    )
    await presentation.bridge._handle_event(
        UIEvent(UIEventType.TRANSLATION_DONE, payload=old.targets[0].translation)
    )
    assert presentation.dashboard.display_card._display_text.value == "successor"
    assert len(presentation.logs.conversation_records) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["cancelled", "failed", "expired"])
@pytest.mark.parametrize("retain_ready_target", [False, True])
async def test_terminal_disposition_fences_revival_and_preserves_valid_partial_success(
    presentation, terminal, retain_ready_target
):
    preview = ready(draft())
    await publish(presentation, preview)
    ended = replace(
        preview,
        revision=3,
        status=terminal,
        targets=(
            (
                preview.targets[0]
                if retain_ready_target
                else replace(preview.targets[0], status=terminal)
            ),
        ),
    )
    await publish(presentation, ended)
    expected = (
        preview.targets[0].translation.text
        if terminal == "failed" and retain_ready_target
        else ended.source_text
    )
    assert presentation.dashboard.display_card._display_text.value == expected
    assert presentation.logs.conversation_records[0].turn_status == terminal
    assert not presentation.logs.conversation_records[0].accepted
    await publish(presentation, replace(preview, revision=4))
    await publish(
        presentation,
        replace(preview, revision=5, source_closed=True, status="complete"),
    )
    assert presentation.logs.conversation_records[0].turn_status == terminal
    assert presentation.dashboard.display_card._display_text.value == expected
    assert len(presentation.runtime._conversation_record_keys) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_status", "primary_source_revision"),
    [("pending", 1), ("failed", 1), ("ready", 0)],
)
async def test_secondary_result_cannot_replace_an_unavailable_current_primary(
    presentation, primary_status, primary_source_revision
):
    source = draft(targets=("en", "ja"))
    translated = ready(ready(source, "primary"), "secondary", target_index=1)
    unavailable = replace(
        translated,
        targets=(
            replace(
                translated.targets[0],
                status=primary_status,
                source_revision=primary_source_revision,
            ),
            translated.targets[1],
        ),
    )
    await publish(presentation, unavailable)
    assert presentation.dashboard.display_card._display_text.value == source.source_text
    assert presentation.logs.conversation_records[1].translated_text == "secondary"
    await publish(presentation, ready(unavailable, "current primary"))
    assert presentation.dashboard.display_card._display_text.value == "current primary"


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted_before_snapshots", [False, True])
async def test_real_dual_target_history_correlates_child_records_without_duplicate_rows(
    presentation, accepted_before_snapshots
):
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime, targets=("en", "ja")
    ) as owner:
        primary = owner.provider.holds[("dual source", "en")] = asyncio.Event()
        secondary = owner.provider.holds[("dual source", "ja")] = asyncio.Event()
        if accepted_before_snapshots:
            owner.delivery_gate.clear()
        source_id = await owner.source("dual source", close=False)
        await eventually(lambda: len(owner.provider.calls) == 1)
        if not accepted_before_snapshots:
            await eventually(lambda: len(presentation.logs.conversation_records) == 2)
            assert not presentation.runtime._conversation_record_keys
            assert [
                record.target_language for record in presentation.logs.conversation_records
            ] == [
                "en",
                "ja",
            ]
            assert all(
                record.disposition == "pending" for record in presentation.logs.conversation_records
            )
        await owner.close_source(source_id)
        await eventually(
            lambda: {call["target_language"] for call in owner.provider.calls} == {"en", "ja"}
        )
        secondary.set()
        if not accepted_before_snapshots:
            await eventually(
                lambda: any(
                    record.target_language == "ja" and record.translated_text == "ja:dual source"
                    for record in presentation.logs.conversation_records
                )
            )
            assert presentation.dashboard.display_card._display_text.value == "dual source"
            await eventually(
                lambda: any("ja:dual source" in message.text for message in owner.chatbox.messages)
            )
            primary_record, secondary_record = presentation.logs.conversation_records
            assert primary_record.disposition == "pending"
            assert secondary_record.translated_text == "ja:dual source"
            assert secondary_record.turn_status == "active"
        primary.set()
        await owner.idle()
        if accepted_before_snapshots:
            assert len(presentation.runtime._conversation_record_keys) == 3
            owner.delivery_gate.set()
        await eventually(
            lambda: len(presentation.logs.conversation_records) == 2
            and all(
                record.turn_status == "complete"
                for record in presentation.logs.conversation_records
            )
        )
        final = next(
            snapshot for snapshot in owner.snapshots.values() if snapshot.status == "complete"
        )
        secondary_id = final.targets[1].translation.utterance_id
        assert secondary_id != final.utterance_id
        assert any(
            key[1] == str(secondary_id) and key[3] == 1 and key[4] == "translation"
            for key in presentation.runtime._conversation_record_keys
        )
        assert len(presentation.runtime._conversation_record_keys) == 3
        assert {record.utterance_id for record in presentation.logs.conversation_records} == {
            str(final.utterance_id)
        }
        assert all(record.accepted for record in presentation.logs.conversation_records)
        assert [record.target_language for record in presentation.logs.conversation_records] == [
            "en",
            "ja",
        ]
        assert [record.translated_text for record in presentation.logs.conversation_records] == [
            "en:dual source",
            "ja:dual source",
        ]
        assert presentation.dashboard.display_card._display_text.value == "en:dual source"
        await eventually(
            lambda: any(
                "en:dual source" in message.text and "ja:dual source" in message.text
                for message in owner.chatbox.messages
            )
        )


class HistoryOnlyAuthority:
    def claim_delivery(self):
        return True

    def claim_presentation(self):
        return False

    def is_current(self):
        return False


@pytest.mark.asyncio
async def test_delivery_authority_retains_history_without_stealing_current_slot(presentation):
    preview = ready(draft())
    await publish(presentation, preview)
    blocked = ready(draft(order=2), "history only")
    await publish(presentation, blocked, authority=HistoryOnlyAuthority())
    assert presentation.dashboard.display_card._display_text.value == "first"
    assert len(presentation.logs.conversation_records) == 2
    assert presentation.logs.conversation_records[1].translated_text == "history only"


@pytest.mark.asyncio
async def test_queue_consumer_applies_newest_revision_after_blocked_delivery(presentation):
    entered = asyncio.Event()
    release = asyncio.Event()
    original = presentation.bridge._handle_event

    async def blocked(event):
        entered.set()
        await release.wait()
        await original(event)

    presentation.bridge._handle_event = blocked
    task = asyncio.create_task(presentation.bridge.run())
    try:
        source = draft()
        queue = presentation.bridge.event_queue
        await queue.put(UIEvent(UIEventType.SELF_TURN_UPDATED, payload=source))
        await entered.wait()
        preview = ready(source)
        final = replace(preview, revision=3, source_closed=True, status="complete")
        await queue.put(UIEvent(UIEventType.SELF_TURN_UPDATED, payload=final))
        await queue.put(UIEvent(UIEventType.SELF_TURN_UPDATED, payload=preview))
        release.set()
        await queue.join()
        assert len(presentation.logs.conversation_records) == 1
        assert presentation.logs.conversation_records[0].turn_status == "complete"
        assert presentation.dashboard.display_card._display_text.value == "first"
    finally:
        presentation.bridge.close()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_generation_revision_fences_and_retention_do_not_reinsert_evicted_turn(presentation):
    presentation.bridge.projection_service = EventProjectionService(max_turns=2)
    presentation.logs._model = ConversationHistoryModel(max_entries=2, cleanup_batch=1)
    old = ready(draft())
    await publish(presentation, old)
    for changed in (
        replace(old, revision=1),
        replace(old, revision=3, source_revision=0),
        replace(old, revision=3, turn_generation=2),
    ):
        await publish(presentation, changed)
    assert len(presentation.logs.conversation_records) == 1
    for order in (2, 3, 4):
        await publish(presentation, ready(draft(order=order), f"turn {order}"))
    assert len(presentation.logs.conversation_records) == 3
    assert all(
        record.utterance_id != str(old.utterance_id)
        for record in presentation.logs.conversation_records
    )
    await publish(presentation, replace(old, revision=100, status="complete"))
    assert len(presentation.logs.conversation_records) == 3
    assert presentation.dashboard.display_card._display_text.value == "turn 4"
    successor = ready(draft(order=1, generation=2), "new generation")
    await publish(presentation, successor)
    assert presentation.dashboard.display_card._display_text.value == "new generation"
    retained_count = len(presentation.logs.conversation_records)
    await publish(presentation, ready(draft(order=5, generation=1), "retired generation"))
    assert len(presentation.logs.conversation_records) == retained_count
    assert presentation.dashboard.display_card._display_text.value == "new generation"


@pytest.mark.asyncio
async def test_unmanaged_final_manual_and_peer_keep_existing_dashboard_and_runtime_log_paths(
    presentation,
):
    for channel, source in (("self", "You"), ("peer", "Listen")):
        utterance_id = uuid4()
        translation = Translation(
            utterance_id, f"{source} translated", target_language="en", channel=channel
        )
        presentation.runtime.record_conversation_observation(
            utterance_id=str(utterance_id),
            speaker_channel=channel,
            transcript_text=f"{source} original",
            translation_text=translation.text,
            source_language="ja",
            target_language="en",
            metadata={"source": source},
        )
        await presentation.bridge._handle_event(
            UIEvent(
                UIEventType.TRANSCRIPT_FINAL,
                payload=Transcript(utterance_id, f"{source} original", True, channel=channel),
                source=source,
            )
        )
        await presentation.bridge._handle_event(
            UIEvent(UIEventType.TRANSLATION_DONE, payload=translation, source=source)
        )
        assert presentation.dashboard.display_card._display_text.value == translation.text
    assert len(presentation.logs.conversation_records) == 2
    assert {record.source for record in presentation.logs.conversation_records} == {"You", "Listen"}


@pytest.mark.asyncio
async def test_source_only_final_and_late_accepted_record_update_one_provisional_row(presentation):
    source = draft()
    await publish(presentation, source)
    final = replace(
        source,
        revision=2,
        source_closed=True,
        status="complete",
        targets=(replace(source.targets[0], status="source_only"),),
    )
    await publish(presentation, final)
    assert presentation.dashboard.display_card._display_text.value == source.source_text
    assert presentation.logs.conversation_records[0].disposition == "source_only"
    assert len(presentation.logs.conversation_records) == 1
    assert not presentation.logs.conversation_records[0].accepted
    accept(presentation, final)
    accept(presentation, final)
    assert len(presentation.logs.conversation_records) == 1
    assert presentation.logs.conversation_records[0].accepted
    assert len(presentation.runtime._conversation_record_keys) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_older_final_first", [False, True])
async def test_manual_owns_dashboard_while_late_speech_final_updates_history(
    presentation, monkeypatch, queue_older_final_first
):
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime
    ) as owner:
        release = owner.provider.holds[("older speech", "en")] = asyncio.Event()
        await owner.source("older speech")
        await eventually(lambda: any(value.source_closed for value in owner.snapshots.values()))
        older_id = next(iter(owner.snapshots))
        applied = []
        original = presentation.dashboard.set_self_turn

        def present(snapshot, **kwargs):
            applied.append((snapshot.utterance_id, snapshot.status))
            original(snapshot, **kwargs)

        monkeypatch.setattr(presentation.dashboard, "set_self_turn", present)
        if queue_older_final_first:
            owner.delivery_gate.clear()
            release.set()
            await owner.idle()
        await owner.harness.self_owner.submit_text("manual", source="You")
        if not queue_older_final_first:
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value == "en:manual"
            )
            release.set()
        await owner.idle()
        owner.delivery_gate.set()
        await eventually(
            lambda: presentation.dashboard.display_card._display_text.value == "en:manual"
            and any(
                record.utterance_id == str(older_id) and record.turn_status == "complete"
                for record in presentation.logs.conversation_records
            )
        )
        assert (older_id, "complete") not in applied
        assert any(
            record.translated_text == "en:older speech"
            for record in presentation.logs.conversation_records
        )
        assert presentation.dashboard.display_card._display_text.value == "en:manual"
        await owner.source("successor speech")
        await owner.idle()
        await eventually(
            lambda: presentation.dashboard.display_card._display_text.value == "en:successor speech"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("targets", [("en",), ("en", "ja")])
@pytest.mark.parametrize("queue_older_source_and_final", [False, True])
async def test_newer_speech_keeps_dashboard_when_older_manual_completes(
    presentation, monkeypatch, targets, queue_older_source_and_final
):
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime, targets=targets
    ) as owner:
        source_applied = []
        translation_applied = []
        original_source = presentation.dashboard.set_display_text
        original_translation = presentation.dashboard.set_display_translation_text

        def present_source(text, **kwargs):
            source_applied.append(text)
            return original_source(text, **kwargs)

        def present_translation(text, **kwargs):
            translation_applied.append(text)
            return original_translation(text, **kwargs)

        monkeypatch.setattr(presentation.dashboard, "set_display_text", present_source)
        monkeypatch.setattr(
            presentation.dashboard, "set_display_translation_text", present_translation
        )
        release = owner.provider.holds[("older manual", "en")] = asyncio.Event()
        if queue_older_source_and_final:
            owner.delivery_gate.clear()
        admission = await owner.harness.self_owner.submit_text("older manual", source="You")
        if queue_older_source_and_final:
            release.set()
            await owner.idle()
        else:
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value == "older manual"
            )
        await owner.source("newer speech")
        if queue_older_source_and_final:
            await owner.idle()
        expected = "en:newer speech"
        if not queue_older_source_and_final:
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value == expected
                and any("en:newer speech" in message.text for message in owner.chatbox.messages)
            )
            release.set()
            await owner.idle()
        owner.delivery_gate.set()
        await eventually(
            lambda: presentation.dashboard.display_card._display_text.value == expected
            and any(
                record.translated_text == "en:older manual"
                for record in presentation.logs.conversation_records
            )
            and any("en:older manual" in message.text for message in owner.chatbox.messages)
        )
        await owner.harness.ui_events.join()
        await eventually(
            lambda: any(value.status == "complete" for value in owner.snapshots.values())
        )
        assert "en:older manual" not in translation_applied
        if queue_older_source_and_final:
            assert "older manual" not in source_applied
        else:
            speech_index = next(
                index
                for index, message in enumerate(owner.chatbox.messages)
                if "en:newer speech" in message.text
            )
            manual_index = next(
                index
                for index, message in enumerate(owner.chatbox.messages)
                if "en:older manual" in message.text
            )
            assert manual_index > speech_index
        manual_messages = [
            message for message in owner.chatbox.messages if "en:older manual" in message.text
        ]
        assert all(not message.self_speech for message in manual_messages)
        manual_records = [
            record
            for record in presentation.logs.conversation_records
            if (record.parent_utterance_id or record.utterance_id) == str(admission.turn_id)
        ]
        assert len(manual_records) == 1 + len(targets)
        assert all(record.accepted for record in manual_records)
        assert (
            sum(
                record.translated_text == "en:older manual"
                for record in presentation.logs.conversation_records
            )
            == 1
        )
        assert len(presentation.logs.conversation_records) == 1 + 2 * len(targets)
        assert len(presentation.runtime._conversation_record_keys) == 2 * (1 + len(targets))
        await owner.harness.self_owner.submit_text("future manual", source="You")
        await owner.idle()
        await eventually(
            lambda: presentation.dashboard.display_card._display_text.value == "en:future manual"
        )


@pytest.mark.asyncio
async def test_queued_new_manual_source_survives_its_own_admission(presentation):
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime
    ) as owner:
        await owner.source("prior speech")
        await owner.idle()
        await eventually(
            lambda: presentation.dashboard.display_card._display_text.value == "en:prior speech"
        )
        owner.delivery_gate.clear()
        release = owner.provider.holds[("queued manual", "en")] = asyncio.Event()
        await owner.harness.self_owner.submit_text("queued manual", source="You")
        await eventually(
            lambda: any(call["text"] == "queued manual" for call in owner.provider.calls)
        )
        owner.delivery_gate.set()
        await eventually(
            lambda: presentation.dashboard.display_card._display_text.value == "queued manual"
        )
        release.set()
        await owner.idle()
        await eventually(
            lambda: presentation.dashboard.display_card._display_text.value == "en:queued manual"
        )
        assert (
            sum(
                record.translated_text == "en:queued manual"
                for record in presentation.logs.conversation_records
            )
            == 1
        )


@pytest.mark.asyncio
async def test_pending_manual_source_rejects_old_completion_before_its_admission(presentation):
    overlay = ControlledSourceOverlay("pending manual")
    pending = None
    async with OwnerPresentation(
        presentation.dashboard,
        presentation.logs,
        presentation.runtime,
        source_overlay=overlay,
    ) as owner:
        try:
            old_release = owner.provider.holds[("older manual", "en")] = asyncio.Event()
            await owner.harness.self_owner.submit_text("older manual", source="You")
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value == "older manual"
            )
            pending = asyncio.create_task(
                owner.harness.self_owner.submit_text("pending manual", source="You")
            )
            await asyncio.wait_for(overlay.started.wait(), timeout=3)
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value == "pending manual"
            )
            assert not pending.done()
            assert not any(call["text"] == "pending manual" for call in owner.provider.calls)
            old_release.set()
            await owner.idle()
            await owner.harness.ui_events.join()
            assert presentation.dashboard.display_card._display_text.value == "pending manual"
            assert any(
                record.translated_text == "en:older manual"
                for record in presentation.logs.conversation_records
            )
            assert any("en:older manual" in message.text for message in owner.chatbox.messages)
            assert not pending.done()
            overlay.release.set()
            await pending
            await owner.idle()
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value
                == "en:pending manual"
            )
            assert len(presentation.runtime._conversation_record_keys) == 4
            assert len(presentation.logs.conversation_records) == 4
            await owner.source("future speech")
            await owner.idle()
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value
                == "en:future speech"
            )
        finally:
            overlay.release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_real_secondary_fallback_failure_keeps_primary_and_failed_conversation(presentation):
    async with OwnerPresentation(
        presentation.dashboard,
        presentation.logs,
        presentation.runtime,
        targets=("en", "ja"),
        finalize_wait_ms=50,
    ) as owner:
        owner.provider.failures.add(("partial source", "ja"))
        source_id = await owner.source("partial source", close=False)
        await eventually(
            lambda: "en:partial source" in presentation.dashboard.display_card._display_text.value
        )
        assert not presentation.runtime._conversation_record_keys
        assert all(
            record.turn_status == "active" for record in presentation.logs.conversation_records
        )
        await owner.close_source(source_id)
        await owner.idle()
        await eventually(
            lambda: any(snapshot.status == "failed" for snapshot in owner.snapshots.values())
        )
        final = next(
            snapshot for snapshot in owner.snapshots.values() if snapshot.status == "failed"
        )
        assert [(target.target_language, target.status) for target in final.targets] == [
            ("en", "ready"),
            ("ja", "failed"),
        ]
        assert sum(call["target_language"] == "ja" for call in owner.provider.calls) == 2
        assert "en:partial source" in presentation.dashboard.display_card._display_text.value
        assert len(presentation.logs.conversation_records) == 2
        primary, secondary = presentation.logs.conversation_records
        assert (primary.target_language, primary.translated_text, primary.disposition) == (
            "en",
            "en:partial source",
            "ready",
        )
        assert primary.translation_source_revision == primary.source_revision
        assert (secondary.target_language, secondary.disposition) == ("ja", "failed")
        assert all(
            record.turn_status == "failed" for record in presentation.logs.conversation_records
        )


@pytest.mark.asyncio
async def test_delayed_segmented_child_source_keeps_newer_managed_dashboard(
    presentation, monkeypatch
):
    overlay = ControlledSourceOverlay("first ")
    pending = None
    async with OwnerPresentation(
        presentation.dashboard,
        presentation.logs,
        presentation.runtime,
        source_overlay=overlay,
    ) as owner:
        try:
            unit, parent = independent_recognition((("first ", "en"), ("second", "ja")))
            pending = asyncio.create_task(owner.harness.self_owner.handle_recognition_unit(unit))
            await asyncio.wait_for(overlay.started.wait(), timeout=3)
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value.strip() == "first"
            )
            assert not pending.done()
            assert owner.harness.self_owner.merge_buffer is None
            applied_sources = []
            original = presentation.dashboard.set_display_text

            def present_source(text, **kwargs):
                applied_sources.append(text)
                return original(text, **kwargs)

            monkeypatch.setattr(presentation.dashboard, "set_display_text", present_source)
            await owner.source("newer managed")
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value
                == "en:newer managed"
                and any(value.status == "complete" for value in owner.snapshots.values())
            )
            overlay.release.set()
            await pending
            pending = None
            await owner.idle()
            await owner.harness.ui_events.join()
            assert not applied_sources
            assert presentation.dashboard.display_card._display_text.value == "en:newer managed"
            records = [
                record
                for record in presentation.logs.conversation_records
                if (record.parent_utterance_id or record.utterance_id) == str(parent)
            ]
            assert len(records) == 4
            assert all(record.accepted for record in records)
            translations = [record for record in records if record.translated_text is not None]
            assert len({record.utterance_id for record in translations}) == 2
            assert all(record.utterance_id != str(parent) for record in translations)
            assert sorted(record.translated_text for record in translations) == [
                "en:first",
                "en:second",
            ]
            assert len(presentation.runtime._conversation_record_keys) == 6
            assert parent not in owner.snapshots
            assert len(owner.snapshots) == 1
            for text in ("first", "second", "newer managed"):
                assert sum(call["text"].strip() == text for call in owner.provider.calls) == 1
            future, future_parent = independent_recognition(
                (("future first ", "en"), ("future second", "ja"))
            )
            await owner.harness.self_owner.handle_recognition_unit(future)
            await owner.idle()
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value
                == "en:future second"
            )
            assert future_parent not in owner.snapshots
            for text in ("en:future first", "en:future second"):
                assert (
                    sum(
                        record.translated_text == text
                        for record in presentation.logs.conversation_records
                    )
                    == 1
                )
            await owner.source("future managed")
            await owner.idle()
            await eventually(
                lambda: presentation.dashboard.display_card._display_text.value
                == "en:future managed"
            )
        finally:
            overlay.release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_current_manual_result_replaces_speech_after_source_delivery_timeout(
    presentation,
):
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime
    ) as owner:
        old_release = owner.provider.holds[("old speech", "en")] = asyncio.Event()
        await owner.source("old speech")
        card = presentation.dashboard.display_card
        card._input_field.value = "unsubmitted draft"
        await eventually(
            lambda: card._display_text.value == "old speech"
            and any(snapshot.source_closed for snapshot in owner.snapshots.values())
        )
        previous_timeout = await owner.fill_ui_queue_for_source_timeout()
        manual_release = owner.provider.holds[("manual after dropped source", "en")] = (
            asyncio.Event()
        )
        admission = await owner.harness.self_owner.submit_text(
            "manual after dropped source", source="You"
        )
        writer = owner.harness.output_projection.ui_messages
        await asyncio.wait_for(writer.wait_for_idle(), timeout=3)
        writer.write_timeout_s = previous_timeout
        receipts = [
            decision
            for decision in owner.harness.output_runtime.routing_decisions
            if decision.metadata.get("parent_utterance_id") == str(admission.turn_id)
            and decision.metadata.get("event_type") == UIEventType.TRANSCRIPT_FINAL.value
        ]
        timeouts = [
            decision for decision in receipts if decision.reason == "destination_write_timeout"
        ]
        assert len(timeouts) == 1
        assert timeouts[0].metadata["accepted_handoff"] is False
        assert timeouts[0].metadata["ui_queue_submitted"] is False
        assert not any(decision.metadata["ui_queue_submitted"] for decision in receipts)
        owner.delivery_gate.set()
        await owner.harness.ui_events.join()
        assert card._display_text.value == "old speech"
        assert not old_release.is_set()
        manual_release.set()
        await eventually(
            lambda: card._display_text.value == "en:manual after dropped source"
            and len(presentation.runtime._conversation_record_keys) == 2
            and any(
                "en:manual after dropped source" in message.text
                for message in owner.chatbox.messages
            )
        )
        assert not old_release.is_set()
        assert card._input_field.value == "unsubmitted draft"
        assert (
            sum(
                record.translated_text == "en:manual after dropped source"
                for record in presentation.logs.conversation_records
            )
            == 1
        )
        assert len(presentation.logs.conversation_records) == 3
        assert (
            sum(call["text"] == "manual after dropped source" for call in owner.provider.calls) == 1
        )
        manual_messages = [
            message
            for message in owner.chatbox.messages
            if "en:manual after dropped source" in message.text
        ]
        assert len(manual_messages) == 1
        assert not manual_messages[0].self_speech
        await owner.source("pressure successor")
        await eventually(
            lambda: card._display_text.value == "en:pressure successor"
            and any(
                snapshot.source_text == "pressure successor" and snapshot.status == "complete"
                for snapshot in owner.snapshots.values()
            )
        )
        old_release.set()
        await owner.idle()
        await owner.harness.ui_events.join()
        assert card._display_text.value == "en:pressure successor"
        assert card._input_field.value == "unsubmitted draft"
        assert (
            sum(
                record.translated_text == "en:manual after dropped source"
                for record in presentation.logs.conversation_records
            )
            == 1
        )
        assert (
            sum(
                "en:manual after dropped source" in message.text
                for message in owner.chatbox.messages
            )
            == 1
        )
        assert len(presentation.runtime._conversation_record_keys) == 6
        assert not any(
            decision.metadata.get("parent_utterance_id") == str(admission.turn_id)
            and decision.metadata.get("event_type") == UIEventType.TRANSCRIPT_FINAL.value
            and decision.metadata["ui_queue_submitted"]
            for decision in owner.harness.output_runtime.routing_decisions
        )


@pytest.mark.asyncio
async def test_mixed_speech_history_contains_one_full_utterance(presentation):
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime
    ) as owner:
        configuration = owner.harness.configuration
        configuration.replace(replace(configuration.snapshot().value, self_source_mode="auto"))
        source_id = uuid4()
        text = "Hello. 안녕"
        translated = f"en:{text}"
        await owner.harness.self_owner.handle_stt_event(
            STTFinalEvent(
                source_id,
                Transcript(
                    source_id,
                    text,
                    True,
                    final_language_runs=(
                        FinalLanguageRun("Hello. ", "en"),
                        FinalLanguageRun("안녕", "ko"),
                    ),
                ),
            )
        )
        await eventually(
            lambda: any(
                record.translated_text == translated
                for record in presentation.logs.conversation_records
            )
        )
        owner.delivery_gate.clear()
        await owner.close_source(source_id)
        await owner.idle()

        (accepted,) = presentation.logs.conversation_records
        assert (accepted.source_text, accepted.translated_text) == (text, translated)
        assert accepted.accepted
        assert accepted.source_language == "fr"

        owner.delivery_gate.set()
        await eventually(
            lambda: any(snapshot.status == "complete" for snapshot in owner.snapshots.values())
        )
        (final,) = presentation.logs.conversation_records
        assert (final.source_text, final.translated_text, final.turn_status) == (
            text,
            translated,
            "complete",
        )
        assert [(call["text"], call["target_language"]) for call in owner.provider.calls] == [
            (text, "en")
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_mode", "detected_language"),
    [("manual", None), ("auto", "en"), ("auto", None)],
)
async def test_source_only_speech_and_manual_history_keep_source_language(
    presentation, source_mode, detected_language
):
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime
    ) as owner:
        configuration = owner.harness.configuration
        configuration.replace(
            replace(
                configuration.snapshot().value,
                translation_enabled=False,
                source_language="ko",
                self_source_mode=source_mode,
            )
        )
        source_id = uuid4()
        runs = (FinalLanguageRun("source only", detected_language),) if detected_language else ()
        await owner.harness.self_owner.handle_stt_event(
            STTFinalEvent(
                source_id, Transcript(source_id, "source only", True, final_language_runs=runs)
            )
        )
        await owner.harness.self_owner.handle_vad_event(SpeechEnd(source_id))
        await owner.idle()
        await eventually(
            lambda: len(presentation.logs.conversation_records) == 1
            and presentation.logs.conversation_records[0].turn_status == "complete"
        )
        managed = presentation.logs.conversation_records[0]
        assert (managed.source, managed.source_language, managed.source_text) == (
            "Mic",
            "ko",
            "source only",
        )
        assert managed.translated_text is None
        assert presentation.dashboard._self_turn_snapshot.source_language == "ko"
        await owner.harness.self_owner.submit_text("안녕하세요", source="You")
        await owner.idle()
        await eventually(lambda: len(presentation.logs.conversation_records) == 2)
        manual = presentation.logs.conversation_records[1]
        assert (manual.source, manual.source_language, manual.source_text) == (
            "You",
            "ko",
            "안녕하세요",
        )
        assert manual.translated_text is None
        assert not owner.provider.calls
        assert len(presentation.runtime._conversation_record_keys) == 2


@pytest.mark.asyncio
async def test_failed_aggregate_does_not_complete_an_earlier_source_translation(presentation):
    source = replace(draft(targets=("en", "ja")), source_language="fr")
    preview = ready(source, "earlier English")
    await publish(presentation, preview)
    ended = replace(
        preview,
        revision=3,
        source_revision=2,
        source_text="extended source",
        source_closed=True,
        status="failed",
        targets=(
            preview.targets[0],
            replace(preview.targets[1], source_revision=2, status="failed"),
        ),
    )
    await publish(presentation, ended)
    primary, secondary = presentation.logs.conversation_records
    assert (primary.target_language, primary.translated_text) == ("en", "earlier English")
    assert primary.translation_source_revision == 1
    assert primary.source_revision == 2
    assert secondary.target_language == "ja"
    assert presentation.dashboard.display_card._display_text.value == "extended source"
    assert all(record.turn_status == "failed" for record in presentation.logs.conversation_records)
    assert not presentation.runtime._conversation_record_keys
