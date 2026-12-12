from __future__ import annotations

import asyncio
import io
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from puripuly_heart.app.services.application_control_events import ControlEvents
from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.conversation_history import ConversationHistory, ConversationHistoryModel
from puripuly_heart.core.http_extensions import parse_http_extension
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.runtime.direct_voice import DirectVoiceChannel, DirectVoiceSnapshot
from puripuly_heart.core.runtime_logging import RuntimeLoggingSinks, SessionRuntimeLoggingService
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.vad.gating import SpeechEnd
from puripuly_heart.domain.events import (
    SelfTurnPresentation,
    SelfTurnTargetPresentation,
    STTFinalEvent,
    UIEvent,
    UIEventType,
)
from puripuly_heart.domain.models import FinalLanguageRun, Transcript, Translation
from puripuly_heart.providers.extensions.http_extension_backend import (
    HttpExtensionTranslationBackend,
)
from puripuly_heart.ui.event_projection import EventProjectionService
from puripuly_heart.ui.i18n import get_locale, set_locale
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.views.dashboard import DashboardView
from tests.helpers.fakes import FakeSender
from tests.helpers.self_turn_presentation import (
    ControlledProvider,
    ControlledSourceOverlay,
    OwnerPresentation,
    eventually,
    independent_recognition,
)
from tests.helpers.translation_owners import compose_translation_test_harness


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


async def test_direct_targets_publish_independently_and_settle_once(presentation):
    clock, sender = FakeClock(), FakeSender()
    presenter = OverlayPresenter(OverlayCalibration(), clock=clock, show_peer_original=False)
    chatbox = ChatboxPaginator(sender, clock)
    harness = compose_translation_test_harness(
        osc=chatbox, overlay_sink=presenter, clock=clock, runtime_logging=presentation.runtime
    )
    owner = harness.output_projection
    owner.reserve_direct_voice_turn = harness.translation_turns.reserve_direct_voice_turn
    control = ControlEvents()
    self_id, peer_id = uuid4(), uuid4()
    self_unit = DirectVoiceSnapshot("self", self_id, "fr", ("en", "ja"), "", ("", "二"), 1, False)
    peer_unit = DirectVoiceSnapshot("peer", peer_id, "fr", ("en",), "", ("Peer first",), 1, False)
    card = presentation.dashboard.display_card

    async def deliver(snapshot):
        await owner.publish_direct_voice(snapshot, is_current=lambda: True)
        while not harness.ui_events.empty():
            event = harness.ui_events.get_nowait()
            control.publish_ui(event)
            await presentation.bridge._handle_event(event)
            harness.ui_events.task_done()

    def block(utterance_id):
        return next(
            (item for item in presenter.snapshot().blocks if item.id.endswith(str(utterance_id))),
            None,
        )

    await harness.start()
    try:
        owner.reserve_direct_voice("self", self_id)
        await deliver(self_unit)
        assert sender.sent == ["二"]
        assert not presenter.snapshot().blocks
        assert card._display_text.value != "二"
        assert not presentation.logs.conversation_records

        primary = replace(self_unit, revision=2, translations=("English first", "二"))
        await deliver(primary)
        await eventually(lambda: block(self_id) is not None)
        self_block = block(self_id)
        assert self_block.primary_text == card._display_text.value == "English first"
        assert sender.sent == ["二", "English first\n二"]

        tail = replace(primary, revision=3, source_text="Source tardive")
        await deliver(tail)
        await eventually(lambda: block(self_id).secondary_text == "English first")
        assert block(self_id).appearance_seq == self_block.appearance_seq
        assert block(self_id).primary_text == "Source tardive"
        await deliver(replace(tail, revision=4, final=True))
        await deliver(replace(tail, revision=5, translations=("Late replacement", "三")))
        assert sender.sent == ["二", "English first\n二"]
        assert [
            (row.target_index, row.source_text, row.translated_text)
            for row in presentation.logs.conversation_records
        ] == [
            (0, "Source tardive", "English first"),
            (1, "Source tardive", "二"),
        ]

        owner.reserve_direct_voice("peer", peer_id)
        await deliver(peer_unit)
        await eventually(lambda: block(peer_id) is not None)
        peer_block = block(peer_id)
        assert peer_block.primary_text == card._display_text.value == "Peer first"
        peer_long = "long " * 45 + "Peer tail"
        await deliver(replace(peer_unit, revision=2, translations=(peer_long,)))
        await eventually(lambda: block(peer_id).primary_text.endswith("Peer tail"))
        assert block(peer_id).primary_text == card._display_text.value
        assert len(block(peer_id).primary_text) < len(peer_long)
        assert block(peer_id).appearance_seq == peer_block.appearance_seq
        await deliver(replace(peer_unit, revision=3, translations=(peer_long,), final=True))
        peer_record = presentation.logs.conversation_records[-1]
        assert (peer_record.channel, peer_record.source_text, peer_record.translated_text) == (
            "peer",
            None,
            peer_long,
        )
        assert sender.sent == ["二", "English first\n二"]
        excluded = control.subscribe(
            topics=["transcript", "translation"],
            channel="peer",
            after=0,
            include_transcripts=False,
            include_translations=False,
        )
        included = control.subscribe(
            topics=["transcript", "translation"],
            channel="peer",
            after=0,
            include_transcripts=False,
            include_translations=True,
        )
        async with asyncio.timeout(1):
            hidden, exposed = await anext(excluded), await anext(included)
        await excluded.aclose()
        await included.aclose()
        assert "text" not in hidden
        assert (exposed["utterance_id"], exposed["target_index"], exposed["text"]) == (
            str(peer_id),
            0,
            peer_long,
        )
        assert [
            (event["target_index"], event["text"])
            for event in control.history
            if event["topic"] == "translation" and event["channel"] == "self"
        ] == [(0, "English first"), (1, "二")]

        peer_with_source = replace(
            peer_unit, utterance_id=uuid4(), source_text="Source cachée", translations=("Another",)
        )
        owner.reserve_direct_voice("peer", peer_with_source.utterance_id)
        await deliver(peer_with_source)
        await eventually(lambda: block(peer_with_source.utterance_id) is not None)
        hidden_source = block(peer_with_source.utterance_id)
        assert not hidden_source.secondary_enabled
        await presenter.update_display_preferences(show_translation=True, show_peer_original=True)
        shown_source = block(peer_with_source.utterance_id)
        assert shown_source.secondary_enabled and shown_source.secondary_text == "Source cachée"
        assert shown_source.appearance_seq == hidden_source.appearance_seq
    finally:
        await harness.stop()
        await presenter.close()


async def test_direct_final_remains_in_history_but_does_not_reclaim_newer_keyboard_turn(
    presentation,
):
    card = presentation.dashboard.display_card
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime, targets=("en", "ja")
    ) as destination:
        harness = destination.harness
        owner = harness.output_projection
        owner.reserve_direct_voice_turn = harness.translation_turns.reserve_direct_voice_turn
        voice = DirectVoiceSnapshot(
            "self", uuid4(), "fr", ("en", "ja"), "", ("earlier voice", ""), 1, False
        )
        owner.reserve_direct_voice("self", voice.utterance_id)

        await owner.publish_direct_voice(voice, is_current=lambda: True)
        await eventually(lambda: card._display_text.value == "earlier voice")
        await harness.self_owner.submit_text("keyboard", source="You")
        await eventually(lambda: card._display_text.value == "en:keyboard")
        await eventually(
            lambda: any(
                message.text == "en:keyboard\nja:keyboard"
                for message in destination.chatbox.messages
            )
        )
        await owner.publish_direct_voice(
            replace(voice, revision=2, final=True, translations=("completed old voice", "")),
            is_current=lambda: True,
        )
        await harness.ui_events.join()
        assert card._display_text.value == "en:keyboard"
        assert all(
            message.text != "completed old voice" for message in destination.chatbox.messages
        )
        assert any(
            row.utterance_id == str(voice.utterance_id)
            and row.translated_text == "completed old voice"
            for row in presentation.logs.conversation_records
        )

        held = asyncio.Event()
        for language in ("en", "ja"):
            destination.provider.holds[("slower keyboard", language)] = held
        typed = await harness.self_owner.submit_text("slower keyboard", source="You")
        await eventually(
            lambda: any(call["text"] == "slower keyboard" for call in destination.provider.calls)
        )

        fresh = replace(voice, utterance_id=uuid4(), translations=("fresh voice", ""))
        owner.reserve_direct_voice("self", fresh.utterance_id)
        await owner.publish_direct_voice(fresh, is_current=lambda: True)
        await eventually(lambda: card._display_text.value == "fresh voice")
        assert destination.chatbox.messages[-1].text == "fresh voice"
        held.set()
        await eventually(lambda: harness.translation_turns.is_parent_closed(typed.turn_id))
        await harness.ui_events.join()
        assert card._display_text.value == "fresh voice"
        assert all(
            "slower keyboard" not in message.text for message in destination.chatbox.messages
        )


async def test_revoked_direct_route_cannot_apply_queued_caption_or_later_chatbox_pages(
    presentation,
):
    clock, sender = FakeClock(), FakeSender()
    presenter = OverlayPresenter(OverlayCalibration(), clock=clock)
    chatbox = ChatboxPaginator(sender, clock, max_chars=12)
    harness = compose_translation_test_harness(
        osc=chatbox, overlay_sink=presenter, clock=clock, runtime_logging=presentation.runtime
    )
    owner = harness.output_projection
    owner.reserve_direct_voice_turn = harness.translation_turns.reserve_direct_voice_turn
    active = True
    voice = DirectVoiceSnapshot(
        "self", uuid4(), "fr", ("en",), "", ("retired speech spans several pages",), 1, False
    )
    await harness.start()
    try:
        owner.reserve_direct_voice("self", voice.utterance_id)
        async with presenter._ownership_transition_lock:
            await owner.publish_direct_voice(voice, is_current=lambda: active)
            assert sender.sent == ["retired"]
            queued = harness.ui_events.get_nowait()
            active = False
        await presentation.bridge._handle_event(queued)
        harness.ui_events.task_done()
        clock.advance(4)
        chatbox.process_due()
        assert sender.sent == ["retired"]
        assert presentation.dashboard.display_card._display_text.value != voice.translations[0]
        await owner.publish_direct_voice(
            replace(voice, revision=2, final=True), is_current=lambda: active
        )
        assert not presentation.logs.conversation_records
        await harness.translation_turns.close_channel_ingress("self")
        await owner.publish_direct_voice(
            replace(voice, revision=3, final=True), is_current=lambda: True
        )
        assert not presentation.logs.conversation_records
        fresh = replace(voice, utterance_id=uuid4(), translations=("fresh",), final=True)
        owner.reserve_direct_voice("self", fresh.utterance_id)
        await owner.publish_direct_voice(fresh, is_current=lambda: True)
        await eventually(lambda: bool(presenter.snapshot().blocks))
        assert [block.primary_text for block in presenter.snapshot().blocks] == ["fresh"]
        assert sender.sent == ["retired", "fresh"]
    finally:
        await harness.stop()
        await presenter.close()


async def test_first_direct_fragments_after_keyboard_do_not_retake_any_self_destination(
    presentation,
):
    presenter = OverlayPresenter(OverlayCalibration())
    try:
        async with OwnerPresentation(
            presentation.dashboard,
            presentation.logs,
            presentation.runtime,
            targets=("en", "ja"),
        ) as destination:
            harness = destination.harness
            owner = harness.output_projection
            await owner.output_runtime.replace_overlay_sink(presenter)
            owner.reserve_direct_voice_turn = harness.translation_turns.reserve_direct_voice_turn
            voice = DirectVoiceSnapshot(
                "self", uuid4(), "fr", ("en", "ja"), "", ("late English", "遅い"), 1, False
            )
            owner.reserve_direct_voice("self", voice.utterance_id)
            typed = await harness.self_owner.submit_text("new keyboard", source="You")
            await eventually(lambda: harness.translation_turns.is_parent_closed(typed.turn_id))
            await harness.ui_events.join()
            card = presentation.dashboard.display_card
            assert card._display_text.value == "en:new keyboard"
            assert destination.chatbox.messages[-1].text == "en:new keyboard\nja:new keyboard"
            assert any(
                block.secondary_text == "en:new keyboard" for block in presenter.snapshot().blocks
            )

            await owner.publish_direct_voice(voice, is_current=lambda: True)
            await owner.publish_direct_voice(
                replace(voice, revision=2, final=True), is_current=lambda: True
            )
            await harness.ui_events.join()
            assert card._display_text.value == "en:new keyboard"
            assert all(
                message.utterance_id != voice.utterance_id
                for message in destination.chatbox.messages
            )
            assert all(
                not block.id.endswith(str(voice.utterance_id))
                for block in presenter.snapshot().blocks
            )
            fresh = replace(voice, utterance_id=uuid4(), translations=("voice resumed", ""))
            owner.reserve_direct_voice("self", fresh.utterance_id)
            await owner.publish_direct_voice(fresh, is_current=lambda: True)
            await eventually(
                lambda: any(
                    block.primary_text == "voice resumed" for block in presenter.snapshot().blocks
                )
            )
            assert [
                row.translated_text
                for row in presentation.logs.conversation_records
                if row.utterance_id == str(voice.utterance_id)
            ] == ["late English", "遅い"]
    finally:
        await presenter.close()


async def test_newer_peer_and_keyboard_own_card_while_other_channel_keeps_settling(
    presentation,
):
    card = presentation.dashboard.display_card
    async with OwnerPresentation(
        presentation.dashboard, presentation.logs, presentation.runtime, targets=("en", "ja")
    ) as destination:
        harness = destination.harness
        owner = harness.output_projection
        owner.reserve_direct_voice_turn = harness.translation_turns.reserve_direct_voice_turn
        voice = DirectVoiceSnapshot(
            "self", uuid4(), "fr", ("en", "ja"), "", ("Self first", ""), 1, False
        )
        peer = DirectVoiceSnapshot("peer", uuid4(), "fr", ("en",), "", ("Peer first",), 1, False)

        async def deliver(snapshot):
            await owner.publish_direct_voice(snapshot, is_current=lambda: True)
            await harness.ui_events.join()

        owner.reserve_direct_voice("self", voice.utterance_id)
        owner.reserve_direct_voice("peer", peer.utterance_id)
        await deliver(peer)
        assert card._display_text.value == "Peer first"
        await deliver(voice)
        assert card._display_text.value == "Peer first"
        assert destination.chatbox.messages[-1].text == "Self first"
        peer = replace(peer, revision=2, translations=("Peer progress",))
        await deliver(peer)
        assert card._display_text.value == "Peer progress"
        await deliver(replace(voice, revision=2, translations=("Self first", "第二")))
        assert card._display_text.value == "Peer progress"
        assert destination.chatbox.messages[-1].text == "Self first\n第二"
        await deliver(replace(voice, revision=3, final=True, translations=("Self settled", "第二")))
        assert card._display_text.value == "Peer progress"
        assert destination.chatbox.messages[-1].text == "Self settled\n第二"

        typed = await harness.self_owner.submit_text("newer keyboard", source="You")
        await eventually(lambda: harness.translation_turns.is_parent_closed(typed.turn_id))
        await harness.ui_events.join()
        assert card._display_text.value == "en:newer keyboard"
        await deliver(replace(peer, revision=3, final=True))
        assert card._display_text.value == "en:newer keyboard"
        assert any(
            row.utterance_id == str(peer.utterance_id) and row.translated_text == "Peer progress"
            for row in presentation.logs.conversation_records
        )
        assert any(
            row.utterance_id == str(voice.utterance_id) and row.translated_text == "Self settled"
            for row in presentation.logs.conversation_records
        )


@asynccontextmanager
async def direct_output_destinations(presentation, *, llm):
    clock, sender = FakeClock(), FakeSender()
    presenter = OverlayPresenter(OverlayCalibration(), clock=clock)
    harness = compose_translation_test_harness(
        llm=llm,
        osc=ChatboxPaginator(sender, clock),
        overlay_sink=presenter,
        clock=clock,
        runtime_logging=presentation.runtime,
        self_target_languages=("en", "ja"),
    )
    owner = harness.output_projection
    owner.reserve_direct_voice_turn = harness.translation_turns.reserve_direct_voice_turn

    async def consume():
        while True:
            event = await harness.ui_events.get()
            try:
                await presentation.bridge._handle_event(event)
            finally:
                harness.ui_events.task_done()

    consumer = asyncio.create_task(consume())
    try:
        await harness.start()
        yield harness, presenter, sender
    finally:
        try:
            await harness.stop()
        finally:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
            await presenter.close()


def direct_test_channel(harness, open_session):
    snapshots = []
    failures = []
    owner = harness.output_projection

    async def publish_snapshot(snapshot):
        await owner.publish_direct_voice(snapshot, is_current=lambda: voice.active)
        snapshots.append(snapshot)

    voice = DirectVoiceChannel(
        channel="self",
        source_language="ko",
        target_languages=("en", "ja"),
        open_session=open_session,
        publish=publish_snapshot,
        reserve_turn=lambda uid: owner.reserve_direct_voice("self", uid),
        reserve_continuation=lambda uid, previous: owner.reserve_direct_voice(
            "self", uid, predecessor_id=previous
        ),
        on_failure=lambda target, reason: failures.append((target, reason)),
    )
    return voice, snapshots, failures


async def test_keyboard_http_finishes_after_reserved_voice_audio_is_dropped_on_mute(presentation):
    requests = {}
    release_http, release_connect = asyncio.Event(), asyncio.Event()
    opening, abandoned, sent_to_voice = [], [], []

    async def translate(request):
        target = request.url.params["target"]
        requests[target] = json.loads(request.content)["q"]
        await release_http.wait()
        return httpx.Response(200, json={"translated": f"{target} keyboard result"})

    async def open_session(*, target_language, **_callbacks):
        opening.append(target_language)
        try:
            await release_connect.wait()
        except asyncio.CancelledError:
            abandoned.append(target_language)
            raise

        async def send_audio(pcm):
            sent_to_voice.append((target_language, pcm))

        async def close():
            return None

        return SimpleNamespace(send_audio=send_audio, close=close)

    extension = parse_http_extension(
        {
            "schema_version": 1,
            "id": "controlled",
            "name": "Controlled keyboard HTTP",
            "url": "https://example.test/translate",
            "request": {
                "query": {"target": "{{target_language}}"},
                "body": {"type": "json", "value": {"q": "{{text}}"}},
            },
            "response": {"type": "json", "pointer": "/translated"},
        }
    )
    backend = HttpExtensionTranslationBackend(
        extension,
        InMemorySecretStore(),
        client_factory=lambda **kwargs: httpx.AsyncClient(
            transport=httpx.MockTransport(translate), **kwargs
        ),
    )

    async with direct_output_destinations(presentation, llm=backend) as (harness, overlay, sender):
        voice, snapshots, failures = direct_test_channel(harness, open_session)
        try:
            typed = await harness.self_owner.submit_text("held keyboard request")
            await eventually(lambda: len(requests) == 2)
            assert requests == {"en": "held keyboard request", "ja": "held keyboard request"}
            voice.feed(b"\x01\0" * 160, speech=True)
            await eventually(lambda: len(opening) == 2)
            voice.gate_closed()
            await eventually(lambda: set(abandoned) == {"en", "ja"})
            release_connect.set()
            release_http.set()
            await eventually(lambda: harness.translation_turns.is_parent_closed(typed.turn_id))
            await harness.ui_events.join()
            assert presentation.dashboard.display_card._display_text.value == "en keyboard result"
            assert sender.sent[-1] == "en keyboard result\nja keyboard result"
            assert any(
                block.secondary_text == "en keyboard result" for block in overlay.snapshot().blocks
            )
            assert not sent_to_voice and not snapshots
            fresh = b"\x02\0" * 160
            voice.feed(fresh, speech=True)
            await eventually(lambda: len(sent_to_voice) == 2)
            assert dict(sent_to_voice) == {"en": fresh, "ja": fresh}
            assert not failures
        finally:
            release_http.set()
            await voice.close()


@pytest.mark.parametrize("keyboard_at", [None, "before_rollover", "after_rollover"])
async def test_direct_length_rollover_keeps_boundary_words_and_admission_order(
    presentation,
    keyboard_at,
):
    callback = None
    pcm_sent, held_secondary = asyncio.Event(), asyncio.Event()

    async def open_session(*, target_language, on_translation, **_callbacks):
        nonlocal callback
        if target_language == "ja":
            await held_secondary.wait()
        callback = on_translation

        async def send_audio(_pcm):
            pcm_sent.set()

        async def close():
            return None

        return SimpleNamespace(send_audio=send_audio, close=close)

    head = "A" * 144
    ending = " not three, but four " + "x" * 196
    prior = head + ending
    fragment = " boundary words remain right through the last line"
    provider = ControlledProvider()
    async with direct_output_destinations(presentation, llm=provider) as (
        harness,
        overlay,
        sender,
    ):
        voice, snapshots, failures = direct_test_channel(harness, open_session)
        card = presentation.dashboard.display_card
        try:
            voice.feed(b"\x01\0" * 160, speech=True)
            await asyncio.wait_for(pcm_sent.wait(), timeout=1)
            callback(head)
            await eventually(lambda: sender.sent == [head])
            callback(ending)
            await eventually(lambda: snapshots and snapshots[-1].translations[0] == prior)
            await harness.ui_events.join()
            assert card._display_text.value.endswith(prior[-50:])
            if keyboard_at == "before_rollover":
                typed = await harness.self_owner.submit_text("new keyboard result")
                await eventually(lambda: harness.translation_turns.is_parent_closed(typed.turn_id))
                await harness.ui_events.join()
                assert card._display_text.value == "en:new keyboard result"
            baseline_packets = tuple(sender.sent)
            callback(fragment)
            await eventually(
                lambda: any(snapshot.translations[0] == fragment.strip() for snapshot in snapshots)
            )
            await harness.ui_events.join()
            assert any(
                row.translated_text == prior for row in presentation.logs.conversation_records
            )
            blocks = overlay.snapshot().blocks
            assert tuple(sender.sent) == baseline_packets
            if keyboard_at == "after_rollover":
                release = asyncio.Event()
                for language in ("en", "ja"):
                    provider.holds[("new keyboard result", language)] = release
                typed = await harness.self_owner.submit_text("new keyboard result")
                await eventually(lambda: bool(provider.calls))
            harness.clock.advance(3)
            harness.osc.process_due()
            if keyboard_at == "after_rollover":
                assert sender.sent == [head]
                release.set()
                await eventually(lambda: harness.translation_turns.is_parent_closed(typed.turn_id))
                await harness.ui_events.join()
                assert sender.sent[-1] == "en:new keyboard result\nja:new keyboard result"
                assert card._display_text.value == "en:new keyboard result"
            elif keyboard_at == "before_rollover":
                assert card._display_text.value == "en:new keyboard result"
                assert tuple(sender.sent) == baseline_packets
                assert all("boundary words" not in block.primary_text for block in blocks)
            else:
                assert card._display_text.value == fragment.strip()
                await eventually(lambda: sender.sent[-1] == fragment.strip())
                assert sender.sent == [head, ending.strip()[:144], fragment.strip()]
                assert any(block.primary_text == fragment.strip() for block in blocks)
                callback(" Confirmed.")
                extended = f"{fragment.strip()} Confirmed."
                await eventually(lambda: sender.sent[-1] == extended)
                await harness.ui_events.join()
                assert card._display_text.value == extended
            assert not failures
        finally:
            await voice.close()
