from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import dataclass, field, replace
from uuid import uuid4

import pytest

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigurationOwner,
)
from puripuly_heart.core.orchestrator.translation_diagnostics import (
    LatencyStageDiagnostic,
    TranslationLatencyDiagnosticsOwner,
)
from puripuly_heart.core.orchestrator.translation_output_projection import (
    TranslationOutputProjectionOwner,
    TranslationResultProjectionReceipt,
    TranslationUiMessage,
    TranslationUiMessageQueue,
)
from puripuly_heart.core.orchestrator.translation_turn import (
    TranslationOutputSubmission,
    TranslationTurnChild,
    TranslationTurnOutcome,
)
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.overlay.sink import (
    OverlayApplicationReceipt,
    OverlayEventAdapter,
    OverlayEventUnion,
    OverlaySink,
)
from puripuly_heart.core.overlay.state import ActiveSelfOverlayMetadata
from puripuly_heart.core.runtime.output import OutputRuntime
from puripuly_heart.core.runtime_logging import SessionRuntimeLoggingService
from puripuly_heart.domain.events import (
    SelfTurnPresentation,
    SelfTurnTargetPresentation,
    UIEvent,
    UIEventType,
)
from puripuly_heart.domain.models import OSCMessage, Transcript, Translation
from tests.core.test_translation_owner_branch_coverage import (
    _make_runtime_logging_capture,
    _runtime_log_messages,
    _RuntimeLogSinks,
)
from tests.helpers.self_stream import until


@dataclass(slots=True)
class RecordingChatbox:
    messages: list[OSCMessage] = field(default_factory=list)
    fail: bool = False

    def enqueue(self, message: OSCMessage) -> None:
        if self.fail:
            raise RuntimeError("chatbox failed")
        self.messages.append(message)

    def send_immediate(self, text: str) -> tuple[bool, None]:
        _ = text
        return True, None

    def send_typing(self, is_typing: bool) -> None:
        _ = is_typing

    def set_typing_reason(self, reason: str, active: bool) -> None:
        _ = reason, active

    def clear_typing_reasons(self) -> None:
        return None

    def process_due(self) -> None:
        return None


@dataclass(slots=True)
class RecordingUiMessages:
    events: list[UIEvent] = field(default_factory=list)

    async def publish(
        self,
        event: UIEvent,
        *,
        parent_utterance_id=None,
        publication_generation=None,
        source_order=None,
        presentation_is_current=None,
    ) -> None:
        _ = parent_utterance_id, publication_generation, source_order, presentation_is_current
        self.events.append(event)


@dataclass(slots=True)
class RecordingOverlay:
    events: list[object] = field(default_factory=list)
    metadata: ActiveSelfOverlayMetadata | None = None
    fail: bool = False

    async def emit(self, event: object) -> None:
        if self.fail:
            raise RuntimeError("overlay failed")
        self.events.append(event)

    def active_self_overlay_metadata(self) -> ActiveSelfOverlayMetadata | None:
        return self.metadata


class BlockingPeerOverlay(RecordingOverlay):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def register_peer_caption(
        self,
        event: OverlayEventUnion,
        *,
        publication_generation: int,
        is_current=None,
        on_wait=None,
        admission_started_at: float | None = None,
    ) -> OverlayApplicationReceipt:
        self.started.set()
        await self.release.wait()
        self.events.append(event)
        return OverlayApplicationReceipt(
            stage="application_accepted",
            outcome="applied",
            publication_id=event.event_id,
            scene_revision=1,
        )

    def retire_peer_generation(self, publication_generation: int) -> None:
        self.retired_generation = publication_generation

    def refresh_peer_caption_currentness(self) -> None:
        self.currentness_refreshed = True


def make_owner(
    *,
    configuration: TranslationRuntimeConfig | None = None,
    overlay: OverlaySink | None = None,
    chatbox: RecordingChatbox | None = None,
) -> tuple[
    TranslationOutputProjectionOwner,
    RecordingChatbox,
    RecordingUiMessages,
    TranslationRuntimeConfigurationOwner,
]:
    clock = FakeClock(_now=10.0)
    config_owner = TranslationRuntimeConfigurationOwner(configuration or TranslationRuntimeConfig())
    chatbox = chatbox or RecordingChatbox()
    ui_messages = RecordingUiMessages()
    diagnostics = TranslationLatencyDiagnosticsOwner(
        clock=clock,
        config_snapshot=config_owner.snapshot,
    )
    owner = TranslationOutputProjectionOwner(
        output_runtime=OutputRuntime(
            chatbox=chatbox,
            clock=clock,
            overlay_sink=overlay,
        ),
        ui_messages=ui_messages,
        diagnostics=diagnostics,
        clock=clock,
    )
    owner.output_runtime.activate_peer_generation(1)
    return owner, chatbox, ui_messages, config_owner


def submission(
    config_owner: TranslationRuntimeConfigurationOwner,
    *,
    channel: str,
    outcome: str,
    translation: Translation | None = None,
    failure_code: str | None = None,
) -> TranslationOutputSubmission:
    utterance_id = translation.utterance_id if translation is not None else uuid4()
    return TranslationOutputSubmission(
        parent_utterance_id=utterance_id,
        child_utterance_id=utterance_id,
        sequence=0,
        channel=channel,
        source="Peer" if channel == "peer" else "Mic",
        source_text="source text",
        source_language="ja",
        target_language="en",
        outcome=outcome,
        config_snapshot=config_owner.snapshot(),
        translation=translation,
        failure_code=failure_code,
        publication_generation=1 if channel == "peer" else None,
        source_order=1 if channel == "peer" else None,
        turn_generation=0,
        turn_order=0,
        turn_kind=channel,
    )


def self_children(
    config_owner: TranslationRuntimeConfigurationOwner,
    *,
    parent_id=None,
    turn_generation: int = 0,
    turn_order: int = 0,
    source_parts: tuple[str, ...] = ("source text",),
) -> tuple[TranslationTurnChild, ...]:
    parent_id = parent_id or uuid4()
    snapshot = config_owner.snapshot()
    children: list[TranslationTurnChild] = []
    sequence = 0
    for source_part in source_parts:
        for target_index, target_language in enumerate(snapshot.value.self_target_languages):
            child_id = uuid4()
            children.append(
                TranslationTurnChild(
                    parent_utterance_id=parent_id,
                    utterance_id=child_id,
                    sequence=sequence,
                    target_index=target_index,
                    turn_generation=turn_generation,
                    turn_order=turn_order,
                    transcript=Transcript(
                        utterance_id=child_id,
                        text=source_part,
                        is_final=True,
                        channel="self",
                    ),
                    detected_language="en",
                    target_language=target_language,
                    source="Mic",
                    turn_kind="self",
                    context_policy="integrated_preferred",
                    config_snapshot=snapshot,
                )
            )
            sequence += 1
    return tuple(children)


def self_submission(
    child: TranslationTurnChild,
    *,
    outcome: TranslationTurnOutcome = "translated",
    text: str = "translated",
) -> TranslationOutputSubmission:
    translation = (
        Translation(
            utterance_id=child.utterance_id,
            text=text,
            source_text=child.transcript.text,
            source_language="en",
            target_language=child.target_language,
            channel="self",
            logical_turn_key=f"self:{child.parent_utterance_id}",
        )
        if outcome == "translated"
        else None
    )
    return TranslationOutputSubmission(
        parent_utterance_id=child.parent_utterance_id,
        child_utterance_id=child.utterance_id,
        sequence=child.sequence,
        channel="self",
        source=child.source,
        source_text=child.transcript.text,
        source_language=child.detected_language,
        target_language=child.target_language,
        outcome=outcome,
        config_snapshot=child.config_snapshot,
        translation=translation,
        target_index=child.target_index,
        turn_generation=child.turn_generation,
        turn_order=child.turn_order,
    )


def child_for_submission(
    output: TranslationOutputSubmission,
) -> TranslationTurnChild:
    assert output.turn_generation is not None
    assert output.turn_order is not None
    return TranslationTurnChild(
        parent_utterance_id=output.parent_utterance_id,
        utterance_id=output.child_utterance_id,
        sequence=output.sequence,
        target_index=output.target_index,
        turn_generation=output.turn_generation,
        turn_order=output.turn_order,
        transcript=Transcript(
            utterance_id=output.child_utterance_id,
            text=output.source_text,
            is_final=True,
            channel=output.channel,
        ),
        detected_language=output.source_language,
        target_language=output.target_language,
        source=output.source,
        turn_kind=output.turn_kind or output.channel,
        context_policy="integrated_preferred",
        config_snapshot=output.config_snapshot,
        parent_output_count=output.parent_output_count,
    )


async def project_admitted_translation(
    owner: TranslationOutputProjectionOwner,
    output: TranslationOutputSubmission,
) -> TranslationResultProjectionReceipt:
    admitted_destinations = await owner.await_translation_parent_output(output)
    try:
        return await owner.project_translation_result(
            output,
            admitted_destinations=admitted_destinations,
        )
    finally:
        await owner.complete_translation_parent_output(
            parent_utterance_id=output.parent_utterance_id,
            channel=output.channel,
            turn_kind=output.turn_kind or output.channel,
            sequence=output.sequence,
            target_index=output.target_index,
            dual_target_self=(
                output.channel == "self"
                and len(output.config_snapshot.value.self_target_languages) == 2
            ),
            destinations=admitted_destinations,
        )


async def admit_and_project_single_translation(
    owner: TranslationOutputProjectionOwner,
    output: TranslationOutputSubmission,
) -> TranslationResultProjectionReceipt:
    child = child_for_submission(output)
    if output.channel == "self":
        assert owner.admit_self_turn((child,))
    assert await owner.admit_translation_parent((child,))
    return await project_admitted_translation(owner, output)


async def wait_for_overlay_event_count(
    overlay: RecordingOverlay,
    expected: int,
) -> None:
    async def wait_until_emitted() -> None:
        while len(overlay.events) < expected:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_until_emitted(), timeout=1.0)


@pytest.mark.asyncio
async def test_peer_latency_waits_for_paced_presenter_application_receipt() -> None:
    overlay = BlockingPeerOverlay()
    owner, _chatbox, _ui, config_owner = make_owner(overlay=overlay)
    runtime_logging, stream = _make_runtime_logging_capture()
    owner.diagnostics.runtime_logging = runtime_logging
    translation = Translation(
        utterance_id=uuid4(),
        text="translated",
        source_text="source",
        source_language="ja",
        target_language="en",
        channel="peer",
    )
    output = submission(
        config_owner,
        channel="peer",
        outcome="translated",
        translation=translation,
    )
    owner.diagnostics.record_latency_stage(
        LatencyStageDiagnostic(
            channel="peer",
            utterance_id=translation.utterance_id,
            stage="last_speech",
            timestamp=8.0,
        )
    )

    try:
        await admit_and_project_single_translation(owner, output)
        await overlay.started.wait()
        assert not any("[Basic][Latency]" in message for message in _runtime_log_messages(stream))

        owner.clock.advance(4.0)
        overlay.release.set()
        await owner.output_runtime.wait_for_peer_output_idle()

        summary = next(
            message for message in _runtime_log_messages(stream) if "[Basic][Latency]" in message
        )
        assert "endpoint=overlay_applied" in summary
        assert "last_speech_to_overlay_applied_ms=6000" in summary
    finally:
        runtime_logging.close()
        await owner.output_runtime.close()


async def complete_cancelled_translation_target(
    owner: TranslationOutputProjectionOwner,
    child: TranslationTurnChild,
) -> None:
    await owner.complete_self_target(child, "cancelled")
    await owner.complete_translation_parent_output(
        parent_utterance_id=child.parent_utterance_id,
        channel=child.channel,
        turn_kind=child.turn_kind,
        sequence=child.sequence,
        target_index=child.target_index,
        dual_target_self=len(child.config_snapshot.value.self_target_languages) == 2,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_mode", "turn_kind", "expected_source_language"),
    [("manual", "self", "ja"), ("auto", "self", "ko"), ("auto", "manual", "ja")],
)
async def test_translated_self_projects_ui_overlay_and_chatbox_once(
    source_mode: str, turn_kind: str, expected_source_language: str
) -> None:
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(
        overlay=overlay, configuration=TranslationRuntimeConfig(self_source_mode=source_mode)
    )
    translation = Translation(
        utterance_id=uuid4(),
        text="translated",
        source_text="source text",
        source_language="ja",
        target_language="en",
        channel="self",
    )

    receipt = await admit_and_project_single_translation(
        owner,
        replace(
            submission(
                config_owner,
                channel="self",
                outcome="translated",
                translation=translation,
            ),
            source="Mic" if turn_kind == "self" else "You",
            turn_kind=turn_kind,
        ),
    )

    assert receipt.clear_runtime_latency_bookkeeping
    assert not receipt.complete_peer_logical_turn
    assert [event.type for event in ui_messages.events] == [
        UIEventType.TRANSLATION_DONE,
        UIEventType.OSC_SENT,
    ]
    assert [getattr(event, "type") for event in overlay.events] == [
        "translation_final",
        "utterance_closed",
    ]
    assert overlay.events[0].source_language == expected_source_language
    assert [message.text for message in chatbox.messages] == ["source text (translated)"]
    assert chatbox.messages[0].self_turn_key == (0, 0)


@pytest.mark.asyncio
async def test_split_self_translation_reaches_ui_under_its_parent_turn() -> None:
    owner, _chatbox, ui_messages, config_owner = make_owner(overlay=RecordingOverlay())
    translation = Translation(
        utterance_id=uuid4(),
        text="translated",
        source_text="source text",
        source_language="ja",
        target_language="en",
        channel="self",
    )
    parent = uuid4()

    await admit_and_project_single_translation(
        owner,
        replace(
            submission(config_owner, channel="self", outcome="translated", translation=translation),
            parent_utterance_id=parent,
        ),
    )

    done = next(event for event in ui_messages.events if event.type == UIEventType.TRANSLATION_DONE)
    assert done.parent_utterance_id == parent
    assert done.utterance_id == translation.utterance_id


@pytest.mark.asyncio
async def test_lifecycle_single_target_chatbox_carries_turn_identity_without_revision() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN",),
    )
    owner, chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    child = self_children(config_owner, turn_generation=2, turn_order=7)[0]
    assert owner.admit_self_turn((child,))

    await owner.project_translation_result(self_submission(child, text="single"))

    assert [message.text for message in chatbox.messages] == ["source text (single)"]
    assert chatbox.messages[0].self_turn_key == (2, 7)
    assert chatbox.messages[0].presentation_revision == 0
    assert chatbox.messages[0].target_indexes == (0,)
    assert chatbox.messages[0].target_languages == ("zh-CN",)


@pytest.mark.asyncio
async def test_dual_target_projection_publishes_first_completion_then_ordered_snapshot() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
        self_source_mode="auto",
    )
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(
        configuration=configuration,
        overlay=overlay,
    )
    children = self_children(config_owner, turn_order=4)
    primary, secondary = children
    assert owner.admit_self_turn(children)
    assert await owner.admit_translation_parent(children)

    await project_admitted_translation(owner, self_submission(secondary, text="こんにちは"))
    await owner.complete_self_target(secondary, "translated")
    assert [event.type for event in ui_messages.events] == [UIEventType.OSC_SENT]
    assert overlay.events == []
    await project_admitted_translation(
        owner, replace(self_submission(primary, text="你好"), turn_kind="self")
    )
    await owner.complete_self_target(primary, "translated")

    assert [message.utterance_id for message in chatbox.messages] == [
        primary.parent_utterance_id,
        primary.parent_utterance_id,
    ]
    assert [message.text for message in chatbox.messages] == [
        "こんにちは",
        "你好\nこんにちは",
    ]
    assert [message.self_turn_key for message in chatbox.messages] == [(0, 4), (0, 4)]
    assert [message.presentation_revision for message in chatbox.messages] == [1, 2]
    assert [message.target_indexes for message in chatbox.messages] == [(1,), (0, 1)]
    assert [message.target_languages for message in chatbox.messages] == [
        ("ja",),
        ("zh-CN", "ja"),
    ]
    assert [
        decision.metadata["presentation_revision"]
        for decision in owner.routing_decisions
        if decision.decision == "published"
        and decision.route == "self_chatbox"
        and "presentation_revision" in decision.metadata
    ] == [1, 2]
    assert [
        decision.metadata["target_indexes"]
        for decision in owner.routing_decisions
        if decision.decision == "published"
        and decision.route == "self_chatbox"
        and "target_indexes" in decision.metadata
    ] == ["1", "0,1"]
    translation_events = [
        event for event in ui_messages.events if event.type == UIEventType.TRANSLATION_DONE
    ]
    assert [event.utterance_id for event in translation_events] == [primary.utterance_id]
    assert [event.payload.target_language for event in translation_events] == ["zh-CN"]
    assert [event.utterance_id for event in overlay.events] == [
        primary.utterance_id,
        primary.utterance_id,
    ]
    assert overlay.events[0].source_language == configuration.source_language
    assert owner.self_turn_aggregate_count == 0
    assert owner.self_turn_tombstone_count == 1


@pytest.mark.asyncio
async def test_duplicate_or_terminal_child_output_cannot_create_another_revision() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    owner, chatbox, ui_messages, config_owner = make_owner(configuration=configuration)
    children = self_children(config_owner)
    assert owner.admit_self_turn(children)

    first = await owner.project_translation_result(self_submission(children[0], text="first"))
    duplicate = await owner.project_translation_result(
        self_submission(children[0], text="changed duplicate")
    )
    await owner.complete_self_target(children[1], "cancelled")
    late = await owner.project_translation_result(self_submission(children[1], text="late success"))

    assert first.record_runtime_translation
    assert not duplicate.record_runtime_translation
    assert not late.record_runtime_translation
    assert [message.text for message in chatbox.messages] == ["first"]
    assert sum(event.type == UIEventType.TRANSLATION_DONE for event in ui_messages.events) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcomes", "expected"),
    [
        (("translated", "failed"), ["successful"]),
        (("failed", "translated"), ["successful"]),
        (("failed", "failed"), []),
    ],
)
async def test_dual_target_failure_never_exposes_source_text(
    outcomes: tuple[TranslationTurnOutcome, TranslationTurnOutcome],
    expected: list[str],
) -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
        fallback_transcript_only=True,
    )
    owner, chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    children = self_children(config_owner)
    assert owner.admit_self_turn(children)

    for child, outcome in zip(children, outcomes, strict=True):
        await owner.project_translation_result(
            self_submission(child, outcome=outcome, text="successful")
        )
        await owner.complete_self_target(child, outcome)

    assert [message.text for message in chatbox.messages] == expected
    assert all("source text" not in message.text for message in chatbox.messages)


@pytest.mark.asyncio
async def test_dual_target_source_only_children_publish_one_parent_fallback() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
        fallback_transcript_only=True,
    )
    owner, chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    children = self_children(config_owner)
    assert owner.admit_self_turn(children)

    for child in children:
        await owner.project_translation_result(self_submission(child, outcome="source_only"))
        await owner.complete_self_target(child, "source_only")

    assert [message.text for message in chatbox.messages] == ["source text"]


@pytest.mark.asyncio
async def test_newer_visible_turn_suppresses_older_late_complete_revision() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(
        configuration=configuration,
        overlay=overlay,
    )
    older = self_children(config_owner, turn_order=10)
    newer = self_children(config_owner, turn_order=11)
    assert owner.admit_self_turn(older)
    assert owner.admit_self_turn(newer)
    assert await owner.admit_translation_parent(older)
    assert await owner.admit_translation_parent(newer)

    await project_admitted_translation(owner, self_submission(older[0], text="old primary"))
    await owner.complete_self_target(older[0], "translated")
    newer_primary = asyncio.create_task(
        project_admitted_translation(owner, self_submission(newer[0], text="new primary"))
    )
    await wait_for_overlay_event_count(overlay, 4)
    older_late = await project_admitted_translation(
        owner, self_submission(older[1], text="old secondary")
    )
    await owner.complete_self_target(older[1], "translated")
    await newer_primary
    await owner.complete_self_target(newer[0], "translated")
    await project_admitted_translation(owner, self_submission(newer[1], text="new secondary"))
    await owner.complete_self_target(newer[1], "translated")

    assert older_late.record_runtime_translation
    assert [message.text for message in chatbox.messages] == [
        "old primary",
        "new primary",
        "new primary\nnew secondary",
    ]
    translation_events = [
        event for event in ui_messages.events if event.type == UIEventType.TRANSLATION_DONE
    ]
    assert [event.payload.text for event in translation_events] == ["old primary", "new primary"]
    assert [event.utterance_id for event in overlay.events] == [
        older[0].utterance_id,
        older[0].utterance_id,
        newer[0].utterance_id,
        newer[0].utterance_id,
    ]


@pytest.mark.asyncio
async def test_older_primary_arriving_after_newer_visibility_is_history_only() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(
        configuration=configuration,
        overlay=overlay,
    )
    older = self_children(config_owner, turn_order=10)
    newer = self_children(config_owner, turn_order=11)
    assert owner.admit_self_turn(older)
    assert owner.admit_self_turn(newer)
    assert await owner.admit_translation_parent(newer)
    assert await owner.admit_translation_parent(older)

    await project_admitted_translation(owner, self_submission(newer[1], text="new secondary"))
    older_primary = asyncio.create_task(
        project_admitted_translation(owner, self_submission(older[0], text="old primary"))
    )
    await project_admitted_translation(owner, self_submission(newer[0], text="new primary"))
    older_late = await older_primary
    await complete_cancelled_translation_target(owner, older[1])

    assert older_late.record_runtime_translation
    assert [message.text for message in chatbox.messages] == [
        "new secondary",
        "new primary\nnew secondary",
    ]
    translation_events = [
        event for event in ui_messages.events if event.type == UIEventType.TRANSLATION_DONE
    ]
    assert [event.payload.text for event in translation_events] == ["new primary"]
    assert [event.utterance_id for event in overlay.events] == [
        newer[0].utterance_id,
        newer[0].utterance_id,
    ]


@pytest.mark.asyncio
async def test_primary_presentation_freshness_survives_chatbox_failure() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(
        configuration=configuration,
        overlay=overlay,
        chatbox=RecordingChatbox(fail=True),
    )
    older = self_children(config_owner, turn_order=10)
    newer = self_children(config_owner, turn_order=11)
    assert owner.admit_self_turn(older)
    assert owner.admit_self_turn(newer)
    assert await owner.admit_translation_parent(newer)
    assert await owner.admit_translation_parent(older)

    await project_admitted_translation(owner, self_submission(newer[0], text="new primary"))
    await complete_cancelled_translation_target(owner, newer[1])
    older_late = await project_admitted_translation(
        owner, self_submission(older[0], text="old primary")
    )
    await complete_cancelled_translation_target(owner, older[1])

    assert older_late.record_runtime_translation
    assert chatbox.messages == []
    translation_events = [
        event for event in ui_messages.events if event.type == UIEventType.TRANSLATION_DONE
    ]
    assert [event.payload.text for event in translation_events] == ["new primary"]
    assert [event.utterance_id for event in overlay.events] == [
        newer[0].utterance_id,
        newer[0].utterance_id,
    ]


@pytest.mark.asyncio
async def test_near_simultaneous_target_completions_never_finish_with_partial_revision() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    owner, chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    children = self_children(config_owner)
    assert owner.admit_self_turn(children)

    await asyncio.gather(
        owner.project_translation_result(self_submission(children[0], text="primary")),
        owner.project_translation_result(self_submission(children[1], text="secondary")),
    )
    await asyncio.gather(
        owner.complete_self_target(children[0], "translated"),
        owner.complete_self_target(children[1], "translated"),
    )

    assert len(chatbox.messages) == 2
    assert chatbox.messages[-1].text == "primary\nsecondary"


@pytest.mark.asyncio
async def test_new_generation_rejects_retired_turn_output_and_bounds_aggregate_state() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    owner, chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    retired = self_children(config_owner, turn_generation=0, turn_order=3)
    current = self_children(config_owner, turn_generation=1, turn_order=0)
    assert owner.admit_self_turn(retired)
    assert owner.admit_self_turn(current)

    retired_receipt = await owner.project_translation_result(
        self_submission(retired[0], text="retired")
    )
    await owner.project_translation_result(self_submission(current[0], text="current"))

    assert not retired_receipt.record_runtime_translation
    assert [message.text for message in chatbox.messages] == ["current"]
    assert owner.self_turn_aggregate_count == 1
    assert owner.self_turn_tombstone_count == 1


@pytest.mark.asyncio
async def test_generation_retirement_wins_before_waiting_snapshot_publication() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    owner, chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    retired = self_children(config_owner, turn_generation=0, turn_order=3)
    current = self_children(config_owner, turn_generation=1, turn_order=0)
    assert owner.admit_self_turn(retired)

    await owner._self_publish_lock.acquire()
    retired_output = asyncio.create_task(
        owner.project_translation_result(self_submission(retired[0], text="retired"))
    )
    await asyncio.sleep(0)
    assert owner.admit_self_turn(current)
    owner._self_publish_lock.release()
    receipt = await retired_output

    assert not receipt.record_runtime_translation
    assert chatbox.messages == []


@pytest.mark.asyncio
async def test_target_with_multiple_source_runs_publishes_only_after_all_runs_complete() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(
        configuration=configuration,
        overlay=overlay,
    )
    children = self_children(config_owner, source_parts=("first", "second"))
    assert owner.admit_self_turn(children)
    assert await owner.admit_translation_parent(children)

    await project_admitted_translation(owner, self_submission(children[0], text="primary one"))
    await owner.complete_self_target(children[0], "translated")
    assert chatbox.messages == []
    await project_admitted_translation(owner, self_submission(children[2], text="primary two"))
    await owner.complete_self_target(children[2], "translated")
    assert [message.text for message in chatbox.messages] == ["primary one primary two"]
    await project_admitted_translation(owner, self_submission(children[1], text="secondary one"))
    await owner.complete_self_target(children[1], "translated")
    await project_admitted_translation(owner, self_submission(children[3], text="secondary two"))
    await owner.complete_self_target(children[3], "translated")

    assert chatbox.messages[-1].text == ("primary one primary two\nsecondary one secondary two")
    translation_events = [
        event for event in ui_messages.events if event.type == UIEventType.TRANSLATION_DONE
    ]
    assert [event.utterance_id for event in translation_events] == [
        children[0].utterance_id,
        children[2].utterance_id,
    ]
    assert [event.utterance_id for event in overlay.events] == [
        children[0].utterance_id,
        children[0].utterance_id,
        children[2].utterance_id,
        children[2].utterance_id,
    ]


@pytest.mark.parametrize("outcome", ["source_only", "failed", "cancelled"])
def test_unsubmitted_manual_terminal_records_configured_source_language(outcome) -> None:
    owner, _chatbox, _ui, config_owner = make_owner(
        configuration=TranslationRuntimeConfig(source_language="ko", self_source_mode="auto")
    )
    runtime_logging, _stream = _make_runtime_logging_capture()
    history = ConversationHistory()
    runtime_logging.set_conversation_history_observer(history.observe_conversation)
    owner.diagnostics.runtime_logging = runtime_logging
    (child,) = self_children(config_owner, source_parts=("안녕하세요",))
    child = replace(child, source="Clipboard", turn_kind="manual", detected_language=None)

    try:
        owner.record_child_terminal_conversation(child, outcome)

        (record,) = history.conversation_records
        assert (record.source_text, record.source_language, record.disposition) == (
            "안녕하세요",
            "ko",
            outcome,
        )
        assert record.translated_text is None
    finally:
        runtime_logging.close()


def test_peer_segment_conversation_sources_keep_distinct_semantic_identity() -> None:
    owner, _chatbox, _ui_messages, config_owner = make_owner()
    runtime_logging, log_stream = _make_runtime_logging_capture()
    owner.diagnostics.runtime_logging = runtime_logging
    parent_id = uuid4()

    try:
        for sequence, source_text in enumerate(("first segment", "second segment")):
            child_id = uuid4()
            owner._record_conversation_submission(
                TranslationOutputSubmission(
                    parent_utterance_id=parent_id,
                    child_utterance_id=child_id,
                    sequence=sequence,
                    channel="peer",
                    source="Peer",
                    source_text=source_text,
                    source_language="en",
                    target_language="ja",
                    outcome="translated",
                    config_snapshot=config_owner.snapshot(),
                    translation=Translation(
                        utterance_id=child_id,
                        text=f"translation {sequence}",
                        source_text=source_text,
                        source_language="en",
                        target_language="ja",
                        channel="peer",
                    ),
                    publication_generation=1,
                    source_order=1,
                    turn_generation=0,
                    turn_order=0,
                    turn_kind="peer",
                    parent_output_count=2,
                )
            )

        conversation = [
            message
            for message in _runtime_log_messages(log_stream)
            if message.startswith("[Conversation]")
        ]
        assert len(conversation) == 4
        assert sum("first segment" in message for message in conversation) == 1
        assert sum("second segment" in message for message in conversation) == 1
    finally:
        runtime_logging.close()


def test_conversation_source_identity_dedupes_dual_target_per_semantic_segment() -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    owner, _chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    runtime_logging, log_stream = _make_runtime_logging_capture()
    owner.diagnostics.runtime_logging = runtime_logging
    children = self_children(config_owner)

    try:
        owner._record_conversation_submission(self_submission(children[0], text="primary"))
        owner._record_conversation_submission(self_submission(children[1], text="secondary"))

        conversation = [
            message
            for message in _runtime_log_messages(log_stream)
            if message.startswith("[Conversation]")
        ]
        assert len(conversation) == 3
        assert sum("source text" in message for message in conversation) == 1
        assert sum("primary" in message for message in conversation) == 1
        assert sum("secondary" in message for message in conversation) == 1
    finally:
        runtime_logging.close()


def _conversation_messages(log_stream) -> list[str]:
    return [
        message
        for message in _runtime_log_messages(log_stream)
        if message.startswith("[Conversation]")
    ]


@pytest.mark.parametrize(
    ("source_mode", "turn_kind", "detected_language", "translated_source", "expected_languages"),
    [
        ("manual", "self", None, "", ("ko", "ko")),
        ("manual", "self", "ja", "en", ("ja", "en")),
        ("auto", "self", None, "auto", ("ko", "ko")),
        ("auto", "self", "ja", "en", ("ko", "ko")),
        ("auto", "manual", None, "ja", ("ko", "ja")),
    ],
)
def test_self_conversation_uses_configured_source_only_for_auto_speech(
    source_mode: str,
    turn_kind: str,
    detected_language: str | None,
    translated_source: str,
    expected_languages: tuple[str, str],
) -> None:
    owner, _chatbox, _ui_messages, config_owner = make_owner(
        configuration=TranslationRuntimeConfig(
            source_language="ko", target_language="ja", self_source_mode=source_mode
        )
    )
    runtime_logging, _stream = _make_runtime_logging_capture()
    observed = []
    runtime_logging.set_conversation_history_observer(observed.append)
    owner.diagnostics.runtime_logging = runtime_logging
    child = replace(
        self_children(config_owner)[0],
        detected_language=detected_language,
        turn_kind=turn_kind,
        source="Mic" if turn_kind == "self" else "You",
    )
    submission = self_submission(child)
    assert submission.translation is not None
    submission = replace(
        submission,
        turn_kind=turn_kind,
        translation=replace(submission.translation, source_language=translated_source),
    )

    try:
        owner._record_conversation_submission(submission)

        assert tuple(record.source_language for record in observed) == expected_languages
    finally:
        runtime_logging.close()


@pytest.mark.parametrize(
    ("source_mode", "detected_language", "expected_label"),
    [
        ("manual", None, "Korean"),
        ("manual", "ja", "Japanese"),
        ("auto", None, "Korean"),
        ("auto", "ja", "Korean"),
    ],
)
def test_self_terminal_conversation_preserves_source_language_for_speech_mode(
    source_mode: str, detected_language: str | None, expected_label: str
) -> None:
    owner, _chatbox, _ui_messages, config_owner = make_owner(
        configuration=TranslationRuntimeConfig(
            source_language="ko", target_language="ja", self_source_mode=source_mode
        )
    )
    runtime_logging, log_stream = _make_runtime_logging_capture()
    owner.diagnostics.runtime_logging = runtime_logging
    child = replace(self_children(config_owner)[0], detected_language=detected_language)

    try:
        owner.record_child_terminal_conversation(child, "cancelled")

        conversation = _conversation_messages(log_stream)
        assert len(conversation) == 1
        assert f"Original ({expected_label})" in conversation[0]
    finally:
        runtime_logging.close()


def test_peer_auto_conversation_without_detected_language_stays_unknown() -> None:
    owner, _chatbox, _ui_messages, config_owner = make_owner(
        configuration=TranslationRuntimeConfig(
            source_language="ko",
            target_language="ja",
            peer_source_mode="auto",
        )
    )
    runtime_logging, log_stream = _make_runtime_logging_capture()
    owner.diagnostics.runtime_logging = runtime_logging
    child_id = uuid4()

    try:
        owner._record_conversation_submission(
            TranslationOutputSubmission(
                parent_utterance_id=uuid4(),
                child_utterance_id=child_id,
                sequence=0,
                channel="peer",
                source="Peer",
                source_text="peer text",
                source_language=None,
                target_language="ko",
                outcome="source_only",
                config_snapshot=config_owner.snapshot(),
                failure_code="translation_unavailable",
                turn_generation=0,
                turn_order=0,
                turn_kind="peer",
            )
        )

        conversation = _conversation_messages(log_stream)
        assert len(conversation) == 1
        assert "Unknown language" in conversation[0]
        assert "Korean" not in conversation[0]
    finally:
        runtime_logging.close()


def test_conversation_source_writes_file_only_context_once_for_dual_target(tmp_path) -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    owner, _chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    log_file = tmp_path / "context.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger = logging.getLogger(f"test.projection.context.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.projection.context.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=_RuntimeLogSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )
    owner.diagnostics.runtime_logging = runtime_logging
    children = self_children(config_owner)
    context_texts = ("어제 뭐 했어", "응 그냥 있었어")

    try:
        owner._record_conversation_submission(
            replace(self_submission(children[0], text="primary"), context_texts=context_texts)
        )
        owner._record_conversation_submission(
            replace(self_submission(children[1], text="secondary"), context_texts=context_texts)
        )
        file_handler.flush()

        live = stream.getvalue()
        persisted = log_file.read_text(encoding="utf-8")
        assert live.count("[Conversation]") == 3
        assert "[Context]" not in live
        assert "어제 뭐 했어" not in live
        assert persisted.count("[Context]") == 1
        assert f"utterance_id={children[0].parent_utterance_id}" in persisted
        assert "context_count=2" in persisted
        assert '"어제 뭐 했어"' in persisted
        assert '"응 그냥 있었어"' in persisted
        assert '"source text"' in persisted
        assert '"primary"' in persisted
        assert '"secondary"' in persisted
    finally:
        runtime_logging.close()
        file_handler.close()


def test_child_terminal_original_writes_file_only_context(tmp_path) -> None:
    configuration = TranslationRuntimeConfig(
        target_language="zh-CN",
        self_target_languages=("zh-CN", "ja"),
    )
    owner, _chatbox, _ui_messages, config_owner = make_owner(configuration=configuration)
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    log_file = tmp_path / "terminal-context.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger = logging.getLogger(f"test.projection.terminal.context.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.projection.terminal.context.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=_RuntimeLogSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )
    owner.diagnostics.runtime_logging = runtime_logging
    children = self_children(config_owner)
    context_texts = ("어제 뭐 했어",)

    try:
        owner.record_child_terminal_conversation(
            children[0],
            "cancelled",
            context_texts=context_texts,
        )
        owner.record_child_terminal_conversation(
            children[1],
            "cancelled",
            context_texts=context_texts,
        )
        file_handler.flush()

        live = stream.getvalue()
        persisted = log_file.read_text(encoding="utf-8")
        assert live.count("[Conversation]") == 1
        assert "[Context]" not in live
        assert "어제 뭐 했어" not in live
        assert persisted.count("[Context]") == 1
        assert "context_count=1" in persisted
        assert '"어제 뭐 했어"' in persisted
    finally:
        runtime_logging.close()
        file_handler.close()


@pytest.mark.asyncio
async def test_translated_peer_projects_overlay_and_ui_but_hard_denies_chatbox() -> None:
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(overlay=overlay)
    translation = Translation(
        utterance_id=uuid4(),
        text="translated",
        source_text="source text",
        source_language="ja",
        target_language="en",
        channel="peer",
    )

    await admit_and_project_single_translation(
        owner,
        submission(
            config_owner,
            channel="peer",
            outcome="translated",
            translation=translation,
        ),
    )
    await owner.output_runtime.wait_for_peer_output_idle()

    assert [event.type for event in ui_messages.events] == [UIEventType.TRANSLATION_DONE]
    assert [getattr(event, "type") for event in overlay.events] == [
        "translation_final",
        "utterance_closed",
    ]
    assert chatbox.messages == []
    peer_decisions = [
        decision
        for decision in owner.routing_decisions
        if decision.route == "self_chatbox" and decision.publication_kind == "peer_subtitle"
    ]
    assert len(peer_decisions) == 1
    assert peer_decisions[0].reason == "peer_chatbox_denied"


@pytest.mark.asyncio
async def test_peer_source_only_projects_transcript_and_denial_once() -> None:
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(overlay=overlay)

    receipt = await admit_and_project_single_translation(
        owner, submission(config_owner, channel="peer", outcome="source_only")
    )
    await owner.output_runtime.wait_for_peer_output_idle()

    assert receipt.clear_runtime_latency_bookkeeping
    assert [getattr(event, "type") for event in overlay.events] == [
        "peer_transcript_final",
        "utterance_closed",
    ]
    assert ui_messages.events == []
    assert chatbox.messages == []
    assert [decision.decision for decision in owner.routing_decisions] == [
        "published",
        "published",
        "denied",
        "published",
        "published",
    ]
    assert (
        next(
            decision.reason for decision in owner.routing_decisions if decision.decision == "denied"
        )
        == "peer_chatbox_denied"
    )


@pytest.mark.asyncio
async def test_self_failure_with_fallback_projects_incomplete_close_and_source_chatbox() -> None:
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(
        configuration=replace(
            TranslationRuntimeConfig(),
            fallback_transcript_only=True,
        ),
        overlay=overlay,
    )

    await admit_and_project_single_translation(
        owner, submission(config_owner, channel="self", outcome="failed")
    )

    assert getattr(overlay.events[0], "type") == "utterance_closed"
    assert not getattr(overlay.events[0], "is_final")
    assert [message.text for message in chatbox.messages] == ["source text"]
    assert [event.type for event in ui_messages.events] == [UIEventType.OSC_SENT]


@pytest.mark.asyncio
async def test_stale_peer_completion_only_denies_chatbox_and_requests_turn_cleanup() -> None:
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(overlay=overlay)

    receipt = await owner.project_translation_result(
        submission(
            config_owner,
            channel="peer",
            outcome="failed",
            failure_code="stale_provider_completion",
        )
    )

    assert receipt.complete_peer_logical_turn
    assert overlay.events == []
    assert chatbox.messages == []
    assert ui_messages.events == []
    assert [decision.reason for decision in owner.routing_decisions] == ["peer_chatbox_denied"]


@pytest.mark.asyncio
async def test_overlay_failure_does_not_suppress_self_ui_or_chatbox() -> None:
    overlay = RecordingOverlay(fail=True)
    owner, chatbox, ui_messages, config_owner = make_owner(overlay=overlay)
    translation = Translation(
        utterance_id=uuid4(),
        text="translated",
        source_text="source text",
        channel="self",
    )

    await admit_and_project_single_translation(
        owner,
        submission(
            config_owner,
            channel="self",
            outcome="translated",
            translation=translation,
        ),
    )

    assert [event.type for event in ui_messages.events] == [
        UIEventType.TRANSLATION_DONE,
        UIEventType.OSC_SENT,
    ]
    assert [message.text for message in chatbox.messages] == ["source text (translated)"]
    assert any(
        decision.reason == "destination_publish_failed" for decision in owner.routing_decisions
    )


def test_source_owner_reuse_keeps_exact_and_soft_boundary_meanings_distinct() -> None:
    owner, _chatbox, _ui_messages, _configuration = make_owner()
    assert owner.soft_reuse_mode("hello", "hello") == "exact"
    assert owner.soft_reuse_mode(" hello ", "hello...") == "soft_boundary"
    assert owner.soft_reuse_mode("hello", "hello?") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_status", "primary_source_revision", "cached_language", "expected_secondary"),
    [
        ("pending", 1, None, ""),
        ("failed", 1, None, ""),
        ("ready", 0, None, ""),
        ("pending", 1, "en", ""),
        ("pending", 1, "ja", ""),
    ],
)
async def test_closed_self_turn_uses_only_current_target_without_unowned_live_cache(
    primary_status, primary_source_revision, cached_language, expected_secondary
) -> None:
    presenter = OverlayPresenter(calibration=OverlayCalibration())
    owner, chatbox, _ui_messages, configuration = make_owner(
        configuration=TranslationRuntimeConfig(
            target_language="en",
            self_target_languages=("en", "ja"),
            chatbox_include_source=False,
            self_source_mode="auto",
        ),
        overlay=presenter,
    )
    turn_id = uuid4()
    primary = Translation(turn_id, "current primary", source_language="ja", target_language="en")
    secondary = Translation(
        uuid4(), "secondary translation", source_language="ko", target_language="ja"
    )
    snapshot = SelfTurnPresentation(
        utterance_id=turn_id,
        turn_generation=0,
        turn_order=0,
        revision=1,
        source_revision=1,
        source_text="current source",
        source_language="ko",
        source_closed=True,
        status="active",
        targets=(
            SelfTurnTargetPresentation(
                "en",
                primary_source_revision,
                primary_status,
                primary if primary_status == "ready" else None,
            ),
            SelfTurnTargetPresentation("ja", 1, "ready", secondary),
        ),
        created_at=10.0,
    )
    try:
        if cached_language is not None:
            await presenter.emit(
                OverlayEventAdapter().self_active_update(
                    utterance_id=turn_id,
                    occupant_key=f"self:{turn_id}",
                    text="previous source",
                    secondary_text=(
                        "cached primary" if cached_language == "en" else "cached secondary"
                    ),
                    source_language="ko",
                    target_language=cached_language,
                )
            )
        await owner.project_self_turn(snapshot, configuration.snapshot(), source="Mic")
        await until(
            lambda: any(
                block.primary_text == snapshot.source_text for block in presenter.snapshot().blocks
            )
        )
        block = presenter.snapshot().blocks[0]
        assert block.primary_language == "ko"
        assert block.secondary_text == expected_secondary
        assert block.secondary_language == ("en" if expected_secondary else None)
        assert chatbox.messages[-1].text == "secondary translation"
        await owner.project_self_turn(
            replace(
                snapshot,
                revision=2,
                source_closed=True,
                status="complete",
                targets=(
                    SelfTurnTargetPresentation("en", 1, "ready", primary),
                    snapshot.targets[1],
                ),
            ),
            configuration.snapshot(),
            source="Mic",
        )
        await until(
            lambda: any(block.block_variant == "finalized" for block in presenter.snapshot().blocks)
        )
        block = presenter.snapshot().blocks[0]
        assert block.primary_language == "ko"
        assert block.secondary_text == "current primary"
        assert block.secondary_language == "en"
        assert chatbox.messages[-1].text == "current primary\nsecondary translation"
    finally:
        await owner.output_runtime.close()
        await presenter.close()


@pytest.mark.asyncio
async def test_retired_peer_generation_blocks_source_only_projection() -> None:
    overlay = RecordingOverlay()
    owner, chatbox, ui_messages, config_owner = make_owner(overlay=overlay)
    owner.output_runtime.retire_peer_generation(1)

    receipt = await owner.project_translation_result(
        submission(config_owner, channel="peer", outcome="source_only")
    )
    await owner.output_runtime.wait_for_peer_output_idle()

    assert receipt.clear_runtime_latency_bookkeeping
    assert overlay.events == []
    assert ui_messages.events == []
    assert chatbox.messages == []
    assert any(
        decision.reason == "publication_generation_retired" for decision in owner.routing_decisions
    )


@pytest.mark.asyncio
async def test_retired_generation_rejects_active_queued_and_late_ui_batches() -> None:
    owner, _chatbox, _ui_messages, _config_owner = make_owner()
    destination: asyncio.Queue[UIEvent] = asyncio.Queue(maxsize=1)
    filler = UIEvent(UIEventType.ERROR)
    destination.put_nowait(filler)
    ui_owner = TranslationUiMessageQueue(destination, owner.output_runtime)
    owner.ui_messages = ui_owner
    first_parent = uuid4()
    queued_parent = uuid4()

    first = await owner.publish_ui(
        TranslationUiMessage(
            event_type=UIEventType.TRANSCRIPT_FINAL,
            utterance_id=first_parent,
            payload=Transcript(
                utterance_id=first_parent,
                text="first",
                is_final=True,
                channel="peer",
                publication_generation=1,
                source_order=1,
            ),
            channel="peer",
            publication_generation=1,
            source_order=1,
            parent_utterance_id=first_parent,
        )
    )
    while ui_owner._active_peer_batch is None:
        await asyncio.sleep(0)
    queued = await owner.publish_ui(
        TranslationUiMessage(
            event_type=UIEventType.TRANSLATION_DONE,
            utterance_id=queued_parent,
            payload=Translation(
                utterance_id=queued_parent,
                text="queued",
                channel="peer",
            ),
            channel="peer",
            publication_generation=1,
            source_order=2,
            parent_utterance_id=queued_parent,
        )
    )
    owner.output_runtime.retire_peer_generation(1)
    await ui_owner.wait_for_idle()
    late = await owner.publish_ui(
        TranslationUiMessage(
            event_type=UIEventType.TRANSLATION_DONE,
            utterance_id=uuid4(),
            payload=Translation(
                utterance_id=uuid4(),
                text="late",
                channel="peer",
            ),
            channel="peer",
            publication_generation=1,
            source_order=3,
        )
    )

    assert first is not None and first.decision.reason == "accepted_handoff"
    assert queued is not None and queued.decision.reason == "accepted_handoff"
    assert destination.qsize() == 1
    assert destination.get_nowait() is filler
    assert late is not None and late.decision.reason == "publication_generation_retired"
    retired_parents = {
        decision.metadata["parent_utterance_id"]
        for decision in owner.output_runtime.routing_decisions
        if decision.reason == "publication_generation_retired"
    }
    assert str(first_parent) in retired_parents
    assert str(queued_parent) in retired_parents
    await owner.output_runtime.close()


@pytest.mark.asyncio
async def test_peer_error_cannot_bypass_one_slot_source_order_or_retirement() -> None:
    owner, _chatbox, _ui_messages, _config_owner = make_owner()
    destination: asyncio.Queue[UIEvent] = asyncio.Queue(maxsize=1)
    ui_owner = TranslationUiMessageQueue(destination, owner.output_runtime)
    owner.ui_messages = ui_owner
    owner.output_runtime.activate_peer_generation(5)
    first_parent = uuid4()
    second_parent = uuid4()

    for parent_id, source_order in ((first_parent, 1), (second_parent, 2)):
        await owner.publish_ui(
            TranslationUiMessage(
                event_type=UIEventType.TRANSCRIPT_FINAL,
                utterance_id=parent_id,
                payload=Transcript(
                    utterance_id=parent_id,
                    text=f"source-{source_order}",
                    is_final=True,
                    channel="peer",
                    publication_generation=5,
                    source_order=source_order,
                ),
                channel="peer",
                publication_generation=5,
                source_order=source_order,
                parent_utterance_id=parent_id,
            )
        )
    unrelated_error = await ui_owner.publish(UIEvent(UIEventType.ERROR, channel="peer"))
    while destination.empty():
        await asyncio.sleep(0)

    assert destination.get_nowait().type is UIEventType.TRANSCRIPT_FINAL
    await ui_owner.wait_for_idle()
    assert destination.get_nowait().type is UIEventType.TRANSCRIPT_FINAL
    assert unrelated_error is not None
    assert unrelated_error.decision.reason == "missing_peer_publication_identity"

    late_id = uuid4()
    owner.output_runtime.retire_peer_generation(5)
    late_final = await owner.publish_ui(
        TranslationUiMessage(
            event_type=UIEventType.TRANSCRIPT_FINAL,
            utterance_id=late_id,
            payload=Transcript(
                utterance_id=late_id,
                text="late",
                is_final=True,
                channel="peer",
                publication_generation=5,
                source_order=3,
            ),
            channel="peer",
            publication_generation=5,
            source_order=3,
        )
    )
    late_error = await ui_owner.publish(UIEvent(UIEventType.ERROR, channel="peer"))

    assert late_error is not None
    assert late_final is not None
    assert late_final.decision.reason == "publication_generation_retired"
    assert late_error.decision.reason == "missing_peer_publication_identity"
    assert destination.empty()
    await owner.output_runtime.close()


@pytest.mark.asyncio
async def test_peer_ui_accepts_earlier_parent_terminal_after_later_source() -> None:
    owner, _chatbox, _ui_messages, _config_owner = make_owner()
    destination: asyncio.Queue[UIEvent] = asyncio.Queue()
    ui_owner = TranslationUiMessageQueue(destination, owner.output_runtime)
    owner.ui_messages = ui_owner
    first_parent = uuid4()
    first_child = uuid4()
    second_parent = uuid4()
    second_child = uuid4()

    for parent_id, child_id, source_order in (
        (first_parent, first_child, 1),
        (second_parent, second_child, 2),
    ):
        await owner.publish_ui(
            TranslationUiMessage(
                event_type=UIEventType.TRANSCRIPT_FINAL,
                utterance_id=child_id,
                payload=Transcript(
                    utterance_id=child_id,
                    text=f"source-{source_order}",
                    is_final=True,
                    channel="peer",
                    publication_generation=1,
                    source_order=source_order,
                ),
                channel="peer",
                publication_generation=1,
                source_order=source_order,
                parent_utterance_id=parent_id,
            )
        )
        await ui_owner.wait_for_idle()

    terminal = await owner.publish_ui(
        TranslationUiMessage(
            event_type=UIEventType.TRANSLATION_DONE,
            utterance_id=first_child,
            payload=Translation(
                utterance_id=first_child,
                text="translated-first",
                channel="peer",
            ),
            channel="peer",
            publication_generation=1,
            source_order=1,
            parent_utterance_id=first_parent,
        )
    )
    await ui_owner.wait_for_idle()

    events = [destination.get_nowait() for _ in range(destination.qsize())]
    assert [event.type for event in events] == [
        UIEventType.TRANSCRIPT_FINAL,
        UIEventType.TRANSCRIPT_FINAL,
        UIEventType.TRANSLATION_DONE,
    ]
    assert terminal is not None and terminal.decision.reason == "accepted_handoff"
    await owner.output_runtime.close()


@pytest.mark.asyncio
async def test_peer_translation_receipt_exposes_ui_handoff_and_submission_history() -> None:
    owner, _chatbox, _ui_messages, config_owner = make_owner()
    destination: asyncio.Queue[UIEvent] = asyncio.Queue(maxsize=1)
    ui_owner = TranslationUiMessageQueue(destination, owner.output_runtime)
    owner.ui_messages = ui_owner
    translation = Translation(
        utterance_id=uuid4(),
        text="translated",
        source_text="source",
        source_language="ja",
        target_language="en",
        channel="peer",
    )

    receipt = await owner.project_translation_result(
        submission(
            config_owner,
            channel="peer",
            outcome="translated",
            translation=translation,
        )
    )
    await ui_owner.wait_for_idle()

    assert receipt.ui_publication_result is not None
    assert receipt.ui_publication_result.decision.reason == "accepted_handoff"
    assert destination.get_nowait().utterance_id == translation.utterance_id
    decisions = [
        decision
        for decision in owner.output_runtime.routing_decisions
        if decision.route == "conversation_feed"
    ]
    assert [decision.reason for decision in decisions] == [
        "accepted_handoff",
        "ui_queue_submitted",
    ]
    assert decisions[-1].metadata["physical_ack"] is False
    await owner.output_runtime.close()
