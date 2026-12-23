from __future__ import annotations

import asyncio
import importlib
from dataclasses import dataclass, field, replace
from typing import cast
from uuid import uuid4

import pytest

from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE
from puripuly_heart.core.orchestrator.configuration import TranslationRuntimeConfig
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.core.overlay.presenter import (
    PEER_REPLACEMENT_INTERVAL_SECONDS,
    OverlayPresenter,
)
from puripuly_heart.core.overlay.sink import (
    OverlayApplicationReceipt,
    OverlayEventAdapter,
    OverlayEventUnion,
    OverlayPublicationScope,
    UtteranceClosed,
)
from puripuly_heart.core.runtime.output_batch import OUTPUT_BATCH_MAX_UNSENT
from puripuly_heart.domain.events import SelfTurnPresentation, SelfTurnTargetPresentation
from puripuly_heart.domain.models import OSCMessage, Transcript, Translation
from tests.helpers.fakes import FakeSender


def _output_runtime_class():
    runtime_module = importlib.import_module("puripuly_heart.core.runtime")
    output_runtime = getattr(runtime_module, "OutputRuntime", None)
    assert output_runtime is not None
    return output_runtime


@dataclass(slots=True)
class RecordingChatbox:
    messages: list[OSCMessage] = field(default_factory=list)
    immediate_messages: list[str] = field(default_factory=list)
    typing: list[bool] = field(default_factory=list)
    typing_reasons: set[str] = field(default_factory=set)
    clear_typing_reasons_calls: int = 0
    drop_pending_calls: int = 0

    def enqueue(self, message: OSCMessage) -> None:
        self.messages.append(message)

    def send_immediate(self, text: str) -> tuple[bool, None]:
        self.immediate_messages.append(text)
        return True, None

    def send_typing(self, is_typing: bool) -> None:
        self.typing.append(is_typing)

    def set_typing_reason(self, reason: str, active: bool) -> None:
        self.typing.append(active)
        if active:
            self.typing_reasons.add(reason)
        else:
            self.typing_reasons.discard(reason)

    def clear_typing_reasons(self) -> None:
        self.clear_typing_reasons_calls += 1
        if self.typing_reasons:
            self.typing.append(False)
        self.typing_reasons.clear()

    async def run_flush_loop(self) -> None:
        await asyncio.Event().wait()

    def drop_pending(self) -> None:
        self.drop_pending_calls += 1


class DropPendingFailsOnceChatbox(RecordingChatbox):
    def __init__(self) -> None:
        super().__init__()
        self.fail_next_drop = True

    def drop_pending(self) -> None:
        self.drop_pending_calls += 1
        if self.fail_next_drop:
            self.fail_next_drop = False
            raise RuntimeError("drop pending failed")


class ClearTypingFailsOnceChatbox(RecordingChatbox):
    def __init__(self) -> None:
        super().__init__()
        self.fail_next_clear = True

    def clear_typing_reasons(self) -> None:
        self.clear_typing_reasons_calls += 1
        if self.fail_next_clear:
            self.fail_next_clear = False
            raise RuntimeError("clear typing reasons failed")
        if self.typing_reasons:
            self.typing.append(False)
        self.typing_reasons.clear()


class CleanupFailsOnceChatbox(RecordingChatbox):
    def __init__(self) -> None:
        super().__init__()
        self.fail_next_clear = True
        self.fail_next_drop = True

    def clear_typing_reasons(self) -> None:
        self.clear_typing_reasons_calls += 1
        if self.fail_next_clear:
            self.fail_next_clear = False
            raise RuntimeError("clear typing reasons failed")
        self.typing_reasons.clear()

    def drop_pending(self) -> None:
        self.drop_pending_calls += 1
        if self.fail_next_drop:
            self.fail_next_drop = False
            raise RuntimeError("drop pending failed")


class FailingFlushChatbox(RecordingChatbox):
    async def run_flush_loop(self) -> None:
        raise RuntimeError("flush task failed")


class FailingEnqueueChatbox(RecordingChatbox):
    def enqueue(self, message: OSCMessage) -> None:
        raise RuntimeError("chatbox failed with secret-publication-text")


class FailingChatboxControls(RecordingChatbox):
    def send_immediate(self, text: str) -> bool:
        raise RuntimeError("immediate failed with secret-system-text")

    def set_typing_reason(self, reason: str, active: bool) -> None:
        raise RuntimeError("typing reason failed")

    def clear_typing_reasons(self) -> None:
        raise RuntimeError("typing clear failed")


class CloseAwareBridge:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.close_calls = 0

    async def run(self) -> None:
        self.started.set()
        await asyncio.Event().wait()

    async def wait_started(self) -> None:
        await self.started.wait()

    def close(self) -> None:
        self.close_calls += 1


class CloseFailsOnceBridge(CloseAwareBridge):
    def __init__(self) -> None:
        super().__init__()
        self.fail_next_close = True

    def close(self) -> None:
        self.close_calls += 1
        if self.fail_next_close:
            self.fail_next_close = False
            raise RuntimeError("bridge close failed")


class FailingRunBridge(CloseAwareBridge):
    async def run(self) -> None:
        self.started.set()
        raise RuntimeError("bridge run failed")


class FailingBeforeStartedBridge:
    def __init__(self, failure: RuntimeError) -> None:
        self.failure = failure
        self.blocker = asyncio.Event()
        self.close_calls = 0

    async def run(self) -> None:
        raise self.failure

    async def wait_started(self) -> None:
        await self.blocker.wait()

    def close(self) -> None:
        self.close_calls += 1


@dataclass(slots=True)
class RecordingOverlaySink:
    events: list[OverlayEventUnion] = field(default_factory=list)

    async def emit(self, event: OverlayEventUnion) -> None:
        self.events.append(event)


class FailingOverlaySink(RecordingOverlaySink):
    async def emit(self, event: OverlayEventUnion) -> None:
        raise RuntimeError("overlay destination failed with secret-output-text")


class BlockingOverlaySink(RecordingOverlaySink):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()

    async def emit(self, event: OverlayEventUnion) -> None:
        self.events.append(event)
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class AppliedOnCancelOverlaySink(BlockingOverlaySink):
    def __init__(self) -> None:
        super().__init__()
        self.receipts: dict[str, OverlayApplicationReceipt] = {}

    async def emit(self, event: OverlayEventUnion) -> None:
        try:
            await super().emit(event)
        except asyncio.CancelledError:
            self.receipts[event.event_id] = OverlayApplicationReceipt(
                stage="application_accepted",
                outcome="applied",
                publication_id=event.event_id,
                scene_revision=1,
            )
            raise

    def application_receipt(self, publication_id: str) -> OverlayApplicationReceipt | None:
        return self.receipts.get(publication_id)


class PacedOverlaySink(RecordingOverlaySink):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def emit(self, _event: OverlayEventUnion) -> None:
        raise AssertionError("Peer writer must use presenter registration")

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


class CloseRaceFailingOverlaySink(RecordingOverlaySink):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def emit(self, event: OverlayEventUnion) -> None:
        self.events.append(event)
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            raise RuntimeError("destination failure during close") from exc


def _overlay_event(
    *,
    event_id: str,
    channel: str,
    seq: int = 1,
    parent_utterance_id=None,
    turn_kind=None,
    turn_order=None,
    retained_payload_bytes: int = 0,
) -> UtteranceClosed:
    return UtteranceClosed(
        event_id=event_id,
        seq=seq,
        utterance_id=uuid4(),
        channel=channel,
        created_at=10.0,
        is_final=True,
        parent_utterance_id=parent_utterance_id,
        turn_kind=turn_kind,
        turn_generation=0 if turn_order is not None else None,
        turn_order=turn_order,
        target_index=0,
        target_count=1,
        retained_payload_bytes=retained_payload_bytes,
    )


async def _publish_peer_overlay(owner, event, *, source_order: int = 1):
    owner.activate_peer_generation(1)
    return await owner.publish_overlay_event(
        event,
        publication_generation=1,
        source_order=source_order,
    )


@pytest.mark.asyncio
async def test_output_runtime_starts_flush_loop_and_drops_chatbox_backlog_on_close() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start(auto_flush_chatbox=True)
    task = owner.chatbox_flush_task
    await asyncio.sleep(0)

    assert task is not None

    await owner.close()

    assert task.done()
    assert owner.chatbox_flush_task is None
    assert chatbox.clear_typing_reasons_calls == 1
    assert chatbox.drop_pending_calls == 1
    assert owner.state == "closed"


@pytest.mark.asyncio
async def test_output_runtime_denies_peer_chatbox_without_user_text() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    observed: list[object] = []
    owner = OutputRuntime(
        chatbox=chatbox,
        clock=FakeClock(_now=10.0),
        routing_observer=observed.append,
    )
    utterance_id = uuid4()

    await owner.start()
    result = await owner.publish_chatbox(
        publication_id=utterance_id,
        channel="peer",
        transcript_text="secret peer transcript",
        translation_text="secret peer translation",
        include_source=True,
    )

    assert result.message is None
    assert result.decision.decision == "denied"
    assert result.decision.route == "self_chatbox"
    assert result.decision.publication_id == str(utterance_id)
    assert result.decision.publication_kind == "peer_subtitle"
    assert result.decision.reason == "peer_chatbox_denied"
    assert chatbox.messages == []
    assert chatbox.typing == []
    assert owner.routing_decisions[-1] == result.decision
    assert observed == [result.decision]
    assert "secret peer transcript" not in repr(result.decision)
    assert "secret peer translation" not in repr(result.decision)


@pytest.mark.asyncio
async def test_output_runtime_isolates_chatbox_failure_with_safe_diagnostics() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=FailingEnqueueChatbox(),
        clock=FakeClock(_now=10.0),
    )

    await owner.start()
    self_result = await owner.publish_chatbox(
        publication_id=uuid4(),
        channel="self",
        transcript_text="secret-publication-text",
        translation_text=None,
        include_source=True,
    )
    system_result = owner.publish_system_disclosure_chatbox(
        text="secret-system-disclosure",
    )

    assert self_result.decision.reason == "destination_publish_failed"
    assert self_result.decision.metadata["error_type"] == "RuntimeError"
    assert "secret-publication-text" not in repr(self_result.decision)
    assert system_result.decision.reason == "destination_publish_failed"
    assert "secret-system-disclosure" not in repr(system_result.decision)


@pytest.mark.asyncio
async def test_output_runtime_owns_typing_and_immediate_system_side_effects() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    owner.set_self_chatbox_typing_reason("manual_input", True)
    owner.set_self_chatbox_typing_reason("manual_input", False)
    owner.set_self_chatbox_typing_reason("manual_submit:1", True)
    owner.clear_self_chatbox_typing_reasons()
    assert owner.routing_decisions == ()
    disclosure_id = uuid4()
    immediate = owner.publish_system_immediate_chatbox(
        text="PuriPuly ON!",
        disclosure_id=disclosure_id,
    )
    duplicate = owner.publish_system_immediate_chatbox(
        text="PuriPuly ON!",
        disclosure_id=disclosure_id,
    )

    assert immediate.decision.decision == "published"
    assert duplicate.decision.reason == "duplicate_publication"
    assert chatbox.typing_reasons == set()
    assert chatbox.clear_typing_reasons_calls == 1
    assert chatbox.immediate_messages == ["PuriPuly ON!"]
    assert [decision.metadata["channel"] for decision in owner.routing_decisions] == [
        "system",
        "system",
    ]


@pytest.mark.parametrize(
    "entrypoint",
    ["publish_system_immediate_chatbox", "publish_system_disclosure_chatbox"],
)
def test_disabled_activation_notice_records_skip_before_redaction_or_delivery(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    observed = []
    owner = OutputRuntime(
        chatbox=chatbox,
        activation_notice_enabled=False,
        routing_observer=observed.append,
    )
    disclosure_id = uuid4()

    def reject_redaction(_text: str) -> str:
        pytest.fail("Disabled activation notices must not be redacted")

    monkeypatch.setattr(
        "puripuly_heart.core.runtime.output._redact_chatbox_disclosure_text",
        reject_redaction,
    )
    result = getattr(owner, entrypoint)(
        text="provider_response_body={'token':'notice-secret'}",
        disclosure_id=disclosure_id,
    )

    assert result.decision.decision == "skipped"
    assert result.decision.reason == "activation_notice_disabled"
    assert result.decision.publication_id == str(disclosure_id)
    assert result.decision.metadata["channel"] == "system"
    assert result.message is None
    assert observed == [result.decision]
    assert list(owner.routing_decisions) == [result.decision]
    assert "notice-secret" not in repr(result.decision)
    assert chatbox.messages == []
    assert chatbox.immediate_messages == []


@pytest.mark.parametrize(
    "entrypoint",
    ["publish_system_immediate_chatbox", "publish_system_disclosure_chatbox"],
)
def test_reenabled_activation_notices_do_not_replay_or_retire_skipped_identity(
    entrypoint: str,
) -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock()
    sender = FakeSender()
    chatbox = ChatboxPaginator(sender=sender, clock=clock, max_chars=10)
    owner = OutputRuntime(chatbox=chatbox, clock=clock, activation_notice_enabled=False)
    disclosure_id = uuid4()
    publish = getattr(owner, entrypoint)

    skipped = publish(text="activation notice", disclosure_id=disclosure_id)
    owner.activation_notice_enabled = True
    chatbox.process_due()

    assert skipped.decision.reason == "activation_notice_disabled"
    assert sender.sent == []

    restored = publish(text="activation notice", disclosure_id=disclosure_id)
    owner.activation_notice_enabled = False
    duplicate = publish(text="activation notice", disclosure_id=disclosure_id)

    assert restored.decision.decision == "published"
    assert duplicate.decision.reason == "duplicate_publication"
    if entrypoint == "publish_system_immediate_chatbox":
        assert sender.sent == ["activation notice"]
    else:
        assert sender.sent == ["activation"]
        clock.advance(chatbox.page_interval_s)
        chatbox.process_due()
        assert sender.sent == ["activation", "notice"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entrypoint",
    ["publish_system_immediate_chatbox", "publish_system_disclosure_chatbox"],
)
async def test_disabled_activation_notice_preserves_closed_runtime_reason(entrypoint: str) -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, activation_notice_enabled=False)
    await owner.close()

    result = getattr(owner, entrypoint)(text="activation notice")

    assert result.decision.reason == "output_runtime_closed"
    assert chatbox.messages == []
    assert chatbox.immediate_messages == []


@pytest.mark.asyncio
async def test_disabled_activation_notices_leave_self_pagination_typing_and_overlay_live() -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock()
    sender = FakeSender()
    chatbox = ChatboxPaginator(sender=sender, clock=clock)
    overlay = RecordingOverlaySink()
    owner = OutputRuntime(
        chatbox=chatbox,
        clock=clock,
        overlay_sink=overlay,
        activation_notice_enabled=False,
    )
    ordinary = await owner.publish_chatbox(
        publication_id=uuid4(),
        channel="self",
        transcript_text="ordinary speech " * 30,
        translation_text=None,
        include_source=True,
    )
    owner.set_self_chatbox_typing_reason("manual_input", True)
    immediate = owner.publish_system_immediate_chatbox(text="PuriPuly ON!")
    disclosure = owner.publish_system_disclosure_chatbox(text="Listen peer disclosure")
    event = _overlay_event(event_id="self-with-notices-off", channel="self")
    overlay_result = await owner.publish_overlay_event(event)
    owner.set_self_chatbox_typing_reason("manual_input", False)

    assert ordinary.decision.decision == "published"
    assert overlay_result.decision.decision == "published"
    assert overlay.events == [event]
    assert sender.typing == [True, False]
    assert immediate.decision.reason == "activation_notice_disabled"
    assert disclosure.decision.reason == "activation_notice_disabled"
    assert len(sender.sent) == 1

    owner.activation_notice_enabled = True
    for _ in range(20):
        clock.advance(chatbox.page_interval_s)
        chatbox.process_due()

    assert len(sender.sent) > 1
    assert all("PuriPuly ON!" not in text for text in sender.sent)
    assert all("Listen peer disclosure" not in text for text in sender.sent)
    assert all("ordinary speech" in text for text in sender.sent)
    await owner.close()


@pytest.mark.asyncio
async def test_output_runtime_isolates_typing_and_immediate_failures(caplog) -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(chatbox=FailingChatboxControls(), clock=FakeClock(_now=10.0))

    await owner.start()
    owner.set_self_chatbox_typing_reason("manual_input", True)
    owner.clear_self_chatbox_typing_reasons()
    immediate = owner.publish_system_immediate_chatbox(text="secret-system-text")

    diagnostics = [
        getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)[0]
        for record in caplog.records
        if hasattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE)
    ]
    assert [diagnostic.operation for diagnostic in diagnostics] == [
        "typing_reason",
        "typing_clear",
        "publish",
    ]
    assert all(diagnostic.code == "destination_publish_failed" for diagnostic in diagnostics)
    assert all("publication_id" not in diagnostic.fields for diagnostic in diagnostics[:2])
    assert len(owner.routing_decisions) == 1
    assert immediate.decision.reason == "destination_publish_failed"
    assert "secret-system-text" not in repr(immediate.decision)


@pytest.mark.asyncio
async def test_output_runtime_rejects_typing_and_immediate_after_close() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    await owner.close()
    owner.set_self_chatbox_typing_reason("manual_input", True)
    owner.clear_self_chatbox_typing_reasons()
    immediate = owner.publish_system_immediate_chatbox(text="PuriPuly ON!")

    assert immediate.decision.reason == "output_runtime_closed"
    assert chatbox.typing == []
    assert chatbox.clear_typing_reasons_calls == 1
    assert chatbox.immediate_messages == []


@pytest.mark.asyncio
async def test_output_runtime_close_retires_active_typing_reason() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    owner.set_self_chatbox_typing_reason("manual_input", True)
    await owner.close()

    assert chatbox.typing == [True, False]
    assert chatbox.typing_reasons == set()
    assert chatbox.clear_typing_reasons_calls == 1
    assert owner.state == "closed"
    assert not owner.has_resources


@pytest.mark.asyncio
async def test_output_runtime_delivers_channel_separate_overlay_events_in_order() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = RecordingOverlaySink()
    observed: list[object] = []
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
        routing_observer=observed.append,
    )
    self_event = _overlay_event(
        event_id="self-final",
        channel="self",
    )
    peer_event = _overlay_event(
        event_id="peer-final",
        channel="peer",
    )

    await owner.start()
    self_result = await owner.publish_overlay_event(self_event)
    peer_result = await _publish_peer_overlay(owner, peer_event)
    await owner.wait_for_peer_output_idle()

    assert overlay.events == [self_event, peer_event]
    assert self_result.decision.decision == "published"
    assert self_result.decision.publication_kind == "self_utterance"
    assert peer_result.decision.decision == "published"
    assert peer_result.decision.publication_kind == "peer_subtitle"
    assert [decision.publication_id for decision in owner.routing_decisions] == [
        "self-final",
        "peer-final",
        "peer-final",
    ]
    assert tuple(observed) == owner.routing_decisions
    assert any(
        decision.decision == "published"
        and decision.route == "subtitle_overlay"
        and decision.publication_id == "peer-final"
        for decision in observed
    )


@pytest.mark.asyncio
async def test_output_runtime_rejects_invalid_overlay_contract_at_ingress() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )
    missing_channel = UtteranceClosed(
        event_id="missing-channel",
        seq=1,
        utterance_id=uuid4(),
        channel=None,
        created_at=10.0,
        is_final=True,
    )

    await owner.start()
    with pytest.raises(TypeError, match="overlay event contract"):
        await owner.publish_overlay_event(cast(OverlayEventUnion, object()))
    with pytest.raises(ValueError, match="product channel"):
        await owner.publish_overlay_event(missing_channel)


@pytest.mark.asyncio
async def test_output_runtime_suppresses_duplicate_chatbox_and_overlay_delivery() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    overlay = RecordingOverlaySink()
    owner = OutputRuntime(
        chatbox=chatbox,
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
    )
    utterance_id = uuid4()
    event = _overlay_event(
        event_id="terminal-child-final",
        channel="peer",
    )

    await owner.start()
    first_chatbox = await owner.publish_chatbox(
        publication_id=utterance_id,
        channel="self",
        transcript_text="source",
        translation_text="translation",
        include_source=False,
    )
    duplicate_chatbox = await owner.publish_chatbox(
        publication_id=utterance_id,
        channel="self",
        transcript_text="source",
        translation_text="translation",
        include_source=False,
    )
    first_overlay = await _publish_peer_overlay(owner, event)
    duplicate_overlay = await _publish_peer_overlay(owner, event)
    await owner.wait_for_peer_output_idle()

    assert first_chatbox.decision.decision == "published"
    assert duplicate_chatbox.decision.reason == "duplicate_publication"
    assert len(chatbox.messages) == 1
    assert first_overlay.decision.decision == "published"
    assert duplicate_overlay.decision.reason == "duplicate_publication"
    assert overlay.events == [event]


@pytest.mark.asyncio
async def test_output_runtime_accepts_distinct_parent_presentation_revisions_once() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))
    parent_id = uuid4()

    first = await owner.publish_chatbox(
        publication_id=parent_id,
        channel="self",
        transcript_text="",
        translation_text="first",
        include_source=False,
        presentation_revision=1,
        turn_generation=2,
        turn_order=7,
        target_indexes=(1,),
        target_languages=("ja",),
    )
    complete = await owner.publish_chatbox(
        publication_id=parent_id,
        channel="self",
        transcript_text="",
        translation_text="first\nsecond",
        include_source=False,
        presentation_revision=2,
        turn_generation=2,
        turn_order=7,
        target_indexes=(0, 1),
        target_languages=("zh-CN", "ja"),
    )
    duplicate_complete = await owner.publish_chatbox(
        publication_id=parent_id,
        channel="self",
        transcript_text="",
        translation_text="first\nsecond",
        include_source=False,
        presentation_revision=2,
        turn_generation=2,
        turn_order=7,
        target_indexes=(0, 1),
        target_languages=("zh-CN", "ja"),
    )

    assert first.decision.decision == "published"
    assert complete.decision.decision == "published"
    assert duplicate_complete.decision.reason == "duplicate_publication"
    assert duplicate_complete.decision.publication_id == str(parent_id)
    assert duplicate_complete.decision.metadata["presentation_revision"] == 2
    assert duplicate_complete.decision.metadata["turn_generation"] == 2
    assert duplicate_complete.decision.metadata["turn_order"] == 7
    assert duplicate_complete.decision.metadata["target_indexes"] == "0,1"
    assert duplicate_complete.decision.metadata["target_languages"] == "zh-CN,ja"
    assert [message.utterance_id for message in chatbox.messages] == [parent_id, parent_id]
    assert [message.text for message in chatbox.messages] == ["first", "first\nsecond"]
    assert [message.self_turn_key for message in chatbox.messages] == [(2, 7), (2, 7)]
    assert [message.presentation_revision for message in chatbox.messages] == [1, 2]
    assert [message.target_indexes for message in chatbox.messages] == [(1,), (0, 1)]
    assert [message.target_languages for message in chatbox.messages] == [
        ("ja",),
        ("zh-CN", "ja"),
    ]


@pytest.mark.parametrize("sealed, fail_correction", [(True, False), (True, True), (False, False)])
async def test_revised_tail_releases_successor_after_one_sealed_correction_opportunity(
    sealed, fail_correction
):
    class Sender(FakeSender):
        def send_chatbox(self, text):
            if fail_correction and text == "new!":
                raise OSError("correction send failed")
            super().send_chatbox(text)

    clock, sender = FakeClock(), Sender()
    chatbox = ChatboxPaginator(sender, clock, max_chars=4)
    owner = _output_runtime_class()(chatbox=chatbox, clock=clock)
    config = TranslationRuntimeConfig(chatbox_include_source=False)
    parent_id = uuid4()

    def snapshot(order, revision, text, *, final=False):
        uid = uuid4() if order else parent_id
        return SelfTurnPresentation(
            utterance_id=uid,
            turn_generation=0,
            turn_order=order,
            revision=revision,
            source_revision=1,
            source_text="source",
            source_language="ko",
            source_closed=final,
            status="complete" if final else "active",
            targets=(SelfTurnTargetPresentation("en", 1, "ready", Translation(uid, text)),),
            created_at=clock.now(),
        )

    await owner.start()
    try:
        await owner.publish_self_turn(snapshot(0, 1, "HEADold!"), config)
        clock.advance(1)
        await owner.publish_self_turn(snapshot(0, 2, "HEADnew!tail"), config)
        if sealed:
            await owner.publish_self_turn(snapshot(0, 3, "HEADnew!tail", final=True), config)
        await owner.publish_self_turn(snapshot(1, 1, "HEAD", final=True), config)
        assert sender.sent == (["HEAD"] if sealed else ["HEAD", "HEAD"])
        clock.advance(2)
        chatbox.process_due()
        expected = ["HEAD", "new!", "HEAD"] if sealed and not fail_correction else ["HEAD", "HEAD"]
        async with asyncio.timeout(1):
            while sender.sent != expected:
                await asyncio.sleep(0)
        if fail_correction:
            assert any(
                decision.reason == "output_send_failed"
                and decision.publication_id == str(parent_id)
                for decision in owner.routing_decisions
            )
        clock.advance(3)
        chatbox.process_due()
        assert sender.sent == expected
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("preview_length", "expired"),
    [(144, False), (145, False), (145, True)],
    ids=["one-page-preview", "paginated-preview", "expired-predecessor"],
)
async def test_paginated_self_preview_keeps_previous_for_shorter_revision(
    preview_length: int, expired: bool
) -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock()
    sender = FakeSender()
    chatbox = ChatboxPaginator(sender=sender, clock=clock)
    owner = OutputRuntime(chatbox=chatbox, clock=clock)
    config = TranslationRuntimeConfig(
        chatbox_include_source=True,
        chatbox_source_format="{previous_original:15} ({previous_translation})\\n{translation}",
    )
    seed_id, turn_id, next_id = uuid4(), uuid4(), uuid4()

    def snapshot(
        utterance_id,
        turn_order: int,
        revision: int,
        source_text: str,
        translation_text: str,
        *,
        final: bool = False,
    ) -> SelfTurnPresentation:
        return SelfTurnPresentation(
            utterance_id=utterance_id,
            turn_generation=0,
            turn_order=turn_order,
            revision=revision,
            source_revision=revision,
            source_text=source_text,
            source_language="ko",
            source_closed=final,
            status="complete" if final else "active",
            targets=(
                SelfTurnTargetPresentation(
                    "en", revision, "ready", Translation(utterance_id, translation_text)
                ),
            ),
            created_at=clock.now(),
        )

    preview = "d" * preview_length
    await owner.start()
    try:
        await owner.publish_self_turn(snapshot(seed_id, 0, 1, "prior", "seed", final=True), config)
        if expired:
            clock.advance(16)
        await owner.publish_self_turn(snapshot(turn_id, 1, 1, "alpha", preview), config)
        await owner.publish_self_turn(
            snapshot(turn_id, 1, 2, "alpha beta", "corrected", final=True), config
        )

        correction = "corrected" if expired else "prior (seed)\ncorrected"
        assert sender.sent == ["seed", preview[:144], correction]

        clock.advance(chatbox.page_interval_s)
        chatbox.process_due()
        assert sender.sent == ["seed", preview[:144], correction]

        await owner.publish_self_turn(snapshot(next_id, 2, 1, "after", "next", final=True), config)
        assert sender.sent == [
            "seed",
            preview[:144],
            correction,
            "alpha beta (corrected)\nnext",
        ]
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True], ids=["immediate", "behind-pagination"])
@pytest.mark.parametrize(
    "text", ["", " \t\r\n", "\u3000"], ids=["empty", "whitespace", "ideographic-space"]
)
async def test_empty_self_turn_releases_ordered_successor_and_output_admission(
    text: str, queued: bool
) -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock()
    sender = FakeSender()
    chatbox = ChatboxPaginator(sender=sender, clock=clock, max_chars=5)
    owner = OutputRuntime(chatbox=chatbox, clock=clock)
    configuration = TranslationRuntimeConfig(chatbox_include_source=False)
    empty = SelfTurnPresentation(
        utterance_id=uuid4(),
        turn_generation=1,
        turn_order=0,
        revision=1,
        source_revision=1,
        source_text=text,
        source_language="ko",
        source_closed=True,
        status="active",
        targets=(
            SelfTurnTargetPresentation(target_language="en", source_revision=1, status="pending"),
        ),
        created_at=clock.now(),
    )
    successor_id = uuid4()
    successor = replace(
        empty,
        utterance_id=successor_id,
        turn_order=1,
        source_text="next",
        status="complete",
        targets=(
            SelfTurnTargetPresentation(
                target_language="en",
                source_revision=1,
                status="ready",
                translation=Translation(utterance_id=successor_id, text="hello"),
            ),
        ),
    )
    await owner.start()
    try:
        if queued:
            await owner.publish_chatbox(
                publication_id=uuid4(),
                channel="self",
                transcript_text="abcde fghij",
                translation_text=None,
                include_source=False,
            )
        await owner.publish_self_turn(empty, configuration)
        await owner.publish_self_turn(successor, configuration)
        assert sender.sent == (["abcde"] if queued else [])

        await owner.publish_self_turn(
            replace(
                empty,
                revision=2,
                status="complete",
                targets=(
                    SelfTurnTargetPresentation(
                        target_language="en", source_revision=1, status="source_only"
                    ),
                ),
            ),
            configuration,
        )
        if queued:
            assert sender.sent == ["abcde"]
            assert not any(
                decision.reason == "output_empty" for decision in owner.routing_decisions
            )
            clock.advance(chatbox.page_interval_s)
            chatbox.process_due()

        async with asyncio.timeout(1.0):
            while owner.overlay_admission_snapshot()["batches"]:
                await asyncio.sleep(0)

        assert sender.sent == (["abcde", "fghij", "hello"] if queued else ["hello"])
        assert [
            (decision.publication_id, decision.decision, decision.reason)
            for decision in owner.routing_decisions
            if decision.metadata.get("stage") == "self_stream_delivery"
        ] == [
            (str(empty.utterance_id), "skipped", "output_empty"),
            (str(successor_id), "published", "first_page_sent"),
        ]
        assert owner.overlay_admission_snapshot()["reserved_bytes"] == 0
        clock.advance(chatbox.page_interval_s)
        chatbox.process_due()
        assert sender.sent == (["abcde", "fghij", "hello"] if queued else ["hello"])
    finally:
        await asyncio.wait_for(owner.close(), timeout=1.0)

    assert not owner.has_resources


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "error_type"),
    [
        ({"presentation_revision": True}, TypeError),
        ({"presentation_revision": 1.5}, TypeError),
        ({"presentation_revision": float("nan")}, TypeError),
        ({"turn_generation": True, "turn_order": 0}, TypeError),
        ({"turn_generation": 0, "turn_order": 1.5}, TypeError),
        ({"presentation_revision": 1}, ValueError),
        ({"turn_generation": 0, "turn_order": 1, "target_indexes": [0]}, TypeError),
        (
            {
                "turn_generation": 0,
                "turn_order": 1,
                "target_indexes": (0,),
            },
            ValueError,
        ),
        (
            {
                "turn_generation": 0,
                "turn_order": 1,
                "target_indexes": (True,),
                "target_languages": ("ja",),
            },
            TypeError,
        ),
        (
            {
                "turn_generation": 0,
                "turn_order": 1,
                "target_indexes": (1, 0),
                "target_languages": ("ja", "zh-CN"),
            },
            ValueError,
        ),
        (
            {
                "turn_generation": 0,
                "turn_order": 1,
                "target_indexes": (0,),
                "target_languages": (" ja ",),
            },
            ValueError,
        ),
        ({"target_indexes": (0,), "target_languages": ("ja",)}, ValueError),
    ],
)
async def test_output_runtime_rejects_malformed_self_turn_identity(
    metadata: dict[str, object],
    error_type: type[Exception],
) -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(chatbox=RecordingChatbox(), clock=FakeClock(_now=10.0))

    with pytest.raises(error_type):
        await owner.publish_chatbox(
            publication_id=uuid4(),
            channel="self",
            transcript_text="",
            translation_text="translation",
            include_source=False,
            **metadata,
        )


@pytest.mark.asyncio
async def test_output_runtime_isolates_overlay_failure_with_safe_diagnostics() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=FailingOverlaySink(),
    )
    event = _overlay_event(
        event_id="failed-peer-final",
        channel="peer",
    )

    await owner.start()
    result = await _publish_peer_overlay(owner, event)
    await owner.wait_for_peer_output_idle()

    assert result.decision.decision == "published"
    failure = owner.routing_decisions[-1]
    assert failure.decision == "skipped"
    assert failure.reason == "destination_publish_failed"
    assert failure.metadata["error_type"] == "RuntimeError"
    assert "secret-output-text" not in repr(failure)


@pytest.mark.asyncio
async def test_output_runtime_close_cancels_active_overlay_delivery() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = BlockingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
    )
    event = _overlay_event(
        event_id="active-peer-final",
        channel="peer",
    )

    await owner.start()
    publication_task = asyncio.create_task(_publish_peer_overlay(owner, event))
    await asyncio.wait_for(overlay.started.wait(), timeout=0.5)
    await owner.close()
    result = await publication_task

    assert overlay.cancelled.is_set()
    assert result.decision.decision == "published"
    assert owner.routing_decisions[-1].reason == "output_runtime_closing"
    assert owner.state == "closed"
    assert not owner.has_resources


@pytest.mark.asyncio
@pytest.mark.parametrize("release_before_close", [False, True])
@pytest.mark.parametrize("applied_on_cancel", [False, True])
async def test_output_runtime_close_settles_blocked_self_caption_and_waiting_patch(
    release_before_close: bool, applied_on_cancel: bool
) -> None:
    OutputRuntime = _output_runtime_class()
    overlay = AppliedOnCancelOverlaySink() if applied_on_cancel else BlockingOverlaySink()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, overlay_sink=overlay, clock=FakeClock(_now=10.0))
    adapter = OverlayEventAdapter(clock=owner.clock)
    caption_id = uuid4()
    original = adapter.self_active_update(
        text="Closed source.",
        utterance_id=caption_id,
        occupant_key=f"self:{caption_id}",
        caption_source_closed=True,
        turn_generation=1,
        turn_order=0,
    )
    patch = adapter.self_active_update(
        text="Closed source.",
        secondary_text="Translated source.",
        utterance_id=caption_id,
        occupant_key=f"self:{caption_id}",
        caption_source_closed=True,
        caption_complete=True,
        retained_only=True,
        caption_revision=1,
        turn_generation=1,
        turn_order=0,
    )

    await asyncio.wait_for(owner.submit_caption_overlay_event(original), timeout=1.0)
    await asyncio.wait_for(overlay.started.wait(), timeout=1.0)
    await asyncio.wait_for(owner.submit_caption_overlay_event(patch), timeout=1.0)
    assert owner.overlay_admission_snapshot()["active"] == 1
    assert owner.overlay_admission_snapshot()["unsent"] == 1
    chatbox_result = await owner.publish_chatbox(
        publication_id=caption_id,
        channel="self",
        transcript_text="Closed source.",
        translation_text="Translated source.",
        include_source=False,
    )
    assert chatbox_result.decision.decision == "published"
    assert [message.text for message in chatbox.messages] == ["Translated source."]

    if release_before_close:
        overlay.release.set()
    async with asyncio.timeout(1.0):
        await owner.close()

    assert overlay.cancelled.is_set()
    assert overlay.events == [original]
    assert owner.state == "closed"
    assert not owner.has_active_overlay_deliveries
    assert not owner.has_resources
    assert owner.overlay_admission_snapshot()["batches"] == 0
    assert owner.overlay_admission_snapshot()["reserved_bytes"] == 0
    assert chatbox.drop_pending_calls == 1
    original_result = next(
        decision
        for decision in owner.routing_decisions
        if decision.publication_id == original.event_id
    )
    assert original_result.decision == ("published" if applied_on_cancel else "skipped")
    assert original_result.reason == (None if applied_on_cancel else "output_runtime_closing")

    overlay.release.set()
    async with asyncio.timeout(1.0):
        late = await owner.publish_overlay_event(patch)
        await owner.close()
    assert late.decision.reason == "output_runtime_closed"
    assert overlay.events == [original]
    assert [message.text for message in chatbox.messages] == ["Translated source."]
    assert chatbox.drop_pending_calls == 1


@pytest.mark.asyncio
async def test_output_runtime_cancelled_self_caption_waiter_releases_only_its_live_batch() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = BlockingOverlaySink()
    owner = OutputRuntime(chatbox=RecordingChatbox(), overlay_sink=overlay)
    adapter = OverlayEventAdapter(clock=owner.clock)
    caption_id = uuid4()
    original = adapter.self_active_update(
        text="Original.",
        utterance_id=caption_id,
        occupant_key=f"self:{caption_id}",
        caption_source_closed=True,
        turn_generation=1,
        turn_order=0,
    )
    patch = adapter.self_active_update(
        text="Original.",
        secondary_text="Translation.",
        utterance_id=caption_id,
        occupant_key=f"self:{caption_id}",
        caption_source_closed=True,
        retained_only=True,
        caption_revision=1,
        turn_generation=1,
        turn_order=0,
    )
    active = asyncio.create_task(owner.publish_overlay_event(original))
    await asyncio.wait_for(overlay.started.wait(), timeout=1.0)
    waiting = asyncio.create_task(owner.publish_overlay_event(patch))
    async with asyncio.timeout(1.0):
        while owner.overlay_admission_snapshot()["unsent"] != 1:
            await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

    assert not active.done()
    assert owner.overlay_admission_snapshot()["active"] == 1
    assert owner.overlay_admission_snapshot()["unsent"] == 0
    assert owner.overlay_admission_snapshot()["batches"] == 1
    assert owner.overlay_admission_snapshot()["reserved_bytes"] > 0
    overlay.release.set()
    result = await asyncio.wait_for(active, timeout=1.0)
    assert result.decision.decision == "published"
    assert overlay.events == [original]
    assert owner.overlay_admission_snapshot()["batches"] == 0
    assert owner.overlay_admission_snapshot()["reserved_bytes"] == 0
    await asyncio.wait_for(owner.close(), timeout=1.0)


@pytest.mark.asyncio
async def test_output_runtime_shutdown_isolates_racing_overlay_failure() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = CloseRaceFailingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
    )
    event = _overlay_event(event_id="racing-peer-final", channel="peer")

    await owner.start()
    publication_task = asyncio.create_task(_publish_peer_overlay(owner, event))
    await asyncio.wait_for(overlay.started.wait(), timeout=0.5)
    await owner.close()
    result = await publication_task

    assert result.decision.decision == "published"
    assert owner.routing_decisions[-1].reason == "destination_publish_failed"
    assert owner.state == "closed"


@pytest.mark.asyncio
async def test_output_runtime_suppresses_in_flight_duplicate_overlay_delivery() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = BlockingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
    )
    event = _overlay_event(event_id="in-flight-peer-final", channel="peer")

    await owner.start()
    publication_task = asyncio.create_task(_publish_peer_overlay(owner, event))
    await asyncio.wait_for(overlay.started.wait(), timeout=0.5)
    duplicate = await _publish_peer_overlay(owner, event)
    overlay.release.set()
    published = await publication_task

    assert duplicate.decision.reason == "duplicate_publication"
    assert published.decision.decision == "published"
    assert overlay.events == [event]


@pytest.mark.asyncio
async def test_output_runtime_retains_exactly_once_identities_for_owner_lifecycle() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = RecordingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
        diagnostics_capacity=2,
    )
    first = _overlay_event(event_id="first", channel="peer")

    await owner.start()
    await _publish_peer_overlay(owner, first, source_order=1)
    await owner.wait_for_peer_output_idle()
    for index in range(4097):
        await _publish_peer_overlay(
            owner,
            _overlay_event(event_id=f"later-{index}", channel="peer"),
            source_order=index + 2,
        )
        await owner.wait_for_peer_output_idle()
    duplicate = await _publish_peer_overlay(owner, first, source_order=1)

    assert duplicate.decision.reason == "stale_source_order"
    assert overlay.events[0] is first
    assert len(overlay.events) == 4098
    assert [decision.publication_id for decision in owner.routing_decisions] == [
        "later-4096",
        "first",
    ]


@pytest.mark.asyncio
async def test_output_runtime_replacement_cancels_old_overlay_delivery_before_cutover() -> None:
    OutputRuntime = _output_runtime_class()
    old_overlay = BlockingOverlaySink()
    replacement = RecordingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=old_overlay,
    )
    old_event = _overlay_event(event_id="old-destination", channel="peer")
    replacement_event = _overlay_event(event_id="new-destination", channel="peer")

    await owner.start()
    old_publication = asyncio.create_task(_publish_peer_overlay(owner, old_event))
    await asyncio.wait_for(old_overlay.started.wait(), timeout=0.5)
    replaced = await owner.replace_overlay_sink(replacement)
    old_result = await old_publication
    replacement_result = await _publish_peer_overlay(
        owner,
        replacement_event,
        source_order=2,
    )
    await owner.wait_for_peer_output_idle()

    assert replaced is True
    assert old_overlay.cancelled.is_set()
    assert old_result.decision.reason == "accepted_handoff"
    assert any(
        decision.publication_id == old_event.event_id and decision.reason == "destination_replaced"
        for decision in owner.routing_decisions
    )
    assert not owner.has_active_overlay_deliveries
    assert owner.overlay_sink is replacement
    assert old_overlay.events == [old_event]
    assert replacement.events == [replacement_event]
    assert replacement_result.decision.decision == "published"


@pytest.mark.asyncio
@pytest.mark.parametrize("applied_on_cancel", [False, True])
async def test_output_runtime_replacement_settles_waiting_self_patch_without_reviving_generation(
    applied_on_cancel: bool,
) -> None:
    OutputRuntime = _output_runtime_class()
    old_overlay = AppliedOnCancelOverlaySink() if applied_on_cancel else BlockingOverlaySink()
    replacement = RecordingOverlaySink()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, overlay_sink=old_overlay)
    adapter = OverlayEventAdapter(clock=owner.clock)
    caption_id = uuid4()
    original = adapter.self_active_update(
        text="Old source.",
        utterance_id=caption_id,
        occupant_key=f"self:{caption_id}",
        caption_source_closed=True,
        turn_generation=1,
        turn_order=0,
    )
    patch = adapter.self_active_update(
        text="Old source.",
        secondary_text="Old translation.",
        utterance_id=caption_id,
        occupant_key=f"self:{caption_id}",
        caption_source_closed=True,
        retained_only=True,
        caption_revision=1,
        turn_generation=1,
        turn_order=0,
    )
    parent_id = str(uuid4())
    assert await owner.admit_translation_parent(
        parent_id=parent_id,
        channel="self",
        origin="manual",
        turn_generation=1,
        turn_order=1,
        retained_payloads=("manual source",),
        destination_targets={
            "overlay": frozenset({0}),
            "ui": frozenset({0}),
            "chatbox": frozenset({0}),
        },
    ) == frozenset({"overlay", "ui", "chatbox"})
    await asyncio.wait_for(owner.submit_caption_overlay_event(original), timeout=1.0)
    await asyncio.wait_for(old_overlay.started.wait(), timeout=1.0)
    await asyncio.wait_for(owner.submit_caption_overlay_event(patch), timeout=1.0)

    async with asyncio.timeout(1.0):
        assert await owner.replace_overlay_sink(replacement)
        assert await owner.await_translation_parent(
            parent_id=parent_id, origin="manual"
        ) == frozenset({"ui", "chatbox"})
        assert await owner.resize_translation_parent_output(
            parent_id=parent_id,
            origin="manual",
            retained_payloads=("manual source", "manual translation"),
            destination_indexes={"overlay": 0, "ui": 0, "chatbox": 0},
        ) == frozenset({"ui", "chatbox"})
        await owner.complete_translation_parent_target(
            parent_id=parent_id,
            origin="manual",
            destination_indexes={"overlay": 0, "ui": 0, "chatbox": 0},
        )

    assert old_overlay.cancelled.is_set()
    assert old_overlay.events == [original]
    assert replacement.events == []
    assert not owner.has_active_overlay_deliveries
    assert not owner._replacement_cancelled_delivery_tasks
    assert owner.overlay_admission_snapshot()["batches"] == 0
    if applied_on_cancel:
        duplicate = await asyncio.wait_for(owner.publish_overlay_event(original), timeout=1.0)
        assert duplicate.decision.reason == "duplicate_publication"

    owner.retire_turn_generation("self", 2)
    stale = adapter.self_active_update(
        text="Old source.",
        secondary_text="Late old translation.",
        utterance_id=caption_id,
        occupant_key=f"self:{caption_id}",
        caption_source_closed=True,
        retained_only=True,
        caption_revision=2,
        turn_generation=1,
        turn_order=0,
    )
    stale_result = await asyncio.wait_for(owner.publish_overlay_event(stale), timeout=1.0)
    assert stale_result.decision.reason == "stale_retired"
    new_caption_id = uuid4()
    fresh = adapter.self_active_update(
        text="New source.",
        secondary_text="New translation.",
        utterance_id=new_caption_id,
        occupant_key=f"self:{new_caption_id}",
        caption_source_closed=True,
        caption_complete=True,
        turn_generation=2,
        turn_order=0,
    )
    fresh_result = await asyncio.wait_for(owner.publish_overlay_event(fresh), timeout=1.0)
    chatbox_result = await owner.publish_chatbox(
        publication_id=new_caption_id,
        channel="self",
        transcript_text="New source.",
        translation_text="New translation.",
        include_source=False,
    )
    old_overlay.release.set()
    await asyncio.sleep(0)
    assert fresh_result.decision.decision == "published"
    assert chatbox_result.decision.decision == "published"
    assert replacement.events == [fresh]
    assert old_overlay.events == [original]
    assert [message.text for message in chatbox.messages] == ["New translation."]
    assert owner.overlay_admission_snapshot()["batches"] == 0
    assert owner.overlay_admission_snapshot()["reserved_bytes"] == 0
    await asyncio.wait_for(owner.close(), timeout=1.0)


@pytest.mark.asyncio
async def test_output_runtime_skips_chatbox_after_close_without_user_text() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))
    utterance_id = uuid4()

    await owner.start()
    await owner.close()
    result = await owner.publish_chatbox(
        publication_id=utterance_id,
        channel="self",
        transcript_text="secret closed transcript",
        translation_text="secret closed translation",
        include_source=True,
    )

    assert result.message is None
    assert result.decision.decision == "skipped"
    assert result.decision.reason == "output_runtime_closed"
    assert chatbox.messages == []
    assert chatbox.typing == []
    assert "secret closed transcript" not in repr(result.decision)
    assert "secret closed translation" not in repr(result.decision)


@pytest.mark.asyncio
async def test_output_runtime_owns_ui_event_bridge_task_and_closes_adapter() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(chatbox=RecordingChatbox(), clock=FakeClock(_now=10.0))
    bridge = CloseAwareBridge()

    await owner.start()
    task = owner.start_ui_event_bridge(bridge)
    await asyncio.wait_for(bridge.started.wait(), timeout=0.5)

    await owner.close()

    assert task.done()
    assert owner.ui_event_bridge_task is None
    assert bridge.close_calls == 1


@pytest.mark.asyncio
async def test_output_runtime_owns_ui_event_bridge_started_waiter() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(chatbox=RecordingChatbox(), clock=FakeClock(_now=10.0))
    bridge = CloseAwareBridge()

    await owner.start()
    owner.start_ui_event_bridge(bridge)
    await owner.wait_for_ui_event_bridge_started()

    assert owner.ui_event_bridge_started_wait_task is None
    assert owner.ui_event_bridge_task is not None

    await owner.close()


@pytest.mark.asyncio
async def test_output_runtime_bridge_wait_propagates_early_bridge_failure_and_cleans_waiter() -> (
    None
):
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(chatbox=RecordingChatbox(), clock=FakeClock(_now=10.0))
    failure = RuntimeError("bridge startup failed")
    bridge = FailingBeforeStartedBridge(failure)

    await owner.start()
    owner.start_ui_event_bridge(bridge)

    with pytest.raises(RuntimeError) as exc_info:
        await owner.wait_for_ui_event_bridge_started()

    assert exc_info.value is failure
    assert owner.ui_event_bridge_started_wait_task is None
    assert not any(
        task.get_name() == "OutputRuntime:ui-event-bridge-started-wait" and not task.done()
        for task in asyncio.all_tasks()
    )

    with pytest.raises(RuntimeError) as close_exc_info:
        await owner.close()

    assert close_exc_info.value is failure
    await owner.close()


@pytest.mark.asyncio
async def test_output_runtime_drop_pending_failure_retries_before_closed() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = DropPendingFailsOnceChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    with pytest.raises(RuntimeError, match="drop pending failed"):
        await owner.close()

    assert owner.state != "closed"
    assert chatbox.drop_pending_calls == 1

    await owner.close()

    assert owner.state == "closed"
    assert chatbox.drop_pending_calls == 2


@pytest.mark.asyncio
async def test_output_runtime_typing_clear_failure_retries_before_closed() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = ClearTypingFailsOnceChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    owner.set_self_chatbox_typing_reason("self_speech_pending", True)
    with pytest.raises(RuntimeError, match="clear typing reasons failed"):
        await owner.close()

    assert owner.state == "closing"
    assert owner.has_resources
    assert chatbox.clear_typing_reasons_calls == 1
    assert chatbox.drop_pending_calls == 1

    await owner.close()

    assert owner.state == "closed"
    assert chatbox.clear_typing_reasons_calls == 2
    assert chatbox.drop_pending_calls == 1
    assert chatbox.typing == [True, False]
    assert chatbox.typing_reasons == set()


@pytest.mark.asyncio
async def test_output_runtime_aggregates_typing_and_backlog_cleanup_failures() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = CleanupFailsOnceChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    with pytest.raises(ExceptionGroup) as excinfo:
        await owner.close()

    assert {str(exc) for exc in excinfo.value.exceptions} == {
        "clear typing reasons failed",
        "drop pending failed",
    }
    assert owner.state == "closing"

    await owner.close()

    assert owner.state == "closed"
    assert chatbox.clear_typing_reasons_calls == 2
    assert chatbox.drop_pending_calls == 2


@pytest.mark.asyncio
async def test_output_runtime_bridge_close_failure_retains_adapter_for_retry() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(chatbox=RecordingChatbox(), clock=FakeClock(_now=10.0))
    bridge = CloseFailsOnceBridge()

    await owner.start()
    owner.start_ui_event_bridge(bridge)
    await asyncio.wait_for(bridge.started.wait(), timeout=0.5)

    with pytest.raises(RuntimeError, match="bridge close failed"):
        await owner.close()

    assert owner.state != "closed"
    assert bridge.close_calls == 1

    await owner.close()

    assert owner.state == "closed"
    assert bridge.close_calls == 2
    assert owner.ui_event_bridge_task is None


@pytest.mark.asyncio
async def test_output_runtime_start_after_close_does_not_reopen_or_accept_publications() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    await owner.close()

    with pytest.raises(RuntimeError, match="closed"):
        await owner.start(auto_flush_chatbox=True)
    result = await owner.publish_chatbox(
        publication_id=uuid4(),
        channel="self",
        transcript_text="closed start secret",
        translation_text=None,
        include_source=True,
    )

    assert result.decision.decision == "skipped"
    assert result.decision.reason == "output_runtime_closed"
    assert chatbox.messages == []


@pytest.mark.asyncio
async def test_output_runtime_redacts_unsafe_system_disclosure_before_chatbox() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = RecordingChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    result = owner.publish_system_disclosure_chatbox(
        text="provider_response_body={'token':'chatbox-disclosure-secret'}",
    )

    assert result.decision.decision == "published"
    assert len(chatbox.messages) == 1
    published_text = chatbox.messages[0].text
    assert "chatbox-disclosure-secret" not in published_text
    assert "provider_response_body" not in published_text
    assert "[provider-response-body-redacted]" in published_text


@pytest.mark.asyncio
async def test_output_runtime_start_after_failed_close_does_not_reopen() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = DropPendingFailsOnceChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start()
    with pytest.raises(RuntimeError, match="drop pending failed"):
        await owner.close()

    with pytest.raises(RuntimeError, match="closing"):
        await owner.start(auto_flush_chatbox=True)
    result = await owner.publish_chatbox(
        publication_id=uuid4(),
        channel="self",
        transcript_text="failed close secret",
        translation_text=None,
        include_source=True,
    )

    assert result.decision.decision == "skipped"
    assert result.decision.reason == "output_runtime_closing"
    assert chatbox.messages == []


@pytest.mark.asyncio
async def test_output_runtime_parent_admission_applies_destination_local_overload_policy() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )
    one_mib = "x" * (1024 * 1024)

    speech_parents = [str(uuid4()) for _ in range(10)]
    speech_admissions = [
        await owner.admit_translation_parent(
            parent_id=parent_id,
            channel="self",
            origin="self",
            turn_generation=0,
            turn_order=order,
            retained_payloads=(one_mib,),
            destination_targets={"overlay": frozenset({order})},
        )
        for order, parent_id in enumerate(speech_parents)
    ]

    assert speech_admissions == [frozenset({"overlay"})] * 10
    assert (
        await owner.await_translation_parent(
            parent_id=speech_parents[1],
            origin="self",
        )
        == frozenset()
    )
    assert (
        await owner.admit_translation_parent(
            parent_id=speech_parents[1],
            channel="self",
            origin="self",
            turn_generation=0,
            turn_order=1,
            retained_payloads=(one_mib,),
            destination_targets={"overlay": frozenset({1})},
        )
        == frozenset()
    )
    assert owner.overlay_admission_snapshot()["scopes"]["self"] == {
        "active": 1,
        "unsent": 8,
        "reserved_bytes": 9 * 1024 * 1024,
    }

    manual_parents = [str(uuid4()) for _ in range(10)]
    for order, parent_id in enumerate(manual_parents[:9]):
        assert await owner.admit_translation_parent(
            parent_id=parent_id,
            channel="self",
            origin="manual",
            turn_generation=0,
            turn_order=order,
            retained_payloads=(one_mib,),
            destination_targets={"overlay": frozenset({order})},
        ) == frozenset({"overlay"})
    rejected_manual = await owner.admit_translation_parent(
        parent_id=manual_parents[9],
        channel="self",
        origin="manual",
        turn_generation=0,
        turn_order=9,
        retained_payloads=(one_mib,),
        destination_targets={"overlay": frozenset({9})},
    )
    mixed_parent = str(uuid4())
    mixed_admission = await owner.admit_translation_parent(
        parent_id=mixed_parent,
        channel="self",
        origin="manual",
        turn_generation=0,
        turn_order=10,
        retained_payloads=(one_mib,),
        destination_targets={
            "overlay": frozenset({10}),
            "ui": frozenset({10}),
            "chatbox": frozenset({10}),
        },
    )

    assert rejected_manual == frozenset()
    assert mixed_admission == frozenset({"ui", "chatbox"})
    assert await owner.await_translation_parent(
        parent_id=mixed_parent,
        origin="manual",
    ) == frozenset({"ui", "chatbox"})
    assert owner.overlay_admission_snapshot()["scopes"]["manual"] == {
        "active": 1,
        "unsent": 8,
        "reserved_bytes": 9 * 1024 * 1024,
    }
    await owner.close()


@pytest.mark.asyncio
async def test_output_runtime_rejects_actual_parent_payload_above_one_mib() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )

    admitted = await owner.admit_translation_parent(
        parent_id=str(uuid4()),
        channel="peer",
        origin="peer",
        turn_generation=0,
        turn_order=0,
        retained_payloads=("x" * (1024 * 1024 + 1),),
        destination_targets={"overlay": frozenset({0})},
    )

    assert admitted == frozenset()
    assert owner.overlay_admission_snapshot()["reserved_bytes"] == 0


@pytest.mark.asyncio
async def test_output_runtime_charges_independent_equal_payload_allocations_separately() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )
    parent_id = str(uuid4())
    source = "x" * (600 * 1024)
    independent_equal_translation = source.encode().decode()

    assert source == independent_equal_translation
    assert source is not independent_equal_translation
    assert await owner.admit_translation_parent(
        parent_id=parent_id,
        channel="self",
        origin="manual",
        turn_generation=0,
        turn_order=0,
        retained_payloads=(source,),
        destination_targets={"overlay": frozenset({0})},
    ) == frozenset({"overlay"})

    resized = await owner.resize_translation_parent_output(
        parent_id=parent_id,
        origin="manual",
        retained_payloads=(independent_equal_translation,),
        destination_indexes={"overlay": 0},
    )

    assert resized == frozenset()
    assert owner.overlay_admission_snapshot()["reserved_bytes"] == 0


@pytest.mark.asyncio
async def test_output_runtime_applies_parent_payload_limit_per_non_overlay_destination() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
    )
    parent_id = str(uuid4())

    admitted = await owner.admit_translation_parent(
        parent_id=parent_id,
        channel="self",
        origin="manual",
        turn_generation=0,
        turn_order=0,
        retained_payloads=("s" * (512 * 1024),),
        destination_targets={
            "ui": frozenset({0}),
            "chatbox": frozenset({0}),
        },
    )
    resized = await owner.resize_translation_parent_output(
        parent_id=parent_id,
        origin="manual",
        retained_payloads=("t" * (512 * 1024 + 1),),
        destination_indexes={"ui": 0, "chatbox": 0},
    )

    assert admitted == frozenset({"ui", "chatbox"})
    assert resized == frozenset()
    assert owner.overlay_admission_snapshot() == {
        "active": 0,
        "unsent": 0,
        "batches": 0,
        "reserved_bytes": 0,
        "scopes": {},
    }


@pytest.mark.asyncio
async def test_output_runtime_overlay_replacement_preserves_ui_and_chatbox_parent_admission() -> (
    None
):
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )
    parent_id = str(uuid4())
    admitted = await owner.admit_translation_parent(
        parent_id=parent_id,
        channel="self",
        origin="manual",
        turn_generation=0,
        turn_order=0,
        retained_payloads=("source",),
        destination_targets={
            "overlay": frozenset({0}),
            "ui": frozenset({0}),
            "chatbox": frozenset({0}),
        },
    )

    await owner.replace_overlay_sink(None)
    ready = await owner.await_translation_parent(parent_id=parent_id, origin="manual")
    resized = await owner.resize_translation_parent_output(
        parent_id=parent_id,
        origin="manual",
        retained_payloads=("source", "translation"),
        destination_indexes={"overlay": 0, "ui": 0, "chatbox": 0},
    )
    await owner.complete_translation_parent_target(
        parent_id=parent_id,
        origin="manual",
        destination_indexes={"overlay": 0, "ui": 0, "chatbox": 0},
    )

    assert admitted == frozenset({"overlay", "ui", "chatbox"})
    assert ready == frozenset({"ui", "chatbox"})
    assert resized == frozenset({"ui", "chatbox"})
    assert owner.overlay_admission_snapshot()["batches"] == 0


@pytest.mark.asyncio
async def test_output_runtime_preview_uses_latest_slot_without_evicting_speech_parents() -> None:
    OutputRuntime = _output_runtime_class()
    sink = BlockingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=sink,
    )
    adapter = OverlayEventAdapter(clock=FakeClock(_now=10.0))
    preview_id = uuid4()
    first_preview = asyncio.create_task(
        owner.publish_overlay_event(
            adapter.self_active_update(
                text="preview-0",
                utterance_id=preview_id,
                occupant_key=f"self:{preview_id}",
            )
        )
    )
    await sink.started.wait()
    preview_updates = [
        asyncio.create_task(
            owner.publish_overlay_event(
                adapter.self_active_update(
                    text=f"preview-{index}",
                    utterance_id=preview_id,
                    occupant_key=f"self:{preview_id}",
                )
            )
        )
        for index in range(1, 11)
    ]
    await asyncio.sleep(0)

    for order in range(9):
        assert await owner.admit_translation_parent(
            parent_id=str(uuid4()),
            channel="self",
            origin="self",
            turn_generation=0,
            turn_order=order,
            retained_payloads=(f"speech-{order}",),
            destination_targets={"overlay": frozenset({0})},
        ) == frozenset({"overlay"})

    capacity = owner.overlay_admission_snapshot()["scopes"]
    assert capacity["preview:self"]["active"] == 1
    assert capacity["preview:self"]["unsent"] == 1
    assert capacity["self"]["active"] == 1
    assert capacity["self"]["unsent"] == 8

    sink.release.set()
    results = await asyncio.gather(first_preview, *preview_updates)
    assert results[0].decision.decision == "published"
    assert results[-1].decision.decision == "published"
    assert [result.decision.reason for result in results[1:-1]] == ["preview_superseded"] * 9
    await owner.close()


@pytest.mark.asyncio
async def test_self_original_does_not_wait_for_previous_translation_parent() -> None:
    OutputRuntime = _output_runtime_class()
    sink = RecordingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=sink,
    )
    adapter = OverlayEventAdapter(clock=FakeClock(_now=10.0))
    a_parent = uuid4()
    b_parent = uuid4()
    c_parent = uuid4()
    assert await owner.admit_translation_parent(
        parent_id=str(a_parent),
        channel="self",
        origin="self",
        turn_generation=0,
        turn_order=0,
        retained_payloads=("a",),
        destination_targets={"overlay": frozenset({0})},
    ) == frozenset({"overlay"})

    b_original = adapter.transcript_final(
        Transcript(
            utterance_id=b_parent,
            channel="self",
            text="b",
            is_final=True,
            created_at=10.0,
        ),
        source_language="en",
        target_language="ko",
    )
    original_result = await asyncio.wait_for(
        owner.publish_overlay_event(b_original),
        timeout=0.1,
    )
    b_close = adapter.utterance_closed(utterance_id=b_parent, channel="self")
    b_close_result = await asyncio.wait_for(
        owner.publish_overlay_event(b_close),
        timeout=0.1,
    )
    c_original = adapter.transcript_final(
        Transcript(
            utterance_id=c_parent,
            channel="self",
            text="c",
            is_final=True,
            created_at=10.0,
        ),
        source_language="en",
        target_language="ko",
    )
    c_original_result = await asyncio.wait_for(
        owner.publish_overlay_event(c_original),
        timeout=0.1,
    )
    c_close = adapter.utterance_closed(utterance_id=c_parent, channel="self")
    c_close_result = await asyncio.wait_for(
        owner.publish_overlay_event(c_close),
        timeout=0.1,
    )

    a_scope = OverlayPublicationScope(
        turn_kind="self",
        parent_utterance_id=a_parent,
        turn_generation=0,
        turn_order=0,
    )
    a_translation = adapter.translation_final(
        utterance_id=a_parent,
        channel="self",
        text="translated a",
        source_text="a",
        source_language="en",
        target_language="ko",
        applied_context_mode=None,
        output_scope=a_scope,
    )
    translation_result = await owner.publish_overlay_event(a_translation)
    a_close = adapter.utterance_closed(
        utterance_id=a_parent,
        channel="self",
        output_scope=a_scope,
    )
    close_result = await owner.publish_overlay_event(a_close)
    duplicate_close_result = await owner.publish_overlay_event(a_close)

    assert original_result.decision.decision == "published"
    assert b_close_result.decision.decision == "published"
    assert c_original_result.decision.decision == "published"
    assert c_close_result.decision.decision == "published"
    assert translation_result.decision.decision == "published"
    assert close_result.decision.decision == "published"
    assert duplicate_close_result.decision.reason == "duplicate_publication"
    assert [event.event_id for event in sink.events] == [
        b_original.event_id,
        b_close.event_id,
        c_original.event_id,
        c_close.event_id,
        a_translation.event_id,
        a_close.event_id,
    ]
    await owner.close()


@pytest.mark.asyncio
async def test_output_runtime_rejects_unknown_managed_identity_without_retiring_live_parent() -> (
    None
):
    OutputRuntime = _output_runtime_class()
    sink = RecordingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=sink,
    )
    live_parent = uuid4()
    assert await owner.admit_translation_parent(
        parent_id=str(live_parent),
        channel="self",
        origin="self",
        turn_generation=0,
        turn_order=0,
        retained_payloads=("live",),
        destination_targets={"overlay": frozenset({0})},
    ) == frozenset({"overlay"})
    for order in range(1, 4):
        completed_parent = str(uuid4())
        assert await owner.admit_translation_parent(
            parent_id=completed_parent,
            channel="self",
            origin="self",
            turn_generation=0,
            turn_order=order,
            retained_payloads=(f"completed-{order}",),
            destination_targets={"overlay": frozenset({0})},
        ) == frozenset({"overlay"})
        await owner.complete_translation_parent_target(
            parent_id=completed_parent,
            origin="self",
            destination_indexes={"overlay": 0},
        )

    unknown = await owner.publish_overlay_event(
        _overlay_event(
            event_id="unknown-parent",
            channel="self",
            parent_utterance_id=uuid4(),
            turn_kind="self",
            turn_order=0,
        )
    )
    legitimate = await owner.publish_overlay_event(
        _overlay_event(
            event_id="legitimate-parent",
            channel="self",
            parent_utterance_id=live_parent,
            turn_kind="self",
            turn_order=0,
        )
    )

    assert unknown.decision.reason == "unauthorized_parent"
    assert legitimate.decision.decision == "published"
    assert len(sink.events) == 1
    assert sink.events[0].event_id == "legitimate-parent"
    assert owner.overlay_admission_snapshot()["batches"] == 0


@pytest.mark.asyncio
async def test_output_runtime_retired_publication_ranges_preserve_sequence_holes() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )
    first = replace(
        _overlay_event(event_id="range-1", channel="peer", seq=1),
        sequence_namespace=1,
    )
    assert (await owner.publish_overlay_event(first)).decision.decision == "published"
    for sequence in range(3, 4101):
        result = await owner.publish_overlay_event(
            replace(
                _overlay_event(
                    event_id=f"range-{sequence}",
                    channel="peer",
                    seq=sequence,
                ),
                sequence_namespace=1,
            )
        )
        assert result.decision.decision == "published"

    missing = await owner.publish_overlay_event(
        replace(
            _overlay_event(event_id="range-2", channel="peer", seq=2),
            sequence_namespace=1,
        )
    )
    duplicate = await owner.publish_overlay_event(first)

    assert missing.decision.decision == "published"
    assert duplicate.decision.reason == "duplicate_publication"
    assert owner._retired_publication_ranges["peer:overlay-adapter:1"] == [
        (1, 1),
        (3, 5),
    ]


@pytest.mark.asyncio
async def test_output_runtime_bounds_global_publication_and_adapter_namespace_identity() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )
    first = replace(
        _overlay_event(event_id="stable-0", channel="peer", seq=1),
        sequence_namespace=1,
    )
    await owner.publish_overlay_event(first)
    for index in range(1, 4100):
        result = await owner.publish_overlay_event(
            replace(
                _overlay_event(
                    event_id=f"stable-{index}",
                    channel="peer",
                    seq=index + 1,
                ),
                sequence_namespace=1,
            )
        )
        assert result.decision.decision == "published"
    late_first = await owner.publish_overlay_event(first)

    assert late_first.decision.reason == "duplicate_publication"
    assert len(owner._delivered_publications) == 4096
    assert len(owner._delivered_publication_order) == 4096
    assert len(owner._adapter_sequence_namespaces) == 1

    other = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=RecordingOverlaySink(),
    )
    decisions = []
    for namespace in range(1, 4101):
        decisions.append(
            (
                await other.publish_overlay_event(
                    replace(
                        _overlay_event(
                            event_id=f"namespace-{namespace}",
                            channel="peer",
                            seq=1,
                        ),
                        sequence_namespace=namespace,
                    )
                )
            ).decision
        )

    assert (
        sum(decision.reason == "output_identity_capacity_exhausted" for decision in decisions) == 4
    )
    assert len(other._adapter_sequence_namespaces) == 4096
    assert len(other._delivered_publications) == 4096
    assert len(other._delivered_publication_order) == 4096
    assert len(other._retired_publication_ranges) <= 4096


@pytest.mark.asyncio
async def test_output_runtime_reports_flush_task_failure_replaced_before_close() -> None:
    OutputRuntime = _output_runtime_class()
    chatbox = FailingFlushChatbox()
    owner = OutputRuntime(chatbox=chatbox, clock=FakeClock(_now=10.0))

    await owner.start(auto_flush_chatbox=True)
    failed_task = owner.chatbox_flush_task
    assert failed_task is not None
    await asyncio.wait_for(_wait_for_done(failed_task), timeout=0.5)
    await owner.start(auto_flush_chatbox=True)

    with pytest.raises(RuntimeError, match="flush task failed"):
        await owner.close()


@pytest.mark.asyncio
async def test_output_runtime_reports_ui_bridge_task_failure_replaced_before_close() -> None:
    OutputRuntime = _output_runtime_class()
    owner = OutputRuntime(chatbox=RecordingChatbox(), clock=FakeClock(_now=10.0))
    failing_bridge = FailingRunBridge()
    replacement_bridge = CloseAwareBridge()

    await owner.start()
    failed_task = owner.start_ui_event_bridge(failing_bridge)
    await asyncio.wait_for(failing_bridge.started.wait(), timeout=0.5)
    await asyncio.wait_for(_wait_for_done(failed_task), timeout=0.5)
    owner.start_ui_event_bridge(replacement_bridge)
    await asyncio.wait_for(replacement_bridge.started.wait(), timeout=0.5)

    with pytest.raises(RuntimeError, match="bridge run failed"):
        await owner.close()


async def _wait_for_done(task: asyncio.Task[object]) -> None:
    while not task.done():
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_peer_writer_awaits_presenter_pacing_before_application_receipt() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = PacedOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
    )
    event = _overlay_event(event_id="paced", channel="peer")

    accepted = await _publish_peer_overlay(owner, event, source_order=1)
    await asyncio.wait_for(overlay.started.wait(), timeout=0.5)
    assert accepted.decision.reason == "accepted_handoff"
    assert overlay.events == []

    overlay.release.set()
    await owner.wait_for_peer_output_idle()

    assert overlay.events == [event]
    decision = owner.routing_decisions[-1]
    assert decision.reason == "application_applied"
    assert decision.metadata["physical_ack"] is False
    assert decision.metadata["utterance_id"] == str(event.utterance_id)
    assert decision.metadata["event_type"] == event.EVENT_TYPE
    await owner.close()


@pytest.mark.asyncio
async def test_peer_overlay_pressure_retains_eight_and_evicts_oldest_wholly_unsent() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = BlockingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
    )
    events = [_overlay_event(event_id=f"bounded-{index}", channel="peer") for index in range(12)]

    await owner.start()
    first = await _publish_peer_overlay(owner, events[0], source_order=1)
    assert first.decision.reason == "accepted_handoff"
    await asyncio.wait_for(overlay.started.wait(), timeout=0.5)
    for source_order, event in enumerate(events[1:], start=2):
        result = await _publish_peer_overlay(
            owner,
            event,
            source_order=source_order,
        )
        assert result.decision.reason == "accepted_handoff"
    overload_ids = {
        decision.publication_id
        for decision in owner.routing_decisions
        if decision.reason == "output_overload"
    }
    assert overload_ids == {event.event_id for event in events[1:4]}
    assert owner._batch_admission.snapshot() == {
        "active": 1,
        "unsent": 8,
        "batches": 9,
        "reserved_bytes": 0,
        "scopes": {
            "peer": {
                "active": 1,
                "unsent": 8,
                "reserved_bytes": 0,
            }
        },
    }
    overlay.release.set()
    await owner.wait_for_peer_output_idle()

    assert overlay.events == [events[0], *events[4:]]
    assert owner._batch_admission.snapshot() == {
        "active": 0,
        "unsent": 0,
        "batches": 0,
        "reserved_bytes": 0,
        "scopes": {},
    }
    await owner.close()


@pytest.mark.asyncio
async def test_output_presenter_five_ready_peers_follow_two_slot_pacing_schedule() -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock(_now=10.0)

    async def controlled_sleep(delay: float) -> None:
        if delay > PEER_REPLACEMENT_INTERVAL_SECONDS:
            await asyncio.Event().wait()
        clock.advance(delay)
        await asyncio.sleep(0)

    presenter = OverlayPresenter(
        calibration=OverlayCalibration(),
        clock=clock,
        sleep=controlled_sleep,
        translation_enabled=False,
        visible_window_target_blocks=2,
    )
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=clock,
        overlay_sink=presenter,
    )
    adapter = OverlayEventAdapter(clock=clock)
    turn_ids = [uuid4() for _ in range(5)]

    for order, turn_id in enumerate(turn_ids, start=1):
        event = adapter.transcript_final(
            Transcript(
                utterance_id=turn_id,
                channel="peer",
                text=f"peer {order}",
                is_final=True,
                created_at=clock.now(),
            ),
            source_language="en",
            target_language="ja",
        )
        result = await _publish_peer_overlay(owner, event, source_order=order)
        assert result.decision.reason == "accepted_handoff"
    await owner.wait_for_peer_output_idle()

    assert clock.now() == 10.0 + PEER_REPLACEMENT_INTERVAL_SECONDS
    assert [block.id for block in presenter.snapshot().blocks] == [
        f"peer:{turn_ids[3]}",
        f"peer:{turn_ids[4]}",
    ]
    assert (
        sum(decision.reason == "application_applied" for decision in owner.routing_decisions) == 2
    )
    pacing_waits = [
        decision for decision in owner.routing_decisions if decision.reason == "logical_pacing_wait"
    ]
    assert len(pacing_waits) == 3
    assert all(
        decision.metadata["stage"] == "logical_pacing"
        and decision.metadata["outcome"] == "waiting"
        and decision.metadata["physical_ack"] is False
        and decision.metadata["wait_reason"] == "replacement_gate"
        and isinstance(decision.metadata["pending_batches"], int)
        and 0 <= decision.metadata["pending_batches"] <= OUTPUT_BATCH_MAX_UNSENT
        for decision in pacing_waits
    )
    paced_outcomes = [
        decision
        for decision in owner.routing_decisions
        if decision.reason == "application_registered"
    ]
    assert len(paced_outcomes) == 3
    assert all(
        decision.metadata["stage"] == "application_accepted"
        and decision.metadata["outcome"] == "registered"
        and decision.metadata["scene_revision"] is None
        and decision.metadata["physical_ack"] is False
        and decision.metadata["handoff_wait_ms"] == 0
        and decision.metadata["wait_reason"] == "replacement_gate"
        for decision in paced_outcomes
    )
    await owner.close()
    await presenter.close()


@pytest.mark.asyncio
async def test_retirement_cancels_presenter_paced_peer_and_preserves_self_occupant() -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock(_now=10.0)

    async def blocked_sleep(_delay: float) -> None:
        await asyncio.Event().wait()

    presenter = OverlayPresenter(
        calibration=OverlayCalibration(),
        clock=clock,
        sleep=blocked_sleep,
        translation_enabled=False,
        visible_window_target_blocks=1,
    )
    adapter = OverlayEventAdapter(clock=clock)
    self_turn = uuid4()
    await presenter.emit(
        adapter.self_active_update(
            text="self remains",
            utterance_id=self_turn,
            occupant_key=f"self:{self_turn}",
            source_language="en",
            target_language="ja",
            created_at=clock.now(),
        )
    )
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=clock,
        overlay_sink=presenter,
    )
    peer_turn = uuid4()
    event = adapter.transcript_final(
        Transcript(
            utterance_id=peer_turn,
            channel="peer",
            text="retired pending peer",
            is_final=True,
            created_at=clock.now(),
        ),
        source_language="en",
        target_language="ja",
    )

    accepted = await _publish_peer_overlay(owner, event, source_order=1)
    async with asyncio.timeout(0.5):
        while not any(
            decision.publication_id == event.event_id and decision.reason == "logical_pacing_wait"
            for decision in owner.routing_decisions
        ):
            await asyncio.sleep(0)
    assert accepted.decision.reason == "accepted_handoff"
    assert presenter.snapshot().blocks[0].id == f"self:{self_turn}"
    pacing_waits = [
        decision
        for decision in owner.routing_decisions
        if decision.publication_id == event.event_id and decision.reason == "logical_pacing_wait"
    ]
    assert len(pacing_waits) == 1
    assert pacing_waits[0].metadata["wait_reason"] == "protected_rows"
    assert pacing_waits[0].metadata["stage"] == "logical_pacing"
    assert pacing_waits[0].metadata["outcome"] == "waiting"
    assert pacing_waits[0].metadata["physical_ack"] is False

    owner.retire_peer_generation(1)
    await owner.wait_for_peer_output_idle()

    assert presenter.snapshot().blocks[0].id == f"self:{self_turn}"
    assert presenter.peer_fragment_state(peer_turn, 0) is None
    assert (
        presenter._acceptance.terminal_reason(("peer", peer_turn))
        == "publication_generation_retired"
    )
    terminal = next(
        decision
        for decision in owner.routing_decisions
        if decision.publication_id == event.event_id and decision.reason == "application_registered"
    )
    assert terminal.metadata["scene_revision"] is None
    assert terminal.metadata["wait_reason"] == "protected_rows"
    await owner.close()
    await presenter.close()


@pytest.mark.asyncio
async def test_retirement_cleans_pacing_waits_and_cannot_publish_after_cancellation() -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock(_now=10.0)
    pacing_started = asyncio.Event()
    pacing_cancelled = asyncio.Event()

    async def blocked_sleep(delay: float) -> None:
        if delay == PEER_REPLACEMENT_INTERVAL_SECONDS:
            pacing_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if delay == PEER_REPLACEMENT_INTERVAL_SECONDS:
                pacing_cancelled.set()
            raise

    presenter = OverlayPresenter(
        calibration=OverlayCalibration(),
        clock=clock,
        sleep=blocked_sleep,
        translation_enabled=False,
        visible_window_target_blocks=1,
    )
    adapter = OverlayEventAdapter(clock=clock)
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=clock,
        overlay_sink=presenter,
    )
    first_turn = uuid4()
    first = adapter.transcript_final(
        Transcript(
            utterance_id=first_turn,
            channel="peer",
            text="selected peer",
            is_final=True,
            created_at=clock.now(),
        ),
        source_language="en",
        target_language="ja",
    )
    await _publish_peer_overlay(owner, first, source_order=1)
    await owner.wait_for_peer_output_idle()
    await presenter.emit(adapter.utterance_closed(utterance_id=first_turn, channel="peer"))
    assert [block.id for block in presenter.snapshot().blocks] == [f"peer:{first_turn}"]
    current = asyncio.current_task()
    baseline_tasks = {
        task for task in asyncio.all_tasks() if task is not current and not task.done()
    }

    waiting_turn = uuid4()
    waiting = adapter.transcript_final(
        Transcript(
            utterance_id=waiting_turn,
            channel="peer",
            text="cancelled peer",
            is_final=True,
            created_at=clock.now(),
        ),
        source_language="en",
        target_language="ja",
    )
    accepted = await _publish_peer_overlay(owner, waiting, source_order=2)
    await asyncio.wait_for(pacing_started.wait(), timeout=0.5)
    assert accepted.decision.reason == "accepted_handoff"
    admission_task = presenter._peer_admission_task
    assert admission_task is not None

    owner.retire_peer_generation(1)
    await owner.wait_for_peer_output_idle()
    await asyncio.wait_for(admission_task, timeout=0.5)
    await asyncio.wait_for(pacing_cancelled.wait(), timeout=0.5)
    await asyncio.sleep(0)

    remaining_tasks = {
        task for task in asyncio.all_tasks() if task is not current and not task.done()
    }
    assert remaining_tasks <= baseline_tasks
    assert [block.id for block in presenter.snapshot().blocks] == [f"peer:{first_turn}"]
    assert not any(
        decision.publication_id == waiting.event_id and decision.reason == "application_applied"
        for decision in owner.routing_decisions
    )
    assert any(
        decision.publication_id == waiting.event_id
        and decision.reason == "application_registered"
        and decision.metadata["scene_revision"] is None
        for decision in owner.routing_decisions
    )
    assert presenter.peer_fragment_state(waiting_turn, 0) is None
    assert (
        presenter._acceptance.terminal_reason(("peer", waiting_turn))
        == "publication_generation_retired"
    )
    await owner.close()
    await presenter.close()


@pytest.mark.asyncio
async def test_retired_peer_generation_cancels_active_and_rejects_late_output() -> None:
    OutputRuntime = _output_runtime_class()
    overlay = BlockingOverlaySink()
    owner = OutputRuntime(
        chatbox=RecordingChatbox(),
        clock=FakeClock(_now=10.0),
        overlay_sink=overlay,
    )
    event = _overlay_event(event_id="retired-active", channel="peer")

    await owner.start()
    accepted = await _publish_peer_overlay(owner, event)
    await asyncio.wait_for(overlay.started.wait(), timeout=0.5)
    owner.retire_peer_generation(1)
    await owner.wait_for_peer_output_idle()
    late = await owner.publish_overlay_event(
        _overlay_event(event_id="retired-late", channel="peer"),
        publication_generation=1,
        source_order=2,
    )

    assert accepted.decision.reason == "accepted_handoff"
    assert overlay.cancelled.is_set()
    assert any(
        decision.publication_id == event.event_id
        and decision.reason == "publication_generation_retired"
        for decision in owner.routing_decisions
    )
    assert late.decision.reason == "publication_generation_retired"
    await owner.close()


async def test_throwing_ui_delivery_close_preserves_independent_cleanup_and_retry() -> None:
    class UiDelivery:
        has_resources = True
        calls = 0

        async def close(self) -> None:
            self.calls += 1
            if self.calls == 1:
                raise OSError(5, "forbidden-close-path-token")
            self.has_resources = False

    chatbox = RecordingChatbox()
    bridge = CloseAwareBridge()
    owner = _output_runtime_class()(chatbox=chatbox)
    delivery = UiDelivery()
    owner.bind_ui_delivery(delivery)
    owner.start_ui_event_bridge(bridge)
    await owner.wait_for_ui_event_bridge_started()

    with pytest.raises(OSError):
        await owner.close()

    assert owner.state == "closing"
    assert owner.has_resources
    assert bridge.close_calls == 1
    assert chatbox.clear_typing_reasons_calls == 1
    assert chatbox.drop_pending_calls == 1
    await owner.close()
    assert owner.state == "closed"
    assert not owner.has_resources
    assert delivery.calls == 2


async def test_optional_observer_loss_does_not_change_local_publication_outcome() -> None:
    def observer(decision: object) -> None:
        raise OSError(5, "forbidden-observer-body")

    chatbox = RecordingChatbox()
    owner = _output_runtime_class()(
        chatbox=chatbox, routing_observer=observer, diagnostics_capacity=1
    )
    publication_id = uuid4()
    result = await owner.publish_chatbox(
        publication_id=publication_id,
        channel="self",
        transcript_text="synthetic private text",
        translation_text=None,
        include_source=True,
    )
    assert result.decision.decision == "published"
    assert chatbox.messages[0].utterance_id == publication_id
    assert owner.routing_decisions[-1] is result.decision
    await owner.publish_chatbox(
        publication_id=uuid4(),
        channel="self",
        transcript_text="second synthetic private text",
        translation_text=None,
        include_source=True,
    )
    health = owner.diagnostic_delivery_health
    assert health["observer"] == "degraded"
    assert health["observer_failure_count"] == 2
    assert health["owner_history_evictions"] == 1
    assert "forbidden-observer-body" not in repr(health)
    await owner.close()


@pytest.mark.asyncio
async def test_revisioned_preview_preemption_preserves_unrelated_final_order_and_owned_drain():
    class GateSink:
        def __init__(self):
            self.events = []
            self.preview_started = asyncio.Event()
            self.preview_cancelled = asyncio.Event()
            self.unrelated_started = asyncio.Event()
            self.release_unrelated = asyncio.Event()

        async def emit(self, event):
            raise AssertionError("Peer delivery must use the registration boundary")

        async def register_peer_caption(
            self,
            event,
            *,
            publication_generation,
            is_current=None,
            on_wait=None,
            admission_started_at=None,
        ):
            if event.type == "translation_stream_update":
                self.preview_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.preview_cancelled.set()
                    raise
            if event.source_text == "Unrelated final.":
                self.unrelated_started.set()
                await self.release_unrelated.wait()
            self.events.append(event)

        def retire_peer_generation(self, publication_generation):
            self.retired_generation = publication_generation

        def refresh_peer_caption_currentness(self):
            self.currentness_refreshed = True

    sink = GateSink()
    owner = _output_runtime_class()(chatbox=RecordingChatbox(), overlay_sink=sink)
    adapter = OverlayEventAdapter()
    original, absorbed, unrelated, queued = [uuid4() for _ in range(4)]

    def version(unit, source, revision=1, *, preview=False, superseded=()):
        build = adapter.translation_stream_update if preview else adapter.translation_final
        return build(
            utterance_id=unit,
            channel="peer",
            text=f"translated:{source}",
            source_text=source,
            source_language="en",
            target_language="ko",
            applied_context_mode=None,
            peer_caption_revision=revision,
            peer_superseded_unit_ids=superseded,
        )

    first = version(original, "Original,")
    pending = version(absorbed, "absorbed preview", preview=True)
    independent = version(unrelated, "Unrelated final.")
    repair = version(original, "Original, repair", 2, superseded=(absorbed,))
    queued_preview = version(queued, "queued preview", preview=True)
    queued_final = version(queued, "Queued final.", 2)
    try:
        assert owner.peer_caption_text_scale == 1.0
        await _publish_peer_overlay(owner, first, source_order=1)
        await owner.wait_for_peer_output_idle()
        await _publish_peer_overlay(owner, pending, source_order=2)
        await asyncio.wait_for(sink.preview_started.wait(), 1)
        writer = owner._peer_overlay_worker
        await _publish_peer_overlay(owner, independent, source_order=3)
        await _publish_peer_overlay(owner, repair, source_order=1)
        await asyncio.wait_for(sink.unrelated_started.wait(), 1)
        assert sink.preview_cancelled.is_set()
        assert owner._peer_overlay_worker is writer
        assert [event.event_id for event in sink.events] == [first.event_id]
        assert [event.turn_order for event in sink.events] == [1]
        await _publish_peer_overlay(owner, queued_preview, source_order=4)
        await _publish_peer_overlay(owner, queued_final, source_order=4)
        sink.release_unrelated.set()
        await asyncio.wait_for(owner.wait_for_peer_output_idle(), 1)
        assert [event.event_id for event in sink.events] == [
            first.event_id,
            independent.event_id,
            repair.event_id,
            queued_final.event_id,
        ]
        assert [event.turn_order for event in sink.events] == [1, 3, 1, 4]
        superseded = {
            decision.publication_id
            for decision in owner.routing_decisions
            if decision.reason == "peer_caption_superseded"
        }
        assert superseded == {pending.event_id, queued_preview.event_id}
        assert owner._peer_active_batch is None
        assert not owner.has_active_overlay_deliveries
    finally:
        sink.release_unrelated.set()
        await asyncio.wait_for(owner.close(), 1)


@pytest.mark.asyncio
async def test_runtime_preserves_accepted_cause_and_owner_history_with_failed_recording(
    monkeypatch,
):
    from puripuly_heart.core.diagnostics import diagnostic_operation, exception_diagnostics
    from puripuly_heart.core.runtime import output as output_module

    accepted = exception_diagnostics(
        OSError(13, "private origin"),
        component="capture.peer",
        operation="source_read",
        code="capture.peer.source_failure",
    )

    class FailedChatbox(RecordingChatbox):
        def enqueue(self, message):
            failure = RuntimeError("private destination")
            failure.failure_diagnostics = accepted
            raise failure

    def fail_recording(*args, **kwargs):
        raise OSError("private sink")

    monkeypatch.setattr(output_module.logger, "log", fail_recording)
    owner = _output_runtime_class()(chatbox=FailedChatbox())
    publication_id = uuid4()
    with diagnostic_operation("capture-output-test", "operation-42000000", "request-42000000"):
        result = await owner.publish_chatbox(
            publication_id=publication_id,
            channel="self",
            transcript_text="synthetic",
            translation_text=None,
            include_source=False,
        )
    assert result.decision.diagnostics.causes[0].diagnostic_id == accepted.diagnostic_id
    assert result.decision.diagnostics.causes[0].fields["errno"] == 13
    assert result.decision.diagnostics.operation_id == "operation-42000000"
    assert result.decision.diagnostics.request_id == "request-42000000"
    assert result.decision.diagnostics.fields["publication_id"] == str(publication_id)
    assert owner.routing_decisions[-1] is result.decision
    assert "private" not in repr(result.decision)
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_format", "expected"),
    [
        ("{original} ({translation})", "안녕 (Hello)"),
        ("{original}\\n{translation}", "안녕\nHello"),
        ("{translation} / {original}", "Hello / 안녕"),
    ],
)
async def test_output_runtime_applies_chatbox_source_format(
    source_format: str, expected: str
) -> None:
    OutputRuntime = _output_runtime_class()
    clock = FakeClock()
    sender = FakeSender()
    owner = OutputRuntime(chatbox=ChatboxPaginator(sender=sender, clock=clock), clock=clock)

    result = await owner.publish_chatbox(
        publication_id=uuid4(),
        channel="self",
        transcript_text="안녕",
        translation_text="Hello",
        include_source=True,
        source_format=source_format,
    )

    assert result.decision.decision == "published"
    assert sender.sent == [expected]
    await owner.close()
