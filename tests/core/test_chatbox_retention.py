from __future__ import annotations

import uuid

import pytest

from puripuly_heart.app.ports.settings_view import ChatboxRetentionSettingsIntent
from puripuly_heart.app.services.settings.settings_application import (
    materialize_immediate_settings_intent,
)
from puripuly_heart.app.wiring.wiring_runtime_pipeline import runtime_pipeline_inputs_from_vnext
from puripuly_heart.config.settings_vnext import serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, OscIntent
from puripuly_heart.core.chatbox_format import (
    MAX_CHATBOX_RETENTION_S,
    normalize_chatbox_retention_s,
    stack_chatbox_messages,
)
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.domain.models import OSCMessage
from tests.helpers.fakes import FakeSender


def _speech(
    text: str,
    clock: FakeClock,
    *,
    utterance_id: uuid.UUID | None = None,
    revision: int = 0,
    turn_order: int | None = None,
    retainable: bool = True,
) -> OSCMessage:
    return OSCMessage(
        utterance_id or uuid.uuid4(),
        text=text,
        created_at=clock.now(),
        turn_generation=None if turn_order is None else 1,
        turn_order=turn_order,
        presentation_revision=revision,
        retainable=retainable,
    )


def _paginator(retention_s: float) -> tuple[ChatboxPaginator, FakeSender, FakeClock]:
    clock = FakeClock()
    sender = FakeSender()
    return ChatboxPaginator(sender=sender, clock=clock, retention_s=retention_s), sender, clock


@pytest.mark.parametrize(
    ("value", "expected"),
    [(15, 15), (7.9, 7), (-3, 0), (10_000, MAX_CHATBOX_RETENTION_S), (True, 0), ("15", 0)],
)
def test_normalize_chatbox_retention(value: object, expected: int) -> None:
    assert normalize_chatbox_retention_s(value) == expected


def test_stack_requires_both_messages_to_fit() -> None:
    assert stack_chatbox_messages("a" * 71, "b" * 72, max_chars=144) == "a" * 71 + "\n" + "b" * 72
    assert stack_chatbox_messages("a" * 72, "b" * 72, max_chars=144) is None
    assert stack_chatbox_messages("1\n2\n3\n4", "5\n6\n7\n8\n9", max_chars=144) is not None
    assert stack_chatbox_messages("1\n2\n3\n4\n5", "6\n7\n8\n9\n10", max_chars=144) is None


def test_retention_off_replaces_previous_message() -> None:
    paginator, sender, clock = _paginator(0)

    paginator.enqueue(_speech("first", clock))
    clock.advance(2)
    paginator.enqueue(_speech("second", clock))

    assert sender.sent == ["first", "second"]


def test_messages_within_retention_stack_and_expire() -> None:
    paginator, sender, clock = _paginator(15)

    paginator.enqueue(_speech("first", clock))
    clock.advance(10)
    paginator.enqueue(_speech("second", clock))
    clock.advance(10)
    paginator.enqueue(_speech("third", clock))
    clock.advance(16)
    paginator.enqueue(_speech("fourth", clock))

    assert sender.sent == ["first", "first\nsecond", "second\nthird", "fourth"]


def test_only_the_previous_message_is_kept() -> None:
    paginator, sender, clock = _paginator(15)

    for text in ("first", "second", "third", "fourth"):
        paginator.enqueue(_speech(text, clock))
        clock.advance(1)

    assert sender.sent == ["first", "first\nsecond", "second\nthird", "third\nfourth"]


def test_revisions_replace_their_own_line() -> None:
    paginator, sender, clock = _paginator(15)
    utterance_id = uuid.uuid4()

    paginator.enqueue(_speech("first", clock, turn_order=0))
    clock.advance(1)
    paginator.enqueue(_speech("sec", clock, utterance_id=utterance_id, turn_order=1))
    clock.advance(1)
    paginator.enqueue(_speech("second", clock, utterance_id=utterance_id, revision=1, turn_order=1))

    assert sender.sent == ["first", "first\nsec", "first\nsecond"]


def test_previous_message_drops_when_both_exceed_chatbox_limit() -> None:
    paginator, sender, clock = _paginator(30)

    paginator.enqueue(_speech("a" * 60, clock))
    paginator.enqueue(_speech("b" * 100, clock))
    paginator.enqueue(_speech("c" * 40, clock))

    assert sender.sent == ["a" * 60, "b" * 100, "b" * 100 + "\n" + "c" * 40]


def test_non_speech_message_resets_stack() -> None:
    paginator, sender, clock = _paginator(15)

    paginator.enqueue(_speech("first", clock))
    paginator.enqueue(_speech("notice", clock, retainable=False))
    paginator.enqueue(_speech("second", clock))

    assert sender.sent == ["first", "notice", "second"]


def test_retention_change_applies_to_next_message() -> None:
    paginator, sender, clock = _paginator(0)

    paginator.enqueue(_speech("first", clock))
    paginator.retention_s = 15
    paginator.enqueue(_speech("second", clock))
    paginator.enqueue(_speech("third", clock))
    paginator.retention_s = 0
    paginator.enqueue(_speech("fourth", clock))

    assert sender.sent == ["first", "second", "second\nthird", "fourth"]


def test_retention_setting_round_trips_and_reaches_pipeline() -> None:
    settings = materialize_immediate_settings_intent(
        AppSettingsVNext(),
        ChatboxRetentionSettingsIntent(15),
    )

    assert settings.intent.osc.chatbox_retention_s == 15
    restored = serialization.from_dict(serialization.to_dict(settings))
    assert restored.intent.osc.chatbox_retention_s == 15
    inputs = runtime_pipeline_inputs_from_vnext(restored, peer_translation_enabled=False)
    assert inputs.osc.chatbox_retention_s == 15


def test_settings_without_retention_default_to_off() -> None:
    data = serialization.to_dict(AppSettingsVNext())
    del data["intent"]["osc"]["chatbox_retention_s"]

    assert serialization.from_dict(data).intent.osc.chatbox_retention_s == 0
    assert OscIntent(chatbox_retention_s=-5).chatbox_retention_s == 0
