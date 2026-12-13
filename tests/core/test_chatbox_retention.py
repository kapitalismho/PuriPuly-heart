from __future__ import annotations

import uuid

import pytest

from puripuly_heart.core.chatbox_format import (
    DEFAULT_CHATBOX_CUSTOM_FORMAT,
    DEFAULT_CHATBOX_PREVIOUS_S,
    MAX_CHATBOX_PREVIOUS_S,
    chatbox_retention,
    compose_chatbox_with_previous,
    format_chatbox_source,
    valid_chatbox_source_format,
)
from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.domain.models import OSCMessage
from tests.helpers.fakes import FakeSender

PREVIOUS_ABOVE = "{previous_original:15} ({previous_translation})\\n{original} ({translation})"


def _speech(
    original: str,
    translation: str | None,
    clock: FakeClock,
    *,
    template: str | None = PREVIOUS_ABOVE,
    templated: bool = True,
    utterance_id: uuid.UUID | None = None,
    revision: int = 0,
    turn_order: int | None = None,
) -> OSCMessage:
    retention = chatbox_retention(template, original, translation, templated=templated)
    if templated and translation is not None:
        text = format_chatbox_source(template or "", original, translation)
    else:
        text = translation if translation is not None else original
    return OSCMessage(
        utterance_id or uuid.uuid4(),
        text=text,
        created_at=clock.now(),
        turn_generation=None if turn_order is None else 1,
        turn_order=turn_order,
        presentation_revision=revision,
        retention=retention,
    )


def _paginator() -> tuple[ChatboxPaginator, FakeSender, FakeClock]:
    clock = FakeClock()
    sender = FakeSender()
    return ChatboxPaginator(sender=sender, clock=clock), sender, clock


@pytest.mark.parametrize(
    ("template", "previous", "expected"),
    [
        (
            DEFAULT_CHATBOX_CUSTOM_FORMAT,
            ("저기요", "Excuse me"),
            "저기요 (Excuse me)\n\n안녕\nHello",
        ),
        (DEFAULT_CHATBOX_CUSTOM_FORMAT, None, "안녕\nHello"),
        (DEFAULT_CHATBOX_CUSTOM_FORMAT, ("저기요", ""), "안녕\nHello"),
        (
            "{original}\\n{previous_translation}\\n{translation}",
            ("저기요", "Excuse me"),
            "안녕\nExcuse me\nHello",
        ),
        (
            "{translation}\\n{original} {previous_original}",
            ("저기요", "Excuse me"),
            "Hello\n안녕 저기요",
        ),
        ("{translation}\\n{original} {previous_original}", None, "Hello"),
    ],
)
def test_previous_placeholders_render_by_line(
    template: str, previous: tuple[str, str] | None, expected: str
) -> None:
    assert format_chatbox_source(template, "안녕", "Hello", previous) == expected


def test_previous_values_do_not_expand_placeholders() -> None:
    assert (
        format_chatbox_source(
            "{previous_original}\\n{translation}", "{original}", "x", ("{translation}", "")
        )
        == "{translation}\nx"
    )


def test_translation_must_appear_outside_previous_lines() -> None:
    assert valid_chatbox_source_format(DEFAULT_CHATBOX_CUSTOM_FORMAT)
    assert not valid_chatbox_source_format("{previous_original} {translation}")
    assert not valid_chatbox_source_format("{previous_translation}")


@pytest.mark.parametrize(
    ("template", "seconds"),
    [
        ("{previous_original}\\n{translation}", DEFAULT_CHATBOX_PREVIOUS_S),
        ("{previous_original}\\n{previous_translation:20}\\n{translation}", 20),
        ("{previous_original:5}\\n{previous_translation:20}\\n{translation}", 5),
        ("{previous_original:0}\\n{translation}", 1),
        ("{previous_original:999}\\n{translation}", MAX_CHATBOX_PREVIOUS_S),
    ],
)
def test_retention_seconds_come_from_first_argument(template: str, seconds: int) -> None:
    retention = chatbox_retention(template, "a", "b", templated=True)
    assert retention is not None
    assert retention.seconds == seconds


def test_templates_without_previous_placeholders_do_not_retain() -> None:
    assert chatbox_retention(None, "a", "b", templated=True) is None
    assert chatbox_retention("{original}\\n{translation}", "a", "b", templated=True) is None
    assert (
        chatbox_retention("{previous_original:abc}\\n{translation}", "a", "b", templated=True)
        is None
    )


def test_messages_within_retention_stack_and_expire() -> None:
    paginator, sender, clock = _paginator()

    paginator.enqueue(_speech("하나", "one", clock))
    clock.advance(10)
    paginator.enqueue(_speech("둘", "two", clock))
    clock.advance(10)
    paginator.enqueue(_speech("셋", "three", clock))
    clock.advance(16)
    paginator.enqueue(_speech("넷", "four", clock))

    assert sender.sent == [
        "하나 (one)",
        "하나 (one)\n둘 (two)",
        "둘 (two)\n셋 (three)",
        "넷 (four)",
    ]


def test_revisions_replace_their_own_line() -> None:
    paginator, sender, clock = _paginator()
    utterance_id = uuid.uuid4()

    paginator.enqueue(_speech("하나", "one", clock, turn_order=0))
    clock.advance(1)
    paginator.enqueue(_speech("둘", "tw", clock, utterance_id=utterance_id, turn_order=1))
    clock.advance(1)
    paginator.enqueue(
        _speech("둘", "two", clock, utterance_id=utterance_id, revision=1, turn_order=1)
    )

    assert sender.sent == ["하나 (one)", "하나 (one)\n둘 (tw)", "하나 (one)\n둘 (two)"]


def test_previous_lines_drop_when_message_exceeds_chatbox_limit() -> None:
    paginator, sender, clock = _paginator()

    paginator.enqueue(_speech("a" * 30, "b" * 30, clock))
    paginator.enqueue(_speech("c" * 40, "d" * 40, clock))
    paginator.enqueue(_speech("e", "f", clock))

    first, second = f"{'a' * 30} ({'b' * 30})", f"{'c' * 40} ({'d' * 40})"
    assert sender.sent == [first, second, f"{second}\ne (f)"]


def test_message_without_retention_resets_previous() -> None:
    paginator, sender, clock = _paginator()

    paginator.enqueue(_speech("하나", "one", clock))
    paginator.enqueue(_speech("notice", "notice", clock, template=None))
    paginator.enqueue(_speech("둘", "two", clock))

    assert sender.sent == ["하나 (one)", "notice (notice)", "둘 (two)"]


def test_untemplated_body_keeps_previous_line_position() -> None:
    paginator, sender, clock = _paginator()
    below = "{original}\\n{translation}\\n↑ {previous_translation}"

    paginator.enqueue(_speech("하나", "one\nuno", clock, template=below, templated=False))
    paginator.enqueue(_speech("둘", "two\ndos", clock, template=below, templated=False))
    paginator.enqueue(_speech("셋", None, clock, template=PREVIOUS_ABOVE, templated=False))
    paginator.enqueue(_speech("넷", None, clock, template=PREVIOUS_ABOVE, templated=False))

    assert sender.sent == ["one\nuno", "two\ndos\n↑ one\nuno", "둘 (two\ndos)\n셋", "넷"]


@pytest.mark.parametrize("templated", [True, False])
def test_blank_line_separates_previous_only_when_shown(templated: bool) -> None:
    paginator, sender, clock = _paginator()
    template = DEFAULT_CHATBOX_CUSTOM_FORMAT

    paginator.enqueue(_speech("하나", "one", clock, template=template, templated=templated))
    paginator.enqueue(_speech("둘", "two", clock, template=template, templated=templated))

    first, second = ("하나\none", "둘\ntwo") if templated else ("one", "two")
    assert sender.sent == [first, f"하나 (one)\n\n{second}"]


def test_previous_value_newlines_do_not_leave_blank_edges() -> None:
    template = "{previous_original}\\n{translation}"
    current = chatbox_retention(template, "", "B", templated=False)
    previous = chatbox_retention(template, "\nA", "", templated=False)
    assert current is not None and previous is not None

    assert compose_chatbox_with_previous(current, "B", previous) == "A\nB"


class _FailingSender(FakeSender):
    def __init__(self, failing: str) -> None:
        super().__init__()
        self.failing = failing

    def send_chatbox(self, text: str) -> None:
        if self.failing in text:
            raise OSError("send failed")
        super().send_chatbox(text)


def test_failed_send_does_not_become_previous_message() -> None:
    clock = FakeClock()
    sender = _FailingSender("둘")
    paginator = ChatboxPaginator(sender=sender, clock=clock)

    paginator.enqueue(_speech("하나", "one", clock))
    paginator.enqueue(_speech("둘", "two", clock))
    paginator.enqueue(_speech("셋", "three", clock))

    assert sender.sent == ["하나 (one)", "하나 (one)\n셋 (three)"]


def test_immediate_notice_resets_previous_message() -> None:
    paginator, sender, clock = _paginator()

    paginator.enqueue(_speech("하나", "one", clock))
    assert paginator.send_immediate("PuriPuly ON!") == (True, None)
    paginator.enqueue(_speech("둘", "two", clock))

    assert sender.sent == ["하나 (one)", "PuriPuly ON!", "둘 (two)"]


def test_overflowing_preview_keeps_previous_for_its_correction() -> None:
    paginator, sender, clock = _paginator()
    utterance_id = uuid.uuid4()

    paginator.enqueue(_speech("a" * 30, "b" * 30, clock, turn_order=0))
    paginator.enqueue(_speech("c" * 40, "d" * 40, clock, utterance_id=utterance_id, turn_order=1))
    paginator.enqueue(_speech("c", "d", clock, utterance_id=utterance_id, revision=1, turn_order=1))

    first = f"{'a' * 30} ({'b' * 30})"
    assert sender.sent == [first, f"{'c' * 40} ({'d' * 40})", f"{first}\nc (d)"]


@pytest.mark.parametrize(
    ("translation_len", "preview_pages"),
    [
        (71, [f"{'c' * 70} ({'d' * 71})"]),
        (72, ["c" * 70]),
    ],
)
@pytest.mark.parametrize("expired", [False, True])
def test_paginated_preview_keeps_previous_for_its_correction(
    translation_len: int, preview_pages: list[str], expired: bool
) -> None:
    paginator, sender, clock = _paginator()
    utterance_id = uuid.uuid4()

    paginator.enqueue(_speech("하나", "one", clock, turn_order=0))
    if expired:
        clock.advance(16)
    paginator.enqueue(
        _speech("c" * 70, "d" * translation_len, clock, utterance_id=utterance_id, turn_order=1)
    )
    paginator.enqueue(_speech("c", "d", clock, utterance_id=utterance_id, revision=1, turn_order=1))
    clock.advance(paginator.page_interval_s)
    paginator.process_due()
    paginator.enqueue(_speech("셋", "three", clock, turn_order=2))

    correction = "c (d)" if expired else "하나 (one)\nc (d)"
    assert sender.sent == ["하나 (one)", *preview_pages, correction, "c (d)\n셋 (three)"]
