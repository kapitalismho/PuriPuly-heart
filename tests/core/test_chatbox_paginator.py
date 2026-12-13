from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import replace

import pytest

from puripuly_heart.core.clock import FakeClock
from puripuly_heart.core.diagnostics import DIAGNOSTIC_RECORD_ATTRIBUTE, normalize_diagnostic
from puripuly_heart.core.osc.chatbox_paginator import ChatboxPaginator
from puripuly_heart.domain.models import OSCMessage
from tests.helpers.fakes import FakeSender


def _failures(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    failures = []
    for record in caplog.records:
        failure = getattr(record, DIAGNOSTIC_RECORD_ATTRIBUTE, None)
        if failure is None:
            continue
        diagnostics, severity, disposition, stage, exception = failure
        failures.append(
            normalize_diagnostic(
                diagnostics,
                instance_id=None,
                severity=severity,
                disposition=disposition,
                stage=stage,
                exception=exception,
            )
        )
    return failures


class FakeRuntimeLogging:
    def __init__(self) -> None:
        self.basic: list[tuple[int, str]] = []
        self.detailed: list[tuple[int, str]] = []

    def emit_basic(self, message: str, *, level: int = logging.INFO) -> None:
        self.basic.append((level, message))

    def emit_diagnostic(self, message: str, *, level: int = logging.INFO) -> bool:
        self.detailed.append((level, message))
        return True


class FailingSender(FakeSender):
    def send_chatbox(self, text: str) -> None:
        _ = text
        raise OSError("boom")

    def send_typing(self, is_typing: bool) -> None:
        _ = is_typing
        raise OSError("boom")


class SelectivelyFailingSender(FakeSender):
    def __init__(self, *, fail_texts: set[str]) -> None:
        super().__init__()
        self.fail_texts = fail_texts
        self.attempted: list[str] = []

    def send_chatbox(self, text: str) -> None:
        self.attempted.append(text)
        if text in self.fail_texts:
            raise OSError("boom")
        super().send_chatbox(text)


def _message(
    text: str,
    clock: FakeClock,
    *,
    utterance_id: uuid.UUID | None = None,
    turn_generation: int | None = None,
    turn_order: int | None = None,
    presentation_revision: int = 0,
    target_indexes: tuple[int, ...] = (),
    target_languages: tuple[str, ...] = (),
    self_speech: bool = False,
) -> OSCMessage:
    return OSCMessage(
        utterance_id or uuid.uuid4(),
        text=text,
        created_at=clock.now(),
        turn_generation=turn_generation,
        turn_order=turn_order,
        presentation_revision=presentation_revision,
        target_indexes=target_indexes,
        target_languages=target_languages,
        self_speech=self_speech,
    )


def test_short_message_sends_immediately_without_cooldown() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock, page_interval_s=3.0)

    paginator.enqueue(_message("hello", clock))
    clock.advance(0.5)
    paginator.enqueue(_message("world", clock))

    assert sender.sent == ["hello", "world"]


def test_detailed_send_attempt_records_length_without_chatbox_payload() -> None:
    clock = FakeClock()
    sender = FakeSender()
    runtime_logging = FakeRuntimeLogging()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        runtime_logging=runtime_logging,
    )
    payload = "PRIVATE_PRIMARY\nPRIVATE_SECONDARY"

    paginator.enqueue(
        _message(
            payload,
            clock,
            turn_generation=2,
            turn_order=7,
            presentation_revision=2,
            target_indexes=(0, 1),
            target_languages=("zh-CN", "ja"),
        )
    )

    assert runtime_logging.detailed == []


def test_default_limits_send_144_chars_immediately_and_paginate_145_chars_every_3s() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock)

    text_144 = "x" * 144
    text_145 = "y" * 145

    paginator.enqueue(_message(text_144, clock))
    paginator.enqueue(_message(text_145, clock))

    assert sender.sent == [text_144, text_145[:144]]

    clock.advance(2.9)
    paginator.process_due()
    assert sender.sent == [text_144, text_145[:144]]

    clock.advance(0.1)
    paginator.process_due()
    assert sender.sent == [text_144, text_145[:144], text_145[144:]]


def test_long_message_sends_first_page_immediately_and_later_pages_each_wait_interval() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=5,
        page_interval_s=3.0,
    )

    paginator.enqueue(_message("abcdefghijklmnop", clock))

    assert sender.sent == ["abcde"]

    clock.advance(2.9)
    paginator.process_due()
    assert sender.sent == ["abcde"]

    clock.advance(0.1)
    paginator.process_due()
    assert sender.sent == ["abcde", "fghij"]

    paginator.process_due()
    assert sender.sent == ["abcde", "fghij"]

    clock.advance(2.9)
    paginator.process_due()
    assert sender.sent == ["abcde", "fghij"]

    clock.advance(0.1)
    paginator.process_due()
    assert sender.sent == ["abcde", "fghij", "klmno"]


def test_messages_arriving_during_pagination_wait_until_pages_finish_then_short_messages_drain() -> (
    None
):
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
    )

    paginator.enqueue(_message("abcdefghijkl", clock))
    paginator.enqueue(_message("one", clock))
    paginator.enqueue(_message("two", clock))

    assert sender.sent == ["abcd"]

    clock.advance(3.0)
    paginator.process_due()
    assert sender.sent == ["abcd", "efgh"]

    clock.advance(3.0)
    paginator.process_due()
    assert sender.sent == ["abcd", "efgh", "ijkl", "one", "two"]


def test_long_message_arriving_during_pagination_starts_after_active_pages_finish() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
    )

    paginator.enqueue(_message("abcdefghijkl", clock))
    paginator.enqueue(_message("mnopqrst", clock))

    assert sender.sent == ["abcd"]

    clock.advance(3.0)
    paginator.process_due()
    assert sender.sent == ["abcd", "efgh"]

    clock.advance(3.0)
    paginator.process_due()
    assert sender.sent == ["abcd", "efgh", "ijkl", "mnop"]

    clock.advance(3.0)
    paginator.process_due()
    assert sender.sent == ["abcd", "efgh", "ijkl", "mnop", "qrst"]


def test_queued_messages_do_not_expire_behind_long_pagination() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=2,
        page_interval_s=3.0,
    )

    paginator.enqueue(_message("abcdefghij", clock))
    paginator.enqueue(_message("ok", clock))

    for _ in range(4):
        clock.advance(3.0)
        paginator.process_due()

    assert clock.now() == 12.0
    assert sender.sent == ["ab", "cd", "ef", "gh", "ij", "ok"]


def test_failed_page_is_dropped_without_retrying_or_blocking_later_pages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    sender = SelectivelyFailingSender(fail_texts={"fghij"})
    runtime_logging = FakeRuntimeLogging()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=5,
        page_interval_s=3.0,
        runtime_logging=runtime_logging,
    )

    deliveries = []
    paginator.bind_delivery_observer(
        lambda message, status, diagnostics: deliveries.append((status, diagnostics))
    )
    paginator.enqueue(_message("abcdefghijklmnop", clock))
    assert sender.attempted == ["abcde"]
    assert sender.sent == ["abcde"]

    clock.advance(3.0)
    paginator.process_due()
    assert sender.attempted == ["abcde", "fghij"]
    assert sender.sent == ["abcde"]

    paginator.process_due()
    assert sender.attempted == ["abcde", "fghij"]

    clock.advance(2.9)
    paginator.process_due()
    assert sender.attempted == ["abcde", "fghij"]

    clock.advance(0.1)
    paginator.process_due()
    assert sender.attempted == ["abcde", "fghij", "klmno"]
    assert sender.sent == ["abcde", "klmno"]

    clock.advance(3.0)
    paginator.process_due()

    assert sender.attempted == ["abcde", "fghij", "klmno", "p"]
    assert sender.sent == ["abcde", "klmno", "p"]
    failure = _failures(caplog)[0]
    assert failure["code"] == "osc_local_send_failed"
    assert failure["fields"]["destination"] == "self_chatbox"
    assert failure["fields"]["remote_delivery"] == "unacknowledged"
    assert failure["fields"]["publication_id"] is not None
    assert failure["severity"] == "warning"
    assert [status for status, _diagnostics in deliveries] == [
        "first_page_sent",
        "page_send_failed",
    ]
    assert deliveries[1][1].diagnostic_id == failure["diagnostic_id"]


def test_send_immediate_failure_returns_false_and_logs_basic_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    sender = FailingSender()
    runtime_logging = FakeRuntimeLogging()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        runtime_logging=runtime_logging,
    )

    sent, diagnostics = paginator.send_immediate("promo")

    assert sent is False
    assert diagnostics is not None
    failure = normalize_diagnostic(
        diagnostics,
        instance_id=None,
        severity="warning",
        disposition="degraded",
        stage="chatbox_page",
    )
    assert failure["code"] == "osc_local_send_failed"
    assert failure["fields"]["exception_class"] == "OSError"
    assert failure["severity"] == "warning"


def test_typing_indicator_is_forwarded_and_failure_is_basic_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock)

    paginator.send_typing(True)

    assert sender.typing == [True]

    failing_sender = FailingSender()
    runtime_logging = FakeRuntimeLogging()
    failing_paginator = ChatboxPaginator(
        sender=failing_sender,
        clock=clock,
        runtime_logging=runtime_logging,
    )
    failing_paginator.send_typing(False)

    failure = _failures(caplog)[0]
    assert failure["code"] == "osc_local_send_failed"
    assert failure["stage"] == "typing_state"
    assert "boom" not in repr(failure)


def test_typing_reasons_keep_indicator_visible_until_all_reasons_clear() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock)

    paginator.set_typing_reason("manual_input", True)
    paginator.set_typing_reason("manual_submit:1", True)
    paginator.set_typing_reason("manual_input", False)
    paginator.send_typing(False)
    paginator.set_typing_reason("manual_submit:1", False)

    assert sender.typing == [True, False]


def test_legacy_typing_keeps_indicator_visible_until_legacy_state_clears() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock)

    paginator.send_typing(True)
    paginator.set_typing_reason("manual_input", True)
    paginator.set_typing_reason("manual_input", False)
    paginator.clear_typing_reasons()
    paginator.send_typing(False)

    assert sender.typing == [True, False]


def test_clear_typing_reasons_clears_active_aggregate_state() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock)

    paginator.set_typing_reason("manual_input", True)
    paginator.set_typing_reason("manual_submit:1", True)
    paginator.clear_typing_reasons()

    assert sender.typing == [True, False]


def test_send_immediate_trims_and_does_not_delay_pagination() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=5,
        page_interval_s=3.0,
    )

    paginator.enqueue(_message("abcdefghijkl", clock))
    clock.advance(1.0)
    sent, diagnostics = paginator.send_immediate(" promo ")
    clock.advance(1.9)
    paginator.process_due()
    assert sender.sent == ["abcde", "promo"]

    clock.advance(0.1)
    paginator.process_due()

    assert sent is True
    assert diagnostics is None
    assert sender.sent == ["abcde", "promo", "fghij"]


def test_send_immediate_sends_long_text_as_one_packet() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=5,
        page_interval_s=3.0,
    )

    sent, diagnostics = paginator.send_immediate("abcdefghij")
    clock.advance(3.0)
    paginator.process_due()

    assert sent is True
    assert diagnostics is None
    assert sender.sent == ["abcdefghij"]


def test_invalid_limits_raise_value_error() -> None:
    clock = FakeClock()
    sender = FakeSender()

    with pytest.raises(ValueError, match="max_chars"):
        ChatboxPaginator(sender=sender, clock=clock, max_chars=0)

    with pytest.raises(ValueError, match="page_interval_s"):
        ChatboxPaginator(sender=sender, clock=clock, page_interval_s=0)


def test_chatbox_stage_recorder_separates_enqueue_from_udp_page_send() -> None:
    clock = FakeClock()
    sender = FakeSender()
    stages: list[tuple[str, dict[str, object]]] = []

    def record(event: str, **fields: object) -> None:
        stages.append((event, fields))

    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
        stage_recorder=record,
    )
    first = _message("abcdefgh", clock)
    second = _message("ijkl", clock)

    paginator.enqueue(first)
    paginator.enqueue(second)

    assert [event for event, _fields in stages] == [
        "message_enqueue",
        "page_send",
        "message_enqueue",
    ]
    assert stages[0][1]["started"] is True
    assert stages[1][1]["page_index"] == 0
    assert stages[1][1]["remaining_parts"] == 1
    assert stages[2][1]["started"] is False
    assert stages[2][1]["pending_messages"] == 1
    assert "text" not in stages[1][1]
    assert all("abcdefgh" not in str(fields) for _event, fields in stages)

    clock.advance(3.0)
    paginator.process_due()

    first_pages = [
        fields
        for event, fields in stages
        if event == "page_send" and fields["utterance_id"] == str(first.utterance_id)
    ]
    assert [fields["page_index"] for fields in first_pages] == [0, 1]
    assert first_pages[1]["remaining_parts"] == 0


async def test_waiting_scheduler_delivers_only_the_replacement_tail() -> None:
    clock = FakeClock()
    tail_sent = asyncio.Event()

    class Sender(FakeSender):
        def send_chatbox(self, text: str) -> None:
            super().send_chatbox(text)
            if text == "5678":
                tail_sent.set()

    sender = Sender()
    paginator = ChatboxPaginator(sender, clock, max_chars=4, page_interval_s=30.0)
    parent = _message("abcdefgh", clock, turn_generation=2, turn_order=7, presentation_revision=1)
    scheduler = asyncio.create_task(paginator.run_flush_loop())
    try:
        await asyncio.sleep(0)
        paginator.enqueue(parent)
        await asyncio.sleep(0)
        clock.advance(30.0)
        paginator.enqueue(
            _message(
                "12345678",
                clock,
                utterance_id=parent.utterance_id,
                turn_generation=2,
                turn_order=7,
                presentation_revision=2,
            )
        )
        clock.advance(30.0)
        await asyncio.wait_for(tail_sent.wait(), timeout=2.0)
        assert sender.sent == ["abcd", "1234", "5678"]
    finally:
        scheduler.cancel()
        await asyncio.gather(scheduler, return_exceptions=True)


def test_newer_active_revision_replaces_all_unsent_pages() -> None:
    clock = FakeClock()
    sender = FakeSender()
    stages: list[tuple[str, dict[str, object]]] = []
    parent_id = uuid.uuid4()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
        stage_recorder=lambda event, **fields: stages.append((event, fields)),
    )

    paginator.enqueue(
        _message(
            "abcdefgh",
            clock,
            utterance_id=parent_id,
            turn_generation=2,
            turn_order=7,
            presentation_revision=1,
            target_indexes=(1,),
            target_languages=("ja",),
        )
    )
    paginator.enqueue(
        _message(
            "12345678",
            clock,
            utterance_id=parent_id,
            turn_generation=2,
            turn_order=7,
            presentation_revision=2,
            target_indexes=(0, 1),
            target_languages=("zh-CN", "ja"),
        )
    )
    paginator.enqueue(
        _message(
            "abcdefgh",
            clock,
            utterance_id=parent_id,
            turn_generation=2,
            turn_order=7,
            presentation_revision=1,
            target_indexes=(1,),
            target_languages=("ja",),
        )
    )
    clock.advance(3.0)
    paginator.process_due()

    assert sender.sent == ["abcd", "1234", "5678"]
    replacement = next(fields for event, fields in stages if event == "chatbox_revision_replaced")
    assert replacement["previous_revision"] == 1
    assert replacement["presentation_revision"] == 2
    assert replacement["turn_generation"] == 2
    assert replacement["turn_order"] == 7
    assert replacement["target_indexes"] == (0, 1)
    assert replacement["target_languages"] == ("zh-CN", "ja")
    assert all("abcdefgh" not in str(fields) for _event, fields in stages)


def test_revisions_continue_from_the_sent_prefix_and_correct_a_displayed_page() -> None:
    clock, sender = FakeClock(), FakeSender()
    paginator = ChatboxPaginator(sender, clock, max_chars=4)
    head = _message("aaaa", clock, turn_generation=1, turn_order=1, presentation_revision=1)
    paginator.enqueue(head)
    clock.advance(1)
    paginator.enqueue(replace(head, presentation_revision=2, text="aaaaxxxxzzzz"))
    clock.advance(1)
    paginator.enqueue(replace(head, presentation_revision=3, text="aaaaaaaa1111"))
    paginator.process_due()
    assert sender.sent == ["aaaa"]
    clock.advance(1)
    paginator.process_due()
    assert sender.sent == ["aaaa", "aaaa"]

    clock.advance(1)
    paginator.enqueue(replace(head, presentation_revision=4, text="aaaaaaaa2222"))
    clock.advance(2)
    paginator.process_due()
    assert sender.sent == ["aaaa", "aaaa", "2222"]
    clock.advance(1)
    paginator.enqueue(replace(head, presentation_revision=5, text="aaaabbbb3333"))
    assert sender.sent == ["aaaa", "aaaa", "2222", "bbbb"]
    clock.advance(2)
    paginator.process_due()
    assert sender.sent[-1] == "bbbb"
    clock.advance(1)
    paginator.process_due()
    assert sender.sent[-2:] == ["bbbb", "3333"]


def test_correction_skips_unchanged_later_positions_without_spending_intervals_on_them() -> None:
    clock, sender = FakeClock(), FakeSender()
    paginator = ChatboxPaginator(sender, clock, max_chars=4)
    original = _message("aaaabbbbcccc", clock, turn_generation=1, turn_order=1)
    paginator.enqueue(original)
    for _ in range(2):
        clock.advance(3)
        paginator.process_due()
    paginator.enqueue(replace(original, presentation_revision=1, text="aaaaxxxxccccdddd"))
    assert sender.sent == ["aaaa", "bbbb", "cccc", "xxxx"]
    clock.advance(2)
    paginator.process_due()
    assert sender.sent[-1] == "xxxx"
    clock.advance(1)
    paginator.process_due()
    assert sender.sent == ["aaaa", "bbbb", "cccc", "xxxx", "dddd"]


def test_shrink_retracts_last_successful_page_after_its_replacement_failed() -> None:
    clock = FakeClock()
    sender = SelectivelyFailingSender(fail_texts={"BAD!"})
    paginator = ChatboxPaginator(sender, clock, max_chars=4)
    original = _message("HEADOLD!", clock, turn_generation=1, turn_order=1)
    paginator.enqueue(original)
    clock.advance(3)
    paginator.process_due()
    paginator.enqueue(replace(original, presentation_revision=1, text="HEADBAD!"))
    paginator.enqueue(replace(original, presentation_revision=2, text="HEAD"))
    assert sender.attempted == ["HEAD", "OLD!", "BAD!", "HEAD"]
    assert sender.sent == ["HEAD", "OLD!", "HEAD"]


def test_revised_suffix_does_not_skip_failed_pages() -> None:
    clock = FakeClock()
    sender = SelectivelyFailingSender(fail_texts={"bbbb"})
    paginator = ChatboxPaginator(sender, clock, max_chars=4)
    head = _message("aaaabbbbcccc", clock, turn_generation=1, turn_order=1)
    paginator.enqueue(head)
    clock.advance(3)
    paginator.process_due()
    clock.advance(3)
    paginator.process_due()
    assert sender.sent == ["aaaa", "cccc"]

    sender.fail_texts.clear()
    paginator.enqueue(replace(head, presentation_revision=1, text="aaaabbbbdddd"))
    assert sender.sent == ["aaaa", "cccc", "bbbb"]
    clock.advance(3)
    paginator.process_due()
    assert sender.sent[-1] == "dddd"


def test_revoking_revised_suffix_drops_it_without_suppressing_fresh_repeated_speech() -> None:
    clock, sender = FakeClock(), FakeSender()
    paginator = ChatboxPaginator(sender, clock, max_chars=4)
    current = True
    head = _message("aaaaold!", clock, turn_generation=1, turn_order=1)
    paginator.enqueue(head)
    paginator.enqueue(
        replace(head, presentation_revision=1, text="aaaanew!", is_current=lambda: current)
    )
    current = False
    clock.advance(3)
    paginator.process_due()
    assert sender.sent == ["aaaa"]
    paginator.enqueue(_message("aaaa", clock, turn_generation=1, turn_order=2))
    assert sender.sent == ["aaaa", "aaaa"]


def test_newer_pending_revision_replaces_in_place_behind_system_message() -> None:
    clock = FakeClock()
    sender = FakeSender()
    parent_id = uuid.uuid4()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
    )

    paginator.enqueue(_message("system!!", clock))
    receipts: list[tuple[int, str]] = []
    paginator.bind_delivery_observer(
        lambda message, status, diagnostics: receipts.append(
            (message.presentation_revision, status)
        )
    )
    paginator.enqueue(
        _message(
            "old",
            clock,
            utterance_id=parent_id,
            turn_generation=0,
            turn_order=1,
            presentation_revision=1,
        )
    )
    paginator.enqueue(
        _message(
            "new",
            clock,
            utterance_id=parent_id,
            turn_generation=0,
            turn_order=1,
            presentation_revision=2,
        )
    )
    assert receipts == [(1, "output_superseded")]
    paginator.enqueue(
        _message(
            "stale",
            clock,
            utterance_id=parent_id,
            turn_generation=0,
            turn_order=1,
            presentation_revision=0,
        )
    )
    assert receipts == [(1, "output_superseded"), (0, "output_superseded")]
    clock.advance(3.0)
    paginator.process_due()

    assert sender.sent == ["syst", "em!!", "new"]
    assert receipts == [
        (1, "output_superseded"),
        (0, "output_superseded"),
        (2, "first_page_sent"),
    ]


@pytest.mark.parametrize(
    ("elapsed_s", "old_text", "due_pages", "pruned_pages"),
    [
        pytest.param(2.5, "old-turn", [], 1, id="before-deadline"),
        pytest.param(3.0, "old-turn", ["turn"], 0, id="at-deadline"),
        pytest.param(12.0, "old-turnwide", ["turn"], 1, id="overdue-with-more-pages"),
    ],
)
def test_newer_turn_sends_only_one_due_final_page_before_pruning(
    elapsed_s: float, old_text: str, due_pages: list[str], pruned_pages: int
) -> None:
    clock = FakeClock()
    sender = FakeSender()
    stages: list[tuple[str, dict[str, object]]] = []
    deliveries: list[tuple[uuid.UUID, str]] = []
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
        stage_recorder=lambda event, **fields: stages.append((event, fields)),
    )
    paginator.bind_delivery_observer(
        lambda message, status, diagnostics: deliveries.append((message.utterance_id, status))
    )
    old = _message(old_text, clock, turn_generation=0, turn_order=4, presentation_revision=1)
    notice = _message("notice", clock)
    new = _message(
        "new",
        clock,
        turn_generation=0,
        turn_order=5,
        presentation_revision=1,
        target_indexes=(0,),
        target_languages=("zh-CN",),
    )
    paginator.enqueue_self_turn(old, final=True)
    paginator.enqueue(notice)
    clock.advance(elapsed_s)
    paginator.enqueue_self_turn(new, final=True)

    assert sender.sent == ["old-", *due_pages, "new", "noti"]
    expected_deliveries = [(old.utterance_id, "first_page_sent")]
    if pruned_pages:
        expected_deliveries.append((old.utterance_id, "output_superseded"))
    expected_deliveries.extend(
        [(new.utterance_id, "first_page_sent"), (notice.utterance_id, "first_page_sent")]
    )
    assert deliveries == expected_deliveries

    clock.advance(2.5)
    paginator.process_due()
    assert sender.sent == ["old-", *due_pages, "new", "noti"]
    clock.advance(0.5)
    paginator.process_due()

    assert sender.sent == ["old-", *due_pages, "new", "noti", "ce"]
    assert deliveries == expected_deliveries
    prunes = [fields for event, fields in stages if event == "chatbox_older_turn_pruned"]
    if pruned_pages:
        assert len(prunes) == 1
        prune = prunes[0]
        assert prune["pruned_pages"] == pruned_pages
        assert prune["pruned_messages"] == 0
        assert prune["turn_order"] == 5
        assert prune["target_indexes"] == (0,)
        assert prune["target_languages"] == ("zh-CN",)
    else:
        assert prunes == []
    assert all(old_text not in str(fields) for _event, fields in stages)


def test_newer_turn_replaces_pending_older_turn_without_dropping_system_routes() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
    )

    paginator.enqueue(_message("system!!", clock))
    paginator.enqueue(
        _message(
            "old",
            clock,
            turn_generation=3,
            turn_order=8,
            presentation_revision=1,
        )
    )
    paginator.enqueue(_message("note", clock))
    clock.advance(3.0)
    paginator.enqueue(
        _message(
            "new",
            clock,
            turn_generation=3,
            turn_order=9,
            presentation_revision=1,
        )
    )
    assert sender.sent == ["syst"]
    paginator.process_due()

    assert sender.sent == ["syst", "em!!", "new", "note"]


def test_two_line_translation_preserves_newline_across_pagination() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=5,
        page_interval_s=3.0,
    )
    text = "abcd\nwxyz"

    paginator.enqueue(
        _message(
            text,
            clock,
            turn_generation=1,
            turn_order=0,
            presentation_revision=2,
        )
    )
    clock.advance(3.0)
    paginator.process_due()

    assert sender.sent == ["abcd\n", "wxyz"]
    assert "".join(sender.sent) == text
    assert all(len(page) <= 5 for page in sender.sent)


@pytest.mark.parametrize(
    ("turn_generation", "turn_order"),
    [pytest.param(None, None, id="no-turn-identity"), pytest.param(1, 0, id="single-target-turn")],
)
def test_single_target_multiline_messages_wrap_words_and_keep_page_newlines(
    turn_generation: int | None, turn_order: int | None
) -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=5,
        page_interval_s=3.0,
    )

    paginator.enqueue(
        _message(
            "abcd\nefgh",
            clock,
            turn_generation=turn_generation,
            turn_order=turn_order,
        )
    )
    clock.advance(3.0)
    paginator.process_due()
    paginator.enqueue(
        _message(
            "ab\ncd ef",
            clock,
            turn_generation=turn_generation,
            turn_order=None if turn_order is None else turn_order + 1,
        )
    )
    clock.advance(3.0)
    paginator.process_due()

    assert sender.sent == ["abcd", "efgh", "ab\ncd", "ef"]


@pytest.mark.parametrize(
    ("older_revision", "newer_revision"),
    [(1, 0), (0, 1)],
)
def test_newer_self_turn_sends_due_pages_across_single_dual_transitions(
    older_revision: int,
    newer_revision: int,
) -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=4,
        page_interval_s=3.0,
    )

    paginator.enqueue(
        _message(
            "abcdefgh",
            clock,
            turn_generation=0,
            turn_order=0,
            presentation_revision=older_revision,
        )
    )
    clock.advance(3.0)
    paginator.enqueue(
        _message(
            "NEW",
            clock,
            turn_generation=1,
            turn_order=0,
            presentation_revision=newer_revision,
        )
    )
    assert sender.sent == ["abcd", "efgh", "NEW"]

    paginator.process_due()
    assert sender.sent == ["abcd", "efgh", "NEW"]


@pytest.mark.parametrize(
    ("promoted", "due_pages"),
    [
        pytest.param(False, [], id="draft"),
        pytest.param(True, ["efgh"], id="promoted"),
    ],
)
def test_stale_self_arrival_does_not_send_or_change_draft_eligibility(
    promoted: bool, due_pages: list[str]
) -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender, clock, max_chars=4, page_interval_s=3.0)
    old = _message("abcdefgh", clock, turn_generation=1, turn_order=0, presentation_revision=1)
    paginator.enqueue_self_turn(old, final=False)
    if promoted:
        paginator.promote_self_turn(old.utterance_id, old.presentation_revision)
    clock.advance(4.0)

    paginator.enqueue_self_turn(old, final=not promoted)
    assert sender.sent == ["abcd"]

    new = _message("NEW", clock, turn_generation=1, turn_order=1, presentation_revision=1)
    paginator.enqueue_self_turn(new, final=True)
    assert sender.sent == ["abcd", *due_pages, "NEW"]


def test_latest_self_turn_watermark_rejects_stale_messages_after_queue_drains() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock)
    current_id = uuid.uuid4()

    paginator.enqueue(
        _message(
            "current",
            clock,
            utterance_id=current_id,
            turn_generation=4,
            turn_order=3,
            presentation_revision=2,
        )
    )
    paginator.enqueue(
        _message(
            "older revision",
            clock,
            utterance_id=current_id,
            turn_generation=4,
            turn_order=3,
            presentation_revision=1,
        )
    )
    paginator.enqueue(
        _message(
            "older turn",
            clock,
            turn_generation=4,
            turn_order=2,
            presentation_revision=3,
        )
    )

    assert sender.sent == ["current"]


@pytest.mark.parametrize(
    ("fields", "error_type"),
    [
        ({"presentation_revision": True}, TypeError),
        ({"presentation_revision": 1.5}, TypeError),
        ({"presentation_revision": float("nan")}, TypeError),
        ({"turn_generation": True, "turn_order": 0}, TypeError),
        ({"turn_generation": 0, "turn_order": 1.5}, TypeError),
        ({"presentation_revision": 1}, ValueError),
    ],
)
def test_osc_message_rejects_malformed_self_turn_identity(
    fields: dict[str, object],
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        OSCMessage(
            utterance_id=uuid.uuid4(),
            text="translation",
            created_at=0.0,
            **fields,
        )


def test_self_speech_waiting_capacity_evicts_oldest_without_dropping_manual() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=1,
        self_speech_waiting_capacity=8,
    )
    paginator.enqueue(_message("ab", clock))
    speech = [_message(str(index), clock, self_speech=True) for index in range(9)]
    manual = _message("manual", clock)

    for message in speech[:8]:
        assert paginator.enqueue(message) is None
    assert paginator.enqueue(manual) is None

    assert paginator.enqueue(speech[8]) is speech[0]
    assert manual in paginator._pending_messages
    assert len([item for item in paginator._pending_messages if item.self_speech]) == 8


def test_self_speech_waiting_ttl_expires_speech_but_preserves_manual() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(
        sender=sender,
        clock=clock,
        max_chars=1,
        page_interval_s=1.0,
        self_speech_waiting_ttl_s=12.0,
    )
    paginator.enqueue(_message("ab", clock))
    paginator.enqueue(_message("speech", clock, self_speech=True))
    paginator.enqueue(_message("manual", clock))

    clock.advance(13.0)
    paginator.process_due()

    assert sender.sent == ["a", "b", "m"]


def test_empty_self_turn_settles_delivery_once_without_sending() -> None:
    clock = FakeClock()
    sender = FakeSender()
    deliveries: list[tuple[uuid.UUID, str]] = []
    paginator = ChatboxPaginator(sender=sender, clock=clock, page_interval_s=3.0)
    paginator.bind_delivery_observer(
        lambda message, status, diagnostics: deliveries.append((message.utterance_id, status))
    )

    empty = _message(
        "",
        clock,
        turn_generation=1,
        turn_order=0,
        presentation_revision=0,
        self_speech=True,
    )
    paginator.enqueue_self_turn(empty, final=True)

    assert sender.sent == []
    assert deliveries == [(empty.utterance_id, "output_empty")]
    assert paginator._stream_final_revisions == {}


def test_empty_self_turns_do_not_accumulate_bookkeeping() -> None:
    clock = FakeClock()
    sender = FakeSender()
    paginator = ChatboxPaginator(sender=sender, clock=clock, page_interval_s=3.0)

    for order in range(20):
        paginator.enqueue_self_turn(
            _message("", clock, turn_generation=1, turn_order=order, self_speech=True),
            final=True,
        )
    assert paginator._stream_final_revisions == {}

    paginator.enqueue_self_turn(
        _message("hello", clock, turn_generation=1, turn_order=21, self_speech=True),
        final=True,
    )
    assert sender.sent == ["hello"]
    assert paginator._stream_final_revisions == {}


def test_empty_self_turn_settles_after_older_pagination_drains() -> None:
    clock = FakeClock()
    sender = FakeSender()
    deliveries: list[tuple[uuid.UUID, str]] = []
    paginator = ChatboxPaginator(sender=sender, clock=clock, max_chars=5, page_interval_s=3.0)
    paginator.bind_delivery_observer(
        lambda message, status, diagnostics: deliveries.append((message.utterance_id, status))
    )

    paginator.enqueue(_message("abcde fghij", clock))
    empty = _message("", clock, turn_generation=1, turn_order=0, self_speech=True)
    paginator.enqueue_self_turn(empty, final=True)
    assert (empty.utterance_id, "output_empty") not in deliveries

    clock.advance(3.0)
    paginator.process_due()

    assert (empty.utterance_id, "output_empty") in deliveries
    assert sender.sent == ["abcde", "fghij"]
    assert paginator._stream_final_revisions == {}
