from __future__ import annotations

import asyncio
import logging
import textwrap
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal
from uuid import UUID

from puripuly_heart.core.chatbox_format import (
    CHATBOX_MAX_LINES,
    DEFAULT_CHATBOX_SOURCE_FORMAT,
    chatbox_retention,
    compose_chatbox_with_previous,
    format_chatbox_source,
)
from puripuly_heart.core.clock import Clock
from puripuly_heart.core.diagnostic_validation import (
    DIAGNOSTIC_REDACTION_MARKER,
    DIAGNOSTIC_SINK_CHATBOX_DISCLOSURE,
    DIAGNOSTIC_VALIDATION_STATUS_ACCEPTED,
    redact_text_for_sink,
)
from puripuly_heart.core.diagnostics import emit_failure, exception_diagnostics
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.osc.sender import OscSender
from puripuly_heart.core.output.chatbox import SelfUtterancePublication, SystemDisclosurePublication
from puripuly_heart.core.runtime_logging import SessionRuntimeLoggingService
from puripuly_heart.domain.models import ChatboxPageCoverage, ChatboxRetention, OSCMessage

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ChatboxPaginator:
    sender: OscSender
    clock: Clock
    max_chars: int = 144
    page_interval_s: float = 3.0
    runtime_logging: SessionRuntimeLoggingService | None = None
    self_speech_waiting_capacity: int = 8
    self_speech_waiting_ttl_s: float = 12.0
    stage_recorder: Callable[..., object] | None = None
    _pending_pages: deque[tuple[int, str]] = field(default_factory=deque, init=False, repr=False)
    _pending_messages: list[OSCMessage] | None = None
    _next_page_at: float = 0.0
    _schedule_changed: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _active_message: OSCMessage | None = field(default=None, init=False, repr=False)
    _active_page_index: int = field(default=0, init=False, repr=False)
    _active_page_count: int = field(default=0, init=False, repr=False)
    _revision_first_page: int = field(default=0, init=False, repr=False)
    _sent_turn_key: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _sent_coverage: ChatboxPageCoverage | None = field(default=None, init=False, repr=False)
    _last_sent_index: int = field(default=-1, init=False, repr=False)
    _sent_pages: list[str | None] = field(default_factory=list, init=False, repr=False)
    _active_message_has_success: bool = field(default=False, init=False, repr=False)
    _latest_self_turn_key: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _latest_self_utterance_id: UUID | None = field(default=None, init=False, repr=False)
    _latest_self_revision: int = field(default=-1, init=False, repr=False)
    _typing_reasons: set[str] = field(default_factory=set, init=False, repr=False)
    _legacy_typing_active: bool = field(default=False, init=False, repr=False)
    _last_typing_state: bool = field(default=False, init=False, repr=False)
    _delivery_observer: Callable[[OSCMessage, str, ErrorDiagnostics | None], None] | None = field(
        default=None, init=False, repr=False
    )
    _stream_final_revisions: dict[tuple[UUID, int], bool] = field(
        default_factory=dict, init=False, repr=False
    )
    _recent_messages: list[tuple[UUID, ChatboxRetention, float]] = field(
        default_factory=list, init=False, repr=False
    )
    _active_recent_messages: list[tuple[UUID, ChatboxRetention, float]] = field(
        default_factory=list, init=False, repr=False
    )
    last_failure_diagnostics: ErrorDiagnostics | None = field(default=None, init=False)
    delivery_observer_failure: ErrorDiagnostics | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.max_chars <= 0:
            raise ValueError("max_chars must be > 0")
        if self.page_interval_s <= 0:
            raise ValueError("page_interval_s must be > 0")
        if self.self_speech_waiting_capacity < 1:
            raise ValueError("self_speech_waiting_capacity must be positive")
        if self.self_speech_waiting_ttl_s <= 0:
            raise ValueError("self_speech_waiting_ttl_s must be positive")
        self._pending_messages = []

    def bind_delivery_observer(
        self, observer: Callable[[OSCMessage, str, ErrorDiagnostics | None], None]
    ) -> None:
        self._delivery_observer = observer

    def _notify_delivery(
        self,
        message: OSCMessage,
        status: str,
        diagnostics: ErrorDiagnostics | None = None,
        *,
        forget_revision: bool = True,
    ) -> None:
        if self._delivery_observer is not None:
            try:
                self._delivery_observer(message, status, diagnostics)
            except Exception as exc:
                self.delivery_observer_failure = replace(
                    exception_diagnostics(
                        exc,
                        component="output_runtime",
                        operation="observe",
                        code="output_observer_failed",
                        fields={"publication_id": str(message.utterance_id)},
                    ),
                    cause_id=diagnostics.diagnostic_id if diagnostics else None,
                    visibility="diagnostic_only",
                )
                emit_failure(
                    logger,
                    self.delivery_observer_failure,
                    severity="warning",
                    disposition="degraded",
                    stage="routing_observer",
                )
        if forget_revision and status not in {
            "first_page_sent",
            "revision_page_sent",
            "output_send_failed",
            "page_send_failed",
        }:
            self._stream_final_revisions.pop(
                (message.utterance_id, message.presentation_revision), None
            )

    def enqueue_self_turn(self, message: OSCMessage, *, final: bool) -> OSCMessage | None:
        return self._enqueue(message, final=final)

    def promote_self_turn(self, utterance_id: UUID, revision: int) -> None:
        key = (utterance_id, revision)
        if key in self._stream_final_revisions:
            self._stream_final_revisions[key] = True

    def enqueue(self, message: OSCMessage) -> OSCMessage | None:
        return self._enqueue(message, final=None)

    def _enqueue(self, message: OSCMessage, *, final: bool | None) -> OSCMessage | None:
        pages = self._message_pages(message)
        page_count = len(pages)
        disposition = None
        if message.self_turn_key is not None:
            disposition = self._prepare_self_turn_enqueue(message, page_count=page_count)
            if disposition == "rejected":
                self._notify_delivery(message, "output_superseded", forget_revision=False)
                return None
        if final is not None:
            key = (message.utterance_id, message.presentation_revision)
            self._stream_final_revisions[key] = final
        if disposition == "queued":
            return None
        if self._is_paginating():
            evicted: OSCMessage | None = None
            if message.self_speech:
                waiting_speech_indexes = [
                    index
                    for index, pending in enumerate(self._pending_messages)
                    if pending.self_speech
                ]
                if len(waiting_speech_indexes) >= self.self_speech_waiting_capacity:
                    evicted = self._pending_messages.pop(waiting_speech_indexes[0])
                    self._notify_delivery(evicted, "output_overload")
                    self._record_stage(
                        "message_terminal",
                        utterance_id=str(evicted.utterance_id),
                        status="output_overload",
                    )
            self._pending_messages.append(message)
            self._record_stage(
                "message_enqueue",
                utterance_id=str(message.utterance_id),
                text_len=len(message.text),
                page_count=page_count,
                started=False,
                turn_generation=message.turn_generation,
                turn_order=message.turn_order,
                presentation_revision=message.presentation_revision,
                target_indexes=message.target_indexes,
                target_languages=message.target_languages,
            )
            return evicted
        self._record_stage(
            "message_enqueue",
            utterance_id=str(message.utterance_id),
            text_len=len(message.text),
            page_count=page_count,
            started=True,
            turn_generation=message.turn_generation,
            turn_order=message.turn_order,
            presentation_revision=message.presentation_revision,
            target_indexes=message.target_indexes,
            target_languages=message.target_languages,
        )
        self._start_message(message, pages)
        if not self._is_paginating():
            self._drain_pending_messages()
        return None

    async def run_flush_loop(self) -> None:
        while True:
            self.process_due()
            self._schedule_changed.clear()
            delay = self._next_page_at - self.clock.now() if self._pending_pages else None
            try:
                async with asyncio.timeout(delay):
                    await self._schedule_changed.wait()
            except TimeoutError:
                pass

    def process_due(self) -> None:
        active = self._active_message
        if active is not None and active.is_current is not None and not active.is_current():
            self._notify_delivery(active, "publication_revoked")
            self._forget_sent_pages()
            self._clear_active_message()
        if not self._is_paginating():
            self._drain_pending_messages()
            return

        now = self.clock.now()
        if now < self._next_page_at:
            return

        self._send_next_page()

        if self._pending_pages:
            return

        if self._active_message is not None:
            self._stream_final_revisions.pop(
                (self._active_message.utterance_id, self._active_message.presentation_revision),
                None,
            )
        self._active_message = None
        self._active_page_index = 0
        self._active_page_count = 0
        self._drain_pending_messages()

    def _send_next_page(self) -> None:
        index, page = self._pending_pages.popleft()
        self._active_page_index = index
        sent = self._send_page(text=page, remaining_parts=len(self._pending_pages))
        if sent:
            self._recent_messages = self._active_recent_messages
        if self._sent_turn_key is not None:
            if index == len(self._sent_pages):
                self._sent_pages.append(page if sent else None)
            elif sent:
                self._sent_pages[index] = page
            if sent:
                self._last_sent_index = index
                del self._sent_pages[self._active_page_count :]
        self._next_page_at = self.clock.now() + self.page_interval_s

    def send_immediate(self, text: str) -> tuple[bool, ErrorDiagnostics | None]:
        """Return local send outcome and safe cause without changing pagination."""
        text = text.strip()
        if not text:
            return False, None
        try:
            self.sender.send_chatbox(text)
        except Exception as exc:
            return False, self._local_send_diagnostics(exc)
        self._recent_messages.clear()
        return True, None

    def send_typing(self, is_typing: bool) -> None:
        """Forward typing indicator to the OSC sender."""
        self._legacy_typing_active = bool(is_typing)
        if not is_typing and self._typing_reasons:
            self._apply_typing_state(operation="typing_state")
            return
        self._send_typing_state(self._is_typing_active(), operation="typing_state")

    def set_typing_reason(self, reason: str, active: bool) -> None:
        reason = reason.strip()
        if not reason:
            raise ValueError("reason must be non-empty")
        was_typing = self._is_typing_active()
        if active:
            self._typing_reasons.add(reason)
        else:
            self._typing_reasons.discard(reason)
        self._apply_typing_state(was_typing=was_typing)

    def clear_typing_reasons(self) -> None:
        if not self._typing_reasons and self._last_typing_state == self._is_typing_active():
            return
        self._typing_reasons.clear()
        self._apply_typing_state(operation="typing_clear")

    def _is_typing_active(self) -> bool:
        return self._legacy_typing_active or bool(self._typing_reasons)

    def _apply_typing_state(
        self, *, was_typing: bool | None = None, operation: str = "typing_reason"
    ) -> None:
        is_typing = self._is_typing_active()
        previous = self._last_typing_state if was_typing is None else was_typing
        if is_typing != previous or is_typing != self._last_typing_state:
            self._send_typing_state(is_typing, operation=operation)

    def _send_typing_state(self, is_typing: bool, *, operation: str) -> None:
        try:
            self.sender.send_typing(is_typing)
            self._last_typing_state = bool(is_typing)
        except Exception as exc:
            self._emit_local_send_failure("typing_state", exc, operation=operation)

    def drop_pending(self) -> None:
        """Drop queued chatbox pages/messages during output runtime shutdown."""
        assert self._pending_messages is not None
        dropped_pages = len(self._pending_pages)
        dropped_messages = len(self._pending_messages)
        if self._active_message is not None:
            self._notify_delivery(self._active_message, "output_runtime_closing")
            self._record_stage(
                "message_terminal",
                utterance_id=str(self._active_message.utterance_id),
                status="output_runtime_closing",
            )
        for message in self._pending_messages:
            self._notify_delivery(message, "output_runtime_closing")
            self._record_stage(
                "message_terminal",
                utterance_id=str(message.utterance_id),
                status="output_runtime_closing",
            )
        self._pending_pages.clear()
        self._pending_messages.clear()
        self._stream_final_revisions.clear()
        self._forget_sent_pages()
        self._recent_messages.clear()
        self._next_page_at = 0.0
        self._schedule_changed.set()
        self._active_message = None
        self._active_page_index = 0
        self._active_page_count = 0
        if dropped_pages or dropped_messages:
            self._emit_basic(
                "[Basic][OSC] chatbox backlog dropped on output shutdown "
                f"pages={dropped_pages} messages={dropped_messages}"
            )

    def _is_paginating(self) -> bool:
        return bool(self._pending_pages)

    def _prepare_self_turn_enqueue(
        self,
        message: OSCMessage,
        *,
        page_count: int,
    ) -> Literal["rejected", "queued"] | None:
        assert self._pending_messages is not None
        incoming_key = message.self_turn_key
        assert incoming_key is not None
        if self._latest_self_turn_key is not None:
            if self._latest_self_turn_key > incoming_key:
                return "rejected"
            if self._latest_self_turn_key == incoming_key:
                if self._latest_self_utterance_id != message.utterance_id:
                    raise ValueError("self turn key cannot identify multiple parent utterances")
                if self._latest_self_revision >= message.presentation_revision:
                    return "rejected"
        active = self._active_message if self._is_paginating() else None
        active_key = None if active is None else active.self_turn_key
        existing_self_messages = tuple(
            candidate
            for candidate in (active, *self._pending_messages)
            if candidate is not None and candidate.self_turn_key is not None
        )
        if any(candidate.self_turn_key > incoming_key for candidate in existing_self_messages):
            return "rejected"
        for candidate in existing_self_messages:
            if (
                candidate.self_turn_key == incoming_key
                and candidate.utterance_id != message.utterance_id
            ):
                raise ValueError("self turn key cannot identify multiple parent utterances")
        if any(
            candidate.self_turn_key == incoming_key
            and candidate.presentation_revision >= message.presentation_revision
            for candidate in existing_self_messages
        ):
            return "rejected"
        self._latest_self_turn_key = incoming_key
        self._latest_self_utterance_id = message.utterance_id
        self._latest_self_revision = message.presentation_revision

        active_pruned = False
        dropped_pages = 0
        if active is not None and active_key == incoming_key:
            dropped_pages = self._clear_active_message()
            self._record_stage(
                "chatbox_revision_replaced",
                utterance_id=str(message.utterance_id),
                turn_generation=message.turn_generation,
                turn_order=message.turn_order,
                previous_revision=active.presentation_revision,
                presentation_revision=message.presentation_revision,
                location="active",
                dropped_pages=dropped_pages,
                target_indexes=message.target_indexes,
                target_languages=message.target_languages,
            )
        elif active is not None and active_key is not None and active_key < incoming_key:
            if (
                (active.is_current is None or active.is_current())
                and self._stream_final_revisions.get(
                    (active.utterance_id, active.presentation_revision), True
                )
                and self.clock.now() >= self._next_page_at
            ):
                self._send_next_page()
            active_pruned = self._is_paginating()
            if active_pruned:
                self._notify_delivery(active, "output_superseded")
            dropped_pages = self._clear_active_message()
            if active_pruned:
                self._record_stage(
                    "message_terminal",
                    utterance_id=str(active.utterance_id),
                    status="output_superseded",
                )

        replaced_pending_revision: int | None = None
        replacement_index: int | None = None
        pruned_messages = 0
        next_pending: list[OSCMessage] = []
        for candidate in self._pending_messages:
            candidate_key = candidate.self_turn_key
            if candidate_key is None:
                next_pending.append(candidate)
                continue
            if candidate_key < incoming_key:
                self._notify_delivery(candidate, "output_superseded")
                if replacement_index is None:
                    replacement_index = len(next_pending)
                pruned_messages += 1
                self._record_stage(
                    "message_terminal",
                    utterance_id=str(candidate.utterance_id),
                    status="output_superseded",
                )
                continue
            if candidate_key == incoming_key:
                self._notify_delivery(candidate, "output_superseded")
                if replacement_index is None:
                    replacement_index = len(next_pending)
                replaced_pending_revision = max(
                    candidate.presentation_revision,
                    replaced_pending_revision or 0,
                )
                continue
            next_pending.append(candidate)
        self._pending_messages[:] = next_pending

        if replaced_pending_revision is not None:
            self._record_stage(
                "chatbox_revision_replaced",
                utterance_id=str(message.utterance_id),
                turn_generation=message.turn_generation,
                turn_order=message.turn_order,
                previous_revision=replaced_pending_revision,
                presentation_revision=message.presentation_revision,
                location="pending",
                dropped_pages=0,
                target_indexes=message.target_indexes,
                target_languages=message.target_languages,
            )

        if active_pruned or pruned_messages:
            self._record_stage(
                "chatbox_older_turn_pruned",
                utterance_id=str(message.utterance_id),
                turn_generation=message.turn_generation,
                turn_order=message.turn_order,
                presentation_revision=message.presentation_revision,
                pruned_messages=pruned_messages,
                pruned_pages=dropped_pages,
                target_indexes=message.target_indexes,
                target_languages=message.target_languages,
            )

        if self._is_paginating() and replacement_index is not None:
            self._pending_messages.insert(replacement_index, message)
            self._record_stage(
                "message_enqueue",
                utterance_id=str(message.utterance_id),
                text_len=len(message.text),
                page_count=page_count,
                started=False,
                replaced=True,
                turn_generation=message.turn_generation,
                turn_order=message.turn_order,
                presentation_revision=message.presentation_revision,
                target_indexes=message.target_indexes,
                target_languages=message.target_languages,
            )
            return "queued"
        return None

    def _clear_active_message(self) -> int:
        dropped_pages = len(self._pending_pages)
        self._pending_pages.clear()
        self._schedule_changed.set()
        if self._active_message is not None:
            self._stream_final_revisions.pop(
                (self._active_message.utterance_id, self._active_message.presentation_revision),
                None,
            )
        self._active_message = None
        self._active_page_index = 0
        self._active_page_count = 0
        return dropped_pages

    def _message_pages(self, message: OSCMessage) -> list[str]:
        text = message.text.strip()
        if not text:
            return []
        return self._split_text(text, preserve_newlines=message.presentation_revision > 0)

    def _forget_sent_pages(self) -> None:
        self._sent_pages.clear()
        self._sent_turn_key = None
        self._sent_coverage = None
        self._last_sent_index = -1

    def _start_message(self, message: OSCMessage, parts: list[str]) -> None:
        if message.is_current is not None and not message.is_current():
            self._forget_sent_pages()
            self._notify_delivery(message, "publication_revoked")
            return
        if not parts:
            self._forget_sent_pages()
            self._notify_delivery(message, "output_empty")
            self._record_stage(
                "message_terminal",
                utterance_id=str(message.utterance_id),
                status="output_empty",
            )
            return

        parts, recent_messages = self._stack_recent_messages(message, parts)
        key = message.self_turn_key
        if key is None or key != self._sent_turn_key:
            self._forget_sent_pages()
            self._sent_turn_key = key
        if self._sent_coverage != message.page_coverage:
            self._sent_pages.clear()
            self._sent_coverage = message.page_coverage
        self._pending_pages.extend(
            (index, page)
            for index, page in enumerate(parts)
            if index >= len(self._sent_pages) or self._sent_pages[index] != page
        )
        if not self._pending_pages and self._last_sent_index >= len(parts):
            self._pending_pages.append((len(parts) - 1, parts[-1]))
        if not self._pending_pages:
            del self._sent_pages[len(parts) :]
            self._notify_delivery(message, "pages_reused")
            return

        self._active_recent_messages = recent_messages
        self._active_message = message
        self._revision_first_page = self._pending_pages[0][0]
        self._active_page_count = len(parts)
        self._active_message_has_success = False
        if (
            self._revision_first_page == 0
            or self._revision_first_page < len(self._sent_pages)
            or self.clock.now() >= self._next_page_at
        ):
            self._send_next_page()
        if self._pending_pages:
            self._schedule_changed.set()
            return
        self._stream_final_revisions.pop(
            (message.utterance_id, message.presentation_revision), None
        )
        self._active_message = None
        self._active_page_index = 0
        self._active_page_count = 0

    def _stack_recent_messages(
        self, message: OSCMessage, parts: list[str]
    ) -> tuple[list[str], list[tuple[UUID, ChatboxRetention, float]]]:
        retention = message.retention
        if retention is None:
            return parts, []
        now = self.clock.now()
        current = (message.utterance_id, retention, now)
        others = [entry for entry in self._recent_messages if entry[0] != message.utterance_id]
        if not others or now - others[-1][2] > retention.seconds:
            return parts, [current]
        previous = others[-1]
        if len(parts) != 1:
            return parts, [previous, current]
        stacked = compose_chatbox_with_previous(retention, parts[0], previous[1])
        if len(stacked) > self.max_chars or stacked.count("\n") >= CHATBOX_MAX_LINES:
            return parts, [previous, current]
        return [stacked], [previous, current]

    def _drain_pending_messages(self) -> None:
        while self._pending_messages and not self._is_paginating():
            next_message = self._pending_messages.pop(0)
            if (
                next_message.self_speech
                and self.clock.now() - next_message.created_at > self.self_speech_waiting_ttl_s
            ):
                self._notify_delivery(next_message, "output_timeout")
                self._record_stage(
                    "message_terminal",
                    utterance_id=str(next_message.utterance_id),
                    status="output_timeout",
                )
                continue
            self._start_message(next_message, self._message_pages(next_message))

    def _split_text(self, text: str, *, preserve_newlines: bool = False) -> list[str]:
        if len(text) <= self.max_chars:
            return [text]
        if preserve_newlines and "\n" in text:
            return [
                text[index : index + self.max_chars]
                for index in range(0, len(text), self.max_chars)
            ]
        return textwrap.wrap(
            text,
            width=self.max_chars,
            break_long_words=True,
            break_on_hyphens=False,
            replace_whitespace=False,
        )

    def _send_page(self, *, text: str, remaining_parts: int) -> bool:
        active = self._active_message
        assert active is not None
        self_turn_final = self._stream_final_revisions.get(
            (active.utterance_id, active.presentation_revision)
        )
        first_attempt = self._active_page_index == self._revision_first_page
        try:
            self.sender.send_chatbox(text)
        except Exception as exc:
            diagnostics = self._local_send_diagnostics(exc, message=active)
            self.last_failure_diagnostics = diagnostics
            emit_failure(
                logger,
                diagnostics,
                severity="warning",
                disposition="degraded",
                stage="chatbox_page",
            )
            self._notify_delivery(
                active, "output_send_failed" if first_attempt else "page_send_failed", diagnostics
            )
            if remaining_parts == 0:
                self._record_stage(
                    (
                        "preview_revision_exhausted"
                        if self_turn_final is False
                        else "message_terminal"
                    ),
                    utterance_id=str(active.utterance_id),
                    presentation_revision=active.presentation_revision,
                    status="output_send_failed",
                )
            return False
        first_successful_page = not self._active_message_has_success
        self._active_message_has_success = True
        if first_attempt:
            self._notify_delivery(
                active, "first_page_sent" if self._active_page_index == 0 else "revision_page_sent"
            )
        self._record_stage(
            "page_send",
            utterance_id=str(active.utterance_id),
            page_index=self._active_page_index,
            first_successful_page=first_successful_page,
            page_count=self._active_page_count,
            remaining_parts=remaining_parts,
            text_len=len(text),
            turn_generation=active.turn_generation,
            turn_order=active.turn_order,
            presentation_revision=active.presentation_revision,
            target_indexes=active.target_indexes,
            target_languages=active.target_languages,
            self_turn_final=self_turn_final,
        )
        return True

    def _record_stage(self, event: str, **fields: object) -> None:
        if self.stage_recorder is None:
            return
        now = self.clock.now()
        pending = self._pending_messages or []
        oldest_created = min(
            (message.created_at for message in pending),
            default=None,
        )
        if self._active_message is not None:
            oldest_created = (
                self._active_message.created_at
                if oldest_created is None
                else min(oldest_created, self._active_message.created_at)
            )
        self.stage_recorder(
            event,
            pending_messages=len(pending),
            pending_pages=len(self._pending_pages),
            oldest_age_s=(
                None if oldest_created is None else round(max(0.0, now - oldest_created), 3)
            ),
            **fields,
        )

    def _emit_local_send_failure(
        self,
        stage: str,
        exception: BaseException,
        *,
        message: OSCMessage | None = None,
        operation: str = "publish",
    ) -> None:
        diagnostics = self._local_send_diagnostics(exception, message=message, operation=operation)
        self.last_failure_diagnostics = diagnostics
        emit_failure(logger, diagnostics, severity="warning", disposition="degraded", stage=stage)

    @staticmethod
    def _local_send_diagnostics(
        exception: BaseException, *, message: OSCMessage | None = None, operation: str = "publish"
    ) -> ErrorDiagnostics:
        active = message
        fields = {
            "destination": "self_chatbox",
            "remote_delivery": "unacknowledged",
        }
        if active is not None:
            fields["publication_id"] = str(active.utterance_id)
        diagnostics = exception_diagnostics(
            exception,
            component="osc_control",
            operation=operation,
            code="osc_local_send_failed",
            category="network",
            fields=fields,
        )
        return replace(
            diagnostics,
            channel="self" if active is not None else None,
            turn_id=str(active.utterance_id) if active is not None else None,
            generation=active.turn_generation if active is not None else None,
            operation_id=active.operation_id if active is not None else None,
            request_id=active.request_id if active is not None else None,
        )

    def _emit_basic(self, message: str, *, level: int = logging.INFO) -> None:
        if self.runtime_logging is not None:
            self.runtime_logging.emit_basic(message, level=level)
            return
        logger.log(level, message)

    def _emit_diagnostic(self, message: str, *, level: int = logging.INFO) -> None:
        if self.runtime_logging is not None:
            self.runtime_logging.emit_diagnostic(message, level=level)
            return
        logger.debug(message)


@dataclass(slots=True)
class ChatboxPaginatorOutputAdapter:
    paginator: ChatboxPaginator
    render_system_disclosure: Callable[[SystemDisclosurePublication], str]
    include_source: bool = True
    source_format: str = DEFAULT_CHATBOX_SOURCE_FORMAT

    async def publish_self_utterance(self, publication: SelfUtterancePublication) -> None:
        metadata = publication.metadata
        generation = self._non_negative_metadata_int(publication, "turn_generation")
        order = self._non_negative_metadata_int(publication, "turn_order")
        revision = self._non_negative_metadata_int(publication, "presentation_revision")
        target_indexes = self._target_indexes(publication)
        target_languages = self._target_languages(publication)
        if "turn_generation" in metadata and generation is None:
            raise TypeError("turn_generation must be a non-negative integer")
        if "turn_order" in metadata and order is None:
            raise TypeError("turn_order must be a non-negative integer")
        if "presentation_revision" in metadata and revision is None:
            raise TypeError("presentation_revision must be a non-negative integer")
        if (generation is None) != (order is None):
            raise ValueError("turn generation and order must be provided together")
        revision = revision or 0
        if generation is None and revision != 0:
            raise ValueError("presentation_revision requires self turn identity")
        message = OSCMessage(
            utterance_id=UUID(publication.utterance_id),
            text=self._merge_chatbox_text(publication),
            created_at=self.paginator.clock.now(),
            turn_generation=generation,
            turn_order=order,
            presentation_revision=revision,
            target_indexes=target_indexes,
            target_languages=target_languages,
            retention=self._chatbox_retention(publication),
        )
        self.paginator.enqueue(message)
        self.paginator.send_typing(False)

    async def publish_system_disclosure(self, publication: SystemDisclosurePublication) -> None:
        message = OSCMessage(
            utterance_id=UUID(publication.disclosure_id),
            text=_redact_chatbox_disclosure_text(self.render_system_disclosure(publication)),
            created_at=self.paginator.clock.now(),
        )
        self.paginator.enqueue(message)

    def _chatbox_retention(self, publication: SelfUtterancePublication) -> ChatboxRetention | None:
        if not self.include_source:
            return None
        transcript_text = publication.transcript_text or ""
        translation_text = publication.translation_text
        return chatbox_retention(
            self.source_format,
            transcript_text,
            translation_text,
            templated=bool(transcript_text) and translation_text is not None,
        )

    def _merge_chatbox_text(self, publication: SelfUtterancePublication) -> str:
        transcript_text = publication.transcript_text or ""
        translation_text = publication.translation_text
        if translation_text is None:
            return transcript_text
        if self.include_source and transcript_text:
            return format_chatbox_source(self.source_format, transcript_text, translation_text)
        return translation_text

    @staticmethod
    def _non_negative_metadata_int(
        publication: SelfUtterancePublication,
        key: str,
    ) -> int | None:
        value = publication.metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value

    @staticmethod
    def _target_indexes(publication: SelfUtterancePublication) -> tuple[int, ...]:
        metadata = publication.metadata
        if "target_indexes" not in metadata:
            return ()
        value = metadata["target_indexes"]
        if not isinstance(value, str) or not value:
            raise TypeError("target_indexes must be a comma-separated string")
        try:
            return tuple(int(part) for part in value.split(","))
        except ValueError as exc:
            raise TypeError("target_indexes must contain integers") from exc

    @staticmethod
    def _target_languages(publication: SelfUtterancePublication) -> tuple[str, ...]:
        metadata = publication.metadata
        if "target_languages" not in metadata:
            return ()
        value = metadata["target_languages"]
        if not isinstance(value, str) or not value:
            raise TypeError("target_languages must be a comma-separated string")
        return tuple(value.split(","))


def _redact_chatbox_disclosure_text(text: str) -> str:
    result = redact_text_for_sink(text, DIAGNOSTIC_SINK_CHATBOX_DISCLOSURE)
    if result.status == DIAGNOSTIC_VALIDATION_STATUS_ACCEPTED and result.text is not None:
        return result.text
    return DIAGNOSTIC_REDACTION_MARKER
