from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import reduce
from typing import TYPE_CHECKING

from puripuly_heart.app.agent_chat_presentation import (
    applied_label,
    change_blocks,
    done_labels,
    tool_label,
)
from puripuly_heart.app.ports.agent_chat import (
    APP_NOTICE_PREFIX,
    IDLE_RESET,
    MANUAL_RESET,
    AgentChatPort,
    AgentChatSnapshot,
)
from puripuly_heart.app.ports.client_messages import message
from puripuly_heart.app.services.agent_chat.presentation import completed_sentences
from puripuly_heart.app.services.client_state.store import StateStore
from puripuly_heart.app.services.client_state.text import as_message, optional, part, parts
from puripuly_heart.core.stt.recognition_units import gemini_publication_text
from puripuly_heart.domain.events import SelfTurnPresentation
from puripuly_heart.domain.models import Transcript

if TYPE_CHECKING:
    from puripuly_heart.core.conversation_history import ConversationHistory

DICTATION_LIMIT = 60.0
_REPORT_STATES = ("offered", "sending", "sent", "failed")


def _last_reply(snapshot: AgentChatSnapshot) -> int | None:
    for index in range(len(snapshot.messages) - 1, -1, -1):
        entry = snapshot.messages[index]
        if entry.role == "user":
            return None
        if entry.role == "assistant" or not entry.text.startswith(APP_NOTICE_PREFIX):
            return index
    return None


def _done_parts(snapshot: AgentChatSnapshot) -> list[object]:
    subjects, others = done_labels(snapshot.tool_results, as_message)
    if not subjects:
        return others
    checked = reduce(
        lambda first, next: as_message("agent_chat.status.check.list", first=first, next=next),
        subjects,
    )
    return [as_message("agent_chat.status.check.done", subject=checked), *others]


def _status(snapshot: AgentChatSnapshot) -> dict[str, object] | None:
    if not snapshot.busy:
        return None
    if snapshot.active_tool is not None:
        label = tool_label(*snapshot.active_tool, done=False, localize=as_message)
        if label:
            return {"parts": parts([label]), "busy": True}
    if snapshot.phase == "responding":
        done = _done_parts(snapshot)
        return {"parts": parts(done), "busy": False} if done else None
    return {"parts": parts([message("agent_chat.status.thinking")]), "busy": True}


def _change_card(snapshot: AgentChatSnapshot) -> dict[str, object] | None:
    card = snapshot.confirmation
    if card is None:
        return None
    source = card if card.get("previous") else {**card, "previous": snapshot.confirmation_previous}
    return {
        "kind": "change",
        "id": str(card["id"]),
        "dismissible": True,
        "changes": [
            {
                "label": part(block.label),
                "before": _values(block.before),
                "after": _values(block.after),
                "long": block.long_text,
            }
            for block in change_blocks(source, as_message, join=tuple, names_only=True)
        ],
    }


def _values(value: object) -> list[object]:
    return parts(value if isinstance(value, tuple | list) else [value])


def _cards(snapshot: AgentChatSnapshot, failed_keys: set[str]) -> list[dict[str, object]]:
    settled = snapshot.presentation is None or snapshot.presentation.completed
    cards = []
    actions = [
        action
        for action in reversed(snapshot.setup_actions)
        if action.available and action.message_index is not None
    ]
    if settled:
        request = next(
            (
                entry
                for entry in reversed(snapshot.secure_entry_requests)
                if entry.available and entry.message_index is not None
            ),
            None,
        )
        if request is not None:
            console = next(
                (
                    action
                    for action in reversed(snapshot.setup_actions)
                    if action.secure_request_id == request.id and action.kind == "key_console"
                ),
                None,
            )
            cards.append(
                {
                    "kind": "key_entry",
                    "id": request.id,
                    "dismissible": True,
                    "provider": request.provider,
                    "console_action": (
                        console.id if console is not None and console.available else None
                    ),
                    "failed": request.id in failed_keys,
                }
            )
    change = _change_card(snapshot)
    if change is not None:
        cards.append(change)
    if not settled:
        return cards
    report = next(
        (
            offer
            for offer in reversed(snapshot.report_offers)
            if offer.message_index is not None and offer.status in _REPORT_STATES
        ),
        None,
    )
    if report is not None:
        cards.append(
            {
                "kind": "report",
                "id": report.id,
                "dismissible": report.status != "sending",
                "status": report.status,
                "ticket": report.ticket,
            }
        )
    for kinds, kind in ((("account_setup", "public_usage"), "account"), (("key_console",), "key")):
        action = next((entry for entry in actions if entry.kind in kinds), None)
        if action is not None and not any(
            card.get("console_action") == action.id for card in cards
        ):
            cards.append(
                {
                    "kind": kind,
                    "id": action.id,
                    "dismissible": True,
                    "provider": action.provider,
                    "action": action.kind,
                }
            )
    return cards


@dataclass(slots=True)
class Dictation:
    changed: Callable[[], None]
    active: bool = False
    base: str = ""
    owner: str | None = None
    started: float = 0.0
    talk_was_off: bool = False
    _order: list[str] = field(default_factory=list)
    _texts: dict[str, str] = field(default_factory=dict)
    _final: set[str] = field(default_factory=set)
    _admitted: set[str] = field(default_factory=set)
    _limit: asyncio.TimerHandle | None = None

    def start(
        self, base: str, *, owner: str, talk_was_off: bool, on_limit: Callable[[], None]
    ) -> None:
        self.active = True
        self.base = base.strip()
        self.owner = owner
        self.talk_was_off = talk_was_off
        self.started = time.monotonic()
        self._order.clear()
        self._texts.clear()
        self._final.clear()
        self._admitted.clear()
        self._limit = asyncio.get_running_loop().call_later(DICTATION_LIMIT, on_limit)
        self.changed()

    def stop(self) -> str:
        self.active = False
        self.owner = None
        if self._limit is not None:
            self._limit.cancel()
            self._limit = None
        self.changed()
        return self.text

    @property
    def text(self) -> str:
        spoken = [self._texts[key] for key in self._order if key in self._final]
        return " ".join(piece for piece in (self.base, *spoken) if piece)

    def _hear(self, identity: str, text: str, final: bool) -> None:
        if identity not in self._texts:
            self._order.append(identity)
        self._texts[identity] = text.strip()
        if final:
            self._final.add(identity)
            self.changed()

    def on_turn(self, snapshot: SelfTurnPresentation, source: str | None) -> None:
        identity = str(snapshot.utterance_id)
        if (
            self.active
            and source in ("Mic", None)
            and identity not in self._admitted
            and snapshot.created_at >= self.started
        ):
            self._hear(identity, snapshot.source_text, bool(snapshot.source_closed))

    def on_final(self, transcript: Transcript) -> None:
        if not self.active:
            return
        text = transcript.text
        if transcript.created_at is None or transcript.created_at < self.started:
            offset = next(
                (
                    origin.text_start
                    for origin in transcript.recognition_origins
                    if origin.observed_at is not None and origin.observed_at >= self.started
                ),
                None,
            )
            if offset is None:
                return
            text = gemini_publication_text(text[offset:]).strip()
        if text:
            identity = str(transcript.utterance_id)
            self._admitted.add(identity)
            self._hear(identity, text, True)


class ChatProjection:
    def __init__(
        self,
        store: StateStore,
        owner: AgentChatPort | None,
        history: ConversationHistory,
        *,
        watched: Callable[[], bool],
    ) -> None:
        self._store = store
        self._watched = watched
        self.owner = owner
        self.dictation = Dictation(self.refresh)
        self.failed_keys: set[str] = set()
        self._dismissed: set[str] = set()
        self._status_lines: dict[int, list[object]] = {}
        self._pending: list[object] = []
        self._messages: tuple = ()
        history.observe_self_turns(self.dictation.on_turn)
        if owner is not None:
            owner.observe(self._changed)
        self.refresh()

    def applied(self, changes: object) -> None:
        label = applied_label(changes, as_message) if isinstance(changes, dict) else None
        if label:
            self._pending.append(label)

    def dismiss(self, identifier: str) -> None:
        self._dismissed.add(identifier)
        self.refresh()

    def refresh(self) -> None:
        if self.owner is not None:
            self._changed(self.owner.snapshot)
        else:
            self._store.set("chat", self._section(None))

    def _changed(self, snapshot: AgentChatSnapshot) -> None:
        if len(snapshot.messages) < len(self._messages):
            self._status_lines.clear()
        self._record_status(snapshot)
        self._messages = snapshot.messages
        section = self._section(snapshot)
        self._store.set("chat", section)
        shown = next(iter(section["cards"]), None)
        if shown is not None and shown["kind"] == "report" and self._watched():
            self.owner.mark_report_displayed(shown["id"])
        self._store.replace_items(
            "chat_messages",
            {
                str(index): item
                for index, item in (
                    (index, self._message(index, entry))
                    for index, entry in enumerate(snapshot.messages)
                )
                if item is not None
            },
        )

    def _record_status(self, snapshot: AgentChatSnapshot) -> None:
        if snapshot.busy:
            return
        index = _last_reply(snapshot)
        if index is None or index in self._status_lines:
            return
        lines = [*self._pending, *_done_parts(snapshot)]
        if lines:
            self._status_lines[index] = parts(lines)
        self._pending.clear()

    def _message(self, index: int, entry: object) -> dict[str, object] | None:
        base = {
            "id": str(index),
            "archived": entry.archived,
            "greets": False,
            "status": self._status_lines.get(index, []),
        }
        if entry.role == "user":
            return {**base, "kind": "user", "lines": [entry.text], "message": None}
        if entry.role == "assistant":
            return {
                **base,
                "kind": "assistant",
                "lines": list(completed_sentences(entry.text, final=True) or (entry.text,)),
                "message": optional(entry.message),
            }
        if entry.text in (MANUAL_RESET, IDLE_RESET):
            return {
                **base,
                "kind": "reset",
                "lines": [],
                "message": message("agent_chat.reset_line").to_json(),
                "greets": entry.text != MANUAL_RESET,
            }
        if entry.text.startswith(APP_NOTICE_PREFIX):
            return None
        return {
            **base,
            "kind": "notice",
            "lines": [] if entry.message is not None else [entry.text],
            "message": optional(entry.message),
        }

    def _section(self, snapshot: AgentChatSnapshot | None) -> dict[str, object]:
        enabled = snapshot is not None and snapshot.enabled and snapshot.phase != "closed"
        live = snapshot.presentation if snapshot is not None else None
        return {
            "enabled": enabled,
            "unavailable": None if enabled else message("agent_chat.unavailable").to_json(),
            "busy": snapshot is not None and snapshot.busy,
            "status": _status(snapshot) if snapshot is not None else None,
            "reply": (
                {
                    "id": f"{live.generation}:{live.response_index}",
                    "lines": list(live.sentences),
                }
                if live is not None and not live.completed and live.sentences
                else None
            ),
            "cards": (
                [
                    card
                    for card in _cards(snapshot, self.failed_keys)
                    if card["id"] not in self._dismissed
                ]
                if snapshot is not None
                else []
            ),
            "dictation": {
                "active": self.dictation.active,
                "text": self.dictation.text,
            },
        }


__all__ = ["ChatProjection", "Dictation"]
