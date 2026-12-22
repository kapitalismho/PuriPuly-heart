from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.agent_chat import (
    AgentChatSnapshot,
    AgentMessage,
    AgentReportOffer,
    AgentToolResult,
)
from puripuly_heart.app.services.client_state.chat import ChatProjection
from puripuly_heart.app.services.client_state.conversation import ConversationProjection
from puripuly_heart.app.services.client_state.store import StateStore
from puripuly_heart.core.conversation_history import ConversationHistory, ConversationRecord


class Owner:
    def __init__(self, **snapshot) -> None:
        self.snapshot = AgentChatSnapshot(
            **{
                "enabled": True,
                "busy": False,
                "phase": "idle",
                "messages": (AgentMessage("user", "hi"), AgentMessage("assistant", "Done.")),
                "tool_results": (),
                **snapshot,
            }
        )
        self.displayed: list[str] = []

    def observe(self, _callback) -> None:
        return None

    def mark_report_displayed(self, offer: str) -> dict:
        self.displayed.append(offer)
        return {"status": "displayed"}


def projected(owner: Owner, *, watched: bool = True) -> tuple[ChatProjection, StateStore]:
    store = StateStore()
    return ChatProjection(store, owner, ConversationHistory(), watched=lambda: watched), store


def identifiers(value: object) -> list[str]:
    if not isinstance(value, dict):
        return []
    return [value["id"], *(name for item in value["values"].values() for name in identifiers(item))]


def test_checked_subjects_share_one_verb():
    owner = Owner(
        tool_results=tuple(
            AgentToolResult(str(index), topic, "ok", {})
            for index, topic in enumerate(("recognition", "languages", "audio"))
        )
    )
    _, store = projected(owner)

    [line] = store.items("chat_messages")["1"]["status"]
    named = identifiers(line)

    assert named.count("agent_chat.status.check.done") == 1
    assert [name for name in named if name.startswith("agent_chat.subject.")] == [
        "agent_chat.subject.recognition",
        "agent_chat.subject.languages",
        "agent_chat.subject.audio",
    ]
    assert all(known_message(name) for name in named)


@pytest.mark.parametrize("watched", [True, False])
def test_report_card_counts_as_displayed_only_when_a_client_shows_it(watched):
    offers = (AgentReportOffer("report-1", 1, "offered"),)
    chat, _ = projected(Owner(report_offers=offers), watched=watched)

    assert chat.owner.displayed == (["report-1"] if watched else [])


@pytest.mark.asyncio
async def test_last_dictated_words_stay_known_after_the_dictation_ends():
    chat, store = projected(Owner())
    chat.dictation.start("draft", owner="client", talk_was_off=False, on_limit=lambda: None)
    chat.dictation._hear("turn", "last words", True)
    chat.dictation.stop()

    assert store.section("chat")["dictation"] == {"active": False, "text": "draft last words"}


def test_history_shows_hours_and_minutes():
    record = ConversationRecord(
        timestamp_label=datetime(2026, 1, 1, 21, 4, 33).strftime("%H:%M:%S"),
        source="You",
        channel="self",
        source_text="hello",
        translated_text=None,
        utterance_id="turn",
    )
    store = StateStore()
    ConversationProjection(store, SimpleNamespace(conversation_records=(record,))).refresh()

    assert store.items("conversation")["self:turn"]["time"] == "21:04"
