from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import UUID

from puripuly_heart.app.ports.client_messages import message
from puripuly_heart.app.services.client_state.store import StateStore
from puripuly_heart.core.conversation_history import ConversationHistory, ConversationRecord
from puripuly_heart.core.readings import ReadingAnnotation
from puripuly_heart.domain.events import SelfTurnPresentation, bound_direct_caption_text

_ORIGINS = {
    "You": "source.you",
    "Mic": "source.mic",
    "Clipboard": "source.clipboard",
}


def _reading(annotation: ReadingAnnotation | None, eligible: bool) -> dict[str, object]:
    readable = annotation is not None and (
        eligible or any(span.reading for span in annotation.spans)
    )
    return {
        "readings": (
            [
                {"text": span.text, "reading": span.reading, "language": span.language}
                for span in annotation.spans
            ]
            if readable
            else None
        ),
        "readings_pending": eligible and annotation is None,
    }


def _entry(group: Sequence[ConversationRecord]) -> dict[str, object]:
    first = group[0]
    origin = _ORIGINS.get(first.source) if first.channel == "self" else None
    sources: dict[str, dict[str, object]] = {}
    translations: dict[tuple[str, str | None], dict[str, object]] = {}
    failed = False
    for record in group:
        if record.source_text and sources.get(record.source_text, {}).get("readings") is None:
            sources[record.source_text] = {
                "text": record.source_text,
                "language": record.source_language,
                **_reading(record.source_readings, record.source_reading_eligible),
            }
        if record.translated_text:
            translations.setdefault(
                (record.translated_text, record.target_language),
                {
                    "text": record.translated_text,
                    "language": record.target_language,
                    **_reading(record.translation_readings, record.translation_reading_eligible),
                },
            )
        elif record.disposition == "failed" or record.turn_status == "failed":
            failed = True
    return {
        "id": f"{first.channel}:{first.parent_utterance_id or first.utterance_id}",
        "time": first.timestamp_label,
        "channel": first.channel,
        "origin": message(origin).to_json() if origin is not None else None,
        "active": first.turn_status == "active",
        "source": list(sources.values()),
        "translations": list(translations.values()),
        "failed": failed and not translations,
    }


class ConversationProjection:
    """The conversation as entries, one per thing someone said, reprojecting only what changed."""

    def __init__(self, store: StateStore, history: ConversationHistory) -> None:
        self._store = store
        self._history = history
        self._held: dict[str, tuple[tuple[ConversationRecord, ...], dict[str, object]]] = {}

    def refresh(self) -> None:
        groups: dict[str, list[ConversationRecord]] = {}
        for record in self._history.conversation_records:
            if record.channel in ("self", "peer") and (
                record.source_text or record.translated_text
            ):
                key = f"{record.channel}:{record.parent_utterance_id or record.utterance_id}"
                groups.setdefault(key, []).append(record)
        held = {}
        for key, group in groups.items():
            records = tuple(group)
            known = self._held.get(key)
            held[key] = (
                known
                if known is not None
                and len(known[0]) == len(records)
                and all(old is new for old, new in zip(known[0], records, strict=True))
                else (records, _entry(records))
            )
        self._held = held
        self._store.replace_items("conversation", {key: entry for key, (_, entry) in held.items()})


@dataclass(slots=True)
class LiveSpeech:
    """What each side is saying right now, shown the moment recognition or translation moves."""

    store: StateStore
    _turns: dict[str, dict[str, object] | None] = field(
        default_factory=lambda: {"self": None, "peer": None}
    )
    _order: dict[str, SelfTurnPresentation] = field(default_factory=dict)
    _latest: str | None = None
    _link: dict[str, dict[str, object]] = field(default_factory=dict)
    _command: dict[str, object] | None = None
    channel: str = "self"

    def __post_init__(self) -> None:
        self._publish()

    def _publish(self) -> None:
        self.store.set(
            "live",
            {
                **{channel: turn for channel, turn in self._turns.items()},
                "latest": self._latest,
                "direct_link": list(self._link.values()),
                "voice_command": self._command,
            },
        )

    def _show(self, channel: str, turn: dict[str, object]) -> None:
        self._turns[channel] = turn
        self._latest = channel
        self._publish()

    def show_turn(self, snapshot: SelfTurnPresentation) -> None:
        channel = "peer" if snapshot.direct_voice_channel == "peer" else "self"
        previous = self._order.get(channel)
        if previous is not None:
            order = (snapshot.turn_generation, snapshot.turn_order)
            if order < (previous.turn_generation, previous.turn_order) or (
                snapshot.utterance_id == previous.utterance_id
                and snapshot.revision <= previous.revision
            ):
                return
        self._order[channel] = snapshot
        progressive = snapshot.direct_voice_channel is not None
        bound = bound_direct_caption_text if progressive else str
        current = snapshot.status not in ("cancelled", "expired")
        self._show(
            channel,
            {
                "id": str(snapshot.utterance_id),
                "source": {
                    "text": bound(snapshot.source_text),
                    "language": snapshot.source_language or None,
                },
                "translations": [
                    {
                        "text": bound(target.translation.text),
                        "language": target.target_language,
                    }
                    for target in snapshot.targets
                    if current
                    and target.status == "ready"
                    and target.source_revision == snapshot.source_revision
                    and target.translation is not None
                ],
                "status": snapshot.status,
            },
        )

    def show_transcript(self, text: str, language: str | None, utterance_id: UUID | None) -> None:
        identifier = str(utterance_id) if utterance_id is not None else None
        channel = self.channel
        held = self._turns[channel]
        same = held is not None and identifier is not None and held["id"] == identifier
        self._show(
            channel,
            {
                "id": identifier,
                "source": {"text": text, "language": language},
                "translations": held["translations"] if same else [],
                "status": "active",
            },
        )

    def show_translation(self, text: str, language: str | None, utterance_id: UUID | None) -> None:
        identifier = str(utterance_id) if utterance_id is not None else None
        channel = self.channel
        held = self._turns[channel]
        if held is None or (identifier is not None and held["id"] != identifier):
            held = {"id": identifier, "source": None}
        self._show(
            channel,
            {
                **held,
                "translations": [{"text": text, "language": language}],
                "status": "complete",
            },
        )

    def show_link_speech(self, number: int, text: str) -> None:
        self._link.pop(str(number), None)
        self._link[str(number)] = {"number": number, "text": text}
        self._publish()

    def retain_link_people(self, numbers: frozenset[int]) -> None:
        if any(entry["number"] not in numbers for entry in self._link.values()):
            self._link = {
                key: entry for key, entry in self._link.items() if entry["number"] in numbers
            }
            self._publish()

    def show_voice_command(self, command: dict[str, object] | None) -> None:
        self._command = command
        self._publish()


__all__ = ["ConversationProjection", "LiveSpeech"]
