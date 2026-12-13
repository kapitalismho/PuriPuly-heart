from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from puripuly_heart.app.control_presentation import (
    command_field_kind,
    setting_label,
    setting_value_text,
)
from puripuly_heart.app.ports.agent_chat import (
    AgentChatSnapshot,
    AgentPresentation,
    AgentReportOffer,
    AgentSecureEntryRequest,
    AgentSetupAction,
    AgentToolResult,
)
from puripuly_heart.app.services.agent_chat.presentation import completed_sentences
from puripuly_heart.ui.i18n import t

if TYPE_CHECKING:
    from puripuly_heart.core.readings import ReadingAnnotation

APP_NOTICE_PREFIX = "[app notice]"
MANUAL_RESET = "새 대화로 시작했어요"
RESET_SEPARATORS = frozenset({MANUAL_RESET, "30분이 지나 새 대화로 시작했어요"})
MAX_CHANGE_BLOCKS = 2
LONG_TEXT_LIMIT = 24

_CONTEXT_SUBJECT_KEYS = {
    "overview": "agent_chat.subject.overview",
    "recognition": "agent_chat.subject.recognition",
    "translation": "agent_chat.subject.translation",
    "languages": "agent_chat.subject.languages",
    "general": "agent_chat.subject.general",
    "output": "agent_chat.subject.output",
    "audio": "agent_chat.subject.audio",
    "accounts": "agent_chat.subject.accounts",
    "diagnostics": "agent_chat.subject.diagnostics",
}
_TOOL_STATUS_KEYS = {
    ("probe_app", "microphone"): "agent_chat.status.microphone",
    ("probe_app", "recognition.self"): "agent_chat.status.recognition_probe",
    ("probe_app", "recognition.peer"): "agent_chat.status.recognition_probe",
    ("probe_app", "translation.self"): "agent_chat.status.translation_probe",
    ("probe_app", "translation.peer"): "agent_chat.status.translation_probe",
    ("manage_proposal", "settings"): "agent_chat.status.change_settings",
    ("manage_proposal", "secrets.delete"): "agent_chat.status.change_settings",
    ("manage_proposal", "auth.logout"): "agent_chat.status.change_settings",
    ("manage_proposal", "overlay.position.reset"): "agent_chat.status.change_settings",
    ("open_app", "settings"): "agent_chat.status.open_settings",
    ("open_app", "provider_setup"): "agent_chat.status.provider_setup",
    ("retry_app", "osc_discovery"): "agent_chat.status.osc",
    ("retry_app", "audio"): "agent_chat.status.peer_retry",
    ("retry_app", "gpu_activation"): "agent_chat.status.gpu_retry",
    ("set_app", "capture.self"): "agent_chat.status.capture",
    ("set_app", "capture.peer"): "agent_chat.status.capture",
    ("set_app", "translation"): "agent_chat.status.translation_toggle",
    ("set_app", "overlay"): "agent_chat.status.overlay_toggle",
}
_COMMAND_DONE_KEYS = {
    "secret": "agent_chat.status.secret_deleted",
    "account": "agent_chat.status.signed_out",
    "position": "agent_chat.status.position_reset",
}
_QUIET_TOOLS = frozenset({("manage_proposal", "withdraw"), ("manage_proposal", "report")})
_NOT_DONE_STATUSES = frozenset(
    {
        "rejected",
        "failed",
        "cancelled",
        "unavailable",
        "not_executed",
        "needs_confirmation",
        "declined",
        "withdrawn",
        "pending",
        "action_required",
    }
)


@dataclass(frozen=True, slots=True)
class StatusLine:
    text: str
    busy: bool


@dataclass(frozen=True, slots=True)
class ChangeBlock:
    label: str
    before: str
    after: str
    long_text: bool = False


LeftKind = Literal["home", "history", "change", "key_create", "key_entry", "report", "account"]


@dataclass(frozen=True, slots=True)
class LeftView:
    kind: LeftKind
    key: str = "home"
    setup_action: AgentSetupAction | None = None
    secure_request: AgentSecureEntryRequest | None = None
    report: AgentReportOffer | None = None
    confirmation: dict | None = None


ChatKind = Literal["greeting", "user", "assistant", "system", "reset", "status"]


@dataclass(frozen=True, slots=True)
class ChatItem:
    kind: ChatKind
    key: str
    lines: tuple[str, ...] = ()
    archived: bool = False
    busy: bool = False


def tool_label(result: AgentToolResult | tuple[str, str | None], *, done: bool) -> str | None:
    tool, topic = (result.tool, result.topic) if isinstance(result, AgentToolResult) else result
    if (tool, topic) in _QUIET_TOOLS:
        return None
    suffix = "done" if done else "active"
    if tool == "read_app" or (tool, topic) == ("open_app", "accounts"):
        context_topic = topic
        subject = t(
            _CONTEXT_SUBJECT_KEYS.get(
                context_topic or "overview", _CONTEXT_SUBJECT_KEYS["overview"]
            )
        )
        return t(f"agent_chat.status.check.{suffix}", subject=subject)
    key = _TOOL_STATUS_KEYS.get((tool, topic))
    return t(f"{key}.{suffix}") if key is not None else None


def active_status(snapshot: AgentChatSnapshot) -> StatusLine | None:
    if not snapshot.busy:
        return None
    active = getattr(snapshot, "active_tool", None)
    if active is not None:
        label = tool_label(active, done=False)
        if label:
            return StatusLine(label, True)
    if snapshot.phase == "responding":
        done = done_status(snapshot.tool_results)
        return StatusLine(done, False) if done else None
    return StatusLine(t("agent_chat.status.thinking"), True)


def done_status(results: Sequence[AgentToolResult]) -> str | None:
    subjects: list[str] = []
    others: list[str] = []
    for result in results:
        if result.status in _NOT_DONE_STATUSES or (result.tool, result.topic) in _QUIET_TOOLS:
            continue
        if result.tool == "read_app" or (result.tool, result.topic) == ("open_app", "accounts"):
            topic = result.topic
            subject = t(
                _CONTEXT_SUBJECT_KEYS.get(topic or "overview", _CONTEXT_SUBJECT_KEYS["overview"])
            )
            if subject not in subjects:
                subjects.append(subject)
            continue
        if result.tool == "manage_proposal":
            changes = result.result.get("changes")
            label = applied_label(changes) if isinstance(changes, dict) else None
        else:
            label = tool_label(result, done=True)
        if label and label not in others:
            others.append(label)
    parts = []
    if subjects:
        parts.append(t("agent_chat.status.check.done", subject=" · ".join(subjects)))
    parts.extend(others)
    return " · ".join(parts) if parts else None


def applied_label(changes: dict) -> str | None:
    labels = [block.label for block in change_blocks({"changes": changes, "previous": {}})]
    if not labels:
        return None
    kind = command_field_kind(next(iter(changes))) if len(changes) == 1 else None
    if kind is not None:
        return t(_COMMAND_DONE_KEYS[kind], label=labels[0])
    if len(labels) == 1:
        return t("agent_chat.status.changed_one", label=labels[0])
    return t("agent_chat.status.changed_many", label=labels[0], count=len(labels) - 1)


def _value_text(
    field: str, value: object, labels: dict[str, str] | None = None
) -> tuple[str, bool]:
    text = setting_value_text(field, value, t, choice_labels=labels)
    return text, len(text) > LONG_TEXT_LIMIT


def _translation_value(change: dict) -> str:
    model = change.get("translation.model")
    connection = change.get("translation.connection")
    parts = []
    if isinstance(model, str):
        parts.append(setting_value_text("translation.model", model, t))
    if isinstance(connection, str):
        parts.append(setting_value_text("translation.connection", connection, t))
    return " · ".join(parts) or t("agent_chat.value.none")


def _audio_value(change: dict) -> str:
    device = change.get("audio.input_device")
    host = change.get("audio.input_host_api")
    if isinstance(device, str) and device:
        return device
    if isinstance(host, str) and host:
        return setting_value_text("audio.input_host_api", host, t)
    return t("agent_chat.value.default_device")


def change_blocks(card: dict) -> list[ChangeBlock]:
    changes = card.get("changes") or {}
    previous = card.get("previous") or {}
    presentation = card.get("presentation") or {}

    def labels_for(field: str) -> dict[str, str]:
        metadata = presentation.get(field, {})
        choices = metadata.get("choices") or []
        if not isinstance(choices, list):
            return {}
        return {
            str(item["value"]): item["label"]
            for item in choices
            if isinstance(item, dict) and "value" in item and isinstance(item.get("label"), str)
        }

    blocks: list[ChangeBlock] = []
    if not isinstance(changes, dict):
        return blocks
    if "translation.model" in changes or "translation.connection" in changes:
        blocks.append(
            ChangeBlock(
                setting_label("translation", t),
                _translation_value(previous) if previous else "",
                _translation_value(changes),
            )
        )
    if "audio.input_host_api" in changes or "audio.input_device" in changes:
        blocks.append(
            ChangeBlock(
                setting_label("audio", t),
                _audio_value(previous) if previous else "",
                _audio_value(changes),
            )
        )
    for field, value in changes.items():
        if field in {
            "translation.model",
            "translation.connection",
            "audio.input_host_api",
            "audio.input_device",
        }:
            continue
        if field == "languages" and isinstance(value, dict):
            before_languages = (
                previous.get("languages") if isinstance(previous.get("languages"), dict) else {}
            )
            for name, language in value.items():
                path = f"languages.{name}"
                label = setting_label(path, t)
                after, _ = _value_text(path, language, labels_for(path))
                before = (
                    _value_text(path, before_languages[name], labels_for(path))[0]
                    if name in before_languages
                    else ""
                )
                blocks.append(ChangeBlock(label, before, after))
            continue
        label = setting_label(field, t)
        after, long_text = _value_text(field, value, labels_for(field))
        before = (
            _value_text(field, previous[field], labels_for(field))[0] if field in previous else ""
        )
        if long_text and field in previous and previous[field] in (None, ""):
            before = t("agent_chat.value.default")
        blocks.append(ChangeBlock(label, before, after, long_text))
    return blocks


def _current_setup(snapshot: AgentChatSnapshot) -> AgentSetupAction | None:
    for action in reversed(snapshot.setup_actions):
        if action.available and action.message_index is not None and action.kind == "key_console":
            return action
    return None


def _current_account(snapshot: AgentChatSnapshot) -> AgentSetupAction | None:
    for action in reversed(snapshot.setup_actions):
        if (
            action.available
            and action.message_index is not None
            and action.kind in {"account_setup", "public_usage"}
        ):
            return action
    return None


def _current_secure(snapshot: AgentChatSnapshot) -> AgentSecureEntryRequest | None:
    for request in reversed(snapshot.secure_entry_requests):
        if request.available and request.message_index is not None:
            return request
    return None


def _current_report(snapshot: AgentChatSnapshot) -> AgentReportOffer | None:
    for offer in reversed(snapshot.report_offers):
        if offer.message_index is not None and offer.status in {
            "offered",
            "sending",
            "sent",
            "failed",
        }:
            return offer
    return None


def _response_settled(snapshot: AgentChatSnapshot) -> bool:
    presentation = snapshot.presentation
    return presentation is None or presentation.completed


def select_left(
    snapshot: AgentChatSnapshot,
    *,
    history_open: bool = False,
    key_entry_step: set[str] | frozenset[str] = frozenset(),
    dismissed: set[str] | frozenset[str] = frozenset(),
) -> LeftView:
    settled = _response_settled(snapshot)
    secure = _current_secure(snapshot)
    if settled and secure is not None and f"secure:{secure.id}" not in dismissed:
        setup = next(
            (
                action
                for action in reversed(snapshot.setup_actions)
                if action.secure_request_id == secure.id and action.kind == "key_console"
            ),
            None,
        )
        if setup is not None and setup.available and secure.id not in key_entry_step:
            return LeftView(
                "key_create", f"key_create:{setup.id}", setup_action=setup, secure_request=secure
            )
        return LeftView(
            "key_entry", f"key_entry:{secure.id}", setup_action=setup, secure_request=secure
        )
    card = snapshot.confirmation
    if card is not None:
        return LeftView("change", f"change:{card['id']}", confirmation=card)
    report = _current_report(snapshot)
    if settled and report is not None and f"report:{report.id}" not in dismissed:
        return LeftView("report", f"report:{report.id}:{report.status}", report=report)
    account = _current_account(snapshot)
    if settled and account is not None and f"account:{account.id}" not in dismissed:
        return LeftView("account", f"account:{account.id}", setup_action=account)
    if settled and _current_setup(snapshot) is not None:
        setup = _current_setup(snapshot)
        if setup is not None and f"setup:{setup.id}" not in dismissed:
            return LeftView("key_create", f"key_create:{setup.id}", setup_action=setup)
    if history_open:
        return LeftView("history", "history")
    return LeftView("home", "home")


def assistant_lines(text: str) -> tuple[str, ...]:
    return completed_sentences(text, final=True) or (text,)


def live_reply_key(presentation: AgentPresentation) -> str:
    return f"assistant:live:{presentation.generation}:{presentation.response_index}"


def response_handoff(
    previous: AgentChatSnapshot, current: AgentChatSnapshot
) -> tuple[str, str] | None:
    live = previous.presentation
    if live is None or live.completed:
        return None
    live_key = live_reply_key(live)
    presentation = current.presentation
    if presentation is not None and (
        not presentation.completed or live_reply_key(presentation) != live_key
    ):
        return None
    start = len(previous.messages)
    committed = None
    for i, message in enumerate(current.messages[start:], start):
        if message.role == "user" or (
            message.role == "notice" and message.text in RESET_SEPARATORS
        ):
            return None
        if message.role == "assistant":
            if committed is not None:
                return None
            committed = i
    return (live_key, f"assistant:{committed}") if committed is not None else None


def chat_items(
    snapshot: AgentChatSnapshot,
    *,
    turn_lines: dict[int, str],
    sentence_splitter: Callable[[str], tuple[str, ...]] | None = None,
) -> list[ChatItem]:
    split = sentence_splitter or assistant_lines
    items: list[ChatItem] = [ChatItem("greeting", "greeting:0", _greeting())]
    for index, message in enumerate(snapshot.messages):
        if message.role == "notice":
            text = message.text
            if text in RESET_SEPARATORS:
                items = [
                    replace(item, archived=True) if item.kind == "greeting" else item
                    for item in items
                ]
                items.append(ChatItem("reset", f"reset:{index}", (t("agent_chat.reset_line"),)))
                if text != MANUAL_RESET:
                    items.append(ChatItem("greeting", f"greeting:{index}", _greeting()))
                continue
            if text.startswith(APP_NOTICE_PREFIX):
                continue
            if index in turn_lines:
                items.append(
                    ChatItem("status", f"status:{index}", (turn_lines[index],), message.archived)
                )
            items.append(ChatItem("system", f"system:{index}", (text,), message.archived))
            continue
        if message.role == "user":
            items.append(ChatItem("user", f"user:{index}", (message.text,), message.archived))
            continue
        if index in turn_lines:
            items.append(
                ChatItem("status", f"status:{index}", (turn_lines[index],), message.archived)
            )
        items.append(
            ChatItem("assistant", f"assistant:{index}", split(message.text), message.archived)
        )
    if not snapshot.enabled:
        items.append(ChatItem("system", "system:unavailable", (t("agent_chat.unavailable"),)))
    status = active_status(snapshot)
    if status is not None:
        items.append(ChatItem("status", "status:live", (status.text,), busy=status.busy))
    presentation = snapshot.presentation
    if presentation is not None and not presentation.completed and presentation.sentences:
        items.append(
            ChatItem(
                "assistant",
                live_reply_key(presentation),
                presentation.sentences,
            )
        )
    return items


def _greeting() -> tuple[str, ...]:
    return (
        t("agent_chat.greeting.first"),
        t("agent_chat.greeting.second"),
        t("agent_chat.greeting.third"),
    )


def last_reply_index(snapshot: AgentChatSnapshot) -> int | None:
    for index in range(len(snapshot.messages) - 1, -1, -1):
        message = snapshot.messages[index]
        if message.role == "user":
            return None
        if message.role == "assistant" or not message.text.startswith(APP_NOTICE_PREFIX):
            return index
    return None


TranslationTarget = tuple[int | str | None, int]


@dataclass(frozen=True, slots=True)
class HistoryTarget:
    key: TranslationTarget
    language: str | None
    readings: ReadingAnnotation | None = None
    reading_eligible: bool = False


@dataclass(frozen=True, slots=True)
class HistoryRow:
    mine: bool
    source: str | None
    translations: tuple[str, ...]
    failed: bool
    time_label: str
    source_language: str | None = None
    translation_languages: tuple[str | None, ...] = ()
    key: str = ""
    translation_targets: tuple[tuple[HistoryTarget, ...], ...] = ()
    source_readings: tuple[tuple[int, ReadingAnnotation], ...] = ()
    source_reading_eligible: bool = False


def _minute_label(label: str) -> str:
    parts = label.split(":")
    return ":".join(parts[:2]) if len(parts) == 3 else label


def history_rows(records: Sequence[object]) -> list[HistoryRow]:
    groups: dict[tuple[object, object], list[object]] = {}
    for position, record in enumerate(records):
        channel = getattr(record, "channel", "self")
        utterance = getattr(record, "parent_utterance_id", None) or getattr(
            record, "utterance_id", "legacy"
        )
        key = ("row", position) if utterance == "legacy" else (channel, utterance)
        group = groups.get(key)
        if group is None:
            groups[key] = [record]
        else:
            group.append(record)
    return [_history_row(key, group) for key, group in groups.items()]


def _history_row(key: tuple[object, object], group: list[object]) -> HistoryRow:
    first = group[0]
    mine = getattr(first, "channel", "self") == "self"
    time_label = _minute_label(getattr(first, "timestamp_label", "") or "")
    row_key = ":".join(str(part) for part in key)
    if len(group) == 1:
        source = getattr(first, "source_text", None)
        translation = getattr(first, "translated_text", None)
        language = getattr(first, "target_language", None)
        source_readings = getattr(first, "source_readings", None)
        targets = ((_history_target(first, 0),),) if translation else ()
        return HistoryRow(
            mine,
            source or None,
            (translation,) if translation else (),
            not translation and _history_record_failed(first),
            time_label,
            getattr(first, "source_language", None) if source else None,
            (language,) if translation else (),
            row_key,
            targets,
            ((0, source_readings),) if source_readings is not None else (),
            getattr(first, "source_reading_eligible", False),
        )

    sources: dict[str, ReadingAnnotation | None] = {}
    source_language = None
    source_eligible = False
    translations: dict[tuple[str, str | None, ReadingAnnotation | None], list[HistoryTarget]] = {}
    target_counts: dict[int | str | None, int] = {}
    failed = False
    for record in group:
        source = getattr(record, "source_text", None)
        translation = getattr(record, "translated_text", None)
        source_eligible |= getattr(record, "source_reading_eligible", False)
        if source and sources.get(source) is None:
            sources[source] = getattr(record, "source_readings", None)
            source_language = source_language or getattr(record, "source_language", None)
        if translation:
            slot = _translation_slot(record)
            position = target_counts.get(slot, 0)
            target = _history_target(record, position)
            reading_language = (
                getattr(record, "reading_target_language", None) or target.language
                if target.reading_eligible or target.readings
                else None
            )
            group_key = (translation, reading_language, target.readings)
            targets = translations.get(group_key)
            if targets is None:
                targets = translations[group_key] = []
            targets.append(target)
            target_counts[slot] = position + 1
        if not translation and _history_record_failed(record):
            failed = True
    offset = 0
    source_readings = []
    for source, reading in sources.items():
        if reading is not None:
            source_readings.append((offset, reading))
        offset += len(source) + 1
    return HistoryRow(
        mine,
        " ".join(sources) or None,
        tuple(text for text, _, _ in translations),
        failed and not translations,
        time_label,
        source_language,
        tuple(targets[0].language for targets in translations.values()),
        row_key,
        tuple(tuple(targets) for targets in translations.values()),
        tuple(source_readings),
        source_eligible,
    )


def _history_target(record: object, position: int) -> HistoryTarget:
    annotation = getattr(record, "translation_readings", None)
    eligible = getattr(record, "translation_reading_eligible", False)
    if (
        annotation is not None
        and not eligible
        and not any(span.reading for span in annotation.spans)
    ):
        annotation = None
    return HistoryTarget(
        (_translation_slot(record), position),
        getattr(record, "target_language", None),
        annotation,
        eligible,
    )


def _translation_slot(record: object) -> int | str | None:
    index = getattr(record, "target_index", None)
    return index if index is not None else getattr(record, "target_language", None)


def _history_record_failed(record: object) -> bool:
    return (
        getattr(record, "disposition", None) == "failed"
        or getattr(record, "turn_status", None) == "failed"
    )
