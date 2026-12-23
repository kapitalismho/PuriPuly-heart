from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from puripuly_heart.app.control_presentation import (
    SETTINGS_PRESENTATION,
    command_field_kind,
    setting_label,
    setting_value_text,
)
from puripuly_heart.app.ports.agent_chat import AgentToolResult

LONG_TEXT_LIMIT = 24
_JOIN = " · ".join
_NAMED_CHOICES = frozenset({"gpu", "extension", "device"})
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
class ChangeBlock:
    label: object
    before: object
    after: object
    long_text: bool = False


Localize = Callable[..., object]
Join = Callable[[Iterable[object]], object]


def _subject(topic: str | None, localize: Localize) -> object:
    return localize(
        _CONTEXT_SUBJECT_KEYS.get(topic or "overview", _CONTEXT_SUBJECT_KEYS["overview"])
    )


def _checks(tool: str, topic: str | None) -> bool:
    return tool == "read_app" or (tool, topic) == ("open_app", "accounts")


def tool_label(tool: str, topic: str | None, *, done: bool, localize: Localize) -> object | None:
    if (tool, topic) in _QUIET_TOOLS:
        return None
    suffix = "done" if done else "active"
    if _checks(tool, topic):
        return localize(f"agent_chat.status.check.{suffix}", subject=_subject(topic, localize))
    key = _TOOL_STATUS_KEYS.get((tool, topic))
    return localize(f"{key}.{suffix}") if key is not None else None


def done_labels(
    results: Sequence[AgentToolResult], localize: Localize
) -> tuple[list[object], list[object]]:
    subjects: list[object] = []
    others: list[object] = []
    for result in results:
        if result.status in _NOT_DONE_STATUSES or (result.tool, result.topic) in _QUIET_TOOLS:
            continue
        if _checks(result.tool, result.topic):
            subject = _subject(result.topic, localize)
            if subject not in subjects:
                subjects.append(subject)
            continue
        if result.tool == "manage_proposal":
            changes = result.result.get("changes")
            label = applied_label(changes, localize) if isinstance(changes, dict) else None
        else:
            label = tool_label(result.tool, result.topic, done=True, localize=localize)
        if label and label not in others:
            others.append(label)
    return subjects, others


def applied_label(changes: dict, localize: Localize) -> object | None:
    labels = [block.label for block in change_blocks({"changes": changes}, localize)]
    if not labels:
        return None
    kind = command_field_kind(next(iter(changes))) if len(changes) == 1 else None
    if kind is not None:
        return localize(_COMMAND_DONE_KEYS[kind], label=labels[0])
    if len(labels) == 1:
        return localize("agent_chat.status.changed_one", label=labels[0])
    return localize("agent_chat.status.changed_many", label=labels[0], count=len(labels) - 1)


class _Values:
    def __init__(
        self, presentation: dict, localize: Localize, join: Join, names_only: bool
    ) -> None:
        self._presentation = presentation
        self._localize = localize
        self._join = join
        self._names_only = names_only

    def _labels(self, field: str) -> dict[str, str]:
        choices = self._presentation.get(field, {}).get("choices") or []
        if not isinstance(choices, list):
            return {}
        if self._names_only:
            descriptor = SETTINGS_PRESENTATION.get(field)
            if descriptor is None or descriptor.value_kind not in _NAMED_CHOICES:
                return {}
        return {
            str(item["value"]): item["label"]
            for item in choices
            if isinstance(item, dict)
            and "value" in item
            and isinstance(item.get("label"), str)
            and not (self._names_only and item["value"] in ("", "auto"))
        }

    def text(self, field: str, value: object) -> object:
        return setting_value_text(
            field, value, self._localize, choice_labels=self._labels(field), join=self._join
        )

    def translation(self, change: dict) -> object:
        parts = [
            setting_value_text(field, change[field], self._localize)
            for field in ("translation.model", "translation.connection")
            if isinstance(change.get(field), str)
        ]
        return self._join(parts) if parts else self._localize("agent_chat.value.none")

    def audio(self, change: dict) -> object:
        device = change.get("audio.input_device")
        host = change.get("audio.input_host_api")
        if isinstance(device, str) and device:
            return device
        if isinstance(host, str) and host:
            return setting_value_text("audio.input_host_api", host, self._localize)
        return self._localize("agent_chat.value.default_device")


def change_blocks(
    card: dict, localize: Localize, *, join: Join = _JOIN, names_only: bool = False
) -> list[ChangeBlock]:
    changes = card.get("changes") or {}
    previous = card.get("previous") or {}
    values = _Values(card.get("presentation") or {}, localize, join, names_only)
    blocks: list[ChangeBlock] = []
    if not isinstance(changes, dict):
        return blocks
    if "translation.model" in changes or "translation.connection" in changes:
        blocks.append(
            ChangeBlock(
                setting_label("translation", localize),
                values.translation(previous) if previous else "",
                values.translation(changes),
            )
        )
    if "audio.input_host_api" in changes or "audio.input_device" in changes:
        blocks.append(
            ChangeBlock(
                setting_label("audio", localize),
                values.audio(previous) if previous else "",
                values.audio(changes),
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
                blocks.append(
                    ChangeBlock(
                        setting_label(path, localize),
                        (
                            values.text(path, before_languages[name])
                            if name in before_languages
                            else ""
                        ),
                        values.text(path, language),
                    )
                )
            continue
        after = values.text(field, value)
        long_text = isinstance(after, str) and len(after) > LONG_TEXT_LIMIT
        before = values.text(field, previous[field]) if field in previous else ""
        if long_text and field in previous and previous[field] in (None, ""):
            before = localize("agent_chat.value.default")
        blocks.append(ChangeBlock(setting_label(field, localize), before, after, long_text))
    return blocks


__all__ = ["ChangeBlock", "applied_label", "change_blocks", "done_labels", "tool_label"]
