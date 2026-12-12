from __future__ import annotations

import re
from typing import Final, Literal

from puripuly_heart.domain.models import ChatboxRetention

CHATBOX_MAX_LINES: Final = 9
DEFAULT_CHATBOX_PREVIOUS_S: Final = 10
MAX_CHATBOX_PREVIOUS_S: Final = 60
TRANSLATION_PLACEHOLDER: Final = "{translation}"
DEFAULT_CHATBOX_SOURCE_FORMAT: Final = "{original} ({translation})"
DEFAULT_CHATBOX_CUSTOM_FORMAT: Final = (
    "{previous_original:10} ({previous_translation})\\n\\n{original}\\n{translation}"
)
MAX_CHATBOX_SOURCE_FORMAT_CHARS: Final = 120

ChatboxOutputMode = Literal["off", "on", "custom"]

_PREVIOUS_PLACEHOLDER: Final = re.compile(r"\{previous_(?:original|translation)(?::(\d+))?\}")
_PLACEHOLDER: Final = re.compile(
    r"\{(?P<current>original|translation)\}"
    r"|\{previous_(?P<previous>original|translation)(?::\d+)?\}"
)


def _lines(template: str) -> list[str]:
    return template.replace("\\n", "\n").split("\n")


def valid_chatbox_source_format(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= MAX_CHATBOX_SOURCE_FORMAT_CHARS
        and any(
            TRANSLATION_PLACEHOLDER in line and _PREVIOUS_PLACEHOLDER.search(line) is None
            for line in _lines(value)
        )
    )


def normalize_chatbox_source_format(
    value: object, fallback: str = DEFAULT_CHATBOX_SOURCE_FORMAT
) -> str:
    return value if valid_chatbox_source_format(value) else fallback


def chatbox_output_mode(include_source: bool, source_format: str) -> ChatboxOutputMode:
    if not include_source:
        return "off"
    if normalize_chatbox_source_format(source_format) == DEFAULT_CHATBOX_SOURCE_FORMAT:
        return "on"
    return "custom"


def _render_line(line: str, values: dict[str, str]) -> str | None:
    missing_previous = False

    def replace(match: re.Match[str]) -> str:
        nonlocal missing_previous
        previous = match.group("previous")
        if previous is None:
            return values[match.group("current")]
        value = values[f"previous_{previous}"]
        if not value:
            missing_previous = True
        return value

    rendered = _PLACEHOLDER.sub(replace, line)
    return None if missing_previous else rendered


def format_chatbox_source(
    template: str,
    original: str,
    translation: str,
    previous: tuple[str, str] | None = None,
) -> str:
    previous_original, previous_translation = previous or ("", "")
    values = {
        "original": original,
        "translation": translation,
        "previous_original": previous_original,
        "previous_translation": previous_translation,
    }
    lines = (
        _render_line(line, values) for line in _lines(normalize_chatbox_source_format(template))
    )
    return _join([line for line in lines if line is not None])


def _join(lines: list[str]) -> str:
    lines = "\n".join(lines).split("\n")
    start = next((index for index, line in enumerate(lines) if line.strip()), len(lines))
    end = next((index for index in range(len(lines), start, -1) if lines[index - 1].strip()), start)
    return "\n".join(lines[start:end])


def chatbox_retention(
    source_format: str | None,
    original: str,
    translation: str | None,
    *,
    templated: bool,
) -> ChatboxRetention | None:
    if source_format is None:
        return None
    template = normalize_chatbox_source_format(source_format)
    matches = list(_PREVIOUS_PLACEHOLDER.finditer(template))
    if not matches:
        return None
    seconds = next(
        (int(match.group(1)) for match in matches if match.group(1) is not None),
        DEFAULT_CHATBOX_PREVIOUS_S,
    )
    return ChatboxRetention(
        template=template,
        seconds=max(1, min(MAX_CHATBOX_PREVIOUS_S, seconds)),
        original=original,
        translation=translation or "",
        templated=templated,
    )


def compose_chatbox_with_previous(
    current: ChatboxRetention, body: str, previous: ChatboxRetention
) -> str:
    previous_values = (previous.original, previous.translation)
    if current.templated:
        return format_chatbox_source(
            current.template, current.original, current.translation, previous_values
        ).strip()
    values = {
        "original": current.original,
        "translation": current.translation,
        "previous_original": previous.original,
        "previous_translation": previous.translation,
    }
    above: list[str] = []
    below: list[str] = []
    body_seen = False
    for line in _lines(current.template):
        if _PREVIOUS_PLACEHOLDER.search(line) is None and line.strip():
            body_seen = True
            continue
        rendered = _render_line(line, values)
        if rendered is not None:
            (below if body_seen else above).append(rendered)
    return _join([*above, body, *below])


__all__ = [
    "CHATBOX_MAX_LINES",
    "DEFAULT_CHATBOX_CUSTOM_FORMAT",
    "DEFAULT_CHATBOX_PREVIOUS_S",
    "DEFAULT_CHATBOX_SOURCE_FORMAT",
    "MAX_CHATBOX_PREVIOUS_S",
    "MAX_CHATBOX_SOURCE_FORMAT_CHARS",
    "TRANSLATION_PLACEHOLDER",
    "ChatboxOutputMode",
    "chatbox_output_mode",
    "chatbox_retention",
    "compose_chatbox_with_previous",
    "format_chatbox_source",
    "normalize_chatbox_source_format",
    "valid_chatbox_source_format",
]
