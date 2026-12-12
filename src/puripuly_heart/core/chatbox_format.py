from __future__ import annotations

from typing import Final, Literal

ORIGINAL_PLACEHOLDER: Final = "{original}"
TRANSLATION_PLACEHOLDER: Final = "{translation}"
DEFAULT_CHATBOX_SOURCE_FORMAT: Final = "{original} ({translation})"
DEFAULT_CHATBOX_CUSTOM_FORMAT: Final = "me: {original}\\n{translation}"
MAX_CHATBOX_SOURCE_FORMAT_CHARS: Final = 120

ChatboxOutputMode = Literal["off", "on", "custom"]


def valid_chatbox_source_format(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= MAX_CHATBOX_SOURCE_FORMAT_CHARS
        and TRANSLATION_PLACEHOLDER in value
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


def format_chatbox_source(template: str, original: str, translation: str) -> str:
    template = normalize_chatbox_source_format(template).replace("\\n", "\n")
    parts = template.split(TRANSLATION_PLACEHOLDER)
    return translation.join(part.replace(ORIGINAL_PLACEHOLDER, original) for part in parts)


__all__ = [
    "DEFAULT_CHATBOX_CUSTOM_FORMAT",
    "DEFAULT_CHATBOX_SOURCE_FORMAT",
    "MAX_CHATBOX_SOURCE_FORMAT_CHARS",
    "ORIGINAL_PLACEHOLDER",
    "TRANSLATION_PLACEHOLDER",
    "ChatboxOutputMode",
    "chatbox_output_mode",
    "format_chatbox_source",
    "normalize_chatbox_source_format",
    "valid_chatbox_source_format",
]
