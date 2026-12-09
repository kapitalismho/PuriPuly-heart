from __future__ import annotations

from typing import Final

ORIGINAL_PLACEHOLDER: Final = "{original}"
TRANSLATION_PLACEHOLDER: Final = "{translation}"
DEFAULT_CHATBOX_SOURCE_FORMAT: Final = "{original} ({translation})"
TWO_LINE_CHATBOX_SOURCE_FORMAT: Final = "{original}\\n{translation}"
MAX_CHATBOX_SOURCE_FORMAT_CHARS: Final = 120


def valid_chatbox_source_format(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= MAX_CHATBOX_SOURCE_FORMAT_CHARS
        and TRANSLATION_PLACEHOLDER in value
    )


def normalize_chatbox_source_format(value: object) -> str:
    return value if valid_chatbox_source_format(value) else DEFAULT_CHATBOX_SOURCE_FORMAT


def format_chatbox_source(template: str, original: str, translation: str) -> str:
    template = normalize_chatbox_source_format(template).replace("\\n", "\n")
    parts = template.split(TRANSLATION_PLACEHOLDER)
    return translation.join(part.replace(ORIGINAL_PLACEHOLDER, original) for part in parts)


__all__ = [
    "DEFAULT_CHATBOX_SOURCE_FORMAT",
    "MAX_CHATBOX_SOURCE_FORMAT_CHARS",
    "ORIGINAL_PLACEHOLDER",
    "TRANSLATION_PLACEHOLDER",
    "TWO_LINE_CHATBOX_SOURCE_FORMAT",
    "format_chatbox_source",
    "normalize_chatbox_source_format",
    "valid_chatbox_source_format",
]
