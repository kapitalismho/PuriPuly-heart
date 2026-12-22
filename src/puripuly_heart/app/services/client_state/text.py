from __future__ import annotations

from collections.abc import Iterable

from puripuly_heart.app.message_catalog import known_message
from puripuly_heart.app.ports.client_messages import Message

_UNSET = object()


def as_message(identifier: str, *, default: object = _UNSET, **values: object) -> object:
    """Stand in for a localizer: name the text and its values instead of rendering it."""
    if known_message(identifier):
        return Message(
            identifier,
            {
                name: (
                    value if isinstance(value, Message | str | int | float | bool) else str(value)
                )
                for name, value in values.items()
                if value is not None
            },
        )
    return identifier if default is _UNSET else default


def part(value: object) -> object:
    return value.to_json() if isinstance(value, Message) else value


def parts(values: Iterable[object]) -> list[object]:
    return [part(value) for value in values if value is not None and value != ""]


def optional(value: Message | None) -> dict[str, object] | None:
    return value.to_json() if value is not None else None


__all__ = ["as_message", "optional", "part", "parts"]
