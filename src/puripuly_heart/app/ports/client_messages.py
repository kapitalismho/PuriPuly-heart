from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

NeedKind = Literal["credential", "account", "model", "server", "setting", "consent", "extension"]


@dataclass(frozen=True, slots=True)
class Message:
    id: str
    values: Mapping[str, str | int | float | bool | Message] = field(default_factory=dict)

    @classmethod
    def from_json(cls, value: Mapping[str, object]) -> Message:
        return cls(
            value["id"],
            {
                name: cls.from_json(item) if isinstance(item, Mapping) else item
                for name, item in value["values"].items()
            },
        )

    def to_json(self) -> dict[str, object]:
        return {
            "id": self.id,
            "values": {
                name: value.to_json() if isinstance(value, Message) else value
                for name, value in self.values.items()
            },
        }


def message(identifier: str, **values: str | int | float | bool | Message) -> Message:
    return Message(identifier, values)


@dataclass(frozen=True, slots=True)
class Need:
    kind: NeedKind
    id: str

    def to_json(self) -> dict[str, str]:
        return {"kind": self.kind, "id": self.id}


@dataclass(frozen=True, slots=True)
class UnavailableReason:
    """Why a choice cannot be used now, with the English sentence the CLI reports."""

    message: Message
    text: str
    needs: Need | None = None

    def __str__(self) -> str:
        return self.text

    def to_json(self) -> dict[str, object]:
        return {
            "message": self.message.to_json(),
            "needs": self.needs.to_json() if self.needs is not None else None,
        }


def reason_fields(reasons: Iterable[UnavailableReason | str]) -> dict[str, object]:
    entries = tuple(reasons)
    problems = [entry.to_json() for entry in entries if isinstance(entry, UnavailableReason)]
    return {
        "reasons": [str(entry) for entry in entries],
        **({"problems": problems} if problems else {}),
    }


__all__ = ["Message", "Need", "UnavailableReason", "message", "reason_fields"]
