from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Final

PRESET_VERSION: Final = 2
PRESET_SLOTS: Final = (1, 2, 3)
_NUMERIC_SELECTORS = {str(slot): slot for slot in PRESET_SLOTS}
_RESERVED_NUMBERS = frozenset({"one", "two", "three", "first", "second", "third"})
_RESERVED_HEADS = frozenset(
    {
        "preset",
        "presets",
        "slot",
        "talk",
        "listen",
        "translation",
        "translate",
        "caption",
        "captions",
        "all",
        "status",
        "conversation",
        "peer",
        "self",
        "secondary",
        "enable",
        "disable",
        "turn",
        "set",
        "switch",
        "on",
        "off",
        "auto",
        "manual",
        "cancel",
        "undo",
    }
)


def normalize_preset_alias(alias: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", alias).casefold().split())


def validate_preset_alias(alias: str) -> str:
    display = " ".join(unicodedata.normalize("NFKC", alias).split())
    normalized = normalize_preset_alias(display)
    if (
        not 1 <= len(display) <= 32
        or not display[0].isalnum()
        or not display[-1].isalnum()
        or any(not (char.isalnum() or char in " -'") for char in display)
        or normalized.isnumeric()
        or normalized in _RESERVED_NUMBERS
        or re.split(r"[ '\-]", normalized, maxsplit=1)[0] in _RESERVED_HEADS
    ):
        raise ValueError("invalid or reserved preset alias")
    return display


@dataclass(frozen=True, slots=True)
class PresetSlot:
    slot: int
    alias: str = ""
    revision: int = 0
    configuration: dict[str, object] | None = field(default=None, repr=False)
    invalid_configuration: bool = False
    http_extension_fingerprint: str | None = None


@dataclass(frozen=True, slots=True)
class PresetSettings:
    version: int = PRESET_VERSION
    slots: tuple[PresetSlot, ...] = field(
        default_factory=lambda: tuple(PresetSlot(number) for number in PRESET_SLOTS)
    )
    active_slot: int | None = None
    seeded: bool = False

    def __post_init__(self) -> None:
        if self.active_slot is not None and self.active_slot not in PRESET_SLOTS:
            object.__setattr__(self, "active_slot", None)
        if not isinstance(self.seeded, bool):
            raise ValueError("preset seeded must be a boolean")

    def slot(self, number: int) -> PresetSlot:
        return next(entry for entry in self.slots if entry.slot == number)

    def resolve(self, selector: int | str) -> PresetSlot | None:
        if isinstance(selector, int):
            return next((entry for entry in self.slots if entry.slot == selector), None)
        alias = normalize_preset_alias(selector)
        if alias in _NUMERIC_SELECTORS:
            return self.resolve(_NUMERIC_SELECTORS[alias])
        return next(
            (
                entry
                for entry in self.slots
                if alias and normalize_preset_alias(entry.alias) == alias
            ),
            None,
        )

    def update(self, slot: PresetSlot, *, activate: bool = False) -> PresetSettings:
        revision = max(entry.revision for entry in self.slots) + 1
        return replace(
            self,
            slots=tuple(
                replace(slot, revision=revision) if entry.slot == slot.slot else entry
                for entry in self.slots
            ),
            active_slot=slot.slot if activate else self.active_slot,
        )

    def activate(self, slot: int | None) -> PresetSettings:
        return self if self.active_slot == slot else replace(self, active_slot=slot)
