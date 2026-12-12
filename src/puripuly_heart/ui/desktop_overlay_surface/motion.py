from __future__ import annotations

from puripuly_heart.ui.desktop_overlay_surface.contract import (
    DesktopCaptionPlan,
    DesktopCaptionSlot,
    _RetainedDesktopCaptionSurface,
)
from puripuly_heart.ui.reading_text import apply_readings

type _CaptionIdentity = tuple[str, str, int]


def _identity(slot: DesktopCaptionSlot) -> _CaptionIdentity:
    return (slot.channel, slot.occupant_key, slot.appearance_seq)


class DesktopCaptionSmooth:
    def __init__(self) -> None:
        self._tokens: dict[_CaptionIdentity, int] = {}
        self._serial = 0
        self._epoch = 0

    def retire_missing(self, plan: DesktopCaptionPlan) -> None:
        if not self._tokens:
            return
        present = {_identity(slot) for slot in plan.slots}
        for key in self._tokens.keys() - present:
            del self._tokens[key]
        if not self._tokens:
            self._epoch += 1

    def reset(self, model: _RetainedDesktopCaptionSurface | None) -> None:
        self._tokens.clear()
        self._epoch += 1
        if model is not None:
            model.slot_column.turns = []
            model.slot_column.reset_epoch = self._epoch
            _clear_slots(model, 0)

    def apply(
        self,
        model: _RetainedDesktopCaptionSurface,
        plan: DesktopCaptionPlan,
        expires_at_ms: dict[str, int] | None,
        *,
        allow_motion: bool,
    ) -> None:
        if not allow_motion or not plan.slots:
            self._epoch += 1
        tokens = {}
        turns = []
        for index, slot in enumerate(plan.slots):
            key = _identity(slot)
            token = self._tokens.get(key)
            if token is None:
                self._serial += 1
                token = self._serial
            tokens[key] = token
            deadline = expires_at_ms.get(slot.block_id) if expires_at_ms else None
            turns.append((token, plan.slot_top(index), deadline))
        self._tokens = tokens
        model.slot_column.turns = turns
        model.slot_column.reset_epoch = self._epoch
        _clear_slots(model, len(turns))


def _clear_slots(model: _RetainedDesktopCaptionSurface, start: int) -> None:
    for index in range(start, len(model.slot_containers)):
        model.slot_containers[index].visible = False
        for line in (model.primary_texts[index], model.secondary_texts[index]):
            line.value = ""
            apply_readings(line, None, eligible=False, reading_size=line.reading_size)
