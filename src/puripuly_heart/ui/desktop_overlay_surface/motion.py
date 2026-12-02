from __future__ import annotations

import math
from asyncio import TimerHandle, get_running_loop
from dataclasses import dataclass
from typing import Any

from puripuly_heart.ui.desktop_overlay_surface.contract import (
    _DESKTOP_CAPTION_TEXT_STACK_ALIGNMENT_Y,
    DesktopCaptionPlan,
    DesktopCaptionSlot,
    _RetainedDesktopCaptionSurface,
)

_SLIDE_PX = 4.5
_SLIDE_MS = 200
_STAGE_S = 0.030
_MAX_LAUNCH_LAG_S = 1 / 60


type _CaptionIdentity = tuple[str, str, int]


def _identity(slot: DesktopCaptionSlot) -> _CaptionIdentity:
    return (slot.channel, slot.occupant_key, slot.appearance_seq)


@dataclass(slots=True)
class _VisibleMain:
    index: int
    text: str
    translated: bool
    translation_seen: bool
    secondary_visible: bool


class DesktopCaptionMotion:
    def __init__(self) -> None:
        self._visible: dict[_CaptionIdentity, _VisibleMain] = {}
        self._latest_appearance: dict[str, int] = {}
        self._staged: dict[int, float] = {}
        self._launch: TimerHandle | None = None
        self._window_size: tuple[int, int] | None = None

    def retire_missing(self, plan: DesktopCaptionPlan) -> None:
        if not self._visible:
            return
        present = {_identity(slot) for slot in plan.slots}
        for key in self._visible.keys() - present:
            self._staged.pop(self._visible.pop(key).index, None)
        if not self._staged:
            self._cancel_launch()

    def apply(
        self,
        ft: Any,
        page: Any,
        model: _RetainedDesktopCaptionSurface,
        plan: DesktopCaptionPlan,
        *,
        allow_motion: bool,
    ) -> None:
        window_size = (plan.window_width, plan.window_height)
        stage_until: float | None = None
        visible: dict[_CaptionIdentity, _VisibleMain] = {}
        for index, region in enumerate(model.primary_regions):
            slot = plan.slots[index] if index < len(plan.slots) else None
            line = (
                next((line for line in slot.lines if line.slot == "primary"), None)
                if slot is not None
                else None
            )
            if slot is None or line is None:
                self._settle(index, region)
                model.primary_texts[index].value = ""
                model.secondary_texts[index].value = ""
                continue

            key = _identity(slot)
            previous = self._visible.get(key)
            secondary_visible = model.secondary_regions[index].visible
            translation_seen = previous.translation_seen if previous else False
            latest_appearance = self._latest_appearance.get(slot.channel, -1)
            entrance = previous is None and slot.appearance_seq > latest_appearance
            promotion = (
                previous is not None
                and not translation_seen
                and line.is_translation
                and line.text != previous.text
            )
            retain_motion = (
                allow_motion
                and previous is not None
                and previous.index == index
                and previous.text == line.text
                and previous.translated == line.is_translation
                and previous.secondary_visible == secondary_visible
                and self._window_size == window_size
            )
            visible[key] = _VisibleMain(
                index,
                line.text,
                line.is_translation,
                translation_seen or line.is_translation,
                secondary_visible,
            )

            if allow_motion and (entrance or promotion):
                dy = _starting_offset(plan, secondary_visible)
                if dy:
                    if stage_until is None:
                        stage_until = get_running_loop().time() + _STAGE_S
                    region.animate_offset = ft.Animation(0)
                    region.offset = ft.Offset(0, dy, transform_hit_tests=False)
                    self._staged[index] = stage_until
                    continue
            if not retain_motion:
                self._settle(index, region)

        for channel, _, appearance in visible:
            self._latest_appearance[channel] = max(
                appearance, self._latest_appearance.get(channel, -1)
            )
        self._visible = visible
        self._window_size = window_size
        self._schedule_launch(ft, page, model)

    def reset(self, model: _RetainedDesktopCaptionSurface | None) -> None:
        self._cancel_launch()
        self._staged.clear()
        self._visible.clear()
        self._latest_appearance.clear()
        self._window_size = None
        if model is not None:
            for index, region in enumerate(model.primary_regions):
                self._settle(index, region)
                model.primary_texts[index].value = ""
                model.secondary_texts[index].value = ""

    def _settle(self, index: int, region: Any) -> None:
        self._staged.pop(index, None)
        if region.offset is not None:
            region.animate_offset = None
            region.offset = None

    def _cancel_launch(self) -> None:
        if self._launch is not None:
            self._launch.cancel()
            self._launch = None

    def _schedule_launch(self, ft: Any, page: Any, model: _RetainedDesktopCaptionSurface) -> None:
        if not self._staged:
            self._cancel_launch()
            return
        when = min(self._staged.values())
        if self._launch is not None and self._launch.when() == when:
            return
        self._cancel_launch()
        self._launch = get_running_loop().call_at(when, self._launch_staged, ft, page, model)

    def _launch_staged(self, ft: Any, page: Any, model: _RetainedDesktopCaptionSurface) -> None:
        self._launch = None
        now = get_running_loop().time()
        regions = []
        for index, when in tuple(self._staged.items()):
            lag = now - when
            if lag < 0:
                continue
            region = model.primary_regions[index]
            if lag <= _MAX_LAUNCH_LAG_S:
                self._staged.pop(index)
                remaining_ms = _SLIDE_MS - math.ceil(lag * 1000)
                region.animate_offset = ft.Animation(remaining_ms, ft.AnimationCurve.EASE_OUT_CUBIC)
                region.offset = ft.Offset(0, 0, transform_hit_tests=False)
            else:
                self._settle(index, region)
            regions.append(region)
        if len(regions) == 1:
            page.update(regions[0])
        elif regions:
            page.update(model.slot_column)
        self._schedule_launch(ft, page, model)


def _starting_offset(plan: DesktopCaptionPlan, secondary_visible: bool) -> float:
    stack_height = plan.primary_region_height
    stack_alignment = 0.0
    if secondary_visible:
        stack_height += plan.secondary_region_height
        stack_alignment = _DESKTOP_CAPTION_TEXT_STACK_ALIGNMENT_Y
    free_height = plan.slot_height - 2 * plan.padding_vertical - stack_height
    if free_height < 0:
        return 0.0
    top_inset = plan.padding_vertical + free_height * (1 + stack_alignment) / 2
    return -min(_SLIDE_PX, top_inset) / plan.primary_region_height
