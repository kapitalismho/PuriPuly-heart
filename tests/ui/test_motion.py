from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("flet")

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.language_modal import LanguageModal
from puripuly_heart.ui.components.power_button import PowerButton
from tests.helpers.flet_page import DummyPage, attach_dummy_page


class LoopPage(DummyPage):
    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()

    def drain(self, seconds: float = 0.2) -> None:
        self.loop.run_until_complete(asyncio.sleep(seconds))


class Mount:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, control: ft.Control, page: object):
        self.page: object | None = page
        self.updates = 0
        control_type = type(control)
        isolated = type(
            f"_Mounted{control_type.__name__}",
            (control_type,),
            {"__module__": control_type.__module__},
        )
        monkeypatch.setattr(control, "__class__", isolated)
        monkeypatch.setattr(isolated, "page", property(lambda _self: self.page))
        monkeypatch.setattr(control, "update", self._update)

    def _update(self) -> None:
        self.updates += 1

    def unmount(self) -> None:
        self.page = None


@pytest.fixture
def page():
    page = LoopPage()
    yield page
    page.loop.close()


def test_modal_card_grows_with_overshoot_and_shrinks_on_close(page: LoopPage) -> None:
    card = ft.Container()
    dialog = ft.AlertDialog(content=card)

    motion.show_modal(page, dialog)

    assert page.opened == [dialog]
    assert card.scale == motion.MODAL_START_SCALE
    page.drain()
    assert card.scale == 1.0
    assert card.animate_scale.curve == ft.AnimationCurve.EASE_OUT_BACK
    assert card.animate_scale.duration == 320

    motion.close_modal(page, dialog)

    assert page.closed == [dialog]
    assert card.scale == motion.MODAL_START_SCALE
    assert card.animate_scale.duration == 150


def test_modal_without_task_runner_opens_at_full_size() -> None:
    page = DummyPage()
    card = ft.Container()

    motion.show_modal(page, ft.AlertDialog(content=card))

    assert card.scale is None


def test_language_modal_uses_modal_motion_for_open_and_select(page: LoopPage) -> None:
    chosen: list[str] = []
    modal = LanguageModal(
        page=page, languages=[("ko", "Korean"), ("en", "English")], on_select=chosen.append
    )

    modal.open(current="ko", recent=[])
    page.drain()
    card = modal._dialog.content
    assert card.scale == 1.0

    modal._select("en")

    assert chosen == ["en"]
    assert page.closed == [modal._dialog]
    assert card.scale == motion.MODAL_START_SCALE


def test_power_button_press_dips_then_returns_to_hover_scale(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    button = PowerButton("TALK", ft.Icons.MIC, lambda: None)
    attach_dummy_page(monkeypatch, button, page)
    monkeypatch.setattr(button, "update", lambda: None)

    button._on_hover(type("Hover", (), {"data": "true"})())
    button._on_tap_down(None)

    assert button.scale == motion.PRESS_SCALE
    page.drain()
    assert button.scale == 1.02

    button._on_hover(type("Hover", (), {"data": "false"})())
    button._on_tap_down(None)
    page.drain()
    assert button.scale == 1.0


def test_disabled_power_button_does_not_dip(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    button = PowerButton("TALK", ft.Icons.MIC, lambda: None)
    attach_dummy_page(monkeypatch, button, page)
    button.disabled = True

    button._on_tap_down(None)

    assert button.scale == 1.0


def test_pointer_leave_during_press_settles_to_unhovered_rest(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    card = ft.Container()
    Mount(monkeypatch, card, page)

    motion.hover_lift(card, True)
    assert card.scale == motion.HOVER_LIFT_SCALE
    motion.bounce(card)
    assert card.scale == motion.BOUNCE_SCALE
    motion.hover_lift(card, False)
    assert card.scale == motion.BOUNCE_SCALE

    page.drain(0.8)

    assert card.scale == 1.0
    assert not motion.is_animating(card)


def test_refusal_during_spring_releases_scale_to_current_rest(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    card = ft.Container()
    Mount(monkeypatch, card, page)
    motion.hover_lift(card, True)
    motion.bounce(card)
    page.drain(0.15)
    assert motion.is_animating(card)

    motion.shake(card)
    motion.hover_lift(card, False)

    assert card.scale == 1.0
    page.drain(0.4)
    assert not motion.is_animating(card)


def test_shake_interrupting_bounce_leaves_rest_scale_and_offset(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    card = ft.Container()
    Mount(monkeypatch, card, page)
    motion.hover_lift(card, True)

    motion.bounce(card)
    motion.shake(card)

    assert card.scale == motion.HOVER_LIFT_SCALE
    assert card.offset.x != 0
    page.drain(0.4)
    assert card.offset == ft.Offset(0, 0)
    assert card.scale == motion.HOVER_LIFT_SCALE
    assert not motion.is_animating(card)


def test_disabling_during_hover_bounce_settles_unlifted(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    card = ft.Container()
    Mount(monkeypatch, card, page)
    motion.hover_lift(card, True)
    motion.bounce(card)
    card.disabled = True

    page.drain()

    assert card.scale == 1.0


def test_unmount_mid_entrance_restores_rest_without_mutating_update(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    text = ft.Text("ON")
    mount = Mount(monkeypatch, text, page)
    motion.slide_in(text, dy=motion.TEXT_SWAP_OFFSET)
    assert text.opacity == 0.0
    updates = mount.updates

    mount.unmount()
    page.drain()

    assert text.opacity == 1.0
    assert text.offset == ft.Offset(0, 0)
    assert text.animate_opacity == motion.INSTANT
    assert mount.updates == updates
    assert not motion.is_animating(text)


def test_scope_reset_rejects_scheduled_work_and_rests_controls(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    scope = motion.MotionScope()
    icon = ft.Icon(ft.Icons.ADD)
    Mount(monkeypatch, icon, page)
    fired: list[str] = []

    scope.later(page, 0.05, lambda: fired.append("stale"))
    motion.pop(icon, scope=scope)
    assert icon.scale == motion.POP_SCALE
    scope.reset()

    assert icon.scale == 1.0
    scope.later(page, 0.05, lambda: fired.append("fresh"))
    page.drain()
    assert fired == ["fresh"]
    assert not scope.pending("anything")


def test_keyed_later_keeps_only_latest_callback(page: LoopPage) -> None:
    scope = motion.MotionScope()
    fired: list[int] = []

    scope.later(page, 0.05, lambda: fired.append(1), key="cascade")
    scope.later(page, 0.05, lambda: fired.append(2), key="cascade")
    page.drain()

    assert fired == [2]
    assert not scope.pending("cascade")


def test_pop_with_explicit_peak_overshoots_before_rest(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    icon = ft.Icon(ft.Icons.HOME)
    Mount(monkeypatch, icon, page)

    motion.pop(icon, start=0.86, peak=1.14)
    page.drain(motion.ENTER_FRAME_S + 0.05)
    assert icon.scale == 1.14
    page.drain(0.3)
    assert icon.scale == 1.0


def test_shift_in_moves_by_logical_pixels_without_changing_size(
    monkeypatch: pytest.MonkeyPatch, page: LoopPage
) -> None:
    slot = ft.Container(
        content=ft.Text("hello"),
        padding=ft.Padding(0, 0, 0, 7),
        animate=motion.INSTANT,
    )
    Mount(monkeypatch, slot, page)
    rise = ft.Animation(260, ft.AnimationCurve.EASE_OUT_CUBIC)

    motion.shift_in(slot, dy=7, animation=rise)
    assert slot.padding == ft.Padding(0, 7, 0, 0)
    assert slot.opacity == 0.0
    motion.shift_in(slot, dy=7, animation=rise)
    page.drain()

    assert slot.padding == ft.Padding(0, 0, 0, 7)
    assert slot.opacity == 1.0
    assert slot.animate == rise
