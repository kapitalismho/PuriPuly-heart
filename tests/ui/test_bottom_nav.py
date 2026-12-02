from __future__ import annotations

import pytest

pytest.importorskip("flet")

import flet as ft

from puripuly_heart.ui.components.bottom_nav import BottomNavBar
from puripuly_heart.ui.components.subtab_shell import TextSubtab, TextSubtabShell
from puripuly_heart.ui.theme import COLOR_PRIMARY, COLOR_SECONDARY
from tests.ui.test_motion import LoopPage, Mount


def test_bottom_nav_click_and_hover_update_states(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ft.Icon, "update", lambda self: None)
    seen: list[int] = []
    nav = BottomNavBar(on_change=lambda idx: seen.append(idx))

    nav._on_tab_click(0)
    assert seen == []

    nav._on_tab_click(2)
    assert nav._selected == 2
    assert seen == [2]
    assert nav._icons[2].color == COLOR_PRIMARY
    assert nav._icons[0].color == COLOR_SECONDARY

    nav._on_tab_hover(type("E", (), {"data": "true"})(), 1)
    assert nav._icons[1].color == COLOR_PRIMARY
    nav._on_tab_hover(type("E", (), {"data": "false"})(), 1)
    assert nav._icons[1].color == COLOR_SECONDARY

    # Hover on selected tab should not change color.
    nav._on_tab_hover(type("E", (), {"data": "true"})(), 2)
    assert nav._icons[2].color == COLOR_PRIMARY


def test_bottom_nav_animates_only_the_selected_icon_and_retargets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = LoopPage()
    try:
        seen: list[int] = []
        nav = BottomNavBar(on_change=seen.append)
        for icon in nav._icons:
            Mount(monkeypatch, icon, page)

        nav._on_tab_click(3)
        feedback = nav._icons[3]
        assert seen == [3]
        assert isinstance(nav.content, ft.Row)
        assert feedback.scale == 0.86
        page.drain(0.06)
        assert feedback.scale == 1.14

        nav.select(1)
        assert feedback.scale == 1.0
        assert nav._icons[1].scale == 0.86
        assert seen == [3]
        nav.will_unmount()
        page.drain(0.2)
        assert all(icon.scale == 1.0 for icon in nav._icons)
    finally:
        page.loop.close()


def test_bottom_docked_subtab_switches_without_top_indicator_or_content_delay() -> None:
    tabs = [
        TextSubtab(key="a", label="A", controls=()),
        TextSubtab(key="b", label="B", controls=()),
    ]
    shell = TextSubtabShell(tabs=tabs, initial_key="b", subtab_bar_position="bottom")

    assert shell.subtab_bar.content is shell.subtab_row
    assert shell.button_by_key["b"].label.color == COLOR_PRIMARY
    assert shell.button_by_key["a"].label.color == COLOR_SECONDARY

    shell.select_tab("a")

    assert shell.button_by_key["a"].label.color == COLOR_PRIMARY
    assert shell.button_by_key["b"].label.color == COLOR_SECONDARY
    assert shell.body_by_key["a"].visible
    assert not shell.body_by_key["b"].visible
    assert shell.body_by_key["a"].animate_opacity is None
