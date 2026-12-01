from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.helpers.flet_page import DummyPage

pytest.importorskip("flet")

import flet as ft

from puripuly_heart.ui.components import language_modal as modal_module
from puripuly_heart.ui.components.language_modal import (
    RECENT_CHIP_HEIGHT,
    RECENT_CHIP_WIDTH,
    LanguageModal,
)
from tests.ui.test_motion import LoopPage, Mount


def test_language_modal_open_builds_dialog_and_recent_grid() -> None:
    page = DummyPage()
    selected: list[str] = []
    modal = LanguageModal(
        page=page,
        languages=[("ko", "Korean"), ("en", "English"), ("ja", "Japanese"), ("fr", "French")],
        on_select=lambda code: selected.append(code),
        label_for_code=lambda code: code,
    )

    modal.open(current="ko", recent=["ko", "en", "ja", "fr"])

    assert len(page.opened) == 1
    assert modal._dialog is not None
    assert modal._dialog.content.height == 700

    grid = modal._build_recent_grid(["ko", "en", "ja", "fr"], current="ko")
    assert isinstance(grid, ft.Row)
    assert [chip.content.value for chip in grid.controls] == ["ko", "en", "ja"]
    assert [chip.width for chip in grid.controls] == [RECENT_CHIP_WIDTH] * 3
    assert [chip.height for chip in grid.controls] == [RECENT_CHIP_HEIGHT] * 3
    assert modal._build_recent_grid(["ko"], current="ko").controls[0].content.value == "ko"
    assert modal._build_recent_grid([], current="ko") is None


def test_language_modal_builds_list_and_handles_hover_callbacks() -> None:
    page = DummyPage()
    modal = LanguageModal(
        page=page,
        languages=[("ko", "Korean"), ("en", "English")],
        on_select=lambda _code: None,
    )

    lang_list = modal._build_language_list(current="ko")
    assert isinstance(lang_list, ft.ListView)
    assert len(lang_list.controls) == 2

    # Non-selected chip hover: color toggles and update is called.
    chip_text = SimpleNamespace(color=ft.Colors.BLACK)
    chip = SimpleNamespace(content=chip_text, update=lambda: setattr(chip, "updated", True))
    modal._on_chip_hover(SimpleNamespace(control=chip, data="true"))
    assert chip_text.color == modal_module.COLOR_PRIMARY
    modal._on_chip_hover(SimpleNamespace(control=chip, data="false"))
    assert chip_text.color == modal_module.COLOR_NEUTRAL_DARK

    # Selected list item hover: should be ignored.
    selected_text = SimpleNamespace(color=modal_module.COLOR_ON_ACTIVE_CONTROL)
    selected_item = SimpleNamespace(
        content=selected_text, update=lambda: setattr(selected_item, "updated", True)
    )
    modal._on_item_hover(SimpleNamespace(control=selected_item, data="true"))
    assert not hasattr(selected_item, "updated")

    normal_text = SimpleNamespace(color=modal_module.COLOR_NEUTRAL_DARK)
    normal_item = SimpleNamespace(
        content=normal_text, update=lambda: setattr(normal_item, "updated", True)
    )
    modal._on_item_hover(SimpleNamespace(control=normal_item, data="true"))
    assert normal_text.color == modal_module.COLOR_PRIMARY
    modal._on_item_hover(SimpleNamespace(control=normal_item, data="false"))
    assert normal_text.color == modal_module.COLOR_NEUTRAL_DARK


def test_language_modal_select_closes_dialog_and_calls_callback() -> None:
    page = DummyPage()
    selected: list[str] = []
    modal = LanguageModal(
        page=page,
        languages=[("ko", "Korean")],
        on_select=lambda code: selected.append(code),
    )

    modal.open(current="ko", recent=["ko"])
    modal._select("en")

    assert selected == ["en"]
    assert page.closed == [modal._dialog]


def test_recent_language_chip_presses_and_releases_like_list_card(monkeypatch) -> None:
    page = LoopPage()
    modal = LanguageModal(page=page, languages=[("ko", "Korean")], on_select=lambda _code: None)
    chip = modal._build_recent_grid(["ko"], current="ko").controls[0]
    card = modal._build_language_list("ko").controls[0]
    for control in (chip, card):
        Mount(monkeypatch, control, page)
    try:
        for control in (chip, card):
            control.on_tap_down(SimpleNamespace(control=control))
        assert chip.scale == card.scale == 0.97
        page.drain(0.14)
        assert chip.scale == card.scale == 1.0
    finally:
        page.loop.close()


def test_disabled_recent_language_is_muted_and_cannot_select_or_press() -> None:
    page = DummyPage()
    selected: list[str] = []
    modal = LanguageModal(
        page=page,
        languages=[("ko", "Korean"), ("ja", "Japanese")],
        on_select=selected.append,
        disabled_codes={"ja"},
    )
    modal.open(current="ja", recent=["ja", "ko"])
    disabled_chip, enabled_chip = modal._build_recent_grid(["ja", "ko"], current="ja").controls
    disabled_row = modal._build_language_list("ja").controls[1]

    assert disabled_chip.bgcolor == disabled_row.bgcolor
    assert disabled_chip.content.color == disabled_row.content.color
    assert disabled_chip.on_tap_down is None
    assert disabled_chip.on_hover is None
    assert disabled_chip.on_click is None
    assert selected == [] and page.closed == []

    enabled_chip.on_click(None)
    assert selected == ["ko"]
    assert page.closed == [modal._dialog]
