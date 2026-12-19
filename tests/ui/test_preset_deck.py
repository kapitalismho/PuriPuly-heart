from __future__ import annotations

import flet as ft

from puripuly_heart.ui import motion
from puripuly_heart.ui.components.preset_deck import DeckSlot, PresetDeck


def test_refused_apply_returns_front_card_to_active_slot() -> None:
    selected: list[int] = []
    deck = PresetDeck(
        language_card=ft.Container(),
        on_select=selected.append,
        on_create=lambda _slot: None,
        empty_label="+",
        motion_scope=motion.MotionScope(),
    )
    deck.set_slots(
        {
            1: DeckSlot(1, "running", "EN → JA", "1 · Room"),
            2: DeckSlot(2, "running", "EN → KO", "2 · Work"),
        },
        1,
    )
    deck.switched(2, 1)
    assert deck._position == 2 and selected == []
    deck.refuse("Preset could not be applied")
    assert deck._position == 1
