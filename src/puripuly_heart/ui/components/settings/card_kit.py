from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flet as ft

from puripuly_heart.ui.components.settings.settings_unit_card import SettingsUnitCard
from puripuly_heart.ui.components.shared_card_wrapper import SharedCardWrapper


@dataclass(frozen=True, slots=True)
class SettingsCardKit:
    title: Callable[[str], ft.Text]
    clickable: Callable[..., ft.Container]
    unit_card: Callable[..., SettingsUnitCard]
    empty_card: Callable[[], SharedCardWrapper]
    triple_row: Callable[..., ft.Container]
    animate_toggle: Callable[[ft.Container, bool], None]
    bounce: Callable[[ft.Container], None]
    slide_label: Callable[..., None]
    set_value: Callable[..., None]
    page: Callable[[], ft.Page | None]
    show_snackbar: Callable[[str, str], None]


__all__ = ["SettingsCardKit"]
