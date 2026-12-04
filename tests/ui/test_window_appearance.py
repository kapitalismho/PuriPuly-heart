from pathlib import Path

import pytest

from puripuly_heart.ui.foundation.tokens import FOUNDATION_DESIGN_TOKENS, WINDOWS_DARK_PALETTE
from puripuly_heart.ui.foundation.window_appearance import load_dark_mode, save_dark_mode
from puripuly_heart.ui.theme import (
    COLOR_ON_SURFACE_VARIANT,
    COLOR_SURFACE_DIM,
    COLOR_SURFACE_TONAL,
    COLOR_TERTIARY,
    WINDOWS_THEME_SUPPORTED,
    get_app_theme,
)


def test_theme_preference_preserves_existing_settings(tmp_path: Path) -> None:
    config = tmp_path / "settings.json"
    existing = b'{"legacy_setting": "unchanged"}'
    config.write_bytes(existing)

    assert load_dark_mode(config) is False
    save_dark_mode(config, True)
    assert load_dark_mode(config) is True
    assert load_dark_mode(tmp_path / "other.json") is False
    save_dark_mode(config, False)
    assert load_dark_mode(config) is False
    assert config.read_bytes() == existing


def test_invalid_theme_preference_falls_back_to_light(tmp_path: Path) -> None:
    config = tmp_path / "settings.json"
    preference = tmp_path / "settings.json.theme"
    preference.write_bytes(b"\xff")
    assert load_dark_mode(config) is False
    preference.write_text("unrecognized", encoding="utf-8")
    assert load_dark_mode(config) is False


@pytest.mark.skipif(not WINDOWS_THEME_SUPPORTED, reason="Windows main-window theme")
def test_native_themes_resolve_the_main_window_colors() -> None:
    light = get_app_theme().color_scheme
    dark = get_app_theme(dark=True).color_scheme
    assert light.surface_container_lowest == FOUNDATION_DESIGN_TOKENS.palette.background
    assert dark.surface_container_lowest == WINDOWS_DARK_PALETTE.background
    assert light.surface == FOUNDATION_DESIGN_TOKENS.palette.surface
    assert dark.surface == WINDOWS_DARK_PALETTE.surface
    assert light.primary == FOUNDATION_DESIGN_TOKENS.palette.primary
    assert dark.primary == WINDOWS_DARK_PALETTE.primary
    assert dark.on_primary != light.on_primary
    assert dark.surface_container_highest != light.surface_container_highest


@pytest.mark.skipif(not WINDOWS_THEME_SUPPORTED, reason="Windows main-window theme")
@pytest.mark.parametrize(
    "dark,palette", [(False, FOUNDATION_DESIGN_TOKENS.palette), (True, WINDOWS_DARK_PALETTE)]
)
def test_secondary_theme_roles_resolve_to_the_matching_palette(dark, palette) -> None:
    scheme = get_app_theme(dark=dark).color_scheme
    for color, expected in (
        (COLOR_ON_SURFACE_VARIANT, palette.on_surface_variant),
        (COLOR_SURFACE_DIM, palette.surface_dim),
        (COLOR_SURFACE_TONAL, palette.surface_tonal),
        (COLOR_TERTIARY, palette.tertiary),
    ):
        assert getattr(scheme, color.name.lower()) == expected
