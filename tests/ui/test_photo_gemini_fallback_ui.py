from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.app.ports.settings_view import (
    PhotoGeminiFallbackSettingsIntent,
    PhotoStatusSnapshot,
)
from puripuly_heart.app.services.settings.settings_application import (
    settings_view_surface_snapshots,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, PhotoIntent
from puripuly_heart.core.photo.protocol import GEMINI_PHOTO_DAILY_LIMIT
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.views.settings import SettingsView


def _load_view(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    route: str = "gemini",
    fallback: str = "managed",
) -> SettingsView:
    monkeypatch.setattr(SettingsView, "_load_secrets", lambda *args: None)
    defaults = AppSettingsVNext()
    settings = replace(
        defaults,
        intent=replace(
            defaults.intent,
            photo=PhotoIntent(route=route, gemini_fallback=fallback),
        ),
    )
    provider, general, prompt, overlay = settings_view_surface_snapshots(settings)
    view = SettingsView()
    view.load_from_settings(
        provider=provider,
        general=general,
        prompt=prompt,
        overlay=overlay,
        config_path=tmp_path / "settings.json",
    )
    return view


def test_gemini_route_shows_fallback_disclosure_and_both_remaining_bars(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    view = _load_view(monkeypatch, tmp_path, route="gemini", fallback="managed")

    assert view._photo_model_text.content.value == "Gemini Helium"
    assert view._photo_model_text.content.value == t("settings.photo.model.gemini")
    assert view._photo_fallback_card.visible is True
    assert view._photo_fallback_text.content.value == t("settings.photo.gemini_fallback.managed")
    assert view._photo_gemini_disclosure.value == t(
        "settings.photo.gemini_fallback.managed.description"
    )
    assert "OpenAI" in view._photo_gemini_disclosure.value
    assert view._photo_remaining_card.visible is True
    assert view._photo_remaining_promotion.visible is False
    assert view._photo_helium_section.visible is True
    assert view._photo_managed_section.visible is True
    assert view._photo_managed_remaining_label.visible is True

    view.set_photo_status(
        PhotoStatusSnapshot(
            None,
            remaining=4,
            allowance=10,
            helium_remaining=17,
        )
    )

    assert view._photo_helium_remaining_bar.percent == round(17 * 100 / GEMINI_PHOTO_DAILY_LIMIT)
    assert view._photo_remaining_bar.percent == 40


def test_flash_lite_fallback_hides_managed_bar_and_discloses_google_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    view = _load_view(monkeypatch, tmp_path, route="gemini", fallback="flash-lite")

    assert view._photo_fallback_text.content.value == t("settings.photo.gemini_fallback.flash-lite")
    assert view._photo_gemini_disclosure.value == t(
        "settings.photo.gemini_fallback.flash-lite.description"
    )
    assert view._photo_helium_section.visible is True
    assert view._photo_managed_section.visible is False

    view.set_photo_status(
        PhotoStatusSnapshot("gemini", remaining=4, allowance=10, helium_remaining=0)
    )

    assert view._photo_helium_remaining_bar.percent == 0


@pytest.mark.parametrize("route", ["managed", "chatgpt", "openai", "custom"])
def test_non_gemini_routes_hide_fallback_choice(
    monkeypatch: pytest.MonkeyPatch, tmp_path, route: str
) -> None:
    view = _load_view(monkeypatch, tmp_path, route=route)

    assert view._photo_fallback_card.visible is False
    if route == "managed":
        assert view._photo_remaining_card.visible is True
        assert view._photo_remaining_promotion.visible is True
        assert view._photo_helium_section.visible is False
        assert view._photo_managed_section.visible is True
        assert view._photo_managed_remaining_label.visible is False
    else:
        assert view._photo_remaining_card.visible is False


def test_selecting_flash_lite_updates_cards_and_emits_intent(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    view = _load_view(monkeypatch, tmp_path, route="gemini", fallback="managed")
    emitted = []
    view.on_settings_changed = emitted.append

    view._on_photo_fallback_selected("flash-lite")

    assert emitted == [PhotoGeminiFallbackSettingsIntent("flash-lite")]
    assert view._general_snapshot.photo_gemini_fallback == "flash-lite"
    assert view._photo_fallback_text.content.value == t("settings.photo.gemini_fallback.flash-lite")
    assert view._photo_gemini_disclosure.value == t(
        "settings.photo.gemini_fallback.flash-lite.description"
    )
    assert view._photo_managed_section.visible is False

    view._on_photo_fallback_selected("flash-lite")
    assert len(emitted) == 1
