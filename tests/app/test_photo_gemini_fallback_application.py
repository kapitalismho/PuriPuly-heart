from __future__ import annotations

from dataclasses import replace

import pytest

from puripuly_heart.app.ports.settings_view import (
    PhotoGeminiFallbackSettingsIntent,
    PhotoStatusSnapshot,
)
from puripuly_heart.app.services.application_control import photo_availability
from puripuly_heart.app.services.settings.settings_application import (
    general_settings_snapshot,
    materialize_immediate_settings_intent,
)
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, PhotoIntent
from tests.app.test_settings_application_owner import FakeRuntimeEffects
from tests.app.test_settings_apply_recovery import persistent_application


def test_photo_gemini_fallback_intent_materializes_and_snapshots() -> None:
    current = AppSettingsVNext()

    updated = materialize_immediate_settings_intent(
        current,
        PhotoGeminiFallbackSettingsIntent("flash-lite"),
    )

    assert updated.intent.photo.gemini_fallback == "flash-lite"
    assert current.intent.photo.gemini_fallback == "managed"
    assert general_settings_snapshot(current).photo_gemini_fallback == "managed"
    assert general_settings_snapshot(updated).photo_gemini_fallback == "flash-lite"
    with pytest.raises(ValueError, match="photo Gemini fallback"):
        materialize_immediate_settings_intent(
            current,
            PhotoGeminiFallbackSettingsIntent("unsupported"),
        )


def test_photo_status_snapshot_exposes_helium_remaining() -> None:
    assert PhotoStatusSnapshot(None).helium_remaining is None
    status = PhotoStatusSnapshot(
        "gemini",
        remaining=4,
        allowance=10,
        helium_remaining=17,
    )
    assert (status.remaining, status.allowance, status.helium_remaining) == (4, 10, 17)


async def test_photo_gemini_fallback_persists_through_settings_application(tmp_path) -> None:
    app, settings = persistent_application(tmp_path, FakeRuntimeEffects([]))

    await app.apply_settings(
        materialize_immediate_settings_intent(
            settings.require_committed(), PhotoGeminiFallbackSettingsIntent("flash-lite")
        )
    )

    assert settings.require_committed().intent.photo.gemini_fallback == "flash-lite"
    assert load_vnext_settings(settings.path).settings.intent.photo.gemini_fallback == "flash-lite"
    assert (
        general_settings_snapshot(settings.require_committed()).photo_gemini_fallback
        == "flash-lite"
    )


def test_photo_intent_rejects_unknown_gemini_fallback() -> None:
    with pytest.raises(ValueError, match="photo Gemini fallback"):
        PhotoIntent(gemini_fallback="flash")
    assert replace(PhotoIntent(), gemini_fallback="flash-lite").gemini_fallback == "flash-lite"


@pytest.mark.parametrize(
    ("fallback", "helium", "managed", "expected"),
    [
        ("managed", 0, 0, "allowance_exhausted"),
        ("managed", 0, None, "allowance_unknown"),
        ("managed", 0, 3, "ready"),
        ("flash-lite", 0, None, "ready"),
    ],
)
def test_gemini_availability_dims_only_when_helium_and_managed_are_exhausted(
    fallback: str, helium: int, managed: int | None, expected: str
) -> None:
    photo = PhotoIntent(route="gemini", gemini_fallback=fallback)
    status = PhotoStatusSnapshot(
        "gemini",
        remaining=managed,
        allowance=25 if managed is not None else None,
        helium_remaining=helium,
    )
    result = photo_availability(photo, status)
    assert result["availability"] == expected
    assert result["helium_remaining"] == helium
    assert result["gemini_fallback"] == fallback
