from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from puripuly_heart.app.wiring.wiring_managed_gemma import sync_managed_gemma_demand
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    TranslationConnection,
    TranslationModel,
)


def _managed_gemma_settings() -> AppSettingsVNext:
    settings = AppSettingsVNext()
    return replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation,
                model=TranslationModel.MANAGED_GEMMA.value,
                connection=TranslationConnection.CPU.value,
            ),
        ),
    )


async def test_required_model_preparation_propagates_unexpected_runtime_errors():
    async def prepare(selection):
        raise TypeError("unexpected selection")

    with pytest.raises(TypeError, match="unexpected selection"):
        await sync_managed_gemma_demand(
            managed_gemma=SimpleNamespace(prepare=prepare),
            settings=_managed_gemma_settings(),
            desired=True,
        )
