from __future__ import annotations

import os

from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext


def agent_broker_url(settings: AppSettingsVNext) -> str:
    return (
        os.environ.get("PURIPULY_AGENT_BROKER_URL")
        or settings.intent.translation.openrouter_broker_base_url
    )
