from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from puripuly_heart.app.services.preset_readiness import PresetReadiness
from puripuly_heart.app.wiring import wiring_preset_readiness
from puripuly_heart.app.wiring.wiring_preset_readiness import preset_readiness_runtime
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE

_DIRECT = GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
_MISSING_GEMINI = tuple(f"{label}: add a credential for {_DIRECT}." for label in ("Self", "Peer"))


@pytest.fixture
def inspect(monkeypatch):
    for name in ("GEMINI_API_KEY", "DEEPGRAM_API_KEY", "SONIOX_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    async def run(settings, read_secret):
        monkeypatch.setattr(
            wiring_preset_readiness._PresetReadinessAdapter,
            "read_secret_snapshot",
            staticmethod(lambda _settings, *, config_path: read_secret),
        )
        readiness = PresetReadiness(
            application=SimpleNamespace(
                http_extension_registry=lambda: None,
                state=lambda: SimpleNamespace(config_path=Path("settings.json")),
            ),
            runtime=preset_readiness_runtime(),
            current_settings=lambda: settings,
        )
        return (await readiness.inspect((settings,)))[0]

    return run


def _settings(provider, *, self_route=_DIRECT, peer_route=_DIRECT, peer_mode="manual"):
    base = AppSettingsVNext()
    return replace(
        base,
        intent=replace(
            base.intent,
            stt=replace(base.intent.stt, provider=provider),
            peer_stt=replace(base.intent.peer_stt, provider=provider),
            languages=replace(base.intent.languages, peer_source_mode=peer_mode),
            translation=replace(
                base.intent.translation,
                model="index_translate_35b",
                connection="public_api",
                self_voice_route=self_route,
                peer_voice_route=peer_route,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("provider", "peer_mode"),
    [("deepgram", "manual"), ("soniox", "auto"), ("local_qwen_gpu", "auto")],
)
async def test_direct_voice_needs_only_its_own_credential(inspect, provider, peer_mode) -> None:
    settings = _settings(provider, peer_mode=peer_mode)
    assert await inspect(settings, {"gemini_api_key": "synthetic"}.get) == ()
    others = {"deepgram_api_key": "synthetic", "soniox_api_key": "synthetic"}
    assert await inspect(settings, others.get) == _MISSING_GEMINI


async def test_unreadable_gemini_credential_is_not_reported_as_missing(inspect) -> None:
    def unreadable(_key):
        raise OSError("synthetic vault outage")

    assert await inspect(_settings("deepgram"), unreadable) == tuple(
        f"{label}: could not check credentials for {_DIRECT}." for label in ("Self", "Peer")
    )


async def test_recognition_channel_and_keyboard_translation_keep_their_checks(inspect) -> None:
    settings = _settings("deepgram", peer_route="asr_llm")
    settings = replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation,
                model="deepseek_v4_flash_41",
                connection="official_byok",
            ),
        ),
    )
    assert await inspect(settings, {"gemini_api_key": "synthetic"}.get) == (
        "Peer: add a credential for deepgram recognition.",
        "Translation: add a credential for deepseek.",
    )
