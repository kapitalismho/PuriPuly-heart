from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from puripuly_heart.app.ports.ui_application import UiApplicationState
from puripuly_heart.app.services import model_assets, preset_readiness
from puripuly_heart.app.services.http_extension_registry import HttpExtensionRegistryService
from puripuly_heart.app.services.preset_readiness import PresetReadiness
from puripuly_heart.app.wiring.wiring_preset_readiness import preset_readiness_runtime
from puripuly_heart.app.wiring.wiring_secrets_factory import SECRETS_PASSPHRASE_ENV
from puripuly_heart.config import paths
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, SecretsIntent
from puripuly_heart.core.http_extensions import HttpExtensionRegistry
from puripuly_heart.core.local_asr.local_asr_provisioning import (
    LocalASRModelProvisioningState,
    LocalASRProvisioningSnapshot,
)
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_NANO_MODEL_ID,
    InstalledLocalSTTManifest,
    LocalSTTAssetManifest,
    load_local_stt_asset_manifest,
)

_PASSPHRASE = "test-only-unused-anywhere-else"
_TEST_WEIGHTS = b"not model weights"


@dataclass
class _Application:
    config_path: Path
    extensions: HttpExtensionRegistryService | None = None

    def state(self) -> UiApplicationState:
        return UiApplicationState(
            config_path=self.config_path,
            translation_enabled=False,
            stt_state=None,
            peer_translation_eula_accepted=False,
            audio_test_active=False,
            provider_name=None,
            overlay_target=None,
            desktop_overlay_captions_locked=False,
        )

    def http_extension_registry(self) -> HttpExtensionRegistryService | None:
        return self.extensions


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppSettingsVNext:
    monkeypatch.setenv(SECRETS_PASSPHRASE_ENV, _PASSPHRASE)
    for env in (
        "DEEPGRAM_API_KEY",
        "GEMINI_API_KEY",
        "ELEVENLABS_API_KEY",
        "OPENROUTER_API_KEY",
        "SONIOX_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(paths, "user_config_dir", lambda: tmp_path)
    base = AppSettingsVNext()
    return replace(
        base,
        intent=replace(
            base.intent,
            languages=replace(base.intent.languages, source_language="en"),
            stt=replace(base.intent.stt, provider="local_cohere_nano"),
            peer_stt=replace(base.intent.peer_stt, provider="local_cohere_nano"),
            secrets=SecretsIntent(backend="encrypted_file"),
            translation=replace(
                base.intent.translation, model="index_translate_35b", connection="public_api"
            ),
        ),
    )


def _test_manifest(model_id: str) -> LocalSTTAssetManifest:
    manifest = load_local_stt_asset_manifest(model_id)
    return replace(
        manifest,
        files=tuple(replace(asset, size_bytes=len(_TEST_WEIGHTS)) for asset in manifest.files),
    )


def _install_model(tmp_path: Path, model_id: str) -> Path:
    manifest = _test_manifest(model_id)
    source_name, source = next(iter(manifest.sources.items()))
    installed = InstalledLocalSTTManifest(
        manifest_version=manifest.installed_manifest_version,
        model_id=manifest.model_id,
        engine=manifest.engine,
        install_dirname=manifest.install_dirname,
        selected_source=source_name,
        selected_revision=source.revision,
    )
    install_dir = tmp_path / "models" / manifest.install_dirname
    install_dir.mkdir(parents=True)
    (install_dir / manifest.installed_manifest_filename).write_text(
        json.dumps(installed.to_dict()), encoding="utf-8"
    )
    for asset in manifest.files:
        path = install_dir / asset.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_TEST_WEIGHTS)
    return install_dir


@pytest.fixture
def installed_nano(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(preset_readiness, "load_local_stt_asset_manifest", _test_manifest)
    monkeypatch.setattr(model_assets, "load_local_stt_asset_manifest", _test_manifest)
    return _install_model(tmp_path, COHERE_NANO_MODEL_ID)


def _translation(
    settings: AppSettingsVNext, model: str, connection: str, **options: object
) -> AppSettingsVNext:
    return replace(
        settings,
        intent=replace(
            settings.intent,
            translation=replace(
                settings.intent.translation, model=model, connection=connection, **options
            ),
        ),
    )


@pytest.mark.parametrize("latest", ["ready", "invalid", "missing"])
async def test_model_state_read_again_during_the_check_only_matters_when_it_changed(
    settings, installed_nano, latest
):
    states = iter(["ready", latest])

    class Provisioning:
        @property
        def snapshot(self):
            return LocalASRProvisioningSnapshot(
                models=(LocalASRModelProvisioningState(COHERE_NANO_MODEL_ID, "cpu", next(states)),),
                required_cpu_model_ids=(COHERE_NANO_MODEL_ID,),
                gpu_model_id="",
            )

    readiness = PresetReadiness(
        _Application(installed_nano.parent.parent / "settings.json"),
        preset_readiness_runtime(provisioning=Provisioning),
        lambda: settings,
    )
    (reasons,) = await readiness.inspect((settings,), resources=frozenset({"Self"}))
    assert bool(reasons) is (latest != "ready")


@pytest.mark.parametrize("all_patch", [False, True])
async def test_listen_without_selected_translation_extension_preserves_source_capture(
    tmp_path, settings, installed_nano, all_patch
):
    from tests.app.test_voice_command_execution import STATUS, VoiceHarness

    h = VoiceHarness(tmp_path / "voice-settings.json")
    selected = _translation(settings, "custom_http", "custom_http", http_extension_id="absent")
    h.change_intent(
        stt=selected.intent.stt,
        peer_stt=selected.intent.peer_stt,
        languages=selected.intent.languages,
        translation=selected.intent.translation,
        secrets=selected.intent.secrets,
    )
    directory = tmp_path / "extensions"
    directory.mkdir()
    registry = HttpExtensionRegistry(directory)
    registry.reload()
    h.extensions = HttpExtensionRegistryService(registry)
    h.control.preset_readiness = PresetReadiness(
        _Application(h.settings.path, h.extensions),
        preset_readiness_runtime(),
        h.settings.require_committed,
    )
    h.consent = True
    for command in [("set_self_target", "ja"), ("toggle_translation", True)]:
        denied = await h.execute(("toggle_captions", True), command)
        assert denied["status"] == "partial" and denied["reason"] == "configuration_unavailable"
        goal = denied["goals"][1]
        failure = goal["controls"]["translation"] if "controls" in goal else goal
        assert any("HTTP translation extension" in s for s in failure["reasons"])
        assert h.activations == [("captions", True)]
    h.control.pipeline.translation_runtime_configuration = None
    listen = (
        ("toggle_all", {"talk": "keep", "listen": True, "translation": "keep", "captions": "keep"})
        if all_patch
        else ("toggle_listen", True)
    )
    r = await h.execute(listen, STATUS)
    assert r["status"] == "applied" and h.activations == [("captions", True), ("listen", True)]
    controls = r["goals"][1]["observation"]["controls"]
    assert (
        controls["listen"]["effective"]
        and not controls["translation"]["desired"]
        and not controls["translation"]["effective"]
    )
