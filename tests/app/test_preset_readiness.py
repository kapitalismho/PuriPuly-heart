from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from puripuly_heart.app.language_selection import LanguageSelectionChange
from puripuly_heart.app.ports.ui_application import UiApplicationState
from puripuly_heart.app.services import model_assets, preset_readiness
from puripuly_heart.app.services.http_extension_registry import HttpExtensionRegistryService
from puripuly_heart.app.services.model_assets import ModelAssetsApplication
from puripuly_heart.app.services.preset_readiness import PresetReadiness
from puripuly_heart.app.wiring.wiring_preset_readiness import preset_readiness_runtime
from puripuly_heart.app.wiring.wiring_secrets_factory import SECRETS_PASSPHRASE_ENV
from puripuly_heart.config import paths
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, SecretsIntent
from puripuly_heart.core.chatgpt.session import (
    CHATGPT_CLIENT_ID_SECRET,
    CHATGPT_REFRESH_TOKEN_SECRET,
)
from puripuly_heart.core.http_extensions import HttpExtensionRegistry
from puripuly_heart.core.http_extensions.keys import http_extension_secret_key
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    COHERE_NANO_MODEL_ID,
    GIGAAM_MODEL_ID,
    LOCAL_QWEN_GPU_MODEL_ID,
    InstalledLocalSTTManifest,
    LocalSTTAssetManifest,
    load_local_stt_asset_manifest,
)
from puripuly_heart.core.local_translation.assets import (
    GEMMA_26B_MODEL_ID,
    GEMMA_INSTALLED_MANIFEST_FILENAME,
    GemmaModelSpec,
    InstalledGemmaManifest,
    gemma_26b_spec,
)
from puripuly_heart.core.managed_credential import (
    ManagedCredentialBinding,
    credential_binding_secret,
)
from puripuly_heart.core.openrouter.openrouter_credentials import OPENROUTER_MANAGED_API_KEY_SECRET
from puripuly_heart.core.runtime.local_asr_provisioning import LocalASRProvisioningOwner
from puripuly_heart.core.storage.secrets import EncryptedFileSecretStore
from tests.app.test_preset_control import PresetHarness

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
def readiness(tmp_path: Path, settings: AppSettingsVNext) -> PresetReadiness:
    return PresetReadiness(
        _Application(tmp_path / "settings.json"), preset_readiness_runtime(), lambda: settings
    )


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


async def test_rejects_language_and_auto_mismatches_before_using_local_models(
    tmp_path: Path, settings: AppSettingsVNext, installed_nano: Path, readiness: PresetReadiness
) -> None:
    incompatible = replace(
        settings,
        intent=replace(
            settings.intent,
            languages=replace(
                settings.intent.languages,
                source_language="ru",
                secondary_target_language="not-a-language",
                peer_source_mode="auto",
            ),
        ),
    )
    reasons, ready = await readiness.inspect([incompatible, settings])
    assert reasons == (
        "Self secondary target: choose a recognized language.",
        "Self: local_cohere_nano does not support the configured recognition language(s).",
        "Peer auto detection is not supported by the selected recognition provider(s).",
    )
    assert ready == ()
    installed_nano.rename(installed_nano.with_name("uninstalled"))
    assert await readiness.inspect([settings]) == [
        (
            f"Self: install model asset {COHERE_NANO_MODEL_ID}.",
            f"Peer: install model asset {COHERE_NANO_MODEL_ID}.",
        )
    ]
    assert not (tmp_path / "secrets.json").exists()


async def test_gpu_preset_requires_each_selected_model_and_its_language_support(
    tmp_path: Path,
    settings: AppSettingsVNext,
    monkeypatch: pytest.MonkeyPatch,
    readiness: PresetReadiness,
) -> None:
    monkeypatch.setattr(preset_readiness, "load_local_stt_asset_manifest", _test_manifest)
    intent = settings.intent
    candidate = replace(
        settings,
        intent=replace(
            intent,
            stt=replace(intent.stt, provider="local_qwen_gpu"),
            peer_stt=replace(intent.peer_stt, provider="local_cohere_gpu"),
        ),
    )
    self_missing = f"Self: install model asset {LOCAL_QWEN_GPU_MODEL_ID}."
    peer_missing = f"Peer: install model asset {COHERE_GPU_MODEL_ID}."
    assert await readiness.inspect([candidate]) == [(self_missing, peer_missing)]
    _install_model(tmp_path, LOCAL_QWEN_GPU_MODEL_ID)
    assert await readiness.inspect([candidate]) == [(peer_missing,)]
    _install_model(tmp_path, COHERE_GPU_MODEL_ID)
    unsupported = replace(
        candidate,
        intent=replace(
            candidate.intent, languages=replace(intent.languages, peer_source_language="ru")
        ),
    )
    assert await readiness.inspect([candidate, unsupported]) == [
        (),
        ("Peer: local_cohere_gpu does not support the configured recognition language(s).",),
    ]


async def test_rolling_peer_auto_requires_an_eligible_member_with_credentials(
    tmp_path: Path,
    settings: AppSettingsVNext,
    monkeypatch: pytest.MonkeyPatch,
    installed_nano: Path,
    readiness: PresetReadiness,
) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "synthetic-wrong-member")
    rolling = replace(
        settings,
        intent=replace(
            settings.intent,
            languages=replace(
                settings.intent.languages, peer_source_mode="auto", peer_expected_languages=["ja"]
            ),
            stt=replace(settings.intent.stt, cloud_free_tier_providers=["deepgram"]),
            peer_stt=replace(settings.intent.peer_stt, provider="rolling_free"),
        ),
    )
    eligible = replace(
        rolling,
        intent=replace(
            rolling.intent,
            stt=replace(
                rolling.intent.stt, cloud_free_tier_providers=["deepgram", "gemini_transcribe"]
            ),
        ),
    )
    unsupported, missing = await readiness.inspect([rolling, eligible])
    assert unsupported == (
        "Peer auto detection is not supported by the selected recognition provider(s).",
    )
    assert missing == (
        "Peer: add a credential for an enabled, compatible rolling recognition provider.",
    )
    assert not (tmp_path / "secrets.json").exists()
    assert not (tmp_path / "secrets.json.lock").exists()
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-eligible-member")
    assert await readiness.inspect([eligible]) == [()]


async def test_encrypted_credentials_are_observed_once_without_migrating_legacy_keys(
    tmp_path: Path,
    settings: AppSettingsVNext,
    monkeypatch: pytest.MonkeyPatch,
    readiness: PresetReadiness,
) -> None:
    secret_path = tmp_path / "secrets.json"
    store = EncryptedFileSecretStore(secret_path, passphrase=_PASSPHRASE)
    store.set("gemini_transcribe_api_key", "synthetic-legacy-key")
    store.set("openrouter_api_key", "synthetic-openrouter-key")
    lock_file = secret_path.with_suffix(".json.lock")
    lock_file.unlink()
    before = secret_path.read_bytes()
    original_read = Path.read_text
    observed = 0

    def count_secret_reads(path: Path, *args, **kwargs):
        nonlocal observed
        if path == secret_path:
            observed += 1
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", count_secret_reads)
    cloud = replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(settings.intent.stt, provider="gemini_transcribe"),
            peer_stt=replace(settings.intent.peer_stt, provider="gemini_transcribe"),
        ),
    )
    candidate = _translation(cloud, "gemma4_26b_31b", "openrouter_korea")
    assert await readiness.inspect([candidate, candidate, candidate]) == [(), (), ()]
    assert observed == 1
    assert secret_path.read_bytes() == before
    assert not lock_file.exists()
    monkeypatch.setenv(SECRETS_PASSPHRASE_ENV, "invalid-passphrase")
    assert await readiness.inspect([candidate]) == [
        (
            "Self: could not check credentials for gemini_transcribe recognition.",
            "Peer: could not check credentials for gemini_transcribe recognition.",
            "Translation: could not check credentials for openrouter.",
        )
    ]
    assert secret_path.read_bytes() == before


async def test_translation_respects_connection_and_existing_account_state(
    tmp_path: Path,
    settings: AppSettingsVNext,
    installed_nano: Path,
    readiness: PresetReadiness,
) -> None:
    store = EncryptedFileSecretStore(tmp_path / "secrets.json", passphrase=_PASSPHRASE)
    store.set(CHATGPT_REFRESH_TOKEN_SECRET, "synthetic-refresh-token")
    local_key = "synthetic-managed-key"
    store.set(OPENROUTER_MANAGED_API_KEY_SECRET, local_key)
    binding = ManagedCredentialBinding.create(
        source="discord",
        installation_id="synthetic-installation",
        operation_id="synthetic-operation",
        delivery_id="synthetic-delivery",
        managed_credential_ref="synthetic-reference",
        credential=local_key,
    )
    store.set(credential_binding_secret("discord"), binding.encode())
    managed = _translation(settings, "gemma4_26b_31b", "managed")
    connected = replace(
        managed,
        state=replace(
            managed.state,
            managed_connection=replace(
                managed.state.managed_connection,
                installation_id=binding.installation_id,
                active_managed_credential_ref=binding.managed_credential_ref,
                local_managed_claim_sources=("discord",),
            ),
        ),
    )
    chatgpt = _translation(settings, "gpt_6_luna", "chatgpt")
    wrong_route = _translation(connected, "deepseek_v4_flash_41", "managed_china")
    invalid = _translation(settings, "gpt_6_luna", "cpu")
    assert await readiness.inspect([managed, connected, chatgpt, wrong_route, invalid]) == [
        ("Translation: connect the selected managed OpenRouter account first.",),
        (),
        ("Translation: sign in to ChatGPT first.",),
        ("Translation: the selected managed route conflicts with the local OpenRouter account.",),
        ("Translation: choose a connection supported by the selected model.",),
    ]
    store.set(CHATGPT_CLIENT_ID_SECRET, "synthetic-client-id")
    assert await readiness.inspect([chatgpt]) == [()]


async def test_http_extension_requires_a_loaded_definition_and_its_own_credential(
    tmp_path: Path, settings: AppSettingsVNext, installed_nano: Path
) -> None:
    directory = tmp_path / "extensions"
    directory.mkdir()
    (directory / "synthetic.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "synthetic",
                "name": "Synthetic translator",
                "url": "http://127.0.0.1:8080/unused",
                "headers": {"Authorization": "Bearer {{secret:token}}"},
                "request": {"body": {"type": "json", "value": {"text": "{{text}}"}}},
                "response": {"type": "text"},
                "secrets": [{"id": "token", "label": "Key"}],
            }
        ),
        encoding="utf-8",
    )
    registry = HttpExtensionRegistry(directory)
    registry.reload()
    readiness = PresetReadiness(
        _Application(tmp_path / "settings.json", HttpExtensionRegistryService(registry)),
        preset_readiness_runtime(),
        lambda: settings,
    )
    missing = _translation(settings, "custom_http", "custom_http", http_extension_id="absent")
    candidate = _translation(settings, "custom_http", "custom_http", http_extension_id="synthetic")
    assert await readiness.inspect([missing, candidate]) == [
        ("Translation: install or repair the selected HTTP translation extension.",),
        ("Translation: add the required credentials for the selected HTTP extension.",),
    ]
    store = EncryptedFileSecretStore(tmp_path / "secrets.json", passphrase=_PASSPHRASE)
    store.set(http_extension_secret_key("synthetic", "token"), "synthetic-extension-key")
    assert await readiness.inspect([candidate]) == [()]


async def test_managed_translation_checks_the_selected_asset_without_loading_weights(
    tmp_path: Path,
    settings: AppSettingsVNext,
    installed_nano: Path,
    readiness: PresetReadiness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = gemma_26b_spec()
    reduced = replace(spec, assets=tuple(replace(asset, size_bytes=1) for asset in spec.assets))
    resolve_gemma_spec = preset_readiness.resolve_gemma_spec

    def resolve_fixture(model_id: str) -> GemmaModelSpec:
        return reduced if model_id == GEMMA_26B_MODEL_ID else resolve_gemma_spec(model_id)

    monkeypatch.setattr(preset_readiness, "resolve_gemma_spec", resolve_fixture)
    candidate = _translation(settings, "managed_gemma_26b", "gpu")
    assert await readiness.inspect([candidate]) == [
        (f"Translation: install model asset {GEMMA_26B_MODEL_ID}.",)
    ]
    install_dir = tmp_path / "models" / reduced.install_dirname
    install_dir.mkdir()
    (install_dir / GEMMA_INSTALLED_MANIFEST_FILENAME).write_text(
        json.dumps(InstalledGemmaManifest.expected(reduced).to_dict()), encoding="utf-8"
    )
    (install_dir / reduced.model_filename).write_bytes(b"!")
    assert await readiness.inspect([candidate]) == [()]


async def test_local_endpoint_can_be_ready_without_a_key_or_a_running_server(
    settings: AppSettingsVNext, installed_nano: Path, readiness: PresetReadiness
) -> None:
    candidate = _translation(settings, "local_llm", "ollama")
    invalid = replace(
        candidate,
        intent=replace(
            candidate.intent,
            local_llm=replace(
                candidate.intent.local_llm, base_url="http://user:fixture@127.0.0.1:11434/v1"
            ),
        ),
    )
    assert await readiness.inspect([candidate, invalid]) == [
        (),
        ("Translation: check the local endpoint, model, and options.",),
    ]


async def test_provisioning_invalid_evidence_rejects_presets_and_language_changes_until_revalidated(
    tmp_path: Path, settings: AppSettingsVNext, installed_nano: Path
) -> None:
    path = tmp_path / "settings.json"
    harness = PresetHarness(path)
    harness.settings.commit_delta(harness.settings.require_committed(), settings)
    manifest = _test_manifest(COHERE_NANO_MODEL_ID)
    weight = _TEST_WEIGHTS.upper()
    modified = replace(
        manifest,
        files=tuple(
            replace(asset, sha256=hashlib.sha256(weight).hexdigest()) for asset in manifest.files
        ),
    )
    owner = LocalASRProvisioningOwner(
        model_root=tmp_path / "models", manifest_loader=lambda _model: modified
    )
    harness.control.preset_readiness = PresetReadiness(
        _Application(path),
        preset_readiness_runtime(provisioning=lambda: owner),
        harness.settings.require_committed,
    )
    try:
        saved = await harness.operation("save", {"slot": 1})
        assert saved["status"] == "applied"
        assert (await harness.presets())["slots"][0]["state"] == "matching"
        checked = await owner.inspect_cpu((COHERE_NANO_MODEL_ID,), verify_checksums=True)
        assert checked.state_for(COHERE_NANO_MODEL_ID).integrity == "invalid"
        before = path.read_bytes()
        inspected = await harness.presets()
        assert inspected["slots"][0]["state"] == "unavailable"
        preset = await harness.operation("apply", {"selector": 1})
        change = LanguageSelectionChange("en", "ja", "en", "ko", "manual", (), ())
        direct = await harness.control.apply_language_candidate(
            change, expected_revision=inspected["revision"]
        )
        assert preset["status"] == direct["status"] == "rejected"
        assert (
            preset["error"]
            == direct["error"]
            == {
                "code": "configuration_unavailable",
                "reasons": [
                    f"{channel}: model asset {COHERE_NANO_MODEL_ID} failed validation; repair or revalidate it."
                    for channel in ("Self", "Peer")
                ],
            }
        )
        assert path.read_bytes() == before and harness.effective == "en"

        for asset in modified.files:
            (installed_nano / asset.relative_path).write_bytes(weight)
        await owner.inspect_cpu((COHERE_NANO_MODEL_ID,), verify_checksums=True)
        ready = await harness.control.validate_preset_candidate(settings)
        assert ready == ()
        await owner.report_model_validation_failure(COHERE_NANO_MODEL_ID, failure_type="fixture")
        assert (await harness.presets())["slots"][0]["state"] == "unavailable"
        await owner.inspect_cpu((COHERE_NANO_MODEL_ID,), verify_checksums=True)
        recovered = await harness.control.apply_language_candidate(
            change, expected_revision=inspected["revision"]
        )
        assert recovered["status"] == "applied" and harness.effective == "ja"
        assert (await harness.operation("apply", {"selector": 1}))["status"] == "applied"
    finally:
        await owner.close()


def _hold_asset_preflight(monkeypatch: pytest.MonkeyPatch) -> tuple[asyncio.Event, asyncio.Event]:
    observed = asyncio.Event()
    proceed = asyncio.Event()
    run = preset_readiness.run_owned_thread_call

    async def after_worker(operation):
        result = await run(operation)
        observed.set()
        await proceed.wait()
        return result

    monkeypatch.setattr(preset_readiness, "run_owned_thread_call", after_worker)
    return observed, proceed


async def test_model_asset_operation_blocks_even_when_installed_files_remain(
    tmp_path: Path,
    settings: AppSettingsVNext,
    installed_nano: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class HeldRemoval:
        async def delete_model(self, model_id: str) -> None:
            assert model_id == COHERE_NANO_MODEL_ID
            started.set()
            await release.wait()

    assets = ModelAssetsApplication(
        provisioning=HeldRemoval,
        gemma=lambda: None,
        locale=lambda: "en",
        model_root=tmp_path / "models",
    )
    readiness = PresetReadiness(
        _Application(tmp_path / "settings.json"),
        preset_readiness_runtime(model_assets=assets.readiness_snapshot),
        lambda: settings,
    )
    observed, proceed = _hold_asset_preflight(monkeypatch)
    checking = asyncio.create_task(readiness.inspect([settings]))
    removal = None
    try:
        await asyncio.wait_for(observed.wait(), timeout=5)
        removal = asyncio.create_task(assets.delete(COHERE_NANO_MODEL_ID))
        await asyncio.wait_for(started.wait(), timeout=5)
        proceed.set()
        expected = [
            tuple(
                f"{channel}: wait for the operation on model asset {COHERE_NANO_MODEL_ID} to finish."
                for channel in ("Self", "Peer")
            )
        ]
        assert await checking == expected
        assert await readiness.inspect([settings]) == expected
    finally:
        proceed.set()
        release.set()
        await checking
        if removal is not None:
            await removal
    assert await readiness.inspect([settings]) == [()]


@pytest.mark.parametrize(
    ("action", "transition"),
    [("preset", "delete"), ("language", "delete"), ("preset", "invalid"), ("preset", "unrelated")],
)
async def test_asset_change_after_preflight_observation_is_checked_before_commit(
    action: str,
    transition: str,
    tmp_path: Path,
    settings: AppSettingsVNext,
    installed_nano: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings.json"
    harness = PresetHarness(path)
    harness.settings.commit_delta(harness.settings.require_committed(), settings)
    owner = LocalASRProvisioningOwner(
        model_root=tmp_path / "models", manifest_loader=_test_manifest
    )
    assets = ModelAssetsApplication(
        provisioning=lambda: owner,
        gemma=lambda: None,
        locale=lambda: "en",
        model_root=tmp_path / "models",
    )
    monkeypatch.setattr(harness, "delete_model_asset", assets.delete, raising=False)
    harness.control.preset_readiness = PresetReadiness(
        _Application(path),
        preset_readiness_runtime(
            provisioning=lambda: owner, model_assets=assets.readiness_snapshot
        ),
        harness.settings.require_committed,
    )
    try:
        harness.change_language("ja")
        assert (await harness.operation("save", {"slot": 1}))["status"] == "applied"
        harness.change_language("en")
        inspected = await harness.presets()
        assert inspected["slots"][0]["state"] == "modified"
        revision = inspected["revision"]
        before = path.read_bytes()

        async def select():
            if action == "preset":
                return await harness.operation("apply", {"selector": 1}, revision=revision)
            change = LanguageSelectionChange("en", "ja", "en", "ko", "manual", (), ())
            return await harness.control.apply_language_candidate(
                change, expected_revision=revision
            )

        observed, proceed = _hold_asset_preflight(monkeypatch)
        applying = asyncio.create_task(select())
        try:
            await asyncio.wait_for(observed.wait(), timeout=5)
            if transition == "delete":
                submitted = await harness.control.submit(
                    "models.delete",
                    {"model_id": COHERE_NANO_MODEL_ID},
                    request_id="delete-ready-model",
                )
                deleted = await harness.control.wait(submitted["operation_id"], timeout=5)
                assert deleted["terminal"] and deleted["status"] == "applied"
                assert deleted["asset"]["status"] == "missing"
                assert not installed_nano.exists() and not assets.busy
                problem = f"install model asset {COHERE_NANO_MODEL_ID}."
            elif transition == "invalid":
                await owner.report_model_validation_failure(
                    COHERE_NANO_MODEL_ID, failure_type="fixture"
                )
                problem = f"model asset {COHERE_NANO_MODEL_ID} failed validation; repair or revalidate it."
            else:
                await owner.report_model_validation_failure(GIGAAM_MODEL_ID, failure_type="fixture")
                problem = None
        finally:
            proceed.set()
            result = await applying

        if problem is not None:
            assert result["status"] == "rejected"
            assert result["error"] == {
                "code": "configuration_unavailable",
                "reasons": [f"{label}: {problem}" for label in ("Self", "Peer")],
            }
            assert result["revision"] == revision
            assert path.read_bytes() == before and harness.effective == "en"
            if transition == "delete":
                _install_model(tmp_path, COHERE_NANO_MODEL_ID)
            await owner.inspect_cpu((COHERE_NANO_MODEL_ID,))
            result = await select()
        assert result["status"] == "applied"
        assert harness.settings.require_committed().intent.languages.target_language == "ja"
        assert harness.effective == "ja"
    finally:
        await owner.close()


async def test_inactive_recognition_rejects_custom_extra_and_soniox_options(
    settings: AppSettingsVNext,
    installed_nano: Path,
    readiness: PresetReadiness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(
                settings.intent.stt,
                provider="custom_offline",
                custom=replace(
                    settings.intent.stt.custom,
                    endpoint="http://localhost:52121",
                    extra={"engine_options": [{"example": "fixture"}]},
                ),
            ),
        ),
    )
    invalid_custom = replace(
        custom,
        intent=replace(
            custom.intent,
            stt=replace(
                custom.intent.stt,
                custom=replace(custom.intent.stt.custom, extra={"file": "fixture"}),
            ),
        ),
    )
    invalid_peer = replace(
        custom,
        intent=replace(
            custom.intent,
            stt=replace(
                custom.intent.stt,
                custom=replace(
                    custom.intent.stt.custom, extra={"turn_detection": {"type": "server_vad"}}
                ),
            ),
            peer_stt=replace(settings.intent.peer_stt, provider="custom_realtime"),
        ),
    )
    monkeypatch.setenv("SONIOX_API_KEY", "synthetic-soniox-key")
    soniox = replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(
                settings.intent.stt,
                provider="soniox",
                soniox=replace(settings.intent.stt.soniox, endpoint=""),
            ),
        ),
    )
    invalid_soniox = [
        replace(
            soniox,
            intent=replace(
                soniox.intent,
                stt=replace(soniox.intent.stt, soniox=replace(soniox.intent.stt.soniox, **changes)),
            ),
        )
        for changes in ({"keepalive_interval_s": 0}, {"trailing_silence_ms": -1})
    ]
    assert await readiness.inspect(
        [invalid_custom, invalid_peer, *invalid_soniox, custom, soniox]
    ) == [
        ("Self: configure valid Custom recognition options.",),
        ("Peer Custom realtime recognition requires turn_detection=null.",),
        ("Self: Soniox keepalive_interval_s must be > 0.",),
        ("Self: Soniox trailing_silence_ms must be >= 0.",),
        (),
        (),
    ]


def _endpoints(
    settings: AppSettingsVNext, *, custom: str, soniox: str, local: str
) -> AppSettingsVNext:
    return replace(
        settings,
        intent=replace(
            settings.intent,
            stt=replace(
                settings.intent.stt,
                custom=replace(settings.intent.stt.custom, endpoint=custom),
                soniox=replace(settings.intent.stt.soniox, endpoint=soniox),
            ),
            local_llm=replace(settings.intent.local_llm, base_url=local),
        ),
    )


async def test_presets_do_not_redirect_existing_keys_even_for_dormant_endpoints(
    tmp_path: Path,
    settings: AppSettingsVNext,
    installed_nano: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings.json"
    harness = PresetHarness(path)
    preset = _endpoints(
        settings,
        custom="http://localhost:52121/recognize",
        soniox="ws://localhost:52122/recognize",
        local="http://localhost:52123/v1",
    )
    preset = _translation(preset, "local_llm", "ollama")
    preset = replace(
        preset,
        intent=replace(preset.intent, stt=replace(preset.intent.stt, provider="custom_offline")),
    )
    harness.settings.commit_delta(harness.settings.require_committed(), preset)
    harness.control.preset_readiness = PresetReadiness(
        _Application(path), preset_readiness_runtime(), harness.settings.require_committed
    )
    assert (await harness.operation("save", {"slot": 1}))["status"] == "applied"
    store = EncryptedFileSecretStore(tmp_path / "secrets.json", passphrase=_PASSPHRASE)
    store.set("custom_stt_api_key", "synthetic-custom-key")
    store.set("local_llm_api_key", "synthetic-local-key")
    monkeypatch.setenv("SONIOX_API_KEY", "synthetic-soniox-key")
    canonical = harness.settings.require_committed()
    same_origin = _endpoints(
        canonical,
        custom="http://LOCALHOST:52121/another-path",
        soniox="ws://LOCALHOST:52122/another-path",
        local="http://LOCALHOST:52123/another-path",
    )
    assert await harness.control.validate_preset_candidate(same_origin) == ()

    other_origin = _endpoints(
        canonical,
        custom="http://localhost:52131",
        soniox="ws://localhost:52132",
        local="http://localhost:52133/v1",
    )
    other_origin = _translation(other_origin, "index_translate_35b", "public_api")
    other_origin = replace(
        other_origin,
        intent=replace(
            other_origin.intent,
            stt=replace(other_origin.intent.stt, provider="local_cohere_nano"),
        ),
    )
    harness.settings.commit_delta(canonical, other_origin)
    before = path.read_bytes()
    secrets_before = store.path.read_bytes()
    rejected = await harness.operation("apply", {"selector": 1})
    assert rejected["status"] == "rejected"
    assert rejected["error"] == {
        "code": "configuration_unavailable",
        "reasons": [
            f"{route}: reconnect or reconfigure the credential before changing endpoint origin."
            for route in ("Custom recognition", "Soniox recognition", "Local translation")
        ],
    }
    assert path.read_bytes() == before
    assert store.path.read_bytes() == secrets_before
    store.delete("custom_stt_api_key")
    store.delete("local_llm_api_key")
    monkeypatch.delenv("SONIOX_API_KEY")
    assert (await harness.operation("apply", {"selector": 1}))["status"] == "applied"
    updated = harness.settings.require_committed().intent
    assert updated.stt.custom.endpoint == preset.intent.stt.custom.endpoint
    assert updated.stt.soniox.endpoint == preset.intent.stt.soniox.endpoint
    assert updated.local_llm.base_url == preset.intent.local_llm.base_url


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
    for command in [[("set_self_target", "ja")], [("toggle_translation", True)]]:
        denied = await h.execute([("toggle_captions", True)], command)
        assert denied["status"] == "rejected" and denied["reason"] == "configuration_unavailable"
        assert any(
            "HTTP translation extension" in s
            for s in denied["occurrences"][1]["preflight_error"]["reasons"]
        )
        assert not h.activations
    h.control.pipeline.translation_runtime_configuration = None
    listen = (
        [
            (
                "toggle_all",
                {"talk": "keep", "listen": True, "translation": "keep", "captions": "keep"},
            )
        ]
        if all_patch
        else [("toggle_listen", True)]
    )
    r = await h.execute(listen, STATUS)
    assert r["status"] == "applied" and h.activations == [("listen", True)]
    controls = r["occurrences"][1]["observation"]["controls"]
    assert (
        controls["listen"]["effective"]
        and not controls["translation"]["desired"]
        and not controls["translation"]["effective"]
    )
