from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from puripuly_heart.app import wiring
from puripuly_heart.app.ports.settings_secrets import SettingsSecretKey
from puripuly_heart.config import runtime_resolution
from puripuly_heart.config.llm_profiles import (
    OPENROUTER_MAIN_SELECTION_ALIASES,
    get_openrouter_llm_profile,
    openrouter_alias_for_fields,
)
from puripuly_heart.config.provider_values import (
    LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS,
    LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS,
    LLMProviderName,
    LocalLLMBackend,
    OpenRouterCredentialSource,
    OpenRouterLLMModel,
    OpenRouterSelectionAlias,
    QwenRegion,
    parse_openrouter_llm_model,
)
from puripuly_heart.config.settings_vnext import serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    TranslationConnection,
    TranslationModel,
    default_translation_connection,
    supported_translation_connections,
)
from puripuly_heart.core.openrouter import openrouter_credentials
from puripuly_heart.core.storage.secrets import (
    EncryptedFileSecretStore,
    InMemorySecretStore,
    KeyringSecretStore,
    mask_secret,
)
from puripuly_heart.providers.llm.local_openai import LocalOpenAICompatibleLLMProvider
from tests.config.settings_migration_fixtures import (
    maximal_v24_settings_fixture,
    serialized_field_paths,
)


def test_luna_supports_chatgpt_plan_first_then_byok_connections() -> None:
    assert TranslationModel.GPT_6_LUNA.value == "gpt_6_luna"
    assert supported_translation_connections(TranslationModel.GPT_6_LUNA) == (
        TranslationConnection.CHATGPT,
        TranslationConnection.OPENROUTER,
        TranslationConnection.OFFICIAL_BYOK,
    )
    assert (
        default_translation_connection(TranslationModel.GPT_6_LUNA) == TranslationConnection.CHATGPT
    )
    assert LLMProviderName.OPENAI.value == "openai"
    assert parse_openrouter_llm_model("openai/gpt-6-luna") == OpenRouterLLMModel.GPT_6_LUNA
    profile = get_openrouter_llm_profile(OpenRouterSelectionAlias.GPT_6_LUNA_BYOK.value)
    assert profile is not None
    assert profile.openrouter_model == OpenRouterLLMModel.GPT_6_LUNA.value
    assert profile.openrouter_source == OpenRouterCredentialSource.BYOK.value
    assert (
        openrouter_alias_for_fields(
            model=OpenRouterLLMModel.GPT_6_LUNA.value,
            source=OpenRouterCredentialSource.MANAGED.value,
        )
        is None
    )


def test_local_llm_enum_values_are_stable() -> None:
    assert LLMProviderName.LOCAL_LLM.value == "local_llm"
    assert TranslationModel.LOCAL_LLM.value == "local_llm"
    assert TranslationConnection.OLLAMA.value == "ollama"
    assert LocalLLMBackend.OLLAMA.value == "ollama"


def test_public_translation_connection_helpers_match_model_matrix() -> None:
    assert supported_translation_connections(TranslationModel.GEMMA4_26B_31B) == (
        TranslationConnection.MANAGED,
        TranslationConnection.OPENROUTER,
        TranslationConnection.OPENROUTER_KOREA,
    )
    assert supported_translation_connections(TranslationModel.DEEPSEEK_V4_FLASH_41) == (
        TranslationConnection.MANAGED,
        TranslationConnection.MANAGED_CHINA,
        TranslationConnection.OPENROUTER,
        TranslationConnection.OFFICIAL_BYOK,
    )
    assert supported_translation_connections(TranslationModel.QWEN_38_FLASH) == (
        TranslationConnection.OFFICIAL_BYOK,
    )
    assert supported_translation_connections(TranslationModel.LOCAL_LLM) == (
        TranslationConnection.OLLAMA,
    )
    assert (
        default_translation_connection(TranslationModel.GEMMA4_26B_31B)
        == TranslationConnection.MANAGED
    )
    assert (
        default_translation_connection(TranslationModel.LOCAL_LLM) == TranslationConnection.OLLAMA
    )


def test_local_llm_extra_body_key_sets_match_provider_constants() -> None:
    from puripuly_heart.providers.llm.local_openai import (
        LOCAL_OPENAI_RESERVED_EXTRA_BODY_KEYS,
        LOCAL_OPENAI_SENSITIVE_EXTRA_BODY_KEYS,
    )

    assert LOCAL_LLM_RESERVED_EXTRA_BODY_KEYS == LOCAL_OPENAI_RESERVED_EXTRA_BODY_KEYS
    assert LOCAL_LLM_SENSITIVE_EXTRA_BODY_KEYS == LOCAL_OPENAI_SENSITIVE_EXTRA_BODY_KEYS


def test_openrouter_alias_for_fields_does_not_expose_deepseek_v4_pro() -> None:
    assert getattr(OpenRouterLLMModel, "DEEPSEEK_V4_PRO", None) is None
    assert getattr(OpenRouterSelectionAlias, "DEEPSEEK_V4_PRO_BYOK", None) is None
    assert (
        openrouter_alias_for_fields(
            model="deepseek/deepseek-v4-pro",
            source=OpenRouterCredentialSource.BYOK.value,
        )
        is None
    )
    assert (
        openrouter_alias_for_fields(
            model="deepseek/deepseek-v4-pro",
            source=OpenRouterCredentialSource.MANAGED.value,
        )
        is None
    )
    assert get_openrouter_llm_profile("deepseek_v4_pro_byok") is None


@pytest.mark.parametrize(
    "alias", ["gemini_flash_byok", "gemini31_flash_lite_byok", "gemini37_flash_byok"]
)
def test_retired_translation_aliases_are_not_selectable(alias: str) -> None:
    assert get_openrouter_llm_profile(alias) is None
    assert alias not in OPENROUTER_MAIN_SELECTION_ALIASES


def test_mask_secret():
    assert mask_secret("sk-123456") == "sk-****"
    assert mask_secret("abc", unmasked_prefix=3) == "***"


def test_keyring_secret_store_delete_propagates_unexpected_backend_exceptions() -> None:
    class PasswordDeleteError(Exception):
        pass

    class BrokenKeyring:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []
            self.errors = type("errors", (), {"PasswordDeleteError": PasswordDeleteError})

        def delete_password(self, service_name: str, key: str) -> None:
            self.calls.append((service_name, key))
            raise RuntimeError("keyring delete failed")

    fake_keyring = BrokenKeyring()

    class FakeKeyringSecretStore(KeyringSecretStore):
        def _keyring(self):
            return fake_keyring

    store = FakeKeyringSecretStore(service_name="test-service")

    with pytest.raises(RuntimeError, match="keyring delete failed"):
        store.delete("local_llm_api_key")

    assert fake_keyring.calls == [("test-service", "local_llm_api_key")]


def test_keyring_secret_store_delete_ignores_password_delete_error() -> None:
    class PasswordDeleteError(Exception):
        pass

    class MissingPasswordKeyring:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, str]] = []
            self.errors = type("errors", (), {"PasswordDeleteError": PasswordDeleteError})

        def delete_password(self, service_name: str, key: str) -> None:
            self.calls.append(("delete", service_name, key))
            raise PasswordDeleteError("password not found")

        def get_password(self, service_name: str, key: str) -> str | None:
            self.calls.append(("get", service_name, key))
            return None

    fake_keyring = MissingPasswordKeyring()

    class FakeKeyringSecretStore(KeyringSecretStore):
        def _keyring(self):
            return fake_keyring

    store = FakeKeyringSecretStore(service_name="test-service")

    store.delete("local_llm_api_key")

    assert fake_keyring.calls == [
        ("delete", "test-service", "local_llm_api_key"),
        ("get", "test-service", "local_llm_api_key"),
    ]


def test_keyring_secret_store_delete_reraises_password_delete_error_when_secret_remains() -> None:
    class PasswordDeleteError(Exception):
        pass

    class StillPresentKeyring:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, str]] = []
            self.errors = type("errors", (), {"PasswordDeleteError": PasswordDeleteError})

        def delete_password(self, service_name: str, key: str) -> None:
            self.calls.append(("delete", service_name, key))
            raise PasswordDeleteError("delete failed")

        def get_password(self, service_name: str, key: str) -> str | None:
            self.calls.append(("get", service_name, key))
            return "still-present"

    fake_keyring = StillPresentKeyring()

    class FakeKeyringSecretStore(KeyringSecretStore):
        def _keyring(self):
            return fake_keyring

    store = FakeKeyringSecretStore(service_name="test-service")

    with pytest.raises(PasswordDeleteError, match="delete failed"):
        store.delete("local_llm_api_key")

    assert fake_keyring.calls == [
        ("delete", "test-service", "local_llm_api_key"),
        ("get", "test-service", "local_llm_api_key"),
    ]


def test_encrypted_file_secret_store_does_not_store_plaintext(tmp_path):
    path = tmp_path / "secrets.json"
    store = EncryptedFileSecretStore(path, passphrase="pw")
    store.set("k", "sk-SECRET")

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "sk-SECRET" not in json.dumps(raw)


@pytest.mark.parametrize(
    "model",
    ["deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-flash-0731"],
)
def test_parse_openrouter_llm_model_rejects_retired_deepseek_40(model: str) -> None:
    with pytest.raises(ValueError):
        parse_openrouter_llm_model(model)


@pytest.mark.parametrize(
    "model",
    [
        "deepseek/deepseek-v4.1-flash",
        "  deepseek/deepseek-v4.1-flash  ",
        "deepseek/deepseek-v4.1-flash-1017",
        "deepseek/deepseek-v4.1-flash-1214",
        OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41,
    ],
)
def test_parse_openrouter_llm_model_upgrades_deepseek_41_snapshot(model: str) -> None:
    parsed = parse_openrouter_llm_model(model)

    assert parsed == OpenRouterLLMModel.DEEPSEEK_V4_FLASH_41
    assert parsed.value == "deepseek/deepseek-v4.1-flash-1214"


@pytest.mark.parametrize(
    "model",
    [
        "google/gemini-3-flash-preview",
        "google/gemini-3.1-flash-lite",
        "google/gemini-3.7-flash",
        "google/gemini-3.8-flash",
    ],
)
def test_parse_openrouter_llm_model_rejects_retired_translation(model: str) -> None:
    with pytest.raises(ValueError):
        parse_openrouter_llm_model(model)


def test_parse_openrouter_llm_model_rejects_unknown_model() -> None:
    with pytest.raises(ValueError):
        parse_openrouter_llm_model("deepseek/deepseek-v4-pro")


REQUIRED_SECRET_KEYS = (
    "gemini_api_key",
    "openrouter_api_key",
    "openrouter_managed_api_key",
    "openrouter_managed_qq_api_key",
    "openrouter_managed_user_id",
    "openrouter_managed_user_installation_id",
    "openai_api_key",
    "deepseek_api_key",
    "deepgram_api_key",
    "elevenlabs_scribe_api_key",
    "soniox_api_key",
    "alibaba_api_key_beijing",
    "alibaba_api_key_singapore",
    "alibaba_api_key",
    "local_llm_api_key",
    "custom_stt_api_key",
    "managed_device_private_key",
    "managed_device_public_key",
    "managed_identity_binding",
)
EXPECTED_SECRET_ENV_LOOKUP_PATHS = (
    {
        "owner": "openrouter_byok_llm",
        "lookup": "openrouter_byok",
        "key": "openrouter_api_key",
        "env_vars": ["OPENROUTER_API_KEY"],
        "legacy_keys": [],
    },
    {
        "owner": "deepseek_llm",
        "lookup": "require_secret",
        "key": "deepseek_api_key",
        "env_vars": ["DEEPSEEK_API_KEY"],
        "legacy_keys": [],
    },
    {
        "owner": "qwen_beijing_llm_stt_peer_stt",
        "lookup": "require_secret_any",
        "key": "alibaba_api_key_beijing",
        "env_vars": ["ALIBABA_API_KEY_BEIJING", "ALIBABA_API_KEY", "DASHSCOPE_API_KEY"],
        "legacy_keys": ["alibaba_api_key"],
    },
    {
        "owner": "qwen_singapore_llm_stt_peer_stt",
        "lookup": "require_secret_any",
        "key": "alibaba_api_key_singapore",
        "env_vars": ["ALIBABA_API_KEY_SINGAPORE", "ALIBABA_API_KEY", "DASHSCOPE_API_KEY"],
        "legacy_keys": ["alibaba_api_key"],
    },
    {
        "owner": "deepgram_stt_peer_stt",
        "lookup": "require_secret",
        "key": "deepgram_api_key",
        "env_vars": ["DEEPGRAM_API_KEY"],
        "legacy_keys": [],
    },
    {
        "owner": "soniox_stt_peer_stt",
        "lookup": "require_secret",
        "key": "soniox_api_key",
        "env_vars": ["SONIOX_API_KEY"],
        "legacy_keys": [],
    },
    {
        "owner": "local_llm_optional",
        "lookup": "optional_secret_store_only",
        "key": "local_llm_api_key",
        "env_vars": [],
        "legacy_keys": [],
        "ignored_env_vars": ["LOCAL_LLM_API_KEY"],
    },
)


def _leaf_values(value: object) -> Iterator[object]:
    if isinstance(value, dict):
        for child in value.values():
            yield from _leaf_values(child)
        return
    if isinstance(value, list):
        for child in value:
            yield from _leaf_values(child)
        return
    yield value


def _clear_entry_env(monkeypatch: pytest.MonkeyPatch, entry: dict[str, Any]) -> None:
    for env_var in [*entry["env_vars"], *entry.get("ignored_env_vars", [])]:
        monkeypatch.delenv(env_var, raising=False)


def _assert_required_secret_env_lookup(
    monkeypatch: pytest.MonkeyPatch,
    entry: dict[str, Any],
) -> None:
    key = entry["key"]
    env_vars = entry["env_vars"]
    assert len(env_vars) == 1
    env_var = env_vars[0]
    _clear_entry_env(monkeypatch, entry)
    monkeypatch.setenv(env_var, "fake-env-secret")

    assert wiring.require_secret(InMemorySecretStore(), key=key, env_var=env_var) == (
        "fake-env-secret"
    )

    store = InMemorySecretStore()
    store.set(key, "fake-store-secret")
    assert wiring.require_secret(store, key=key, env_var=env_var) == "fake-store-secret"


def _assert_required_any_secret_env_lookup(
    monkeypatch: pytest.MonkeyPatch,
    entry: dict[str, Any],
) -> None:
    key = entry["key"]
    env_vars = tuple(entry["env_vars"])
    legacy_keys = tuple(entry["legacy_keys"])

    store = InMemorySecretStore()
    store.set(key, "fake-store-secret")
    for legacy_key in legacy_keys:
        store.set(legacy_key, "fake-legacy-secret")
    for env_var in env_vars:
        monkeypatch.setenv(env_var, f"fake-{env_var}")
    assert (
        wiring.require_secret_any(
            store,
            key=key,
            env_vars=env_vars,
            legacy_keys=legacy_keys,
        )
        == "fake-store-secret"
    )

    legacy_store = InMemorySecretStore()
    for legacy_key in legacy_keys:
        legacy_store.set(legacy_key, "fake-legacy-secret")
    assert (
        wiring.require_secret_any(
            legacy_store,
            key=key,
            env_vars=env_vars,
            legacy_keys=legacy_keys,
        )
        == "fake-legacy-secret"
    )
    assert legacy_store.get(key) == "fake-legacy-secret"

    for selected_env_var in env_vars:
        _clear_entry_env(monkeypatch, entry)
        monkeypatch.setenv(selected_env_var, f"fake-{selected_env_var}")
        assert (
            wiring.require_secret_any(
                InMemorySecretStore(),
                key=key,
                env_vars=env_vars,
                legacy_keys=legacy_keys,
            )
            == f"fake-{selected_env_var}"
        )


def _assert_openrouter_byok_env_lookup(
    monkeypatch: pytest.MonkeyPatch,
    entry: dict[str, Any],
) -> None:
    env_var = entry["env_vars"][0]
    _clear_entry_env(monkeypatch, entry)
    monkeypatch.setenv(env_var, "fake-env-openrouter")

    credential_config = openrouter_credentials.OpenRouterCredentialRuntimeConfig(
        selected_source=OpenRouterCredentialSource.BYOK,
        installation_id="",
    )
    env_resolution = openrouter_credentials.resolve_openrouter_credentials(
        credential_config,
        secrets=InMemorySecretStore(),
    )
    assert env_resolution.api_key == "fake-env-openrouter"

    store = InMemorySecretStore()
    store.set(entry["key"], "fake-store-openrouter")
    store_resolution = openrouter_credentials.resolve_openrouter_credentials(
        credential_config, secrets=store
    )
    assert store_resolution.api_key == "fake-store-openrouter"


def _local_llm_runtime_input() -> runtime_resolution.RuntimeResolutionInput:
    return runtime_resolution.RuntimeResolutionInput(
        translation=runtime_resolution.normalize_translation_runtime_intent(
            model="local_llm",
            connection="ollama",
            concurrency_limit=1,
        ),
        openrouter=runtime_resolution.normalize_openrouter_runtime_intent(
            model="google/gemma-4-26b-a4b-it",
            selected_source=OpenRouterCredentialSource.NONE,
            selection_alias=None,
            routing_mode=None,
            provider_routing=None,
            managed_credential_kind="standard",
            broker_base_url=None,
        ),
        direct=runtime_resolution.DirectProviderRuntimeIntent(
            qwen_38_flash_model="qwen3.8-flash",
            qwen_region=QwenRegion.BEIJING,
            local_llm_backend="openai",
            local_llm_base_url="http://127.0.0.1:11434/v1",
            local_llm_model="llama3.1:8b",
            local_llm_extra_body={},
        ),
    )


def _assert_local_llm_optional_secret_store_only(
    monkeypatch: pytest.MonkeyPatch,
    entry: dict[str, Any],
) -> None:
    runtime_input = _local_llm_runtime_input()

    assert entry["env_vars"] == []
    assert entry["ignored_env_vars"] == ["LOCAL_LLM_API_KEY"]

    monkeypatch.setenv("LOCAL_LLM_API_KEY", "fake-env-local-key")
    empty_store_provider = wiring.create_llm_provider(
        runtime_input,
        secrets=InMemorySecretStore(),
    )
    assert isinstance(empty_store_provider.inner, LocalOpenAICompatibleLLMProvider)
    assert empty_store_provider.inner.api_key == ""

    populated_store = InMemorySecretStore()
    populated_store.set("local_llm_api_key", "fake-store-local-key")
    store_provider = wiring.create_llm_provider(
        runtime_input,
        secrets=populated_store,
    )
    assert isinstance(store_provider.inner, LocalOpenAICompatibleLLMProvider)
    assert store_provider.inner.api_key == "fake-store-local-key"


def test_secret_store_env_lookup_preserves_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = EXPECTED_SECRET_ENV_LOOKUP_PATHS
    for entry in entries:
        _clear_entry_env(monkeypatch, entry)
        lookup = entry["lookup"]
        if lookup == "require_secret":
            _assert_required_secret_env_lookup(monkeypatch, entry)
        elif lookup == "require_secret_any":
            _assert_required_any_secret_env_lookup(monkeypatch, entry)
        elif lookup == "openrouter_byok":
            _assert_openrouter_byok_env_lookup(monkeypatch, entry)
        elif lookup == "optional_secret_store_only":
            _assert_local_llm_optional_secret_store_only(monkeypatch, entry)
        else:  # pragma: no cover - snapshot guard should fail before this branch matters.
            raise AssertionError(f"unknown SecretStore lookup snapshot type: {lookup!r}")


def test_settings_serialization_excludes_secret_store_registry_keys() -> None:
    registry_keys = (
        {key.value for key in SettingsSecretKey}
        | set(REQUIRED_SECRET_KEYS)
        | {"google_api_key", "alibaba_api_key"}
    )
    serialized_settings = (
        serialization.to_dict(AppSettingsVNext()),
        maximal_v24_settings_fixture(),
    )

    for data in serialized_settings:
        paths = set(serialized_field_paths(data))
        forbidden_paths = sorted(
            path
            for path in paths
            if not path.startswith("api_key_verified.")
            and any(part in registry_keys for part in path.split("."))
        )
        string_values = {value for value in _leaf_values(data) if isinstance(value, str)}

        assert forbidden_paths == []
        assert registry_keys.isdisjoint(string_values)
