from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Protocol, cast
from urllib.parse import urlsplit

from puripuly_heart.app.ports.client_messages import (
    Message,
    Need,
    UnavailableReason,
    message,
)
from puripuly_heart.app.ports.preset_readiness import (
    ModelAssetReadinessSnapshot,
    PresetReadinessRuntime,
)
from puripuly_heart.app.ports.settings_secrets import SettingsSecretKey
from puripuly_heart.app.ports.ui_application import UiApplicationState
from puripuly_heart.app.services.local_asr.local_asr_selection import (
    required_local_asr_model_ids,
    resolve_local_asr_selection,
)
from puripuly_heart.app.services.model_assets_catalog import model_asset_choices
from puripuly_heart.config.alibaba_connection import alibaba_credential_sources
from puripuly_heart.config.resolved import CREDENTIAL_SOURCE_MANAGED, ResolvedSTTConfig
from puripuly_heart.config.runtime_resolution import (
    CREDENTIAL_REF_CHATGPT_OAUTH,
    CREDENTIAL_REF_DEEPGRAM_STT,
    CREDENTIAL_REF_DEEPSEEK_BYOK,
    CREDENTIAL_REF_ELEVENLABS_SCRIBE_STT,
    CREDENTIAL_REF_GEMINI_API_KEY,
    CREDENTIAL_REF_OPENAI_BYOK,
    CREDENTIAL_REF_OPENROUTER_BYOK,
    CREDENTIAL_REF_QWEN_BEIJING,
    CREDENTIAL_REF_QWEN_SINGAPORE,
    CREDENTIAL_REF_SONIOX_STT,
    MANAGED_GEMMA_26B_MODEL,
    MANAGED_GEMMA_MODEL,
    PROVIDER_CUSTOM_HTTP,
    PROVIDER_LOCAL_LLM,
    PROVIDER_MANAGED_GEMMA,
    SONIOX_STT_DEFAULT_ENDPOINT,
    STT_CUSTOM_PROVIDERS,
    STT_PROVIDER_DEEPGRAM,
    STT_PROVIDER_ELEVENLABS_SCRIBE,
    STT_PROVIDER_GEMINI_TRANSCRIBE,
    STT_PROVIDER_LOCAL_QWEN_GPU,
    STT_PROVIDER_QWEN_AUDIO,
    STT_PROVIDER_ROLLING_FREE,
    STT_PROVIDER_SONIOX,
    TRANSLATION_CONNECTIONS_BY_MODEL,
    TranslationModelName,
    stt_supports_auto_language_detection,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, SecretsIntent
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
from puripuly_heart.config.voice_routing import uses_direct_voice
from puripuly_heart.core.chatgpt.session import (
    CHATGPT_CLIENT_ID_SECRET,
    CHATGPT_REFRESH_TOKEN_SECRET,
)
from puripuly_heart.core.http_extensions import HttpExtensionRegistrySnapshot
from puripuly_heart.core.http_extensions.keys import http_extension_secret_key
from puripuly_heart.core.language import (
    gemini_transcribe_language_hint,
    get_language_info,
    is_deepgram_supported,
    is_qwen3_asr_supported,
    is_qwen_audio_asr_supported,
)
from puripuly_heart.core.local_asr.local_stt_assets import (
    inspect_local_stt_install_state,
    load_local_stt_asset_manifest,
)
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.local_translation.assets import (
    GEMMA_26B_MODEL_ID,
    GEMMA_MODEL_ID,
    inspect_gemma_install,
    resolve_gemma_spec,
)
from puripuly_heart.core.openrouter.openrouter_credentials import (
    OPENROUTER_BYOK_API_KEY_ENV,
    OPENROUTER_BYOK_API_KEY_SECRET,
)
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.stt.backend import PermanentSTTScopedSessionError
from puripuly_heart.core.stt.custom import (
    CUSTOM_STT_MODE_REALTIME,
    normalize_custom_stt_extra,
    resolve_openai_realtime_url,
    resolve_openai_transcription_url,
    validate_peer_custom_stt_configuration,
)

_ASR_CREDENTIALS = {
    STT_PROVIDER_DEEPGRAM: CREDENTIAL_REF_DEEPGRAM_STT,
    STT_PROVIDER_ELEVENLABS_SCRIBE: CREDENTIAL_REF_ELEVENLABS_SCRIBE_STT,
    STT_PROVIDER_GEMINI_TRANSCRIBE: CREDENTIAL_REF_GEMINI_API_KEY,
}
_CREDENTIALS = {
    CREDENTIAL_REF_DEEPGRAM_STT: (SettingsSecretKey.DEEPGRAM_API_KEY, "DEEPGRAM_API_KEY"),
    CREDENTIAL_REF_DEEPSEEK_BYOK: (SettingsSecretKey.DEEPSEEK_API_KEY, "DEEPSEEK_API_KEY"),
    CREDENTIAL_REF_ELEVENLABS_SCRIBE_STT: (
        SettingsSecretKey.ELEVENLABS_SCRIBE_API_KEY,
        "ELEVENLABS_API_KEY",
    ),
    CREDENTIAL_REF_GEMINI_API_KEY: (SettingsSecretKey.GEMINI_API_KEY, "GEMINI_API_KEY"),
    CREDENTIAL_REF_OPENAI_BYOK: (SettingsSecretKey.OPENAI_API_KEY, "OPENAI_API_KEY"),
    CREDENTIAL_REF_OPENROUTER_BYOK: (OPENROUTER_BYOK_API_KEY_SECRET, OPENROUTER_BYOK_API_KEY_ENV),
    CREDENTIAL_REF_SONIOX_STT: (SettingsSecretKey.SONIOX_API_KEY, "SONIOX_API_KEY"),
}
_GEMMA_ASSETS = {MANAGED_GEMMA_MODEL: GEMMA_MODEL_ID, MANAGED_GEMMA_26B_MODEL: GEMMA_26B_MODEL_ID}
_CREDENTIAL_NEEDS = {
    **{
        reference: Need("credential", getattr(key, "value", key))
        for reference, (key, _env) in _CREDENTIALS.items()
    },
    CREDENTIAL_REF_CHATGPT_OAUTH: Need("account", "chatgpt"),
    CREDENTIAL_REF_QWEN_BEIJING: Need("credential", "alibaba_api_key_beijing"),
    CREDENTIAL_REF_QWEN_SINGAPORE: Need("credential", "alibaba_api_key_singapore"),
}
_SCOPES = {
    "Self": "self",
    "Peer": "peer",
    "Translation": "translation",
    "Self source": "self_source",
    "Peer source": "peer_source",
    "Self primary target": "self_target",
    "Self secondary target": "self_secondary_target",
    "Peer target": "peer_target",
    "Custom recognition": "custom_recognition",
    "Soniox recognition": "soniox_recognition",
    "Local translation": "local_translation",
}

_AssetProbe = Callable[[str, str], UnavailableReason | None]


@lru_cache(maxsize=1)
def _model_names() -> dict[str, str]:
    return {choice.model_id: choice.name for choice in model_asset_choices()}


def _reason(
    code: str,
    text: str,
    *,
    scope: str | None = None,
    provider: str | Message | None = None,
    model: str | None = None,
    needs: Need | None = None,
) -> UnavailableReason:
    values: dict[str, str | Message] = {}
    if scope is not None:
        values["scope"] = message(f"availability.scope.{_SCOPES[scope]}")
    if provider is not None:
        values["provider"] = (
            provider if isinstance(provider, Message) else message(f"provider.{provider}")
        )
    if model is not None:
        values["model"] = _model_names().get(model, model)
    return UnavailableReason(Message(f"availability.{code}", values), text, needs)


class _ReadinessApplication(Protocol):
    def state(self) -> UiApplicationState: ...

    def http_extension_registry(self) -> object | None: ...


@dataclass(frozen=True, slots=True)
class PresetReadiness:
    application: _ReadinessApplication
    runtime: PresetReadinessRuntime
    current_settings: Callable[[], AppSettingsVNext]

    async def inspect(
        self, candidates: Sequence[AppSettingsVNext], *, resources: frozenset[str] | None = None
    ) -> list[tuple[UnavailableReason, ...]]:
        return await self.inspect_scopes(tuple((candidate, resources) for candidate in candidates))

    async def inspect_scopes(
        self,
        scopes: Sequence[tuple[AppSettingsVNext, frozenset[str] | None]],
        *,
        doubted: frozenset[str] = frozenset(),
    ) -> list[tuple[UnavailableReason, ...]]:
        if not scopes:
            return []
        registry = self.application.http_extension_registry()
        extensions = getattr(registry, "snapshot", None)
        evidence = _Evidence(
            current=self.current_settings(),
            asset_snapshot=self.runtime.asset_snapshot(),
            config_path=self.application.state().config_path,
            extensions=(
                extensions if isinstance(extensions, HttpExtensionRegistrySnapshot) else None
            ),
            runtime=self.runtime,
            doubted=doubted,
        )
        inspected = await run_owned_thread_call(
            lambda: [
                _inspect_candidate(candidate, evidence, resources)
                for candidate, resources in scopes
            ]
        )
        if not any(assets for reasons, assets in inspected if not reasons):
            return [reasons for reasons, _ in inspected]
        latest = self.runtime.asset_snapshot()
        return [
            reasons
            or tuple(
                reason
                for label, model_id in assets
                if (
                    reason := _asset_change_problem(
                        evidence.asset_snapshot, latest, label, model_id
                    )
                )
            )
            for reasons, assets in inspected
        ]


class _SecretReadUnknown(RuntimeError):
    pass


@dataclass(slots=True, repr=False)
class _SecretEvidence:
    settings: SecretsIntent
    config_path: Path
    getenv: Callable[[str], str | None]
    runtime: PresetReadinessRuntime
    doubted: frozenset[str]
    _reader: Callable[[str], str | None] | None = None
    _reader_failed: bool = False
    _values: dict[str, str | None | _SecretReadUnknown] = field(default_factory=dict)

    def get(self, key: str) -> str | None:
        if key not in self._values:
            self._values[key] = self._read(key)
        value = self._values[key]
        if isinstance(value, _SecretReadUnknown):
            raise _SecretReadUnknown
        return value

    def _read(self, key: str) -> str | None | _SecretReadUnknown:
        if self._reader_failed:
            return _SecretReadUnknown()
        if self._reader is None:
            try:
                self._reader = self.runtime.read_secret_snapshot(
                    self.settings, config_path=self.config_path
                )
            except Exception:
                self._reader_failed = True
                return _SecretReadUnknown()
        try:
            return self._reader(key)
        except Exception:
            return _SecretReadUnknown()

    def has_credential(self, reference: str) -> bool:
        if _CREDENTIAL_NEEDS[reference].id in self.doubted:
            return False
        if reference == CREDENTIAL_REF_CHATGPT_OAUTH:
            return self._present(CHATGPT_REFRESH_TOKEN_SECRET) and self._present(
                CHATGPT_CLIENT_ID_SECRET
            )
        if reference in (CREDENTIAL_REF_QWEN_BEIJING, CREDENTIAL_REF_QWEN_SINGAPORE):
            region = "beijing" if reference == CREDENTIAL_REF_QWEN_BEIJING else "singapore"
            key, legacy_keys, env_vars = alibaba_credential_sources(region)
        else:
            key, env = _CREDENTIALS[reference]
            legacy_keys = (
                ("gemini_transcribe_api_key",) if reference == CREDENTIAL_REF_GEMINI_API_KEY else ()
            )
            env_vars = (env,)
        return (
            self._present(key)
            or any(self._present(legacy) for legacy in legacy_keys)
            or any((self.getenv(env) or "").strip() for env in env_vars)
        )

    def _present(self, key: str) -> bool:
        return bool((self.get(key) or "").strip())


@dataclass(slots=True, repr=False)
class _Evidence:
    current: AppSettingsVNext
    asset_snapshot: ModelAssetReadinessSnapshot
    config_path: Path
    extensions: HttpExtensionRegistrySnapshot | None
    runtime: PresetReadinessRuntime
    doubted: frozenset[str] = frozenset()
    _asset_status: dict[str, str] = field(default_factory=dict)
    _secret_stores: dict[SecretsIntent, _SecretEvidence] = field(default_factory=dict)
    _environment: dict[str, str | None] = field(default_factory=dict)

    def getenv(self, key: str) -> str | None:
        if key not in self._environment:
            self._environment[key] = os.getenv(key)
        return self._environment[key]

    def secrets(self, settings: SecretsIntent) -> _SecretEvidence:
        if settings not in self._secret_stores:
            self._secret_stores[settings] = _SecretEvidence(
                settings, self.config_path, self.getenv, self.runtime, self.doubted
            )
        return self._secret_stores[settings]

    def asset_problem(self, owner: str, model_id: str) -> UnavailableReason | None:
        if problem := _recorded_asset_problem(self.asset_snapshot, owner, model_id):
            return problem
        if model_id not in self._asset_status:
            try:
                if model_id in _GEMMA_ASSETS.values():
                    status = inspect_gemma_install(
                        spec=resolve_gemma_spec(model_id), verify_checksums=False
                    ).status
                else:
                    manifest = load_local_stt_asset_manifest(model_id)
                    status = inspect_local_stt_install_state(
                        manifest=manifest, verify_checksums=False
                    ).status
            except OSError, ValueError:
                status = "unknown"
            self._asset_status[model_id] = status
        status = self._asset_status[model_id]
        if status == "ready":
            return None
        if status == "missing":
            return _missing_asset(owner, model_id)
        if status == "invalid":
            return _reason(
                "asset_invalid",
                f"{owner}: model asset {model_id} is invalid or unreadable.",
                scope=owner,
                model=model_id,
                needs=Need("model", model_id),
            )
        return _reason(
            "asset_unchecked",
            f"{owner}: could not check model asset {model_id}.",
            scope=owner,
            model=model_id,
        )


def _missing_asset(owner: str, model_id: str) -> UnavailableReason:
    return _reason(
        "asset_missing",
        f"{owner}: install model asset {model_id}.",
        scope=owner,
        model=model_id,
        needs=Need("model", model_id),
    )


def _recorded_asset_problem(
    snapshot: ModelAssetReadinessSnapshot, label: str, model_id: str
) -> UnavailableReason | None:
    if model_id in snapshot.in_progress_model_ids:
        return _reason(
            "asset_busy",
            f"{label}: wait for the operation on model asset {model_id} to finish.",
            scope=label,
            model=model_id,
        )
    if model_id in snapshot.invalid_model_ids:
        return _reason(
            "asset_invalid",
            f"{label}: model asset {model_id} failed validation; repair or revalidate it.",
            scope=label,
            model=model_id,
            needs=Need("model", model_id),
        )
    return None


def _asset_change_problem(
    initial: ModelAssetReadinessSnapshot,
    latest: ModelAssetReadinessSnapshot,
    label: str,
    model_id: str,
) -> UnavailableReason | None:
    if problem := _recorded_asset_problem(latest, label, model_id):
        return problem
    old_model = initial.provisioning_models.get(model_id)
    new_model = latest.provisioning_models.get(model_id)
    operation_changed = initial.asset_generations.get(model_id) != latest.asset_generations.get(
        model_id
    )
    observation_changed = new_model != old_model
    missing = model_id in latest.missing_model_ids and model_id not in initial.missing_model_ids
    if missing or (
        observation_changed and new_model is not None and new_model.integrity == "missing"
    ):
        return _missing_asset(label, model_id)
    if operation_changed or observation_changed:
        return _reason(
            "asset_changed",
            f"{label}: model asset {model_id} changed during the check; try again.",
            scope=label,
            model=model_id,
        )
    return None


def _inspect_candidate(
    settings: AppSettingsVNext, evidence: _Evidence, resources: frozenset[str] | None = None
) -> tuple[tuple[UnavailableReason, ...], list[tuple[str, str]]]:
    languages = settings.intent.languages
    secrets = evidence.secrets(settings.intent.secrets)
    reasons: list[UnavailableReason] = []
    checked_assets: list[tuple[str, str]] = []

    def check_asset(label: str, model_id: str) -> UnavailableReason | None:
        checked_assets.append((label, model_id))
        return evidence.asset_problem(label, model_id)

    if resources is None:
        for label, code, required in (
            ("Self primary target", languages.target_language, True),
            ("Self secondary target", languages.secondary_target_language, False),
            ("Peer target", languages.effective_peer_target, True),
        ):
            if (required or code) and get_language_info(code) is None:
                reasons.append(
                    _reason(
                        "language_unrecognized",
                        f"{label}: choose a recognized language.",
                        scope=label,
                    )
                )

    for label, channel, code, resolve, auto in (
        ("Self", "self", languages.source_language, evidence.runtime.resolve_self_stt, False),
        (
            "Peer",
            "peer",
            languages.effective_peer_source,
            evidence.runtime.resolve_peer_stt,
            languages.peer_source_mode == "auto",
        ),
    ):
        if resources is not None and label not in resources:
            continue
        if get_language_info(code) is None:
            reasons.append(
                _reason(
                    "language_unrecognized",
                    f"{label} source: choose a recognized language.",
                    scope=f"{label} source",
                )
            )
            continue
        if uses_direct_voice(settings, channel):
            if (problem := _direct_voice_reason(label, secrets)) is not None:
                reasons.append(problem)
            continue
        try:
            config = resolve(settings)
        except TypeError, ValueError:
            reasons.append(
                _reason(
                    "recognition_incompatible",
                    f"{label} recognition settings are incompatible.",
                    scope=label,
                )
            )
            continue
        if auto and config.source_mode != "auto":
            reasons.append(
                _reason(
                    "peer_auto_unsupported",
                    "Peer auto detection is not supported by the selected recognition provider(s).",
                )
            )
            continue
        hints = languages.peer_expected_languages if auto else (code,)
        if any(get_language_info(hint) is None for hint in hints):
            reasons.append(
                _reason(
                    "peer_expected_languages",
                    "Peer auto detection: choose recognized expected languages.",
                )
            )
            continue
        reasons.extend(_inspect_recognition(label, config, hints, check_asset, evidence, secrets))

    if resources is None or "Translation" in resources:
        translation_reason = _inspect_translation(settings, check_asset, evidence, secrets)
        if translation_reason is not None:
            reasons.append(translation_reason)
    if resources is None:
        reasons.extend(_inspect_credential_destinations(settings, evidence))
    return tuple(reasons), checked_assets


_EndpointOrigin = tuple[str, str, int]


def _endpoint_origin(endpoint: str, resolve: Callable[[str], str]) -> _EndpointOrigin | None:
    try:
        parts = urlsplit(resolve(endpoint))
        port = parts.port
    except ValueError:
        return None
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    if scheme not in {"http", "https"} or not parts.hostname:
        return None
    return scheme, parts.hostname, port if port is not None else (443 if scheme == "https" else 80)


def _soniox_endpoint(endpoint: str) -> str:
    url = endpoint or SONIOX_STT_DEFAULT_ENDPOINT
    if urlsplit(url).scheme not in {"ws", "wss"}:
        raise ValueError("invalid Soniox endpoint")
    return url


def _inspect_credential_destinations(
    candidate: AppSettingsVNext, evidence: _Evidence
) -> Iterator[UnavailableReason]:
    current = evidence.current.intent
    selected = candidate.intent
    secrets = evidence.secrets(current.secrets)
    for name, key, before, after, resolve in (
        (
            "Custom recognition",
            SettingsSecretKey.CUSTOM_STT_API_KEY,
            current.stt.custom.endpoint,
            selected.stt.custom.endpoint,
            resolve_openai_realtime_url,
        ),
        (
            "Soniox recognition",
            SettingsSecretKey.SONIOX_API_KEY,
            current.stt.soniox.endpoint,
            selected.stt.soniox.endpoint,
            _soniox_endpoint,
        ),
        (
            "Local translation",
            SettingsSecretKey.LOCAL_LLM_API_KEY,
            current.local_llm.base_url,
            selected.local_llm.base_url,
            evidence.runtime.local_translation_endpoint,
        ),
    ):
        if before == after:
            continue
        destination = _endpoint_origin(after, resolve)
        if destination is None or destination == _endpoint_origin(before, resolve):
            continue
        try:
            present = (
                secrets.has_credential(CREDENTIAL_REF_SONIOX_STT)
                if key == SettingsSecretKey.SONIOX_API_KEY
                else bool((secrets.get(key) or "").strip())
            )
        except _SecretReadUnknown:
            yield _reason(
                "credential_destination_unchecked",
                f"{name}: could not check the shared credential before changing endpoint origin.",
                scope=name,
            )
        else:
            if present:
                yield _reason(
                    "credential_destination_changed",
                    f"{name}: reconnect or reconfigure the credential before changing endpoint origin.",
                    scope=name,
                )


def _source_supported(provider: str, code: str) -> bool:
    if provider == STT_PROVIDER_DEEPGRAM:
        return is_deepgram_supported(code)
    if provider == STT_PROVIDER_GEMINI_TRANSCRIBE:
        return gemini_transcribe_language_hint(code) is not None
    if provider == STT_PROVIDER_QWEN_AUDIO:
        return is_qwen_audio_asr_supported(code)
    if provider == STT_PROVIDER_LOCAL_QWEN_GPU:
        return is_qwen3_asr_supported(code)
    return resolve_local_asr_selection(provider, code).supported


def _rolling_reason(
    label: str, config: ResolvedSTTConfig, hints: Sequence[str], secrets: _SecretEvidence
) -> UnavailableReason | None:
    members = config.provider_options["members"]
    assert isinstance(members, tuple)
    eligible = [
        _ASR_CREDENTIALS[member]
        for member in members
        if isinstance(member, str)
        and (config.source_mode != "auto" or stt_supports_auto_language_detection(member))
        and all(_source_supported(member, hint) for hint in hints)
    ]
    if not eligible:
        return _reason(
            "rolling_language_unsupported",
            f"{label}: no enabled rolling recognition provider supports the configured language(s).",
            scope=label,
        )
    unknown = False
    for reference in eligible:
        try:
            if secrets.has_credential(reference):
                return None
        except _SecretReadUnknown:
            unknown = True
    if unknown:
        return _reason(
            "rolling_credential_unchecked",
            f"{label}: could not check credentials for the compatible rolling recognition providers.",
            scope=label,
        )
    needs = [_CREDENTIAL_NEEDS[reference] for reference in eligible]
    return _reason(
        "rolling_credential_missing",
        f"{label}: add a credential for an enabled, compatible rolling recognition provider.",
        scope=label,
        needs=next((need for need in needs if need.id in secrets.doubted), needs[0]),
    )


def _direct_voice_reason(label: str, secrets: _SecretEvidence) -> UnavailableReason | None:
    provider = message(f"settings.voice_translation.{GEMINI_LIVE_TRANSLATE_VOICE_ROUTE}")
    try:
        if secrets.has_credential(CREDENTIAL_REF_GEMINI_API_KEY):
            return None
    except _SecretReadUnknown:
        return _reason(
            "credential_unchecked",
            f"{label}: could not check credentials for {GEMINI_LIVE_TRANSLATE_VOICE_ROUTE}.",
            scope=label,
            provider=provider,
        )
    return _reason(
        "credential_missing",
        f"{label}: add a credential for {GEMINI_LIVE_TRANSLATE_VOICE_ROUTE}.",
        scope=label,
        provider=provider,
        needs=_CREDENTIAL_NEEDS[CREDENTIAL_REF_GEMINI_API_KEY],
    )


def _inspect_recognition(
    label: str,
    config: ResolvedSTTConfig,
    hints: Sequence[str],
    check_asset: _AssetProbe,
    evidence: _Evidence,
    secrets: _SecretEvidence,
) -> tuple[UnavailableReason, ...]:
    provider = config.provider
    if provider == STT_PROVIDER_ROLLING_FREE:
        problem = _rolling_reason(label, config, hints, secrets)
        return (problem,) if problem else ()
    for hint in hints:
        if not _source_supported(provider, hint):
            return (
                _reason(
                    "language_unsupported",
                    f"{label}: {provider} does not support the configured recognition language(s).",
                    scope=label,
                    provider=provider,
                ),
                *_recognition_credential_reasons(label, config, secrets),
            )

    gpu_model = LOCAL_GPU_MODEL_BY_PROVIDER.get(provider)
    required_assets = (
        (gpu_model,) if gpu_model is not None else required_local_asr_model_ids(provider)
    )
    if required_assets:
        return tuple(reason for model in required_assets if (reason := check_asset(label, model)))

    if provider in STT_CUSTOM_PROVIDERS:
        mode = str(config.provider_options["mode"])
        try:
            if config.channel == "peer":
                validate_peer_custom_stt_configuration(
                    mode=mode, extra=config.provider_options["extra"]
                )
        except ValueError:
            return (
                _reason(
                    "custom_peer_turn_detection",
                    "Peer Custom realtime recognition requires turn_detection=null.",
                    needs=Need("server", "custom_stt"),
                ),
            )
        try:
            normalize_custom_stt_extra(config.provider_options["extra"])
        except ValueError:
            return (
                _reason(
                    "custom_options_invalid",
                    f"{label}: configure valid Custom recognition options.",
                    scope=label,
                    needs=Need("server", "custom_stt"),
                ),
            )
        try:
            if mode == CUSTOM_STT_MODE_REALTIME:
                resolve_openai_realtime_url(config.endpoint or "")
            else:
                resolve_openai_transcription_url(config.endpoint or "")
        except ValueError:
            return (
                _reason(
                    "custom_endpoint_invalid",
                    f"{label}: configure a valid Custom recognition endpoint.",
                    scope=label,
                    needs=Need("server", "custom_stt"),
                ),
            )
    elif provider == STT_PROVIDER_SONIOX:
        try:
            evidence.runtime.validate_soniox(config)
        except PermanentSTTScopedSessionError as error:
            return (_reason("soniox_invalid", f"{label}: Soniox {error}.", scope=label),)

    return _recognition_credential_reasons(label, config, secrets)


def _recognition_credential_reasons(
    label: str, config: ResolvedSTTConfig, secrets: _SecretEvidence
) -> tuple[UnavailableReason, ...]:
    provider = config.provider
    try:
        reference = config.credential.reference
        if provider in STT_CUSTOM_PROVIDERS:
            secrets.get(SettingsSecretKey.CUSTOM_STT_API_KEY)
        elif config.credential.required and reference and not secrets.has_credential(reference):
            return (
                _reason(
                    "credential_missing",
                    f"{label}: add a credential for {provider} recognition.",
                    scope=label,
                    provider=provider,
                    needs=_CREDENTIAL_NEEDS.get(reference),
                ),
            )
    except _SecretReadUnknown:
        return (
            _reason(
                "credential_unchecked",
                f"{label}: could not check credentials for {provider} recognition.",
                scope=label,
                provider=provider,
            ),
        )
    return ()


def _inspect_translation(
    settings: AppSettingsVNext,
    check_asset: _AssetProbe,
    evidence: _Evidence,
    secrets: _SecretEvidence,
) -> UnavailableReason | None:
    translation = settings.intent.translation
    allowed_connections = TRANSLATION_CONNECTIONS_BY_MODEL.get(
        cast(TranslationModelName, translation.model), ()
    )
    if translation.connection not in allowed_connections:
        return _reason(
            "connection_unsupported",
            "Translation: choose a connection supported by the selected model.",
            scope="Translation",
            needs=Need("setting", "translation.connection"),
        )
    try:
        target = evidence.runtime.resolve_translation(settings)
    except TypeError, ValueError:
        return _reason(
            "translation_incompatible",
            "Translation settings are incompatible.",
            scope="Translation",
        )
    if target.provider == PROVIDER_MANAGED_GEMMA:
        return check_asset("Translation", _GEMMA_ASSETS[target.model])
    if target.provider == PROVIDER_CUSTOM_HTTP:
        return _extension_reason(translation.http_extension_id, evidence.extensions, secrets)
    if target.provider == PROVIDER_LOCAL_LLM:
        try:
            evidence.runtime.validate_local_translation(settings, target)
        except ValueError:
            return _reason(
                "local_translation_invalid",
                "Translation: check the local endpoint, model, and options.",
                scope="Translation",
                needs=Need("server", "local_llm"),
            )
        try:
            secrets.get(SettingsSecretKey.LOCAL_LLM_API_KEY)
        except _SecretReadUnknown:
            return _reason(
                "local_translation_credential_unchecked",
                "Translation: could not check the local translation credential.",
                scope="Translation",
            )
    credential = target.credential
    try:
        if credential.source == CREDENTIAL_SOURCE_MANAGED:
            if not evidence.runtime.managed_credential_available(
                settings, credential, secrets=secrets
            ):
                return _reason(
                    "managed_account_missing",
                    "Translation: connect the selected managed OpenRouter account first.",
                    scope="Translation",
                    needs=Need("account", "managed"),
                )
        elif (
            credential.required
            and credential.reference
            and not secrets.has_credential(credential.reference)
        ):
            if credential.reference == CREDENTIAL_REF_CHATGPT_OAUTH:
                return _reason(
                    "chatgpt_sign_in",
                    "Translation: sign in to ChatGPT first.",
                    scope="Translation",
                    needs=Need("account", "chatgpt"),
                )
            return _reason(
                "credential_missing",
                f"Translation: add a credential for {target.provider}.",
                scope="Translation",
                provider=target.provider,
                needs=_CREDENTIAL_NEEDS.get(credential.reference),
            )
    except _SecretReadUnknown:
        return _reason(
            "credential_unchecked",
            f"Translation: could not check credentials for {target.provider}.",
            scope="Translation",
            provider=target.provider,
        )
    except ValueError:
        return _reason(
            "managed_route_conflict",
            "Translation: the selected managed route conflicts with the local OpenRouter account.",
            scope="Translation",
            needs=Need("account", "managed"),
        )
    return None


def _extension_reason(
    extension_id: str | None,
    extensions: HttpExtensionRegistrySnapshot | None,
    secrets: _SecretEvidence,
) -> UnavailableReason | None:
    if not extension_id:
        return _reason(
            "extension_unselected",
            "Translation: choose an HTTP translation extension.",
            scope="Translation",
            needs=Need("setting", "translation.http_extension_id"),
        )
    if extensions is None:
        return _reason(
            "extension_unchecked",
            "Translation: could not check the HTTP translation extension registry.",
            scope="Translation",
        )
    loaded = extensions.get(extension_id)
    if loaded is None:
        return _reason(
            "extension_missing",
            "Translation: install or repair the selected HTTP translation extension.",
            scope="Translation",
            needs=Need("extension", extension_id),
        )
    definition = loaded.definition
    try:
        if any(
            not (secrets.get(http_extension_secret_key(definition.id, secret.id)) or "").strip()
            for secret in definition.secrets
        ):
            return _reason(
                "extension_credential_missing",
                "Translation: add the required credentials for the selected HTTP extension.",
                scope="Translation",
                needs=Need("extension", extension_id),
            )
    except _SecretReadUnknown:
        return _reason(
            "extension_credential_unchecked",
            "Translation: could not check credentials for the selected HTTP extension.",
            scope="Translation",
        )
    return None
