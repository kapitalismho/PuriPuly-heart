from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from puripuly_heart.app.ports.preset_readiness import (
    ModelAssetReadinessSnapshot,
    PresetReadinessRuntime,
)
from puripuly_heart.app.wiring.wiring_llm_factory import (
    managed_openrouter_local_credential_available,
    runtime_resolution_input_from_vnext,
)
from puripuly_heart.app.wiring.wiring_secrets_factory import read_secret_snapshot
from puripuly_heart.app.wiring.wiring_stt_factory import (
    resolve_peer_stt_runtime_config,
    resolve_self_stt_runtime_config,
    validate_soniox_runtime_config,
)
from puripuly_heart.config.resolved import ResolvedLLMTarget
from puripuly_heart.config.runtime_resolution import (
    LOCAL_LLM_BACKEND_OLLAMA,
    LOCAL_LLM_DEFAULT_BASE_URL,
    resolve_llm_config,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRProvisioningPort
from puripuly_heart.providers.llm.local_openai import (
    normalize_local_llm_base_url,
    validate_local_llm_configuration,
)


@dataclass(frozen=True, slots=True)
class _PresetReadinessAdapter:
    provisioning: Callable[[], LocalASRProvisioningPort | None]
    model_assets: Callable[[], ModelAssetReadinessSnapshot]

    resolve_self_stt = staticmethod(resolve_self_stt_runtime_config)
    resolve_peer_stt = staticmethod(resolve_peer_stt_runtime_config)
    read_secret_snapshot = staticmethod(read_secret_snapshot)
    managed_credential_available = staticmethod(managed_openrouter_local_credential_available)
    validate_soniox = staticmethod(validate_soniox_runtime_config)

    def asset_snapshot(self) -> ModelAssetReadinessSnapshot:
        catalog = self.model_assets()
        provisioning = self.provisioning()
        if provisioning is None:
            return catalog
        snapshot = provisioning.snapshot
        invalid = set(catalog.invalid_model_ids)
        in_progress = set(catalog.in_progress_model_ids)
        in_progress.update(activity.model_id for activity in snapshot.activities)
        for model in snapshot.models:
            if model.operation == "downloading":
                in_progress.add(model.model_id)
            if model.integrity == "invalid":
                invalid.add(model.model_id)
            elif model.integrity == "ready":
                invalid.discard(model.model_id)
        return replace(
            catalog,
            invalid_model_ids=frozenset(invalid),
            in_progress_model_ids=frozenset(in_progress),
            provisioning_models={model.model_id: model for model in snapshot.models},
        )

    def local_translation_endpoint(self, base_url: str) -> str:
        return normalize_local_llm_base_url(base_url or LOCAL_LLM_DEFAULT_BASE_URL)

    def resolve_translation(self, settings: AppSettingsVNext) -> ResolvedLLMTarget:
        return resolve_llm_config(runtime_resolution_input_from_vnext(settings)).primary

    def validate_local_translation(
        self, settings: AppSettingsVNext, target: ResolvedLLMTarget
    ) -> None:
        local_llm = settings.intent.local_llm
        if local_llm.backend != LOCAL_LLM_BACKEND_OLLAMA:
            raise ValueError("unsupported local translation backend")
        validate_local_llm_configuration(
            base_url=target.base_url or LOCAL_LLM_DEFAULT_BASE_URL,
            model=target.model,
            extra_body=local_llm.extra_body,
        )


def preset_readiness_runtime(
    *,
    provisioning: Callable[[], LocalASRProvisioningPort | None] = lambda: None,
    model_assets: Callable[[], ModelAssetReadinessSnapshot] = ModelAssetReadinessSnapshot,
) -> PresetReadinessRuntime:
    return _PresetReadinessAdapter(provisioning, model_assets)
