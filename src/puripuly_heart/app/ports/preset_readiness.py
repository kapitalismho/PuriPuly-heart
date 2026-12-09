from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from puripuly_heart.config.resolved import (
    ResolvedCredentialRequirement,
    ResolvedLLMTarget,
    ResolvedSTTConfig,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, SecretsIntent
from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRModelProvisioningState


class PresetSecretReader(Protocol):
    def get(self, key: str) -> str | None: ...


@dataclass(frozen=True, slots=True)
class ModelAssetReadinessSnapshot:
    invalid_model_ids: frozenset[str] = frozenset()
    in_progress_model_ids: frozenset[str] = frozenset()
    missing_model_ids: frozenset[str] = frozenset()
    asset_generations: Mapping[str, int] = field(default_factory=dict)
    provisioning_models: Mapping[str, LocalASRModelProvisioningState] = field(default_factory=dict)


class PresetReadinessRuntime(Protocol):
    def asset_snapshot(self) -> ModelAssetReadinessSnapshot: ...

    def validate_soniox(self, config: ResolvedSTTConfig) -> None: ...

    def local_translation_endpoint(self, base_url: str) -> str: ...

    def resolve_self_stt(self, settings: AppSettingsVNext) -> ResolvedSTTConfig: ...

    def resolve_peer_stt(self, settings: AppSettingsVNext) -> ResolvedSTTConfig: ...

    def resolve_translation(self, settings: AppSettingsVNext) -> ResolvedLLMTarget: ...

    def read_secret_snapshot(
        self, settings: SecretsIntent, *, config_path: Path
    ) -> Callable[[str], str | None]: ...

    def managed_credential_available(
        self,
        settings: AppSettingsVNext,
        credential: ResolvedCredentialRequirement,
        *,
        secrets: PresetSecretReader,
    ) -> bool: ...

    def validate_local_translation(
        self, settings: AppSettingsVNext, target: ResolvedLLMTarget
    ) -> None: ...
