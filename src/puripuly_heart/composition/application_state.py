from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.services.desktop_overlay_application import (
    DesktopOverlayApplicationOwner,
)
from puripuly_heart.app.services.overlay.overlay_calibration_application import (
    OverlayCalibrationApplicationOwner,
)
from puripuly_heart.app.wiring.wiring_audio_test import AudioTestRuntime
from puripuly_heart.app.wiring.wiring_managed_account import ManagedAccountComponents
from puripuly_heart.app.wiring.wiring_runtime_pipeline import RuntimePipelineHandle
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.voice_routing import uses_direct_voice


@dataclass(slots=True)
class ApplicationUiStateAdapter:
    config_path: Path
    settings: SettingsOwner
    pipeline: RuntimePipelineHandle
    desktop_overlay: DesktopOverlayApplicationOwner
    managed: ManagedAccountComponents
    calibration: OverlayCalibrationApplicationOwner
    audio_test: Callable[[], AudioTestRuntime | None]
    translation_provider_bound: Callable[[AppSettingsVNext], bool]

    @property
    def compatibility_settings(self) -> AppSettingsVNext | None:
        return self.settings.canonical

    @property
    def translation_enabled(self) -> bool:
        owner = self.pipeline.translation_runtime_configuration
        return owner.snapshot().value.translation_enabled if owner is not None else False

    @property
    def translation_runtime_ready(self) -> bool | None:
        if uses_direct_voice(self.settings.canonical, "self"):
            voice = self.pipeline.direct_voice
            status = voice.credential_status() if voice is not None else "unknown"
            return None if status == "unknown" else status == "available"
        runtime = self.pipeline.llm_runtime
        if runtime is None:
            return None
        current = self.settings.committed_settings
        return current is not None and self.translation_provider_bound(current)

    @property
    def stt_state(self) -> object | None:
        projection = self.pipeline.stt_sessions
        return projection.state("self") if projection is not None else None

    @property
    def peer_translation_eula_accepted(self) -> bool | None:
        settings = self.settings.canonical
        return bool(settings.state.peer_translation.eula_accepted) if settings is not None else None

    @property
    def audio_test_active(self) -> bool:
        audio_test = self.audio_test()
        return audio_test.active if audio_test is not None else False

    @property
    def provider_name(self) -> str | None:
        settings = self.settings.canonical
        if settings is None:
            return None
        from puripuly_heart.app.wiring.wiring_provider_runtime_policy import (
            provider_llm_for_translation,
        )

        return provider_llm_for_translation(
            settings.intent.translation.model,
            settings.intent.translation.connection,
        )

    @property
    def overlay_target(self) -> str | None:
        settings = self.settings.canonical
        return str(settings.intent.overlay.target) if settings is not None else None

    @property
    def desktop_overlay_captions_locked(self) -> bool:
        return self.desktop_overlay.captions_locked

    @property
    def overlay_calibration(self) -> object:
        return self.calibration.current
