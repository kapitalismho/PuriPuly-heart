from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from puripuly_heart.app.services.overlay.overlay_application import OverlayApplicationOwner
from puripuly_heart.app.services.peer_application import (
    PeerApplicationOwner,
    PeerApplicationState,
)
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
from puripuly_heart.core.local_asr.local_asr_provider_runtime import LocalASRProviderRuntimePort


@dataclass(frozen=True, slots=True)
class PeerApplicationSettings:
    intent_enabled: bool
    eula_accepted: bool
    overlay_intent_enabled: bool
    provider_id: str


SettingsProvider = Callable[[], PeerApplicationSettings | None]
RuntimeProvider = Callable[[], LocalASRProviderRuntimePort | None]
OverlayOwnerProvider = Callable[[], OverlayApplicationOwner]
IngressFrozenProvider = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class PeerApplicationStateAdapter:
    settings_provider: SettingsProvider
    runtime_provider: RuntimeProvider
    overlay_owner_provider: OverlayOwnerProvider
    ingress_frozen_provider: IngressFrozenProvider
    direct_voice_ready: Callable[[], bool] | None = None

    def state(
        self,
        settings: PeerApplicationSettings | None = None,
    ) -> PeerApplicationState:
        resolved_settings = settings or self.settings_provider()
        runtime = self.runtime_provider()
        activation_requested = bool(
            resolved_settings is not None
            and PeerApplicationOwner.activation_requested(
                intent_enabled=resolved_settings.intent_enabled,
                eula_accepted=resolved_settings.eula_accepted,
            )
        )
        overlay = self.overlay_owner_provider()
        return PeerApplicationState(
            settings_available=resolved_settings is not None,
            peer_intent_enabled=bool(resolved_settings and resolved_settings.intent_enabled),
            eula_accepted=bool(resolved_settings and resolved_settings.eula_accepted),
            overlay_intent_enabled=bool(
                resolved_settings and resolved_settings.overlay_intent_enabled
            ),
            peer_provider_id=(
                resolved_settings.provider_id if resolved_settings is not None else None
            ),
            runtime_available=runtime is not None,
            peer_provider_available=(
                self.direct_voice_ready is not None and self.direct_voice_ready()
                if resolved_settings is not None
                and resolved_settings.provider_id == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
                else bool(
                    activation_requested
                    and runtime is not None
                    and runtime.snapshot.channel_for("peer").provider_id is not None
                )
            ),
            overlay_state=overlay.snapshot.state,
            ingress_frozen=self.ingress_frozen_provider(),
        )


__all__ = [
    "PeerApplicationSettings",
    "PeerApplicationStateAdapter",
]
