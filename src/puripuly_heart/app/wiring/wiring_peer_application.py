from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from puripuly_heart.app.adapters.peer_application_state import (
    PeerApplicationSettings,
    PeerApplicationStateAdapter,
)
from puripuly_heart.app.adapters.peer_capture.peer_capture_inventory import (
    PeerCaptureTargetRuntimeEffectsAdapter,
    WindowsLoopbackDeviceInventoryAdapter,
    WindowsProcessCaptureInventoryAdapter,
)
from puripuly_heart.app.ports.settings_view import GeneralSettingsSnapshot
from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.services.capture.peer_capture_target_application import (
    PeerCaptureTargetApplicationOwner,
)
from puripuly_heart.app.services.overlay.overlay_application import OverlayApplicationOwner
from puripuly_heart.app.services.peer_application import (
    PeerApplicationOwner,
    PeerApplicationState,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.voice_routing import DirectVoiceCredentialStatus
from puripuly_heart.core.local_asr.local_asr_provider_runtime import LocalASRProviderRuntimePort
from puripuly_heart.core.messages import TransactionResult
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfigurationPort,
)

from .wiring_stt_factory import build_peer_capture_session_config_from_vnext
from .wiring_translation_runtime_configuration import (
    replace_translation_runtime_effective_flags,
)


@dataclass(frozen=True, slots=True)
class PeerApplicationRuntime:
    state: PeerApplicationStateAdapter
    state_for: Callable[[PeerApplicationSettings | None], PeerApplicationState]
    owner: PeerApplicationOwner
    target: PeerCaptureTargetApplicationOwner


def compose_peer_application(
    *,
    settings_provider: Callable[[], PeerApplicationSettings | None],
    settings_owner: SettingsOwner,
    canonical_settings: Callable[[], AppSettingsVNext],
    peer_intent_sink: Callable[[bool], None],
    overlay_intent_sink: Callable[[bool], None],
    runtime_provider: Callable[[], LocalASRProviderRuntimePort | None],
    translation_runtime_configuration_provider: Callable[
        [],
        TranslationRuntimeConfigurationPort | None,
    ],
    overlay_provider: Callable[[], OverlayApplicationOwner],
    ingress_frozen: Callable[[], bool],
    ensure_local_ready: Callable[[int], Awaitable[bool]],
    clear_cpu_pending: Callable[[], None],
    clear_gpu_pending: Callable[[], None],
    clear_switched_pending: Callable[[], None],
    sync_local_notice: Callable[[], None],
    presentation_changed: Callable[[], None],
    disclosure_sink: Callable[[], None],
    superseded_sink: Callable[[], None],
    localize: Callable[[str], str],
    settings_presentation_sink: Callable[[GeneralSettingsSnapshot], None],
    log_basic: Callable[..., object],
    log_diagnostic: Callable[..., object],
    stop_audio_test: Callable[[], Awaitable[None]],
    translation_demand_sink: Callable[[], Awaitable[None]] | None = None,
    mutation_settled: Callable[[], None] | None = None,
    transaction_result_sink: Callable[[TransactionResult], None] | None = None,
    direct_voice_ready: Callable[[], bool] | None = None,
    retry_direct_voice_credential: Callable[[], DirectVoiceCredentialStatus] | None = None,
) -> PeerApplicationRuntime:
    state = PeerApplicationStateAdapter(
        settings_provider=settings_provider,
        runtime_provider=runtime_provider,
        overlay_owner_provider=overlay_provider,
        ingress_frozen_provider=ingress_frozen,
        direct_voice_ready=direct_voice_ready,
    )

    def require_canonical() -> AppSettingsVNext:
        return canonical_settings()

    def effective_sink(
        peer_translation_enabled: bool,
        integrated_context_enabled: bool,
    ) -> None:
        owner = translation_runtime_configuration_provider()
        if owner is None:
            return
        replace_translation_runtime_effective_flags(
            owner,
            peer_translation_enabled=peer_translation_enabled,
            integrated_context_enabled=integrated_context_enabled,
        )

    owner = PeerApplicationOwner(
        state_provider=state.state,
        config_factory=lambda: build_peer_capture_session_config_from_vnext(require_canonical()),
        peer_intent_sink=peer_intent_sink,
        overlay_intent_sink=overlay_intent_sink,
        ensure_local_ready=ensure_local_ready,
        clear_cpu_pending=clear_cpu_pending,
        clear_gpu_pending=clear_gpu_pending,
        clear_switched_pending=clear_switched_pending,
        sync_local_notice=sync_local_notice,
        presentation_changed=presentation_changed,
        begin_overlay_start=lambda: overlay_provider().begin_start(),
        effective_sink=effective_sink,
        disclosure_sink=disclosure_sink,
        superseded_sink=superseded_sink,
        log_basic=log_basic,
        log_diagnostic=log_diagnostic,
        log_failure=lambda message: log_basic(message, level=logging.ERROR),
        lifecycle_trace_sink=lambda event, fields: overlay_provider().record_lifecycle_trace(
            event,
            **fields,
        ),
        translation_demand_sink=translation_demand_sink,
        mutation_settled=mutation_settled,
        retry_direct_voice_credential=retry_direct_voice_credential,
    )
    target = PeerCaptureTargetApplicationOwner(
        settings=settings_owner,
        localize=localize,
        processes=WindowsProcessCaptureInventoryAdapter(),
        devices=WindowsLoopbackDeviceInventoryAdapter(),
        runtime_effects=PeerCaptureTargetRuntimeEffectsAdapter(
            refresh_peer=owner.refresh_capture_target,
            sync_effective_flags=lambda _settings: owner.sync_effective_flags(state.state()),
            refresh_presentation=presentation_changed,
        ),
        settings_presentation_sink=settings_presentation_sink,
        warning_reset=lambda: setattr(owner, "process_warning_reason", None),
        stop_audio_test=stop_audio_test,
        transaction_result_sink=transaction_result_sink,
    )
    return PeerApplicationRuntime(
        state=state,
        state_for=state.state,
        owner=owner,
        target=target,
    )


__all__ = [
    "PeerApplicationRuntime",
    "compose_peer_application",
]
