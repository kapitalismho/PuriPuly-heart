from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from puripuly_heart.app.adapters.application_runtime_shutdown import (
    ApplicationRuntimeShutdownAdapter,
)
from puripuly_heart.app.adapters.local_asr_application import LocalASRApplicationSettings
from puripuly_heart.app.adapters.peer_application_state import PeerApplicationSettings
from puripuly_heart.app.adapters.photo_provider import PhotoProviderAdapter, photo_route_kind
from puripuly_heart.app.adapters.system_directory_opener import SystemDirectoryOpener
from puripuly_heart.app.adapters.ui_runtime import (
    UiAudioTestRuntimeAdapter,
    UiDiagnosticsRuntimeAdapter,
    UiEngagementRuntimeAdapter,
    UiInputRuntimeAdapter,
    UiManagedRuntimeAdapter,
    UiOverlayRuntimeAdapter,
    UiPeerCaptureRuntimeAdapter,
    UiProviderRuntimeAdapter,
    UiSettingsRuntimeAdapter,
)
from puripuly_heart.app.ports.capture_vad_runtime import (
    PeerCaptureVadEventRuntime,
    SelfCaptureVadEventRuntime,
)
from puripuly_heart.app.ports.local_asr_production_evidence import (
    LocalASRProductionCompositionAccessPort,
)
from puripuly_heart.app.ports.managed_gemma_translation import (
    ManagedGemmaTranslationSelection,
)
from puripuly_heart.app.ports.peer_sharing import PEER_SHARING_NOTICE_VERSION
from puripuly_heart.app.ports.provider_channel_runtime import ProviderChannelResetPort
from puripuly_heart.app.ports.provider_verifier import ProviderVerifierPort
from puripuly_heart.app.ports.runtime_pipeline_lifecycle import (
    RuntimePipelineStartCallbacks,
)
from puripuly_heart.app.ports.settings_secrets import SettingsSecretStorePort
from puripuly_heart.app.ports.settings_view import PhotoStatusSnapshot
from puripuly_heart.app.ports.ui_application import UiApplicationPort
from puripuly_heart.app.ports.ui_models import (
    ManagedGemmaDashboardNotice,
    OscControlPresentationName,
    OscControlPresentationState,
)
from puripuly_heart.app.ports.ui_presentation import UIEventBridgePort, UiPresentationPort
from puripuly_heart.app.ports.vrchat_osc_presence import VrchatOscPresencePort
from puripuly_heart.app.services.agent_chat.owner import AgentChatOwner
from puripuly_heart.app.services.application_after_launch import (
    ApplicationAfterLaunchOwner,
)
from puripuly_heart.app.services.application_control import ApplicationControlOwner
from puripuly_heart.app.services.application_control_events import ControlEvents, ObservedEventQueue
from puripuly_heart.app.services.application_ingress import ApplicationIngressGate
from puripuly_heart.app.services.application_shutdown import application_shutdown_callback
from puripuly_heart.app.services.audio_diagnostics_application import (
    AudioDiagnosticsApplicationOwner,
)
from puripuly_heart.app.services.audio_levels import AudioLevelMeters
from puripuly_heart.app.services.canonical_settings_persistence import (
    compose_settings_owner,
)
from puripuly_heart.app.services.capture.self_capture_application import (
    SelfCaptureApplicationOwner,
    SelfCaptureApplicationSettings,
)
from puripuly_heart.app.services.chatgpt_account import ChatGptAccountOwner
from puripuly_heart.app.services.clipboard_auto_translation import (
    ClipboardAutoTranslationOwner,
)
from puripuly_heart.app.services.desktop_overlay_application import (
    DESKTOP_INTERACTION_MODE_EDIT,
    DesktopOverlayApplicationOwner,
)
from puripuly_heart.app.services.github_star_prompt import GithubStarPromptOwner
from puripuly_heart.app.services.github_star_prompt_settings import (
    compose_github_star_prompt_owner,
)
from puripuly_heart.app.services.gpu_provider_recovery import (
    GpuProviderRecoveryDiagnostic,
)
from puripuly_heart.app.services.gpu_provider_recovery_application import (
    GpuProviderRecoveryApplicationOwner,
    GpuProviderRecoveryApplicationRequest,
)
from puripuly_heart.app.services.gpu_runtime_interaction import (
    GpuRuntimeInteractionOwner,
    GpuRuntimeInteractionState,
)
from puripuly_heart.app.services.http_extension_registry import (
    HttpExtensionRegistryService,
)
from puripuly_heart.app.services.llm_connection_readiness import LlmConnectionReadinessOwner
from puripuly_heart.app.services.local_asr.local_asr_diagnostics import LocalASRDiagnosticsOwner
from puripuly_heart.app.services.local_asr.local_asr_gpu_provisioning import (
    LocalASRGpuProvisioningDiagnostic,
)
from puripuly_heart.app.services.local_asr.local_asr_selection import (
    LOCAL_CPU_PROVIDERS,
)
from puripuly_heart.app.services.managed_gemma_translation import (
    ManagedGemmaTranslationOwner,
    ManagedGemmaTranslationSnapshot,
)
from puripuly_heart.app.services.manual_typing import ManualTypingOwner
from puripuly_heart.app.services.model_assets import ModelAssetsApplication
from puripuly_heart.app.services.osc.control_runtime import OscControlIntegrationOwner
from puripuly_heart.app.services.osc.state_publisher import state_from_settings
from puripuly_heart.app.services.overlay.overlay_application import (
    OverlayApplicationOwner,
    OverlayApplicationState,
)
from puripuly_heart.app.services.overlay.overlay_calibration_application import (
    OverlayCalibrationApplicationOwner,
)
from puripuly_heart.app.services.peer_sharing_access import (
    PeerSharingAccess,
    PeerSharingPreferences,
)
from puripuly_heart.app.services.photo_application import PhotoApplicationOwner
from puripuly_heart.app.services.preset_readiness import PresetReadiness
from puripuly_heart.app.services.provider.provider_credential_verification import (
    ProviderCredentialVerificationInteractionOwner,
)
from puripuly_heart.app.services.provider.provider_runtime_apply import (
    ProviderRuntimeApplyPlan,
    ProviderRuntimeConvergenceError,
)
from puripuly_heart.app.services.provider.provider_settings import (
    ProviderApplicationOwner,
    ProviderSettingsOwner,
    provider_verification_context,
)
from puripuly_heart.app.services.provider.provider_verification_binding import (
    ProviderVerificationBindingOwner,
)
from puripuly_heart.app.services.reading_application import ReadingApplicationOwner
from puripuly_heart.app.services.settings.settings_application import (
    SettingsApplicationOwner,
    osc_control_presentation_state,
)
from puripuly_heart.app.services.settings.settings_projection import SettingsProjectionOwner
from puripuly_heart.app.services.settings.settings_runtime_effects import (
    SettingsRuntimeEffectsAdapter,
    SettingsRuntimeEffectsState,
)
from puripuly_heart.app.services.settings_secrets import SettingsSecretsOwner
from puripuly_heart.app.services.ui_application import UiApplicationBoundary
from puripuly_heart.app.services.ui_application_state import UiApplicationStateOwner
from puripuly_heart.app.services.voice_feedback import VoiceFeedbackOwner
from puripuly_heart.app.wiring import (
    LocalASRProviderRuntimeFactory,
    SharedSTTProviderFactory,
    build_peer_capture_session_config_from_vnext,
    build_peer_stt_provider_request,
    build_peer_stt_runtime_signature_from_vnext,
    build_self_capture_session_config_from_vnext,
    build_self_stt_provider_request_from_vnext,
    build_self_stt_runtime_signature_from_vnext,
    create_local_asr_provisioning_owner,
    create_provider_verifier,
    create_secret_store,
    create_self_capture_admission_adapter,
    create_sync_secret_store_adapter,
    resolve_overlay_config_from_vnext,
    runtime_pipeline_inputs_from_vnext,
)
from puripuly_heart.app.wiring.wiring_agent_chat import (
    compose_agent_transport,
    compose_relay_token_owner,
)
from puripuly_heart.app.wiring.wiring_application_runtime_logging import (
    compose_application_runtime_logging,
)
from puripuly_heart.app.wiring.wiring_audio_test import (
    AudioTestCaptureControl,
    AudioTestRuntime,
    compose_audio_test_runtime,
)
from puripuly_heart.app.wiring.wiring_capture_runtime import CaptureOwnerFactory
from puripuly_heart.app.wiring.wiring_composition import (
    create_desktop_overlay_policy,
    create_gpu_provider_recovery_application_owner,
    create_gpu_runtime_interaction_owner,
    create_local_asr_diagnostics_owner,
    create_manual_typing_owner,
    create_peer_capture_target_resolver_adapter,
    create_provider_credential_verification_interaction_owner,
    create_vrchat_osc_presence_probe_owner,
    create_windows_desktop_work_area,
)
from puripuly_heart.app.wiring.wiring_installation_broker import agent_broker_url
from puripuly_heart.app.wiring.wiring_local_asr_application import (
    LocalASRApplicationRuntime,
    compose_local_asr_application,
)
from puripuly_heart.app.wiring.wiring_managed_account import (
    ManagedAccountComponents,
    ManagedOpenRouterReleaseRuntime,
    ManagedTranslationRuntimeAccess,
    compose_managed_account,
)
from puripuly_heart.app.wiring.wiring_managed_gemma import (
    create_managed_gemma_runtime,
    managed_gemma_selection,
    managed_gemma_selection_for_demand,
    sync_managed_gemma_demand,
)
from puripuly_heart.app.wiring.wiring_peer_application import (
    PeerApplicationRuntime,
    compose_peer_application,
)
from puripuly_heart.app.wiring.wiring_preset_readiness import preset_readiness_runtime
from puripuly_heart.app.wiring.wiring_provider_runtime import (
    ProviderRuntimeComponents,
    ProviderRuntimeSignatures,
    compose_provider_runtime,
)
from puripuly_heart.app.wiring.wiring_provider_runtime_policy import (
    build_llm_provider_signature,
    provider_llm_for_translation,
)
from puripuly_heart.app.wiring.wiring_runtime_composition import RuntimeCompositionComponents
from puripuly_heart.app.wiring.wiring_runtime_pipeline import (
    RuntimePipelineComponents,
    RuntimePipelineHandle,
    RuntimePipelineLauncher,
)
from puripuly_heart.app.wiring.wiring_stt_factory import STTCredentials
from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import (
    replace_translation_runtime_enabled,
)
from puripuly_heart.app.wiring.wiring_voice_decision import compose_decisions
from puripuly_heart.app.wiring.wiring_vrc_mic_sync import compose_vrc_mic_sync
from puripuly_heart.composition.application_startup import (
    ApplicationStartupAdapter,
    compose_application_startup,
    stt_provider_key_verified,
)
from puripuly_heart.composition.application_state import ApplicationUiStateAdapter
from puripuly_heart.config.alibaba_connection import resolve_alibaba_connection
from puripuly_heart.config.paths import default_http_extensions_dir, user_config_dir
from puripuly_heart.config.provider_values import (
    LOCAL_GPU_PROVIDERS,
    LLMProviderName,
    OpenRouterCredentialSource,
    QwenRegion,
    STTProviderName,
)
from puripuly_heart.config.resolved import OVERLAY_TARGET_STEAMVR
from puripuly_heart.config.runtime_resolution import stt_supports_auto_language_detection
from puripuly_heart.config.service_endpoints import DEFAULT_PHOTO_RELAY_ENDPOINT
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    PeerSharingIntent,
    PeerSharingState,
)
from puripuly_heart.config.translation_values import TranslationModel
from puripuly_heart.config.voice_routing import (
    DirectVoiceCredentialStatus,
    self_secondary_source_language_codes,
    uses_direct_voice,
)
from puripuly_heart.core.chatgpt.session import ChatGptSession
from puripuly_heart.core.clipboard.watcher import create_clipboard_watcher
from puripuly_heart.core.clock import SystemClock
from puripuly_heart.core.http_extensions import HttpExtensionRegistry
from puripuly_heart.core.installation_auth import InstallationAuth
from puripuly_heart.core.lifecycle import (
    SHUTDOWN_PHASE_CLOSE_PROVIDERS_OUTPUT_ADAPTERS,
    SHUTDOWN_PHASE_FREEZE_INGRESS,
    SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
    SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
)
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    LocalASRProviderRuntimePort,
)
from puripuly_heart.core.local_asr.local_asr_provisioning import (
    LocalASRModelProvisioningState,
    LocalASRProvisioningDiagnostic,
    LocalASRProvisioningPort,
    LocalASRProvisioningSnapshot,
)
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.local_translation.assets import GEMMA_26B_MODEL_ID
from puripuly_heart.core.messages import ErrorDiagnostics
from puripuly_heart.core.observability import DiagnosticEvent
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfigurationOwner,
)
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.peer_capture import PeerCaptureSessionSnapshot
from puripuly_heart.core.peer_sharing.invitation import contains_invitation
from puripuly_heart.core.photo.fonts import provision_photo_fonts
from puripuly_heart.core.photo.protocol import PHOTO_MODELS
from puripuly_heart.core.photo.quota import HeliumQuota
from puripuly_heart.core.photo.recycle import recycle_captured_photo
from puripuly_heart.core.readings import ReadingService
from puripuly_heart.core.readings.assets import READING_DICTIONARY_ID
from puripuly_heart.core.runtime.gpu_asr import GpuASRChannel
from puripuly_heart.core.runtime.local_asr_provider_runtime import (
    LocalASRProviderRuntimeOwner,
)
from puripuly_heart.core.runtime.provider_handle import ProviderRuntimeHandle
from puripuly_heart.core.runtime.self_capture import SelfCaptureSessionOwner
from puripuly_heart.core.runtime.vrchat_osc_presence import (
    VrchatOscPresenceProbeOwner,
)
from puripuly_heart.core.runtime_logging import RuntimeLoggingSinks
from puripuly_heart.core.self_capture import (
    SelfCaptureSessionConfig,
    SelfCaptureSessionSnapshot,
)
from puripuly_heart.core.telemetry import (
    AppActiveDayTelemetryService,
    HttpAppActiveDayTelemetryClient,
)
from puripuly_heart.core.translation_policy import FIXED_TRANSLATION_POLICY
from puripuly_heart.core.voice_input import VoiceInputRuntime
from puripuly_heart.core.voice_input.capture import VoiceCommandCapture, VoiceCommandOutcome
from puripuly_heart.core.voice_input.decision import VoiceDecisionOutcome
from puripuly_heart.domain.models import ChannelId
from puripuly_heart.runtime_layout import current_runtime_layout

STT_RESET_DEADLINE_S = 300.0
MANUAL_INPUT_TYPING_IDLE_TIMEOUT_S = 3.0
MANUAL_SUBMIT_TYPING_TIMEOUT_S = 10.0


def _require_self_capture_owner(
    pipeline: RuntimePipelineHandle,
    capture_factory: CaptureOwnerFactory,
) -> SelfCaptureSessionOwner:
    owner = pipeline.self_capture
    if owner is not None:
        return owner
    self_translation_channel = pipeline.self_translation_channel
    local_asr_runtime = pipeline.local_asr_runtime
    audio_gate = pipeline.vrc_mic_audio_gate
    if self_translation_channel is None:
        raise RuntimeError("Self translation channel owner is unavailable")
    if local_asr_runtime is None:
        raise RuntimeError("Local ASR runtime owner is unavailable")
    if audio_gate is None:
        raise RuntimeError("VRChat microphone audio gate is unavailable")
    owner = capture_factory.compose_self(
        self_translation_channel,
        local_asr_runtime,
        self_translation_channel,
        audio_gate,
    )
    pipeline.self_capture = owner
    return owner


@dataclass(frozen=True, slots=True)
class _LocalASRProductionCompositionAccess:
    config_path: Path
    settings_loader: Callable[[], AppSettingsVNext]
    runtime_initializer: Callable[[AppSettingsVNext], Awaitable[None]]
    components_provider: Callable[[], RuntimePipelineComponents | None]
    gpu_retry: Callable[[], Awaitable[None]]
    application_events_starter: Callable[[], Awaitable[None]]

    def load_compatibility_settings(self) -> AppSettingsVNext:
        return self.settings_loader()

    async def initialize(self, settings: AppSettingsVNext) -> None:
        await self.runtime_initializer(settings)

    @property
    def _components(self) -> RuntimePipelineComponents:
        components = self.components_provider()
        if components is None:
            raise RuntimeError("production application did not compose runtime components")
        return components

    @property
    def owner(self) -> LocalASRProviderRuntimeOwner:
        owner = self._components.local_asr_runtime
        if not isinstance(owner, LocalASRProviderRuntimeOwner):
            raise RuntimeError("production application did not compose the canonical owner")
        return owner

    @property
    def llm_runtime(self) -> ProviderRuntimeHandle:
        return self._components.llm_runtime

    @property
    def translation_runtime_configuration(self) -> TranslationRuntimeConfigurationOwner:
        return self._components.translation_runtime_configuration

    @property
    def self_vad(self) -> SelfCaptureVadEventRuntime:
        return self._components.self_translation_channel

    @property
    def peer_vad(self) -> PeerCaptureVadEventRuntime:
        return self._components.peer_translation_channel

    @property
    def channel_reset(self) -> ProviderChannelResetPort:
        return self._components.channel_reset

    @property
    def start_callbacks(self) -> RuntimePipelineStartCallbacks:
        return self._components.start_callbacks

    async def start_application_events(self) -> None:
        await self.application_events_starter()

    async def retry_gpu_activation(self) -> None:
        await self.gpu_retry()


def _copy_provider_prompt_apply_fields(
    source: AppSettingsVNext,
    target: AppSettingsVNext,
) -> AppSettingsVNext:
    source_managed = source.state.managed_connection
    if source.intent.translation.openrouter_selected_source == "managed":
        next_managed = replace(
            target.state.managed_connection,
            verified_hardware_hash=source_managed.verified_hardware_hash,
            verified_hardware_hash_salt_version=source_managed.verified_hardware_hash_salt_version,
        )
    else:
        next_managed = replace(
            target.state.managed_connection,
            verified_hardware_hash=None,
            verified_hardware_hash_salt_version=None,
        )
    return replace(
        target,
        intent=replace(
            target.intent,
            stt=replace(
                target.intent.stt,
                provider=source.intent.stt.provider,
                gpu_device_id=source.intent.stt.gpu_device_id,
                cloud_free_tier_providers=list(source.intent.stt.cloud_free_tier_providers),
                custom=copy.deepcopy(source.intent.stt.custom),
                elevenlabs_scribe=replace(
                    target.intent.stt.elevenlabs_scribe,
                    enable_speaker_diarization=(
                        source.intent.stt.elevenlabs_scribe.enable_speaker_diarization
                    ),
                ),
                soniox=replace(
                    target.intent.stt.soniox,
                    enable_speaker_diarization=source.intent.stt.soniox.enable_speaker_diarization,
                ),
            ),
            peer_stt=replace(target.intent.peer_stt, provider=source.intent.peer_stt.provider),
            translation=copy.deepcopy(source.intent.translation),
            local_llm=copy.deepcopy(source.intent.local_llm),
            prompts=replace(
                target.intent.prompts,
                system_prompt_override=source.intent.prompts.system_prompt_override,
            ),
        ),
        state=replace(target.state, managed_connection=next_managed),
    )


def _emit_managed_gemma_lifecycle_diagnostic(
    event: DiagnosticEvent,
    *,
    record_failure: Callable[[ErrorDiagnostics], object],
) -> None:
    diagnostics = event.diagnostics
    if diagnostics is None:
        diagnostics = ErrorDiagnostics(
            component="lifecycle.scope",
            operation=None,
            code="lifecycle_exception",
            category="lifecycle",
            visibility="diagnostic_only",
            content_policy="metadata_only",
            status_code=None,
            retry_after_ms=None,
            fields=event.fields,
        )
    record_failure(diagnostics)


def compose_application_runtime(
    *,
    presentation: UiPresentationPort,
    config_path: Path,
    runtime_logging_sinks: RuntimeLoggingSinks | None = None,
    vrchat_osc_presence: VrchatOscPresencePort | None = None,
    voice_input: VoiceInputRuntime | None = None,
    voice_command_sink: Callable[[VoiceCommandOutcome], None] | None = None,
    voice_decision_sink: Callable[[VoiceDecisionOutcome], None] | None = None,
    local_asr_evidence_sink: (
        Callable[[LocalASRProductionCompositionAccessPort], None] | None
    ) = None,
) -> UiApplicationPort:
    http_extensions = HttpExtensionRegistry(default_http_extensions_dir())
    http_extensions.reload()
    clock = SystemClock()
    ingress = ApplicationIngressGate()
    pipeline = RuntimePipelineHandle()
    reading_service = ReadingService()
    control_events = ControlEvents()
    signatures = ProviderRuntimeSignatures(http_extensions=http_extensions)
    effects_state = SettingsRuntimeEffectsState()
    event_bridge: UIEventBridgePort | None = None
    bridge_task = None
    overlay: OverlayApplicationOwner | None = None
    desktop: DesktopOverlayApplicationOwner | None = None
    calibration: OverlayCalibrationApplicationOwner | None = None
    peer: PeerApplicationRuntime | None = None
    local_asr: LocalASRApplicationRuntime | None = None
    provisioning: LocalASRProvisioningPort | None = None
    provisioned_models: tuple[LocalASRModelProvisioningState, ...] | None = None
    gpu: GpuRuntimeInteractionOwner | None = None
    gpu_recovery: GpuProviderRecoveryApplicationOwner | None = None
    local_asr_diagnostics: LocalASRDiagnosticsOwner | None = None
    audio_diagnostics: AudioDiagnosticsApplicationOwner | None = None
    self_application: SelfCaptureApplicationOwner | None = None
    audio_test: AudioTestRuntime | None = None
    last_self_capture_lifecycle: str | None = None
    last_self_capture_desired_active: bool | None = None
    vrc_mic_sync: OscControlIntegrationOwner | None = None
    manual_typing: ManualTypingOwner | None = None
    clipboard: ClipboardAutoTranslationOwner | None = None
    settings_projection: SettingsProjectionOwner | None = None
    settings_application: SettingsApplicationOwner | None = None
    provider_verifier: ProviderVerifierPort | None = None
    provider_settings: ProviderSettingsOwner | None = None
    credential_verification: ProviderCredentialVerificationInteractionOwner | None = None
    github_prompt: GithubStarPromptOwner | None = None
    vrchat_presence: VrchatOscPresenceProbeOwner | None = None
    managed_account: ManagedAccountComponents | None = None
    runtime_components: RuntimeCompositionComponents | None = None

    def current_settings() -> AppSettingsVNext | None:
        return settings.canonical

    def create_settings_secret_store() -> SettingsSecretStorePort:
        canonical = settings.canonical
        if canonical is None:
            raise RuntimeError("Settings are not loaded")
        return create_secret_store(canonical.intent.secrets, config_path=config_path)

    def canonical_settings(value: AppSettingsVNext) -> AppSettingsVNext:
        return settings.project(value, authoritative=True)

    def peer_application_settings(
        canonical: AppSettingsVNext | None = None,
    ) -> PeerApplicationSettings | None:
        canonical = canonical if canonical is not None else settings.canonical
        if canonical is None:
            return None
        return PeerApplicationSettings(
            intent_enabled=settings.peer_translation_enabled(),
            eula_accepted=canonical.state.peer_translation.eula_accepted,
            overlay_intent_enabled=settings.overlay_enabled(),
            provider_id=(
                canonical.intent.translation.peer_voice_route
                if uses_direct_voice(canonical, "peer")
                else canonical.intent.peer_stt.provider
            ),
        )

    def direct_voice_ready() -> bool:
        voice = pipeline.direct_voice
        return voice is not None and voice.ready()

    def retry_voice_credential(channel: ChannelId) -> DirectVoiceCredentialStatus:
        voice = pipeline.direct_voice
        if voice is None:
            return "unknown"
        status = voice.retry_credential(channel)
        if channel == "self":
            presentation.set_dashboard_translation_needs_key(status == "missing")
        else:
            presentation.set_dashboard_peer_needs_key(status == "missing")
        return status

    def sync_voice_authority() -> None:
        voice = pipeline.direct_voice
        if voice is None:
            return
        voice.retire_obsolete()
        canonical = settings.canonical
        llm = pipeline.llm_runtime
        if canonical is not None and llm is not None:
            on_llm_availability_changed(llm.provider is None)
            peer_provider = canonical.intent.peer_stt.provider
            presentation.set_dashboard_peer_needs_key(
                voice.credential_status() == "missing"
                if uses_direct_voice(canonical, "peer")
                else (
                    stt_requires_secret(STTProviderName(peer_provider))
                    and not stt_provider_key_verified(
                        canonical, peer_provider, alibaba_verified_key()
                    )
                )
            )

    def set_peer_listen_intent(enabled: bool) -> None:
        settings.set_peer_translation_enabled(enabled)
        voice = pipeline.direct_voice
        if not enabled and voice is not None:
            voice.retire("peer")

    def current_canonical() -> AppSettingsVNext:
        canonical = settings.canonical
        if canonical is None:
            raise RuntimeError("Settings are not loaded")
        return canonical

    def log_basic(message: str, *, level: int = logging.INFO) -> None:
        runtime_logging.emit_basic(message, level=level)

    def log_diagnostic(
        message: str,
        *,
        level: int = logging.INFO,
        exception: BaseException | None = None,
    ) -> bool:
        return runtime_logging.emit_diagnostic(
            message,
            level=level,
            exception=exception,
        )

    def log_error(message: str) -> None:
        log_basic(message, level=logging.ERROR)

    runtime_logging = compose_application_runtime_logging(
        presentation=presentation,
        sinks=runtime_logging_sinks,
    )
    runtime_logging.control_event_sink = control_events.publish
    control_events.diagnostic_recorder = runtime_logging.emit_failure
    settings = compose_settings_owner(
        config_path,
        retired_asset_cleanup_logging=runtime_logging,
    )

    managed_gemma_basic_state: tuple[str | None, ...] | None = None

    def managed_gemma_status(snapshot: ManagedGemmaTranslationSnapshot) -> None:
        nonlocal managed_gemma_basic_state
        diagnostics = snapshot.failure_diagnostics
        basic_state = (
            snapshot.state,
            snapshot.backend,
            snapshot.effective_backend,
            snapshot.backend_reason,
            snapshot.device_id,
            diagnostics.diagnostic_id if diagnostics is not None else None,
        )
        if basic_state != managed_gemma_basic_state:
            managed_gemma_basic_state = basic_state
            if snapshot.state in {"checking", "ready", "failed"}:
                fields = [f"state={snapshot.state}"]
                if snapshot.backend is not None:
                    fields.append(f"backend={snapshot.backend}")
                if snapshot.effective_backend:
                    fields.append(f"effective={snapshot.effective_backend}")
                if snapshot.device_id:
                    fields.append(f"device={snapshot.device_id}")
                if snapshot.backend_reason:
                    fields.append(f"reason={snapshot.backend_reason}")
                    if snapshot.backend_reason.endswith(("_failed", "_unavailable")):
                        presentation.show_message(
                            "dashboard.managed_gemma_notice.fallback",
                            backend={"vulkan": "Vulkan", "cpu": "CPU"}[snapshot.effective_backend],
                        )
                if (
                    diagnostics is not None
                    and diagnostics.fields.get("exception_class") is not None
                ):
                    fields.append(f"cause={diagnostics.fields['exception_class']}")
                log_basic(
                    "[ManagedGemma] " + " ".join(fields),
                    level=logging.ERROR if snapshot.state == "failed" else logging.INFO,
                )
        if snapshot.state == "failed" and diagnostics is not None:
            runtime_logging.emit_failure(diagnostics)
        if snapshot.state not in {
            "checking",
            "downloading",
            "preparing",
            "failed",
            "cancelled",
        }:
            presentation.set_dashboard_managed_gemma_notice(None)
            return
        presentation.set_dashboard_managed_gemma_notice(
            ManagedGemmaDashboardNotice(
                status=snapshot.state,
                backend=snapshot.backend,
                progress_percent=snapshot.progress_percent,
                runtime_download=snapshot.runtime_download,
                gpu_only=snapshot.model_id == GEMMA_26B_MODEL_ID,
                failure_phase=(
                    {
                        "download": "download",
                        "gemma_install": "provisioning",
                        "inspection": "provisioning",
                        "cleanup": "provisioning",
                        "runtime_version": "runtime_files",
                        "runtime_files": "runtime_files",
                        "runtime_startup": "runtime",
                        "runtime": "runtime",
                        "prefix": "runtime",
                    }.get(diagnostics.operation, "runtime")
                    if diagnostics is not None
                    else None
                ),
            )
        )

    managed_gemma = ManagedGemmaTranslationOwner(
        runtime=create_managed_gemma_runtime(
            log_sink=lambda message, level: log_diagnostic(message, level=level),
        ),
        status_sink=managed_gemma_status,
        lifecycle_diagnostic_sink=lambda event: _emit_managed_gemma_lifecycle_diagnostic(
            event,
            record_failure=runtime_logging.emit_failure,
        ),
    )

    def self_capture_active_state(self_capture_active: bool | None = None) -> bool:
        if self_capture_active is not None:
            return self_capture_active
        owner = pipeline.self_capture
        return bool(owner is not None and owner.snapshot.desired_active)

    def optional_demand_key(self_capture_active: bool | None = None) -> tuple | None:
        current = current_settings()
        if current is None or ingress.frozen:
            return None
        self_direct = uses_direct_voice(current, "self")
        if (
            not self_direct
            and managed_account is not None
            and managed_account.translation.intent_enabled
        ):
            return None
        if (
            settings.peer_translation_enabled()
            and current.state.peer_translation.eula_accepted
            and not uses_direct_voice(current, "peer")
            and (not self_direct or translation_runtime_enabled())
        ):
            return (
                True,
                build_llm_provider_signature(current, http_extensions=http_extensions),
                self_capture_active_state(self_capture_active),
            )
        return (False,)

    def managed_gemma_demand_selection(
        current: AppSettingsVNext | None,
        *,
        self_capture_active: bool | None = None,
    ) -> ManagedGemmaTranslationSelection | None:
        if current is None:
            return None
        with contextlib.suppress(ValueError):
            return managed_gemma_selection_for_demand(
                current,
                translation_enabled=translation_runtime_enabled(),
                peer_translation_requested=bool(
                    settings.peer_translation_enabled()
                    and current.state.peer_translation.eula_accepted
                ),
                self_capture_active=self_capture_active_state(self_capture_active),
            )
        return None

    def schedule_local_translation_demand(self_capture_active: bool | None = None) -> None:
        key = optional_demand_key(self_capture_active)
        if key is None:
            managed_gemma.retire_demand_sync()
            return

        async def synchronize() -> None:
            if not key[0]:
                await managed_gemma.release_optional_demand()
                return
            if not await provider_runtime.ensure_selected_translation(
                managed_gemma.require_current_demand
            ):
                return
            managed_gemma.require_current_demand()
            current = settings.require_committed()
            if not provider_runtime.translation_provider_ready(current):
                await sync_managed_gemma_demand(
                    managed_gemma=managed_gemma,
                    settings=current,
                    desired=True,
                    selection=managed_gemma_demand_selection(current, self_capture_active=key[2]),
                )

        managed_gemma.schedule_demand_sync(
            key=key,
            is_current=lambda: optional_demand_key(self_capture_active) == key,
            synchronize=synchronize,
        )

    async def sync_local_translation_demand(required: bool) -> None:
        if not required and settings.peer_translation_enabled():
            schedule_local_translation_demand()
            return
        current = current_settings()
        await sync_managed_gemma_demand(
            managed_gemma=managed_gemma,
            settings=current,
            desired=required,
            selection=managed_gemma_demand_selection(current) if required else None,
        )

    def require_runtime_components() -> RuntimeCompositionComponents:
        if runtime_components is None:
            raise RuntimeError("runtime composition is incomplete")
        return runtime_components

    def overlay_state(
        canonical: AppSettingsVNext | None = None,
        *,
        overlay_enabled: bool | None = None,
    ) -> OverlayApplicationState:
        resolved = settings.canonical if canonical is None else canonical
        enabled = settings.overlay_enabled() if overlay_enabled is None else overlay_enabled
        return OverlayApplicationState(
            settings_available=resolved is not None,
            overlay_intent_enabled=enabled,
            configured_target=(
                resolved.intent.overlay.target if resolved is not None else OVERLAY_TARGET_STEAMVR
            ),
            locale=resolved.intent.ui.locale if resolved is not None else "en",
        )

    def report_overlay_state(state: str, failure_reason: str | None) -> None:
        if event_bridge is not None:
            event_bridge.report_overlay_state(state, failure_reason=failure_reason)

    def refresh_overlay_presentation() -> None:
        require_overlay().publish_presentation()

    def sync_effective_flags() -> None:
        if settings.canonical is None:
            return
        runtime = require_peer()
        runtime.owner.sync_effective_flags(runtime.state_for(peer_application_settings()))

    async def refresh_overlay_runtime_dependencies(
        *,
        peer_stop_mode: str = "retain",
    ) -> None:
        await require_peer().owner.refresh_runtime(
            stop_mode="release" if peer_stop_mode == "release" else "retain"
        )
        sync_effective_flags()
        refresh_overlay_presentation()

    def require_desktop() -> DesktopOverlayApplicationOwner:
        nonlocal desktop
        if desktop is None:
            desktop = DesktopOverlayApplicationOwner(
                settings=settings,
                settings_application_provider=require_settings_application,
                overlay_provider=require_overlay,
                work_area=create_windows_desktop_work_area(),
                policy=create_desktop_overlay_policy(),
                presentation_sink=lambda mode, locked: (
                    presentation.on_desktop_overlay_state_changed(
                        interaction_mode=mode,
                        captions_locked=locked,
                    )
                ),
                log_diagnostic=lambda message, level, exception: log_diagnostic(
                    message,
                    level=level,
                    exception=exception,
                ),
            )
        return desktop

    def require_calibration() -> OverlayCalibrationApplicationOwner:
        nonlocal calibration
        if calibration is None:
            calibration = OverlayCalibrationApplicationOwner(
                settings=settings,
                settings_application_provider=require_settings_application,
                overlay_provider=require_overlay,
                schedule_task=presentation.schedule_task,
                log_diagnostic=log_diagnostic,
                ingress_available=lambda: not ingress.frozen,
            )
        return calibration

    def require_overlay() -> OverlayApplicationOwner:
        nonlocal overlay
        if overlay is None:
            desktop_owner = require_desktop()
            calibration_owner = require_calibration()
            overlay = OverlayApplicationOwner(
                state_provider=overlay_state,
                config_provider=lambda: resolve_overlay_config_from_vnext(
                    current_canonical(),
                    enabled=settings.overlay_enabled(),
                    locked=settings.overlay_desktop_locked(),
                ),
                overlay_intent_sink=settings.set_overlay_enabled,
                output_provider=lambda: pipeline.translation_output_projection,
                diagnostics_provider=lambda: pipeline.translation_diagnostics,
                peer_snapshot_provider=lambda: require_peer().owner.snapshot(),
                sync_peer_effective=lambda: require_peer().owner.sync_effective_flags(),
                cancel_peer_activation=(lambda: require_peer().owner.cancel_activation_starting()),
                refresh_peer_dependencies=refresh_overlay_runtime_dependencies,
                presentation_sink=presentation.refresh_overlay_peer_contract,
                state_sink=report_overlay_state,
                fallback_notice_sink=(presentation.set_dashboard_overlay_session_fallback_notice),
                cancel_bounds_persistence=desktop_owner.bounds_owner.cancel,
                clear_bounds_suppressed=desktop_owner.bounds_owner.clear_suppressed,
                calibration_provider=lambda: calibration_owner.current.copy(),
                log_dir_provider=lambda: str(user_config_dir()),
                desktop_controls_factory=desktop_owner.initial_controls,
                interaction_mode_sink=desktop_owner.set_interaction_mode,
                bounds_control_sink=desktop_owner.bounds_owner.track_apply_control,
                renderer_event_consumer=desktop_owner.consume_renderer_events,
                edit_interaction_mode=DESKTOP_INTERACTION_MODE_EDIT,
                clock=clock,
                reading_service=reading_service,
                log_basic=lambda message, level: log_basic(message, level=level),
                log_diagnostic=lambda message, level, exception: log_diagnostic(
                    message,
                    level=level,
                    exception=exception,
                ),
                translation_enabled_provider=lambda: (
                    pipeline.translation_runtime_configuration.snapshot().value.translation_enabled
                    if pipeline.translation_runtime_configuration is not None
                    else True
                ),
            )
        return overlay

    def peer_activation_requested() -> bool:
        peer_settings = peer_application_settings()
        if peer_settings is None:
            return False
        runtime = require_peer()
        return runtime.owner.activation_requested(
            intent_enabled=peer_settings.intent_enabled,
            eula_accepted=peer_settings.eula_accepted,
        )

    def peer_runtime_desired(next_settings: AppSettingsVNext | None = None) -> bool:
        runtime = require_peer()
        return runtime.owner.desired_active(
            runtime.state_for(peer_application_settings(next_settings))
        )

    def peer_local_stt_requested() -> bool:
        runtime = require_peer()
        return runtime.owner.local_stt_requested(runtime.state_for(peer_application_settings()))

    def enqueue_peer_disclosure() -> None:
        output_projection = pipeline.translation_output_projection
        if output_projection is None:
            return
        output_projection.publish_system_disclosure(
            presentation.localize("peer_translation.disclosure")
        )

    def require_peer() -> PeerApplicationRuntime:
        nonlocal peer
        if peer is None:
            peer = compose_peer_application(
                settings_provider=peer_application_settings,
                settings_owner=settings,
                canonical_settings=current_canonical,
                peer_intent_sink=set_peer_listen_intent,
                overlay_intent_sink=settings.set_overlay_enabled,
                runtime_provider=lambda: pipeline.local_asr_runtime,
                translation_runtime_configuration_provider=(
                    lambda: pipeline.translation_runtime_configuration
                ),
                overlay_provider=require_overlay,
                ingress_frozen=lambda: ingress.frozen,
                ensure_local_ready=lambda generation: require_local_asr().ensure_peer_ready(
                    activation_generation=generation,
                ),
                clear_cpu_pending=lambda: require_local_asr().cpu_repair.reset_peer(),
                clear_gpu_pending=lambda: require_gpu().clear_pending("peer"),
                clear_switched_pending=lambda: (
                    require_local_asr().cpu_repair.clear_if_provider_switched_away()
                ),
                sync_local_notice=lambda: require_local_asr().adapters.notice.sync(),
                presentation_changed=refresh_overlay_presentation,
                mutation_settled=lambda: publish_osc_state_from_runtime(),
                disclosure_sink=enqueue_peer_disclosure,
                superseded_sink=lambda: signatures.mark_superseded(settings.canonical),
                localize=presentation.localize,
                settings_presentation_sink=(presentation.refresh_settings_loopback_capture_target),
                log_basic=log_basic,
                log_diagnostic=log_diagnostic,
                translation_demand_sink=schedule_local_translation_demand,
                direct_voice_ready=direct_voice_ready,
                retry_direct_voice_credential=lambda: retry_voice_credential("peer"),
                stop_audio_test=lambda: require_audio_test().stop(),
                transaction_result_sink=lambda result: require_settings_application().results.set(
                    result
                ),
            )
        return peer

    def gpu_state() -> GpuRuntimeInteractionState:
        value = current_settings()
        return GpuRuntimeInteractionState(
            settings_available=value is not None,
            selected_model_ids=(
                tuple(
                    dict.fromkeys(
                        LOCAL_GPU_MODEL_BY_PROVIDER[provider]
                        for provider in (
                            "" if uses_direct_voice(value, "self") else value.intent.stt.provider,
                            (
                                ""
                                if uses_direct_voice(value, "peer")
                                else value.intent.peer_stt.provider
                            ),
                        )
                        if provider in LOCAL_GPU_PROVIDERS
                    )
                )
                if value is not None
                else ()
            ),
            locale=value.intent.ui.locale if value is not None else None,
            device_id=value.intent.stt.gpu_device_id if value is not None else "auto",
        )

    def local_asr_runtime() -> LocalASRProviderRuntimePort | None:
        return pipeline.local_asr_runtime

    def on_gpu_install_diagnostic(
        diagnostic: LocalASRGpuProvisioningDiagnostic,
    ) -> None:
        log_diagnostic(
            "[GPU ASR] model_install failure=unexpected",
            level=logging.WARNING,
            exception=diagnostic.exception,
        )

    async def retry_gpu_activation() -> None:
        value = current_settings()
        if value is None:
            return
        await require_gpu_recovery().recover(
            lambda: gpu_recovery_request(
                settings.require_committed(),
                reason="manual_retry",
                plan=None,
                peer_enabled=settings.peer_translation_enabled(),
            )
        )

    def require_gpu() -> GpuRuntimeInteractionOwner:
        nonlocal gpu
        if gpu is None:

            def runtime_provider() -> LocalASRProviderRuntimePort:
                runtime = local_asr_runtime()
                if runtime is None:
                    raise RuntimeError("local ASR provider runtime is unavailable")
                return runtime

            gpu = create_gpu_runtime_interaction_owner(
                runtime_provider=runtime_provider,
                provisioning_provider=require_provisioning,
                state_provider=gpu_state,
                presentation_sink=lambda state: presentation.set_dashboard_gpu_state(
                    devices=state.devices,
                    state=state.state,
                    progress_percent=state.progress_percent,
                    notice=state.notice,
                    publish_notice=state.publish_notice,
                ),
                diagnostic_log_sink=log_diagnostic,
                retry_activation=retry_gpu_activation,
                install_diagnostic_sink=on_gpu_install_diagnostic,
            )
        return gpu

    def require_local_asr_diagnostics() -> LocalASRDiagnosticsOwner:
        nonlocal local_asr_diagnostics
        if local_asr_diagnostics is None:
            local_asr_diagnostics = create_local_asr_diagnostics_owner(
                basic_log_sink=lambda message, level: log_basic(
                    message,
                    level=level,
                ),
                diagnostic_log_sink=log_diagnostic,
                gpu_effect_sink=require_gpu().apply_diagnostics_effect,
                gpu_discovery_origin_provider=lambda: require_gpu().snapshot.discovery_origin,
            )
        return local_asr_diagnostics

    def on_provisioning_diagnostic(
        diagnostic: LocalASRProvisioningDiagnostic,
    ) -> None:
        outcome = diagnostic.outcome or "observed"
        if diagnostic.event == "cleanup" and outcome != "failed":
            return
        if diagnostic.event == "result_delivery" and outcome != "failed":
            return
        fields = [
            f"model={diagnostic.model_id or 'unknown'}",
            f"outcome={outcome}",
        ]
        if diagnostic.elapsed_seconds is not None:
            fields.append(f"elapsed_seconds={diagnostic.elapsed_seconds:.3f}")
        if diagnostic.failure_type is not None:
            fields.append(f"cause={diagnostic.failure_type}")
        log_basic(
            f"[LocalASR][{diagnostic.event.title()}] {' '.join(fields)}",
            level=(logging.ERROR if outcome == "failed" else logging.INFO),
        )

    def on_provisioning_state(
        snapshot: LocalASRProvisioningSnapshot,
    ) -> None:
        nonlocal provisioned_models
        require_gpu().observe_provisioning(snapshot)
        require_local_asr().adapters.notice.sync()
        if snapshot.models != provisioned_models:
            provisioned_models = snapshot.models
            application.invalidate_preset_presentation()

    def require_provisioning() -> LocalASRProvisioningPort:
        nonlocal provisioning
        if provisioning is None:
            provisioning = create_local_asr_provisioning_owner(
                state_changed=on_provisioning_state,
                gpu_install_result=lambda result: require_gpu().resume_installed(
                    result, resume_gpu_channel
                ),
                diagnostic_sink=on_provisioning_diagnostic,
            )
        return provisioning

    async def resume_gpu_channel(channel: GpuASRChannel, model_id: str) -> None:
        value = current_settings()
        if value is None:
            return
        provider = (value.intent.stt if channel == "self" else value.intent.peer_stt).provider
        if LOCAL_GPU_MODEL_BY_PROVIDER.get(provider) != model_id:
            return
        if channel == "self":
            if pipeline.self_capture is not None and pipeline.self_capture.snapshot.desired_active:
                await require_self_application().resume_after_model_install()
        elif peer_activation_requested():
            await refresh_overlay_runtime_dependencies()

    async def validate_gpu_activation(
        channel: GpuASRChannel, is_current: Callable[[], bool] | None = None
    ) -> str:
        settings = current_settings()
        if settings is None:
            return "gpu_unavailable"
        provider = (settings.intent.stt if channel == "self" else settings.intent.peer_stt).provider
        return await require_gpu().validate_activation(
            channel, model_id=LOCAL_GPU_MODEL_BY_PROVIDER[provider], is_current=is_current
        )

    async def resume_peer_after_cpu_repair() -> None:
        await refresh_overlay_runtime_dependencies()

    def show_short_message(
        message_key: str, *, is_error: bool = False, **message_kwargs: object
    ) -> None:
        try:
            presentation.show_message(message_key, is_error=is_error, **message_kwargs)
        except Exception:
            log_error(presentation.localize(message_key, **message_kwargs))

    def require_local_asr() -> LocalASRApplicationRuntime:
        nonlocal local_asr
        if local_asr is None:

            def local_asr_application_settings() -> LocalASRApplicationSettings | None:
                canonical = settings.canonical
                if canonical is None:
                    return None
                languages = canonical.intent.languages
                self_provider = (
                    canonical.intent.translation.self_voice_route
                    if uses_direct_voice(canonical, "self")
                    else canonical.intent.stt.provider
                )
                peer_provider = (
                    canonical.intent.translation.peer_voice_route
                    if uses_direct_voice(canonical, "peer")
                    else canonical.intent.peer_stt.provider
                )
                return LocalASRApplicationSettings(
                    locale=canonical.intent.ui.locale,
                    self_provider=self_provider,
                    peer_provider=peer_provider,
                    self_source_language=languages.source_language,
                    peer_source_language=(
                        languages.peer_source_language or languages.source_language
                    ),
                    self_gpu_provider=self_provider in LOCAL_GPU_PROVIDERS,
                    peer_gpu_provider=peer_provider in LOCAL_GPU_PROVIDERS,
                    peer_requested=peer_local_stt_requested(),
                    peer_activation_requested=peer_activation_requested(),
                )

            local_asr = compose_local_asr_application(
                settings_provider=local_asr_application_settings,
                runtime_provider=lambda: pipeline.local_asr_runtime,
                self_capture_provider=lambda: pipeline.self_capture,
                peer_provider=lambda: require_peer().owner,
                provisioning_provider=require_provisioning,
                validate_gpu_activation=lambda current: validate_gpu_activation("peer", current),
                dashboard_enabled_sink=presentation.set_dashboard_stt_enabled,
                dashboard_needs_key_sink=presentation.set_dashboard_stt_needs_key,
                message_sink=show_short_message,
                error_sink=lambda key: show_short_message(key, is_error=True),
                notice_sink=presentation.set_dashboard_local_stt_notice,
                rebuild_self_provider=lambda: (
                    require_runtime_components().provider_runtime.effects.rebuild_self_stt(
                        settings.require_committed()
                    )
                ),
                resume_self=lambda: require_self_application().resume_after_model_install(),
                resume_peer=resume_peer_after_cpu_repair,
                load_log_sink=require_local_asr_diagnostics().log_load_result,
            )
        return local_asr

    def stt_requires_secret(provider: STTProviderName) -> bool:
        return provider in {
            STTProviderName.DEEPGRAM,
            STTProviderName.GEMINI_TRANSCRIBE,
            STTProviderName.ELEVENLABS_SCRIBE,
            STTProviderName.QWEN_AUDIO,
            STTProviderName.SONIOX,
            STTProviderName.ROLLING_FREE,
        }

    def dashboard_stt_needs_key(stt_available: bool) -> bool:
        value = current_settings()
        if value is None:
            return not stt_available
        if uses_direct_voice(value, "self"):
            return False
        return stt_requires_secret(STTProviderName(value.intent.stt.provider)) and not stt_available

    def publish_osc_state_from_runtime() -> None:
        if vrc_mic_sync is not None:
            vrc_mic_sync.publish_delta()

    def on_self_capture_state(snapshot: SelfCaptureSessionSnapshot) -> None:
        nonlocal last_self_capture_lifecycle, last_self_capture_desired_active
        provider_status = getattr(snapshot.provider_status, "value", snapshot.provider_status)
        capture_state = getattr(snapshot.state, "value", snapshot.state)
        if snapshot.failure_reason is not None or capture_state == "faulted":
            lifecycle = "failed"
        elif provider_status == "releasing" or capture_state == "stopping":
            lifecycle = "stopping"
        elif capture_state in {"admission_pending", "starting"}:
            lifecycle = "preparing"
        elif provider_status == "failed":
            lifecycle = "failed"
        elif provider_status == "pending":
            lifecycle = "pending"
        elif provider_status == "ready" and snapshot.desired_active and snapshot.effective_active:
            lifecycle = "committed"
        else:
            lifecycle = "idle"
        if lifecycle != last_self_capture_lifecycle:
            if lifecycle == "failed":
                cause = (
                    snapshot.failure_reason.value
                    if snapshot.failure_reason is not None
                    else "unavailable"
                )
                log_basic(
                    "[STT] Recognition unavailable "
                    f"provider={snapshot.provider_id or 'none'} cause={cause}",
                    level=logging.WARNING,
                )
            elif lifecycle == "committed":
                log_basic(f"[STT] Recognition active provider={snapshot.provider_id or 'unknown'}")
            elif lifecycle == "idle" and last_self_capture_lifecycle == "committed":
                log_basic("[STT] Recognition stopped")
            last_self_capture_lifecycle = lifecycle
        if lifecycle == "failed":
            status = "failed"
        elif lifecycle == "stopping":
            status = "stopping"
        elif not snapshot.desired_active:
            status = "disconnected"
        elif lifecycle == "committed":
            status = "connected"
        else:
            status = "connecting"
        presentation.set_dashboard_capture_status(status)
        require_local_asr().adapters.notice.sync()
        publish_osc_state_from_runtime()
        control_events.publish(
            {"topic": "capture", "channel": "self", "generation": snapshot.generation}
        )
        if (
            last_self_capture_desired_active is not None
            and last_self_capture_desired_active != snapshot.desired_active
        ):
            schedule_local_translation_demand(self_capture_active=snapshot.desired_active)
        last_self_capture_desired_active = snapshot.desired_active

    def on_peer_capture_state(snapshot: PeerCaptureSessionSnapshot) -> None:
        require_peer().owner.on_runtime_state_changed(snapshot)
        publish_osc_state_from_runtime()
        control_events.publish(
            {"topic": "capture", "channel": "peer", "generation": snapshot.generation}
        )

    def require_self_application() -> SelfCaptureApplicationOwner:
        nonlocal self_application
        if self_application is None:
            self_application = SelfCaptureApplicationOwner(
                settings_provider=lambda: (
                    SelfCaptureApplicationSettings(
                        config=build_self_capture_session_config_from_vnext(canonical),
                        provider_id=(
                            canonical.intent.translation.self_voice_route
                            if uses_direct_voice(canonical, "self")
                            else canonical.intent.stt.provider
                        ),
                        qwen_region=canonical.intent.translation.qwen.region,
                    )
                    if (canonical := settings.canonical) is not None
                    else None
                ),
                runtime_available=lambda: pipeline.self_translation_channel is not None,
                capture_owner=lambda: require_runtime_components().self_capture_owner(),
                capture_owner_if_created=lambda: pipeline.self_capture,
                reset_local_pending=lambda: require_local_asr().cpu_repair.reset_self(),
                clear_gpu_pending=lambda: require_gpu().clear_pending("self"),
                overlay_state_provider=lambda: require_overlay().snapshot.state,
                mark_promo_eligible=lambda: (
                    pipeline.self_translation_channel.mark_promo_eligible()
                    if pipeline.self_translation_channel is not None
                    else None
                ),
                dashboard_enabled_sink=presentation.set_dashboard_stt_enabled,
                dashboard_needs_key_sink=presentation.set_dashboard_stt_needs_key,
                dashboard_needs_key=dashboard_stt_needs_key,
                state_sink=on_self_capture_state,
                sync_effective_flags=sync_effective_flags,
                sync_local_notice=lambda: require_local_asr().adapters.notice.sync(),
                log_basic=log_basic,
                log_diagnostic=lambda message, level: log_diagnostic(
                    message,
                    level=level,
                ),
            )
        return self_application

    async def stop_self_capture() -> None:
        await require_self_application().set_enabled(False)

    def require_vrc_mic_sync() -> OscControlIntegrationOwner:
        nonlocal vrc_mic_sync
        if vrc_mic_sync is None:

            def osc_state() -> object:
                value = current_settings()
                if value is None:
                    if settings.canonical is None:
                        raise RuntimeError("Settings are not loaded")
                    return state_from_settings(settings.require_canonical())
                self_capture = pipeline.self_capture
                peer_owner = require_peer().owner
                return state_from_settings(
                    value,
                    self_capture=bool(
                        self_capture is not None and self_capture.snapshot.desired_active
                    ),
                    peer_capture=bool(peer_owner.snapshot().effective_enabled),
                    translation=bool(
                        managed_account is not None
                        and managed_account.translation.state_provider().translation_enabled
                    ),
                    captions=settings.overlay_enabled(),
                )

            def language_state() -> tuple[str, str, str, str]:
                value = current_settings()
                if value is None:
                    return ("ko", "en", "en", "ko")
                return (
                    value.intent.languages.source_language,
                    value.intent.languages.target_language,
                    value.intent.languages.peer_source_language,
                    value.intent.languages.peer_target_language,
                )

            def osc_ui_state(
                control: OscControlPresentationName,
            ) -> OscControlPresentationState:
                value = current_settings()
                if value is None:
                    if settings.canonical is None:
                        raise RuntimeError("Settings are not loaded")
                    value = settings.require_canonical()
                return osc_control_presentation_state(
                    value,
                    canonical_state=osc_state(),
                    changed_control=control,
                    self_capture_effective=bool(
                        pipeline.self_capture is not None
                        and pipeline.self_capture.snapshot.effective_active
                    ),
                )

            vrc_mic_sync = compose_vrc_mic_sync(
                state_provider=lambda: pipeline.vrc_mic_state,
                gate_provider=lambda: pipeline.vrc_mic_audio_gate,
                log_diagnostic=lambda message, level: log_diagnostic(
                    message,
                    level=level,
                ),
                error_sink=log_error,
                settings_provider=current_settings,
                apply_settings=lambda next_settings: require_settings_application().apply(
                    next_settings,
                    reload_settings_view=False,
                ),
                apply_mutation=lambda mutate, is_current: application.control().apply_mutation(
                    mutate, is_current
                ),
                application_provider=lambda: application,
                sender_provider=lambda: pipeline.sender,
                osc_state_provider=osc_state,
                ui_state_provider=osc_ui_state,
                ui_state_sink=presentation.project_osc_control_state,
                language_state_provider=language_state,
                translation_model_normalizer=settings.materialize_translation,
                connection_changed=lambda: (
                    vrchat_presence.connection_changed() if vrchat_presence is not None else None
                ),
                local_listener_probe=getattr(vrchat_osc_presence, "observe", None),
            )
        return vrc_mic_sync

    async def set_peer_capture_enabled(enabled: bool) -> object:
        return await require_peer().owner.set_enabled(enabled)

    def peer_capture_session() -> object | None:
        components = pipeline.current
        return components.resource_owner.peer_capture if components is not None else None

    def require_audio_test() -> AudioTestRuntime:
        nonlocal audio_test
        if audio_test is None:
            audio_test = compose_audio_test_runtime(
                settings_provider=lambda: settings.canonical,
                capture_control=AudioTestCaptureControl(
                    self_capture_provider=lambda: pipeline.self_capture,
                    local_pending_provider=lambda: require_local_asr().self_pending,
                    set_self_enabled=require_self_application().set_enabled,
                    peer_owner_provider=lambda: peer.owner if peer is not None else None,
                    peer_capture_provider=peer_capture_session,
                    set_peer_enabled=set_peer_capture_enabled,
                    temporary_microphone=lambda: capture_factory.microphone.temporary_usage,
                    interrupt_microphone=lambda: (
                        capture_factory.microphone.interrupt_temporary_usage()
                    ),
                ),
                log_sink=log_basic,
                log_diagnostic=log_diagnostic,
                diagnostic_sink=lambda message, level, exception: log_diagnostic(
                    message,
                    level=level,
                    exception=exception,
                ),
                error_sink=log_error,
            )
        return audio_test

    def require_manual_typing() -> ManualTypingOwner:
        nonlocal manual_typing
        if manual_typing is None:

            def output_provider():
                return pipeline.translation_output_projection

            def completion_provider(utterance_id: object) -> object | None:
                owner = pipeline.self_translation_channel
                runtime = getattr(owner, "runtime", None)
                tasks = getattr(runtime, "translation_tasks", None)
                return tasks.get(utterance_id) if isinstance(tasks, dict) else None

            manual_typing = create_manual_typing_owner(
                output_provider=output_provider,
                completion_provider=completion_provider,
                log_diagnostic=log_diagnostic,
                idle_timeout_seconds=MANUAL_INPUT_TYPING_IDLE_TIMEOUT_S,
                submit_timeout_seconds=MANUAL_SUBMIT_TYPING_TIMEOUT_S,
            )
        return manual_typing

    async def submit_clipboard(text: str) -> None:
        owner = pipeline.self_translation_channel
        if owner is not None and not contains_invitation(text):
            await owner.submit_text(text, source="Clipboard")

    def require_clipboard() -> ClipboardAutoTranslationOwner:
        nonlocal clipboard
        if clipboard is None:
            clipboard = ClipboardAutoTranslationOwner(
                watcher_factory=create_clipboard_watcher,
                submit_text=submit_clipboard,
                failure_sink=log_error,
                platform_provider=lambda: sys.platform,
            )
        return clipboard

    async def sync_clipboard() -> None:
        canonical = settings.canonical
        await require_clipboard().sync(
            enabled=bool(
                canonical is not None and canonical.intent.clipboard.auto_translate_enabled
            )
        )

    def require_projection() -> SettingsProjectionOwner:
        nonlocal settings_projection
        if settings_projection is None:
            settings_projection = SettingsProjectionOwner(
                presentation=presentation,
                config_path=config_path,
                current_settings=current_settings,
            )
        return settings_projection

    def sync_ui_from_settings() -> None:
        canonical = settings.canonical
        if canonical is None:
            return
        languages = canonical.intent.languages
        presentation.set_dashboard_languages(
            source_language=languages.source_language,
            secondary_source_language=languages.secondary_source_language,
            target_language=languages.target_language,
            secondary_target_language=languages.secondary_target_language,
            peer_source_language=languages.peer_source_language,
            peer_target_language=languages.peer_target_language,
            peer_source_mode=languages.peer_source_mode,
            recent_source_languages=languages.recent_source_languages,
            recent_target_languages=languages.recent_target_languages,
            self_secondary_source_language_codes=self_secondary_source_language_codes(canonical),
            peer_auto_detect_available=(
                stt_supports_auto_language_detection(
                    canonical.intent.peer_stt.provider,
                    rolling_members=canonical.intent.stt.cloud_free_tier_providers,
                )
            ),
        )
        loaded = require_projection().render(settings.canonical)
        if loaded:
            with contextlib.suppress(Exception):
                presentation.set_settings_overlay_calibration(require_calibration().current)
        refresh_overlay_presentation()

    def active_local_asr_change(
        base: AppSettingsVNext,
        next_value: AppSettingsVNext,
    ) -> bool:
        local_providers = LOCAL_CPU_PROVIDERS | LOCAL_GPU_PROVIDERS
        self_owner = pipeline.self_capture
        self_changed = (
            self_owner is not None
            and self_owner.snapshot.desired_active
            and not uses_direct_voice(base, "self")
            and not uses_direct_voice(next_value, "self")
            and (
                base.intent.stt.provider in local_providers
                or next_value.intent.stt.provider in local_providers
            )
            and build_self_stt_runtime_signature_from_vnext(base)
            != build_self_stt_runtime_signature_from_vnext(next_value)
        )
        peer_changed = (
            peer_runtime_desired()
            and not uses_direct_voice(base, "peer")
            and not uses_direct_voice(next_value, "peer")
            and (
                base.intent.peer_stt.provider in local_providers
                or next_value.intent.peer_stt.provider in local_providers
            )
            and build_peer_stt_runtime_signature_from_vnext(base)
            != build_peer_stt_runtime_signature_from_vnext(next_value)
        )
        return self_changed or peer_changed

    def require_settings_application() -> SettingsApplicationOwner:
        nonlocal settings_application
        if settings_application is None:
            settings_application = SettingsApplicationOwner(
                settings=settings,
                projection=require_projection(),
                runtime_effects=SettingsRuntimeEffectsAdapter(
                    state=effects_state,
                    settings=settings,
                    presentation=presentation,
                    runtime_logging=runtime_logging,
                    asr_diagnostics=require_local_asr_diagnostics(),
                    pipeline=pipeline,
                    runtime_signatures=signatures,
                    audio_test=require_audio_test(),
                    clipboard=require_clipboard(),
                    provisioning=require_provisioning(),
                    gpu=require_gpu(),
                    vrc_mic_sync=require_vrc_mic_sync(),
                    projection=require_projection(),
                    github_prompt=require_github_prompt,
                    desktop_overlay=require_desktop(),
                    calibration=require_calibration(),
                    overlay=require_overlay(),
                    overlay_state_provider=overlay_state,
                    peer=require_peer(),
                    self_capture=lambda: pipeline.self_capture,
                    clear_local_pending=lambda: (
                        require_local_asr().cpu_repair.clear_if_provider_switched_away()
                    ),
                    replace_self_stt=lambda smooth: require_self_application().replace_provider(
                        smooth_local=smooth
                    ),
                    rebuild_managed_gemma=lambda: provider_runtime.llm_rebuild.rebuild(),
                    sync_photo=lambda: sync_photo_policy(),
                    sync_voice_authority=sync_voice_authority,
                ),
                sync_ui=sync_ui_from_settings,
                mutation_service_provider=lambda: None,
                consume_superseded_settings=signatures.consume_superseded,
                active_local_asr_change=active_local_asr_change,
                success_sink=log_basic,
            )
        return settings_application

    def merge_provider_settings(pending):
        value = settings.committed_settings or current_settings()
        if value is None:
            return copy.deepcopy(pending)
        merged = _copy_provider_prompt_apply_fields(pending, copy.deepcopy(value))
        if (
            not stt_supports_auto_language_detection(
                merged.intent.peer_stt.provider,
                rolling_members=merged.intent.stt.cloud_free_tier_providers,
            )
            and merged.intent.languages.peer_source_mode == "auto"
        ):
            merged = replace(
                merged,
                intent=replace(
                    merged.intent,
                    languages=replace(merged.intent.languages, peer_source_mode="manual"),
                ),
            )
        return merged

    def capture_runtime_signatures_before_mutation() -> None:
        value = current_settings()
        if value is None:
            return
        signatures.capture_peer_before_canonical_mutation(
            value,
            canonical=canonical_settings(value),
            peer=require_peer().owner,
        )

    def sync_non_provider_signatures(_value=None) -> None:
        effects_state.audio_test_signature = AudioTestRuntime.audio_signature(settings.canonical)

    def sync_stt_signature_caches(value) -> None:
        signatures.sync_stt(
            value,
            canonical=canonical_settings(value),
            peer=require_peer().owner,
            peer_translation_enabled=settings.peer_translation_enabled(),
        )
        sync_non_provider_signatures()

    def record_initial_llm_binding(value: AppSettingsVNext, provider: object | None) -> None:
        if provider is None:
            signatures.mark_llm_retry()
        else:
            signatures.sync_llm(value, pipeline.llm_runtime)
        sync_non_provider_signatures()

    def require_provider_verifier() -> ProviderVerifierPort:
        nonlocal provider_verifier
        if provider_verifier is None:
            provider_verifier = create_provider_verifier()
        return provider_verifier

    def require_provider_settings() -> ProviderSettingsOwner:
        nonlocal provider_settings
        if provider_settings is None:
            provider_settings = ProviderSettingsOwner(
                settings=settings,
                binding=ProviderVerificationBindingOwner(
                    context_provider=lambda provider: provider_verification_context(
                        current_settings(),
                        provider,
                        low_latency=(FIXED_TRANSLATION_POLICY.fast_translation_enabled),
                    ),
                ),
                secret_store_factory=lambda value: create_sync_secret_store_adapter(
                    create_secret_store(
                        value.intent.secrets,
                        config_path=config_path,
                    )
                ),
                active_secret_provider=lambda value, secret_key: create_secret_store(
                    value.intent.secrets,
                    config_path=config_path,
                ).get(secret_key),
                results=require_settings_application().results,
                secret_binding=stt_credentials,
            )
        return provider_settings

    def require_credential_verification() -> ProviderCredentialVerificationInteractionOwner:
        nonlocal credential_verification
        if credential_verification is None:
            credential_verification = create_provider_credential_verification_interaction_owner(
                verifier=require_provider_verifier(),
                selected_model_provider=lambda provider: (
                    require_provider_settings().binding.selected_model(provider)
                ),
                connection_provider=lambda provider: resolve_alibaba_connection(
                    "beijing" if provider == "alibaba_beijing" else "singapore",
                    getattr(
                        require_provider_settings().settings.canonical.intent.translation.qwen,
                        "beijing" if provider == "alibaba_beijing" else "singapore",
                    ),
                ),
                low_latency=(FIXED_TRANSLATION_POLICY.fast_translation_enabled),
            )
        return credential_verification

    def github_save_failure(
        failure_context: str,
        exc: Exception,
    ) -> None:
        log_basic(
            "[GitHubStar] Failed to persist prompt state",
            level=logging.WARNING,
        )

    def github_diagnostic(
        event: str,
        metadata: Mapping[str, object],
    ) -> None:
        diagnostics = metadata.get("diagnostics")
        if isinstance(diagnostics, ErrorDiagnostics):
            runtime_logging.emit_failure(diagnostics, severity="warning", disposition="degraded")
        else:
            log_diagnostic(
                f"[Lifecycle][GithubStarPromptRuntime] event={event}",
                level=logging.WARNING,
            )

    def require_github_prompt() -> GithubStarPromptOwner:
        nonlocal github_prompt
        if github_prompt is None:
            github_prompt = compose_github_star_prompt_owner(
                settings=settings,
                transaction_result_sink=(require_settings_application().results.set),
                save_failure_sink=github_save_failure,
                runtime_diagnostics_sink=github_diagnostic,
                mutation_service_provider=lambda: None,
            )
        return github_prompt

    def telemetry_diagnostic(
        event: str,
        metadata: Mapping[str, object],
    ) -> None:
        diagnostics = metadata.get("diagnostics")
        if isinstance(diagnostics, ErrorDiagnostics):
            runtime_logging.emit_failure(diagnostics, severity="warning", disposition="degraded")

    def telemetry_service() -> AppActiveDayTelemetryService:
        return AppActiveDayTelemetryService(
            HttpAppActiveDayTelemetryClient(),
            diagnostics_sink=telemetry_diagnostic,
        )

    def vrchat_probe_port() -> int | None:
        if vrc_mic_sync is None:
            return None
        connection = vrc_mic_sync.output_snapshot()
        if connection["effective_mode"] == "off" or connection["local_availability"] == "starting":
            return None
        if vrc_mic_sync.effective_send_host not in {"127.0.0.1", "localhost"}:
            return None
        port = connection["effective_send_port"]
        return port if isinstance(port, int) else None

    def require_vrchat_presence() -> VrchatOscPresenceProbeOwner:
        nonlocal vrchat_presence
        if vrchat_presence is None:
            vrchat_presence = create_vrchat_osc_presence_probe_owner(
                presence_provider=lambda: vrchat_osc_presence,
                port_provider=vrchat_probe_port,
                publish_notice=presentation.set_dashboard_vrchat_osc_notice,
                diagnostics_sink=lambda _event, _metadata, exception: log_diagnostic(
                    "[OSC] VRChat OSC presence probe failed",
                    level=logging.WARNING,
                    exception=exception,
                ),
            )
        return vrchat_presence

    def require_audio_diagnostics() -> AudioDiagnosticsApplicationOwner:
        nonlocal audio_diagnostics
        if audio_diagnostics is None:
            audio_diagnostics = AudioDiagnosticsApplicationOwner(
                presentation=presentation,
                runtime_logging=runtime_logging,
            )
        return audio_diagnostics

    stt_credentials = STTCredentials()

    def build_local_asr_factory(
        secrets: object,
    ) -> LocalASRProviderRuntimeFactory:
        return LocalASRProviderRuntimeFactory(
            provider_factory=SharedSTTProviderFactory(
                secrets=secrets,
                clock=clock,
                reset_deadline_s=STT_RESET_DEADLINE_S,
                gpu_model_path=None,
                stt_credentials=stt_credentials,
                on_final_transcript_suppressed=(
                    require_audio_diagnostics().on_final_transcript_suppressed
                ),
                runtime_logging=runtime_logging.service,
                fault_profile_provider=lambda: (
                    require_audio_diagnostics().stt_fault_profile
                    if require_audio_diagnostics().debug_allowed()
                    else "none"
                ),
            ),
            provisioning=require_provisioning(),
            clock=clock,
            state_changed=lambda snapshot: require_gpu().observe_runtime(snapshot),
            diagnostic_sink=(require_local_asr_diagnostics().provider_runtime_diagnostic),
        )

    def gpu_recovery_request(
        canonical: AppSettingsVNext,
        *,
        reason: Literal["manual_retry", "settings_restart"],
        plan: ProviderRuntimeApplyPlan | None,
        peer_enabled: bool,
    ) -> GpuProviderRecoveryApplicationRequest:
        if reason == "settings_restart" and plan is None:
            raise RuntimeError("settings GPU recovery requires a runtime apply plan")
        gpu_device_id = canonical.intent.stt.gpu_device_id
        return GpuProviderRecoveryApplicationRequest(
            device_id=gpu_device_id,
            reason=reason,
            self_gpu_selected=(
                not uses_direct_voice(canonical, "self")
                and canonical.intent.stt.provider in LOCAL_GPU_PROVIDERS
            ),
            peer_gpu_selected=(
                not uses_direct_voice(canonical, "peer")
                and canonical.intent.peer_stt.provider in LOCAL_GPU_PROVIDERS
            ),
            self_desired=bool(
                pipeline.self_capture is not None and pipeline.self_capture.snapshot.desired_active
            ),
            peer_enabled=peer_enabled,
            self_config_factory=lambda: build_self_capture_session_config_from_vnext(canonical),
            peer_config_factory=lambda: build_peer_capture_session_config_from_vnext(canonical),
            self_request_factory=lambda: build_self_stt_provider_request_from_vnext(
                canonical,
                warmup=True,
            ),
            peer_request_factory=lambda config: build_peer_stt_provider_request(
                config,
                gpu_device_id=gpu_device_id,
                warmup=True,
            ),
            ensure_self_switch=lambda: replace_self_stt_for_settings(canonical, True),
            refresh_self=lambda: (
                require_runtime_components().provider_runtime.effects.refresh_self_stt(canonical)
            ),
            refresh_peer=lambda: require_runtime_components().provider_runtime.effects.refresh_peer(
                canonical
            ),
            should_refresh_self=bool(plan is not None and plan.should_refresh_self_stt),
            should_refresh_peer=bool(plan is not None and plan.should_refresh_peer),
            active_channels_only=bool(plan is not None and plan.preset),
        )

    async def suspend_gpu_consumers(
        channels: tuple[GpuASRChannel, ...],
    ) -> None:
        if "self" in channels and pipeline.self_capture is not None:
            snapshot = await pipeline.self_capture.suspend_provider_consumer()
            on_self_capture_state(snapshot)
        peer_owner = require_peer().owner.runtime
        if "peer" in channels and peer_owner is not None:
            await peer_owner.suspend_provider_consumer()

    def on_gpu_recovery_diagnostic(
        diagnostic: GpuProviderRecoveryDiagnostic,
    ) -> None:
        fields = [
            f"outcome={diagnostic.outcome}",
            f"reason={diagnostic.reason}",
            f"channels={','.join(diagnostic.channels) or 'none'}",
        ]
        if diagnostic.failure_type is not None:
            fields.append(f"failure_type={diagnostic.failure_type}")
        log_basic(
            f"[GPU ASR] provider_recovery {' '.join(fields)}",
            level=(
                logging.WARNING
                if diagnostic.outcome in {"failed", "prepare_failed"}
                else logging.INFO
            ),
        )

    def require_gpu_recovery() -> GpuProviderRecoveryApplicationOwner:
        nonlocal gpu_recovery
        if gpu_recovery is None:
            gpu_recovery = create_gpu_provider_recovery_application_owner(
                runtime_provider=local_asr_runtime,
                pending_provider=lambda: require_gpu().snapshot.pending_channels,
                pending_clear=require_gpu().complete_manual_recovery,
                failure_sink=lambda reason: require_gpu().set_ui_state(
                    "activation_failed",
                    publish_notice=True,
                    origin=("manual_retry" if reason == "manual_retry" else "settings_apply"),
                ),
                runtime_state_sink=lambda snapshot: require_gpu().observe_runtime(snapshot),
                quiesce=suspend_gpu_consumers,
                self_owner_factory=(require_runtime_components().self_capture_owner),
                peer_owner_provider=lambda: require_peer().owner.runtime,
                self_state_sink=on_self_capture_state,
                diagnostic_sink=on_gpu_recovery_diagnostic,
            )
        return gpu_recovery

    capture_factory = CaptureOwnerFactory(
        canonical_provider=lambda: None if current_settings() is None else current_canonical(),
        self_admission=create_self_capture_admission_adapter(
            state_provider=(require_local_asr().adapters.state.self_admission),
            validate_gpu_activation=lambda: validate_gpu_activation("self"),
            effect_sink=(require_local_asr().adapters.effects.apply_self_admission),
        ),
        admit_peer_local=lambda: require_local_asr().readiness.admit_peer(),
        peer_target_resolver=create_peer_capture_target_resolver_adapter(
            own_inventory_read=lambda work: control.voice_execution.own_inventory_read(work)
        ),
        clock=clock,
        log_basic=log_basic,
        log_diagnostic=log_diagnostic,
        source_wrapper=lambda source: (
            require_audio_diagnostics().capture_adapter().wrap_source(source)
        ),
        self_state_sink=on_self_capture_state,
        self_diagnostic_sink=(require_audio_diagnostics().capture_adapter().self_capture),
        peer_state_sink=on_peer_capture_state,
        peer_diagnostic_sink=require_peer().owner.on_runtime_diagnostic,
        local_asr_diagnostic_sink=(require_local_asr_diagnostics().transition_diagnostic),
    )

    def self_capture_owner() -> SelfCaptureSessionOwner:
        return _require_self_capture_owner(pipeline, capture_factory)

    def require_managed_account() -> ManagedAccountComponents:
        if managed_account is None:
            raise RuntimeError("managed-account composition is incomplete")
        return managed_account

    def managed_release() -> ManagedOpenRouterReleaseRuntime:
        return require_managed_account().release

    def set_managed_pending(pending: bool) -> None:
        require_managed_account().auth.set_pending(pending)

    def managed_pending() -> bool:
        return bool(managed_account is not None and managed_account.auth.pending)

    def managed_delegate_ready() -> None:
        require_managed_account().usage.delegate_ready()

    async def refresh_managed_usage() -> None:
        await require_managed_account().usage.refresh_best_effort()

    async def refresh_peer_for_settings(value: AppSettingsVNext) -> None:
        peer_runtime = require_peer()
        await peer_runtime.owner.refresh_runtime_with_config(
            build_peer_capture_session_config_from_vnext(canonical_settings(value)),
            state=peer_runtime.state_for(peer_application_settings(value)),
        )

    async def replace_self_stt_for_settings(value: AppSettingsVNext, smooth: bool) -> None:
        await require_self_application().replace_provider_with_config(
            build_self_capture_session_config_from_vnext(canonical_settings(value)),
            smooth_local=smooth,
        )

    async def recover_gpu(value, plan: ProviderRuntimeApplyPlan) -> None:
        result = await require_gpu_recovery().recover(
            lambda: gpu_recovery_request(
                settings.project(value, authoritative=True),
                reason="settings_restart",
                plan=plan,
                peer_enabled=settings.peer_translation_enabled(),
            )
        )
        if result.status != "applied":
            raise ProviderRuntimeConvergenceError(
                f"GPU settings restart {result.status}",
                causes=(
                    (result.failure_diagnostics,) if result.failure_diagnostics is not None else ()
                ),
            )

    chatgpt_session = ChatGptSession(secret_store=create_settings_secret_store)
    chatgpt_account = ChatGptAccountOwner(
        session=chatgpt_session,
        locale_provider=lambda: (
            settings.canonical.intent.ui.locale if settings.canonical is not None else None
        ),
    )

    installation_auth = InstallationAuth()
    relay_token_owner = compose_relay_token_owner(
        settings=settings, config_path=config_path, installation_auth=installation_auth
    )
    photo_source = current_runtime_layout().host_kind == "source"
    relay_override = os.environ.get("PURIPULY_AGENT_RELAY_URL")
    photo_provider = PhotoProviderAdapter(
        session=chatgpt_session,
        secret_store=create_settings_secret_store,
        token_owner=relay_token_owner,
        installation_id=relay_token_owner.installation_id,
        broker_base_url=lambda: agent_broker_url(settings.require_canonical()),
        relay_endpoint=(
            DEFAULT_PHOTO_RELAY_ENDPOINT
            if relay_override is None
            else relay_override.removesuffix("/respond") + "/photo"
        ),
        allow_loopback_http=photo_source,
        benchmark_route=os.environ.get("PURIPULY_PHOTO_BENCHMARK_ROUTE") if photo_source else None,
        selected_route=lambda: (
            settings.canonical.intent.photo.route if settings.canonical is not None else "managed"
        ),
        photo_settings=lambda: settings.require_canonical().intent.photo,
        calibration_path=Path(config_path).with_suffix(".photo-coordinates.json"),
        helium=HeliumQuota(Path(config_path).with_suffix(".photo-helium.json")),
    )

    def photo_diagnostic(stage: str, fields: dict) -> None:
        if "model" in fields and fields["model"] not in PHOTO_MODELS:
            fields = {**fields, "model": "unknown"}
        values = " ".join(
            f"{key}={value:.3f}" if isinstance(value, float) else f"{key}={value}"
            for key, value in fields.items()
            if key
            in {
                "photo_id",
                "attempt_id",
                "block_id",
                "duration_ms",
                "request_elapsed_ms",
                "image_base64_bytes",
                "output_blocks",
                "corrected_blocks",
                "excluded_blocks",
                "outcome",
                "model",
                "failure_code",
                "generation",
                "pid",
                "interaction",
                "reason",
                "hand",
                "facing_deg",
                "forward_deg",
                "distance_m",
                "progress",
            }
            and isinstance(value, (str, int, float))
        )
        runtime_logging.emit_diagnostic(f"[Photo] {stage} {values}")

    async def resolve_photo_route():
        current = settings.canonical
        if current is not None and not current.intent.photo.enabled:
            return None
        return await photo_provider.resolve_route()

    async def discard_translated_photo(capture) -> None:
        current = settings.canonical
        if current is None or not current.intent.photo.delete_translated:
            return
        await run_owned_thread_call(lambda: recycle_captured_photo(capture))

    async def photo_status(*, refresh: bool = True) -> PhotoStatusSnapshot:
        kind = photo_route_kind(await photo_provider.resolve_route())
        if kind == "custom":
            return PhotoStatusSnapshot(kind, coordinates=photo_provider.custom_coordinates)
        gemini = photo_provider.selected_route() == "gemini"
        managed = kind == "managed" or (
            gemini and photo_provider.photo_settings().gemini_fallback == "managed"
        )
        allowance = None
        if managed:
            allowance = (
                await photo_provider.allowance() if refresh else photo_provider.cached_allowance()
            )
        return PhotoStatusSnapshot(
            kind,
            remaining=allowance[0] if allowance else None,
            allowance=allowance[1] if allowance else None,
            helium_remaining=photo_provider.helium.remaining if gemini else None,
        )

    photo_owner = PhotoApplicationOwner(
        resolve_route=resolve_photo_route,
        enabled=lambda: settings.canonical is not None and settings.canonical.intent.photo.enabled,
        discard_translated=discard_translated_photo,
        provision_fonts=lambda language: provision_photo_fonts(
            language, settings.require_canonical().intent.ui.locale, photo_diagnostic
        ),
        target_language=lambda: (
            settings.canonical.intent.languages.source_language
            if settings.canonical is not None
            else "ko"
        ),
        diagnostic=photo_diagnostic,
        wrist_calibration_path=Path(config_path).parent / "photo-wrist-calibration.json",
    )
    chatgpt_session.status_changed = photo_owner.notify_policy_changed

    async def sync_photo_policy() -> None:
        photo_owner.notify_policy_changed()
        await photo_owner.wait_policy_applied()

    async def photo_key_changed() -> None:
        control.notify_secret_change()
        photo_owner.notify_policy_changed(route_changed=photo_provider.selected_route() == "custom")
        await photo_owner.wait_policy_applied()

    def translation_runtime_enabled() -> bool:
        owner = pipeline.translation_runtime_configuration
        return owner.snapshot().value.translation_enabled if owner is not None else False

    def legacy_text_voice_requested() -> bool:
        if not translation_runtime_enabled():
            return False
        current = settings.canonical
        return not uses_direct_voice(current, "self") or (
            not uses_direct_voice(current, "peer") and peer_activation_requested()
        )

    def direct_voice_state() -> tuple[bool, bool]:
        selected = uses_direct_voice(settings.canonical, "self")
        return selected, selected and direct_voice_ready()

    async def sync_self_direct_voice() -> None:
        voice = pipeline.direct_voice
        if voice is None or not voice.selected("self"):
            return
        if not translation_runtime_enabled():
            previous = voice.retire("self")
            if previous is not None:
                await previous.close()
        elif (
            not voice.active("self")
            and pipeline.self_capture is not None
            and pipeline.self_capture.snapshot.desired_active
        ):
            await require_self_application().replace_provider()

    async def on_gemini_key_changed() -> None:
        voice = pipeline.direct_voice
        value = settings.canonical
        if voice is None or value is None:
            return
        voice.credentials_changed()
        if uses_direct_voice(value, "self"):
            on_llm_availability_changed(False)
        if uses_direct_voice(value, "peer"):
            presentation.set_dashboard_peer_needs_key(voice.credential_status() == "missing")
            peer_owner = require_peer().owner
            runtime = peer_owner.runtime
            if runtime is not None and peer_activation_requested():
                config = build_peer_capture_session_config_from_vnext(value)

                async def sync_peer_direct_voice() -> None:
                    await runtime.apply_policy(
                        config=config, desired_active=False, stop_mode="release"
                    )
                    if voice.ready():
                        await peer_owner.refresh_dependencies()
                    else:
                        peer_owner.sync_effective_flags()
                        refresh_overlay_presentation()

                outcomes = await asyncio.gather(
                    sync_self_direct_voice(), sync_peer_direct_voice(), return_exceptions=True
                )
                failures = [item for item in outcomes if isinstance(item, BaseException)]
                if failures:
                    raise BaseExceptionGroup("Gemini voice credential rebind failed", failures)
                return
        await sync_self_direct_voice()

    llm_connection_readiness = LlmConnectionReadinessOwner(
        llm_provider=lambda: (
            pipeline.llm_runtime.provider if pipeline.llm_runtime is not None else None
        ),
        translation_enabled=legacy_text_voice_requested,
        idle_connections_needed=lambda: not uses_direct_voice(settings.canonical, "self"),
    )

    def on_llm_availability_changed(needs_key: bool) -> None:
        current = settings.canonical
        if current is not None:
            if uses_direct_voice(current, "self"):
                presentation.set_dashboard_stt_needs_key(False)
                voice = pipeline.direct_voice
                presentation.set_dashboard_translation_needs_key(
                    voice is not None and voice.credential_status() == "missing"
                )
                llm_connection_readiness.sync()
                return
            translation = current.intent.translation
            provider = provider_llm_for_translation(translation.model, translation.connection)
            verification_provider = None
            if translation.connection == "official_byok":
                verification_provider = {
                    "openai": "openai",
                    "deepseek": "deepseek",
                }.get(provider)
            elif (
                translation.connection in {"openrouter", "openrouter_korea"}
                and translation.openrouter_selected_source == "byok"
            ):
                verification_provider = "openrouter"
            if verification_provider is not None:
                entry = getattr(current.state.provider_verification, verification_provider)
                needs_key = needs_key or entry.status != "verified"
            elif needs_key:
                auth_state = require_managed_account().auth_runtime.state()
                if auth_state.managed_selected:
                    needs_key = not auth_state.local_key_available
        presentation.set_dashboard_translation_needs_key(needs_key)
        llm_connection_readiness.sync()

    provider_runtime: ProviderRuntimeComponents = compose_provider_runtime(
        config_path=config_path,
        settings=settings,
        llm_runtime_provider=lambda: pipeline.llm_runtime,
        local_asr_runtime_provider=lambda: pipeline.local_asr_runtime,
        translation_runtime_configuration_provider=(
            lambda: pipeline.translation_runtime_configuration
        ),
        http_extensions=http_extensions,
        self_capture_provider=lambda: pipeline.self_capture,
        self_capture_owner=self_capture_owner,
        peer=lambda: require_peer().owner,
        peer_state=lambda value: require_peer().state_for(peer_application_settings(value)),
        canonical_settings=canonical_settings,
        clear_local_pending=lambda: (
            require_local_asr().cpu_repair.clear_if_provider_switched_away()
        ),
        sync_local_notice=lambda: require_local_asr().adapters.notice.sync(),
        managed_pending_sink=set_managed_pending,
        managed_pending_provider=managed_pending,
        dashboard_managed_pending_sink=(presentation.set_dashboard_managed_auth_pending),
        sync_effective_flags=sync_effective_flags,
        refresh_overlay=refresh_overlay_presentation,
        refresh_peer_runtime=refresh_peer_for_settings,
        replace_self_stt=replace_self_stt_for_settings,
        self_state_sink=on_self_capture_state,
        self_availability=require_self_application().project_availability,
        gpu_recovery=recover_gpu,
        managed_release=managed_release,
        managed_delegate_ready=managed_delegate_ready,
        runtime_logging=runtime_logging,
        translation_needs_key_sink=on_llm_availability_changed,
        usage_refresh=refresh_managed_usage,
        failure_sink=log_error,
        success_sink=log_basic,
        additional_signature_sink=sync_non_provider_signatures,
        managed_gemma=managed_gemma,
        signatures=signatures,
        chatgpt_session=chatgpt_session,
        sync_voice_authority=sync_voice_authority,
        translation_intent_enabled=lambda: bool(
            managed_account is not None and managed_account.translation.intent_enabled
        ),
        reconcile_prepared_translation=lambda: (
            require_managed_account().translation.reconcile_prepared_runtime()
        ),
    )

    def apply_managed_usage_view(state) -> None:
        presentation.set_settings_managed_key_state(
            visible=state.visible,
            remaining_percent=state.remaining_percent,
        )

    def maybe_show_founder_letter(launch_source: str) -> None:
        if launch_source != "letter":
            return
        with contextlib.suppress(Exception):
            presentation.show_founder_letter_dialog()

    def on_translation_runtime_state_changed() -> None:
        llm_connection_readiness.sync()
        require_vrc_mic_sync().publish_delta()
        current_overlay = overlay
        if current_overlay is not None:
            current_overlay.notify_translation_runtime_state_changed()

    managed_account = compose_managed_account(
        config_path=config_path,
        settings=settings,
        installation_auth=installation_auth,
        provider_settings=require_provider_settings(),
        provider_runtime=provider_runtime.runtime,
        verifier=require_provider_verifier(),
        results=require_settings_application().results,
        runtime=ManagedTranslationRuntimeAccess(
            llm_runtime_provider=lambda: pipeline.llm_runtime,
            context_provider=lambda: pipeline.translation_requests,
            translation_runtime_configuration_provider=(
                lambda: pipeline.translation_runtime_configuration
            ),
            rebuild_llm=provider_runtime.llm_rebuild.rebuild,
            ensure_selected=provider_runtime.ensure_selected_translation,
        ),
        ingress_provider=lambda: ingress.frozen,
        pending_sink=presentation.set_dashboard_managed_auth_pending,
        usage_view_sink=apply_managed_usage_view,
        dashboard_sink=presentation.set_dashboard_translation_enabled,
        starting_sink=presentation.set_dashboard_translation_starting,
        runtime_state_changed=on_translation_runtime_state_changed,
        message_sink=lambda key, values: show_short_message(
            key,
            is_error=True,
            **dict(values),
        ),
        qq_dialog_sink=presentation.show_qq_managed_auth_dialog,
        founder_dialog=presentation.show_founder_letter_dialog,
        failure_route=maybe_show_founder_letter,
        log_basic=log_basic,
        log_diagnostic=log_diagnostic,
        log_error=log_error,
        basic_warning_sink=lambda message: log_basic(
            message,
            level=logging.WARNING,
        ),
        diagnostic_warning_sink=lambda message, exception: log_diagnostic(
            message,
            level=logging.WARNING,
            exception=exception,
        ),
        managed_gemma=managed_gemma,
        sync_local_translation_demand=sync_local_translation_demand,
        direct_voice_state=direct_voice_state,
        sync_direct_voice=sync_self_direct_voice,
        retry_direct_voice_credential=lambda: retry_voice_credential("self"),
    )

    provider_application = ProviderApplicationOwner(
        settings=settings,
        runtime=provider_runtime.runtime,
        merge_settings=merge_provider_settings,
        preserve_before_replace=(require_github_prompt().preserve_before_settings_replace),
        sync_ui=sync_ui_from_settings,
        order24_patch_provider=(require_projection().order24_patch_base_and_values),
        apply_order24=(require_settings_application().apply_ui_prompt_clipboard_state),
        remember_order22=require_projection().remember_order22,
        mutation_service_provider=lambda: None,
        results=require_settings_application().results,
        sync_memory=(require_settings_application().runtime_effects.restore_memory),
        capture_runtime_signatures=capture_runtime_signatures_before_mutation,
        sync_stt_signatures=sync_stt_signature_caches,
        consume_superseded_settings=signatures.consume_superseded,
        active_local_asr_change=active_local_asr_change,
        compensate_local_asr=(
            require_settings_application().compensate_failed_local_asr_settings_apply
        ),
        llm_retry_pending=lambda: signatures.last_llm_provider == (),
        mark_llm_retry=signatures.mark_llm_retry,
    )
    require_settings_application().provider_runtime = provider_runtime.runtime

    def install_pipeline(components: RuntimePipelineComponents) -> None:
        replace_translation_runtime_enabled(components.translation_runtime_configuration, False)
        pipeline.install(components)
        on_self_capture_state(components.self_capture.snapshot)
        llm_connection_readiness.sync()

    def peer_sharing_preferences() -> PeerSharingPreferences:
        current = settings.canonical
        if current is None:
            return PeerSharingPreferences()
        return PeerSharingPreferences(
            notice_accepted=(
                current.state.peer_sharing.notice_version >= PEER_SHARING_NOTICE_VERSION
            ),
            enabled=current.intent.peer_sharing.enabled,
        )

    async def save_peer_sharing_preferences(preferences: PeerSharingPreferences) -> None:
        current = application.compatibility_settings()
        if current is not None:
            await application.apply_settings(
                replace(
                    current,
                    intent=replace(
                        current.intent, peer_sharing=PeerSharingIntent(preferences.enabled)
                    ),
                    state=(
                        replace(
                            current.state,
                            peer_sharing=PeerSharingState(PEER_SHARING_NOTICE_VERSION),
                        )
                        if preferences.notice_accepted
                        else current.state
                    ),
                )
            )

    peer_sharing = PeerSharingAccess(
        preferences=peer_sharing_preferences, save=save_peer_sharing_preferences
    )

    pipeline_launcher = RuntimePipelineLauncher(
        config_path=config_path,
        clock=clock,
        runtime_logging=runtime_logging,
        managed_release=managed_account.release,
        managed_delegate_ready=managed_delegate_ready,
        local_asr_factory=build_local_asr_factory,
        self_capture_factory=capture_factory.compose_self,
        peer_capture_factory=capture_factory.compose_peer,
        previous_self_capture=lambda: pipeline.self_capture,
        component_sink=install_pipeline,
        peer_application=lambda: require_peer().owner,
        configure_vrc_mic=lambda *, enabled: require_vrc_mic_sync().configure(enabled=enabled),
        stt_failure_sink=log_error,
        cleanup_failure_sink=lambda message, exc: log_error(f"{message}: {exc}"),
        managed_gemma=managed_gemma,
        http_extensions=http_extensions,
        chatgpt_session=chatgpt_session,
        voice_settings=lambda: None if ingress.frozen else settings.canonical,
        peer_voice_allowed=peer_activation_requested,
        peer_sharing_sink=peer_sharing.attach,
    )

    runtime_components = RuntimeCompositionComponents(
        self_capture_owner=self_capture_owner,
        provider_runtime=provider_runtime,
        managed_account=managed_account,
        provider_application=provider_application,
        pipeline_launcher=pipeline_launcher,
    )

    def alibaba_verified_key() -> str:
        if current_canonical().intent.translation.qwen.region == QwenRegion.BEIJING.value:
            return "alibaba_beijing"
        return "alibaba_singapore"

    def llm_requires_secret(provider: LLMProviderName) -> bool:
        canonical = settings.canonical
        if (
            canonical is not None
            and canonical.intent.translation.model == TranslationModel.CUSTOM_HTTP.value
        ):
            return False
        return provider in {
            LLMProviderName.OPENROUTER,
            LLMProviderName.QWEN,
            LLMProviderName.DEEPSEEK,
        }

    def managed_translation_available() -> bool:
        canonical = settings.canonical
        llm_runtime = pipeline.llm_runtime
        if canonical is None or llm_runtime is None or llm_runtime.provider is None:
            return False
        translation = canonical.intent.translation
        return (
            translation.model != TranslationModel.CUSTOM_HTTP.value
            and translation.openrouter_selected_source == OpenRouterCredentialSource.MANAGED.value
            and provider_llm_for_translation(translation.model, translation.connection)
            == LLMProviderName.OPENROUTER.value
        )

    def create_event_bridge(
        active_runtime_logging: object,
    ) -> UIEventBridgePort:
        event_queue = pipeline.ui_events
        owner = pipeline.self_translation_channel
        if event_queue is None or owner is None:
            raise RuntimeError("UI Event Bridge owner is unavailable")
        owner.mic_final_sink = presentation.mic_final_sink
        return presentation.create_ui_event_bridge(
            event_queue=ObservedEventQueue(event_queue, control_events),
            runtime_logging=active_runtime_logging,
            reading_service=reading_service,
        )

    def start_event_bridge(bridge: UIEventBridgePort) -> None:
        nonlocal event_bridge, bridge_task
        output_runtime = pipeline.output_runtime
        if output_runtime is None:
            raise RuntimeError("UI Event Bridge owner is unavailable")
        event_bridge = bridge
        bridge_task = output_runtime.start_ui_event_bridge(bridge)

    async def wait_for_event_bridge() -> None:
        output_runtime = pipeline.output_runtime
        if output_runtime is None:
            raise RuntimeError("UI Event Bridge owner is unavailable")
        await output_runtime.wait_for_ui_event_bridge_started()

    startup_adapter = ApplicationStartupAdapter(
        settings=settings,
        settings_loader=lambda: settings.start().settings,
        provisioning=require_provisioning(),
        gpu_state=gpu_state,
        calibration=require_calibration(),
        presentation=presentation,
        sync_presentation=sync_ui_from_settings,
        runtime_logging=runtime_logging,
        initial_llm_binding_sink=record_initial_llm_binding,
        pipeline_launcher=pipeline_launcher,
        pipeline=pipeline,
        sync_local_asr_notice=lambda: require_local_asr().adapters.notice.sync(),
        stt_requires_secret=stt_requires_secret,
        llm_requires_secret=llm_requires_secret,
        alibaba_verified_key=alibaba_verified_key,
        managed_translation_available=managed_translation_available,
        receiver_active=lambda: require_vrc_mic_sync().receiver is not None,
        create_event_bridge=create_event_bridge,
        start_event_bridge=start_event_bridge,
        wait_for_event_bridge=wait_for_event_bridge,
        sync_clipboard=sync_clipboard,
        start_photo=photo_owner.start,
    )
    startup = compose_application_startup(startup_adapter)

    async def close_local_asr() -> None:
        if local_asr is not None:
            await local_asr.close()
        elif provisioning is not None:
            await provisioning.close()

    async def close_openrouter_oauth() -> None:
        try:
            await llm_connection_readiness.close()
        finally:
            try:
                await managed_account.pkce_flow.close()
            finally:
                await chatgpt_account.close()

    def clear_event_runtime() -> None:
        nonlocal event_bridge, bridge_task
        event_bridge = None
        bridge_task = None

    runtime_shutdown = ApplicationRuntimeShutdownAdapter(
        ingress=ingress,
        pipeline=pipeline,
        runtime_logging=runtime_logging,
        managed=managed_account,
        pipeline_launcher=pipeline_launcher,
        stop_self_capture=stop_self_capture,
        release_manual_typing_owner=require_manual_typing().release,
        close_local_asr_provisioning_owner=close_local_asr,
        close_openrouter_oauth_owner=close_openrouter_oauth,
        clear_ui_event_runtime=clear_event_runtime,
        peer=lambda: peer.owner if peer is not None else None,
        overlay=lambda: overlay,
        vrchat_presence=lambda: vrchat_presence,
        vrc_mic_sync=lambda: vrc_mic_sync,
        github_prompt=lambda: github_prompt,
        clipboard=lambda: clipboard,
        audio_test=lambda: audio_test,
        close_managed_gemma_owner=managed_gemma.close,
        local_asr_provisioning=lambda: provisioning,
    )

    def model_assets_active_ids() -> frozenset[str]:
        active: set[str] = set()
        runtime = pipeline.local_asr_runtime
        snapshot = getattr(runtime, "snapshot", None) if runtime is not None else None
        if snapshot is not None:
            active.update(
                channel.model_id
                for channel in snapshot.channels
                if channel.model_id and channel.has_resources
            )
            if snapshot.gpu.configured_model_id is not None:
                active.add(snapshot.gpu.configured_model_id)
        if managed_gemma.active_model_id is not None:
            active.add(managed_gemma.active_model_id)
        committed = settings.committed_settings
        if committed is not None and committed.intent.readings.japanese_furigana:
            active.add(READING_DICTIONARY_ID)
        return frozenset(active)

    model_assets = ModelAssetsApplication(
        provisioning=lambda: provisioning,
        gemma=lambda: managed_gemma,
        locale=lambda: (
            settings.canonical.intent.ui.locale if settings.canonical is not None else None
        ),
        active_model_ids=model_assets_active_ids,
    )
    overlay_owner = require_overlay()

    def refresh_reading_consumers() -> None:
        overlay_owner.notify_readings_changed()
        if event_bridge is not None:
            event_bridge.refresh_readings()

    readings = ReadingApplicationOwner(
        reading_service, model_assets, refresh_consumers=refresh_reading_consumers
    )
    model_assets.reading_dictionary_will_change = readings.retire_dictionary
    model_assets.reading_dictionary_changed = readings.dictionary_changed
    peer_runtime = require_peer()
    audio_test_runtime = require_audio_test()
    desktop_owner = require_desktop()
    calibration_owner = require_calibration()
    settings_owner = require_settings_application()
    gpu_owner = require_gpu()
    github_owner = require_github_prompt()
    audio_owner = require_audio_diagnostics()

    def runtime_control_authority(parameter: str, task: asyncio.Task | None) -> bool | None:
        if parameter == "PuriPuly_Trans":
            return managed_account.translation.mutation_authority(task)
        if parameter == "PuriPuly_Listen":
            return peer_runtime.owner.mutation_authority(task)
        if parameter == "PuriPuly_Talk" and pipeline.self_capture is not None:
            return pipeline.self_capture.mutation_authority(task)
        return None

    def runtime_control_activity() -> tuple[tuple[str, bool], ...]:
        pending = [
            ("PuriPuly_Trans", value) for value in managed_account.translation.pending_mutations()
        ]
        pending.extend(
            ("PuriPuly_Listen", value) for value in peer_runtime.owner.pending_mutations()
        )
        if pipeline.self_capture is not None:
            pending.extend(
                ("PuriPuly_Talk", value) for value in pipeline.self_capture.pending_mutations()
            )
        return tuple(pending)

    application = UiApplicationBoundary(
        startup=startup,
        input_runtime=UiInputRuntimeAdapter(
            pipeline=pipeline,
            manual_typing=require_manual_typing(),
            translation=managed_account.translation,
            self_capture=require_self_application(),
            connection_readiness=llm_connection_readiness,
        ),
        peer_capture=UiPeerCaptureRuntimeAdapter(
            peer=peer_runtime,
            overlay=overlay_owner,
            connection_readiness=llm_connection_readiness,
        ),
        settings=UiSettingsRuntimeAdapter(
            settings=settings,
            projection=require_projection(),
            application=settings_owner,
            merge_provider_settings=merge_provider_settings,
            telemetry_enabled_settings=settings.with_telemetry_enabled,
        ),
        provider=UiProviderRuntimeAdapter(
            settings=settings,
            provider_application=provider_application,
            gpu=gpu_owner,
            managed=managed_account,
            credential_verification=require_credential_verification(),
            provider_settings=require_provider_settings(),
            build_byok_target_settings=settings.build_managed_openrouter_byok_target,
            managed_gemma=managed_gemma,
            chatgpt=chatgpt_account,
            connection_readiness=llm_connection_readiness,
            model_assets=model_assets,
            gemini_key_changed=on_gemini_key_changed,
            llm_devices_sink=lambda devices: presentation.set_dashboard_llm_gpu_devices(
                devices=devices
            ),
        ),
        audio_test=UiAudioTestRuntimeAdapter(audio_test=audio_test_runtime),
        overlay=UiOverlayRuntimeAdapter(
            overlay=overlay_owner,
            desktop=desktop_owner,
            calibration=calibration_owner,
        ),
        managed=UiManagedRuntimeAdapter(managed_account),
        engagement=UiEngagementRuntimeAdapter(
            settings=settings,
            settings_application=settings_owner,
            github_prompt=github_owner,
            telemetry=telemetry_service(),
            after_launch=ApplicationAfterLaunchOwner(
                vrchat_presence=require_vrchat_presence(),
                gpu=gpu_owner,
            ),
        ),
        diagnostics=UiDiagnosticsRuntimeAdapter(
            cycle_capture_fault=audio_owner.cycle_capture_fault_profile,
            cycle_stt_fault=audio_owner.cycle_stt_fault_profile,
            clear_audio_faults=audio_owner.clear_fault_profiles,
            toggle_photo_limited=photo_owner.toggle_debug_limited,
        ),
        state=UiApplicationStateOwner(
            ApplicationUiStateAdapter(
                config_path=config_path,
                settings=settings,
                pipeline=pipeline,
                desktop_overlay=desktop_owner,
                managed=managed_account,
                calibration=calibration_owner,
                audio_test=lambda: audio_test,
                translation_provider_bound=provider_runtime.translation_provider_bound,
            ),
        ),
        runtime_shutdown=runtime_shutdown,
        runtime_logging=runtime_logging,
        settings_secrets=SettingsSecretsOwner(
            secret_store_factory=create_settings_secret_store,
        ),
        settings_results=settings_owner.results,
        osc_state_publisher=lambda: require_vrc_mic_sync().publish_delta(),
        runtime_control_authority=runtime_control_authority,
        runtime_control_activity=runtime_control_activity,
        peer_sharing=peer_sharing,
        photo_status_provider=photo_status,
        photo_coordinate_tester=photo_provider.test_coordinates,
        photo_policy_changed=photo_key_changed,
        output_status_provider=lambda: {
            "overlay": {
                **overlay_owner.output_snapshot(),
                "calibration_draft_active": calibration_owner.draft is not None,
            },
            "osc": require_vrc_mic_sync().output_snapshot(),
        },
        scene_observation_provider=lambda: (
            pipeline_launcher.vrchat_scene.lifecycle_owner_snapshot()
            if pipeline_launcher.vrchat_scene is not None
            else None
        ),
        http_extension_registry=HttpExtensionRegistryService(
            http_extensions,
            SystemDirectoryOpener(),
        ),
    )

    previous_photo = None

    def on_settings_committed(snapshot: AppSettingsVNext) -> None:
        nonlocal previous_photo
        managed_gemma.retire_obsolete_demand()
        if (sharing := pipeline_launcher.peer_sharing) is not None:
            sharing.set_capture_target(snapshot.intent.desktop_audio.capture_target)
        photo = snapshot.intent.photo
        route_changed = previous_photo is not None and (
            previous_photo.route != photo.route
            or photo.route == "gemini"
            and previous_photo.gemini_fallback != photo.gemini_fallback
            or photo.route == "custom"
            and (
                previous_photo.base_url != photo.base_url
                or previous_photo.model != photo.model
                or previous_photo.coordinates != photo.coordinates
                or previous_photo.extra_body != photo.extra_body
            )
        )
        previous_photo = photo
        photo_owner.notify_policy_changed(route_changed=route_changed)
        readings.apply(snapshot.intent.readings)
        control._publish_committed(snapshot)
        control.sync_voice_input_preferences()
        publish_osc_state_from_runtime()

    def on_decision(outcome: VoiceDecisionOutcome) -> None:
        control_events.publish({"topic": "voice_input", **outcome.metadata()})
        control.voice_execution.decision(outcome)
        if voice_decision_sink is not None:
            voice_decision_sink(outcome)

    decisions = compose_decisions(
        settings=lambda: settings.committed_settings,
        config_path=config_path,
        observe=on_decision,
        native_authority=lambda identity: control.voice_execution.authorize(identity),
    )

    if voice_input is None:

        def on_command(event: VoiceCommandOutcome) -> None:
            if event.kind == "transcript_ready" and event.text:
                control.hear_voice_command(event.identity, event.text)
            decisions.capture_outcome(event)
            control_events.publish({"topic": "voice_input", **event.metadata()})
            if voice_command_sink is not None:
                voice_command_sink(event)

        def command_config() -> SelfCaptureSessionConfig:
            if audio_test is not None and (
                audio_test.active
                or (
                    audio_test.owner_if_created is not None
                    and audio_test.owner_if_created.diagnosing
                )
            ):
                raise RuntimeError("microphone is reserved for an audio test")
            return build_self_capture_session_config_from_vnext(current_canonical())

        commands = VoiceCommandCapture(
            microphone=capture_factory.microphone,
            configuration=command_config,
            provider_request=capture_factory.self_provider_request,
            runtime=local_asr_runtime,
            acknowledge=lambda identity, **facts: voice_input.acknowledge_capture(
                identity, **facts
            ),
            observe=on_command,
        )
        voice_input = VoiceInputRuntime(capture=commands, decisions=decisions)

    def translation_control_state() -> tuple[bool, bool, bool]:
        enabled = translation_runtime_enabled()
        return (
            managed_account.translation.intent_enabled,
            enabled,
            enabled
            and (
                direct_voice_ready()
                if uses_direct_voice(settings.require_committed(), "self")
                else provider_runtime.translation_provider_ready(settings.require_committed())
            ),
        )

    control = ApplicationControlOwner(
        application=application,
        settings=settings,
        pipeline=pipeline,
        results=settings_owner.results,
        voice_input=voice_input,
        decisions=decisions,
        voice_peer_config=build_peer_capture_session_config_from_vnext,
        translation_control_state=translation_control_state,
        events=control_events,
        provisioning=lambda: provisioning,
        gpu=lambda: gpu,
        peer=lambda: peer,
        calibration=lambda: calibration,
        gemma=lambda: managed_gemma,
        sync_ui=sync_ui_from_settings,
        locale_choices=presentation.available_locales(),
        localize=presentation.localize,
        gemma_selection=managed_gemma_selection,
        preset_readiness=PresetReadiness(
            application,
            preset_readiness_runtime(
                provisioning=lambda: provisioning, model_assets=model_assets.readiness_snapshot
            ),
            settings.require_committed,
        ),
        recognition_probe_request=lambda canonical, channel: (
            build_self_stt_provider_request_from_vnext(canonical)
            if channel == "self"
            else build_peer_stt_provider_request(
                build_peer_capture_session_config_from_vnext(canonical),
                gpu_device_id=canonical.intent.stt.gpu_device_id,
            )
        ),
        osc_discovery_retry=lambda: require_vrc_mic_sync().retry_automatic_discovery(),
        committed_observer=on_settings_committed,
    )

    def translation_intent_recorded() -> None:
        managed_gemma.retire_demand_sync()
        control.voice_execution.competing_mutation()

    managed_account.translation.intent_recorded = translation_intent_recorded
    application.attach_control(control)

    def haptic_cue(cue: str) -> None:
        if settings.require_committed().intent.voice_input.haptics:
            control.voice_input.pulse(cue)

    voice_feedback = VoiceFeedbackOwner(
        receipt=control.operation_receipt,
        notices=overlay_owner,
        cues=(haptic_cue,),
        localize=presentation.localize,
    )
    control_events.observe("voice_input", voice_feedback.observe)
    agent_chat = AgentChatOwner(
        control,
        compose_agent_transport(
            settings=settings, config_path=config_path, token_owner=relay_token_owner
        ),
        localize=presentation.localize,
        support_log_snapshot=runtime_logging.support_log_snapshot,
    )
    application.attach_agent_chat(agent_chat)

    def capture_running(channel: str) -> bool:
        if channel == "self" and capture_factory.microphone.source is not None:
            return True
        components = pipeline.current
        capture = (
            pipeline.self_capture
            if channel == "self"
            else components.peer_capture if components is not None else None
        )
        return capture is not None and (
            capture.snapshot.effective_active or capture.snapshot.has_source
        )

    audio_levels = AudioLevelMeters(
        taps=capture_factory.level_taps,
        plan=audio_test_runtime.plan,
        vad_settings=audio_test_runtime.vad_settings,
        capturing=capture_running,
        signature=lambda: audio_test_runtime.audio_signature(settings.canonical),
    )
    application.attach_audio_levels(audio_levels)

    settings.observe_commits(on_settings_committed)

    def freeze_peer_sharing() -> None:
        peer_sharing.cancel_resume()
        if (sharing := pipeline_launcher.peer_sharing) is not None:
            sharing.freeze()

    application.register_application_shutdown_callbacks(
        (
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="ManagedGemmaTranslationOwner",
                callback_name="retire_demand_sync",
                callback=managed_gemma.retire_demand_sync,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="ReadingApplicationOwner",
                callback_name="freeze",
                callback=readings.freeze,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="ReadingApplicationOwner",
                callback_name="drain_assets",
                callback=readings.drain_assets,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="PeerSharingRuntime",
                callback_name="freeze",
                callback=freeze_peer_sharing,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="PeerSharingRuntime",
                callback_name="close",
                callback=pipeline_launcher.close_peer_sharing,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="AudioLevelMeters",
                callback_name="close",
                callback=audio_levels.close,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="PhotoApplicationOwner",
                callback_name="stop_ingress",
                callback=photo_owner.stop_ingress,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="PhotoApplicationOwner",
                callback_name="close",
                callback=photo_owner.close,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="AgentChatOwner",
                callback_name="freeze_ingress",
                callback=agent_chat.freeze_ingress,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="AgentChatOwner",
                callback_name="close",
                callback=agent_chat.close,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="PhotoProviderAdapter",
                callback_name="close",
                callback=photo_provider.close,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="AgentRelayTokenOwner",
                callback_name="close",
                callback=relay_token_owner.close,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="ApplicationControlOwner",
                callback_name="freeze_ingress",
                callback=control.freeze_ingress,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="ApplicationControlOwner",
                callback_name="drain_operations",
                callback=control.drain_operations,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="VoiceInputRuntime",
                callback_name="close",
                callback=control.voice_input.close,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_OWNER_DRAIN_CANCEL,
                owner_name="OverlayCalibrationApplicationOwner",
                callback_name="wait_pending",
                callback=calibration_owner.wait_pending,
            ),
        )
    )
    application.application_lifecycle().register_callback(
        application_shutdown_callback(
            phase=SHUTDOWN_PHASE_CLOSE_PROVIDERS_OUTPUT_ADAPTERS,
            owner_name="ReadingService",
            callback_name="aclose",
            callback=reading_service.aclose,
        )
    )

    async def initialize_local_asr_evidence(value: AppSettingsVNext) -> None:
        settings.canonical = value
        canonical = settings.project(value, authoritative=True)
        require_provisioning()
        components = await pipeline_launcher.launch(
            runtime_pipeline_inputs_from_vnext(
                canonical,
                peer_translation_enabled=settings.peer_translation_enabled(),
            ),
            secrets=create_secret_store(canonical.intent.secrets, config_path=config_path),
            vrc_mic_state=pipeline.vrc_mic_state,
            vrc_mic_audio_gate=pipeline.vrc_mic_audio_gate,
            receiver_active=require_vrc_mic_sync().receiver is not None,
        )
        record_initial_llm_binding(canonical, components.llm_runtime.provider)

    if local_asr_evidence_sink is not None:
        local_asr_evidence_sink(
            _LocalASRProductionCompositionAccess(
                config_path=config_path,
                settings_loader=lambda: settings.start().settings,
                runtime_initializer=initialize_local_asr_evidence,
                components_provider=lambda: pipeline.current,
                gpu_retry=retry_gpu_activation,
                application_events_starter=startup_adapter.start_application_events,
            )
        )
    return application
