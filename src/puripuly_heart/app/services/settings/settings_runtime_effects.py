from __future__ import annotations

import copy
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from puripuly_heart.app.ports.desktop_overlay import DesktopOverlayRuntimeEffectsPort
from puripuly_heart.app.ports.overlay_calibration import (
    OverlayCalibrationRuntimeEffectsPort,
)
from puripuly_heart.app.ports.settings_runtime_effects import (
    SettingsRuntimeState,
    SettingsRuntimeTransition,
)
from puripuly_heart.app.ports.ui_presentation import UiPresentationPort
from puripuly_heart.app.services.application_runtime_logging import (
    ApplicationRuntimeLoggingOwner,
)
from puripuly_heart.app.services.canonical_settings_persistence import SettingsOwner
from puripuly_heart.app.services.clipboard_auto_translation import (
    ClipboardAutoTranslationOwner,
)
from puripuly_heart.app.services.github_star_prompt import GithubStarPromptOwner
from puripuly_heart.app.services.gpu_runtime_interaction import GpuRuntimeInteractionOwner
from puripuly_heart.app.services.local_asr.local_asr_diagnostics import LocalASRDiagnosticsOwner
from puripuly_heart.app.services.osc.control_runtime import OscControlIntegrationOwner
from puripuly_heart.app.services.overlay.overlay_application import (
    OverlayApplicationOwner,
    OverlayApplicationState,
)
from puripuly_heart.app.services.provider.provider_runtime_apply import (
    ProviderRuntimeConvergenceError,
)
from puripuly_heart.app.wiring.wiring_audio_test import AudioTestRuntime
from puripuly_heart.app.wiring.wiring_peer_application import PeerApplicationRuntime
from puripuly_heart.app.wiring.wiring_provider_runtime import (
    ProviderRuntimeSignatures,
    project_translation_runtime_settings_from_vnext,
)
from puripuly_heart.app.wiring.wiring_runtime_pipeline import RuntimePipelineHandle
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_peer_capture_session_config_from_vnext,
    build_peer_stt_runtime_signature_from_vnext,
    build_self_capture_session_config_from_vnext,
    build_self_capture_vad_signature_from_vnext,
    build_self_stt_runtime_signature_from_vnext,
)
from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import (
    build_translation_runtime_config,
    replace_translation_runtime_settings,
)
from puripuly_heart.config.prompts import resolve_system_prompt
from puripuly_heart.config.provider_values import LLMProviderName
from puripuly_heart.config.resolved import OVERLAY_TARGET_DESKTOP
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    MANAGED_GEMMA_MODELS,
    TranslationModel,
    provider_llm_for_translation,
)
from puripuly_heart.config.voice_routing import uses_direct_voice
from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRProvisioningPort
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfigChange,
)
from puripuly_heart.core.runtime.self_capture import SelfCaptureSessionOwner
from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine

from .settings_projection import SettingsProjectionOwner


@dataclass(slots=True)
class SettingsRuntimeEffectsState:
    audio_test_signature: object | None = None
    preset_language_cleanup: set[str] = field(default_factory=set)


def managed_gemma_prefix_refresh_required(
    transition: SettingsRuntimeTransition[object],
) -> bool:
    settings = transition.settings
    model = settings.intent.translation.model
    if model not in MANAGED_GEMMA_MODELS:
        return False
    previous = transition.previous_settings
    return bool(
        previous is None
        or previous.intent.translation.model != model
        or transition.source_language_changed
        or transition.target_language_changed
        or transition.effective_peer_source_changed
        or transition.effective_peer_target_changed
        or transition.peer_source_mode_changed
        or resolve_system_prompt(previous.intent.prompts.system_prompt_override)
        != resolve_system_prompt(settings.intent.prompts.system_prompt_override)
    )


async def refresh_managed_gemma_prefix(
    transition: SettingsRuntimeTransition[object],
    *,
    rebuild: Callable[[], Awaitable[bool]],
) -> None:
    if not managed_gemma_prefix_refresh_required(transition):
        return
    if not await rebuild():
        raise RuntimeError("managed Gemma prefix rebuild failed")


class SettingsRuntimeEffectsAdapter:
    def __init__(
        self,
        *,
        state: SettingsRuntimeEffectsState,
        settings: SettingsOwner,
        presentation: UiPresentationPort,
        runtime_logging: ApplicationRuntimeLoggingOwner,
        asr_diagnostics: LocalASRDiagnosticsOwner,
        pipeline: RuntimePipelineHandle,
        runtime_signatures: ProviderRuntimeSignatures,
        audio_test: AudioTestRuntime,
        clipboard: ClipboardAutoTranslationOwner,
        provisioning: LocalASRProvisioningPort,
        gpu: GpuRuntimeInteractionOwner,
        vrc_mic_sync: OscControlIntegrationOwner,
        projection: SettingsProjectionOwner,
        github_prompt: Callable[[], GithubStarPromptOwner],
        desktop_overlay: DesktopOverlayRuntimeEffectsPort[object],
        calibration: OverlayCalibrationRuntimeEffectsPort,
        overlay: OverlayApplicationOwner,
        overlay_state_provider: Callable[..., OverlayApplicationState],
        peer: PeerApplicationRuntime,
        self_capture: Callable[[], SelfCaptureSessionOwner | None],
        clear_local_pending: Callable[[], None],
        replace_self_stt: Callable[[bool], Awaitable[None]],
        rebuild_managed_gemma: Callable[[], Awaitable[bool]],
        sync_photo: Callable[[], Awaitable[None]],
        sync_voice_authority: Callable[[], None] | None = None,
    ) -> None:
        self._state = state
        self._settings = settings
        self._presentation = presentation
        self._runtime_logging = runtime_logging
        self._asr_diagnostics = asr_diagnostics
        self._pipeline = pipeline
        self._runtime_signatures = runtime_signatures
        self._audio_test = audio_test
        self._clipboard = clipboard
        self._provisioning = provisioning
        self._gpu = gpu
        self._vrc_mic_sync = vrc_mic_sync
        self._projection = projection
        self._github_prompt = github_prompt
        self._desktop_overlay = desktop_overlay
        self._calibration = calibration
        self._overlay = overlay
        self._overlay_state_provider = overlay_state_provider
        self._peer = peer
        self._self_capture = self_capture
        self._clear_local_pending = clear_local_pending
        self._replace_self_stt = replace_self_stt
        self._rebuild_managed_gemma = rebuild_managed_gemma
        self._sync_voice_authority = sync_voice_authority
        self._sync_photo = sync_photo

    async def preserve_before_replace(self, settings: AppSettingsVNext) -> AppSettingsVNext:
        preserved = await self._github_prompt().preserve_before_settings_replace(settings)
        return settings if preserved is None else preserved

    def capture_runtime_signatures(self) -> None:
        settings = self._settings.canonical
        if settings is None:
            return
        self._runtime_signatures.capture_peer_before_canonical_mutation(
            settings,
            canonical=self._canonical_settings(settings),
            peer=self._peer.owner,
        )

    async def prepare(
        self,
        current_settings: AppSettingsVNext | None,
        next_settings: AppSettingsVNext,
        *,
        desktop_base: AppSettingsVNext | None = None,
    ) -> SettingsRuntimeTransition[AppSettingsVNext]:
        previous_audio_test_signature = (
            self._state.audio_test_signature or self._audio_test.audio_signature(current_settings)
        )
        next_audio_test_signature = self._audio_test.audio_signature(next_settings)
        if (
            previous_audio_test_signature is not None
            and previous_audio_test_signature != next_audio_test_signature
        ):
            await self._audio_test.stop()

        previous_locale = self._presentation.current_locale()
        previous_overlay_enabled = self._settings.overlay_enabled()
        previous_settings = (
            copy.deepcopy(current_settings) if current_settings is not None else None
        )
        previous_settings_overlay_target = self._overlay.target_for_state(
            self._overlay_state_provider(
                None if current_settings is None else self._canonical_settings(current_settings),
                overlay_enabled=self._settings.overlay_enabled(),
            )
        )
        next_overlay_target = self._overlay.target_for_state(
            self._overlay_state_provider(
                self._canonical_settings(next_settings),
                overlay_enabled=self._settings.overlay_enabled(),
            )
        )
        if self._overlay.snapshot.fallback_active:
            previous_overlay_target = previous_settings_overlay_target
        else:
            previous_overlay_target = self._overlay.previous_target_for_apply()
        if next_overlay_target == OVERLAY_TARGET_DESKTOP:
            self._overlay.clear_fallback()
        if (
            previous_overlay_target != next_overlay_target
            and previous_overlay_enabled
            and self._settings.overlay_enabled()
            and self._overlay.runtime_is_active()
        ):
            self._runtime_logging.emit_basic(
                "[Overlay] Target changed while running; stopping current overlay before switch"
            )
            self._settings.set_overlay_enabled(False)
            self._overlay.clear_fallback()
        desktop_runtime_controls = tuple(
            self._desktop_overlay.prepare_settings_update(
                desktop_base or previous_settings,
                next_settings,
            )
        )
        peer = self._peer.owner
        previous_peer_translation_enabled = (
            peer.last_intent_enabled
            if peer.last_intent_enabled is not None
            else (
                self._settings.peer_translation_enabled() if current_settings is not None else False
            )
        )
        previous_peer_activation_requested = (
            peer.last_activation_requested
            if peer.last_activation_requested is not None
            else (
                peer.activation_requested(
                    intent_enabled=self._settings.peer_translation_enabled(),
                    eula_accepted=current_settings.state.peer_translation.eula_accepted,
                )
                if current_settings is not None
                else False
            )
        )
        previous_self_signature = self._runtime_signatures.last_self_runtime
        previous_peer_signature = peer.last_runtime_signature
        output_projection = self._pipeline.translation_output_projection
        config_owner = self._pipeline.translation_runtime_configuration
        previous_configuration = config_owner.snapshot().value if config_owner is not None else None
        previous_source_language = (
            previous_configuration.source_language if previous_configuration is not None else None
        )
        previous_target_language = (
            previous_configuration.target_language if previous_configuration is not None else None
        )
        previous_peer_source_language = (
            previous_configuration.peer_source_language
            if previous_configuration is not None
            else None
        )
        previous_peer_target_language = (
            previous_configuration.peer_target_language
            if previous_configuration is not None
            else None
        )
        previous_peer_source_mode = (
            previous_configuration.peer_source_mode
            if previous_configuration is not None
            else (
                previous_settings.intent.languages.peer_source_mode
                if previous_settings is not None
                else None
            )
        )
        previous_effective_peer_source = (
            self._effective_peer_language(
                previous_source_language,
                previous_peer_source_language,
            )
            if previous_source_language is not None and previous_peer_source_language is not None
            else None
        )
        previous_effective_peer_target = (
            self._effective_peer_language(
                previous_target_language,
                previous_peer_target_language,
            )
            if previous_target_language is not None and previous_peer_target_language is not None
            else None
        )
        source_language_changed = (
            previous_source_language is not None
            and previous_source_language != next_settings.intent.languages.source_language
        )
        target_language_changed = (
            previous_target_language is not None
            and previous_target_language != next_settings.intent.languages.target_language
        )
        secondary_source_language_changed = (
            previous_settings is not None
            and previous_settings.intent.languages.secondary_source_language
            != next_settings.intent.languages.secondary_source_language
        )
        effective_peer_source_changed = (
            previous_effective_peer_source is not None
            and previous_effective_peer_source
            != self._effective_peer_language(
                next_settings.intent.languages.source_language,
                next_settings.intent.languages.peer_source_language,
            )
        )
        effective_peer_target_changed = (
            previous_effective_peer_target is not None
            and previous_effective_peer_target
            != self._effective_peer_language(
                next_settings.intent.languages.target_language,
                next_settings.intent.languages.peer_target_language,
            )
        )
        peer_source_language_changed = (
            previous_peer_source_language is not None
            and previous_peer_source_language != next_settings.intent.languages.peer_source_language
        )
        peer_target_language_changed = (
            previous_peer_target_language is not None
            and previous_peer_target_language != next_settings.intent.languages.peer_target_language
        )
        peer_source_mode_changed = (
            previous_peer_source_mode is not None
            and previous_peer_source_mode != next_settings.intent.languages.peer_source_mode
        )
        if source_language_changed or target_language_changed:
            presenter = self._overlay.current_presenter()
            bridge = self._overlay.current_bridge()
            self._runtime_logging.emit_basic(
                "[Settings] Applying languages: "
                f"source={previous_source_language}->{next_settings.intent.languages.source_language} "
                f"target={previous_target_language}->{next_settings.intent.languages.target_language}"
            )
            self._runtime_logging.emit_diagnostic(
                "[Settings] Language apply detail: "
                f"overlay_state={self._overlay.snapshot.state} "
                f"presenter_attached={presenter is not None} "
                f"bridge_attached={bridge is not None} "
                "overlay_sink_matches_presenter="
                f"{output_projection is not None and presenter is not None and output_projection.overlay_sink is presenter}"
            )
        return SettingsRuntimeTransition(
            settings=next_settings,
            previous_settings=previous_settings,
            previous_locale=previous_locale,
            previous_overlay_enabled=previous_overlay_enabled,
            previous_self_signature=previous_self_signature,
            previous_peer_signature=previous_peer_signature,
            previous_peer_translation_enabled=previous_peer_translation_enabled,
            previous_peer_activation_requested=previous_peer_activation_requested,
            source_language_changed=source_language_changed,
            target_language_changed=target_language_changed,
            secondary_source_language_changed=secondary_source_language_changed,
            effective_peer_source_changed=effective_peer_source_changed,
            effective_peer_target_changed=effective_peer_target_changed,
            peer_source_language_changed=peer_source_language_changed,
            peer_target_language_changed=peer_target_language_changed,
            peer_source_mode_changed=peer_source_mode_changed,
            desktop_runtime_controls=desktop_runtime_controls,
        )

    def activate_before_persist(
        self,
        transition: SettingsRuntimeTransition[object],
    ) -> None:
        settings = transition.settings
        self._state.audio_test_signature = self._audio_test.audio_signature(settings)
        self._calibration.sync_from_settings(settings)
        self._desktop_overlay.sync_from_settings(settings)

    async def prepare_overlay_persistence(
        self,
        previous_settings: AppSettingsVNext,
        next_settings: AppSettingsVNext,
    ) -> AppSettingsVNext:
        return await self._desktop_overlay.prepare_persistence(
            previous_settings,
            next_settings,
        )

    def apply_activation_notice(self, settings: AppSettingsVNext) -> None:
        output_runtime = self._pipeline.output_runtime
        if output_runtime is not None:
            output_runtime.activation_notice_enabled = settings.intent.osc.activation_notice_enabled

    def restore_memory(self, settings: AppSettingsVNext) -> None:
        restored_settings = copy.deepcopy(settings)
        self.apply_activation_notice(restored_settings)
        self._calibration.sync_from_settings(restored_settings)
        config_owner = self._pipeline.translation_runtime_configuration
        if config_owner is not None:
            peer_enabled = self._peer.owner.effective_enabled(self._peer.state_for(None))
            replace_translation_runtime_settings(
                config_owner,
                project_translation_runtime_settings_from_vnext(
                    self._canonical_settings(restored_settings)
                ),
                peer_translation_enabled=peer_enabled,
                integrated_context_enabled=peer_enabled,
            )
        self._sync_stt_signatures(restored_settings)

    def sync_stt_signatures(self, settings: AppSettingsVNext) -> None:
        self._sync_stt_signatures(settings)

    def preset_configuration_converged(self, settings: AppSettingsVNext) -> bool:
        owner = self._pipeline.translation_runtime_configuration
        if owner is None or self._state.preset_language_cleanup:
            return False
        current = owner.snapshot().value
        return current == build_translation_runtime_config(
            project_translation_runtime_settings_from_vnext(self._canonical_settings(settings)),
            current=current,
        )

    async def apply_preset_configuration(self, settings: AppSettingsVNext) -> None:
        owner = self._pipeline.translation_runtime_configuration
        if owner is None:
            return
        current = owner.snapshot().value
        next_config = build_translation_runtime_config(
            project_translation_runtime_settings_from_vnext(self._canonical_settings(settings)),
            current=current,
        )
        pending = self._state.preset_language_cleanup
        config_change: TranslationRuntimeConfigChange | None = None
        if next_config != current:
            config_change = owner.replace(next_config)
            if config_change.self_language_changed:
                pending.add("self")
            if config_change.peer_language_changed:
                pending.add("peer")
        for channel in ("self", "peer"):
            if channel in pending:
                await self._clear_language_runtime_state(channel, strict_runtime_errors=True)
                pending.remove(channel)
        if (
            config_change is not None
            and settings.intent.translation.model in MANAGED_GEMMA_MODELS
            and self._runtime_signatures.last_llm_selection is not None
            and self._runtime_signatures.last_llm_selection[1] == settings.intent.translation.model
            and (
                config_change.before.value.source_language
                != config_change.after.value.source_language
                or config_change.before.value.target_language
                != config_change.after.value.target_language
                or config_change.peer_language_changed
                or "system_prompt" in config_change.changed_fields
            )
            and not await self._rebuild_managed_gemma()
        ):
            raise RuntimeError("managed Gemma prefix rebuild failed")

    def _self_runtime_converged(self, settings: AppSettingsVNext) -> bool | None:
        capture_provider = getattr(self, "_self_capture", None)
        capture = capture_provider() if callable(capture_provider) else None
        if capture is None:
            return None
        expected = build_self_capture_session_config_from_vnext(self._canonical_settings(settings))
        snapshot = capture.snapshot
        if expected.provider_id == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            if not snapshot.desired_active:
                return None
            return bool(
                snapshot.effective_active
                and snapshot.provider_id == expected.provider_id
                and snapshot.runtime_signature == expected.runtime_signature
                and snapshot.failure_reason is None
            )
        runtime = getattr(self._pipeline, "local_asr_runtime", None)
        channel = runtime.snapshot.channel_for("self") if runtime is not None else None
        if not snapshot.desired_active:
            attached = runtime.current_provider("self") if runtime is not None else None
            if (
                isinstance(attached, ScopedRecognitionEngine)
                and attached.is_live
                and attached.scoped_settings_scope != expected.provider_configuration_scope
            ):
                return False
            return (
                False
                if (
                    snapshot.failure_reason is not None
                    and (channel is None or channel.provider_id != expected.provider_id)
                )
                else None
            )
        if channel is None:
            return False
        provider_status = getattr(snapshot.provider_status, "value", snapshot.provider_status)
        return bool(
            channel.provider_id == expected.provider_id
            and channel.has_resources
            and not channel.pending_handoff
            and channel.phase in {"dormant", "ready", "running"}
            and snapshot.provider_id == expected.provider_id
            and snapshot.runtime_signature == expected.runtime_signature
            and provider_status == "ready"
            and snapshot.failure_reason is None
            and snapshot.desired_active
            == (snapshot.effective_active if snapshot.desired_active else False)
        )

    def _peer_runtime_converged(self, settings: AppSettingsVNext) -> bool | None:
        owner = self._peer.owner
        state = self._peer.state_for(None)
        config = build_peer_capture_session_config_from_vnext(self._canonical_settings(settings))
        capture_convergence = owner.capture_runtime_convergence(config, state)
        if capture_convergence is not True:
            return capture_convergence
        if config.provider_id == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE:
            return True
        local_asr_runtime = self._pipeline.local_asr_runtime
        if local_asr_runtime is None:
            return False
        channel = local_asr_runtime.snapshot.channel_for("peer")
        return bool(
            channel.provider_id == config.provider_id
            and channel.has_resources
            and channel.provider_live
            and not channel.pending_handoff
            and channel.phase in {"dormant", "ready", "running"}
        )

    def state(self, settings: AppSettingsVNext) -> SettingsRuntimeState:
        local_asr_runtime = self._pipeline.local_asr_runtime
        llm_runtime = self._pipeline.llm_runtime
        self_capture = self._self_capture()
        self_direct = uses_direct_voice(settings, "self")
        peer_direct = uses_direct_voice(settings, "peer")
        self_desired = self_capture is not None and self_capture.snapshot.desired_active
        peer_desired = self._peer.owner.desired_active(self._peer.state_for(None))
        return SettingsRuntimeState(
            runtime_available=(local_asr_runtime is not None and llm_runtime is not None),
            self_stt_desired=self_desired,
            self_stt_available=(
                (self_capture is not None and self_capture.snapshot.effective_active)
                if self_direct
                else local_asr_runtime is not None
                and local_asr_runtime.snapshot.channel_for("self").provider_id is not None
            ),
            peer_stt_desired=peer_desired,
            peer_stt_available=(
                self._peer.owner.effective_enabled(self._peer.state_for(None))
                if peer_direct
                else local_asr_runtime is not None
                and local_asr_runtime.snapshot.channel_for("peer").provider_id is not None
            ),
            qwen_llm_desired=(
                (
                    not (self_direct or peer_direct)
                    or (self_desired and not self_direct)
                    or (peer_desired and not peer_direct)
                )
                and settings.intent.translation.model != TranslationModel.CUSTOM_HTTP.value
                and provider_llm_for_translation(
                    settings.intent.translation.model,
                    settings.intent.translation.connection,
                )
                == LLMProviderName.QWEN.value
            ),
            llm_available=llm_runtime is not None and llm_runtime.provider is not None,
        )

    async def apply_after_persist(
        self,
        transition: SettingsRuntimeTransition[object],
        *,
        strict_runtime_errors: bool,
        reload_settings_view: bool,
        rebuild_managed_gemma: bool = True,
    ) -> None:
        settings = transition.settings
        if self._sync_voice_authority is not None:
            self._sync_voice_authority()
        if (
            transition.previous_settings is None
            or transition.previous_settings.intent.photo != settings.intent.photo
        ):
            await self._sync_photo()
        self.apply_activation_notice(settings)
        await self._desktop_overlay.apply_controls(transition.desktop_runtime_controls)
        previous_strict_runtime_errors = self._clipboard.strict_runtime_errors
        self._clipboard.strict_runtime_errors = strict_runtime_errors
        try:
            await self._clipboard.sync(
                enabled=settings.intent.clipboard.auto_translate_enabled,
            )
        finally:
            self._clipboard.strict_runtime_errors = previous_strict_runtime_errors
        await self._provisioning.inspect_cpu()
        await self._provisioning.inspect_gpu(
            explicit_intent=bool(self._gpu.state_provider().selected_model_ids),
        )
        self._clear_local_pending()

        config_owner = self._pipeline.translation_runtime_configuration
        config_change: TranslationRuntimeConfigChange | None = None
        if config_owner is not None:
            peer_enabled = self._peer.owner.effective_enabled(self._peer.state_for(None))
            config_change = replace_translation_runtime_settings(
                config_owner,
                project_translation_runtime_settings_from_vnext(self._canonical_settings(settings)),
                peer_translation_enabled=peer_enabled,
                integrated_context_enabled=peer_enabled,
            )

        if config_change is not None:
            if not config_change.changed_fields.isdisjoint(
                {"source_language", "self_target_languages"}
            ):
                await self._clear_language_runtime_state(
                    "self",
                    strict_runtime_errors=strict_runtime_errors,
                )
            elif config_change.self_language_changed or (
                transition.secondary_source_language_changed
                and config_change.after.value.self_source_mode == "auto"
            ):
                owner = self._pipeline.self_translation_channel
                if owner is not None:
                    await owner.reset_provider_channel()
        if config_change is not None and config_change.peer_language_changed:
            await self._clear_language_runtime_state(
                "peer",
                strict_runtime_errors=strict_runtime_errors,
            )

        if rebuild_managed_gemma:
            await refresh_managed_gemma_prefix(
                transition,
                rebuild=self._rebuild_managed_gemma,
            )

        presenter = self._overlay.current_presenter()
        if presenter is not None:
            await presenter.update_display_preferences(
                show_translation=settings.intent.overlay.show_translation,
                show_peer_original=settings.intent.overlay.show_peer_original,
            )

        if transition.previous_overlay_enabled != self._settings.overlay_enabled():
            await self._overlay.set_enabled(self._settings.overlay_enabled())
        elif self._settings.overlay_enabled():
            await self._overlay.apply_vr_compatibility_mode(
                settings.intent.overlay.vr_compatibility_mode
            )

        configure_connection = getattr(self._vrc_mic_sync, "configure_connection", None)
        if callable(configure_connection):
            await configure_connection(
                mode=settings.intent.osc.connection_mode,
                send_port=settings.intent.osc.send_port or settings.intent.osc.port,
                receive_port=settings.intent.osc.receive_port,
                host=settings.intent.osc.host,
            )

        if self._vrc_mic_sync.last_enabled != settings.intent.osc.vrc_mic_intercept:
            self._runtime_logging.emit_diagnostic(
                f"[Settings] VRC mic sync enabled: {settings.intent.osc.vrc_mic_intercept}"
            )
            await self._vrc_mic_sync.configure(enabled=settings.intent.osc.vrc_mic_intercept)

        canonical = self._canonical_settings(settings)
        current_self_signature = build_self_stt_runtime_signature_from_vnext(canonical)
        self_runtime_converged = self._self_runtime_converged(canonical)
        peer_runtime_converged = self._peer_runtime_converged(canonical)
        current_peer_signature = build_peer_stt_runtime_signature_from_vnext(canonical)
        next_peer_activation_requested = self._peer.owner.activation_requested(
            intent_enabled=self._settings.peer_translation_enabled(),
            eula_accepted=settings.state.peer_translation.eula_accepted,
        )
        should_restart_stt = (
            transition.previous_self_signature is not None
            and current_self_signature != transition.previous_self_signature
        ) or self_runtime_converged is False
        peer_activation_changed = (
            transition.previous_peer_activation_requested != next_peer_activation_requested
        )
        should_refresh_peer = peer_activation_changed or (
            next_peer_activation_requested
            and (
                transition.previous_peer_signature is None
                or current_peer_signature != transition.previous_peer_signature
                or transition.previous_peer_translation_enabled
                != self._settings.peer_translation_enabled()
                or peer_runtime_converged is False
            )
        )

        if transition.source_language_changed or transition.target_language_changed:
            self._runtime_logging.emit_diagnostic(
                "[Settings] Language runtime impact: "
                f"should_restart_stt={should_restart_stt} "
                f"should_refresh_peer={should_refresh_peer} "
                f"prev_overlay_enabled={transition.previous_overlay_enabled} "
                f"next_overlay_enabled={self._settings.overlay_enabled()}"
            )

        if should_refresh_peer and self._pipeline.peer_translation_channel is not None:
            await self._peer.owner.refresh_runtime()
            self._sync_effective_translation_flags(settings)
            peer_runtime_converged = self._peer_runtime_converged(canonical)
        if peer_runtime_converged is False:
            raise ProviderRuntimeConvergenceError(
                "Peer STT runtime did not converge to requested settings",
            )

        if should_restart_stt:
            smooth_local = bool(
                transition.previous_settings is not None
                and not uses_direct_voice(transition.previous_settings, "self")
                and not uses_direct_voice(canonical, "self")
                and build_self_capture_vad_signature_from_vnext(
                    self._canonical_settings(transition.previous_settings)
                )
                == build_self_capture_vad_signature_from_vnext(canonical)
            )
            await self._replace_self_stt(smooth_local)
            self_runtime_converged = self._self_runtime_converged(canonical)
        if self_runtime_converged is False:
            raise ProviderRuntimeConvergenceError(
                "Self STT runtime did not converge to requested settings",
            )

        self._sync_stt_signatures(settings)
        if transition.source_language_changed and not uses_direct_voice(canonical, "self"):
            selected = build_self_capture_session_config_from_vnext(canonical)
            self._asr_diagnostics.selection_applied(
                channel="self",
                provider_id=selected.provider_id,
                model_id=selected.model_id,
                source_language=canonical.intent.languages.source_language,
            )
        if (
            transition.effective_peer_source_changed
            and next_peer_activation_requested
            and not uses_direct_voice(canonical, "peer")
            and self._pipeline.peer_translation_channel is not None
        ):
            selected_peer = build_peer_capture_session_config_from_vnext(canonical)
            self._asr_diagnostics.selection_applied(
                channel="peer",
                provider_id=selected_peer.provider_id,
                model_id=selected_peer.model_id,
                source_language=self._effective_peer_language(
                    canonical.intent.languages.source_language,
                    canonical.intent.languages.peer_source_language,
                ),
            )

        if reload_settings_view and (
            transition.source_language_changed
            or transition.target_language_changed
            or transition.secondary_source_language_changed
            or transition.peer_source_language_changed
            or transition.peer_target_language_changed
            or transition.peer_source_mode_changed
            or (
                transition.previous_settings is not None
                and any(
                    uses_direct_voice(transition.previous_settings, channel)
                    != uses_direct_voice(canonical, channel)
                    for channel in ("self", "peer")
                )
            )
        ):
            self._projection.render(
                settings,
                preserve_custom_vocab_draft=True,
            )

        if transition.previous_locale != settings.intent.ui.locale:
            self._presentation.set_locale(settings.intent.ui.locale)
            self._presentation.apply_locale()

        self._overlay.publish_presentation()
        publish_delta = getattr(self._vrc_mic_sync, "publish_delta", None)
        if callable(publish_delta):
            publish_delta()

    async def _clear_language_runtime_state(
        self,
        channel: str,
        *,
        strict_runtime_errors: bool,
    ) -> None:
        owner = (
            self._pipeline.self_translation_channel
            if channel == "self"
            else self._pipeline.peer_translation_channel
        )
        if owner is None:
            return
        if channel == "self":
            await owner.clear_language_runtime_state()
        else:
            await owner.clear_language_runtime_state(channel=channel)

    def _canonical_settings(self, settings: AppSettingsVNext) -> AppSettingsVNext:
        return self._settings.project(
            settings,
            authoritative=self._settings.authoritative,
        )

    def _sync_stt_signatures(self, settings: AppSettingsVNext) -> None:
        self._runtime_signatures.sync_stt(
            settings,
            canonical=self._canonical_settings(settings),
            peer=self._peer.owner,
            peer_translation_enabled=self._settings.peer_translation_enabled(),
        )
        self._state.audio_test_signature = self._audio_test.audio_signature(settings)

    def _sync_effective_translation_flags(self, settings: AppSettingsVNext) -> None:
        self._peer.owner.sync_effective_flags(self._peer.state_for(None))

    @staticmethod
    def _effective_peer_language(language: str, peer_language: str) -> str:
        return peer_language or language


__all__ = [
    "SettingsRuntimeEffectsAdapter",
    "SettingsRuntimeEffectsState",
    "managed_gemma_prefix_refresh_required",
    "refresh_managed_gemma_prefix",
]
