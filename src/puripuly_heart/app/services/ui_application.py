from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from puripuly_heart.app.language_selection import LanguageSelectionChange
from puripuly_heart.app.ports.agent_chat import AgentChatPort
from puripuly_heart.app.ports.application_control import ApplicationControl
from puripuly_heart.app.ports.application_runtime_logging import (
    ApplicationRuntimeLoggingPort,
)
from puripuly_heart.app.ports.application_runtime_shutdown import (
    ApplicationRuntimeShutdownPort,
)
from puripuly_heart.app.ports.application_startup import ApplicationStartupDiagnostic
from puripuly_heart.app.ports.chatgpt_account import (
    ChatGptAccountSnapshot,
    ChatGptConnectResult,
    ChatGptSignOutResult,
)
from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
from puripuly_heart.app.ports.settings_secrets import (
    SettingsSecretKey,
    SettingsSecretMutation,
    SettingsSecretsPort,
)
from puripuly_heart.app.ports.settings_view import (
    AlibabaConnectionApplyResult,
    AlibabaConnectionDraftSnapshot,
    GeneralSettingsSnapshot,
    ImmediateSettingsIntent,
    LoopbackCaptureSettingsIntent,
    OpenRouterPkceTarget,
    OverlaySettingsSnapshot,
    PeerSttProviderEdit,
    PeerVoiceRouteEdit,
    PhotoStatusSnapshot,
    PromptApplyIntent,
    ProviderApplyIntent,
    SelfSttProviderEdit,
    SelfVoiceRouteEdit,
    SettingsApplyOutcome,
    TelemetrySettingsIntent,
    TranslationSelectionEdit,
)
from puripuly_heart.app.ports.ui_application import UiApplicationState
from puripuly_heart.app.ports.ui_application_intents import (
    UiAudioTestRuntimePort,
    UiDiagnosticsRuntimePort,
    UiEngagementRuntimePort,
    UiInputRuntimePort,
    UiManagedRuntimePort,
    UiOverlayRuntimePort,
    UiPeerCaptureRuntimePort,
    UiProviderRuntimePort,
    UiSettingsRuntimePort,
)
from puripuly_heart.app.ports.ui_application_state import UiApplicationStatePort
from puripuly_heart.app.ports.ui_models import (
    GpuNoticeAction,
    ManagedGemmaNoticeAction,
    OverlayPeerPresentationState,
)
from puripuly_heart.app.services.application_runtime_shutdown import (
    compose_application_runtime_shutdown_callbacks,
)
from puripuly_heart.app.services.application_shutdown import (
    ApplicationShutdownCallback,
    ApplicationShutdownCoordinator,
    ApplicationShutdownDiagnostic,
    ApplicationShutdownStallDiagnostic,
    application_shutdown_callback,
)
from puripuly_heart.app.services.application_startup import ApplicationStartupOwner
from puripuly_heart.app.services.audio_levels import AudioLevelMeters
from puripuly_heart.app.services.preset_presentation import (
    PresetEditorValues,
    PresetLanguages,
    PresetPresentation,
)
from puripuly_heart.app.services.settings.settings_application import (
    materialize_language_selection,
    translation_selection_snapshot,
)
from puripuly_heart.app.services.settings.settings_transaction_result import (
    SettingsTransactionResultOwner,
)
from puripuly_heart.config.alibaba_connection import AlibabaEndpointMode, AlibabaRegion
from puripuly_heart.config.provider_values import STTProviderName
from puripuly_heart.config.settings_vnext.preset_projection import (
    materialize_preset,
    snapshot_preset,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import (
    ASR_LLM_VOICE_ROUTE,
    GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
    TranslationConnection,
    TranslationModel,
    default_translation_connection,
    provider_llm_for_translation,
    supported_translation_connections,
)
from puripuly_heart.config.voice_routing import (
    self_secondary_source_language_codes,
    uses_direct_voice,
    with_self_voice_route,
)
from puripuly_heart.core.diagnostics import emit_failure, safe_exception_fields
from puripuly_heart.core.http_extensions import LoadedHttpExtension
from puripuly_heart.core.lifecycle import (
    SHUTDOWN_PHASE_FREEZE_INGRESS,
    SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
)
from puripuly_heart.core.messages import (
    TRANSACTION_STATUS_SECRET_WRITE_FAILED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
    TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
    ErrorDiagnostics,
    TransactionResult,
)
from puripuly_heart.core.orchestrator.self_translation_channel import TextSubmissionAdmission
from puripuly_heart.core.runtime.github_star_prompt import GithubStarPromptRuntime
from puripuly_heart.core.runtime.oauth import OAuthRuntime
from puripuly_heart.core.updater import check_for_update

if TYPE_CHECKING:
    from puripuly_heart.app.ports.peer_sharing import PeerSharingActions
    from puripuly_heart.app.services.application_control import ApplicationControlOwner


UI_APPLICATION_USER_INTENT_METHODS = frozenset(
    {
        "accept_peer_translation_eula_and_enable",
        "apply_loopback_capture_option",
        "apply_overlay_calibration",
        "apply_providers",
        "apply_alibaba_connection_draft",
        "apply_settings",
        "apply_settings_intent",
        "apply_settings_change",
        "apply_prompt_intent",
        "apply_provider_intent",
        "apply_telemetry_enabled",
        "begin_overlay_calibration",
        "begin_alibaba_connection_draft",
        "cancel_alibaba_connection_draft",
        "cancel_discord_managed_auth",
        "cancel_overlay_calibration",
        "capture_settings_view_change",
        "check_for_update",
        "clear_debug_audio_fault_profiles",
        "clear_managed_auth_pending_state",
        "clear_provider_verification",
        "connect_openrouter_via_pkce",
        "cycle_debug_capture_fault_profile",
        "cycle_debug_stt_fault_profile",
        "toggle_debug_photo_limited",
        "ensure_gpu_device_discovery",
        "handle_gpu_notice_action",
        "handle_managed_gemma_notice_action",
        "install_selected_gpu_model_if_needed",
        "download_model_asset",
        "import_model_asset",
        "cancel_model_asset",
        "delete_model_asset",
        "refresh_model_assets",
        "edit_alibaba_connection_draft",
        "on_dashboard_language_change",
        "persist_api_key_verification",
        "persist_github_star_prompt_clicked",
        "persist_github_star_prompt_eligible_launch",
        "persist_github_star_prompt_opened",
        "persist_provider_secret_change",
        "prepare_runtime_after_launch",
        "record_app_active_day",
        "refresh_openrouter_usage_after_launch",
        "reopen_discord_managed_auth_browser",
        "reopen_openrouter_pkce_authorization_url",
        "reset_desktop_overlay_position",
        "retry_peer_process_capture",
        "schedule_github_star_prompt_translation_success_observed",
        "set_desktop_overlay_captions_locked",
        "set_desktop_overlay_size_preset",
        "set_manual_input_activity",
        "set_overlay_calibration_field",
        "set_overlay_enabled",
        "set_peer_translation_enabled",
        "set_stt_enabled",
        "set_translation_enabled",
        "start",
        "start_discord_managed_auth_from_dialog",
        "start_github_star_prompt",
        "start_managed_auth_task",
        "start_audio_test",
        "diagnose_audio",
        "start_qq_managed_auth_from_dialog",
        "stop_audio_test",
        "submit_text",
        "verify_alibaba_connection_draft",
        "verify_api_key",
    }
)


_ORDERED_INTENTS = frozenset(
    {
        "apply_loopback_capture_option",
        "apply_providers",
        "apply_settings",
        "apply_alibaba_connection_draft",
        "apply_settings_intent",
        "apply_settings_change",
        "apply_prompt_intent",
        "edit_alibaba_connection_draft",
        "apply_provider_intent",
        "apply_telemetry_enabled",
        "on_dashboard_language_change",
        "set_stt_enabled",
        "set_peer_translation_enabled",
        "set_translation_enabled",
        "set_overlay_enabled",
        "persist_provider_secret_change",
        "start_audio_test",
    }
)

_RUNTIME_OSC_PARAMETERS = {
    "set_stt_enabled": "PuriPuly_Talk",
    "set_peer_translation_enabled": "PuriPuly_Listen",
    "set_translation_enabled": "PuriPuly_Trans",
    "set_overlay_enabled": "PuriPuly_Captions",
}


@dataclass(slots=True)
class _RuntimeControlActivity:
    parameter: str
    value: bool
    has_authority: Callable[[], bool]


def _guard_application_intent(method: Callable[..., Any]) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(method):

        async def invoke_ordered(self, *args: Any, **kwargs: Any) -> Any:
            admission_current = kwargs.pop("admission_current", None)
            if admission_current is not None and not admission_current():
                return False
            self._admit_application_intent(method.__name__)
            if (
                method.__name__ in {"start_audio_test", "diagnose_audio"}
                and kwargs.get("admission_revision") is None
            ):
                kwargs["admission_revision"] = self.audio_test_start_revision()
            control = self._control
            toggle_resource = {
                "set_translation_enabled": "translation",
                "set_stt_enabled": "self",
                "set_peer_translation_enabled": "peer",
            }.get(method.__name__)
            toggle_intent = (
                control.runtime_toggle_intent(
                    toggle_resource, args[0] if args else kwargs.get("enabled")
                )
                if control is not None and toggle_resource is not None
                else None
            )
            activity = self._osc_runtime_activity.get(asyncio.current_task())
            if activity is not None and toggle_intent is not None:
                activity.has_authority = lambda: control.runtime_toggle_is_current(toggle_intent)

            async def apply() -> Any:
                if admission_current is not None and not admission_current():
                    return False
                if activity is not None:
                    activity.has_authority = lambda: True
                return await method(self, *args, **kwargs)

            if method.__name__ == "set_translation_enabled":
                self._translation_selection_intent += 1
                intent = self._translation_selection_intent
                if activity is not None:
                    activity.has_authority = lambda: (
                        intent == self._translation_selection_intent
                        and (
                            toggle_intent is None
                            or control.runtime_toggle_is_current(toggle_intent)
                        )
                    )
            if toggle_intent is not None:
                return await control.run_runtime_toggle(toggle_intent, apply)
            if control is None or method.__name__ not in _ORDERED_INTENTS:
                return await apply()
            return await control.run_ordered_ui_mutation(apply)

        @functools.wraps(method)
        async def invoke_async(self, *args: Any, **kwargs: Any) -> Any:
            parameter = _RUNTIME_OSC_PARAMETERS.get(method.__name__)
            if parameter is None:
                return await invoke_ordered(self, *args, **kwargs)
            task = asyncio.current_task()
            self._osc_runtime_activity[task] = _RuntimeControlActivity(
                parameter,
                bool(args[0] if args else kwargs.get("enabled")),
                lambda: True,
            )
            try:
                return await invoke_ordered(self, *args, **kwargs)
            finally:
                self._osc_runtime_activity.pop(task, None)
                await self._publish_osc_state()

        return invoke_async

    @functools.wraps(method)
    def invoke_sync(self, *args: Any, **kwargs: Any) -> Any:
        self._admit_application_intent(method.__name__)
        return method(self, *args, **kwargs)

    return invoke_sync


class UiApplicationBoundary:
    def __init__(
        self,
        *,
        startup: ApplicationStartupOwner,
        input_runtime: UiInputRuntimePort,
        peer_capture: UiPeerCaptureRuntimePort,
        settings: UiSettingsRuntimePort,
        provider: UiProviderRuntimePort,
        audio_test: UiAudioTestRuntimePort,
        overlay: UiOverlayRuntimePort,
        managed: UiManagedRuntimePort,
        engagement: UiEngagementRuntimePort,
        diagnostics: UiDiagnosticsRuntimePort,
        state: UiApplicationStatePort,
        runtime_shutdown: ApplicationRuntimeShutdownPort,
        runtime_logging: ApplicationRuntimeLoggingPort,
        settings_secrets: SettingsSecretsPort,
        osc_state_publisher: Callable[[], object] | None = None,
        output_status_provider: Callable[[], dict[str, dict[str, object]]] | None = None,
        photo_status_provider: Callable[..., Awaitable[PhotoStatusSnapshot]] | None = None,
        photo_coordinate_tester: Callable[[], Awaitable[str]] | None = None,
        photo_policy_changed: Callable[[], Awaitable[None]] | None = None,
        http_extension_registry: object | None = None,
        scene_observation_provider: Callable[[], dict[str, object] | None] | None = None,
        peer_sharing: PeerSharingActions | None = None,
        runtime_control_authority: Callable[[str, asyncio.Task | None], bool | None] | None = None,
        runtime_control_activity: Callable[[], tuple[tuple[str, bool], ...]] | None = None,
        settings_results: SettingsTransactionResultOwner | None = None,
    ) -> None:
        self._startup = startup
        self._startup_task: asyncio.Task[None] | None = None
        self._startup_closed = False
        self._input_runtime = input_runtime
        self._peer_capture = peer_capture
        self._settings = settings
        self._settings_results = settings_results or SettingsTransactionResultOwner()
        self._provider = provider
        self._audio_test = audio_test
        self._overlay = overlay
        self._managed = managed
        self._engagement = engagement
        self._diagnostics = diagnostics
        self._runtime_logging = runtime_logging
        self._settings_secrets = settings_secrets
        self._http_extension_registry = http_extension_registry
        self._runtime_shutdown = runtime_shutdown
        self._state_owner = state
        self._osc_state_publisher = osc_state_publisher
        self._output_status_provider = output_status_provider
        self._photo_status_provider = photo_status_provider
        self._photo_coordinate_tester = photo_coordinate_tester
        self._photo_policy_changed = photo_policy_changed
        self._scene_observation_provider = scene_observation_provider
        self._peer_sharing = peer_sharing
        self._runtime_control_authority = runtime_control_authority
        self._runtime_control_activity = runtime_control_activity
        self._translation_selection_intent = 0
        self._audio_test_start_revision = 0
        self._osc_runtime_activity: dict[asyncio.Task | None, _RuntimeControlActivity] = {}
        self._github_star_prompt_runtime = GithubStarPromptRuntime(
            diagnostics_sink=self._github_star_prompt_runtime_diagnostics_sink,
        )
        self._managed_auth_runtime = OAuthRuntime()
        self._registered_application_shutdown_callbacks: list[ApplicationShutdownCallback] = []
        self._owned_application_shutdown_callbacks = (
            *self._boundary_application_shutdown_callbacks(),
            *compose_application_runtime_shutdown_callbacks(runtime_shutdown),
        )
        self._application_lifecycle: ApplicationShutdownCoordinator | None = None
        self._control: ApplicationControlOwner | None = None
        self._agent_chat: AgentChatPort | None = None
        self._audio_levels: AudioLevelMeters | None = None
        self._presentation_close: Callable[[], Awaitable[None]] | None = None

    def _boundary_application_shutdown_callbacks(
        self,
    ) -> tuple[ApplicationShutdownCallback, ...]:
        return (
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="ApplicationStartupOwner",
                callback_name="stop_ingress",
                callback=self._freeze_startup,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="ApplicationStartupOwner",
                callback_name="close",
                callback=self._drain_startup,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_FREEZE_INGRESS,
                owner_name="GithubStarPromptRuntime",
                callback_name="stop_ingress",
                callback=self.stop_github_star_prompt_ingress,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="GithubStarPromptRuntime",
                callback_name="close",
                callback=self.close_github_star_prompt_runtime,
            ),
            application_shutdown_callback(
                phase=SHUTDOWN_PHASE_STOP_EXTERNAL_PRODUCERS,
                owner_name="OAuthRuntime",
                callback_name="close",
                callback=self.close_managed_auth_tasks,
            ),
        )

    @property
    def diagnostic_instance_id(self) -> str | None:
        return self.control().instance_id

    def control(self) -> ApplicationControl:
        if self._control is None:
            raise RuntimeError("application control is not composed")
        return self._control

    def attach_control(self, control: ApplicationControlOwner) -> None:
        self._control = control

    def peer_sharing(self) -> PeerSharingActions | None:
        return self._peer_sharing

    def agent_chat(self) -> AgentChatPort | None:
        return self._agent_chat

    def attach_agent_chat(self, owner: AgentChatPort) -> None:
        self._agent_chat = owner

    def audio_levels(self) -> AudioLevelMeters | None:
        return self._audio_levels

    def attach_audio_levels(self, meters: AudioLevelMeters) -> None:
        self._audio_levels = meters

    def osc_pending_controls(self) -> tuple[tuple[str, bool], ...]:
        pending = []
        for task, activity in self._osc_runtime_activity.items():
            authority = (
                self._runtime_control_authority(activity.parameter, task)
                if self._runtime_control_authority is not None
                else None
            )
            if authority if authority is not None else activity.has_authority():
                pending.append((activity.parameter, activity.value))
        if self._runtime_control_activity is not None:
            pending.extend(self._runtime_control_activity())
        return tuple(pending)

    def bind_presentation_close(self, callback: Callable[[], Awaitable[None]]) -> None:
        if self._presentation_close is not None:
            raise RuntimeError("presentation close is already bound")
        self._presentation_close = callback

    async def close_presentation(self) -> None:
        callback = self._presentation_close
        if callback is None:
            raise RuntimeError("GUI presentation close is unavailable")
        await callback()

    def http_extension_registry(self) -> object | None:
        return self._http_extension_registry

    def settings_secrets(self) -> SettingsSecretsPort:
        return self._settings_secrets

    def state(self) -> UiApplicationState:
        return self._state_owner.snapshot()

    def effective_osc_ports(self) -> tuple[int | None, int | None]:
        return self._runtime_shutdown.effective_osc_ports()

    async def photo_status(self, *, refresh: bool = True) -> PhotoStatusSnapshot:
        if self._photo_status_provider is None:
            return PhotoStatusSnapshot(None)
        return await self._photo_status_provider(refresh=refresh)

    async def test_photo_coordinates(self) -> str:
        if self._photo_coordinate_tester is None:
            raise ValueError("photo calibration unavailable")
        return await self._photo_coordinate_tester()

    def output_status(self) -> dict[str, dict[str, object]]:
        if self._output_status_provider is None:
            raise RuntimeError("application output owners are not composed")
        return self._output_status_provider()

    def scene_observation(self) -> dict[str, object]:
        snapshot = (
            self._scene_observation_provider()
            if self._scene_observation_provider is not None
            else None
        )
        return {
            "observation_succeeded": (
                snapshot.get("process_observation_succeeded") if snapshot else None
            ),
            "process_present": snapshot.get("process_present") if snapshot else None,
            "observation_diagnostic_id": (
                snapshot.get("observation_diagnostic_id") if snapshot else None
            ),
        }

    async def wait_overlay_transition(self) -> dict[str, object]:
        return await self._overlay.wait_overlay_transition()

    def compatibility_settings(self) -> AppSettingsVNext | None:
        return self._state_owner.compatibility_settings()

    @property
    def overlay_calibration(self) -> object | None:
        return self._state_owner.overlay_calibration()

    def _freeze_startup(self) -> None:
        self._startup_closed = True
        task = self._startup_task
        if task is not None and not task.done():
            task.cancel()

    async def _drain_startup(self) -> None:
        task = self._startup_task
        if task is None or task.done():
            return
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled():
                raise

    async def start(self) -> None:
        attempt_id = f"startup-{uuid4().hex}"
        process_id = os.getpid()
        self._emit_startup_diagnostic(
            ApplicationStartupDiagnostic(
                outcome="entered",
                attempt_id=attempt_id,
                process_id=process_id,
                monotonic_ns=time.monotonic_ns(),
            )
        )
        try:
            if self._startup_closed:
                raise asyncio.CancelledError
            if self._agent_chat is not None:
                await self._agent_chat.start()
            task = asyncio.create_task(self._startup.start(), name="application-startup")
            self._startup_task = task
            await task
            if self._control is not None:
                await self._control.start_preferences()
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            primary = getattr(exc, "diagnostics", None)
            if not isinstance(primary, ErrorDiagnostics):
                phase = getattr(self._startup, "phase", "startup_prepare")
                primary = ErrorDiagnostics(
                    component="application_startup",
                    operation=phase,
                    code="startup_prepare_failed",
                    category="lifecycle",
                    visibility="basic",
                    content_policy="metadata_only",
                    status_code=None,
                    retry_after_ms=None,
                    fields={"phase": phase, **safe_exception_fields(exc)},
                )
            self._emit_startup_diagnostic(
                ApplicationStartupDiagnostic(
                    outcome="cancelled" if cancelled else "failed",
                    attempt_id=attempt_id,
                    process_id=process_id,
                    monotonic_ns=time.monotonic_ns(),
                    exception_class=None if cancelled else type(exc).__name__,
                    diagnostics=primary,
                )
            )
            self.application_lifecycle().set_primary_failure(primary.diagnostic_id)
            try:
                await self.stop()
            except BaseException:
                pass
            raise
        self._emit_startup_diagnostic(
            ApplicationStartupDiagnostic(
                outcome="completed",
                attempt_id=attempt_id,
                process_id=process_id,
                monotonic_ns=time.monotonic_ns(),
            )
        )

    def _emit_startup_diagnostic(self, diagnostic: ApplicationStartupDiagnostic) -> None:
        try:
            self._runtime_logging.emit_startup_diagnostic(diagnostic)
        except Exception:
            pass

    async def stop(self) -> None:
        await self.application_lifecycle().shutdown()

    def application_lifecycle(self) -> ApplicationShutdownCoordinator:
        lifecycle = self._application_lifecycle
        if lifecycle is None:
            lifecycle = ApplicationShutdownCoordinator(
                (
                    *self._registered_application_shutdown_callbacks,
                    *self._owned_application_shutdown_callbacks,
                ),
                diagnostics_sink=self._runtime_shutdown.emit_application_shutdown_diagnostic,
                runtime_state_supplier=(self._runtime_shutdown.application_shutdown_runtime_states),
            )
            self._application_lifecycle = lifecycle
        return lifecycle

    def capture_application_shutdown_stall_diagnostic(
        self,
    ) -> ApplicationShutdownStallDiagnostic:
        return self.application_lifecycle().capture_stall_diagnostic()

    def register_application_shutdown_callbacks(
        self,
        callbacks: Sequence[ApplicationShutdownCallback],
    ) -> None:
        lifecycle = self._application_lifecycle
        if lifecycle is not None:
            lifecycle.register_callbacks(
                callbacks,
                before_existing=True,
            )
        else:
            self._registered_application_shutdown_callbacks.extend(callbacks)

    def _admit_application_intent(self, intent_name: str) -> None:
        self.application_lifecycle().admit_intent(intent_name)

    async def _publish_osc_state(self) -> None:
        callback = self._osc_state_publisher
        if callback is None:
            return
        try:
            result = callback()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            emit_failure(
                logging.getLogger(__name__),
                ErrorDiagnostics(
                    component="application_notification",
                    operation="osc_state_notification",
                    code="application_state_notification_failed",
                    category="lifecycle",
                    visibility="basic",
                    content_policy="metadata_only",
                    status_code=None,
                    retry_after_ms=None,
                    fields={"phase": "osc_state_notification", **safe_exception_fields(exc)},
                ),
                severity="warning",
                disposition="degraded",
            )

    def emit_application_shutdown_diagnostic(
        self,
        diagnostic: ApplicationShutdownDiagnostic,
    ) -> Awaitable[None] | None:
        return self._runtime_shutdown.emit_application_shutdown_diagnostic(diagnostic)

    def log_basic(self, message: str, *, level: int = logging.INFO) -> None:
        self._runtime_logging.emit_basic(message, level=level)

    def log_diagnostic(self, message: str, *, level: int = logging.INFO) -> None:
        self._runtime_logging.emit_diagnostic(message, level=level)

    async def submit_text(self, text: str) -> TextSubmissionAdmission | None:
        return await self._input_runtime.submit_text(text)

    def set_manual_input_activity(self, has_text: bool) -> None:
        self._input_runtime.set_manual_input_activity(has_text)

    async def set_translation_enabled(
        self,
        enabled: bool,
        *,
        allow_authorization: bool = True,
    ) -> object:
        result = await self._input_runtime.set_translation_enabled(
            enabled,
            allow_authorization=allow_authorization,
        )
        await self._publish_osc_state()
        return result

    async def set_stt_enabled(self, enabled: bool) -> object:
        await self._yield_audio_test_capture("self", enabled)
        result = await self._input_runtime.set_stt_enabled(enabled)
        await self._publish_osc_state()
        return result

    async def set_peer_translation_enabled(
        self, enabled: bool, *, enable_captions: bool = True
    ) -> object:
        await self._yield_audio_test_capture("peer", enabled)
        result = await self._peer_capture.set_peer_translation_enabled(
            enabled, enable_captions=enable_captions
        )
        await self._publish_osc_state()
        return result

    async def set_overlay_enabled(self, enabled: bool) -> object:
        result = await self._overlay.set_overlay_enabled(enabled)
        await self._publish_osc_state()
        return result

    async def retry_peer_process_capture(self) -> bool:
        return bool(await self._peer_capture.retry_peer_process_capture())

    async def apply_loopback_capture_option(self, value: str) -> None:
        await self._peer_capture.apply_loopback_capture_option(value)

    def list_loopback_capture_options(self) -> object:
        return self._peer_capture.list_loopback_capture_options()

    def list_loopback_process_options(self) -> object:
        return self._peer_capture.list_loopback_process_options()

    def list_loopback_device_options(self) -> object:
        return self._peer_capture.list_loopback_device_options()

    def current_loopback_capture_option_value(self) -> object:
        return self._peer_capture.current_loopback_capture_option_value()

    def loopback_capture_summary(self) -> object:
        return self._peer_capture.loopback_capture_summary()

    async def on_dashboard_language_change(self, change: LanguageSelectionChange) -> None:
        await self._settings.on_dashboard_language_change(change)

    def capture_settings_view_change(self, settings: AppSettingsVNext) -> object:
        return self._settings.capture_settings_view_change(settings)

    def merge_settings_view_change_with_current(self, captured: object) -> AppSettingsVNext:
        return self._settings.merge_settings_view_change_with_current(captured)

    def refresh_settings_projection(
        self,
        *,
        preserve_custom_vocab_draft: bool = False,
    ) -> bool:
        return bool(
            self._settings.refresh_settings_projection(
                preserve_custom_vocab_draft=preserve_custom_vocab_draft,
            )
        )

    def refresh_settings_after_openrouter_pkce_success(self) -> bool:
        return bool(self._settings.refresh_settings_after_openrouter_pkce_success())

    def merge_settings_tab_apply_with_current_languages(
        self, settings: AppSettingsVNext
    ) -> AppSettingsVNext:
        return self._settings.merge_settings_tab_apply_with_current_languages(settings)

    async def apply_settings(
        self,
        settings: AppSettingsVNext,
        *,
        provider_requested: bool = False,
    ) -> object:
        result = await self._settings.apply_settings(
            settings, provider_requested=provider_requested
        )
        await self._publish_osc_state()
        return result

    async def apply_providers(
        self,
        settings: AppSettingsVNext | None = None,
        *,
        force_rebuild_llm: bool = False,
        persist_settings: bool = True,
        refresh_ui: bool = True,
    ) -> object:
        if not refresh_ui:
            result = await self._provider.apply_providers(
                settings,
                force_rebuild_llm=force_rebuild_llm,
                persist_settings=persist_settings,
                refresh_ui=False,
            )
        elif force_rebuild_llm:
            if settings is None:
                if persist_settings:
                    result = await self._provider.apply_providers(force_rebuild_llm=True)
                else:
                    result = await self._provider.apply_providers(
                        force_rebuild_llm=True,
                        persist_settings=False,
                    )
            else:
                if persist_settings:
                    result = await self._provider.apply_providers(
                        settings,
                        force_rebuild_llm=True,
                    )
                else:
                    result = await self._provider.apply_providers(
                        settings,
                        force_rebuild_llm=True,
                        persist_settings=False,
                    )
        elif settings is None:
            if persist_settings:
                result = await self._provider.apply_providers()
            else:
                result = await self._provider.apply_providers(persist_settings=False)
        else:
            if persist_settings:
                result = await self._provider.apply_providers(settings)
            else:
                result = await self._provider.apply_providers(
                    settings,
                    persist_settings=False,
                )
        await self._publish_osc_state()
        return result

    async def install_selected_gpu_model_if_needed(self) -> None:
        await self._provider.install_selected_gpu_model_if_needed()

    async def ensure_gpu_device_discovery(self) -> None:
        await self._provider.ensure_gpu_device_discovery()

    def audio_test_start_revision(self) -> int:
        return self._audio_test_start_revision

    async def start_audio_test(
        self,
        *,
        observation_callback: Callable[[str, tuple[object, ...]], object] | None = None,
        admission_revision: int | None = None,
    ) -> bool:
        if admission_revision != self._audio_test_start_revision:
            return False
        return bool(
            await self._audio_test.start_audio_test(observation_callback=observation_callback)
        )

    async def diagnose_audio(self, *, admission_revision: int | None = None) -> dict[str, object]:
        return await self._audio_test.diagnose_audio(
            is_current=lambda: admission_revision == self._audio_test_start_revision
        )

    def audio_test_snapshot(self) -> dict[str, object]:
        return self._audio_test.audio_test_snapshot()

    async def wait_audio_test_ready(self) -> bool:
        return await self._audio_test.wait_audio_test_ready()

    async def stop_audio_test(self) -> None:
        self._audio_test_start_revision += 1
        await self._audio_test.stop_audio_test()

    async def _yield_audio_test_capture(self, channel: str, enabled: bool) -> None:
        self._audio_test.release_audio_test_capture_restore(channel)
        if enabled:
            self._audio_test_start_revision += 1
        if enabled and self.state().audio_test_active:
            await self._audio_test.stop_audio_test()
            if self.state().audio_test_active:
                raise RuntimeError("Audio test resources are still being released")

    async def set_desktop_overlay_captions_locked(self, locked: bool) -> dict[str, str]:
        return await self._overlay.set_desktop_overlay_captions_locked(locked)

    async def set_desktop_overlay_size_preset(self, size_preset: str) -> dict[str, str]:
        return await self._overlay.set_desktop_overlay_size_preset(size_preset)

    async def reset_desktop_overlay_position(self) -> dict[str, str]:
        return await self._overlay.reset_desktop_overlay_position()

    def begin_overlay_calibration(self) -> object:
        return self._overlay.begin_overlay_calibration()

    def set_overlay_calibration_field(self, *args: Any, **kwargs: Any) -> object:
        return self._overlay.set_overlay_calibration_field(*args, **kwargs)

    def apply_overlay_calibration(self) -> object:
        return self._overlay.apply_overlay_calibration()

    def cancel_overlay_calibration(self) -> object:
        return self._overlay.cancel_overlay_calibration()

    def overlay_peer_presentation_state(self) -> OverlayPeerPresentationState | None:
        return self._peer_capture.overlay_peer_presentation_state()

    def dashboard_managed_auth_action(self) -> str:
        if uses_direct_voice(self.compatibility_settings(), "self"):
            return "continue"
        if self._managed_auth_runtime.external_task_names:
            return "in_progress"
        return str(self._managed.dashboard_managed_auth_action())

    def dashboard_managed_auth_prompt_kind(self) -> str:
        return str(self._managed.dashboard_managed_auth_prompt_kind())

    def managed_account_snapshot(self) -> dict:
        snapshot = self._managed.managed_account_snapshot()
        if self._managed_auth_runtime.external_task_names:
            snapshot["in_progress"] = True
        return snapshot

    async def refresh_managed_account_usage(self) -> dict:
        return await self._managed.refresh_managed_account_usage()

    def managed_auth_last_failure_kind(self) -> str:
        accessor = getattr(self._managed, "managed_auth_last_failure_kind", None)
        if not callable(accessor):
            return "failed"
        kind = accessor()
        return kind if isinstance(kind, str) else "failed"

    def managed_auth_last_message_key(self) -> str | None:
        return self._managed.managed_auth_last_message_key()

    async def apply_telemetry_enabled(self, enabled: bool) -> Any | None:
        return await self._settings.apply_telemetry_enabled(enabled)

    async def apply_settings_intent(self, intent: ImmediateSettingsIntent) -> object:
        result = await self._settings.apply_settings_intent(intent)
        await self._publish_osc_state()
        return result

    async def apply_settings_change(self, intent: object | None) -> SettingsApplyOutcome:
        with self._settings_results.capture() as scope:
            try:
                if intent is None:
                    raw = await self._settings.retry_settings_runtime()
                elif isinstance(intent, ProviderApplyIntent):
                    settings = self._settings.materialize_provider_intent(intent)
                    self.log_basic(
                        "[Settings] provider_apply_requested "
                        f"self={settings.intent.stt.provider} peer={settings.intent.peer_stt.provider}"
                    )
                    raw = await self._provider.apply_providers(settings)
                elif isinstance(intent, PromptApplyIntent):
                    raw = await self._settings.apply_prompt_intent(intent)
                elif isinstance(intent, LoopbackCaptureSettingsIntent):
                    raw = await self._peer_capture.apply_loopback_capture_option(intent.value)
                elif isinstance(intent, TelemetrySettingsIntent):
                    raw = await self._settings.apply_telemetry_enabled(intent.enabled)
                elif isinstance(intent, LanguageSelectionChange):
                    raw = await self._settings.on_dashboard_language_change(intent)
                else:
                    raw = await self._settings.apply_settings_intent(intent)
            except Exception as exc:
                emit_failure(
                    logging.getLogger(__name__),
                    ErrorDiagnostics(
                        component="gui_settings_apply",
                        operation="apply_settings_change",
                        code="settings_apply_exception",
                        category="transaction",
                        visibility="basic",
                        content_policy="metadata_only",
                        status_code=None,
                        retry_after_ms=None,
                        fields=safe_exception_fields(exc),
                    ),
                )
                raw = False
            result = scope.current
        await self._publish_osc_state()
        if scope.reverted:
            return SettingsApplyOutcome(
                saved=False, applied=False, transaction=result, reverted=True
            )
        if result is None:
            return SettingsApplyOutcome(
                saved=True if raw is True or intent is None else None,
                applied=raw is True,
            )
        return SettingsApplyOutcome(
            saved=result.status.startswith("settings_commit_success_"),
            applied=result.status == "settings_commit_success_runtime_applied",
            transaction=result,
        )

    def preset_runtime_converged(self, candidate: AppSettingsVNext) -> bool:
        return self._settings.preset_runtime_converged(candidate)

    async def apply_preset_candidate(
        self, candidate: AppSettingsVNext, *, http_extension: LoadedHttpExtension | None = None
    ) -> SettingsApplyOutcome:
        result = await self._settings.apply_preset_candidate(
            candidate,
            http_extension=http_extension,
            publish_runtime_state=self._publish_osc_state,
        )
        return SettingsApplyOutcome(
            saved=result.status.startswith("settings_commit_success_"),
            applied=result.status == "settings_commit_success_runtime_applied",
            transaction=result,
        )

    def preset_presentation(self) -> PresetPresentation | None:
        return self._control.preset_presentation.current if self._control is not None else None

    def observe_preset_presentation(
        self, callback: Callable[[PresetPresentation], None]
    ) -> Callable[[], None]:
        if self._control is None:
            return lambda: None
        return self._control.preset_presentation.observe(callback)

    def invalidate_preset_presentation(self) -> None:
        if self._control is not None:
            self._control.preset_presentation.invalidate()

    def latest_voice_receipt(self) -> dict | None:
        return self._control.latest_voice_receipt() if self._control is not None else None

    def voice_transcript(self, session: str, epoch: int, turn: int) -> str | None:
        if self._control is None:
            return None
        return self._control.voice_transcript(session, epoch, turn)

    def observe_voice_input_events(self, callback: Callable[[dict], None]) -> None:
        if self._control is not None:
            self._control.events.observe("voice_input", callback)

    async def _preset_command(self, command: str, arguments: dict) -> dict:
        control = self.control()
        receipt = await control.submit(command, arguments, request_id=f"ui-{uuid4().hex}")
        operation_id = receipt.get("operation_id")
        if receipt.get("terminal") or operation_id is None:
            return receipt
        return await control.wait(operation_id)

    async def apply_preset(self, slot: int, *, slot_revision: int) -> dict:
        return await self._preset_command(
            "presets.apply", {"selector": slot, "slot_revision": slot_revision}
        )

    async def save_preset(
        self,
        slot: int,
        *,
        slot_revision: int,
        configuration: dict[str, object] | None = None,
    ) -> dict:
        arguments: dict[str, object] = {"slot": slot, "slot_revision": slot_revision}
        if configuration is not None:
            arguments["configuration"] = configuration
        return await self._preset_command("presets.save", arguments)

    async def rename_preset(self, slot: int, alias: str) -> dict:
        return await self._preset_command("presets.rename", {"slot": slot, "alias": alias})

    def _preset_editor_base(self, base_slot: int | None) -> AppSettingsVNext:
        current = self.compatibility_settings()
        if current is None:
            raise RuntimeError("settings not loaded")
        if base_slot is not None:
            configuration = current.intent.presets.slot(base_slot).configuration
            if configuration is not None:
                current = materialize_preset(current, configuration)
        return current

    def preset_editor_values(self, base_slot: int | None) -> PresetEditorValues:
        intent = self._preset_editor_base(base_slot).intent
        languages = intent.languages
        translation = with_self_voice_route(intent.translation, ASR_LLM_VOICE_ROUTE)
        value = translation.model
        if value == TranslationModel.MANAGED_GEMMA.value:
            value = (
                "managed_gemma_gpu"
                if translation.connection == TranslationConnection.GPU.value
                else "managed_gemma_cpu"
            )
        return PresetEditorValues(
            languages=PresetLanguages(
                source=languages.source_language,
                target=languages.target_language,
                secondary_target=languages.secondary_target_language,
                peer_source=languages.peer_source_language,
                peer_target=languages.peer_target_language,
                peer_source_mode=languages.peer_source_mode,
                secondary_source=languages.secondary_source_language,
            ),
            self_stt=str(intent.stt.provider),
            peer_stt=str(intent.peer_stt.provider),
            translation=str(value),
            self_direct=intent.translation.self_voice_route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            peer_direct=intent.translation.peer_voice_route == GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
        )

    def preset_editor_configuration(
        self, *, base_slot: int | None, values: PresetEditorValues
    ) -> dict[str, object]:
        return snapshot_preset(self._preset_editor_candidate(base_slot, values))

    def preset_editor_secondary_source_codes(
        self, *, base_slot: int | None, values: PresetEditorValues
    ) -> frozenset[str]:
        return self_secondary_source_language_codes(
            self._preset_editor_candidate(base_slot, values)
        )

    def _preset_editor_candidate(
        self, base_slot: int | None, values: PresetEditorValues
    ) -> AppSettingsVNext:
        base = self._preset_editor_base(base_slot)
        languages = base.intent.languages
        chosen = values.languages
        candidate = materialize_language_selection(
            base,
            LanguageSelectionChange(
                source_code=chosen.source,
                target_code=chosen.target,
                secondary_target_code=chosen.secondary_target,
                secondary_source_code=chosen.secondary_source,
                peer_source_code=chosen.peer_source,
                peer_target_code=chosen.peer_target,
                peer_source_mode=chosen.peer_source_mode,
                recent_source_codes=tuple(languages.recent_source_languages),
                recent_target_codes=tuple(languages.recent_target_languages),
            ),
        )
        edits: list[object] = []
        for edit, direct, route in (
            (SelfVoiceRouteEdit, values.self_direct, candidate.intent.translation.self_voice_route),
            (PeerVoiceRouteEdit, values.peer_direct, candidate.intent.translation.peer_voice_route),
        ):
            wanted = GEMINI_LIVE_TRANSLATE_VOICE_ROUTE if direct else ASR_LLM_VOICE_ROUTE
            if route != wanted:
                edits.append(edit(wanted))
        if edits:
            candidate = self._settings.materialize_provider_intent(
                ProviderApplyIntent(tuple(edits)), base=candidate
            )
            edits = []
        if values.self_stt != str(candidate.intent.stt.provider):
            edits.append(SelfSttProviderEdit(STTProviderName(values.self_stt)))
        if values.peer_stt != str(candidate.intent.peer_stt.provider):
            edits.append(PeerSttProviderEdit(STTProviderName(values.peer_stt)))
        if values.translation in {"managed_gemma_cpu", "managed_gemma_gpu"}:
            model = TranslationModel.MANAGED_GEMMA
            connection: TranslationConnection | None = (
                TranslationConnection.GPU
                if values.translation == "managed_gemma_gpu"
                else TranslationConnection.CPU
            )
        else:
            model = TranslationModel(values.translation)
            connection = None
        selection = translation_selection_snapshot(candidate)
        if not values.self_direct and (
            model != selection.model
            or (connection is not None and connection != selection.connection)
        ):
            history = dict(selection.connection_history)
            if connection is None:
                saved = history.get(model)
                connection = (
                    saved
                    if saved in supported_translation_connections(model)
                    else default_translation_connection(model)
                )
            history[model] = connection
            edits.append(
                TranslationSelectionEdit(
                    replace(
                        selection,
                        model=model,
                        connection=connection,
                        connection_history=tuple(history.items()),
                    ),
                    ((model, connection),),
                )
            )
        if edits:
            candidate = self._settings.materialize_provider_intent(
                ProviderApplyIntent(tuple(edits)), base=candidate
            )
        return candidate

    async def apply_prompt_intent(self, intent: PromptApplyIntent) -> object:
        result = await self._settings.apply_prompt_intent(intent)
        await self._publish_osc_state()
        return result

    async def apply_provider_intent(self, intent: ProviderApplyIntent) -> object:
        settings = self._settings.materialize_provider_intent(intent)
        self.log_basic(
            "[Settings] provider_apply_requested "
            f"self={settings.intent.stt.provider} peer={settings.intent.peer_stt.provider}"
        )
        result = await self._provider.apply_providers(settings)
        await self._publish_osc_state()
        return result

    def settings_overlay_snapshot(self) -> OverlaySettingsSnapshot | None:
        return self._settings.overlay_snapshot()

    def settings_general_snapshot(self) -> GeneralSettingsSnapshot | None:
        return self._settings.general_snapshot()

    async def accept_peer_translation_eula_and_enable(self) -> object:
        settings = self.compatibility_settings()
        if settings is not None:
            from dataclasses import replace

            settings = replace(
                settings,
                state=replace(
                    settings.state,
                    peer_translation=replace(
                        settings.state.peer_translation,
                        eula_accepted=True,
                    ),
                ),
            )
            await self.apply_settings(settings)
        return await self.set_peer_translation_enabled(True)

    def local_llm_selected(self) -> bool:
        return self.state().provider_name == "local_llm"

    async def connect_openrouter_via_pkce(
        self,
        *,
        target: OpenRouterPkceTarget | None,
        launch_source: str,
        open_browser: bool = True,
        authorization_url_sink: Callable[[str], None] | None = None,
    ) -> bool:
        try:
            return bool(
                await self._provider.connect_openrouter_via_pkce(
                    target=target,
                    launch_source=launch_source,
                    open_browser=open_browser,
                    authorization_url_sink=authorization_url_sink,
                )
            )
        finally:
            self.invalidate_preset_presentation()

    def reopen_openrouter_pkce_authorization_url(self) -> None:
        self._provider.reopen_openrouter_pkce_authorization_url()

    def chatgpt_account_snapshot(self) -> ChatGptAccountSnapshot:
        return self._provider.chatgpt_account_snapshot()

    async def connect_chatgpt(
        self,
        *,
        open_browser: bool = True,
        authorization_url_sink: Callable[[str], None] | None = None,
    ) -> ChatGptConnectResult:
        try:
            result = await self._provider.connect_chatgpt(
                open_browser=open_browser,
                authorization_url_sink=authorization_url_sink,
            )
        finally:
            self.invalidate_preset_presentation()
        await self._publish_osc_state()
        return result

    def reopen_chatgpt_authorization_url(self) -> bool:
        return bool(self._provider.reopen_chatgpt_authorization_url())

    def cancel_chatgpt_sign_in(self) -> None:
        self._provider.cancel_chatgpt_sign_in()

    def chatgpt_sign_in_required(self, *, snapshot: ChatGptAccountSnapshot | None = None) -> bool:
        return not uses_direct_voice(self.compatibility_settings(), "self") and bool(
            self._provider.chatgpt_sign_in_required(snapshot=snapshot)
        )

    async def select_chatgpt_translation(self) -> object:
        from dataclasses import replace

        from puripuly_heart.app.ports.settings_view import TranslationSelectionEdit
        from puripuly_heart.app.services.settings.settings_application import (
            translation_selection_snapshot,
        )
        from puripuly_heart.config.translation_values import (
            TranslationConnection,
            TranslationModel,
        )

        settings = self.compatibility_settings()
        if settings is None:
            return None
        selection = translation_selection_snapshot(settings)
        model = TranslationModel.GPT_6_LUNA
        connection = TranslationConnection.CHATGPT
        if selection.model == model and selection.connection == connection:
            return True
        history = dict(selection.connection_history)
        history[model] = connection
        edit = TranslationSelectionEdit(
            replace(
                selection,
                model=model,
                connection=connection,
                connection_history=tuple(
                    (candidate, history[candidate])
                    for candidate in TranslationModel
                    if candidate in history
                ),
                previous_llm_model=None,
            ),
            ((model, connection),),
        )
        return await self.apply_provider_intent(ProviderApplyIntent((edit,)))

    async def sign_out_chatgpt(self) -> ChatGptSignOutResult:
        settings = self.compatibility_settings()
        if (
            settings is not None
            and not uses_direct_voice(settings, "self")
            and self.state().translation_enabled
        ):
            translation = settings.intent.translation
            if provider_llm_for_translation(translation.model, translation.connection) == "chatgpt":
                await self.set_translation_enabled(False)
        try:
            result = await self._provider.sign_out_chatgpt()
        finally:
            self.invalidate_preset_presentation()
        await self._publish_osc_state()
        return result

    def build_managed_openrouter_byok_target(self) -> OpenRouterPkceTarget | None:
        return self._provider.build_managed_openrouter_byok_target()

    async def begin_alibaba_connection_draft(self) -> AlibabaConnectionDraftSnapshot:
        return await self._provider.begin_alibaba_connection_draft()

    async def alibaba_connection_draft(self) -> AlibabaConnectionDraftSnapshot:
        return await self._provider.alibaba_connection_draft()

    async def alibaba_active_connection(self) -> AlibabaConnectionDraftSnapshot:
        return await self._provider.alibaba_active_connection()

    async def edit_alibaba_connection_draft(
        self,
        *,
        token: str,
        region: AlibabaRegion | None = None,
        endpoint_mode: AlibabaEndpointMode | None = None,
        api_host: str | None = None,
    ) -> AlibabaConnectionDraftSnapshot:
        return await self._provider.edit_alibaba_connection_draft(
            token=token,
            region=region,
            endpoint_mode=endpoint_mode,
            api_host=api_host,
        )

    async def verify_alibaba_connection_draft(
        self,
        *,
        token: str,
        capability: Literal["asr", "translation", "both"],
        api_key: str | None = None,
    ) -> AlibabaConnectionDraftSnapshot:
        return await self._provider.verify_alibaba_connection_draft(
            token=token,
            capability=capability,
            api_key=api_key,
        )

    async def apply_alibaba_connection_draft(self, *, token: str) -> AlibabaConnectionApplyResult:
        result = await self._provider.apply_alibaba_connection_draft(token=token)
        await self._publish_osc_state()
        return result

    def cancel_alibaba_connection_draft(self, *, token: str) -> None:
        self._provider.cancel_alibaba_connection_draft(token=token)

    async def verify_api_key(
        self, provider: str, key: str
    ) -> ProviderCredentialVerificationOutcome:
        return await self._provider.verify_api_key(provider, key)

    def persist_api_key_verification(self, provider: str, key: str, success: bool) -> None:
        self._provider.persist_api_key_verification(provider, key, success)

    async def persist_provider_secret_change(self, key: str, value: str) -> bool:
        if key == SettingsSecretKey.PHOTO_API_KEY:
            stripped = value.strip()
            action = "set" if stripped else "clear"
            result = self._settings_secrets.mutate(
                SettingsSecretMutation(SettingsSecretKey.PHOTO_API_KEY, stripped)
            )
            if not result.succeeded:
                failure = result.diagnostics
                self._settings_results.set(
                    TransactionResult(
                        status=TRANSACTION_STATUS_SECRET_WRITE_FAILED,
                        message=None,
                        diagnostics=ErrorDiagnostics(
                            component="ui_application",
                            operation="secret_mutation",
                            code="secret_write_failed",
                            category="transaction",
                            visibility="basic",
                            content_policy="metadata_only",
                            status_code=failure.status_code if failure is not None else None,
                            retry_after_ms=(
                                failure.retry_after_ms if failure is not None else None
                            ),
                            fields={
                                **(dict(failure.fields) if failure is not None else {}),
                                "action": action,
                                "secret_write_succeeded": False,
                                "phase": "secret_mutation",
                            },
                        ),
                    )
                )
                return False
            refresh_error: Exception | None = None
            if self._photo_policy_changed is not None:
                try:
                    await self._photo_policy_changed()
                except Exception as exc:
                    refresh_error = exc
            if refresh_error is None:
                transaction = TransactionResult(
                    status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED,
                    message=None,
                    diagnostics=None,
                )
            else:
                transaction = TransactionResult(
                    status=TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_DEGRADED,
                    message=None,
                    diagnostics=ErrorDiagnostics(
                        component="ui_application",
                        operation="photo_capture_refresh",
                        code="photo_capture_unavailable",
                        category="lifecycle",
                        visibility="basic",
                        content_policy="metadata_only",
                        status_code=None,
                        retry_after_ms=None,
                        fields={
                            "action": action,
                            "secret_write_succeeded": True,
                            "phase": "photo_capture_refresh",
                            **safe_exception_fields(refresh_error),
                        },
                    ),
                )
            self._settings_results.set(transaction)
            self.invalidate_preset_presentation()
            return True
        changed = bool(await self._provider.persist_provider_secret_change(key, value))
        self.invalidate_preset_presentation()
        return changed

    def clear_provider_verification(self, provider: str) -> None:
        self._provider.clear_provider_verification(provider)

    async def start_qq_managed_auth_from_dialog(self, **kwargs: Any) -> object:
        try:
            return await self._managed.start_qq_managed_auth_from_dialog(**kwargs)
        finally:
            self.invalidate_preset_presentation()

    async def start_discord_managed_auth_from_dialog(self, **kwargs: Any) -> object:
        try:
            return await self._managed.start_discord_managed_auth_from_dialog(**kwargs)
        finally:
            self.invalidate_preset_presentation()

    async def logout_local_managed(self, provider: str) -> dict[str, object]:
        try:
            return await self._managed.logout_local_managed(provider)
        finally:
            self.invalidate_preset_presentation()

    def reopen_discord_managed_auth_browser(self) -> object:
        return None

    def supports_discord_managed_auth_reopen(self) -> bool:
        return False

    def cancel_discord_managed_auth(self) -> object:
        return None

    def translation_enable_succeeded(self, result: object) -> bool:
        if result is False:
            return False
        state = self.state()
        if state.translation_runtime_ready is not None:
            return bool(state.translation_runtime_ready and state.translation_enabled)
        return result is True

    def clear_managed_auth_pending_state(self) -> None:
        self._managed.clear_managed_auth_pending_state()

    def get_event_language_codes(self) -> tuple[str | None, str | None]:
        return self._engagement.get_event_language_codes()

    def schedule_github_star_prompt_translation_success_observed(self) -> None:
        self._engagement.schedule_github_star_prompt_translation_success_observed()

    async def record_app_active_day(self, active_date_utc: str) -> object:
        control = self._control
        return await self._engagement.record_app_active_day(
            active_date_utc,
            ordered=control.run_ordered_ui_mutation if control is not None else None,
        )

    def should_show_github_star_prompt(self) -> bool:
        return bool(self._engagement.should_show_github_star_prompt())

    async def persist_github_star_prompt_eligible_launch(self) -> bool:
        return bool(await self._engagement.persist_github_star_prompt_eligible_launch())

    async def refresh_openrouter_usage_after_launch(self) -> bool:
        return bool(await self._managed.refresh_openrouter_usage_after_launch())

    async def prepare_runtime_after_launch(self) -> None:
        await self._engagement.prepare_runtime_after_launch()

    async def check_for_update(self) -> object | None:
        return await check_for_update()

    def start_github_star_prompt(
        self,
        run_prompt: Callable[[int], Awaitable[bool]],
    ) -> Awaitable[bool]:
        return self._github_star_prompt_runtime.start_launch_prompt(run_prompt)

    def is_current_github_star_prompt_generation(self, generation: int) -> bool:
        return self._github_star_prompt_runtime.is_current_generation(generation)

    def stop_github_star_prompt_ingress(self) -> None:
        self._github_star_prompt_runtime.stop_ingress()

    async def close_github_star_prompt_runtime(self) -> None:
        await self._github_star_prompt_runtime.close()

    def start_managed_auth_task(
        self,
        *,
        task_runner: Callable[[Callable[[], Awaitable[Any]]], object],
        task_factory: Callable[[], Awaitable[Any]],
        task_name: str,
        generation: int,
    ) -> object:
        if self.dashboard_managed_auth_action() == "in_progress":
            raise RuntimeError("Managed authentication is already in progress")
        return self._managed_auth_runtime.start_external_task(
            task_runner=task_runner,
            task_factory=task_factory,
            task_name=task_name,
            generation=generation,
        )

    def clear_managed_auth_task(self, task_name: str) -> None:
        self._managed_auth_runtime.clear_external_task(task_name)

    def cancel_managed_auth_task(
        self,
        handle: object | None,
        *,
        task_name: str,
    ) -> None:
        self._managed_auth_runtime.cancel_external_task(handle, task_name=task_name)

    def managed_auth_task_names(self) -> tuple[str, ...]:
        return self._managed_auth_runtime.external_task_names

    def managed_auth_tasks_open(self) -> bool:
        return not self._managed_auth_runtime.is_closed

    async def close_managed_auth_tasks(self) -> None:
        await self._managed_auth_runtime.close()

    def _github_star_prompt_runtime_diagnostics_sink(
        self,
        event: str,
        metadata: object,
    ) -> None:
        diagnostics = metadata.get("diagnostics") if isinstance(metadata, dict) else None
        if isinstance(diagnostics, ErrorDiagnostics):
            emit_failure(
                logging.getLogger(__name__),
                diagnostics,
                severity="warning",
                disposition="degraded",
            )
        else:
            self.log_diagnostic(
                f"[Lifecycle][GithubStarPromptRuntime] event={event}",
                level=logging.WARNING,
            )

    async def persist_github_star_prompt_opened(
        self,
        *,
        should_open: Callable[[], bool] | None = None,
    ) -> bool:
        return bool(
            await self._engagement.persist_github_star_prompt_opened(
                should_open=should_open,
            )
        )

    async def persist_github_star_prompt_clicked(self) -> None:
        await self._engagement.persist_github_star_prompt_clicked()

    def cycle_debug_capture_fault_profile(self) -> str:
        return str(self._diagnostics.cycle_debug_capture_fault_profile())

    def cycle_debug_stt_fault_profile(self) -> str:
        return str(self._diagnostics.cycle_debug_stt_fault_profile())

    def clear_debug_audio_fault_profiles(self) -> None:
        self._diagnostics.clear_debug_audio_fault_profiles()

    def toggle_debug_photo_limited(self) -> bool:
        return bool(self._diagnostics.toggle_debug_photo_limited())

    def handle_gpu_notice_action(self, action: GpuNoticeAction) -> object:
        return self._provider.handle_gpu_notice_action(action)

    async def handle_managed_gemma_notice_action(
        self,
        action: ManagedGemmaNoticeAction,
    ) -> object:
        return await self._provider.handle_managed_gemma_notice_action(action)

    def model_asset_entries(self) -> tuple[object, ...]:
        return self._provider.model_asset_entries()

    async def refresh_model_assets(self) -> tuple[object, ...]:
        return await self._provider.refresh_model_assets()

    async def download_model_asset(self, model_id: str, *, source: str | None = None) -> object:
        try:
            return await self._provider.download_model_asset(model_id, source=source)
        finally:
            self.invalidate_preset_presentation()

    async def import_model_asset(self, model_id: str, directory: Path) -> object:
        try:
            return await self._provider.import_model_asset(model_id, directory)
        finally:
            self.invalidate_preset_presentation()

    async def cancel_model_asset(self, model_id: str) -> bool:
        return await self._provider.cancel_model_asset(model_id)

    async def delete_model_asset(self, model_id: str) -> object:
        try:
            return await self._provider.delete_model_asset(model_id)
        finally:
            self.invalidate_preset_presentation()


for _intent_method_name in UI_APPLICATION_USER_INTENT_METHODS:
    setattr(
        UiApplicationBoundary,
        _intent_method_name,
        _guard_application_intent(getattr(UiApplicationBoundary, _intent_method_name)),
    )


__all__ = ["UI_APPLICATION_USER_INTENT_METHODS", "UiApplicationBoundary"]
