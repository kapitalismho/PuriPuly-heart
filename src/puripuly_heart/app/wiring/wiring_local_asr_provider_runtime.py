from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import cast

from puripuly_heart.app.adapters.asr_worker_process import DefaultASRWorkerProcessFactory
from puripuly_heart.app.services.local_asr.local_asr_selection import LOCAL_CPU_PROVIDERS
from puripuly_heart.config.provider_values import (
    LOCAL_GPU_PROVIDERS,
    STTProviderName,
    custom_stt_selection_for_provider,
    is_custom_stt_provider,
)
from puripuly_heart.core.asr_worker import ASRWorkerProcessFactoryPort
from puripuly_heart.core.audio.listen_delivery import (
    LISTEN_RETAINED_SEGMENT_SLOTS,
    ListenDeliveryController,
)
from puripuly_heart.core.audio.ownership import AudioSegmentSettingsSnapshot
from puripuly_heart.core.clock import Clock
from puripuly_heart.core.local_asr.local_asr_provider_runtime import (
    LocalASRProviderRuntimeCallbacks,
    LocalASRProviderRuntimePort,
    ProviderGpuRuntimePort,
    ProviderRuntimeBuildRequest,
    ProviderRuntimeProviderFactoryPort,
    ProviderRuntimeTerminalFailureSink,
)
from puripuly_heart.core.local_asr.local_asr_provisioning import LocalASRProvisioningPort
from puripuly_heart.core.local_asr.local_gpu_assets import local_gpu_model_path
from puripuly_heart.core.local_asr.local_stt_catalog import LOCAL_GPU_MODEL_BY_PROVIDER
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.runtime.gpu_asr import (
    GPU_CUDA_ACTIVATION_SECONDS,
    GPU_CUDA_PREPARATION_SECONDS,
    SharedGpuASRRuntime,
)
from puripuly_heart.core.runtime.local_asr_provider_runtime import (
    LocalASRProviderRuntimeOwner,
    ProviderRuntimeDiagnosticSink,
    ProviderRuntimeStateChanged,
)
from puripuly_heart.core.runtime_logging import SessionRuntimeLoggingService
from puripuly_heart.core.storage.secrets import SecretStore
from puripuly_heart.core.stt.backend import (
    PermanentSTTScopedSessionError,
    STTScopedTurnSession,
    STTSessionProjection,
)
from puripuly_heart.core.stt.custom import validate_peer_custom_stt_configuration
from puripuly_heart.core.stt.notifications import FinalTranscriptSuppressedNotification
from puripuly_heart.core.stt.rolling import RollingCredentialPolicy, RollingSTTBackend
from puripuly_heart.core.stt.scoped_engine import (
    ScopedRecognitionEngine,
    STTRecognitionWatchdogs,
    STTRetentionProfile,
)
from puripuly_heart.core.stt.scoped_normalizer import STTNormalizationDiagnostic
from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend
from puripuly_heart.providers.stt.gemini_transcribe import (
    GEMINI_TRANSCRIBE_MAX_SESSION_AGE_S,
)
from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend
from puripuly_heart.providers.stt.qwen_audio import QwenAudioStreamingSTTBackend
from puripuly_heart.providers.stt.soniox import SONIOX_MAX_SESSION_AGE_S

from .wiring_stt_factory import (
    STTCredentials,
    create_stt_backend_from_resolved_config,
    prepare_local_stt_backend_dependencies,
    prepare_rolling_stt_credentials,
    resolve_stt_credentials,
)

FinalTranscriptSuppressedSink = Callable[[FinalTranscriptSuppressedNotification], object]
FaultProfileProvider = Callable[[], object]
_ACTUAL_DEGRADATION_REASONS = frozenset(
    {
        "language_run_conservation_fallback",
        "language_run_limit_fallback",
        "invalid_language_run_fallback",
        "speaker_run_conservation_fallback",
        "speaker_run_limit_fallback",
        "invalid_speaker_run_fallback",
    }
)
_LOCAL_PROVIDER_IDS = frozenset(
    {
        STTProviderName.LOCAL_CPU_AUTO.value,
        STTProviderName.LOCAL_COHERE_NANO.value,
        STTProviderName.LOCAL_GIGAAM.value,
        STTProviderName.LOCAL_KANARIA_JAPANESE.value,
        STTProviderName.LOCAL_FUN_ASR_NANO.value,
        STTProviderName.LOCAL_QWEN_GPU.value,
        STTProviderName.LOCAL_COHERE_GPU.value,
    }
)
_REALTIME_PROVIDER_IDS = frozenset(
    {
        STTProviderName.SONIOX.value,
        STTProviderName.DEEPGRAM.value,
        STTProviderName.GEMINI_TRANSCRIBE.value,
        STTProviderName.ELEVENLABS_SCRIBE.value,
        STTProviderName.QWEN_AUDIO.value,
        STTProviderName.ROLLING_FREE.value,
        STTProviderName.CUSTOM_REALTIME.value,
    }
)
_DEFAULT_REALTIME_MAX_SESSION_AGE_S = 59.0 * 60.0
_MAX_SESSION_AGE_BY_PROVIDER = {
    STTProviderName.SONIOX.value: SONIOX_MAX_SESSION_AGE_S,
    STTProviderName.GEMINI_TRANSCRIBE.value: GEMINI_TRANSCRIBE_MAX_SESSION_AGE_S,
}


def _session_lifetime_enabled(config: object) -> bool:
    provider_id = str(getattr(config, "provider"))
    if provider_id == STTProviderName.CUSTOM.value:
        mode, _ = custom_stt_selection_for_provider(
            provider_id,
            stored_mode=str(getattr(config, "provider_options", {}).get("mode") or ""),
            stored_compatibility=str(
                getattr(config, "provider_options", {}).get("compatibility") or ""
            ),
        )
        return mode == "realtime"
    return provider_id in _REALTIME_PROVIDER_IDS


@dataclass(slots=True)
class SharedSTTProviderFactory(ProviderRuntimeProviderFactoryPort):
    secrets: SecretStore
    clock: Clock
    reset_deadline_s: float
    gpu_model_path: Path | None
    on_final_transcript_suppressed: FinalTranscriptSuppressedSink | None = None
    runtime_logging: SessionRuntimeLoggingService | None = None
    fault_profile_provider: FaultProfileProvider | None = None
    event_ingress_observer: Callable[..., object] | None = None
    asr_process_factory: ASRWorkerProcessFactoryPort | None = None
    cpu_model_root: Path | None = None
    stt_credentials: STTCredentials = field(default_factory=STTCredentials)
    _rolling_policies: dict[str, RollingCredentialPolicy] = field(
        init=False, default_factory=dict, repr=False
    )

    async def create(
        self,
        request: ProviderRuntimeBuildRequest,
        *,
        gpu_runtime: ProviderGpuRuntimePort,
        on_terminal_failure: ProviderRuntimeTerminalFailureSink | None = None,
        isolated: bool = False,
    ) -> object:
        config = request.config
        provider_name = STTProviderName(config.provider)
        if config.channel == "peer" and is_custom_stt_provider(provider_name):
            provider_mode, _compatibility = custom_stt_selection_for_provider(
                provider_name,
                stored_mode=str(config.provider_options.get("mode") or ""),
                stored_compatibility=str(config.provider_options.get("compatibility") or ""),
            )
            validate_peer_custom_stt_configuration(
                mode=provider_mode,
                extra=config.provider_options.get("extra"),
            )
        if config.provider in LOCAL_CPU_PROVIDERS:
            await run_owned_thread_call(partial(prepare_local_stt_backend_dependencies, config))
        gpu_model_path = self.gpu_model_path
        if provider_name in LOCAL_GPU_PROVIDERS and gpu_model_path is None:
            gpu_model_path = await run_owned_thread_call(
                partial(local_gpu_model_path, model_id=LOCAL_GPU_MODEL_BY_PROVIDER[config.provider])
            )
        credentials = None
        rolling = provider_name is STTProviderName.ROLLING_FREE
        policy = None
        if rolling:
            home = (
                self._rolling_policies.get(config.channel) if isolated else None
            ) or RollingCredentialPolicy()
            policy = (
                (lambda: self._rolling_policies.get(config.channel, home)) if isolated else home
            )
            if not isolated:
                await prepare_rolling_stt_credentials(config, self.secrets, self.stt_credentials)
        elif config.provider not in _LOCAL_PROVIDER_IDS:
            credentials = await run_owned_thread_call(
                partial(
                    resolve_stt_credentials,
                    config,
                    self.secrets,
                    stt_credentials=self.stt_credentials,
                )
            )
        backend = create_stt_backend_from_resolved_config(
            config,
            secrets=self.secrets,
            resolved_credentials=credentials,
            rolling_policy=policy,
            rolling_lazy=isolated and rolling,
            gpu_runtime=cast(SharedGpuASRRuntime, gpu_runtime),
            gpu_model_path=gpu_model_path,
            stt_credentials=self.stt_credentials,
            gpu_device_id=request.gpu_device_id,
            asr_process_factory=self.asr_process_factory,
            cpu_model_root=self.cpu_model_root,
            basic_log_sink=(
                None
                if self.runtime_logging is None
                else lambda message, level: self.runtime_logging.emit_basic(
                    message,
                    level=level,
                )
            ),
        )
        if rolling:
            if isolated:
                self._rolling_policies.setdefault(config.channel, home)
            else:
                self._rolling_policies[config.channel] = home
        elif not isolated:
            self._rolling_policies.pop(config.channel, None)
        if isinstance(backend, QwenAudioStreamingSTTBackend):
            backend.monotonic_clock = self.clock.now
        if isinstance(backend, LocalGpuSTTBackend):
            backend.operation_id = request.operation_id
            backend.request_id = request.request_id
        if request.recognition_projection != "scoped":
            raise ValueError("production recognition requires the scoped projection")
        if request.provider_signature is None or request.runtime_signature is None:
            raise ValueError("scoped provider request requires configuration scope signatures")

        async def open_scoped_session(
            _settings: AudioSegmentSettingsSnapshot,
            provider_epoch_id: str,
            *,
            isolated: bool = False,
            command: bool = False,
        ) -> STTScopedTurnSession:
            open_session = backend.open_isolated_session if isolated else backend.open_session
            session = await open_session(
                projection=STTSessionProjection("scoped", provider_epoch_id, command=command)
            )
            if isinstance(session, STTScopedTurnSession) and isinstance(
                getattr(session, "inner", session),
                STTScopedTurnSession,
            ):
                return session
            try:
                await session.close()
            finally:
                raise PermanentSTTScopedSessionError(
                    f"{provider_name.value} does not implement scoped recognition"
                )

        async def open_probe_session(
            _settings: AudioSegmentSettingsSnapshot,
            provider_epoch_id: str,
        ) -> tuple[STTScopedTurnSession, str]:
            if config.provider in LOCAL_CPU_PROVIDERS:
                return (
                    await open_scoped_session(_settings, provider_epoch_id, isolated=True),
                    config.provider,
                )
            open_session = getattr(backend, "open_probe_session", backend.open_session)
            opened = await open_session(
                projection=STTSessionProjection("scoped", provider_epoch_id)
            )
            session, exercised_provider = (
                opened if isinstance(opened, tuple) else (opened, config.provider)
            )
            if isinstance(session, STTScopedTurnSession) and isinstance(
                getattr(session, "inner", session), STTScopedTurnSession
            ):
                return session, exercised_provider
            try:
                await session.close()
            finally:
                raise PermanentSTTScopedSessionError(
                    "recognition probe requires scoped recognition"
                )

        async def close_backend() -> None:
            close = getattr(backend, "close", None)
            if callable(close):
                result = close()
                if inspect.isawaitable(result):
                    await result

        channel = str(config.channel)
        runtime_logging = self.runtime_logging
        provider_id = str(config.provider)

        def _normalization_diagnostic_sink(
            diagnostic: STTNormalizationDiagnostic,
        ) -> None:
            service = runtime_logging
            if service is None:
                return
            reason = diagnostic.reason
            degraded = reason in _ACTUAL_DEGRADATION_REASONS
            message = (
                "[STT][Normalization] "
                f"channel={channel} provider={provider_id} "
                f"reason={reason} degraded={str(degraded).lower()}"
            )
            with contextlib.suppress(Exception):
                if degraded:
                    service.emit_basic(message, level=logging.WARNING)
                else:
                    service.emit_diagnostic(message)

        return ScopedRecognitionEngine(
            channel=config.channel,
            session_factory=open_scoped_session,
            command_session_factory=partial(
                open_scoped_session, isolated=config.provider in LOCAL_CPU_PROVIDERS, command=True
            ),
            probe_session_factory=open_probe_session,
            probe_settings=AudioSegmentSettingsSnapshot(
                provider_id=config.provider,
                provider_signature=request.provider_signature,
                runtime_signature=request.runtime_signature,
                source_mode=config.source_mode,
                source_language=config.source_language,
                expected_languages=(),
                target_sample_rate_hz=config.sample_rate_hz,
                vad_speech_threshold=config.vad_speech_threshold,
                vad_hangover_ms=config.vad_hangover_ms,
                vad_pre_roll_ms=config.vad_pre_roll_ms,
            ),
            watchdog_resolver=lambda _settings: _recognition_watchdogs(
                config,
                preparing_gpu=isinstance(backend, LocalGpuSTTBackend)
                and backend.runtime.preparing_cuda(backend.device_id),
            ),
            monotonic_clock=self.clock.now,
            accepted_settings_scope=(
                config.provider,
                request.provider_signature,
                request.runtime_signature,
            ),
            retention_profile_resolver=lambda settings: _recognition_retention_profile(
                config,
                settings,
            ),
            backend_close=close_backend,
            backend_prepare=backend.prepare if isinstance(backend, LocalGpuSTTBackend) else None,
            validate_configuration=(
                backend.validate_configuration
                if isinstance(backend, DeepgramRealtimeSTTBackend | RollingSTTBackend)
                else None
            ),
            event_drain_timeout_s=config.drain_timeout_s,
            terminal_failure_sink=on_terminal_failure,
            diagnostic_sink=(
                _normalization_diagnostic_sink if runtime_logging is not None else None
            ),
            session_lifetime_enabled=_session_lifetime_enabled(config),
        )


def _recognition_watchdogs(
    config: object, *, preparing_gpu: bool = False
) -> STTRecognitionWatchdogs:
    provider_id = str(getattr(config, "provider"))
    drain_timeout_s = float(getattr(config, "drain_timeout_s"))
    local_provider_ids = _LOCAL_PROVIDER_IDS
    if provider_id in local_provider_ids:
        readiness_timeout_s = 60.0
        if preparing_gpu:
            readiness_timeout_s += GPU_CUDA_PREPARATION_SECONDS + GPU_CUDA_ACTIVATION_SECONDS
        final_timeout_s = 12.0
    elif provider_id == STTProviderName.CUSTOM_OFFLINE.value:
        readiness_timeout_s = 30.0
        final_timeout_s = 12.0
    elif provider_id == STTProviderName.GEMINI_TRANSCRIBE.value:
        readiness_timeout_s = 30.0
        final_timeout_s = 2.0
    elif provider_id == STTProviderName.QWEN_AUDIO.value:
        readiness_timeout_s = 30.0
        final_timeout_s = 5.0
    elif provider_id == STTProviderName.DEEPGRAM.value:
        readiness_timeout_s = 30.0
        final_timeout_s = drain_timeout_s * 2.0 + 5.0
    elif provider_id == STTProviderName.SONIOX.value:
        readiness_timeout_s = 5.0
        final_timeout_s = 5.0 if getattr(config, "channel") == "peer" else 12.0
    else:
        readiness_timeout_s = 30.0
        final_timeout_s = 12.0
    max_session_age_s = _MAX_SESSION_AGE_BY_PROVIDER.get(
        provider_id,
        _DEFAULT_REALTIME_MAX_SESSION_AGE_S if _session_lifetime_enabled(config) else None,
    )
    return STTRecognitionWatchdogs(
        readiness_timeout_s=readiness_timeout_s,
        write_timeout_s=5.0,
        final_timeout_s=final_timeout_s,
        drain_timeout_s=drain_timeout_s,
        max_session_age_s=max_session_age_s,
        stream_turn_limit_s=(
            ListenDeliveryController.CLOUD_HARD_LIMIT_S
            if provider_id == STTProviderName.GEMINI_TRANSCRIBE.value
            and getattr(config, "channel") == "peer"
            else 0.0
        ),
        connect_recovery_cooldown_s=(
            30.0
            if provider_id == STTProviderName.QWEN_AUDIO.value
            and getattr(config, "channel") == "peer"
            else None
        ),
    )


def _recognition_retention_profile(
    config: object,
    settings: AudioSegmentSettingsSnapshot,
) -> STTRetentionProfile:
    sample_rate_hz = int(getattr(config, "sample_rate_hz"))
    channel = str(getattr(config, "channel"))
    provider_id = str(getattr(config, "provider"))
    if channel == "self":
        max_samples = 2_880_000
    else:
        max_context_ms = max(
            settings.vad_pre_roll_ms,
            ListenDeliveryController.HARD_CUT_OVERLAP_MS,
        )
        max_samples = int(
            sample_rate_hz
            * (ListenDeliveryController.HARD_LIMIT_S + max_context_ms / 1000.0)
            * LISTEN_RETAINED_SEGMENT_SLOTS
        )
    provider_options = getattr(config, "provider_options", {})
    custom_mode = (
        str(provider_options.get("mode", ""))
        if isinstance(provider_options, dict | Mapping)
        else ""
    )
    custom_offline = provider_id == STTProviderName.CUSTOM_OFFLINE.value or (
        is_custom_stt_provider(provider_id) and custom_mode == "offline"
    )
    retained_until_terminal = (
        provider_id
        in {
            STTProviderName.LOCAL_CPU_AUTO.value,
            STTProviderName.LOCAL_COHERE_NANO.value,
            STTProviderName.LOCAL_GIGAAM.value,
            STTProviderName.LOCAL_KANARIA_JAPANESE.value,
            STTProviderName.LOCAL_FUN_ASR_NANO.value,
            STTProviderName.LOCAL_QWEN_GPU.value,
            STTProviderName.LOCAL_COHERE_GPU.value,
        }
        or custom_offline
    )
    return STTRetentionProfile(
        max_retained_samples=max_samples,
        max_retained_bytes=max_samples * 4,
        release_after_write=not retained_until_terminal,
        retained_bytes_per_sample=(
            4
            if provider_id
            in {
                STTProviderName.LOCAL_CPU_AUTO.value,
                STTProviderName.LOCAL_COHERE_NANO.value,
                STTProviderName.LOCAL_GIGAAM.value,
                STTProviderName.LOCAL_KANARIA_JAPANESE.value,
                STTProviderName.LOCAL_FUN_ASR_NANO.value,
                STTProviderName.LOCAL_QWEN_GPU.value,
                STTProviderName.LOCAL_COHERE_GPU.value,
            }
            else 2
        ),
    )


@dataclass(slots=True)
class LocalASRProviderRuntimeFactory:
    provider_factory: ProviderRuntimeProviderFactoryPort
    provisioning: LocalASRProvisioningPort
    clock: Clock
    state_changed: ProviderRuntimeStateChanged | None = None
    diagnostic_sink: ProviderRuntimeDiagnosticSink | None = None

    def bind_stt_event_ingress_observer(
        self,
        observer: Callable[..., object] | None,
    ) -> None:
        factory = self.provider_factory
        if isinstance(factory, SharedSTTProviderFactory):
            factory.event_ingress_observer = observer

    def create(
        self,
        callbacks: LocalASRProviderRuntimeCallbacks,
    ) -> LocalASRProviderRuntimePort:
        return LocalASRProviderRuntimeOwner(
            provider_factory=self.provider_factory,
            gpu_runtime_factory=lambda diagnostic_sink: SharedGpuASRRuntime(
                process_factory=DefaultASRWorkerProcessFactory(),
                clock=self.clock,
                diagnostic_sink=diagnostic_sink,
            ),
            provisioning=self.provisioning,
            self_event_handler=callbacks.self_event_handler,
            peer_event_handler=callbacks.peer_event_handler,
            retired_event_handler=callbacks.retired_event_handler,
            self_exception_handler=callbacks.self_exception_handler,
            peer_exception_handler=callbacks.peer_exception_handler,
            state_changed=self.state_changed,
            diagnostic_sink=self.diagnostic_sink,
        )


__all__ = [
    "LocalASRProviderRuntimeFactory",
    "SharedSTTProviderFactory",
]
