from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from puripuly_heart.app.adapters.asr_worker_process import DefaultASRWorkerProcessFactory
from puripuly_heart.app.services.local_asr.local_asr_selection import (
    LOCAL_CPU_PROVIDERS,
    local_asr_uses_kanaria_hotwords,
    resolve_local_asr_selection,
)
from puripuly_heart.config.alibaba_connection import resolve_alibaba_connection
from puripuly_heart.config.capture_target_resolution import (
    resolve_desktop_audio_capture_target,
)
from puripuly_heart.config.provider_values import (
    CUSTOM_STT_REALTIME_LEGACY,
    GEMINI_TRANSCRIBE_STT_MODEL,
    LOCAL_GPU_PROVIDERS,
    STT_INTERNAL_SAMPLE_RATE_HZ,
    QwenRegion,
    STTProviderName,
    custom_stt_selection_for_provider,
    is_custom_stt_provider,
    is_qwen_cloud_stt_provider,
    normalize_cloud_free_tier_providers,
)
from puripuly_heart.config.resolved import (
    ResolvedCredentialRequirement,
    ResolvedSTTConfig,
)
from puripuly_heart.config.runtime_resolution import (
    CREDENTIAL_REF_CUSTOM_STT,
    CREDENTIAL_REF_DEEPGRAM_STT,
    CREDENTIAL_REF_ELEVENLABS_SCRIBE_STT,
    CREDENTIAL_REF_GEMINI_API_KEY,
    CREDENTIAL_REF_SONIOX_STT,
    GEMINI_TRANSCRIBE_STT_MAX_CUSTOM_VOCABULARY_TERMS,
    QWEN_AUDIO_STT_MODEL,
    SONIOX_STT_DEFAULT_ENDPOINT,
    SONIOX_STT_DEFAULT_KEEPALIVE_INTERVAL_S,
    SONIOX_STT_DEFAULT_TRAILING_SILENCE_MS,
    SONIOX_STT_MODEL_RT_V6,
    STT_CUSTOM_PROVIDERS,
    STT_PROVIDER_DEEPGRAM,
    STT_PROVIDER_ELEVENLABS_SCRIBE,
    STT_PROVIDER_GEMINI_TRANSCRIBE,
    STT_PROVIDER_LOCAL_CPU_AUTO,
    STT_PROVIDER_QWEN_AUDIO,
    STT_PROVIDER_ROLLING_FREE,
    STT_PROVIDER_SONIOX,
    STTRuntimeIntent,
    effective_secondary_source_language,
)
from puripuly_heart.config.runtime_resolution import (
    resolve_stt_config as resolve_stt_runtime_config,
)
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.config.translation_values import GEMINI_LIVE_TRANSLATE_VOICE_ROUTE
from puripuly_heart.config.voice_routing import (
    direct_voice_languages,
    self_secondary_source_language_codes,
    uses_direct_voice,
)
from puripuly_heart.core.asr_worker import ASRWorkerProcessFactoryPort
from puripuly_heart.core.language import get_local_qwen_language_hint
from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeBuildRequest
from puripuly_heart.core.local_asr.local_stt_assets import (
    COHERE_GPU_MODEL_ID,
    COHERE_NANO_MODEL_ID,
    GIGAAM_MODEL_ID,
)
from puripuly_heart.core.local_asr.local_stt_catalog import (
    LOCAL_CPU_DIRECT_MODEL_BY_PROVIDER,
    LOCAL_GPU_MODEL_BY_PROVIDER,
    LocalSTTUnsupportedLanguageError,
    canonical_local_stt_language_code,
)
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.peer_capture import (
    PeerCaptureLanguageFacts,
    PeerCaptureSessionConfig,
    PeerCaptureTargetIntent,
)
from puripuly_heart.core.runtime.gpu_asr import SharedGpuASRRuntime
from puripuly_heart.core.runtime.local_asr_lifecycle import LOCAL_ASR_IDLE_RELEASE_SECONDS
from puripuly_heart.core.runtime.local_asr_transition import (
    LocalASRSessionOptions,
    LocalASRTransitionRequest,
)
from puripuly_heart.core.self_capture import SelfCaptureSessionConfig
from puripuly_heart.core.storage.secrets import SecretStore
from puripuly_heart.core.stt.backend import STTBackend
from puripuly_heart.core.stt.custom import (
    custom_stt_secret_generation,
    normalize_custom_stt_extra,
    validate_peer_custom_stt_configuration,
)
from puripuly_heart.core.stt.custom_vocab import (
    CustomVocabularyRuntimeConfig,
    get_effective_custom_terms,
)
from puripuly_heart.core.stt.rolling import (
    RollingCredentialPolicy,
    RollingMemberBinding,
    RollingMemberCredential,
    RollingProviderDefinition,
    RollingSTTBackend,
)
from puripuly_heart.core.translation_policy import FIXED_TRANSLATION_POLICY

from .wiring_llm_factory import _qwen_api_key_for_resolved_credential
from .wiring_secrets_factory import require_secret

logger = logging.getLogger(__name__)


def prepare_local_stt_backend_dependencies(config: ResolvedSTTConfig) -> None:
    from puripuly_heart.providers.stt.local_cpu import local_cpu_backend_type

    if config.provider != STT_PROVIDER_LOCAL_CPU_AUTO:
        local_cpu_backend_type(LOCAL_CPU_DIRECT_MODEL_BY_PROVIDER[config.provider])


def _log_gemini_vocabulary_truncation(input_count: int, kept_count: int) -> None:
    if input_count > kept_count:
        logger.debug(
            "Gemini custom vocabulary truncated input=%s kept=%s",
            input_count,
            kept_count,
        )


def build_custom_vocabulary_runtime_config(
    settings: AppSettingsVNext,
) -> CustomVocabularyRuntimeConfig:
    return CustomVocabularyRuntimeConfig(
        enabled=settings.intent.stt.custom_vocabulary_enabled,
        terms=settings.intent.stt.custom_terms,
    )


@dataclass(frozen=True, slots=True)
class ResolvedPeerSTTConfig:
    provider: STTProviderName
    source_language: str
    sample_rate_hz: int
    keyterms: tuple[str, ...]
    deepgram_model: str | None = None
    gemini_transcribe_model: str | None = None
    elevenlabs_scribe_model: str | None = None
    qwen_region: QwenRegion | None = None
    soniox_model: str | None = None
    soniox_endpoint: str | None = None
    soniox_keepalive_interval_s: float | None = None
    soniox_trailing_silence_ms: int | None = None
    soniox_enable_language_identification: bool = False
    soniox_language_hints: tuple[str, ...] | None = None
    soniox_language_hints_strict: bool = False

    @property
    def model(self) -> str | None:
        if self.provider == STTProviderName.DEEPGRAM:
            return self.deepgram_model
        if self.provider == STTProviderName.GEMINI_TRANSCRIBE:
            return self.gemini_transcribe_model
        if self.provider == STTProviderName.ELEVENLABS_SCRIBE:
            return self.elevenlabs_scribe_model
        if self.provider == STTProviderName.QWEN_AUDIO:
            return QWEN_AUDIO_STT_MODEL
        if self.provider == STTProviderName.SONIOX:
            return self.soniox_model
        return None

    @property
    def endpoint(self) -> str | None:
        if self.provider == STTProviderName.SONIOX:
            return self.soniox_endpoint
        return None

    @property
    def region(self) -> QwenRegion | None:
        if self.provider == STTProviderName.QWEN_AUDIO:
            return self.qwen_region
        return None

    @property
    def provider_options(self) -> Mapping[str, object]:
        if self.provider == STTProviderName.SONIOX:
            return {
                "keepalive_interval_s": self.soniox_keepalive_interval_s,
                "trailing_silence_ms": self.soniox_trailing_silence_ms,
                "enable_language_identification": self.soniox_enable_language_identification,
                "language_hints": self.soniox_language_hints,
                "language_hints_strict": self.soniox_language_hints_strict,
            }
        return {}


def _stt_provider_name_or_raise(
    provider: STTProviderName | str,
    *,
    peer: bool,
) -> STTProviderName:
    if isinstance(provider, STTProviderName):
        return provider
    try:
        return STTProviderName(str(provider))
    except ValueError as exc:
        label = "peer STT" if peer else "STT"
        raise ValueError(f"Unsupported {label} provider: {provider}") from exc


def _stt_provider_value_or_raise(
    provider: STTProviderName | str,
    *,
    peer: bool,
) -> str:
    return _stt_provider_name_or_raise(provider, peer=peer).value


def effective_self_stt_source_mode(settings: AppSettingsVNext) -> str:
    intent = settings.intent
    return (
        "auto"
        if effective_secondary_source_language(
            intent.languages.source_language,
            intent.languages.secondary_source_language,
            self_secondary_source_language_codes(settings),
        )
        else "manual"
    )


def _self_stt_languages(settings: AppSettingsVNext, source_mode: str) -> tuple[str, ...]:
    languages = settings.intent.languages
    return (
        languages.self_source_languages if source_mode == "auto" else (languages.source_language,)
    )


def _self_stt_custom_terms(
    settings: AppSettingsVNext, source_languages: tuple[str, ...]
) -> tuple[str, ...]:
    config = build_custom_vocabulary_runtime_config(settings)
    if not config.enabled:
        return ()
    if len(source_languages) == 1:
        return tuple(get_effective_custom_terms(config, source_languages[0]))
    return tuple(
        dict.fromkeys(
            term
            for language in source_languages
            for term in get_effective_custom_terms(config, language)
        )
    )


def _automatic_gemini_language_hints(languages: Sequence[str]) -> tuple[str, ...] | None:
    from puripuly_heart.core.language import (
        GEMINI_TRANSCRIBE_MAX_LANGUAGE_HINTS,
        gemini_transcribe_language_hints,
    )

    return (
        gemini_transcribe_language_hints(languages, limit=GEMINI_TRANSCRIBE_MAX_LANGUAGE_HINTS)
        or None
    )


def _mapped_soniox_language_hints(languages: Sequence[str]) -> tuple[str, ...] | None:
    from puripuly_heart.core.language import get_soniox_language_hints

    hints = tuple(
        dict.fromkeys(
            hint for language in languages for hint in get_soniox_language_hints(language)
        )
    )
    return hints or None


def self_stt_runtime_intent_from_vnext(settings: AppSettingsVNext) -> STTRuntimeIntent:
    intent = settings.intent
    source_language = intent.languages.source_language
    provider = _stt_provider_value_or_raise(intent.stt.provider, peer=False)
    source_mode = effective_self_stt_source_mode(settings)
    source_languages = _self_stt_languages(settings, source_mode)
    automatic = source_mode == "auto"
    automatic_soniox = provider == STT_PROVIDER_SONIOX and automatic
    automatic_gemini = (
        provider in {STT_PROVIDER_GEMINI_TRANSCRIBE, STT_PROVIDER_ROLLING_FREE} and automatic
    )
    soniox_language_hints = None
    gemini_transcribe_language_hints: tuple[str, ...] | None = None
    elevenlabs_scribe_language: str | None = None
    qwen_hints = None
    if provider == STT_PROVIDER_SONIOX:
        from puripuly_heart.core.language import get_soniox_language_hints

        soniox_language_hints = (
            _mapped_soniox_language_hints(source_languages)
            if automatic_soniox
            else tuple(get_soniox_language_hints(source_language))
        )
    if automatic_gemini:
        gemini_transcribe_language_hints = _automatic_gemini_language_hints(source_languages)
    elif provider == STT_PROVIDER_GEMINI_TRANSCRIBE:
        from puripuly_heart.providers.stt.gemini_transcribe import (
            gemini_transcribe_language_codes,
        )

        gemini_transcribe_language_hints = tuple(gemini_transcribe_language_codes(source_language))
    if provider == STT_PROVIDER_ELEVENLABS_SCRIBE:
        from puripuly_heart.providers.stt.elevenlabs_scribe import scribe_language_code

        elevenlabs_scribe_language = scribe_language_code(source_language)
    if provider == STT_PROVIDER_QWEN_AUDIO and automatic:
        from puripuly_heart.core.language import qwen_audio_asr_language_hints

        qwen_hints = qwen_audio_asr_language_hints(source_languages)
    custom_mode, custom_compatibility = custom_stt_selection_for_provider(
        provider,
        stored_mode=intent.stt.custom.mode,
        stored_compatibility=intent.stt.custom.compatibility,
    )
    terms = _self_stt_custom_terms(settings, source_languages)
    return STTRuntimeIntent(
        channel="self",
        provider=provider,
        source_language=source_language,
        source_mode=source_mode,
        input_host_api=intent.audio.input_host_api,
        input_device=intent.audio.input_device,
        output_device=None,
        sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
        channels=1,
        ring_buffer_ms=intent.audio.ring_buffer_ms,
        drain_timeout_s=intent.stt.drain_timeout_s,
        vad_speech_threshold=intent.stt.vad_speech_threshold,
        vad_hangover_ms=intent.stt.low_latency_vad_hangover_ms,
        vad_pre_roll_ms=500,
        low_latency_enabled=FIXED_TRANSLATION_POLICY.fast_translation_enabled,
        low_latency_merge_gap_ms=intent.stt.low_latency_merge_gap_ms,
        low_latency_spec_retry_max=intent.stt.low_latency_spec_retry_max,
        custom_vocabulary_enabled=(
            intent.stt.custom_vocabulary_enabled and not is_custom_stt_provider(provider)
        ),
        custom_terms={source_language: terms} if terms else {},
        deepgram_model=intent.stt.deepgram.model,
        gemini_transcribe_model=intent.stt.gemini_transcribe.model,
        gemini_transcribe_language_codes=gemini_transcribe_language_hints,
        gemini_transcribe_auto_language=automatic_gemini,
        elevenlabs_scribe_language_code=elevenlabs_scribe_language,
        qwen_region=intent.translation.qwen.region,
        qwen_connection=(
            resolve_alibaba_connection(
                intent.translation.qwen.region,
                getattr(intent.translation.qwen, intent.translation.qwen.region),
            )
            if is_qwen_cloud_stt_provider(provider)
            else None
        ),
        soniox_model=intent.stt.soniox.model,
        soniox_endpoint=intent.stt.soniox.endpoint,
        soniox_keepalive_interval_s=intent.stt.soniox.keepalive_interval_s,
        soniox_trailing_silence_ms=intent.stt.soniox.trailing_silence_ms,
        soniox_enable_speaker_diarization=intent.stt.soniox.enable_speaker_diarization,
        soniox_enable_language_identification=automatic_soniox,
        soniox_language_hints=soniox_language_hints,
        soniox_language_hints_strict=provider == STT_PROVIDER_SONIOX,
        qwen_audio_language_hints=qwen_hints,
        custom_stt_mode=custom_mode,
        custom_stt_compatibility=custom_compatibility,
        custom_stt_realtime_profile=intent.stt.custom.realtime_profile,
        custom_stt_endpoint=intent.stt.custom.endpoint,
        custom_stt_model=intent.stt.custom.model,
        custom_stt_extra=dict(intent.stt.custom.extra),
        rolling_members=tuple(
            provider.value
            for provider in normalize_cloud_free_tier_providers(
                intent.stt.cloud_free_tier_providers
            )
        ),
    )


def peer_stt_runtime_intent_from_vnext(settings: AppSettingsVNext) -> STTRuntimeIntent:
    intent = settings.intent
    provider = _stt_provider_value_or_raise(intent.peer_stt.provider, peer=True)
    automatic = intent.languages.peer_source_mode == "auto"
    automatic_soniox = provider == STT_PROVIDER_SONIOX and automatic
    automatic_gemini = (
        provider in {STT_PROVIDER_GEMINI_TRANSCRIBE, STT_PROVIDER_ROLLING_FREE} and automatic
    )
    automatic_scribe = provider == STT_PROVIDER_ELEVENLABS_SCRIBE and automatic
    automatic_qwen_audio = provider == STT_PROVIDER_QWEN_AUDIO and automatic
    source_language = intent.languages.peer_source_language or intent.languages.source_language
    language_hints = None
    language_hints_strict = False
    gemini_transcribe_language_hints: tuple[str, ...] | None = None
    elevenlabs_scribe_language: str | None = None
    qwen_audio_language_hints = None
    if automatic_gemini:
        gemini_transcribe_language_hints = _automatic_gemini_language_hints(
            intent.languages.peer_expected_languages
        )
    elif provider in {STT_PROVIDER_GEMINI_TRANSCRIBE, STT_PROVIDER_ROLLING_FREE}:
        from puripuly_heart.providers.stt.gemini_transcribe import (
            gemini_transcribe_language_codes,
        )

        gemini_transcribe_language_hints = tuple(gemini_transcribe_language_codes(source_language))
    if provider == STT_PROVIDER_ELEVENLABS_SCRIBE and not automatic_scribe:
        from puripuly_heart.providers.stt.elevenlabs_scribe import scribe_language_code

        elevenlabs_scribe_language = scribe_language_code(source_language)
    if provider == STT_PROVIDER_SONIOX:
        from puripuly_heart.core.language import get_soniox_language_hints

        if automatic_soniox:
            language_hints = _mapped_soniox_language_hints(intent.languages.peer_expected_languages)
        else:
            language_hints = tuple(get_soniox_language_hints(source_language))
    if automatic_qwen_audio:
        from puripuly_heart.core.language import qwen_audio_asr_language_hints

        qwen_audio_language_hints = qwen_audio_asr_language_hints(
            intent.languages.peer_expected_languages
        )
    custom_mode, custom_compatibility = custom_stt_selection_for_provider(
        provider,
        stored_mode=intent.stt.custom.mode,
        stored_compatibility=intent.stt.custom.compatibility,
    )
    return STTRuntimeIntent(
        channel="peer",
        provider=provider,
        source_language=source_language,
        source_mode="auto" if automatic else "manual",
        input_host_api=None,
        input_device=None,
        output_device=intent.desktop_audio.output_device,
        sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
        channels=1,
        ring_buffer_ms=intent.audio.ring_buffer_ms,
        drain_timeout_s=intent.stt.drain_timeout_s,
        vad_speech_threshold=intent.desktop_audio.vad_speech_threshold,
        vad_hangover_ms=intent.desktop_audio.vad_hangover_ms,
        vad_pre_roll_ms=intent.desktop_audio.vad_pre_roll_ms,
        low_latency_enabled=FIXED_TRANSLATION_POLICY.fast_translation_enabled,
        low_latency_merge_gap_ms=intent.stt.low_latency_merge_gap_ms,
        low_latency_spec_retry_max=intent.stt.low_latency_spec_retry_max,
        custom_vocabulary_enabled=False,
        custom_terms={},
        deepgram_model=intent.stt.deepgram.model,
        gemini_transcribe_model=intent.stt.gemini_transcribe.model,
        gemini_transcribe_language_codes=gemini_transcribe_language_hints,
        gemini_transcribe_auto_language=automatic_gemini,
        elevenlabs_scribe_language_code=elevenlabs_scribe_language,
        elevenlabs_scribe_auto_language=automatic_scribe,
        elevenlabs_scribe_enable_speaker_diarization=(
            intent.stt.elevenlabs_scribe.enable_speaker_diarization
        ),
        qwen_region=intent.translation.qwen.region,
        qwen_connection=(
            resolve_alibaba_connection(
                intent.translation.qwen.region,
                getattr(intent.translation.qwen, intent.translation.qwen.region),
            )
            if is_qwen_cloud_stt_provider(provider)
            else None
        ),
        soniox_model=intent.stt.soniox.model,
        soniox_endpoint=intent.stt.soniox.endpoint,
        soniox_keepalive_interval_s=intent.stt.soniox.keepalive_interval_s,
        soniox_trailing_silence_ms=intent.stt.soniox.trailing_silence_ms,
        soniox_enable_speaker_diarization=intent.stt.soniox.enable_speaker_diarization,
        soniox_enable_language_identification=automatic_soniox,
        soniox_language_hints=language_hints,
        soniox_language_hints_strict=language_hints_strict,
        qwen_audio_language_hints=qwen_audio_language_hints,
        custom_stt_mode=custom_mode,
        custom_stt_compatibility=custom_compatibility,
        custom_stt_realtime_profile=intent.stt.custom.realtime_profile,
        custom_stt_endpoint=intent.stt.custom.endpoint,
        custom_stt_model=intent.stt.custom.model,
        custom_stt_extra=dict(intent.stt.custom.extra),
        rolling_members=tuple(
            provider.value
            for provider in normalize_cloud_free_tier_providers(
                intent.stt.cloud_free_tier_providers
            )
        ),
    )


def resolve_self_stt_runtime_config(settings: AppSettingsVNext) -> ResolvedSTTConfig:
    return resolve_self_stt_runtime_config_from_vnext(settings)


def _self_stt_custom_vocabulary_signature_for_provider(
    settings: AppSettingsVNext, source_languages: tuple[str, ...]
) -> tuple[bool, tuple[str, ...]]:
    provider = settings.intent.stt.provider
    enabled = settings.intent.stt.custom_vocabulary_enabled
    if local_asr_uses_kanaria_hotwords(provider, source_languages[0]):
        terms = _self_stt_custom_terms(settings, source_languages)
        return bool(terms), terms
    if provider in {
        STTProviderName.DEEPGRAM.value,
        STTProviderName.SONIOX.value,
        STTProviderName.GEMINI_TRANSCRIBE.value,
        STTProviderName.QWEN_AUDIO.value,
        STT_PROVIDER_ROLLING_FREE,
    }:
        return enabled, _self_stt_custom_terms(settings, source_languages)
    if provider == STTProviderName.ELEVENLABS_SCRIBE.value:
        from puripuly_heart.providers.stt.elevenlabs_scribe import scribe_keyterms

        return enabled, tuple(scribe_keyterms(_self_stt_custom_terms(settings, source_languages)))
    return False, ()


def build_self_stt_runtime_signature(settings: AppSettingsVNext) -> tuple[object, ...]:
    return build_self_stt_runtime_signature_from_vnext(settings)


def build_self_stt_provider_signature(settings: AppSettingsVNext) -> tuple[object, ...]:
    return build_self_stt_provider_signature_from_vnext(settings)


def build_self_capture_vad_signature(settings: AppSettingsVNext) -> tuple[object, ...]:
    return build_self_capture_vad_signature_from_vnext(settings)


def build_local_asr_session_options(
    *,
    source_language: str,
    source_mode: str = "manual",
    model_id: str | None = None,
) -> LocalASRSessionOptions:
    if model_id in {COHERE_NANO_MODEL_ID, COHERE_GPU_MODEL_ID}:
        hint = canonical_local_stt_language_code(source_language)
    elif source_mode == "auto" or model_id == GIGAAM_MODEL_ID:
        hint = None
    else:
        hint = get_local_qwen_language_hint(source_language)
    return LocalASRSessionOptions(
        source_language=source_language,
        source_mode=source_mode,
        language_hint=hint,
    )


def build_self_local_asr_transition_request(
    settings: AppSettingsVNext,
    *,
    trigger: str,
) -> LocalASRTransitionRequest | None:
    return build_self_local_asr_transition_request_from_vnext(settings, trigger=trigger)


def build_self_stt_provider_request(
    settings: AppSettingsVNext,
    *,
    warmup: bool = False,
) -> ProviderRuntimeBuildRequest:
    return build_self_stt_provider_request_from_vnext(settings, warmup=warmup)


def build_self_capture_session_config(settings: AppSettingsVNext) -> SelfCaptureSessionConfig:
    return build_self_capture_session_config_from_vnext(settings)


def resolve_self_stt_runtime_config_from_vnext(settings: AppSettingsVNext) -> ResolvedSTTConfig:
    return resolve_stt_runtime_config(self_stt_runtime_intent_from_vnext(settings))


def build_self_local_asr_transition_request_from_vnext(
    settings: AppSettingsVNext,
    *,
    trigger: str,
) -> LocalASRTransitionRequest | None:
    if uses_direct_voice(settings, "self"):
        return None
    provider = settings.intent.stt.provider
    source_language = settings.intent.languages.source_language
    if provider in LOCAL_GPU_PROVIDERS:
        model_id = LOCAL_GPU_MODEL_BY_PROVIDER[provider]
        actual_provider = provider
    elif provider in LOCAL_CPU_PROVIDERS:
        decision = resolve_local_asr_selection(provider, source_language)
        if not decision.supported:
            return None
        model_id = decision.model_id
        actual_provider = decision.effective_provider
    else:
        return None
    return LocalASRTransitionRequest(
        channel="self",
        requested_provider=provider,
        actual_provider=actual_provider,
        model_id=model_id,
        session_options=build_local_asr_session_options(
            source_language=source_language,
            model_id=model_id,
        ),
        trigger=trigger,
    )


def build_self_stt_provider_request_from_vnext(
    settings: AppSettingsVNext,
    *,
    warmup: bool = False,
) -> ProviderRuntimeBuildRequest:
    return build_self_stt_provider_request_from_config(
        build_self_capture_session_config_from_vnext(settings), warmup=warmup
    )


def build_self_stt_provider_request_from_config(
    config: SelfCaptureSessionConfig,
    *,
    warmup: bool = False,
) -> ProviderRuntimeBuildRequest:
    backend = config.provider_context
    if not isinstance(backend, ResolvedSTTConfig):
        raise TypeError("Self capture config requires a resolved STT provider context")
    return ProviderRuntimeBuildRequest(
        config=backend,
        gpu_device_id=config.gpu_device_id,
        warmup=warmup,
        model_id=config.model_id or backend.model,
        session_options=(
            config.session_options
            if config.session_options is not None
            else build_local_asr_session_options(
                source_language=backend.source_language,
                source_mode=backend.source_mode,
                model_id=config.model_id or backend.model,
            )
        ),
        provider_signature=config.provider_signature,
        runtime_signature=config.runtime_signature,
        recognition_projection="scoped",
    )


def self_vad_hangover_ms_from_vnext(settings: AppSettingsVNext) -> int:
    return (
        settings.intent.stt.low_latency_vad_hangover_ms
        if FIXED_TRANSLATION_POLICY.fast_translation_enabled
        else 1100
    )


def build_self_capture_session_config_from_vnext(
    settings: AppSettingsVNext,
) -> SelfCaptureSessionConfig:
    if uses_direct_voice(settings, "self"):
        audio = settings.intent.audio
        stt = settings.intent.stt
        language = settings.intent.languages.source_language
        return SelfCaptureSessionConfig(
            provider_id=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            provider_signature=build_self_stt_provider_signature_from_vnext(settings),
            runtime_signature=build_self_stt_runtime_signature_from_vnext(settings),
            capture_signature=build_self_capture_vad_signature_from_vnext(settings),
            target_sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            input_host_api=audio.input_host_api,
            input_device=audio.input_device,
            ring_buffer_ms=audio.ring_buffer_ms,
            vad_speech_threshold=stt.vad_speech_threshold,
            vad_hangover_ms=self_vad_hangover_ms_from_vnext(settings),
            source_language=language,
            expected_languages=(language,),
            warmup=False,
        )
    resolved = resolve_self_stt_runtime_config_from_vnext(settings)
    runtime_provider = resolved.provider
    audio = settings.intent.audio
    stt = settings.intent.stt
    transition = build_self_local_asr_transition_request_from_vnext(settings, trigger="runtime")
    return SelfCaptureSessionConfig(
        provider_id=runtime_provider,
        provider_signature=build_self_stt_provider_signature_from_vnext(settings),
        runtime_signature=build_self_stt_runtime_signature_from_vnext(settings),
        capture_signature=build_self_capture_vad_signature_from_vnext(settings),
        target_sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
        input_host_api=audio.input_host_api,
        input_device=audio.input_device,
        internal_channels=1,
        ring_buffer_ms=audio.ring_buffer_ms,
        vad_speech_threshold=stt.vad_speech_threshold,
        vad_hangover_ms=self_vad_hangover_ms_from_vnext(settings),
        source_mode=resolved.source_mode,
        source_language=resolved.source_language,
        expected_languages=_self_stt_languages(settings, resolved.source_mode),
        session_options=transition.session_options if transition is not None else None,
        local_cpu=runtime_provider in LOCAL_CPU_PROVIDERS,
        local_gpu=runtime_provider in LOCAL_GPU_PROVIDERS,
        release_backend_after=(
            LOCAL_ASR_IDLE_RELEASE_SECONDS if runtime_provider in LOCAL_CPU_PROVIDERS else None
        ),
        warmup=True,
        provider_context=resolved,
        model_id=transition.model_id if transition is not None else resolved.model,
        gpu_device_id=stt.gpu_device_id,
    )


def _rolling_member_models_signature(intent: AppSettingsVNext) -> tuple[object, ...]:
    stt = intent.stt
    return (
        tuple(stt.cloud_free_tier_providers),
        stt.deepgram.model,
        stt.gemini_transcribe.model,
        stt.elevenlabs_scribe.model,
    )


def _self_custom_realtime_profile(settings: AppSettingsVNext) -> str | None:
    provider = settings.intent.stt.provider
    custom = settings.intent.stt.custom
    mode, _ = custom_stt_selection_for_provider(
        provider, stored_mode=custom.mode, stored_compatibility=custom.compatibility
    )
    return (
        custom.realtime_profile if is_custom_stt_provider(provider) and mode == "realtime" else None
    )


def build_self_stt_runtime_signature_from_vnext(settings: AppSettingsVNext) -> tuple[object, ...]:
    intent = settings.intent
    if uses_direct_voice(settings, "self"):
        return (
            build_self_stt_provider_signature_from_vnext(settings),
            build_self_capture_vad_signature_from_vnext(settings),
            intent.audio.ring_buffer_ms,
            intent.stt.vad_speech_threshold,
            self_vad_hangover_ms_from_vnext(settings),
        )
    provider = intent.stt.provider
    source_mode = effective_self_stt_source_mode(settings)
    source_languages = _self_stt_languages(settings, source_mode)
    custom_vocab_enabled, custom_terms = _self_stt_custom_vocabulary_signature_for_provider(
        settings, source_languages
    )
    return (
        intent.languages.source_language,
        source_mode,
        source_languages if source_mode == "auto" else (),
        intent.audio.input_host_api,
        intent.audio.input_device,
        provider,
        intent.stt.vad_speech_threshold,
        FIXED_TRANSLATION_POLICY.fast_translation_enabled,
        intent.stt.low_latency_merge_gap_ms,
        intent.stt.low_latency_spec_retry_max,
        intent.stt.low_latency_vad_hangover_ms,
        intent.stt.drain_timeout_s,
        intent.audio.ring_buffer_ms,
        STT_INTERNAL_SAMPLE_RATE_HZ,
        1,
        intent.stt.gpu_device_id if provider in LOCAL_GPU_PROVIDERS else None,
        intent.stt.deepgram.model if provider == STTProviderName.DEEPGRAM.value else None,
        (
            intent.stt.gemini_transcribe.model
            if provider == STTProviderName.GEMINI_TRANSCRIBE.value
            else None
        ),
        (
            intent.stt.elevenlabs_scribe.model
            if provider == STTProviderName.ELEVENLABS_SCRIBE.value
            else None
        ),
        _rolling_member_models_signature(intent) if provider == STT_PROVIDER_ROLLING_FREE else None,
        intent.translation.qwen.region if is_qwen_cloud_stt_provider(provider) else None,
        QWEN_AUDIO_STT_MODEL if is_qwen_cloud_stt_provider(provider) else None,
        (
            resolve_alibaba_connection(
                intent.translation.qwen.region,
                getattr(intent.translation.qwen, intent.translation.qwen.region),
            )
            if is_qwen_cloud_stt_provider(provider)
            else None
        ),
        intent.stt.soniox.model if provider == STTProviderName.SONIOX.value else None,
        intent.stt.soniox.endpoint if provider == STTProviderName.SONIOX.value else None,
        (
            intent.stt.soniox.keepalive_interval_s
            if provider == STTProviderName.SONIOX.value
            else None
        ),
        (
            intent.stt.soniox.trailing_silence_ms
            if provider == STTProviderName.SONIOX.value
            else None
        ),
        (
            intent.stt.soniox.enable_speaker_diarization
            if provider == STTProviderName.SONIOX.value
            else None
        ),
        intent.stt.custom.mode if is_custom_stt_provider(provider) else None,
        intent.stt.custom.compatibility if is_custom_stt_provider(provider) else None,
        _self_custom_realtime_profile(settings),
        intent.stt.custom.endpoint if is_custom_stt_provider(provider) else None,
        intent.stt.custom.model if is_custom_stt_provider(provider) else None,
        (
            _custom_stt_extra_signature(intent.stt.custom.extra)
            if is_custom_stt_provider(provider)
            else None
        ),
        custom_vocab_enabled,
        custom_terms,
    )


def _custom_stt_extra_signature(extra: Mapping[str, object]) -> tuple[object, ...]:
    normalized = normalize_custom_stt_extra(extra)

    def freeze(value: object) -> object:
        if isinstance(value, Mapping):
            return tuple(sorted((str(key), freeze(child)) for key, child in value.items()))
        if isinstance(value, tuple | list):
            return tuple(freeze(child) for child in value)
        return value

    return tuple(sorted((key, freeze(value)) for key, value in normalized.items()))


def build_self_stt_provider_signature_from_vnext(settings: AppSettingsVNext) -> tuple[object, ...]:
    intent = settings.intent
    if uses_direct_voice(settings, "self"):
        return (GEMINI_LIVE_TRANSLATE_VOICE_ROUTE, direct_voice_languages(settings, "self"))
    provider = intent.stt.provider
    source_mode = effective_self_stt_source_mode(settings)
    source_languages = _self_stt_languages(settings, source_mode)
    custom_vocab_enabled, custom_terms = _self_stt_custom_vocabulary_signature_for_provider(
        settings, source_languages
    )
    custom_extra_signature = (
        _custom_stt_extra_signature(intent.stt.custom.extra)
        if is_custom_stt_provider(provider)
        else None
    )
    transition = build_self_local_asr_transition_request_from_vnext(settings, trigger="runtime")
    return (
        provider,
        None if transition is not None else intent.languages.source_language,
        source_mode,
        source_languages if source_mode == "auto" else (),
        None if transition is None else transition.model_id,
        intent.stt.deepgram.model if provider == STTProviderName.DEEPGRAM.value else None,
        (
            intent.stt.gemini_transcribe.model
            if provider == STTProviderName.GEMINI_TRANSCRIBE.value
            else None
        ),
        (
            intent.stt.elevenlabs_scribe.model
            if provider == STTProviderName.ELEVENLABS_SCRIBE.value
            else None
        ),
        _rolling_member_models_signature(intent) if provider == STT_PROVIDER_ROLLING_FREE else None,
        intent.translation.qwen.region if is_qwen_cloud_stt_provider(provider) else None,
        QWEN_AUDIO_STT_MODEL if is_qwen_cloud_stt_provider(provider) else None,
        (
            resolve_alibaba_connection(
                intent.translation.qwen.region,
                getattr(intent.translation.qwen, intent.translation.qwen.region),
            )
            if is_qwen_cloud_stt_provider(provider)
            else None
        ),
        intent.stt.soniox.model if provider == STTProviderName.SONIOX.value else None,
        intent.stt.soniox.endpoint if provider == STTProviderName.SONIOX.value else None,
        (
            intent.stt.soniox.keepalive_interval_s
            if provider == STTProviderName.SONIOX.value
            else None
        ),
        (
            intent.stt.soniox.trailing_silence_ms
            if provider == STTProviderName.SONIOX.value
            else None
        ),
        (
            intent.stt.soniox.enable_speaker_diarization
            if provider == STTProviderName.SONIOX.value
            else None
        ),
        intent.stt.custom.mode if is_custom_stt_provider(provider) else None,
        intent.stt.custom.compatibility if is_custom_stt_provider(provider) else None,
        _self_custom_realtime_profile(settings),
        intent.stt.custom.endpoint if is_custom_stt_provider(provider) else None,
        intent.stt.custom.model if is_custom_stt_provider(provider) else None,
        custom_extra_signature,
        custom_stt_secret_generation() if is_custom_stt_provider(provider) else None,
        intent.stt.gpu_device_id if provider in LOCAL_GPU_PROVIDERS else None,
        custom_vocab_enabled,
        custom_terms,
    )


def build_self_capture_vad_signature_from_vnext(settings: AppSettingsVNext) -> tuple[object, ...]:
    audio = settings.intent.audio
    return (
        audio.input_host_api,
        audio.input_device,
        STT_INTERNAL_SAMPLE_RATE_HZ,
        1,
        None if uses_direct_voice(settings, "self") else settings.intent.stt.gpu_device_id,
    )


def _resolved_stt_keyterms(config: ResolvedSTTConfig) -> tuple[str, ...]:
    if not config.custom_vocabulary_enabled:
        return ()
    exact_terms = config.custom_terms.get(config.source_language)
    if exact_terms is not None:
        return tuple(exact_terms)
    base_language = config.source_language.split("-")[0].lower()
    return tuple(config.custom_terms.get(base_language, ()))


def _resolved_float_option(
    options: Mapping[str, object],
    key: str,
    *,
    default: float,
) -> float:
    value = options.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _resolved_int_option(
    options: Mapping[str, object],
    key: str,
    *,
    default: int,
) -> int:
    value = options.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def _soniox_connection_options(config: ResolvedSTTConfig) -> tuple[str, float, int]:
    return (
        config.endpoint or SONIOX_STT_DEFAULT_ENDPOINT,
        _resolved_float_option(
            config.provider_options,
            "keepalive_interval_s",
            default=SONIOX_STT_DEFAULT_KEEPALIVE_INTERVAL_S,
        ),
        _resolved_int_option(
            config.provider_options,
            "trailing_silence_ms",
            default=SONIOX_STT_DEFAULT_TRAILING_SILENCE_MS,
        ),
    )


def validate_soniox_runtime_config(config: ResolvedSTTConfig) -> None:
    from puripuly_heart.providers.stt.soniox import validate_soniox_connection

    endpoint, keepalive, silence = _soniox_connection_options(config)
    validate_soniox_connection(
        endpoint=endpoint, keepalive_interval_s=keepalive, trailing_silence_ms=silence
    )


def _resolved_bool_option(
    options: Mapping[str, object],
    key: str,
    *,
    default: bool,
) -> bool:
    value = options.get(key)
    return value if isinstance(value, bool) else default


def _resolved_soniox_language_hints(config: ResolvedSTTConfig) -> list[str]:
    value = config.provider_options.get("language_hints")
    if isinstance(value, tuple) and all(isinstance(language, str) for language in value):
        return list(value)
    return []


_DEEPGRAM_SECRET_KEY = "deepgram_api_key"
_DEEPGRAM_SECRET_ENV = "DEEPGRAM_API_KEY"


def _deepgram_api_key_for_resolved_credential(
    credential: ResolvedCredentialRequirement,
    *,
    secrets: SecretStore,
    stt_credentials: STTCredentials | None,
) -> str:
    if credential.reference not in (CREDENTIAL_REF_DEEPGRAM_STT, None):
        raise ValueError("Unsupported Deepgram resolved credential reference")
    stored = (
        secrets.get(_DEEPGRAM_SECRET_KEY)
        if stt_credentials is None
        else stt_credentials.stored_deepgram(secrets)
    )
    if value := stored or os.getenv(_DEEPGRAM_SECRET_ENV):
        return value
    raise ValueError(f"Missing secret `{_DEEPGRAM_SECRET_KEY}` (or env var {_DEEPGRAM_SECRET_ENV})")


def _soniox_api_key_for_resolved_credential(
    credential: ResolvedCredentialRequirement,
    *,
    secrets: SecretStore,
) -> str:
    if credential.reference not in (CREDENTIAL_REF_SONIOX_STT, None):
        raise ValueError("Unsupported Soniox resolved credential reference")
    return require_secret(secrets, key="soniox_api_key", env_var="SONIOX_API_KEY")


def _gemini_api_key_for_resolved_credential(
    credential: ResolvedCredentialRequirement,
    *,
    secrets: SecretStore,
) -> str:
    if credential.reference not in (CREDENTIAL_REF_GEMINI_API_KEY, None):
        raise ValueError("Unsupported Gemini Transcribe resolved credential reference")
    return require_secret(secrets, key="gemini_api_key", env_var="GEMINI_API_KEY")


def _elevenlabs_scribe_api_key_for_resolved_credential(
    credential: ResolvedCredentialRequirement,
    *,
    secrets: SecretStore,
) -> str:
    if credential.reference not in (CREDENTIAL_REF_ELEVENLABS_SCRIBE_STT, None):
        raise ValueError("Unsupported ElevenLabs Scribe resolved credential reference")
    return require_secret(secrets, key="elevenlabs_scribe_api_key", env_var="ELEVENLABS_API_KEY")


def _qwen_audio_endpoint_for_resolved_config(config: ResolvedSTTConfig) -> str:
    if not config.endpoint:
        raise ValueError("Qwen Audio requires a resolved WebSocket endpoint")
    return config.endpoint


_ROLLING_SECRET_ENV = {
    "elevenlabs_scribe_api_key": "ELEVENLABS_API_KEY",
    "gemini_api_key": "GEMINI_API_KEY",
    _DEEPGRAM_SECRET_KEY: _DEEPGRAM_SECRET_ENV,
}


_ROLLING_MEMBER_SECRET_KEYS = {
    STTProviderName.ELEVENLABS_SCRIBE: "elevenlabs_scribe_api_key",
    STTProviderName.GEMINI_TRANSCRIBE: "gemini_api_key",
    STTProviderName.DEEPGRAM: _DEEPGRAM_SECRET_KEY,
}


@dataclass(frozen=True, slots=True)
class _DeepgramSecretView:
    pending_snapshot: str | None = field(default=None, repr=False)


class STTCredentials:
    def __init__(self) -> None:
        self._members: dict[str, RollingMemberCredential] = {}
        self._deepgram_view = _DeepgramSecretView()

    def stored_deepgram(self, secrets: SecretStore) -> str | None:
        while True:
            view = self._deepgram_view
            if view.pending_snapshot is not None:
                return view.pending_snapshot
            stored = secrets.get(_DEEPGRAM_SECRET_KEY)
            if view is self._deepgram_view:
                return stored

    def bind(self, secret_key: str, secrets: SecretStore) -> RollingMemberCredential:
        if secret_key not in self._members:
            self._initialize_rolling_secret(secret_key, secrets.get(secret_key))
        return self._members[secret_key]

    async def bind_async(self, secret_key: str, secrets: SecretStore) -> RollingMemberCredential:
        credential = self._members.get(secret_key)
        if credential is not None:
            return credential
        try:
            stored = await run_owned_thread_call(partial(secrets.get, secret_key))
        except Exception as exc:
            credential = self._members.get(secret_key)
            if credential is not None:
                return credential
            raise ConnectionError("Rolling credential lookup failed") from exc
        self._initialize_rolling_secret(secret_key, stored)
        return self._members[secret_key]

    def begin_secret_change(self, secret_key: str, value: str | None) -> None:
        self._initialize_rolling_secret(secret_key, value)
        if secret_key == _DEEPGRAM_SECRET_KEY:
            self._deepgram_view = _DeepgramSecretView(value or "")

    def _initialize_rolling_secret(self, secret_key: str, value: str | None) -> None:
        if secret_key in _ROLLING_SECRET_ENV and secret_key not in self._members:
            self._members[secret_key] = RollingMemberCredential()
            self._update_rolling_secret(secret_key, value or "")

    def rebind(self, secret_key: str, value: str) -> None:
        self._update_rolling_secret(secret_key, value)
        self.finish_secret_change(secret_key)

    def finish_secret_change(self, secret_key: str) -> None:
        if secret_key == _DEEPGRAM_SECRET_KEY and self._deepgram_view.pending_snapshot is not None:
            self._deepgram_view = _DeepgramSecretView()

    def _update_rolling_secret(self, secret_key: str, value: str) -> None:
        credential = self._members.get(secret_key)
        if credential is not None:
            credential.update(value or os.getenv(_ROLLING_SECRET_ENV[secret_key], ""))


def _rolling_members(config: ResolvedSTTConfig) -> tuple[STTProviderName, ...]:
    members = normalize_cloud_free_tier_providers(config.provider_options.get("members"))
    return tuple(
        m for m in members if m != STTProviderName.DEEPGRAM or config.source_mode != "auto"
    ) or (STTProviderName.ELEVENLABS_SCRIBE,)


async def prepare_rolling_stt_credentials(
    config: ResolvedSTTConfig, secrets: SecretStore, credentials: STTCredentials
) -> None:
    for member in _rolling_members(config):
        await credentials.bind_async(_ROLLING_MEMBER_SECRET_KEYS[member], secrets)


def resolve_stt_credentials(
    config: ResolvedSTTConfig,
    secrets: SecretStore,
    *,
    stt_credentials: STTCredentials | None = None,
) -> dict[str, str]:
    if config.provider == STT_PROVIDER_DEEPGRAM:
        key = _deepgram_api_key_for_resolved_credential(
            config.credential, secrets=secrets, stt_credentials=stt_credentials
        )
    elif config.provider in STT_CUSTOM_PROVIDERS:
        key = (
            (secrets.get("custom_stt_api_key") or "").strip()
            if config.credential.reference == CREDENTIAL_REF_CUSTOM_STT
            else ""
        )
    else:
        resolver = _STT_CREDENTIAL_RESOLVERS.get(config.provider)
        if resolver is None:
            raise ValueError(f"Unsupported STT provider: {config.provider}")
        key = resolver(config.credential, secrets=secrets)
    return {config.provider: key}


_STT_CREDENTIAL_RESOLVERS = {
    STT_PROVIDER_SONIOX: _soniox_api_key_for_resolved_credential,
    STT_PROVIDER_GEMINI_TRANSCRIBE: _gemini_api_key_for_resolved_credential,
    STT_PROVIDER_ELEVENLABS_SCRIBE: _elevenlabs_scribe_api_key_for_resolved_credential,
    STT_PROVIDER_QWEN_AUDIO: _qwen_api_key_for_resolved_credential,
}


def _prepared_rolling_definition(
    *,
    name: STTProviderName,
    credential: RollingMemberCredential | Callable[[], Awaitable[RollingMemberCredential]],
    build: Callable[[str], STTBackend],
) -> RollingProviderDefinition:
    binding = RollingMemberBinding(name=name, build=build, credential=credential)
    return RollingProviderDefinition(
        name=name,
        build_backend=binding.build_backend,
        is_configured=binding.is_configured,
        refresh=binding.refresh,
        prepare_backend=binding.prepare_backend,
        close_backend=binding.close,
    )


def _create_rolling_stt_backend(
    config: ResolvedSTTConfig,
    *,
    secrets: SecretStore,
    credentials: STTCredentials,
    policy: RollingCredentialPolicy | Callable[[], RollingCredentialPolicy] | None,
    lazy: bool,
) -> STTBackend:
    from puripuly_heart.core.language import get_deepgram_language
    from puripuly_heart.providers.stt.elevenlabs_scribe import scribe_language_code
    from puripuly_heart.providers.stt.gemini_transcribe import gemini_transcribe_language_codes

    keyterms = _resolved_stt_keyterms(config)
    auto_language = config.source_mode == "auto"
    gemini_model = str(config.provider_options.get("gemini_model") or GEMINI_TRANSCRIBE_STT_MODEL)
    deepgram_model = str(config.provider_options.get("deepgram_model") or "") or "nova-3"
    rolling_option_codes = config.provider_options.get("language_codes")
    if (
        isinstance(rolling_option_codes, tuple)
        and rolling_option_codes
        and all(isinstance(code, str) for code in rolling_option_codes)
    ):
        gemini_language_codes = rolling_option_codes
    else:
        gemini_language_codes = (
            ()
            if auto_language
            else (tuple(gemini_transcribe_language_codes(config.source_language)))
        )
    scribe_language_code_value = (
        None if auto_language else scribe_language_code(config.source_language)
    )

    def build_gemini(api_key: str) -> STTBackend:
        from puripuly_heart.providers.stt.gemini_transcribe import GeminiTranscribeSTTBackend

        vocabulary = keyterms[:GEMINI_TRANSCRIBE_STT_MAX_CUSTOM_VOCABULARY_TERMS]
        _log_gemini_vocabulary_truncation(len(keyterms), len(vocabulary))
        return GeminiTranscribeSTTBackend(
            api_key=api_key,
            model=gemini_model,
            language_codes=gemini_language_codes,
            custom_vocabulary=vocabulary,
        )

    def build_scribe(api_key: str) -> STTBackend:
        from puripuly_heart.providers.stt.elevenlabs_scribe import (
            ElevenLabsScribeSTTBackend,
            scribe_keyterms,
        )

        return ElevenLabsScribeSTTBackend(
            api_key=api_key,
            language_code=scribe_language_code_value,
            keyterms=scribe_keyterms(keyterms),
        )

    def build_deepgram(api_key: str) -> STTBackend:
        from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend

        return DeepgramRealtimeSTTBackend(
            api_key=api_key,
            model=deepgram_model,
            language=get_deepgram_language(config.source_language),
            keyterms=keyterms,
            stream_label=config.channel,
            drain_timeout_s=config.drain_timeout_s,
        )

    builders = {
        STTProviderName.ELEVENLABS_SCRIBE: build_scribe,
        STTProviderName.GEMINI_TRANSCRIBE: build_gemini,
        STTProviderName.DEEPGRAM: build_deepgram,
    }
    definitions = tuple(
        _prepared_rolling_definition(
            name=name,
            credential=(
                partial(credentials.bind_async, _ROLLING_MEMBER_SECRET_KEYS[name], secrets)
                if lazy
                else credentials.bind(_ROLLING_MEMBER_SECRET_KEYS[name], secrets)
            ),
            build=builders[name],
        )
        for name in _rolling_members(config)
    )
    return RollingSTTBackend(
        definitions, channel=config.channel, policy=policy or RollingCredentialPolicy()
    )


def _resolved_qwen_audio_language_hints(config: ResolvedSTTConfig) -> tuple[str, ...]:
    from puripuly_heart.core.language import qwen_audio_asr_language_hint
    from puripuly_heart.providers.stt.qwen_audio import QWEN_AUDIO_LANGUAGE_HINTS_LIMIT

    if config.source_mode == "auto":
        value = config.provider_options.get("language_hints")
        if isinstance(value, tuple) and all(isinstance(hint, str) for hint in value):
            return value[:QWEN_AUDIO_LANGUAGE_HINTS_LIMIT]
        return ()
    hint = qwen_audio_asr_language_hint(config.source_language)
    return (hint,) if hint is not None else ()


def create_stt_backend_from_resolved_config(
    config: ResolvedSTTConfig,
    *,
    secrets: SecretStore,
    resolved_credentials: Mapping[str, str] | None = None,
    rolling_policy: RollingCredentialPolicy | Callable[[], RollingCredentialPolicy] | None = None,
    rolling_lazy: bool = False,
    gpu_runtime: SharedGpuASRRuntime | None = None,
    gpu_model_path: Path | None = None,
    gpu_device_id: str = "auto",
    basic_log_sink: Callable[[str, int], None] | None = None,
    asr_process_factory: ASRWorkerProcessFactoryPort | None = None,
    cpu_model_root: Path | None = None,
    stt_credentials: STTCredentials | None = None,
) -> STTBackend:
    stream_label = config.channel
    keyterms = _resolved_stt_keyterms(config)

    if config.provider == STT_PROVIDER_LOCAL_CPU_AUTO:
        from puripuly_heart.providers.stt.local_cpu import LocalCPUAutoSTTBackend

        return LocalCPUAutoSTTBackend(
            source_language=config.source_language,
            model_root=cpu_model_root,
            sample_rate_hz=config.sample_rate_hz,
            stream_label=stream_label,
            process_factory=asr_process_factory or DefaultASRWorkerProcessFactory(),
            attempt_log_sink=basic_log_sink,
            hotwords=keyterms,
        )
    if (model_id := LOCAL_CPU_DIRECT_MODEL_BY_PROVIDER.get(config.provider)) is not None:
        from puripuly_heart.providers.stt.local_cpu import create_local_cpu_backend

        return create_local_cpu_backend(
            model_id,
            model_root=cpu_model_root,
            source_language=config.source_language,
            sample_rate_hz=config.sample_rate_hz,
            stream_label=stream_label,
            process_factory=asr_process_factory or DefaultASRWorkerProcessFactory(),
            attempt_log_sink=basic_log_sink,
            hotwords=keyterms,
        )
    if config.provider in LOCAL_GPU_PROVIDERS:
        if gpu_runtime is None:
            raise RuntimeError("Local Vulkan ASR worker is not available")
        if config.channel not in {"self", "peer"}:
            raise ValueError(f"Unsupported GPU ASR channel: {config.channel}")
        from puripuly_heart.core.local_asr.local_gpu_assets import local_gpu_model_path
        from puripuly_heart.providers.stt.local_gpu import LocalGpuSTTBackend

        model_id = LOCAL_GPU_MODEL_BY_PROVIDER[config.provider]
        if not resolve_local_asr_selection(config.provider, config.source_language).supported:
            raise LocalSTTUnsupportedLanguageError(
                f"Cohere does not support source language: {config.source_language}"
            )
        return LocalGpuSTTBackend(
            runtime=gpu_runtime,
            channel=config.channel,
            model_path=gpu_model_path or local_gpu_model_path(model_id=model_id),
            model_id=model_id,
            device_id=gpu_device_id,
            sample_rate_hz=config.sample_rate_hz,
            source_mode=config.source_mode,
            language_hint=build_local_asr_session_options(
                source_language=config.source_language,
                source_mode=config.source_mode,
                model_id=model_id,
            ).language_hint,
        )

    if config.provider == STT_PROVIDER_ROLLING_FREE:
        return _create_rolling_stt_backend(
            config,
            secrets=secrets,
            credentials=stt_credentials or STTCredentials(),
            policy=rolling_policy,
            lazy=rolling_lazy,
        )

    if config.provider == STT_PROVIDER_DEEPGRAM:
        from puripuly_heart.core.language import get_deepgram_language
        from puripuly_heart.providers.stt.deepgram import DeepgramRealtimeSTTBackend

        resolve_key = partial(
            _deepgram_api_key_for_resolved_credential,
            config.credential,
            secrets=secrets,
            stt_credentials=stt_credentials,
        )
        if resolved_credentials is None:
            resolve_key()
        return DeepgramRealtimeSTTBackend(
            api_key=resolve_key,
            model=config.model or "nova-3",
            language=get_deepgram_language(config.source_language),
            sample_rate_hz=config.sample_rate_hz,
            keyterms=keyterms,
            stream_label=stream_label,
            drain_timeout_s=config.drain_timeout_s,
        )

    credentials = (
        resolved_credentials
        if resolved_credentials is not None
        else resolve_stt_credentials(config, secrets, stt_credentials=stt_credentials)
    )
    api_key = credentials[config.provider]

    if config.provider == STT_PROVIDER_GEMINI_TRANSCRIBE:
        from puripuly_heart.providers.stt.gemini_transcribe import GeminiTranscribeSTTBackend

        language_codes_value = config.provider_options.get("language_codes")
        language_codes = (
            tuple(language_codes_value)
            if isinstance(language_codes_value, tuple)
            and all(isinstance(code, str) for code in language_codes_value)
            else ()
        )
        vocabulary = keyterms[:GEMINI_TRANSCRIBE_STT_MAX_CUSTOM_VOCABULARY_TERMS]
        _log_gemini_vocabulary_truncation(len(keyterms), len(vocabulary))
        return GeminiTranscribeSTTBackend(
            api_key=api_key,
            model=config.model or GEMINI_TRANSCRIBE_STT_MODEL,
            language_codes=language_codes,
            custom_vocabulary=vocabulary,
            sample_rate_hz=config.sample_rate_hz,
        )

    if config.provider == STT_PROVIDER_ELEVENLABS_SCRIBE:
        from puripuly_heart.providers.stt.elevenlabs_scribe import (
            ElevenLabsScribeSTTBackend,
            scribe_keyterms,
        )

        language_code_value = config.provider_options.get("language_code")
        language_code = (
            str(language_code_value)
            if isinstance(language_code_value, str) and language_code_value.strip()
            else None
        )
        return ElevenLabsScribeSTTBackend(
            api_key=api_key,
            language_code=language_code,
            keyterms=scribe_keyterms(keyterms),
            sample_rate_hz=config.sample_rate_hz,
            diarize=config.provider_options.get("enable_speaker_diarization") is True,
        )

    if config.provider == STT_PROVIDER_QWEN_AUDIO:
        model = config.model or QWEN_AUDIO_STT_MODEL
        from puripuly_heart.providers.stt.qwen_audio import QwenAudioStreamingSTTBackend

        return QwenAudioStreamingSTTBackend(
            api_key=api_key,
            model=model,
            endpoint=_qwen_audio_endpoint_for_resolved_config(config),
            language_hints=_resolved_qwen_audio_language_hints(config),
            sample_rate_hz=config.sample_rate_hz,
            hotwords=keyterms,
            channel=config.channel,
        )

    if config.provider == STT_PROVIDER_SONIOX:
        from puripuly_heart.providers.stt.soniox import SonioxRealtimeSTTBackend

        endpoint, keepalive, silence = _soniox_connection_options(config)
        return SonioxRealtimeSTTBackend(
            api_key=api_key,
            model=config.model or SONIOX_STT_MODEL_RT_V6,
            endpoint=endpoint,
            language_hints=_resolved_soniox_language_hints(config),
            sample_rate_hz=config.sample_rate_hz,
            keepalive_interval_s=keepalive,
            trailing_silence_ms=silence,
            enable_language_identification=_resolved_bool_option(
                config.provider_options,
                "enable_language_identification",
                default=False,
            ),
            enable_speaker_diarization=_resolved_bool_option(
                config.provider_options,
                "enable_speaker_diarization",
                default=True,
            ),
            language_hints_strict=_resolved_bool_option(
                config.provider_options,
                "language_hints_strict",
                default=False,
            ),
            context_terms=keyterms,
        )

    if config.provider in STT_CUSTOM_PROVIDERS:
        from puripuly_heart.providers.stt.custom import CustomSTTBackend

        mode = str(config.provider_options.get("mode") or "")
        compatibility = str(config.provider_options.get("compatibility") or "")
        extra = config.provider_options.get("extra")
        extra_mapping = extra if isinstance(extra, Mapping) else {}
        return CustomSTTBackend(
            mode=mode,
            compatibility=compatibility,
            endpoint=config.endpoint or "",
            model=config.model or "",
            api_key=api_key,
            source_language=config.source_language,
            sample_rate_hz=config.sample_rate_hz,
            realtime_profile=str(
                config.provider_options.get("realtime_profile") or CUSTOM_STT_REALTIME_LEGACY
            ),
            extra=dict(extra_mapping),
        )

    raise ValueError(f"Unsupported STT provider: {config.provider}")


def resolve_peer_stt_config(settings: AppSettingsVNext) -> ResolvedPeerSTTConfig:
    intent = settings.intent
    peer_source_language = intent.languages.peer_source_language or intent.languages.source_language
    keyterms: tuple[str, ...] = ()
    provider = _stt_provider_name_or_raise(intent.peer_stt.provider, peer=True)

    if provider == STTProviderName.DEEPGRAM:
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=keyterms,
            deepgram_model=intent.stt.deepgram.model,
        )

    if provider == STTProviderName.GEMINI_TRANSCRIBE:
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=keyterms,
            gemini_transcribe_model=intent.stt.gemini_transcribe.model,
        )

    if provider == STTProviderName.ELEVENLABS_SCRIBE:
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=keyterms,
            elevenlabs_scribe_model=intent.stt.elevenlabs_scribe.model,
        )

    if provider == STTProviderName.ROLLING_FREE:
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=keyterms,
            deepgram_model=intent.stt.deepgram.model,
            gemini_transcribe_model=intent.stt.gemini_transcribe.model,
            elevenlabs_scribe_model=intent.stt.elevenlabs_scribe.model,
        )

    if provider == STTProviderName.QWEN_AUDIO:
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=keyterms,
            qwen_region=QwenRegion(intent.translation.qwen.region),
        )

    if provider == STTProviderName.SONIOX:
        automatic_soniox = intent.languages.peer_source_mode == "auto"
        from puripuly_heart.core.language import get_soniox_language_hints

        if automatic_soniox:
            mapped_language_hints = tuple(
                dict.fromkeys(
                    hint
                    for language in intent.languages.peer_expected_languages
                    for hint in get_soniox_language_hints(language)
                )
            )
            language_hints = mapped_language_hints or None
        else:
            language_hints = tuple(get_soniox_language_hints(peer_source_language))
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=keyterms,
            soniox_model=intent.stt.soniox.model,
            soniox_endpoint=intent.stt.soniox.endpoint,
            soniox_keepalive_interval_s=intent.stt.soniox.keepalive_interval_s,
            soniox_trailing_silence_ms=intent.stt.soniox.trailing_silence_ms,
            soniox_enable_language_identification=automatic_soniox,
            soniox_language_hints=language_hints,
        )

    if is_custom_stt_provider(provider):
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=(),
        )

    if provider in {
        STTProviderName.LOCAL_CPU_AUTO,
        STTProviderName.LOCAL_COHERE_NANO,
        STTProviderName.LOCAL_GIGAAM,
        STTProviderName.LOCAL_FUN_ASR_NANO,
        STTProviderName.LOCAL_KANARIA_JAPANESE,
        STTProviderName.LOCAL_QWEN_GPU,
        STTProviderName.LOCAL_COHERE_GPU,
    }:
        return ResolvedPeerSTTConfig(
            provider=provider,
            source_language=peer_source_language,
            sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            keyterms=(),
        )

    raise ValueError(f"Unsupported peer STT provider: {provider}")


def resolve_peer_stt_runtime_config(settings: AppSettingsVNext) -> ResolvedSTTConfig:
    return resolve_peer_stt_runtime_config_from_vnext(settings)


def resolve_peer_stt_runtime_config_from_vnext(settings: AppSettingsVNext) -> ResolvedSTTConfig:
    return resolve_stt_runtime_config(peer_stt_runtime_intent_from_vnext(settings))


def build_peer_stt_provider_signature(settings: AppSettingsVNext) -> tuple[object, ...]:
    return build_peer_stt_provider_signature_from_vnext(settings)


def build_peer_stt_provider_signature_from_vnext(settings: AppSettingsVNext) -> tuple[object, ...]:
    if uses_direct_voice(settings, "peer"):
        return (GEMINI_LIVE_TRANSLATE_VOICE_ROUTE, direct_voice_languages(settings, "peer"))
    resolved = resolve_peer_stt_runtime_config_from_vnext(settings)
    if resolved.provider in STT_CUSTOM_PROVIDERS:
        validate_peer_custom_stt_configuration(
            mode=str(resolved.provider_options.get("mode") or ""),
            extra=resolved.provider_options.get("extra"),
        )
    return (
        resolved.provider,
        resolved.source_language,
        resolved.sample_rate_hz,
        resolved.model,
        resolved.endpoint,
        resolved.region,
        resolved.drain_timeout_s,
        (
            resolve_alibaba_connection(
                settings.intent.translation.qwen.region,
                getattr(settings.intent.translation.qwen, settings.intent.translation.qwen.region),
            )
            if resolved.provider == STT_PROVIDER_QWEN_AUDIO
            else None
        ),
        resolved.provider_options.get("keepalive_interval_s"),
        resolved.provider_options.get("trailing_silence_ms"),
        resolved.provider_options.get("enable_language_identification", False),
        resolved.provider_options.get("enable_speaker_diarization", False),
        resolved.provider_options.get("language_hints"),
        resolved.provider_options.get("language_codes"),
        resolved.provider_options.get("language_code"),
        resolved.provider_options.get("auto_language", False),
        (settings.intent.stt.gpu_device_id if resolved.provider in LOCAL_GPU_PROVIDERS else None),
        resolved.provider_options.get("language_hints_strict", False),
        resolved.provider_options.get("mode"),
        resolved.provider_options.get("compatibility"),
        resolved.provider_options.get("realtime_profile"),
        resolved.source_mode,
        (
            _rolling_member_models_signature(settings.intent)
            if resolved.provider == STT_PROVIDER_ROLLING_FREE
            else None
        ),
        (custom_stt_secret_generation() if resolved.provider in STT_CUSTOM_PROVIDERS else None),
        (
            _custom_stt_extra_signature(settings.intent.stt.custom.extra)
            if resolved.provider in STT_CUSTOM_PROVIDERS
            else None
        ),
    )


def build_peer_capture_session_config(
    settings: AppSettingsVNext,
    *,
    canonical_settings: AppSettingsVNext | None = None,
) -> PeerCaptureSessionConfig:
    return build_peer_capture_session_config_from_vnext(canonical_settings or settings)


def build_peer_capture_target_from_vnext(settings: AppSettingsVNext) -> PeerCaptureTargetIntent:
    capture_target = resolve_desktop_audio_capture_target(
        settings.intent.desktop_audio.capture_target
    )
    return PeerCaptureTargetIntent(
        kind=capture_target.kind,
        device_name=capture_target.device_name,
        process_kind=capture_target.process_kind,
        executable_identity=capture_target.executable_identity,
        discord_channel=capture_target.discord_channel,
        executable_basename=capture_target.executable_basename,
    )


def build_peer_capture_session_config_from_vnext(
    settings: AppSettingsVNext,
) -> PeerCaptureSessionConfig:
    if uses_direct_voice(settings, "peer"):
        audio = settings.intent.desktop_audio
        languages = settings.intent.languages
        provider_signature = build_peer_stt_provider_signature_from_vnext(settings)
        target = build_peer_capture_target_from_vnext(settings)
        return PeerCaptureSessionConfig(
            provider_id=GEMINI_LIVE_TRANSLATE_VOICE_ROUTE,
            provider_signature=provider_signature,
            runtime_signature=(
                provider_signature,
                target,
                audio.output_device,
                audio.vad_speech_threshold,
                audio.vad_hangover_ms,
                audio.vad_pre_roll_ms,
                languages.peer_source_mode,
            ),
            capture_signature=(audio.output_device, target, STT_INTERNAL_SAMPLE_RATE_HZ),
            capture_target=target,
            language=PeerCaptureLanguageFacts(
                source_mode=languages.peer_source_mode,
                source_language=languages.effective_peer_source,
            ),
            target_sample_rate_hz=STT_INTERNAL_SAMPLE_RATE_HZ,
            vad_speech_threshold=audio.vad_speech_threshold,
            vad_hangover_ms=audio.vad_hangover_ms,
            vad_pre_roll_ms=audio.vad_pre_roll_ms,
            output_device=audio.output_device,
            warmup=False,
        )
    backend = resolve_peer_stt_runtime_config_from_vnext(settings)
    provider_signature = build_peer_stt_provider_signature_from_vnext(settings)
    desktop_audio = settings.intent.desktop_audio
    capture_target = resolve_desktop_audio_capture_target(desktop_audio.capture_target)
    target = build_peer_capture_target_from_vnext(settings)
    model_id = None
    if backend.provider in LOCAL_GPU_PROVIDERS:
        model_id = LOCAL_GPU_MODEL_BY_PROVIDER[backend.provider]
    elif backend.provider in LOCAL_CPU_PROVIDERS:
        model_id = resolve_local_asr_selection(
            backend.provider,
            backend.source_language,
        ).model_id
    local_provider = backend.provider in {
        *LOCAL_CPU_PROVIDERS,
        STTProviderName.LOCAL_QWEN_GPU.value,
        STTProviderName.LOCAL_COHERE_GPU.value,
    }
    session_options = (
        build_local_asr_session_options(
            source_language=backend.source_language,
            source_mode=backend.source_mode,
            model_id=model_id,
        )
        if local_provider
        else None
    )
    capture_signature = (
        desktop_audio.output_device,
        capture_target,
        backend.sample_rate_hz,
    )
    return PeerCaptureSessionConfig(
        provider_id=backend.provider,
        output_device=desktop_audio.output_device,
        vad_speech_threshold=desktop_audio.vad_speech_threshold,
        vad_hangover_ms=desktop_audio.vad_hangover_ms,
        vad_pre_roll_ms=desktop_audio.vad_pre_roll_ms,
        provider_signature=provider_signature,
        runtime_signature=(
            backend.source_language,
            desktop_audio.output_device,
            target,
            desktop_audio.vad_speech_threshold,
            desktop_audio.vad_hangover_ms,
            desktop_audio.vad_pre_roll_ms,
            settings.intent.languages.peer_source_mode,
            settings.intent.languages.peer_source_language,
            tuple(settings.intent.languages.peer_expected_languages),
            provider_signature,
        ),
        capture_signature=capture_signature,
        capture_target=target,
        language=PeerCaptureLanguageFacts(
            source_mode=backend.source_mode,
            source_language=backend.source_language,
            expected_languages=tuple(settings.intent.languages.peer_expected_languages),
        ),
        endpoint_language=PeerCaptureLanguageFacts(
            source_mode=settings.intent.languages.peer_source_mode,
            source_language=settings.intent.languages.effective_peer_source,
            expected_languages=tuple(settings.intent.languages.peer_expected_languages),
        ),
        target_sample_rate_hz=backend.sample_rate_hz,
        model_id=model_id,
        session_options=session_options,
        provider_context=backend,
        local_provider=local_provider,
        release_backend_after=(
            LOCAL_ASR_IDLE_RELEASE_SECONDS if backend.provider in LOCAL_CPU_PROVIDERS else None
        ),
        warmup=True,
        gpu_device_id=settings.intent.stt.gpu_device_id,
    )


def build_peer_stt_runtime_signature(
    settings: AppSettingsVNext,
    *,
    canonical_settings: AppSettingsVNext | None = None,
) -> tuple[object, ...]:
    return build_peer_stt_runtime_signature_from_vnext(canonical_settings or settings)


def build_peer_stt_runtime_signature_from_vnext(settings: AppSettingsVNext) -> tuple[object, ...]:
    return build_peer_capture_session_config_from_vnext(settings).runtime_signature


def build_peer_stt_provider_request(
    config: PeerCaptureSessionConfig,
    *,
    gpu_device_id: str,
    warmup: bool = False,
) -> ProviderRuntimeBuildRequest:
    backend = config.provider_context
    if not isinstance(backend, ResolvedSTTConfig):
        raise TypeError("Peer capture config requires a resolved STT provider context")
    if is_custom_stt_provider(backend.provider):
        mode, _compatibility = custom_stt_selection_for_provider(
            backend.provider,
            stored_mode=str(backend.provider_options.get("mode") or ""),
            stored_compatibility=str(backend.provider_options.get("compatibility") or ""),
        )
        validate_peer_custom_stt_configuration(
            mode=mode,
            extra=backend.provider_options.get("extra"),
        )
    return ProviderRuntimeBuildRequest(
        config=backend,
        gpu_device_id=gpu_device_id,
        warmup=warmup,
        model_id=config.model_id or backend.model,
        session_options=config.session_options,
        provider_signature=config.provider_signature,
        runtime_signature=config.runtime_signature,
        recognition_projection="scoped",
    )


def create_peer_stt_backend_from_resolved_config(
    config: ResolvedSTTConfig,
    *,
    secrets: SecretStore,
    gpu_runtime: SharedGpuASRRuntime | None = None,
    gpu_model_path: Path | None = None,
    gpu_device_id: str = "auto",
) -> STTBackend:
    return create_stt_backend_from_resolved_config(
        config,
        secrets=secrets,
        gpu_runtime=gpu_runtime,
        gpu_model_path=gpu_model_path,
        gpu_device_id=gpu_device_id,
    )
