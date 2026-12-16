from __future__ import annotations

import importlib
from dataclasses import fields
from types import ModuleType
from typing import Any

import pytest

DTO_MODULE_NAME = "puripuly_heart.config.resolved"

RAW_SECRET_BEARING_FIELD_NAMES = frozenset(
    {
        "access_token",
        "api_key",
        "authorization",
        "bearer_token",
        "client_secret",
        "credential_value",
        "headers",
        "password",
        "secret",
        "secret_value",
        "token",
        "token_value",
    }
)

FORBIDDEN_FILE_IO_CALL_NAMES = frozenset({"open"})
FORBIDDEN_FILE_IO_ATTR_CALLS = frozenset(
    {"mkdir", "open", "read_bytes", "read_text", "unlink", "write_bytes", "write_text"}
)


def _resolved_module() -> ModuleType:
    return importlib.import_module(DTO_MODULE_NAME)


def _credential(resolved: ModuleType, *, required: bool = True) -> Any:
    if required:
        return resolved.ResolvedCredentialRequirement(
            source=resolved.CREDENTIAL_SOURCE_SECRET_STORE,
            required=True,
            reference="llm/openrouter/byok",
        )
    return resolved.ResolvedCredentialRequirement(
        source=resolved.CREDENTIAL_SOURCE_NONE,
        required=False,
        reference=None,
    )


def _llm_config(resolved: ModuleType, *, provider_options: dict[str, object] | None = None) -> Any:
    return resolved.ResolvedLLMConfig(
        primary=resolved.ResolvedLLMTarget(
            provider="openrouter",
            model="google/gemma-4-26b-a4b-it",
            credential=_credential(resolved),
            routing_mode="latency",
            provider_routing="default",
            provider_options={} if provider_options is None else provider_options,
        ),
        fallback=resolved.ResolvedLLMFallbackPlan(
            target=resolved.ResolvedLLMTarget(
                provider="openrouter",
                model="deepseek/deepseek-v4.1-flash-1214",
                credential=_credential(resolved, required=False),
                provider_routing="deepseek_v4_flash_41_strict",
            )
        ),
        concurrency_limit=5,
    )


def _stt_config(
    resolved: ModuleType,
    *,
    channel: str,
    source_language: str = "ko-KR",
    input_device: str | None,
    output_device: str | None,
    provider_options: dict[str, object] | None = None,
) -> Any:
    return resolved.ResolvedSTTConfig(
        channel=channel,
        source_language=source_language,
        provider="local_cohere_nano" if channel == resolved.RUNTIME_CHANNEL_SELF else "soniox",
        model="stt-model",
        endpoint="wss://example.invalid/stt",
        region="beijing",
        credential=_credential(resolved, required=False),
        input_host_api="Windows WASAPI",
        input_device=input_device,
        output_device=output_device,
        sample_rate_hz=16000,
        channels=1,
        ring_buffer_ms=500,
        drain_timeout_s=2.0,
        vad_speech_threshold=0.5,
        vad_hangover_ms=600,
        vad_pre_roll_ms=500,
        low_latency_enabled=True,
        low_latency_merge_gap_ms=600,
        low_latency_spec_retry_max=10,
        custom_vocabulary_enabled=True,
        custom_terms={"en": ["airi"], "ko": ["아이리"]},
        provider_options={} if provider_options is None else provider_options,
    )


def test_raw_secret_bearing_names_are_excluded_from_dto_fields_and_options() -> None:
    resolved = _resolved_module()
    dto_classes = (
        resolved.ResolvedCredentialRequirement,
        resolved.ResolvedLLMAttemptPlan,
        resolved.ResolvedLLMConfig,
        resolved.ResolvedLLMFallbackPlan,
        resolved.ResolvedLLMRoutePlan,
        resolved.ResolvedLLMRouteState,
        resolved.ResolvedLLMTarget,
        resolved.ResolvedOverlayConfig,
        resolved.ResolvedRuntimePolicy,
        resolved.ResolvedSTTConfig,
    )

    for dto_class in dto_classes:
        assert not (
            RAW_SECRET_BEARING_FIELD_NAMES & {field.name.lower() for field in fields(dto_class)}
        )

    with pytest.raises(ValueError, match="secret-bearing"):
        _llm_config(resolved, provider_options={"api_key": "placeholder"})
    with pytest.raises(ValueError, match="secret-bearing"):
        _stt_config(
            resolved,
            channel=resolved.RUNTIME_CHANNEL_SELF,
            input_device="Microphone Array",
            output_device=None,
            provider_options={"secret_value": "placeholder"},
        )


@pytest.mark.parametrize(
    "sensitive_key",
    (
        "access_token",
        "authorization",
        "bearer_token",
        "client_secret",
        "headers",
        "secret",
        "token",
    ),
)
def test_sensitive_resolved_option_names_are_rejected(sensitive_key: str) -> None:
    resolved = _resolved_module()

    with pytest.raises(ValueError, match="secret-bearing"):
        _llm_config(resolved, provider_options={sensitive_key: "placeholder"})


def test_sensitive_resolved_option_names_are_rejected_in_nested_mappings() -> None:
    resolved = _resolved_module()

    with pytest.raises(ValueError, match="secret-bearing"):
        _stt_config(
            resolved,
            channel=resolved.RUNTIME_CHANNEL_SELF,
            input_device="Microphone Array",
            output_device=None,
            provider_options={"auth": {"client_secret": "placeholder"}},
        )
    with pytest.raises(ValueError, match="secret-bearing"):
        resolved.ResolvedOverlayConfig(
            enabled=True,
            target=resolved.OVERLAY_TARGET_DESKTOP,
            show_translation=True,
            show_peer_original=True,
            calibration={},
            desktop_overlay_options={"http": {"headers": {"Authorization": "Bearer x"}}},
        )
    with pytest.raises(ValueError, match="secret-bearing"):
        resolved.ResolvedRuntimePolicy(
            translation=resolved.RESOLVED_FEATURE_ENABLED,
            peer_translation=resolved.RESOLVED_FEATURE_ENABLED,
            integrated_context=resolved.RESOLVED_FEATURE_ENABLED,
            clipboard_auto_translate=resolved.RESOLVED_FEATURE_DISABLED,
            llm_concurrency_limit=5,
            policy_options={"broker": {"access_token": "placeholder"}},
        )
