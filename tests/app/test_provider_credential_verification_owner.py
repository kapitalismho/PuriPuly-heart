from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from puripuly_heart.app.services.provider.provider_credential_verification import (
    PROVIDER_CREDENTIAL_EMPTY,
    PROVIDER_CREDENTIAL_ERROR,
    PROVIDER_CREDENTIAL_FAILED,
    PROVIDER_CREDENTIAL_UNKNOWN,
    PROVIDER_CREDENTIAL_VERIFIED,
    ProviderCredentialVerificationInteractionOwner,
    ProviderCredentialVerificationOwner,
    ProviderCredentialVerificationRequest,
)
from puripuly_heart.app.wiring.wiring_composition import (
    create_provider_credential_verification_interaction_owner,
)


@dataclass
class RecordingVerifier:
    outcomes: dict[tuple[str, str | None], bool] = field(default_factory=dict)
    calls: list[tuple[str, str, str | None, str | None, bool]] = field(default_factory=list)
    failure: Exception | None = None

    async def verify_api_key(
        self,
        provider: str,
        api_key: str,
        *,
        model: str | None = None,
        base_url: str | None = None,
        low_latency: bool = False,
    ) -> bool:
        self.calls.append((provider, api_key, model, base_url, low_latency))
        if self.failure is not None:
            raise self.failure
        return self.outcomes.get((provider, model), False)

    async def verify_qwen_llm_api_key(
        self,
        api_key: str,
        *,
        base_url: str,
        model: str | None,
        low_latency: bool,
    ) -> bool:
        self.calls.append(("qwen", api_key, model, base_url, low_latency))
        if self.failure is not None:
            raise self.failure
        return self.outcomes.get(("qwen", model), False)


@pytest.mark.asyncio
async def test_owner_does_not_probe_fallback_qwen_models() -> None:
    verifier = RecordingVerifier(outcomes={("qwen", "fallback"): True})
    owner = ProviderCredentialVerificationOwner(verifier=verifier)
    outcome = await owner.verify(
        ProviderCredentialVerificationRequest(
            provider="alibaba_singapore",
            api_key="secret",
            selected_model="selected",
        )
    )
    assert outcome.status == PROVIDER_CREDENTIAL_FAILED
    assert verifier.calls == [
        ("qwen", "secret", "selected", "https://dashscope-intl.aliyuncs.com/api/v1", False)
    ]


@pytest.mark.asyncio
async def test_owner_preserves_qwen_success_and_failure_outcomes() -> None:
    verifier = RecordingVerifier(outcomes={("qwen", "selected"): True})
    owner = ProviderCredentialVerificationOwner(verifier=verifier)

    verified = await owner.verify(
        ProviderCredentialVerificationRequest(
            provider="alibaba_beijing",
            api_key="secret",
            selected_model="selected",
            low_latency=True,
        )
    )
    missing_model = await owner.verify(
        ProviderCredentialVerificationRequest(
            provider="alibaba_beijing",
            api_key="secret",
        )
    )

    assert verified.status == PROVIDER_CREDENTIAL_VERIFIED
    assert missing_model.status == PROVIDER_CREDENTIAL_FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("alibaba_beijing", "alibaba_singapore"))
async def test_qwen_key_timeout_keeps_region_but_reports_qwen_provider(provider: str) -> None:
    owner = ProviderCredentialVerificationOwner(verifier=RecordingVerifier(failure=TimeoutError()))
    outcome = await owner.verify(
        ProviderCredentialVerificationRequest(
            provider=provider, api_key="secret", selected_model="qwen"
        )
    )

    assert outcome.status == PROVIDER_CREDENTIAL_ERROR
    assert outcome.provider == provider
    assert outcome.diagnostics is not None
    assert outcome.diagnostics.code == "provider.timeout"
    assert outcome.diagnostics.fields["provider"] == "qwen"


@pytest.mark.asyncio
async def test_owner_rejects_empty_and_unknown_credentials_without_verifier_calls() -> None:
    verifier = RecordingVerifier()
    owner = ProviderCredentialVerificationOwner(verifier=verifier)

    empty = await owner.verify(
        ProviderCredentialVerificationRequest(
            provider="gemini",
            api_key="",
        )
    )
    unknown = await owner.verify(
        ProviderCredentialVerificationRequest(
            provider="unknown",
            api_key="secret",
        )
    )

    assert empty.status == PROVIDER_CREDENTIAL_EMPTY
    assert unknown.status == PROVIDER_CREDENTIAL_UNKNOWN
    assert verifier.calls == []


@pytest.mark.asyncio
async def test_owner_contains_verifier_failure_and_emits_safe_diagnostics() -> None:
    verifier = RecordingVerifier(failure=RuntimeError("private provider detail"))
    diagnostics: list[tuple[str, dict[str, object], BaseException | None]] = []
    owner = ProviderCredentialVerificationOwner(
        verifier=verifier,
    )

    outcome = await owner.verify(
        ProviderCredentialVerificationRequest(
            provider="gemini",
            api_key="secret",
            selected_model="gemini-model",
        )
    )

    assert outcome.status == PROVIDER_CREDENTIAL_ERROR
    assert outcome.error_text == "provider.failure"
    assert outcome.diagnostics is not None
    assert outcome.diagnostics.category == "unknown"
    assert outcome.diagnostics.fields["exception_class"] == "RuntimeError"
    assert outcome.verification_scope == "key_probe"
    assert outcome.recognition_readiness == "unobserved"
    assert "private provider detail" not in repr(outcome)
    assert diagnostics == []


@pytest.mark.asyncio
async def test_interaction_owner_maps_empty_unknown_failed_and_error_results() -> None:
    error_calls: list[tuple[str, str]] = []
    verifier = RecordingVerifier()
    owner = ProviderCredentialVerificationInteractionOwner(
        verification_owner=ProviderCredentialVerificationOwner(verifier=verifier),
        selected_model_provider=lambda _provider: None,
        error_sink=lambda provider, error: error_calls.append((provider, error)),
    )

    empty = await owner.verify("gemini", "")
    assert empty.status == PROVIDER_CREDENTIAL_EMPTY
    assert empty.error_text == "API Key is empty"
    unknown = await owner.verify("unknown", "secret")
    assert unknown.status == PROVIDER_CREDENTIAL_UNKNOWN
    assert unknown.error_text == "Unknown provider: unknown"
    failed = await owner.verify("deepseek", "secret")
    assert failed.status == PROVIDER_CREDENTIAL_FAILED
    assert failed.error_text == "Verification failed (check logs/console for details)"
    verifier.failure = RuntimeError("provider failure")
    error = await owner.verify("deepseek", "secret")
    assert error.status == PROVIDER_CREDENTIAL_ERROR
    assert error.error_text == "provider.failure"
    assert error.diagnostics is not None
    assert error_calls == [("deepseek", "provider.failure")]


def test_interaction_owner_factory_composes_verifier_and_callbacks() -> None:
    verifier = RecordingVerifier()
    owner = create_provider_credential_verification_interaction_owner(
        verifier=verifier,
        selected_model_provider=lambda provider: f"{provider}-model",
        low_latency=True,
    )

    assert isinstance(owner, ProviderCredentialVerificationInteractionOwner)
    assert owner.verification_owner.verifier is verifier
    assert owner.selected_model_provider("gemini") == "gemini-model"
    assert owner.low_latency is True


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False])
@pytest.mark.parametrize(
    ("provider", "secret_name"),
    (("openrouter", "openrouter_api_key"), ("gemini", "gemini_api_key")),
)
async def test_control_verification_preserves_public_receipt_with_typed_outcome(
    verified: bool,
    provider: str,
    secret_name: str,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from puripuly_heart.app.ports.provider_verifier import ProviderCredentialVerificationOutcome
    from puripuly_heart.app.services.application_control import ApplicationControlOwner

    secret = "synthetic-private-credential"
    application = SimpleNamespace(
        verify_api_key=AsyncMock(
            return_value=ProviderCredentialVerificationOutcome(
                status="verified" if verified else "failed", provider=provider
            )
        ),
        http_extension_registry=lambda: None,
    )
    control = ApplicationControlOwner.__new__(ApplicationControlOwner)
    control.application = application
    control.locale_choices = ()

    result = await control._dispatch(
        "secrets.verify",
        {"name": secret_name, "value": secret},
        operation_id="synthetic",
    )

    assert result == {
        "status": "applied" if verified else "rejected",
        "verification": "verified" if verified else "failed",
        "reason": "Verification successful" if verified else "verification_failed",
    }
    application.verify_api_key.assert_awaited_once_with(provider, secret)
    assert secret not in repr(result)
