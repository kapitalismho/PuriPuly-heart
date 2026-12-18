from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest

from puripuly_heart.app.ports.broker_client import (
    ManagedKeyDeliveryAckResult,
    ManagedOperationStatusResult,
)
from puripuly_heart.app.services.managed.managed_operation import (
    MANAGED_OPERATION_RESUME_TOKEN_SECRET,
    new_managed_operation_id,
    new_managed_operation_resume_token,
)
from puripuly_heart.core import managed_credential, messages
from puripuly_heart.core.managed_identity import (
    ensure_managed_identity_bundle,
    load_existing_managed_identity_bundle,
)
from puripuly_heart.core.openrouter.managed_openrouter_release import (
    ManagedOpenRouterReleaseBehavior,
    ManagedOpenRouterReleaseError,
)
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from tests.core.test_managed_openrouter_release import (
    FakeDiscordOAuthHarness,
    _make_discord_service,
    _make_discord_start_success,
)


class OperationFakeClient:
    base_url = "https://broker.invalid"

    def __init__(
        self,
        *,
        statuses: list[Any] | None = None,
        resumes: list[Any] | None = None,
        ack: Any | None = None,
        issue_error: Exception | None = None,
        issue_result: Any | None = None,
        start_result: Any | None = None,
    ) -> None:
        self.statuses = list(statuses or [])
        self.resumes = list(resumes or [])
        self.ack = ack
        self.issue_error = issue_error
        self.issue_result = issue_result
        self.start_result = start_result
        self.calls: list[tuple[str, Any]] = []

    async def get_managed_operation_status(self, request: Any) -> Any:
        self.calls.append(("operation_status", request))
        outcome = self.statuses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def resume_managed_operation(self, request: Any) -> Any:
        self.calls.append(("operation_resume", request))
        outcome = self.resumes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def issue_discord_managed_key(self, request: dict[str, object]) -> Any:
        self.calls.append(("discord_issue", dict(request)))
        if self.issue_error is not None:
            raise self.issue_error
        if self.issue_result is not None:
            return self.issue_result
        raise AssertionError("unexpected discord issue call")

    async def start_discord_oauth(self, **kwargs: Any) -> Any:
        self.calls.append(("discord_start", dict(kwargs)))
        if self.start_result is not None:
            return self.start_result
        raise AssertionError("unexpected discord start call")

    async def acknowledge_managed_key_delivery(self, request: Any) -> Any:
        self.calls.append(("delivery_ack", request))
        assert self.ack is not None
        return self.ack


def _status(
    operation_status: str,
    client_action: str,
    *,
    credential: str | None = None,
    failed_reason: str | None = None,
) -> ManagedOperationStatusResult:
    delivery_ack = None
    if credential is not None:
        from puripuly_heart.app.ports.broker_client import ManagedKeyDeliveryAckMetadata

        delivery_ack = ManagedKeyDeliveryAckMetadata(
            source="discord",
            delivery_id="delivery-legacy-1",
            managed_credential_ref="managed-ref-legacy-1",
            expires_at="2026-12-01T00:15:00.000Z",
            delivery_ack_token="legacy-ack-token-must-not-leak",
        )
    return ManagedOperationStatusResult(
        succeeded=True,
        operation_status=operation_status,
        client_action=client_action,
        failed_reason=failed_reason,
        managed_secret_key=credential,
        managed_credential_ref="managed-ref-legacy-1" if credential else None,
        expires_at="2026-12-01T00:00:00.000Z" if credential else None,
        delivery_ack=delivery_ack,
    )


def _seed_operation(service: Any, secrets: InMemorySecretStore) -> tuple[str, str]:
    bundle = ensure_managed_identity_bundle(service.managed_state, secrets)
    operation_id = new_managed_operation_id()
    resume_token = new_managed_operation_resume_token()
    service.managed_state.pending_managed_operation_id = operation_id
    service.managed_state.pending_managed_operation_source = "discord"
    service.managed_state.pending_managed_operation_installation_id = bundle.installation_id
    service.managed_state.pending_managed_operation_state = "CREATING"
    service.managed_state.persist()
    secrets.set(MANAGED_OPERATION_RESUME_TOKEN_SECRET, resume_token)
    return operation_id, resume_token


def _broker_rejection_diagnostics(
    *,
    code: str,
    subcode: str | None = None,
    shape: str = "public_error_envelope",
    managed_operation_state: str | None = None,
    operation_binding_matches_request: bool | None = None,
    client_action: str | None = None,
    failure_reason: str | None = None,
    retry_after_ms: int | None = None,
) -> messages.ErrorDiagnostics:
    fields: dict[str, object] = {
        "stage": "protocol_parse",
        "response_shape": shape,
        "dispatch_certainty": "response_received",
        "broker_code": code,
        "broker_class": "retryable",
    }
    if subcode is not None:
        fields["broker_subcode"] = subcode
    if managed_operation_state is not None:
        fields["managed_operation_state"] = managed_operation_state
    if operation_binding_matches_request is not None:
        fields["operation_binding_matches_request"] = operation_binding_matches_request
    if client_action is not None:
        fields["client_action"] = client_action
    if failure_reason is not None:
        fields["failure_reason"] = failure_reason
    return messages.ErrorDiagnostics(
        component="managed_openrouter_broker_client",
        operation="discord_issue",
        code=code,
        category=messages.DIAGNOSTIC_CATEGORY_SERVICE_UNAVAILABLE,
        visibility=messages.DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
        content_policy=messages.CONTENT_POLICY_METADATA_ONLY,
        status_code=503,
        retry_after_ms=retry_after_ms,
        fields=fields,
    )


@pytest.mark.asyncio
async def test_prepare_recovers_expired_operation_without_new_oauth() -> None:
    client: Any = OperationFakeClient(
        statuses=[_status("FAILED", "action_required", failed_reason="authorization_expired")],
    )
    service, settings, secrets, _client, _harness = _make_discord_service(client=client)
    operation_id, _token = _seed_operation(service, secrets)

    result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.STOP
    assert result.message_key == "discord_auth.error.authorization_expired"
    assert settings.managed_identity.pending_managed_operation_id is None
    assert [name for name, _payload in client.calls] == ["operation_status"]
    assert client.calls[0][1].operation_id == operation_id


@pytest.mark.asyncio
async def test_prepare_waits_on_recoverable_operation_and_preserves_metadata() -> None:
    client: Any = OperationFakeClient(
        statuses=[_status("RECONCILING", "wait")],
    )
    service, settings, secrets, _client, _harness = _make_discord_service(client=client)
    operation_id, token = _seed_operation(service, secrets)

    result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.RETRY
    assert result.message_key == "discord_auth.error.recovery_pending"
    assert settings.managed_identity.pending_managed_operation_id == operation_id
    assert secrets.get(MANAGED_OPERATION_RESUME_TOKEN_SECRET) == token


@pytest.mark.asyncio
async def test_prepare_resumes_retry_authorized_operation_to_ready() -> None:
    ack = ManagedKeyDeliveryAckResult(succeeded=True, status="acknowledged")
    client: Any = OperationFakeClient(
        statuses=[_status("RETRY_READY", "retry_authorized")],
        resumes=[_status("DELIVERY_PENDING", "acknowledge_delivery", credential="managed-key")],
        ack=ack,
    )
    service, settings, secrets, _client, _harness = _make_discord_service(client=client)
    operation_id, _token = _seed_operation(service, secrets)

    with patch.object(managed_credential, "datetime", wraps=datetime) as clock:
        clock.now.return_value = datetime(2026, 11, 30, tzinfo=UTC)
        result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.READY
    assert result.local_key_available is True
    assert settings.managed_identity.pending_managed_operation_id is None
    assert [name for name, _payload in client.calls] == [
        "operation_status",
        "operation_resume",
        "delivery_ack",
    ]
    status_requests = [payload for name, payload in client.calls if name == "operation_status"]
    assert len(status_requests) == 1
    assert status_requests[0].operation_id == operation_id
    assert "discord_issue" not in [name for name, _payload in client.calls]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("shape", "code", "subcode", "expected_behavior", "expected_message_key"),
    (
        (
            "public_error_envelope",
            "issuance_suspended",
            "global_cap_reached",
            ManagedOpenRouterReleaseBehavior.RETRY,
            "discord_auth.error.daily_cap",
        ),
        (
            "public_error_envelope",
            "challenge_expired",
            "discord_installation_already_issuing",
            ManagedOpenRouterReleaseBehavior.RETRY,
            "discord_auth.error.retry",
        ),
        (
            "public_error_envelope",
            "trial_unavailable",
            None,
            ManagedOpenRouterReleaseBehavior.RETRY,
            "managed_release.retry",
        ),
        (
            "public_error_envelope",
            "trial_not_eligible",
            "hardware_duplicate",
            ManagedOpenRouterReleaseBehavior.STOP,
            "discord_auth.error.hardware_duplicate",
        ),
        (
            "public_error_envelope",
            "trial_not_eligible",
            "discord_lifetime_used",
            ManagedOpenRouterReleaseBehavior.STOP,
            "discord_auth.error.lifetime_used",
        ),
    ),
)
async def test_prepare_surfaces_discord_issue_precreation_rejection_without_polling(
    shape: str,
    code: str,
    subcode: str | None,
    expected_behavior: ManagedOpenRouterReleaseBehavior,
    expected_message_key: str,
) -> None:
    retry_after_ms = 2_000 if subcode == "global_cap_reached" else None
    error = ManagedOpenRouterReleaseError(
        code=code,
        error_class=(
            "retryable"
            if subcode in {None, "global_cap_reached", "discord_installation_already_issuing"}
            else "terminal"
        ),
        message="broker rejection",
        operation="discord_issue",
        subcode=subcode,
        retry_after_ms=retry_after_ms,
        failure_diagnostics=_broker_rejection_diagnostics(
            code=code,
            subcode=subcode,
            shape=shape,
            retry_after_ms=retry_after_ms,
        ),
    )
    harness = FakeDiscordOAuthHarness()
    client: Any = OperationFakeClient(
        start_result=_make_discord_start_success(redirect_uri=harness.redirect_uri),
        issue_error=error,
    )
    service, settings, secrets, _client, _harness = _make_discord_service(
        client=client, harness=harness
    )

    result = await service.prepare_for_translation()

    assert result.behavior == expected_behavior
    assert result.message_key == expected_message_key
    assert result.retry_after_ms == retry_after_ms
    assert result.diagnostics is not None
    assert result.diagnostics.code == code
    assert result.diagnostics.failure_diagnostics is not None
    assert settings.managed_identity.pending_managed_operation_id is None
    assert secrets.get(MANAGED_OPERATION_RESUME_TOKEN_SECRET) is None
    assert [name for name, _payload in client.calls] == ["discord_start", "discord_issue"]


@pytest.mark.asyncio
async def test_prepare_keeps_pending_operation_for_matching_operation_binding_state() -> None:
    error = ManagedOpenRouterReleaseError(
        code="discord_operation_state",
        error_class="retryable",
        message="broker reported an operation state",
        operation="discord_issue",
        failure_diagnostics=_broker_rejection_diagnostics(
            code="discord_operation_state",
            shape="operation_binding",
            managed_operation_state="CREATING",
            operation_binding_matches_request=True,
            client_action="wait",
        ),
    )
    harness = FakeDiscordOAuthHarness()
    client: Any = OperationFakeClient(
        start_result=_make_discord_start_success(redirect_uri=harness.redirect_uri),
        issue_error=error,
    )
    service, settings, secrets, _client, _harness = _make_discord_service(
        client=client, harness=harness
    )

    result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.RETRY
    assert result.message_key == "discord_auth.error.recovery_pending"
    assert settings.managed_identity.pending_managed_operation_id is not None
    assert secrets.get(MANAGED_OPERATION_RESUME_TOKEN_SECRET) is not None
    assert [name for name, _payload in client.calls] == ["discord_start", "discord_issue"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "matches_request", "client_action", "expected_behavior", "expected_message_key"),
    (
        (
            "ACTIVE",
            False,
            "wait",
            ManagedOpenRouterReleaseBehavior.STOP,
            "discord_auth.error.action_required",
        ),
        (
            "CREATING",
            False,
            "wait",
            ManagedOpenRouterReleaseBehavior.RETRY,
            "discord_auth.error.retry",
        ),
        (
            "FAILED",
            True,
            "action_required",
            ManagedOpenRouterReleaseBehavior.STOP,
            "discord_auth.error.action_required",
        ),
    ),
)
async def test_prepare_handles_blocking_operation_binding_conflict_without_recovery(
    state: str,
    matches_request: bool,
    client_action: str,
    expected_behavior: ManagedOpenRouterReleaseBehavior,
    expected_message_key: str,
) -> None:
    error = ManagedOpenRouterReleaseError(
        code="discord_operation_state",
        error_class="retryable",
        message="broker reported another operation state",
        operation="discord_issue",
        failure_diagnostics=_broker_rejection_diagnostics(
            code="discord_operation_state",
            shape="operation_binding",
            managed_operation_state=state,
            operation_binding_matches_request=matches_request,
            client_action=client_action,
        ),
    )
    harness = FakeDiscordOAuthHarness()
    client: Any = OperationFakeClient(
        start_result=_make_discord_start_success(redirect_uri=harness.redirect_uri),
        issue_error=error,
    )
    service, settings, secrets, _client, _harness = _make_discord_service(
        client=client, harness=harness
    )

    result = await service.prepare_for_translation()

    assert result.behavior == expected_behavior
    assert result.message_key == expected_message_key
    assert result.diagnostics is not None
    assert result.diagnostics.failure_diagnostics is not None
    fields = result.diagnostics.failure_diagnostics.fields
    assert fields["response_shape"] == "operation_binding"
    assert fields["managed_operation_state"] == state
    assert fields["operation_binding_matches_request"] is matches_request
    assert fields["client_action"] == client_action
    assert settings.managed_identity.pending_managed_operation_id is None
    assert secrets.get(MANAGED_OPERATION_RESUME_TOKEN_SECRET) is None
    assert [name for name, _payload in client.calls] == ["discord_start", "discord_issue"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subcode", "broker_code", "expected_behavior", "expected_message_key"),
    (
        (
            "global_cap_reached",
            "issuance_suspended",
            ManagedOpenRouterReleaseBehavior.RETRY,
            "discord_auth.error.daily_cap",
        ),
        (
            "hardware_duplicate",
            "trial_not_eligible",
            ManagedOpenRouterReleaseBehavior.STOP,
            "discord_auth.error.hardware_duplicate",
        ),
        (
            "discord_lifetime_used",
            "trial_not_eligible",
            ManagedOpenRouterReleaseBehavior.STOP,
            "discord_auth.error.lifetime_used",
        ),
    ),
)
async def test_prepare_resume_precreation_rejection_clears_pending_without_loop(
    subcode: str,
    broker_code: str,
    expected_behavior: ManagedOpenRouterReleaseBehavior,
    expected_message_key: str,
) -> None:
    rejection = ManagedOperationStatusResult(
        succeeded=False,
        operation_status="CREATE_UNKNOWN",
        client_action="wait",
        diagnostics=_broker_rejection_diagnostics(code=broker_code, subcode=subcode),
    )
    client: Any = OperationFakeClient(
        statuses=[_status("RETRY_READY", "retry_authorized")],
        resumes=[rejection],
    )
    service, settings, secrets, _client, _harness = _make_discord_service(client=client)
    _seed_operation(service, secrets)

    result = await service.prepare_for_translation()

    assert result.behavior == expected_behavior
    assert result.message_key == expected_message_key
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_resume_failed"
    assert result.diagnostics.failure_diagnostics is not None
    assert result.diagnostics.failure_diagnostics.fields["broker_subcode"] == subcode
    assert settings.managed_identity.pending_managed_operation_id is None
    assert secrets.get(MANAGED_OPERATION_RESUME_TOKEN_SECRET) is None
    assert [name for name, _payload in client.calls] == [
        "operation_status",
        "operation_resume",
    ]


@pytest.mark.asyncio
async def test_prepare_stalled_retry_ready_resume_clears_pending_conflict() -> None:
    client: Any = OperationFakeClient(
        statuses=[_status("RETRY_READY", "retry_authorized")],
        resumes=[_status("RETRY_READY", "retry_authorized")],
    )
    service, settings, secrets, _client, _harness = _make_discord_service(client=client)
    _seed_operation(service, secrets)

    result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.RETRY
    assert result.message_key == "discord_auth.error.retry"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_resume_failed"
    assert result.diagnostics.error_class == "retryable"
    assert settings.managed_identity.pending_managed_operation_id is None
    assert secrets.get(MANAGED_OPERATION_RESUME_TOKEN_SECRET) is None
    assert [name for name, _payload in client.calls] == [
        "operation_status",
        "operation_resume",
    ]


@pytest.mark.asyncio
async def test_prepare_resumes_authenticated_wait_operation_to_ready() -> None:
    ack = ManagedKeyDeliveryAckResult(succeeded=True, status="acknowledged")
    client: Any = OperationFakeClient(
        statuses=[_status("AUTHENTICATED", "wait")],
        resumes=[_status("DELIVERY_PENDING", "acknowledge_delivery", credential="managed-key")],
        ack=ack,
    )
    service, settings, secrets, _client, _harness = _make_discord_service(client=client)
    operation_id, _token = _seed_operation(service, secrets)

    with patch.object(managed_credential, "datetime", wraps=datetime) as clock:
        clock.now.return_value = datetime(2026, 11, 30, tzinfo=UTC)
        result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.READY
    assert result.local_key_available is True
    assert settings.managed_identity.pending_managed_operation_id is None
    assert [name for name, _payload in client.calls] == [
        "operation_status",
        "operation_resume",
        "delivery_ack",
    ]
    status_requests = [payload for name, payload in client.calls if name == "operation_status"]
    assert len(status_requests) == 1
    assert status_requests[0].operation_id == operation_id


@pytest.mark.asyncio
async def test_prepare_clears_unknown_operation_and_starts_fresh_oauth() -> None:
    from puripuly_heart.app.ports.broker_client import ManagedOperationStatusResult as StatusResult

    terminal_error = ManagedOpenRouterReleaseError(
        code="discord_lifetime_used",
        error_class="terminal",
        message="lifetime used",
        operation="discord_issue",
        subcode="discord_lifetime_used",
    )
    harness = FakeDiscordOAuthHarness()
    client: Any = OperationFakeClient(
        statuses=[
            StatusResult(
                succeeded=False,
                operation_status="UNKNOWN_OPERATION",
                client_action="wait",
            )
        ],
        start_result=_make_discord_start_success(redirect_uri=harness.redirect_uri),
        issue_error=terminal_error,
    )
    service, settings, secrets, _client, _harness = _make_discord_service(
        client=client, harness=harness
    )
    stale_id, stale_token = _seed_operation(service, secrets)
    bundle = load_existing_managed_identity_bundle(service.managed_state, secrets)
    assert bundle is not None

    result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.STOP
    assert result.diagnostics.code == terminal_error.code
    assert [name for name, _payload in client.calls] == [
        "operation_status",
        "discord_start",
        "discord_issue",
    ]
    stale, start, issue = (payload for _name, payload in client.calls)
    assert stale.operation_id == stale_id
    assert stale.resume_token == stale_token
    assert issue["operation_id"] != stale_id
    assert issue["installation_id"] == start["installation_id"] == bundle.installation_id
    assert issue["device_public_key"] == start["device_public_key"] == bundle.device_public_key
    assert settings.managed_identity.pending_managed_operation_id is None
    assert load_existing_managed_identity_bundle(service.managed_state, secrets) == bundle


@pytest.mark.asyncio
async def test_discord_issue_transport_error_preserves_operation_for_resume() -> None:
    transport_error = ManagedOpenRouterReleaseError(
        code="trial_unavailable",
        error_class="retryable",
        message="broker transport failure",
        operation="discord_issue",
    )
    harness = FakeDiscordOAuthHarness()
    client: Any = OperationFakeClient(
        issue_error=transport_error,
        start_result=_make_discord_start_success(redirect_uri=harness.redirect_uri),
    )
    service, settings, secrets, _client, _harness = _make_discord_service(
        client=client, harness=harness
    )

    result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.RETRY
    assert result.message_key == "discord_auth.error.recovery_pending"
    assert result.diagnostics.failure_diagnostics is not None
    assert (
        result.diagnostics.failure_diagnostics.causes[0].diagnostic_id
        == transport_error.failure_diagnostics.diagnostic_id
    )
    operation_id = settings.managed_identity.pending_managed_operation_id
    assert operation_id is not None
    resume_token = secrets.get(MANAGED_OPERATION_RESUME_TOKEN_SECRET)
    assert resume_token is not None
    assert [name for name, _payload in client.calls] == ["discord_start", "discord_issue"]
    start, issue = (payload for _name, payload in client.calls)
    assert issue["operation_id"] == operation_id
    assert issue["resume_token"] == resume_token
    pending_installation_id = settings.managed_identity.pending_managed_operation_installation_id
    assert issue["installation_id"] == start["installation_id"] == pending_installation_id
    assert issue["device_public_key"] == start["device_public_key"]


@pytest.mark.asyncio
async def test_pending_token_read_failure_retains_cause_and_same_operation(monkeypatch):
    service, settings, secrets, client, _harness = _make_discord_service()
    operation_id, token = _seed_operation(service, secrets)
    original_get = secrets.get

    def fail_token_read(key):
        if key == MANAGED_OPERATION_RESUME_TOKEN_SECRET:
            raise PermissionError(13, "synthetic-private-token-path")
        return original_get(key)

    monkeypatch.setattr(type(secrets), "get", lambda _self, key: fail_token_read(key))
    result = await service.prepare_for_translation()

    assert result.behavior == ManagedOpenRouterReleaseBehavior.RETRY
    assert result.diagnostics.code == "managed_operation_token_read_failed"
    assert result.diagnostics.failure_diagnostics.fields["errno"] == 13
    assert settings.managed_identity.pending_managed_operation_id == operation_id
    assert secrets._items[MANAGED_OPERATION_RESUME_TOKEN_SECRET] == token
    assert client.calls == []
    assert "synthetic-private" not in str(result.diagnostics)


def test_release_failure_keeps_cleanup_cause_through_provider_error():
    from puripuly_heart.core.diagnostics import exception_diagnostics, serialize_diagnostics
    from puripuly_heart.core.openrouter.managed_openrouter_release import (
        ManagedOpenRouterReleaseDiagnostics,
        ManagedOpenRouterUserFacingError,
    )

    primary = exception_diagnostics(
        PermissionError(13, "synthetic-private-write-path"),
        component="managed_openrouter_release",
        operation="managed_delivery_store",
        code="managed_release_failed",
    )
    cleanup = exception_diagnostics(
        OSError(5, "synthetic-private-cleanup-path"),
        component="managed_openrouter_release",
        operation="managed_operation_clear",
        code="managed_release_failed",
    )
    error = ManagedOpenRouterUserFacingError(
        message_key="managed_release.retry",
        diagnostics=ManagedOpenRouterReleaseDiagnostics(failure_diagnostics=primary),
        secondary_diagnostics=(cleanup,),
        secondary_omitted_count=1,
    )
    assert error.failure_diagnostics.diagnostic_id == primary.diagnostic_id
    assert error.failure_diagnostics.causes[0].diagnostic_id == cleanup.diagnostic_id
    assert error.failure_diagnostics.causes_truncated is True
    assert "synthetic-private" not in str(serialize_diagnostics(error.failure_diagnostics))


@pytest.mark.asyncio
async def test_ready_release_cleanup_evidence_survives_successful_translation_once():
    from types import SimpleNamespace
    from uuid import uuid4

    from puripuly_heart.core.diagnostics import exception_diagnostics, serialize_diagnostics
    from puripuly_heart.core.openrouter.managed_openrouter_release import (
        ManagedOpenRouterLLMProvider,
        ManagedOpenRouterReleaseResult,
    )
    from puripuly_heart.domain.models import Translation

    cleanup = exception_diagnostics(
        PermissionError(13, "synthetic-private-cleanup"),
        component="managed_openrouter_release",
        operation="managed_operation_clear",
        code="managed_release_failed",
    )
    recovered = serialize_diagnostics(
        exception_diagnostics(
            TimeoutError("synthetic-private-provider"),
            component="managed_openrouter_release",
            operation="managed_operation_recovery",
            code="managed_release_failed",
        )
    )

    async def ready():
        return ManagedOpenRouterReleaseResult(
            behavior=ManagedOpenRouterReleaseBehavior.READY,
            api_key="synthetic-key",
            secondary_diagnostics=(cleanup,),
            secondary_omitted_count=1,
        )

    delegate_results = []

    async def translated(**kwargs):
        translation = Translation(
            utterance_id=kwargs["utterance_id"], text="translated", recovered_failures=(recovered,)
        )
        delegate_results.append(translation)
        return translation

    provider = ManagedOpenRouterLLMProvider(
        release_service=SimpleNamespace(ensure_key_for_llm_start=ready),
        delegate_factory=lambda _key: SimpleNamespace(translate=translated),
    )
    result = await provider.translate(
        utterance_id=uuid4(),
        text="input",
        system_prompt="",
        source_language="en",
        target_language="ko",
    )
    assert result.text == "translated"
    assert result.recovered_failures == delegate_results[0].recovered_failures
    assert result.secondary_diagnostics[0]["diagnostic_id"] == cleanup.diagnostic_id
    assert result.secondary_diagnostics_truncated is True
    assert "synthetic-private" not in str(result.secondary_diagnostics)
    following = await provider.translate(
        utterance_id=uuid4(),
        text="input",
        system_prompt="",
        source_language="en",
        target_language="ko",
    )
    assert following.secondary_diagnostics == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("readiness", [False, True])
async def test_ready_release_evidence_transfers_to_first_terminal_exception_without_replay(
    cancelled, readiness
):
    import asyncio
    from types import SimpleNamespace
    from uuid import uuid4

    from puripuly_heart.core.diagnostics import exception_diagnostics, serialize_diagnostics
    from puripuly_heart.core.openrouter.managed_openrouter_release import (
        ManagedOpenRouterLLMProvider,
        ManagedOpenRouterReleaseResult,
    )
    from puripuly_heart.domain.models import Translation

    cleanup = exception_diagnostics(
        PermissionError(13, "synthetic-private-cleanup"),
        component="managed_openrouter_release",
        operation="managed_operation_clear",
        code="managed_release_failed",
    )
    entered = asyncio.Event()
    calls = 0
    original = RuntimeError("synthetic-private-provider")
    notifications = []

    async def pending_notification():
        await asyncio.Event().wait()

    def notify_ready():
        notifications.append("ready")
        entered.set()
        if cancelled:
            return pending_notification()
        raise original

    async def ready():
        return ManagedOpenRouterReleaseResult(
            ManagedOpenRouterReleaseBehavior.READY,
            api_key="synthetic-key",
            secondary_diagnostics=(cleanup,),
            secondary_omitted_count=1,
        )

    async def translated(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1 and not readiness:
            entered.set()
            if cancelled:
                await asyncio.Event().wait()
            raise original
        return Translation(utterance_id=kwargs["utterance_id"], text="translated")

    provider = ManagedOpenRouterLLMProvider(
        SimpleNamespace(ensure_key_for_llm_start=ready),
        lambda _key: SimpleNamespace(translate=translated),
        on_delegate_ready=notify_ready if readiness else None,
    )
    kwargs = dict(
        utterance_id=uuid4(),
        text="input",
        system_prompt="",
        source_language="en",
        target_language="ko",
    )
    work = asyncio.create_task(provider.translate(**kwargs))
    await entered.wait()
    if cancelled:
        work.cancel()
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError) as raised:
        await work
    terminal = raised.value
    if not cancelled:
        assert terminal is original
        assert terminal.failure_diagnostics.causes[-1].diagnostic_id == cleanup.diagnostic_id
    else:
        assert getattr(terminal, "failure_diagnostics", None) is None
    assert terminal.secondary_diagnostics[0].diagnostic_id == cleanup.diagnostic_id
    assert terminal.secondary_omitted_count == 1
    assert "synthetic-private" not in str(serialize_diagnostics(terminal.secondary_diagnostics[0]))
    assert calls == (0 if readiness else 1)
    assert notifications == (["ready"] if readiness else [])
    following = await provider.translate(**kwargs)
    assert following.text == "translated"
    assert following.secondary_diagnostics == ()
    assert calls == (1 if readiness else 2)
    assert notifications == (["ready"] if readiness else [])
