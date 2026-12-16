from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace

import httpx
import pytest

from puripuly_heart.app.ports import broker_client, managed_identity_state, secret_store
from puripuly_heart.app.services.managed.managed_auth_claims import (
    MANAGED_AUTH_CLAIM_SOURCE_DISCORD,
    OPENROUTER_MANAGED_API_KEY_SECRET,
    ManagedAuthClaimGuard,
)
from puripuly_heart.app.services.managed.managed_key_delivery_ack import (
    ManagedKeyDeliveryAckService,
)
from puripuly_heart.app.services.qq_managed_auth import (
    OPENROUTER_MANAGED_QQ_API_KEY_SECRET,
    QqManagedAuthRequest,
    QqManagedAuthService,
)
from puripuly_heart.core import messages
from puripuly_heart.core.managed_credential import (
    ManagedCredentialBinding,
    credential_binding_secret,
)
from puripuly_heart.core.openrouter.managed_openrouter_broker_client import (
    HttpManagedOpenRouterBrokerClient,
)

RAW_QQ_IDENTITY = "raw-qq-identity-123"
RAW_QQ_CREDENTIAL = "a" * 64
RAW_MANAGED_KEY = "sk-or-v1-raw-qq-managed-key"


class RecordingBrokerClient:
    def __init__(
        self,
        result: broker_client.QqManagedAssertionResult | Exception,
        *,
        ack_result: broker_client.ManagedKeyDeliveryAckResult | None = None,
        status_results: list[object] | None = None,
        resume_results: list[object] | None = None,
    ) -> None:
        self.result = result
        self.ack_result = ack_result or broker_client.ManagedKeyDeliveryAckResult(
            succeeded=True,
            status="acknowledged",
        )
        self.status_results = list(status_results) if status_results is not None else None
        self.resume_results = list(resume_results) if resume_results is not None else None
        self.requests: list[broker_client.QqManagedAssertionRequest] = []
        self.ack_requests: list[broker_client.ManagedKeyDeliveryAckRequest] = []
        self.status_requests: list[broker_client.ManagedOperationStatusRequest] = []
        self.resume_requests: list[broker_client.ManagedOperationResumeRequest] = []

    async def issue_managed_connection(
        self,
        request: broker_client.BrokerIssueRequest,
    ) -> broker_client.BrokerIssueResult:
        raise AssertionError("standard managed issue path must not be used for QQ auth")

    async def assert_qq_managed_identity(
        self,
        request: broker_client.QqManagedAssertionRequest,
    ) -> broker_client.QqManagedAssertionResult:
        self.requests.append(request)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    async def get_managed_operation_status(
        self,
        request: broker_client.ManagedOperationStatusRequest,
    ) -> broker_client.ManagedOperationStatusResult:
        self.status_requests.append(request)
        if self.status_results is None:
            raise RuntimeError("raw broker payload failure")
        if not self.status_results:
            pytest.fail("RecordingBrokerClient exhausted scripted status results")
        outcome = self.status_results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def resume_managed_operation(
        self,
        request: broker_client.ManagedOperationResumeRequest,
    ) -> broker_client.ManagedOperationStatusResult:
        self.resume_requests.append(request)
        if self.resume_results is None:
            raise RuntimeError("raw broker payload failure")
        if not self.resume_results:
            pytest.fail("RecordingBrokerClient exhausted scripted resume results")
        outcome = self.resume_results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def acknowledge_managed_key_delivery(
        self,
        request: broker_client.ManagedKeyDeliveryAckRequest,
    ) -> broker_client.ManagedKeyDeliveryAckResult:
        self.ack_requests.append(request)
        return self.ack_result


class RecordingSecretStore:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.snapshot_fail = False
        self.set_fail = False
        self.set_raise = False
        self.restore_fail = False
        self.clear_fail = False
        self.fail_repeated_set_keys: set[str] = set()
        self.fail_set_keys: set[str] = set()
        self.raise_set_keys: set[str] = set()
        self.set_counts: dict[str, int] = {}
        self.snapshots: list[str] = []
        self.set_calls: list[tuple[str, str]] = []
        self.restore_calls: list[secret_store.SecretSnapshot] = []

    async def get_secret(self, key: str) -> secret_store.SecretReadResult:
        value = self.values.get(key)
        return secret_store.SecretReadResult(
            key=key,
            value=value,
            revision="secret-r1" if value is not None else None,
            message=None,
            diagnostics=None,
        )

    async def set_secret(self, key: str, value: str) -> secret_store.SecretWriteResult:
        self.set_calls.append((key, value))
        self.set_counts[key] = self.set_counts.get(key, 0) + 1
        if self.set_raise or key in self.raise_set_keys:
            raise RuntimeError("raw provider failure must not leak")
        if (
            self.set_fail
            or key in self.fail_set_keys
            or (key in self.fail_repeated_set_keys and self.set_counts[key] > 1)
        ):
            return secret_store.SecretWriteResult(
                succeeded=False,
                key=key,
                revision=None,
                message=None,
                diagnostics=None,
            )
        self.values[key] = value
        return secret_store.SecretWriteResult(
            succeeded=True,
            key=key,
            revision="secret-r2",
            message=None,
            diagnostics=None,
        )

    async def clear_secret(self, key: str) -> secret_store.SecretWriteResult:
        if self.clear_fail:
            return secret_store.SecretWriteResult(
                succeeded=False,
                key=key,
                revision=None,
                message=None,
                diagnostics=None,
            )
        self.values.pop(key, None)
        return secret_store.SecretWriteResult(
            succeeded=True,
            key=key,
            revision="secret-r-clear",
            message=None,
            diagnostics=None,
        )

    async def snapshot_secret(self, key: str) -> secret_store.SecretSnapshot:
        self.snapshots.append(key)
        if self.snapshot_fail:
            raise RuntimeError("raw snapshot failure must not leak")
        existed = key in self.values
        return secret_store.SecretSnapshot(
            key=key,
            value=self.values.get(key),
            revision="secret-r1" if existed else None,
            existed=existed,
        )

    async def restore_secret(
        self,
        snapshot: secret_store.SecretSnapshot,
    ) -> secret_store.SecretWriteResult:
        self.restore_calls.append(snapshot)
        if self.restore_fail:
            return secret_store.SecretWriteResult(
                succeeded=False,
                key=snapshot.key,
                revision=None,
                message=None,
                diagnostics=None,
            )
        if snapshot.existed and snapshot.value is not None:
            self.values[snapshot.key] = snapshot.value
        else:
            self.values.pop(snapshot.key, None)
        return secret_store.SecretWriteResult(
            succeeded=True,
            key=snapshot.key,
            revision="secret-r-restored",
            message=None,
            diagnostics=None,
        )


@dataclass
class RecordingManagedState:
    installation_id: str = "install-123"
    release_token: str | None = None
    release_token_expires_at: str | None = None
    verified_hardware_hash: str | None = None
    verified_hardware_hash_salt_version: int | None = None
    active_managed_credential_ref: str | None = "previous-ref"
    active_managed_expires_at: str | None = "2026-07-01T00:00:00.000Z"
    founder_letter_seen_credential_ref: str | None = "previous-ref"
    local_managed_claim_sources: tuple[str, ...] = ()
    pending_delivery_ack_source: str | None = None
    pending_delivery_ack_delivery_id: str | None = None
    pending_delivery_ack_managed_credential_ref: str | None = None
    pending_delivery_ack_expires_at: str | None = None
    pending_managed_operation_id: str | None = None
    pending_managed_operation_source: str | None = None
    pending_managed_operation_installation_id: str | None = None
    pending_managed_operation_state: str | None = None
    fail_persist_calls: int = 0
    succeed_persist_calls: int = 0
    persist_calls: int = 0
    restore_calls: int = 0

    def persist(self) -> None:
        self.persist_calls += 1
        if self.succeed_persist_calls > 0:
            self.succeed_persist_calls -= 1
            return
        if self.fail_persist_calls > 0:
            self.fail_persist_calls -= 1
            raise RuntimeError("raw settings persist failure must not leak")

    def snapshot(self) -> managed_identity_state.ManagedIdentitySnapshot:
        return managed_identity_state.ManagedIdentitySnapshot(
            installation_id=self.installation_id,
            release_token=self.release_token,
            release_token_expires_at=self.release_token_expires_at,
            verified_hardware_hash=self.verified_hardware_hash,
            verified_hardware_hash_salt_version=self.verified_hardware_hash_salt_version,
            active_managed_credential_ref=self.active_managed_credential_ref,
            active_managed_expires_at=self.active_managed_expires_at,
            founder_letter_seen_credential_ref=self.founder_letter_seen_credential_ref,
            local_managed_claim_sources=self.local_managed_claim_sources,
            pending_delivery_ack_source=self.pending_delivery_ack_source,
            pending_delivery_ack_delivery_id=self.pending_delivery_ack_delivery_id,
            pending_delivery_ack_managed_credential_ref=(
                self.pending_delivery_ack_managed_credential_ref
            ),
            pending_delivery_ack_expires_at=self.pending_delivery_ack_expires_at,
            pending_managed_operation_id=self.pending_managed_operation_id,
            pending_managed_operation_source=self.pending_managed_operation_source,
            pending_managed_operation_installation_id=(
                self.pending_managed_operation_installation_id
            ),
            pending_managed_operation_state=self.pending_managed_operation_state,
        )

    def restore(self, snapshot: managed_identity_state.ManagedIdentitySnapshot) -> None:
        self.restore_calls += 1
        self.installation_id = snapshot.installation_id
        self.release_token = snapshot.release_token
        self.release_token_expires_at = snapshot.release_token_expires_at
        self.verified_hardware_hash = snapshot.verified_hardware_hash
        self.verified_hardware_hash_salt_version = snapshot.verified_hardware_hash_salt_version
        self.active_managed_credential_ref = snapshot.active_managed_credential_ref
        self.active_managed_expires_at = snapshot.active_managed_expires_at
        self.founder_letter_seen_credential_ref = snapshot.founder_letter_seen_credential_ref
        self.local_managed_claim_sources = snapshot.local_managed_claim_sources
        self.pending_delivery_ack_source = snapshot.pending_delivery_ack_source
        self.pending_delivery_ack_delivery_id = snapshot.pending_delivery_ack_delivery_id
        self.pending_delivery_ack_managed_credential_ref = (
            snapshot.pending_delivery_ack_managed_credential_ref
        )
        self.pending_delivery_ack_expires_at = snapshot.pending_delivery_ack_expires_at
        self.pending_managed_operation_id = snapshot.pending_managed_operation_id
        self.pending_managed_operation_source = snapshot.pending_managed_operation_source
        self.pending_managed_operation_installation_id = (
            snapshot.pending_managed_operation_installation_id
        )
        self.pending_managed_operation_state = snapshot.pending_managed_operation_state


def _success_result(
    *,
    managed_credential_ref: str | None = "managed-ref-qq",
    expires_at: str | None = "2026-08-03T06:00:00.000Z",
    delivery_ack: broker_client.ManagedKeyDeliveryAckMetadata | None = None,
) -> broker_client.QqManagedAssertionResult:
    if delivery_ack is None:
        delivery_ack = _delivery_ack_metadata()
    return broker_client.QqManagedAssertionResult(
        succeeded=True,
        managed_secret_key=RAW_MANAGED_KEY,
        entitlement=broker_client.QqManagedEntitlementSnapshot(
            qq_subject_ref="ph-qq-subject-v1_subject",
            managed_credential_ref=managed_credential_ref,
            expires_at=expires_at,
            openrouter_user_id="openrouter-user-qq",
        ),
        failure_subcode=None,
        retry_after_ms=None,
        message=None,
        diagnostics=None,
        delivery_ack=delivery_ack,
    )


def _delivery_ack_metadata() -> broker_client.ManagedKeyDeliveryAckMetadata:
    return broker_client.ManagedKeyDeliveryAckMetadata(
        source="qq",
        delivery_id="delivery-qq-1",
        managed_credential_ref="managed-ref-qq",
        expires_at="2099-07-07T00:15:00.000Z",
        delivery_ack_token="delivery-token-qq-1",
    )


def _failure_result(
    subcode: broker_client.QqManagedAssertionFailureSubcode,
    *,
    retry_after_ms: int | None = None,
) -> broker_client.QqManagedAssertionResult:
    return broker_client.QqManagedAssertionResult(
        succeeded=False,
        managed_secret_key=None,
        entitlement=None,
        failure_subcode=subcode,
        retry_after_ms=retry_after_ms,
        message=None,
        diagnostics=messages.ErrorDiagnostics(
            component="managed_openrouter_broker_client",
            operation="qq_assert",
            code="safe-code",
            category=messages.DIAGNOSTIC_CATEGORY_AUTH,
            visibility=messages.DIAGNOSTIC_VISIBILITY_BASIC,
            content_policy=messages.CONTENT_POLICY_METADATA_ONLY,
            status_code=None,
            retry_after_ms=retry_after_ms,
            fields={"qq_failure_subcode": subcode},
        ),
    )


def _service(
    broker_result: broker_client.QqManagedAssertionResult | Exception,
    *,
    store: RecordingSecretStore | None = None,
    state: RecordingManagedState | None = None,
    ack_result: broker_client.ManagedKeyDeliveryAckResult | None = None,
    status_results: list[object] | None = None,
    resume_results: list[object] | None = None,
) -> tuple[
    QqManagedAuthService, RecordingBrokerClient, RecordingSecretStore, RecordingManagedState
]:
    broker = RecordingBrokerClient(
        broker_result,
        ack_result=ack_result,
        status_results=status_results,
        resume_results=resume_results,
    )
    secret = store or RecordingSecretStore()
    managed_state = state or RecordingManagedState()
    return QqManagedAuthService(broker, secret, managed_state), broker, secret, managed_state


def _operation_status_result(
    operation_status: str,
    client_action: str,
    *,
    managed_secret_key: str | None = None,
    managed_credential_ref: str | None = None,
    failed_reason: str | None = None,
    delivery_ack: broker_client.ManagedKeyDeliveryAckMetadata | None = None,
) -> broker_client.ManagedOperationStatusResult:
    return broker_client.ManagedOperationStatusResult(
        succeeded=True,
        operation_status=operation_status,
        client_action=client_action,
        managed_secret_key=managed_secret_key,
        managed_credential_ref=managed_credential_ref,
        failed_reason=failed_reason,
        delivery_ack=delivery_ack,
    )


def _seeded_operation_state() -> RecordingManagedState:
    return RecordingManagedState(
        pending_managed_operation_id=("ph-mop-v1_0123456789abcdef0123456789abcdef"),
        pending_managed_operation_source="qq",
        pending_managed_operation_installation_id="install-123",
    )


SEEDED_OPERATION_ID = "ph-mop-v1_0123456789abcdef0123456789abcdef"
SEEDED_RESUME_TOKEN = "0123456789abcdef0123456789abcdef0123456789A"


def _seeded_operation_store(
    *,
    local_key: bool = False,
) -> RecordingSecretStore:
    store = RecordingSecretStore()
    store.values["openrouter_managed_operation_resume_token"] = SEEDED_RESUME_TOKEN
    if local_key:
        store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = RAW_MANAGED_KEY
        store.values[credential_binding_secret("qq")] = ManagedCredentialBinding.create(
            source="qq",
            installation_id="install-123",
            operation_id=SEEDED_OPERATION_ID,
            delivery_id="delivery-qq-1",
            managed_credential_ref="managed-ref-qq",
            credential=RAW_MANAGED_KEY,
        ).encode()
    return store


def _request(
    max_status_polls: int | None = 5,
    status_poll_interval_ms: int | None = 0,
) -> QqManagedAuthRequest:
    return QqManagedAuthRequest(
        qq_identity=RAW_QQ_IDENTITY,
        credential=RAW_QQ_CREDENTIAL,
        asserted_at="2026-07-03T06:00:00.000Z",
        correlation_id="corr-qq",
        metadata={"flow": "qq_managed"},
        max_status_polls=max_status_polls,
        status_poll_interval_ms=status_poll_interval_ms,
    )


@pytest.mark.asyncio
async def test_qq_managed_auth_success_stores_qq_key_and_persists_entitlement_state(caplog) -> None:
    caplog.set_level(logging.INFO)
    service, broker, store, state = _service(_success_result())

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert "[QQAuth] failure" not in caplog.text
    assert store.snapshots == [OPENROUTER_MANAGED_QQ_API_KEY_SECRET]
    assert store.set_calls[0][0] == "openrouter_managed_operation_resume_token"
    assert store.set_calls[0][1] not in ("", None)
    binding = ManagedCredentialBinding.create(
        source="qq",
        installation_id=state.installation_id,
        operation_id=broker.requests[0].operation_id,
        delivery_id="delivery-qq-1",
        managed_credential_ref="managed-ref-qq",
        credential=RAW_MANAGED_KEY,
    )
    assert store.values == {
        OPENROUTER_MANAGED_QQ_API_KEY_SECRET: RAW_MANAGED_KEY,
        credential_binding_secret("qq"): binding.encode(),
    }
    assert state.active_managed_credential_ref == "managed-ref-qq"
    assert state.active_managed_expires_at == "2026-08-03T06:00:00.000Z"
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    assert broker.requests[0].qq_identity == RAW_QQ_IDENTITY
    assert broker.requests[0].credential == RAW_QQ_CREDENTIAL
    assert broker.requests[0].installation_id == "install-123"
    assert broker.requests[0].operation_id.startswith("ph-mop-v1_")
    assert broker.requests[0].resume_token not in ("", None)
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_ack_success_stores_pending_then_clears_token_and_metadata() -> None:
    metadata = _delivery_ack_metadata()
    service, broker, store, state = _service(_success_result(delivery_ack=metadata))

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert broker.ack_requests[0].delivery_id == metadata.delivery_id
    assert "delivery-token-qq-1" not in repr(broker.ack_requests[0])
    assert (
        "openrouter_managed_qq_delivery_ack_token",
        metadata.delivery_ack_token,
    ) in store.set_calls
    assert "openrouter_managed_qq_delivery_ack_token" not in store.values
    assert state.pending_delivery_ack_source is None
    assert state.pending_delivery_ack_delivery_id is None
    assert state.persist_calls == 4
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_ack_failure_leaves_pending_metadata_and_token(caplog) -> None:
    metadata = _delivery_ack_metadata()
    service, broker, store, state = _service(
        _success_result(delivery_ack=metadata),
        ack_result=broker_client.ManagedKeyDeliveryAckResult(
            succeeded=False,
            status="retryable",
        ),
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert result.message.key == "qq_managed_auth.delivery_ack_pending"
    assert result.diagnostics.fields["ack_status"] == "retryable"
    assert broker.ack_requests[0].delivery_id == metadata.delivery_id
    assert state.pending_delivery_ack_source == "qq"
    assert state.pending_delivery_ack_delivery_id == metadata.delivery_id
    assert state.pending_delivery_ack_managed_credential_ref == metadata.managed_credential_ref
    assert store.values["openrouter_managed_qq_delivery_ack_token"] == metadata.delivery_ack_token
    assert state.persist_calls == 2
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_network_timeout_logs_cause_and_recovers_without_reassert(caplog):
    service, broker, store, state = _service(httpx.ReadTimeout(RAW_QQ_CREDENTIAL))
    result = await service.authenticate(_request())
    assert result.message.key == "qq_managed_auth.network_timeout"
    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert len(broker.requests) == 1
    assert result.diagnostics.code == "broker_timeout"
    assert result.diagnostics.fields["network_error_kind"] == "timeout"
    assert RAW_QQ_CREDENTIAL not in caplog.text
    assert RAW_QQ_IDENTITY not in caplog.text
    assert RAW_MANAGED_KEY not in caplog.text


@pytest.mark.asyncio
async def test_assert_timeout_then_status_timeout_and_404_preserves_network_failure(caplog) -> None:
    paths = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if len(paths) <= 2:
            raise httpx.ReadTimeout(RAW_QQ_CREDENTIAL)
        return httpx.Response(404, json={"ok": False, "code": "invalid_request"})

    broker = HttpManagedOpenRouterBrokerClient(
        base_url="https://mock.invalid",
        transport=httpx.MockTransport(respond),
    )
    store = RecordingSecretStore()
    state = RecordingManagedState()
    try:
        result = await QqManagedAuthService(broker, store, state).authenticate(_request())
    finally:
        await broker.close()

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message.key == "qq_managed_auth.network_timeout"
    assert result.diagnostics.code == "broker_timeout"
    assert result.diagnostics.fields["network_error_kind"] == "timeout"
    assert paths == [
        "/v1/auth/qq/assert",
        "/v1/providers/openrouter/managed-operation/status",
        "/v1/providers/openrouter/managed-operation/status",
    ]
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    assert OPENROUTER_MANAGED_QQ_API_KEY_SECRET not in store.values
    _assert_no_raw_values(result)
    _assert_no_raw_values(caplog.text)


@pytest.mark.asyncio
async def test_key_write_failure_then_retry_recovers_same_operation_without_reassert(
    caplog,
) -> None:
    store = RecordingSecretStore()
    store.fail_set_keys.add(OPENROUTER_MANAGED_QQ_API_KEY_SECRET)
    metadata = _delivery_ack_metadata()
    service, broker, store, state = _service(
        _success_result(delivery_ack=metadata),
        store=store,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            _operation_status_result(
                "DELIVERY_PENDING",
                "acknowledge_delivery",
                managed_secret_key=RAW_MANAGED_KEY,
                managed_credential_ref="managed-ref-qq",
                delivery_ack=metadata,
            )
        ],
    )

    first = await service.authenticate(_request())
    assert first.status == messages.TRANSACTION_STATUS_SECRET_WRITE_FAILED
    assert first.message.key == "qq_managed_auth.secret_write_failed"
    store.fail_set_keys.clear()
    caplog.clear()

    retried = await service.authenticate(_request())

    assert retried.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    assert state.pending_delivery_ack_source is None
    assert state.pending_managed_operation_id is None
    assert "openrouter_managed_qq_delivery_ack_token" not in store.values
    assert len(broker.requests) == 1
    assert len(broker.status_requests) == 1
    assert len(broker.resume_requests) == 1
    assert len(broker.ack_requests) == 1
    assert broker.status_requests[0].operation_id == broker.requests[0].operation_id
    assert broker.resume_requests[0].operation_id == broker.requests[0].operation_id
    _assert_no_raw_values(retried)
    _assert_no_raw_values(caplog.text)


@pytest.mark.asyncio
async def test_credential_failure_and_secret_failure_log_their_stages(caplog):
    service, broker, store, state = _service(_failure_result("invalid_credential"))
    result = await service.authenticate(_request())
    assert result.message.key == "qq_managed_auth.invalid_credential"
    assert result.diagnostics.fields["qq_failure_subcode"] == "invalid_credential"
    caplog.clear()
    store = RecordingSecretStore()
    store.raise_set_keys.add(OPENROUTER_MANAGED_QQ_API_KEY_SECRET)
    service, broker, store, state = _service(_success_result(), store=store)
    result = await service.authenticate(_request())
    assert result.message.key == "qq_managed_auth.secret_write_failed"
    assert result.diagnostics.fields["exception_class"] == "RuntimeError"
    assert state.active_managed_credential_ref == "previous-ref"
    for value in (RAW_QQ_IDENTITY, RAW_QQ_CREDENTIAL, RAW_MANAGED_KEY):
        assert value not in caplog.text


@pytest.mark.asyncio
async def test_qq_managed_auth_does_not_ack_or_reassert_without_local_managed_key() -> None:
    metadata = _delivery_ack_metadata()
    state = RecordingManagedState(
        pending_delivery_ack_source="qq",
        pending_delivery_ack_delivery_id=metadata.delivery_id,
        pending_delivery_ack_managed_credential_ref=metadata.managed_credential_ref,
        pending_delivery_ack_expires_at=metadata.expires_at,
    )
    store = RecordingSecretStore()
    store.values["openrouter_managed_qq_delivery_ack_token"] = metadata.delivery_ack_token
    service, broker, _store, _state = _service(
        _success_result(),
        store=store,
        state=state,
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.diagnostics is not None
    assert result.diagnostics.code == "delivery_ack_managed_secret_missing"
    assert broker.requests == []
    assert broker.ack_requests == []
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_ack_token_failure_preserves_exact_unacked_credential() -> None:
    metadata = _delivery_ack_metadata()
    store = RecordingSecretStore()
    store.fail_set_keys.add("openrouter_managed_qq_delivery_ack_token")
    service, broker, store, state = _service(
        _success_result(delivery_ack=metadata),
        store=store,
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.diagnostics is not None
    assert result.diagnostics.code == "qq_delivery_ack_token_store_failed"
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    binding = ManagedCredentialBinding.decode(store.values[credential_binding_secret("qq")])
    assert binding is not None
    assert binding.matches(
        credential=RAW_MANAGED_KEY,
        source="qq",
        installation_id=state.installation_id,
        operation_id=state.pending_managed_operation_id,
        delivery_id=metadata.delivery_id,
        managed_credential_ref=metadata.managed_credential_ref,
    )
    assert state.pending_managed_operation_id == broker.requests[0].operation_id
    assert state.local_managed_claim_sources == ()
    assert broker.ack_requests == []
    assert state.active_managed_credential_ref == "previous-ref"
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_ack_metadata_failure_preserves_exact_unacked_credential() -> None:
    metadata = _delivery_ack_metadata()
    state = RecordingManagedState(
        active_managed_credential_ref="previous-ref",
        succeed_persist_calls=1,
        fail_persist_calls=1,
    )
    service, broker, store, state = _service(
        _success_result(delivery_ack=metadata),
        state=state,
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.diagnostics is not None
    assert result.diagnostics.code == "qq_pending_delivery_ack_persist_failed"
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    binding = ManagedCredentialBinding.decode(store.values[credential_binding_secret("qq")])
    assert binding is not None
    assert binding.matches(
        credential=RAW_MANAGED_KEY,
        source="qq",
        installation_id=state.installation_id,
        operation_id=state.pending_managed_operation_id,
        delivery_id=metadata.delivery_id,
        managed_credential_ref=metadata.managed_credential_ref,
    )
    assert state.pending_managed_operation_id == broker.requests[0].operation_id
    assert state.local_managed_claim_sources == ()
    assert store.values["openrouter_managed_qq_delivery_ack_token"] == metadata.delivery_ack_token
    assert broker.ack_requests == []
    assert state.active_managed_credential_ref == "previous-ref"
    assert state.pending_delivery_ack_source is None
    assert state.restore_calls == 1


@pytest.mark.asyncio
async def test_shared_ack_service_checks_token_restore_result_after_clear_persist_failure() -> None:
    metadata = _delivery_ack_metadata()
    state = RecordingManagedState(
        pending_delivery_ack_source="qq",
        pending_delivery_ack_delivery_id=metadata.delivery_id,
        pending_delivery_ack_managed_credential_ref=metadata.managed_credential_ref,
        pending_delivery_ack_expires_at=metadata.expires_at,
        fail_persist_calls=1,
    )
    store = RecordingSecretStore()
    store.values["openrouter_managed_qq_delivery_ack_token"] = metadata.delivery_ack_token
    store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = RAW_MANAGED_KEY
    store.values[credential_binding_secret("qq")] = ManagedCredentialBinding.create(
        source="qq",
        installation_id=state.installation_id,
        operation_id="delivered-op",
        delivery_id=metadata.delivery_id,
        managed_credential_ref=metadata.managed_credential_ref,
        credential=RAW_MANAGED_KEY,
    ).encode()
    store.set_counts["openrouter_managed_qq_delivery_ack_token"] = 1
    store.fail_repeated_set_keys.add("openrouter_managed_qq_delivery_ack_token")
    broker = RecordingBrokerClient(_success_result())
    service = ManagedKeyDeliveryAckService(broker, store, state)

    result = await service.retry_pending()

    assert result.succeeded is False
    assert result.status == "token_restore_failed"
    assert state.pending_delivery_ack_source == "qq"
    assert "openrouter_managed_qq_delivery_ack_token" not in store.values
    assert result.diagnostics is not None
    assert result.diagnostics.code == "delivery_ack_clear_persist_failed"
    assert result.secondary_diagnostics[0].code == "delivery_ack_token_restore_failed"
    assert result.secondary_diagnostics[0].cause_id == result.diagnostics.diagnostic_id


@pytest.mark.asyncio
async def test_qq_managed_auth_claim_preflight_blocks_existing_discord_claim() -> None:
    _service_instance, broker, store, state = _service(_success_result())
    store.values[OPENROUTER_MANAGED_API_KEY_SECRET] = "existing-discord-key"
    service = QqManagedAuthService(
        broker,
        store,
        state,
        ManagedAuthClaimGuard(state, store),
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "qq_managed_auth.already_claimed_discord"
    assert state.local_managed_claim_sources == (MANAGED_AUTH_CLAIM_SOURCE_DISCORD,)
    assert state.persist_calls == 1
    assert broker.requests == []
    assert store.set_calls == []


@pytest.mark.asyncio
async def test_qq_managed_auth_rejects_missing_credential_ref_without_overwriting_key() -> None:
    store = RecordingSecretStore()
    store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = "previous-qq-key"
    service, broker, _, state = _service(
        _success_result(managed_credential_ref=None),
        store=store,
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == "previous-qq-key"
    assert credential_binding_secret("qq") not in store.values
    assert state.active_managed_credential_ref == "previous-ref"
    assert state.active_managed_expires_at == "2026-07-01T00:00:00.000Z"
    assert state.pending_managed_operation_id == broker.requests[0].operation_id
    assert state.local_managed_claim_sources == ()
    assert broker.ack_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subcode", "expected_key", "expected_category", "retry_after_ms"),
    [
        ("invalid_credential", "qq_managed_auth.invalid_credential", "auth", None),
        ("mismatch", "qq_managed_auth.mismatch", "auth", None),
        ("lifetime_used", "qq_managed_auth.lifetime_used", "quota", None),
        ("rate_limited", "qq_managed_auth.rate_limited", "rate_limit", 3000),
        ("key_unavailable", "qq_managed_auth.key_unavailable", "service_unavailable", None),
    ],
)
async def test_qq_managed_auth_maps_safe_broker_failure_subcodes_without_mutation(
    subcode: broker_client.QqManagedAssertionFailureSubcode,
    expected_key: str,
    expected_category: str,
    retry_after_ms: int | None,
) -> None:
    service, broker, store, state = _service(
        _failure_result(subcode, retry_after_ms=retry_after_ms)
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == expected_key
    assert result.diagnostics is not None
    assert result.diagnostics.category == expected_category
    assert result.diagnostics.retry_after_ms == retry_after_ms
    assert result.diagnostics.fields["qq_failure_subcode"] == subcode
    assert all(key != OPENROUTER_MANAGED_QQ_API_KEY_SECRET for key, _value in store.set_calls)
    assert OPENROUTER_MANAGED_QQ_API_KEY_SECRET not in store.values
    assert state.active_managed_credential_ref == "previous-ref"
    assert state.persist_calls == 1
    assert state.pending_managed_operation_id is not None
    assert state.pending_managed_operation_source == "qq"
    assert len(broker.status_requests) == 1
    assert broker.status_requests[0].operation_id == state.pending_managed_operation_id
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_broker_unavailable_recovers_operation_without_fresh_assert() -> None:
    service, broker, store, state = _service(_failure_result("broker_unavailable"))

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert result.message is not None
    assert result.message.key == "qq_managed_auth.error.recovery_pending"
    assert len(broker.requests) == 1
    assert len(broker.status_requests) == 5
    assert all(
        item.operation_id == state.pending_managed_operation_id for item in broker.status_requests
    )
    assert state.pending_managed_operation_id is not None
    assert state.pending_managed_operation_source == "qq"
    assert OPENROUTER_MANAGED_QQ_API_KEY_SECRET not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_broker_exception_returns_safe_failure() -> None:
    service, broker, store, state = _service(RuntimeError("raw broker payload failure"))

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert result.message is not None
    assert result.message.key == "qq_managed_auth.error.recovery_pending"
    assert len(broker.requests) == 1
    assert len(broker.status_requests) == 5
    assert all(
        item.operation_id == state.pending_managed_operation_id for item in broker.status_requests
    )
    assert state.pending_managed_operation_id is not None
    assert state.pending_managed_operation_source == "qq"
    assert OPENROUTER_MANAGED_QQ_API_KEY_SECRET not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_missing_managed_key_does_not_mutate_local_state() -> None:
    result_without_key = broker_client.QqManagedAssertionResult(
        succeeded=True,
        managed_secret_key=None,
        entitlement=broker_client.QqManagedEntitlementSnapshot(
            qq_subject_ref="ph-qq-subject-v1_subject",
            managed_credential_ref="managed-ref-qq",
            expires_at="2026-08-03T06:00:00.000Z",
        ),
        failure_subcode=None,
        retry_after_ms=None,
        message=None,
        diagnostics=None,
    )
    service, _broker, store, state = _service(result_without_key)

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.diagnostics is not None
    assert result.diagnostics.fields["qq_failure_subcode"] == "key_unavailable"
    assert all(key != OPENROUTER_MANAGED_QQ_API_KEY_SECRET for key, _value in store.set_calls)
    assert OPENROUTER_MANAGED_QQ_API_KEY_SECRET not in store.values
    assert state.active_managed_credential_ref == "previous-ref"
    assert state.persist_calls == 1
    assert state.pending_managed_operation_id is not None
    assert state.pending_managed_operation_source == "qq"
    _assert_no_raw_values(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["snapshot_exception", "set_exception", "set_failed"])
async def test_qq_managed_auth_secret_failures_do_not_persist_settings_or_raw_values(
    mode: str,
) -> None:
    store = RecordingSecretStore()
    if mode == "snapshot_exception":
        store.snapshot_fail = True
    elif mode == "set_exception":
        store.raise_set_keys.add(OPENROUTER_MANAGED_QQ_API_KEY_SECRET)
    else:
        store.fail_set_keys.add(OPENROUTER_MANAGED_QQ_API_KEY_SECRET)
    service, _broker, _store, state = _service(_success_result(), store=store)

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_SECRET_WRITE_FAILED
    assert state.persist_calls == 1
    assert state.active_managed_credential_ref == "previous-ref"
    assert OPENROUTER_MANAGED_QQ_API_KEY_SECRET not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_resumed_delivery_commit_failure_preserves_delivery_and_restores_projection() -> (
    None
):
    store = _seeded_operation_store()
    store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = "previous-qq-key"

    class State(RecordingManagedState):
        fail_commit = True

        def persist(self) -> None:
            if self.fail_commit and self.active_managed_credential_ref == "managed-ref-qq":
                self.fail_commit = False
                raise RuntimeError("raw settings persist failure")
            super().persist()

    state = State(
        pending_managed_operation_id=SEEDED_OPERATION_ID,
        pending_managed_operation_source="qq",
        pending_managed_operation_installation_id="install-123",
    )
    service, broker, _, _ = _service(
        _success_result(),
        store=store,
        state=state,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            _operation_status_result(
                "DELIVERY_PENDING",
                "acknowledge_delivery",
                managed_secret_key=RAW_MANAGED_KEY,
                managed_credential_ref="managed-ref-qq",
                delivery_ack=_delivery_ack_metadata(),
            )
        ],
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    assert store.restore_calls == []
    assert store.values["openrouter_managed_qq_delivery_ack_token"]
    assert state.active_managed_credential_ref == "previous-ref"
    assert state.active_managed_expires_at == "2026-07-01T00:00:00.000Z"
    assert state.founder_letter_seen_credential_ref == "previous-ref"
    assert result.diagnostics is not None
    assert result.diagnostics.fields["state_rollback_succeeded"] is True
    assert "secret_rollback_succeeded" not in result.diagnostics.fields
    assert "compensation_succeeded" not in result.diagnostics.fields
    assert state.pending_managed_operation_id == SEEDED_OPERATION_ID
    assert broker.requests == []
    assert broker.ack_requests == []
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_resumed_delivery_retains_authority_when_projection_restore_fails() -> None:
    store = _seeded_operation_store()
    store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = "previous-qq-key"

    class State(RecordingManagedState):
        def persist(self) -> None:
            if self.active_managed_credential_ref == "managed-ref-qq":
                raise RuntimeError("raw settings persist failure")
            super().persist()

        def restore(self, snapshot) -> None:
            super().restore(snapshot)
            raise OSError("synthetic projection restoration failed")

    state = State(
        pending_managed_operation_id=SEEDED_OPERATION_ID,
        pending_managed_operation_source="qq",
        pending_managed_operation_installation_id="install-123",
    )
    service, broker, _, _ = _service(
        _success_result(),
        store=store,
        state=state,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            _operation_status_result(
                "DELIVERY_PENDING",
                "acknowledge_delivery",
                managed_secret_key=RAW_MANAGED_KEY,
                managed_credential_ref="managed-ref-qq",
                delivery_ack=_delivery_ack_metadata(),
            )
        ],
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    assert state.active_managed_credential_ref == "previous-ref"
    assert result.diagnostics is not None
    assert result.diagnostics.fields["state_rollback_succeeded"] is False
    assert store.restore_calls == []
    assert store.values["openrouter_managed_qq_delivery_ack_token"]
    assert result.secondary_diagnostics[0].code == "settings_memory_restore_failed"
    assert state.pending_managed_operation_id == SEEDED_OPERATION_ID
    assert broker.requests == []
    assert broker.ack_requests == []
    _assert_no_raw_values(result)


def test_qq_managed_auth_request_repr_hides_raw_credential_values() -> None:
    request = _request()

    assert RAW_QQ_IDENTITY not in repr(request)
    assert RAW_QQ_CREDENTIAL not in repr(request)


def _assert_no_raw_values(value: object) -> None:
    rendered = _render(value)
    forbidden = (
        RAW_QQ_IDENTITY,
        RAW_QQ_CREDENTIAL,
        RAW_MANAGED_KEY,
        "raw broker payload failure",
        "raw settings persist failure",
        "raw provider failure",
        "raw snapshot failure",
    )
    for raw_value in forbidden:
        assert raw_value not in rendered


def _render(value: object) -> str:
    if isinstance(value, dict):
        return repr({key: _render(nested) for key, nested in value.items()})
    if isinstance(value, (list, tuple, set, frozenset)):
        return repr([_render(nested) for nested in value])
    if hasattr(value, "__dataclass_fields__"):
        return repr(
            {
                field_name: _render(getattr(value, field_name))
                for field_name in value.__dataclass_fields__
            }
        )
    return repr(value)


@pytest.mark.asyncio
async def test_qq_managed_auth_restart_resumes_active_operation_without_fresh_assert(
    caplog,
) -> None:
    caplog.set_level(logging.INFO)
    state = _seeded_operation_state()
    store = _seeded_operation_store(local_key=True)
    probe = _operation_status_result(
        "ACTIVE",
        "wait",
        managed_credential_ref="managed-ref-qq",
    )
    service, broker, store, state = _service(
        _failure_result("lifetime_used"),
        store=store,
        state=state,
        status_results=[probe],
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert result.message is None
    assert "success stage=recovery code=qq_managed_operation_active_recovered" in caplog.text
    assert "category=recovery" in caplog.text
    assert "[QQAuth] failure" not in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert broker.requests == []
    assert broker.resume_requests == []
    assert len(broker.status_requests) == 1
    assert broker.status_requests[0].operation_id == SEEDED_OPERATION_ID
    assert broker.status_requests[0].resume_token == SEEDED_RESUME_TOKEN
    assert SEEDED_RESUME_TOKEN not in repr(broker.status_requests[0])
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)
    _assert_no_raw_values(caplog.text)
    assert SEEDED_RESUME_TOKEN not in caplog.text
    assert SEEDED_OPERATION_ID not in caplog.text


@pytest.mark.asyncio
async def test_qq_managed_auth_retry_authorized_resumes_without_fresh_assert() -> None:
    state = _seeded_operation_state()
    store = _seeded_operation_store()
    metadata = _delivery_ack_metadata()
    resumed = _operation_status_result(
        "ISSUE_READY",
        "acknowledge_delivery",
        managed_secret_key=RAW_MANAGED_KEY,
        managed_credential_ref="managed-ref-qq",
        delivery_ack=metadata,
    )
    service, broker, store, state = _service(
        _failure_result("lifetime_used"),
        store=store,
        state=state,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[resumed],
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert broker.requests == []
    assert len(broker.resume_requests) == 1
    assert broker.resume_requests[0].operation_id == SEEDED_OPERATION_ID
    assert broker.resume_requests[0].resume_token == SEEDED_RESUME_TOKEN
    assert SEEDED_RESUME_TOKEN not in repr(broker.resume_requests[0])
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    assert state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_expired_operation_requires_action_and_clears_terminal_state() -> (
    None
):
    state = _seeded_operation_state()
    store = _seeded_operation_store()
    probe = _operation_status_result(
        "FAILED",
        "action_required",
        failed_reason="authorization_expired",
    )
    service, broker, store, state = _service(
        _failure_result("lifetime_used"),
        store=store,
        state=state,
        status_results=[probe],
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.message is not None
    assert result.message.key == "qq_managed_auth.error.authorization_expired"
    assert result.diagnostics is not None
    assert result.diagnostics.fields["managed_operation_id"] == SEEDED_OPERATION_ID
    assert broker.requests == []
    assert broker.resume_requests == []
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_wait_keeps_recovering_without_fresh_assert() -> None:
    state = _seeded_operation_state()
    store = _seeded_operation_store()
    probes = [_operation_status_result("CREATING", "wait") for _ in range(5)]
    service, broker, store, state = _service(
        _failure_result("lifetime_used"),
        store=store,
        state=state,
        status_results=probes,
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert result.message is not None
    assert result.message.key == "qq_managed_auth.error.recovery_pending"
    assert broker.requests == []
    assert broker.resume_requests == []
    assert len(broker.status_requests) == 5
    assert state.pending_managed_operation_id == SEEDED_OPERATION_ID
    assert state.pending_managed_operation_source == "qq"
    assert store.values["openrouter_managed_operation_resume_token"] == SEEDED_RESUME_TOKEN
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_pending_ack_takes_precedence_over_pending_operation() -> None:
    metadata = _delivery_ack_metadata()
    state = _seeded_operation_state()
    state.pending_delivery_ack_source = "qq"
    state.pending_delivery_ack_delivery_id = metadata.delivery_id
    state.pending_delivery_ack_managed_credential_ref = metadata.managed_credential_ref
    state.pending_delivery_ack_expires_at = metadata.expires_at
    store = _seeded_operation_store(local_key=True)
    store.values["openrouter_managed_qq_delivery_ack_token"] = metadata.delivery_ack_token
    service, broker, store, state = _service(
        _success_result(),
        store=store,
        state=state,
        ack_result=broker_client.ManagedKeyDeliveryAckResult(
            succeeded=True,
            status="already_acknowledged",
        ),
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert result.diagnostics is not None
    assert result.diagnostics.code == "qq_delivery_ack_recovered"
    assert broker.requests == []
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert broker.ack_requests[0].delivery_id == metadata.delivery_id
    assert state.pending_delivery_ack_source is None
    assert state.pending_delivery_ack_delivery_id is None
    assert "openrouter_managed_qq_delivery_ack_token" not in store.values
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


OTHER_SOURCE_OPERATION_ID = "ph-mop-v1_abcdef0123456789abcdef0123456789"
OTHER_SOURCE_RESUME_TOKEN = "abcdef0123456789abcdef0123456789abcdef01234"


def _other_source_operation_state() -> RecordingManagedState:
    return RecordingManagedState(
        pending_managed_operation_id=OTHER_SOURCE_OPERATION_ID,
        pending_managed_operation_source="discord",
        pending_managed_operation_installation_id="install-123",
    )


def _other_source_operation_store() -> RecordingSecretStore:
    store = RecordingSecretStore()
    store.values["openrouter_managed_operation_resume_token"] = OTHER_SOURCE_RESUME_TOKEN
    return store


def _discord_delivery_ack_metadata() -> broker_client.ManagedKeyDeliveryAckMetadata:
    return broker_client.ManagedKeyDeliveryAckMetadata(
        source="discord",
        delivery_id="delivery-discord-1",
        managed_credential_ref="managed-ref-discord-1",
        expires_at="2099-07-07T00:15:00.000Z",
        delivery_ack_token="delivery-token-discord-1",
    )


@pytest.mark.asyncio
async def test_qq_managed_auth_refuses_discord_operation_without_mutation() -> None:
    state = _other_source_operation_state()
    store = _other_source_operation_store()
    service, broker, store, state = _service(
        _success_result(),
        store=store,
        state=state,
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "qq_managed_auth.error.other_source_pending"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "qq_other_source_pending_operation"
    assert result.diagnostics.fields["other_source"] == "discord"
    assert broker.requests == []
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert broker.ack_requests == []
    assert store.set_calls == []
    assert state.persist_calls == 0
    assert state.pending_managed_operation_id == OTHER_SOURCE_OPERATION_ID
    assert state.pending_managed_operation_source == "discord"
    assert state.pending_managed_operation_installation_id == "install-123"
    assert store.values["openrouter_managed_operation_resume_token"] == OTHER_SOURCE_RESUME_TOKEN
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_refuses_discord_pending_ack_without_mutation() -> None:
    metadata = _discord_delivery_ack_metadata()
    state = RecordingManagedState(
        pending_delivery_ack_source="discord",
        pending_delivery_ack_delivery_id=metadata.delivery_id,
        pending_delivery_ack_managed_credential_ref=metadata.managed_credential_ref,
        pending_delivery_ack_expires_at=metadata.expires_at,
    )
    store = RecordingSecretStore()
    store.values["openrouter_managed_delivery_ack_token"] = metadata.delivery_ack_token
    service, broker, store, state = _service(
        _success_result(),
        store=store,
        state=state,
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "qq_managed_auth.error.other_source_pending"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "qq_other_source_pending_delivery_ack"
    assert broker.requests == []
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert broker.ack_requests == []
    assert store.set_calls == []
    assert state.persist_calls == 0
    assert state.pending_delivery_ack_source == "discord"
    assert state.pending_delivery_ack_delivery_id == metadata.delivery_id
    assert store.values["openrouter_managed_delivery_ack_token"] == metadata.delivery_ack_token
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_managed_auth_own_ack_recovers_while_discord_operation_preserved() -> None:
    metadata = _delivery_ack_metadata()
    state = _other_source_operation_state()
    state.pending_delivery_ack_source = "qq"
    state.pending_delivery_ack_delivery_id = metadata.delivery_id
    state.pending_delivery_ack_managed_credential_ref = metadata.managed_credential_ref
    state.pending_delivery_ack_expires_at = metadata.expires_at
    store = _other_source_operation_store()
    store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = RAW_MANAGED_KEY
    store.values["openrouter_managed_qq_delivery_ack_token"] = metadata.delivery_ack_token
    store.values[credential_binding_secret("qq")] = ManagedCredentialBinding.create(
        source="qq",
        installation_id=state.installation_id,
        operation_id="delivered-qq-op",
        delivery_id=metadata.delivery_id,
        managed_credential_ref=metadata.managed_credential_ref,
        credential=RAW_MANAGED_KEY,
    ).encode()
    service, broker, store, state = _service(
        _success_result(),
        store=store,
        state=state,
        ack_result=broker_client.ManagedKeyDeliveryAckResult(
            succeeded=True,
            status="already_acknowledged",
        ),
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert result.diagnostics is not None
    assert result.diagnostics.code == "qq_delivery_ack_recovered"
    assert broker.requests == []
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert broker.ack_requests[0].delivery_id == metadata.delivery_id
    assert state.pending_managed_operation_id == OTHER_SOURCE_OPERATION_ID
    assert state.pending_managed_operation_source == "discord"
    assert state.pending_managed_operation_installation_id == "install-123"
    assert store.values["openrouter_managed_operation_resume_token"] == OTHER_SOURCE_RESUME_TOKEN
    assert state.pending_delivery_ack_source is None
    assert "openrouter_managed_qq_delivery_ack_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(("upstream_count", "known_omitted"), [(0, 0), (3, 2), (4, 2)])
async def test_qq_delivery_failure_retains_commit_identity_and_projection_secondary_causes(
    upstream_count, known_omitted
):
    import errno

    from puripuly_heart.app.ports.canonical_settings_persistence import (
        CanonicalSettingsPersistenceError,
    )

    primary = messages.ErrorDiagnostics(
        component="settings_repository",
        operation="save",
        code="settings_save_failed",
        category="transaction",
        visibility="basic",
        content_policy="metadata_only",
        status_code=None,
        retry_after_ms=None,
        fields={
            "phase": "settings_replace",
            "exception_class": "PermissionError",
            "errno": errno.EACCES,
            "winerror": 5,
        },
    )
    upstream = tuple(
        replace(primary, diagnostic_id=f"{index + 1:032x}", cause_id=primary.diagnostic_id)
        for index in range(upstream_count)
    )

    class State(RecordingManagedState):
        def persist(self):
            self.persist_calls += 1
            if self.active_managed_credential_ref == "managed-ref-qq":
                raise CanonicalSettingsPersistenceError(
                    "save_failed",
                    "safe failure",
                    diagnostics=primary,
                    secondary_diagnostics=upstream,
                    secondary_omitted_count=known_omitted,
                )

        def restore(self, snapshot):
            super().restore(snapshot)
            raise OSError(errno.ENOSPC, RAW_QQ_CREDENTIAL)

    class Store(RecordingSecretStore):
        async def restore_secret(self, snapshot):
            raise KeyError(RAW_QQ_CREDENTIAL)

    store = Store()
    store.values["openrouter_managed_operation_resume_token"] = SEEDED_RESUME_TOKEN
    store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = "previous-qq-key"
    state = State(
        pending_managed_operation_id=SEEDED_OPERATION_ID,
        pending_managed_operation_source="qq",
        pending_managed_operation_installation_id="install-123",
    )
    service, broker, _, _ = _service(
        _success_result(),
        store=store,
        state=state,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            _operation_status_result(
                "DELIVERY_PENDING",
                "acknowledge_delivery",
                managed_secret_key=RAW_MANAGED_KEY,
                managed_credential_ref="managed-ref-qq",
                delivery_ack=_delivery_ack_metadata(),
            )
        ],
    )
    result = await service.authenticate(_request())
    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.diagnostics.diagnostic_id == primary.diagnostic_id
    assert result.diagnostics.occurred_at == primary.occurred_at
    assert result.diagnostics.fields["errno"] == errno.EACCES
    assert "compensation_succeeded" not in result.diagnostics.fields
    assert len(result.secondary_diagnostics) == min(4, upstream_count + 1)
    assert result.secondary_omitted_count == known_omitted + max(0, upstream_count + 1 - 4)
    assert tuple(
        cause.diagnostic_id for cause in result.secondary_diagnostics[:upstream_count]
    ) == (tuple(cause.diagnostic_id for cause in upstream))
    retained_compensation = result.secondary_diagnostics[upstream_count:]
    assert all(cause.cause_id == primary.diagnostic_id for cause in result.secondary_diagnostics)
    if retained_compensation:
        assert retained_compensation[0].fields["errno"] == errno.ENOSPC
    assert store.restore_calls == []
    assert state.active_managed_credential_ref == "previous-ref"
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    assert broker.ack_requests == []
    _assert_no_raw_values(result)


def _qq_operation_state_body(
    *,
    operation_id: str,
    state: str,
    client_action: str,
    installation_id: str = "install-123",
    failure_reason: str | None = None,
) -> dict[str, object]:
    return {
        "ok": True,
        "operation_id": operation_id,
        "issue_source": "qq",
        "installation_id": installation_id,
        "state": state,
        "client_action": client_action,
        "failure_reason": failure_reason,
        "attempt_count": 0,
        "attempts": [],
        "delivery": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "status_code",
        "error",
        "expected_key",
        "expected_subcode",
        "expected_retry_after_ms",
        "expected_broker_subcode",
    ),
    [
        (
            503,
            {
                "code": "issuance_suspended",
                "class": "retryable",
                "subcode": "global_cap_reached",
                "retry_after_ms": 43200000,
                "message": "Daily managed issuance cap reached",
            },
            "qq_managed_auth.rate_limited",
            "rate_limited",
            43200000,
            "global_cap_reached",
        ),
        (
            409,
            {
                "code": "trial_not_eligible",
                "class": "retryable",
                "subcode": "qq_already_issuing",
                "retry_after_ms": 600000,
                "message": "QQ managed issuance is already in progress",
            },
            "qq_managed_auth.rate_limited",
            "rate_limited",
            600000,
            "qq_already_issuing",
        ),
        (
            409,
            {
                "code": "trial_not_eligible",
                "class": "terminal",
                "subcode": "qq_lifetime_used",
                "retry_after_ms": None,
                "message": "QQ subject has already used a managed trial",
            },
            "qq_managed_auth.lifetime_used",
            "lifetime_used",
            None,
            "qq_lifetime_used",
        ),
        (
            500,
            {
                "code": "internal_error",
                "class": "retryable",
                "subcode": "entitlement_reservation_failed",
                "retry_after_ms": None,
                "message": "Managed entitlement reservation failed",
            },
            "qq_managed_auth.broker_unavailable",
            "key_unavailable",
            None,
            "entitlement_reservation_failed",
        ),
    ],
)
async def test_http_qq_assert_precreation_rejections_clear_pending_operation(
    status_code: int,
    error: dict[str, object],
    expected_key: str,
    expected_subcode: str,
    expected_retry_after_ms: int | None,
    expected_broker_subcode: str,
) -> None:
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(status_code, json={"error": error})

    broker = HttpManagedOpenRouterBrokerClient(
        base_url="https://mock.invalid",
        transport=httpx.MockTransport(respond),
    )
    store = RecordingSecretStore()
    state = RecordingManagedState()
    try:
        result = await QqManagedAuthService(broker, store, state).authenticate(_request())
    finally:
        await broker.close()

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message.key == expected_key
    assert result.message.params.get("retry_after_ms") == expected_retry_after_ms
    assert result.diagnostics is not None
    assert result.diagnostics.retry_after_ms == expected_retry_after_ms
    assert result.diagnostics.fields["qq_failure_subcode"] == expected_subcode
    assert result.diagnostics.fields["broker_subcode"] == expected_broker_subcode
    assert result.diagnostics.fields["dispatch_certainty"] == "response_received"
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    assert OPENROUTER_MANAGED_QQ_API_KEY_SECRET not in store.values
    assert paths == ["/v1/auth/qq/assert"]
    _assert_no_raw_values(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "status_code",
        "error",
        "expected_key",
        "expected_retry_after_ms",
        "expected_broker_subcode",
    ),
    [
        (
            503,
            {
                "code": "issuance_suspended",
                "class": "retryable",
                "subcode": "global_cap_reached",
                "retry_after_ms": 43200000,
                "message": "Daily managed issuance cap reached",
            },
            "qq_managed_auth.rate_limited",
            43200000,
            "global_cap_reached",
        ),
        (
            409,
            {
                "code": "trial_not_eligible",
                "class": "retryable",
                "subcode": "qq_already_issuing",
                "retry_after_ms": 600000,
                "message": "QQ managed issuance is already in progress",
            },
            "qq_managed_auth.rate_limited",
            600000,
            "qq_already_issuing",
        ),
        (
            500,
            {
                "code": "internal_error",
                "class": "retryable",
                "subcode": "entitlement_reservation_failed",
                "retry_after_ms": None,
                "message": "Managed entitlement reservation failed",
            },
            "qq_managed_auth.broker_unavailable",
            None,
            "entitlement_reservation_failed",
        ),
    ],
)
async def test_http_qq_pending_resume_rejection_clears_pending_operation(
    status_code: int,
    error: dict[str, object],
    expected_key: str,
    expected_retry_after_ms: int | None,
    expected_broker_subcode: str,
) -> None:
    operation_id = SEEDED_OPERATION_ID
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        paths.append(path)
        if path == "/v1/providers/openrouter/managed-operation/status":
            return httpx.Response(
                200,
                json=_qq_operation_state_body(
                    operation_id=operation_id,
                    state="RETRY_READY",
                    client_action="retry_authorized",
                ),
            )
        if path == "/v1/providers/openrouter/managed-operation/resume":
            return httpx.Response(status_code, json={"error": error})
        raise AssertionError(f"unexpected path {path}")

    broker = HttpManagedOpenRouterBrokerClient(
        base_url="https://mock.invalid",
        transport=httpx.MockTransport(respond),
    )
    store = _seeded_operation_store()
    state = _seeded_operation_state()
    try:
        result = await QqManagedAuthService(broker, store, state).authenticate(_request())
    finally:
        await broker.close()

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message.key == expected_key
    assert result.message.params.get("retry_after_ms") == expected_retry_after_ms
    assert result.diagnostics is not None
    assert result.diagnostics.retry_after_ms == expected_retry_after_ms
    assert result.diagnostics.fields["qq_failure_subcode"] == (
        "key_unavailable" if expected_key.endswith("broker_unavailable") else "rate_limited"
    )
    assert result.diagnostics.fields["broker_subcode"] == expected_broker_subcode
    assert result.diagnostics.fields["phase"] == "remote_managed_operation_recovery"
    assert result.diagnostics.fields["managed_operation_id"] == SEEDED_OPERATION_ID
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    assert paths == [
        "/v1/providers/openrouter/managed-operation/status",
        "/v1/providers/openrouter/managed-operation/resume",
    ]
    _assert_no_raw_values(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation_state", "client_action"),
    [
        ("RETRY_READY", "retry_authorized"),
        ("AUTHENTICATED", "wait"),
        ("ISSUE_READY", "wait"),
    ],
)
async def test_http_qq_assert_operation_binding_body_enters_recovery_and_resumes_key(
    operation_state: str,
    client_action: str,
) -> None:
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        paths.append(path)
        payload = json.loads(request.content)
        if path == "/v1/auth/qq/assert":
            return httpx.Response(
                200,
                json=_qq_operation_state_body(
                    operation_id=payload["operation_id"],
                    installation_id=payload["installation_id"],
                    state=operation_state,
                    client_action=client_action,
                ),
            )
        if path == "/v1/providers/openrouter/managed-operation/status":
            return httpx.Response(
                200,
                json=_qq_operation_state_body(
                    operation_id=payload["operation_id"],
                    installation_id=payload["installation_id"],
                    state=operation_state,
                    client_action=client_action,
                ),
            )
        if path == "/v1/providers/openrouter/managed-operation/resume":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "status": "delivery_pending",
                    "qq_subject_ref": "ph-qq-subject-v1_subject",
                    "openrouter_api_key": RAW_MANAGED_KEY,
                    "managed_credential_ref": "managed-ref-qq",
                    "expires_at": "2099-07-07T00:15:00.000Z",
                    "delivery_ack_required": True,
                    "delivery_id": "delivery-qq-1",
                    "delivery_ack_token": "delivery-token-qq-1",
                    "delivery_ack_expires_at": "2099-07-07T00:15:00.000Z",
                },
            )
        if path == "/v1/providers/openrouter/managed-key-delivery/ack":
            return httpx.Response(200, json={"ok": True, "status": "acknowledged"})
        raise AssertionError(f"unexpected path {path}")

    broker = HttpManagedOpenRouterBrokerClient(
        base_url="https://mock.invalid",
        transport=httpx.MockTransport(respond),
    )
    store = RecordingSecretStore()
    state = RecordingManagedState()
    try:
        result = await QqManagedAuthService(broker, store, state).authenticate(_request())
    finally:
        await broker.close()

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert result.message.key == "qq_managed_auth.success"
    assert store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] == RAW_MANAGED_KEY
    assert state.active_managed_credential_ref == "managed-ref-qq"
    assert state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    assert paths == [
        "/v1/auth/qq/assert",
        "/v1/providers/openrouter/managed-operation/status",
        "/v1/providers/openrouter/managed-operation/resume",
        "/v1/providers/openrouter/managed-key-delivery/ack",
    ]
    _assert_no_raw_values(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation_state", "client_action"),
    [("AUTHENTICATED", "wait"), ("RETRY_READY", "retry_authorized")],
)
async def test_http_qq_assert_operation_binding_body_stalled_resume_clears_pending_as_conflict(
    operation_state: str,
    client_action: str,
) -> None:
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        paths.append(path)
        payload = json.loads(request.content)
        if path in {
            "/v1/auth/qq/assert",
            "/v1/providers/openrouter/managed-operation/status",
            "/v1/providers/openrouter/managed-operation/resume",
        }:
            return httpx.Response(
                200,
                json=_qq_operation_state_body(
                    operation_id=payload["operation_id"],
                    installation_id=payload["installation_id"],
                    state=operation_state,
                    client_action=client_action,
                ),
            )
        raise AssertionError(f"unexpected path {path}")

    broker = HttpManagedOpenRouterBrokerClient(
        base_url="https://mock.invalid",
        transport=httpx.MockTransport(respond),
    )
    store = RecordingSecretStore()
    state = RecordingManagedState()
    try:
        result = await QqManagedAuthService(broker, store, state).authenticate(_request())
    finally:
        await broker.close()

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message.key == "qq_managed_auth.rate_limited"
    assert result.diagnostics is not None
    assert result.diagnostics.fields["qq_failure_subcode"] == "rate_limited"
    assert result.diagnostics.fields["phase"] == "remote_managed_operation_recovery"
    assert result.diagnostics.fields["managed_operation_state"] == operation_state
    assert state.pending_managed_operation_id is None
    assert state.pending_managed_operation_source is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    assert paths == [
        "/v1/auth/qq/assert",
        "/v1/providers/openrouter/managed-operation/status",
        "/v1/providers/openrouter/managed-operation/resume",
    ]
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_qq_recovery_persist_failure_retains_cause_and_authority():
    state = _seeded_operation_state()
    state.fail_persist_calls = 1
    store = _seeded_operation_store()
    service, broker, _, _ = _service(
        _success_result(),
        store=store,
        state=state,
        status_results=[_operation_status_result("RECONCILING", "wait")],
    )

    result = await service.authenticate(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert result.diagnostics.fields["exception_class"] == "RuntimeError"
    assert state.pending_managed_operation_id == SEEDED_OPERATION_ID
    assert store.values["openrouter_managed_operation_resume_token"] == SEEDED_RESUME_TOKEN
    assert broker.requests == []
    _assert_no_raw_values(result)
