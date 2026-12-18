from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, dataclass, fields, is_dataclass
from typing import Any

import pytest

from puripuly_heart.app.ports import (
    broker_client,
    managed_identity_state,
    secret_store,
    settings_repository,
)
from puripuly_heart.app.services.managed.managed_auth_claims import (
    MANAGED_AUTH_CLAIM_SOURCE_DISCORD,
    MANAGED_AUTH_CLAIM_SOURCE_QQ,
    OPENROUTER_MANAGED_QQ_API_KEY_SECRET,
    OPENROUTER_MANAGED_USER_ID_SECRET,
    OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
    ManagedAuthClaimGuard,
)
from puripuly_heart.app.services.managed.managed_key_delivery_ack import (
    ManagedKeyDeliveryAckService,
)
from puripuly_heart.core import messages
from puripuly_heart.core.managed_credential import (
    ManagedCredentialBinding,
    credential_binding_secret,
)

SERVICE_MODULE = "puripuly_heart.app.services.managed.managed_connection_auth"
DISCORD_AUTH_PORT_MODULE = "puripuly_heart.app.ports.discord_auth"
LOCAL_IDENTITY_PORT_MODULE = "puripuly_heart.app.ports.managed_identity"

LOCAL_SECRET_KEY = "openrouter_managed_api_key"
RAW_MANAGED_CREDENTIAL = "mconn-order30-managed-credential-must-not-leak"
RAW_EXCEPTION_TEXT = "mconn-order30-raw-exception-text-must-not-leak"
RAW_BROKER_PAYLOAD = "mconn-order30-broker-payload-must-not-leak"

FORBIDDEN_RAW_VALUES = (
    RAW_MANAGED_CREDENTIAL,
    RAW_EXCEPTION_TEXT,
    RAW_BROKER_PAYLOAD,
)


class RecordingLocalIdentity:
    def __init__(
        self,
        result: Any,
        *,
        events: list[tuple[str, str]] | None = None,
        raise_on_preflight: bool = False,
    ) -> None:
        self.result = result
        self.events = events if events is not None else []
        self.raise_on_preflight = raise_on_preflight
        self.requests: list[Any] = []

    async def preflight_managed_identity(self, request: Any) -> Any:
        self.events.append(("identity_preflight", request.local_secret_key))
        self.requests.append(request)
        if self.raise_on_preflight:
            raise RuntimeError(RAW_EXCEPTION_TEXT)
        return self.result


class RecordingDiscordAuth:
    def __init__(
        self,
        result: Any,
        *,
        events: list[tuple[str, str]] | None = None,
        raise_on_start: bool = False,
    ) -> None:
        self.result = result
        self.events = events if events is not None else []
        self.raise_on_start = raise_on_start
        self.requests: list[Any] = []

    async def start_discord_auth(self, request: Any) -> Any:
        self.events.append(("discord_auth", request.correlation_id or ""))
        self.requests.append(request)
        if self.raise_on_start:
            raise RuntimeError(RAW_EXCEPTION_TEXT)
        return self.result


class RecordingBrokerClient:
    def __init__(
        self,
        result: broker_client.BrokerIssueResult | None,
        *,
        events: list[tuple[str, str]] | None = None,
        raise_on_issue: bool = False,
        ack_result: broker_client.ManagedKeyDeliveryAckResult | None = None,
        status_results: list[object] | None = None,
        resume_results: list[object] | None = None,
    ) -> None:
        self.result = result
        self.events = events if events is not None else []
        self.raise_on_issue = raise_on_issue
        self.ack_result = ack_result or broker_client.ManagedKeyDeliveryAckResult(
            succeeded=True,
            status="acknowledged",
        )
        self.status_results = list(status_results) if status_results is not None else None
        self.resume_results = list(resume_results) if resume_results is not None else None
        self.requests: list[broker_client.BrokerIssueRequest] = []
        self.ack_requests: list[broker_client.ManagedKeyDeliveryAckRequest] = []
        self.status_requests: list[broker_client.ManagedOperationStatusRequest] = []
        self.resume_requests: list[broker_client.ManagedOperationResumeRequest] = []

    async def issue_managed_connection(
        self,
        request: broker_client.BrokerIssueRequest,
    ) -> broker_client.BrokerIssueResult:
        self.events.append(("broker_issue", request.discord_user_id))
        self.requests.append(request)
        if self.raise_on_issue:
            raise RuntimeError(RAW_EXCEPTION_TEXT)
        if self.result is None:
            pytest.fail("RecordingBrokerClient requires a configured result")
        return self.result

    async def acknowledge_managed_key_delivery(
        self,
        request: broker_client.ManagedKeyDeliveryAckRequest,
    ) -> broker_client.ManagedKeyDeliveryAckResult:
        self.events.append(("delivery_ack", request.delivery_id))
        self.ack_requests.append(request)
        return self.ack_result

    async def get_managed_operation_status(
        self,
        request: broker_client.ManagedOperationStatusRequest,
    ) -> broker_client.ManagedOperationStatusResult:
        self.events.append(("operation_status", request.operation_id))
        self.status_requests.append(request)
        if self.status_results is None:
            raise RuntimeError(RAW_EXCEPTION_TEXT)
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
        self.events.append(("operation_resume", request.operation_id))
        self.resume_requests.append(request)
        if self.resume_results is None:
            raise RuntimeError(RAW_EXCEPTION_TEXT)
        if not self.resume_results:
            pytest.fail("RecordingBrokerClient exhausted scripted resume results")
        outcome = self.resume_results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class RecordingSecretStore:
    def __init__(
        self,
        *,
        events: list[tuple[str, str]] | None = None,
        write_succeeds: bool = True,
        raise_on_set: bool = False,
        clear_succeeds: bool = True,
        fail_set_keys: set[str] | None = None,
        raise_set_keys: set[str] | None = None,
    ) -> None:
        self.events = events if events is not None else []
        self.write_succeeds = write_succeeds
        self.raise_on_set = raise_on_set
        self.clear_succeeds = clear_succeeds
        self.fail_set_keys = fail_set_keys or set()
        self.raise_set_keys = raise_set_keys or set()
        self.values: dict[str, str] = {}
        self.set_calls: list[tuple[str, str]] = []

    async def get_secret(self, key: str) -> secret_store.SecretReadResult:
        return secret_store.SecretReadResult(
            key=key,
            value=self.values.get(key),
            revision="secret-current" if key in self.values else None,
            message=None,
            diagnostics=None,
        )

    async def set_secret(self, key: str, value: str) -> secret_store.SecretWriteResult:
        self.events.append(("set_secret", key))
        self.set_calls.append((key, value))
        if self.raise_on_set or key in self.raise_set_keys:
            raise RuntimeError(RAW_EXCEPTION_TEXT)
        succeeded = self.write_succeeds and key not in self.fail_set_keys
        if succeeded:
            self.values[key] = value
        return secret_store.SecretWriteResult(
            succeeded=succeeded,
            key=key,
            revision="secret-r2" if succeeded else None,
            message=None,
            diagnostics=(None if succeeded else _unsafe_diagnostics("secret_store")),
        )

    async def clear_secret(self, key: str) -> secret_store.SecretWriteResult:
        self.events.append(("clear_secret", key))
        if self.clear_succeeds:
            self.values.pop(key, None)
        return secret_store.SecretWriteResult(
            succeeded=self.clear_succeeds,
            key=key,
            revision="secret-cleared" if self.clear_succeeds else None,
            message=None,
            diagnostics=(None if self.clear_succeeds else _safe_diagnostics("secret_clear_failed")),
        )

    async def snapshot_secret(self, key: str) -> secret_store.SecretSnapshot:
        value = self.values.get(key)
        return secret_store.SecretSnapshot(
            key=key,
            value=value,
            revision="secret-current" if value is not None else None,
            existed=value is not None,
        )

    async def restore_secret(
        self,
        snapshot: secret_store.SecretSnapshot,
    ) -> secret_store.SecretWriteResult:
        self.events.append(("restore_secret", snapshot.key))
        if snapshot.existed:
            assert snapshot.value is not None
            self.values[snapshot.key] = snapshot.value
        else:
            self.values.pop(snapshot.key, None)
        return secret_store.SecretWriteResult(
            succeeded=True,
            key=snapshot.key,
            revision="secret-restored",
            message=None,
            diagnostics=None,
        )


class RecordingSettingsRepository:
    def __init__(
        self,
        result: settings_repository.SettingsCommitResult | None,
        *,
        events: list[tuple[str, str]] | None = None,
        raise_on_save: bool = False,
        results: list[settings_repository.SettingsCommitResult] | None = None,
    ) -> None:
        self.result = result
        self.results = list(results or [])
        self.events = events if events is not None else []
        self.raise_on_save = raise_on_save
        self.saved_requests: list[settings_repository.SettingsCommitRequest] = []

    async def load(self) -> settings_repository.SettingsSnapshot:
        raise AssertionError("ManagedConnectionAuthService should not load settings")

    async def save(
        self,
        request: settings_repository.SettingsCommitRequest,
    ) -> settings_repository.SettingsCommitResult:
        self.events.append(("save_settings", request.reason or ""))
        self.saved_requests.append(request)
        if self.raise_on_save:
            raise RuntimeError(RAW_EXCEPTION_TEXT)
        if self.results:
            return self.results.pop(0)
        if self.result is None:
            pytest.fail("RecordingSettingsRepository requires a configured result")
        return self.result


@dataclass
class RecordingManagedState:
    installation_id: str = "identity-r1"
    release_token: str | None = None
    release_token_expires_at: str | None = None
    verified_hardware_hash: str | None = None
    verified_hardware_hash_salt_version: int | None = None
    active_managed_credential_ref: str | None = None
    founder_letter_seen_credential_ref: str | None = None
    active_managed_expires_at: str | None = None
    local_managed_claim_sources: tuple[str, ...] = ()
    pending_delivery_ack_source: str | None = None
    pending_delivery_ack_delivery_id: str | None = None
    pending_delivery_ack_managed_credential_ref: str | None = None
    pending_delivery_ack_expires_at: str | None = None
    pending_managed_operation_id: str | None = None
    pending_managed_operation_source: str | None = None
    pending_managed_operation_installation_id: str | None = None
    pending_managed_operation_state: str | None = None
    persist_calls: int = 0

    def persist(self) -> None:
        self.persist_calls += 1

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


def _service_module() -> Any:
    return importlib.import_module(SERVICE_MODULE)


def _discord_auth_module() -> Any:
    return importlib.import_module(DISCORD_AUTH_PORT_MODULE)


def _managed_identity_module() -> Any:
    return importlib.import_module(LOCAL_IDENTITY_PORT_MODULE)


def _service(
    *,
    identity: RecordingLocalIdentity,
    discord: RecordingDiscordAuth,
    broker: RecordingBrokerClient,
    store: RecordingSecretStore,
    repository: RecordingSettingsRepository,
    claim_guard: ManagedAuthClaimGuard | None = None,
    delivery_ack_service: ManagedKeyDeliveryAckService | None = None,
    managed_state: RecordingManagedState | None = None,
) -> Any:
    auth = _service_module()
    state = managed_state
    if state is None and delivery_ack_service is not None:
        state = delivery_ack_service.managed_state
    if state is None and claim_guard is not None:
        state = claim_guard.managed_state
    if state is None:
        state = RecordingManagedState()
    return auth.ManagedConnectionAuthService(
        local_identity=identity,
        discord_auth=discord,
        broker_client=broker,
        secret_store=store,
        settings_repository=repository,
        claim_guard=claim_guard,
        delivery_ack_service=delivery_ack_service
        or ManagedKeyDeliveryAckService(
            broker,
            store,
            state,
        ),
        managed_state=state,
    )


def _request(
    settings_values: Mapping[str, object] | None = None,
    max_status_polls: int | None = 5,
    status_poll_interval_ms: int | None = 0,
) -> Any:
    auth = _service_module()
    request = auth.ManagedConnectionAuthRequest(
        local_secret_key=LOCAL_SECRET_KEY,
        settings_values=settings_values
        or {
            "intent": {
                "translation": {
                    "connection": "managed",
                    "model": "gemma4",
                }
            },
            "state": {
                "managed_connection": {
                    "active_managed_credential_ref": "hash_123",
                }
            },
        },
        expected_settings_revision="settings-r1",
        reason="managed_connection_auth",
        correlation_id="corr-managed-auth",
        broker_metadata={"surface": "settings_dialog", "flow": "managed_connection_auth"},
        max_status_polls=max_status_polls,
        status_poll_interval_ms=status_poll_interval_ms,
    )
    _assert_no_raw_values(request, label="ManagedConnectionAuthRequest")
    return request


def _identity_success() -> Any:
    managed_identity = _managed_identity_module()
    return managed_identity.ManagedIdentityPreflightResult(
        succeeded=True,
        local_public_key="local-public-key-1",
        local_identity_revision="identity-r1",
        message=None,
        diagnostics=None,
    )


def _identity_failure() -> Any:
    managed_identity = _managed_identity_module()
    return managed_identity.ManagedIdentityPreflightResult(
        succeeded=False,
        local_public_key=None,
        local_identity_revision=None,
        message=None,
        diagnostics=_safe_diagnostics("local_identity_failed"),
    )


def _discord_success() -> Any:
    discord_auth = _discord_auth_module()
    return discord_auth.DiscordAuthResult(
        succeeded=True,
        discord_user_id="discord-user-1",
        message=None,
        diagnostics=None,
    )


def _discord_oauth_material_success() -> Any:
    discord_auth = _discord_auth_module()
    return discord_auth.DiscordAuthResult(
        succeeded=True,
        discord_user_id=None,
        message=None,
        diagnostics=None,
        authorization_code="discord-code-1",
        oauth_state="discord-state-1",
        redirect_uri="http://127.0.0.1:62187/discord/callback",
        issue_nonce="issue-nonce-1",
        hardware_hash="hardware-hash-1",
        hardware_hash_salt_version=7,
    )


def _discord_failure() -> Any:
    discord_auth = _discord_auth_module()
    return discord_auth.DiscordAuthResult(
        succeeded=False,
        discord_user_id=None,
        message=None,
        diagnostics=_safe_diagnostics("discord_auth_failed"),
    )


def _broker_success(
    *,
    openrouter_user_id: str | None = None,
    delivery_ack: broker_client.ManagedKeyDeliveryAckMetadata | None = None,
    managed_credential_ref: str | None = None,
    expires_at: str | None = None,
) -> broker_client.BrokerIssueResult:
    if delivery_ack is None:
        delivery_ack = _delivery_ack_metadata()
    return broker_client.BrokerIssueResult(
        succeeded=True,
        broker_connection_id="broker-conn-1",
        managed_secret_key=RAW_MANAGED_CREDENTIAL,
        remote_key_revision="remote-r1",
        message=None,
        diagnostics=None,
        managed_credential_ref=(
            managed_credential_ref
            or (delivery_ack.managed_credential_ref if delivery_ack is not None else None)
        ),
        expires_at=expires_at,
        openrouter_user_id=openrouter_user_id,
        delivery_ack=delivery_ack,
    )


def _delivery_ack_metadata() -> broker_client.ManagedKeyDeliveryAckMetadata:
    return broker_client.ManagedKeyDeliveryAckMetadata(
        source="discord",
        delivery_id="delivery-discord-1",
        managed_credential_ref="managed-ref-discord-1",
        expires_at="2099-07-07T00:15:00.000Z",
        delivery_ack_token="delivery-token-discord-1",
    )


def _broker_failure() -> broker_client.BrokerIssueResult:
    return broker_client.BrokerIssueResult(
        succeeded=False,
        broker_connection_id="broker-conn-failed",
        managed_secret_key=RAW_MANAGED_CREDENTIAL,
        remote_key_revision="remote-failed",
        message=None,
        diagnostics=_unsafe_diagnostics("broker_issue_failed"),
    )


def _commit_success() -> settings_repository.SettingsCommitResult:
    return settings_repository.SettingsCommitResult(
        succeeded=True,
        snapshot=settings_repository.SettingsSnapshot(
            values={"intent": {"translation": {"connection": "managed"}}},
            revision="settings-r2",
        ),
        message=None,
        diagnostics=None,
    )


def _commit_failure() -> settings_repository.SettingsCommitResult:
    return settings_repository.SettingsCommitResult(
        succeeded=False,
        snapshot=None,
        message=None,
        diagnostics=_unsafe_diagnostics("settings_commit_failed"),
    )


def _safe_diagnostics(code: str) -> messages.ErrorDiagnostics:
    return messages.ErrorDiagnostics(
        component="test_double",
        operation="test_operation",
        code=code,
        category=messages.DIAGNOSTIC_CATEGORY_TRANSACTION,
        visibility=messages.DIAGNOSTIC_VISIBILITY_BASIC,
        content_policy=messages.CONTENT_POLICY_METADATA_ONLY,
        status_code=None,
        retry_after_ms=None,
        fields={"phase": "test"},
    )


def _unsafe_diagnostics(code: str) -> messages.ErrorDiagnostics:
    return messages.ErrorDiagnostics(
        component="test_double",
        operation="test_operation",
        code=code,
        category=messages.DIAGNOSTIC_CATEGORY_TRANSACTION,
        visibility=messages.DIAGNOSTIC_VISIBILITY_BASIC,
        content_policy=messages.CONTENT_POLICY_METADATA_ONLY,
        status_code=None,
        retry_after_ms=None,
        fields={"payload": RAW_BROKER_PAYLOAD, "phase": "test"},
    )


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


def _assert_no_raw_values(value: object, *, label: str = "value") -> None:
    rendered = repr(value)
    for index, raw in enumerate(FORBIDDEN_RAW_VALUES, start=1):
        if raw in rendered:
            pytest.fail(f"{label} repr exposed forbidden raw sentinel #{index}")


def _only_item(items: list[Any], *, label: str) -> Any:
    if len(items) != 1:
        pytest.fail(f"{label} count mismatch: actual={len(items)}, expected=1")
    return items[0]


def _assert_no_items(items: list[Any], *, label: str) -> None:
    if items:
        pytest.fail(f"{label} count mismatch: actual={len(items)}, expected=0")


def _assert_pre_broker_unsafe_settings_rejection(
    *,
    result: messages.TransactionResult,
    events: list[tuple[str, str]],
    identity: RecordingLocalIdentity,
    discord: RecordingDiscordAuth,
    broker: RecordingBrokerClient,
    store: RecordingSecretStore,
    repository: RecordingSettingsRepository,
) -> None:
    _assert_no_raw_values(result, label="pre-broker unsafe settings result")
    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert events == []
    _assert_no_items(identity.requests, label="identity preflight requests")
    _assert_no_items(discord.requests, label="discord auth requests")
    _assert_no_items(broker.requests, label="broker issue requests")
    _assert_no_items(store.set_calls, label="secret writes")
    _assert_no_items(repository.saved_requests, label="settings saves")
    assert result.diagnostics is not None
    assert result.diagnostics.component == "managed_connection_auth"
    assert result.diagnostics.operation == "validate_settings_values"
    assert result.diagnostics.code == "unsafe_settings_values"
    assert result.diagnostics.content_policy == messages.CONTENT_POLICY_METADATA_ONLY
    assert result.diagnostics.fields["phase"] == "validate_settings_values"
    assert result.diagnostics.fields["remote_active"] is False
    assert result.diagnostics.fields["settings_values_accepted"] is False


def _assert_remote_active_unsafe_settings_rejection(
    *,
    result: messages.TransactionResult,
    events: list[tuple[str, str]],
    store: RecordingSecretStore,
    repository: RecordingSettingsRepository,
) -> None:
    _assert_no_raw_values(result, label="remote-active unsafe settings result")
    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert events == [
        ("identity_preflight", LOCAL_SECRET_KEY),
        ("discord_auth", "corr-managed-auth"),
        ("set_secret", "openrouter_managed_operation_resume_token"),
        ("broker_issue", "discord-user-1"),
    ]
    assert all(key != LOCAL_SECRET_KEY for key, _value in store.set_calls)
    _assert_no_items(repository.saved_requests, label="settings saves")
    assert LOCAL_SECRET_KEY not in store.values
    assert result.diagnostics is not None
    assert result.diagnostics.component == "managed_connection_auth"
    assert result.diagnostics.operation == "validate_settings_values"
    assert result.diagnostics.code == "remote_active_unsafe_settings_values"
    assert result.diagnostics.content_policy == messages.CONTENT_POLICY_METADATA_ONLY
    assert result.diagnostics.fields["phase"] == "validate_settings_values_after_broker"
    assert result.diagnostics.fields["remote_active"] is True
    assert result.diagnostics.fields["settings_values_accepted"] is False
    assert result.diagnostics.fields["secret_write_succeeded"] is False
    assert result.diagnostics.fields["settings_commit_succeeded"] is False
    assert "broker_connection_id" not in result.diagnostics.fields
    assert "remote_key_revision" not in result.diagnostics.fields


def test_request_and_port_dtos_are_frozen_slotted_and_repr_safe() -> None:
    auth = _service_module()
    discord_auth = _discord_auth_module()
    managed_identity = _managed_identity_module()
    settings_values = {"nested": {"aliases": ["managed"], "enabled": True}}
    metadata = {"surface": "settings_dialog"}

    request = auth.ManagedConnectionAuthRequest(
        local_secret_key=LOCAL_SECRET_KEY,
        settings_values=settings_values,
        expected_settings_revision="settings-r1",
        reason="managed_connection_auth",
        correlation_id="corr-managed-auth",
        broker_metadata=metadata,
    )
    identity_request = managed_identity.ManagedIdentityPreflightRequest(
        local_secret_key=LOCAL_SECRET_KEY,
        correlation_id="corr-managed-auth",
        metadata=metadata,
    )
    discord_request = discord_auth.DiscordAuthRequest(
        correlation_id="corr-managed-auth",
        metadata=metadata,
    )
    broker_result = _broker_success()

    for dto in (request, identity_request, discord_request, broker_result):
        assert is_dataclass(dto)
        assert not hasattr(dto, "__dict__")
        _assert_no_raw_values(dto, label=type(dto).__name__)

    with pytest.raises(FrozenInstanceError):
        request.reason = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        request.settings_values["nested"] = {}  # type: ignore[index]
    nested = request.settings_values["nested"]
    assert isinstance(nested, Mapping)
    with pytest.raises(TypeError):
        nested["enabled"] = False  # type: ignore[index]

    settings_values["nested"]["aliases"].append("mutated")
    assert request.settings_values["nested"]["aliases"] == ("managed",)  # type: ignore[index]
    with pytest.raises(TypeError):
        identity_request.metadata["surface"] = "other"  # type: ignore[index]
    with pytest.raises(TypeError):
        discord_request.metadata["surface"] = "other"  # type: ignore[index]
    assert "managed_secret_key" in {field.name for field in fields(broker_result)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsafe_path",
    (
        "credentials.api_key",
        "credentials.credential_value",
        "credentials.privateKey",
    ),
)
async def test_secret_bearing_settings_path_is_rejected_before_side_effects(
    unsafe_path: str,
) -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(
        _request(
            {
                "connection": "managed",
                unsafe_path: "configured-by-caller-bug",
            }
        )
    )

    _assert_pre_broker_unsafe_settings_rejection(
        result=result,
        events=events,
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings_values",
    (
        {
            "connection": "managed",
            f"credentials.{RAW_MANAGED_CREDENTIAL}.debug": "safe-value",
        },
        {
            "connection": "managed",
            "credentials.debug": {"nested": ["safe", (f"prefix:{RAW_MANAGED_CREDENTIAL}:suffix",)]},
        },
    ),
    ids=("raw-secret-in-key", "raw-secret-in-nested-value"),
)
async def test_broker_secret_in_settings_is_rejected_before_local_commit(
    settings_values: Mapping[str, object],
) -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request(settings_values))

    _assert_remote_active_unsafe_settings_rejection(
        result=result,
        events=events,
        store=store,
        repository=repository,
    )


@pytest.mark.asyncio
async def test_success_preflights_identity_then_discord_auth_then_broker_issue_and_local_commit() -> (
    None
):
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    _assert_no_raw_values(result, label="managed auth success result")
    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    discord_request = _only_item(discord.requests, label="discord auth requests")
    assert discord_request.metadata["flow"] == "managed_connection_auth"

    broker_request = _only_item(broker.requests, label="broker issue requests")
    assert broker_request.discord_user_id == "discord-user-1"
    assert broker_request.local_public_key == "local-public-key-1"
    assert broker_request.local_identity_revision == "identity-r1"
    assert broker_request.metadata["flow"] == "managed_connection_auth"
    with pytest.raises(TypeError):
        broker_request.metadata["flow"] = "other"  # type: ignore[index]

    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    saved_request = _only_item(repository.saved_requests, label="settings saves")
    _assert_no_raw_values(saved_request, label="settings commit request")
    assert saved_request.expected_revision == "settings-r1"
    assert saved_request.reason == "managed_connection_auth"


@pytest.mark.asyncio
async def test_success_commits_broker_entitlement() -> None:
    broker = RecordingBrokerClient(
        _broker_success(
            managed_credential_ref="managed-ref-discord-1",
            expires_at="2026-11-24T00:00:00.000Z",
            delivery_ack=_delivery_ack_metadata(),
        )
    )
    repository = RecordingSettingsRepository(_commit_success())
    state = RecordingManagedState()

    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=RecordingSecretStore(),
        repository=repository,
        managed_state=state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert repository.saved_requests
    assert state.active_managed_credential_ref == "managed-ref-discord-1"
    assert state.active_managed_expires_at == "2026-11-24T00:00:00.000Z"
    assert state.pending_delivery_ack_source is None
    assert state.pending_managed_operation_id is None
    for saved_request in repository.saved_requests:
        saved = saved_request.values["state"]["managed_connection"]  # type: ignore[index]
        assert saved["active_managed_credential_ref"] == "managed-ref-discord-1"
        assert saved["active_managed_expires_at"] == "2026-11-24T00:00:00.000Z"


@pytest.mark.asyncio
async def test_delivery_ack_pending_metadata_persists_before_ack_and_clears_after_success() -> None:
    events: list[tuple[str, str]] = []
    metadata = _delivery_ack_metadata()
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(delivery_ack=metadata), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)
    state = RecordingManagedState()
    original_ack = broker.acknowledge_managed_key_delivery

    async def acknowledge(request):
        binding = ManagedCredentialBinding.decode(
            store.values[credential_binding_secret("discord")]
        )
        assert binding is not None
        assert binding.matches(
            credential=store.values[LOCAL_SECRET_KEY],
            source="discord",
            installation_id=state.installation_id,
            operation_id=state.pending_managed_operation_id,
            delivery_id=metadata.delivery_id,
            managed_credential_ref=metadata.managed_credential_ref,
        )
        assert state.pending_delivery_ack_delivery_id == metadata.delivery_id
        assert store.values["openrouter_managed_delivery_ack_token"] == metadata.delivery_ack_token
        pending = repository.saved_requests[-1].values["state"]["managed_connection"]
        assert pending["pending_delivery_ack_delivery_id"] == metadata.delivery_id
        return await original_ack(request)

    broker.acknowledge_managed_key_delivery = acknowledge

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert len(broker.ack_requests) == 1
    assert repository.saved_requests
    for saved in repository.saved_requests:
        _assert_no_raw_values(saved.values)
        assert "delivery_ack_token" not in repr(saved.values)
    assert state.pending_delivery_ack_source is None
    assert state.pending_managed_operation_id is None
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    assert broker.ack_requests[0].delivery_id == metadata.delivery_id
    assert "delivery-token-discord-1" not in repr(broker.ack_requests[0])
    assert "delivery-token-discord-1" not in store.values.values()


@pytest.mark.asyncio
async def test_discord_auth_recovers_pending_ack_before_identity_or_oauth() -> None:
    events: list[tuple[str, str]] = []
    metadata = _delivery_ack_metadata()
    managed_state = RecordingManagedState(
        active_managed_credential_ref=metadata.managed_credential_ref,
        pending_delivery_ack_source="discord",
        pending_delivery_ack_delivery_id=metadata.delivery_id,
        pending_delivery_ack_managed_credential_ref=metadata.managed_credential_ref,
        pending_delivery_ack_expires_at=metadata.expires_at,
    )
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(
        None,
        events=events,
        ack_result=broker_client.ManagedKeyDeliveryAckResult(
            succeeded=True,
            status="already_acknowledged",
        ),
    )
    store = RecordingSecretStore(events=events)
    store.values[LOCAL_SECRET_KEY] = RAW_MANAGED_CREDENTIAL
    store.values["openrouter_managed_delivery_ack_token"] = metadata.delivery_ack_token
    store.values[credential_binding_secret("discord")] = ManagedCredentialBinding.create(
        source="discord",
        installation_id=managed_state.installation_id,
        operation_id="delivered-op",
        delivery_id=metadata.delivery_id,
        managed_credential_ref=metadata.managed_credential_ref,
        credential=RAW_MANAGED_CREDENTIAL,
    ).encode()
    repository = RecordingSettingsRepository(None, events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        claim_guard=ManagedAuthClaimGuard(managed_state, store),
        delivery_ack_service=ManagedKeyDeliveryAckService(
            broker,
            store,
            managed_state,
        ),
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert result.diagnostics is not None
    assert result.diagnostics.code == "delivery_ack_recovered"
    assert identity.requests == []
    assert discord.requests == []
    assert broker.requests == []
    assert broker.ack_requests[0].delivery_id == metadata.delivery_id
    assert repository.saved_requests == []
    assert managed_state.pending_delivery_ack_source is None
    assert managed_state.local_managed_claim_sources == (MANAGED_AUTH_CLAIM_SOURCE_DISCORD,)
    assert "openrouter_managed_delivery_ack_token" not in store.values
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    _assert_no_raw_values(result, label="managed ACK recovery result")


@pytest.mark.asyncio
async def test_discord_auth_does_not_ack_or_restart_oauth_without_local_managed_key() -> None:
    metadata = _delivery_ack_metadata()
    managed_state = RecordingManagedState(
        pending_delivery_ack_source="discord",
        pending_delivery_ack_delivery_id=metadata.delivery_id,
        pending_delivery_ack_managed_credential_ref=metadata.managed_credential_ref,
        pending_delivery_ack_expires_at=metadata.expires_at,
    )
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(_broker_success())
    store = RecordingSecretStore()
    store.values["openrouter_managed_delivery_ack_token"] = metadata.delivery_ack_token
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        delivery_ack_service=ManagedKeyDeliveryAckService(
            broker,
            store,
            managed_state,
        ),
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.diagnostics is not None
    assert result.diagnostics.code == "delivery_ack_managed_secret_missing"
    assert identity.requests == []
    assert discord.requests == []
    assert broker.requests == []
    assert broker.ack_requests == []
    assert repository.saved_requests == []
    _assert_no_raw_values(result, label="managed ACK recovery failure result")


@pytest.mark.asyncio
async def test_delivery_ack_token_store_failure_does_not_persist_pending_metadata() -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(
        _broker_success(delivery_ack=_delivery_ack_metadata()),
        events=events,
    )
    store = RecordingSecretStore(
        events=events,
        fail_set_keys={"openrouter_managed_delivery_ack_token"},
    )
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert repository.saved_requests == []
    assert broker.ack_requests == []
    assert result.diagnostics is not None
    _assert_no_raw_values(result)
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    binding = ManagedCredentialBinding.decode(store.values[credential_binding_secret("discord")])
    assert binding is not None
    assert binding.matches(
        credential=RAW_MANAGED_CREDENTIAL,
        source="discord",
        installation_id="identity-r1",
        operation_id=broker.requests[0].operation_id,
        delivery_id="delivery-discord-1",
        managed_credential_ref="managed-ref-discord-1",
    )


@pytest.mark.asyncio
async def test_delivery_ack_metadata_commit_failure_retains_exact_key_without_ack() -> None:
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(_broker_success(delivery_ack=_delivery_ack_metadata()))
    store = RecordingSecretStore()
    repository = RecordingSettingsRepository(_commit_failure())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    binding = ManagedCredentialBinding.decode(store.values[credential_binding_secret("discord")])
    assert binding is not None
    assert binding.matches(
        credential=RAW_MANAGED_CREDENTIAL,
        source="discord",
        installation_id="identity-r1",
        operation_id=broker.requests[0].operation_id,
        delivery_id="delivery-discord-1",
        managed_credential_ref="managed-ref-discord-1",
    )
    assert broker.ack_requests == []
    assert len(repository.saved_requests) == 1


@pytest.mark.asyncio
async def test_delivery_ack_token_clear_failure_keeps_pending_metadata_for_retry() -> None:
    metadata = _delivery_ack_metadata()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(_broker_success(delivery_ack=metadata))
    store = RecordingSecretStore(clear_succeeds=False)
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert len(repository.saved_requests) == 1
    pending = repository.saved_requests[-1].values["state"]["managed_connection"]  # type: ignore[index]
    assert pending["pending_delivery_ack_delivery_id"] == metadata.delivery_id
    assert store.values["openrouter_managed_delivery_ack_token"] == metadata.delivery_ack_token


@pytest.mark.asyncio
async def test_delivery_ack_clear_persist_failure_restores_authority_then_retry_succeeds() -> None:
    metadata = _delivery_ack_metadata()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(_broker_success(delivery_ack=metadata))
    store = RecordingSecretStore()
    repository = RecordingSettingsRepository(_commit_success())

    class State(RecordingManagedState):
        fail_clear = True

        def persist(self) -> None:
            if (
                self.fail_clear
                and self.pending_delivery_ack_source is None
                and self.active_managed_credential_ref == metadata.managed_credential_ref
            ):
                raise RuntimeError(RAW_EXCEPTION_TEXT)
            super().persist()

    state = State()

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert state.pending_delivery_ack_delivery_id == metadata.delivery_id
    assert state.pending_managed_operation_id == broker.requests[0].operation_id
    assert store.values["openrouter_managed_delivery_ack_token"] == metadata.delivery_ack_token
    assert state.local_managed_claim_sources == ()
    state.fail_clear = False

    retried = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=state,
    ).authorize(_request())

    assert retried.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert state.pending_delivery_ack_source is None
    assert state.pending_managed_operation_id is None
    assert "openrouter_managed_delivery_ack_token" not in store.values
    assert len(broker.requests) == 1
    assert len(broker.ack_requests) == 2


@pytest.mark.asyncio
async def test_delivery_ack_token_clear_and_metadata_restore_failure_is_not_ignored() -> None:
    metadata = _delivery_ack_metadata()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(_broker_success(delivery_ack=metadata))
    store = RecordingSecretStore(clear_succeeds=False)
    repository = RecordingSettingsRepository(
        None,
        results=[_commit_success(), _commit_success(), _commit_failure()],
    )

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert len(repository.saved_requests) == 1


@pytest.mark.asyncio
async def test_success_records_and_persists_discord_claim_after_settings_commit() -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)
    managed_state = RecordingManagedState()
    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        claim_guard=ManagedAuthClaimGuard(managed_state, store),
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert managed_state.local_managed_claim_sources == (MANAGED_AUTH_CLAIM_SOURCE_DISCORD,)
    assert managed_state.pending_managed_operation_id is None
    assert events[-1] == ("clear_secret", "openrouter_managed_operation_resume_token")


@pytest.mark.asyncio
async def test_success_stores_managed_openrouter_user_identifier_cache() -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(
        _broker_success(openrouter_user_id=" openrouter-user-1 "),
        events=events,
    )
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert store.values[OPENROUTER_MANAGED_USER_ID_SECRET] == "openrouter-user-1"
    assert store.values[OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET] == "identity-r1"
    assert (
        OPENROUTER_MANAGED_USER_ID_SECRET,
        "openrouter-user-1",
    ) in store.set_calls
    assert (
        OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
        "identity-r1",
    ) in store.set_calls


@pytest.mark.asyncio
async def test_success_accepts_discord_oauth_issue_material_without_user_id() -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_oauth_material_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    broker_request = _only_item(broker.requests, label="broker issue requests")
    assert broker_request.discord_user_id is None
    assert broker_request.authorization_code == "discord-code-1"
    assert broker_request.oauth_state == "discord-state-1"
    assert broker_request.redirect_uri == "http://127.0.0.1:62187/discord/callback"
    assert broker_request.issue_nonce == "issue-nonce-1"
    assert broker_request.hardware_hash == "hardware-hash-1"
    assert broker_request.hardware_hash_salt_version == 7


@pytest.mark.asyncio
async def test_discord_managed_auth_claim_preflight_blocks_existing_qq_claim() -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    store.values[OPENROUTER_MANAGED_QQ_API_KEY_SECRET] = "existing-qq-key"
    repository = RecordingSettingsRepository(_commit_success(), events=events)
    managed_state = RecordingManagedState()

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        claim_guard=ManagedAuthClaimGuard(managed_state, store),
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "discord_auth.error.already_claimed_qq"
    assert managed_state.local_managed_claim_sources == (MANAGED_AUTH_CLAIM_SOURCE_QQ,)
    assert managed_state.persist_calls == 1
    assert events == []
    _assert_no_items(identity.requests, label="identity preflight requests")
    _assert_no_items(discord.requests, label="discord auth requests")
    _assert_no_items(broker.requests, label="broker issue requests")
    _assert_no_items(store.set_calls, label="secret writes")
    _assert_no_items(repository.saved_requests, label="settings saves")


@pytest.mark.asyncio
async def test_local_identity_preflight_failure_short_circuits_remote_and_local_commit() -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_failure(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    _assert_no_raw_values(result, label="preflight failure result")
    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert events == [("identity_preflight", LOCAL_SECRET_KEY)]
    _assert_no_items(discord.requests, label="discord auth requests")
    _assert_no_items(broker.requests, label="broker issue requests")
    _assert_no_items(store.set_calls, label="secret writes")
    _assert_no_items(repository.saved_requests, label="settings saves")
    assert result.diagnostics is not None
    assert result.diagnostics.component == "managed_connection_auth"
    assert result.diagnostics.operation == "preflight_managed_identity"
    assert result.diagnostics.code == "local_identity_preflight_failed"
    assert result.diagnostics.content_policy == messages.CONTENT_POLICY_METADATA_ONLY


@pytest.mark.asyncio
async def test_discord_auth_failure_short_circuits_broker_and_local_commit() -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_failure(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
    ).authorize(_request())

    _assert_no_raw_values(result, label="discord auth failure result")
    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert events == [
        ("identity_preflight", LOCAL_SECRET_KEY),
        ("discord_auth", "corr-managed-auth"),
    ]
    _assert_no_items(broker.requests, label="broker issue requests")
    _assert_no_items(store.set_calls, label="secret writes")
    _assert_no_items(repository.saved_requests, label="settings saves")
    assert result.diagnostics is not None
    assert result.diagnostics.operation == "start_discord_auth"
    assert result.diagnostics.code == "discord_auth_failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("broker_result", "raise_on_issue", "expected_code", "expected_status"),
    (
        (
            _broker_failure(),
            False,
            "broker_issue_failed",
            messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED,
        ),
        (
            None,
            True,
            "managed_operation_recovery_pending",
            messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING,
        ),
    ),
)
async def test_broker_issue_failure_short_circuits_secret_and_settings_commit(
    broker_result: broker_client.BrokerIssueResult | None,
    raise_on_issue: bool,
    expected_code: str,
    expected_status: str,
) -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(
        broker_result,
        events=events,
        raise_on_issue=raise_on_issue,
    )
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(_commit_success(), events=events)
    managed_state = RecordingManagedState()

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())

    _assert_no_raw_values(result, label="broker failure result")
    assert result.status == expected_status
    if not raise_on_issue:
        assert events[:4] == [
            ("identity_preflight", LOCAL_SECRET_KEY),
            ("discord_auth", "corr-managed-auth"),
            ("set_secret", "openrouter_managed_operation_resume_token"),
            ("broker_issue", "discord-user-1"),
        ]
        assert len(events) == 5
        assert events[4][0] == "operation_status"
        assert events[4][1] == managed_state.pending_managed_operation_id
        assert managed_state.pending_managed_operation_id is not None
        return
    assert events[:4] == [
        ("identity_preflight", LOCAL_SECRET_KEY),
        ("discord_auth", "corr-managed-auth"),
        ("set_secret", "openrouter_managed_operation_resume_token"),
        ("broker_issue", "discord-user-1"),
    ]
    operation_id = managed_state.pending_managed_operation_id
    assert operation_id is not None
    assert all(item == ("operation_status", operation_id) for item in events[4:])
    assert len(events[4:]) == 5
    assert store.values["openrouter_managed_operation_resume_token"]
    assert result.diagnostics.fields["managed_operation_id"] == operation_id


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_mode", ("flag", "raise"))
async def test_broker_success_then_secret_write_failure_reports_remote_active_local_missing(
    fail_mode: str,
) -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(
        events=events,
        fail_set_keys={LOCAL_SECRET_KEY} if fail_mode == "flag" else set(),
        raise_set_keys={LOCAL_SECRET_KEY} if fail_mode == "raise" else set(),
    )
    repository = RecordingSettingsRepository(_commit_success(), events=events)
    managed_state = RecordingManagedState()

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())
    _assert_no_raw_values(result, label="remote active secret failure result")
    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert events == [
        ("identity_preflight", LOCAL_SECRET_KEY),
        ("discord_auth", "corr-managed-auth"),
        ("set_secret", "openrouter_managed_operation_resume_token"),
        ("broker_issue", "discord-user-1"),
        ("set_secret", LOCAL_SECRET_KEY),
    ]
    _assert_no_items(repository.saved_requests, label="settings saves")
    assert LOCAL_SECRET_KEY not in store.values
    assert len(store.values["openrouter_managed_operation_resume_token"]) == 43
    assert managed_state.pending_managed_operation_id is not None
    assert managed_state.pending_managed_operation_id.startswith("ph-mop-v1_")
    assert managed_state.pending_managed_operation_source == "discord"
    assert result.diagnostics is not None
    assert result.diagnostics.operation == "set_managed_secret"
    assert result.diagnostics.code == "remote_active_local_secret_write_failed"
    assert result.diagnostics.content_policy == messages.CONTENT_POLICY_METADATA_ONLY
    assert result.diagnostics.fields["phase"] == "local_secret_write"
    assert result.diagnostics.fields["remote_active"] is True
    assert result.diagnostics.fields["secret_write_succeeded"] is False
    assert "broker_connection_id" not in result.diagnostics.fields
    assert "remote_key_revision" not in result.diagnostics.fields


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_on_save", (False, True))
async def test_broker_success_then_settings_commit_failure_reports_remote_active_local_missing(
    raise_on_save: bool,
) -> None:
    events: list[tuple[str, str]] = []
    identity = RecordingLocalIdentity(_identity_success(), events=events)
    discord = RecordingDiscordAuth(_discord_success(), events=events)
    broker = RecordingBrokerClient(_broker_success(), events=events)
    store = RecordingSecretStore(events=events)
    repository = RecordingSettingsRepository(
        None if raise_on_save else _commit_failure(),
        events=events,
        raise_on_save=raise_on_save,
    )
    state = RecordingManagedState()

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=state,
    ).authorize(_request())

    _assert_no_raw_values(result, label="remote active settings failure result")
    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert broker.ack_requests == []
    assert state.pending_managed_operation_id == broker.requests[0].operation_id
    assert state.local_managed_claim_sources == ()
    binding = ManagedCredentialBinding.decode(store.values[credential_binding_secret("discord")])
    assert binding is not None
    assert binding.matches(
        credential=RAW_MANAGED_CREDENTIAL,
        source="discord",
        installation_id=state.installation_id,
        operation_id=state.pending_managed_operation_id,
        delivery_id="delivery-discord-1",
        managed_credential_ref="managed-ref-discord-1",
    )
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    assert result.diagnostics is not None
    assert result.diagnostics.operation == "commit_settings"
    assert result.diagnostics.code == "remote_active_local_settings_commit_failed"
    assert result.diagnostics.content_policy == messages.CONTENT_POLICY_METADATA_ONLY
    assert result.diagnostics.fields["phase"] == "local_settings_commit"
    assert result.diagnostics.fields["remote_active"] is True
    assert result.diagnostics.fields["secret_write_succeeded"] is True
    assert result.diagnostics.fields["settings_commit_succeeded"] is False
    assert "broker_connection_id" not in result.diagnostics.fields
    assert "remote_key_revision" not in result.diagnostics.fields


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


DISCORD_SEEDED_OPERATION_ID = "ph-mop-v1_abcdef0123456789abcdef0123456789"
DISCORD_SEEDED_RESUME_TOKEN = "abcdef0123456789abcdef0123456789abcdef01234"


def _seeded_operation_state() -> RecordingManagedState:
    return RecordingManagedState(
        pending_managed_operation_id=DISCORD_SEEDED_OPERATION_ID,
        pending_managed_operation_source="discord",
        pending_managed_operation_installation_id="identity-r1",
    )


def _seeded_operation_store(*, local_key: bool = False) -> RecordingSecretStore:
    store = RecordingSecretStore()
    store.values["openrouter_managed_operation_resume_token"] = DISCORD_SEEDED_RESUME_TOKEN
    if local_key:
        store.values[LOCAL_SECRET_KEY] = RAW_MANAGED_CREDENTIAL
        store.values[credential_binding_secret("discord")] = ManagedCredentialBinding.create(
            source="discord",
            installation_id="identity-r1",
            operation_id=DISCORD_SEEDED_OPERATION_ID,
            delivery_id="delivery-discord-1",
            managed_credential_ref="managed-ref-discord-1",
            credential=RAW_MANAGED_CREDENTIAL,
        ).encode()
    return store


@pytest.mark.asyncio
async def test_discord_auth_restart_resumes_active_operation_without_fresh_issue() -> None:
    managed_state = _seeded_operation_state()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(
        None,
        status_results=[
            _operation_status_result(
                "ACTIVE",
                "wait",
                managed_credential_ref="managed-ref-discord-1",
            )
        ],
    )
    store = _seeded_operation_store(local_key=True)
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_active_recovered"
    assert discord.requests == []
    assert broker.requests == []
    assert broker.resume_requests == []
    assert len(broker.status_requests) == 1
    assert broker.status_requests[0].operation_id == DISCORD_SEEDED_OPERATION_ID
    assert broker.status_requests[0].resume_token == DISCORD_SEEDED_RESUME_TOKEN
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    _assert_no_raw_values(result, label="managed operation restart result")


@pytest.mark.asyncio
async def test_discord_auth_retry_authorized_resumes_without_fresh_issue() -> None:
    managed_state = _seeded_operation_state()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(
        None,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            _operation_status_result(
                "ISSUE_READY",
                "acknowledge_delivery",
                managed_secret_key=RAW_MANAGED_CREDENTIAL,
                managed_credential_ref="managed-ref-discord-1",
                delivery_ack=_delivery_ack_metadata(),
            )
        ],
    )
    store = _seeded_operation_store(local_key=True)
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert discord.requests == []
    assert broker.requests == []
    assert len(broker.resume_requests) == 1
    assert broker.resume_requests[0].operation_id == DISCORD_SEEDED_OPERATION_ID
    assert broker.resume_requests[0].resume_token == DISCORD_SEEDED_RESUME_TOKEN
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result, label="managed operation resume result")


@pytest.mark.asyncio
async def test_discord_auth_expired_operation_requires_action_and_clears_terminal_state() -> None:
    managed_state = _seeded_operation_state()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(
        None,
        status_results=[
            _operation_status_result(
                "FAILED",
                "action_required",
                failed_reason="authorization_expired",
            )
        ],
    )
    store = _seeded_operation_store()
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_ACTIVE_LOCAL_MISSING
    assert result.message is not None
    assert result.message.key == "discord_auth.error.authorization_expired"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_authorization_expired"
    assert discord.requests == []
    assert broker.requests == []
    assert broker.resume_requests == []
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result, label="managed operation expired result")


@pytest.mark.asyncio
async def test_discord_auth_wait_keeps_recovering_without_fresh_issue() -> None:
    managed_state = _seeded_operation_state()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(
        None,
        status_results=[_operation_status_result("CREATING", "wait") for _ in range(5)],
    )
    store = _seeded_operation_store()
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_REMOTE_DELIVERY_ACK_PENDING
    assert discord.requests == []
    assert broker.requests == []
    assert broker.resume_requests == []
    assert len(broker.status_requests) == 5
    assert managed_state.pending_managed_operation_id == DISCORD_SEEDED_OPERATION_ID
    assert store.values["openrouter_managed_operation_resume_token"] == DISCORD_SEEDED_RESUME_TOKEN
    _assert_no_raw_values(result, label="managed operation wait result")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subcode", "broker_code", "message_key"),
    (
        ("global_cap_reached", "issuance_suspended", "discord_auth.error.daily_cap"),
        (
            "discord_installation_already_issuing",
            "challenge_expired",
            "discord_auth.error.retry",
        ),
        ("hardware_duplicate", "trial_not_eligible", "discord_auth.error.hardware_duplicate"),
        ("discord_lifetime_used", "trial_not_eligible", "discord_auth.error.lifetime_used"),
    ),
)
async def test_broker_issue_precreation_rejection_clears_pending_without_recovery(
    subcode: str,
    broker_code: str,
    message_key: str,
) -> None:
    diagnostics = _broker_rejection_diagnostics(code=broker_code, subcode=subcode)
    broker = RecordingBrokerClient(
        broker_client.BrokerIssueResult(
            succeeded=False,
            broker_connection_id=None,
            managed_secret_key=None,
            remote_key_revision=None,
            message=messages.UserMessageRef(
                key=message_key,
                params={},
                severity=messages.SEVERITY_ERROR,
            ),
            diagnostics=diagnostics,
            unknown_outcome=False,
        ),
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            _operation_status_result(
                "FAILED",
                "action_required",
                failed_reason="terminal_provider_failure",
            )
        ],
    )
    store = RecordingSecretStore()
    managed_state = RecordingManagedState()
    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=store,
        repository=RecordingSettingsRepository(_commit_success()),
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == message_key
    assert result.diagnostics is not None
    assert result.diagnostics.code == "broker_issue_failed"
    assert result.diagnostics.fields["broker_subcode"] == subcode
    assert result.diagnostics.fields["response_shape"] == "public_error_envelope"
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_broker_issue_trial_unavailable_policy_rejection_clears_pending_without_recovery() -> (
    None
):
    diagnostics = _broker_rejection_diagnostics(code="trial_unavailable")
    broker = RecordingBrokerClient(
        broker_client.BrokerIssueResult(
            succeeded=False,
            broker_connection_id=None,
            managed_secret_key=None,
            remote_key_revision=None,
            message=messages.UserMessageRef(
                key="discord_auth.error.retry",
                params={},
                severity=messages.SEVERITY_ERROR,
            ),
            diagnostics=diagnostics,
            unknown_outcome=False,
        ),
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            _operation_status_result(
                "FAILED",
                "action_required",
                failed_reason="terminal_provider_failure",
            )
        ],
    )
    store = RecordingSecretStore()
    managed_state = RecordingManagedState()
    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=store,
        repository=RecordingSettingsRepository(_commit_success()),
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "discord_auth.error.retry"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "broker_issue_failed"
    assert result.diagnostics.fields["broker_code"] == "trial_unavailable"
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_broker_issue_blocking_operation_binding_clears_pending_without_recovery() -> None:
    diagnostics = _broker_rejection_diagnostics(
        code="discord_operation_state",
        shape="operation_binding",
        managed_operation_state="ACTIVE",
        operation_binding_matches_request=False,
        client_action="wait",
    )
    broker = RecordingBrokerClient(
        broker_client.BrokerIssueResult(
            succeeded=False,
            broker_connection_id=None,
            managed_secret_key=None,
            remote_key_revision=None,
            message=messages.UserMessageRef(
                key="discord_auth.error.action_required",
                params={},
                severity=messages.SEVERITY_ERROR,
            ),
            diagnostics=diagnostics,
            unknown_outcome=False,
        ),
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[],
    )
    store = RecordingSecretStore()
    managed_state = RecordingManagedState()
    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=store,
        repository=RecordingSettingsRepository(_commit_success()),
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "discord_auth.error.action_required"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "broker_issue_failed"
    assert result.diagnostics.fields["response_shape"] == "operation_binding"
    assert result.diagnostics.fields["managed_operation_state"] == "ACTIVE"
    assert result.diagnostics.fields["operation_binding_matches_request"] is False
    assert result.diagnostics.fields["client_action"] == "wait"
    assert len(broker.requests) == 1
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_discord_auth_issue_operation_binding_recovers_through_status() -> None:
    binding_diagnostics = _broker_rejection_diagnostics(
        code="discord_operation_state",
        shape="operation_binding",
        managed_operation_state="CREATING",
        operation_binding_matches_request=True,
        client_action="wait",
    )
    broker = RecordingBrokerClient(
        broker_client.BrokerIssueResult(
            succeeded=False,
            broker_connection_id=None,
            managed_secret_key=None,
            remote_key_revision=None,
            message=messages.UserMessageRef(
                key="discord_auth.error.retry",
                params={},
                severity=messages.SEVERITY_ERROR,
            ),
            diagnostics=binding_diagnostics,
            unknown_outcome=False,
        ),
        status_results=[
            _operation_status_result("CREATING", "wait"),
            _operation_status_result(
                "ISSUE_READY",
                "acknowledge_delivery",
                managed_secret_key=RAW_MANAGED_CREDENTIAL,
                managed_credential_ref="managed-ref-discord-1",
                delivery_ack=_delivery_ack_metadata(),
            ),
        ],
    )
    store = RecordingSecretStore()
    managed_state = RecordingManagedState()
    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=store,
        repository=RecordingSettingsRepository(_commit_success()),
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert broker.requests and len(broker.requests) == 1
    assert len(broker.status_requests) == 2
    assert broker.resume_requests == []
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subcode", "broker_code", "message_key"),
    (
        ("global_cap_reached", "issuance_suspended", "discord_auth.error.daily_cap"),
        ("hardware_duplicate", "trial_not_eligible", "discord_auth.error.hardware_duplicate"),
        ("discord_lifetime_used", "trial_not_eligible", "discord_auth.error.lifetime_used"),
    ),
)
async def test_discord_auth_resume_precreation_rejection_clears_pending(
    subcode: str,
    broker_code: str,
    message_key: str,
) -> None:
    managed_state = _seeded_operation_state()
    broker = RecordingBrokerClient(
        None,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[
            broker_client.ManagedOperationStatusResult(
                succeeded=False,
                operation_status="CREATE_UNKNOWN",
                client_action="wait",
                diagnostics=_broker_rejection_diagnostics(
                    code=broker_code,
                    subcode=subcode,
                ),
            )
        ],
    )
    store = _seeded_operation_store()
    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=store,
        repository=RecordingSettingsRepository(_commit_success()),
        managed_state=managed_state,
    ).authorize(_request(max_status_polls=4))

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == message_key
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_resume_failed"
    assert result.diagnostics.fields["broker_subcode"] == subcode
    assert result.diagnostics.fields["response_shape"] == "public_error_envelope"
    assert result.diagnostics.fields["operation_status"] == "CREATE_UNKNOWN"
    assert len(broker.status_requests) == 1
    assert len(broker.resume_requests) == 1
    assert broker.requests == []
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_discord_auth_stalled_retry_ready_resume_clears_pending_without_loop() -> None:
    managed_state = _seeded_operation_state()
    broker = RecordingBrokerClient(
        None,
        status_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
        resume_results=[_operation_status_result("RETRY_READY", "retry_authorized")],
    )
    store = _seeded_operation_store()
    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=store,
        repository=RecordingSettingsRepository(_commit_success()),
        managed_state=managed_state,
    ).authorize(_request(max_status_polls=4))

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "discord_auth.error.retry"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_resume_failed"
    assert len(broker.status_requests) == 1
    assert len(broker.resume_requests) == 1
    assert broker.requests == []
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


@pytest.mark.asyncio
async def test_discord_auth_authenticated_wait_resumes_operation_to_finish() -> None:
    managed_state = _seeded_operation_state()
    broker = RecordingBrokerClient(
        None,
        status_results=[_operation_status_result("AUTHENTICATED", "wait")],
        resume_results=[
            _operation_status_result(
                "ISSUE_READY",
                "acknowledge_delivery",
                managed_secret_key=RAW_MANAGED_CREDENTIAL,
                managed_credential_ref="managed-ref-discord-1",
                delivery_ack=_delivery_ack_metadata(),
            )
        ],
    )
    store = _seeded_operation_store(local_key=True)
    result = await _service(
        identity=RecordingLocalIdentity(_identity_success()),
        discord=RecordingDiscordAuth(_discord_success()),
        broker=broker,
        store=store,
        repository=RecordingSettingsRepository(_commit_success()),
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert len(broker.status_requests) == 1
    assert len(broker.resume_requests) == 1
    assert broker.requests == []
    assert store.values[LOCAL_SECRET_KEY] == RAW_MANAGED_CREDENTIAL
    assert managed_state.pending_managed_operation_id is None
    assert "openrouter_managed_operation_resume_token" not in store.values
    _assert_no_raw_values(result)


QQ_SEEDED_OPERATION_ID = "ph-mop-v1_0123456789abcdef0123456789abcdef"
QQ_SEEDED_RESUME_TOKEN = "0123456789abcdef0123456789abcdef0123456789A"


def _qq_seeded_operation_state() -> RecordingManagedState:
    return RecordingManagedState(
        pending_managed_operation_id=QQ_SEEDED_OPERATION_ID,
        pending_managed_operation_source="qq",
        pending_managed_operation_installation_id="identity-r1",
    )


def _qq_delivery_ack_metadata() -> broker_client.ManagedKeyDeliveryAckMetadata:
    return broker_client.ManagedKeyDeliveryAckMetadata(
        source="qq",
        delivery_id="delivery-qq-1",
        managed_credential_ref="managed-ref-qq",
        expires_at="2099-07-07T00:15:00.000Z",
        delivery_ack_token="delivery-token-qq-1",
    )


@pytest.mark.asyncio
async def test_discord_auth_refuses_qq_operation_without_mutation() -> None:
    managed_state = _qq_seeded_operation_state()
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(_broker_success())
    store = RecordingSecretStore()
    store.values["openrouter_managed_operation_resume_token"] = QQ_SEEDED_RESUME_TOKEN
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "discord_auth.error.other_source_pending"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_other_source_pending_operation"
    assert result.diagnostics.fields["other_source"] == "qq"
    assert identity.requests == []
    assert discord.requests == []
    assert broker.requests == []
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert broker.ack_requests == []
    assert repository.saved_requests == []
    assert store.set_calls == []
    assert managed_state.persist_calls == 0
    assert managed_state.pending_managed_operation_id == QQ_SEEDED_OPERATION_ID
    assert managed_state.pending_managed_operation_source == "qq"
    assert managed_state.pending_managed_operation_installation_id == "identity-r1"
    assert store.values["openrouter_managed_operation_resume_token"] == QQ_SEEDED_RESUME_TOKEN
    _assert_no_raw_values(result, label="managed operation cross-source refusal result")


@pytest.mark.asyncio
async def test_discord_auth_refuses_qq_pending_ack_without_mutation() -> None:
    metadata = _qq_delivery_ack_metadata()
    managed_state = RecordingManagedState(
        pending_delivery_ack_source="qq",
        pending_delivery_ack_delivery_id=metadata.delivery_id,
        pending_delivery_ack_managed_credential_ref=metadata.managed_credential_ref,
        pending_delivery_ack_expires_at=metadata.expires_at,
    )
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(_broker_success())
    store = RecordingSecretStore()
    store.values["openrouter_managed_qq_delivery_ack_token"] = metadata.delivery_ack_token
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        managed_state=managed_state,
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_PROVIDER_VERIFICATION_FAILED
    assert result.message is not None
    assert result.message.key == "discord_auth.error.other_source_pending"
    assert result.diagnostics is not None
    assert result.diagnostics.code == "managed_operation_other_source_pending_delivery_ack"
    assert identity.requests == []
    assert discord.requests == []
    assert broker.requests == []
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert broker.ack_requests == []
    assert repository.saved_requests == []
    assert store.set_calls == []
    assert managed_state.persist_calls == 0
    assert managed_state.pending_delivery_ack_source == "qq"
    assert managed_state.pending_delivery_ack_delivery_id == metadata.delivery_id
    assert store.values["openrouter_managed_qq_delivery_ack_token"] == metadata.delivery_ack_token
    _assert_no_raw_values(result, label="managed ACK cross-source refusal result")


@pytest.mark.asyncio
async def test_discord_auth_own_ack_recovers_while_qq_operation_preserved() -> None:
    metadata = _delivery_ack_metadata()
    managed_state = _qq_seeded_operation_state()
    managed_state.pending_delivery_ack_source = "discord"
    managed_state.pending_delivery_ack_delivery_id = metadata.delivery_id
    managed_state.pending_delivery_ack_managed_credential_ref = metadata.managed_credential_ref
    managed_state.pending_delivery_ack_expires_at = metadata.expires_at
    identity = RecordingLocalIdentity(_identity_success())
    discord = RecordingDiscordAuth(_discord_success())
    broker = RecordingBrokerClient(
        None,
        ack_result=broker_client.ManagedKeyDeliveryAckResult(
            succeeded=True,
            status="already_acknowledged",
        ),
    )
    store = RecordingSecretStore()
    store.values["openrouter_managed_operation_resume_token"] = QQ_SEEDED_RESUME_TOKEN
    store.values[LOCAL_SECRET_KEY] = RAW_MANAGED_CREDENTIAL
    store.values["openrouter_managed_delivery_ack_token"] = metadata.delivery_ack_token
    store.values[credential_binding_secret("discord")] = ManagedCredentialBinding.create(
        source="discord",
        installation_id=managed_state.installation_id,
        operation_id="delivered-discord-op",
        delivery_id=metadata.delivery_id,
        managed_credential_ref=metadata.managed_credential_ref,
        credential=RAW_MANAGED_CREDENTIAL,
    ).encode()
    repository = RecordingSettingsRepository(_commit_success())

    result = await _service(
        identity=identity,
        discord=discord,
        broker=broker,
        store=store,
        repository=repository,
        delivery_ack_service=ManagedKeyDeliveryAckService(
            broker,
            store,
            managed_state,
        ),
    ).authorize(_request())

    assert result.status == messages.TRANSACTION_STATUS_SETTINGS_COMMIT_SUCCESS_RUNTIME_APPLIED
    assert result.diagnostics is not None
    assert result.diagnostics.code == "delivery_ack_recovered"
    assert discord.requests == []
    assert broker.requests == []
    assert broker.status_requests == []
    assert broker.resume_requests == []
    assert broker.ack_requests[0].delivery_id == metadata.delivery_id
    assert managed_state.pending_managed_operation_id == QQ_SEEDED_OPERATION_ID
    assert managed_state.pending_managed_operation_source == "qq"
    assert managed_state.pending_managed_operation_installation_id == "identity-r1"
    assert store.values["openrouter_managed_operation_resume_token"] == QQ_SEEDED_RESUME_TOKEN
    assert managed_state.pending_delivery_ack_source is None
    assert "openrouter_managed_delivery_ack_token" not in store.values
    _assert_no_raw_values(result, label="managed ACK cross-source preservation result")


@pytest.mark.asyncio
async def test_failed_claim_observation_is_not_reported_as_proven_absence():
    class Store(RecordingSecretStore):
        async def get_secret(self, key):
            raise PermissionError(13, "synthetic-private-path")

    guard = ManagedAuthClaimGuard(RecordingManagedState(), Store())
    assert await guard.preflight(MANAGED_AUTH_CLAIM_SOURCE_DISCORD) is None
    assert len(guard.observation_diagnostics) == 2
    assert guard.observation_diagnostics[0].code == "managed_auth_claim_observation_failed"
    assert guard.observation_diagnostics[0].fields["observation_succeeded"] is False
    assert "synthetic-private" not in str(guard.observation_diagnostics)
