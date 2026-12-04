from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from math import ceil
from time import monotonic
from urllib.parse import urlsplit

import httpx

from puripuly_heart.app.ports.managed_identity_state import ManagedIdentityStatePort
from puripuly_heart.core.external_network import NetworkConfigurationError
from puripuly_heart.core.first_party_http import (
    broker_rate_limit_ms,
    first_party_response_fields,
    response_evidence,
    response_media_type,
)
from puripuly_heart.core.http_client_logging import suppress_http_client_logs
from puripuly_heart.core.managed_credential import (
    ManagedCredentialBinding,
    credential_binding_secret,
    managed_key_secret,
)
from puripuly_heart.core.managed_identity import (
    INSTALLATION_ROTATION_PATH,
    ManagedIdentityBundle,
    build_managed_identity_rotation_request,
    encode_base64url,
    ensure_managed_identity_bundle,
    finish_managed_identity_rotation,
    prepare_managed_identity_rotation_for_broker,
)
from puripuly_heart.core.messages import (
    CONTENT_POLICY_METADATA_ONLY,
    DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
    ErrorDiagnostics,
)
from puripuly_heart.core.network_diagnostics import classify_transport_error, safe_transport_fields
from puripuly_heart.core.openrouter.openrouter_credentials import (
    OPENROUTER_MANAGED_USER_ID_SECRET,
    OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
)
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.core.storage.secrets import SecretStore

RotationRequest = Callable[[dict[str, str]], Awaitable[Mapping[str, object]]]
_ROTATION_FIELDS = {"installation_id", "device_public_key", "operation_id", "status"}


class InstallationAuthError(RuntimeError):
    pass


class InstallationRotationBusy(InstallationAuthError):
    pass


class InstallationRotationUnavailable(InstallationAuthError):
    pass


class InstallationRotationRejected(InstallationAuthError):
    def __init__(self, diagnostics: ErrorDiagnostics) -> None:
        super().__init__(diagnostics.code)
        self.failure_diagnostics = diagnostics


def installation_preflight_diagnostics(error: Exception) -> ErrorDiagnostics | None:
    if isinstance(error, InstallationRotationRejected):
        return error.failure_diagnostics
    if not isinstance(error, (NetworkConfigurationError, httpx.HTTPError)):
        return None
    fields = safe_transport_fields(error)
    kind = classify_transport_error(error)
    if kind is not None:
        fields["network_error_kind"] = kind
    fields.setdefault("stage", "request_send")
    fields.setdefault("dispatch_certainty", "possible")
    return ErrorDiagnostics(
        component="installation_auth",
        operation="installation_rotation",
        code="installation_rotation_network_failure",
        category="timeout" if kind == "timeout" else "network",
        visibility=DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
        content_policy=CONTENT_POLICY_METADATA_ONLY,
        status_code=None,
        retry_after_ms=None,
        fields=fields,
    )


def _rotation_rejection(
    response: httpx.Response, fields: dict[str, str], error: Mapping[str, object]
) -> InstallationRotationRejected:
    shape = fields.get("response_shape")
    rate_limited = response.status_code == 429
    code = (
        "rate_limited"
        if rate_limited
        else "edge_challenge" if shape == "edge_challenge" else "unexpected_html"
    )
    return InstallationRotationRejected(
        ErrorDiagnostics(
            component="installation_auth",
            operation="installation_rotation",
            code=code,
            category="rate_limit" if rate_limited else "invalid_response",
            visibility=DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
            content_policy=CONTENT_POLICY_METADATA_ONLY,
            status_code=response.status_code,
            retry_after_ms=broker_rate_limit_ms(response, error) if rate_limited else None,
            fields={**fields, "stage": "protocol_parse", "dispatch_certainty": "response_received"},
        )
    )


def managed_broker_base_url(base_url: str, *, allow_loopback_http: bool) -> str:
    base_url = base_url.strip()
    if any(ord(char) <= 32 or char == "\\" for char in base_url):
        raise ValueError("Invalid Installation Broker URL")
    parsed = urlsplit(base_url)
    host = parsed.hostname
    port = parsed.port
    loopback = allow_loopback_http and parsed.scheme == "http" and host in {"127.0.0.1", "::1"}
    if (
        not host
        or not (parsed.scheme == "https" or loopback)
        or port == 0
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or "?" in base_url
        or "#" in base_url
    ):
        raise ValueError("Installation Broker requires HTTPS or explicit source loopback HTTP")
    try:
        return str(httpx.URL(base_url)).removesuffix("/")
    except httpx.InvalidURL:
        raise ValueError("Invalid Installation Broker URL") from None


def installation_signed_at() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _rotation_result_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate rotation response fields")
    return result


async def request_installation_rotation(
    client: httpx.AsyncClient, request: dict[str, str], *, origin: str = ""
) -> Mapping[str, object]:
    response = None
    try:
        async with asyncio.timeout(10):
            with suppress_http_client_logs():
                async with client.stream(
                    "POST",
                    origin + INSTALLATION_ROTATION_PATH,
                    json=request,
                    headers={"Accept-Encoding": "identity"},
                    follow_redirects=False,
                ) as response:
                    return await _read_rotation_response(response)
    except (
        TimeoutError,
        httpx.ReadError,
        httpx.WriteError,
        httpx.TimeoutException,
        httpx.RemoteProtocolError,
        httpx.ProxyError,
    ) as exc:
        if response is not None and response.status_code == 429:
            raise _rotation_rejection(response, first_party_response_fields(response), {}) from None
        if classify_transport_error(exc) in {"tls", "proxy"}:
            raise
        raise InstallationRotationUnavailable("installation rotation outcome unknown") from None


async def _read_rotation_response(response: httpx.Response) -> Mapping[str, object]:
    fields = first_party_response_fields(response)
    if "response_shape" in fields and response.status_code != 429:
        raise _rotation_rejection(response, fields, {})

    media_type = response_media_type(response)
    payload = None
    if "response_shape" not in fields and response.headers.get("Content-Encoding") in (
        None,
        "identity",
    ):
        body = bytearray()
        oversized = False
        async for chunk in response.aiter_bytes():
            check_prefix = len(body) < 512
            if len(body) + len(chunk) > 4096:
                oversized = True
                if check_prefix:
                    body.extend(chunk[: 512 - len(body)])
            else:
                body.extend(chunk)
            if check_prefix:
                fields.update(response_evidence(response, body=body))
            if oversized or "response_shape" in fields:
                break
        if not oversized and "response_shape" not in fields and media_type == "application/json":
            try:
                payload = json.loads(body, object_pairs_hook=_rotation_result_object)
            except ValueError, RecursionError:
                pass

    if response.status_code == 429:
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            fields["response_shape"] = "public_error_envelope"
        raise _rotation_rejection(response, fields, error if isinstance(error, dict) else {})
    if "response_shape" in fields:
        raise _rotation_rejection(response, fields, {})
    if response.status_code in {500, 502, 503, 504}:
        raise InstallationRotationUnavailable("installation rotation unavailable")
    if response.status_code != 200 or not isinstance(payload, dict):
        raise InstallationAuthError("invalid installation rotation response")
    return payload


class InstallationAuth:
    def __init__(self, *, clock: Callable[[], float] = monotonic) -> None:
        self._lock = asyncio.Lock()
        self._clock = clock
        self._rate_limit: tuple[str, float, ErrorDiagnostics] | None = None

    async def local_bundle(
        self, state: ManagedIdentityStatePort, secrets: SecretStore
    ) -> ManagedIdentityBundle:
        async with self._lock:
            return await self._load(state, secrets)

    async def prepare(
        self,
        state: ManagedIdentityStatePort,
        secrets: SecretStore,
        broker_scope: str,
        rotate: RotationRequest | None,
    ) -> ManagedIdentityBundle:
        async with self._lock:
            return await self._prepare(state, secrets, broker_scope, rotate)

    async def issue_retained_release[T](
        self,
        state: ManagedIdentityStatePort,
        secrets: SecretStore,
        broker_scope: str,
        rotate: RotationRequest,
        release_token: str,
        issue: Callable[[ManagedIdentityBundle], Awaitable[T]],
    ) -> T:
        async with self._lock:
            bundle = await self._prepare(
                state, secrets, broker_scope, rotate, legacy_release_token=release_token
            )
            if state.release_token != release_token:
                raise InstallationAuthError(
                    "retained release changed during installation preflight"
                )
            return await issue(bundle)

    async def _prepare(
        self,
        state: ManagedIdentityStatePort,
        secrets: SecretStore,
        broker_scope: str,
        rotate: RotationRequest | None,
        *,
        legacy_release_token: str | None = None,
    ) -> ManagedIdentityBundle:
        def prepare_local():
            active = ensure_managed_identity_bundle(state, secrets)
            if rotate is None and active.signature_alg == "ed25519":
                raise InstallationAuthError("installation rotation requires the configured Broker")
            return active, prepare_managed_identity_rotation_for_broker(
                state, secrets, active, broker_scope=broker_scope
            )

        active, pair = await run_owned_thread_call(prepare_local)
        if pair is None:
            return active
        if rotate is None:
            raise InstallationAuthError("installation rotation requires the configured Broker")
        if self._rate_limit is not None:
            scope, deadline, diagnostics = self._rate_limit
            if scope == broker_scope:
                remaining = ceil((deadline - self._clock()) * 1000)
                if remaining > 0:
                    raise InstallationRotationRejected(
                        replace(diagnostics, retry_after_ms=remaining)
                    )
                self._rate_limit = None
        legacy, replacement = pair
        for attempt in range(2):
            request = build_managed_identity_rotation_request(
                legacy,
                replacement,
                nonce=encode_base64url(os.urandom(32)),
                signed_at=installation_signed_at(),
            )
            try:
                result = await rotate(request)
                break
            except InstallationRotationUnavailable:
                if attempt:
                    raise
            except InstallationRotationRejected as exc:
                diagnostics = exc.failure_diagnostics
                if diagnostics.retry_after_ms is not None:
                    self._rate_limit = (
                        broker_scope,
                        self._clock() + diagnostics.retry_after_ms / 1000,
                        diagnostics,
                    )
                raise
        status = result.get("status")
        if (
            result.keys() != _ROTATION_FIELDS
            or result.get("installation_id") != active.installation_id
            or result.get("device_public_key") != replacement.device_public_key
            or result.get("operation_id") != request["operation_id"]
            or status not in ("committed", "unregistered", "replacement_bound", "legacy_busy")
        ):
            raise InstallationAuthError("installation rotation response did not match request")
        if status == "legacy_busy":
            if (
                active.signature_alg == "ed25519"
                and legacy_release_token is not None
                and state.release_token == legacy_release_token
                and await self._load(state, secrets) == legacy
            ):
                return legacy
            raise InstallationRotationBusy("finish pending installation work before rotating")

        def finish() -> ManagedIdentityBundle:
            if status == "unregistered" and _has_installation_key_binding(state, secrets):
                raise InstallationAuthError(
                    "configured Broker did not recognize a managed installation key"
                )
            return finish_managed_identity_rotation(
                state,
                secrets,
                legacy,
                replacement,
                provisional_broker_scope=None if status == "committed" else broker_scope,
            )

        return await run_owned_thread_call(finish)

    @staticmethod
    async def _load(state: ManagedIdentityStatePort, secrets: SecretStore) -> ManagedIdentityBundle:
        return await run_owned_thread_call(partial(ensure_managed_identity_bundle, state, secrets))


def _has_installation_key_binding(state: ManagedIdentityStatePort, secrets: SecretStore) -> bool:
    sources = state.local_managed_claim_sources
    return (
        any(source != "qq" for source in sources)
        or any(
            (
                state.release_token,
                state.release_token_expires_at,
                state.verified_hardware_hash,
                state.verified_hardware_hash_salt_version,
            )
        )
        or (
            state.pending_delivery_ack_source != "qq"
            and any(
                (
                    state.pending_delivery_ack_source,
                    state.pending_delivery_ack_delivery_id,
                    state.pending_delivery_ack_managed_credential_ref,
                    state.pending_delivery_ack_expires_at,
                )
            )
        )
        or (
            state.pending_managed_operation_source != "qq"
            and any(
                (
                    state.pending_managed_operation_source,
                    state.pending_managed_operation_id,
                    state.pending_managed_operation_installation_id,
                    state.pending_managed_operation_state,
                )
            )
        )
        or any(
            secrets.get(key) is not None
            for key in (
                managed_key_secret("discord"),
                credential_binding_secret("discord"),
                OPENROUTER_MANAGED_USER_ID_SECRET,
                OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
            )
        )
        or (
            not sources
            and any(
                (
                    state.active_managed_credential_ref,
                    state.active_managed_expires_at,
                    state.founder_letter_seen_credential_ref,
                )
            )
            and not _has_acknowledged_qq_projection(state, secrets)
        )
    )


def _has_acknowledged_qq_projection(state: ManagedIdentityStatePort, secrets: SecretStore) -> bool:
    ref = state.active_managed_credential_ref
    if (
        not ref
        or state.pending_delivery_ack_source is not None
        or state.pending_managed_operation_id is not None
        or state.founder_letter_seen_credential_ref not in (None, ref)
    ):
        return False
    binding = ManagedCredentialBinding.decode(secrets.get(credential_binding_secret("qq")))
    return binding is not None and binding.matches(
        credential=secrets.get(managed_key_secret("qq")),
        source="qq",
        installation_id=state.installation_id,
        managed_credential_ref=ref,
    )
