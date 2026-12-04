from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from functools import partial
from urllib.parse import urlsplit

import httpx

from puripuly_heart.app.ports.managed_identity_state import ManagedIdentityStatePort
from puripuly_heart.core.first_party_http import response_media_type
from puripuly_heart.core.http_client_logging import suppress_http_client_logs
from puripuly_heart.core.managed_credential import credential_binding_secret, managed_key_secret
from puripuly_heart.core.managed_identity import (
    INSTALLATION_ROTATION_PATH,
    ManagedIdentityBundle,
    build_managed_identity_rotation_request,
    encode_base64url,
    ensure_managed_identity_bundle,
    finish_managed_identity_rotation,
    prepare_managed_identity_rotation_for_broker,
)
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
                    body = await _rotation_response_body(response)
    except (
        TimeoutError,
        httpx.ReadError,
        httpx.WriteError,
        httpx.TimeoutException,
        httpx.RemoteProtocolError,
    ):
        raise InstallationRotationUnavailable("installation rotation outcome unknown") from None
    try:
        result = json.loads(body, object_pairs_hook=_rotation_result_object)
    except (ValueError, RecursionError):
        raise InstallationAuthError("invalid installation rotation response") from None
    if not isinstance(result, dict):
        raise InstallationAuthError("invalid installation rotation response")
    return result


async def _rotation_response_body(response: httpx.Response) -> bytearray:
    if response.status_code in {500, 502, 503, 504}:
        raise InstallationRotationUnavailable("installation rotation unavailable")
    if (
        response.status_code != 200
        or response_media_type(response) != "application/json"
        or response.headers.get("Content-Encoding") not in (None, "identity")
    ):
        raise InstallationAuthError("installation rotation refused")
    body = bytearray()
    async for chunk in response.aiter_bytes(chunk_size=4096):
        if len(body) + len(chunk) > 4096:
            raise InstallationAuthError("installation rotation response too large")
        body.extend(chunk)
    return body


class InstallationAuth:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()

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
                raise InstallationAuthError("retained release changed during installation preflight")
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
            if status == "unregistered" and _has_managed_binding(state, secrets):
                raise InstallationAuthError(
                    "configured Broker did not recognize a managed installation"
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
    async def _load(
        state: ManagedIdentityStatePort, secrets: SecretStore
    ) -> ManagedIdentityBundle:
        return await run_owned_thread_call(partial(ensure_managed_identity_bundle, state, secrets))


def _has_managed_binding(state: ManagedIdentityStatePort, secrets: SecretStore) -> bool:
    return any(
        (
            state.release_token,
            state.release_token_expires_at,
            state.verified_hardware_hash,
            state.verified_hardware_hash_salt_version,
            state.active_managed_credential_ref,
            state.active_managed_expires_at,
            state.founder_letter_seen_credential_ref,
            state.local_managed_claim_sources,
            state.pending_delivery_ack_source,
            state.pending_delivery_ack_delivery_id,
            state.pending_delivery_ack_managed_credential_ref,
            state.pending_delivery_ack_expires_at,
            state.pending_managed_operation_id,
            state.pending_managed_operation_source,
            state.pending_managed_operation_installation_id,
            state.pending_managed_operation_state,
        )
    ) or any(
        secrets.get(key) is not None
        for key in (
            managed_key_secret("discord"),
            managed_key_secret("qq"),
            credential_binding_secret("discord"),
            credential_binding_secret("qq"),
            OPENROUTER_MANAGED_USER_ID_SECRET,
            OPENROUTER_MANAGED_USER_INSTALLATION_ID_SECRET,
        )
    )
