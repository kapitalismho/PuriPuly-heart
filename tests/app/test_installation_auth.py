from __future__ import annotations

import hashlib
import json
import re
import ssl
from dataclasses import replace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA44PublicKey

from puripuly_heart.app.ports.agent_chat import AgentServiceError, AgentTransportError
from puripuly_heart.app.wiring import wiring_agent_chat
from puripuly_heart.core.installation_auth import InstallationAuth
from puripuly_heart.core.managed_credential import (
    ManagedCredentialBinding,
    credential_binding_secret,
    managed_key_secret,
)
from puripuly_heart.core.managed_identity import (
    MANAGED_DEVICE_PRIVATE_KEY_SECRET,
    MANAGED_DEVICE_PUBLIC_KEY_SECRET,
    MANAGED_IDENTITY_ACTIVE_SEED_SECRET,
    MANAGED_IDENTITY_BINDING_SECRET,
    decode_base64url,
    encode_base64url,
    load_existing_managed_identity_bundle,
)
from puripuly_heart.core.openrouter.managed_openrouter_broker_client import (
    HttpManagedOpenRouterBrokerClient,
)
from puripuly_heart.core.openrouter.managed_openrouter_release import (
    ManagedOpenRouterReleaseBehavior,
)
from tests.app.test_agent_relay_recovery import token_response
from tests.app.test_managed_auth_reliability_258 import (
    FUTURE,
    assert_wire_ack_is_durable,
    authorize,
    component,
    pending,
)
from tests.app.test_managed_auth_reliability_258 import (
    isolated_home as isolated_home,
)

INSTALLATION = "01961ad7-a7c1-7000-8000-0123456789ab"
PRIMARY = "https://primary.invalid"
OTHER = "https://other.invalid"
ROTATE = "/v1/installation/rotate"
TOKEN = "/v1/puri/token"


def legacy_identity(state, store):
    key = Ed25519PrivateKey.generate()
    public = encode_base64url(key.public_key().public_bytes_raw())
    store.set(MANAGED_DEVICE_PRIVATE_KEY_SECRET, encode_base64url(key.private_bytes_raw()))
    store.set(MANAGED_DEVICE_PUBLIC_KEY_SECRET, public)
    store.set(
        MANAGED_IDENTITY_BINDING_SECRET,
        encode_base64url(hashlib.sha256(f"{INSTALLATION}\n{public}".encode()).digest()),
    )
    state.installation_id = INSTALLATION
    state.persist()
    return public


def ml_public(value):
    algorithm, public = value.split(":", 1)
    assert algorithm == "ml-dsa-44"
    raw = decode_base64url(public)
    assert encode_base64url(raw) == public
    return MLDSA44PublicKey.from_public_bytes(raw)


def rotation_reply(body, old_public, status):
    assert set(body) == {
        "installation_id",
        "old_public_key",
        "new_public_key",
        "operation_id",
        "nonce",
        "signed_at",
        "old_signature",
        "new_signature",
    }
    assert body["installation_id"] == INSTALLATION
    assert body["old_public_key"] == old_public
    nonce = decode_base64url(body["nonce"])
    assert len(nonce) == 32 and encode_base64url(nonce) == body["nonce"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", body["signed_at"])
    message = "\n".join(
        (
            "puripuly-heart:installation-rotate:v1",
            "POST",
            ROTATE,
            INSTALLATION,
            "ed25519",
            old_public,
            "ml-dsa-44",
            body["new_public_key"],
            body["operation_id"],
            body["nonce"],
            body["signed_at"],
        )
    ).encode()
    Ed25519PublicKey.from_public_bytes(decode_base64url(old_public)).verify(
        decode_base64url(body["old_signature"]), message
    )
    ml_public(body["new_public_key"]).verify(decode_base64url(body["new_signature"]), message)
    return {
        "installation_id": INSTALLATION,
        "device_public_key": body["new_public_key"],
        "operation_id": body["operation_id"],
        "status": status,
    }


def assert_same_transition(proofs):
    assert len({proof["operation_id"] for proof in proofs}) == 1
    assert len({proof["new_public_key"] for proof in proofs}) == 1
    assert len({proof["nonce"] for proof in proofs}) == len(proofs)


def configure_primary(owner, base_url):
    current = owner.require_canonical()
    owner.canonical = replace(
        current,
        intent=replace(
            current.intent,
            translation=replace(current.intent.translation, openrouter_broker_base_url=base_url),
        ),
    )
    owner.persist()


def token_owner(owner, transport, installation_auth):
    auth = wiring_agent_chat.compose_relay_token_owner(
        settings=owner, config_path=owner.path, installation_auth=installation_auth
    )
    auth._client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    return auth


def verify_token(body, public):
    assert body["installation_id"] == INSTALLATION
    assert body["signature_alg"] == "ml-dsa-44"
    assert body["device_public_key"] == public
    transcript = "\n".join(
        (
            "puripuly-heart:installation-proof:v2",
            "ml-dsa-44",
            "POST",
            TOKEN,
            "puripuly-heart:puri-token:v1",
            "POST",
            TOKEN,
            "puripuly-agent-relay",
            INSTALLATION,
            public,
            body["app_version"],
            body["signed_at"],
            body["nonce"],
        )
    ).encode()
    ml_public(public).verify(decode_base64url(body["signature"]), transcript)


@pytest.mark.parametrize("status", ["unregistered", "replacement_bound"])
async def test_agent_only_rotates_at_configured_primary_and_reconciles_provisional_identity(
    isolated_home, monkeypatch, status
):
    owner, store, _, _, release, _ = component(isolated_home, "discord")
    configure_primary(owner, PRIMARY)
    old_public = legacy_identity(release.managed_state, store)
    monkeypatch.setattr(wiring_agent_chat, "create_secret_store", lambda *_a, **_kw: store)
    monkeypatch.setenv("PURIPULY_AGENT_BROKER_URL", OTHER)
    calls, rotations = [], []
    rotation_status = status

    def respond(request):
        calls.append((request.url.host, request.url.path))
        body = json.loads(request.content)
        if request.url.path == ROTATE:
            rotations.append(body)
            return httpx.Response(200, json=rotation_reply(body, old_public, rotation_status))
        assert request.url.path == TOKEN
        verify_token(body, rotations[-1]["new_public_key"])
        return token_response()

    auth = token_owner(owner, respond, release.installation_auth)
    try:
        assert await auth.installation_id() == INSTALLATION
        assert calls == []
        with pytest.raises(AgentServiceError):
            await auth.get_token()
        assert calls == []
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == old_public
        monkeypatch.delenv("PURIPULY_AGENT_BROKER_URL")
        token = await auth.get_token()
        auth.invalidate(token)
        assert await auth.get_token() == token
        assert calls == [("primary.invalid", ROTATE), ("primary.invalid", TOKEN)] + [
            ("primary.invalid", TOKEN)
        ]
        active = load_existing_managed_identity_bundle(release.managed_state, store)
        assert active is not None and active.signature_alg == "ml-dsa-44"
    finally:
        await auth.close()

    configure_primary(owner, OTHER)
    auth = token_owner(owner, respond, release.installation_auth)
    try:
        rotation_status = "legacy_busy"
        with pytest.raises(AgentServiceError):
            await auth.get_token()
        assert calls[-1] == ("other.invalid", ROTATE)
        assert load_existing_managed_identity_bundle(
            release.managed_state, store
        ).device_public_key == (rotations[0]["new_public_key"])
        rotation_status = "committed"
        assert await auth.get_token() == "synthetic-token"
        assert calls[-2:] == [("other.invalid", ROTATE), ("other.invalid", TOKEN)]
        assert_same_transition(rotations)
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) is None
    finally:
        await auth.close()
        await release.close()


@pytest.mark.parametrize(
    "profile", ["qq_only", "mixed", "legacy_unbound", "discord_credential", "discord_pending"]
)
async def test_agent_unregistered_uses_claim_provenance_without_changing_qq(
    isolated_home, monkeypatch, profile
):
    owner, store, _, broker, release, adapter = component(isolated_home, "qq")
    configure_primary(owner, PRIMARY)
    state = release.managed_state
    old_public = legacy_identity(state, store)
    monkeypatch.delenv("PURIPULY_AGENT_BROKER_URL", raising=False)
    monkeypatch.setattr(wiring_agent_chat, "create_secret_store", lambda *_a, **_kw: store)

    calls = []
    replacement = None

    def respond(request):
        nonlocal replacement
        calls.append(request.url.path)
        body = json.loads(request.content)
        if request.url.path == ROTATE:
            replacement = body["new_public_key"]
            return httpx.Response(200, json=rotation_reply(body, old_public, "unregistered"))
        assert request.url.path == TOKEN
        verify_token(body, replacement)
        return token_response()

    auth = token_owner(owner, respond, release.installation_auth)
    try:
        result = await authorize(adapter, "qq")
        assert result.succeeded and broker.ack_observations == [(True, True)]
        assert state.local_managed_claim_sources == ("qq",)
        assert state.active_managed_credential_ref == broker.ref
        assert load_existing_managed_identity_bundle(state, store).device_public_key == old_public
        qq_key = store.get(managed_key_secret("qq"))
        qq_binding = store.get(credential_binding_secret("qq"))
        assert qq_key == broker.key and qq_binding is not None

        if profile == "mixed":
            state.local_managed_claim_sources = ("discord", "qq")
        elif profile == "legacy_unbound":
            state.local_managed_claim_sources = ()
            store.delete(credential_binding_secret("qq"))
            qq_binding = None
        elif profile == "discord_credential":
            store.set(managed_key_secret("discord"), "historical-discord-key")
        elif profile == "discord_pending":
            pending(owner, store, "discord", stage_ack=False)
        state.persist()
        before = state.snapshot()

        if profile == "qq_only":
            token = await auth.get_token()
            auth.invalidate(token)
            assert await auth.get_token() == token
            assert calls == [ROTATE, TOKEN, TOKEN]
            assert (
                load_existing_managed_identity_bundle(state, store).device_public_key == replacement
            )
            ready = await release.prepare_for_translation(allow_authorization=False)
            assert ready.behavior == ManagedOpenRouterReleaseBehavior.READY
            assert ready.api_key == qq_key
        else:
            with pytest.raises(AgentServiceError, match="service_authentication_failed"):
                await auth.get_token()
            assert calls == [ROTATE]
            assert (
                load_existing_managed_identity_bundle(state, store).device_public_key == old_public
            )
            if profile == "discord_credential":
                assert store.get(managed_key_secret("discord")) == "historical-discord-key"
        assert state.snapshot() == before
        assert state.installation_id == INSTALLATION
        assert store.get(managed_key_secret("qq")) == qq_key
        assert store.get(credential_binding_secret("qq")) == qq_binding
    finally:
        await auth.close()
        await release.close()


@pytest.mark.parametrize(
    "receipt", ["exact", "wrong_ref", "wrong_installation", "wrong_key", "pending_ack"]
)
async def test_agent_uses_exact_legacy_qq_receipt_from_retained_release_recovery(
    isolated_home, monkeypatch, receipt
):
    owner, store, _, broker, release, _ = component(isolated_home, "qq")
    configure_primary(owner, PRIMARY)
    state = release.managed_state
    old_public = legacy_identity(state, store)
    operation_id, _ = pending(owner, store, "qq", stage_ack=False)
    broker.statuses = [broker.resumed_delivery()]
    monkeypatch.delenv("PURIPULY_AGENT_BROKER_URL", raising=False)
    monkeypatch.setattr(wiring_agent_chat, "create_secret_store", lambda *_a, **_kw: store)
    calls = []
    replacement = None

    def respond(request):
        nonlocal replacement
        calls.append(request.url.path)
        body = json.loads(request.content)
        if request.url.path == ROTATE:
            replacement = body["new_public_key"]
            return httpx.Response(200, json=rotation_reply(body, old_public, "unregistered"))
        assert request.url.path == TOKEN
        verify_token(body, replacement)
        return token_response()

    auth = token_owner(owner, respond, release.installation_auth)
    try:
        recovered = await release.prepare_for_translation(allow_authorization=False)
        assert recovered.behavior == ManagedOpenRouterReleaseBehavior.READY
        assert recovered.api_key == broker.key
        assert [name for name, _ in broker.calls] == ["status", "ack"]
        assert broker.ack_observations == [(True, True)]
        assert state.local_managed_claim_sources == ("qq",)
        assert not state.pending_delivery_ack_source and not state.pending_managed_operation_id
        binding_key = credential_binding_secret("qq")
        key_name = managed_key_secret("qq")
        binding = ManagedCredentialBinding.decode(store.get(binding_key))
        assert binding is not None and binding.matches(
            credential=store.get(key_name),
            source="qq",
            installation_id=INSTALLATION,
            operation_id=operation_id,
            delivery_id=broker.delivery,
            managed_credential_ref=state.active_managed_credential_ref,
        )
        state.local_managed_claim_sources = ()
        if receipt == "wrong_ref":
            store.set(binding_key, replace(binding, managed_credential_ref="older-ref").encode())
        elif receipt == "wrong_installation":
            store.set(
                binding_key,
                replace(binding, installation_id="01961ad7-a7c1-7000-8000-0123456789ac").encode(),
            )
        elif receipt == "wrong_key":
            store.set(key_name, "unrelated-qq-key")
        elif receipt == "pending_ack":
            state.pending_delivery_ack_source = "qq"
            state.pending_delivery_ack_delivery_id = binding.delivery_id
            state.pending_delivery_ack_managed_credential_ref = binding.managed_credential_ref
            state.pending_delivery_ack_expires_at = FUTURE
        state.persist()
        before = state.snapshot()
        key, record = store.get(key_name), store.get(binding_key)

        if receipt == "exact":
            assert await auth.get_token() == "synthetic-token"
            assert calls == [ROTATE, TOKEN]
            assert (
                load_existing_managed_identity_bundle(state, store).device_public_key == replacement
            )
            assert (await release.ensure_key_for_llm_start()).api_key == broker.key
        else:
            with pytest.raises(AgentServiceError, match="service_authentication_failed"):
                await auth.get_token()
            assert calls == [ROTATE]
            assert (
                load_existing_managed_identity_bundle(state, store).device_public_key == old_public
            )
        assert state.snapshot() == before
        assert store.get(key_name) == key and store.get(binding_key) == record
    finally:
        await auth.close()
        await release.close()


@pytest.mark.parametrize(
    "first_result", ["timeout", "absent_with_claim", "wrong_busy", "duplicate"]
)
async def test_retained_release_fails_closed_and_recovers_same_proof_pair(
    isolated_home, first_result
):
    _, store, _, _, release, _ = component(isolated_home, "discord")
    state = release.managed_state
    old_public = legacy_identity(state, store)
    state.release_token = "synthetic-old-release"
    state.release_token_expires_at = FUTURE
    state.verified_hardware_hash = "verified"
    state.verified_hardware_hash_salt_version = 1
    state.persist()
    rotations, issues = [], []
    recovering = False

    def respond(request):
        body = json.loads(request.content)
        if request.url.path == ROTATE:
            rotations.append(body)
            status = "legacy_busy" if recovering else "committed"
            if not recovering:
                if first_result == "timeout":
                    raise httpx.ReadTimeout("response lost", request=request)
                if first_result == "absent_with_claim":
                    status = "unregistered"
                if first_result == "wrong_busy":
                    status = "legacy_busy"
            payload = rotation_reply(body, old_public, status)
            if not recovering and first_result == "wrong_busy":
                payload["operation_id"] = "different-operation"
            if not recovering and first_result == "duplicate":
                return httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    content=json.dumps(payload)[:-1] + ',"status":"legacy_busy"}',
                )
            return httpx.Response(200, json=payload)
        assert request.url.path == "/v1/providers/openrouter/issue"
        issues.append(body)
        assert body["device_public_key"] == old_public
        Ed25519PublicKey.from_public_bytes(decode_base64url(old_public)).verify(
            decode_base64url(body["signature"]),
            "\n".join(
                (
                    INSTALLATION,
                    old_public,
                    "synthetic-old-release",
                    "verified",
                    "llm_start",
                    str(body["budget_usd"]),
                    body["model"],
                    body["signed_at"],
                )
            ).encode(),
        )
        return httpx.Response(200, json={"openrouter_api_key": "retained-key"})

    release.client = HttpManagedOpenRouterBrokerClient(
        PRIMARY, transport=httpx.MockTransport(respond)
    )
    try:
        result = await release.ensure_key_for_llm_start()
        assert result.behavior != ManagedOpenRouterReleaseBehavior.READY
        if first_result == "absent_with_claim":
            assert result.behavior == ManagedOpenRouterReleaseBehavior.STOP
            assert result.message_key == "discord_auth.error.action_required"
            assert result.diagnostics.code == "managed_identity_recovery_required"
        assert not issues
        assert len(rotations) == (2 if first_result == "timeout" else 1)
        assert state.release_token == "synthetic-old-release"
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == old_public
    finally:
        await release.close()

    _, store, _, _, release, _ = component(isolated_home, "discord", existing=True)
    recovering = True
    release.client = HttpManagedOpenRouterBrokerClient(
        PRIMARY, transport=httpx.MockTransport(respond)
    )
    try:
        result = await release.ensure_key_for_llm_start()
        assert result.behavior == ManagedOpenRouterReleaseBehavior.READY
        assert result.api_key == "retained-key"
        assert len(issues) == 1
        assert_same_transition(rotations)
        assert store.get(managed_key_secret("discord")) == "retained-key"
        assert release.managed_state.installation_id == INSTALLATION
        assert release.managed_state.release_token is None
    finally:
        await release.close()


class InterruptedRotationBody(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        raise httpx.ReadError("synthetic interrupted response body")


@pytest.mark.parametrize("consumer", ["agent", "retained"])
@pytest.mark.parametrize("failure", ["edge", "html", "interrupted_html", "tls", "ca_file", "proxy"])
async def test_rotation_distinguishes_transport_rejections_and_recovers(
    isolated_home, monkeypatch, caplog, consumer, failure
):
    owner, store, _, _, release, _ = component(isolated_home, "discord")
    configure_primary(owner, PRIMARY)
    state = release.managed_state
    old_public = legacy_identity(state, store)
    state.release_token = "retained-release"
    state.verified_hardware_hash = "hardware"
    state.verified_hardware_hash_salt_version = 1
    state.persist()
    before = state.snapshot()
    monkeypatch.delenv("PURIPULY_AGENT_BROKER_URL", raising=False)
    monkeypatch.setattr(wiring_agent_chat, "create_secret_store", lambda *_a, **_kw: store)
    private = "synthetic-private-response-or-certificate-details"
    calls, rotations = [], []
    fail = failure

    def respond(request):
        body = json.loads(request.content)
        path = request.url.path
        calls.append(path)
        if path == ROTATE:
            rotations.append(body)
            if fail == "edge":
                return httpx.Response(
                    403,
                    headers={
                        "cf-mitigated": "challenge",
                        "cf-ray": "1234567890abcdef-ICN",
                        "content-type": "application/json",
                    },
                    text=private,
                )
            if fail == "html":
                return httpx.Response(
                    403, headers={"content-type": "text/plain"}, text=f"<html>{private}</html>"
                )
            if fail == "interrupted_html":
                return httpx.Response(
                    403,
                    headers={"content-type": "text/plain"},
                    stream=InterruptedRotationBody(b"<ht", b"ml>" + private.encode()),
                )
            if fail == "tls":
                raise httpx.ConnectError(
                    private, request=request
                ) from ssl.SSLCertVerificationError(private)
            if fail == "proxy":
                error = httpx.ProxyError(private, request=request)
                error.connection_diagnostics = {"proxy_source": "env"}
                raise error
            status = "committed" if consumer == "agent" else "legacy_busy"
            return httpx.Response(200, json=rotation_reply(body, old_public, status))
        if consumer == "agent":
            assert path == TOKEN
            verify_token(body, rotations[-1]["new_public_key"])
            return token_response()
        assert path == "/v1/providers/openrouter/issue"
        assert body["device_public_key"] == old_public
        return httpx.Response(200, json={"openrouter_api_key": "retained-key"})

    if failure == "ca_file":
        monkeypatch.setenv("SSL_CERT_FILE", str(isolated_home / "not-a-real-ca.pem"))
        release.client = HttpManagedOpenRouterBrokerClient(PRIMARY)
        auth = wiring_agent_chat.compose_relay_token_owner(
            settings=owner, config_path=owner.path, installation_auth=release.installation_auth
        )
    else:
        release.client = HttpManagedOpenRouterBrokerClient(
            PRIMARY, transport=httpx.MockTransport(respond)
        )
        auth = token_owner(owner, respond, release.installation_auth)

    try:
        if consumer == "agent":
            with pytest.raises(AgentTransportError) as caught:
                await auth.get_token()
            assert (
                caught.value.code
                == {
                    "edge": "edge_challenge",
                    "html": "unexpected_html",
                    "interrupted_html": "unexpected_html",
                    "tls": "tls_failed",
                    "ca_file": "tls_failed",
                    "proxy": "proxy_failed",
                }[failure]
            )
            diagnostics = caught.value.evidence
        else:
            result = await release.ensure_key_for_llm_start()
            if failure == "ca_file":
                assert result.message_key == "discord_auth.error.network_configuration"
            else:
                assert result.behavior == ManagedOpenRouterReleaseBehavior.RETRY
            diagnostics = result.diagnostics.failure_diagnostics
        assert diagnostics is not None
        if failure in {"edge", "html", "interrupted_html"}:
            assert diagnostics.status_code == 403
            assert diagnostics.category == "invalid_response"
            assert diagnostics.fields["response_shape"] == (
                "edge_challenge" if failure == "edge" else "html"
            )
            if failure == "edge":
                assert diagnostics.fields["cf_ray"] == "1234567890abcdef-ICN"
        else:
            assert diagnostics.category == "network"
            if failure == "ca_file":
                assert diagnostics.fields["configuration_error"] == "invalid_tls_configuration"
                assert diagnostics.fields["dispatch_certainty"] == "not_dispatched"
            else:
                assert diagnostics.fields["network_error_kind"] == failure
        assert private not in repr(diagnostics) and private not in caplog.text
        assert calls == ([] if failure == "ca_file" else [ROTATE])
        assert state.snapshot() == before
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == old_public

        fail = None
        if failure == "ca_file":
            monkeypatch.delenv("SSL_CERT_FILE")
            release.client = HttpManagedOpenRouterBrokerClient(
                PRIMARY, transport=httpx.MockTransport(respond)
            )
            auth._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        if consumer == "agent":
            assert await auth.get_token() == "synthetic-token"
        else:
            assert (await release.ensure_key_for_llm_start()).api_key == "retained-key"
        assert_same_transition(rotations)
    finally:
        await auth.close()
        await release.close()


@pytest.mark.parametrize("first", ["agent", "retained"])
async def test_rotation_cooldown_is_shared_between_agent_and_retained_release(
    isolated_home, monkeypatch, first
):
    owner, store, _, _, release, _ = component(isolated_home, "discord")
    configure_primary(owner, PRIMARY)
    state = release.managed_state
    old_public = legacy_identity(state, store)
    state.release_token = "retained-release"
    state.verified_hardware_hash = "hardware"
    state.verified_hardware_hash_salt_version = 1
    state.persist()
    monkeypatch.delenv("PURIPULY_AGENT_BROKER_URL", raising=False)
    monkeypatch.setattr(wiring_agent_chat, "create_secret_store", lambda *_a, **_kw: store)
    now = [100.0]
    release.installation_auth = InstallationAuth(clock=lambda: now[0])
    release.monotonic_ms_provider = lambda: int(now[0] * 1000)
    rotations, calls = [], []

    def respond(request):
        body = json.loads(request.content)
        path = request.url.path
        calls.append(path)
        if path == ROTATE:
            rotations.append(body)
            receipt = rotation_reply(
                body, old_public, "legacy_busy" if len(rotations) <= 2 else "committed"
            )
            if len(rotations) == 1:
                return httpx.Response(
                    429,
                    headers={"retry-after": "99"},
                    json={
                        "error": {
                            "code": "rate_limited",
                            "class": "retryable",
                            "retry_after_ms": 7000,
                            "message": "synthetic-private-broker-detail",
                        }
                    },
                )
            return httpx.Response(200, json=receipt)
        if path == TOKEN:
            verify_token(body, rotations[-1]["new_public_key"])
            return token_response()
        assert path == "/v1/providers/openrouter/issue" and body["device_public_key"] == old_public
        return httpx.Response(200, json={"openrouter_api_key": "retained-key"})

    release.client = HttpManagedOpenRouterBrokerClient(
        PRIMARY, transport=httpx.MockTransport(respond)
    )
    auth = token_owner(owner, respond, release.installation_auth)
    auth._clock = lambda: now[0]

    async def reject(consumer):
        if consumer == "agent":
            with pytest.raises(AgentServiceError, match="service_rate_limited") as caught:
                await auth.get_token()
            diagnostics = caught.value.evidence
        else:
            result = await release.ensure_key_for_llm_start()
            assert result.behavior == ManagedOpenRouterReleaseBehavior.RETRY
            diagnostics = result.diagnostics.failure_diagnostics
        assert diagnostics.category == "rate_limit"
        assert diagnostics.status_code == 429
        assert diagnostics.retry_after_ms == 7000
        assert "synthetic-private-broker-detail" not in repr(diagnostics)

    try:
        await reject(first)
        await reject("retained" if first == "agent" else "agent")
        assert calls == [ROTATE]
        now[0] += 6
        assert (await release.ensure_key_for_llm_start()).retry_after_ms == 1000
        with pytest.raises(AgentServiceError, match="service_rate_limited"):
            await auth.get_token()
        assert calls == [ROTATE]
        assert state.release_token == "retained-release"
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == old_public
        now[0] += 1
        assert (await release.ensure_key_for_llm_start()).api_key == "retained-key"
        assert await auth.get_token() == "synthetic-token"
        assert calls == [ROTATE, ROTATE, "/v1/providers/openrouter/issue", ROTATE, TOKEN]
        assert_same_transition(rotations)
        assert store.get(managed_key_secret("discord")) == "retained-key"
    finally:
        await auth.close()
        await release.close()


async def test_agent_reconciles_committed_rotation_after_local_write_failure(
    isolated_home, monkeypatch
):
    owner, store, boundary, _, release, _ = component(isolated_home, "discord")
    configure_primary(owner, PRIMARY)
    old_public = legacy_identity(release.managed_state, store)
    boundary.fail_write = MANAGED_IDENTITY_ACTIVE_SEED_SECRET
    monkeypatch.delenv("PURIPULY_AGENT_BROKER_URL", raising=False)
    monkeypatch.setattr(wiring_agent_chat, "create_secret_store", lambda *_a, **_kw: boundary)
    rotations, tokens = [], []

    def respond(request):
        body = json.loads(request.content)
        if request.url.path == ROTATE:
            rotations.append(body)
            receipt = rotation_reply(body, old_public, "committed")
            if len(rotations) == 1:
                return httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    stream=InterruptedRotationBody(b'{"installation_id":'),
                )
            return httpx.Response(200, json=receipt)
        assert request.url.path == TOKEN
        verify_token(body, rotations[0]["new_public_key"])
        tokens.append(body)
        return token_response()

    auth = token_owner(owner, respond, release.installation_auth)
    try:
        with pytest.raises(AgentServiceError):
            await auth.get_token()
        assert len(rotations) == 2
        assert not tokens
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == old_public
    finally:
        await auth.close()
        await release.close()

    owner, store, boundary, _, release, _ = component(isolated_home, "discord", existing=True)
    auth = token_owner(owner, respond, release.installation_auth)
    try:
        assert await auth.get_token() == "synthetic-token"
        assert len(rotations) == 3 and len(tokens) == 1
        assert_same_transition(rotations)
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) is None
        assert release.managed_state.installation_id == INSTALLATION
    finally:
        await auth.close()
        await release.close()


async def test_discord_uses_one_rotated_key_for_oauth_issue_and_keeps_delivery_ack(
    isolated_home,
):
    owner, store, _, _, release, adapter = component(isolated_home, "discord")
    old_public = legacy_identity(release.managed_state, store)
    calls = []
    public = None
    operation_id = None

    def respond(request):
        nonlocal public, operation_id
        path, body = request.url.path, json.loads(request.content)
        calls.append(path)
        if path == ROTATE:
            public = body["new_public_key"]
            return httpx.Response(200, json=rotation_reply(body, old_public, "committed"))
        if path == "/v1/auth/discord/start":
            assert body["installation_id"] == INSTALLATION and body["device_public_key"] == public
            return httpx.Response(
                200,
                json={
                    "authorization_url": "https://discord.invalid/authorize?state=current-state",
                    "redirect_uri": body["redirect_uri"],
                    "oauth_session_expires_at": FUTURE,
                    "issue_nonce": "synthetic-nonce",
                    "fingerprint_salt": {"version": 1, "salt": "test-salt"},
                    "fingerprint_salt_version": 1,
                },
            )
        if path == "/v1/providers/openrouter/discord/issue":
            assert body["installation_id"] == INSTALLATION and body["device_public_key"] == public
            assert body["signature_alg"] == "ml-dsa-44"
            operation_id = body["operation_id"]
            transcript = "\n".join(
                (
                    "puripuly-heart:installation-proof:v2",
                    "ml-dsa-44",
                    "POST",
                    path,
                    "POST",
                    path,
                    INSTALLATION,
                    public,
                    body["state"],
                    encode_base64url(hashlib.sha256(body["code"].encode()).digest()),
                    body["redirect_uri"],
                    body["hardware_hash"],
                    str(body["hardware_hash_salt_version"]),
                    body["app_version"],
                    body["reason"],
                    str(body["budget_usd"]),
                    body["model"],
                    body["issue_nonce"],
                    body["signed_at"],
                )
            ).encode()
            ml_public(public).verify(decode_base64url(body["signature"]), transcript)
            return httpx.Response(
                200,
                json={
                    "installation_id": INSTALLATION,
                    "operation_id": operation_id,
                    "issue_source": "discord",
                    "openrouter_api_key": "managed-key",
                    "managed_credential_ref": "managed-ref",
                    "expires_at": FUTURE,
                    "delivery_ack_required": True,
                    "delivery_id": "owned-delivery",
                    "delivery_ack_token": "owned-ack",
                    "delivery_ack_expires_at": FUTURE,
                },
            )
        assert path == "/v1/providers/openrouter/managed-key-delivery/ack"
        assert_wire_ack_is_durable(owner, store, "discord", operation_id, body)
        return httpx.Response(200, json={"ok": True, "status": "acknowledged"})

    release.client = HttpManagedOpenRouterBrokerClient(
        PRIMARY, transport=httpx.MockTransport(respond)
    )
    try:
        result = await adapter.execute_discord(None)
        assert result.succeeded
        assert calls == [
            ROTATE,
            "/v1/auth/discord/start",
            "/v1/providers/openrouter/discord/issue",
            "/v1/providers/openrouter/managed-key-delivery/ack",
        ]
        active = load_existing_managed_identity_bundle(release.managed_state, store)
        assert active.device_public_key == public
        assert active.installation_id == INSTALLATION
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) is None
        assert store.get(managed_key_secret("discord")) == "managed-key"
        assert release.managed_state.pending_managed_operation_id is None
        assert release.managed_state.pending_delivery_ack_source is None
    finally:
        await release.close()


@pytest.mark.parametrize("pending_ack", [True, False])
async def test_old_pending_delivery_recovers_without_reading_proof_slots(
    isolated_home, pending_ack
):
    owner, store, boundary, broker, release, adapter = component(isolated_home, "discord")
    old_public = legacy_identity(release.managed_state, store)
    operation, installation_id = pending(
        owner,
        store,
        "discord",
        ack=broker.metadata(),
        key=broker.key,
        bound=True,
        stage_ack=pending_ack,
    )
    boundary.fail_read = MANAGED_IDENTITY_ACTIVE_SEED_SECRET
    if not pending_ack:
        broker.statuses = [broker.pending_delivery()]
    try:
        result = await adapter.execute_discord(None)
        assert result.succeeded
        assert [name for name, _ in broker.calls] == (["ack"] if pending_ack else ["status", "ack"])
        if not pending_ack:
            assert broker.calls[0][1].operation_id == operation
        assert boundary.fail_read == MANAGED_IDENTITY_ACTIVE_SEED_SECRET
        assert release.managed_state.installation_id == installation_id
        assert release.managed_state.pending_managed_operation_id is None
        assert store.get(MANAGED_DEVICE_PUBLIC_KEY_SECRET) == old_public
        assert store.get(managed_key_secret("discord")) == broker.key
    finally:
        await release.close()


async def test_trial_challenge_verify_and_status_use_existing_wire_fields_for_ml_proofs(
    isolated_home,
):
    _, _, _, _, release, _ = component(isolated_home, "discord")
    identity = await release.prepare_identity()
    public = ml_public(identity.device_public_key)
    signed_at = "2026-12-04T00:00:00.000Z"
    app_version = "test-version"
    calls = []

    def respond(request):
        method, path = request.method, request.url.path
        calls.append(path)
        domain = ["puripuly-heart:installation-proof:v2", "ml-dsa-44", method, path]
        if path == "/v1/trial/challenge":
            assert json.loads(request.content) == {
                "installation_id": identity.installation_id,
                "device_public_key": identity.device_public_key,
                "app_version": app_version,
            }
            return httpx.Response(
                200,
                json={
                    "challenge": "synthetic-challenge",
                    "challenge_expires_at": FUTURE,
                    "fingerprint_salt": {"version": 7, "salt": "synthetic"},
                },
            )
        if path == "/v1/trial/challenge/verify":
            body = json.loads(request.content)
            signature = body.pop("signature")
            assert body == {
                "installation_id": identity.installation_id,
                "device_public_key": identity.device_public_key,
                "challenge": "synthetic-challenge",
                "challenge_expires_at": FUTURE,
                "hardware_hash": "hardware",
                "app_version": app_version,
                "signed_at": signed_at,
            }
            transcript = "\n".join(
                [
                    *domain,
                    identity.installation_id,
                    identity.device_public_key,
                    "synthetic-challenge",
                    FUTURE,
                    "hardware",
                    app_version,
                    signed_at,
                ]
            )
            public.verify(decode_base64url(signature), transcript.encode())
            return httpx.Response(
                200,
                json={
                    "release_token": "synthetic-release-token",
                    "release_token_expires_at": FUTURE,
                },
            )
        assert method == "GET" and path == "/v1/trial/status"
        assert dict(request.url.params) == {"installation_id": identity.installation_id}
        assert request.headers["x-puripuly-timestamp"] == signed_at
        public.verify(
            decode_base64url(request.headers["x-puripuly-signature"]),
            "\n".join([*domain, identity.installation_id, signed_at]).encode(),
        )
        return httpx.Response(200, json={"managed_state": {"lifecycle": "pending_release"}})

    client = HttpManagedOpenRouterBrokerClient(PRIMARY, transport=httpx.MockTransport(respond))
    try:
        challenge = await client.challenge(
            installation_id=identity.installation_id,
            device_public_key=identity.device_public_key,
            app_version=app_version,
        )
        verified = await client.verify(
            identity.sign_verify_request(
                challenge=challenge.challenge,
                challenge_expires_at=challenge.challenge_expires_at,
                hardware_hash="hardware",
                app_version=app_version,
                signed_at=signed_at,
            )
        )
        assert verified.release_token == "synthetic-release-token"
        status = identity.sign_status_request(timestamp=signed_at)
        response = await client._request(
            "GET",
            path="/v1/trial/status",
            operation="status",
            params={"installation_id": status["installation_id"]},
            headers={
                "X-Puripuly-Timestamp": status["timestamp"],
                "X-Puripuly-Signature": status["signature"],
            },
        )
        assert response.json()["managed_state"]["lifecycle"] == "pending_release"
        assert calls == ["/v1/trial/challenge", "/v1/trial/challenge/verify", "/v1/trial/status"]
    finally:
        await client.close()
        await release.close()
