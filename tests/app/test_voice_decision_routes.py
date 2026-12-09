from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import replace

import httpx
import pytest

from puripuly_heart.app.wiring import wiring_voice_decision as wiring
from puripuly_heart.config.settings_vnext.schema import (
    AppSettingsVNext,
    ProviderVerificationEntry,
    SecretsIntent,
)
from puripuly_heart.core.llm.provider import SemaphoreLLMProvider
from puripuly_heart.core.managed_credential import (
    ManagedCredentialBinding,
    credential_binding_secret,
    managed_key_secret,
)
from puripuly_heart.core.openrouter_routing import OpenRouterProviderRouting
from puripuly_heart.core.runtime.provider_handle import ProviderRuntimeHandle
from puripuly_heart.core.translation_backend import LlmTranslationBackend
from puripuly_heart.core.voice_input.decision import DecisionUnavailable
from puripuly_heart.providers import decision
from puripuly_heart.providers.llm.openrouter import OpenRouterLLMProvider


def profile(*, connection="public_api", verified_key=None, state=None):
    s = AppSettingsVNext()
    translation = replace(
        s.intent.translation,
        model={"public_api": "index_translate_35b", "managed_china": "deepseek_v4_flash_41"}.get(
            connection, "gemma4_26b_31b"
        ),
        connection=connection,
        openrouter_selected_source=(
            "none"
            if connection == "public_api"
            else "byok" if connection == "openrouter_korea" else "managed"
        ),
    )
    verification = s.state.provider_verification
    if verified_key:
        verification = replace(
            verification,
            openrouter=ProviderVerificationEntry(
                status="verified",
                provider="openrouter",
                secret_key="openrouter_api_key",
                secret_fingerprint="sha256:" + hashlib.sha256(verified_key.encode()).hexdigest(),
                verifier_context={"flow": "key_probe"},
            ),
        )
    return replace(
        s,
        intent=replace(s.intent, translation=translation),
        state=replace(
            s.state,
            provider_verification=verification,
            managed_connection=state or s.state.managed_connection,
        ),
    )


def managed(source, **state_overrides):
    installation, ref, key = "owned-install", "issued-ref", "test-" + source
    state = replace(
        AppSettingsVNext().state.managed_connection,
        installation_id=installation,
        active_managed_credential_ref=ref,
        local_managed_claim_sources=(source,),
    )
    values = {
        managed_key_secret(source): key,
        credential_binding_secret(source): ManagedCredentialBinding.create(
            source=source,
            installation_id=installation,
            operation_id="o",
            delivery_id="d",
            managed_credential_ref=ref,
            credential=key,
        ).encode(),
        "openrouter_managed_user_id": "attribution",
        "openrouter_managed_user_installation_id": installation,
    }
    return replace(state, **state_overrides), values


@pytest.mark.parametrize("source", ["discord", "qq"])
@pytest.mark.parametrize("active", [False, True])
def test_bound_managed_key_and_attribution_do_not_depend_on_active_translation(
    source, active, monkeypatch
):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    state, values = managed(source)
    connection = ("managed_china" if source == "qq" else "managed") if active else "public_api"
    s = profile(connection=connection, state=state)
    adapter = wiring._openrouter(s, wiring._Reader(values.get))
    assert (
        isinstance(adapter, decision.DeciderDecisions)
        and adapter.api_key == "test-" + source
        and adapter.user == "attribution"
    )
    values["openrouter_managed_user_installation_id"] = "other-install"
    assert wiring._openrouter(s, wiring._Reader(values.get)).user is None


@pytest.mark.parametrize(
    "failure",
    [
        "expiry",
        "claimed_by_other",
        "opposite_key",
        "ref",
        "installation",
        "wrong_key",
        "pending",
        "ack",
        "missing_key",
    ],
)
def test_managed_denials_do_not_trigger_release_or_fallback_to_other_key(failure):
    state, values = managed("discord")
    if failure == "expiry":
        state = replace(state, active_managed_expires_at="2020-01-01T00:00:00Z")
    if failure == "claimed_by_other":
        state = replace(state, local_managed_claim_sources=("qq",))
    if failure == "opposite_key":
        values[managed_key_secret("qq")] = "other"
    if failure == "ref":
        state = replace(state, active_managed_credential_ref="changed")
    if failure == "installation":
        state = replace(state, installation_id="different")
    if failure == "wrong_key":
        values[managed_key_secret("discord")] = "not-issued"
    if failure == "pending":
        state = replace(
            state,
            pending_managed_operation_id="ph-mop-v1_pending",
            pending_managed_operation_source="discord",
            pending_managed_operation_installation_id="owned-install",
        )
    if failure == "ack":
        state = replace(
            state,
            pending_delivery_ack_source="discord",
            pending_delivery_ack_delivery_id="delivery",
            pending_delivery_ack_managed_credential_ref="issued-ref",
            pending_delivery_ack_expires_at="2099-01-01T00:00:00Z",
        )
    if failure == "missing_key":
        values.pop(managed_key_secret("discord"))
    values["openrouter_api_key"] = "valid-other"
    s = profile(connection="managed", state=state, verified_key="valid-other")
    assert wiring._openrouter(s, wiring._Reader(values.get)) is None


def test_unselected_connection_requires_exactly_one_completed_source(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    reader_values = {"openrouter_api_key": "verified"}
    read = wiring._Reader(reader_values.get)
    s = profile(verified_key="verified")
    assert wiring._openrouter(s, read).api_key == "verified"
    reader_values["openrouter_api_key"] = "unverified"
    assert wiring._openrouter(s, read) is None
    reader_values[managed_key_secret("qq")] = "legacy-issued"
    assert wiring._openrouter(s, read).api_key == "legacy-issued"
    reader_values["openrouter_api_key"] = "verified"
    with pytest.raises(DecisionUnavailable, match="ambiguous_openrouter_account"):
        wiring._openrouter(s, read)
    explicit = profile(connection="openrouter_korea", verified_key="verified")
    assert wiring._openrouter(explicit, read).api_key == "verified"
    del reader_values["openrouter_api_key"]
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-bound")
    assert wiring._openrouter(explicit, read) is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "verified")
    assert wiring._openrouter(explicit, read).api_key == "verified"


async def test_discovery_with_no_connections_does_not_initialize_disposable_store(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "synthetic")
    s = profile()
    s = replace(
        s,
        intent=replace(
            s.intent,
            secrets=SecretsIntent(
                backend="encrypted_file", encrypted_file_path="never-created.json"
            ),
        ),
    )
    owner = wiring.compose_decisions(
        settings=lambda: s,
        config_path=tmp_path / "settings.json",
        active_runtime=lambda _: None,
        observe=lambda _: None,
    )
    result = await owner.interpret("What settings are active?")
    assert (
        result.status == "unavailable" and result.reason == "connect_verified_gemini_or_openrouter"
    )
    assert list(tmp_path.iterdir()) == []
    await owner.close()


@pytest.mark.parametrize(
    "active,wrong_route,changed,rejected,expected",
    [
        (True, False, False, False, "accepted"),
        (True, False, False, True, "rejected"),
        (False, False, False, False, "unavailable"),
        (True, True, False, False, "unavailable"),
        (True, False, True, False, "unavailable"),
        (True, False, "outer", False, "unavailable"),
        (True, False, "permit_owner", False, "unavailable"),
    ],
)
async def test_only_current_attached_kt_pair_qualifies_after_decider_failure(
    monkeypatch, tmp_path, active, wrong_route, changed, rejected, expected
):
    s = profile(connection="openrouter_korea", verified_key="test-key")
    read = {"openrouter_api_key": "test-key"}.get
    monkeypatch.setattr(wiring, "read_secret_snapshot", lambda *_a, **_k: read)
    provider = OpenRouterLLMProvider(
        api_key="test-key",
        model=decision.KT_MODEL,
        provider_routing=(
            OpenRouterProviderRouting.DEFAULT
            if wrong_route
            else OpenRouterProviderRouting.GEMMA4_31B_KOREA
        ),
    )
    wrapper = SemaphoreLLMProvider(provider, asyncio.Semaphore(1), "openrouter", decision.KT_MODEL)
    backend = LlmTranslationBackend(wrapper)
    runtime = ProviderRuntimeHandle(name="controlled-translation", provider=backend)
    calls = []

    async def handle(request):
        nonlocal active
        data = json.loads(request.content)
        calls.append(request.url.path)
        if request.url.path == "/api/alpha/decisions":
            return httpx.Response(429)
        assert data["model"] == decision.KT_MODEL and data["provider"] == {
            "only": ["kt"],
            "require_parameters": True,
            "allow_fallbacks": False,
        }
        assert data["response_format"]["json_schema"]["strict"] is True
        if changed == "outer":
            runtime.attach_provider_reference(LlmTranslationBackend(wrapper))
        elif changed == "permit_owner":
            backend.provider = SemaphoreLLMProvider(provider, asyncio.Semaphore(1))
        elif changed:
            active = False
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "blocks": (
                                        []
                                        if rejected
                                        else [
                                            [{"intent": "toggle_listen", "argument": False}],
                                            [{"intent": "status", "argument": None}],
                                        ]
                                    )
                                }
                            )
                        },
                    }
                ]
            },
        )

    async def client():
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(decision, "open_client", client)
    owner = wiring.compose_decisions(
        settings=lambda: s,
        config_path=tmp_path / "s.json",
        active_runtime=lambda _: runtime if active else None,
        observe=lambda _: None,
    )
    result = await owner.interpret("聞き取りを止めて、それから状態を教えて")
    assert result.status == expected
    if expected in ("accepted", "rejected") or changed:
        assert result.route == "active_kt_gemma" and calls == [
            "/api/alpha/decisions",
            "/api/v1/chat/completions",
        ]
    else:
        assert calls == ["/api/alpha/decisions"]
    assert (runtime.provider is backend) == (changed != "outer")
    assert runtime.generation == 0
    await owner.close()


@pytest.mark.parametrize("source", ["byok", "discord", "qq"])
async def test_completed_account_reaches_pinned_decisions_without_issuance(
    tmp_path, monkeypatch, source
):
    state, values = managed(source if source != "byok" else "discord")
    s = profile(state=state)
    if source == "byok":
        s = profile(verified_key="test-byok")
        values = {"openrouter_api_key": "test-byok"}
    monkeypatch.setattr(wiring, "read_secret_snapshot", lambda *_a, **_k: values.get)
    calls = []

    async def handle(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body.get("user"), request.headers["Authorization"]))
        answers = (
            {"scope": "complete", "n": "1", "first": "status", "last": "status"}
            if "scope" in body["questions"]
            else {"audit": "clear"}
        )
        return httpx.Response(
            200,
            json={
                "model": decision.DECIDER_MODEL,
                "provider": "Perplexity",
                "usage": {"cost": 0},
                "answers": {k: {"type": "choice", "choice": v} for k, v in answers.items()},
            },
        )

    async def client():
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(decision, "open_client", client)
    owner = wiring.compose_decisions(
        settings=lambda: s,
        config_path=tmp_path / "fixture.json",
        active_runtime=lambda _: None,
        observe=lambda _: None,
    )
    result = await owner.interpret("Tell me my current status.")
    await owner.close()
    assert result.status == "accepted" and result.plan.blocks[0][0].intent == "status"
    assert (
        calls
        == [
            (
                "/api/alpha/decisions",
                None if source == "byok" else "attribution",
                "Bearer test-" + source,
            )
        ]
        * 2
    )


@pytest.mark.parametrize("source", ["qq", "discord"])
@pytest.mark.parametrize("marker", ["operation", "ack"])
def test_source_scoped_pending_matters_for_selected_and_ambiguous_accounts(source, marker):
    state, values = managed(source)
    other = "discord" if source == "qq" else "qq"

    def pending(which):
        if marker == "operation":
            return replace(
                state,
                pending_managed_operation_id="ph-mop-v1_pending",
                pending_managed_operation_source=which,
                pending_managed_operation_installation_id=state.installation_id,
            )
        return replace(
            state,
            pending_delivery_ack_source=which,
            pending_delivery_ack_delivery_id="pending",
            pending_delivery_ack_managed_credential_ref="pending-ref",
            pending_delivery_ack_expires_at="2099-01-01T00:00:00Z",
        )

    selected = "managed_china" if source == "qq" else "managed"
    values["openrouter_api_key"] = "synthetic-byok"
    reader = wiring._Reader(values.get)
    opposite = pending(other)
    assert (
        wiring._openrouter(profile(connection=selected, state=opposite), reader).api_key
        == "test-" + source
    )
    with pytest.raises(DecisionUnavailable, match="ambiguous_openrouter_account"):
        wiring._openrouter(profile(state=opposite, verified_key="synthetic-byok"), reader)
    assert (
        wiring._openrouter(
            profile(connection=selected, state=pending(source), verified_key="synthetic-byok"),
            reader,
        )
        is None
    )


@pytest.mark.parametrize(
    ("stored", "env", "verified", "expected"),
    [
        ({"google_api_key": "retired"}, None, "retired", None),
        ({"google_api_key": "retired"}, "bound-env", "bound-env", "bound-env"),
        (
            {"gemini_transcribe_api_key": "compat", "google_api_key": "retired"},
            None,
            "compat",
            "compat",
        ),
    ],
)
def test_gemini_connects_only_with_supported_read_only_credential_sources(
    monkeypatch, stored, env, verified, expected
):
    if env:
        monkeypatch.setenv("GEMINI_API_KEY", env)
    else:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s = profile()
    entry = ProviderVerificationEntry(
        status="verified",
        provider="gemini",
        secret_key="gemini_api_key",
        secret_fingerprint="sha256:" + hashlib.sha256(verified.encode()).hexdigest(),
        verifier_context={"flow": "key_probe"},
    )
    s = replace(
        s,
        state=replace(
            s.state, provider_verification=replace(s.state.provider_verification, gemini=entry)
        ),
    )

    def read(key):
        assert key != "google_api_key"
        return stored.get(key)

    adapter = wiring._gemini(s, wiring._Reader(read))
    assert (adapter.api_key if adapter is not None else None) == expected


@pytest.mark.parametrize("old_source", ["managed", "byok"])
async def test_new_account_cannot_receive_earlier_transcript_after_transient_failure(
    monkeypatch, tmp_path, old_source
):
    if old_source == "managed":
        state, values = managed("discord")
        current = profile(connection="managed", state=state)
        key_a = "test-discord"
    else:
        key_a = "synthetic-A"
        current = profile(connection="openrouter_korea", verified_key=key_a)
        values = {"openrouter_api_key": key_a}
    key_b = "synthetic-B"
    profile_b = profile(connection="openrouter_korea", verified_key=key_b)
    provider = OpenRouterLLMProvider(
        api_key=key_b,
        model=decision.KT_MODEL,
        provider_routing=OpenRouterProviderRouting.GEMMA4_31B_KOREA,
    )
    wrapper = SemaphoreLLMProvider(provider, asyncio.Semaphore(1), "openrouter", decision.KT_MODEL)
    handle_b = ProviderRuntimeHandle(
        name="active-new-account", provider=LlmTranslationBackend(wrapper)
    )
    monkeypatch.setattr(wiring, "read_secret_snapshot", lambda *_a, **_k: values.get)
    calls = []

    async def handle(req):
        nonlocal current
        data = json.loads(req.content)
        key = req.headers["authorization"].removeprefix("Bearer ")
        transcript = data.get("state") or data["messages"][-1]["content"]
        calls.append(
            (req.url.path, key, "old-speaker" if "old-speaker" in transcript else "fresh-speaker")
        )
        if req.url.path == "/api/alpha/decisions":
            current = profile_b
            values["openrouter_api_key"] = key_b
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"blocks": [[{"intent": "status", "argument": None}]]}
                            )
                        },
                    }
                ]
            },
        )

    release = asyncio.Event()

    class HoldChatClose(httpx.MockTransport):
        async def handle_async_request(self, request):
            self.chat = request.url.path == "/api/v1/chat/completions"
            return await super().handle_async_request(request)

        async def aclose(self):
            if getattr(self, "chat", False):
                await release.wait()
            await super().aclose()

    async def client():
        return httpx.AsyncClient(transport=HoldChatClose(handle))

    monkeypatch.setattr(decision, "open_client", client)
    owner = wiring.compose_decisions(
        settings=lambda: current,
        config_path=tmp_path / "unused.json",
        active_runtime=lambda s: handle_b if s is profile_b else None,
        observe=lambda _: None,
    )
    try:
        old = await owner.interpret("Report status for old-speaker")
        assert old.status == "unavailable" and old.plan is None
        assert calls == [("/api/alpha/decisions", key_a, "old-speaker")]
        fresh = await owner.interpret("Report status for fresh-speaker")
        assert fresh.status == "accepted" and fresh.route == "active_kt_gemma"
        assert calls[1:] == [
            ("/api/alpha/decisions", key_b, "fresh-speaker"),
            ("/api/v1/chat/completions", key_b, "fresh-speaker"),
        ]
        assert wrapper.semaphore.locked()
        drain = asyncio.create_task(owner.close())
        await asyncio.sleep(0)
        assert not drain.done() and wrapper.semaphore.locked()
        release.set()
        await asyncio.wait_for(drain, 0.5)
        assert not wrapper.semaphore.locked()
    finally:
        release.set()
        await owner.close()
