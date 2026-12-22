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
from puripuly_heart.core.managed_credential import (
    ManagedCredentialBinding,
    credential_binding_secret,
    managed_key_secret,
)
from puripuly_heart.core.voice_input.decision import DecisionUnavailable
from puripuly_heart.providers import decision

REQUEST = "Could you paint me a picture of my current status please"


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
    assert adapter.api_key == "test-" + source and adapter.user == "attribution"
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
        observe=lambda _: None,
    )
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "unavailable" and result.reason == "connect_voice_classifier"
    assert list(tmp_path.iterdir()) == []


def compose(monkeypatch, tmp_path, settings, values, handle, *, before_dispatch=None):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(wiring, "read_secret_snapshot", lambda *_a, **_k: values.get)

    async def client():
        if before_dispatch:
            before_dispatch()
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(decision, "open_client", client)
    return wiring.compose_decisions(
        settings=settings,
        config_path=tmp_path / "fixture.json",
        observe=lambda _: None,
    )


def reply(request, *, apply=True):
    questions = json.loads(request.content)["questions"]
    choices = {k: next(iter(q["criteria"])) for k, q in questions.items()}
    if apply:
        choices.update(scope="apply", status="yes")
    return {
        "model": decision.DECIDER_MODEL,
        "provider": "Perplexity",
        "usage": {"cost": 0},
        "answers": {k: {"type": "choice", "choice": v} for k, v in choices.items()},
    }


@pytest.mark.parametrize("source", ["byok", "discord", "qq"])
async def test_completed_account_reaches_pinned_decisions_without_issuance(
    tmp_path, monkeypatch, source
):
    if source == "byok":
        s = profile(verified_key="test-byok")
        values = {"openrouter_api_key": "test-byok"}
    else:
        state, values = managed(source)
        s = profile(state=state)
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json=reply(request))

    owner = compose(monkeypatch, tmp_path, lambda: s, values, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "accepted" and result.route == "openrouter_decider"
    assert [goal.intent for goal in result.settings.goals] == ["status"]
    (request,) = calls
    assert request.method == "POST" and str(request.url) == decision.DECIDER_ENDPOINT
    assert request.headers["Authorization"] == "Bearer test-" + source
    body = json.loads(request.content)
    assert body["model"] == "perplexity/pplx-decider-v1.3:free"
    assert body["provider"] == {"only": ["perplexity"], "allow_fallbacks": False}
    assert body.get("user") == (None if source == "byok" else "attribution")
    assert REQUEST in body["state"] and "test-" + source not in body["state"]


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
    ("failure", "reason"),
    [
        (401, "check_classifier_access"),
        (402, "free_route_unavailable"),
        (404, "free_route_unavailable"),
        (410, "free_route_unavailable"),
        (429, "temporary_provider_failure"),
        (503, "temporary_provider_failure"),
        ("timeout", "temporary_provider_failure"),
        ("refusal", None),
    ],
)
async def test_route_failure_or_refusal_never_retries_and_next_turn_can_recover(
    monkeypatch, tmp_path, failure, reason
):
    s = profile(connection="openrouter_korea", verified_key="verified")
    values = {"openrouter_api_key": "verified"}
    calls = []

    def handle(request):
        calls.append(str(request.url))
        if len(calls) == 1:
            if failure == "timeout":
                raise httpx.ReadTimeout("private transport details")
            if failure == "refusal":
                return httpx.Response(200, json=reply(request, apply=False))
            return httpx.Response(failure, text="private error details")
        return httpx.Response(200, json=reply(request))

    owner = compose(monkeypatch, tmp_path, lambda: s, values, handle)
    try:
        first = await owner.interpret(REQUEST)
        assert first.settings is None and calls == [decision.DECIDER_ENDPOINT]
        if failure == "refusal":
            assert first.status == "rejected"
        else:
            assert first.status == "unavailable" and first.reason == reason
        fresh = await owner.interpret(REQUEST)
        assert fresh.status == "accepted" and calls == [decision.DECIDER_ENDPOINT] * 2
    finally:
        await owner.close()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"model": "perplexity/pplx-decider-v1.3"}, "classifier_model_unverified"),
        ({"model": None}, "classifier_model_unverified"),
        ({"provider": "Other"}, "classifier_provider_unverified"),
        ({"provider": None}, "classifier_provider_unverified"),
        ({"usage": None}, "classifier_cost_unverified"),
        ({"usage": {}}, "classifier_cost_unverified"),
        ({"usage": {"cost": "0"}}, "classifier_cost_unverified"),
        ({"usage": {"cost": False}}, "classifier_cost_unverified"),
        ({"usage": {"cost": 0.01}}, "classifier_cost_nonzero"),
        ({"usage": {"cost": "underflow"}}, "classifier_cost_nonzero"),
    ],
)
async def test_unverified_route_discards_actionable_answers(monkeypatch, tmp_path, change, reason):
    s = profile(verified_key="verified")
    calls = []

    def handle(request):
        calls.append(request)
        content = json.dumps(reply(request) | change).replace('"underflow"', "1e-400")
        return httpx.Response(200, content=content)

    owner = compose(monkeypatch, tmp_path, lambda: s, {"openrouter_api_key": "verified"}, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "unavailable" and result.reason == reason
    assert result.settings is None and len(calls) == 1


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("extra", "answer_keys"),
        ("missing", "answer_keys"),
        ("wrong_type", "no_choice"),
        ("unknown", "unknown_choice"),
        ("duplicate", "duplicate_field"),
        ("invalid_number", "invalid_json"),
    ],
)
async def test_malformed_batch_is_not_a_partial_command(monkeypatch, tmp_path, fault, reason):
    s = profile(verified_key="verified")
    calls = []

    def handle(request):
        calls.append(request)
        data = reply(request)
        answers = data["answers"]
        if fault == "extra":
            answers["extra"] = answers["status"]
        elif fault == "missing":
            del answers["status"]
        elif fault == "wrong_type":
            answers["status"]["type"] = "text"
        elif fault == "unknown":
            answers["status"]["choice"] = "not-a-choice"
        elif fault == "duplicate":
            content = json.dumps(data).replace('"answers":', '"answers": {}, "answers":')
            return httpx.Response(200, content=content)
        elif fault == "invalid_number":
            data["usage"]["input_tokens"] = float("nan")
            return httpx.Response(200, content=json.dumps(data))
        return httpx.Response(200, json=data)

    owner = compose(monkeypatch, tmp_path, lambda: s, {"openrouter_api_key": "verified"}, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "rejected" and result.reason == reason
    assert result.settings is None and len(calls) == 1


@pytest.mark.parametrize("stage", ["pre_dispatch", "in_flight"])
@pytest.mark.parametrize("change", ["settings", "key", "source", "attribution", "receipt"])
async def test_changed_identity_blocks_stale_dispatch_and_acceptance(
    monkeypatch, tmp_path, stage, change
):
    current = profile()
    values = {managed_key_secret("discord"): "test-original"}
    if change in {"attribution", "receipt"}:
        state, values = managed("discord")
        current = profile(state=state)
    calls = []

    def replace_identity():
        nonlocal current
        if change == "settings":
            current = profile(connection="openrouter_korea", verified_key="test-new")
            values["openrouter_api_key"] = "test-new"
        elif change == "key":
            values[managed_key_secret("discord")] = "test-new"
        elif change == "source":
            values[managed_key_secret("qq")] = values.pop(managed_key_secret("discord"))
        elif change == "receipt":
            del values[credential_binding_secret("discord")]
        else:
            values["openrouter_managed_user_id"] = "changed"

    def handle(request):
        calls.append(request.headers["Authorization"])
        if stage == "in_flight":
            replace_identity()
        return httpx.Response(200, json=reply(request))

    owner = compose(
        monkeypatch,
        tmp_path,
        lambda: current,
        values,
        handle,
        before_dispatch=replace_identity if stage == "pre_dispatch" else None,
    )
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "unavailable" and result.settings is None
    assert result.reason == ("settings_changed" if change == "settings" else "credential_changed")
    original = "test-discord" if change in {"attribution", "receipt"} else "test-original"
    assert calls == ([] if stage == "pre_dispatch" else ["Bearer " + original])


GEMINI_KEY = "test-gemini"


def with_gemini(settings, key=GEMINI_KEY):
    entry = ProviderVerificationEntry(
        status="verified",
        provider="gemini",
        secret_key="gemini_api_key",
        secret_fingerprint="sha256:" + hashlib.sha256(key.encode()).hexdigest(),
        verifier_context={"flow": "key_probe"},
    )
    verification = replace(settings.state.provider_verification, gemini=entry)
    return replace(settings, state=replace(settings.state, provider_verification=verification))


def gemini_reply(request, *, scope="apply", confidence=0.99):
    answers = reply(request)["answers"]
    answers["scope"] = {"type": "choice", "choice": scope, "confidence": confidence}
    return {"answers": answers, "usage": {"total_input_tokens": 2900, "total_output_tokens": 0}}


async def test_gemini_alone_interprets_without_an_openrouter_account(tmp_path, monkeypatch):
    s = with_gemini(profile())
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json=gemini_reply(request))

    owner = compose(monkeypatch, tmp_path, lambda: s, {"gemini_api_key": GEMINI_KEY}, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "accepted" and result.route == "gemini_decision"
    assert [goal.intent for goal in result.settings.goals] == ["status"]
    (request,) = calls
    assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert request.headers["x-goog-api-key"] == GEMINI_KEY
    assert "Authorization" not in request.headers
    body = json.loads(request.content)
    assert body.keys() == {"model", "input", "questions"}
    assert body["model"] == "gemini-decision-2" and REQUEST in body["input"]


@pytest.mark.parametrize("failure", [401, 402, 404, 429, 503, "timeout", "paid"])
async def test_unavailable_decider_falls_back_to_gemini(monkeypatch, tmp_path, failure):
    s = with_gemini(profile(verified_key="verified"))
    values = {"openrouter_api_key": "verified", "gemini_api_key": GEMINI_KEY}
    calls = []

    def handle(request):
        calls.append(request.url.host)
        if request.url.host != "openrouter.ai":
            return httpx.Response(200, json=gemini_reply(request))
        if failure == "timeout":
            raise httpx.ReadTimeout("private transport details")
        if failure == "paid":
            return httpx.Response(200, json=reply(request) | {"usage": {"cost": 0.01}})
        return httpx.Response(failure, text="private error details")

    owner = compose(monkeypatch, tmp_path, lambda: s, values, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "accepted" and result.route == "gemini_decision"
    assert calls == ["openrouter.ai", "generativelanguage.googleapis.com"]


async def test_stalled_decider_leaves_time_for_gemini(monkeypatch, tmp_path):
    s = with_gemini(profile(verified_key="verified"))
    values = {"openrouter_api_key": "verified", "gemini_api_key": GEMINI_KEY}
    monkeypatch.setattr(wiring, "_DECIDER_LIMIT_BEFORE_GEMINI", 0.2)

    async def handle(request):
        if request.url.host == "openrouter.ai":
            await asyncio.Event().wait()
        return httpx.Response(200, json=gemini_reply(request))

    owner = compose(monkeypatch, tmp_path, lambda: s, values, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "accepted" and result.route == "gemini_decision"


@pytest.mark.parametrize("answer", ["refusal", "malformed"])
async def test_decider_rejection_is_not_retried_with_gemini(monkeypatch, tmp_path, answer):
    s = with_gemini(profile(verified_key="verified"))
    values = {"openrouter_api_key": "verified", "gemini_api_key": GEMINI_KEY}
    calls = []

    def handle(request):
        calls.append(request.url.host)
        data = reply(request, apply=False)
        if answer == "malformed":
            del data["answers"]["status"]
        return httpx.Response(200, json=data)

    owner = compose(monkeypatch, tmp_path, lambda: s, values, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "rejected" and result.settings is None
    assert calls == ["openrouter.ai"]


@pytest.mark.parametrize("stored", ["replaced", None])
async def test_gemini_requires_the_verified_key(monkeypatch, tmp_path, stored):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s = with_gemini(profile())
    calls = []
    owner = compose(
        monkeypatch, tmp_path, lambda: s, {"gemini_api_key": stored}, lambda r: calls.append(r)
    )
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert result.status == "unavailable" and result.reason == "connect_voice_classifier"
    assert calls == []


@pytest.mark.parametrize(
    ("response", "status", "reason"),
    [
        ({"scope": "apply", "confidence": 0.51}, "rejected", "uncertain_scope"),
        ({"scope": "apply", "confidence": None}, "rejected", "no_confidence"),
        ({"scope": "conditional"}, "rejected", "conditional"),
        ((400, "safety"), "rejected", "provider_refusal"),
        ((400, "invalid_argument"), "unavailable", "check_classifier_access"),
        ((403, "permission_denied"), "unavailable", "check_classifier_access"),
        ((429, "too_many_requests"), "unavailable", "temporary_provider_failure"),
    ],
)
async def test_gemini_failure_never_produces_settings(
    monkeypatch, tmp_path, response, status, reason
):
    s = with_gemini(profile())

    def handle(request):
        if isinstance(response, dict):
            return httpx.Response(200, json=gemini_reply(request, **response))
        return httpx.Response(response[0], json={"error": {"code": response[1], "message": "x"}})

    owner = compose(monkeypatch, tmp_path, lambda: s, {"gemini_api_key": GEMINI_KEY}, handle)
    result = await owner.interpret(REQUEST)
    await owner.close()
    assert (result.status, result.reason, result.settings) == (status, reason, None)
