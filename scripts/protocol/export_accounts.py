from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from puripuly_heart.app.ports.broker_client import (  # noqa: E402
    ManagedKeyDeliveryAckRequest,
    QqManagedAssertionRequest,
)
from puripuly_heart.app.services import qq_managed_auth  # noqa: E402
from puripuly_heart.app.services.managed.managed_auth import (  # noqa: E402
    QQ_AUTH_DIALOG_MESSAGE_KEY_BY_SERVICE_KEY,
)
from puripuly_heart.app.services.managed.managed_usage import ManagedUsageOwner  # noqa: E402
from puripuly_heart.app.wiring.wiring_managed_auth_factory import (  # noqa: E402
    _discord_message_key_for_release_error,
    _managed_trial,
)
from puripuly_heart.core.hardware_fingerprint import compute_hardware_hash  # noqa: E402
from puripuly_heart.core.managed_credential import (  # noqa: E402
    ManagedCredentialBinding,
    credential_binding_secret,
    managed_key_secret,
)
from puripuly_heart.core.openrouter import (  # noqa: E402
    managed_openrouter_release as release,
)
from puripuly_heart.core.openrouter import (
    managed_operation_rejections as rejections,
)
from puripuly_heart.core.openrouter.managed_openrouter_broker_client import (  # noqa: E402
    HttpManagedOpenRouterBrokerClient,
)
from puripuly_heart.core.openrouter.openrouter_handoff import is_effectively_exhausted  # noqa: E402
from puripuly_heart.core.openrouter.openrouter_metadata import OpenRouterKeyMetadata  # noqa: E402

VALUES = ROOT / "protocol" / "values" / "accounts"
INSTALLATION = "01961ad7-a7c1-7000-8000-0123456789ab"
OPERATION = "ph-mop-v1_" + "a" * 32
OTHER_OPERATION = "ph-mop-v1_" + "b" * 32
TOKEN = "t" * 43
KEY = "sk-or-v1-synthetic"
DELIVERY = {
    "delivery_ack_required": True,
    "delivery_id": "delivery-1",
    "managed_credential_ref": "reference-1",
    "delivery_ack_token": "ack-token-1",
    "delivery_ack_expires_at": "2026-01-01T00:10:00.000Z",
}
CREDENTIAL = {"openrouter_api_key": KEY, "expires_at": "2026-06-01T00:00:00.000Z", **DELIVERY}


def error(code: str, kind: str, subcode: str | None = None, **more: object) -> dict[str, object]:
    return {
        "error": {
            "code": code,
            "class": kind,
            "subcode": subcode,
            "retry_after_ms": None,
            "message": "refused",
            **more,
        }
    }


def state(name: str, action: str, **more: object) -> dict[str, object]:
    return {
        "operation_id": OPERATION,
        "installation_id": INSTALLATION,
        "state": name,
        "client_action": action,
        **more,
    }


def answer(status: int, body: object, **headers: str) -> dict[str, object]:
    text = body if isinstance(body, str) else json.dumps(body, separators=(",", ":"))
    kind = "text/html" if text.startswith("<") else "application/json"
    named = {name.replace("_", "-"): value for name, value in headers.items()}
    return {"status": status, "headers": {"content-type": kind, **named}, "body": text}


REFUSALS = [
    answer(400, error("invalid_request", "terminal")),
    answer(400, error("invalid_request", "terminal", "operation_unknown")),
    answer(400, {"code": "invalid_request", "message": "flat"}),
    answer(401, error("challenge_invalid", "security_fail")),
    answer(401, error("challenge_invalid", "security_fail", "timestamp_skew")),
    answer(401, error("challenge_invalid", "security_fail", "discord_oauth_session_consumed")),
    answer(401, error("invalid_request", "security_fail", "qq_credential_invalid")),
    answer(403, error("trial_not_eligible", "security_fail", "discord_session_binding_mismatch")),
    answer(403, error("trial_not_eligible", "terminal", "discord_account_too_new")),
    answer(403, "<html><body>blocked</body></html>"),
    answer(403, "", cf_mitigated="challenge"),
    answer(404, error("trial_not_eligible", "terminal")),
    answer(409, error("trial_not_eligible", "terminal", "discord_lifetime_used")),
    answer(409, error("trial_not_eligible", "terminal", "discord_account_too_new")),
    answer(409, error("trial_not_eligible", "terminal", "discord_email_unverified")),
    answer(409, error("trial_not_eligible", "terminal", "hardware_duplicate")),
    answer(409, error("trial_not_eligible", "terminal", "installation_binding_mismatch")),
    answer(409, error("trial_not_eligible", "terminal", "device_public_key_registered")),
    answer(409, error("trial_not_eligible", "terminal", "installation_upgrade_required")),
    answer(409, error("trial_not_eligible", "terminal", "discord_legacy_cleanup_required")),
    answer(409, error("trial_not_eligible", "terminal", "qq_lifetime_used")),
    answer(409, error("trial_not_eligible", "terminal", "qq_identity_mismatch")),
    answer(409, error("trial_unavailable", "retryable", "discord_oauth_session_processing")),
    answer(409, error("trial_unavailable", "retryable", "discord_installation_already_issuing")),
    answer(409, error("trial_unavailable", "retryable", "qq_already_issuing", retry_after_ms=9000)),
    answer(410, error("challenge_expired", "retryable", "discord_oauth_session_expired")),
    answer(410, error("challenge_expired", "retryable", "discord_oauth_failed")),
    answer(410, error("challenge_expired", "terminal", "release_token_expired")),
    answer(410, {"code": "authorization_expired"}),
    answer(410, {"code": "resume_issuance_unavailable"}),
    answer(429, error("rate_limited", "retryable", retry_after_ms=1500)),
    answer(429, error("rate_limited", "retryable"), retry_after="7"),
    answer(429, ""),
    answer(429, "", retry_after="99999999999"),
    answer(500, error("internal_error", "retryable")),
    answer(500, error("internal_error", "terminal")),
    answer(503, error("trial_unavailable", "retryable", retry_after_ms=90_000_000)),
    answer(503, error("trial_unavailable", "retryable", "entitlement_reservation_failed")),
    answer(503, error("issuance_suspended", "retryable", "global_cap_reached")),
    answer(503, error("issuance_suspended", "retryable", retry_after_ms=60_000)),
    answer(503, error("something_new", "retryable")),
    answer(503, error("trial_unavailable", "unheard_of")),
    answer(503, error("trial_unavailable", "retryable", 7)),
    answer(503, {"code": "trial_unavailable"}),
    answer(502, "<!doctype html><title>bad gateway</title>"),
    answer(500, "not json"),
    answer(
        403,
        {**error("challenge_invalid", "security_fail"), "managed_state": {"lifecycle": "revoked"}},
    ),
    answer(
        409,
        {**error("trial_not_eligible", "terminal"), "managed_state": {"lifecycle": "revoked"}},
    ),
    answer(200, "not json"),
    answer(200, [1]),
    answer(200, {}),
]
STATES = [
    *(answer(200, state(name, "wait")) for name in ("AUTHENTICATED", "ISSUE_READY", "CREATING")),
    *(answer(200, state(name, "wait")) for name in ("CREATE_UNKNOWN", "RECONCILING", "CLEAN")),
    answer(200, state("CLEANUP_REQUIRED", "action_required")),
    answer(200, state("RETRY_READY", "retry_authorized")),
    answer(200, state("RETRY_READY", "wait")),
    answer(200, state("FAILED", "action_required")),
    answer(200, state("FAILED", "action_required", failure_reason="authorization_expired")),
    answer(200, state("FAILED", "action_required", failure_reason="terminal_provider_failure")),
    answer(
        200,
        state(
            "ACTIVE",
            "wait",
            attempts=[
                {"attempt_index": 1, "managed_credential_ref": "reference-0", "outcome": "cleaned"},
                {"attempt_index": 2, "managed_credential_ref": "reference-1", "outcome": "created"},
            ],
        ),
    ),
    answer(
        200,
        state(
            "DELIVERY_PENDING",
            "acknowledge_delivery",
            attempts=[{"managed_credential_ref": "reference-1", "outcome": "created"}],
            delivery={"delivery_id": "delivery-1", "status": "pending"},
        ),
    ),
    answer(200, state("DELIVERY_PENDING", "acknowledge_delivery", **CREDENTIAL)),
    answer(200, CREDENTIAL),
    answer(200, {**CREDENTIAL, "delivery_ack_required": False}),
    answer(200, {**CREDENTIAL, "delivery_id": None}),
    answer(200, {"openrouter_api_key": KEY}),
    answer(200, {**state("CREATING", "wait"), "operation_id": OTHER_OPERATION}),
    answer(200, {**state("CREATING", "wait"), "operation_id": "not-an-operation"}),
    answer(200, {**state("CREATING", "wait"), "installation_id": "someone else"}),
    answer(200, {**state("ACTIVE", "wait"), "operation_id": OTHER_OPERATION}),
    answer(
        200, {**state("DELIVERY_PENDING", "acknowledge_delivery"), "operation_id": OTHER_OPERATION}
    ),
    answer(200, {**state("FAILED", "wait"), "operation_id": OTHER_OPERATION}),
    answer(
        200,
        {
            **state("FAILED", "action_required", failure_reason="authorization_expired"),
            "operation_id": OTHER_OPERATION,
        },
    ),
    answer(200, state("SOMETHING_NEW", "wait")),
    answer(200, state("CREATING", "dance")),
    answer(200, state("CREATING", "wait", attempts="many")),
    answer(
        200,
        state(
            "ACTIVE",
            "wait",
            managed_credential_ref="reference-2",
            attempts=[{"managed_credential_ref": "reference-1"}],
        ),
    ),
    answer(404, {"code": "invalid_request"}),
    answer(404, error("invalid_request", "terminal")),
    answer(409, state("CREATING", "wait", code="operation_conflict")),
    answer(409, state("FAILED", "action_required", failure_reason="authorization_expired")),
    answer(410, {"code": "authorization_expired"}),
    answer(409, state("RETRY_READY", "wait", code="resume_issuance_unavailable")),
    answer(409, {"code": "resume_issuance_unavailable"}),
]
DELIVERED = [
    answer(200, {"ok": True, "status": "acknowledged"}),
    answer(200, {"ok": True, "status": "already_acknowledged"}),
    answer(200, {"ok": True, "status": "unheard_of"}),
    answer(200, {"ok": False, "status": "acknowledged"}),
    answer(410, error("trial_not_eligible", "terminal", "delivery_ack_expired")),
    answer(400, error("invalid_request", "terminal", "delivery_ack_invalid")),
    answer(409, error("trial_not_eligible", "terminal", "delivery_ack_mismatched")),
    answer(409, error("trial_not_eligible", "retryable", "delivery_ack_mismatched")),
    answer(503, error("trial_unavailable", "retryable")),
]
QQ = [
    answer(200, {"status": "issued", "qq_subject_ref": "subject", **CREDENTIAL}),
    answer(200, {"status": "delivery_pending", "qq_subject_ref": "subject", **CREDENTIAL}),
    answer(200, {"status": "issued", **CREDENTIAL}),
    answer(200, {"status": "waiting", "qq_subject_ref": "subject"}),
    answer(200, state("CREATING", "wait")),
]
EXCHANGED = [
    answer(200, {"openrouter_api_key": KEY}),
    answer(200, {"openrouter_api_key": KEY, "managed_credential_ref": "reference-1"}),
    answer(200, CREDENTIAL),
]


def client_for(given: dict[str, object]) -> HttpManagedOpenRouterBrokerClient:
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            given["status"], headers=given["headers"], content=str(given["body"]).encode()
        )

    return HttpManagedOpenRouterBrokerClient(
        base_url="https://broker.example", transport=httpx.MockTransport(respond)
    )


def rejection(caught: release.ManagedOpenRouterReleaseError) -> dict[str, object]:
    fields = caught.failure_diagnostics.fields
    return {
        "code": caught.code,
        "class": caught.error_class,
        "subcode": caught.subcode,
        "retry_after_ms": caught.retry_after_ms,
        "before_a_key": rejections.is_precreation_rejection_fields(fields),
        "text": _discord_message_key_for_release_error(caught),
    }


async def discord(given: dict[str, object]) -> dict[str, object]:
    request = {
        "operation_id": OPERATION,
        "installation_id": INSTALLATION,
        "resume_token": TOKEN,
    }
    try:
        issued = await client_for(given).issue_discord_managed_key(request)
    except release.ManagedOpenRouterReleaseError as caught:
        fields = caught.failure_diagnostics.fields
        same = fields.get("operation_binding_matches_request")
        return {"rejection": rejection(caught), "same_operation": same}
    return {"key": issued.delivery_ack_required, "delivery_id": issued.delivery_id}


async def qq(given: dict[str, object]) -> dict[str, object]:
    result = await client_for(given).assert_qq_managed_identity(
        QqManagedAssertionRequest(
            qq_identity="10001",
            credential="0" * 64,
            asserted_at="2026-01-01T00:00:00.000Z",
            metadata={},
            installation_id=INSTALLATION,
            operation_id=OPERATION,
            resume_token=TOKEN,
        )
    )
    if result.succeeded:
        return {"key": result.delivery_ack is not None}
    refused = qq_managed_auth._broker_failure_result(
        failure_subcode=result.failure_subcode,
        code=result.diagnostics.code,
        retry_after_ms=result.retry_after_ms,
        diagnostics=result.diagnostics,
    )
    return {
        "before_a_key": qq_managed_auth._precreation_rejection_fields(result.diagnostics.fields),
        "unknown": qq_managed_auth._assertion_failure_unknown_outcome(refused),
        "retry_after_ms": result.retry_after_ms,
        "text": QQ_AUTH_DIALOG_MESSAGE_KEY_BY_SERVICE_KEY[refused.message.key],
    }


async def operation(given: dict[str, object], *, resumes: bool) -> dict[str, object]:
    client = client_for(given)
    ask = client.resume_managed_operation if resumes else client.get_managed_operation_status
    kind = (
        release.ManagedOperationResumeRequest if resumes else release.ManagedOperationStatusRequest
    )
    result = await ask(
        kind(
            operation_id=OPERATION,
            source="discord",
            installation_id=INSTALLATION,
            resume_token=TOKEN,
        )
    )
    fields = result.diagnostics.fields if result.diagnostics is not None else {}
    attempt, delivery = result.attempt, result.delivery
    return {
        "succeeded": result.succeeded,
        "state": result.operation_status,
        "action": result.client_action,
        "expired": result.failed_reason == "authorization_expired",
        "key": result.managed_secret_key is not None and result.delivery_ack is not None,
        "reference": result.managed_credential_ref
        or (attempt.managed_credential_ref if attempt is not None else None),
        "delivery_id": delivery.delivery_id if delivery is not None else None,
        "before_a_key": not result.succeeded and rejections.is_precreation_rejection_fields(fields),
    }


async def acknowledgement(given: dict[str, object]) -> str:
    request = ManagedKeyDeliveryAckRequest("delivery-1", "reference-1", "ack-token-1")
    result = await client_for(given).acknowledge_managed_key_delivery(request)
    if result.succeeded:
        return "yes"
    return "void" if result.status in ("invalid", "expired", "mismatched") else "later"


class SavedState(SimpleNamespace):
    def persist(self) -> None:
        self.persisted = True


async def exchange(given: dict[str, object]) -> dict[str, object]:
    client = client_for(given)
    try:
        issued = await client.issue({})
    except release.ManagedOpenRouterReleaseError as caught:
        if caught.code == "managed_delivery_protocol_mismatch":
            return {"text": "discord_auth.error.action_required", "spent": True, "wait_ms": None}
        saved = SavedState(
            release_token="release",
            release_token_expires_at=None,
            verified_hardware_hash=None,
            verified_hardware_hash_salt_version=None,
        )
        service = release.ManagedOpenRouterReleaseService(
            openrouter_config=None,
            managed_state=saved,
            secrets=None,
            client=client,
            app_version="0",
            monotonic_ms_provider=lambda: 0,
        )
        refused = service._handle_release_error(caught)
        return {
            "text": refused.message_key,
            "spent": saved.release_token is None,
            "wait_ms": service._retry_after_deadline_ms,
        }
    return {"key": issued.openrouter_api_key, "reference": issued.managed_credential_ref}


async def answers() -> dict[str, object]:
    return {
        "installation_id": INSTALLATION,
        "operation_id": OPERATION,
        "resume_token": TOKEN,
        "answers": [
            {
                **given,
                "discord": await discord(given),
                "qq": await qq(given),
                "asked": await operation(given, resumes=False),
                "resumed": await operation(given, resumes=True),
                "acknowledged": await acknowledgement(given),
                "exchanged": await exchange(given),
            }
            for given in REFUSALS + STATES + DELIVERED + QQ + EXCHANGED
        ],
    }


def bindings() -> dict[str, object]:
    cases = []
    for source, key in product(("discord", "qq"), (KEY, "ключ 열쇠")):
        given = {
            "source": source,
            "installation_id": INSTALLATION,
            "operation_id": OPERATION,
            "delivery_id": 'delivery "1"',
            "managed_credential_ref": "reference-é",
        }
        binding = ManagedCredentialBinding.create(**given, credential=key)
        cases.append({**given, "key": key, "text": binding.encode()})
    whole = asdict(binding)
    broken = [
        "",
        "{}",
        "[]",
        "not json",
        json.dumps({**whole, "more": 1}),
        json.dumps({**whole, "delivery_id": 7}),
        json.dumps({name: value for name, value in whole.items() if name != "source"}),
    ]
    assert not any(ManagedCredentialBinding.decode(text) for text in broken)
    return {"whole": cases, "broken": broken}


def usages() -> list[dict[str, object]]:
    def number(value: object) -> float | None:
        usable = isinstance(value, (int, float)) and not isinstance(value, bool)
        return float(value) if usable else None

    cases = []
    for limit, remaining in [
        (0.07, 0.07),
        (0.07, 0.035),
        (0.07, 0.0007),
        (0.07, 0.00071),
        (0.07, 0),
        (0.07, -0.01),
        (0.07, 1),
        (0.08, 0.005),
        (0.08, 0.0052),
        (200, 25),
        (200, 1),
        (200, 3),
        (0, 0),
        (None, None),
        (None, 0),
        (0.07, None),
        ("0.07", "0.07"),
    ]:
        metadata = OpenRouterKeyMetadata(number(limit), number(remaining), None)
        cases.append(
            {
                "data": {"limit": limit, "limit_remaining": remaining},
                "percent": ManagedUsageOwner.remaining_percent_for(metadata),
                "used_up": is_effectively_exhausted(metadata),
            }
        )
    return cases


def trials() -> list[dict[str, object]]:
    cases = []
    for pending, claims, selected, key in product(
        (None, "operation", "acknowledgement"),
        ((), ("discord",), ("qq",)),
        (None, "discord", "qq"),
        ("usable", "missing", "unreadable"),
    ):
        looks = pending is None and (selected is not None or not claims)
        available = {"usable": True, "missing": False, "unreadable": None}[key] if looks else False
        trial = _managed_trial(
            SimpleNamespace(
                pending_managed_operation_id=OPERATION if pending == "operation" else None,
                pending_delivery_ack_source="discord" if pending == "acknowledgement" else None,
                local_managed_claim_sources=claims,
            ),
            managed_china=selected == "qq",
            managed_selected=selected is not None,
            key_available=available,
        )
        cases.append(
            {"pending": pending, "claims": claims, "selected": selected, "key": key, "trial": trial}
        )
    return cases


def hardware() -> list[dict[str, str]]:
    return [
        {
            "salt": salt,
            "machine": machine,
            "hash": compute_hardware_hash(fingerprint_salt=salt, raw_fingerprint=machine),
        }
        for salt, machine in (
            ("salt-1", "01234567-89ab-cdef-0123-456789abcdef"),
            (" salt-2 ", " 01234567-89AB-CDEF-0123-456789ABCDEF \n"),
        )
    ]


def names() -> dict[str, object]:
    return {
        "resume_token": release.MANAGED_OPERATION_RESUME_TOKEN_SECRET,
        **{
            source: {
                "key": managed_key_secret(source),
                "binding": credential_binding_secret(source),
                "ack_token": release._delivery_ack_token_secret_key(source),
            }
            for source in ("discord", "qq")
        },
    }


def main() -> None:
    VALUES.mkdir(parents=True, exist_ok=True)
    for name, value in (
        ("answers", asyncio.run(answers())),
        ("bindings", bindings()),
        ("hardware", hardware()),
        ("names", names()),
        ("trials", trials()),
        ("usages", usages()),
    ):
        text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
        (VALUES / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
