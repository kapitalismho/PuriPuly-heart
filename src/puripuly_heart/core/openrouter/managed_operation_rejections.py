from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

PRECREATION_REJECTION_SUBCODES = frozenset(
    {
        "authorization_expired",
        "device_public_key_registered",
        "discord_installation_already_issuing",
        "discord_legacy_cleanup_required",
        "discord_lifetime_used",
        "discord_oauth_session_expired",
        "discord_oauth_session_processing",
        "entitlement_reservation_failed",
        "global_cap_reached",
        "hardware_duplicate",
        "installation_binding_mismatch",
        "installation_upgrade_required",
        "oauth_session_expired",
        "resume_issuance_unavailable",
    }
)
PRECREATION_REJECTION_CODES = frozenset(
    {
        "authorization_expired",
        "challenge_expired",
        "challenge_invalid",
        "discord_oauth_session_expired",
        "invalid_request",
        "issuance_suspended",
        "rate_limited",
        "resume_issuance_unavailable",
        "trial_not_eligible",
        "trial_unavailable",
    }
)
DISCORD_MESSAGE_KEY_BY_SUBCODE = MappingProxyType(
    {
        "authorization_expired": "discord_auth.error.expired",
        "device_public_key_registered": "discord_auth.error.action_required",
        "discord_account_too_new": "discord_auth.error.account_too_new",
        "discord_email_unverified": "discord_auth.error.email_unverified",
        "discord_legacy_cleanup_required": "discord_auth.error.action_required",
        "discord_lifetime_used": "discord_auth.error.lifetime_used",
        "discord_oauth_session_expired": "discord_auth.error.expired",
        "global_cap_reached": "discord_auth.error.daily_cap",
        "hardware_duplicate": "discord_auth.error.hardware_duplicate",
        "installation_binding_mismatch": "discord_auth.error.action_required",
        "installation_upgrade_required": "discord_auth.error.action_required",
        "oauth_session_expired": "discord_auth.error.expired",
    }
)


def is_precreation_rejection_fields(fields: Mapping[str, object]) -> bool:
    if fields.get("dispatch_certainty") != "response_received":
        return False
    if fields.get("response_shape") not in {"public_error_envelope", "flat_error"}:
        return False
    subcode = fields.get("broker_subcode")
    if isinstance(subcode, str) and subcode in PRECREATION_REJECTION_SUBCODES:
        return True
    code = fields.get("broker_code")
    if code == "internal_error":
        return False
    return isinstance(code, str) and code in PRECREATION_REJECTION_CODES


def is_operation_binding_fields(fields: Mapping[str, object]) -> bool:
    return fields.get("response_shape") == "operation_binding"


def discord_message_key_for_rejection_fields(fields: Mapping[str, object]) -> str:
    subcode = fields.get("broker_subcode")
    if isinstance(subcode, str):
        mapped = DISCORD_MESSAGE_KEY_BY_SUBCODE.get(subcode)
        if mapped is not None:
            return mapped
    if fields.get("broker_code") == "authorization_expired":
        return "discord_auth.error.expired"
    return "discord_auth.error.retry"
