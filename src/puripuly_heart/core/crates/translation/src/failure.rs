use puripuly_base::{Failure, FailureCategory};
use puripuly_messages::Message;
use serde_json::Value;

use crate::openrouter_auth;
use crate::service::Provider;
use puripuly_network::TransportError;

const COMPONENT: &str = "provider.llm";
const COMPOUND: &str = "provider.compound_failure";
pub(crate) const CHATGPT_CODE: &str = "chatgpt_error_code";
const SIGN_IN_REQUIRED: &str = "sign_in_required";
const UNKNOWN_PROVIDER: &str = "llm";

pub(crate) fn category_text(category: FailureCategory) -> &'static str {
    match category {
        FailureCategory::Authentication | FailureCategory::Authorization => "auth",
        FailureCategory::Connectivity => "network",
        FailureCategory::Timeout => "timeout",
        FailureCategory::Quota => "quota",
        FailureCategory::RateLimit => "rate_limit",
        FailureCategory::Provider | FailureCategory::InvalidInput => "invalid_response",
        FailureCategory::Unavailable => "service_unavailable",
        FailureCategory::Configuration | FailureCategory::Internal => "lifecycle",
        FailureCategory::Persistence => "transaction",
        FailureCategory::Unknown => "unknown",
    }
}

fn status_category(status: u16, otherwise: FailureCategory) -> FailureCategory {
    match status {
        401 => FailureCategory::Authentication,
        403 => FailureCategory::Authorization,
        402 => FailureCategory::Quota,
        408 => FailureCategory::Timeout,
        429 if otherwise == FailureCategory::Quota => FailureCategory::Quota,
        429 => FailureCategory::RateLimit,
        500 | 502 | 503 | 504 => FailureCategory::Unavailable,
        400..=499 => FailureCategory::Provider,
        _ => otherwise,
    }
}

fn failure(provider: &str, operation: &str, category: FailureCategory) -> Failure {
    let code = format!("provider.{}", category_text(category));
    Failure::new(COMPONENT, operation, &code, category).with("provider", provider)
}

pub(crate) fn status(
    provider: Provider,
    operation: &str,
    status: u16,
    otherwise: FailureCategory,
) -> Failure {
    let mut failure = failure(
        provider.label(),
        operation,
        status_category(status, otherwise),
    );
    failure.status = Some(status);
    failure
}

pub(crate) fn unusable(provider: Provider, reason: &str) -> Failure {
    failure(provider.label(), "translate", FailureCategory::Provider).with("reason", reason)
}

pub(crate) fn sign_in_required(failure: Failure) -> Failure {
    failure
        .with("provider", Provider::ChatGpt.label())
        .with("reason", SIGN_IN_REQUIRED)
}

pub(crate) fn no_token(failure: &Failure) -> Failure {
    let status_code = failure.status.unwrap_or(503);
    status(
        Provider::ChatGpt,
        "translate",
        status_code,
        FailureCategory::Provider,
    )
    .with(CHATGPT_CODE, "session")
    .with("session_error", failure.code.as_str())
}

pub(crate) fn missing_credential(provider: Provider, credential: &str) -> Failure {
    failure(
        provider.label(),
        "translate",
        FailureCategory::Authentication,
    )
    .with("reason", "missing_credential")
    .with("credential", credential)
}

pub(crate) fn transport(provider: Provider, operation: &str, error: &TransportError) -> Failure {
    let category = match error {
        TransportError::Timeout => FailureCategory::Timeout,
        TransportError::Tls | TransportError::Proxy | TransportError::Network => {
            FailureCategory::Connectivity
        }
        TransportError::Misconfigured(_) => FailureCategory::Unknown,
    };
    let label = match provider {
        Provider::Compatible => UNKNOWN_PROVIDER,
        provider => provider.label(),
    };
    failure(label, operation, category).with("transport_error", error.reason())
}

pub(crate) fn retryable(failure: &Failure) -> bool {
    failure
        .status
        .is_none_or(|status| matches!(status, 408 | 425 | 429 | 500..=599))
}

pub(crate) fn compound(causes: Vec<Failure>) -> Failure {
    let shared = |field: fn(&Failure) -> Option<Value>| {
        let first = causes.first().and_then(field);
        first.filter(|first| {
            causes
                .iter()
                .all(|cause| field(cause).as_ref() == Some(first))
        })
    };
    let provider = shared(|cause| cause.fields.get("provider").cloned());
    let category = causes
        .first()
        .map_or(FailureCategory::Unknown, |cause| cause.category);
    let status = causes.first().and_then(|cause| cause.status);
    let same = provider.is_some()
        && causes
            .iter()
            .all(|cause| cause.category == category && cause.status == status);

    let mut failure = Failure::new(
        COMPONENT,
        "translate",
        COMPOUND,
        if same {
            category
        } else {
            FailureCategory::Unknown
        },
    );
    if same {
        failure.status = status;
        failure.retry_after_ms = causes
            .first()
            .and_then(|cause| cause.retry_after_ms)
            .filter(|wait| {
                causes
                    .iter()
                    .all(|cause| cause.retry_after_ms == Some(*wait))
            });
    }
    let mut fields = vec![
        (
            "provider",
            Some(provider.unwrap_or_else(|| UNKNOWN_PROVIDER.into())),
        ),
        (
            "credential_source",
            shared(|cause| cause.fields.get("credential_source").cloned()),
        ),
    ];
    if failure.status == Some(402) {
        fields.push((
            "limit_source",
            shared(|cause| cause.fields.get("limit_source").cloned()),
        ));
        fields.push((
            "limit_reason",
            shared(|cause| cause.fields.get("limit_reason").cloned()),
        ));
    }
    for (name, value) in fields {
        if let Some(value) = value {
            failure = failure.with(name, value);
        }
    }
    failure.causes = causes;
    failure
}

fn text<'a>(failure: &'a Failure, field: &str) -> Option<&'a str> {
    failure.fields.get(field).and_then(Value::as_str)
}

pub fn message(failure: &Failure) -> Message {
    if failure.component == openrouter_auth::COMPONENT {
        let reason = failure.code.rsplit('.').next().unwrap_or("unknown");
        return Message::new(format!("error.openrouter_auth.{reason}"));
    }
    let provider = text(failure, "provider").unwrap_or("unknown");
    Message::new(message_id(failure, provider))
        .with("category", category_text(failure.category))
        .with("operation", failure.operation.as_str())
        .with("provider", provider)
}

fn message_id(failure: &Failure, provider: &str) -> &'static str {
    match (provider, failure.status) {
        ("openai", _) => openai(failure),
        ("openrouter", Some(402)) => openrouter_payment(failure),
        ("chatgpt", _) => chatgpt(failure),
        _ => "provider.failure",
    }
}

fn openai(failure: &Failure) -> &'static str {
    match failure.status {
        Some(400 | 422) if text(failure, "openai_error_code") == Some("model_not_found") => {
            "error.openai.model_unavailable"
        }
        Some(400 | 422) => "error.openai.request_rejected",
        Some(401) => "error.openai.authentication_rejected",
        Some(403) => "error.openai.permission_denied",
        Some(404) => "error.openai.model_unavailable",
        _ => match failure.category {
            FailureCategory::Quota => "error.openai.quota",
            FailureCategory::RateLimit => "error.openai.rate_limit",
            FailureCategory::Unavailable => "error.openai.service_unavailable",
            FailureCategory::Timeout => "error.network_timeout",
            FailureCategory::Connectivity => "error.network_error",
            _ => "error.openai.request_failed",
        },
    }
}

fn chatgpt(failure: &Failure) -> &'static str {
    const PLAIN: &str = "provider.failure";
    if failure.code == COMPOUND {
        let mut told = failure.causes.iter().map(chatgpt);
        let first = told.next().unwrap_or(PLAIN);
        return if told.all(|id| id == first) {
            first
        } else {
            PLAIN
        };
    }
    if text(failure, "reason") == Some(SIGN_IN_REQUIRED) {
        return "provider.chatgpt.reauth_required";
    }
    match (text(failure, CHATGPT_CODE), failure.status) {
        (Some("subscription_sharing_usage_limit_exceeded"), _) | (None, Some(429)) => {
            "provider.chatgpt.usage_limit"
        }
        (
            Some("subscription_sharing_user_not_eligible" | "chatpass_v2_scope_not_authorized"),
            _,
        )
        | (None, Some(403)) => "provider.chatgpt.not_eligible",
        (_, Some(401)) => "provider.chatgpt.reauth_required",
        _ => PLAIN,
    }
}

fn openrouter_payment(failure: &Failure) -> &'static str {
    const PLEASE_CHECK: &str = "provider.openrouter.payment_required";
    if let Some(first) = failure.causes.first() {
        let first = openrouter_payment(first);
        let agreed = failure
            .causes
            .iter()
            .all(|cause| openrouter_payment(cause) == first);
        return if agreed { first } else { PLEASE_CHECK };
    }
    match (text(failure, "limit_source"), text(failure, "limit_reason")) {
        (_, Some("weight_exceeds_budget")) => PLEASE_CHECK,
        (None | Some("openrouter_in_flight_budget"), Some("in_flight_budget_exhausted"))
        | (Some("openrouter_in_flight_budget"), None) => "provider.openrouter.temporary_limit",
        (_, Some(_)) => PLEASE_CHECK,
        (Some("openrouter_key_limit"), None) => "provider.openrouter.key_limit",
        (Some("openrouter_credits"), None) => "provider.openrouter.insufficient_credits",
        (_, None) => PLEASE_CHECK,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_passing_troubles_are_worth_another_try() {
        let failed = |status| Failure {
            status,
            ..failure("openai", "translate", FailureCategory::Provider)
        };
        for passing in [
            None,
            Some(408),
            Some(425),
            Some(429),
            Some(500),
            Some(503),
            Some(599),
        ] {
            assert!(retryable(&failed(passing)), "{passing:?}");
        }
        for lasting in [400, 401, 402, 403, 404, 413, 422] {
            assert!(!retryable(&failed(Some(lasting))), "{lasting}");
        }
    }
}
