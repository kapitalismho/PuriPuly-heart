use puripuly_base::{Failure, FailureCategory};
use puripuly_network::TransportError;

pub(crate) const COMPONENT: &str = "provider.openrouter.auth";

pub fn failed(stage: &str, reason: &str) -> Failure {
    let category = match reason {
        "credential_rejected" => FailureCategory::Authentication,
        "rate_limit" => FailureCategory::RateLimit,
        "service_unavailable" => FailureCategory::Unavailable,
        "timeout" | "callback_timeout" => FailureCategory::Timeout,
        "setup" => FailureCategory::Configuration,
        "unknown" => FailureCategory::Unknown,
        "access_denied" | "http" | "invalid_response" => FailureCategory::Provider,
        _ => FailureCategory::Connectivity,
    };
    Failure::new(
        COMPONENT,
        stage,
        &format!("openrouter.auth.{reason}"),
        category,
    )
    .with("provider", "openrouter")
}

pub fn refused(stage: &str, status: u16) -> Failure {
    let reason = match status {
        401 => "credential_rejected",
        403 => "access_denied",
        429 => "rate_limit",
        408 | 504 => "timeout",
        500..=599 => "service_unavailable",
        _ => "http",
    };
    let mut failure = failed(stage, reason);
    failure.status = Some(status);
    failure
}

pub fn unreachable(stage: &str, error: &TransportError) -> Failure {
    let reason = match error {
        TransportError::Misconfigured(_) => "unknown",
        error => error.reason(),
    };
    failed(stage, reason).with("transport_error", error.reason())
}
