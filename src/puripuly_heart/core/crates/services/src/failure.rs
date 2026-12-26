use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{SocketError, TransportError};

const COMPONENT: &str = "provider.stt";

pub(crate) fn failure(
    provider: &str,
    operation: &str,
    cause: &str,
    category: FailureCategory,
) -> Failure {
    Failure::new(COMPONENT, operation, &format!("stt.{cause}"), category)
        .with("provider", provider)
        .with("recognition_cause", cause)
}

pub(crate) fn status_category(provider: &str, status: u16) -> FailureCategory {
    match status {
        401 => FailureCategory::Authentication,
        403 => FailureCategory::Authorization,
        402 if !matches!(provider, "deepgram" | "gemini_transcribe" | "rolling_free") => {
            FailureCategory::Quota
        }
        402 => FailureCategory::Unknown,
        408 => FailureCategory::Timeout,
        429 => FailureCategory::RateLimit,
        500 | 502 | 503 | 504 => FailureCategory::Unavailable,
        400..=499 => FailureCategory::Provider,
        _ => FailureCategory::Unknown,
    }
}

pub(crate) fn refused(provider: &str, operation: &str, cause: &str, status: u16) -> Failure {
    let mut failure = failure(
        provider,
        operation,
        cause,
        status_category(provider, status),
    );
    failure.status = Some(status);
    failure
}

pub(crate) fn transport(
    provider: &str,
    operation: &str,
    cause: &str,
    error: TransportError,
) -> Failure {
    let category = match error {
        TransportError::Timeout => FailureCategory::Timeout,
        TransportError::Tls | TransportError::Proxy | TransportError::Network => {
            FailureCategory::Connectivity
        }
        TransportError::Misconfigured(_) => FailureCategory::Unknown,
    };
    failure(provider, operation, cause, category).with("transport_error", error.reason())
}

pub(crate) fn socket(provider: &str, operation: &str, cause: &str, error: &SocketError) -> Failure {
    match error {
        SocketError::Refused { status, .. } => refused(provider, operation, cause, *status),
        SocketError::Transport(error) => transport(provider, operation, cause, *error),
        SocketError::Closed(closed) => match closed.code {
            Some(code) => failure(provider, operation, cause, FailureCategory::Unknown)
                .with("ws_close_code", code),
            None => failure(provider, operation, cause, FailureCategory::Connectivity),
        },
    }
}

pub(crate) fn passing_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
}

pub(crate) fn passing(error: &SocketError) -> bool {
    match error {
        SocketError::Refused { status, .. } => passing_status(*status),
        SocketError::Transport(error) => {
            matches!(
                error,
                TransportError::Network | TransportError::Timeout | TransportError::Proxy
            )
        }
        SocketError::Closed(closed) => closed
            .code
            .is_none_or(|code| matches!(code, 1001 | 1006 | 1011..=1014)),
    }
}

pub(crate) fn key_check(provider: &str, error: &SocketError) -> Failure {
    key_judged(
        provider,
        socket(provider, "key_verification", "unknown", error),
    )
}

pub(crate) fn key_judged(provider: &str, checked: Failure) -> Failure {
    let mut failure = unverified(provider, checked.category);
    failure.status = checked.status;
    failure
        .fields
        .extend(checked.fields.into_iter().filter(|(name, _)| {
            matches!(
                name.as_str(),
                "transport_error" | "ws_close_code" | "deepgram_code"
            )
        }));
    failure
}

pub(crate) fn category_text(category: FailureCategory) -> &'static str {
    match category {
        FailureCategory::Authentication | FailureCategory::Authorization => "auth",
        FailureCategory::Connectivity => "network",
        FailureCategory::Timeout => "timeout",
        FailureCategory::Quota => "quota",
        FailureCategory::RateLimit => "rate_limit",
        FailureCategory::Provider | FailureCategory::InvalidInput => "invalid_response",
        FailureCategory::Unavailable => "service_unavailable",
        FailureCategory::Configuration
        | FailureCategory::Internal
        | FailureCategory::Persistence
        | FailureCategory::Unknown => "unknown",
    }
}

pub(crate) fn unverified(provider: &str, category: FailureCategory) -> Failure {
    let known = category_text(category);
    Failure::new(
        COMPONENT,
        "key_verification",
        &format!("stt.{known}"),
        category,
    )
    .with("provider", provider)
}
