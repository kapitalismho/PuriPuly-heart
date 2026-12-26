use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Problem {
    pub code: &'static str,
    pub again: bool,
    pub quota: bool,
    pub wait: Option<Duration>,
}

impl Problem {
    pub(crate) const fn again(code: &'static str) -> Self {
        Self {
            code,
            again: true,
            quota: false,
            wait: None,
        }
    }

    pub(crate) const fn last(code: &'static str) -> Self {
        Self {
            again: false,
            ..Self::again(code)
        }
    }

    const QUOTA: Self = Self {
        quota: true,
        ..Self::again("photo_quota_exhausted")
    };
    pub(crate) const REFUSED_KEY: Self = Self::last("photo_authentication_failed");
    pub(crate) const REJECTED: Self = Self::last("photo_request_rejected");
    pub(crate) const UNAVAILABLE: Self = Self::again("photo_provider_unavailable");
    pub(crate) const UNSAFE: Self = Self::last("photo_content_rejected");
    pub(crate) const INVALID: Self = Self::last("photo_stream_invalid");
    pub(crate) const INCOMPLETE: Self = Self::again("photo_stream_incomplete");
    pub(crate) const TIMEOUT: Self = Self::again("photo_timeout");
    pub(crate) const TRANSPORT: Self = Self::again("photo_transport_failed");

    pub(crate) fn of_status(status: u16) -> Self {
        match status {
            401 | 403 => Self::REFUSED_KEY,
            429 => Self::QUOTA,
            500.. | 408 | 409 => Self::UNAVAILABLE,
            _ => Self::REJECTED,
        }
    }

    pub(crate) fn of_event(error: Option<&serde_json::Value>, incomplete: bool) -> Self {
        let Some(error) = error.and_then(serde_json::Value::as_object) else {
            return if incomplete {
                Self::INCOMPLETE
            } else {
                Self::again("photo_stream_invalid")
            };
        };
        let code = error.get("code");
        let name = code.and_then(serde_json::Value::as_str);
        let number = code.and_then(serde_json::Value::as_i64);
        let status = error.get("status").and_then(serde_json::Value::as_str);
        match (name, status) {
            (
                Some(
                    "subscription_sharing_usage_limit_exceeded"
                    | "insufficient_quota"
                    | "billing_hard_limit_reached",
                ),
                _,
            ) => Self::last("photo_usage_limit"),
            (
                Some(
                    "invalid_api_key"
                    | "invalid_access_token"
                    | "token_expired"
                    | "authentication_error",
                ),
                _,
            )
            | (_, Some("UNAUTHENTICATED" | "PERMISSION_DENIED")) => Self::REFUSED_KEY,
            (Some("rate_limit_exceeded" | "resource_exhausted"), _)
            | (_, Some("RESOURCE_EXHAUSTED")) => Self::QUOTA,
            (Some("content_filter" | "content_policy_violation" | "safety"), _) => Self::UNSAFE,
            _ => match number {
                Some(number) => Self::of_status(number.clamp(0, i64::from(u16::MAX)) as u16),
                None if incomplete => Self::INCOMPLETE,
                None => Self::UNAVAILABLE,
            },
        }
    }
}

impl From<puripuly_network::TransportError> for Problem {
    fn from(error: puripuly_network::TransportError) -> Self {
        match error {
            puripuly_network::TransportError::Timeout => Self::TIMEOUT,
            puripuly_network::TransportError::Misconfigured(_) => {
                Self::last("photo_transport_failed")
            }
            _ => Self::TRANSPORT,
        }
    }
}
