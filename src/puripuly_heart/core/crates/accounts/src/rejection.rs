use std::time::SystemTime;

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::TransportError;
use puripuly_network::first_party::Answer;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde_json::{Map, Value};

use crate::Source;

const COMPONENT: &str = "managed_openrouter_broker_client";
const LONGEST_WAIT_MS: u64 = 86_400_000;
const CODES: [&str; 10] = [
    "invalid_request",
    "rate_limited",
    "challenge_expired",
    "challenge_invalid",
    "issuance_suspended",
    "trial_unavailable",
    "trial_not_eligible",
    "internal_error",
    "authorization_expired",
    "resume_issuance_unavailable",
];
const DISCORD_BEFORE_A_KEY: [&str; 14] = [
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
];
const QQ_BEFORE_A_KEY: [&str; 4] = [
    "global_cap_reached",
    "qq_already_issuing",
    "qq_lifetime_used",
    "entitlement_reservation_failed",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Retryable,
    Terminal,
    SecurityFail,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reached {
    NotSent,
    Perhaps,
    Answered,
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stuck {
    Expired,
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QqTrouble {
    Credential,
    LifetimeUsed,
    RateLimited,
    KeyUnavailable,
    BrokerUnavailable,
}

#[derive(Clone, Debug)]
pub struct Rejection {
    pub code: String,
    pub class: Class,
    pub subcode: Option<String>,
    pub revoked: bool,
    pub retry_after_ms: Option<u64>,
    pub reached: Reached,
    pub transport: Option<TransportError>,
    pub stuck: Option<Stuck>,
    failure: Failure,
}

impl Class {
    fn parse(text: &str) -> Option<Self> {
        [Self::Retryable, Self::Terminal, Self::SecurityFail]
            .into_iter()
            .find(|class| class.as_str() == text)
    }

    fn of(status: u16) -> Self {
        match status {
            400 | 401 | 403 | 404 | 410 | 422 => Self::Terminal,
            _ => Self::Retryable,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Retryable => "retryable",
            Self::Terminal => "terminal",
            Self::SecurityFail => "security_fail",
        }
    }
}

impl Rejection {
    fn new(operation: &str, code: &str, class: Class, category: FailureCategory) -> Self {
        Self {
            code: code.to_owned(),
            class,
            subcode: None,
            revoked: false,
            retry_after_ms: None,
            reached: Reached::Answered,
            transport: None,
            stuck: None,
            failure: Failure::new(COMPONENT, operation, code, category),
        }
    }

    pub fn unavailable(operation: &str) -> Self {
        let category = FailureCategory::Unavailable;
        Self {
            reached: Reached::NotSent,
            ..Self::new(operation, "trial_unavailable", Class::Retryable, category)
        }
    }

    pub fn transport(operation: &str, error: TransportError, sent: bool) -> Self {
        let rejection = match error {
            TransportError::Misconfigured(reason) => Self {
                subcode: Some(reason.to_owned()),
                ..Self::new(
                    operation,
                    "invalid_request",
                    Class::Terminal,
                    FailureCategory::Configuration,
                )
            },
            _ => Self::new(
                operation,
                "trial_unavailable",
                Class::Retryable,
                if error == TransportError::Timeout {
                    FailureCategory::Timeout
                } else {
                    FailureCategory::Connectivity
                },
            ),
        };
        Self {
            reached: if sent {
                Reached::Perhaps
            } else {
                Reached::NotSent
            },
            transport: Some(error),
            ..rejection
        }
    }

    pub fn malformed(operation: &str, answer: &Answer) -> Self {
        let category = FailureCategory::Provider;
        Self::new(operation, "trial_unavailable", Class::Retryable, category).seen_in(answer)
    }

    pub fn coded(operation: &str, code: &str, class: Class, answer: &Answer) -> Self {
        Self::new(operation, code, class, FailureCategory::Provider).seen_in(answer)
    }

    pub fn read(operation: &str, answer: &Answer) -> Self {
        let Some(payload) = &answer.json else {
            return Self::by_status(operation, answer);
        };
        let nested = payload.get("error").and_then(Value::as_object);
        let error = nested.unwrap_or(payload);
        let code = error.get("code").and_then(Value::as_str).map(str::trim);
        let class = match nested {
            Some(error) => error
                .get("class")
                .and_then(Value::as_str)
                .and_then(|class| Class::parse(class.trim())),
            None => Some(Class::of(answer.status)),
        };
        let subcode = match error.get("subcode") {
            None | Some(Value::Null) => Some(None),
            Some(Value::String(text)) => Some(Some(text.trim()).filter(|text| !text.is_empty())),
            Some(_) => None,
        };
        let (Some(code), Some(mut class), Some(subcode)) =
            (code.filter(|code| CODES.contains(code)), class, subcode)
        else {
            return Self {
                reached: Reached::Refused,
                ..Self::malformed(operation, answer)
            };
        };
        let trusted = answer.status == 401
            && nested.is_some()
            && class == Class::SecurityFail
            && match code {
                "challenge_invalid" => matches!(
                    subcode,
                    None | Some("timestamp_skew" | "signature_mismatch" | "release_token_invalid")
                ),
                "invalid_request" => subcode == Some("qq_credential_invalid"),
                _ => false,
            };
        if matches!(answer.status, 401 | 403) && !trusted {
            return Self {
                reached: Reached::Refused,
                ..Self::by_status(operation, answer)
            };
        }
        if matches!(
            code,
            "authorization_expired" | "resume_issuance_unavailable"
        ) {
            class = Class::Terminal;
        }
        let category = match (code, class) {
            ("rate_limited", _) => FailureCategory::RateLimit,
            (_, Class::SecurityFail) => FailureCategory::Authentication,
            (_, Class::Terminal) => FailureCategory::Provider,
            (_, Class::Retryable) => FailureCategory::Unavailable,
        };
        let lifecycle = payload
            .get("managed_state")
            .and_then(|state| state.get("lifecycle"));
        Self {
            subcode: subcode.map(str::to_owned),
            revoked: lifecycle.is_some_and(|lifecycle| lifecycle == "revoked"),
            retry_after_ms: error
                .get("retry_after_ms")
                .and_then(Value::as_u64)
                .map(|wait| wait.min(LONGEST_WAIT_MS)),
            reached: Reached::Refused,
            ..Self::new(operation, code, class, category)
        }
        .seen_in(answer)
    }

    fn by_status(operation: &str, answer: &Answer) -> Self {
        let class = if matches!(answer.status, 401 | 403) || answer.evidence.shape.is_some() {
            Class::Retryable
        } else {
            Class::of(answer.status)
        };
        let (code, category) = match class {
            _ if answer.status == 429 => ("rate_limited", FailureCategory::RateLimit),
            Class::Terminal => ("invalid_request", FailureCategory::Provider),
            _ => ("trial_unavailable", FailureCategory::Unavailable),
        };
        Self::new(operation, code, class, category).seen_in(answer)
    }

    fn seen_in(mut self, answer: &Answer) -> Self {
        self.failure.status = Some(answer.status);
        self.retry_after_ms = self
            .retry_after_ms
            .or_else(|| wait_ms(&answer.headers, SystemTime::now()));
        if let Some(ray) = &answer.evidence.ray {
            self.failure = self.failure.with("cf_ray", ray.as_str());
        }
        if let Some(shape) = answer.evidence.shape {
            self.failure = self.failure.with("response_shape", shape.as_str());
        }
        self
    }

    pub fn failure(&self) -> Failure {
        let mut failure = self
            .failure
            .clone()
            .with("error_class", self.class.as_str())
            .with(
                "dispatch_certainty",
                match self.reached {
                    Reached::NotSent => "not_dispatched",
                    Reached::Perhaps => "possible",
                    Reached::Answered | Reached::Refused => "response_received",
                },
            );
        failure.retry_after_ms = self.retry_after_ms;
        if let Some(subcode) = &self.subcode {
            failure = failure.with("subcode", subcode.as_str());
        }
        if let Some(error) = self.transport {
            failure = failure.with("network_error_kind", error.reason());
        }
        failure
    }

    pub fn is(&self, name: &str) -> bool {
        self.code == name || self.subcode.as_deref() == Some(name)
    }

    pub fn is_misconfigured(&self) -> bool {
        matches!(self.transport, Some(TransportError::Misconfigured(_)))
    }

    pub fn is_before_a_key(&self, source: Source) -> bool {
        let subcode = self.subcode.as_deref();
        let among = |known: &[&str]| subcode.is_some_and(|subcode| known.contains(&subcode));
        self.reached == Reached::Refused
            && match source {
                Source::Discord => among(&DISCORD_BEFORE_A_KEY) || self.code != "internal_error",
                Source::Qq => among(&QQ_BEFORE_A_KEY),
            }
    }

    pub fn is_busy(&self) -> bool {
        matches!(
            self.subcode.as_deref(),
            Some(
                "discord_oauth_session_processing"
                    | "discord_installation_already_issuing"
                    | "qq_already_issuing"
            )
        )
    }

    pub fn qq_trouble(&self) -> QqTrouble {
        let subcode = self.subcode.as_deref().unwrap_or_default();
        match (subcode, self.code.as_str()) {
            _ if self.transport.is_some() => QqTrouble::BrokerUnavailable,
            (
                "qq_credential_invalid"
                | "qq_identity_mismatch"
                | "qq_subject_mismatch"
                | "installation_binding_mismatch"
                | "device_public_key_registered",
                _,
            ) => QqTrouble::Credential,
            ("qq_lifetime_used", _) => QqTrouble::LifetimeUsed,
            (_, "qq_operation_state" | "qq_malformed_success_payload") => QqTrouble::KeyUnavailable,
            ("global_cap_reached" | "qq_already_issuing", _) | (_, "rate_limited") => {
                QqTrouble::RateLimited
            }
            _ if self.retry_after_ms.is_some() => QqTrouble::RateLimited,
            (_, "internal_error" | "trial_unavailable") => QqTrouble::KeyUnavailable,
            _ => QqTrouble::BrokerUnavailable,
        }
    }
}

fn wait_ms(headers: &HeaderMap, now: SystemTime) -> Option<u64> {
    let value = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if value.len() <= 12 && value.bytes().all(|byte| byte.is_ascii_digit()) {
        let seconds: u64 = value.parse().ok()?;
        return Some((seconds * 1000).min(LONGEST_WAIT_MS));
    }
    let until = httpdate::parse_http_date(value).ok()?;
    let wait = until.duration_since(now).unwrap_or_default().as_millis();
    Some(
        u64::try_from(wait)
            .unwrap_or(LONGEST_WAIT_MS)
            .min(LONGEST_WAIT_MS),
    )
}

pub fn text<'a>(fields: &'a Map<String, Value>, name: &str) -> Option<&'a str> {
    let text = fields.get(name)?.as_str()?.trim();
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use reqwest::header::HeaderValue;

    use super::*;

    #[test]
    fn a_wait_may_be_a_number_of_seconds_or_a_date() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        let date = |seconds| httpdate::fmt_http_date(now + Duration::from_secs(seconds));
        for (value, wait) in [
            (date(30), Some(30_000)),
            (date(0), Some(0)),
            ("Thu, 01 Jan 1970 00:00:00 GMT".to_owned(), Some(0)),
            (date(172_800), Some(LONGEST_WAIT_MS)),
            ("9".to_owned(), Some(9000)),
            ("999999999999".to_owned(), Some(LONGEST_WAIT_MS)),
            ("later".to_owned(), None),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(RETRY_AFTER, HeaderValue::from_str(&value).unwrap());
            assert_eq!(wait_ms(&headers, now), wait, "{value}");
        }
    }
}
