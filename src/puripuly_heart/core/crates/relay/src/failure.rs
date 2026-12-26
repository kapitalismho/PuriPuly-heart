use std::collections::BTreeMap;

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::TransportError;
use puripuly_network::first_party::{self, Answer, Shape};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Problem {
    AuthenticationFailed,
    AuthenticationUnavailable,
    RateLimited,
    TurnExhausted,
    Busy,
    TooLarge,
    Rejected,
    AllowanceExhausted,
    Shutdown,
    UnsupportedProtocol,
    Unreachable,
    Proxy,
    Tls,
    EdgeChallenge,
    UnexpectedHtml,
    UnexpectedStatus,
    InvalidResponse,
    StreamInterrupted,
    StreamInvalid,
    InvalidReport,
    InvalidReceipt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Token,
    Classify,
    Respond,
    Support,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Evidence {
    pub category: FailureCategory,
    pub fields: BTreeMap<String, Value>,
    pub status: Option<u16>,
    pub retry_after_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RelayFailure {
    pub problem: Problem,
    pub evidence: Option<Box<Evidence>>,
}

impl Problem {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AuthenticationFailed => "service_authentication_failed",
            Self::AuthenticationUnavailable => "service_authentication_unavailable",
            Self::RateLimited => "service_rate_limited",
            Self::TurnExhausted => "service_turn_exhausted",
            Self::Busy => "service_busy",
            Self::TooLarge => "request_too_large",
            Self::Rejected => "request_rejected",
            Self::AllowanceExhausted => "service_allowance_exhausted",
            Self::Shutdown => "service_shutdown",
            Self::UnsupportedProtocol => "unsupported_protocol",
            Self::Unreachable => "relay_unavailable",
            Self::Proxy => "proxy_failed",
            Self::Tls => "tls_failed",
            Self::EdgeChallenge => "edge_challenge",
            Self::UnexpectedHtml => "unexpected_html",
            Self::UnexpectedStatus => "unexpected_http_status",
            Self::InvalidResponse => "invalid_response",
            Self::StreamInterrupted => "stream_interrupted",
            Self::StreamInvalid => "stream_invalid",
            Self::InvalidReport => "invalid_support_report",
            Self::InvalidReceipt => "invalid_support_receipt",
        }
    }

    pub fn told_by_service(self) -> bool {
        matches!(
            self,
            Self::AuthenticationFailed
                | Self::AuthenticationUnavailable
                | Self::RateLimited
                | Self::TurnExhausted
                | Self::Busy
                | Self::TooLarge
                | Self::Rejected
                | Self::AllowanceExhausted
                | Self::Shutdown
                | Self::UnsupportedProtocol
        )
    }
}

impl Endpoint {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Token => "broker_token",
            Self::Classify => "relay_classify",
            Self::Respond => "relay_response",
            Self::Support => "relay_support",
        }
    }
}

impl From<Problem> for RelayFailure {
    fn from(problem: Problem) -> Self {
        Self {
            problem,
            evidence: None,
        }
    }
}

impl RelayFailure {
    pub fn describe(&self, component: &str, operation: &str, code: &str) -> Failure {
        let evidence = self.evidence.as_deref();
        let category = evidence.map_or(FailureCategory::Unknown, |found| found.category);
        let mut failure = Failure::new(component, operation, code, category);
        if let Some(found) = evidence {
            failure.fields = found.fields.clone();
            failure.status = found.status;
            failure.retry_after_ms = found.retry_after_ms;
        }
        if self.problem.told_by_service() {
            failure = failure.with("service_code", self.problem.as_str());
        }
        failure
    }

    pub(crate) fn because(problem: Problem, evidence: Evidence) -> Self {
        Self {
            problem,
            evidence: Some(Box::new(evidence)),
        }
    }

    pub(crate) fn unreachable(endpoint: Endpoint, error: TransportError) -> Self {
        let problem = match error {
            TransportError::Proxy => Problem::Proxy,
            TransportError::Tls | TransportError::Misconfigured("invalid_tls_configuration") => {
                Problem::Tls
            }
            TransportError::Misconfigured(_) => Problem::Proxy,
            TransportError::Timeout | TransportError::Network => Problem::Unreachable,
        };
        let evidence = Evidence::lost(endpoint, error)
            .with("stage", "request_send")
            .with("dispatch_certainty", "possible");
        Self::because(problem, evidence)
    }

    pub(crate) fn cut_short(endpoint: Endpoint, answer: &Answer, error: TransportError) -> Self {
        let mut evidence = Evidence::lost(endpoint, error).with_answer(answer);
        evidence = evidence.with("stage", "response_body");
        if endpoint != Endpoint::Respond {
            return Self::because(Problem::Unreachable, evidence);
        }
        let problem = Problem::StreamInterrupted;
        Self::because(problem, evidence.with("agent_failure", problem.as_str()))
    }

    pub(crate) fn unusable(problem: Problem, endpoint: Endpoint, answer: &Answer) -> Self {
        let category = match problem {
            Problem::StreamInterrupted => FailureCategory::Connectivity,
            _ => FailureCategory::Provider,
        };
        let evidence = Evidence::answered(endpoint, answer, category);
        Self::because(problem, evidence.with("agent_failure", problem.as_str()))
    }

    pub(crate) fn page(endpoint: Endpoint, answer: &Answer) -> Option<Self> {
        let problem = match answer.evidence.shape? {
            Shape::EdgeChallenge => Problem::EdgeChallenge,
            Shape::Html => Problem::UnexpectedHtml,
        };
        Some(Self::unusable(problem, endpoint, answer))
    }

    pub(crate) fn field(mut self, name: &str, value: &str) -> Self {
        if let Some(evidence) = &mut self.evidence {
            evidence.fields.insert(name.to_owned(), value.into());
        }
        self
    }
}

impl Evidence {
    pub(crate) fn answered(endpoint: Endpoint, answer: &Answer, category: FailureCategory) -> Self {
        let evidence = Self::about(endpoint, category).with_answer(answer);
        if answer.error().is_some() {
            return evidence.with("response_shape", "public_error_envelope");
        }
        evidence
    }

    fn lost(endpoint: Endpoint, error: TransportError) -> Self {
        let category = match error {
            TransportError::Timeout => FailureCategory::Timeout,
            _ => FailureCategory::Connectivity,
        };
        let field = match error {
            TransportError::Misconfigured(_) => "configuration_error",
            _ => "network_error_kind",
        };
        Self::about(endpoint, category).with(field, error.reason())
    }

    fn about(endpoint: Endpoint, category: FailureCategory) -> Self {
        Self {
            category,
            fields: BTreeMap::from([("agent_endpoint".to_owned(), endpoint.as_str().into())]),
            status: None,
            retry_after_ms: None,
        }
    }

    fn with_answer(mut self, answer: &Answer) -> Self {
        let first_party::Evidence { ray, shape } = &answer.evidence;
        if let Some(ray) = ray {
            self = self.with("cf_ray", ray);
        }
        if let Some(shape) = shape {
            self = self.with("response_shape", shape.as_str());
        }
        self.status = Some(answer.status);
        self.with("stage", "protocol_parse")
            .with("dispatch_certainty", "response_received")
    }

    pub(crate) fn with(mut self, name: &str, value: &str) -> Self {
        self.fields.insert(name.to_owned(), value.into());
        self
    }
}
