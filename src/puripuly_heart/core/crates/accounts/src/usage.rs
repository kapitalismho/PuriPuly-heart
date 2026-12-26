use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{HttpClients, TransportError};
use puripuly_secrets::Secret;
use serde_json::Value;

pub const ADDRESS: &str = "https://openrouter.ai/api/v1/key";
const TIMEOUT: Duration = Duration::from_secs(10);
const LONGEST_ANSWER: usize = 65_536;
const USED_UP_USD: f64 = 0.0007;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Usage {
    limit: Option<f64>,
    remaining: Option<f64>,
}

impl Usage {
    pub fn read(payload: &Value) -> Option<Self> {
        let data = payload.get("data")?.as_object()?;
        let number = |name| data.get(name).and_then(Value::as_f64);
        Some(Self {
            limit: number("limit"),
            remaining: number("limit_remaining"),
        })
    }

    pub fn percent(&self) -> Option<u8> {
        let limit = self.limit.filter(|limit| *limit > 0.0)?;
        let percent = (self.remaining? / limit * 100.0).round_ties_even();
        Some(percent.clamp(0.0, 100.0) as u8)
    }

    pub fn is_used_up(&self) -> bool {
        self.remaining
            .is_some_and(|remaining| remaining <= USED_UP_USD)
    }

    pub async fn fetch(
        clients: &HttpClients,
        address: &str,
        key: &Secret,
    ) -> Result<Self, Failure> {
        let client = clients.outside().map_err(unreached)?;
        let request = client.get(address).bearer_auth(key.expose().trim());
        let failed = |error: reqwest::Error| unreached(TransportError::of(&error, false));
        let mut response = request.timeout(TIMEOUT).send().await.map_err(failed)?;
        let status = response.status();
        if !status.is_success() {
            let (code, category) = match status.as_u16() {
                401 => ("provider_auth_failed", FailureCategory::Authentication),
                403 => ("provider_access_denied", FailureCategory::Authorization),
                429 => ("provider_rate_limited", FailureCategory::RateLimit),
                _ => ("provider_http_error", FailureCategory::Provider),
            };
            let mut failure = failure(code, category);
            failure.status = Some(status.as_u16());
            return Err(failure);
        }
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(failed)? {
            body.extend_from_slice(&chunk);
            if body.len() > LONGEST_ANSWER {
                return Err(invalid());
            }
        }
        let payload = serde_json::from_slice(&body).map_err(|_| invalid())?;
        Self::read(&payload).ok_or_else(invalid)
    }
}

fn unreached(error: TransportError) -> Failure {
    let (code, category) = match error {
        TransportError::Timeout => ("provider_timeout", FailureCategory::Timeout),
        TransportError::Misconfigured(_) => (
            "provider_network_configuration",
            FailureCategory::Configuration,
        ),
        _ => ("provider_network_error", FailureCategory::Connectivity),
    };
    failure(code, category).with("network_error_kind", error.reason())
}

fn invalid() -> Failure {
    failure("provider_response_invalid", FailureCategory::Provider)
}

fn failure(code: &str, category: FailureCategory) -> Failure {
    Failure::new("managed_usage", "managed_usage_refresh", code, category)
        .with("provider", "openrouter")
}
