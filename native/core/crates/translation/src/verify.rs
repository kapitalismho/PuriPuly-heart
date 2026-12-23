use std::time::Duration;

use puripuly_base::{Failure, FailureCategory};
use puripuly_messages::Message;
use serde_json::json;

use crate::answer;
use crate::failure::{self, OPENROUTER_AUTH};
use crate::http::{Incoming, Outgoing, exchange};
use crate::service::{OPENAI_LUNA, Provider};
use puripuly_network::{HttpClients, Secret, TransportError};

const DEADLINE: Duration = Duration::from_secs(10);
const OPERATION: &str = "key_verification";
const DEEPSEEK_MODEL: &str = "deepseek-flash";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyCheck {
    OpenRouter,
    OpenAi,
    DeepSeek,
    Qwen { base_url: String, model: String },
}

impl KeyCheck {
    pub async fn run(&self, key: &Secret, http: &HttpClients) -> Result<(), Failure> {
        let outgoing = self.outgoing(key)?;
        let incoming = exchange(http, outgoing)
            .await
            .map_err(|error| self.unreachable(error))?;
        self.read(&incoming)
    }

    pub(crate) fn outgoing(&self, key: &Secret) -> Result<Outgoing, Failure> {
        let ping = json!([{"role": "user", "content": "ping"}]);
        let outgoing = match self {
            Self::OpenRouter => {
                Outgoing::get("https://openrouter.ai/api/v1/key")?.authorized(key)?
            }
            Self::OpenAi => Outgoing::json(
                "https://api.openai.com/v1/chat/completions",
                Some(key),
                &json!({
                    "model": OPENAI_LUNA,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "reasoning_effort": "none",
                    "temperature": 0.6,
                    "max_completion_tokens": 16,
                }),
            )?,
            Self::DeepSeek => Outgoing::json(
                "https://api.deepseek.com/chat/completions",
                Some(key),
                &json!({
                    "model": DEEPSEEK_MODEL,
                    "messages": ping,
                    "thinking": {"type": "disabled"},
                    "max_tokens": 1,
                }),
            )?,
            Self::Qwen { base_url, model } => Outgoing::json(
                &format!("{base_url}/chat/completions"),
                Some(key),
                &json!({"model": model, "messages": ping, "enable_thinking": false, "max_tokens": 1}),
            )?,
        };
        Ok(outgoing.within(DEADLINE))
    }

    fn provider(&self) -> Provider {
        match self {
            Self::OpenRouter => Provider::OpenRouter,
            Self::OpenAi => Provider::OpenAi,
            Self::DeepSeek => Provider::DeepSeek,
            Self::Qwen { .. } => Provider::Qwen,
        }
    }

    pub(crate) fn read(&self, incoming: &Incoming) -> Result<(), Failure> {
        let status = incoming.status;
        match self {
            Self::Qwen { .. } if (200..300).contains(&status) => Ok(()),
            _ if status == 200 => Ok(()),
            Self::OpenRouter => {
                let (reason, category) = match status {
                    401 => ("credential_rejected", FailureCategory::Authentication),
                    403 => ("access_denied", FailureCategory::Provider),
                    429 => ("rate_limit", FailureCategory::RateLimit),
                    408 | 504 => ("timeout", FailureCategory::Timeout),
                    500..=599 => ("service_unavailable", FailureCategory::Unavailable),
                    _ => ("http", FailureCategory::Provider),
                };
                let mut failure = openrouter(reason, category);
                failure.status = Some(status);
                Err(failure)
            }
            Self::OpenAi => Err(answer::refusal(Provider::OpenAi, OPERATION, incoming)),
            Self::DeepSeek => Err(failure::status(
                Provider::DeepSeek,
                "probe",
                status,
                FailureCategory::Provider,
            )),
            Self::Qwen { .. } => Err(failure::status(
                Provider::Qwen,
                OPERATION,
                status,
                FailureCategory::Unknown,
            )),
        }
    }

    pub(crate) fn unreachable(&self, error: TransportError) -> Failure {
        let Self::OpenRouter = self else {
            return failure::transport(self.provider(), OPERATION, &error);
        };
        match error {
            TransportError::Timeout => openrouter("timeout", FailureCategory::Timeout),
            TransportError::Misconfigured(_) => openrouter("unknown", FailureCategory::Unknown),
            error => openrouter(error.reason(), FailureCategory::Connectivity),
        }
        .with("transport_error", error.reason())
    }
}

fn openrouter(reason: &str, category: FailureCategory) -> Failure {
    Failure::new(
        OPENROUTER_AUTH,
        OPERATION,
        &format!("openrouter.auth.{reason}"),
        category,
    )
    .with("provider", "openrouter")
}

pub fn verification_message(failure: &Failure) -> Message {
    let message = failure::message(failure);
    if message.id.starts_with("error.") {
        return Message::new(message.id);
    }
    Message::new(match failure::category_text(failure.category) {
        "auth" => "error.api_key_invalid",
        "timeout" => "error.network_timeout",
        "network" => "error.network_error",
        _ => "error.unknown",
    })
}
