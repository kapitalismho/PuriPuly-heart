use std::fmt::Write;
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use puripuly_base::{Failure, FailureCategory};
use puripuly_gemma::Reply;
use regex::Regex;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde_json::Value;

use crate::failure;
use crate::http::Incoming;
use crate::service::{Provider, ServiceConfig};
use crate::text::strip;

const LONGEST_RETRY_AFTER: Duration = Duration::from_secs(86_400);

static THOUGHT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)</?(?:think|analysis|reasoning)(?:\s|>)|<\|").expect("a constant pattern")
});

#[derive(Debug)]
pub(crate) struct Read {
    pub(crate) text: String,
    pub(crate) usage: String,
}

impl From<&Reply> for Read {
    fn from(reply: &Reply) -> Self {
        let mut usage = format!(
            " input_tokens={} output_tokens={}",
            reply.prompt_tokens, reply.completion_tokens
        );
        if let Some(cached) = reply.cached_tokens {
            write!(usage, " cached_input_tokens={cached}").expect("writing into a string");
        }
        Self {
            text: reply.text.clone(),
            usage,
        }
    }
}

pub(crate) fn read(service: &ServiceConfig, incoming: &Incoming) -> Result<Read, Failure> {
    let provider = service.provider();
    if let ServiceConfig::Extension { extension, .. } = service {
        if !(200..300).contains(&incoming.status) {
            return Err(failure::status(
                provider,
                "translate",
                incoming.status,
                FailureCategory::Provider,
            ));
        }
        let text = extension
            .read(&incoming.headers, &incoming.body)
            .map_err(|reason| failure::unusable(provider, reason))?;
        return Ok(Read {
            text,
            usage: String::new(),
        });
    }
    if incoming.status != 200 {
        return Err(refusal(provider, "translate", incoming));
    }
    let data = json(&incoming.body)
        .filter(Value::is_object)
        .ok_or_else(|| failure::unusable(provider, "invalid_json"))?;
    let text = match provider {
        Provider::IndexTranslate => strict_text(&data),
        Provider::Qwen => chat_text(&data, false),
        _ => chat_text(&data, true),
    }
    .map_err(|reason| failure::unusable(provider, reason))?;
    Ok(Read {
        text,
        usage: usage(&data),
    })
}

pub(crate) fn json(body: &[u8]) -> Option<Value> {
    serde_json::from_slice(body.strip_prefix(b"\xef\xbb\xbf").unwrap_or(body)).ok()
}

pub(crate) fn refusal(provider: Provider, operation: &str, incoming: &Incoming) -> Failure {
    match provider {
        Provider::OpenAi => openai_refusal(operation, incoming),
        Provider::OpenRouter => openrouter_refusal(operation, incoming),
        Provider::IndexTranslate => {
            let reason = match incoming.status {
                413 => "input_limit",
                400 | 422 => "invalid_request",
                _ => "http_status",
            };
            failure::status(
                provider,
                operation,
                incoming.status,
                FailureCategory::Unknown,
            )
            .with("reason", reason)
        }
        _ => failure::status(
            provider,
            operation,
            incoming.status,
            FailureCategory::Provider,
        ),
    }
}

fn openrouter_refusal(operation: &str, incoming: &Incoming) -> Failure {
    let mut failure = failure::status(
        Provider::OpenRouter,
        operation,
        incoming.status,
        FailureCategory::Provider,
    );
    failure.retry_after_ms = retry_after(&incoming.headers);
    if incoming.status == 402
        && let Some(limits) = payment_limits(&incoming.body)
    {
        for (field, value) in limits {
            failure = failure.with(field, value);
        }
    }
    failure
}

fn payment_limits(body: &[u8]) -> Option<Vec<(&'static str, String)>> {
    let data = json(body)?;
    let metadata = data.get("error")?.get("metadata")?.as_object()?;
    let known: [(&str, &str, &[&str]); 2] = [
        (
            "limit_source",
            "limit_source",
            &[
                "openrouter_credits",
                "openrouter_key_limit",
                "openrouter_in_flight_budget",
            ],
        ),
        (
            "reason",
            "limit_reason",
            &["in_flight_budget_exhausted", "weight_exceeds_budget"],
        ),
    ];
    let mut limits = Vec::new();
    for (name, field, allowed) in known {
        match metadata.get(name) {
            None | Some(Value::Null) => {}
            Some(Value::String(value)) if allowed.contains(&value.as_str()) => {
                limits.push((field, value.clone()));
            }
            Some(_) => return None,
        }
    }
    Some(limits)
}

fn retry_after(headers: &HeaderMap) -> Option<u64> {
    let value = strip(headers.get(RETRY_AFTER)?.to_str().ok()?);
    let wait = if !value.is_empty() && value.bytes().all(|digit| digit.is_ascii_digit()) {
        Duration::from_secs(value.parse().ok()?)
    } else {
        httpdate::parse_http_date(value)
            .ok()?
            .duration_since(SystemTime::now())
            .ok()?
    };
    (wait <= LONGEST_RETRY_AFTER).then_some(wait.as_millis() as u64)
}

const OPENAI_CODES: &[&str] = &[
    "invalid_api_key",
    "invalid_parameter",
    "invalid_value",
    "unsupported_parameter",
    "unsupported_value",
    "model_not_found",
    "context_length_exceeded",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "rate_limit_exceeded",
    "permission_denied",
    "account_deactivated",
    "server_error",
];
const OPENAI_TYPES: &[&str] = &[
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "rate_limit_error",
    "insufficient_quota",
    "server_error",
];
const OPENAI_PARAMETERS: &[&str] = &[
    "model",
    "messages",
    "messages[0].role",
    "messages[0].content",
    "messages[0].content[0].prompt_cache_breakpoint",
    "reasoning_effort",
    "temperature",
    "max_completion_tokens",
    "prompt_cache_options",
    "prompt_cache_options.mode",
    "prompt_cache_options.ttl",
];

fn openai_refusal(operation: &str, incoming: &Incoming) -> Failure {
    let data = json(&incoming.body).unwrap_or_default();
    let detail = |name: &str, known: &[&str]| {
        let value = data
            .get("error")
            .and_then(|error| error.get(name))
            .and_then(Value::as_str);
        value
            .filter(|value| known.contains(value))
            .unwrap_or("unknown")
            .to_owned()
    };
    let code = detail("code", OPENAI_CODES);
    let category = match code.as_str() {
        "insufficient_quota" | "billing_hard_limit_reached" => FailureCategory::Quota,
        _ => FailureCategory::Unknown,
    };
    failure::status(Provider::OpenAi, operation, incoming.status, category)
        .with("openai_error_code", code)
        .with("openai_error_type", detail("type", OPENAI_TYPES))
        .with("openai_error_param", detail("param", OPENAI_PARAMETERS))
}

fn chat_text(data: &Value, limited: bool) -> Result<String, &'static str> {
    let choices = data
        .get("choices")
        .and_then(Value::as_array)
        .filter(|choices| !choices.is_empty())
        .ok_or("no_choices")?;
    if limited
        && choices
            .iter()
            .any(|choice| choice["finish_reason"] == "length")
    {
        return Err("truncated");
    }
    match choices[0]
        .get("message")
        .and_then(|message| message.get("content"))
    {
        Some(Value::String(content)) => match strip(content) {
            "" => Err("empty_content"),
            text => Ok(text.to_owned()),
        },
        Some(Value::Array(parts)) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .map(strip)
                .filter(|text| !text.is_empty())
                .collect();
            if texts.is_empty() {
                Err("no_content")
            } else {
                Ok(texts.join("\n"))
            }
        }
        _ => Err("no_content"),
    }
}

fn strict_text(data: &Value) -> Result<String, &'static str> {
    const INVALID: &str = "invalid_response";
    let Some([choice]) = data
        .get("choices")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
    else {
        return Err(INVALID);
    };
    match choice.get("finish_reason").and_then(Value::as_str) {
        Some("stop") => {}
        Some("length") => return Err("output_limit"),
        _ => return Err(INVALID),
    }
    let message = &choice["message"];
    let unexpected = ["tool_calls", "function_call", "refusal"]
        .iter()
        .any(|name| present(&message[name]));
    if message["role"] != "assistant" || unexpected {
        return Err(INVALID);
    }
    let content = match &message["content"] {
        Value::String(content) => content.clone(),
        Value::Array(parts) => parts
            .iter()
            .map(|part| part["text"].as_str().filter(|_| part["type"] == "text"))
            .collect::<Option<Vec<_>>>()
            .ok_or(INVALID)?
            .join("\n"),
        _ => return Err(INVALID),
    };
    match strip(&content) {
        "" => Err(INVALID),
        _ if THOUGHT.is_match(&content) => Err(INVALID),
        text => Ok(text.to_owned()),
    }
}

fn present(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) => true,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

fn usage(data: &Value) -> String {
    let usage = &data["usage"];
    let output = &usage["completion_tokens_details"]["reasoning_tokens"];
    let mut line = String::new();
    for (name, value) in [
        ("input_tokens", &usage["prompt_tokens"]),
        ("output_tokens", &usage["completion_tokens"]),
        (
            "cached_input_tokens",
            &usage["prompt_tokens_details"]["cached_tokens"],
        ),
        (
            "reasoning_tokens",
            if output.is_null() {
                &usage["reasoning_tokens"]
            } else {
                output
            },
        ),
    ] {
        if let Some(count) = value.as_u64() {
            write!(line, " {name}={count}").expect("writing into a string");
        }
    }
    line
}
