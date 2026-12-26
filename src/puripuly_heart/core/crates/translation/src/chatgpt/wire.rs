use std::fmt::Write as _;
use std::io;

use puripuly_base::{Failure, FailureCategory};
use puripuly_network::TransportError;
use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use serde_json::{Value, json};

use super::Refusal;
use crate::answer::Read;
use crate::failure;
use crate::service::{OPENAI_LUNA, Provider};
use crate::text::strip;

const LONGEST_ANSWER: usize = 2_000;

pub(crate) fn question(system: &str, user: &str) -> String {
    let body = json!({
        "type": "response.create",
        "model": OPENAI_LUNA,
        "store": false,
        "reasoning": {"effort": "none"},
        "instructions": system,
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": user}],
        }],
    });
    let mut output = Vec::with_capacity(1024 + system.len() + user.len());
    let mut serializer = Serializer::with_formatter(&mut output, PythonDefaults);
    body.serialize(&mut serializer)
        .expect("JSON values serialize into memory");
    String::from_utf8(output).expect("the output is ASCII")
}

struct PythonDefaults;

impl Formatter for PythonDefaults {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        to: &mut W,
        first: bool,
    ) -> io::Result<()> {
        to.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        to: &mut W,
        first: bool,
    ) -> io::Result<()> {
        to.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, to: &mut W) -> io::Result<()> {
        to.write_all(b": ")
    }

    fn write_string_fragment<W: ?Sized + io::Write>(
        &mut self,
        to: &mut W,
        text: &str,
    ) -> io::Result<()> {
        let mut units = [0; 2];
        for character in text.chars() {
            if matches!(character, ' '..='~') {
                to.write_all(&[character as u8])?;
                continue;
            }
            for unit in character.encode_utf16(&mut units) {
                write!(to, "\\u{unit:04x}")?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Heard {
    text: String,
    length: usize,
}

impl Heard {
    pub(crate) fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub(crate) fn hear(&mut self, frame: &[u8]) -> Result<Option<Read>, Refusal> {
        let unusable = |reason| Refusal::from(failure::unusable(Provider::ChatGpt, reason));
        let event: Value = serde_json::from_slice(frame).map_err(|_| unusable("invalid_json"))?;
        match event["type"].as_str() {
            Some("response.output_text.delta") => {
                let delta = event["delta"].as_str().unwrap_or_default();
                self.text.push_str(delta);
                self.length += delta.chars().count();
                if self.length > LONGEST_ANSWER {
                    return Err(unusable("truncated"));
                }
                Ok(None)
            }
            Some("response.completed") => match strip(&self.text) {
                "" => Err(unusable("empty_content")),
                text => Ok(Some(Read {
                    text: text.to_owned(),
                    usage: usage(&event["response"]["usage"]),
                })),
            },
            Some("error") => {
                let status = event["status"].as_u64();
                Err(refusal(&event["error"], status))
            }
            Some("response.failed" | "response.incomplete") => {
                let response = &event["response"];
                let error = match &response["error"] {
                    Value::Null => &response["incomplete_details"],
                    error => error,
                };
                Err(refusal(error, None))
            }
            _ => Ok(None),
        }
    }
}

fn refusal(error: &Value, status: Option<u64>) -> Refusal {
    let code = error["code"].as_str().filter(|code| !code.is_empty());
    let (code, known) = match code {
        None => (None, None),
        Some(code) => match CODES.iter().find(|(known, _)| *known == code) {
            Some((code, status)) => (Some(*code), *status),
            None => (Some("unknown"), None),
        },
    };
    let status = known.or_else(|| {
        status
            .and_then(|status| u16::try_from(status).ok())
            .filter(|status| (100..=599).contains(status))
    });
    refused(status, code)
}

const CODES: [(&str, Option<u16>); 8] = [
    ("subscription_sharing_usage_limit_exceeded", Some(429)),
    ("subscription_sharing_user_not_eligible", Some(403)),
    ("subscription_sharing_invalid_user", Some(401)),
    ("subscription_sharing_usage_unavailable", Some(503)),
    ("subscription_sharing_user_unavailable", Some(503)),
    ("subscription_sharing_unsupported_capability", Some(400)),
    ("subscription_sharing_route_not_supported", Some(403)),
    ("chatpass_v2_scope_not_authorized", None),
];

pub(crate) fn refused(status: Option<u16>, code: Option<&'static str>) -> Refusal {
    let provider = Provider::ChatGpt;
    let failure = match status {
        Some(status) => failure::status(provider, "translate", status, FailureCategory::Provider),
        None => failure::unusable(provider, "refused"),
    };
    Refusal {
        renewable: status == Some(401) && code.is_none(),
        failure: match code {
            Some(code) => failure.with(failure::CHATGPT_CODE, code),
            None => failure,
        },
    }
}

pub(crate) fn silent() -> Refusal {
    let error = TransportError::Timeout;
    Refusal {
        renewable: true,
        failure: failure::transport(Provider::ChatGpt, "translate", &error),
    }
}

pub(crate) fn dropped() -> Refusal {
    Refusal::from(
        Failure::new(
            "provider.llm",
            "translate",
            "provider.unknown",
            FailureCategory::Unknown,
        )
        .with("provider", Provider::ChatGpt.label())
        .with("reason", "connection_closed"),
    )
}

fn usage(usage: &Value) -> String {
    let mut line = String::new();
    for (name, value) in [
        ("input_tokens", &usage["input_tokens"]),
        ("output_tokens", &usage["output_tokens"]),
        (
            "cached_input_tokens",
            &usage["input_tokens_details"]["cached_tokens"],
        ),
        (
            "reasoning_tokens",
            &usage["output_tokens_details"]["reasoning_tokens"],
        ),
    ] {
        if let Some(count) = value.as_u64() {
            write!(line, " {name}={count}").expect("writing into a string");
        }
    }
    line
}
