use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE;
use puripuly_base::{Failure, FailureCategory};
use puripuly_network::{Frame, HttpClients, Secret, SocketError, TransportError};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::Value;

use crate::session::Line;
use crate::{failure, pcm};

pub(super) const ADDRESS: &str = "wss://generativelanguage.googleapis.com//ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";
pub(super) const OPENS_WITHIN: Duration = Duration::from_secs(10);
pub(super) const NORMAL: u16 = 1000;
const FAREWELL: Duration = Duration::from_secs(1);
const WRONG_KEY: &str = "api key not valid";
const NO_QUOTA: &str = "you exceeded your current quota";

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct Message {
    pub setup_complete: Option<IgnoredAny>,
    pub server_content: Option<Content>,
    pub go_away: Option<GoAway>,
    pub error: Option<Complaint>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct Content {
    pub input_transcription: Option<Transcription>,
    pub interim_input_transcription: Option<Transcription>,
    pub output_transcription: Option<Transcription>,
    pub turn_complete: Option<bool>,
    pub generation_complete: Option<bool>,
    pub interrupted: Option<bool>,
    pub waiting_for_input: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct Transcription {
    pub text: Option<String>,
    pub language_code: Option<String>,
    pub finished: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct GoAway {
    pub time_left: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(super) struct Complaint {
    code: Option<u16>,
    message: String,
    status: String,
    details: Vec<Value>,
}

#[derive(Clone, Copy)]
pub(super) struct Trouble {
    pub provider: &'static str,
    pub operation: &'static str,
    pub cause: &'static str,
}

impl GoAway {
    pub(super) fn time_left_ms(&self) -> u64 {
        let seconds = self
            .time_left
            .as_deref()
            .and_then(|left| left.strip_suffix('s'))
            .and_then(|seconds| seconds.parse::<f64>().ok())
            .filter(|seconds| seconds.is_finite());
        (seconds.unwrap_or(0.0).max(0.0) * 1_000.0).round() as u64
    }
}

pub(super) fn read(frame: &Frame) -> Result<Message, serde_json::Error> {
    match frame {
        Frame::Text(text) => serde_json::from_str(text),
        Frame::Binary(bytes) => serde_json::from_slice(bytes),
    }
}

pub(super) fn sound<'a>(pieces: impl IntoIterator<Item = &'a [f32]>) -> Frame {
    let mut bytes = Vec::new();
    for piece in pieces {
        bytes.append(&mut pcm::pcm16(piece));
    }
    spoken(&bytes)
}

pub(super) fn silence(samples: usize) -> Frame {
    spoken(&vec![0; samples * 2])
}

fn spoken(pcm: &[u8]) -> Frame {
    let mut text = String::with_capacity(pcm.len() * 4 / 3 + 96);
    text.push_str(r#"{"realtime_input":{"audio":{"data":""#);
    URL_SAFE.encode_string(pcm, &mut text);
    text.push_str(r#"","mime_type":"audio/pcm;rate=16000"}}}"#);
    Frame::Text(text)
}

pub(super) fn end_of_stream() -> Frame {
    Frame::Text(r#"{"realtime_input":{"audioStreamEnd":true}}"#.to_owned())
}

pub(super) fn line(http: &HttpClients, key: &Secret, trouble: Trouble) -> Result<Line, Failure> {
    let client = http.outside().map_err(|error| trouble.unreachable(error))?;
    let mut key = HeaderValue::from_str(key.expose()).map_err(|_| {
        trouble
            .failure(FailureCategory::Configuration)
            .with("reason", "invalid_credential")
    })?;
    key.set_sensitive(true);
    Ok(Line {
        client: client.clone(),
        headers: HeaderMap::from_iter([(HeaderName::from_static("x-goog-api-key"), key)]),
        within: OPENS_WITHIN,
        farewell: FAREWELL,
    })
}

impl Trouble {
    pub(super) fn failure(self, category: FailureCategory) -> Failure {
        failure::failure(self.provider, self.operation, self.cause, category)
    }

    pub(super) fn unreachable(self, error: TransportError) -> Failure {
        failure::transport(self.provider, self.operation, self.cause, error)
    }

    pub(super) fn socket(self, error: &SocketError) -> Failure {
        let mut failure = failure::socket(self.provider, self.operation, self.cause, error);
        match error {
            SocketError::Refused { status, body } => {
                #[derive(Deserialize)]
                struct Refused {
                    error: Complaint,
                }
                if let Ok(Refused { error }) = serde_json::from_str(body)
                    && let Some(category) = error.category(*status)
                {
                    failure.category = category;
                }
            }
            SocketError::Closed(closed) => {
                let reason = closed.reason.to_lowercase();
                if reason.starts_with(WRONG_KEY) {
                    failure.category = FailureCategory::Authentication;
                } else if reason.starts_with(NO_QUOTA) {
                    failure.category = FailureCategory::RateLimit;
                }
            }
            SocketError::Transport(_) => {}
        }
        failure
    }

    pub(super) fn complaint(self, complaint: &Complaint) -> Failure {
        let Some(status) = complaint.code else {
            return self.failure(FailureCategory::Provider);
        };
        let mut failure = failure::refused(self.provider, self.operation, self.cause, status);
        if let Some(category) = complaint.category(status) {
            failure.category = category;
        }
        failure
    }
}

impl Complaint {
    fn category(&self, status: u16) -> Option<FailureCategory> {
        let wrong_key = status == 400 && self.message.to_lowercase().starts_with(WRONG_KEY);
        match &*self.status {
            "UNAUTHENTICATED" => Some(FailureCategory::Authentication),
            "PERMISSION_DENIED" => Some(FailureCategory::Authorization),
            _ if wrong_key => Some(FailureCategory::Authentication),
            _ if status == 429 && self.is_daily() => Some(FailureCategory::Quota),
            _ => None,
        }
    }

    fn is_daily(&self) -> bool {
        self.details
            .iter()
            .filter(|detail| detail["@type"] == "type.googleapis.com/google.rpc.QuotaFailure")
            .filter_map(|detail| detail["violations"].as_array())
            .flatten()
            .filter_map(|violation| violation["quotaId"].as_str())
            .any(|quota| quota.to_lowercase().contains("perday"))
    }
}
