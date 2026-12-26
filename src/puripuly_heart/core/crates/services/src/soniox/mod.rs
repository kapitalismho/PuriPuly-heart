mod assembly;
mod machine;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_network::{HttpClients, Secret, Socket, SocketError};
use puripuly_recognition::{Manners, Service, Session, Terms};
use puripuly_settings::SonioxStt;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde_json::{Value, json};
use url::Url;
use uuid::Uuid;

use self::assembly::Hearing;
use self::machine::Setup;
use crate::failure;
use crate::language;
use crate::session::{Line, start};

const PROVIDER: &str = "soniox";
const MODEL: &str = "stt-rt-v6";
const ENDPOINT: &str = "wss://stt-rt.soniox.com/transcribe-websocket";
const CONNECTING: Duration = Duration::from_secs(5);
const FAREWELL: Duration = Duration::from_millis(400);
const ANSWERING: Duration = Duration::from_secs(3);
const LONGEST_SESSION: Duration = Duration::from_secs(299 * 60);
const LONGEST_PING_S: f64 = 1.0;

pub struct Soniox {
    settings: SonioxStt,
    vocabulary: Vec<String>,
    key: Secret,
    http: HttpClients,
}

impl Soniox {
    pub fn new(
        settings: SonioxStt,
        vocabulary: Vec<String>,
        key: Secret,
        http: HttpClients,
    ) -> Self {
        Self {
            settings,
            vocabulary,
            key,
            http,
        }
    }

    fn endpoint(&self) -> &str {
        match self.settings.endpoint.as_str() {
            "" => ENDPOINT,
            endpoint => endpoint,
        }
    }

    fn greeting(
        &self,
        channel: Channel,
        command: Option<&[String]>,
        source: &SourceLanguage,
    ) -> Value {
        let model = match self.settings.model.as_str() {
            "" => MODEL,
            model => model,
        };
        let mut greeting = json!({
            "model": model,
            "audio_format": "pcm_s16le",
            "sample_rate": 16_000,
            "num_channels": 1,
            "enable_endpoint_detection": false,
            "enable_language_identification": detects(source),
            "enable_speaker_diarization": self.settings.enable_speaker_diarization,
            "enable_reconnect": command.is_none(),
        });
        let hints = language::hints(source, usize::MAX, language::soniox);
        if !hints.is_empty() {
            greeting["language_hints"] = hints.into();
            if channel == Channel::Own {
                greeting["language_hints_strict"] = true.into();
            }
        }
        let words = command.unwrap_or(&self.vocabulary);
        if !words.is_empty() {
            greeting["context"] = json!({"terms": words});
        }
        greeting
    }

    fn prepare(
        &self,
        channel: Channel,
        command: Option<&[String]>,
        source: &SourceLanguage,
    ) -> Result<(machine::Soniox, Line, Url), Failure> {
        let unusable = || {
            let category = FailureCategory::Configuration;
            failure::failure(PROVIDER, "readiness", "provider_not_ready", category)
        };
        let endpoint = Url::parse(self.endpoint())
            .ok()
            .filter(|url| matches!(url.scheme(), "ws" | "wss") && url.fragment().is_none())
            .ok_or_else(unusable)?;
        let headers = headers(&self.key).ok_or_else(unusable)?;
        let pause = self.settings.keepalive_interval_s;
        if pause.is_nan() || pause <= 0.0 || self.settings.trailing_silence_ms < 0 {
            return Err(unusable());
        }
        let client = self.http.sockets().map_err(|error| {
            failure::transport(PROVIDER, "readiness", "provider_not_ready", error)
        })?;
        let setup = Setup {
            channel,
            command: command.is_some(),
            scope: Uuid::new_v4().simple().to_string().into(),
            hearing: Hearing {
                languages: detects(source),
                speakers: self.settings.enable_speaker_diarization,
            },
            endpoint,
            greeting: self.greeting(channel, command, source).to_string(),
            ping_ms: (pause.min(LONGEST_PING_S) * 1000.0) as u64,
            manners: Manners {
                longest_session: Some(LONGEST_SESSION),
                final_within: Duration::from_secs(match channel {
                    Channel::Own => 12,
                    Channel::Peer => 5,
                }),
                ..Manners::default()
            },
        };
        let line = Line {
            client: client.clone(),
            headers,
            within: CONNECTING,
            farewell: FAREWELL,
            pings: None,
        };
        let url = setup.endpoint.clone();
        Ok((machine::Soniox::new(setup), line, url))
    }
}

impl Service for Soniox {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms {
            ready_within: Some(CONNECTING),
            ..Terms::default()
        }
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session {
        start(self.prepare(channel, None, &recognizer.source), clock)
    }

    fn open_command(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        clock: Clock,
        words: Arc<[String]>,
    ) -> Session {
        let prepared = self.prepare(channel, Some(&words), &recognizer.source);
        start(prepared, clock)
    }
}

fn detects(source: &SourceLanguage) -> bool {
    matches!(source, SourceLanguage::Detected { .. })
}

fn headers(key: &Secret) -> Option<HeaderMap> {
    let mut value = HeaderValue::try_from(format!("Bearer {}", key.expose())).ok()?;
    value.set_sensitive(true);
    (!key.expose().is_empty()).then(|| HeaderMap::from_iter([(AUTHORIZATION, value)]))
}

pub async fn verify(http: &HttpClients, key: &Secret) -> Result<(), Failure> {
    let endpoint = Url::parse(ENDPOINT).expect("a constant address");
    check(http, key, &endpoint).await
}

async fn check(http: &HttpClients, key: &Secret, endpoint: &Url) -> Result<(), Failure> {
    let failed = |error: SocketError| failure::key_check(PROVIDER, &error);
    let headers = headers(key)
        .ok_or_else(|| failure::unverified(PROVIDER, FailureCategory::Authentication))?;
    let client = http
        .sockets()
        .map_err(|error| failed(SocketError::Transport(error)))?;
    let mut socket = Socket::connect(client, endpoint, headers, CONNECTING)
        .await
        .map_err(failed)?;
    let greeting = json!({
        "model": MODEL,
        "audio_format": "pcm_s16le",
        "sample_rate": 16_000,
        "num_channels": 1,
        "enable_endpoint_detection": false,
    });
    socket
        .sender
        .text(greeting.to_string())
        .await
        .map_err(failed)?;
    let answer = tokio::time::timeout(ANSWERING, socket.listener.next()).await;
    let _ = tokio::time::timeout(FAREWELL, socket.sender.close(1000)).await;
    match answer {
        Err(_) => Ok(()),
        Ok(Ok(frame)) => machine::accepted(&frame),
        Ok(Err(error)) => Err(failed(error)),
    }
}
