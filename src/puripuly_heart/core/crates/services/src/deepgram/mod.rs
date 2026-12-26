mod machine;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_network::{HttpClients, Secret, SocketError, TransportError};
use puripuly_recognition::{Manners, Service, Session, Terms};
use puripuly_settings::DeepgramStt;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
use url::Url;
use uuid::Uuid;

use crate::failure;
use crate::language;
use crate::session::{Line, start};
use crate::wire::PINGS;

const PROVIDER: &str = "deepgram";
const MODEL: &str = "nova-3";
const ENDPOINT: &str = "wss://api.deepgram.com/v1/listen";
const PROJECTS: &str = "https://api.deepgram.com/v1/projects";
const SESSION: HeaderName = HeaderName::from_static("x-deepgram-session-id");
const CONNECTING: Duration = Duration::from_secs(5);
const FAREWELL: Duration = Duration::from_secs(5);

pub struct Deepgram {
    settings: DeepgramStt,
    vocabulary: Vec<String>,
    key: Secret,
    http: HttpClients,
    endpoint: Url,
}

impl Deepgram {
    pub fn new(
        settings: DeepgramStt,
        vocabulary: Vec<String>,
        key: Secret,
        http: HttpClients,
    ) -> Self {
        Self {
            settings,
            vocabulary,
            key,
            http,
            endpoint: Url::parse(ENDPOINT).expect("a constant address"),
        }
    }

    pub fn at(mut self, endpoint: Url) -> Self {
        self.endpoint = endpoint;
        self
    }

    fn url(&self, channel: Channel, words: &[String], source: &SourceLanguage) -> Url {
        let model = match self.settings.model.as_str() {
            "" => MODEL,
            model => model,
        };
        let language = match source {
            SourceLanguage::Fixed(language) => language,
            SourceLanguage::Detected { expected } => expected.first().map_or("", |first| first),
        };
        let mut url = self.endpoint.clone();
        let mut query = url.query_pairs_mut();
        query
            .append_pair("model", model)
            .append_pair("language", language::deepgram(language))
            .append_pair("encoding", "linear16")
            .append_pair("sample_rate", "16000")
            .append_pair("channels", "1")
            .append_pair(
                "interim_results",
                if channel == Channel::Peer {
                    "true"
                } else {
                    "false"
                },
            )
            .append_pair("punctuate", "true")
            .append_pair("vad_events", "false")
            .append_pair("endpointing", "false");
        if model.trim().eq_ignore_ascii_case(MODEL) {
            for term in words {
                query.append_pair("keyterm", term);
            }
        }
        drop(query);
        url
    }

    fn prepare(
        &self,
        channel: Channel,
        command: Option<&[String]>,
        source: &SourceLanguage,
    ) -> Result<(machine::Deepgram, Line, Url), Failure> {
        let mut headers = headers(&self.key).ok_or_else(|| {
            let category = FailureCategory::Configuration;
            failure::failure(PROVIDER, "readiness", "provider_not_ready", category)
        })?;
        let session = Uuid::new_v4().to_string();
        headers.extend(HeaderValue::try_from(session).ok().map(|id| (SESSION, id)));
        let client = self.http.sockets().map_err(|error| {
            failure::transport(PROVIDER, "readiness", "provider_not_ready", error)
        })?;
        let line = Line {
            client: client.clone(),
            headers,
            within: CONNECTING,
            farewell: FAREWELL,
            pings: Some(PINGS),
        };
        Ok((
            machine::Deepgram::new(channel, command.is_some()),
            line,
            self.url(channel, command.unwrap_or(&self.vocabulary), source),
        ))
    }
}

impl Service for Deepgram {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms::default()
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

fn manners() -> Manners {
    Manners {
        final_within: Duration::from_secs(8),
        ..Manners::default()
    }
}

fn headers(key: &Secret) -> Option<HeaderMap> {
    let mut value = HeaderValue::try_from(format!("Token {}", key.expose())).ok()?;
    value.set_sensitive(true);
    (!key.expose().is_empty()).then(|| HeaderMap::from_iter([(AUTHORIZATION, value)]))
}

pub async fn verify(http: &HttpClients, key: &Secret) -> Result<(), Failure> {
    check(http, key, PROJECTS).await
}

async fn check(http: &HttpClients, key: &Secret, address: &str) -> Result<(), Failure> {
    let headers = headers(key)
        .ok_or_else(|| failure::unverified(PROVIDER, FailureCategory::Authentication))?;
    let failed = |error| failure::key_check(PROVIDER, &SocketError::Transport(error));
    let response = http
        .outside()
        .map_err(failed)?
        .get(address)
        .headers(headers)
        .timeout(CONNECTING)
        .send()
        .await
        .map_err(|error| failed(TransportError::of(&error, false)))?;
    let status = response.status().as_u16();
    if status == 200 {
        return Ok(());
    }
    let body = response.text().await.unwrap_or_default();
    let refused = machine::refused(&SocketError::Refused { status, body });
    Err(failure::key_judged(PROVIDER, refused.failure))
}
