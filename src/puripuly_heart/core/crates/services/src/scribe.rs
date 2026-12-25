use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::{Service, Session, Terms};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use url::Url;

use crate::failure;
use crate::session::{Line, start};
use crate::wire::PINGS;
use machine::Machine;
pub(crate) use machine::read_start;

mod machine;
mod speakers;
#[cfg(test)]
mod tests;

pub(crate) const PROVIDER: &str = "elevenlabs_scribe";
pub(crate) const ENDPOINT: &str = "wss://api.elevenlabs.io/v1/speech-to-text/realtime";
const MODEL: &str = "scribe_v3_live";
const MOST_TERMS: usize = 50;
const LONGEST_TERM: usize = 20;
const CONNECTING: Duration = Duration::from_secs(10);
const FAREWELL: Duration = Duration::from_secs(1);

pub struct Scribe {
    http: HttpClients,
    endpoint: String,
    key: Secret,
    terms: Vec<String>,
    tells_speakers: bool,
}

impl Scribe {
    pub fn new(http: HttpClients, key: Secret, terms: Vec<String>, tells_speakers: bool) -> Self {
        Self::at(http, ENDPOINT.to_owned(), key, terms, tells_speakers)
    }

    pub(crate) fn at(
        http: HttpClients,
        endpoint: String,
        key: Secret,
        terms: Vec<String>,
        tells_speakers: bool,
    ) -> Self {
        Self {
            http,
            endpoint,
            key,
            terms: shortened(&terms),
            tells_speakers,
        }
    }

    fn speakers(&self, channel: Channel) -> bool {
        self.tells_speakers && channel == Channel::Peer
    }

    fn address(
        &self,
        channel: Channel,
        terms: &[String],
        source: &SourceLanguage,
    ) -> Result<Url, Failure> {
        let language = match source {
            SourceLanguage::Fixed(language) => language_code(language),
            SourceLanguage::Detected { .. } => None,
        };
        let speakers = self.speakers(channel);
        address(&self.endpoint, language.as_deref(), terms, speakers)
    }

    fn listen(
        &self,
        channel: Channel,
        terms: &[String],
        recognizer: &Recognizer,
        clock: Clock,
    ) -> Session {
        let prepared = line(&self.http, &self.key).and_then(|line| {
            let url = self.address(channel, terms, &recognizer.source)?;
            Ok((Machine::new(self.speakers(channel)), line, url))
        });
        start(prepared, clock)
    }
}

impl Service for Scribe {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms::default()
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session {
        self.listen(channel, &self.terms, &recognizer, clock)
    }

    fn open_command(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        clock: Clock,
        words: Arc<[String]>,
    ) -> Session {
        self.listen(channel, &shortened(&words), &recognizer, clock)
    }
}

pub(crate) fn line(http: &HttpClients, key: &Secret) -> Result<Line, Failure> {
    let client = http
        .outside()
        .map_err(|error| failure::transport(PROVIDER, "readiness", "provider_not_ready", error))?;
    let mut key =
        HeaderValue::from_str(key.expose()).map_err(|_| unusable("invalid_credential"))?;
    key.set_sensitive(true);
    Ok(Line {
        client: client.clone(),
        headers: HeaderMap::from_iter([(HeaderName::from_static("xi-api-key"), key)]),
        within: CONNECTING,
        farewell: FAREWELL,
        pings: Some(PINGS),
    })
}

fn unusable(what: &str) -> Failure {
    let category = FailureCategory::Configuration;
    failure::failure(PROVIDER, "readiness", "provider_not_ready", category).with("reason", what)
}

pub(crate) fn address(
    endpoint: &str,
    language: Option<&str>,
    terms: &[String],
    speakers: bool,
) -> Result<Url, Failure> {
    let mut url = Url::parse(endpoint).map_err(|_| unusable("invalid_url"))?;
    let told = if speakers { "true" } else { "false" };
    url.query_pairs_mut()
        .append_pair("model_id", MODEL)
        .append_pair("audio_format", "pcm_16000")
        .append_pair("commit_strategy", "manual")
        .append_pair("diarize", told)
        .append_pair("include_timestamps", told)
        .append_pair("filter_background_audio", "false");
    match language {
        Some(language) => {
            url.query_pairs_mut().append_pair("language_code", language);
        }
        None if speakers => {
            url.query_pairs_mut().append_pair("multilang_mode", "true");
        }
        None => {}
    }
    url.query_pairs_mut()
        .extend_pairs(terms.iter().map(|term| ("keyterms", term)));
    Ok(url)
}

fn language_code(language: &str) -> Option<String> {
    let base = language.trim().split('-').next()?.to_lowercase();
    (!base.is_empty() && base != "auto").then_some(base)
}

fn shortened(terms: &[String]) -> Vec<String> {
    let mut kept: Vec<String> = Vec::new();
    for term in terms {
        let term: String = term.trim().chars().take(LONGEST_TERM).collect();
        if !term.is_empty() && !kept.contains(&term) {
            kept.push(term);
        }
        if kept.len() == MOST_TERMS {
            break;
        }
    }
    kept
}
