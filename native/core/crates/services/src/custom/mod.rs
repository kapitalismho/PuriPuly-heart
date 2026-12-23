mod address;
mod offline;
mod realtime;
mod sound;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{Recognizer, SourceLanguage};
use puripuly_base::{Channel, Clock, Failure, FailureCategory};
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::{News, Refusal, Service, Session, Terms};
use puripuly_settings::{
    CustomStt, CustomSttCompatibility, CustomSttMode, RealtimeProfile, SttProvider,
};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value, json};
use url::Url;

use self::offline::Offline;
use self::realtime::Realtime;
use crate::failure;
use crate::language;
use crate::session::{Line, start};

const PROVIDER: &str = "custom";
const BETA: HeaderName = HeaderName::from_static("openai-beta");
const OFFICIAL_RATE: usize = 24_000;
const LIVE_TRANSCRIBE: &str = "gpt-live-transcribe";
const CONNECTING: Duration = Duration::from_secs(5);
const FAREWELL: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dialect {
    Offline,
    Realtime(RealtimeProfile),
}

pub struct Custom {
    provider: SttProvider,
    settings: CustomStt,
    key: Secret,
    http: HttpClients,
}

struct Greeting {
    url: Url,
    headers: HeaderMap,
    update: Value,
}

impl Custom {
    pub fn new(provider: SttProvider, settings: CustomStt, key: Secret, http: HttpClients) -> Self {
        Self {
            provider,
            settings,
            key,
            http,
        }
    }

    fn dialect(&self) -> Option<Dialect> {
        let live = Dialect::Realtime(self.settings.realtime_profile);
        match &self.provider {
            SttProvider::CustomOffline => return Some(Dialect::Offline),
            SttProvider::CustomRealtime => return Some(live),
            _ => {}
        }
        match (&self.settings.mode, &self.settings.compatibility) {
            (CustomSttMode::Offline, CustomSttCompatibility::OpenaiTranscription) => {
                Some(Dialect::Offline)
            }
            (CustomSttMode::Realtime, CustomSttCompatibility::OpenaiRealtime) => Some(live),
            _ => None,
        }
    }

    fn headers(&self) -> Option<HeaderMap> {
        let key = self.key.expose().trim();
        if key.is_empty() {
            return Some(HeaderMap::new());
        }
        let mut value = HeaderValue::try_from(format!("Bearer {key}")).ok()?;
        value.set_sensitive(true);
        Some(HeaderMap::from_iter([(AUTHORIZATION, value)]))
    }

    fn offline(&self, source: &SourceLanguage) -> Result<Offline, Failure> {
        let extra = address::extra(&self.settings.extra).map_err(|_| unusable())?;
        let mut url = address::transcription(&self.settings.endpoint).map_err(|_| unusable())?;
        address::with_query(
            &mut url,
            extra.iter().map(|(key, value)| (key.as_str(), value)),
        );
        Ok(Offline {
            client: self.client()?,
            url,
            headers: self.headers().ok_or_else(unusable)?,
            fields: offline::fields(&self.settings.model, spoken(source), &extra),
            within: offline::ANSWERING,
        })
    }

    fn greeting(
        &self,
        profile: RealtimeProfile,
        source: &SourceLanguage,
    ) -> Result<Greeting, Failure> {
        let model = self.settings.model.as_str();
        let extra = address::extra(&self.settings.extra).map_err(|_| unusable())?;
        let mut url = address::realtime(&self.settings.endpoint).map_err(|_| unusable())?;
        let mut headers = self.headers().ok_or_else(unusable)?;
        let mut transcription = Map::new();
        if !model.is_empty() {
            transcription.insert("model".to_owned(), model.into());
        }
        let official = profile == RealtimeProfile::Official;
        if let Some(language) = spoken(source) {
            let several = official
                && model
                    .strip_prefix(LIVE_TRANSCRIBE)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'));
            if several {
                transcription.insert("languages".to_owned(), json!([language]));
            } else {
                transcription.insert("language".to_owned(), language.into());
            }
        }
        let model = Value::from(model);
        let extra = extra.iter().map(|(key, value)| (key.as_str(), value));
        let session = if official {
            if self.settings.model.trim().is_empty() {
                return Err(unusable());
            }
            let intent = Value::from("transcription");
            let extra = extra
                .filter(|(key, _)| !["model", "intent"].contains(&key.to_lowercase().as_str()));
            address::with_query(&mut url, [("intent", &intent)].into_iter().chain(extra));
            json!({
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": OFFICIAL_RATE},
                        "transcription": transcription,
                        "turn_detection": null,
                    },
                },
            })
        } else {
            let named =
                self.settings.model.is_empty() || extra.clone().any(|(key, _)| key == "model");
            address::with_query(&mut url, extra.chain((!named).then_some(("model", &model))));
            headers.insert(BETA, HeaderValue::from_static("realtime=v1"));
            json!({"input_audio_transcription": transcription, "turn_detection": null})
        };
        Ok(Greeting {
            url,
            headers,
            update: json!({"type": "session.update", "session": session}),
        })
    }

    fn realtime(
        &self,
        profile: RealtimeProfile,
        source: &SourceLanguage,
    ) -> Result<(Realtime, Line, Url), Failure> {
        let greeting = self.greeting(profile, source)?;
        let line = Line {
            client: self.client()?,
            headers: greeting.headers,
            within: CONNECTING,
            farewell: FAREWELL,
            pings: None,
        };
        let machine = Realtime::new(
            profile == RealtimeProfile::Official,
            greeting.update.to_string(),
        );
        Ok((machine, line, greeting.url))
    }

    fn client(&self) -> Result<reqwest::Client, Failure> {
        self.http
            .nearby()
            .cloned()
            .map_err(|error| failure::transport(PROVIDER, "readiness", "provider_not_ready", error))
    }
}

impl Service for Custom {
    fn provider(&self) -> &str {
        self.provider.as_str()
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms::default()
    }

    fn open(&self, _channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session {
        let prepared = match self.dialect() {
            Some(Dialect::Realtime(profile)) => {
                return start(self.realtime(profile, &recognizer.source), clock);
            }
            Some(Dialect::Offline) => self.offline(&recognizer.source),
            None => Err(unusable()),
        };
        Session::start(move |orders, news| async move {
            match prepared {
                Ok(offline) => offline.run(orders, news, clock).await,
                Err(failure) => {
                    let _ = news.send(News::Lost(Refusal {
                        failure,
                        again: false,
                        rest: None,
                    }));
                }
            }
        })
    }
}

fn unusable() -> Failure {
    let category = FailureCategory::Configuration;
    failure::failure(PROVIDER, "readiness", "provider_not_ready", category)
}

fn spoken(source: &SourceLanguage) -> Option<String> {
    let language = match source {
        SourceLanguage::Fixed(language) => language,
        SourceLanguage::Detected { expected } => expected.first()?,
    };
    language::custom(language)
}

fn heard_text(answer: &Value) -> Option<&str> {
    [
        &answer["text"],
        &answer["transcript"],
        &answer["transcription"]["text"],
    ]
    .into_iter()
    .find_map(Value::as_str)
}
