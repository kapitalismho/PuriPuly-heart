use std::collections::VecDeque;

use puripuly_base::{Clock, Failure, FailureCategory, Time};
use puripuly_network::{Frame, HttpClients, Secret};
use puripuly_settings::language_info;
use serde_json::{Value, json};
use tokio::time::sleep_until;
use url::Url;

use super::live::{self, Content, GoAway, Trouble};
use crate::wire::{Wire, WireEvent};

pub(super) const MODEL: &str = "gemini-4-live-translate";
const PROVIDER: &str = "gemini_live_translate";
const COMPONENT: &str = "provider.gemini_live_translate";
const LONGEST_FAREWELL_MS: u64 = 60_000;

const OPENING: Trouble = Trouble {
    provider: PROVIDER,
    operation: "readiness",
    cause: "provider_not_ready",
};
const RUNNING: Trouble = Trouble {
    provider: PROVIDER,
    operation: "voice_translate",
    cause: "provider_connection_ended",
};

#[derive(Clone, Debug, PartialEq)]
pub enum LiveNews {
    Ready,
    Sent,
    Source {
        text: String,
        language: Option<String>,
    },
    Translation(String),
    Released(Option<Failure>),
}

pub struct LiveTranslation {
    wire: Option<Wire>,
    clock: Clock,
    target: String,
    opened: Time,
    setup: Option<Value>,
    ready: bool,
    closing: bool,
    leaves_at: Option<Time>,
    language: Option<String>,
    failure: Option<Failure>,
    news: VecDeque<LiveNews>,
}

impl LiveTranslation {
    pub fn open(
        http: &HttpClients,
        key: &Secret,
        address: Option<&str>,
        (source, target): (&str, &str),
        echo: bool,
        clock: Clock,
    ) -> Self {
        let line = live::line(http, key, OPENING).and_then(|line| {
            let address = Url::parse(address.unwrap_or(live::ADDRESS))
                .map_err(|_| OPENING.failure(FailureCategory::Configuration))?;
            Ok(Wire::open(
                &line.client,
                address,
                line.headers,
                line.within,
                line.farewell,
            ))
        });
        let (wire, failure) = match line {
            Ok(wire) => (Some(wire), None),
            Err(failure) => (None, Some(failure)),
        };
        Self {
            wire,
            clock,
            target: target.to_owned(),
            opened: clock.now(),
            setup: Some(setup(source, target, echo)),
            ready: false,
            closing: false,
            leaves_at: None,
            language: None,
            failure,
            news: VecDeque::new(),
        }
    }

    pub fn say<'a>(&self, sound: impl IntoIterator<Item = &'a [f32]>) {
        self.write(live::sound(sound));
    }

    pub fn say_nothing(&self, samples: usize) {
        self.write(live::silence(samples));
    }

    pub fn close(&mut self) {
        self.closing = true;
        if let Some(wire) = &self.wire {
            wire.close(live::NORMAL);
        }
    }

    pub async fn next(&mut self) -> LiveNews {
        loop {
            if let Some(news) = self.news.pop_front() {
                return news;
            }
            let leaves_at = self.leaves_at.map(|at| self.clock.instant(at).into());
            let Some(wire) = &mut self.wire else {
                let failure = self.failure.take().filter(|_| !self.closing);
                return LiveNews::Released(failure.map(of_direct_voice));
            };
            let event = tokio::select! {
                event = wire.next() => event,
                () = async { sleep_until(leaves_at.unwrap()).await }, if leaves_at.is_some() => {
                    self.leaves_at = None;
                    self.fail(RUNNING.failure(FailureCategory::Unavailable).with("reason", "go_away"));
                    continue;
                }
            };
            self.wire(event);
        }
    }

    fn write(&self, frame: Frame) {
        if let Some(wire) = &self.wire {
            wire.say(frame);
        }
    }

    fn fail(&mut self, failure: Failure) {
        self.failure.get_or_insert(failure);
        if let Some(wire) = &self.wire {
            wire.close(live::NORMAL);
        }
    }

    fn wire(&mut self, event: WireEvent) {
        let trouble = if self.ready { RUNNING } else { OPENING };
        match event {
            WireEvent::Opened => {
                if let Some(setup) = &self.setup {
                    self.write(Frame::Text(setup.to_string()));
                }
            }
            WireEvent::Said => {
                if self.setup.take().is_none() {
                    self.news.push_back(LiveNews::Sent);
                }
            }
            WireEvent::Heard(frame) => match live::read(&frame) {
                Err(_) => self.fail(trouble.failure(FailureCategory::Provider)),
                Ok(message) if message.error.is_some() => {
                    if let Some(complaint) = &message.error {
                        self.fail(trouble.complaint(complaint));
                    }
                }
                Ok(message) => {
                    if !std::mem::replace(&mut self.ready, true) {
                        self.news.push_back(LiveNews::Ready);
                    }
                    if let Some(content) = message.server_content {
                        self.content(content);
                    }
                    if let Some(go_away) = message.go_away {
                        self.go_away(&go_away);
                    }
                }
            },
            WireEvent::Refused(error) | WireEvent::Lost { error, .. } => {
                self.fail(trouble.socket(&error));
            }
            WireEvent::Gone => self.wire = None,
        }
    }

    fn seconds(&self) -> f64 {
        self.clock.now().since(self.opened) as f64 / 1_000.0
    }

    fn content(&mut self, content: Content) {
        let (source, target) = (content.input_transcription, content.output_transcription);
        let finished = |said: &Option<live::Transcription>| {
            said.as_ref()
                .is_some_and(|said| said.finished == Some(true))
        };
        let signals: Vec<_> = [
            ("turn_complete", content.turn_complete == Some(true)),
            (
                "generation_complete",
                content.generation_complete == Some(true),
            ),
            ("interrupted", content.interrupted == Some(true)),
            ("waiting_for_input", content.waiting_for_input == Some(true)),
            ("input_finished", finished(&source)),
            ("output_finished", finished(&target)),
        ]
        .into_iter()
        .filter_map(|(name, seen)| seen.then_some(name))
        .collect();
        if let Some(language) = source
            .as_ref()
            .and_then(|source| source.language_code.as_ref())
            && self.language.as_ref() != Some(language)
        {
            log::info!(
                "Gemini Live Translate input language target={} language={language} elapsed={:.2}",
                self.target,
                self.seconds(),
            );
            self.language = Some(language.clone());
        }
        if !signals.is_empty() {
            log::info!(
                "Gemini Live Translate boundary target={} signals={} elapsed={:.2}",
                self.target,
                signals.join(","),
                self.seconds(),
            );
        }
        if let Some(source) = source {
            let text = source.text.unwrap_or_default();
            let language = source.language_code.filter(|language| !language.is_empty());
            if !text.is_empty() || language.is_some() {
                self.news.push_back(LiveNews::Source { text, language });
            }
        }
        if let Some(text) = target.and_then(|target| target.text)
            && !text.is_empty()
        {
            self.news.push_back(LiveNews::Translation(text));
        }
    }

    fn go_away(&mut self, go_away: &GoAway) {
        log::info!(
            "Gemini Live Translate go_away target={} time_left={}",
            self.target,
            go_away.time_left.as_deref().unwrap_or("None"),
        );
        let left = farewell_ms(go_away);
        self.leaves_at.get_or_insert(self.clock.now().after(left));
    }
}

pub(super) fn farewell_ms(go_away: &GoAway) -> u64 {
    go_away.time_left_ms().min(LONGEST_FAREWELL_MS)
}

fn of_direct_voice(mut failure: Failure) -> Failure {
    failure.component = COMPONENT.to_owned();
    failure
}

pub(super) fn setup(source: &str, target: &str, echo: bool) -> Value {
    let wire_target = match &*target.to_lowercase() {
        "zh-cn" => "zh-Hans",
        "zh-tw" => "zh-Hant",
        "pt" => "pt-BR",
        _ => target,
    };
    let mut setup = json!({
        "model": format!("models/{MODEL}"),
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "translationConfig": {
                "targetLanguageCode": wire_target,
                "echoTargetLanguage": echo,
            },
        },
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    });
    if let (Some(source), Some(target)) = (language_info(source), language_info(target))
        && source.code != target.code
    {
        let (source, target) = (source.name, target.name);
        let instruction = format!(
            "The speaker is speaking {source}. Translate the {source} speech into {target}."
        );
        setup["systemInstruction"] = json!({ "parts": [{ "text": instruction }], "role": "user" });
    }
    json!({ "setup": setup })
}
