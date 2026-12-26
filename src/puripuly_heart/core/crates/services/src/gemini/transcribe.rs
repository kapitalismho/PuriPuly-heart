use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{Boundary, Interruption, Outcome, Position, Recognizer, Transcript};
use puripuly_base::{Channel, Clock, Failure, FailureCategory, Time};
use puripuly_network::{Frame, HttpClients, Secret, SocketError};
use puripuly_recognition::{Manners, News, Order, Refusal, Service, Session, Speech, Terms};
use serde_json::{Value, json};
use url::Url;

use super::command::{self, Command};
use super::live::{self, Content, GoAway, Transcription, Trouble};
use crate::language;
use crate::session::{self, Effect, Event, Machine, Mark, Outbox};
use crate::wire::WireEvent;

#[cfg(test)]
mod every_order;

pub(super) const PROVIDER: &str = "gemini_transcribe";
const MOST_LANGUAGES: usize = 32;
const MOST_TERMS: usize = 1_000;
pub(super) const LONGEST_MS: u64 = 9 * 60_000;
const LAST_WORDS_MS: u64 = 2_000;
const LATEST_WORDS_MS: u64 = 10_000;
const TURN_ENDS_SAMPLES: u64 = 6_400;
const PREVIEW_PAUSE_MS: u64 = 500;
const PREVIEW_GRACE_MS: u64 = 600;

pub(super) const OPENING: Trouble = Trouble {
    provider: PROVIDER,
    operation: "readiness",
    cause: "provider_not_ready",
};
pub(super) const HEARING: Trouble = Trouble {
    provider: PROVIDER,
    operation: "receive",
    cause: "gemini_receive_failed",
};
pub(super) const WRITING: Trouble = Trouble {
    provider: PROVIDER,
    operation: "write",
    cause: "gemini_write_failed",
};
const STALLED: Trouble = Trouble {
    provider: PROVIDER,
    operation: "receive",
    cause: "gemini_preview_stalled",
};

pub struct GeminiTranscribe {
    http: HttpClients,
    key: Secret,
    model: String,
    vocabulary: Vec<String>,
    address: String,
}

impl GeminiTranscribe {
    pub fn new(http: &HttpClients, key: Secret, model: &str, vocabulary: Vec<String>) -> Self {
        Self {
            http: http.clone(),
            key,
            model: model.to_owned(),
            vocabulary,
            address: live::ADDRESS.to_owned(),
        }
    }

    pub fn at(mut self, address: &str) -> Self {
        self.address = address.to_owned();
        self
    }

    fn setup(&self, recognizer: &Recognizer, words: &[String]) -> Value {
        let languages = language::hints(&recognizer.source, MOST_LANGUAGES, language::gemini);
        let words = &words[..words.len().min(MOST_TERMS)];
        setup(&self.model, &languages, words)
    }

    fn start<M: Machine>(&self, clock: Clock, machine: M) -> Session {
        let line = live::line(&self.http, &self.key, OPENING);
        let address = Url::parse(&self.address).expect("the address is constant");
        session::start(line.map(|line| (machine, line, address)), clock)
    }
}

impl Service for GeminiTranscribe {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms {
            overlapping: true,
            ..Terms::default()
        }
    }

    fn open(&self, channel: Channel, recognizer: Arc<Recognizer>, clock: Clock) -> Session {
        let setup = self.setup(&recognizer, &self.vocabulary);
        let stream = Stream::new(clock.now(), channel, setup);
        self.start(clock, stream)
    }

    fn open_command(
        &self,
        _channel: Channel,
        recognizer: Arc<Recognizer>,
        clock: Clock,
        words: Arc<[String]>,
    ) -> Session {
        let setup = command::by_hand(self.setup(&recognizer, &words));
        self.start(clock, Command::new(clock.now(), setup))
    }
}

pub(super) fn setup(model: &str, languages: &[String], vocabulary: &[String]) -> Value {
    let mut transcription = json!({ "mode": "VERBATIM" });
    if !languages.is_empty() {
        transcription["language_codes"] = json!(languages);
    }
    if !vocabulary.is_empty() {
        transcription["custom_vocabulary"] = json!(vocabulary);
    }
    json!({
        "setup": {
            "model": format!("models/{model}"),
            "generationConfig": { "responseModalities": ["TEXT"] },
            "inputAudioTranscription": transcription,
            "realtimeInputConfig": {
                "automatic_activity_detection": {
                    "prefix_padding_ms": 500,
                    "silence_duration_ms": 400,
                },
            },
        }
    })
}

pub(super) fn refusal(failure: Failure) -> Refusal {
    let again = !matches!(
        failure.category,
        FailureCategory::Authentication
            | FailureCategory::Authorization
            | FailureCategory::Quota
            | FailureCategory::Configuration
    );
    Refusal {
        failure,
        again,
        rest: None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Opening { until: Time },
    Open { until: Time },
    LastWords { until: Time },
    Leaving,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preview {
    Growing,
    EndsAt(Time),
    Frozen(Time),
}

#[derive(Clone, Copy, Debug)]
struct Unit {
    number: u64,
    preview: Preview,
}

#[derive(Clone, Default)]
struct Spoken {
    talking: Option<Position>,
    sent: Position,
    said: Time,
    unanswered: usize,
}

#[derive(Clone)]
pub(super) struct Stream {
    peer: bool,
    setup: Option<Value>,
    stage: Stage,
    outbox: Outbox,
    writing: usize,
    skipped: Option<Position>,
    unended: bool,
    spoken: Spoken,
    muted: bool,
    told_to_go: bool,
    unit: Option<Unit>,
    units: u64,
}

impl Spoken {
    fn sound(&mut self, now: Time, up_to: Position, voiced: bool) {
        if voiced {
            self.end_if_quiet(up_to);
            self.talking = Some(up_to);
            self.said = now;
        }
        self.sent = up_to;
    }

    fn end_if_quiet(&mut self, up_to: Position) {
        if self
            .talking
            .is_some_and(|talking| up_to.0 - talking.0 >= TURN_ENDS_SAMPLES)
        {
            self.end();
        }
    }

    fn end(&mut self) {
        self.unanswered += usize::from(self.talking.take().is_some());
    }

    fn answered(&mut self) {
        self.end_if_quiet(self.sent);
        self.unanswered = self.unanswered.saturating_sub(1);
    }

    fn awaits(&self, now: Time) -> bool {
        (self.talking.is_some() || self.unanswered > 0) && now < self.said.after(LATEST_WORDS_MS)
    }
}

impl Stream {
    pub(super) fn new(now: Time, channel: Channel, setup: Value) -> Self {
        Self {
            peer: channel == Channel::Peer,
            setup: Some(setup),
            stage: Stage::Opening {
                until: now.after(live::OPENS_WITHIN.as_millis() as u64),
            },
            outbox: Outbox::default(),
            writing: 0,
            skipped: None,
            unended: false,
            spoken: Spoken::default(),
            muted: false,
            told_to_go: false,
            unit: None,
            units: 0,
        }
    }

    fn order(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Sound { block, .. } if self.hears() => {
                let up_to = Position(block.at.0 + block.samples.len() as u64);
                self.muted &= block.samples.iter().all(|sample| *sample == 0.0);
                let mark = Mark {
                    segment: None,
                    up_to,
                };
                if self.muted {
                    self.skipped = Some(up_to);
                    self.report_skipped(effects);
                } else {
                    self.skipped = None;
                    let sound = live::sound([&*block.samples]);
                    self.say(sound, Some(mark), effects);
                    self.unended = true;
                    self.spoken.sound(now, up_to, block.voiced);
                }
            }
            Order::End {
                boundary,
                silence_ms,
                ..
            } if self.hears() => {
                let paused = matches!(boundary, Boundary::Silence | Boundary::Pause)
                    && silence_ms >= PREVIEW_PAUSE_MS;
                if self.end_stream(effects) && paused {
                    self.preview_ends(now, effects);
                }
            }
            Order::Interrupted(interruption) if self.hears() => {
                self.muted = interruption == Interruption::Muted;
                self.end_stream(effects);
            }
            Order::Finish if self.hears() => self.finish(now, effects),
            Order::Close => self.leave(effects),
            _ => {}
        }
    }

    fn say(&mut self, frame: Frame, mark: Option<Mark>, effects: &mut Vec<Effect>) {
        self.writing += 1;
        self.outbox.say(frame, mark, effects);
    }

    fn report_skipped(&mut self, effects: &mut Vec<Effect>) {
        if self.writing == 0
            && let Some(up_to) = self.skipped.take()
        {
            effects.push(Effect::News(News::Sent {
                segment: None,
                up_to,
            }));
        }
    }

    fn hears(&self) -> bool {
        matches!(self.stage, Stage::Opening { .. } | Stage::Open { .. })
    }

    fn end_stream(&mut self, effects: &mut Vec<Effect>) -> bool {
        let ended = std::mem::take(&mut self.unended);
        if ended {
            self.spoken.end();
            self.say(live::end_of_stream(), None, effects);
        }
        ended
    }

    fn preview_ends(&mut self, now: Time, effects: &mut Vec<Effect>) {
        let Some(unit) = self.unit.as_mut().filter(|_| self.peer) else {
            return;
        };
        match unit.preview {
            Preview::Growing => unit.preview = Preview::EndsAt(now.after(PREVIEW_GRACE_MS)),
            Preview::Frozen(since) if since <= now => {
                let failure = STALLED.failure(FailureCategory::Timeout);
                effects.push(Effect::News(News::Closed {
                    speech: Speech::Unit(unit.number),
                    outcome: Outcome::Failed(failure),
                    joined: Vec::new(),
                }));
                self.unit = None;
                self.leave(effects);
            }
            Preview::EndsAt(_) | Preview::Frozen(_) => {}
        }
    }

    fn awaits_words(&self, now: Time) -> bool {
        self.unit.is_some() || self.spoken.awaits(now)
    }

    fn finish(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if self.awaits_words(now) {
            self.end_stream(effects);
            self.stage = Stage::LastWords {
                until: now.after(LAST_WORDS_MS),
            };
        } else {
            self.leave(effects);
        }
    }

    fn leave(&mut self, effects: &mut Vec<Effect>) {
        if self.stage != Stage::Leaving {
            self.stage = Stage::Leaving;
            effects.push(Effect::Hang(live::NORMAL));
        }
    }

    fn lose(&mut self, failure: Failure, effects: &mut Vec<Effect>) {
        if self.hears() && !self.told_to_go {
            effects.push(Effect::News(News::Lost(refusal(failure))));
        }
        self.leave(effects);
    }

    fn wire(&mut self, now: Time, event: WireEvent, effects: &mut Vec<Effect>) {
        let opening = matches!(self.stage, Stage::Opening { .. });
        match event {
            WireEvent::Opened => {
                if let Some(setup) = self.setup.take() {
                    let setup = Frame::Text(setup.to_string());
                    self.say(setup, None, effects);
                }
            }
            WireEvent::Said if self.stage == Stage::Leaving => {}
            WireEvent::Said => {
                self.outbox.said(effects);
                self.writing -= 1;
                self.report_skipped(effects);
            }
            WireEvent::Heard(frame) => self.heard(now, &frame, effects),
            WireEvent::Refused(error) => self.lose(OPENING.socket(&error), effects),
            WireEvent::Lost { error, .. } if opening => {
                self.lose(OPENING.socket(&error), effects);
            }
            WireEvent::Lost { writing, error } => {
                let trouble = if writing { WRITING } else { HEARING };
                self.lose(trouble.socket(&error), effects);
            }
            WireEvent::Gone => effects.push(Effect::End),
        }
    }

    fn heard(&mut self, now: Time, frame: &Frame, effects: &mut Vec<Effect>) {
        if self.stage == Stage::Leaving {
            return;
        }
        let opening = matches!(self.stage, Stage::Opening { .. });
        let trouble = if opening { OPENING } else { HEARING };
        let Ok(message) = live::read(frame) else {
            return self.lose(trouble.failure(FailureCategory::Provider), effects);
        };
        if let Some(complaint) = &message.error {
            return self.lose(trouble.complaint(complaint), effects);
        }
        if opening {
            self.stage = Stage::Open {
                until: now.after(LONGEST_MS),
            };
            effects.push(Effect::News(News::Ready(Manners {
                continuous: true,
                longest_session: Some(Duration::from_millis(LONGEST_MS)),
                final_within: Duration::from_millis(LATEST_WORDS_MS),
                ..Manners::default()
            })));
        }
        if let Some(content) = message.server_content {
            self.content(now, content, effects);
        }
        if let Some(go_away) = message.go_away {
            self.go_away(now, &go_away, effects);
        }
    }

    fn content(&mut self, now: Time, content: Content, effects: &mut Vec<Effect>) {
        if let Some(said) = content.input_transcription {
            let last = !self.peer || said.finished != Some(false);
            self.transcribed(now, said, last, effects);
        }
        if let Some(guess) = content.interim_input_transcription
            && self.peer
        {
            self.transcribed(now, guess, false, effects);
        }
    }

    fn transcribed(
        &mut self,
        now: Time,
        said: Transcription,
        last: bool,
        effects: &mut Vec<Effect>,
    ) {
        let unit = *self.unit.get_or_insert_with(|| {
            self.units += 1;
            Unit {
                number: self.units - 1,
                preview: Preview::Growing,
            }
        });
        let text = said.text.unwrap_or_default();
        let text = if self.peer {
            after_leading_punctuation(&text)
        } else {
            &text
        };
        let transcript = Transcript {
            text: text.into(),
            detected: said
                .language_code
                .filter(|language| !language.is_empty())
                .map(Into::into),
            ..Transcript::default()
        };
        let speech = Speech::Unit(unit.number);
        if last {
            self.unit = None;
            self.spoken.answered();
            let outcome = if text.chars().all(char::is_whitespace) {
                Outcome::Empty
            } else {
                Outcome::Final(transcript)
            };
            effects.push(Effect::News(News::Closed {
                speech,
                outcome,
                joined: Vec::new(),
            }));
            if matches!(self.stage, Stage::LastWords { .. }) && !self.awaits_words(now) {
                self.leave(effects);
            }
        } else if match unit.preview {
            Preview::Growing => true,
            Preview::EndsAt(end) => now < end,
            Preview::Frozen(_) => false,
        } {
            effects.push(Effect::News(News::Guess {
                speech,
                transcript,
                settled: 0,
                early: false,
            }));
        }
    }

    fn go_away(&mut self, now: Time, go_away: &GoAway, effects: &mut Vec<Effect>) {
        let Stage::Open { until } = self.stage else {
            return;
        };
        if std::mem::replace(&mut self.told_to_go, true) {
            return;
        }
        let left = go_away.time_left_ms();
        effects.push(Effect::Note(format!(
            "[Recognition] go_away channel={} provider={PROVIDER} time_left_ms={left}",
            if self.peer { "peer" } else { "self" },
        )));
        let until = until.min(now.after(left.saturating_sub(LAST_WORDS_MS)));
        if until <= now {
            self.finish(now, effects);
        } else {
            self.stage = Stage::Open { until };
            effects.push(Effect::News(News::Retiring));
        }
    }

    fn tick(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if let Some(unit) = &mut self.unit
            && let Preview::EndsAt(end) = unit.preview
            && end <= now
            && self.stage != Stage::Leaving
        {
            unit.preview = Preview::Frozen(end);
            effects.push(Effect::News(News::Frozen { unit: unit.number }));
        }
        match self.stage {
            Stage::Opening { until } if until <= now => {
                let error = SocketError::Transport(puripuly_network::TransportError::Timeout);
                self.lose(OPENING.socket(&error), effects);
            }
            Stage::Open { until } if until <= now => self.finish(now, effects),
            Stage::LastWords { until } if until <= now => self.leave(effects),
            _ => {}
        }
    }
}

impl Machine for Stream {
    fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        self.tick(now, &mut effects);
        match event {
            Event::Order(order) => self.order(now, order, &mut effects),
            Event::Wire(event) => self.wire(now, event, &mut effects),
            Event::Tick => {}
        }
        effects
    }

    fn wake(&self) -> Option<Time> {
        let stage = match self.stage {
            Stage::Opening { until } | Stage::Open { until } | Stage::LastWords { until } => until,
            Stage::Leaving => return None,
        };
        let preview = self.unit.and_then(|unit| match unit.preview {
            Preview::EndsAt(end) => Some(end),
            _ => None,
        });
        Some(preview.map_or(stage, |end| end.min(stage)))
    }
}

pub(super) fn after_leading_punctuation(text: &str) -> &str {
    let mut rest = text.trim_start();
    let mut found = false;
    loop {
        let run = rest.trim_start_matches([',', '.', '?', '!', ';', ':']);
        let wide =
            rest.trim_start_matches([',', '?', '!', '、', '。', '，', '？', '！', '；', '：']);
        let after =
            if run.len() < rest.len() && !run.starts_with(|next: char| !next.is_whitespace()) {
                run
            } else if wide.len() < rest.len() {
                wide
            } else if let Some(after) = rest.strip_prefix('．')
                && !after.starts_with(char::is_numeric)
            {
                after
            } else {
                return if found { rest } else { text };
            };
        found = true;
        rest = after.trim_start();
    }
}
