use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use puripuly_base::speech::{Outcome, Position, SegmentId, Transcript};
use puripuly_base::{Failure, FailureCategory, Time};
use puripuly_network::{Frame, SocketError};
use puripuly_recognition::{Manners, News, Order, Refusal, Speech};
use serde_json::{Value, json};

use super::sound::Upsampling;
use super::{PROVIDER, heard_text};
use crate::failure;
use crate::pcm::pcm16;
use crate::session::{Effect, Event, Machine, Mark, Outbox};
use crate::wire::WireEvent;

const NORMAL: u16 = 1000;
const UPDATING_MS: u64 = 5_000;
const ANSWERING_MS: u64 = 20_000;
const MOST_EARLY: usize = 8;
const MOST_EARLY_BYTES: usize = 1024 * 1024;
const REMEMBERED: usize = 4_096;
const OFFICIAL: &str = "conversation.item.input_audio_transcription.";
const COMPLETED: [&str; 2] = [
    "conversation.item.input_audio_transcription.completed",
    "input_audio_transcription.completed",
];
const FAILED: [&str; 2] = [
    "conversation.item.input_audio_transcription.failed",
    "input_audio_transcription.failed",
];
const PARTIAL: [&str; 4] = [
    "conversation.item.input_audio_transcription.delta",
    "input_audio_transcription.delta",
    "response.audio_transcript.delta",
    "transcript.delta",
];
const FATAL: [&str; 9] = [
    "unauthorized",
    "api key",
    "invalid api",
    "authentication",
    "model not found",
    "model_not_found",
    "unknown model",
    "insufficient",
    "forbidden",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Opening,
    Updating { until: Time },
    Ready,
    Leaving,
}

struct Turn {
    segment: SegmentId,
    upsampling: Upsampling,
    until: Option<Time>,
    item: Option<String>,
    early: Vec<(String, Answer)>,
    text: String,
    events: HashSet<String>,
}

struct Answer {
    event: Option<String>,
    verdict: Verdict,
}

enum Verdict {
    Heard(String),
    Unreadable,
    Failed(Failure),
}

pub(super) struct Realtime {
    official: bool,
    greeting: String,
    state: State,
    finishing: bool,
    outbox: Outbox,
    turn: Option<Turn>,
    answered: usize,
    items: VecDeque<String>,
    events: VecDeque<String>,
}

struct Lost {
    failure: Failure,
    again: bool,
}

pub(super) fn manners() -> Manners {
    Manners {
        final_within: Duration::from_millis(ANSWERING_MS + 5_000),
        ..Manners::default()
    }
}

fn unclear(cause: &str) -> Lost {
    let category = if cause == "ambiguous_unkeyed_terminal" {
        FailureCategory::Unknown
    } else {
        FailureCategory::Provider
    };
    Lost {
        failure: failure::failure(PROVIDER, "receive", cause, category),
        again: false,
    }
}

impl Realtime {
    pub(super) fn new(official: bool, greeting: String) -> Self {
        Self {
            official,
            greeting,
            state: State::Opening,
            finishing: false,
            outbox: Outbox::default(),
            turn: None,
            answered: 0,
            items: VecDeque::new(),
            events: VecDeque::new(),
        }
    }

    fn order(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Begin { segment, .. } => {
                self.turn = Some(Turn {
                    segment,
                    upsampling: Upsampling::default(),
                    until: None,
                    item: None,
                    early: Vec::new(),
                    text: String::new(),
                    events: HashSet::new(),
                });
            }
            Order::Sound {
                segment: segment @ Some(_),
                block,
            } => {
                let up_to = Position(block.at.0 + block.samples.len() as u64);
                let mut pcm = pcm16(&block.samples);
                if self.official
                    && let Some(turn) = &mut self.turn
                {
                    pcm = turn.upsampling.upsample(&pcm);
                }
                let sound = BASE64_STANDARD.encode(pcm);
                let message =
                    format!(r#"{{"type": "input_audio_buffer.append", "audio": "{sound}"}}"#);
                self.outbox
                    .say(Frame::Text(message), Some(Mark { segment, up_to }), effects);
            }
            Order::End { .. } => {
                if let Some(turn) = &mut self.turn {
                    turn.until = Some(now.after(ANSWERING_MS));
                    let message = json!({"type": "input_audio_buffer.commit"}).to_string();
                    self.outbox.say(Frame::Text(message), None, effects);
                }
            }
            Order::Finish => {
                self.finishing = true;
                self.finish(effects);
            }
            Order::Close => self.leave(effects),
            Order::Sound { segment: None, .. }
            | Order::Wanted { .. }
            | Order::Join { .. }
            | Order::Interrupted(_) => {}
        }
    }

    fn finish(&mut self, effects: &mut Vec<Effect>) {
        if self.finishing && self.turn.is_none() {
            self.leave(effects);
        }
    }

    fn leave(&mut self, effects: &mut Vec<Effect>) {
        self.state = State::Leaving;
        self.turn = None;
        effects.push(Effect::Hang(NORMAL));
    }

    fn fail(&mut self, lost: Lost, effects: &mut Vec<Effect>) {
        effects.push(Effect::News(News::Lost(Refusal {
            failure: lost.failure,
            again: lost.again,
            rest: None,
        })));
        self.leave(effects);
    }

    fn close_turn(&mut self, outcome: Outcome, effects: &mut Vec<Effect>) {
        if let Some(turn) = self.turn.take() {
            effects.push(Effect::News(News::Closed {
                speech: Speech::Segment(turn.segment),
                outcome,
                joined: Vec::new(),
            }));
        }
    }

    fn ready(&mut self, effects: &mut Vec<Effect>) {
        self.state = State::Ready;
        effects.push(Effect::News(News::Ready(manners())));
    }

    fn wire(&mut self, now: Time, event: WireEvent, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        match (self.state, event) {
            (State::Opening, WireEvent::Opened) => {
                self.outbox
                    .say(Frame::Text(self.greeting.clone()), None, effects);
                if self.official {
                    self.state = State::Updating {
                        until: now.after(UPDATING_MS),
                    };
                } else {
                    self.ready(effects);
                }
            }
            (State::Opening, WireEvent::Refused(error)) => return Err(unopened(&error)),
            (State::Updating { .. }, WireEvent::Lost { error, .. }) => {
                return Err(unopened(&error));
            }
            (State::Updating { .. }, WireEvent::Heard(frame)) => {
                return self.updated(&frame, effects);
            }
            (State::Ready, WireEvent::Heard(frame)) => {
                if let Some(event) = object(&frame) {
                    return self.heard(&event, effects);
                }
            }
            (State::Ready, WireEvent::Lost { writing, error }) => {
                return Err(self.lost(writing, &error));
            }
            (_, WireEvent::Said) => self.outbox.said(effects),
            (_, WireEvent::Gone) => effects.push(Effect::End),
            _ => {}
        }
        Ok(())
    }

    fn lost(&self, writing: bool, error: &SocketError) -> Lost {
        let polite = matches!(
            error,
            SocketError::Closed(closed) if matches!(closed.code, Some(1000 | 1001))
        );
        let asked = self.turn.as_ref().is_some_and(|turn| turn.until.is_some());
        let cause = match () {
            () if polite => "connection_eof",
            () if writing && asked => "commit_write_failed",
            () if writing => "audio_write_failed",
            () => "unclassified",
        };
        Lost {
            failure: failure::socket(PROVIDER, "receive", cause, error),
            again: polite || failure::passing(error),
        }
    }

    fn updated(&mut self, frame: &Frame, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        let refused = |cause, category| Lost {
            failure: failure::failure(PROVIDER, "readiness", cause, category),
            again: false,
        };
        let Some(event) = object(frame) else {
            return Err(refused("provider_not_ready", FailureCategory::Provider));
        };
        if event["type"] == "session.updated" {
            self.ready(effects);
        } else if event["type"] == "error" || stated(&event["error"]) {
            let mut lost = refused("unclassified", category(&event["error"]));
            lost.failure = described(lost.failure, &event["error"]);
            return Err(lost);
        }
        Ok(())
    }

    fn heard(&mut self, event: &Value, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        let kind = event["type"].as_str().unwrap_or_default();
        let item = self.item(event);
        let id = self.id(&event["event_id"]);
        let last = COMPLETED.contains(&kind) || FAILED.contains(&kind);
        if kind == "input_audio_buffer.committed" {
            return self.committed(item, effects);
        }
        if PARTIAL.contains(&kind) || !self.official && kind.ends_with(".delta") {
            self.partial(event, kind, item.as_deref(), id, effects);
            return Ok(());
        }
        if !last {
            if kind == "error"
                || stated(&event["error"]) && !matches!(kind, "session.created" | "session.updated")
            {
                return self.reported(&event["error"], effects);
            }
            return Ok(());
        }
        let known = |known: &VecDeque<String>, id: &Option<String>| {
            id.as_ref().is_some_and(|id| known.contains(id))
        };
        if known(&self.items, &item) || known(&self.events, &id) {
            return Ok(());
        }
        let accepted = self.accepts(event, kind);
        let official = self.official;
        let Some(turn) = self.turn.as_mut().filter(|turn| turn.until.is_some()) else {
            return if !official && self.turn.is_none() && item.is_none() {
                Err(unclear("ambiguous_unkeyed_terminal"))
            } else {
                Ok(())
            };
        };
        if !accepted || official && item.is_none() {
            return Ok(());
        }
        let answer = Answer {
            event: id,
            verdict: verdict(official, event, kind),
        };
        let Some(item) = item else {
            if self.answered > 0 {
                return Err(unclear("ambiguous_unkeyed_terminal"));
            }
            return self.publish(None, answer, effects);
        };
        match &turn.item {
            Some(committed) if *committed == item => self.publish(Some(item), answer, effects),
            Some(_) => Ok(()),
            None => {
                if !turn.early.iter().any(|(early, _)| *early == item) {
                    turn.early.push((item, answer));
                }
                let bytes: usize = turn.early.iter().map(|(_, answer)| answer.bytes()).sum();
                if turn.early.len() > MOST_EARLY || bytes > MOST_EARLY_BYTES {
                    return Err(unclear("provider_protocol_error"));
                }
                Ok(())
            }
        }
    }

    fn committed(&mut self, item: Option<String>, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        let turn = self.turn.as_mut().filter(|turn| turn.until.is_some());
        let (Some(turn), Some(item)) = (turn, item.filter(|item| !self.items.contains(item)))
        else {
            return Ok(());
        };
        if turn.item.as_ref().is_some_and(|known| *known != item) {
            return Err(unclear("provider_protocol_error"));
        }
        let mut early = std::mem::take(&mut turn.early);
        turn.item = Some(item.clone());
        match early.iter().position(|(early, _)| *early == item) {
            Some(place) => {
                let (item, answer) = early.swap_remove(place);
                self.publish(Some(item), answer, effects)
            }
            None => Ok(()),
        }
    }

    fn partial(
        &mut self,
        event: &Value,
        kind: &str,
        item: Option<&str>,
        id: Option<String>,
        effects: &mut Vec<Effect>,
    ) {
        let accepted = self.accepts(event, kind);
        let Some(turn) = &mut self.turn else {
            return;
        };
        if item.is_none() || item != turn.item.as_deref() || !accepted {
            return;
        }
        let delta = if self.official {
            event["delta"].as_str().unwrap_or_default()
        } else {
            [&event["delta"], &event["text"]]
                .into_iter()
                .filter_map(Value::as_str)
                .find(|text| !text.is_empty())
                .unwrap_or_default()
                .trim()
        };
        if delta.is_empty() || id.is_some_and(|id| !turn.events.insert(id)) {
            return;
        }
        turn.text.push_str(delta);
        effects.push(Effect::News(News::Guess {
            speech: Speech::Segment(turn.segment),
            transcript: text(&turn.text),
            settled: 0,
            early: false,
        }));
    }

    fn reported(&mut self, error: &Value, effects: &mut Vec<Effect>) -> Result<(), Lost> {
        let words = ["message", "code"]
            .into_iter()
            .filter_map(|name| error[name].as_str())
            .find(|words| !words.is_empty())
            .unwrap_or_default()
            .to_lowercase();
        let failure = |category| {
            let failure = failure::failure(PROVIDER, "receive", "provider_task_failed", category);
            described(failure, error)
        };
        if FATAL.iter().any(|fatal| words.contains(fatal)) {
            let refused = ["auth", "api key"].iter().any(|word| words.contains(word));
            return Err(Lost {
                failure: failure(match () {
                    () if refused => FailureCategory::Authentication,
                    () if words.contains("model") => FailureCategory::Unknown,
                    () => FailureCategory::Provider,
                }),
                again: false,
            });
        }
        if self.turn.is_some() {
            self.close_turn(Outcome::Failed(failure(FailureCategory::Unknown)), effects);
            self.leave(effects);
        }
        Ok(())
    }

    fn publish(
        &mut self,
        item: Option<String>,
        answer: Answer,
        effects: &mut Vec<Effect>,
    ) -> Result<(), Lost> {
        let (outcome, failed) = match answer.verdict {
            Verdict::Heard(heard) if heard.is_empty() => (Outcome::Empty, false),
            Verdict::Heard(heard) => (Outcome::Final(text(&heard)), false),
            Verdict::Failed(failure) => (Outcome::Failed(failure), true),
            Verdict::Unreadable => return Err(unclear("provider_protocol_error")),
        };
        self.close_turn(outcome, effects);
        self.answered += 1;
        let keyed = item.is_some();
        for (known, id) in [(&mut self.items, item), (&mut self.events, answer.event)] {
            known.extend(id);
            if known.len() > REMEMBERED {
                known.pop_front();
            }
        }
        if failed || !keyed {
            self.leave(effects);
        } else {
            self.finish(effects);
        }
        Ok(())
    }

    fn accepts(&self, event: &Value, kind: &str) -> bool {
        !self.official
            || kind.starts_with(OFFICIAL)
                && event.get("content_index").is_none_or(|index| *index == 0)
    }

    fn id(&self, value: &Value) -> Option<String> {
        let text = match value {
            Value::String(text) => text.trim().to_owned(),
            Value::Number(number) if !self.official => number.to_string(),
            _ => return None,
        };
        (!text.is_empty()).then_some(text)
    }

    fn item(&self, event: &Value) -> Option<String> {
        if self.official && stated(&event["item_id"]) {
            return self.id(&event["item_id"]);
        }
        self.id(&event["item_id"])
            .or_else(|| self.id(&event["item"]["id"]))
    }

    fn tick(&mut self, now: Time, effects: &mut Vec<Effect>) {
        if matches!(self.state, State::Updating { until } if now >= until) {
            let category = FailureCategory::Connectivity;
            let lost = Lost {
                failure: failure::failure(PROVIDER, "readiness", "provider_not_ready", category),
                again: true,
            };
            return self.fail(lost, effects);
        }
        let until = self.turn.as_ref().and_then(|turn| turn.until);
        if until.is_some_and(|until| now >= until) {
            let category = FailureCategory::Timeout;
            let failure = failure::failure(PROVIDER, "receive", "final_timeout", category);
            self.close_turn(Outcome::Failed(failure), effects);
            self.leave(effects);
        }
    }
}

impl Machine for Realtime {
    fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Wire(event) => {
                if let Err(lost) = self.wire(now, event, &mut effects) {
                    self.fail(lost, &mut effects);
                }
            }
            _ if self.state == State::Leaving => {}
            Event::Order(order) => self.order(now, order, &mut effects),
            Event::Tick => self.tick(now, &mut effects),
        }
        effects
    }

    fn wake(&self) -> Option<Time> {
        match self.state {
            State::Updating { until } => Some(until),
            State::Ready => self.turn.as_ref()?.until,
            State::Opening | State::Leaving => None,
        }
    }
}

impl Answer {
    fn bytes(&self) -> usize {
        match &self.verdict {
            Verdict::Heard(text) => text.len(),
            Verdict::Unreadable | Verdict::Failed(_) => 0,
        }
    }
}

fn verdict(official: bool, event: &Value, kind: &str) -> Verdict {
    if FAILED.contains(&kind) {
        let category = FailureCategory::Unknown;
        let failure =
            failure::failure(PROVIDER, "receive", "native_transcription_failed", category);
        return Verdict::Failed(described(failure, &event["error"]));
    }
    let heard = if official {
        event["transcript"].as_str()
    } else {
        Some(heard_text(event).unwrap_or_default())
    };
    heard.map_or(Verdict::Unreadable, |heard| {
        Verdict::Heard(heard.trim().to_owned())
    })
}

fn text(text: &str) -> Transcript {
    Transcript {
        text: text.trim().into(),
        ..Transcript::default()
    }
}

fn object(frame: &Frame) -> Option<Value> {
    match frame {
        Frame::Text(text) => serde_json::from_str(text),
        Frame::Binary(bytes) => serde_json::from_slice(bytes),
    }
    .ok()
    .filter(Value::is_object)
}

fn stated(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::String(text) => !text.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Bool(true) | Value::Number(_) => true,
    }
}

fn category(error: &Value) -> FailureCategory {
    let words = ["code", "message"]
        .map(|name| error[name].as_str().unwrap_or_default())
        .join(" ")
        .to_lowercase();
    let auth = ["auth", "api key", "api_key", "forbidden"];
    match () {
        () if auth.iter().any(|word| words.contains(word)) => FailureCategory::Authentication,
        () if words.contains("model") => FailureCategory::Unknown,
        () => FailureCategory::Provider,
    }
}

fn described(mut failure: Failure, error: &Value) -> Failure {
    for name in ["code", "type", "param"] {
        if let Some(label) = error[name].as_str().filter(|label| plain(label)) {
            failure = failure.with(&format!("openai_error_{name}"), label);
        }
    }
    failure
}

fn plain(label: &str) -> bool {
    (1..=64).contains(&label.len())
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
}

fn unopened(error: &SocketError) -> Lost {
    let mut failure = failure::socket(PROVIDER, "readiness", "provider_not_ready", error);
    if let SocketError::Transport(_) = error {
        failure.category = FailureCategory::Connectivity;
    }
    Lost {
        failure,
        again: failure::passing(error),
    }
}
