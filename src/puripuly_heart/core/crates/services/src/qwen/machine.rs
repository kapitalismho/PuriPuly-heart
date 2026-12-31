use std::collections::BTreeSet;
use std::time::Duration;

use puripuly_base::speech::{Block, LanguageRun, Outcome, Position, SegmentId, Transcript};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_network::{Frame, SocketError, TransportError};
use puripuly_recognition::{Manners, News, Order, Refusal, Speech};
use serde_json::{Value, json};

use crate::failure;
use crate::language;
use crate::pcm::pcm16;
use crate::qwen::PROVIDER;
use crate::wire::WireEvent;

pub(crate) const MODEL: &str = "qwen-audio-4-asr-streaming";
pub(crate) const START_MS: u64 = 5_000;
pub(crate) const REUSE_MS: u64 = 55_000;
pub(crate) const CONNECTIONS: usize = 2;
const FINISHING: Duration = Duration::from_secs(5);
const PEER_REST: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct LineId(pub(crate) u64);

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Event {
    Order(Order),
    Wire(LineId, WireEvent),
    Tick,
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum Effect {
    Connect(LineId),
    Say(LineId, Frame),
    Close(LineId),
    News(News),
    End,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Wishes {
    pub(crate) channel: Channel,
    pub(crate) detects: bool,
    pub(crate) hints: Vec<String>,
    pub(crate) hotwords: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    Connecting,
    Open,
    Leaving,
}

#[derive(Clone, Debug)]
struct Line {
    id: LineId,
    link: Link,
    rested: Option<Time>,
}

#[derive(Clone, Debug)]
enum Stage {
    Starting {
        since: Option<Time>,
        sound: Vec<Block>,
        ended: bool,
    },
    Running,
    Finishing,
}

#[derive(Clone, Debug)]
struct Task {
    id: String,
    segment: SegmentId,
    line: Option<LineId>,
    idle_ms: Option<u64>,
    stage: Stage,
    text: String,
    languages: Vec<LanguageRun>,
    sentences: BTreeSet<i64>,
}

impl Task {
    fn deadline(&self) -> Option<Time> {
        match self.stage {
            Stage::Starting { since, .. } => since.map(|since| since.after(START_MS)),
            Stage::Running | Stage::Finishing => None,
        }
    }

    fn transcript(&self) -> Transcript {
        self.saying(self.text.as_str())
    }

    fn saying(&self, text: &str) -> Transcript {
        Transcript {
            text: text.into(),
            languages: self.languages.as_slice().into(),
            ..Transcript::default()
        }
    }

    fn spoken_in(&mut self, from: usize, language: &str) {
        let to = self.text.len();
        match self.languages.last_mut() {
            Some(run) if run.text.end == from && *run.language == *language => run.text.end = to,
            _ if from < to => self.languages.push(LanguageRun {
                text: from..to,
                language: language.into(),
            }),
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Machine {
    wishes: Wishes,
    session: String,
    numbers: u64,
    tasks: Vec<Task>,
    lines: Vec<Line>,
    life: Life,
}

#[derive(Clone, Debug)]
enum Life {
    Opening,
    Serving,
    Leaving(Option<Refusal>),
    Left,
}

struct Trouble {
    failure: Failure,
    again: bool,
}

impl Machine {
    pub(crate) fn new(wishes: Wishes, session: &str) -> Self {
        Self {
            wishes,
            session: session.chars().take(24).collect(),
            numbers: 0,
            tasks: Vec::new(),
            lines: Vec::new(),
            life: Life::Opening,
        }
    }

    pub(crate) fn channel(&self) -> Channel {
        self.wishes.channel
    }

    pub(crate) fn begin(&mut self) -> Effect {
        Effect::Connect(self.dial())
    }

    fn dial(&mut self) -> LineId {
        self.numbers += 1;
        let id = LineId(self.numbers);
        self.lines.push(Line {
            id,
            link: Link::Connecting,
            rested: None,
        });
        id
    }

    pub(crate) fn next_wake(&self) -> Option<Time> {
        let deadlines = self.tasks.iter().filter_map(Task::deadline);
        let rests = self.lines.iter().filter_map(|line| line.rested);
        deadlines
            .chain(rests.map(|rested| rested.after(REUSE_MS)))
            .min()
    }

    pub(crate) fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        self.expire(now, &mut effects);
        match event {
            Event::Order(order) => self.ordered(now, order, &mut effects),
            Event::Wire(line, event) => self.wired(now, line, &event, &mut effects),
            Event::Tick => {}
        }
        self.assign(now, &mut effects);
        self.settle(&mut effects);
        effects
    }

    fn accepts(&self) -> bool {
        matches!(self.life, Life::Opening | Life::Serving)
    }

    fn expire(&mut self, now: Time, effects: &mut Vec<Effect>) {
        for line in &mut self.lines {
            if line
                .rested
                .is_some_and(|rested| now.since(rested) >= REUSE_MS)
            {
                line.rested = None;
                line.link = Link::Leaving;
                effects.push(Effect::Close(line.id));
            }
        }
        while let Some(late) = self
            .tasks
            .iter()
            .position(|task| task.deadline().is_some_and(|deadline| deadline <= now))
        {
            let error = SocketError::Transport(TransportError::Timeout);
            self.fail(late, "provider_not_ready", &error, effects);
        }
    }

    fn ordered(&mut self, now: Time, order: Order, effects: &mut Vec<Effect>) {
        match order {
            Order::Begin { segment, .. } if self.accepts() => {
                self.numbers += 1;
                self.tasks.push(Task {
                    id: format!("{}{:08x}", self.session, self.numbers),
                    segment,
                    line: None,
                    idle_ms: None,
                    stage: Stage::Starting {
                        since: None,
                        sound: Vec::new(),
                        ended: false,
                    },
                    text: String::new(),
                    languages: Vec::new(),
                    sentences: BTreeSet::new(),
                });
            }
            Order::Sound {
                segment: Some(segment),
                block,
            } => {
                let Some(at) = self.position(segment) else {
                    return;
                };
                let task = &mut self.tasks[at];
                match (&mut task.stage, task.line) {
                    (Stage::Starting { since, sound, .. }, _) => {
                        since.get_or_insert(now);
                        sound.push(block);
                    }
                    (Stage::Running, Some(line)) => say_sound(line, segment, &block, effects),
                    (Stage::Running | Stage::Finishing, _) => {}
                }
            }
            Order::End { segment, .. } => {
                if let Some(at) = self.position(segment) {
                    self.end(at, effects);
                }
            }
            Order::Finish => {
                if self.accepts() {
                    self.life = Life::Leaving(None);
                }
                let open: Vec<_> = self.tasks.iter().map(|task| task.segment).collect();
                for segment in open {
                    if let Some(at) = self.position(segment) {
                        self.end(at, effects);
                    }
                }
            }
            Order::Close => {
                self.tasks.clear();
                if !matches!(self.life, Life::Left) {
                    self.life = Life::Leaving(None);
                }
            }
            Order::Begin { .. }
            | Order::Sound { segment: None, .. }
            | Order::Wanted { .. }
            | Order::Join { .. }
            | Order::Interrupted(_) => {}
        }
    }

    fn end(&mut self, at: usize, effects: &mut Vec<Effect>) {
        let task = &mut self.tasks[at];
        match (&mut task.stage, task.line) {
            (Stage::Starting { since: None, .. }, _) => {
                let task = self.tasks.remove(at);
                effects.push(closed(task.segment, Outcome::Empty));
            }
            (Stage::Starting { ended, .. }, _) => *ended = true,
            (Stage::Running, Some(line)) => {
                effects.push(Effect::Say(line, finish_task(&task.id)));
                task.stage = Stage::Finishing;
            }
            (Stage::Running | Stage::Finishing, _) => {}
        }
    }

    fn wired(&mut self, now: Time, id: LineId, event: &WireEvent, effects: &mut Vec<Effect>) {
        let Some(place) = self.lines.iter().position(|line| line.id == id) else {
            return;
        };
        if *event == WireEvent::Gone {
            self.lines.remove(place);
            return;
        }
        let line = &mut self.lines[place];
        if line.link == Link::Leaving {
            return;
        }
        let task = self.tasks.iter().position(|task| task.line == Some(id));
        match (event, task) {
            (WireEvent::Opened, _) => {
                line.link = Link::Open;
                match task {
                    Some(at) => {
                        let hello = run_task(&self.wishes, &self.tasks[at].id);
                        effects.push(Effect::Say(id, hello));
                    }
                    None => line.rested = Some(now),
                }
                if let Life::Opening = self.life {
                    self.life = Life::Serving;
                    effects.push(Effect::News(News::Ready(Manners {
                        at_once: CONNECTIONS,
                        final_within: FINISHING,
                        ..Manners::default()
                    })));
                }
            }
            (WireEvent::Heard(frame), Some(at)) => self.heard(now, at, id, frame, effects),
            (WireEvent::Refused(error), Some(at)) => {
                self.fail(at, "provider_not_ready", error, effects);
            }
            (WireEvent::Lost { writing, error }, Some(at)) => {
                let cause = if *writing {
                    "qwen_write_failed"
                } else {
                    "qwen_socket_failed"
                };
                self.fail(at, cause, error, effects);
            }
            (WireEvent::Refused(error) | WireEvent::Lost { error, .. }, None) => {
                line.rested = None;
                line.link = Link::Leaving;
                if let Life::Opening = self.life {
                    let trouble = trouble("readiness", "provider_not_ready", error);
                    self.life = Life::Leaving(Some(self.refusal(trouble)));
                }
            }
            (WireEvent::Heard(_), None) | (WireEvent::Said | WireEvent::Gone, _) => {}
        }
    }

    fn heard(
        &mut self,
        now: Time,
        at: usize,
        line: LineId,
        frame: &Frame,
        effects: &mut Vec<Effect>,
    ) {
        let parsed = match frame {
            Frame::Text(text) => serde_json::from_str::<Value>(text),
            Frame::Binary(bytes) => serde_json::from_slice(bytes),
        };
        let Ok(message) = parsed else {
            return self.break_off(at, "qwen_socket_failed", effects);
        };
        let header = &message["header"];
        let task = &mut self.tasks[at];
        if header["task_id"].as_str() != Some(&task.id) {
            return;
        }
        match (header["event"].as_str(), &mut task.stage) {
            (Some("task-started"), Stage::Starting { sound, ended, .. }) => {
                let (sound, ended, segment) = (std::mem::take(sound), *ended, task.segment);
                task.stage = Stage::Running;
                for block in &sound {
                    say_sound(line, segment, block, effects);
                }
                if ended {
                    self.end(at, effects);
                }
            }
            (Some("result-generated"), Stage::Running | Stage::Finishing) => {
                let sentence = &message["payload"]["output"]["sentence"];
                match read_sentence(task, sentence, &self.wishes) {
                    Ok(guess) => effects.extend(guess.map(Effect::News)),
                    Err(Disordered) => self.break_off(at, "qwen_socket_failed", effects),
                }
            }
            (Some("task-finished"), Stage::Finishing) => {
                let task = self.tasks.remove(at);
                let outcome = if task.text.is_empty() {
                    Outcome::Empty
                } else {
                    Outcome::Final(task.transcript())
                };
                effects.push(closed(task.segment, outcome));
                if let Some(line) = self.lines.iter_mut().find(|known| known.id == line) {
                    line.rested = Some(now);
                }
            }
            (Some("task-finished"), _) => self.break_off(at, "qwen_unexpected_terminal", effects),
            (Some("task-failed"), _) => {
                let code = header["error_code"].as_str().unwrap_or("UNKNOWN");
                let trouble = self.refused_by_name(at, code);
                self.give_up(at, trouble, effects);
            }
            _ => {}
        }
    }

    fn operation(&self, at: usize) -> &'static str {
        match self.tasks[at].stage {
            Stage::Starting { .. } => "readiness",
            Stage::Running | Stage::Finishing => "receive",
        }
    }

    fn refused_by_name(&self, at: usize, code: &str) -> Trouble {
        let known = native_failure(code);
        let (category, again) = known.unwrap_or((FailureCategory::Unknown, false));
        let failure = failure::failure(
            PROVIDER,
            self.operation(at),
            "provider_task_failed",
            category,
        )
        .with("qwen_native_code", known.map_or("unknown", |_| code))
        .with("qwen_failure_kind", "native");
        Trouble { failure, again }
    }

    fn break_off(&mut self, at: usize, cause: &str, effects: &mut Vec<Effect>) {
        let failure = failure::failure(
            PROVIDER,
            self.operation(at),
            cause,
            FailureCategory::Unknown,
        )
        .with("qwen_failure_kind", "unknown");
        let again = false;
        self.give_up(at, Trouble { failure, again }, effects);
    }

    fn fail(&mut self, at: usize, cause: &str, error: &SocketError, effects: &mut Vec<Effect>) {
        let operation = self.operation(at);
        let cause = if operation == "readiness" {
            "provider_not_ready"
        } else {
            cause
        };
        let trouble = trouble(operation, cause, error);
        self.give_up(at, trouble, effects);
    }

    fn give_up(&mut self, at: usize, trouble: Trouble, effects: &mut Vec<Effect>) {
        let task = self.tasks.remove(at);
        let started = !matches!(task.stage, Stage::Starting { .. });
        let mut refusal = self.refusal(trouble);
        refusal.again |= started;
        if let Some(idle) = task.idle_ms {
            refusal.failure = refusal.failure.with("idle_ms", idle);
        }
        if started {
            let failure = refusal.failure.clone();
            let outcome = if task.text.is_empty() {
                Outcome::Failed(failure)
            } else {
                Outcome::Partial(task.transcript(), failure)
            };
            effects.push(closed(task.segment, outcome));
        }
        if self.accepts() {
            effects.push(Effect::News(News::Retiring));
            self.life = Life::Leaving(None);
        }
        if let Life::Leaving(first) = &mut self.life {
            first.get_or_insert(refusal);
        }
        self.tasks.retain(|task| task.line.is_some());
        self.close(task.line, effects);
    }

    fn refusal(&self, trouble: Trouble) -> Refusal {
        let Trouble { mut failure, again } = trouble;
        failure.code = format!("stt.{}", failure::category_text(failure.category));
        Refusal {
            failure,
            again,
            rest: (self.wishes.channel == Channel::Peer).then_some(PEER_REST),
        }
    }

    fn close(&mut self, line: Option<LineId>, effects: &mut Vec<Effect>) {
        let line = self
            .lines
            .iter_mut()
            .find(|known| Some(known.id) == line && known.link != Link::Leaving);
        if let Some(line) = line {
            line.rested = None;
            line.link = Link::Leaving;
            effects.push(Effect::Close(line.id));
        }
    }

    fn assign(&mut self, now: Time, effects: &mut Vec<Effect>) {
        for at in 0..self.tasks.len() {
            let task = &mut self.tasks[at];
            if task.line.is_some() || !matches!(task.stage, Stage::Starting { since: Some(_), .. })
            {
                continue;
            }
            let free = self
                .lines
                .iter_mut()
                .filter(|line| line.rested.is_some())
                .max_by_key(|line| line.rested);
            if let Some(line) = free {
                task.idle_ms = line.rested.take().map(|rested| now.since(rested));
                task.line = Some(line.id);
                effects.push(Effect::Say(line.id, run_task(&self.wishes, &task.id)));
                continue;
            }
            let line = self.dial();
            self.tasks[at].line = Some(line);
            effects.push(Effect::Connect(line));
        }
    }

    fn settle(&mut self, effects: &mut Vec<Effect>) {
        let Life::Leaving(refusal) = &mut self.life else {
            return;
        };
        if !self.tasks.is_empty() {
            return;
        }
        if let Some(refusal) = refusal.take() {
            effects.push(Effect::News(News::Lost(refusal)));
        }
        let lines: Vec<_> = self.lines.iter().map(|line| line.id).collect();
        for line in lines {
            self.close(Some(line), effects);
        }
        if self.lines.is_empty() {
            self.life = Life::Left;
            effects.push(Effect::End);
        }
    }

    fn position(&self, segment: SegmentId) -> Option<usize> {
        self.tasks.iter().position(|task| task.segment == segment)
    }
}

fn closed(segment: SegmentId, outcome: Outcome) -> Effect {
    Effect::News(News::Closed {
        speech: Speech::Segment(segment),
        outcome,
        joined: Vec::new(),
    })
}

fn say_sound(line: LineId, segment: SegmentId, block: &Block, effects: &mut Vec<Effect>) {
    effects.push(Effect::News(News::Sent {
        segment: Some(segment),
        up_to: Position(block.at.0 + block.samples.len() as u64),
    }));
    effects.push(Effect::Say(
        line,
        Frame::Binary(pcm16(&block.samples).into()),
    ));
}

pub(crate) fn run_task(wishes: &Wishes, task: &str) -> Frame {
    let silence = match wishes.channel {
        Channel::Peer => 800,
        Channel::Own => 6_000,
    };
    let mut parameters = json!({
        "format": "pcm",
        "sample_rate": 16_000,
        "semantic_punctuation_enabled": false,
        "max_sentence_silence": silence,
        "multi_threshold_mode_enabled": false,
        "heartbeat": true,
        "intermediate_result_enabled": wishes.channel == Channel::Peer,
    });
    if !wishes.hints.is_empty() {
        parameters["language_hints"] = json!(wishes.hints);
    }
    if !wishes.hotwords.is_empty() {
        let weighted = wishes.hotwords.iter().map(|word| (word.clone(), json!(4)));
        parameters["vocabulary"] = Value::Object(weighted.collect());
    }
    let message = json!({
        "header": {"action": "run-task", "task_id": task, "streaming": "duplex"},
        "payload": {
            "task_group": "audio",
            "task": "asr",
            "function": "recognition",
            "model": MODEL,
            "parameters": parameters,
            "input": {},
        },
    });
    Frame::Text(message.to_string())
}

fn finish_task(task: &str) -> Frame {
    let message = json!({
        "header": {"action": "finish-task", "task_id": task, "streaming": "duplex"},
        "payload": {"input": {}},
    });
    Frame::Text(message.to_string())
}

struct Disordered;

fn marks_before_spaces(live: &str) -> String {
    let mut text = String::with_capacity(live.len());
    let mut characters = live.chars();
    while let Some(character) = characters.next() {
        let mut ahead = characters.clone();
        let mark = match (character, ahead.next(), ahead.next()) {
            (' ', Some(','), Some(next)) if next.is_lowercase() || next.is_uppercase() => ',',
            (' ', Some('.'), Some(next)) if next.is_uppercase() => '.',
            _ => {
                text.push(character);
                continue;
            }
        };
        text.extend([mark, ' ']);
        characters.next();
    }
    text
}

fn read_sentence(
    task: &mut Task,
    sentence: &Value,
    wishes: &Wishes,
) -> Result<Option<News>, Disordered> {
    if !sentence.is_object() || sentence["heartbeat"].as_bool() == Some(true) {
        return Ok(None);
    }
    let guess = |task: &Task, text: &str, settled: usize| News::Guess {
        speech: Speech::Segment(task.segment),
        transcript: task.saying(text),
        settled,
        early: false,
    };
    let text = sentence["text"].as_str();
    if sentence["sentence_end"].as_bool() != Some(true) {
        let heard = text.filter(|text| wishes.channel == Channel::Peer && !text.trim().is_empty());
        return Ok(heard.map(|text| {
            let text = joined(&task.text, &marks_before_spaces(text));
            guess(task, &text, task.text.len())
        }));
    }
    let number = match &sentence["sentence_id"] {
        Value::Number(number) => number.as_i64(),
        Value::String(number) => number.trim().parse().ok(),
        _ => None,
    }
    .ok_or(Disordered)?;
    if number == 0 || task.sentences.contains(&number) {
        return Ok(None);
    }
    let text = text.ok_or(Disordered)?;
    if number < task.sentences.last().copied().unwrap_or(0) {
        return Err(Disordered);
    }
    let from = task.text.len();
    task.sentences.insert(number);
    task.text = joined(&task.text, text);
    if let Some(language) = sentence["language"]
        .as_str()
        .filter(|_| wishes.detects)
        .and_then(language::heard)
    {
        task.spoken_in(from, &language);
    }
    Ok((!text.is_empty()).then(|| guess(task, &task.text, task.text.len())))
}

fn joined(left: &str, right: &str) -> String {
    let separator = match (left.chars().next_back(), right.chars().next()) {
        (Some(last), Some(first))
            if !last.is_whitespace()
                && !first.is_whitespace()
                && !",.!?;:，。！？；：、)]}」』】》”’\"".contains(first)
                && last < '\u{3000}'
                && first < '\u{3000}' =>
        {
            " "
        }
        _ => "",
    };
    [left, separator, right].concat()
}

fn trouble(operation: &str, cause: &str, error: &SocketError) -> Trouble {
    let failure = failure::socket(PROVIDER, operation, cause, error);
    let (kind, category, again) = match error {
        SocketError::Refused { .. } => {
            let passing = matches!(
                failure.category,
                FailureCategory::Timeout
                    | FailureCategory::Unavailable
                    | FailureCategory::RateLimit
            );
            ("websocket_handshake", failure.category, passing)
        }
        SocketError::Transport(TransportError::Tls) => ("tls", failure.category, false),
        SocketError::Transport(TransportError::Proxy) => ("proxy", failure.category, true),
        SocketError::Transport(TransportError::Misconfigured(_)) => {
            ("configuration", failure.category, false)
        }
        SocketError::Transport(TransportError::Timeout | TransportError::Network) => {
            ("transport", failure.category, true)
        }
        SocketError::Closed(closed) => match closed.code.unwrap_or(1006) {
            1011..=1013 => ("websocket_close", FailureCategory::Unavailable, true),
            1000 | 1001 | 1006 => ("websocket_close", FailureCategory::Connectivity, true),
            _ => ("websocket_close", FailureCategory::Provider, false),
        },
    };
    let mut failure = failure.with("qwen_failure_kind", kind);
    failure.category = category;
    if let SocketError::Closed(closed) = error {
        failure = failure.with("ws_close_code", closed.code.unwrap_or(1006));
    }
    Trouble { failure, again }
}

fn native_failure(code: &str) -> Option<(FailureCategory, bool)> {
    Some(match code {
        "CLIENT_ERROR" | "InvalidParameter" | "DataInspectionFailed" | "ModelNotFound" => {
            (FailureCategory::Provider, false)
        }
        "InvalidApiKey" | "AccessDenied" | "AccessDenied.Unpurchased" => {
            (FailureCategory::Authentication, false)
        }
        "Throttling" | "Throttling.RateQuota" | "Throttling.BurstRate" => {
            (FailureCategory::RateLimit, true)
        }
        "Throttling.AllocationQuota" => (FailureCategory::Quota, false),
        "Throttling.ServiceOverloaded"
        | "Throttling.ResourceExhausted"
        | "InternalError"
        | "SystemError"
        | "ServiceUnavailable"
        | "ModelUnavailable" => (FailureCategory::Unavailable, true),
        "InternalError.Timeout" | "RequestTimeOut" => (FailureCategory::Timeout, true),
        _ => return None,
    })
}
