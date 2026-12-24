use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use puripuly_base::speech::{Outcome, Recognizer, SegmentId};
use puripuly_base::{Channel, TargetState, Time, TurnPhase};
use puripuly_conversation::{
    Conversation, Effect, Event, Languages, Limits, Service, Settings, Ticket, TypedLine,
    TypingReason,
};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

use crate::common::{
    SERVICE, began, closed, conversation, ended, failure, guess, languages, recognizer, said,
    segment, settings,
};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Job {
    id: i64,
    turn: i64,
    target: i64,
    text: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Shown {
    text: Vec<i64>,
    phase: String,
    targets: Vec<i64>,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Visible {
    jobs: BTreeSet<Job>,
    screen: BTreeMap<i64, Shown>,
    typing: BTreeSet<i64>,
    holding: BTreeSet<u64>,
}

struct World {
    conversation: Conversation,
    settings: Settings,
    recognizer: Arc<Recognizer>,
    now: Time,
    begun: u64,
    segments: VecDeque<SegmentId>,
    tickets: Vec<Ticket>,
    jobs: BTreeSet<Job>,
    screen: BTreeMap<i64, Shown>,
    typing: BTreeSet<i64>,
    holding: BTreeSet<u64>,
}

impl State<World> for Visible {
    fn from_driver(world: &World) -> Result<Self> {
        Ok(Self {
            jobs: world.jobs.clone(),
            screen: world.screen.clone(),
            typing: world.typing.clone(),
            holding: world.holding.clone(),
        })
    }
}

fn targets(count: usize) -> Languages {
    let targets = ["0", "1"];
    languages("ko", &targets[..count])
}

fn service(insists: bool) -> Service {
    Service { insists, ..SERVICE }
}

fn text(number: i64) -> String {
    match number {
        0 => "...".to_owned(),
        11.. => format!("{}.", number - 10),
        _ => number.to_string(),
    }
}

fn number(text: &str) -> i64 {
    text.parse().unwrap_or(0)
}

fn numbers(text: &str) -> Vec<i64> {
    let mut numbers = Vec::new();
    for character in text.chars() {
        match (character.to_digit(10), numbers.last_mut()) {
            (Some(digit), _) => numbers.push(i64::from(digit)),
            (None, Some(last)) if character == '.' => *last += 10,
            _ => {}
        }
    }
    if numbers.is_empty() {
        numbers.push(0);
    }
    numbers
}

fn phase(phase: TurnPhase) -> &'static str {
    match phase {
        TurnPhase::Open => "open",
        TurnPhase::Closed => "closed",
        TurnPhase::Complete => "complete",
        TurnPhase::Failed => "failed",
        TurnPhase::Cancelled => "cancelled",
        TurnPhase::Expired => "expired",
    }
}

fn result(state: &TargetState) -> i64 {
    match state {
        TargetState::Pending => 0,
        TargetState::Ready(answer) => number(answer),
        TargetState::Failed => -1,
        TargetState::Cancelled => -2,
        TargetState::SourceOnly => -3,
        TargetState::Expired => -4,
    }
}

impl World {
    fn new(count: usize, insists: bool) -> Self {
        let mut settings = settings(&[]);
        settings.own = targets(count);
        let limits = Limits {
            running: 2,
            waiting: 1,
            ..Limits::default()
        };
        let mut conversation = conversation(&settings, limits);
        conversation.on_event(Time::ZERO, Event::ServiceReplaced(Some(service(insists))));
        Self {
            conversation,
            settings,
            recognizer: recognizer("local_cohere_nano", "ko"),
            now: Time::ZERO,
            begun: 0,
            segments: VecDeque::new(),
            tickets: Vec::new(),
            jobs: BTreeSet::new(),
            screen: BTreeMap::new(),
            typing: BTreeSet::new(),
            holding: BTreeSet::new(),
        }
    }

    fn configure(&mut self) {
        self.send(Event::Configured(Arc::new(self.settings.clone())));
    }

    fn hear(&mut self, outcome: Outcome) {
        let segment = self.segments.pop_front().expect("a segment is open");
        self.send(closed(segment, &self.recognizer, outcome, self.now));
    }

    fn send(&mut self, event: Event) {
        for effect in self.conversation.on_event(self.now, event) {
            match effect {
                Effect::Translate(request) => {
                    self.tickets.push(request.ticket);
                    self.jobs.insert(Job {
                        id: self.tickets.len() as i64,
                        turn: request.turn.0 as i64,
                        target: number(&request.target),
                        text: numbers(&request.source.text),
                    });
                }
                Effect::Turn(turn) => {
                    let shown = Shown {
                        text: numbers(&turn.source.text),
                        phase: phase(turn.phase).to_owned(),
                        targets: turn
                            .targets
                            .iter()
                            .map(|target| result(&target.state))
                            .collect(),
                    };
                    self.screen.insert(turn.id.0 as i64, shown);
                }
                Effect::Withdrawn(turn) => {
                    self.screen.remove(&(turn.0 as i64));
                }
                Effect::Typing(reason, active) => {
                    let reason = match reason {
                        TypingReason::Composing => 0,
                        TypingReason::Submitted(turn) => turn.0 as i64,
                        TypingReason::Speaking => continue,
                    };
                    if active {
                        self.typing.insert(reason)
                    } else {
                        self.typing.remove(&reason)
                    };
                }
                Effect::Holding(segments) => {
                    self.holding = segments.iter().map(|segment| segment.number).collect();
                }
                _ => {}
            }
        }
    }

    fn pass(&mut self, time: u64) {
        self.now = self.now.after(time * 100);
        self.send(Event::Tick);
    }

    fn answer(&mut self, job: Job, ok: bool) {
        self.jobs.remove(&job);
        let ticket = self.tickets[job.id as usize - 1];
        let result = if ok {
            Ok(job.id.to_string().as_str().into())
        } else {
            Err(failure())
        };
        self.send(Event::Answered { ticket, result });
    }
}

impl Driver for World {
    type State = Visible;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(targets: usize, insists: bool) => *self = World::new(targets, insists),
            someoneTypes(text: i64) => {
                self.send(Event::Typed(TypedLine::new(&self::text(text)).expect("every model text has characters")));
            },
            someoneWrites(active: bool) => self.send(Event::Composing(active)),
            begin => {
                self.begun += 1;
                let segment = segment(Channel::Own, self.begun);
                self.segments.push_back(segment);
                self.send(began(segment, &self.recognizer, self.now));
            },
            end => {
                let segment = *self.segments.back().expect("someone speaks");
                self.send(ended(segment, self.now));
            },
            recognitionGuesses(text: i64) => {
                let segment = *self.segments.back().expect("someone speaks");
                let text = if text == 0 { String::new() } else { self::text(text) };
                self.send(guess(segment, &self.recognizer, &text, 0, true, self.now));
            },
            recognitionHears(text: i64) => self.hear(Outcome::Final(said(&self::text(text)))),
            hearNothing => self.hear(Outcome::Empty),
            translatorAnswers(job: Job, ok: bool) => self.answer(job, ok),
            changeLanguages => {
                self.settings.own = targets(3 - self.settings.own.targets.len());
                self.configure();
            },
            clear => {
                self.segments.clear();
                self.send(Event::Cleared);
            },
            stop => {
                self.segments.clear();
                self.send(Event::Stopped(Channel::Own));
            },
            userSwitches(on: bool) => {
                self.settings.translating = on;
                self.configure();
            },
            serviceChanges(available: bool, insists: bool) => {
                self.send(Event::ServiceReplaced(available.then_some(service(insists))));
            },
            timePasses(time: u64) => self.pass(time),
            momentPasses(time: u64) => self.pass(time),
        })
    }
}

#[quint_run(spec = "spec/conversation.qnt", max_samples = 200, max_steps = 30)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::new(1, false)
}

#[quint_run(
    spec = "spec/conversation.qnt",
    step = "busyStep",
    max_samples = 200,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_under_load() -> impl Driver {
    World::new(1, false)
}
