use std::collections::{BTreeMap, BTreeSet};

use puripuly_base::{Failure, FailureCategory, TargetState, Time, TurnPhase};
use puripuly_conversation::{
    Conversation, Effect, Event, Languages, Limits, Ticket, TypedLine, TypingReason,
};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Job {
    id: i64,
    turn: i64,
    target: i64,
    text: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Shown {
    text: i64,
    phase: String,
    targets: Vec<i64>,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Visible {
    jobs: BTreeSet<Job>,
    screen: BTreeMap<i64, Shown>,
    typing: BTreeSet<i64>,
}

struct World {
    conversation: Conversation,
    targets: usize,
    now: Time,
    tickets: Vec<Ticket>,
    jobs: BTreeSet<Job>,
    screen: BTreeMap<i64, Shown>,
    typing: BTreeSet<i64>,
}

impl State<World> for Visible {
    fn from_driver(world: &World) -> Result<Self> {
        Ok(Self {
            jobs: world.jobs.clone(),
            screen: world.screen.clone(),
            typing: world.typing.clone(),
        })
    }
}

fn languages(targets: usize) -> Languages {
    let targets = (0..targets)
        .map(|target| target.to_string().as_str().into())
        .collect();
    Languages {
        source: "ko".into(),
        targets,
    }
}

fn text(number: i64) -> String {
    if number == 0 {
        "...".to_owned()
    } else {
        number.to_string()
    }
}

fn number(text: &str) -> i64 {
    text.parse().unwrap_or(0)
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
    fn new(targets: usize) -> Self {
        let mut conversation = Conversation::new(
            languages(targets),
            Limits {
                running: 2,
                waiting: 1,
            },
        );
        conversation.on_event(Time::ZERO, Event::ServiceReplaced { available: true });
        conversation.on_event(Time::ZERO, Event::TranslationSwitched(true));
        Self {
            conversation,
            targets,
            now: Time::ZERO,
            tickets: Vec::new(),
            jobs: BTreeSet::new(),
            screen: BTreeMap::new(),
            typing: BTreeSet::new(),
        }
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
                        text: number(&request.source.text),
                    });
                }
                Effect::Turn(turn) => {
                    let shown = Shown {
                        text: number(&turn.source.text),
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
                    };
                    if active {
                        self.typing.insert(reason)
                    } else {
                        self.typing.remove(&reason)
                    };
                }
                Effect::StopTranslation(_)
                | Effect::Admitted(_)
                | Effect::Refused(_)
                | Effect::Failed { .. }
                | Effect::GaveUp { .. } => {}
            }
        }
    }

    fn answer(&mut self, job: Job, ok: bool) {
        self.jobs.remove(&job);
        let ticket = self.tickets[job.id as usize - 1];
        let result = if ok {
            Ok(job.id.to_string().as_str().into())
        } else {
            Err(Failure::new(
                "translation",
                "translate",
                "provider_error",
                FailureCategory::Provider,
            ))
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
            init(targets: usize) => *self = World::new(targets),
            someoneTypes(text: i64) => {
                self.send(Event::Typed(TypedLine::new(&self::text(text)).expect("every model text has characters")));
            },
            someoneWrites(active: bool) => self.send(Event::Composing(active)),
            recognitionRevises(text: i64) => self.send(Event::DraftRevised(self::text(text))),
            withdraw => self.send(Event::DraftWithdrawn),
            close => self.send(Event::DraftClosed),
            translatorAnswers(job: Job, ok: bool) => self.answer(job, ok),
            changeLanguages => {
                self.targets = 3 - self.targets;
                self.send(Event::LanguagesChanged(languages(self.targets)));
            },
            clear => self.send(Event::Cleared),
            userSwitches(on: bool) => self.send(Event::TranslationSwitched(on)),
            serviceChanges(available: bool) => self.send(Event::ServiceReplaced { available }),
            timePasses(seconds: u64) => {
                self.now = self.now.after(seconds * 1_000);
                self.send(Event::Tick);
            },
        })
    }
}

#[quint_run(spec = "spec/conversation.qnt", max_samples = 200, max_steps = 30)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::new(1)
}

#[quint_run(
    spec = "spec/conversation.qnt",
    step = "busyStep",
    max_samples = 200,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_under_load() -> impl Driver {
    World::new(1)
}
