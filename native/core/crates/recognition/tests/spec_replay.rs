use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use puripuly_base::speech::{
    Block, Boundary, Heard, Outcome, Position, Recognized, Recognizer, SegmentId, SourceLanguage,
    SpeechId, Transcript,
};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_recognition::machine::{Choice, Effect, Event, Machine, SessionId, Stop};
use puripuly_recognition::{Manners, News, Order, Phase, Refusal, Speech, Terms};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::{Deserialize, Deserializer};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Closed {
    id: i64,
    outcome: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Session {
    id: i64,
    ready: bool,
    #[serde(deserialize_with = "told")]
    stage: String,
    busy: Vec<i64>,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Visible {
    begun: i64,
    opened: i64,
    attempts: i64,
    trouble: bool,
    phase: String,
    sessions: Vec<Session>,
    closed: Vec<Closed>,
    wake: i64,
}

fn told<'de, D: Deserializer<'de>>(stage: D) -> std::result::Result<String, D::Error> {
    let stage = String::deserialize(stage)?;
    Ok(match stage.as_str() {
        "last" | "stuck" => "open".to_owned(),
        _ => stage,
    })
}

struct World {
    now: Time,
    at_once: usize,
    machine: Machine,
    position: u64,
    open: Option<SegmentId>,
    begun: i64,
    opened: i64,
    sessions: Vec<Session>,
    closed: Vec<Closed>,
    given: BTreeMap<i64, i64>,
}

impl State<World> for Visible {
    fn from_driver(world: &World) -> Result<Self> {
        let status = world.machine.status();
        Ok(Self {
            begun: world.begun,
            opened: world.opened,
            attempts: status.attempts.into(),
            trouble: status.failure.is_some(),
            phase: match status.phase {
                Phase::Off => "off",
                Phase::Idle => "idle",
                Phase::Connecting => "connecting",
                Phase::Ready => "ready",
                Phase::Reconnecting => "reconnecting",
                Phase::Resting { .. } => "resting",
                Phase::Failed => "failed",
                Phase::Stopping => "stopping",
            }
            .to_owned(),
            sessions: world.sessions.clone(),
            closed: world.closed.clone(),
            wake: world
                .machine
                .next_wake()
                .map_or(-1, |wake| (wake.0 / 100) as i64),
        })
    }
}

fn segment(number: i64) -> SegmentId {
    SegmentId {
        channel: Channel::Own,
        number: number as u64,
    }
}

fn name(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Final(_) => "final",
        Outcome::Expired => "expired",
        Outcome::Cancelled => "cancelled",
        Outcome::Failed(failure) => failure.code.trim_start_matches("stt."),
        other => panic!("the model never leads to {other:?}"),
    }
    .to_owned()
}

impl World {
    fn new(at_once: usize) -> Self {
        let mut world = Self {
            now: Time(1_000),
            at_once,
            machine: Machine::new(Channel::Own),
            position: 0,
            open: None,
            begun: 0,
            opened: 0,
            sessions: Vec::new(),
            closed: Vec::new(),
            given: BTreeMap::new(),
        };
        world.send(Event::Choose(Arc::new(Choice {
            number: 1,
            recognizer: Arc::new(Recognizer {
                provider: "stand-in".into(),
                revision: 1,
                source: SourceLanguage::Fixed("ko".into()),
            }),
            terms: Terms::default(),
        })));
        world.send(Event::Start);
        world
    }

    fn send(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Open(id, _) => {
                    self.opened += 1;
                    self.sessions.push(Session {
                        id: id.0 as i64,
                        ready: false,
                        stage: "open".to_owned(),
                        busy: Vec::new(),
                    });
                }
                Effect::Order(id, order) => {
                    let id = id.0 as i64;
                    let session = self.sessions.iter_mut().find(|session| session.id == id);
                    let session = session.expect("an order to an ended session");
                    match order {
                        Order::Begin { segment, .. } => {
                            session.busy.push(segment.number as i64);
                            self.given.insert(segment.number as i64, id);
                        }
                        Order::Finish => session.stage = "finishing".to_owned(),
                        Order::Close => session.stage = "closing".to_owned(),
                        _ => {}
                    }
                }
                Effect::Say(Recognized::Closed {
                    speech: SpeechId::Segment(segment),
                    outcome,
                    ..
                }) => self.closed.push(Closed {
                    id: segment.number as i64,
                    outcome: name(&outcome),
                }),
                Effect::Say(Recognized::Began { segment, .. }) => {
                    self.begun = segment.number as i64;
                    self.open = Some(segment);
                }
                Effect::Say(_) | Effect::Left { .. } | Effect::Note(_) => {}
            }
        }
    }

    fn news(&mut self, id: i64, news: News) {
        self.send(Event::News(SessionId(id as u64), Box::new(news)));
    }

    fn session(&mut self, id: i64) -> &mut Session {
        self.sessions
            .iter_mut()
            .find(|session| session.id == id)
            .expect("the model knows only living sessions")
    }

    fn block(&mut self) -> Block {
        let at = Position(self.position);
        self.position += 1;
        Block {
            at,
            heard: self.now,
            samples: Arc::new([0.0]),
            likeness: 1.0,
            voiced: true,
        }
    }

    fn begin(&mut self) {
        let lead = vec![self.block()];
        let segment = segment(self.begun + 1);
        self.send(Event::Heard(Heard::Began {
            segment,
            onset: true,
            ends_after_ms: 700,
            from: lead[0].at,
            lead,
        }));
    }

    fn hear(&mut self) {
        let block = self.block();
        self.send(Event::Heard(Heard::Sound {
            segment: self.open,
            block,
        }));
    }

    fn end(&mut self, boundary: Boundary) {
        if let Some(segment) = self.open.take() {
            self.send(Event::Heard(Heard::Ended {
                segment,
                boundary,
                silence_ms: 700,
                unfinished: false,
                at: self.now,
            }));
        }
    }

    fn stop(&mut self, stop: Stop) {
        self.open = None;
        self.send(Event::Stop(stop));
    }

    fn ready(&mut self, id: i64) {
        let session = self.session(id);
        session.ready |= session.stage != "closing";
        let at_once = self.at_once;
        self.news(
            id,
            News::Ready(Manners {
                at_once,
                longest_session: Some(Duration::from_secs(90)),
                ..Manners::default()
            }),
        );
    }

    fn sent(&mut self, id: i64) {
        let up_to = Position(self.position);
        let segment = Some(segment(id));
        self.news(self.given[&id], News::Sent { segment, up_to });
    }

    fn answer(&mut self, id: i64) {
        let session = self.given[&id];
        let known = self.session(session);
        if known.stage != "closing" {
            known.busy.retain(|busy| *busy != id);
        }
        self.news(
            session,
            News::Closed {
                speech: Speech::Segment(segment(id)),
                outcome: Outcome::Final(Transcript {
                    text: "words".into(),
                    ..Transcript::default()
                }),
                joined: Vec::new(),
            },
        );
    }

    fn lose(&mut self, id: i64, again: bool) {
        let session = self.session(id);
        if session.stage != "closing" {
            session.stage = "lost".to_owned();
        }
        self.news(
            id,
            News::Lost(Refusal {
                failure: Failure::new("test", "receive", "stt.gone", FailureCategory::Connectivity),
                again,
                rest: None,
            }),
        );
    }

    fn release(&mut self, id: i64) {
        self.sessions.retain(|session| session.id != id);
        self.news(id, News::Released);
    }

    fn pass(&mut self, tenths: u64) {
        self.now = self.now.after(tenths * 100);
        self.send(Event::Tick);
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
            init(most: usize) => *self = World::new(most),
            earBegins => self.begin(),
            earHears => self.hear(),
            earEnds => self.end(Boundary::Silence),
            earBreaks => self.end(Boundary::Interrupted),
            userStarts => self.send(Event::Start),
            userStops => self.stop(Stop::Now),
            lastWordsPass => self.stop(Stop::WhenFinished),
            ready(id: i64) => self.ready(id),
            sends(id: i64) => self.sent(id),
            answers(id: i64) => self.answer(id),
            loses(id: i64) => self.lose(id, true),
            refuses(id: i64) => self.lose(id, false),
            retires(id: i64) => self.news(id, News::Retiring),
            releases(id: i64) => self.release(id),
            passes(tenths: u64) => self.pass(tenths),
            clockWakes => {
                self.now = self.machine.next_wake().expect("the model wakes");
                self.send(Event::Tick);
            },
        })
    }
}

#[quint_run(spec = "spec/recognition.qnt", max_samples = 300, max_steps = 40)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::new(1)
}

#[quint_run(
    spec = "spec/recognition.qnt",
    step = "roughStep",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_on_a_bad_line() -> impl Driver {
    World::new(1)
}
