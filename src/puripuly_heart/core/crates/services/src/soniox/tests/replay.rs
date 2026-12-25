use puripuly_base::{Channel, Time};
use puripuly_network::{Closed, Frame, SocketError};
use puripuly_recognition::News;
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;
use serde_json::Value;

use super::far::{Far, Line};
use super::unopened;
use crate::samples::{begin, heard, sound};
use crate::session::{Effect, Event, Machine};
use crate::soniox::assembly::Hearing;
use crate::soniox::machine::Soniox;
use crate::wire::WireEvent;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Message {
    what: String,
    number: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Modelled {
    state: String,
    answered: usize,
    rescue_left: i64,
    ping_in: i64,
    pong_in: i64,
    attempt_left: i64,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(from = "Modelled")]
struct Shown {
    over: Option<String>,
    answered: usize,
    wakes_in: Option<u64>,
}

impl From<Modelled> for Shown {
    fn from(machine: Modelled) -> Self {
        let wakes_in = match machine.state.as_str() {
            "ready" if machine.pong_in >= 0 => machine.pong_in,
            "ready" => machine.ping_in,
            "dropping" => machine.rescue_left,
            "resuming" => machine.attempt_left,
            _ => -1,
        };
        let alive = ["opening", "ready", "dropping", "resuming"].contains(&&*machine.state);
        Self {
            over: (!alive).then_some(machine.state),
            answered: machine.answered,
            wakes_in: wakes_in.try_into().ok(),
        }
    }
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Seen {
    machine: Shown,
    line: String,
    up: Vec<Message>,
    down: Vec<Message>,
    taken: usize,
    said: usize,
}

struct World {
    now: Time,
    machine: Soniox,
    far: Far,
    asked: u8,
    answered: usize,
    over: Option<String>,
}

impl State<World> for Seen {
    fn from_driver(world: &World) -> Result<Self> {
        let message = |what: &str, number: &Value| Message {
            what: what.to_owned(),
            number: number.as_u64().unwrap_or(0),
        };
        Ok(Self {
            machine: Shown {
                over: world.over.clone(),
                answered: world.answered,
                wakes_in: world.machine.wake().map(|wake| wake.since(world.now)),
            },
            line: format!("{:?}", world.far.line).to_lowercase(),
            up: world
                .far
                .up
                .iter()
                .map(|frame| match frame {
                    Frame::Binary(bytes) => message("request", &bytes[0].into()),
                    Frame::Text(text) => {
                        let said: Value = serde_json::from_str(text).unwrap();
                        message(said["type"].as_str().unwrap(), &said["last_seq"])
                    }
                })
                .collect(),
            down: world
                .far
                .down
                .iter()
                .map(|said| match said["type"].as_str() {
                    None => message("answer", &said["seq"]),
                    Some("reconnect") => message("offer", &Value::Null),
                    Some(what) => message(what, &said["last_request"]),
                })
                .collect(),
            taken: world.far.taken.len(),
            said: world.far.answers.len(),
        })
    }
}

impl World {
    fn new() -> Self {
        let hearing = Hearing {
            languages: false,
            speakers: false,
        };
        let mut world = Self {
            now: Time(0),
            machine: unopened(Channel::Peer, hearing),
            far: Far::new(true),
            asked: 0,
            answered: 0,
            over: None,
        };
        world.tell(begin(1));
        world
    }

    fn wire(&mut self, event: WireEvent) {
        self.tell(Event::Wire(event));
    }

    fn tell(&mut self, event: Event) {
        let mut said = 0;
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Open(_) => {
                    assert_eq!(self.far.line, Line::None);
                    self.far.line = Line::Connecting;
                }
                Effect::Say(frame) => {
                    said += 1;
                    self.far.say(frame);
                }
                Effect::Hang(_) => self.far.cut(),
                Effect::News(News::Guess { transcript, .. }) => {
                    let whole = "abcdefghij";
                    assert!(whole.starts_with(&*transcript.text));
                    self.answered = transcript.text.len();
                }
                Effect::News(News::Lost(refusal)) => {
                    let why = match &*refusal.failure.code {
                        "stt.provider_not_ready" => "not ready",
                        "stt.soniox_receive_failed" | "stt.soniox_keepalive_failed" => "lost",
                        "stt.soniox_reconnect_timeout" => "too late",
                        "stt.soniox_reconnect_exhausted" => "exhausted",
                        "stt.soniox_reconnect_offer_timeout" => "no offer",
                        code => code,
                    };
                    assert!(self.over.replace(why.to_owned()).is_none());
                }
                _ => {}
            }
        }
        for _ in 0..said {
            self.wire(WireEvent::Said);
        }
    }
}

impl Driver for World {
    type State = Seen;

    fn config() -> Config {
        Config {
            state: &["real::soniox::world"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = World::new(),
            again => *self = World::new(),
            ask => {
                self.asked += 1;
                let sample = f32::from(self.asked) / 32_767.0;
                self.tell(sound(1, self.asked.into(), &[sample]));
            },
            open => {
                self.far.line = Line::Open;
                self.wire(WireEvent::Opened);
            },
            refuse => {
                self.far.cut();
                let error = SocketError::Refused { status: 503, body: String::new() };
                self.wire(WireEvent::Refused(error));
            },
            take => self.far.take(),
            hear => {
                let answer = self.far.down.pop_front().unwrap();
                self.tell(heard(&answer));
            },
            lose => {
                self.far.cut();
                let error = SocketError::Closed(Closed { code: None, reason: String::new() });
                self.wire(WireEvent::Lost { writing: false, error });
            },
            leave => {
                self.far.line = Line::None;
                self.wire(WireEvent::Gone);
            },
            wait(by: u64) => {
                self.now = self.now.after(by);
                if self.machine.wake().is_some_and(|wake| wake <= self.now) {
                    self.tell(Event::Tick);
                }
            },
        })
    }
}

#[quint_run(
    spec = "spec/soniox.qnt",
    main = "real",
    max_samples = 200,
    max_steps = 60
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::new()
}
