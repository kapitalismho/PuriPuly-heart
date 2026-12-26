use std::collections::{BTreeSet, VecDeque};

use puripuly_audio::loopback::machine::{
    Choice, Effect, Event, Machine, Output, Outputs, SETTLE_MS, Wish,
};
use puripuly_base::Time;
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const UNIT_MS: u64 = SETTLE_MS / 2;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    captured: String,
    fallback: bool,
    orders: Vec<String>,
}

struct Room {
    now: Time,
    present: BTreeSet<String>,
    default: Option<String>,
    refusing: BTreeSet<String>,
    machine: Machine,
    reported: Option<Choice>,
    orders: Vec<String>,
}

impl State<Room> for Told {
    fn from_driver(room: &Room) -> Result<Self> {
        let captured = room.reported.as_ref();
        Ok(Self {
            captured: captured
                .map_or("none", |choice| &choice.output.name)
                .to_owned(),
            fallback: captured.is_some_and(|choice| choice.fallback),
            orders: room.orders.clone(),
        })
    }
}

impl Room {
    fn new(saved: &str, present: BTreeSet<String>, default: String) -> Self {
        let wish = Wish::named(saved);
        let outputs = outputs(&present, Some(&default));
        let first = wish.choose(&outputs).expect("the default output is there");
        Self {
            now: Time::ZERO,
            present,
            default: Some(default),
            refusing: BTreeSet::new(),
            machine: Machine::new(wish, first.clone()),
            reported: Some(first),
            orders: Vec::new(),
        }
    }

    fn tell(&mut self, event: Event) {
        let mut events = VecDeque::from([event]);
        while let Some(event) = events.pop_front() {
            for effect in self.machine.on_event(self.now, event) {
                match effect {
                    Effect::Look => {
                        self.orders.push("look".to_owned());
                        let found = outputs(&self.present, self.default.as_ref());
                        events.push_back(Event::Found(found));
                    }
                    Effect::Close => self.orders.push("close".to_owned()),
                    Effect::Open(choice) => {
                        let name = choice.output.name;
                        events.push_back(if self.refusing.contains(&name) {
                            Event::Refused
                        } else {
                            Event::Opened
                        });
                        self.orders.push(format!("open {name}"));
                    }
                    Effect::Report(choice) => self.reported = choice,
                }
            }
        }
    }
}

fn outputs(present: &BTreeSet<String>, default: Option<&String>) -> Outputs {
    Outputs {
        present: present
            .iter()
            .map(|name| Output {
                id: name.as_str().into(),
                name: name.clone(),
            })
            .collect(),
        default: default.map(|name| name.as_str().into()),
    }
}

impl Driver for Room {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["real::outputs::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        self.orders.clear();
        switch!(step {
            init(saved: String, present: BTreeSet<String>, default: String) => {
                *self = Self::new(&saved, present, default);
            },
            outputGoes(output: String, default: String) => {
                self.present.remove(&output);
                self.default = (default != "none").then_some(default);
            },
            outputComes(output: String, leads: bool) => {
                if leads || self.default.is_none() {
                    self.default = Some(output.clone());
                }
                self.present.insert(output);
            },
            userChoosesDefault(output: String) => self.default = Some(output),
            outputRefuses(output: String, on: bool) => {
                if on {
                    self.refusing.insert(output);
                } else {
                    self.refusing.remove(&output);
                }
            },
            windowsTells => self.tell(Event::Changed),
            captureBreaks => self.tell(Event::Lost),
            timePasses(time: u64) => {
                for _ in 0..time {
                    self.now = self.now.after(UNIT_MS);
                    self.tell(Event::Tick);
                }
            },
        })
    }
}

#[quint_run(
    spec = "spec/outputs.qnt",
    main = "real",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_choice_of_output_follows_the_spec() -> impl Driver {
    Room::new("", BTreeSet::from(["A".to_owned()]), "A".to_owned())
}
