use std::sync::Arc;

use puripuly_base::Time;
use puripuly_base::speech::{BLOCK, BLOCK_MS, Block, Boundary, Interruption, Position};
use puripuly_speech::cut::PauseId;
use puripuly_speech::machine::{Effect, Event, Machine};
use puripuly_speech::{Cutting, Settings};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Question {
    pause: u64,
    began: u64,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    what: String,
    silence: u64,
    unfinished: bool,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Visible {
    told: Vec<Told>,
}

struct Room {
    now: Time,
    machine: Machine,
    settings: Settings,
    sound: Arc<[f32]>,
    at: u64,
    told: Vec<Told>,
}

impl State<Room> for Visible {
    fn from_driver(room: &Room) -> Result<Self> {
        Ok(Self {
            told: room
                .told
                .iter()
                .map(|told| Told {
                    what: told.what.clone(),
                    ..*told
                })
                .collect(),
        })
    }
}

impl Room {
    fn new() -> Self {
        Self {
            now: Time::ZERO,
            machine: Machine::new(Settings::PEER),
            settings: Settings::PEER,
            sound: Arc::from([0.0; BLOCK]),
            at: 0,
            told: Vec::new(),
        }
    }

    fn send(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            let (what, silence, unfinished) = match effect {
                Effect::Began { onset: true, .. } => ("began", 0, false),
                Effect::Began { onset: false, .. } => ("continues", 0, false),
                Effect::Ask(..) => ("ask", 0, false),
                Effect::Ended {
                    boundary,
                    silence_ms,
                    unfinished,
                    ..
                } => (
                    match boundary {
                        Boundary::Pause => "pause",
                        Boundary::Deadline => "deadline",
                        Boundary::Interrupted => "interrupted",
                        other => panic!("{other:?} is not in the spec"),
                    },
                    silence_ms,
                    unfinished,
                ),
                _ => continue,
            };
            self.told.push(Told {
                what: what.to_owned(),
                silence,
                unfinished,
            });
        }
    }

    fn pass(&mut self, milliseconds: u64) {
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.machine.next_wake()
            && wake <= until
        {
            self.now = wake;
            self.send(Event::Tick);
        }
        self.now = until;
    }

    fn hear(&mut self, blocks: u64, voiced: bool) {
        for _ in 0..blocks {
            let began = self.now;
            self.pass(BLOCK_MS);
            let block = Block {
                at: Position(self.at),
                heard: self.now,
                samples: self.sound.clone(),
                likeness: if voiced { 0.9 } else { 0.01 },
                voiced: false,
            };
            self.at += BLOCK as u64;
            self.send(Event::Scored {
                block,
                began,
                muted: false,
            });
        }
    }
}

impl Driver for Room {
    type State = Visible;

    fn config() -> Config {
        Config {
            state: &["e"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        self.told.clear();
        switch!(step {
            init => *self = Room::new(),
            someoneSpeaks(blocks: u64) => self.hear(blocks, true),
            someoneIsSilent(blocks: u64) => self.hear(blocks, false),
            noSoundArrives(milliseconds: u64) => self.pass(milliseconds),
            smartTurnAnswers(question: Question, complete: bool) => {
                let score = if complete { 0.8 } else { 0.7 };
                self.send(Event::Answered(PauseId(question.pause), self.now, Ok(score)));
            },
            userChangesService(cloud: bool, judged: bool) => {
                self.settings.cutting = Cutting::ForDelivery { cloud, smart_turn: judged };
                self.send(Event::Changed(self.settings));
            },
            soundIsLost => {
                self.send(Event::Interrupted(Interruption::Lost { samples: None }));
            },
        })
    }
}

#[quint_run(spec = "spec/cut.qnt", max_samples = 400, max_steps = 40)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn cuts_follow_the_spec() -> impl Driver {
    Room::new()
}

#[quint_run(
    spec = "spec/cut.qnt",
    step = "pausingStep",
    max_samples = 400,
    max_steps = 60
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn cuts_follow_the_spec_when_pauses_meet_answers() -> impl Driver {
    Room::new()
}
