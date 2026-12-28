use std::collections::BTreeSet;
use std::sync::Arc;

use puripuly_base::voice::{VoiceEnd, Voiced};
use puripuly_base::{Channel, Time};
use puripuly_direct::Languages;
use puripuly_direct::machine::{Effect, Event, LaneId, Machine};
use puripuly_services::LiveNews as LaneNews;
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const SECOND: u64 = 1_000;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    connections: Vec<String>,
    writing: Vec<bool>,
    voice: String,
    happened: BTreeSet<String>,
}

#[derive(Default)]
struct Connection {
    lane: Option<LaneId>,
    state: &'static str,
    writing: bool,
}

struct Talk {
    now: Time,
    machine: Machine,
    connections: [Connection; 2],
    voice: &'static str,
    happened: BTreeSet<String>,
    keeps_up: bool,
}

impl State<Talk> for Told {
    fn from_driver(talk: &Talk) -> Result<Self> {
        Ok(Self {
            connections: talk
                .connections
                .iter()
                .map(|connection| connection.state.to_owned())
                .collect(),
            writing: talk
                .connections
                .iter()
                .map(|connection| connection.writing)
                .collect(),
            voice: talk.voice.to_owned(),
            happened: talk.happened.clone(),
        })
    }
}

impl Talk {
    fn new() -> Self {
        let languages = Languages {
            source: "ko".into(),
            targets: ["en".into(), "ja".into()].into(),
        };
        let nothing = || Connection {
            state: "none",
            ..Connection::default()
        };
        Self {
            now: Time::ZERO,
            machine: Machine::new(Channel::Own, languages),
            connections: [nothing(), nothing()],
            voice: "none",
            happened: BTreeSet::new(),
            keeps_up: false,
        }
    }

    fn send(&mut self, event: Event) {
        self.happened.clear();
        self.happens(event);
    }

    fn happens(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            self.carry_out(effect);
        }
    }

    fn place(target: &str) -> usize {
        usize::from(target == "ja")
    }

    fn connection(&mut self, lane: LaneId) -> &mut Connection {
        self.connections
            .iter_mut()
            .find(|connection| connection.lane == Some(lane))
            .unwrap()
    }

    fn carry_out(&mut self, effect: Effect) {
        match effect {
            Effect::Open { lane, target } => {
                let connection = &mut self.connections[Self::place(&target)];
                assert_eq!(connection.state, "none");
                *connection = Connection {
                    lane: Some(lane),
                    state: "opening",
                    writing: false,
                };
            }
            Effect::Send { lane, .. } => {
                let connection = self.connection(lane);
                assert!(connection.state == "open" && !connection.writing);
                connection.writing = true;
                if self.keeps_up {
                    self.written(lane);
                }
            }
            Effect::Close { lane } => {
                let connection = self.connection(lane);
                connection.state = "closing";
                connection.writing = false;
            }
            Effect::Failed { target, reason, .. } => {
                let names = ["first", "second"];
                self.happened.insert(names[Self::place(&target)].into());
                self.happened.insert(reason.as_str().into());
            }
            Effect::Working { .. } => {}
            Effect::Voiced(Voiced::Began { .. }) => {
                self.voice = "open";
                self.happened.insert("began".into());
            }
            Effect::Voiced(Voiced::Text { .. }) => self.voice = "shown",
            Effect::Voiced(Voiced::Ended { end, .. }) => {
                self.voice = "none";
                let end = match end {
                    VoiceEnd::Complete => "complete",
                    VoiceEnd::Nothing => "nothing",
                    VoiceEnd::Stopped => "stopped",
                };
                self.happened.insert(end.into());
            }
        }
    }

    fn sound(&mut self, level: f32) {
        self.send(Event::Sound {
            samples: Arc::from([level]),
            voiced: level > 0.1,
        });
    }

    fn news(&mut self, target: usize, news: LaneNews) {
        let connection = &mut self.connections[target - 1];
        let lane = connection.lane.unwrap();
        match news {
            LaneNews::Ready => connection.state = "open",
            LaneNews::Sent => connection.writing = false,
            LaneNews::Released(_) => {
                connection.state = "none";
                connection.writing = false;
            }
            _ => {}
        }
        self.send(Event::Lane { lane, news });
    }

    fn written(&mut self, lane: LaneId) {
        self.connection(lane).writing = false;
        let news = LaneNews::Sent;
        self.happens(Event::Lane { lane, news });
    }

    fn keep_up(&mut self, seconds: u64) {
        self.happened.clear();
        self.keeps_up = true;
        for index in 0..self.connections.len() {
            if self.connections[index].writing {
                self.written(self.connections[index].lane.unwrap());
            }
        }
        self.wait(seconds);
        self.keeps_up = false;
    }

    fn pass(&mut self, seconds: u64) {
        self.happened.clear();
        self.wait(seconds);
    }

    fn wait(&mut self, seconds: u64) {
        let until = self.now.after(seconds * SECOND);
        while let Some(wake) = self.machine.next_wake().filter(|wake| *wake <= until) {
            self.now = wake;
            self.happens(Event::Tick);
        }
        self.now = until;
    }
}

impl Driver for Talk {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["real::direct::told"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = Talk::new(),
            microphoneIsKnownToBeOpen => self.send(Event::Prepare),
            userSpeaks => self.sound(0.5),
            userFallsSilent => self.sound(0.01),
            mutedMicrophoneDelivers => self.sound(0.0),
            userMutes => self.send(Event::Paused),
            programStops => self.send(Event::Stop),
            serverIsReady(t: usize) => self.news(t, LaneNews::Ready),
            soundIsWritten(t: usize) => self.news(t, LaneNews::Sent),
            serverTranslates(t: usize) => {
                let text = if t == 1 { "Good." } else { "はい。" };
                self.news(t, LaneNews::Translation(text.into()));
            },
            serverMustGo(t: usize) => self.news(t, LaneNews::MustGo),
            sessionBreaks(t: usize) => self.news(t, LaneNews::Released(None)),
            sessionIsGone(t: usize) => self.news(t, LaneNews::Released(None)),
            timePasses(seconds: u64) => self.pass(seconds),
            serverKeepsUp(seconds: u64) => self.keep_up(seconds),
        })
    }
}

#[quint_run(
    spec = "spec/direct.qnt",
    main = "real",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn direct_voice_follows_the_spec() -> impl Driver {
    Talk::new()
}

#[quint_run(
    spec = "spec/direct.qnt",
    main = "real",
    step = "busyStep",
    max_samples = 400,
    max_steps = 60
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn busy_direct_voice_follows_the_spec() -> impl Driver {
    Talk::new()
}

#[quint_run(
    spec = "spec/direct.qnt",
    main = "real",
    step = "goodbyeStep",
    max_samples = 400,
    max_steps = 60
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn direct_voice_with_goodbyes_follows_the_spec() -> impl Driver {
    Talk::new()
}

#[quint_run(
    spec = "spec/direct.qnt",
    main = "real",
    step = "mutingStep",
    max_samples = 400,
    max_steps = 60
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn muted_direct_voice_follows_the_spec() -> impl Driver {
    Talk::new()
}
