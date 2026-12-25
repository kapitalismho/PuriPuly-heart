use puripuly_base::Time;
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

use crate::carrier::{Carrier, Do, Event, Heard};
use crate::helper::{Command, Event as Said, Reason};
use crate::wire::Key;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Ordered {
    op: String,
    link: u64,
    grant: u64,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    op: String,
    key: u8,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Seen {
    does: Vec<Ordered>,
    heard: Vec<Told>,
}

struct World {
    now: Time,
    carrier: Carrier,
    progress: u8,
    numbers: u64,
    links: Vec<(u64, u8)>,
    does: Vec<Do>,
    heard: Vec<Heard>,
}

fn ordered(order: &Do) -> Ordered {
    let (op, link, grant) = match order {
        Do::Start { new_key: true } => ("start", 0, 0),
        Do::Start { new_key: false } => ("restart", 0, 0),
        Do::Grant(grant) => ("grant", 0, *grant),
        Do::Revoke(grant) => ("revoke", 0, *grant),
        Do::Kill => ("kill", 0, 0),
        Do::Tell(Command::Topic(topic)) => ("topic", topic.map_or(0, |topic| topic[0].into()), 0),
        Do::Tell(Command::Retain { link, .. }) => ("retain", *link, 0),
        Do::Tell(Command::Drop { link }) => ("drop", *link, 0),
        Do::Tell(Command::Send { link, grant, .. }) => ("send", *link, grant.unwrap_or(0)),
        Do::Tell(Command::Stop) => ("stop", 0, 0),
    };
    Ordered {
        op: op.to_owned(),
        link,
        grant,
    }
}

fn told(heard: &Heard) -> Told {
    let (op, key) = match heard {
        Heard::Identified(_) => ("identified", 0),
        Heard::Connected(key, _) => ("connected", key.0[0]),
        Heard::Disconnected(key) => ("disconnected", key.0[0]),
        Heard::Frame(key, _) => ("frame", key.0[0]),
    };
    Told {
        op: op.to_owned(),
        key,
    }
}

impl State<World> for Seen {
    fn from_driver(world: &World) -> Result<Self> {
        Ok(Self {
            does: world.does.iter().map(ordered).collect(),
            heard: world.heard.iter().map(told).collect(),
        })
    }
}

impl World {
    fn new() -> Self {
        Self {
            now: Time(1_000),
            carrier: Carrier::new(),
            progress: 0,
            numbers: 0,
            links: Vec::new(),
            does: Vec::new(),
            heard: Vec::new(),
        }
    }

    fn says(&mut self, said: Said) {
        self.carrier.on_event(self.now, Event::Said(Some(said)));
    }

    fn goes_on(&mut self) {
        let said = match self.progress {
            0 => Said::Identity(Key([9; 32])),
            1 => Said::Bootstrapped,
            _ => Said::Listening,
        };
        self.progress += 1;
        self.says(said);
    }

    fn connects(&mut self, key: u8) {
        self.numbers += 1;
        self.links.push((self.numbers, key));
        self.says(Said::Connected {
            link: self.numbers,
            key: Key([key; 32]),
            handshake: Box::new([0; 64]),
        });
    }

    fn ends(&mut self) {
        self.links.clear();
        self.carrier.on_event(self.now, Event::Ended);
    }

    fn act(&mut self, step: &Step) -> Result {
        let now = self.now;
        switch!(step {
            init => *self = World::new(),
            isStarted => self.carrier.start(now),
            isStopped => self.carrier.stop(now),
            topicChanges(topic: u8) => {
                let topic = (topic > 0).then_some([topic; 32]);
                self.carrier.set_topic(now, topic);
            },
            scopeChanges(same_room: bool) => self.carrier.cut_off(now, same_room),
            oneIsRevoked(key: u8) => self.carrier.revoke(now, Key([key; 32])),
            frameIsSent(key: u8, secret: bool) => {
                self.carrier.send(now, Key([key; 32]), vec![1], secret);
            },
            helperGoesOn => self.goes_on(),
            helperConnects(key: u8) => self.connects(key),
            helperSends(index: usize) => self.says(Said::Sent { link: self.links[index].0 }),
            frameArrives(index: usize) => {
                let body = Vec::new();
                self.says(Said::Frame { link: self.links[index].0, body });
            },
            helperDisconnects(index: usize) => {
                let (link, _) = self.links.remove(index);
                self.says(Said::Disconnected { link });
            },
            helperComplains(why: String) => self.says(Said::Failed(if why == "denied" {
                Reason::AccessDenied
            } else {
                Reason::TopicFailed
            })),
            helperEnds => self.ends(),
            helperCrashes => self.ends(),
            networkChanges => self.carrier.on_event(now, Event::Rebind),
            timePasses(time: u64) => {
                self.now = now.after(time);
                self.carrier.tick(self.now);
            },
        })
    }

    fn observe(&mut self) {
        self.does = self.carrier.take();
        self.heard = std::iter::from_fn(|| self.carrier.next_heard()).collect();
        if self
            .does
            .iter()
            .any(|order| matches!(order, Do::Start { .. }))
        {
            self.progress = 0;
        }
        let gone =
            |order: &Do| matches!(order, Do::Start { .. } | Do::Kill | Do::Tell(Command::Stop));
        if self.does.iter().any(gone) {
            self.links.clear();
        }
    }
}

impl Driver for World {
    type State = Seen;

    fn config() -> Config {
        Config {
            state: &["real::carrier::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        self.act(step)?;
        self.observe();
        Ok(())
    }
}

#[quint_run(
    spec = "spec/carrier.qnt",
    main = "real",
    max_samples = 2000,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_carrier_follows_the_spec() -> impl Driver {
    World::new()
}

#[quint_run(
    spec = "spec/carrier.qnt",
    main = "real",
    step = "calmStep",
    max_samples = 2000,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_carrier_follows_the_spec_when_little_fails() -> impl Driver {
    World::new()
}

#[quint_run(
    spec = "spec/carrier.qnt",
    main = "real",
    step = "failingStep",
    max_samples = 1000,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_carrier_follows_the_spec_when_much_fails() -> impl Driver {
    World::new()
}
