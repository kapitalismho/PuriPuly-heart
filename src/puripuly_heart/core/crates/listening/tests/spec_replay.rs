use std::collections::BTreeSet;
use std::sync::Arc;

use common::{Hears, failure, plan};
use puripuly_base::{Channel, Time};
use puripuly_listening::callers::Callers;
use puripuly_listening::machine::{Effect, Event, Machine, Standing};
use puripuly_listening::{Phase, Plan, Source, Waiting};
use puripuly_recognition::Stop;
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

mod common;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    wanted: bool,
    phase: String,
    orders: Vec<String>,
    waits: BTreeSet<String>,
}

struct Switch {
    now: Time,
    machine: Machine,
    plans: Vec<Arc<Plan>>,
    number: u64,
    orders: Vec<String>,
    callers: Callers<&'static str>,
    waits: Vec<&'static str>,
}

impl State<Switch> for Told {
    fn from_driver(switch: &Switch) -> Result<Self> {
        let state = switch.machine.state();
        let phase = match state.phase {
            Phase::Off => "off",
            Phase::Starting(Waiting::Model) => "model",
            Phase::Starting(Waiting::Recognition) => "recognition",
            Phase::Starting(Waiting::Sound) => "sound",
            Phase::On => "on",
            Phase::Stopping => "stopping",
            Phase::Failed => "failed",
        };
        Ok(Self {
            wanted: state.wanted,
            phase: phase.to_owned(),
            orders: switch.orders.clone(),
            waits: switch.waits.iter().map(|who| (*who).to_owned()).collect(),
        })
    }
}

impl Switch {
    fn new(channel: Channel) -> Self {
        let plans: Vec<_> = [
            (Hears::Cloud, "A"),
            (Hears::Local, "A"),
            (Hears::Voice, "A"),
            (Hears::Cloud, "B"),
            (Hears::Local, "B"),
            (Hears::Keyless, "A"),
        ]
        .into_iter()
        .map(|(hears, place)| {
            let mut plan = Plan::clone(&plan(channel, hears, 0.5, place));
            if channel == Channel::Own && place == "B" {
                plan.source = Source::PcSound {
                    target: puripuly_settings::CaptureTarget::NamedOutput(place.to_owned()),
                    output_device: String::new(),
                };
            }
            Arc::new(plan)
        })
        .collect();
        let mut machine = Machine::new(channel);
        machine.on_event(Time::ZERO, Event::Planned(plans[0].clone()));
        Self {
            now: Time::ZERO,
            machine,
            plans,
            number: 0,
            orders: Vec::new(),
            callers: Callers::default(),
            waits: Vec::new(),
        }
    }

    fn ask(&mut self, who: &'static str, event: Event) {
        let overtaken = self.callers.overtaken(&self.machine, &event);
        self.answered(overtaken);
        self.callers.join(&self.machine, &event, who);
        self.waits.push(who);
        self.send(event);
    }

    fn answered(&mut self, callers: Vec<&'static str>) {
        for who in callers {
            let place = self.waits.iter().position(|waits| *waits == who);
            self.waits
                .swap_remove(place.expect("nobody is answered twice"));
        }
    }

    fn send(&mut self, event: Event) {
        self.orders.clear();
        for effect in self.machine.on_event(self.now, event) {
            let order = match effect {
                Effect::Obtain(_) => "obtain",
                Effect::LeaveModels => "leave models",
                Effect::Serve { number, .. } => {
                    self.number = number;
                    "serve"
                }
                Effect::Release(Stop::Now) => "release now",
                Effect::Release(Stop::WhenFinished) => "release when finished",
                Effect::Open(_) => "open",
                Effect::LeaveSound => "leave sound",
                Effect::Listen { .. } => "listen",
                Effect::Change(_) => "change",
                Effect::StopEar => "stop ear",
                Effect::LeaveEar => "leave ear",
                Effect::Report(_) => "report",
                Effect::Alert(_) => "alert",
            };
            self.orders.push(order.to_owned());
        }
        let answered = self.callers.answered(&self.machine);
        self.answered(answered);
    }

    fn service(&mut self, standing: Standing, trouble: Option<&str>) {
        self.send(Event::Service {
            number: self.number,
            standing,
            failure: trouble.map(failure),
        });
    }

    fn walk(&mut self, step: &Step) -> Result {
        let answer = |good: bool| if good { Ok(()) } else { Err(failure("trial")) };
        switch!(step {
            init => {},
            userSwitches(on: bool) => self.ask(if on { "on" } else { "off" }, Event::Switch(on)),
            switchedOn => self.ask("on", Event::Switch(true)),
            userRetries => self.ask("on", Event::Retry),
            settingsChange(plan: usize) => {
                let plan = self.plans[plan].clone();
                self.ask("plan", Event::Planned(plan));
            },
            modelArrives(good: bool) => self.send(Event::Obtained(answer(good))),
            goodModel => self.send(Event::Obtained(Ok(()))),
            soundOpens(good: bool) => self.send(Event::Opened(answer(good))),
            goodSound => self.send(Event::Opened(Ok(()))),
            serviceIsReady => self.service(Standing::Ready, None),
            serviceHasTrouble => self.service(Standing::Waiting, Some("stt.network")),
            serviceGivesUp(damaged: bool) => {
                self.service(Standing::GivenUp, Some(if damaged { "model_missing" } else { "stt.failed" }));
            },
            earEnds => self.send(Event::EarEnded(None)),
            earStops => self.send(Event::EarEnded(None)),
            timePasses(time: u64) => {
                self.now = self.now.after(time);
                self.send(Event::Tick);
            },
            waited => {
                self.now = self.machine.next_wake().unwrap_or(self.now.after(40_000)).min(self.now.after(40_000));
                self.send(Event::Tick);
            },
        })
    }
}

struct Talk(Switch);
struct Listen(Switch);

impl State<Talk> for Told {
    fn from_driver(talk: &Talk) -> Result<Self> {
        Self::from_driver(&talk.0)
    }
}

impl State<Listen> for Told {
    fn from_driver(listen: &Listen) -> Result<Self> {
        Self::from_driver(&listen.0)
    }
}

impl Driver for Talk {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["talk::listening::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        if step.action_taken == "init" {
            self.0 = Switch::new(Channel::Own);
        }
        self.0.walk(step)
    }
}

impl Driver for Listen {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["listen::listening::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        if step.action_taken == "init" {
            self.0 = Switch::new(Channel::Peer);
        }
        self.0.walk(step)
    }
}

#[quint_run(
    spec = "spec/listening.qnt",
    main = "talk",
    max_samples = 1500,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn talk_follows_the_spec() -> impl Driver {
    Talk(Switch::new(Channel::Own))
}

#[quint_run(
    spec = "spec/listening.qnt",
    main = "listen",
    max_samples = 1500,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn listen_follows_the_spec() -> impl Driver {
    Listen(Switch::new(Channel::Peer))
}

#[quint_run(
    spec = "spec/listening.qnt",
    main = "listen",
    step = "luckyStep",
    max_samples = 1500,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn listen_that_mostly_works_follows_the_spec() -> impl Driver {
    Listen(Switch::new(Channel::Peer))
}
