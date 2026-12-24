use std::collections::BTreeSet;

use puripuly_audio::Format;
use puripuly_audio::microphone::opener::{Call, Effect, Event, Opener};
use puripuly_audio::microphone::{Choice, Ending, Endpoint, Listing, Stage, Step as OpenStep, Way};
use puripuly_base::Time;
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const FORMAT: Format = Format {
    rate: 48_000,
    channels: 1,
};

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
struct Order {
    what: String,
    device: String,
    way: String,
}

#[derive(Debug, Deserialize)]
struct Hung {
    device: String,
    way: String,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    stage: String,
    device: String,
    way: String,
    orders: Vec<Order>,
}

#[derive(Default)]
struct House {
    now: Time,
    opener: Opener,
    present: BTreeSet<String>,
    default: String,
    device: String,
    way: String,
    orders: Vec<Order>,
    probed: Option<Call>,
}

impl State<House> for Told {
    fn from_driver(house: &House) -> Result<Self> {
        let stage = match house.opener.status().stage {
            Stage::Off => "off",
            Stage::Opening => "opening",
            Stage::Open => "open",
            Stage::Lost => "lost",
            Stage::Failed => "failed",
        };
        Ok(Self {
            stage: stage.to_owned(),
            device: house.device.clone(),
            way: house.way.clone(),
            orders: house.orders.clone(),
        })
    }
}

impl House {
    fn new(present: BTreeSet<String>) -> Self {
        let mut house = Self {
            present,
            ..Self::default()
        };
        house.choose_default();
        house
    }

    fn choose_default(&mut self) {
        if !self.present.contains(&self.default) {
            self.default = ["other", "saved"]
                .into_iter()
                .find(|device| self.present.contains(*device))
                .unwrap_or_default()
                .to_owned();
        }
    }

    fn listing(&self) -> Listing {
        Listing {
            endpoints: self
                .present
                .iter()
                .map(|name| Endpoint {
                    id: name.as_str().into(),
                    name: name.as_str().into(),
                    label: "".into(),
                    adapter: "".into(),
                    own: None,
                })
                .collect(),
            default: (!self.default.is_empty()).then(|| self.default.as_str().into()),
            ..Listing::default()
        }
    }

    fn send(&mut self, event: Event) {
        self.orders.clear();
        self.happens(event);
    }

    fn happens(&mut self, event: Event) {
        for effect in self.opener.on_event(self.now, event) {
            let what = match effect {
                Effect::Look => "look",
                Effect::Open { device, way } => {
                    self.device = device.name.to_string();
                    self.way = way.as_str().to_owned();
                    self.orders.push(Order {
                        what: "open".to_owned(),
                        device: self.device.clone(),
                        way: self.way.clone(),
                    });
                    continue;
                }
                Effect::Close => "close",
                Effect::Abandon => {
                    self.stream_gone();
                    "abandon"
                }
                Effect::Probe { device, way } => {
                    self.probed = Some(Call {
                        device: device.id,
                        way,
                    });
                    self.orders.push(Order {
                        what: "probe".to_owned(),
                        device: device.name.to_string(),
                        way: way.as_str().to_owned(),
                    });
                    continue;
                }
                Effect::Stalled => "stalled",
                Effect::NothingOpened { more: true } => "nothing yet",
                Effect::NothingOpened { more: false } => "nothing",
                Effect::Failed => "failed",
                Effect::Tried(_) | Effect::OnlyZeros(_) | Effect::Forget(_) => continue,
            };
            self.orders.push(Order {
                what: what.to_owned(),
                ..Order::default()
            });
        }
    }

    fn stream_gone(&mut self) {
        self.device.clear();
        self.way.clear();
    }

    fn want(&mut self, choice: &str) {
        let choice = match choice {
            "saved" => Choice::saved("Windows WASAPI", "saved"),
            _ => Choice::saved("MME", ""),
        };
        self.send(Event::Wanted(Some(choice)));
    }

    fn pass(&mut self, milliseconds: u64, talking: bool) {
        self.orders.clear();
        let until = self.now.after(milliseconds);
        while let Some(wake) = self.opener.next_wake().filter(|wake| *wake <= until) {
            self.now = wake;
            if talking {
                self.happens(Event::HeardUntil(wake));
            }
            self.happens(Event::Tick);
        }
        self.now = until;
        if talking {
            self.happens(Event::HeardUntil(until));
        }
        self.happens(Event::Tick);
    }
}

impl Driver for House {
    type State = Told;

    fn config() -> Config {
        Config {
            state: &["real::microphone::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(there: BTreeSet<String>) => *self = House::new(there),
            userWants(choice: String) => self.want(&choice),
            userStops => self.send(Event::Wanted(None)),
            windowsAnswers => self.send(Event::Listed(Some(self.listing()))),
            windowsGivesNoList => self.send(Event::Listed(None)),
            deviceAppears(device: String) => {
                self.present.insert(device.clone());
                if self.default.is_empty() {
                    self.default = device;
                }
                self.send(Event::DevicesChanged);
            },
            deviceGoes(device: String) => {
                self.present.remove(&device);
                self.choose_default();
                self.send(Event::DevicesChanged);
            },
            defaultMoves(device: String) => {
                self.default = device;
                self.send(Event::DevicesChanged);
            },
            callReturns => self.send(Event::Opened(FORMAT)),
            soundArrives => self.send(Event::Sound),
            streamEnds => {
                self.stream_gone();
                self.send(Event::Ended(Ending { step: OpenStep::Read, code: 1 }));
            },
            soundGoesOn => self.send(Event::HeardUntil(self.now)),
            streamBreaks => self.send(Event::Broke(Ending { step: OpenStep::Read, code: 1 })),
            probeAnswers(works: bool) => {
                let call = self.probed.take().expect("a probe to answer");
                self.send(Event::Returned { call, works });
            },
            hungCallReturns(call: Hung) => {
                let way = Way::parse(&call.way).expect("a way");
                let call = Call { device: call.device.as_str().into(), way };
                self.send(Event::Returned { call, works: false });
            },
            timePasses(milliseconds: u64) => self.pass(milliseconds, false),
            talksOn(milliseconds: u64) => self.pass(milliseconds, true),
        })
    }
}

#[quint_run(
    spec = "spec/microphone.qnt",
    main = "real",
    max_samples = 600,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_microphone_follows_the_spec() -> impl Driver {
    House::default()
}

#[quint_run(
    spec = "spec/microphone.qnt",
    main = "real",
    step = "talkingStep",
    max_samples = 600,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_microphone_follows_the_spec_while_talking() -> impl Driver {
    House::default()
}

#[quint_run(
    spec = "spec/microphone.qnt",
    main = "real",
    step = "returningStep",
    max_samples = 600,
    max_steps = 60
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_microphone_follows_the_spec_while_it_returns() -> impl Driver {
    House::default()
}
