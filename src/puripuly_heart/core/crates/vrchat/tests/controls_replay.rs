use std::collections::BTreeSet;

use puripuly_base::Time;
use puripuly_vrchat::machine::{ControlEvent, Controls};
use puripuly_vrchat::{
    AvatarState, Control, LanguageId, Parameter, PresetSlot, RecognizerId, Ticket, TranslatorId,
    Value, Wish,
};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const LANGUAGES: [&str; 3] = ["ar", "bg", "ca"];

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Command {
    ticket: u64,
    name: String,
    value: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Sent {
    name: String,
    value: i32,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Seen {
    asked: BTreeSet<Command>,
    sent: BTreeSet<Sent>,
}

struct World {
    now: Time,
    controls: Controls,
    ours: AvatarState,
    on: bool,
    broken: bool,
    asked: BTreeSet<Command>,
    sent: BTreeSet<Sent>,
}

impl State<World> for Seen {
    fn from_driver(world: &World) -> Result<Self> {
        Ok(Self {
            asked: world.asked.clone(),
            sent: world.sent.clone(),
        })
    }
}

fn control(name: &str, value: i32) -> Control {
    let (parameter, value) = match name {
        "talk" => (Parameter::Talk, Value::Bool(value == 1)),
        "mute" => (Parameter::MuteSync, Value::Bool(value == 1)),
        "language" => (Parameter::OwnSource, Value::Int(value)),
        _ => (Parameter::Preset, Value::Int(value)),
    };
    Control::new(parameter, value).unwrap()
}

fn command(Ticket(ticket): Ticket, wish: Wish) -> Command {
    let (name, value) = match wish {
        Wish::Talk(on) => ("talk", on.into()),
        Wish::MuteSync(on) => ("mute", on.into()),
        Wish::OwnSource(code) => {
            let id = LANGUAGES.iter().position(|language| *language == code);
            ("language", id.unwrap() as i32)
        }
        Wish::Preset(slot) => ("preset", slot.number().into()),
        other => panic!("{other:?} is not in the spec"),
    };
    Command {
        ticket,
        name: name.to_owned(),
        value,
    }
}

fn sent(parameter: Parameter, value: Value) -> Sent {
    let name = match parameter {
        Parameter::Talk => "talk",
        Parameter::MuteSync => "mute",
        Parameter::OwnSource => "language",
        Parameter::Preset => "preset",
        other => panic!("{other:?} never changes"),
    };
    let value = match value {
        Value::Bool(on) => on.into(),
        Value::Int(id) => id,
    };
    Sent {
        name: name.to_owned(),
        value,
    }
}

impl World {
    fn new() -> Self {
        let language = LanguageId::from_code(LANGUAGES[0]).unwrap();
        let recognizer = RecognizerId::from_name("soniox").unwrap();
        let ours = AvatarState {
            talk: false,
            listen: false,
            translation: false,
            captions: false,
            peer_source_auto: false,
            mute_sync: false,
            chatbox_source: false,
            own_source: language,
            own_second_source: None,
            own_target: language,
            own_second_target: None,
            peer_source: language,
            peer_target: language,
            own_recognizer: recognizer,
            peer_recognizer: recognizer,
            translator: TranslatorId::from_selection("local_llm", "local").unwrap(),
            preset: None,
        };
        let mut world = Self {
            now: Time::ZERO,
            controls: Controls::default(),
            ours,
            on: true,
            broken: false,
            asked: BTreeSet::new(),
            sent: BTreeSet::new(),
        };
        world.happens(ControlEvent::State(ours));
        world.happens(ControlEvent::Announced);
        world.quiet();
        world
    }

    fn quiet(&mut self) {
        self.asked.clear();
        self.sent.clear();
    }

    fn happens(&mut self, event: ControlEvent) {
        let wishes = self.controls.on_event(self.now, event);
        self.asked.extend(
            wishes
                .into_iter()
                .map(|(ticket, wish)| command(ticket, wish)),
        );
        self.publish();
    }

    fn publish(&mut self) {
        if !self.on || self.broken {
            return;
        }
        for (parameter, value) in self.controls.unpublished() {
            self.controls.published(parameter, value);
            if value != self.unmodelled(parameter) {
                self.sent.insert(sent(parameter, value));
            }
        }
    }

    fn unmodelled(&self, parameter: Parameter) -> Value {
        match parameter {
            Parameter::Talk | Parameter::MuteSync | Parameter::OwnSource | Parameter::Preset => {
                Value::Int(-1)
            }
            parameter => self.ours.value(parameter),
        }
    }

    fn set(&mut self, name: &str, value: i32) {
        match name {
            "talk" => self.ours.talk = value == 1,
            "mute" => self.ours.mute_sync = value == 1,
            "language" => {
                self.ours.own_source = LanguageId::from_code(LANGUAGES[value as usize]).unwrap();
            }
            _ => self.ours.preset = PresetSlot::from_number(value as u8),
        }
    }

    fn settle(&mut self, command: &Command, how: &str) {
        if how != "refused" {
            self.set(&command.name, command.value);
            if command.name == "preset" {
                self.set("language", command.value);
            }
            self.happens(ControlEvent::State(self.ours));
        }
        self.happens(ControlEvent::Decided {
            ticket: Ticket(command.ticket),
            applied: how == "applied",
        });
    }
}

impl Driver for World {
    type State = Seen;

    fn config() -> Config {
        Config {
            state: &["real::controls::c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        self.quiet();
        switch!(step {
            init => *self = World::new(),
            vrchatSends(name: String, value: i32) => if self.on {
                self.happens(ControlEvent::Received(control(&name, value)));
            },
            vrchatSendsNonsense => if self.on {
                self.happens(ControlEvent::Unreadable);
            },
            avatarChanges => if self.on {
                self.happens(ControlEvent::AvatarChanged);
            },
            avatarIsReady => self.happens(ControlEvent::Announced),
            windowSets(name: String, value: i32) => {
                self.set(&name, value);
                self.happens(ControlEvent::State(self.ours));
            },
            commandSettles(command: Command, how: String) => self.settle(&command, &how),
            networkChanges(broken: bool) => {
                self.broken = broken;
                self.publish();
            },
            userSwitches => {
                self.on = !self.on;
                self.happens(if self.on {
                    ControlEvent::AvatarChanged
                } else {
                    ControlEvent::SwitchedOff
                });
            },
            timePasses(milliseconds: u64) => self.now = self.now.after(milliseconds),
        })
    }
}

#[quint_run(
    spec = "spec/controls.qnt",
    main = "real",
    max_samples = 1000,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn controls_follow_the_spec() -> impl Driver {
    World::new()
}

#[quint_run(
    spec = "spec/controls.qnt",
    main = "real",
    step = "calmStep",
    max_samples = 1000,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn controls_follow_the_spec_when_only_avatars_change() -> impl Driver {
    World::new()
}
