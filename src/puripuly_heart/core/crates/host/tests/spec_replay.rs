use std::collections::BTreeMap;

use puripuly_base::Time;
use puripuly_host::Refusal;
use puripuly_host::attendance::{Attendance, ClientId, Effect, Event, Parting, Via};
use puripuly_host::ownership::{Found, Launching, Next, Phase};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

const TICK_MS: u64 = 3_000;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Shown {
    mode: String,
    phase: String,
    ending: String,
    talk: bool,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Visible {
    cores: BTreeMap<i64, Shown>,
    pipe: i64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Standing {
    Creating,
    Asking,
    Owner(Phase),
    Relay(i64),
    Refused(Refusal),
    Gone,
}

struct Core {
    attended: bool,
    launching: Launching,
    attendance: Attendance,
    standing: Standing,
    waiting: Vec<Event>,
    window: bool,
    greeted: bool,
    talk: bool,
    ending: &'static str,
}

#[derive(Default)]
struct World {
    now: Time,
    cores: BTreeMap<i64, Core>,
    pipe: i64,
}

impl State<World> for Visible {
    fn from_driver(world: &World) -> Result<Self> {
        let shown = |core: &Core| {
            let mode = match core.standing {
                Standing::Creating => "creating",
                Standing::Asking => "asking",
                Standing::Owner(_) => "owner",
                Standing::Relay(_) => "relay",
                Standing::Refused(Refusal::Busy) => "busy",
                Standing::Refused(_) => "already",
                Standing::Gone => "gone",
            };
            let phase = match core.standing {
                Standing::Owner(Phase::Starting) => "starting",
                Standing::Owner(Phase::Serving) => "serving",
                Standing::Owner(Phase::Closing) => "closing",
                _ => "",
            };
            Shown {
                mode: mode.to_owned(),
                phase: phase.to_owned(),
                ending: core.ending.to_owned(),
                talk: core.talk,
            }
        };
        let cores = world
            .cores
            .iter()
            .map(|(id, core)| (*id, shown(core)))
            .collect();
        Ok(Self {
            cores,
            pipe: world.pipe,
        })
    }
}

impl World {
    fn core(&mut self, id: i64) -> &mut Core {
        self.cores
            .get_mut(&id)
            .expect("the model only names started cores")
    }

    fn start(&mut self, attended: bool) -> i64 {
        let id = self.cores.len() as i64 + 1;
        let core = Core {
            attended,
            launching: Launching::new(attended, self.now),
            attendance: Attendance::new(attended, self.now),
            standing: Standing::Creating,
            waiting: Vec::new(),
            window: attended,
            greeted: false,
            talk: false,
            ending: "",
        };
        self.cores.insert(id, core);
        id
    }

    fn found(&mut self, id: i64, found: Found) {
        let (now, owner) = (self.now, self.pipe);
        let core = self.core(id);
        core.standing = match core.launching.on_event(now, found) {
            Next::Create => Standing::Creating,
            Next::Ask => Standing::Asking,
            Next::Own => Standing::Owner(Phase::Starting),
            Next::Relay if core.window => Standing::Relay(owner),
            Next::Relay => Standing::Gone,
            Next::Refuse(refusal) => Standing::Refused(refusal),
        };
        if found == Found::Created {
            self.pipe = id;
        }
    }

    fn create(&mut self, id: i64) {
        self.found(
            id,
            if self.pipe == 0 {
                Found::Created
            } else {
                Found::Taken
            },
        );
    }

    fn ask(&mut self, id: i64) {
        let found = match self.cores.get(&self.pipe).map(|owner| owner.standing) {
            Some(Standing::Owner(phase)) => Found::Owner(phase),
            _ => Found::Gone,
        };
        self.found(id, found);
    }

    fn ready(&mut self, id: i64) {
        let now = self.now;
        let core = self.core(id);
        core.standing = Standing::Owner(Phase::Serving);
        core.attendance = Attendance::new(core.attended, now);
        for event in std::mem::take(&mut core.waiting) {
            self.tell(id, event);
        }
    }

    fn tell(&mut self, id: i64, event: Event) {
        let now = self.now;
        let core = self.core(id);
        match core.standing {
            Standing::Creating | Standing::Asking | Standing::Owner(Phase::Starting) => {
                core.waiting.push(event);
            }
            Standing::Owner(Phase::Serving) => match core.attendance.on_event(now, event) {
                Some(Effect::StopListening) => core.talk = false,
                Some(Effect::StopCore(_)) => {
                    core.talk = false;
                    core.ending = "asked";
                }
                None => {}
            },
            _ => {}
        }
    }

    fn owner_of(&mut self, id: i64) -> i64 {
        match self.core(id).standing {
            Standing::Relay(owner) => owner,
            _ => id,
        }
    }

    fn hello(&mut self, id: i64) {
        let owner = self.owner_of(id);
        self.core(id).greeted = true;
        let via = if owner == id { Via::Input } else { Via::Pipe };
        let client = ClientId(id as u64);
        self.tell(
            owner,
            Event::Joined {
                client,
                via,
                attends: true,
            },
        );
    }

    fn window_ends(&mut self, id: i64, parting: Parting) {
        let owner = self.owner_of(id);
        let core = self.core(id);
        core.window = false;
        let left = Event::Left {
            client: ClientId(id as u64),
            parting,
        };
        let greeted = std::mem::take(&mut core.greeted);
        if owner != id {
            core.standing = Standing::Gone;
        } else if parting == Parting::Lost {
            self.tell(id, Event::InputClosed);
        }
        if greeted {
            self.tell(owner, left);
        }
        if owner == id && parting == Parting::Farewell {
            self.tell(id, Event::InputClosed);
        }
    }

    fn ends(&mut self, id: i64) {
        let core = self.core(id);
        core.standing = Standing::Gone;
        core.talk = false;
        core.ending = "";
        if self.pipe == id {
            self.pipe = 0;
        }
    }

    fn pass(&mut self) {
        self.now = self.now.after(TICK_MS);
        let now = self.now;
        let due = |core: &Core| core.attendance.next_wake().is_some_and(|at| at <= now);
        let due: Vec<_> = self
            .cores
            .iter()
            .filter(|(_, core)| due(core))
            .map(|(id, _)| *id)
            .collect();
        for id in due {
            self.tell(id, Event::Tick);
        }
    }
}

impl Driver for World {
    type State = Visible;

    fn config() -> Config {
        Config {
            state: &["four::ownership::w"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = World::default(),
            alreadyShared(attended: bool) => {
                *self = World::default();
                let owner = self.start(attended);
                self.create(owner);
                self.ready(owner);
                let relay = self.start(true);
                self.create(relay);
                self.ask(relay);
            },
            coreStarts(attended: bool) => {
                self.start(attended);
            },
            coreCreates(id: i64) => self.create(id),
            coreAsks(id: i64) => self.ask(id),
            coreIsReady(id: i64) => self.ready(id),
            settingsAreUnreadable(id: i64) => self.ends(id),
            windowSaysHello(id: i64) => self.hello(id),
            farewell(id: i64) => self.window_ends(id, Parting::Farewell),
            windowVanishes(id: i64) => self.window_ends(id, Parting::Lost),
            relayBreaks(id: i64) => self.window_ends(id, Parting::Lost),
            relayNoticesTheEnd(id: i64) => self.ends(id),
            coreIsKilled(id: i64) => self.ends(id),
            windowsAsksToEnd(id: i64) => self.tell(id, Event::AskedToEnd),
            coreStopsAccepting(id: i64) => {
                self.core(id).standing = Standing::Owner(Phase::Closing);
            },
            coreDrains(id: i64) => self.core(id).ending = "draining",
            coreFinishes(id: i64) => self.ends(id),
            userTalks(id: i64) => self.core(id).talk = true,
            timePasses => self.pass(),
        })
    }
}

#[quint_run(
    spec = "spec/ownership.qnt",
    main = "four",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::default()
}

#[quint_run(
    spec = "spec/ownership.qnt",
    main = "four",
    init = "alreadyShared",
    step = "windowsStep",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_with_shared_cores() -> impl Driver {
    World::default()
}

#[quint_run(
    spec = "spec/ownership.qnt",
    main = "four",
    init = "alreadyShared",
    step = "quietStep",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_over_long_waits() -> impl Driver {
    World::default()
}
