use std::collections::BTreeSet;
use std::sync::Arc;

use puripuly_base::Time;
use puripuly_gemma::machine::{
    Effect, Event, Examined, Job, JobId, Machine, Progress, SLOTS, SlotId, Wanted, Work,
};
use puripuly_gemma::slot::{Heard, Task, View};
use puripuly_gemma::{Model, Prefix, Route, Selection, Trouble};
use puripuly_models::Package;
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Seen {
    phase: String,
    wakes: i64,
    preparing: bool,
    serves: bool,
    owed: BTreeSet<JobId>,
    told: BTreeSet<(String, i64)>,
}

struct Room {
    now: Time,
    machine: Machine,
    numbered: JobId,
    chosen: u64,
    owed: BTreeSet<JobId>,
    talks: [Option<Task>; SLOTS],
    told: BTreeSet<(String, i64)>,
}

impl State<Room> for Seen {
    fn from_driver(room: &Room) -> Result<Self> {
        let phase = match room.machine.progress() {
            Progress::Off => "off",
            Progress::Getting(Work::Model) => "model",
            Progress::Getting(_) => "gpu",
            Progress::Starting => "starting",
            Progress::Up => "up",
            Progress::Stopping => "stopping",
        };
        let wake = room.machine.next_wake();
        Ok(Self {
            phase: phase.to_owned(),
            wakes: wake.map_or(-1, |wake| wake.since(room.now) as i64),
            preparing: room.machine.is_preparing(),
            serves: room.machine.serves().is_some(),
            owed: room.owed.clone(),
            told: room.told.clone(),
        })
    }
}

fn selection(model: u64) -> Selection {
    Selection::gpu([Model::E4b, Model::Moe26b][model as usize], "auto")
}

fn number(package: Package) -> i64 {
    i64::from(package == Package::Gemma26b)
}

fn prefix(who: u64) -> Arc<Prefix> {
    Arc::new(Prefix {
        source: "ko".into(),
        target: "en".into(),
        system: who.to_string().into(),
    })
}

impl Room {
    fn new() -> Self {
        Self {
            now: Time::ZERO,
            machine: Machine::default(),
            numbered: 0,
            chosen: 0,
            owed: BTreeSet::new(),
            talks: [None, None, None],
            told: BTreeSet::new(),
        }
    }

    fn send(&mut self, event: Event) {
        self.told.clear();
        for effect in self.machine.on_event(self.now, event) {
            let (what, whom) = match effect {
                Effect::Fetch { model, .. } => ("fetch", number(model.package())),
                Effect::Examine => ("examine", -1),
                Effect::FetchCuda { .. } => ("fetch cuda", -1),
                Effect::DropWork { download, for_good } => {
                    if let Some(package) = download {
                        let partial = if for_good { "discard" } else { "keep" };
                        self.told.insert((partial.to_owned(), number(package)));
                    }
                    ("drop work", -1)
                }
                Effect::Start(route) => ("start", i64::from(route != Route::Cpu)),
                Effect::Kill => ("kill", -1),
                Effect::Do(slot, task) => {
                    let what = match &task {
                        Task::Restore(_) => "restoring",
                        Task::Prime(_) => "priming",
                        Task::Save(_) => "saving",
                        Task::Template(_) => "templating",
                        Task::Complete(_) => "answering",
                    };
                    self.talks[slot] = Some(task);
                    (what, slot as i64)
                }
                Effect::HangUp(slot) => ("hang up", slot as i64),
                Effect::Look(slot) => ("look", slot as i64),
                Effect::Answer(job, answer) => {
                    assert!(self.owed.remove(&job), "{job} was answered twice");
                    let what = if answer.is_ok() { "answered" } else { "failed" };
                    (what, job as i64)
                }
                Effect::Prepared(Ok(())) => ("prepared", -1),
                Effect::Prepared(Err(Trouble::Superseded)) => ("superseded", -1),
                Effect::Prepared(Err(_)) => ("not prepared", -1),
                Effect::Vacated(package, free) => {
                    (if free { "free" } else { "in use" }, number(package))
                }
                Effect::Recovered { .. } => continue,
            };
            self.told.insert((what.to_owned(), whom));
        }
    }

    fn answer(&mut self, slot: SlotId, how: &str) {
        let task = self.talks[slot].take().expect("a task");
        let trouble = Trouble::Status(500);
        let heard = match (how, task) {
            ("done", Task::Complete(_)) => Heard::Answered(Ok(Arc::default())),
            ("done", _) => Heard::Done,
            ("refused", Task::Restore(_)) => Heard::Absent,
            ("refused", _) => Heard::Refused(trouble),
            _ => Heard::Lost(trouble),
        };
        self.send(Event::Heard(slot, heard));
    }

    fn show(&mut self, slot: SlotId, view: &str) {
        let task = Some(slot as i64);
        let view = match view {
            "busy" => View::Busy { task },
            "idle" => View::Idle { task },
            _ => View::Unreadable,
        };
        self.send(Event::Seen(slot, view));
    }
}

impl Driver for Room {
    type State = Seen;

    fn config() -> Config {
        Config {
            state: &["real::gemma::seen"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = Room::new(),
            userPrepares(who: u64, model: u64) => {
                self.chosen = model;
                self.send(Event::Want(Wanted {
                    selection: selection(model),
                    prefix: prefix(who),
                    download: true,
                }));
            },
            userStops(waits: bool) => self.send(Event::Unwant { linger: waits }),
            userCancels => self.send(Event::Cancel),
            userDeletes(model: u64) => self.send(Event::Vacate(selection(model).model().package())),
            sentenceEnds(who: u64) => {
                let id = self.numbered;
                self.numbered += 1;
                self.owed.insert(id);
                self.send(Event::Ask(Job {
                    id,
                    selection: selection(self.chosen),
                    prefix: prefix(who),
                    preview: false,
                }));
            },
            requestIsDropped(id: u64) => {
                self.owed.remove(&id);
                self.send(Event::Withdraw(id));
            },
            filesCome(good: bool) => {
                let examining = self.machine.progress() == Progress::Getting(Work::Gpu);
                self.send(match (examining, good) {
                    (false, true) => Event::Fetched(Ok(())),
                    (false, false) => Event::Fetched(Err(Trouble::NotReady)),
                    (true, true) => Event::Examined(Ok(Examined::VulkanOnly)),
                    (true, false) => Event::Examined(Err(Trouble::UnknownGpu)),
                });
            },
            serverStarts => self.send(Event::Started),
            serverDies => self.send(Event::Gone(Trouble::Exited(None))),
            serverTakes => self.told.clear(),
            serverLeaves => self.told.clear(),
            serverAnswers(at: SlotId, how: String) => self.answer(at, &how),
            serverWorks(at: SlotId) => self.answer(at, "done"),
            answerIsRefused(at: SlotId) => self.answer(at, "refused"),
            serverShows(at: SlotId, view: String) => self.show(at, &view),
            serverShowsWell(at: SlotId, view: String) => self.show(at, &view),
            timePasses(most: u64) => {
                let wake = self.machine.next_wake().map_or(u64::MAX, |wake| wake.since(self.now));
                self.now = self.now.after(wake.min(most));
                self.send(Event::Tick);
            },
        })
    }
}

#[quint_run(
    spec = "spec/gemma.qnt",
    main = "real",
    max_samples = 400,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_server_follows_the_spec() -> impl Driver {
    Room::new()
}

#[quint_run(
    spec = "spec/gemma.qnt",
    main = "real",
    step = "busyStep",
    max_samples = 400,
    max_steps = 60
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_server_follows_the_spec_when_both_channels_talk() -> impl Driver {
    Room::new()
}
