use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use puripuly_base::{Failure, FailureCategory};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;
use tempfile::TempDir;

use crate::catalog::{Asset, Item, Kind, Model, Package, Source};
use crate::machine::{Effect, End, Event, Found, Job, Machine, Partial, Settled, Status};
use crate::place::{Move, Place, inspect, next_move};
use crate::receipt;

const PACKAGE: Package = Package::GemmaE4b;
const CONTENT: &str = "content";
const MODEL: Model = Model {
    id: PACKAGE_ID,
    kind: Kind::Translation { upstream: "up" },
    repo: "them/model",
    revision: "1",
    modelscope: None,
    files: &[Asset {
        path: "file",
        remote: "file",
        bytes: CONTENT.len() as u64,
        sha256: "ed7002b439e9ac845f22357d822bac1444730fbdb6016d3ec9432297b9ec9f73",
    }],
};
const PACKAGE_ID: &str = "model";

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct World {
    installed: String,
    staged: String,
    backup: String,
    doomed: bool,
    told: String,
}

struct Room {
    data: TempDir,
    place: Place,
    machine: Option<Machine>,
    discard: bool,
}

fn look(folder: &Path) -> String {
    let found = match inspect(folder, &MODEL) {
        _ if !folder.exists() => "none",
        Found::Whole => "whole",
        _ => "part",
    };
    found.to_owned()
}

impl State<Room> for World {
    fn from_driver(room: &Room) -> Result<Self> {
        let told = room.machine.as_ref().map_or("off", |machine| {
            match machine.snapshot().of(PACKAGE).status {
                Status::Unchecked => "unchecked",
                Status::Missing => "none",
                Status::Invalid => "part",
                Status::Installed => "whole",
                Status::Downloading { .. } => "downloading",
                Status::Deleting => "deleting",
                Status::Importing { .. } | Status::Preparing => "never",
            }
        });
        Ok(Self {
            installed: look(&room.place.installed()),
            staged: look(&room.place.staged()),
            backup: look(&room.place.backup()),
            doomed: room.doomed().exists(),
            told: told.to_owned(),
        })
    }
}

impl Room {
    fn new() -> Self {
        let data = tempfile::tempdir().expect("a folder for the test");
        let place = Place::new(data.path(), Item::Model(MODEL));
        fs::create_dir(place.root()).expect("the folder of the models");
        Self {
            data,
            place,
            machine: None,
            discard: false,
        }
    }

    fn doomed(&self) -> PathBuf {
        let token = "0123456789abcdef0123456789abcdef";
        self.data
            .path()
            .join(format!("models/{PACKAGE_ID}.deleting-{token}"))
    }

    fn send(&mut self, event: Event) -> Result<Vec<Effect>> {
        let machine = self.machine.as_mut().expect("the app runs");
        machine
            .accepts(&event)
            .map_err(|refusal| anyhow::anyhow!("{event:?} is refused: {refusal:?}"))?;
        let mut effects = machine.on_event(event);
        if let Some(index) = effects
            .iter()
            .position(|effect| matches!(effect, Effect::Check(_)))
        {
            effects.remove(index);
            effects.extend(self.send(Event::Checked(PACKAGE, self.place.inspect()))?);
        }
        for effect in &effects {
            if let Effect::Stop(_, partial) = effect {
                self.discard = *partial == Partial::Discard;
            }
        }
        if self.machine.as_ref().is_some_and(Machine::is_closed) {
            self.machine = None;
        }
        Ok(effects)
    }

    fn ends(&mut self, end: End) -> Result {
        let settles = matches!(end, End::Failed(_));
        let found = self.place.inspect();
        let effects = self.send(Event::Ended(PACKAGE, found, end))?;
        let settled = effects
            .iter()
            .any(|effect| matches!(effect, Effect::Settle(_, Settled::Failed(_))));
        anyhow::ensure!(settled == settles, "a failure is told to those who wait");
        Ok(())
    }

    fn write(&self, folder: &Path, content: &str) -> Result {
        fs::create_dir_all(folder)?;
        fs::write(folder.join("file"), content)?;
        Ok(())
    }
}

impl Driver for Room {
    type State = World;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = Room::new(),
            appStarts => {
                self.machine = Some(Machine::new([PACKAGE]));
                if self.doomed().exists() {
                    fs::remove_dir_all(self.doomed())?;
                }
            },
            startEnds => { self.send(Event::Checked(PACKAGE, self.place.inspect()))?; },
            filesMove => {
                let step = next_move(self.place.see()).expect("the spec has a move");
                self.place.carry_out(step)?;
            },
            someoneAsks => { self.send(Event::Obtain(PACKAGE))?; },
            partArrives => self.write(&self.place.staged(), "con")?,
            lastPartArrives => {
                self.write(&self.place.staged(), CONTENT)?;
                receipt::write(&self.place.staged(), &MODEL, Source::HuggingFace)?;
            },
            workSucceeds => self.ends(End::Whole)?,
            workFails => {
                let failure = Failure::new("test", "test", "test", FailureCategory::Unavailable);
                self.ends(End::Failed(Arc::new(failure)))?;
            },
            workStops => {
                if self.discard {
                    self.place.forget_staging();
                }
                self.ends(End::Stopped)?;
            },
            userCancels => { self.send(Event::Cancel(PACKAGE))?; },
            userDownloads => {
                let job = Job::Fetch { source: None };
                let effects = self.send(Event::Work(PACKAGE, job.clone()))?;
                anyhow::ensure!(effects == [Effect::Start(PACKAGE, job)]);
            },
            nobodyNeedsItNow(forever: bool) => {
                let event = if forever { Event::Abandon(PACKAGE) } else { Event::Pause(PACKAGE) };
                self.send(event)?;
            },
            userCloses => { self.send(Event::Close)?; },
            userDeletes => {
                let effects = self.send(Event::Delete(PACKAGE))?;
                anyhow::ensure!(effects == [Effect::AskRelease(PACKAGE)]);
            },
            modelIsReleased(free: bool) => {
                let failure = Failure::new("test", "test", "test", FailureCategory::Unavailable);
                let answer = if free { Ok(()) } else { Err(Arc::new(failure)) };
                let effects = self.send(Event::Released(PACKAGE, answer))?;
                anyhow::ensure!(effects.contains(&Effect::Remove(PACKAGE)) == free);
            },
            folderIsRemoved => fs::rename(self.place.installed(), self.doomed())?,
            removalEnds => {
                self.place.delete()?;
                if self.doomed().exists() {
                    fs::remove_dir_all(self.doomed())?;
                }
                self.send(Event::Removed(PACKAGE, self.place.inspect(), Ok(())))?;
            },
            userLooksAgain => { self.send(Event::Refresh)?; },
            filesAreHurt => self.write(&self.place.installed(), "hurt")?,
            stagingIsHurt => self.write(&self.place.staged(), "hurt")?,
            processDies(halved: bool) => {
                self.machine = None;
                if halved && next_move(self.place.see()) == Some(Move::DropBackup) {
                    self.write(&self.place.backup(), "half")?;
                }
            },
        })
    }
}

#[quint_run(
    spec = "spec/installs.qnt",
    main = "installs",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn installs_follow_the_spec() -> impl Driver {
    Room::new()
}

#[quint_run(
    spec = "spec/installs.qnt",
    main = "installs",
    step = "downloadStep",
    max_samples = 300,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn downloads_in_a_dying_app_follow_the_spec() -> impl Driver {
    Room::new()
}
