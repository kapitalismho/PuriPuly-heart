use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use puripuly_base::Failure;

use crate::catalog::{Package, Source};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Found {
    #[default]
    Unchecked,
    Missing,
    Invalid,
    Whole,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Job {
    Fetch { source: Option<Source> },
    Import { folder: PathBuf },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    Percent(u8),
    Preparing,
}

#[derive(Clone, Debug, PartialEq)]
pub enum End {
    Whole,
    Stopped,
    Failed(Arc<Failure>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Obtain(Package),
    Work(Package, Job),
    Cancel(Package),
    Pause(Package),
    Abandon(Package),
    Delete(Package),
    Damaged(Package),
    Refresh,
    Checked(Package, Found),
    Progress(Package, Step),
    Ended(Package, Found, End),
    Released(Package, Result<(), Arc<Failure>>),
    Removed(Package, Found, Result<(), Arc<Failure>>),
    Close,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Check(Package),
    Start(Package, Job),
    Stop(Package, Partial),
    AskRelease(Package),
    Remove(Package),
    Settle(Package, Settled),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Partial {
    Keep,
    Discard,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Settled {
    Done,
    Cancelled,
    Failed(Arc<Failure>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Busy,
    NothingToCancel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Status {
    #[default]
    Unchecked,
    Missing,
    Invalid,
    Installed,
    Downloading {
        percent: u8,
    },
    Importing {
        percent: u8,
    },
    Preparing,
    Deleting,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub status: Status,
    pub failure: Option<Arc<Failure>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot(BTreeMap<Package, State>);

impl Snapshot {
    pub fn of(&self, package: Package) -> State {
        self.0.get(&package).cloned().unwrap_or_default()
    }

    pub fn iter(&self) -> impl Iterator<Item = (Package, &State)> {
        self.0.iter().map(|(package, state)| (*package, state))
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Doing {
    Nothing,
    Checking,
    Working {
        import: bool,
        step: Step,
        stopping: bool,
    },
    Asking,
    Removing,
}

#[derive(Clone, Debug, PartialEq)]
enum Next {
    Obtain,
    Work(Job),
    Delete,
}

#[derive(Clone, Debug, PartialEq)]
struct Item {
    found: Found,
    doubted: bool,
    failure: Option<Arc<Failure>>,
    doing: Doing,
    next: Option<Next>,
    by_user: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    items: BTreeMap<Package, Item>,
    queue: VecDeque<Package>,
    closing: bool,
}

impl Machine {
    pub fn new(packages: impl IntoIterator<Item = Package>) -> Self {
        let item = Item {
            found: Found::Unchecked,
            doubted: false,
            failure: None,
            doing: Doing::Checking,
            next: None,
            by_user: false,
        };
        Self {
            items: packages
                .into_iter()
                .map(|package| (package, item.clone()))
                .collect(),
            queue: VecDeque::new(),
            closing: false,
        }
    }

    pub fn accepts(&self, event: &Event) -> Result<(), Refusal> {
        let accepted = match event {
            Event::Obtain(package) => {
                let item = &self.items[package];
                !self.closing
                    && !matches!(item.doing, Doing::Asking | Doing::Removing)
                    && item.next != Some(Next::Delete)
            }
            Event::Work(package, _) | Event::Delete(package) => {
                let busy = self
                    .items
                    .iter()
                    .any(|(other, item)| other.shares_folder_with(*package) && item.busy());
                !self.closing && !busy
            }
            Event::Cancel(package) => {
                return if self.items[package].cancellable() {
                    Ok(())
                } else {
                    Err(Refusal::NothingToCancel)
                };
            }
            _ => true,
        };
        accepted.then_some(()).ok_or(Refusal::Busy)
    }

    pub fn on_event(&mut self, event: Event) -> Vec<Effect> {
        let mut effects = Vec::new();
        match event {
            Event::Obtain(package) => {
                let item = self.item(package);
                let joins = matches!(
                    item.doing,
                    Doing::Working {
                        stopping: false,
                        ..
                    }
                );
                if !joins && item.next.is_none() {
                    item.next = Some(Next::Obtain);
                    item.by_user = false;
                }
            }
            Event::Work(package, job) => {
                let item = self.item(package);
                item.failure = None;
                item.next = Some(Next::Work(job));
                item.by_user = true;
                self.queue.push_back(package);
            }
            Event::Delete(package) => {
                let item = self.item(package);
                item.failure = None;
                item.next = Some(Next::Delete);
                self.queue.push_back(package);
            }
            Event::Cancel(package) => self.cancel(package, Partial::Discard, &mut effects),
            Event::Pause(package) => self.let_go(package, Partial::Keep, &mut effects),
            Event::Abandon(package) => self.let_go(package, Partial::Discard, &mut effects),
            Event::Damaged(package) => {
                let item = self.item(package);
                if item.found == Found::Whole {
                    item.found = Found::Invalid;
                    item.doubted = true;
                }
            }
            Event::Refresh => {
                for (package, item) in &mut self.items {
                    if item.doing == Doing::Nothing && item.next.is_none() {
                        item.doing = Doing::Checking;
                        effects.push(Effect::Check(*package));
                    }
                }
            }
            Event::Checked(package, found) => self.checked(package, found, &mut effects),
            Event::Progress(package, now) => {
                if let Doing::Working { step, .. } = &mut self.item(package).doing {
                    *step = now;
                }
            }
            Event::Ended(package, found, end) => self.ended(package, found, end, &mut effects),
            Event::Released(package, answer) => {
                let item = self.item(package);
                if item.doing == Doing::Asking {
                    match answer {
                        Ok(()) => {
                            item.doing = Doing::Removing;
                            effects.push(Effect::Remove(package));
                        }
                        Err(failure) => {
                            item.doing = Doing::Nothing;
                            item.failure = Some(failure.clone());
                            effects.push(Effect::Settle(package, Settled::Failed(failure)));
                        }
                    }
                }
            }
            Event::Removed(package, found, result) => {
                let item = self.item(package);
                item.doing = Doing::Nothing;
                item.found = found;
                item.doubted = false;
                item.failure = result.clone().err();
                effects.push(Effect::Settle(
                    package,
                    result.map_or_else(Settled::Failed, |()| Settled::Done),
                ));
            }
            Event::Close => {
                self.closing = true;
                let packages: Vec<_> = self.items.keys().copied().collect();
                for package in packages {
                    self.cancel(package, Partial::Keep, &mut effects);
                }
            }
        }
        self.go_on(&mut effects);
        effects
    }

    pub fn snapshot(&self) -> Snapshot {
        let state = |item: &Item| State {
            status: item.status(),
            failure: item.failure.clone(),
        };
        Snapshot(
            self.items
                .iter()
                .map(|(package, item)| (*package, state(item)))
                .collect(),
        )
    }

    pub(crate) fn checking(&self) -> bool {
        self.items
            .values()
            .any(|item| item.doing == Doing::Checking)
    }

    pub fn is_closed(&self) -> bool {
        self.closing && self.items.values().all(|item| item.doing == Doing::Nothing)
    }

    fn item(&mut self, package: Package) -> &mut Item {
        self.items
            .get_mut(&package)
            .expect("the machine knows every package")
    }

    fn let_go(&mut self, package: Package, partial: Partial, effects: &mut Vec<Effect>) {
        let item = &self.items[&package];
        if item.cancellable() && !item.by_user {
            self.cancel(package, partial, effects);
        }
    }

    fn cancel(&mut self, package: Package, partial: Partial, effects: &mut Vec<Effect>) {
        self.queue.retain(|waiting| *waiting != package);
        let item = self.item(package);
        let mut settles = item.next.take().is_some();
        match &mut item.doing {
            Doing::Working { stopping, .. } if !*stopping => {
                *stopping = true;
                settles = true;
                effects.push(Effect::Stop(package, partial));
            }
            Doing::Asking => {
                item.doing = Doing::Nothing;
                settles = true;
            }
            _ => {}
        }
        if settles {
            effects.push(Effect::Settle(package, Settled::Cancelled));
        }
    }

    fn checked(&mut self, package: Package, found: Found, effects: &mut Vec<Effect>) {
        let item = self.item(package);
        item.doing = Doing::Nothing;
        item.learn(found);
        if item.next == Some(Next::Obtain) {
            if item.found == Found::Whole {
                item.next = None;
                effects.push(Effect::Settle(package, Settled::Done));
            } else {
                item.failure = None;
                item.next = Some(Next::Work(Job::Fetch { source: None }));
                self.queue.push_back(package);
            }
        }
    }

    fn ended(&mut self, package: Package, found: Found, end: End, effects: &mut Vec<Effect>) {
        let item = self.item(package);
        let stopping = matches!(item.doing, Doing::Working { stopping: true, .. });
        item.doing = Doing::Nothing;
        item.doubted &= end != End::Whole;
        item.learn(found);
        let settled = match end {
            End::Whole => {
                item.failure = None;
                if stopping && item.next.take().is_none() {
                    return;
                }
                Settled::Done
            }
            _ if stopping => return,
            End::Stopped => Settled::Cancelled,
            End::Failed(failure) => {
                item.failure = Some(failure.clone());
                Settled::Failed(failure)
            }
        };
        effects.push(Effect::Settle(package, settled));
    }

    fn go_on(&mut self, effects: &mut Vec<Effect>) {
        for (package, item) in &mut self.items {
            if item.doing == Doing::Nothing && item.next == Some(Next::Obtain) {
                item.doing = Doing::Checking;
                effects.push(Effect::Check(*package));
            }
        }
        let mut waiting = std::mem::take(&mut self.queue);
        waiting.retain(|package| {
            let free = self.items[package].doing == Doing::Nothing
                && !self
                    .items
                    .iter()
                    .any(|(other, item)| other.shares_folder_with(*package) && item.writes());
            if !free {
                return true;
            }
            let item = self.item(*package);
            match item.next.take() {
                Some(Next::Work(job)) => {
                    item.doing = Doing::Working {
                        import: matches!(job, Job::Import { .. }),
                        step: Step::Percent(0),
                        stopping: false,
                    };
                    effects.push(Effect::Start(*package, job));
                }
                Some(Next::Delete) => {
                    item.doing = Doing::Asking;
                    effects.push(Effect::AskRelease(*package));
                }
                Some(Next::Obtain) | None => {}
            }
            false
        });
        self.queue = waiting;
    }
}

impl Item {
    fn learn(&mut self, found: Found) {
        self.found = if self.doubted && found == Found::Whole {
            Found::Invalid
        } else {
            found
        };
    }

    fn writes(&self) -> bool {
        matches!(
            self.doing,
            Doing::Working { .. } | Doing::Asking | Doing::Removing
        )
    }

    fn busy(&self) -> bool {
        self.writes() || self.next.is_some()
    }

    fn cancellable(&self) -> bool {
        matches!(
            self.doing,
            Doing::Working {
                stopping: false,
                ..
            }
        ) || matches!(self.next, Some(Next::Obtain | Next::Work(_)))
    }

    fn status(&self) -> Status {
        match (&self.doing, &self.next) {
            (
                Doing::Working {
                    step: Step::Preparing,
                    ..
                },
                _,
            ) => Status::Preparing,
            (
                Doing::Working {
                    import,
                    step: Step::Percent(percent),
                    ..
                },
                _,
            ) => Status::working(*import, *percent),
            (Doing::Asking | Doing::Removing, _) | (_, Some(Next::Delete)) => Status::Deleting,
            (_, Some(Next::Work(job))) => Status::working(matches!(job, Job::Import { .. }), 0),
            _ => match self.found {
                Found::Unchecked => Status::Unchecked,
                Found::Missing => Status::Missing,
                Found::Invalid => Status::Invalid,
                Found::Whole => Status::Installed,
            },
        }
    }
}

impl Status {
    fn working(import: bool, percent: u8) -> Self {
        if import {
            Self::Importing { percent }
        } else {
            Self::Downloading { percent }
        }
    }
}
